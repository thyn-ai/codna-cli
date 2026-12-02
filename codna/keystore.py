"""Owner-only local file credential store for Codna (local BYOK + account/codec keys).

Codna stores on-device LLM provider keys (Anthropic, OpenAI, Gemini, …), ``CODNA_API_KEY``, and
Temporal payload-codec keys in a strictly validated owner-only file at ``~/.codna/credentials.json``
(or ``<CODNA_RUNTIME_ROOT>/credentials.json`` / ``<CODNA_HOME>/credentials.json``, matching Codex CLI's
``~/.codex/auth.json`` model).

Codna NEVER imports ``keyring``, NEVER invokes ``/usr/bin/security``, and NEVER queries or writes
macOS Keychain or any OS password dialog service.

Security & determinism invariants:
- Parent directory is created and enforced owner-only (``S_IRWXU``; symlinked directories are refused).
- Credential file is read descriptor-first (``O_NOFOLLOW`` + ``os.fstat(fd)`` — zero TOCTOU) and
  written atomically via an exclusive owner-only (``S_IRUSR | S_IWUSR``) temporary file, ``fsync``,
  and ``os.replace``. Read-modify-write mutations hold an owner-only sidecar lock so concurrent
  writers cannot discard each other's entries.
- Schema is strictly validated (``{"schema_version": 1, "keys": {...}}``): explicit operations
  (:func:`read_store`, :func:`read_key`, :func:`set_key`, :func:`delete_key`) fail closed with a
  structured :class:`KeystoreError`, while passive hot-path lookups (:func:`get_key`,
  :func:`stored_key_names`, :func:`config_values`) degrade cleanly to empty/``None`` so an environment
  key continues working even when a local file is unreadable.
- Values are write-only from the CLI (``codna key set`` reads via hidden prompt or ``--stdin``,
  never ``argv``) and are never printed in CLI output or error messages.
"""
from __future__ import annotations

import errno
import json
import logging
import os
import stat
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .runtime.config import ConfigValue

if os.name == "nt":
    import msvcrt
else:
    import fcntl

SCHEMA_VERSION = 1
CREDENTIALS_FILENAME = "credentials.json"
_OWNER_DIR_MODE = stat.S_IRWXU
_OWNER_FILE_MODE = stat.S_IRUSR | stat.S_IWUSR
_GROUP_OTHER_MASK = stat.S_IRWXG | stat.S_IRWXO
_MAX_WARNED_ENTRIES = 64
_WARNED_KEYSTORE_ERRORS: set[tuple[str, str]] = set()
_logger = logging.getLogger(__name__)
_SYMLINK_ERRNOS = frozenset(
    code
    for code in (
        getattr(errno, "ELOOP", None),
        getattr(errno, "EFTYPE", None),
    )
    if code is not None
)

# Provider/LLM keys the local engine forwards to the fixing agent (mirror of
# runtime.local_stack.PROVIDER_CHILD_ENV_KEYS) + the Codna engine key. Only these may be stored.
MANAGED_KEYS: tuple[str, ...] = (
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GROQ_API_KEY",
    "MISTRAL_API_KEY",
    "OPENROUTER_API_KEY",
    "XAI_API_KEY",
    "CURSOR_API_KEY",
    "DEEPSEEK_API_KEY",
    "MOONSHOT_API_KEY",
    "DASHSCOPE_API_KEY",
    "QWEN_API_KEY",
    "ZHIPU_API_KEY",
    "ZAI_API_KEY",
    "MINIMAX_API_KEY",
    "META_MODEL_API_KEY",
    "LLAMA_API_KEY",
    "TOGETHER_API_KEY",
    "LITELLM_API_KEY",
    "OLLAMA_API_KEY",
    "LMSTUDIO_API_KEY",
    "CODNA_API_KEY",
)

# Friendly aliases so `codna key set anthropic` works (in addition to the raw env-var name).
PROVIDER_ALIASES: dict[str, str] = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openai-native": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "google": "GOOGLE_API_KEY",
    "google-genai": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
    "mistral": "MISTRAL_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "xai": "XAI_API_KEY",
    "cursor": "CURSOR_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "moonshot": "MOONSHOT_API_KEY",
    "alibaba": "DASHSCOPE_API_KEY",
    "qwen": "QWEN_API_KEY",
    "zai": "ZHIPU_API_KEY",
    "zhipuai": "ZHIPU_API_KEY",
    "minimax": "MINIMAX_API_KEY",
    "meta": "META_MODEL_API_KEY",
    "llama": "LLAMA_API_KEY",
    "together": "TOGETHER_API_KEY",
    "codna": "CODNA_API_KEY",
    "engine": "CODNA_API_KEY",
}

#: Temporal payload-codec keys (E3). Stored under their own name so the codec's key can never be
#: confused with a provider credential, and so `codna key list` shows it alongside the others
#: WITHOUT printing any value. The current key uses the plain name; a RETIRED key that must keep
#: old history readable is stored as `<prefix><key_id>` (see `durable/codec.py`).
CODEC_KEY_NAME = "CODNA_TEMPORAL_CODEC_KEY"
CODEC_RETIRED_PREFIX = "CODNA_TEMPORAL_CODEC_KEY__"


def is_managed_key(name: str) -> bool:
    """True for a provider key or a payload-codec key (the current one, or a retired one)."""
    if not isinstance(name, str) or not name or "\x00" in name:
        return False
    if name in MANAGED_KEYS or name == CODEC_KEY_NAME:
        return True
    if name.startswith(CODEC_RETIRED_PREFIX):
        suffix = name[len(CODEC_RETIRED_PREFIX) :]
        return bool(suffix) and all(ch.isalnum() or ch in {"_", "-"} for ch in suffix)
    return False


class KeystoreError(RuntimeError):
    """Structured local credential-store error (never contains secret values)."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "keystore_error",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details: dict[str, Any] = dict(details or {})

    def to_error_dict(self) -> dict[str, Any]:
        return {
            "error": {
                "code": self.code,
                "message": str(self),
                "details": dict(self.details),
            }
        }


class CodecKeyMismatch(KeystoreError):
    """A retired codec key's entry name claims a different key id than its value. Never auto-fixed."""


def normalize_key_name(name: str) -> str:
    """Map a provider alias or env-var name to a managed env-var key name (or raise)."""
    raw = (name or "").strip()
    if not raw:
        raise KeystoreError(
            "a provider name or *_API_KEY variable name is required",
            code="keystore_invalid_key_name",
        )
    upper_raw = raw.upper()
    if upper_raw.startswith(CODEC_RETIRED_PREFIX):
        suffix = upper_raw[len(CODEC_RETIRED_PREFIX) :]
        candidate = f"{CODEC_RETIRED_PREFIX}{suffix}"
        if is_managed_key(candidate):
            return candidate
    alias = PROVIDER_ALIASES.get(raw.lower())
    resolved = alias or raw.upper()
    if is_managed_key(resolved):
        return resolved
    managed = ", ".join(sorted(set(PROVIDER_ALIASES) | set(MANAGED_KEYS)))
    raise KeystoreError(
        f"unknown provider key '{name}'. Known: {managed}",
        code="keystore_unknown_key",
        details={"requested": raw},
    )


def _state_root() -> Path:
    for env_name in ("CODNA_RUNTIME_ROOT", "CODNA_HOME"):
        override = (os.environ.get(env_name) or "").strip()
        if override:
            return Path(override).expanduser()
    return Path.home() / ".codna"


def credentials_path(path: Path | None = None) -> Path:
    """Return the local credentials file path (explicit override, env root, or ``~/.codna/credentials.json``)."""
    if path is not None:
        return Path(path).expanduser()
    return _state_root() / CREDENTIALS_FILENAME


def _validate_payload(payload: object, *, target: Path) -> dict[str, str]:
    if not isinstance(payload, dict):
        raise KeystoreError(
            f"credential store {target} root must be a JSON object",
            code="keystore_corrupt",
            details={"path": str(target)},
        )
    version = payload.get("schema_version")
    keys_obj = payload.get("keys")
    extra_fields = set(payload.keys()) - {"schema_version", "keys"}
    if type(version) is not int or version != SCHEMA_VERSION or not isinstance(keys_obj, dict) or extra_fields:
        raise KeystoreError(
            f"credential store {target} does not match schema_version {SCHEMA_VERSION}",
            code="keystore_corrupt",
            details={"path": str(target)},
        )
    validated: dict[str, str] = {}
    for raw_name, raw_val in keys_obj.items():
        if not isinstance(raw_name, str) or not is_managed_key(raw_name):
            raise KeystoreError(
                f"credential store {target} contains unsupported key entry '{raw_name}'",
                code="keystore_corrupt",
                details={"path": str(target), "key": str(raw_name)},
            )
        if not isinstance(raw_val, str) or "\x00" in raw_val or not raw_val.strip():
            raise KeystoreError(
                f"credential store {target} has an invalid value for '{raw_name}'",
                code="keystore_corrupt",
                details={"path": str(target), "key": raw_name},
            )
        validated[raw_name] = raw_val.strip()
    return validated


def _read_store_with_mtime(
    *, path: Path | None = None, parent_fd: int | None = None
) -> tuple[bool, int, dict[str, str]]:
    """Open ``credentials.json`` once without following symlinks and validate the open fd + mtime_ns."""
    target = credentials_path(path)
    open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        if parent_fd is None:
            fd = os.open(str(target), open_flags)
        else:
            fd = os.open(target.name, open_flags, dir_fd=parent_fd)
    except FileNotFoundError:
        return False, 0, {}
    except OSError as exc:
        if exc.errno in _SYMLINK_ERRNOS:
            raise KeystoreError(
                f"refusing to read symlinked credential store {target}",
                code="keystore_symlink_rejected",
                details={"path": str(target)},
            ) from exc
        if exc.errno == errno.EISDIR:
            raise KeystoreError(
                f"credential store {target} is not a regular file",
                code="keystore_invalid_file",
                details={"path": str(target)},
            ) from exc
        raise KeystoreError(
            f"could not open credential store {target}: {exc.strerror or type(exc).__name__}",
            code="keystore_io_error",
            details={"path": str(target)},
        ) from exc

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise KeystoreError(
                f"credential store {target} is not a regular file",
                code="keystore_invalid_file",
                details={"path": str(target)},
            )
        if os.name != "nt" and (st.st_mode & _GROUP_OTHER_MASK) != 0:
            actual_mode = oct(stat.S_IMODE(st.st_mode))
            raise KeystoreError(
                f"credential store {target} has insecure permissions {actual_mode}; expected 0o600",
                code="keystore_insecure_permissions",
                details={"path": str(target), "mode": actual_mode},
            )
        mtime_ns = st.st_mtime_ns
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
    except KeystoreError:
        raise
    except OSError as exc:
        raise KeystoreError(
            f"could not read credential store {target}: {exc.strerror or type(exc).__name__}",
            code="keystore_io_error",
            details={"path": str(target)},
        ) from exc
    finally:
        try:
            os.close(fd)
        except OSError:
            pass

    try:
        raw_text = b"".join(chunks).decode("utf-8")
        payload = json.loads(raw_text)
    except (UnicodeDecodeError, ValueError) as exc:
        raise KeystoreError(
            f"credential store {target} is not valid JSON",
            code="keystore_corrupt",
            details={"path": str(target)},
        ) from exc
    return True, mtime_ns, _validate_payload(payload, target=target)


def _read_store_with_presence(
    *, path: Path | None = None, parent_fd: int | None = None
) -> tuple[bool, dict[str, str]]:
    """Open ``credentials.json`` once without following symlinks and validate the open fd."""
    present, _mtime_ns, entries = _read_store_with_mtime(path=path, parent_fd=parent_fd)
    return present, entries


def read_store(*, path: Path | None = None) -> dict[str, str]:
    """Strictly read and validate all stored credentials (raises :class:`KeystoreError` if malformed/insecure)."""
    present, mtime_ns, entries = _read_store_with_mtime(path=path)
    if path is not None:
        return entries
    from .keystore_ide_bridge import merge_ide_entries

    return merge_ide_entries(
        credentials_path(None),
        primary_present=present,
        primary_entries=entries,
        primary_mtime_ns=mtime_ns,
    )


def read_key(name: str, *, path: Path | None = None) -> str | None:
    """Strictly read one stored key (raises :class:`KeystoreError` on bad key name or corrupt/insecure file)."""
    key = normalize_key_name(name)
    return read_store(path=path).get(key)


def _ensure_secure_parent(parent: Path) -> None:
    try:
        parent.mkdir(parents=True, exist_ok=True, mode=_OWNER_DIR_MODE)
    except FileExistsError:
        # `parent` may be a dangling symlink or a regular file; `os.open(..., O_NOFOLLOW)` below classifies it
        # without a separate `lstat` TOCTOU check.
        pass
    except OSError as exc:
        raise KeystoreError(
            f"could not prepare credential directory {parent}: {exc.strerror or type(exc).__name__}",
            code="keystore_io_error",
            details={"directory": str(parent)},
        ) from exc

    if os.name == "nt":
        if not parent.is_dir():
            raise KeystoreError(
                f"credential store parent {parent} is not a directory",
                code="keystore_invalid_dir",
                details={"directory": str(parent)},
            )
        return

    dir_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        dir_fd = os.open(str(parent), dir_flags)
    except OSError as exc:
        if exc.errno in _SYMLINK_ERRNOS:
            raise KeystoreError(
                f"refusing to use symlinked credential directory {parent}",
                code="keystore_dir_symlink_rejected",
                details={"directory": str(parent)},
            ) from exc
        raise KeystoreError(
            f"could not inspect credential directory {parent}: {exc.strerror or type(exc).__name__}",
            code="keystore_io_error",
            details={"directory": str(parent)},
        ) from exc

    try:
        dir_st = os.fstat(dir_fd)
        if not stat.S_ISDIR(dir_st.st_mode):
            raise KeystoreError(
                f"credential store parent {parent} is not a directory",
                code="keystore_invalid_dir",
                details={"directory": str(parent)},
            )
        os.fchmod(dir_fd, _OWNER_DIR_MODE)
    except KeystoreError:
        raise
    except OSError as exc:
        raise KeystoreError(
            f"could not tighten permissions on credential directory {parent}: {exc.strerror or type(exc).__name__}",
            code="keystore_io_error",
            details={"directory": str(parent)},
        ) from exc
    finally:
        try:
            os.close(dir_fd)
        except OSError:
            pass


@contextmanager
def _store_lock(target: Path) -> Iterator[None]:
    """Serialize mutations for one credential path without locking the replaceable data file."""
    _ensure_secure_parent(target.parent)
    lock_target = target.with_name(f".{target.name}.lock")
    open_flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(lock_target), open_flags, _OWNER_FILE_MODE)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise KeystoreError(
                    f"credential lock {lock_target} is not a regular file",
                    code="keystore_invalid_file",
                    details={"path": str(lock_target)},
                )
            if os.name == "nt":
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
            else:
                os.fchmod(fd, _OWNER_FILE_MODE)
                fcntl.flock(fd, fcntl.LOCK_EX)
        except BaseException:
            try:
                os.close(fd)
            except OSError:
                pass
            raise
    except KeystoreError:
        raise
    except OSError as exc:
        code = (
            "keystore_symlink_rejected" if exc.errno in _SYMLINK_ERRNOS else "keystore_lock_failed"
        )
        raise KeystoreError(
            f"could not lock credential store {target}: {exc.strerror or type(exc).__name__}",
            code=code,
            details={"path": str(target), "lock_path": str(lock_target)},
        ) from exc

    try:
        yield
    finally:
        try:
            if os.name == "nt":
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            try:
                os.close(fd)
            except OSError:
                pass


def _write_store(entries: Mapping[str, str], *, path: Path | None = None) -> None:
    target = credentials_path(path)
    parent = target.parent
    _ensure_secure_parent(parent)

    payload = {
        "schema_version": SCHEMA_VERSION,
        "keys": {k: entries[k] for k in sorted(entries)},
    }
    serialized = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")

    fd: int | None = None
    tmp_name: str | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(prefix=".credentials.", suffix=".tmp", dir=str(parent))
        if os.name != "nt":
            os.fchmod(fd, _OWNER_FILE_MODE)
        view = memoryview(serialized)
        written = 0
        while written < len(view):
            written += os.write(fd, view[written:])
        os.fsync(fd)
        os.close(fd)
        fd = None
        os.replace(tmp_name, target)
        tmp_name = None
    except OSError as exc:
        raise KeystoreError(
            f"could not write credential store {target}: {exc.strerror or type(exc).__name__}",
            code="keystore_write_failed",
            details={"path": str(target)},
        ) from exc
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass

    try:
        dir_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        dir_fd = os.open(str(parent), dir_flags)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def _open_parent_for_read(parent: Path) -> int | None:
    """Open a POSIX credential parent without following a symlink; absence is not an error."""
    dir_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        dir_fd = os.open(str(parent), dir_flags)
    except FileNotFoundError:
        return None
    except OSError as exc:
        code = (
            "keystore_dir_symlink_rejected" if exc.errno in _SYMLINK_ERRNOS else "keystore_io_error"
        )
        raise KeystoreError(
            f"could not inspect credential directory {parent}: {exc.strerror or type(exc).__name__}",
            code=code,
            details={"directory": str(parent)},
        ) from exc
    try:
        if not stat.S_ISDIR(os.fstat(dir_fd).st_mode):
            raise KeystoreError(
                f"credential store parent {parent} is not a directory",
                code="keystore_invalid_dir",
                details={"directory": str(parent)},
            )
        return dir_fd
    except KeystoreError:
        try:
            os.close(dir_fd)
        except OSError:
            pass
        raise
    except OSError as exc:
        try:
            os.close(dir_fd)
        except OSError:
            pass
        raise KeystoreError(
            f"could not inspect credential directory {parent}: {exc.strerror or type(exc).__name__}",
            code="keystore_io_error",
            details={"directory": str(parent)},
        ) from exc
    except BaseException:
        try:
            os.close(dir_fd)
        except OSError:
            pass
        raise


def available(*, path: Path | None = None) -> bool:
    """True when the local credential store is readable (or not yet created) and its parent is valid."""
    target = credentials_path(path)
    if os.name == "nt":
        try:
            if target.parent.is_symlink() or not target.parent.is_dir():
                return False
            read_store(path=target)
        except KeystoreError:
            return False
        return True

    dir_fd: int | None = None
    try:
        dir_fd = _open_parent_for_read(target.parent)
        if dir_fd is None:
            return True
        _read_store_with_presence(path=target, parent_fd=dir_fd)
    except KeystoreError:
        return False
    finally:
        if dir_fd is not None:
            try:
                os.close(dir_fd)
            except OSError:
                pass
    return True


def set_key(name: str, value: str, *, path: Path | None = None) -> str:
    """Store a managed key in the local credential store. Returns the normalized env-var name."""
    key = normalize_key_name(name)
    if not isinstance(value, str) or "\x00" in value:
        raise KeystoreError("key value must be a valid string", code="keystore_invalid_value")
    token = value.strip()
    if not token:
        raise KeystoreError("refusing to store an empty key", code="keystore_empty_value")
    target = credentials_path(path)
    with _store_lock(target):
        _present, entries = _read_store_with_presence(path=target)
        entries[key] = token
        if path is None:
            from .keystore_ide_bridge import mirror_set_to_ide_store

            mirror_set_to_ide_store(target, key, token)
        _write_store(entries, path=target)
    return key


def _warn_keystore_once(target: Path, exc: KeystoreError) -> None:
    """Emit a structured warning once per (path, error code) without writing raw stderr noise."""
    entry = (str(target), exc.code)
    if entry in _WARNED_KEYSTORE_ERRORS:
        return
    if len(_WARNED_KEYSTORE_ERRORS) >= _MAX_WARNED_ENTRIES:
        _WARNED_KEYSTORE_ERRORS.clear()
    _WARNED_KEYSTORE_ERRORS.add(entry)
    _logger.warning("Ignoring unusable local keystore at %s (%s)", target, exc.code)


def get_key(name: str, *, path: Path | None = None) -> str | None:
    """Read a stored key, or None when absent or unusable (raises only on programming errors; use :func:`read_key` for strict validation)."""
    try:
        return read_key(name, path=path)
    except KeystoreError as exc:
        if exc.code not in {"keystore_invalid_key_name", "keystore_unknown_key"}:
            _warn_keystore_once(credentials_path(path), exc)
        return None


def delete_key(name: str, *, path: Path | None = None) -> bool:
    """Remove a stored key. Returns True if one existed. Raises :class:`KeystoreError` if store is corrupt/symlinked."""
    key = normalize_key_name(name)
    target = credentials_path(path)
    present, _entries = _read_store_with_presence(path=target)
    if not present:
        if path is None:
            from .keystore_ide_bridge import mirror_delete_from_ide_store

            return mirror_delete_from_ide_store(target, key)
        return False
    with _store_lock(target):
        present, entries = _read_store_with_presence(path=target)
        removed_cred = False
        if present and key in entries:
            del entries[key]
            removed_cred = True
        removed_ide = False
        if path is None:
            from .keystore_ide_bridge import mirror_delete_from_ide_store

            removed_ide = mirror_delete_from_ide_store(target, key)
        if removed_cred:
            _write_store(entries, path=target)
    return removed_cred or removed_ide


def stored_key_names(*, path: Path | None = None) -> list[str]:
    """Sorted managed key names currently stored (values never returned)."""
    try:
        return sorted(read_store(path=path).keys())
    except KeystoreError as exc:
        _warn_keystore_once(credentials_path(path), exc)
        return []


def config_values(*, path: Path | None = None) -> dict[str, ConfigValue]:
    """Local-keystore keys as ``ConfigValue`` entries for the runtime key map."""
    try:
        entries = read_store(path=path)
    except KeystoreError as exc:
        _warn_keystore_once(credentials_path(path), exc)
        return {}
    return {
        name: ConfigValue(key=name, value=value, source="keystore")
        for name, value in entries.items()
    }
