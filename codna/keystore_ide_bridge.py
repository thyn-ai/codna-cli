"""Owner-only bridge between ``credentials.json`` (CLI/worker) and ``secrets.json`` (IDE).

Both files live in the same ``0o700`` runtime directory (``~/.codna`` or ``CODNA_RUNTIME_ROOT``)
with ``0o600`` owner-only permissions and ``O_NOFOLLOW`` descriptor validation.
Reading merges both stores (preferring whichever file has the newer ``mtime_ns`` on a shared entry),
and mutations mirror provider entries across both files without touching OS keychains.
"""
from __future__ import annotations

import json
import os
import stat
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Final

IDE_STORE_FILENAME: Final = "secrets.json"
IDE_STORE_SCHEMA_VERSION: Final = 1
IDE_STORE_SERVICE: Final = "codna"
PROVIDER_ENTRY_PREFIX: Final = "provider-api-key:"

_OWNER_FILE_MODE: Final = stat.S_IRUSR | stat.S_IWUSR
_GROUP_OTHER_MASK: Final = stat.S_IRWXG | stat.S_IRWXO

# Canonical IDE provider id -> canonical env-var name.
IDE_PROVIDER_TO_ENV_NAME: Final[Mapping[str, str]] = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai-native": "OPENAI_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openai-official": "OPENAI_API_KEY",
    "openai-compatible": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "google": "GEMINI_API_KEY",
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
    "litellm": "LITELLM_API_KEY",
    "ollama": "OLLAMA_API_KEY",
    "lmstudio": "LMSTUDIO_API_KEY",
}

# Canonical env-var name -> primary IDE provider id + legacy aliases.
ENV_NAME_TO_IDE_PROVIDERS: Final[Mapping[str, tuple[str, ...]]] = {
    "ANTHROPIC_API_KEY": ("anthropic",),
    "OPENAI_API_KEY": ("openai-native", "openai", "openai-official"),
    "GEMINI_API_KEY": ("gemini", "google", "google-genai"),
    "GOOGLE_API_KEY": ("gemini", "google", "google-genai"),
    "GROQ_API_KEY": ("groq",),
    "MISTRAL_API_KEY": ("mistral",),
    "OPENROUTER_API_KEY": ("openrouter",),
    "XAI_API_KEY": ("xai",),
    "CURSOR_API_KEY": ("cursor",),
    "DEEPSEEK_API_KEY": ("deepseek",),
    "MOONSHOT_API_KEY": ("moonshot",),
    "DASHSCOPE_API_KEY": ("alibaba",),
    "QWEN_API_KEY": ("qwen",),
    "ZHIPU_API_KEY": ("zai", "zhipuai"),
    "ZAI_API_KEY": ("zai", "zhipuai"),
    "MINIMAX_API_KEY": ("minimax",),
    "META_MODEL_API_KEY": ("meta",),
    "LLAMA_API_KEY": ("llama",),
    "TOGETHER_API_KEY": ("together",),
    "LITELLM_API_KEY": ("litellm",),
    "OLLAMA_API_KEY": ("ollama",),
    "LMSTUDIO_API_KEY": ("lmstudio",),
}


def ide_store_path_for(primary_target: Path) -> Path:
    return primary_target.parent / IDE_STORE_FILENAME


def _read_ide_doc(target: Path) -> tuple[int, dict[str, dict[str, str]]] | None:
    """Read and validate sibling IDE store via ``O_NOFOLLOW`` + ``fstat``."""
    open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(target), open_flags)
    except (FileNotFoundError, OSError):
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None
        if os.name != "nt" and (st.st_mode & _GROUP_OTHER_MASK) != 0:
            return None
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        mtime_ns = st.st_mtime_ns
    except OSError:
        return None
    finally:
        try:
            os.close(fd)
        except OSError:
            pass

    try:
        parsed = json.loads(b"".join(chunks).decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(parsed, dict):
        return None
    if parsed.get("schema_version") != IDE_STORE_SCHEMA_VERSION:
        return None
    if set(parsed.keys()) - {"schema_version", "services"}:
        return None
    raw_services = parsed.get("services")
    if not isinstance(raw_services, dict):
        return None

    services: dict[str, dict[str, str]] = {}
    for svc_name, raw_accounts in raw_services.items():
        if not isinstance(svc_name, str) or not svc_name or not isinstance(raw_accounts, dict):
            return None
        accounts: dict[str, str] = {}
        for acct_name, acct_val in raw_accounts.items():
            if not isinstance(acct_name, str) or not isinstance(acct_val, str) or "\x00" in acct_val:
                return None
            accounts[acct_name] = acct_val
        if accounts:
            services[svc_name] = accounts
    return mtime_ns, services


def read_ide_entries(primary_target: Path) -> tuple[int, dict[str, str]]:
    """Extract provider entries from sibling IDE store as ``(mtime_ns, {ENV_NAME: value})``."""
    loaded = _read_ide_doc(ide_store_path_for(primary_target))
    if loaded is None:
        return 0, {}
    mtime_ns, services = loaded
    codna_entries = services.get(IDE_STORE_SERVICE) or {}
    mapped: dict[str, str] = {}
    for entry_name in sorted(codna_entries.keys()):
        if not entry_name.startswith(PROVIDER_ENTRY_PREFIX):
            continue
        provider = entry_name[len(PROVIDER_ENTRY_PREFIX) :].strip().lower()
        env_name = IDE_PROVIDER_TO_ENV_NAME.get(provider)
        raw_val = codna_entries[entry_name].strip()
        if env_name and raw_val:
            if provider in ("openai-native", "gemini", "zai") or env_name not in mapped:
                mapped[env_name] = raw_val
    return mtime_ns, mapped


def merge_ide_entries(
    primary_target: Path,
    *,
    primary_present: bool,
    primary_entries: dict[str, str],
    primary_mtime_ns: int | None = None,
) -> dict[str, str]:
    """Merge primary store entries with sibling IDE store provider entries."""
    ide_mtime_ns, ide_entries = read_ide_entries(primary_target)
    if not ide_entries:
        return dict(primary_entries)
    if not primary_present:
        return dict(ide_entries)
    resolved_primary_mtime_ns = primary_mtime_ns
    if resolved_primary_mtime_ns is None:
        try:
            resolved_primary_mtime_ns = primary_target.stat().st_mtime_ns
        except OSError:
            resolved_primary_mtime_ns = 0

    merged = dict(primary_entries)
    for env_name, raw_val in ide_entries.items():
        if env_name not in merged or ide_mtime_ns >= resolved_primary_mtime_ns:
            merged[env_name] = raw_val
    return merged


def _reject_ide_store_symlink(target: Path) -> None:
    """Fail closed with :class:`KeystoreError` if the IDE store or its parent is a symlink."""
    from .keystore import KeystoreError

    if target.parent.is_symlink():
        raise KeystoreError(
            f"refusing to write IDE credential store inside symlinked directory {target.parent}",
            code="keystore_dir_symlink_rejected",
            details={"directory": str(target.parent)},
        )
    if target.is_symlink():
        raise KeystoreError(
            f"refusing to overwrite symlinked IDE credential store {target}",
            code="keystore_symlink_rejected",
            details={"path": str(target)},
        )


def _write_ide_doc(target: Path, services: Mapping[str, Mapping[str, str]]) -> None:
    """Atomically write ``0o600`` IDE store without touching symlinks."""
    _reject_ide_store_symlink(target)
    clean_services: dict[str, dict[str, str]] = {}
    for svc_name in sorted(services.keys()):
        accounts = services[svc_name]
        sorted_accounts = {k: accounts[k] for k in sorted(accounts.keys()) if accounts[k]}
        if sorted_accounts:
            clean_services[svc_name] = sorted_accounts
    payload = {
        "schema_version": IDE_STORE_SCHEMA_VERSION,
        "services": clean_services,
    }
    serialized = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    parent = target.parent
    fd: int | None = None
    tmp_name: str | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(prefix=".ide-store.", suffix=".tmp", dir=str(parent))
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
    except OSError:
        return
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


def mirror_set_to_ide_store(primary_target: Path, env_name: str, raw_val: str) -> None:
    """Mirror a provider entry write into sibling ``0o600`` IDE store."""
    providers = ENV_NAME_TO_IDE_PROVIDERS.get(env_name)
    if not providers:
        return
    target = ide_store_path_for(primary_target)
    _reject_ide_store_symlink(target)
    loaded = _read_ide_doc(target)
    services: dict[str, dict[str, str]] = dict(loaded[1]) if loaded is not None else {}
    codna_entries = dict(services.get(IDE_STORE_SERVICE) or {})
    primary = providers[0]
    for alias in providers[1:]:
        codna_entries.pop(f"{PROVIDER_ENTRY_PREFIX}{alias}", None)
    codna_entries[f"{PROVIDER_ENTRY_PREFIX}{primary}"] = raw_val
    services[IDE_STORE_SERVICE] = codna_entries
    _write_ide_doc(target, services)


def mirror_delete_from_ide_store(primary_target: Path, env_name: str) -> bool:
    """Remove all provider aliases for ``env_name`` from sibling IDE store. Returns True if any existed."""
    providers = ENV_NAME_TO_IDE_PROVIDERS.get(env_name)
    if not providers:
        return False
    target = ide_store_path_for(primary_target)
    _reject_ide_store_symlink(target)
    loaded = _read_ide_doc(target)
    if loaded is None:
        return False
    _mtime_ns, services = loaded
    codna_entries = dict(services.get(IDE_STORE_SERVICE) or {})
    removed = False
    for provider in providers:
        slot_name = f"{PROVIDER_ENTRY_PREFIX}{provider}"
        if slot_name in codna_entries:
            del codna_entries[slot_name]
            removed = True
    if not removed:
        return False
    if codna_entries:
        services[IDE_STORE_SERVICE] = codna_entries
    else:
        services.pop(IDE_STORE_SERVICE, None)
    _write_ide_doc(target, services)
    return True
