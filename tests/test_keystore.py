from __future__ import annotations

import ast
import errno
import json
import os
import stat
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from codna import keystore

IS_POSIX = os.name != "nt"


@pytest.fixture
def runtime_root(monkeypatch, tmp_path: Path) -> Path:
    root = tmp_path / ".codna"
    monkeypatch.setenv("CODNA_RUNTIME_ROOT", str(root))
    monkeypatch.delenv("CODNA_HOME", raising=False)
    return root


def test_normalize_provider_alias_and_envname() -> None:
    assert keystore.normalize_key_name("anthropic") == "ANTHROPIC_API_KEY"
    assert keystore.normalize_key_name("OPENAI_API_KEY") == "OPENAI_API_KEY"
    assert keystore.normalize_key_name("engine") == "CODNA_API_KEY"
    assert keystore.normalize_key_name(keystore.CODEC_KEY_NAME) == keystore.CODEC_KEY_NAME
    assert keystore.normalize_key_name(f"{keystore.CODEC_RETIRED_PREFIX}abc123") == (
        f"{keystore.CODEC_RETIRED_PREFIX}ABC123"
    )
    assert keystore.normalize_key_name("codna_temporal_codec_key__KeyId1") == (
        f"{keystore.CODEC_RETIRED_PREFIX}KEYID1"
    )
    with pytest.raises(keystore.KeystoreError) as unknown_exc:
        keystore.normalize_key_name("not-a-provider")
    assert unknown_exc.value.code == "keystore_unknown_key"
    with pytest.raises(keystore.KeystoreError) as empty_exc:
        keystore.normalize_key_name("")
    assert empty_exc.value.code == "keystore_invalid_key_name"


def test_credentials_path_precedence_and_explicit_injection(monkeypatch, tmp_path: Path) -> None:
    explicit = tmp_path / "explicit" / "credentials.json"
    monkeypatch.setenv("CODNA_RUNTIME_ROOT", str(tmp_path / "rt"))
    monkeypatch.setenv("CODNA_HOME", str(tmp_path / "home"))
    assert keystore.credentials_path(explicit) == explicit
    assert keystore.credentials_path() == tmp_path / "rt" / "credentials.json"

    monkeypatch.delenv("CODNA_RUNTIME_ROOT", raising=False)
    assert keystore.credentials_path() == tmp_path / "home" / "credentials.json"

    monkeypatch.delenv("CODNA_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "userhome"))
    assert keystore.credentials_path() == tmp_path / "userhome" / ".codna" / "credentials.json"


def test_set_get_roundtrip_and_index(runtime_root: Path) -> None:
    assert keystore.get_key("anthropic") is None
    assert keystore.read_key("anthropic") is None
    assert keystore.stored_key_names() == []
    assert keystore.config_values() == {}
    assert keystore.available() is True
    assert not (runtime_root / "credentials.json").exists()

    stored = keystore.set_key("anthropic", "  sk-ant-123  ")
    assert stored == "ANTHROPIC_API_KEY"
    assert keystore.get_key("anthropic") == "sk-ant-123"
    assert keystore.read_key("anthropic") == "sk-ant-123"
    assert keystore.get_key("ANTHROPIC_API_KEY") == "sk-ant-123"
    assert keystore.stored_key_names() == ["ANTHROPIC_API_KEY"]

    payload = json.loads((runtime_root / "credentials.json").read_text(encoding="utf-8"))
    assert payload == {
        "schema_version": 1,
        "keys": {"ANTHROPIC_API_KEY": "sk-ant-123"},
    }


def test_concurrent_writers_do_not_lose_entries(tmp_path: Path) -> None:
    target = tmp_path / "store" / "credentials.json"
    keystore._write_store({}, path=target)
    expected = {
        f"{keystore.CODEC_RETIRED_PREFIX}{index}": f"value-{index}"
        for index in range(24)
    }

    def write(entry: tuple[str, str]) -> None:
        name, value = entry
        assert keystore.set_key(name, value, path=target) == name

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write, expected.items()))

    assert keystore.read_store(path=target) == expected


@pytest.mark.skipif(not IS_POSIX, reason="POSIX O_NOFOLLOW required")
def test_atomic_write_fsyncs_parent_with_nofollow(monkeypatch, runtime_root: Path) -> None:
    real_open = os.open
    real_replace = os.replace
    replaced = False
    opens_after_replace: list[tuple[str, int]] = []

    def replace_and_record(source, target) -> None:
        nonlocal replaced
        real_replace(source, target)
        replaced = True

    def track_open(path, flags, *args, **kwargs):
        if replaced:
            opens_after_replace.append((os.fspath(path), flags))
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(keystore.os, "replace", replace_and_record)
    monkeypatch.setattr(keystore.os, "open", track_open)
    keystore.set_key("anthropic", "sk-ant-fsync")

    parent_opens = [flags for path, flags in opens_after_replace if path == os.fspath(runtime_root)]
    assert parent_opens
    assert all(flags & os.O_NOFOLLOW for flags in parent_opens)


def test_set_rejects_empty_and_nul(runtime_root: Path) -> None:
    with pytest.raises(keystore.KeystoreError) as empty_exc:
        keystore.set_key("openai", "   ")
    assert empty_exc.value.code == "keystore_empty_value"

    with pytest.raises(keystore.KeystoreError) as nul_exc:
        keystore.set_key("openai", "sk-\x00bad")
    assert nul_exc.value.code == "keystore_invalid_value"
    assert not (runtime_root / "credentials.json").exists()


def test_config_values_are_keystore_sourced(runtime_root: Path) -> None:
    keystore.set_key("anthropic", "sk-ant-1")
    keystore.set_key("openai", "sk-oai-2")
    cvs = keystore.config_values()
    assert set(cvs) == {"ANTHROPIC_API_KEY", "OPENAI_API_KEY"}
    assert all(cv.source == "keystore" for cv in cvs.values())
    assert cvs["ANTHROPIC_API_KEY"].value == "sk-ant-1"


def test_delete_is_idempotent_and_absent_delete_does_not_create_file(runtime_root: Path) -> None:
    assert keystore.delete_key("groq") is False
    assert not (runtime_root / "credentials.json").exists()

    keystore.set_key("groq", "gk-1")
    assert keystore.delete_key("groq") is True
    assert keystore.get_key("groq") is None
    assert keystore.delete_key("groq") is False
    assert "GROQ_API_KEY" not in keystore.stored_key_names()


@pytest.mark.skipif(not IS_POSIX, reason="POSIX permission bits required")
def test_enforces_0o700_dir_and_0o600_file_even_under_zero_umask(runtime_root: Path) -> None:
    group_dir_mode = stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP
    runtime_root.mkdir(parents=True, mode=group_dir_mode)
    os.chmod(runtime_root, group_dir_mode)
    old_umask = os.umask(0)
    try:
        keystore.set_key("anthropic", "sk-ant-perm")
    finally:
        os.umask(old_umask)

    assert stat.S_IMODE(runtime_root.stat().st_mode) == 0o700
    creds_file = runtime_root / "credentials.json"
    assert stat.S_IMODE(creds_file.stat().st_mode) == 0o600
    lock_file = runtime_root / ".credentials.json.lock"
    assert stat.S_IMODE(lock_file.stat().st_mode) == 0o600


@pytest.mark.skipif(not IS_POSIX, reason="POSIX permission bits required")
def test_refuses_group_accessible_credentials_file_and_degrades_on_hot_path(
    runtime_root: Path, capsys, caplog
) -> None:
    import logging

    keystore._WARNED_KEYSTORE_ERRORS.clear()
    runtime_root.mkdir(parents=True, mode=stat.S_IRWXU)
    creds_file = runtime_root / "credentials.json"
    creds_file.write_text(
        json.dumps({"schema_version": 1, "keys": {"ANTHROPIC_API_KEY": "sk-leak"}}),
        encoding="utf-8",
    )
    group_read_mode = stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP
    os.chmod(creds_file, group_read_mode)

    assert keystore.available() is False
    with caplog.at_level(logging.WARNING, logger="codna.keystore"):
        assert keystore.get_key("anthropic") is None
        assert keystore.stored_key_names() == []
        assert keystore.config_values() == {}
        assert keystore.config_values() == {}

    # Warning is logged once via stdlib logging (never raw print spam on stdio) and never leaks values.
    warnings = [rec.getMessage() for rec in caplog.records if rec.name == "codna.keystore"]
    assert len(warnings) == 1
    assert "keystore_insecure_permissions" in warnings[0]
    assert "sk-leak" not in warnings[0]
    assert capsys.readouterr().err == ""

    # Strict reads and explicit mutations fail closed with structured KeystoreError.
    with pytest.raises(keystore.KeystoreError) as exc_info:
        keystore.read_key("anthropic")
    assert exc_info.value.code == "keystore_insecure_permissions"
    structured = exc_info.value.to_error_dict()
    assert structured["error"]["code"] == "keystore_insecure_permissions"
    assert structured["error"]["details"]["mode"] == "0o640"
    assert "sk-leak" not in json.dumps(structured)

    with pytest.raises(keystore.KeystoreError) as write_exc:
        keystore.set_key("openai", "sk-oai")
    assert write_exc.value.code == "keystore_insecure_permissions"

    with pytest.raises(keystore.KeystoreError) as del_exc:
        keystore.delete_key("anthropic")
    assert del_exc.value.code == "keystore_insecure_permissions"


@pytest.mark.skipif(not IS_POSIX, reason="POSIX symlinks")
def test_refuses_symlinked_file_and_symlinked_directory(tmp_path: Path) -> None:
    real_file = tmp_path / "real.json"
    real_file.write_text(json.dumps({"schema_version": 1, "keys": {}}), encoding="utf-8")
    os.chmod(real_file, stat.S_IRUSR | stat.S_IWUSR)
    sym_file = tmp_path / "sym-credentials.json"
    sym_file.symlink_to(real_file)

    assert keystore.get_key("anthropic", path=sym_file) is None
    with pytest.raises(keystore.KeystoreError) as file_exc:
        keystore.read_key("anthropic", path=sym_file)
    assert file_exc.value.code == "keystore_symlink_rejected"

    with pytest.raises(keystore.KeystoreError) as del_sym_exc:
        keystore.delete_key("anthropic", path=sym_file)
    assert del_sym_exc.value.code == "keystore_symlink_rejected"

    real_dir = tmp_path / "real-dir"
    real_dir.mkdir(mode=stat.S_IRWXU)
    sym_dir = tmp_path / "sym-dir"
    sym_dir.symlink_to(real_dir)

    with pytest.raises(keystore.KeystoreError) as dir_exc:
        keystore.set_key("anthropic", "sk-1", path=sym_dir / "credentials.json")
    assert dir_exc.value.code == "keystore_dir_symlink_rejected"
    assert keystore.available(path=sym_dir / "credentials.json") is False


def test_emlink_remains_an_io_error(monkeypatch, tmp_path: Path) -> None:
    def raise_emlink(*_args, **_kwargs):
        raise OSError(errno.EMLINK, os.strerror(errno.EMLINK))

    monkeypatch.setattr(keystore.os, "open", raise_emlink)
    with pytest.raises(keystore.KeystoreError) as exc_info:
        keystore.read_store(path=tmp_path / "credentials.json")
    assert exc_info.value.code == "keystore_io_error"


@pytest.mark.skipif(not IS_POSIX, reason="POSIX dir_fd and symlinks required")
def test_available_holds_the_parent_descriptor_during_read(monkeypatch, tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    parent.mkdir()
    target = parent / "credentials.json"
    keystore._write_store({"OPENAI_API_KEY": "sk-oai"}, path=target)
    attacker = tmp_path / "attacker"
    attacker.mkdir()
    (attacker / "credentials.json").write_text("not json", encoding="utf-8")
    moved = tmp_path / "moved"
    original_read = keystore._read_store_with_presence
    swapped = False

    def swap_and_read(*, path=None, parent_fd=None):
        nonlocal swapped
        if not swapped:
            assert parent_fd is not None
            parent.rename(moved)
            parent.symlink_to(attacker, target_is_directory=True)
            swapped = True
        return original_read(path=path, parent_fd=parent_fd)

    monkeypatch.setattr(keystore, "_read_store_with_presence", swap_and_read)
    assert keystore.available(path=target) is True
    assert swapped


@pytest.mark.parametrize(
    "bad_text",
    [
        "{ not json",
        "[]",
        json.dumps({"schema_version": 2, "keys": {}}),
        json.dumps({"schema_version": True, "keys": {}}),
        json.dumps({"schema_version": 1, "keys": {}, "extra": 1}),
        json.dumps({"schema_version": 1, "keys": {"UNMANAGED_SECRET": "x"}}),
        json.dumps({"schema_version": 1, "keys": {"ANTHROPIC_API_KEY": "   "}}),
        json.dumps({"schema_version": 1, "keys": {"ANTHROPIC_API_KEY": 123}}),
    ],
)
def test_refuses_malformed_credentials_file(runtime_root: Path, bad_text: str) -> None:
    runtime_root.mkdir(parents=True, mode=stat.S_IRWXU)
    creds_file = runtime_root / "credentials.json"
    creds_file.write_text(bad_text, encoding="utf-8")
    if IS_POSIX:
        os.chmod(creds_file, stat.S_IRUSR | stat.S_IWUSR)

    assert keystore.available() is False
    assert keystore.get_key("anthropic") is None
    assert keystore.config_values() == {}
    with pytest.raises(keystore.KeystoreError) as exc_info:
        keystore.read_key("anthropic")
    assert exc_info.value.code == "keystore_corrupt"


def test_programming_errors_propagate_instead_of_being_swallowed(monkeypatch) -> None:
    def broken_reader(*, path=None):
        raise TypeError("unexpected internal bug")

    monkeypatch.setattr(keystore, "read_store", broken_reader)
    with pytest.raises(TypeError, match="unexpected internal bug"):
        keystore.get_key("anthropic")
    with pytest.raises(TypeError, match="unexpected internal bug"):
        keystore.stored_key_names()
    with pytest.raises(TypeError, match="unexpected internal bug"):
        keystore.config_values()


def test_regression_zero_keyring_or_security_cli_usage(monkeypatch, runtime_root: Path) -> None:
    """Prove CLI credential storage never imports keyring or shells out to /usr/bin/security."""
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    deps = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["dependencies"]
    assert not any(dep.lower().startswith("keyring") for dep in deps)

    source = Path(keystore.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported_modules = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        (node.module or "").split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    }
    assert "keyring" not in imported_modules
    assert "subprocess" not in imported_modules
    assert "CODNA_DISABLE_KEYCHAIN" not in source
    assert "find-generic-password" not in source

    monkeypatch.setitem(sys.modules, "keyring", None)

    def forbidden_exec(*_args, **_kwargs):
        raise AssertionError("keystore must never spawn external commands (e.g. /usr/bin/security)")

    monkeypatch.setattr(subprocess, "run", forbidden_exec)
    monkeypatch.setattr(subprocess, "Popen", forbidden_exec)
    monkeypatch.setattr(os, "system", forbidden_exec)

    assert keystore.set_key("anthropic", "sk-ant-no-keychain") == "ANTHROPIC_API_KEY"
    assert keystore.get_key("anthropic") == "sk-ant-no-keychain"
    assert keystore.read_key("anthropic") == "sk-ant-no-keychain"
    assert keystore.stored_key_names() == ["ANTHROPIC_API_KEY"]
    assert keystore.config_values()["ANTHROPIC_API_KEY"].source == "keystore"
    assert keystore.delete_key("anthropic") is True
