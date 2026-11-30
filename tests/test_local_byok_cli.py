from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from codna import byok_cli, keystore


@pytest.fixture
def mem_keystore(monkeypatch, tmp_path: Path) -> Path:
    """Isolate the real file-backed keystore in a temporary runtime root."""
    root = tmp_path / ".codna"
    monkeypatch.setenv("CODNA_RUNTIME_ROOT", str(root))
    return root


def _rk():
    """The runtime key map as cli._runtime_keys would produce it (keystore-sourced here)."""
    return keystore.config_values()


def _clear_provider_env(monkeypatch):
    for name in keystore.MANAGED_KEYS:
        monkeypatch.delenv(name, raising=False)


def test_cmd_key_set_reads_stdin_and_stores(mem_keystore: Path, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin.readline", lambda: "sk-ant-xyz\n")
    rc = byok_cli.cmd_key(SimpleNamespace(key_action="set", provider="anthropic", stdin=True))
    out = capsys.readouterr().out
    assert rc == 0
    assert '"stored": "ANTHROPIC_API_KEY"' in out
    assert "sk-ant-xyz" not in out  # value never printed
    assert keystore.get_key("ANTHROPIC_API_KEY") == "sk-ant-xyz"


def test_cmd_key_list_shows_names_not_values(mem_keystore: Path, capsys):
    keystore.set_key("anthropic", "sk-ant-1")
    rc = byok_cli.cmd_key(SimpleNamespace(key_action="list"))
    out = capsys.readouterr().out
    assert rc == 0
    payload = json.loads(out)
    assert payload == {
        "ok": True,
        "keys": ["ANTHROPIC_API_KEY"],
        "store": str(mem_keystore / "credentials.json"),
    }
    assert "sk-ant-1" not in out


def test_cmd_key_list_on_empty_runtime_root(mem_keystore: Path, capsys):
    rc = byok_cli.cmd_key(SimpleNamespace(key_action="list"))
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert payload == {
        "ok": True,
        "keys": [],
        "store": str(mem_keystore / "credentials.json"),
    }


def test_cmd_key_list_reports_corrupt_store_explicitly(mem_keystore: Path, capsys):
    import os
    import stat

    mem_keystore.mkdir(parents=True, mode=stat.S_IRWXU)
    creds = mem_keystore / "credentials.json"
    creds.write_text("{ malformed", encoding="utf-8")
    if os.name != "nt":
        os.chmod(creds, stat.S_IRUSR | stat.S_IWUSR)

    rc = byok_cli.cmd_key(SimpleNamespace(key_action="list"))
    err = json.loads(capsys.readouterr().err)
    assert rc == 1
    assert err["ok"] is False
    assert "not valid JSON" in err["error"]


def test_cmd_key_rm(mem_keystore: Path, capsys):
    keystore.set_key("openai", "sk-oai")
    rc = byok_cli.cmd_key(SimpleNamespace(key_action="rm", provider="openai"))
    assert rc == 0
    assert '"removed": true' in capsys.readouterr().out
    assert keystore.get_key("OPENAI_API_KEY") is None


def test_cmd_key_set_bad_provider_errors(mem_keystore: Path, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin.readline", lambda: "whatever\n")
    rc = byok_cli.cmd_key(SimpleNamespace(key_action="set", provider="nonsense", stdin=True))
    err = capsys.readouterr().err
    assert rc == 1
    assert '"ok": false' in err


def test_provider_key_present_detects_env(mem_keystore: Path, monkeypatch):
    _clear_provider_env(monkeypatch)
    assert byok_cli.provider_key_present(_rk()) is False
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-env")
    assert byok_cli.provider_key_present(_rk()) is True


def test_provider_key_present_detects_keystore(mem_keystore: Path, monkeypatch):
    _clear_provider_env(monkeypatch)
    assert byok_cli.provider_key_present(_rk()) is False
    keystore.set_key("anthropic", "sk-kc")
    assert byok_cli.provider_key_present(_rk()) is True


def test_engine_key_alone_is_not_a_provider_key(mem_keystore: Path, monkeypatch):
    _clear_provider_env(monkeypatch)
    keystore.set_key("codna", "engine-key")  # engine auth, NOT an LLM model key
    assert byok_cli.provider_key_present(_rk()) is False


def test_empty_valued_key_is_not_treated_as_present(mem_keystore: Path, monkeypatch):
    """A value-less keys.txt entry (ANTHROPIC_API_KEY=) is dropped by the engine, so it must NOT
    count as present (else onboarding skips the prompt and `codna fix` has no usable key)."""
    _clear_provider_env(monkeypatch)
    runtime_keys = {"ANTHROPIC_API_KEY": keystore.ConfigValue(key="ANTHROPIC_API_KEY", value="", source="keys_txt")}
    assert byok_cli.provider_key_present(runtime_keys) is False
    assert "codna key set" in byok_cli.ensure_local_provider_key(interactive=False, runtime_keys=runtime_keys)
    # whitespace-only env var also does not count
    monkeypatch.setenv("OPENAI_API_KEY", "   ")
    assert byok_cli.provider_key_present({}) is False


def test_ensure_local_provider_key_non_interactive_hint(mem_keystore: Path, monkeypatch):
    _clear_provider_env(monkeypatch)
    status = byok_cli.ensure_local_provider_key(interactive=False, runtime_keys=_rk())
    assert "codna key set" in status


def test_ensure_local_provider_key_present(mem_keystore: Path, monkeypatch):
    _clear_provider_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-oai")
    assert byok_cli.ensure_local_provider_key(interactive=False, runtime_keys=_rk()) == "present"
