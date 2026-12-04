"""Tests for `codna sessions {list,search,export}` (`cli/codna/sessions_cli.py`)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from codna import cli
from codna.sessions_cli import (
    SessionsCliError,
    append_thread_record,
    create_thread_file,
    export_session,
    list_all_sessions,
    load_session_by_id,
    search_sessions,
)


def _seed_sessions(state_dir: Path, ws_a: Path, ws_b: Path) -> tuple[str, str, str]:
    doc1 = create_thread_file(
        repo_dir=ws_a,
        prompt="Refactor OAuth2 token refresh pipeline",
        mode="agent",
        model="grok-4",
        root=state_dir,
        thread_id="thread-20261204T010000Z-aaaa11",
    )
    append_thread_record(
        doc1,
        {"type": "agent.message", "chunk": {"message_id": "u1", "role": "user", "text": "Refactor OAuth2 token refresh pipeline"}},
        root=state_dir,
    )
    append_thread_record(
        doc1,
        {"type": "agent.message", "chunk": {"message_id": "a1", "role": "assistant", "text": "Updated refresh_access_token() with exponential jitter."}},
        status="done",
        root=state_dir,
    )

    doc2 = create_thread_file(
        repo_dir=ws_b,
        prompt="Investigate PostgreSQL deadlock on orders table",
        mode="ask",
        model="claude-sonnet-4-5",
        root=state_dir,
        thread_id="thread-20261204T020000Z-bbbb22",
    )
    append_thread_record(
        doc2,
        {"type": "agent.message", "chunk": {"message_id": "u2", "role": "user", "text": "Why does orders lock?"}},
        status="done",
        root=state_dir,
    )

    # Also seed a sidecar transcript pointer under ~/.codna/transcripts/
    tr_dir = state_dir / "transcripts"
    tr_dir.mkdir(parents=True, exist_ok=True)
    msg_dir = state_dir / "engine_store" / "sc_transcript_99"
    msg_dir.mkdir(parents=True, exist_ok=True)
    msg_file = msg_dir / "messages.json"
    msg_file.write_text(
        json.dumps([
            {"role": "user", "content": "Optimize WebSocket frame compression"},
            {"role": "assistant", "content": "Enabled permessage-deflate with windowBits=13."},
        ]),
        encoding="utf-8",
    )
    (msg_dir / "runtime_manifest.json").write_text(
        json.dumps({"working_dir": str(ws_a), "model": "grok-4"}),
        encoding="utf-8",
    )
    (tr_dir / "sc_transcript_99.json").write_text(
        json.dumps({"sessionId": "sc_transcript_99", "messagesPath": str(msg_file)}),
        encoding="utf-8",
    )
    return doc1["threadId"], doc2["threadId"], "sc_transcript_99"


def test_thread_files_use_0600_owner_permissions(tmp_path: Path):
    if os.name == "nt":
        pytest.skip("POSIX file mode check")
    state_dir = tmp_path / "state"
    ws = tmp_path / "ws"
    ws.mkdir()
    doc = create_thread_file(repo_dir=ws, prompt="Secret check", root=state_dir)
    tfile = state_dir / "threads" / f"{doc['threadId']}.json"
    assert (tfile.stat().st_mode & 0o777) == 0o600
    assert ((state_dir / "threads").stat().st_mode & 0o777) == 0o700


def test_sessions_list_search_and_export(tmp_path: Path, monkeypatch, capsys):
    state_dir = tmp_path / "state"
    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    ws_a.mkdir()
    ws_b.mkdir()
    monkeypatch.delenv("CODNA_RUNTIME_ROOT", raising=False)
    monkeypatch.setenv("CODNA_HOME", str(state_dir))

    id1, id2, id_tr = _seed_sessions(state_dir, ws_a, ws_b)

    all_rows = list_all_sessions(root=state_dir)
    assert {r.session_id for r in all_rows} == {id1, id2, id_tr}

    scoped_a = list_all_sessions(root=state_dir, workspace_dir=ws_a)
    assert {r.session_id for r in scoped_a} == {id1, id_tr}

    # Prefix lookup
    loaded_prefix = load_session_by_id("sc_transc", root=state_dir)
    assert loaded_prefix.session_id == id_tr

    # Search across threads + sidecar transcripts with snippet highlights
    hits = search_sessions("exponential jitter", root=state_dir)
    assert len(hits) == 1
    assert hits[0].session_id == id1
    assert "<<exponential jitter>>" in hits[0].snippet

    ws_hits = search_sessions("permessage-deflate", root=state_dir)
    assert len(ws_hits) == 1
    assert ws_hits[0].session_id == id_tr

    # CLI `codna sessions search ... --json`
    rc = cli.main(["sessions", "search", "OAuth2", "--json"])
    assert rc == 0
    search_json = json.loads(capsys.readouterr().out)
    assert search_json["count"] == 1
    assert search_json["matches"][0]["session_id"] == id1

    # CLI `codna sessions list --json`
    rc_list = cli.main(["sessions", "list", "--workspace", str(ws_b), "--json"])
    assert rc_list == 0
    list_json = json.loads(capsys.readouterr().out)
    assert list_json["count"] == 1
    assert list_json["sessions"][0]["session_id"] == id2

    # Export Markdown & JSON
    md = export_session(id1, fmt="md", root=state_dir)
    assert "# Refactor OAuth2 token refresh pipeline" in md
    assert "## Assistant" in md
    assert "exponential jitter" in md

    rc_exp = cli.main(["sessions", "export", id1, "--format", "json"])
    assert rc_exp == 0
    exp_json = json.loads(capsys.readouterr().out)
    assert exp_json["session_id"] == id1
    assert len(exp_json["messages"]) == 2


def test_sessions_error_handling(tmp_path: Path):
    with pytest.raises(SessionsCliError) as exc_empty:
        search_sessions("   ", root=tmp_path)
    assert exc_empty.value.code == "search_query_empty"

    with pytest.raises(SessionsCliError) as exc_missing:
        load_session_by_id("nonexistent_id_1234", root=tmp_path)
    assert exc_missing.value.code == "session_not_found"
