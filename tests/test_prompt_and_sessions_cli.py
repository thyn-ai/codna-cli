"""Tests for Direct Headless Conversational CLI (`codna -p` / `codna prompt`) & Session Resume/Fork/Search/Export."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx
import pytest

from codna import cli
from codna.prompt_cli import (
    APPROVAL_PROFILE_BY_MODE,
    PromptCliError,
    SidecarSessionHandle,
    approval_spec_for_mode,
    resolve_provider_and_model,
    run_prompt_turn,
)
from codna.runtime.config import ConfigValue
from codna.sessions_cli import (
    SessionsCliError,
    append_thread_record,
    create_thread_file,
    export_session,
    list_all_sessions,
    load_session_by_id,
    search_sessions,
)


def _mock_sidecar_transport(
    *,
    recorded_requests: list[dict[str, Any]],
    sse_frames: list[tuple[str, dict[str, Any]]] | None = None,
) -> httpx.MockTransport:
    frames = sse_frames or [
        ("chunk.agent", {"chunk": "Fixed "}),
        ("agent.content_start", {"contentType": "tool", "toolCallId": "tc_1", "toolName": "read_files", "input": {"path": "app.py"}}),
        ("agent.content_end", {"contentType": "tool", "toolCallId": "tc_1", "toolName": "read_files", "durationMs": 14}),
        ("chunk.agent", {"chunk": "the issue!"}),
        ("agent.usage", {"usage": {"inputTokens": 420, "outputTokens": 60, "totalCost": 0.0042}}),
        ("session.turn_completed", {"finish_reason": "stop", "context_used": 480}),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        recorded_requests.append({"method": request.method, "path": request.url.path, "body": body})

        if request.method == "POST" and request.url.path == "/v1/sessions":
            resumed = bool(body and body.get("resume_from"))
            sid = body["resume_from"] if resumed else f"eng_sess_{len(recorded_requests)}"
            return httpx.Response(201, json={"session_id": sid, "resumed": resumed})

        if request.method == "POST" and request.url.path.endswith("/turns"):
            return httpx.Response(202, json={"turn_id": "turn_101", "status": "running"})

        if request.method == "GET" and request.url.path.endswith("/events"):
            raw_sse = []
            for idx, (ev_name, payload) in enumerate(frames, start=1):
                envelope = {
                    "schema_version": "cline-session-event/v1",
                    "event_id": f"evt_{idx}",
                    "event_index": idx,
                    "session_id": "eng_sess_1",
                    "turn_id": "turn_101",
                    "event_type": ev_name,
                    "payload": payload,
                }
                raw_sse.append(f"id: {idx}\nevent: session_event\ndata: {json.dumps(envelope)}\n\n")
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content="".join(raw_sse).encode("utf-8"),
            )

        if request.method == "POST" and "/asks/" in request.url.path:
            return httpx.Response(200, json={"ok": True})

        return httpx.Response(404, json={"error": {"code": "not_found", "message": "not found"}})

    return httpx.MockTransport(handler)


def test_approval_spec_and_provider_resolution():
    prof_ask, extra_ask = approval_spec_for_mode("ask", headless=True)
    assert prof_ask == "repository_review"
    assert extra_ask["allowed_write_paths"] == []

    prof_plan, extra_plan = approval_spec_for_mode("plan", headless=True)
    assert prof_plan == "local_validation"
    assert extra_plan["allowed_write_paths"] == []

    prof_agent, extra_agent = approval_spec_for_mode("agent", headless=True)
    assert prof_agent == APPROVAL_PROFILE_BY_MODE["agent"]
    assert extra_agent["unattended"] == {"enabled": True}

    with pytest.raises(PromptCliError) as exc:
        approval_spec_for_mode("invalid", headless=True)
    assert exc.value.code == "mode_invalid"

    keys = {"XAI_API_KEY": ConfigValue(key="XAI_API_KEY", value="xai-secret", source="file")}
    prov, mod, key = resolve_provider_and_model("grok-4", keys=keys)
    assert (prov, mod, key) == ("xai", "grok-4", "xai-secret")

    prov2, mod2, _ = resolve_provider_and_model("anthropic/claude-sonnet-4-5", keys={})
    assert (prov2, mod2) == ("anthropic", "claude-sonnet-4-5")


def test_run_prompt_turn_streaming_resume_and_fork(tmp_path: Path, monkeypatch):
    state_dir = tmp_path / "codna_state"
    ws = tmp_path / "repo"
    ws.mkdir()
    monkeypatch.setenv("CODNA_HOME", str(state_dir))
    monkeypatch.setenv("XAI_API_KEY", "xai-key-123")

    recorded: list[dict[str, Any]] = []
    client = httpx.Client(transport=_mock_sidecar_transport(recorded_requests=recorded))
    envelopes: list[dict[str, Any]] = []

    outcome, doc = run_prompt_turn(
        prompt="Explain the auth flow",
        working_dir=ws,
        sidecar_url="http://127.0.0.1:4318",
        mode="plan",
        model="grok-4",
        max_cost_usd=1.25,
        state_root_dir=state_dir,
        on_envelope=envelopes.append,
        http_client=client,
    )

    assert outcome.status == "completed"
    assert outcome.text == "Fixed the issue!"
    assert outcome.cost_usd == pytest.approx(0.0042)
    assert outcome.context_tokens == 480
    assert len(outcome.tool_calls) == 1
    assert outcome.tool_calls[0]["tool"] == "read_files"
    assert outcome.tool_calls[0]["status"] == "completed"

    types = [e["type"] for e in envelopes]
    assert types[0] == "session.started"
    assert "assistant.delta" in types
    assert "tool.started" in types
    assert "tool.completed" in types
    assert types[-1] == "turn.completed"

    session_post = recorded[0]["body"]
    assert session_post["multi_turn"] is True
    assert session_post["approval_profile"] == "local_validation"
    assert session_post["limits"] == {"maxCostUsd": 1.25}

    # Verify 0600 file permissions on persisted thread
    thread_path = state_dir / "threads" / f"{outcome.session_id}.json"
    assert thread_path.is_file()
    if os.name != "nt":
        assert (thread_path.stat().st_mode & 0o777) == 0o600

    # Continue (-c) most recent session in workspace
    outcome2, _ = run_prompt_turn(
        prompt="Now write unit tests",
        working_dir=ws,
        sidecar_url="http://127.0.0.1:4318",
        mode="agent",
        continue_latest=True,
        state_root_dir=state_dir,
        http_client=client,
    )
    assert outcome2.resumed is True
    assert outcome2.session_id == outcome.session_id

    # Fork (--fork-session -r <id>) creates a distinct thread carrying priorHistory
    outcome_fork, fork_doc = run_prompt_turn(
        prompt="Try alternative design",
        working_dir=ws,
        sidecar_url="http://127.0.0.1:4318",
        resume_session_id=outcome.session_id,
        fork_session=True,
        state_root_dir=state_dir,
        http_client=client,
    )
    assert outcome_fork.forked_from == outcome.session_id
    assert outcome_fork.session_id != outcome.session_id
    assert len(fork_doc.get("priorHistory", [])) >= 2


def test_top_level_dash_p_output_formats(tmp_path: Path, monkeypatch, capsys):
    state_dir = tmp_path / "state"
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("CODNA_HOME", str(state_dir))

    recorded: list[dict[str, Any]] = []
    mock_client = httpx.Client(transport=_mock_sidecar_transport(recorded_requests=recorded))

    import contextlib

    @contextlib.contextmanager
    def fake_managed_sidecar(**_kw):
        yield SidecarSessionHandle(url="http://127.0.0.1:4318", spawned_ephemeral=True, auth_token=None)

    orig_run = run_prompt_turn

    def patched_run(**kwargs):
        kwargs["http_client"] = mock_client
        kwargs["state_root_dir"] = state_dir
        return orig_run(**kwargs)

    monkeypatch.setattr("codna.prompt_cli.managed_sidecar_url", fake_managed_sidecar)
    monkeypatch.setattr("codna.prompt_cli.run_prompt_turn", patched_run)

    # 1. `codna -p "..." --output-format streaming-json`
    rc = cli.main(["-p", "Inspect router", "-C", str(ws), "--output-format", "streaming-json"])
    assert rc == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert lines[0]["type"] == "session.started"
    assert lines[-1]["type"] == "turn.completed"

    # 2. `codna prompt "..." --output-format json`
    rc2 = cli.main(["prompt", "Check types", "-C", str(ws), "--output-format", "json", "--mode", "ask"])
    assert rc2 == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["ok"] is True
    assert parsed["mode"] == "ask"
    assert parsed["text"] == "Fixed the issue!"


def test_sessions_list_search_and_export_including_sidecar_transcripts(tmp_path: Path, monkeypatch, capsys):
    state_dir = tmp_path / "state"
    ws = tmp_path / "project"
    ws.mkdir()
    monkeypatch.delenv("CODNA_RUNTIME_ROOT", raising=False)
    monkeypatch.setenv("CODNA_HOME", str(state_dir))

    # 1. Interactive thread
    t1 = create_thread_file(repo_dir=ws, prompt="Refactor payment retry backoff", mode="agent", model="grok-4", root=state_dir)
    append_thread_record(
        t1,
        {"type": "agent.message", "chunk": {"message_id": "u1", "role": "user", "text": "Refactor payment retry backoff"}},
        root=state_dir,
    )
    append_thread_record(
        t1,
        {"type": "agent.message", "chunk": {"message_id": "a1", "role": "assistant", "text": "Updated exponential jitter in retry_policy.py."}},
        status="done",
        root=state_dir,
    )

    # 2. Sidecar transcript pointer file
    tr_dir = state_dir / "transcripts"
    tr_dir.mkdir(parents=True)
    msg_dir = tmp_path / "sidecar_sess_dir"
    msg_dir.mkdir()
    msg_file = msg_dir / "messages.json"
    msg_file.write_text(
        json.dumps([
            {"role": "user", "content": "Audit PostgreSQL connection pool limits"},
            {"role": "assistant", "content": "Pool max_connections is capped at 32."},
        ]),
        encoding="utf-8",
    )
    (msg_dir / "runtime_manifest.json").write_text(
        json.dumps({"working_dir": str(ws), "model": "claude-sonnet-4-5"}),
        encoding="utf-8",
    )
    (tr_dir / "sc_pool_99.json").write_text(
        json.dumps({"sessionId": "sc_pool_99", "messagesPath": str(msg_file)}),
        encoding="utf-8",
    )

    all_sessions = list_all_sessions(root=state_dir)
    assert len(all_sessions) == 2

    # Search across both threads and sidecar transcripts
    hits = search_sessions("exponential jitter", root=state_dir)
    assert len(hits) == 1
    assert hits[0].session_id == t1["threadId"]
    assert "<<exponential jitter>>" in hits[0].snippet

    hits_tr = search_sessions("PostgreSQL", root=state_dir)
    assert len(hits_tr) == 1
    assert hits_tr[0].session_id == "sc_pool_99"
    assert hits_tr[0].source == "transcript"

    # CLI `codna sessions search --json`
    rc = cli.main(["sessions", "search", "PostgreSQL", "--json"])
    assert rc == 0
    search_json = json.loads(capsys.readouterr().out)
    assert search_json["count"] == 1
    assert "<<PostgreSQL>>" in search_json["matches"][0]["snippet"]

    # Export Markdown & JSON (including unique prefix matching)
    md = export_session(t1["threadId"][:18], fmt="md", root=state_dir)
    assert "# Refactor payment retry backoff" in md
    assert "Updated exponential jitter" in md

    js = json.loads(export_session("sc_pool_99", fmt="json", root=state_dir))
    assert js["session_id"] == "sc_pool_99"
    assert len(js["messages"]) == 2

    # Missing session raises structured error
    with pytest.raises(SessionsCliError) as exc:
        load_session_by_id("nonexistent_id", root=state_dir)
    assert exc.value.code == "session_not_found"
