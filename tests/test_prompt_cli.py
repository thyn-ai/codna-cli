"""Tests for `codna -p` / `codna prompt` + session resume/fork (`cli/codna/prompt_cli.py`)."""
from __future__ import annotations

import json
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
from codna.sessions_cli import load_session_by_id


def _sse_response(events: list[tuple[str, dict[str, Any]]]) -> str:
    frames: list[str] = []
    for idx, (ev_type, payload) in enumerate(events, start=1):
        envelope = {
            "schema_version": "cline-session-event/v1",
            "event_id": f"evt_{idx}",
            "event_index": idx,
            "session_id": "eng_sess_1",
            "turn_id": "turn_test_1",
            "event_type": ev_type,
            "payload": payload,
        }
        frames.append(f"id: {idx}\nevent: session_event\ndata: {json.dumps(envelope)}\n\n")
    return "".join(frames)


def _mock_sidecar_transport(
    *,
    sse_events: list[tuple[str, dict[str, Any]]] | None = None,
    recorded_requests: list[dict[str, Any]] | None = None,
) -> httpx.MockTransport:
    events = sse_events or [
        ("chunk.agent", {"chunk": "Fixed "}),
        ("agent.content_start", {"contentType": "tool", "toolCallId": "tc_1", "toolName": "read_files", "input": {"path": "app.py"}}),
        ("agent.content_end", {"contentType": "tool", "toolCallId": "tc_1", "toolName": "read_files", "durationMs": 12}),
        ("chunk.agent", {"chunk": "the bug."}),
        ("session.turn_completed", {"finish_reason": "stop", "context_used": 1240, "budget": {"spend": {"usd": 0.0125}}}),
    ]
    counter = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        if recorded_requests is not None:
            recorded_requests.append({"method": request.method, "path": request.url.path, "body": body})

        if request.method == "POST" and request.url.path == "/v1/sessions":
            counter["n"] += 1
            sid = f"eng_sess_{counter['n']}"
            resumed = bool(body and body.get("resume_from"))
            return httpx.Response(201, json={"session_id": sid, "resumed": resumed})

        if request.method == "POST" and request.url.path.endswith("/turns"):
            return httpx.Response(202, json={"turn_id": "turn_test_1", "status": "running"})

        if request.method == "GET" and request.url.path.endswith("/events"):
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_response(events).encode("utf-8"),
            )

        if request.method == "POST" and "/asks/" in request.url.path:
            return httpx.Response(200, json={"ok": True})

        return httpx.Response(404, json={"error": {"code": "not_found", "message": request.url.path}})

    return httpx.MockTransport(handler)


def test_mode_mapping_and_validation():
    assert APPROVAL_PROFILE_BY_MODE == {
        "ask": "repository_review",
        "plan": "local_validation",
        "agent": "repository_fix_gated",
    }
    prof_ask, extra_ask = approval_spec_for_mode("ask", headless=True)
    assert prof_ask == "repository_review"
    assert extra_ask["allowed_write_paths"] == []

    prof_plan, extra_plan = approval_spec_for_mode("plan", headless=True)
    assert prof_plan == "local_validation"
    assert extra_plan["allowed_write_paths"] == []

    prof_agent, extra_agent = approval_spec_for_mode("agent", headless=True)
    assert prof_agent == "repository_fix_gated"
    assert extra_agent["unattended"] == {"enabled": True}

    with pytest.raises(PromptCliError) as exc:
        approval_spec_for_mode("invalid-mode", headless=True)
    assert exc.value.code == "mode_invalid"


def test_resolve_provider_and_model_from_slash_prefix_and_keys(monkeypatch):
    monkeypatch.delenv("CODNA_MODEL", raising=False)
    monkeypatch.delenv("CODNA_PROVIDER", raising=False)
    keys = {"XAI_API_KEY": ConfigValue(key="XAI_API_KEY", value="xai-secret", source="file")}

    prov, mod, key = resolve_provider_and_model("xai/grok-4", keys=keys)
    assert (prov, mod, key) == ("xai", "grok-4", "xai-secret")

    prov2, mod2, key2 = resolve_provider_and_model("claude-sonnet-4-5", keys={})
    assert (prov2, mod2, key2) == ("anthropic", "claude-sonnet-4-5", None)


def test_run_prompt_turn_streaming_envelopes_resume_and_fork(tmp_path: Path, monkeypatch):
    ws = tmp_path / "repo"
    ws.mkdir()
    state_dir = tmp_path / "codna_state"
    monkeypatch.setenv("CODNA_HOME", str(state_dir))
    monkeypatch.setenv("XAI_API_KEY", "xai-test-key")

    requests: list[dict[str, Any]] = []
    client = httpx.Client(transport=_mock_sidecar_transport(recorded_requests=requests))
    envelopes: list[dict[str, Any]] = []

    outcome1, _ = run_prompt_turn(
        prompt="Inspect app.py",
        working_dir=ws,
        sidecar_url="http://sidecar.local",
        mode="plan",
        model="grok-4",
        max_cost_usd=1.50,
        state_root_dir=state_dir,
        on_envelope=envelopes.append,
        http_client=client,
    )

    assert outcome1.status == "completed"
    assert outcome1.text == "Fixed the bug."
    assert outcome1.cost_usd == pytest.approx(0.0125)
    assert outcome1.context_tokens == 1240
    assert [e["type"] for e in envelopes] == [
        "session.started",
        "assistant.delta",
        "tool.started",
        "tool.completed",
        "assistant.delta",
        "turn.completed",
    ]
    assert requests[0]["body"]["multi_turn"] is True
    assert requests[0]["body"]["approval_profile"] == "local_validation"
    assert requests[0]["body"]["limits"] == {"maxCostUsd": 1.5}

    # Continue (`-c`) most recent session in workspace
    outcome2, _ = run_prompt_turn(
        prompt="Now write tests",
        working_dir=ws,
        sidecar_url="http://sidecar.local",
        mode="agent",
        continue_latest=True,
        state_root_dir=state_dir,
        http_client=client,
    )
    assert outcome2.resumed is True
    assert outcome2.session_id == outcome1.session_id

    # Fork (`--fork-session -r <id>`) creates a distinct session branching prior history
    outcome3, _ = run_prompt_turn(
        prompt="Alternative approach",
        working_dir=ws,
        sidecar_url="http://sidecar.local",
        mode="ask",
        resume_session_id=outcome1.session_id,
        fork_session=True,
        state_root_dir=state_dir,
        http_client=client,
    )
    assert outcome3.session_id != outcome1.session_id
    assert outcome3.forked_from == outcome1.session_id

    forked_rec = load_session_by_id(outcome3.session_id, root=state_dir)
    assert len(forked_rec.messages) >= 4
    client.close()


def test_run_prompt_turn_handles_ask_callback(tmp_path: Path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    state_dir = tmp_path / "state"
    monkeypatch.setenv("CODNA_HOME", str(state_dir))

    reqs: list[dict[str, Any]] = []
    events = [
        ("session.ask", {"ask_id": "ask_99", "kind": "tool", "tool": "bash", "prompt": "Run pytest?"}),
        ("chunk.agent", {"chunk": "Tests passed!"}),
        ("session.turn_completed", {"finish_reason": "stop"}),
    ]
    client = httpx.Client(transport=_mock_sidecar_transport(sse_events=events, recorded_requests=reqs))

    outcome, _ = run_prompt_turn(
        prompt="Run suite",
        working_dir=ws,
        sidecar_url="http://sidecar.local",
        headless=False,
        state_root_dir=state_dir,
        on_ask=lambda ask: (True, "go ahead"),
        http_client=client,
    )
    assert outcome.text == "Tests passed!"
    ask_posts = [r for r in reqs if "/asks/ask_99" in r["path"]]
    assert len(ask_posts) == 1
    assert ask_posts[0]["body"]["approved"] is True
    client.close()


def test_cli_top_level_dash_p_json_and_streaming_json(tmp_path: Path, monkeypatch, capsys):
    ws = tmp_path / "ws"
    ws.mkdir()
    state_dir = tmp_path / "state"
    monkeypatch.setenv("CODNA_HOME", str(state_dir))

    import contextlib
    from codna import prompt_cli

    @contextlib.contextmanager
    def fake_sidecar(**_kw):
        yield SidecarSessionHandle(url="http://sidecar.local", spawned_ephemeral=True)

    orig_run = prompt_cli.run_prompt_turn

    def patched_run(**kwargs):
        with httpx.Client(transport=_mock_sidecar_transport()) as mock_http:
            return orig_run(**kwargs, http_client=mock_http)

    monkeypatch.setattr(prompt_cli, "managed_sidecar_url", fake_sidecar)
    monkeypatch.setattr(prompt_cli, "run_prompt_turn", patched_run)

    # 1. `codna -p "hello" --output-format json`
    rc_json = cli.main(["-p", "hello world", "-C", str(ws), "--output-format", "json"])
    assert rc_json == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["ok"] is True
    assert parsed["text"] == "Fixed the bug."

    # 2. `codna prompt "hello" --output-format streaming-json`
    rc_ndjson = cli.main(["prompt", "stream me", "-C", str(ws), "--output-format", "streaming-json"])
    assert rc_ndjson == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert lines[0]["type"] == "session.started"
    assert lines[-1]["type"] == "turn.completed"


def test_prompt_validation_errors_are_structured(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setenv("CODNA_SIDECAR_URL", "http://127.0.0.1:9")
    rc = cli.main(["-p", "   ", "-C", str(tmp_path), "--output-format", "json"])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False
    assert out["error"]["code"] == "prompt_empty"

    rc_fork = cli.main(["-p", "hi", "--fork-session", "-C", str(tmp_path), "--output-format", "json"])
    assert rc_fork == 1
    out_fork = json.loads(capsys.readouterr().out)
    assert out_fork["error"]["code"] == "fork_requires_source_session"
