"""Truthfulness of MCP capability reporting and runtime handshake reconciliation (Item 3).

Covers four distinct classes of audit-trail mismatch:

1. **Disabled-server precedence.** A task whose ``mcp_servers`` are all ``disabled: True`` overrides
   worker-wide ``CODNA_MCP_SERVERS`` (attaching 0 servers) and must report ``every configured MCP
   server is disabled`` — never falling back to ``CODNA_MCP_SERVERS`` and never claiming ``no MCP
   servers are configured``.
2. **Multi-task deduplication & per-task inheritance.** Server names across tasks are deduplicated in
   order, and when Task 1 declares ``mcp_servers`` while Task 2 leaves ``mcp_servers=()`` (inheriting
   ``CODNA_MCP_SERVERS``), the run-level report includes Task 2's inherited worker servers too.
3. **Built-in ``browser`` launchability.** When ``CODNA_BROWSER_TOOL=1`` is set on a worker whose
   ``PATH`` has no ``npx``, ``resolve_mcp_attachment`` does not falsely claim ``browser`` is attached;
   it surfaces ``browser_tool_npx_missing`` and its remediation in the capability note.
4. **Runtime ``session.mcp_attached`` reconciliation.** Every ``session.mcp_attached`` engine event is
   recorded in the ledger, and whenever fewer servers attach than the session requested (partial or
   total MCP handshake failure), an explicit ``session.mcp_degraded`` diagnostic note names the
   dropped server(s).
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from codna.browser_tool import BROWSER_TOOL_ENV
from codna.durable.capability_notes import capability_notes, declared_mcp_servers
from codna.durable.contracts import McpAttachmentRequest, RunSpec, TaskContext, TaskSpec
from codna.durable.ledger import verify_chain
from codna.durable.mcp import resolve_mcp_attachment, session_mcp_servers


def _stdio(command: str = "npx", args: list[str] | None = None) -> dict[str, Any]:
    return {"type": "stdio", "command": command, "args": list(args or [])}


def _task(
    repo: Path,
    *,
    run_id: str = "run-mcp-truth",
    task_id: str = "task-1",
    task_number: int = 1,
    mcp_servers: Any = (),
) -> TaskSpec:
    return TaskSpec(
        run_id=run_id,
        task_id=task_id,
        task_number=task_number,
        brief=f"Task {task_number}",
        repo_dir=str(repo),
        verify_commands=("true",),
        engine="plain",
        mcp_servers=mcp_servers,
    )


def _run(repo: Path, tasks: tuple[TaskSpec, ...], *, run_id: str = "run-mcp-truth") -> RunSpec:
    return RunSpec(run_id=run_id, repo_dir=str(repo), base_branch="main", tasks=tasks)


def _mcp_note_text(spec: RunSpec, env: dict[str, str]) -> str:
    notes = capability_notes(spec, env)
    return next(message for _kind, message in notes if "MCP is" in message)


# ── 1. Disabled-server precedence ───────────────────────────────────────────────────────────────


def test_disabled_task_server_does_NOT_fall_back_to_worker_CODNA_MCP_SERVERS(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    task = _task(
        repo,
        mcp_servers=[{"name": "corp", "disabled": True, "transport": _stdio("corp-mcp")}],
    )
    spec = _run(repo, (task,))
    worker_env = {
        "CODNA_RUNTIME_ROOT": str(tmp_path / "rt"),
        "CODNA_MCP_SERVERS": json.dumps(
            {"worker_default": {"transport": {"type": "stdio", "command": "worker-mcp"}}}
        ),
    }

    # Runtime truth: session_mcp_servers sees non-empty `task.mcp_servers`, skips worker fallback, and expands to [].
    assert session_mcp_servers(task, worker_env) == []

    # Capability report truth: MUST agree with session_mcp_servers — 0 servers attached, disabled reason stated.
    note = _mcp_note_text(spec, worker_env)
    assert "MCP is not attached" in note
    assert "every configured MCP server is disabled" in note
    assert "worker_default" not in note
    assert "corp" not in note


def test_disabled_task_server_without_worker_env_reports_disabled_not_unconfigured(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    task = _task(
        repo,
        mcp_servers=[{"name": "corp", "disabled": True, "transport": _stdio("corp-mcp")}],
    )
    spec = _run(repo, (task,))
    env = {"CODNA_RUNTIME_ROOT": str(tmp_path / "rt")}

    note = _mcp_note_text(spec, env)
    assert "MCP is not attached" in note
    assert "every configured MCP server is disabled" in note
    assert "no MCP servers are configured" not in note

    # Backward-compatible legacy `McpAttachmentRequest(servers=...)` without `task_servers` also preserves precedence.
    legacy = McpAttachmentRequest(run_id=spec.run_id, servers=declared_mcp_servers(spec))
    legacy.validate()
    outcome = resolve_mcp_attachment(
        legacy,
        {
            **env,
            "CODNA_MCP_SERVERS": json.dumps(
                {"worker_default": {"transport": {"type": "stdio", "command": "worker-mcp"}}}
            ),
        },
    )
    assert outcome.attached is False
    assert outcome.servers == ()
    assert "every configured MCP server is disabled" in outcome.reason


# ── 2. Multi-task deduplication & per-task worker-env inheritance ───────────────────────────────


def test_multi_task_spec_deduplicates_server_names_in_order(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    t1 = _task(
        repo,
        task_id="task-1",
        task_number=1,
        mcp_servers=[
            {"name": "docs", "transport": _stdio("docs-mcp")},
            {"name": "linear", "transport": _stdio("linear-mcp")},
        ],
    )
    t2 = _task(
        repo,
        task_id="task-2",
        task_number=2,
        mcp_servers=[
            {"name": "docs", "transport": _stdio("docs-mcp")},
            {"name": "github", "transport": _stdio("gh-mcp")},
        ],
    )
    spec = _run(repo, (t1, t2))
    env = {"CODNA_RUNTIME_ROOT": str(tmp_path / "rt")}

    assert [s["name"] for s in declared_mcp_servers(spec)] == ["docs", "linear", "github"]
    note = _mcp_note_text(spec, env)
    assert note == "run run-mcp-truth: MCP is attached — servers: docs, linear, github"


def test_multi_task_spec_includes_worker_CODNA_MCP_SERVERS_inherited_by_undeclared_task(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    t1 = _task(
        repo,
        task_id="task-1",
        task_number=1,
        mcp_servers=[{"name": "docs", "transport": _stdio("docs-mcp")}],
    )
    # Task 2 leaves `mcp_servers=()`, so `session_mcp_servers(t2, env)` inherits `CODNA_MCP_SERVERS`!
    t2 = _task(repo, task_id="task-2", task_number=2, mcp_servers=())
    spec = _run(repo, (t1, t2))
    env = {
        "CODNA_RUNTIME_ROOT": str(tmp_path / "rt"),
        "CODNA_MCP_SERVERS": json.dumps(
            {
                "docs": {"transport": {"type": "stdio", "command": "docs-mcp"}},
                "worker_only": {"transport": {"type": "stdio", "command": "worker-mcp"}},
            }
        ),
    }

    assert [s["name"] for s in session_mcp_servers(t1, env)] == ["docs"]
    assert [s["name"] for s in session_mcp_servers(t2, env)] == ["docs", "worker_only"]

    note = _mcp_note_text(spec, env)
    assert note == "run run-mcp-truth: MCP is attached — servers: docs, worker_only"


def test_multi_task_spec_preserves_earlier_task_servers_when_later_task_group_fails_expansion(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    t1 = _task(
        repo,
        task_id="task-1",
        task_number=1,
        mcp_servers=[{"name": "docs", "transport": _stdio("docs-mcp")}],
    )
    t2 = _task(
        repo,
        task_id="task-2",
        task_number=2,
        mcp_servers=[
            {
                "name": "linear",
                "transport": {
                    "type": "stdio",
                    "command": "linear-mcp",
                    "args": [],
                    "env": {"LINEAR_KEY": {"from_env": "UNSET_LINEAR_SECRET"}},
                },
            }
        ],
    )
    spec = _run(repo, (t1, t2))
    env = {"CODNA_RUNTIME_ROOT": str(tmp_path / "rt")}

    note = _mcp_note_text(spec, env)
    assert "MCP is attached — servers: docs (" in note
    assert "UNSET_LINEAR_SECRET" in note
    assert "[code: mcp_env_missing]" in note


# ── 3. Built-in `browser` launchability (`npx` check) ───────────────────────────────────────────


def test_builtin_browser_without_npx_is_NOT_reported_as_attached(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    spec = _run(repo, (_task(repo),))
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    env = {
        BROWSER_TOOL_ENV: "1",
        "CODNA_RUNTIME_ROOT": str(tmp_path / "rt"),
        "PATH": str(empty_bin),
    }

    note = _mcp_note_text(spec, env)
    assert "MCP is not attached" in note
    assert "npx" in note
    assert "[code: browser_tool_npx_missing]" in note


def test_declared_server_plus_unlaunchable_builtin_browser_reports_only_launchable_server_and_warns(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    t1 = _task(
        repo,
        mcp_servers=[{"name": "docs", "transport": _stdio("docs-mcp")}],
    )
    spec = _run(repo, (t1,))
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    env = {
        BROWSER_TOOL_ENV: "1",
        "CODNA_RUNTIME_ROOT": str(tmp_path / "rt"),
        "PATH": str(empty_bin),
    }

    note = _mcp_note_text(spec, env)
    assert "MCP is attached — servers: docs (" in note
    assert "servers: docs, browser" not in note
    assert "browser_tool_npx_missing" in note


def test_user_configured_browser_server_is_not_stripped_when_npx_is_missing(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    t1 = _task(
        repo,
        mcp_servers=[{"name": "browser", "transport": _stdio("/opt/custom/my-browser")}],
    )
    spec = _run(repo, (t1,))
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    env = {
        BROWSER_TOOL_ENV: "1",
        "CODNA_RUNTIME_ROOT": str(tmp_path / "rt"),
        "PATH": str(empty_bin),
    }

    note = _mcp_note_text(spec, env)
    assert note == "run run-mcp-truth: MCP is attached — servers: browser"


def test_browser_tool_state_exception_strips_builtin_browser_from_attached_servers(
    tmp_path: Path, monkeypatch
) -> None:
    import codna.browser_tool as browser_tool_module

    repo = tmp_path / "repo"
    repo.mkdir()
    t1 = _task(repo, mcp_servers=[{"name": "docs", "transport": _stdio("docs-mcp")}])
    spec = _run(repo, (t1,))

    def _explode(_env=None):
        raise RuntimeError("probe crashed")

    monkeypatch.setattr(browser_tool_module, "browser_tool_state", _explode)
    note = _mcp_note_text(
        spec,
        {BROWSER_TOOL_ENV: "1", "CODNA_RUNTIME_ROOT": str(tmp_path / "rt")},
    )
    assert "MCP is attached — servers: docs (" in note
    assert "servers: docs, browser" not in note
    assert "probe crashed" in note


def test_capability_expands_each_group_once_when_environment_changes() -> None:
    class OneReadEnv(dict):
        token_reads = 0

        def get(self, key, default=None):
            if key == "MCP_TOKEN":
                self.token_reads += 1
                if self.token_reads > 1:
                    return None
            return super().get(key, default)

    env = OneReadEnv({"MCP_TOKEN": "secret"})
    servers = (
        {
            "name": "docs",
            "transport": {
                "type": "stdio",
                "command": "docs-mcp",
                "env": {"TOKEN": {"from_env": "MCP_TOKEN"}},
            },
        },
    )
    outcome = resolve_mcp_attachment({"servers": servers}, env)

    assert outcome.attached is True, outcome.reason
    assert outcome.servers == ("docs",)
    assert not outcome.error_code
    assert env.token_reads == 1


# ── 4. Runtime `session.mcp_attached` reconciliation ────────────────────────────────────────────


def test_turn_driver_records_mcp_attached_and_emits_degraded_note_on_partial_or_total_handshake_drop(
    tmp_path: Path, monkeypatch
) -> None:
    pytest.importorskip("temporalio", reason="the `durable` extra (temporalio) is not installed")
    from codna.durable.activity_steps import run_cline_turn
    from codna.durable.turn_driver import MCP_DEGRADED_EVENT

    from . import fakes

    monkeypatch.delenv(BROWSER_TOOL_ENV, raising=False)
    monkeypatch.delenv("CODNA_MCP_SERVERS", raising=False)

    # Case A: 2 servers requested, 1 fails handshake -> `session.mcp_attached` + `session.mcp_degraded` naming `corp`.
    repo_a = fakes.make_repo(tmp_path / "repo-a")
    runs_a = tmp_path / "runs-a"
    runs_a.mkdir()
    harness_a = fakes.build_harness(repo_a, runs_a)
    harness_a.sidecar.failed_mcp_servers.add("corp")

    spec_a = _task(
        repo_a,
        run_id="run-partial-drop",
        mcp_servers=[
            {"name": "docs", "transport": _stdio("docs-mcp")},
            {"name": "corp", "transport": _stdio("corp-mcp")},
        ],
    )
    ctx_a = TaskContext.from_spec(spec_a)
    run_cline_turn(ctx_a.turn_request("implement fix", spec_a.initial_state()))

    records_a = harness_a.ledger("run-partial-drop").records()
    assert verify_chain(harness_a.ledger("run-partial-drop").path) == []

    attached_events_a = [
        r for r in records_a if r.kind == "turn.event" and r.payload.get("event_type") == "session.mcp_attached"
    ]
    assert len(attached_events_a) == 1
    assert attached_events_a[0].payload["payload"]["servers"] == ["docs"]

    degraded_notes_a = [
        r.payload for r in records_a if r.kind == "note" and r.payload.get("event") == MCP_DEGRADED_EVENT
    ]
    assert len(degraded_notes_a) == 1
    assert degraded_notes_a[0]["requested_servers"] == ["docs", "corp"]
    assert degraded_notes_a[0]["attached_servers"] == ["docs"]
    assert degraded_notes_a[0]["dropped_servers"] == ["corp"]
    assert "corp" in degraded_notes_a[0]["message"]

    emitted_a = [
        json.loads(line)
        for line in harness_a.notifications
        if json.loads(line).get("event") == MCP_DEGRADED_EVENT
    ]
    assert len(emitted_a) == 1
    assert emitted_a[0]["dropped_servers"] == ["corp"]

    # Case B: legacy sidecar omits `session.mcp_attached` completely when all requested servers fail handshake.
    repo_b = fakes.make_repo(tmp_path / "repo-b")
    runs_b = tmp_path / "runs-b"
    runs_b.mkdir()
    harness_b = fakes.build_harness(repo_b, runs_b)
    harness_b.sidecar.omit_mcp_attached_event = True

    spec_b = _task(
        repo_b,
        run_id="run-total-drop",
        mcp_servers=[{"name": "corp", "transport": _stdio("corp-mcp")}],
    )
    ctx_b = TaskContext.from_spec(spec_b)
    run_cline_turn(ctx_b.turn_request("implement fix", spec_b.initial_state()))

    records_b = harness_b.ledger("run-total-drop").records()
    assert verify_chain(harness_b.ledger("run-total-drop").path) == []
    degraded_notes_b = [
        r.payload for r in records_b if r.kind == "note" and r.payload.get("event") == MCP_DEGRADED_EVENT
    ]
    assert len(degraded_notes_b) == 1
    assert degraded_notes_b[0]["requested_servers"] == ["corp"]
    assert degraded_notes_b[0]["attached_servers"] == []
    assert degraded_notes_b[0]["dropped_servers"] == ["corp"]


def test_turn_driver_emits_no_degraded_note_when_all_requested_mcp_servers_attach(
    tmp_path: Path, monkeypatch
) -> None:
    pytest.importorskip("temporalio", reason="the `durable` extra (temporalio) is not installed")
    from codna.durable.activity_steps import run_cline_turn
    from codna.durable.turn_driver import MCP_DEGRADED_EVENT

    from . import fakes

    monkeypatch.delenv(BROWSER_TOOL_ENV, raising=False)
    monkeypatch.delenv("CODNA_MCP_SERVERS", raising=False)

    repo = fakes.make_repo(tmp_path / "repo-ok")
    runs = tmp_path / "runs-ok"
    runs.mkdir()
    harness = fakes.build_harness(repo, runs)

    spec = _task(
        repo,
        run_id="run-all-ok",
        mcp_servers=[{"name": "docs", "transport": _stdio("docs-mcp")}],
    )
    ctx = TaskContext.from_spec(spec)
    run_cline_turn(ctx.turn_request("implement fix", spec.initial_state()))

    records = harness.ledger("run-all-ok").records()
    attached_events = [
        r for r in records if r.kind == "turn.event" and r.payload.get("event_type") == "session.mcp_attached"
    ]
    assert len(attached_events) == 1
    assert attached_events[0].payload["payload"]["servers"] == ["docs"]
    degraded = [
        r for r in records if r.kind == "note" and r.payload.get("event") == MCP_DEGRADED_EVENT
    ]
    assert degraded == []


def test_unindexed_mcp_attachment_replays_are_idempotent(tmp_path: Path) -> None:
    pytest.importorskip("temporalio", reason="the `durable` extra (temporalio) is not installed")
    from codna.durable.activity_support import ActivityRuntime
    from codna.durable.ledger import RunLedger
    from codna.durable.sidecar_client import SseEvent
    from codna.durable.state import TaskState
    from codna.durable.turn_driver import MCP_DEGRADED_EVENT, _stream

    def frame(event_type: str, payload: dict, event_index: int | None) -> SseEvent:
        return SseEvent(
            event_id=None,
            event_name=None,
            event_type=event_type,
            event_index=event_index,
            session_id="session-1",
            turn_id="turn-1",
            payload=payload,
        )

    attached = {
        "servers": ["docs"],
        "requested_servers": ["docs", "corp"],
        "tools": 1,
    }

    class ReplayedClient:
        @staticmethod
        def stream_turn(_session_id, _turn_id, **_kwargs):
            yield frame("session.mcp_attached", attached, None)
            yield frame("session.mcp_attached", attached, None)
            yield frame("session.turn_completed", {"cost_usd": 0.0, "tokens": 0}, 1)

    ledger = RunLedger(tmp_path / "unindexed.ndjson", run_id="run-unindexed")
    emissions: list[str] = []
    client = ReplayedClient()
    runtime = ActivityRuntime(
        runs_root=tmp_path,
        sidecar_factory=lambda _owner: client,
        ledger_factory=lambda _run_id: ledger,
        clock=lambda: 0.0,
        log=emissions.append,
        cancelled=lambda: False,
    )
    state = TaskState(run_id="run-unindexed", task_id="task-1")
    _stream(
        runtime,
        client,
        ledger,
        "task-1",
        state,
        session_id="session-1",
        turn_id="turn-1",
        phase="implement",
        start_from=0,
        resumed=False,
        provider=None,
        requested_mcp_servers=("docs", "corp"),
    )

    records = ledger.records()
    assert len([r for r in records if r.payload.get("event") == "session.mcp_attached"]) == 1
    assert len([r for r in records if r.payload.get("event") == MCP_DEGRADED_EVENT]) == 1
    assert len([line for line in emissions if json.loads(line).get("event") == MCP_DEGRADED_EVENT]) == 1


def test_unserializable_unindexed_mcp_payload_fails_with_structured_error(tmp_path: Path) -> None:
    pytest.importorskip("temporalio", reason="the `durable` extra (temporalio) is not installed")
    from codna.durable.activity_support import ActivityError, ActivityRuntime
    from codna.durable.ledger import RunLedger
    from codna.durable.sidecar_client import SseEvent
    from codna.durable.state import TaskState
    from codna.durable.turn_driver import _stream

    event = SseEvent(
        event_id=None,
        event_name=None,
        event_type="session.mcp_attached",
        event_index=None,
        session_id="session-1",
        turn_id="turn-1",
        payload={"servers": [], "invalid": object()},
    )

    class InvalidClient:
        @staticmethod
        def stream_turn(_session_id, _turn_id, **_kwargs):
            yield event

    ledger = RunLedger(tmp_path / "invalid.ndjson", run_id="run-invalid")
    client = InvalidClient()
    runtime = ActivityRuntime(
        runs_root=tmp_path,
        sidecar_factory=lambda _owner: client,
        ledger_factory=lambda _run_id: ledger,
        clock=lambda: 0.0,
        cancelled=lambda: False,
    )
    with pytest.raises(ActivityError) as exc_info:
        _stream(
            runtime,
            client,
            ledger,
            "task-1",
            TaskState(run_id="run-invalid", task_id="task-1"),
            session_id="session-1",
            turn_id="turn-1",
            phase="implement",
            start_from=0,
            resumed=False,
            provider=None,
        )

    assert exc_info.value.code == "activity_mcp_attachment_invalid"
    assert exc_info.value.details == {
        "session_id": "session-1",
        "turn_id": "turn-1",
        "error": "TypeError",
    }


# ── End-to-end Temporal Workflow sandbox verification ───────────────────────────────────────────


def test_workflow_capability_report_and_handshake_reconciliation_run_cleanly_in_temporal_sandbox(
    tmp_path: Path, monkeypatch
) -> None:
    pytest.importorskip("langgraph", reason="the `durable` extra (langgraph) is not installed")
    pytest.importorskip("codna.durable.graph", reason="the `durable` extra cannot build the task graph")

    from datetime import timedelta

    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import Worker

    from codna.durable.activities import ACTIVITIES, activity_executor
    from codna.durable.turn_driver import MCP_DEGRADED_EVENT
    from codna.durable.workflows import RunWorkflow, registered_workflows

    from . import fakes

    monkeypatch.delenv(BROWSER_TOOL_ENV, raising=False)
    monkeypatch.setenv(
        "CODNA_MCP_SERVERS",
        json.dumps({"worker_srv": {"transport": {"type": "stdio", "command": "worker-mcp"}}}),
    )

    repo = fakes.make_repo(tmp_path / "repo")
    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    harness = fakes.build_harness(repo, runs_root)
    harness.sidecar.failed_mcp_servers.add("flaky_corp")

    # Task 1 declares `docs` + `flaky_corp`; Task 2 leaves `mcp_servers=()` (inherits `worker_srv`).
    t1 = _task(
        repo,
        run_id="run-wf-mcp-truth",
        task_id="task-1",
        task_number=1,
        mcp_servers=[
            {"name": "docs", "transport": _stdio("docs-mcp")},
            {"name": "flaky_corp", "transport": _stdio("corp-mcp")},
        ],
    ).to_payload()
    t2 = _task(
        repo,
        run_id="run-wf-mcp-truth",
        task_id="task-2",
        task_number=2,
        mcp_servers=(),
    ).to_payload()

    payload = {
        "run_id": "run-wf-mcp-truth",
        "repo_dir": str(repo),
        "base_branch": "main",
        "tasks": [t1, t2],
        "engine": "plain",
        "continue_as_new_tasks": 10,
        "continue_as_new_history_events": 100_000,
    }

    async def scenario(client: Any) -> Any:
        handle = await client.start_workflow(
            RunWorkflow.run,
            args=[payload, None],
            id="run-run-wf-mcp-truth",
            task_queue="codna-mcp-truth-tests",
            run_timeout=timedelta(hours=24),
        )
        child = client.get_workflow_handle("task-run-wf-mcp-truth-task-1")
        for _ in range(600):
            try:
                status = await child.query("status")
            except Exception:  # noqa: BLE001 - child workflow starting
                await asyncio.sleep(0.02)
                continue
            if status.get("awaiting_approval"):
                break
            await asyncio.sleep(0.02)
        return await handle.query(RunWorkflow.status)

    async def wrapper() -> Any:
        env = await WorkflowEnvironment.start_time_skipping()
        try:
            with activity_executor() as executor:
                async with Worker(
                    env.client,
                    task_queue="codna-mcp-truth-tests",
                    workflows=list(registered_workflows()),
                    activities=list(ACTIVITIES),
                    activity_executor=executor,
                ):
                    with env.auto_time_skipping_disabled():
                        return await scenario(env.client)
        finally:
            await env.shutdown()

    import warnings

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        asyncio.run(wrapper())

    sandbox_warnings = [
        str(w.message)
        for w in caught_warnings
        if "workflow_sandbox" in getattr(w, "filename", "")
        or "imported after initial workflow load" in str(w.message)
    ]
    assert sandbox_warnings == [], f"unexpected Temporal sandbox warnings: {sandbox_warnings}"

    records = harness.ledger("run-wf-mcp-truth").records()
    notifications = [
        r.payload
        for r in records
        if r.kind == "note" and r.payload.get("event") == "notification"
    ]
    mcp_notes = [n["message"] for n in notifications if "MCP is" in n.get("message", "")]
    assert mcp_notes == [
        "run run-wf-mcp-truth: MCP is attached — servers: docs, flaky_corp, worker_srv"
    ]

    # And because `flaky_corp` failed its handshake on Task 1's session, the ledger explicitly records `session.mcp_degraded`!
    degraded = [
        r.payload for r in records if r.kind == "note" and r.payload.get("event") == MCP_DEGRADED_EVENT
    ]
    assert len(degraded) >= 1
    assert degraded[0]["dropped_servers"] == ["flaky_corp"]
    assert degraded[0]["attached_servers"] == ["docs"]
