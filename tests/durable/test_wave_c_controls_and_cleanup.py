"""Wave C regression tests: immediate TaskWorkflow cancel, _heartbeat_async thread safety,
worker-owned sidecar cleanup, and GUI PATH / Playwright cache enrichment."""
from __future__ import annotations

import asyncio
import os
import warnings
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

pytest.importorskip("temporalio", reason="the `durable` extra (temporalio) is not installed")
pytest.importorskip("langgraph", reason="the `durable` extra (langgraph) is not installed")

from codna.browser_tool import (  # noqa: E402
    browser_child_env,
    enrich_developer_path,
    resolve_playwright_browsers_path,
)
from codna.durable.activity_support import (  # noqa: E402
    AbortHookRegistry,
    bind_activity_cancellation,
    default_heartbeat,
    register_abort_hook,
)
from codna.durable.config import load_durable_config  # noqa: E402
from codna.durable.ledger import RunLedger  # noqa: E402
from codna.durable.parent_guard import ensure_worker_sidecar, stop_worker_owned_sidecar  # noqa: E402
from codna.durable.run_api_support import abort_active_run_session  # noqa: E402
from codna.durable.worker import WorkerSettings  # noqa: E402
from codna.durable.workflows import TaskWorkflow  # noqa: E402
from tests.durable import fakes  # noqa: E402
from tests.durable.test_task_workflow_time_skipping import (  # noqa: E402
    RUN_TIMEOUT,
    TASK_QUEUE,
    _spec,
    _with_worker,
)


def test_default_heartbeat_from_worker_thread_never_emits_unawaited_coroutine_warning() -> None:
    """Calling `default_heartbeat` from a worker thread inside an async activity never creates an unawaited coroutine."""
    import concurrent.futures
    import temporalio.activity

    heartbeat_called = 0

    async def fake_heartbeat_coro(_payload: dict[str, Any]) -> None:
        nonlocal heartbeat_called
        heartbeat_called += 1

    fake_info = MagicMock()
    fake_info.is_async = True

    async def run_test() -> None:
        loop = asyncio.get_running_loop()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            orig_in_activity = temporalio.activity.in_activity
            orig_info = temporalio.activity.info
            orig_heartbeat = temporalio.activity.heartbeat
            try:
                temporalio.activity.in_activity = lambda: True  # type: ignore[assignment]
                temporalio.activity.info = lambda: fake_info  # type: ignore[assignment]
                temporalio.activity.heartbeat = lambda payload: fake_heartbeat_coro(payload)  # type: ignore[assignment]

                # Worker thread has NO running event loop -> `default_heartbeat` skips cleanly without creating coroutine!
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    await loop.run_in_executor(pool, default_heartbeat, {"phase": "implement", "seq": 1})
            finally:
                temporalio.activity.in_activity = orig_in_activity  # type: ignore[assignment]
                temporalio.activity.info = orig_info  # type: ignore[assignment]
                temporalio.activity.heartbeat = orig_heartbeat  # type: ignore[assignment]

        runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        assert runtime_warnings == []
        assert heartbeat_called == 0

    asyncio.run(run_test())


def test_default_heartbeat_handles_real_temporal_info_without_is_async_attribute() -> None:
    """`temporalio.activity.Info` in temporalio 1.x has no `.is_async` attribute; `default_heartbeat` must never raise AttributeError."""
    import concurrent.futures
    import temporalio.activity
    from temporalio.testing import ActivityEnvironment

    real_info = ActivityEnvironment().info
    assert not hasattr(real_info, "is_async")

    heartbeat_called = 0

    async def fake_heartbeat_coro(_payload: dict[str, Any]) -> None:
        nonlocal heartbeat_called
        heartbeat_called += 1

    class _FakeCancelledEvent:
        async_event = object()

    class _FakeContext:
        cancelled_event = _FakeCancelledEvent()

    async def run_test() -> None:
        loop = asyncio.get_running_loop()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            orig_in_activity = temporalio.activity.in_activity
            orig_info = temporalio.activity.info
            orig_heartbeat = temporalio.activity.heartbeat
            orig_current = temporalio.activity._Context.current
            try:
                temporalio.activity.in_activity = lambda: True  # type: ignore[assignment]
                temporalio.activity.info = lambda: real_info  # type: ignore[assignment]
                temporalio.activity.heartbeat = lambda payload: fake_heartbeat_coro(payload)  # type: ignore[assignment]
                temporalio.activity._Context.current = staticmethod(lambda: _FakeContext())  # type: ignore[assignment]

                # 1. Worker thread via `bind_activity_cancellation` short-circuits immediately:
                worker_ctx = bind_activity_cancellation(cancelled=lambda: False)
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    await loop.run_in_executor(
                        pool, worker_ctx.run, default_heartbeat, {"phase": "plan", "seq": 1}
                    )
                    # 2. Direct worker thread without `bind_activity_cancellation` also detects async context via `cancelled_event.async_event`:
                    await loop.run_in_executor(pool, default_heartbeat, {"phase": "plan", "seq": 2})
            finally:
                temporalio.activity.in_activity = orig_in_activity  # type: ignore[assignment]
                temporalio.activity.info = orig_info  # type: ignore[assignment]
                temporalio.activity.heartbeat = orig_heartbeat  # type: ignore[assignment]
                temporalio.activity._Context.current = orig_current  # type: ignore[assignment]

        runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        assert runtime_warnings == []
        assert heartbeat_called == 0

    asyncio.run(run_test())


def test_bind_activity_cancellation_invokes_registered_abort_hooks() -> None:
    aborted: list[str] = []
    registry = AbortHookRegistry()
    ctx = bind_activity_cancellation(cancelled=lambda: registry.is_cancelled, registry=registry)
    ctx.run(register_abort_hook, lambda: aborted.append("session-1"))
    registry.trigger()
    assert aborted == ["session-1"]

    # Hooks registered AFTER `trigger()` fire immediately instead of being missed in a race.
    ctx.run(register_abort_hook, lambda: aborted.append("session-late"))
    assert aborted == ["session-1", "session-late"]


def test_abort_active_run_session_posts_abort_for_unfinished_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    config = load_durable_config(env={"HOME": str(tmp_path)})
    ledger = RunLedger.for_run(config.paths, "run-cancel-1")
    ledger.append(
        kind="run.started",
        payload={"repo_dir": str(tmp_path), "identity": {"actor": "angel"}},
    )
    ledger.append(
        kind="turn.started",
        task_id="task-1",
        payload={"session_id": "sess_live_99", "turn_id": "turn_1", "turn_key": "run-cancel-1:task-1:1"},
    )

    aborted_calls: list[tuple[str, str, str | None]] = []

    class FakeClient:
        def __init__(
            self,
            base_url: str,
            *,
            auth_token: str | None = None,
            owner: str | None = None,
            request_timeout_s: float = 2.0,
        ) -> None:
            self.owner = owner or ""
            self.auth_token = auth_token

        def abort(self, session_id: str) -> dict[str, Any]:
            aborted_calls.append((session_id, self.owner, self.auth_token))
            return {"aborted": True}

        def close(self) -> None:
            pass

    monkeypatch.setattr("codna.durable.sidecar_client.SidecarClient", FakeClient)
    assert abort_active_run_session(config, "run-cancel-1", sidecar_token=lambda: "configured-tok") is True
    assert aborted_calls == [("sess_live_99", "codna-run-run-cancel-1", "configured-tok")]

    # Once `turn.finished` is recorded, no duplicate abort is sent.
    ledger.append(
        kind="turn.finished",
        task_id="task-1",
        payload={"session_id": "sess_live_99", "turn_id": "turn_1", "turn_key": "run-cancel-1:task-1:1"},
    )
    aborted_calls.clear()
    assert abort_active_run_session(config, "run-cancel-1", sidecar_token="configured-tok") is False
    assert aborted_calls == []


def test_worker_sidecar_passes_parent_guard_and_reaps_only_spawned_pid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = WorkerSettings(
        address="127.0.0.1:7233",
        namespace="default",
        task_queue="codna.agent.test",
        engine="langgraph",
        build_id="codna-0.2.114-g1",
        runs_root=tmp_path,
        sidecar_url="http://127.0.0.1:43100",
        guard_parent=True,
        guard_parent_pid=os.getpid(),
    )

    calls: list[bool] = []
    monkeypatch.setattr("codna.agent_core_runtime.inspect_agent_core_runtime", lambda: {"healthy": False})

    def fake_ensure(*, guard_parent: bool = False) -> Any:
        calls.append(guard_parent)
        ep = MagicMock()
        ep.url = "http://127.0.0.1:43123"
        ep.pid = 999991
        return ep

    monkeypatch.setattr("codna.agent_core_runtime.ensure_agent_core_running", fake_ensure)
    url, owned_pid = ensure_worker_sidecar(settings)
    assert url == "http://127.0.0.1:43123"
    assert owned_pid == 999991
    assert calls == [True]

    terminated: list[int] = []
    monkeypatch.setattr("codna.agent_core_runtime.stop_agent_core_runtime", lambda: None)
    monkeypatch.setattr(
        "codna.runtime.processes.terminate_pid",
        lambda pid, grace_timeout_s=2.0, force_timeout_s=2.0: terminated.append(pid),
    )
    stop_worker_owned_sidecar(owned_pid)
    assert terminated == [999991]

    # Pre-existing sidecar (`pre_existing_pid == endpoint.pid`) returns owned_pid=None so external sidecars survive.
    monkeypatch.setattr(
        "codna.agent_core_runtime.inspect_agent_core_runtime",
        lambda: {"healthy": True, "health_build_matches": True, "listener": {"pid": 888881}},
    )

    def fake_reused(*, guard_parent: bool = False) -> Any:
        ep = MagicMock()
        ep.url = "http://127.0.0.1:43123"
        ep.pid = 888881
        return ep

    monkeypatch.setattr("codna.agent_core_runtime.ensure_agent_core_running", fake_reused)
    _, reused_pid = ensure_worker_sidecar(settings)
    assert reused_pid is None


def test_gui_path_enrichment_and_playwright_cache_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "user-home"
    nvm_old = fake_home / ".nvm" / "versions" / "node" / "v20.11.0" / "bin"
    nvm_new = fake_home / ".nvm" / "versions" / "node" / "v22.14.0" / "bin"
    volta_bin = fake_home / ".volta" / "bin"
    local_bin = fake_home / ".local" / "bin"
    for directory in (nvm_old, nvm_new, volta_bin, local_bin):
        directory.mkdir(parents=True)

    enriched = enrich_developer_path("/usr/bin:/bin", home=str(fake_home))
    parts = enriched.split(os.pathsep)
    assert parts[:2] == ["/usr/bin", "/bin"]
    assert str(volta_bin) in parts
    assert str(nvm_new) in parts
    assert str(nvm_old) in parts
    assert parts.index(str(nvm_new)) < parts.index(str(nvm_old))
    assert str(local_bin) in parts

    isolated_home = tmp_path / "isolated-home"
    isolated_home.mkdir()
    if os.uname().sysname.lower() == "darwin":
        pw_cache = fake_home / "Library" / "Caches" / "ms-playwright"
    else:
        pw_cache = fake_home / ".cache" / "ms-playwright"
    (pw_cache / "chromium-1169").mkdir(parents=True)

    monkeypatch.setenv("HOME", str(isolated_home))
    monkeypatch.setattr("codna.browser_tool._real_user_home", lambda: str(fake_home))
    resolved = resolve_playwright_browsers_path({"HOME": str(isolated_home)})
    assert resolved == str(pw_cache)

    child_env = browser_child_env({"PATH": "/usr/bin", "HOME": str(isolated_home)})
    assert child_env["PLAYWRIGHT_BROWSERS_PATH"] == str(pw_cache)


def test_checkpoint_changes_preserves_counts_on_renamed_files(tmp_path: Path) -> None:
    from codna.durable.activity_support import checkpoint_changes

    repo = fakes.make_repo(tmp_path / "rename-repo")
    old_file = repo / "old_name.py"
    base_lines = [f"line_{idx} = {idx}\n" for idx in range(1, 11)]
    old_file.write_text("".join(base_lines), encoding="utf-8")
    fakes.git(repo, "add", "old_name.py")
    fakes.git(repo, "commit", "-m", "add old_name")

    new_file = repo / "new_name.py"
    old_file.rename(new_file)
    updated_lines = list(base_lines)
    updated_lines[1] = "line_2 = 202\n"
    updated_lines.append("line_11 = 11\n")
    new_file.write_text("".join(updated_lines), encoding="utf-8")
    fakes.git(repo, "add", "-A")
    fakes.git(repo, "commit", "-m", "rename with edits")
    sha = fakes.git(repo, "rev-parse", "HEAD").strip()

    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    harness = fakes.build_harness(repo, runs_root)
    changes = checkpoint_changes(harness.runtime, str(repo), sha)
    assert changes == [
        {
            "path": "new_name.py",
            "from_path": "old_name.py",
            "op": "rename",
            "additions": 2,
            "deletions": 1,
        }
    ]


def test_langgraph_task_workflow_cancels_immediately_without_running_retries(tmp_path: Path) -> None:
    """Signalling `stop` during turn 1 halts `TaskWorkflow` (`langgraph`) immediately without retry loops."""
    repo = fakes.make_repo(tmp_path / "repo")
    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    harness = fakes.build_harness(repo, runs_root, measure_overlap=True, turn_hold_s=1.5)
    # Without immediate cancel short-circuit, 3 failing verifications would run 3 full implement+verify retries.
    harness.verify_outcomes = [
        fakes.FakeVerify(passed=False, returncode=1, stderr="fail 1"),
        fakes.FakeVerify(passed=False, returncode=1, stderr="fail 2"),
        fakes.FakeVerify(passed=False, returncode=1, stderr="fail 3"),
    ]

    spec = _spec(
        run_id="run-wavec-cancel",
        repo_dir=str(repo),
        engine="langgraph",
        max_attempts=3,
    )

    async def scenario(client: Any) -> Any:
        handle = await client.start_workflow(
            TaskWorkflow.run,
            spec,
            id="wf-wavec-cancel",
            task_queue=TASK_QUEUE,
            run_timeout=RUN_TIMEOUT,
        )
        # Wait until `plan` or `implement` turn 1 has started on the sidecar, then send `stop` immediately.
        deadline = asyncio.get_running_loop().time() + 15.0
        while len(harness.sidecar.turns) < 1 and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.05)
        assert len(harness.sidecar.turns) >= 1

        await handle.signal(TaskWorkflow.stop)
        return await asyncio.wait_for(handle.result(), timeout=15.0)

    outcome = asyncio.run(_with_worker("langgraph", scenario))
    final_outcome = outcome.outcome if hasattr(outcome, "outcome") else outcome.state["outcome"]
    assert final_outcome == "stopped"
    # Must halt immediately without executing 3 retry loops (at most plan + implement #1 = <= 2 turns total).
    assert len(harness.sidecar.turns) <= 2
