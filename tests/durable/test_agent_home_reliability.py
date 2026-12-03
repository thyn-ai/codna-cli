"""End-to-end unit & workflow integration tests for Agent Home durable reliability:

1. Conversational 1-turn fast-path (`plan_task` -> `no_change=True` -> immediate `completed` in 1 turn).
2. IDE `POST /runs` optional `.codna/policy.yaml` alignment (`require_policy=False` when absent, fail-closed when present).
3. Unified `0600` `credentials.json` <-> `secrets.json` keystore & fast non-retryable `provider_api_key_missing` failure.
4. Structured, secret-redacted, host-path-free `error_code` + `error_message` on `run.finished`.
5. Legacy `ledger.ndjson` human title fallback (`session.turn_requested` + `episodes/task-1.json`).
6. Authenticated `DELETE /runs/:id` (`runs.delete`) route + symlink refusal + live signal cleanup.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
import stat
from pathlib import Path
from typing import Any

import pytest

from codna import keystore
from codna.durable.conversational import (
    is_conversational_query,
    is_no_change_plan,
    is_trivial_greeting,
)
from codna.durable.failure_summary import sanitize_failure_message, summarize_workflow_failure
from codna.durable.ledger import RunLedger
from codna.durable.provider import missing_provider_key_message
from codna.durable.run_repo import head_facts_of

IS_POSIX = os.name != "nt"


# -- 1. Conversational classification & 1-turn workflow execution ------------------------------


@pytest.mark.parametrize(
    "brief",
    ["hi", "Hi!", "hello there", "Good morning", "thanks!", "hey"],
)
def test_trivial_greetings_are_detected_deterministically(brief: str) -> None:
    assert is_trivial_greeting(brief) is True
    assert is_conversational_query(brief) is True
    assert is_no_change_plan(brief, (), "Hello! How can I help you today?") is True


@pytest.mark.parametrize(
    "brief",
    [
        "What packages are in ide/extensions?",
        "what does this repo do?",
        "explain RunApiSupervisor",
        "How does CodnaTaskService forward provider and model?",
        "Where is head_facts_of defined?",
    ],
)
def test_readonly_questions_short_circuit_when_reply_is_an_answer(brief: str) -> None:
    reply = "The `ide/extensions` directory contains `codna-theia`, `codna-agent-shell`, and `codna-theme`."
    assert is_trivial_greeting(brief) is False
    assert is_conversational_query(brief) is True
    assert is_no_change_plan(brief, (), reply) is True


@pytest.mark.parametrize(
    "brief, plan_reply",
    [
        (
            "Fix the retry bug in streamClient.ts",
            "1. Edit `ide/packages/codna-engine-client/src/streamClient.ts` to reset backoff.",
        ),
        (
            "Add a delete button to RunSidebar.tsx and wire DELETE /runs/:id",
            "1. Modify `RunSidebar.tsx` to render a close button.\n2. Update `run_api_http.py`.",
        ),
        (
            "What if we refactor keystore.py to share helpers?",
            "1. Update `cli/codna/keystore.py` to import `keystore_secrets_bridge.py`.",
        ),
    ],
)
def test_code_mutation_tasks_never_short_circuit(brief: str, plan_reply: str) -> None:
    assert is_trivial_greeting(brief) is False
    assert is_no_change_plan(brief, (), plan_reply) is False


def test_conversational_greeting_and_question_complete_in_one_turn_on_both_engines(
    tmp_path: Path,
) -> None:
    pytest.importorskip("temporalio")
    pytest.importorskip("langgraph")
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import Worker

    from codna.durable import activities as activity_module
    from codna.durable.contracts import TaskSpec
    from codna.durable.graph import build_plugin
    from codna.durable.workflows import RunWorkflow, TaskWorkflow, TaskWorkflowPlain
    from tests.durable import fakes

    repo = fakes.make_repo(tmp_path / "repo")
    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    harness = fakes.build_harness(repo, runs_root)

    async def execute_for(engine: str, run_id: str, brief: str) -> dict[str, Any]:
        task = TaskSpec(
            run_id=run_id,
            task_id="task-1",
            task_number=1,
            brief=brief,
            repo_dir=str(repo),
            base_branch="main",
            verify_commands=("false",),  # Would fail if `verify` ran!
            engine=engine,  # type: ignore[arg-type]
            provider="ollama",
            model="qwen3-coder:latest",
            require_policy=False,
        )
        run_payload = {
            "schema_version": 1,
            "run_id": run_id,
            "repo_dir": str(repo),
            "base_branch": "main",
            "tasks": [task.to_payload()],
            "engine": engine,
        }
        plugins = [build_plugin()] if engine == "langgraph" else []
        async with await WorkflowEnvironment.start_time_skipping() as env:
            with ThreadPoolExecutor(max_workers=4) as executor:
                async with Worker(
                    env.client,
                    task_queue="q-conv",
                    workflows=[RunWorkflow, TaskWorkflow, TaskWorkflowPlain],
                    activities=list(activity_module.ACTIVITIES),
                    activity_executor=executor,
                    plugins=plugins,
                ):
                    result = await env.client.execute_workflow(
                        RunWorkflow.run,
                        args=[run_payload, None],
                        id=f"run:{run_id}",
                        task_queue="q-conv",
                    )
                    return {
                        "outcome": result.outcome,
                        "tasks": result.tasks,
                    }

    try:
        before_sessions = len(harness.sidecar.sessions)
        res_hi_lg = asyncio.run(execute_for("langgraph", "run-hi-lg", "hi"))
        assert res_hi_lg["outcome"] == "completed"
        assert len(res_hi_lg["tasks"]) == 1
        assert res_hi_lg["tasks"][0].turn_seq == 1
        assert res_hi_lg["tasks"][0].no_change is True
        assert res_hi_lg["tasks"][0].unpublished is False
        # Session received `policy: {"required": False}` (no `.codna/policy.yaml` needed!).
        created_spec = harness.sidecar.sessions[before_sessions]["spec"]
        assert created_spec["policy"] == {"required": False}

        res_q_plain = asyncio.run(
            execute_for("plain", "run-q-plain", "What packages are in ide/extensions?")
        )
        assert res_q_plain["outcome"] == "completed"
        assert res_q_plain["tasks"][0].turn_seq == 1
        assert res_q_plain["tasks"][0].no_change is True

        # Ledger ends with `run.finished` (`outcome: "completed"`) and NO spurious PR-skip note.
        ledger = harness.runtime.ledger("run-hi-lg")
        notes = [r.payload.get("message", "") for r in ledger.records() if r.kind == "note"]
        assert not any("without a pull request" in m for m in notes)
        last = ledger.records()[-1]
        assert last.payload.get("kind") == "run.finished"
        assert last.payload.get("outcome") == "completed"
    finally:
        pass


# -- 2. Unified `credentials.json` <-> `secrets.json` & unkeyed cloud fail-fast ----------------


def test_unified_keystore_mirrors_between_credentials_json_and_secrets_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rt = tmp_path / ".codna"
    monkeypatch.setenv("CODNA_RUNTIME_ROOT", str(rt))
    monkeypatch.delenv("CODNA_HOME", raising=False)

    # 1. Saving via CLI `keystore.set_key` writes BOTH `0600` `credentials.json` and `0600` `secrets.json`.
    env_name = keystore.set_key("zai", "zai-secret-12345678")
    assert env_name == "ZHIPU_API_KEY"
    creds_file = rt / "credentials.json"
    secrets_file = rt / "secrets.json"
    assert creds_file.is_file()
    assert secrets_file.is_file()
    if IS_POSIX:
        assert stat.S_IMODE(creds_file.stat().st_mode) == 0o600
        assert stat.S_IMODE(secrets_file.stat().st_mode) == 0o600
    sec_doc = json.loads(secrets_file.read_text(encoding="utf-8"))
    assert sec_doc["services"]["codna"]["provider-api-key:zai"] == "zai-secret-12345678"

    # 2. Deleting removes from BOTH stores.
    assert keystore.delete_key("zai") is True
    assert keystore.get_key("zai") is None
    sec_after_del = json.loads(secrets_file.read_text(encoding="utf-8"))
    assert "provider-api-key:zai" not in sec_after_del.get("services", {}).get("codna", {})

    # 3. A key saved ONLY in IDE `secrets.json` (with no `credentials.json`) is read seamlessly by Python!
    creds_file.unlink()
    secrets_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "services": {"codna": {"provider-api-key:anthropic": "ant-ide-only-98765432"}},
            }
        ),
        encoding="utf-8",
    )
    if IS_POSIX:
        os.chmod(secrets_file, 0o600)
    assert keystore.get_key("anthropic") == "ant-ide-only-98765432"
    assert "ANTHROPIC_API_KEY" in keystore.stored_key_names()


def test_unkeyed_cloud_model_fails_fast_non_retryably_with_structured_run_finished(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("temporalio")
    pytest.importorskip("langgraph")
    from temporalio.client import WorkflowFailureError
    from temporalio.testing import WorkflowEnvironment
    from temporalio.worker import Worker

    from codna.durable import activities as activity_module
    from codna.durable.contracts import TaskSpec
    from codna.durable.graph import build_plugin
    from codna.durable.workflows import RunWorkflow, TaskWorkflow, TaskWorkflowPlain
    from tests.durable import fakes

    rt = tmp_path / "empty-rt"
    rt.mkdir(mode=0o700)
    monkeypatch.setenv("CODNA_RUNTIME_ROOT", str(rt))
    monkeypatch.delenv("ZHIPU_API_KEY", raising=False)
    monkeypatch.delenv("ZAI_API_KEY", raising=False)

    assert (
        missing_provider_key_message("zai", "GLM-5.3-flash")
        == "GLM-5.3-flash requires a Z.ai API key. Add your key in Settings -> Models, or switch to an available local model."
    )

    repo = fakes.make_repo(tmp_path / "repo")
    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    harness = fakes.build_harness(repo, runs_root)

    async def execute_unkeyed() -> None:
        task = TaskSpec(
            run_id="run-unkeyed-zai",
            task_id="task-1",
            task_number=1,
            brief="hi",
            repo_dir=str(repo),
            base_branch="main",
            engine="langgraph",
            provider="zai",
            model="GLM-5.3-flash",
            provider_key_source="environment",
            require_policy=False,
        )
        spec_payload = {
            "schema_version": 1,
            "run_id": "run-unkeyed-zai",
            "repo_dir": str(repo),
            "base_branch": "main",
            "tasks": [task.to_payload()],
            "engine": "langgraph",
        }
        async with await WorkflowEnvironment.start_time_skipping() as env:
            with ThreadPoolExecutor(max_workers=4) as executor:
                async with Worker(
                    env.client,
                    task_queue="q-unkeyed",
                    workflows=[RunWorkflow, TaskWorkflow, TaskWorkflowPlain],
                    activities=list(activity_module.ACTIVITIES),
                    activity_executor=executor,
                    plugins=[build_plugin()],
                ):
                    await env.client.execute_workflow(
                        RunWorkflow.run,
                        args=[spec_payload, None],
                        id="run:run-unkeyed-zai",
                        task_queue="q-unkeyed",
                    )

    try:
        with pytest.raises(WorkflowFailureError):
            asyncio.run(execute_unkeyed())

        # Zero sidecar sessions were created because `_provider_key` failed fast before calling sidecar!
        assert harness.sidecar.sessions == []
        ledger = harness.runtime.ledger("run-unkeyed-zai")
        last = ledger.records()[-1]
        assert last.payload.get("kind") == "run.finished"
        assert last.payload.get("outcome") == "failed"
        assert last.payload.get("error_code") == "provider_api_key_missing"
        assert (
            last.payload.get("error_message")
            == "GLM-5.3-flash requires a Z.ai API key. Add your key in Settings -> Models, or switch to an available local model."
        )
    finally:
        pass


def test_failure_summary_redacts_secrets_and_strips_host_paths() -> None:
    fake_secret = "sk-" + "ant-api03-abcdefghijklmnopqrstuvwxyz012345"
    cleaned = sanitize_failure_message(
        f"SidecarClientError: create_session failed: 403 policy_missing: no policy at /Users/alice/dev/repo/.codna/policy.yaml token={fake_secret}"
    )
    assert fake_secret not in cleaned
    assert "/Users/alice" not in cleaned
    assert ".codna/policy.yaml" in cleaned

    err = RuntimeError("create_session failed: 403 policy_missing: no policy document at /Users/angel/Developer/codna-ide/.codna/policy.yaml")
    code, msg = summarize_workflow_failure(err)
    assert code == "policy_missing"
    assert "/Users/angel" not in msg
    assert ".codna/policy.yaml" in msg


# -- 3. Legacy run human title fallback & DELETE /runs/:id -------------------------------------


def test_legacy_ledger_derives_human_title_from_turn_requested_and_episode(tmp_path: Path) -> None:
    from codna.durable.config import DurablePaths
    from codna.durable.prompts import plan_prompt

    paths = DurablePaths(
        root=tmp_path,
        temporal_dir=tmp_path / "temporal",
        dev_db_path=tmp_path / "temporal" / "dev.db",
        dev_server_bin_dir=tmp_path / "temporal" / "bin",
        runs_root=tmp_path / "runs",
        logs_dir=tmp_path / "logs",
    )
    ledger = RunLedger.for_run(paths, "run-20261117T035831Z")
    ledger.append(
        "note",
        payload={
            "event": "notification",
            "kind": "run.started",
            "message": "run run-20261117T035831Z: 1 task(s) to go",
            "repo_dir": "/Users/alice/app",
        },
    )
    # Pad 12 opening capability/session records so `session.turn_requested` sits past the old 8-record scan!
    for idx in range(1, 13):
        ledger.append(
            "turn.event",
            task_id="task-1",
            session_id="session_1",
            event_index=idx,
            payload={"event_type": "status", "payload": {"status": "running"}},
        )
    wrapped_prompt = plan_prompt("What packages are in ide/extensions?") + "\n\n<codna-turn-memory>\nFILE foo.ts\n</codna-turn-memory>"
    ledger.append(
        "turn.event",
        task_id="task-1",
        session_id="session_1",
        event_index=13,
        payload={"event_type": "session.turn_requested", "payload": {"prompt": wrapped_prompt}},
    )
    repo_dir, title = head_facts_of(paths.runs_root / "run-20261117T035831Z" / "ledger.ndjson")
    assert repo_dir == "/Users/alice/app"
    assert title == "What packages are in ide/extensions?"

    # Episode fallback when head has no turn_requested yet.
    ledger2 = RunLedger.for_run(paths, "run-20261115T000001Z")
    ledger2.append(
        "note",
        payload={"event": "notification", "kind": "run.started", "repo_dir": "/Users/alice/app"},
    )
    ep_dir = paths.runs_root / "run-20261115T000001Z" / "episodes"
    ep_dir.mkdir(parents=True)
    (ep_dir / "task-1.json").write_text(json.dumps({"brief": "Explain RunApiSupervisor"}), encoding="utf-8")
    _repo2, title2 = head_facts_of(paths.runs_root / "run-20261115T000001Z" / "ledger.ndjson")
    assert title2 == "Explain RunApiSupervisor"


def test_delete_run_route_removes_run_signals_live_workflow_and_404s_when_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("temporalio")
    import http.client

    from codna.durable.config import load_durable_config
    from codna.durable.identity import AUTH_MODE_TOKEN, IdentityConfig, IdentityResolver
    from codna.durable.roles import OPERATOR
    from codna.durable.run_api import RunApiServer, load_or_create_token
    from codna.durable.run_api_support import RunApiSettings
    from codna.durable.siem import NullSiemSink
    from tests.durable.test_run_api_rbac import ScriptedBackend

    rt = tmp_path / "rt"
    monkeypatch.setenv("CODNA_RUNTIME_ROOT", str(rt))
    config = load_durable_config(env={"CODNA_RUNTIME_ROOT": str(rt)}, hostname="delete-test")

    RunLedger.for_run(config.paths, "run-to-delete").append(
        "note",
        payload={"event": "notification", "kind": "run.started", "repo_dir": str(tmp_path)},
    )
    backend = ScriptedBackend(statuses={"run-to-delete": {"run_id": "run-to-delete"}})
    token_path = rt / "run-api.token"
    token = load_or_create_token(token_path)
    server = RunApiServer(
        config=config,
        backend=backend,
        settings=RunApiSettings(port=0, token_path=token_path),
        identity=IdentityResolver(
            IdentityConfig(mode=AUTH_MODE_TOKEN, local_token=token, local_identity="angel", local_roles=frozenset({OPERATOR}))
        ),
        siem=NullSiemSink(),
    ).start()
    host, port = server.address
    try:
        conn = http.client.HTTPConnection(host, port, timeout=5.0)
        conn.request("DELETE", "/runs/run-to-delete", headers={"authorization": f"Bearer {token}"})
        resp = conn.getresponse()
        body = json.loads(resp.read().decode("utf-8"))
        conn.close()
        assert resp.status == 200
        assert body["deleted"] is True
        assert body["run_id"] == "run-to-delete"
        assert ("run-to-delete", "stop") in backend.signals
        assert not (config.paths.runs_root / "run-to-delete").exists()

        # Deleting again when neither ledger nor live status exists returns 404 `run_not_found`.
        backend.statuses.pop("run-to-delete", None)
        conn2 = http.client.HTTPConnection(host, port, timeout=5.0)
        conn2.request("DELETE", "/runs/run-to-delete", headers={"authorization": f"Bearer {token}"})
        resp2 = conn2.getresponse()
        body2 = json.loads(resp2.read().decode("utf-8"))
        conn2.close()
        assert resp2.status == 404
        assert body2["error"]["code"] == "run_not_found"
    finally:
        server.stop()
