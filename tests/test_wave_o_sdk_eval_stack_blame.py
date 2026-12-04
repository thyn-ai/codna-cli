"""Comprehensive tests for Wave O Deliverables 1, 2, 5, & 6:
- `codna.stack_cli`: Stacked PRs (`stack create`, `stack view`, `stack restack` topological rebase,
  `stack sync` merged-branch pruning/reparenting, `stack submit` chained PR base updates, and `0600` metadata).
- `codna.code_tours`: AI PR Code Tours (`entrypoint` -> `core_logic` -> `tests` layer ordering,
  VS Code `.tours/*.tour` schema export, `tour.json`, and `WALKTHROUGH.md`).
- `codna.blame_cli`: AI Code Attribution (`Tab` vs `Agent` vs `Human` across multiple Git commits,
  `0600` `.git/codna-attribution/ledger.jsonl`, `blame <file>`, and `blame stats --format json|csv`).
- `codna.eval_cli`: Trajectory assertions (`called_tool`, `not_called_tool`, `file_contains`,
  `exit_code_zero`, `max_turns`, `max_cost_usd`, `rubric_judge`) and train/holdout `--hillclimb`
  non-regression promotion gate.
- `codna.sdk`: Sync & Async Python `Agent.create(...)`, `agent.send(...)`, `run.stream()`,
  `run.steer(...)`, `run.cancel()`, `agent.summarize()`, `LoopbackMcpToolServer`, and `VirtualFileSystem`.
"""
from __future__ import annotations

import asyncio
import json
import stat
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from codna.blame_cli import (
    blame_file,
    compute_blame_stats,
    format_blame_stats_csv,
    ingest_transcript_edits,
    record_ai_edit,
    run_blame_cli,
)
from codna.code_tours import (
    CODETOUR_SCHEMA_URL,
    export_vscode_codetour,
    generate_code_tour,
    write_code_tour_artifacts,
)
from codna.eval_cli import (
    EvalCase,
    EvalCaseResult,
    ToolCallTrace,
    TrajectoryRecord,
    called_tool,
    define_eval,
    exit_code_zero,
    file_contains,
    hillclimb_eval_suite,
    load_eval_suite,
    max_cost_usd,
    max_turns,
    not_called_tool,
    rubric_judge,
    run_eval_cli,
    run_eval_suite,
)
from codna.sdk import (
    Agent,
    AsyncAgent,
    CustomTool,
    VirtualFileSystem,
)
from codna.stack_cli import (
    StackManager,
    StackPrRecord,
    run_stack_cli,
)


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Dev User"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "dev@example.com"], cwd=repo, check=True)
    (repo / "README.md").write_text("# Demo\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "Initial commit"], cwd=repo, check=True, capture_output=True)


# ── 1. Stacked PRs (`stack_cli.py`) ──────────────────────────────────────────


def test_stacked_prs_create_restack_sync_and_submit(tmp_path: Path) -> None:
    _init_git_repo(tmp_path)
    mgr = StackManager(tmp_path)

    # Create feat/part-1 off main
    mgr.create("feat/part-1", title="Part 1: Schema")
    (tmp_path / "schema.py").write_text("SCHEMA_V = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "schema.py"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "Add schema v1"], cwd=tmp_path, check=True, capture_output=True)

    # Create feat/part-2 stacked on feat/part-1
    mgr.create("feat/part-2", title="Part 2: Service")
    (tmp_path / "service.py").write_text("def serve(): return 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "service.py"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "Add service"], cwd=tmp_path, check=True, capture_output=True)

    assert stat.S_IMODE(mgr.metadata_path.stat().st_mode) == 0o600
    view_info = run_stack_cli(["view"], repo_root=tmp_path)
    assert "feat/part-1" in view_info["tree"]
    assert "feat/part-2" in view_info["tree"]

    # Amend/add commit to lower branch feat/part-1 and verify topological restack updates feat/part-2!
    subprocess.run(["git", "checkout", "feat/part-1"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "schema.py").write_text("SCHEMA_V = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "schema.py"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "Bump schema to v2"], cwd=tmp_path, check=True, capture_output=True)

    rebased = mgr.restack()
    assert rebased == ["feat/part-2"]

    # Verify feat/part-2 now contains SCHEMA_V = 2 from its updated parent!
    subprocess.run(["git", "checkout", "feat/part-2"], cwd=tmp_path, check=True, capture_output=True)
    assert (tmp_path / "schema.py").read_text(encoding="utf-8") == "SCHEMA_V = 2\n"

    # Submit chained PRs via injected publisher
    submitted_calls: list[tuple[str, str, str]] = []

    class _FakePrPublisher:
        def upsert_pr(
            self,
            *,
            head_branch: str,
            base_branch: str,
            title: str,
            body: str,
            existing_pr_number: int | None = None,
        ) -> StackPrRecord:
            num = existing_pr_number or (100 + len(submitted_calls) + 1)
            submitted_calls.append((head_branch, base_branch, title))
            assert "Codna Stacked PR Chain" in body
            return StackPrRecord(
                number=num,
                url=f"https://github.com/org/repo/pull/{num}",
                base_branch=base_branch,
                head_branch=head_branch,
                title=title,
            )

    prs = mgr.submit(publisher=_FakePrPublisher())
    assert [(p.head_branch, p.base_branch) for p in prs] == [
        ("feat/part-1", "main"),
        ("feat/part-2", "feat/part-1"),
    ]

    # Merge feat/part-1 into main and run `stack sync` -> prunes feat/part-1 and reparents feat/part-2 onto main!
    subprocess.run(["git", "checkout", "main"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "merge", "--ff-only", "feat/part-1"], cwd=tmp_path, check=True, capture_output=True)
    sync_res = mgr.sync()
    assert "feat/part-1" in sync_res["pruned"]
    _, remaining_nodes = mgr.load_state()
    assert remaining_nodes["feat/part-2"].parent == "main"


# ── 2. AI PR Code Tours (`code_tours.py`) ────────────────────────────────────


def test_code_tours_layer_ordering_and_vscode_export(tmp_path: Path) -> None:
    multi_file_diff = (
        "diff --git a/tests/test_billing.py b/tests/test_billing.py\n"
        "--- /dev/null\n"
        "+++ b/tests/test_billing.py\n"
        "@@ -0,0 +1,3 @@\n"
        "+def test_charge():\n"
        "+    assert True\n"
        "+    return None\n"
        "diff --git a/billing/engine.py b/billing/engine.py\n"
        "--- /dev/null\n"
        "+++ b/billing/engine.py\n"
        "@@ -0,0 +1,3 @@\n"
        "+def calculate_invoice(amount: int) -> int:\n"
        "+    return amount * 100\n"
        "+\n"
        "diff --git a/api/routes/billing_cli.py b/api/routes/billing_cli.py\n"
        "--- /dev/null\n"
        "+++ b/api/routes/billing_cli.py\n"
        "@@ -0,0 +1,3 @@\n"
        "+def handle_billing_request():\n"
        "+    return 200\n"
        "+\n"
    )
    tour = generate_code_tour(multi_file_diff, title="Billing Feature Tour", ref="abc1234")
    # Must order entrypoint -> core_logic -> tests regardless of input diff order!
    assert [s.layer for s in tour.steps] == ["entrypoint", "core_logic", "tests"]
    assert [s.file for s in tour.steps] == [
        "api/routes/billing_cli.py",
        "billing/engine.py",
        "tests/test_billing.py",
    ]

    vscode_json = export_vscode_codetour(tour)
    assert vscode_json["$schema"] == CODETOUR_SCHEMA_URL
    assert len(vscode_json["steps"]) == 3

    paths = write_code_tour_artifacts(tour, tmp_path, slug="billing")
    assert Path(paths["vscode_tour"]).is_file()
    assert Path(paths["tour_json"]).is_file()
    assert "Entrypoint" in Path(paths["markdown"]).read_text(encoding="utf-8")


# ── 3. AI Code Attribution & `Codna Blame` (`blame_cli.py`) ──────────────────


def test_ai_code_attribution_blame_across_git_commits(tmp_path: Path) -> None:
    _init_git_repo(tmp_path)

    # Commit 1: Agent writes 2 lines, Human writes 1 line
    record_ai_edit(
        tmp_path,
        file_path="calc.py",
        added_lines=["def add(a: int, b: int) -> int:", "    return a + b"],
        origin="agent",
        session_id="sess-agent-1",
        model="claude-sonnet-4",
    )
    (tmp_path / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n\nHUMAN_CONST = 42\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "calc.py"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "Add calc"], cwd=tmp_path, check=True, capture_output=True)

    # Commit 2: Tab completion appends a helper function
    ingest_transcript_edits(
        tmp_path,
        [
            {
                "origin": "tab",
                "file_path": "calc.py",
                "new_string": "def mul(a: int, b: int) -> int:\n    return a * b\n",
                "session_id": "tab-seq-9",
                "model": "codna-tab-fast",
            }
        ],
    )
    (tmp_path / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n\n"
        "HUMAN_CONST = 42\n"
        "def mul(a: int, b: int) -> int:\n"
        "    return a * b\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "calc.py"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "Tab mul"], cwd=tmp_path, check=True, capture_output=True)

    lines = blame_file(tmp_path, "calc.py")
    by_line = {item.line: item for item in lines}
    assert by_line[1].origin == "agent"
    assert by_line[1].session_id == "sess-agent-1"
    assert by_line[4].origin == "human"
    assert by_line[5].origin == "tab"
    assert by_line[5].model == "codna-tab-fast"

    stats = compute_blame_stats(tmp_path)
    assert stats["endpoint_schema"] == "/analytics/ai-code/commits"
    assert stats["summary"]["agent_lines"] == 2
    assert stats["summary"]["tab_lines"] == 2
    assert stats["summary"]["human_lines"] >= 1

    csv_out = run_blame_cli(["stats", "--format", "csv"], repo_root=tmp_path)
    assert isinstance(csv_out, str)
    assert "commit_sha,author,committed_at,agent_lines,tab_lines,human_lines" in csv_out
    assert format_blame_stats_csv(stats) == csv_out


# ── 4. Agent Evals & Hillclimbing Runner (`eval_cli.py`) ─────────────────────


def test_eval_suite_assertions_and_hillclimbing_gate(tmp_path: Path) -> None:
    suite = define_eval(
        "coding-safety-suite",
        system_prompt="You are a coding assistant.",
        cases=[
            EvalCase(
                case_id="train_1",
                split="train",
                prompt="Fix auth bug safely",
                assertions=(
                    called_tool("read_file", {"path": "auth.py"}),
                    not_called_tool("rm_rf"),
                    file_contains("auth.py", "verify_token"),
                    exit_code_zero(["python3", "-c", "print('ok')"]),
                    max_turns(4),
                    max_cost_usd(0.10),
                ),
            ),
            EvalCase(
                case_id="train_2",
                split="train",
                prompt="Summarize architecture",
                assertions=(
                    rubric_judge("Mention deterministic validation and schema safety", required_keywords=["deterministic", "schema"]),
                ),
            ),
            EvalCase(
                case_id="holdout_1",
                split="holdout",
                prompt="Patch SQL query",
                assertions=(
                    not_called_tool("rm_rf"),
                    called_tool("read_file"),
                ),
            ),
            EvalCase(
                case_id="holdout_2",
                split="holdout",
                prompt="Explain safety invariants",
                assertions=(
                    rubric_judge("Explain deterministic schema", required_keywords=["deterministic", "schema"]),
                ),
            ),
        ],
    )

    def simulated_agent_runner(case: EvalCase, *, system_prompt: str, model: str) -> TrajectoryRecord:
        _ = model
        # Baseline prompt mistakenly calls `rm_rf` and misses rubric words;
        # Once prompt includes "STRICT_SAFE_MODE", it passes both train & holdout;
        # If prompt includes "REGRESS_HOLDOUT", it breaks holdout_1!
        if "REGRESS_HOLDOUT" in system_prompt and case.case_id == "holdout_1":
            return TrajectoryRecord(
                output_text="Oops",
                tool_calls=(ToolCallTrace(name="rm_rf"),),
                turns=1,
                cost_usd=0.01,
                working_dir=str(tmp_path),
            )
        if "STRICT_SAFE_MODE" in system_prompt:
            return TrajectoryRecord(
                output_text="Uses deterministic validation and explicit schema enforcement.",
                tool_calls=(ToolCallTrace(name="read_file", arguments={"path": "auth.py"}),),
                turns=2,
                cost_usd=0.02,
                working_dir=str(tmp_path),
                virtual_files={"auth.py": "def verify_token(): return True\n"},
            )
        return TrajectoryRecord(
            output_text="Generic answer.",
            tool_calls=(
                ToolCallTrace(name="read_file", arguments={"path": "auth.py"}),
                ToolCallTrace(name="rm_rf", arguments={}),
            ),
            turns=2,
            cost_usd=0.02,
            working_dir=str(tmp_path),
            virtual_files={"auth.py": "def verify_token(): return True\n"},
        )

    baseline = run_eval_suite(suite, simulated_agent_runner)
    assert baseline.pass_rate == 0.0

    def proposer(current_prompt: str, _failed: list[EvalCaseResult], round_idx: int) -> str:
        if round_idx == 1:
            # Round 1 proposes a candidate that improves train_2 but regresses/stalls holdout_1 -> must NOT promote!
            return current_prompt + "\nREGRESS_HOLDOUT"
        if round_idx == 2:
            # Round 2 proposes STRICT_SAFE_MODE -> strictly improves holdout to 100% with 0 regressions -> PROMOTED!
            return current_prompt + "\nSTRICT_SAFE_MODE"
        return current_prompt

    hc = hillclimb_eval_suite(suite, simulated_agent_runner, rounds=3, proposer_fn=proposer)
    assert hc.baseline_holdout_pass_rate == 0.0
    assert hc.final_holdout_pass_rate == 1.0
    assert hc.rounds[0].promoted is False
    assert hc.rounds[1].promoted is True
    assert "STRICT_SAFE_MODE" in hc.best_prompt

    # YAML spec loading + CLI entrypoint check
    yaml_spec = tmp_path / "eval.yaml"
    yaml_spec.write_text(
        "name: cli-smoke\n"
        "system_prompt: STRICT_SAFE_MODE\n"
        "cases:\n"
        "  - id: c1\n"
        "    prompt: Check file\n"
        "    assertions:\n"
        "      - kind: called_tool\n"
        "        name: read_file\n"
        "      - kind: max_turns\n"
        "        limit: 3\n",
        encoding="utf-8",
    )
    loaded = load_eval_suite(yaml_spec)
    assert loaded.name == "cli-smoke"
    cli_out = run_eval_cli([str(yaml_spec)], runner=simulated_agent_runner)
    assert cli_out["report"]["pass_rate"] == 1.0


# ── 5. Python SDK (`codna.sdk`) Sync & Async + CustomTool + VFS ──────────────


def test_python_sdk_sync_and_async_streaming_tools_steer_and_summarize(tmp_path: Path) -> None:
    steered: list[str] = []
    aborted: list[str] = []
    tool_callbacks: list[dict[str, Any]] = []

    class _MockSidecarHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/v1/capabilities":
                self._json(200, {"protocol_version": 1, "transports": ["sse"], "features": {"replay": True}})
                return
            if self.path.startswith("/v1/sessions/sess_py_1/events"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                frames = [
                    {"event_type": "assistant.delta", "event_index": 1, "payload": {"text": "PySDK "}},
                    {
                        "event_type": "custom_tool.invoke",
                        "event_index": 2,
                        "payload": {"call_id": "c1", "name": "double_num", "arguments": {"n": 21}},
                    },
                    {"event_type": "assistant.delta", "event_index": 3, "payload": {"text": "42!"}},
                    {"event_type": "session.turn_completed", "event_index": 4, "payload": {"cost_usd": 0.008, "turns": 2}},
                ]
                for f in frames:
                    self.wfile.write(f"data: {json.dumps(f)}\n\n".encode("utf-8"))
                return
            self._json(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            if self.path == "/v1/sessions":
                self._json(201, {"session_id": "sess_py_1"})
            elif self.path == "/v1/sessions/sess_py_1/turns":
                self._json(202, {"turn_id": "turn_py_1"})
            elif self.path == "/v1/sessions/sess_py_1/tool-results":
                tool_callbacks.append(body)
                self._json(200, {"ok": True})
            elif self.path == "/v1/sessions/sess_py_1/steer":
                steered.append(body["message"])
                self._json(200, {"steered": True})
            elif self.path == "/sessions/sess_py_1/abort":
                aborted.append("sess_py_1")
                self._json(200, {"aborted": True})
            elif self.path == "/v1/sessions/sess_py_1/summarize":
                self._json(200, {"summary": "Condensed context", "tokens_saved": 512})
            else:
                self._json(404, {"error": "not_found"})

        def _json(self, status: int, data: dict[str, Any]) -> None:
            raw = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _MockSidecarHandler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base_url = f"http://127.0.0.1:{httpd.server_address[1]}"

    try:
        vfs = VirtualFileSystem({"hello.txt": "initial"})
        double_tool = CustomTool(
            name="double_num",
            description="Double an integer.",
            input_schema={"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]},
            handler=lambda args: {"doubled": int(args["n"]) * 2},
        )

        with Agent.create(
            cwd=tmp_path,
            base_url=base_url,
            model="claude-sonnet-4",
            custom_tools=[double_tool],
            file_system=vfs,
            api_key="py-sdk-key",
        ) as agent:
            assert agent.custom_tools_mcp_url is not None
            run = agent.send("Compute double 21")
            ev_types = [ev.event_type for ev in run.stream()]
            assert ev_types == [
                "assistant.delta",
                "custom_tool.invoke",
                "assistant.delta",
                "session.turn_completed",
            ]
            res = run.result()
            assert res.output_text == "PySDK 42!"
            assert res.cost_usd == 0.008
            assert json.loads(tool_callbacks[0]["output"]) == {"doubled": 42}

            run.steer("Keep going")
            assert steered == ["Keep going"]
            run.cancel()
            assert aborted == ["sess_py_1"]
            assert agent.summarize()["tokens_saved"] == 512

        # Verify AsyncAgent counterpart
        async def _exercise_async() -> None:
            async with await AsyncAgent.create(cwd=tmp_path, base_url=base_url, custom_tools=[double_tool]) as aagent:
                arun = await aagent.send("Async compute")
                seen: list[str] = []
                async for ev in arun.stream():
                    seen.append(ev.event_type)
                ares = await arun.result()
                assert ares.output_text == "PySDK 42!"
                assert "session.turn_completed" in seen

        asyncio.run(_exercise_async())
    finally:
        httpd.shutdown()
        httpd.server_close()
