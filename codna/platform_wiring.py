"""Top-level CLI registration and dispatch for Wave O Developer Platform commands:
- `codna eval`: Agent Evals & automated `--hillclimb` harness (`eval_cli.py`)
- `codna stack`: Stacked PR branch chains & `code_tours.py` walkthrough generation (`stack_cli.py`)
- `codna blame`: AI Code Attribution (`Tab` vs `Agent` vs `Human`) & `/analytics/ai-code/commits` export (`blame_cli.py`)
- `codna security-scan`: Standalone OWASP Top 10 / CWE threat-model & OSV supply-chain scanner (`security_scanner.py`)

Kept in its own module so `cli/codna/cli.py` and `cli/codna/interactive_wiring.py` stay strictly
under the 1,000-line modularity ceiling (`test_modularity.py`).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

__all__ = ["register_platform_commands"]


def _emit_error(code: str, message: str, details: dict[str, Any] | None = None) -> int:
    payload = {
        "error": {
            "code": code,
            "message": message,
            "details": dict(details or {}),
        }
    }
    print(json.dumps(payload, indent=2), file=sys.stderr)
    return 1


def _build_local_fixture_runner(working_dir: str) -> Any:
    """Deterministic offline runner reading optional per-case `metadata.mock_trajectory` fixtures."""
    from .eval_cli import EvalCase, ToolCallTrace, TrajectoryRecord

    def _run_case(case: EvalCase, *, system_prompt: str, model: str) -> TrajectoryRecord:
        mock = case.metadata.get("mock_trajectory") if isinstance(case.metadata, dict) else None
        if isinstance(mock, dict):
            raw_tools = mock.get("tool_calls") or ()
            tools = tuple(
                ToolCallTrace(
                    name=str(tc.get("name") or ""),
                    arguments=dict(tc.get("arguments") or {}),
                    output=str(tc.get("output") or ""),
                    is_error=bool(tc.get("is_error", False)),
                )
                for tc in raw_tools
                if isinstance(tc, dict)
            )
            return TrajectoryRecord(
                output_text=str(mock.get("output_text") or ""),
                tool_calls=tools,
                turns=int(mock.get("turns", 1)),
                cost_usd=float(mock.get("cost_usd", 0.0)),
                duration_ms=float(mock.get("duration_ms", 1.0)),
                working_dir=str(mock.get("working_dir") or working_dir),
                virtual_files=dict(mock.get("virtual_files") or {}),
            )
        output_text = str(case.metadata.get("expected_output") or f"[{model or 'local'}] {case.prompt}")
        if system_prompt:
            output_text = f"{output_text}\n(system_prompt_len={len(system_prompt)})"
        return TrajectoryRecord(
            output_text=output_text,
            tool_calls=(),
            turns=1,
            cost_usd=0.0,
            duration_ms=1.0,
            working_dir=working_dir,
        )

    return _run_case


def cmd_eval(args: argparse.Namespace) -> int:
    from .eval_cli import EvalError, hillclimb_eval_suite, load_eval_suite, run_eval_suite

    cwd = str(Path(getattr(args, "cwd", None) or ".").resolve())
    try:
        suite = load_eval_suite(args.spec_path)
        backend = getattr(args, "runner", "auto")
        base_url = getattr(args, "base_url", None)
        api_key = getattr(args, "api_key", None)

        if backend == "local" or (backend == "auto" and not base_url):
            runner = _build_local_fixture_runner(cwd)
            agent_ctx = None
        else:
            from .sdk import Agent

            agent_ctx = Agent.create(
                cwd=cwd,
                base_url=base_url or "http://127.0.0.1:4318",
                model=getattr(args, "model", None) or suite.model,
                system_prompt=suite.system_prompt,
                api_key=api_key,
            )
            runner = agent_ctx.as_eval_runner()

        try:
            if getattr(args, "hillclimb", False):
                summary = hillclimb_eval_suite(suite, runner, rounds=int(getattr(args, "rounds", 3)))
                payload = {"mode": "hillclimb", "summary": summary.to_dict()}
                print(json.dumps(payload, indent=2))
                return 0
            report = run_eval_suite(suite, runner)
            payload = {"mode": "eval", "report": report.to_dict()}
            print(json.dumps(payload, indent=2))
            return 0 if report.failed_count == 0 else 1
        finally:
            if agent_ctx is not None:
                agent_ctx.close()
    except EvalError as exc:
        return _emit_error(exc.code, str(exc), exc.details)
    except Exception as exc:  # noqa: BLE001
        code = getattr(exc, "code", None) or "eval_cli_error"
        details = getattr(exc, "details", None)
        return _emit_error(str(code), str(exc), details if isinstance(details, dict) else {})


def cmd_stack(args: argparse.Namespace) -> int:
    from .code_tours import CodeTourError, generate_code_tour_from_git, write_code_tour_artifacts
    from .stack_cli import StackError, StackManager

    repo_root = Path(getattr(args, "repo", None) or ".").resolve()
    action = getattr(args, "stack_action", None) or "view"
    try:
        if action == "tour":
            tour = generate_code_tour_from_git(
                repo_root,
                base_ref=getattr(args, "base", "main"),
                head_ref=getattr(args, "head", "HEAD"),
                title=getattr(args, "title", None),
                max_steps=int(getattr(args, "max_steps", 30)),
            )
            out_dir = getattr(args, "output_dir", None)
            if out_dir:
                written = write_code_tour_artifacts(
                    tour,
                    out_dir,
                    slug=getattr(args, "slug", "pr-walkthrough"),
                )
                print(json.dumps({"tour": tour.to_dict(), "artifacts": written}, indent=2))
            else:
                print(json.dumps(tour.to_dict(), indent=2))
            return 0

        mgr = StackManager(repo_root)
        if action == "view":
            result: dict[str, Any] = mgr.view()
        elif action == "create":
            node = mgr.create(
                args.branch,
                parent=getattr(args, "parent", None),
                title=getattr(args, "title", "") or "",
            )
            result = {
                "created": node.branch,
                "parent": node.parent,
                "parent_sha_at_fork": node.parent_sha_at_fork,
            }
        elif action == "restack":
            result = {"rebased": mgr.restack()}
        elif action == "sync":
            result = mgr.sync(
                trunk=getattr(args, "trunk", None),
                fetch_remote=getattr(args, "remote", None),
            )
        elif action == "push":
            result = {"pushed": mgr.push(remote=getattr(args, "remote", "origin"))}
        elif action == "submit":
            prs = mgr.submit(push_remote=getattr(args, "push_remote", None))
            result = {
                "submitted": [
                    {
                        "number": r.number,
                        "url": r.url,
                        "head": r.head_branch,
                        "base": r.base_branch,
                        "title": r.title,
                    }
                    for r in prs
                ]
            }
        else:
            return _emit_error("stack_subcommand_unknown", f"unknown stack action: {action!r}")

        print(json.dumps(result, indent=2))
        return 0
    except (StackError, CodeTourError) as exc:
        return _emit_error(exc.code, str(exc), exc.details)


def cmd_blame(args: argparse.Namespace) -> int:
    from .blame_cli import BlameError, blame_file, compute_blame_stats, format_blame_stats_csv

    repo_root = Path(getattr(args, "repo", None) or ".").resolve()
    target = getattr(args, "target", None)
    try:
        if getattr(args, "stats", False) or target == "stats":
            stats = compute_blame_stats(repo_root, since=getattr(args, "since", None))
            fmt = getattr(args, "output_format", "json")
            if fmt == "csv":
                print(format_blame_stats_csv(stats), end="")
            else:
                print(json.dumps(stats, indent=2))
            return 0

        if not target:
            return _emit_error(
                "blame_target_missing",
                "Specify a file path (`codna blame <file>`) or `codna blame stats`.",
            )

        lines = blame_file(repo_root, target, rev=getattr(args, "rev", None))
        counts = {"agent": 0, "tab": 0, "human": 0}
        for item in lines:
            counts[item.origin] += 1
        payload = {
            "file": target,
            "summary": counts,
            "lines": [item.to_dict() for item in lines],
        }
        print(json.dumps(payload, indent=2))
        return 0
    except BlameError as exc:
        return _emit_error(exc.code, str(exc), exc.details)


def cmd_security_scan(args: argparse.Namespace) -> int:
    from .security_scanner import (
        SecurityScannerError,
        export_security_csv,
        export_security_json,
        export_security_markdown,
        run_full_security_scan,
    )

    repo_root = Path(getattr(args, "repo", None) or ".").resolve()
    only_paths = getattr(args, "only_path", None) or None
    offline_fixture = getattr(args, "osv_fixture", None)
    skip_osv = bool(getattr(args, "offline", False))
    try:
        report = run_full_security_scan(
            repo_root,
            only_paths=only_paths,
            offline_osv_fixture=offline_fixture,
            skip_osv_network=skip_osv,
        )
        fmt = getattr(args, "output_format", "json")
        if fmt == "csv":
            rendered = export_security_csv(report)
            print(rendered, end="")
        elif fmt == "markdown":
            rendered = export_security_markdown(report)
            print(rendered, end="")
        else:
            print(export_security_json(report))
        if getattr(args, "fail_on_high", False):
            has_high = any(f.severity in ("critical", "high") for f in report.code_findings) or any(
                h.severity in ("critical", "high") for h in report.osv_hits
            )
            return 1 if has_high else 0
        return 0
    except SecurityScannerError as exc:
        return _emit_error(exc.code, str(exc), exc.details)


def register_platform_commands(subparsers: Any) -> None:
    """Register `codna eval`, `codna stack`, `codna blame`, and `codna security-scan`."""
    pe = subparsers.add_parser(
        "eval",
        help="Run declarative agent eval suites and train/holdout hillclimbing (`--hillclimb`).",
    )
    pe.add_argument("spec_path", help="Path to eval suite (.yaml/.yml/.json).")
    pe.add_argument("--cwd", default=".", help="Workspace directory for eval execution (default: .).")
    pe.add_argument(
        "--runner",
        choices=("auto", "local", "sdk"),
        default="auto",
        help="Execution backend: local deterministic fixture runner or live SDK session (default: auto).",
    )
    pe.add_argument("--base-url", dest="base_url", help="Sidecar or `codna serve` URL when using live SDK runner.")
    pe.add_argument("--api-key", dest="api_key", help="Bearer API key for remote/sidecar runner.")
    pe.add_argument("--model", help="Override model ID for eval suite.")
    pe.add_argument("--hillclimb", action="store_true", help="Iteratively refine system prompt with holdout gate.")
    pe.add_argument("--rounds", type=int, default=3, help="Hillclimbing rounds (default: 3).")
    pe.set_defaults(func=cmd_eval)

    pst = subparsers.add_parser(
        "stack",
        help="Manage stacked Git branches/PRs (`view|create|restack|sync|push|submit|tour`).",
    )
    pst.add_argument("--repo", default=".", help="Repository path (default: current directory).")
    pst_sub = pst.add_subparsers(dest="stack_action")

    p_view = pst_sub.add_parser("view", help="Display current stacked branch DAG.")
    p_view.set_defaults(func=cmd_stack, stack_action="view")

    p_create = pst_sub.add_parser("create", help="Create a new branch stacked on current or --parent branch.")
    p_create.add_argument("branch", help="New branch name.")
    p_create.add_argument("--parent", default=None, help="Parent branch (defaults to current branch).")
    p_create.add_argument("--title", default="", help="Optional PR title for this stack slice.")
    p_create.set_defaults(func=cmd_stack, stack_action="create")

    p_restack = pst_sub.add_parser("restack", help="Topologically rebase child branches onto updated parents.")
    p_restack.set_defaults(func=cmd_stack, stack_action="restack")

    p_sync = pst_sub.add_parser("sync", help="Prune merged stack branches and reparent descendants onto trunk.")
    p_sync.add_argument("--trunk", default=None, help="Trunk branch override (default: stack trunk).")
    p_sync.add_argument("--remote", default=None, help="Optional git remote to fetch first.")
    p_sync.set_defaults(func=cmd_stack, stack_action="sync")

    p_push = pst_sub.add_parser("push", help="Push all stacked branches with --force-with-lease.")
    p_push.add_argument("--remote", default="origin", help="Git remote (default: origin).")
    p_push.set_defaults(func=cmd_stack, stack_action="push")

    p_submit = pst_sub.add_parser("submit", help="Create or update chained PRs with navigation markdown.")
    p_submit.add_argument("--push-remote", dest="push_remote", default=None, help="Push to remote before submitting.")
    p_submit.set_defaults(func=cmd_stack, stack_action="submit")

    p_tour = pst_sub.add_parser("tour", help="Generate AI PR CodeTour (.tour + WALKTHROUGH.md) for a diff.")
    p_tour.add_argument("--base", default="main", help="Base git ref (default: main).")
    p_tour.add_argument("--head", default="HEAD", help="Head git ref (default: HEAD).")
    p_tour.add_argument("--title", default=None, help="Walkthrough title.")
    p_tour.add_argument("--max-steps", dest="max_steps", type=int, default=30, help="Maximum tour steps.")
    p_tour.add_argument("--output-dir", dest="output_dir", default=None, help="Directory to write .tours/ & WALKTHROUGH.md.")
    p_tour.add_argument("--slug", default="pr-walkthrough", help="Tour filename slug.")
    p_tour.set_defaults(func=cmd_stack, stack_action="tour")

    pst.set_defaults(func=cmd_stack, stack_action="view")

    pbl = subparsers.add_parser(
        "blame",
        help="Inspect AI vs Tab vs Human line attribution (`codna blame <file>` or `codna blame stats`).",
    )
    pbl.add_argument("target", nargs="?", help="File path to blame, or `stats` for commit-level attribution.")
    pbl.add_argument("--repo", default=".", help="Repository path (default: current directory).")
    pbl.add_argument("--rev", default=None, help="Git revision for file blame (default: HEAD/worktree).")
    pbl.add_argument("--stats", action="store_true", help="Compute commit-level `/analytics/ai-code/commits` metrics.")
    pbl.add_argument("--since", default=None, help="Git revision range or `--since` filter for stats.")
    pbl.add_argument(
        "--format",
        dest="output_format",
        choices=("json", "csv"),
        default="json",
        help="Output format for `blame stats` (default: json).",
    )
    pbl.set_defaults(func=cmd_blame)

    psc = subparsers.add_parser(
        "security-scan",
        help="Standalone OWASP Top 10, CWE taint/sink, threat-model & OSV supply-chain vulnerability scanner.",
    )
    psc.add_argument("repo", nargs="?", default=".", help="Repository path to scan (default: current directory).")
    psc.add_argument("--path", dest="only_path", action="append", help="Restrict scan to specific relative path(s).")
    psc.add_argument("--offline", action="store_true", help="Skip live OSV network queries.")
    psc.add_argument("--osv-fixture", dest="osv_fixture", default=None, help="Offline OSV fixture JSON file.")
    psc.add_argument(
        "--format",
        dest="output_format",
        choices=("json", "csv", "markdown"),
        default="json",
        help="Report format (default: json).",
    )
    psc.add_argument(
        "--fail-on-high",
        dest="fail_on_high",
        action="store_true",
        help="Exit 1 when any critical or high severity finding is detected.",
    )
    psc.set_defaults(func=cmd_security_scan)
