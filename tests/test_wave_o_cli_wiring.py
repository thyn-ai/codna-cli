"""Integration tests verifying Wave O top-level CLI subcommand wiring:
- `codna eval --help` + end-to-end `codna eval` suite & `--hillclimb` execution
- `codna stack --help` + end-to-end `codna stack` (`create`, `view`, `tour`)
- `codna blame --help` + end-to-end `codna blame <file>` and `codna blame stats`
- `codna security-scan --help` + end-to-end `codna security-scan --offline`
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from codna.blame_cli import record_ai_edit
from codna.cli import main


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Codna Test"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@codna.ai"], cwd=repo, check=True)
    (repo / "app.py").write_text("def greet():\n    return 'hello'\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "Initial commit"], cwd=repo, check=True, capture_output=True)


@pytest.mark.parametrize(
    "subcmd",
    ["eval", "stack", "blame", "security-scan"],
)
def test_wave_o_subcommand_help_exits_zero(subcmd: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main([subcmd, "--help"])
    assert excinfo.value.code == 0
    captured = capsys.readouterr()
    assert f"codna {subcmd}" in captured.out


def test_codna_eval_top_level_invocation_and_hillclimb(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec_path = tmp_path / "suite.json"
    spec = {
        "name": "smoke-eval-suite",
        "system_prompt": "Always verify edits deterministically.",
        "cases": [
            {
                "id": "case-tool-and-budget",
                "prompt": "Read config and summarize",
                "split": "train",
                "assertions": [
                    {"kind": "called_tool", "name": "read_files"},
                    {"kind": "not_called_tool", "name": "rm_rf"},
                    {"kind": "max_turns", "n": 3},
                    {"kind": "max_cost_usd", "x": 0.05},
                    {"kind": "output_matches", "pattern": "verified"},
                ],
                "metadata": {
                    "mock_trajectory": {
                        "output_text": "Configuration verified cleanly.",
                        "turns": 2,
                        "cost_usd": 0.01,
                        "tool_calls": [
                            {"name": "read_files", "arguments": {"path": "codna.yaml"}, "output": "ok"}
                        ],
                    }
                },
            },
            {
                "id": "case-holdout",
                "prompt": "Check safety policy",
                "split": "holdout",
                "assertions": [
                    {"kind": "output_matches", "pattern": "safe"},
                ],
                "metadata": {
                    "mock_trajectory": {
                        "output_text": "Policy is safe and deterministic.",
                        "turns": 1,
                        "cost_usd": 0.005,
                    }
                },
            },
        ],
    }
    spec_path.write_text(json.dumps(spec), encoding="utf-8")

    rc = main(["eval", str(spec_path), "--cwd", str(tmp_path)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "eval"
    assert out["report"]["passed_count"] == 2
    assert out["report"]["failed_count"] == 0

    rc_hc = main(["eval", str(spec_path), "--cwd", str(tmp_path), "--hillclimb", "--rounds", "2"])
    assert rc_hc == 0
    out_hc = json.loads(capsys.readouterr().out)
    assert out_hc["mode"] == "hillclimb"
    assert out_hc["summary"]["final_holdout_pass_rate"] == 1.0


def test_codna_blame_and_stack_and_security_scan_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init_git_repo(tmp_path)

    # Record an AI agent edit and a Tab edit, then commit
    new_lines = [
        "def greet():",
        "    return 'hello'",
        "def ai_helper(x: int) -> int:",
        "    return x * 2",
    ]
    record_ai_edit(
        tmp_path,
        file_path="app.py",
        added_lines=["def ai_helper(x: int) -> int:"],
        origin="agent",
        session_id="sess_agent_01",
        model="claude-sonnet-4",
    )
    record_ai_edit(
        tmp_path,
        file_path="app.py",
        added_lines=["    return x * 2"],
        origin="tab",
        session_id="sess_tab_01",
        model="codna-tab-fast",
    )
    (tmp_path / "app.py").write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "Add AI helper"], cwd=tmp_path, check=True, capture_output=True)

    # 1. `codna blame app.py --repo <tmp_path>`
    rc_blame = main(["blame", "app.py", "--repo", str(tmp_path)])
    assert rc_blame == 0
    blame_out = json.loads(capsys.readouterr().out)
    assert blame_out["file"] == "app.py"
    assert blame_out["summary"]["agent"] == 1
    assert blame_out["summary"]["tab"] == 1
    assert blame_out["summary"]["human"] == 2

    # 2. `codna blame stats --repo <tmp_path>`
    rc_stats = main(["blame", "stats", "--repo", str(tmp_path)])
    assert rc_stats == 0
    stats_out = json.loads(capsys.readouterr().out)
    assert stats_out["endpoint_schema"] == "/analytics/ai-code/commits"
    assert stats_out["summary"]["agent_lines"] >= 1
    assert stats_out["summary"]["tab_lines"] >= 1

    # 3. `codna stack create` & `codna stack view` & `codna stack tour`
    rc_stack_create = main(["stack", "--repo", str(tmp_path), "create", "feat/slice-1", "--title", "Slice 1"])
    assert rc_stack_create == 0
    created_out = json.loads(capsys.readouterr().out)
    assert created_out["created"] == "feat/slice-1"

    (tmp_path / "slice.py").write_text("VALUE = 42\n", encoding="utf-8")
    subprocess.run(["git", "add", "slice.py"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "Add slice"], cwd=tmp_path, check=True, capture_output=True)

    rc_stack_view = main(["stack", "--repo", str(tmp_path), "view"])
    assert rc_stack_view == 0
    view_out = json.loads(capsys.readouterr().out)
    assert "feat/slice-1" in view_out["tree"]

    rc_tour = main(["stack", "--repo", str(tmp_path), "tour", "--base", "main", "--head", "HEAD"])
    assert rc_tour == 0
    tour_out = json.loads(capsys.readouterr().out)
    assert len(tour_out["steps"]) >= 1

    # 4. `codna security-scan <tmp_path> --offline`
    rc_sec = main(["security-scan", str(tmp_path), "--offline"])
    assert rc_sec == 0
    sec_out = json.loads(capsys.readouterr().out)
    assert "code_findings" in sec_out
    assert "threat_model" in sec_out
