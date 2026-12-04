"""Tests for TUI Controller, Custom Status Line (`statusline`), OSC 52 `codna wrap`, and Multi-Agent Dashboard."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from codna import cli
from codna.sessions_cli import append_thread_record, create_thread_file
from codna.tui.app import (
    PendingAskPrompt,
    TuiController,
    cycle_mode,
    discover_slash_commands,
    filter_slash_commands,
)
from codna.tui.dashboard import (
    DASHBOARD_STATES,
    build_dashboard_snapshot,
    resolve_dashboard_action,
)
from codna.tui.statusline import (
    StatusLineContext,
    build_osc52_sequence,
    extract_osc52_payloads,
    load_statusline_command,
    render_statusline,
    run_pty_wrapped,
)


def test_mode_cycling_and_slash_palette_with_skills(tmp_path: Path):
    assert cycle_mode("agent") == "plan"
    assert cycle_mode("plan") == "ask"
    assert cycle_mode("ask") == "agent"

    # Create a workspace SKILL.md
    skill_dir = tmp_path / ".codna" / "skills" / "deploy-check"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: deploy-check\ndescription: Verify production readiness\n---\nCheck CI and migrations.\n",
        encoding="utf-8",
    )

    cmds = discover_slash_commands(tmp_path)
    names = {c.name for c in cmds}
    assert {"ask", "plan", "agent", "clear", "compact", "new", "sessions", "dashboard", "worktree", "status", "model", "diff", "rewind", "export", "quit"} <= names
    assert "deploy-check" in names

    filtered = filter_slash_commands(cmds, "/dep")
    assert filtered and filtered[0].name == "deploy-check"


def test_tui_controller_vim_scroll_approvals_background_and_slash_commands(tmp_path: Path):
    state_dir = tmp_path / "state"
    ws = tmp_path / "ws"
    ws.mkdir()

    submitted_prompts: list[str] = []
    ctrl = TuiController(
        workspace_dir=str(ws),
        mode="agent",
        model="grok-4",
        root=state_dir,
        turn_executor=submitted_prompts.append,
    )

    # Shift+Tab cycles mode agent -> plan -> ask -> agent
    ctrl.handle_key("KEY_BTAB")
    assert ctrl.mode == "plan"
    ctrl.handle_key("KEY_BTAB")
    assert ctrl.mode == "ask"
    ctrl.handle_key("KEY_BTAB")
    assert ctrl.mode == "agent"

    # Populate transcript and test Vim scrollback (`Esc`, `k`, `g`, `/`, `Enter`, `i`)
    for idx in range(25):
        ctrl.transcript.append(f"Line {idx}: needle_alpha" if idx == 5 else f"Line {idx}")

    ctrl.handle_key("\x1b")
    assert ctrl.input_mode == "scroll"
    ctrl.handle_key("k")
    assert ctrl.scroll_offset == 1
    ctrl.handle_key("\x15", page_step=8)  # Ctrl+U
    assert ctrl.scroll_offset == 9
    ctrl.handle_key("g")
    assert ctrl.scroll_offset == len(ctrl.transcript) - 1
    ctrl.handle_key("G")
    assert ctrl.scroll_offset == 0

    # Transcript search via `/`
    ctrl.handle_key("/")
    assert ctrl.input_mode == "search"
    for ch in "needle_alpha":
        ctrl.handle_key(ch)
    ctrl.handle_key("KEY_ENTER")
    assert ctrl.input_mode == "scroll"
    assert ctrl.scroll_offset > 0

    # Return to insert mode via `i`
    ctrl.handle_key("i")
    assert ctrl.input_mode == "insert"
    assert ctrl.scroll_offset == 0

    # Inline tool approval (`y`, `n`, `a`)
    ask = PendingAskPrompt(ask_id="ask_1", ask_type="bash", summary="Run pytest", raw_event={})
    ctrl.pending_ask = ask
    ctrl.handle_key("a")
    assert ask.decision == "always"
    assert ask.decision_event.is_set()
    assert ctrl.always_allow_session is True
    assert ctrl.pending_ask is None

    # Ctrl+B demotes foreground turn watch into background
    ctrl.active_turn = True
    ctrl.handle_key("\x02")
    assert ctrl.active_turn is False
    assert len(ctrl.background_tasks) == 1
    assert "[bg: 1]" in ctrl.compute_statusline()

    # Ctrl+\ requests dashboard toggle
    ctrl.handle_key("\x1c")
    assert ctrl.open_dashboard_requested is True
    ctrl.open_dashboard_requested = False

    # Slash commands: /model, /status, /export, /new, /quit
    ctrl.submit_input("/model claude-sonnet-4-5")
    assert ctrl.model == "claude-sonnet-4-5"

    export_file = tmp_path / "exported.md"
    ctrl.submit_input(f"/export {export_file}")
    assert export_file.is_file()

    old_tid = ctrl.thread_id
    ctrl.submit_input("/new")
    assert ctrl.thread_id != old_tid

    ctrl.submit_input("Implement rate limiter")
    assert submitted_prompts == ["Implement rate limiter"]

    ctrl.submit_input("/quit")
    assert ctrl.should_quit is True


def test_custom_statusline_command_and_osc52_wrap(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CODNA_WRAP_NO_LOCAL_CLIPBOARD", "1")
    ws = tmp_path / "ws"
    (ws / ".codna").mkdir(parents=True)
    script_cmd = f'"{sys.executable}" -c \'import sys,json; d=json.load(sys.stdin); print("SL:" + d["mode"] + ":" + d["model"] + ":$" + format(d["cost_usd"], ".2f"))\''
    (ws / ".codna" / "settings.json").write_text(
        json.dumps({"statusLine": {"command": script_cmd}}),
        encoding="utf-8",
    )

    loaded = load_statusline_command(ws, user_root=tmp_path / "user")
    assert loaded == script_cmd

    ctx = StatusLineContext(
        session_id="sess_1",
        model="grok-4",
        mode="plan",
        cwd=str(ws),
        git_branch="feat/tui",
        context_tokens=2048,
        cost_usd=0.15,
    )
    rendered = render_statusline(ctx, user_root=tmp_path / "user")
    assert rendered == "SL:plan:grok-4:$0.15"

    # Broken command falls back cleanly without crashing
    fallback = render_statusline(ctx, command="exit 1")
    assert "[PLAN]" in fallback and "grok-4" in fallback

    # OSC 52 encode + decode + `run_pty_wrapped`
    seq = build_osc52_sequence("copied-snippet-123", selection="c", tmux_passthrough=False)
    decoded = extract_osc52_payloads(b"prefix " + seq + b" suffix")
    assert decoded == [("c", "copied-snippet-123")]

    tmux_seq = build_osc52_sequence("tmux-clip", tmux_passthrough=True)
    assert tmux_seq.startswith(b"\x1bPtmux;")

    captured_clips: list[tuple[str, str]] = []
    rc = run_pty_wrapped(
        [
            sys.executable,
            "-c",
            "import sys, base64; b=base64.b64encode(b'hello-osc52').decode(); sys.stdout.write(f'\\x1b]52;c;{b}\\x07done\\n')",
        ],
        on_clipboard=lambda sel, txt: captured_clips.append((sel, txt)),
    )
    assert rc == 0
    assert captured_clips == [("c", "hello-osc52")]


def test_multi_agent_dashboard_grouping_and_quick_approve(tmp_path: Path, monkeypatch, capsys):
    state_dir = tmp_path / "codna_home"
    ws = tmp_path / "repo"
    ws.mkdir()
    monkeypatch.delenv("CODNA_RUNTIME_ROOT", raising=False)
    monkeypatch.setenv("CODNA_HOME", str(state_dir))

    # 1. Thread needing input (pending ask)
    t_ask = create_thread_file(repo_dir=ws, prompt="Run DB migration", mode="agent", root=state_dir)
    append_thread_record(
        t_ask,
        {"type": "agent.ask", "ask": {"ask_id": "ask_mig", "kind": "bash", "prompt": "Allow alembic upgrade head?"}},
        status="needs-input",
        root=state_dir,
    )

    # 2. Working thread
    t_work = create_thread_file(repo_dir=ws, prompt="Index repository symbols", mode="plan", root=state_dir)
    append_thread_record(
        t_work,
        {"type": "agent.message", "chunk": {"message_id": "m1", "role": "user", "text": "Index repository symbols"}},
        status="working",
        root=state_dir,
    )

    # 3. Completed durable run ledger
    run_dir = state_dir / "runs" / "run-20261204-abc"
    run_dir.mkdir(parents=True)
    (run_dir / "ledger.ndjson").write_text(
        "\n".join([
            json.dumps({"kind": "run.started", "ts": 1764800000, "payload": {"workspace": str(ws), "brief": "Nightly security audit"}}),
            json.dumps({"kind": "budget.updated", "ts": 1764800010, "payload": {"spent_usd": 0.085}}),
            json.dumps({"kind": "run.finished", "ts": 1764800020, "payload": {"status": "completed"}}),
        ]) + "\n",
        encoding="utf-8",
    )

    snap = build_dashboard_snapshot(root=state_dir)
    data = snap.to_dict()
    assert set(data["counts"].keys()) == set(DASHBOARD_STATES)
    assert data["counts"]["Needs input"] == 1
    assert data["counts"]["Working"] == 1
    assert data["counts"]["Completed"] == 1

    # Needs input sorts first
    first_entry = snap.entries[0]
    assert first_entry.state == "Needs input"
    assert first_entry.pending_ask_id == "ask_mig"

    # Quick approve (`1`) updates thread state out of `Needs input`
    ok, msg = resolve_dashboard_action(first_entry, action="approve", root=state_dir)
    assert ok is True and "APPROVED" in msg

    snap_after = build_dashboard_snapshot(root=state_dir)
    assert snap_after.to_dict()["counts"]["Needs input"] == 0
    assert snap_after.to_dict()["counts"]["Working"] == 2

    # CLI `codna dashboard --json`
    rc = cli.main(["dashboard", "--json"])
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["total"] == 3
