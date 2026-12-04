"""Interactive Fullscreen Terminal UI (`codna` TUI & `codna tui`).

Built strictly on Python stdlib (`curses`, `threading`, `queue`, `subprocess`) with a
deterministic, headless `TuiController` state machine so unit & integration tests can drive
every keystroke, mode transition, slash command, vim scrollback motion, inline tool approval,
backgrounded turn (`Ctrl+B`), dashboard toggle (`Ctrl+\\`), and custom status line without
requiring a real TTY.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import queue
import secrets
import subprocess
import sys
import threading
from typing import Any, Callable, Mapping

from ..prompt_cli import (
    MODES,
    PromptCliError,
    managed_sidecar_url,
    run_prompt_turn,
)
from ..rules import skills as rules_skills
from ..sessions_cli import (
    InteractiveSessionRecord,
    append_thread_record,
    create_thread_file,
    export_session,
    find_latest_session,
    list_all_sessions,
    load_session_by_id,
    threads_dir,
    update_thread_file,
)
from .dashboard import build_dashboard_snapshot, format_dashboard_plain, run_dashboard_curses
from .statusline import StatusLineContext, render_statusline

__all__ = [
    "BUILTIN_SLASH_COMMANDS",
    "MODE_CYCLE",
    "PendingAskPrompt",
    "SlashCommandSpec",
    "TuiController",
    "cmd_tui",
    "cycle_mode",
    "discover_slash_commands",
    "filter_slash_commands",
    "register_tui",
    "run_tui",
]

MODE_AGENT = "agent"
MODE_PLAN = "plan"
MODE_ASK = "ask"
MODE_CYCLE: tuple[str, ...] = (MODE_AGENT, MODE_PLAN, MODE_ASK)


@dataclass(frozen=True)
class SlashCommandSpec:
    name: str
    description: str
    kind: str = "builtin"  # "builtin" | "skill"
    source_path: str | None = None

    @property
    def trigger(self) -> str:
        return f"/{self.name}"


BUILTIN_SLASH_COMMANDS: tuple[SlashCommandSpec, ...] = (
    SlashCommandSpec("ask", "Switch to Ask (read-only Q&A) mode"),
    SlashCommandSpec("plan", "Switch to Plan (architecture & step planning) mode"),
    SlashCommandSpec("agent", "Switch to Agent (autonomous coding & tools) mode"),
    SlashCommandSpec("clear", "Clear visible transcript view"),
    SlashCommandSpec("compact", "Compact conversation transcript to key summaries"),
    SlashCommandSpec("new", "Start a fresh interactive session thread"),
    SlashCommandSpec("sessions", "List recent workspace sessions"),
    SlashCommandSpec("dashboard", "Open Multi-Agent Dashboard (`Ctrl+\\`)"),
    SlashCommandSpec("worktree", "Show git worktrees in repository"),
    SlashCommandSpec("status", "Show session, model, mode, tokens, and cost status"),
    SlashCommandSpec("model", "View or switch active model (`/model <id>`)"),
    SlashCommandSpec("diff", "Show `git diff --stat` in workspace"),
    SlashCommandSpec("rewind", "Rewind last turn from current session thread"),
    SlashCommandSpec("export", "Export current session transcript to markdown"),
    SlashCommandSpec("quit", "Exit Codna TUI"),
)


def cycle_mode(current: str) -> str:
    """Cycle `agent -> plan -> ask -> agent` (`Shift+Tab`)."""
    try:
        idx = MODE_CYCLE.index(current)
    except ValueError:
        return MODE_AGENT
    return MODE_CYCLE[(idx + 1) % len(MODE_CYCLE)]


def discover_slash_commands(workspace_dir: str | Path) -> list[SlashCommandSpec]:
    """Merge built-in `/` commands with workspace & user `SKILL.md` skills."""
    commands: list[SlashCommandSpec] = list(BUILTIN_SLASH_COMMANDS)
    seen = {c.name.lower() for c in commands}
    try:
        disc = rules_skills.discover(str(workspace_dir), include_user=True)
        for skill in disc.skills:
            key = skill.name.strip().lower()
            if not key or key in seen:
                continue
            seen.add(key)
            commands.append(
                SlashCommandSpec(
                    name=skill.name.strip(),
                    description=skill.description or f"Invoke skill {skill.name}",
                    kind="skill",
                    source_path=skill.source_path,
                )
            )
    except Exception:
        pass
    return commands


def filter_slash_commands(commands: list[SlashCommandSpec], query: str) -> list[SlashCommandSpec]:
    if not query.startswith("/"):
        return []
    needle = query[1:].strip().lower()
    if not needle:
        return list(commands)
    prefix = [c for c in commands if c.name.lower().startswith(needle)]
    sub = [c for c in commands if needle in c.name.lower() and c not in prefix]
    return prefix + sub


def detect_git_branch(workspace_dir: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", workspace_dir, "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=1.0,
            check=False,
        )
        if proc.returncode == 0:
            branch = proc.stdout.strip()
            return branch if branch else None
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


@dataclass
class PendingAskPrompt:
    ask_id: str
    ask_type: str
    summary: str
    raw_event: dict[str, Any]
    decision_event: threading.Event = field(default_factory=threading.Event)
    decision: str = "deny"  # "allow" | "deny" | "always"


class TuiController:
    """Deterministic state machine backing `codna tui`."""

    def __init__(
        self,
        *,
        workspace_dir: str,
        mode: str = MODE_AGENT,
        model: str | None = None,
        resume_id: str | None = None,
        continue_latest: bool = False,
        root: Path | None = None,
        turn_executor: Callable[[str], None] | None = None,
    ) -> None:
        self.workspace_dir = str(Path(workspace_dir).expanduser().resolve())
        self.mode = mode if mode in MODES else MODE_AGENT
        self.model = model
        self.root = root
        self.git_branch = detect_git_branch(self.workspace_dir)

        self.input_mode: str = "insert"  # "insert" | "scroll" | "search"
        self.composer: str = ""
        self.search_query: str = ""
        self.scroll_offset: int = 0
        self.slash_index: int = 0
        self.always_allow_session: bool = False
        self.should_quit: bool = False
        self.open_dashboard_requested: bool = False

        self.context_tokens: int = 0
        self.cost_usd: float = 0.0
        self.active_turn: bool = False
        self.background_tasks: list[str] = []
        self.pending_ask: PendingAskPrompt | None = None

        self.slash_commands: list[SlashCommandSpec] = discover_slash_commands(self.workspace_dir)
        self.transcript: list[str] = []
        self._turn_executor = turn_executor

        existing_rec: InteractiveSessionRecord | None = None
        if resume_id:
            try:
                existing_rec = load_session_by_id(resume_id, root=self.root)
            except Exception:
                existing_rec = None
        elif continue_latest:
            try:
                existing_rec = find_latest_session(self.workspace_dir, root=self.root)
            except Exception:
                existing_rec = None

        if existing_rec is not None:
            self.thread_id = existing_rec.session_id
            self.session_id: str | None = existing_rec.engine_session_id
            if existing_rec.mode in MODES:
                self.mode = existing_rec.mode
            if existing_rec.model and not self.model:
                self.model = existing_rec.model
            tpath = threads_dir(self.root) / f"{self.thread_id}.json"
            if tpath.is_file():
                try:
                    self.thread_doc: dict[str, Any] = json.loads(tpath.read_text(encoding="utf-8"))
                except Exception:
                    self.thread_doc = create_thread_file(
                        repo_dir=self.workspace_dir,
                        prompt="Resumed session",
                        mode=self.mode,
                        model=self.model,
                        prior_history=existing_rec.messages,
                        root=self.root,
                        thread_id=self.thread_id,
                    )
            else:
                self.thread_doc = create_thread_file(
                    repo_dir=self.workspace_dir,
                    prompt=existing_rec.title,
                    mode=self.mode,
                    model=self.model,
                    prior_history=existing_rec.messages,
                    root=self.root,
                )
                self.thread_id = str(self.thread_doc["threadId"])
            self._rebuild_transcript_from_messages(existing_rec.messages)
        else:
            self.thread_doc = create_thread_file(
                repo_dir=self.workspace_dir,
                prompt="Interactive TUI Session",
                mode=self.mode,
                model=self.model,
                root=self.root,
            )
            self.thread_id = str(self.thread_doc["threadId"])
            self.session_id = None
            self.transcript.append(
                f"Codna Interactive TUI · {self.workspace_dir} · `/` commands · Shift+Tab mode · Esc vim scroll"
            )

    def _rebuild_transcript_from_messages(self, messages: list[dict[str, str]]) -> None:
        self.transcript.clear()
        for msg in messages:
            pfx = "You: " if msg.get("role") == "user" else "Codna: "
            for row in (msg.get("content") or "").splitlines() or [""]:
                self.transcript.append(f"{pfx}{row}")

    def persist_metadata(self) -> None:
        self.thread_doc["mode"] = self.mode
        if self.model:
            self.thread_doc["model"] = self.model
        if self.session_id:
            self.thread_doc["engineSessionId"] = self.session_id
        update_thread_file(self.thread_doc, root=self.root)

    @property
    def active_slash_matches(self) -> list[SlashCommandSpec]:
        if self.input_mode != "insert" or not self.composer.startswith("/") or " " in self.composer.lstrip("/"):
            return []
        return filter_slash_commands(self.slash_commands, self.composer)

    def statusline_context(self) -> StatusLineContext:
        return StatusLineContext(
            session_id=self.session_id or self.thread_id,
            model=self.model,
            mode=self.mode,
            cwd=self.workspace_dir,
            git_branch=self.git_branch,
            context_tokens=self.context_tokens,
            cost_usd=self.cost_usd,
        )

    def compute_statusline(self, *, command: str | None = None) -> str:
        base = render_statusline(self.statusline_context(), command=command, user_root=self.root)
        if self.background_tasks:
            return f"{base} · [bg: {len(self.background_tasks)}]"
        return base

    def handle_approval_key(self, key: str) -> bool:
        ask = self.pending_ask
        if ask is None:
            return False
        k = key.lower()
        if k in ("y", "1"):
            ask.decision = "allow"
        elif k in ("n", "2"):
            ask.decision = "deny"
        elif k == "a":
            self.always_allow_session = True
            ask.decision = "always"
        else:
            return False
        self.transcript.append(f"  [approval:{ask.ask_type}] -> {ask.decision.upper()}")
        self.pending_ask = None
        ask.decision_event.set()
        return True

    def demote_foreground_to_background(self) -> bool:
        if not self.active_turn:
            return False
        label = f"turn-{len(self.background_tasks) + 1} ({self.session_id or self.thread_id})"
        self.background_tasks.append(label)
        self.active_turn = False
        self.transcript.append(f"  [backgrounded] {label} moved to background (`Ctrl+\\` dashboard to inspect)")
        return True

    def handle_scroll_key(self, key: str, *, page_step: int = 10) -> None:
        max_scroll = max(0, len(self.transcript) - 1)
        if self.input_mode == "search":
            if key in ("\n", "\r", "KEY_ENTER"):
                self._jump_to_search_match()
                self.input_mode = "scroll"
            elif key == "\x1b":
                self.search_query = ""
                self.input_mode = "scroll"
            elif key in ("\x7f", "\b", "KEY_BACKSPACE"):
                self.search_query = self.search_query[:-1]
            elif len(key) == 1 and key.isprintable():
                self.search_query += key
            return

        if key in ("i", "\n", "\r", "KEY_ENTER"):
            self.input_mode = "insert"
            self.scroll_offset = 0
        elif key in ("j", "KEY_DOWN"):
            self.scroll_offset = max(0, self.scroll_offset - 1)
        elif key in ("k", "KEY_UP"):
            self.scroll_offset = min(max_scroll, self.scroll_offset + 1)
        elif key == "g":
            self.scroll_offset = max_scroll
        elif key == "G":
            self.scroll_offset = 0
        elif key == "\x15":  # Ctrl+U
            self.scroll_offset = min(max_scroll, self.scroll_offset + page_step)
        elif key == "\x04":  # Ctrl+D
            self.scroll_offset = max(0, self.scroll_offset - page_step)
        elif key == "/":
            self.search_query = ""
            self.input_mode = "search"
        elif key == "n" and self.search_query:
            self._jump_to_search_match(start_above=self.scroll_offset + 1)

    def _jump_to_search_match(self, *, start_above: int = 0) -> bool:
        needle = self.search_query.strip().lower()
        if not needle or not self.transcript:
            return False
        total = len(self.transcript)
        for offset in range(start_above, total):
            idx = total - 1 - offset
            if 0 <= idx < total and needle in self.transcript[idx].lower():
                self.scroll_offset = offset
                return True
        return False

    def handle_key(self, key: str, *, page_step: int = 10) -> None:
        if key == "\x1c":  # Ctrl+\
            self.open_dashboard_requested = True
            return
        if key == "\x02":  # Ctrl+B
            self.demote_foreground_to_background()
            return
        if key == "KEY_BTAB":  # Shift+Tab
            self.mode = cycle_mode(self.mode)
            self.transcript.append(f"  [mode] Switched to {self.mode.upper()}")
            self.persist_metadata()
            return

        if self.pending_ask is not None and self.handle_approval_key(key):
            return

        if self.input_mode in ("scroll", "search"):
            self.handle_scroll_key(key, page_step=page_step)
            return

        if key == "\x1b":
            self.input_mode = "scroll"
            return

        matches = self.active_slash_matches
        if matches:
            if key == "KEY_DOWN":
                self.slash_index = (self.slash_index + 1) % len(matches)
                return
            if key == "KEY_UP":
                self.slash_index = (self.slash_index - 1) % len(matches)
                return
            if key == "\t":
                chosen = matches[min(self.slash_index, len(matches) - 1)]
                self.composer = f"/{chosen.name} "
                self.slash_index = 0
                return

        if key in ("\n", "\r", "KEY_ENTER"):
            if matches and self.composer.strip() != f"/{matches[min(self.slash_index, len(matches) - 1)].name}":
                chosen = matches[min(self.slash_index, len(matches) - 1)]
                if chosen.kind == "builtin" and chosen.name != "model":
                    self.composer = f"/{chosen.name}"
            submitted = self.composer.strip()
            self.composer = ""
            self.slash_index = 0
            if submitted:
                self.submit_input(submitted)
            return

        if key in ("\x7f", "\b", "KEY_BACKSPACE"):
            self.composer = self.composer[:-1]
            self.slash_index = 0
            return

        if len(key) == 1 and key.isprintable():
            self.composer += key
            self.slash_index = 0

    def submit_input(self, text: str) -> None:
        if text.startswith("/") and self._execute_slash_command(text):
            return
        self.transcript.append(f"You: {text}")
        if self.thread_doc.get("title") in ("", "Interactive TUI Session"):
            self.thread_doc["title"] = text.splitlines()[0][:80]
        if self._turn_executor is not None:
            self._turn_executor(text)
        else:
            append_thread_record(
                self.thread_doc,
                {
                    "type": "agent.message",
                    "chunk": {"message_id": f"m_{secrets.token_hex(4)}", "role": "user", "text": text},
                },
                status="idle",
                root=self.root,
                flush=True,
            )

    def _execute_slash_command(self, raw: str) -> bool:
        parts = raw[1:].strip().split(None, 1)
        if not parts:
            return True
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in MODES:
            self.mode = cmd
            self.transcript.append(f"  [mode] Switched to {self.mode.upper()}")
            self.persist_metadata()
            if arg:
                self.submit_input(arg)
            return True
        if cmd == "clear":
            self.transcript.clear()
            self.scroll_offset = 0
            return True
        if cmd == "compact":
            rec = load_session_by_id(self.thread_id, root=self.root)
            summary = "\n".join(f"[{m['role']}] {m['content'][:120]}" for m in rec.messages[-6:])
            self.thread_doc["priorHistory"] = [{"role": "assistant", "content": f"Compacted context:\n{summary}"}]
            self.thread_doc["records"] = []
            update_thread_file(self.thread_doc, root=self.root)
            self.transcript = [f"  [compact] Transcript compacted ({len(rec.messages)} messages -> summary)."]
            return True
        if cmd == "new":
            self.thread_doc = create_thread_file(
                repo_dir=self.workspace_dir,
                prompt="Interactive TUI Session",
                mode=self.mode,
                model=self.model,
                root=self.root,
            )
            self.thread_id = str(self.thread_doc["threadId"])
            self.session_id = None
            self.context_tokens = 0
            self.cost_usd = 0.0
            self.transcript = [f"  [new] Started fresh session {self.thread_id}"]
            return True
        if cmd == "sessions":
            rows = list_all_sessions(root=self.root, workspace_dir=self.workspace_dir)[:8]
            if not rows:
                self.transcript.append("  [sessions] No saved sessions in workspace.")
            else:
                self.transcript.append("  [sessions] Recent sessions:")
                for r in rows:
                    self.transcript.append(f"    - {r.session_id} [{r.mode}] {r.title}")
            return True
        if cmd == "dashboard":
            self.open_dashboard_requested = True
            return True
        if cmd == "worktree":
            proc = subprocess.run(
                ["git", "-C", self.workspace_dir, "worktree", "list"],
                capture_output=True,
                text=True,
                check=False,
            )
            for line in (proc.stdout or proc.stderr or "Not a git repository").strip().splitlines():
                self.transcript.append(f"  [worktree] {line}")
            return True
        if cmd == "status":
            self.transcript.append(
                f"  [status] session={self.session_id or self.thread_id} mode={self.mode} "
                f"model={self.model or 'auto'} tokens={self.context_tokens} cost=${self.cost_usd:.4f}"
            )
            return True
        if cmd == "model":
            if arg:
                self.model = arg
                self.transcript.append(f"  [model] Active model set to {self.model}")
                self.persist_metadata()
            else:
                self.transcript.append(f"  [model] Current model: {self.model or 'default (auto)'}")
            return True
        if cmd == "diff":
            proc = subprocess.run(
                ["git", "-C", self.workspace_dir, "diff", "--stat"],
                capture_output=True,
                text=True,
                check=False,
            )
            for line in (proc.stdout.strip() or "(working tree clean)").splitlines()[:25]:
                self.transcript.append(f"  [diff] {line}")
            return True
        if cmd == "rewind":
            records = self.thread_doc.get("records")
            if isinstance(records, list) and records:
                # Drop records back to and including the last user message
                while records:
                    item = records.pop()
                    inner = (item.get("event") or item.get("record")) if isinstance(item, Mapping) else {}
                    if isinstance(inner, Mapping) and inner.get("type") == "agent.message":
                        chunk = inner.get("chunk") if isinstance(inner.get("chunk"), Mapping) else {}
                        if chunk.get("role") == "user":
                            break
                update_thread_file(self.thread_doc, root=self.root)
                rec = load_session_by_id(self.thread_id, root=self.root)
                self._rebuild_transcript_from_messages(rec.messages)
                self.transcript.append("  [rewind] Rewound last turn.")
            else:
                self.transcript.append("  [rewind] Nothing to rewind.")
            return True
        if cmd == "export":
            target = Path(arg).expanduser() if arg else Path(self.workspace_dir) / f"{self.thread_id}.md"
            md = export_session(self.thread_id, fmt="md", root=self.root)
            target.write_text(md, encoding="utf-8")
            self.transcript.append(f"  [export] Wrote transcript to {target}")
            return True
        if cmd in ("quit", "exit", "q"):
            self.should_quit = True
            return True

        for spec in self.slash_commands:
            if spec.kind == "skill" and spec.name.lower() == cmd:
                skill_prompt = f"Use skill `{spec.name}`" + (f": {arg}" if arg else ".")
                self.submit_input(skill_prompt)
                return True
        return False


def run_tui(
    *,
    workspace_dir: str,
    mode: str = MODE_AGENT,
    model: str | None = None,
    resume_id: str | None = None,
    continue_latest: bool = False,
    sidecar_url: str | None = None,
    root: Path | None = None,
) -> int:
    """Launch the interactive fullscreen curses TUI connected to `codna-sidecar`."""
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        piped = sys.stdin.read().strip() if not sys.stdin.isatty() else ""
        if piped:
            with managed_sidecar_url(explicit_url=sidecar_url) as handle:
                outcome, _ = run_prompt_turn(
                    prompt=piped,
                    working_dir=workspace_dir,
                    sidecar_url=handle.url,
                    auth_token=handle.auth_token,
                    mode=mode,
                    model=model,
                    continue_latest=continue_latest,
                    resume_session_id=resume_id,
                    state_root_dir=root,
                )
            if outcome.text:
                print(outcome.text)
            return 0 if outcome.error is None else 1
        snap = build_dashboard_snapshot(root=root, sidecar_base_url=sidecar_url)
        print(format_dashboard_plain(snap))
        return 0

    import curses

    ui_events: queue.Queue[tuple[str, Any]] = queue.Queue()

    with managed_sidecar_url(explicit_url=sidecar_url) as handle:
        def _start_turn_worker(prompt_text: str) -> None:
            ctrl.active_turn = True

            def _worker() -> None:
                try:
                    ui_events.put(("assistant_start", None))

                    def _on_env(env_item: dict[str, Any]) -> None:
                        ui_events.put(("turn_event", env_item))

                    def _on_ask(ask_env: dict[str, Any]) -> tuple[bool, str | None]:
                        if ctrl.always_allow_session:
                            return (True, None)
                        pending = PendingAskPrompt(
                            ask_id=str(ask_env.get("ask_id") or ""),
                            ask_type=str(ask_env.get("tool") or ask_env.get("kind") or "tool"),
                            summary=str(ask_env.get("prompt") or "Tool approval required")[:140],
                            raw_event=ask_env,
                        )
                        ui_events.put(("ask_prompt", pending))
                        pending.decision_event.wait(timeout=300.0)
                        return (pending.decision in ("allow", "always"), None)

                    outcome, updated_doc = run_prompt_turn(
                        prompt=prompt_text,
                        working_dir=ctrl.workspace_dir,
                        sidecar_url=handle.url,
                        auth_token=handle.auth_token,
                        mode=ctrl.mode,
                        model=ctrl.model,
                        headless=False,
                        state_root_dir=root,
                        on_envelope=_on_env,
                        on_ask=_on_ask,
                        existing_engine_session_id=ctrl.session_id,
                        existing_thread_doc=ctrl.thread_doc,
                    )
                    ctrl.thread_doc = updated_doc
                    ctrl.session_id = outcome.engine_session_id
                except PromptCliError as exc:
                    ui_events.put(("turn_error", str(exc)))
                except Exception as exc:
                    ui_events.put(("turn_error", f"Unexpected error: {exc}"))
                finally:
                    ui_events.put(("turn_done", None))

            threading.Thread(target=_worker, daemon=True).start()

        ctrl = TuiController(
            workspace_dir=workspace_dir,
            mode=mode,
            model=model,
            resume_id=resume_id,
            continue_latest=continue_latest,
            root=root,
            turn_executor=_start_turn_worker,
        )

        def _curses_loop(stdscr: Any) -> None:
            curses.curs_set(1)
            stdscr.keypad(True)
            stdscr.timeout(80)
            if curses.has_colors():
                curses.start_color()
                curses.use_default_colors()
                curses.init_pair(1, curses.COLOR_BLACK, curses.COLOR_CYAN)
                curses.init_pair(2, curses.COLOR_BLACK, curses.COLOR_YELLOW)
                curses.init_pair(3, curses.COLOR_BLACK, curses.COLOR_GREEN)
                curses.init_pair(4, curses.COLOR_CYAN, -1)
                curses.init_pair(5, curses.COLOR_YELLOW, -1)

            assistant_buf = ""
            while not ctrl.should_quit:
                while True:
                    try:
                        kind, payload = ui_events.get_nowait()
                    except queue.Empty:
                        break
                    if kind == "assistant_start":
                        assistant_buf = ""
                        ctrl.transcript.append("Codna: ")
                    elif kind == "turn_event":
                        etype = payload.get("type")
                        if etype == "assistant.delta":
                            assistant_buf = str(payload.get("accumulated") or (assistant_buf + str(payload.get("delta") or "")))
                            while ctrl.transcript and ctrl.transcript[-1].startswith("Codna: "):
                                ctrl.transcript.pop()
                            for ln in assistant_buf.splitlines() or [""]:
                                ctrl.transcript.append(f"Codna: {ln}")
                        elif etype == "tool.started":
                            ctrl.transcript.append(f"  ▸ Running {payload.get('tool', 'tool')}...")
                        elif etype == "turn.completed":
                            if isinstance(payload.get("cost_usd"), (int, float)):
                                ctrl.cost_usd += float(payload["cost_usd"])
                            if isinstance(payload.get("context_tokens"), int):
                                ctrl.context_tokens = int(payload["context_tokens"])
                    elif kind == "ask_prompt":
                        ctrl.pending_ask = payload
                    elif kind == "turn_error":
                        ctrl.transcript.append(f"  [error] {payload}")
                    elif kind == "turn_done":
                        ctrl.active_turn = False

                if ctrl.open_dashboard_requested:
                    ctrl.open_dashboard_requested = False
                    attached = run_dashboard_curses(root=root, sidecar_base_url=handle.url)
                    stdscr.keypad(True)
                    stdscr.timeout(80)
                    curses.curs_set(1)
                    if attached is not None and attached.kind == "thread":
                        try:
                            rec = load_session_by_id(attached.id, root=root)
                            ctrl.thread_id = rec.session_id
                            ctrl.session_id = rec.engine_session_id
                            ctrl._rebuild_transcript_from_messages(rec.messages)
                        except Exception:
                            pass

                stdscr.erase()
                max_y, max_x = stdscr.getmaxyx()
                if max_y < 6 or max_x < 24:
                    stdscr.addnstr(0, 0, "Resize terminal", max_x - 1)
                    stdscr.refresh()
                    if stdscr.getch() == ord("q"):
                        break
                    continue

                mode_pair = {MODE_AGENT: 1, MODE_PLAN: 2, MODE_ASK: 3}.get(ctrl.mode, 1)
                badge_attr = curses.color_pair(mode_pair) | curses.A_BOLD if curses.has_colors() else curses.A_REVERSE
                badge = f" {ctrl.mode.upper()} "
                stdscr.addnstr(0, 0, badge, max_x - 1, badge_attr)
                nav = f" Shift+Tab: mode · /: commands · Esc: {ctrl.input_mode} · Ctrl+\\: dashboard · Ctrl+B: bg "
                stdscr.addnstr(0, len(badge), nav.ljust(max(1, max_x - len(badge) - 1)), max(1, max_x - len(badge) - 1), curses.A_REVERSE)

                slash_matches = ctrl.active_slash_matches[:6]
                popup_h = len(slash_matches) if slash_matches else (2 if ctrl.pending_ask else 0)
                transcript_h = max(1, max_y - 3 - popup_h)

                total_lines = len(ctrl.transcript)
                end_idx = max(0, total_lines - ctrl.scroll_offset)
                visible = ctrl.transcript[max(0, end_idx - transcript_h):end_idx]

                for idx, line in enumerate(visible):
                    attr = curses.color_pair(4) if (curses.has_colors() and line.startswith("Codna:")) else curses.A_NORMAL
                    stdscr.addnstr(1 + idx, 0, line, max_x - 1, attr)

                popup_top = 1 + transcript_h
                if ctrl.pending_ask is not None:
                    ask_attr = curses.color_pair(5) | curses.A_BOLD if curses.has_colors() else curses.A_BOLD
                    stdscr.addnstr(popup_top, 0, f" Tool Approval ({ctrl.pending_ask.ask_type}): {ctrl.pending_ask.summary}", max_x - 1, ask_attr)
                    stdscr.addnstr(popup_top + 1, 0, " [y / 1] Allow   [n / 2] Deny   [a] Always allow in session", max_x - 1, curses.A_REVERSE)
                elif slash_matches:
                    for s_idx, spec in enumerate(slash_matches):
                        sel_attr = curses.A_REVERSE if s_idx == (ctrl.slash_index % len(slash_matches)) else (curses.color_pair(5) if curses.has_colors() else curses.A_NORMAL)
                        tag = "[skill]" if spec.kind == "skill" else ""
                        stdscr.addnstr(popup_top + s_idx, 0, f" /{spec.name:<14} {tag:<8} {spec.description}".ljust(max_x - 1), max_x - 1, sel_attr)

                composer_row = max_y - 2
                if ctrl.input_mode == "scroll":
                    stdscr.addnstr(composer_row, 0, f" [SCROLL +{ctrl.scroll_offset}] j/k/g/G/Ctrl+U/Ctrl+D · /: search · i/Enter: insert".ljust(max_x - 1), max_x - 1, curses.A_BOLD)
                elif ctrl.input_mode == "search":
                    stdscr.addnstr(composer_row, 0, f" /{ctrl.search_query}".ljust(max_x - 1), max_x - 1, curses.A_BOLD)
                else:
                    comp_text = f"{'⟳ ' if ctrl.active_turn else '❯ '}{ctrl.composer}"
                    stdscr.addnstr(composer_row, 0, comp_text[-(max_x - 2):], max_x - 1)

                stdscr.addnstr(max_y - 1, 0, f" {ctrl.compute_statusline()}".ljust(max_x - 1), max_x - 1, curses.A_REVERSE)
                if ctrl.input_mode == "insert":
                    curses.curs_set(1)
                    try:
                        stdscr.move(composer_row, min(max_x - 2, 2 + len(ctrl.composer)))
                    except curses.error:
                        pass
                else:
                    curses.curs_set(0)
                stdscr.refresh()

                ch = stdscr.getch()
                if ch == -1:
                    continue
                if ch == 3:
                    ctrl.should_quit = True
                    break
                if ch in (curses.KEY_BTAB, 353):
                    ctrl.handle_key("KEY_BTAB", page_step=max(3, transcript_h // 2))
                elif ch == curses.KEY_UP:
                    ctrl.handle_key("KEY_UP", page_step=max(3, transcript_h // 2))
                elif ch == curses.KEY_DOWN:
                    ctrl.handle_key("KEY_DOWN", page_step=max(3, transcript_h // 2))
                elif ch in (curses.KEY_BACKSPACE, 127, 8):
                    ctrl.handle_key("KEY_BACKSPACE")
                elif ch in (curses.KEY_ENTER, 10, 13):
                    ctrl.handle_key("KEY_ENTER")
                elif 0 <= ch <= 255:
                    ctrl.handle_key(chr(ch), page_step=max(3, transcript_h // 2))

        curses.wrapper(_curses_loop)
    return 0


def cmd_tui(args: argparse.Namespace) -> int:
    return run_tui(
        workspace_dir=getattr(args, "workspace", None) or os.getcwd(),
        mode=getattr(args, "mode", MODE_AGENT) or MODE_AGENT,
        model=getattr(args, "model", None),
        resume_id=getattr(args, "resume", None),
        continue_latest=bool(getattr(args, "continue_session", False)),
        sidecar_url=getattr(args, "sidecar_url", None),
    )


def register_tui(subparsers: Any) -> None:
    p = subparsers.add_parser("tui", help="Open the interactive fullscreen Codna Terminal UI.")
    p.add_argument("-C", "--workspace", default=None, help="Workspace directory (default: cwd)")
    p.add_argument("-c", "--continue", dest="continue_session", action="store_true", help="Resume latest session")
    p.add_argument("-r", "--resume", default=None, help="Resume specific session or thread ID")
    p.add_argument("--mode", choices=list(MODES), default=MODE_AGENT, help="Initial mode")
    p.add_argument("--model", default=None, help="Model override")
    p.add_argument("--sidecar-url", default=None, help="Explicit running codna-sidecar URL")
    p.set_defaults(func=cmd_tui)
