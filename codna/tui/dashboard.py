"""Terminal Multi-Agent Dashboard (`codna dashboard` and `Ctrl+\\` inside TUI).

Scans active and persisted local interactive threads (`~/.codna/threads/`), sidecar
transcripts (`~/.codna/transcripts/`), live `codna-sidecar` sessions (`GET /v1/sessions`
when reachable), and durable runs (`~/.codna/runs/<run>/ledger.ndjson`), grouping them
deterministically into:
  - `Needs input`
  - `Working`
  - `Idle`
  - `Completed`
  - `Failed`

Provides `--json` structured snapshot output and a stdlib `curses` fullscreen TUI view
with `j`/`k` selection, right-side live transcript peek pane, `Enter` to attach/resume
session, `r` to reply inline, and `1`/`2` quick-approve/deny for `Needs input` asks.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Mapping

import httpx

from ..prompt_cli import answer_sidecar_ask, managed_sidecar_url, run_prompt_turn
from ..sessions_cli import (
    InteractiveSessionRecord,
    append_thread_record,
    list_all_sessions,
    state_root,
    threads_dir,
)

__all__ = [
    "DASHBOARD_STATES",
    "DashboardEntry",
    "DashboardSnapshot",
    "build_dashboard_snapshot",
    "cmd_dashboard",
    "format_dashboard_plain",
    "register_dashboard",
    "resolve_dashboard_action",
    "run_dashboard_curses",
]

DASHBOARD_STATES: tuple[str, ...] = (
    "Needs input",
    "Working",
    "Idle",
    "Completed",
    "Failed",
)

_STATE_RANK = {state: idx for idx, state in enumerate(DASHBOARD_STATES)}


@dataclass
class DashboardEntry:
    id: str
    kind: str  # "thread" | "sidecar" | "durable_run"
    title: str
    state: str  # one of DASHBOARD_STATES
    workspace: str
    mode: str
    updated_at: float
    session_id: str | None = None
    pending_ask_id: str | None = None
    pending_ask_type: str | None = None
    pending_ask_summary: str | None = None
    sidecar_base_url: str | None = None
    cost_usd: float = 0.0
    transcript_lines: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "state": self.state,
            "workspace": self.workspace,
            "mode": self.mode,
            "updated_at": self.updated_at,
            "session_id": self.session_id,
            "pending_ask_id": self.pending_ask_id,
            "pending_ask_type": self.pending_ask_type,
            "pending_ask_summary": self.pending_ask_summary,
            "sidecar_base_url": self.sidecar_base_url,
            "cost_usd": round(self.cost_usd, 6),
            "transcript_preview": self.transcript_lines[-20:],
        }


@dataclass
class DashboardSnapshot:
    generated_at: float
    entries: list[DashboardEntry]

    def grouped(self) -> dict[str, list[DashboardEntry]]:
        groups: dict[str, list[DashboardEntry]] = {s: [] for s in DASHBOARD_STATES}
        for entry in self.entries:
            bucket = entry.state if entry.state in groups else "Idle"
            groups[bucket].append(entry)
        return groups

    def to_dict(self) -> dict[str, Any]:
        grouped = self.grouped()
        return {
            "generated_at": self.generated_at,
            "counts": {state: len(items) for state, items in grouped.items()},
            "total": len(self.entries),
            "groups": {
                state: [item.to_dict() for item in items]
                for state, items in grouped.items()
            },
            "entries": [e.to_dict() for e in self.entries],
        }


def _runs_dir(root: Path | None = None) -> Path:
    override = os.environ.get("CODNA_DURABLE_RUNS_ROOT", "").strip()
    if override and root is None:
        return Path(override).expanduser().resolve()
    base = root if root is not None else state_root()
    return base / "runs"


def _discover_sidecar_url(explicit_url: str | None = None) -> str | None:
    if explicit_url and explicit_url.strip():
        return explicit_url.strip().rstrip("/")
    env_url = os.environ.get("CODNA_SIDECAR_URL", "").strip()
    return env_url.rstrip("/") if env_url else None


def _fetch_sidecar_sessions(base_url: str | None) -> dict[str, dict[str, Any]]:
    if not base_url:
        return {}
    headers: dict[str, str] = {"Accept": "application/json"}
    token = os.environ.get("AGENT_CORE_AUTH_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        resp = httpx.get(f"{base_url}/v1/sessions", headers=headers, timeout=1.0)
        if resp.status_code >= 400:
            return {}
        payload = resp.json()
    except Exception:
        return {}
    items = payload.get("sessions") if isinstance(payload, Mapping) else payload
    out: dict[str, dict[str, Any]] = {}
    if isinstance(items, list):
        for item in items:
            if isinstance(item, dict):
                sid = str(item.get("session_id") or item.get("id") or "").strip()
                if sid:
                    out[sid] = item
    return out


def _map_record_state(
    rec: InteractiveSessionRecord,
    live: Mapping[str, Any] | None,
) -> tuple[str, str | None, str | None, str | None]:
    if live:
        asks = live.get("asks") or live.get("pending_asks")
        if isinstance(asks, list) and asks:
            first = asks[0] if isinstance(asks[0], Mapping) else {}
            return (
                "Needs input",
                str(first.get("ask_id") or "") or None,
                str(first.get("kind") or first.get("tool") or "ask"),
                str(first.get("prompt") or first.get("question") or "Approval required")[:160],
            )
        lstatus = str(live.get("status") or live.get("state") or "").lower()
        if lstatus in ("running", "working", "streaming", "in_progress"):
            return ("Working", None, None, None)
        if lstatus in ("failed", "error"):
            return ("Failed", None, None, None)

    if rec.pending_ask:
        return (
            "Needs input",
            str(rec.pending_ask.get("ask_id") or "") or None,
            str(rec.pending_ask.get("kind") or rec.pending_ask.get("tool") or "ask"),
            str(rec.pending_ask.get("prompt") or "Approval required")[:160],
        )

    st = rec.status.lower()
    if st in ("needs-input", "needs_input", "waiting_approval", "awaiting_input"):
        return ("Needs input", None, "ask", "Waiting for user input")
    if st in ("working", "running", "streaming"):
        return ("Working", None, None, None)
    if st in ("failed", "error"):
        return ("Failed", None, None, None)
    if st in ("completed", "done"):
        return ("Completed", None, None, None)
    return ("Idle", None, None, None)


def _format_record_transcript(rec: InteractiveSessionRecord) -> list[str]:
    lines: list[str] = []
    for msg in rec.messages[-30:]:
        prefix = "You: " if msg.get("role") == "user" else "Codna: "
        for row in (msg.get("content") or "").splitlines() or [""]:
            lines.append(f"{prefix}{row}")
    return lines[-60:]


def _scan_durable_run_entry(run_dir: Path) -> DashboardEntry | None:
    ledger_file = run_dir / "ledger.ndjson"
    if not ledger_file.is_file() or ledger_file.is_symlink():
        return None
    run_id = run_dir.name
    workspace = ""
    title = run_id
    state = "Working"
    updated_s = ledger_file.stat().st_mtime
    cost_usd = 0.0
    pending_ask_id: str | None = None
    pending_ask_summary: str | None = None
    preview: list[str] = []

    try:
        raw_lines = ledger_file.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    if not raw_lines:
        return None

    awaiting_approval = False
    for raw in raw_lines:
        raw_s = raw.strip()
        if not raw_s:
            continue
        try:
            rec = json.loads(raw_s)
        except ValueError:
            continue
        if not isinstance(rec, Mapping):
            continue
        kind = str(rec.get("kind") or "")
        ts = rec.get("ts")
        if isinstance(ts, (int, float)):
            updated_s = float(ts) / 1000.0 if float(ts) > 1e11 else float(ts)
        payload = rec.get("payload") if isinstance(rec.get("payload"), Mapping) else {}
        if kind == "run.started":
            workspace = str(payload.get("workspace") or payload.get("repo_dir") or workspace)
            brief = str(payload.get("brief") or payload.get("prompt") or "").strip()
            if brief:
                title = brief.splitlines()[0][:80]
            preview.append(f"[run.started] {title}")
        elif kind == "task.started":
            task_id = str(rec.get("task_id") or payload.get("task_id") or "task")
            preview.append(f"[task.started] {task_id}")
        elif kind == "approval.requested":
            awaiting_approval = True
            pending_ask_id = str(payload.get("approval_id") or rec.get("task_id") or "approval")
            pending_ask_summary = str(payload.get("reason") or payload.get("summary") or "Approval required")[:160]
            preview.append(f"[approval.requested] {pending_ask_summary}")
        elif kind == "approval.granted":
            awaiting_approval = False
            pending_ask_id = None
            pending_ask_summary = None
            preview.append("[approval.granted]")
        elif kind == "turn.finished":
            c = payload.get("cost_usd")
            if isinstance(c, (int, float)):
                cost_usd += float(c)
        elif kind == "budget.updated":
            spent = payload.get("spent_usd")
            if isinstance(spent, (int, float)):
                cost_usd = max(cost_usd, float(spent))
        elif kind == "run.finished":
            verdict = str(payload.get("status") or payload.get("outcome") or payload.get("verdict") or "completed").lower()
            state = "Failed" if verdict in ("failed", "error", "cancelled", "canceled", "aborted", "rejected") else "Completed"
            preview.append(f"[run.finished] {verdict}")

    if awaiting_approval and state == "Working":
        state = "Needs input"

    return DashboardEntry(
        id=run_id,
        kind="durable_run",
        title=title,
        state=state,
        workspace=workspace,
        mode="durable",
        updated_at=updated_s,
        pending_ask_id=pending_ask_id,
        pending_ask_type="durable_approval" if pending_ask_id else None,
        pending_ask_summary=pending_ask_summary,
        cost_usd=cost_usd,
        transcript_lines=preview[-40:],
    )


def build_dashboard_snapshot(
    *,
    root: Path | None = None,
    sidecar_base_url: str | None = None,
) -> DashboardSnapshot:
    resolved_url = _discover_sidecar_url(sidecar_base_url)
    live_sessions = _fetch_sidecar_sessions(resolved_url)
    seen_engine_ids: set[str] = set()
    entries: list[DashboardEntry] = []

    for rec in list_all_sessions(root=root):
        live = live_sessions.get(rec.engine_session_id) if rec.engine_session_id else live_sessions.get(rec.session_id)
        if rec.engine_session_id:
            seen_engine_ids.add(rec.engine_session_id)
        seen_engine_ids.add(rec.session_id)
        state, ask_id, ask_type, ask_summary = _map_record_state(rec, live)
        entries.append(
            DashboardEntry(
                id=rec.session_id,
                kind="thread" if rec.source == "thread" else "sidecar",
                title=rec.title[:80],
                state=state,
                workspace=rec.repo_dir,
                mode=rec.mode,
                updated_at=rec.updated_at_ms / 1000.0 if rec.updated_at_ms > 0 else 0.0,
                session_id=rec.engine_session_id or rec.session_id,
                pending_ask_id=ask_id,
                pending_ask_type=ask_type,
                pending_ask_summary=ask_summary,
                sidecar_base_url=resolved_url if live else None,
                transcript_lines=_format_record_transcript(rec),
            )
        )

    for sid, live in live_sessions.items():
        if sid in seen_engine_ids:
            continue
        dummy = InteractiveSessionRecord(
            session_id=sid,
            engine_session_id=sid,
            title=str(live.get("title") or f"Sidecar {sid[:12]}"),
            repo_dir=str(live.get("working_dir") or live.get("workspace_path") or ""),
            branch=None,
            mode=str(live.get("mode") or "agent"),
            permission="default",
            provider=None,
            model=None,
            status=str(live.get("status") or "idle"),
            created_at_ms=int(time.time() * 1000),
            updated_at_ms=int(time.time() * 1000),
        )
        state, ask_id, ask_type, ask_summary = _map_record_state(dummy, live)
        entries.append(
            DashboardEntry(
                id=sid,
                kind="sidecar",
                title=dummy.title,
                state=state,
                workspace=dummy.repo_dir,
                mode=dummy.mode,
                updated_at=time.time(),
                session_id=sid,
                pending_ask_id=ask_id,
                pending_ask_type=ask_type,
                pending_ask_summary=ask_summary,
                sidecar_base_url=resolved_url,
                transcript_lines=[f"Live sidecar session {sid}"],
            )
        )

    rdir = _runs_dir(root)
    if rdir.is_dir():
        for child in sorted(rdir.iterdir()):
            if child.is_dir() and not child.is_symlink():
                run_entry = _scan_durable_run_entry(child)
                if run_entry is not None:
                    entries.append(run_entry)

    entries.sort(key=lambda e: (_STATE_RANK.get(e.state, 99), -e.updated_at, e.id))
    return DashboardSnapshot(generated_at=time.time(), entries=entries)


def resolve_dashboard_action(
    entry: DashboardEntry,
    *,
    action: str,  # "approve" | "deny" | "reply"
    reply_text: str = "",
    root: Path | None = None,
) -> tuple[bool, str]:
    """Execute quick approve/deny (`1`/`2`) or inline reply (`r`)."""
    if action in ("approve", "deny"):
        approved = action == "approve"
        if entry.sidecar_base_url and entry.session_id and entry.pending_ask_id:
            token = os.environ.get("AGENT_CORE_AUTH_TOKEN", "").strip() or None
            try:
                answer_sidecar_ask(
                    entry.sidecar_base_url,
                    entry.session_id,
                    entry.pending_ask_id,
                    approved=approved,
                    auth_token=token,
                )
            except Exception as exc:
                return (False, f"Sidecar ask resolution failed: {exc}")

        if entry.kind == "thread":
            tpath = threads_dir(root) / f"{entry.id}.json"
            if tpath.is_file():
                try:
                    doc = json.loads(tpath.read_text(encoding="utf-8"))
                    append_thread_record(
                        doc,
                        {
                            "type": "turn.ask_resolved",
                            "ask_id": entry.pending_ask_id or "",
                            "approved": approved,
                        },
                        status="working" if approved else "idle",
                        root=root,
                        flush=True,
                    )
                except Exception:
                    pass
        return (True, f"{'APPROVED' if approved else 'DENIED'} {entry.id}")

    if action == "reply":
        cleaned = reply_text.strip()
        if not cleaned:
            return (False, "Empty reply ignored.")
        if entry.kind in ("thread", "sidecar"):
            try:
                with managed_sidecar_url(explicit_url=entry.sidecar_base_url) as handle:
                    outcome, _ = run_prompt_turn(
                        prompt=cleaned,
                        working_dir=entry.workspace or os.getcwd(),
                        sidecar_url=handle.url,
                        auth_token=handle.auth_token,
                        mode=entry.mode if entry.mode in ("ask", "plan", "agent") else "agent",
                        resume_session_id=entry.id,
                        state_root_dir=root,
                    )
                if outcome.error is None:
                    return (True, f"Replied to {entry.id}")
                return (False, str(outcome.error.get("message") or "Reply failed"))
            except Exception as exc:
                return (False, f"Reply failed: {exc}")
        return (False, f"Inline reply not supported for {entry.kind}")

    return (False, f"Unknown action: {action}")


def run_dashboard_curses(
    *,
    root: Path | None = None,
    sidecar_base_url: str | None = None,
    on_attach: Callable[[DashboardEntry], None] | None = None,
) -> DashboardEntry | None:
    import curses

    attached: list[DashboardEntry | None] = [None]

    def _main(stdscr: Any) -> None:
        curses.curs_set(0)
        stdscr.keypad(True)
        stdscr.timeout(1500)
        if curses.has_colors():
            curses.start_color()
            curses.use_default_colors()
            curses.init_pair(1, curses.COLOR_YELLOW, -1)
            curses.init_pair(2, curses.COLOR_CYAN, -1)
            curses.init_pair(3, curses.COLOR_WHITE, -1)
            curses.init_pair(4, curses.COLOR_GREEN, -1)
            curses.init_pair(5, curses.COLOR_RED, -1)
            curses.init_pair(6, curses.COLOR_BLACK, curses.COLOR_CYAN)

        state_color = {"Needs input": 1, "Working": 2, "Idle": 3, "Completed": 4, "Failed": 5}
        selected = 0
        banner = "j/k: move · Enter: attach · r: reply · 1: approve · 2: deny · R: refresh · q/Ctrl+\\: close"
        snapshot = build_dashboard_snapshot(root=root, sidecar_base_url=sidecar_base_url)

        while True:
            stdscr.erase()
            max_y, max_x = stdscr.getmaxyx()
            if max_y < 6 or max_x < 30:
                stdscr.addnstr(0, 0, "Terminal too small", max_x - 1)
                stdscr.refresh()
                if stdscr.getch() in (ord("q"), 27, 28):
                    break
                continue

            entries = snapshot.entries
            selected = max(0, min(selected, len(entries) - 1)) if entries else 0
            counts = snapshot.to_dict()["counts"]
            hdr = (
                f" CODNA DASHBOARD | Needs input: {counts['Needs input']} · Working: {counts['Working']} · "
                f"Idle: {counts['Idle']} · Completed: {counts['Completed']} · Failed: {counts['Failed']} "
            )
            hdr_attr = curses.color_pair(6) | curses.A_BOLD if curses.has_colors() else curses.A_REVERSE
            stdscr.addnstr(0, 0, hdr.ljust(max_x - 1), max_x - 1, hdr_attr)

            left_w = max(28, int(max_x * 0.44))
            right_x = left_w + 1
            right_w = max(10, max_x - right_x - 1)
            body_h = max_y - 3

            for row in range(1, max_y - 1):
                try:
                    stdscr.addch(row, left_w, curses.ACS_VLINE)
                except curses.error:
                    pass

            if not entries:
                stdscr.addnstr(2, 2, "No sessions or runs found.", left_w - 3)
            else:
                row = 1
                last_state = None
                for idx, item in enumerate(entries):
                    if row >= body_h + 1:
                        break
                    if item.state != last_state:
                        last_state = item.state
                        cp = curses.color_pair(state_color.get(item.state, 3)) | curses.A_BOLD if curses.has_colors() else curses.A_BOLD
                        stdscr.addnstr(row, 1, f"▾ {item.state.upper()}", left_w - 2, cp)
                        row += 1
                        if row >= body_h + 1:
                            break
                    marker = "▸" if idx == selected else " "
                    stdscr.addnstr(
                        row,
                        2,
                        f"{marker} [{item.mode[:5]}] {item.title}".ljust(left_w - 3),
                        left_w - 3,
                        curses.A_REVERSE if idx == selected else curses.A_NORMAL,
                    )
                    row += 1

                active = entries[selected]
                meta = [
                    f"ID:        {active.id}",
                    f"State:     {active.state} ({active.kind})",
                    f"Mode:      {active.mode}   Cost: ${active.cost_usd:.4f}",
                    f"Workspace: {active.workspace or '(default)'}",
                ]
                if active.pending_ask_summary:
                    meta.append(f"Ask [1=Allow / 2=Deny]: {active.pending_ask_summary}")
                meta.append("─" * min(right_w, 48))

                r_row = 1
                for mline in meta:
                    if r_row >= body_h + 1:
                        break
                    stdscr.addnstr(r_row, right_x + 1, mline, right_w - 1, curses.A_BOLD if r_row <= 2 else curses.A_NORMAL)
                    r_row += 1
                avail = max(0, body_h + 1 - r_row)
                for tline in (active.transcript_lines[-avail:] if avail > 0 else []):
                    if r_row >= body_h + 1:
                        break
                    stdscr.addnstr(r_row, right_x + 1, tline, right_w - 1)
                    r_row += 1

            stdscr.addnstr(max_y - 1, 0, f" {banner}".ljust(max_x - 1), max_x - 1, curses.A_REVERSE)
            stdscr.refresh()

            ch = stdscr.getch()
            if ch == -1:
                snapshot = build_dashboard_snapshot(root=root, sidecar_base_url=sidecar_base_url)
                continue
            if ch in (ord("q"), 27, 28):
                break
            if ch in (ord("j"), curses.KEY_DOWN) and entries:
                selected = min(len(entries) - 1, selected + 1)
            elif ch in (ord("k"), curses.KEY_UP) and entries:
                selected = max(0, selected - 1)
            elif ch == ord("R"):
                snapshot = build_dashboard_snapshot(root=root, sidecar_base_url=sidecar_base_url)
                banner = "Refreshed."
            elif ch in (10, 13, curses.KEY_ENTER) and entries:
                attached[0] = entries[selected]
                if on_attach is not None:
                    on_attach(entries[selected])
                break
            elif ch in (ord("1"), ord("2")) and entries:
                chosen = entries[selected]
                if chosen.state != "Needs input":
                    banner = f"{chosen.id} has no pending input prompt."
                else:
                    _, banner = resolve_dashboard_action(
                        chosen,
                        action="approve" if ch == ord("1") else "deny",
                        root=root,
                    )
                    snapshot = build_dashboard_snapshot(root=root, sidecar_base_url=sidecar_base_url)
            elif ch == ord("r") and entries:
                chosen = entries[selected]
                curses.echo()
                curses.curs_set(1)
                stdscr.timeout(-1)
                pfx = f" Reply to {chosen.id}: "
                stdscr.addnstr(max_y - 1, 0, pfx.ljust(max_x - 1), max_x - 1, curses.A_REVERSE)
                try:
                    raw_reply = stdscr.getstr(max_y - 1, min(len(pfx), max_x - 2), max(1, max_x - len(pfx) - 2))
                    reply_str = raw_reply.decode("utf-8", errors="replace").strip()
                except Exception:
                    reply_str = ""
                finally:
                    curses.noecho()
                    curses.curs_set(0)
                    stdscr.timeout(1500)
                if reply_str:
                    _, banner = resolve_dashboard_action(chosen, action="reply", reply_text=reply_str, root=root)
                    snapshot = build_dashboard_snapshot(root=root, sidecar_base_url=sidecar_base_url)
                else:
                    banner = "Reply cancelled."

    curses.wrapper(_main)
    return attached[0]


def format_dashboard_plain(snapshot: DashboardSnapshot) -> str:
    lines = ["Codna Multi-Agent Dashboard", "=" * 27]
    if not snapshot.entries:
        lines.append("No active or persisted sessions found.")
        return "\n".join(lines)
    for state, items in snapshot.grouped().items():
        if not items:
            continue
        lines.append(f"\n[{state}] ({len(items)})")
        for item in items:
            ask_note = f" — ASK: {item.pending_ask_summary}" if item.pending_ask_summary else ""
            lines.append(f"  {item.id:<28} {item.mode:<8} {item.title}{ask_note}")
    return "\n".join(lines)


def cmd_dashboard(args: argparse.Namespace) -> int:
    as_json = bool(getattr(args, "json", False))
    sidecar_url = getattr(args, "sidecar_url", None)
    snapshot = build_dashboard_snapshot(sidecar_base_url=sidecar_url)
    if as_json:
        print(json.dumps(snapshot.to_dict(), indent=2))
        return 0
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        print(format_dashboard_plain(snapshot))
        return 0
    attached = run_dashboard_curses(sidecar_base_url=sidecar_url)
    if attached is not None and attached.kind in ("thread", "sidecar"):
        from .app import run_tui

        return run_tui(
            workspace_dir=attached.workspace or os.getcwd(),
            resume_id=attached.id,
            mode=attached.mode if attached.mode in ("ask", "plan", "agent") else "agent",
            sidecar_url=sidecar_url,
        )
    return 0


def register_dashboard(subparsers: Any) -> None:
    p = subparsers.add_parser(
        "dashboard",
        help="Open the Multi-Agent Terminal Dashboard (`Ctrl+\\` inside TUI) or dump `--json`.",
    )
    p.add_argument("--json", action="store_true", help="Output structured JSON snapshot and exit")
    p.add_argument("--sidecar-url", default=None, help="Optional running codna-sidecar URL")
    p.set_defaults(func=cmd_dashboard)
