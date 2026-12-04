"""Codna interactive Terminal UI, Multi-Agent Dashboard, Custom Status Line, and OSC 52 PTY wrapper."""
from __future__ import annotations

from .app import TuiController, cmd_tui, cycle_mode, discover_slash_commands, register_tui, run_tui
from .dashboard import (
    DASHBOARD_STATES,
    DashboardEntry,
    DashboardSnapshot,
    build_dashboard_snapshot,
    cmd_dashboard,
    register_dashboard,
)
from .statusline import (
    StatusLineContext,
    build_osc52_sequence,
    cmd_wrap,
    extract_osc52_payloads,
    load_statusline_command,
    register_wrap,
    render_statusline,
)

__all__ = [
    "DASHBOARD_STATES",
    "DashboardEntry",
    "DashboardSnapshot",
    "StatusLineContext",
    "TuiController",
    "build_dashboard_snapshot",
    "build_osc52_sequence",
    "cmd_dashboard",
    "cmd_tui",
    "cmd_wrap",
    "cycle_mode",
    "discover_slash_commands",
    "extract_osc52_payloads",
    "load_statusline_command",
    "register_dashboard",
    "register_tui",
    "register_wrap",
    "render_statusline",
    "run_tui",
]
