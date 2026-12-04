"""Top-level interactive & Wave-N CLI wiring (`prompt`, `sessions`, `tui`, `dashboard`, `wrap`, `agent`, `worktree`, `plugin`).

Kept in its own module so `codna/cli.py` stays well under the 1,000-line modularity ceiling.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Any

from .acp_cli import register as register_acp
from .platform_wiring import register_platform_commands
from .plugin_cli import register as register_plugin
from .prompt_cli import add_prompt_arguments, cmd_prompt, register as register_prompt
from .sessions_cli import register as register_sessions
from .tui import register_dashboard, register_tui, register_wrap, run_tui
from .worktree_cli import register as register_worktree

__all__ = [
    "dispatch_root_invocation",
    "register_all_interactive_commands",
]


def register_all_interactive_commands(root_parser: argparse.ArgumentParser, subparsers: Any) -> None:
    """Attach top-level `-p`/`--prompt` + session/mode flags and register all interactive subcommands."""
    add_prompt_arguments(root_parser, positional_prompt=False, include_short_prompt_flag=True)
    register_prompt(subparsers)
    register_sessions(subparsers)
    register_tui(subparsers)
    register_dashboard(subparsers)
    register_wrap(subparsers)
    register_acp(subparsers)
    register_worktree(subparsers)
    register_plugin(subparsers)
    register_platform_commands(subparsers)


def dispatch_root_invocation(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> int:
    """Handle `codna` invoked with no subcommand:
    - If `-p`/`--prompt`, `-c`/`--continue`, or `-r`/`--resume` was passed on root: run headless prompt or TUI.
    - If stdin & stdout are an interactive TTY: open fullscreen `codna` TUI!
    - Otherwise (non-TTY with no prompt): print CLI help cleanly and return 0.
    """
    prompt_val = getattr(args, "prompt", None)
    continue_flag = bool(getattr(args, "continue_session", False))
    resume_id = getattr(args, "resume_session", None)
    fork_flag = bool(getattr(args, "fork_session", False))

    if prompt_val is not None:
        return cmd_prompt(args)

    if (continue_flag or resume_id or fork_flag) and sys.stdin.isatty() and sys.stdout.isatty():
        return run_tui(
            workspace_dir=getattr(args, "working_dir", None) or os.getcwd(),
            mode=getattr(args, "prompt_mode", "agent") or "agent",
            model=getattr(args, "prompt_model", None),
            resume_id=resume_id,
            continue_latest=continue_flag,
        )

    if continue_flag or resume_id:
        return cmd_prompt(args)

    if sys.stdin.isatty() and sys.stdout.isatty():
        return run_tui(
            workspace_dir=getattr(args, "working_dir", None) or os.getcwd(),
            mode=getattr(args, "prompt_mode", "agent") or "agent",
            model=getattr(args, "prompt_model", None),
        )

    parser.print_help()
    return 0
