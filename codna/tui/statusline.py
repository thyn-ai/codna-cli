"""Custom status line evaluation and OSC 52 PTY clipboard wrapper (`codna wrap`).

Reads `~/.codna/settings.json` or `.codna/settings.json` for `statusLine.command`,
executes the command with a bounded timeout passing JSON context on stdin, and returns
its single-line ANSI/text output for the TUI footer.

Also implements `codna wrap -- <cmd>` PTY helper forwarding OSC 52 clipboard sequences
transparently across nested shells, ssh, or tmux sessions.
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import selectors
import shutil
import signal
import subprocess
import sys
from typing import Any, Callable, Mapping

from ..sessions_cli import state_root

__all__ = [
    "OSC52_PATTERN",
    "StatusLineContext",
    "WrapError",
    "build_osc52_sequence",
    "cmd_wrap",
    "extract_osc52_payloads",
    "load_statusline_command",
    "register_wrap",
    "render_statusline",
    "run_pty_wrapped",
]

DEFAULT_STATUSLINE_TIMEOUT_S = 1.5
MAX_STATUSLINE_CHARS = 512

# Matches `\x1b]52;<selection>;<base64>\x07` or `\x1b]52;<selection>;<base64>\x1b\\`
OSC52_PATTERN = re.compile(
    rb"\x1b\]52;([cps0-7]*);([A-Za-z0-9+/=]+)(?:\x07|\x1b\\)"
)


class WrapError(RuntimeError):
    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.details = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": {
                "code": self.code,
                "message": str(self),
                "details": self.details,
            }
        }


@dataclass(frozen=True)
class StatusLineContext:
    session_id: str
    model: str | None
    mode: str
    cwd: str
    git_branch: str | None
    context_tokens: int
    cost_usd: float

    def to_json_bytes(self) -> bytes:
        payload = {
            "session_id": self.session_id,
            "model": self.model or "default",
            "mode": self.mode,
            "cwd": self.cwd,
            "git_branch": self.git_branch,
            "context_tokens": int(self.context_tokens),
            "cost_usd": round(float(self.cost_usd), 6),
        }
        return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def _read_settings_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file() or path.is_symlink():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def load_statusline_command(
    workspace_dir: str | Path,
    *,
    user_root: Path | None = None,
) -> str | None:
    """Resolve `statusLine.command` with project `.codna/settings.json` overriding `~/.codna/settings.json`."""
    ws = Path(workspace_dir).expanduser().resolve()
    candidates = [
        ws / ".codna" / "settings.json",
        (user_root if user_root is not None else state_root()) / "settings.json",
    ]
    for candidate in candidates:
        doc = _read_settings_json(candidate)
        if not doc:
            continue
        sl = doc.get("statusLine")
        if isinstance(sl, str) and sl.strip():
            return sl.strip()
        if isinstance(sl, Mapping):
            cmd = sl.get("command")
            if isinstance(cmd, str) and cmd.strip():
                return cmd.strip()
    return None


def default_statusline_text(ctx: StatusLineContext) -> str:
    branch_part = f" · {ctx.git_branch}" if ctx.git_branch else ""
    model_part = ctx.model or "auto"
    cost_part = f"${ctx.cost_usd:.4f}" if ctx.cost_usd > 0 else "$0.00"
    tokens_part = f"{ctx.context_tokens:,} tok" if ctx.context_tokens > 0 else "0 tok"
    return f"[{ctx.mode.upper()}] {model_part}{branch_part} · {tokens_part} · {cost_part}"


def render_statusline(
    ctx: StatusLineContext,
    *,
    command: str | None = None,
    user_root: Path | None = None,
    timeout_s: float = DEFAULT_STATUSLINE_TIMEOUT_S,
) -> str:
    """Execute custom `statusLine.command` if configured; fall back cleanly on absent/non-zero/timeout."""
    resolved_cmd = command if command is not None else load_statusline_command(ctx.cwd, user_root=user_root)
    if not resolved_cmd:
        return default_statusline_text(ctx)

    shell_bin = shutil.which("sh") or "/bin/sh"
    try:
        completed = subprocess.run(
            [shell_bin, "-c", resolved_cmd],
            input=ctx.to_json_bytes(),
            capture_output=True,
            timeout=max(0.1, float(timeout_s)),
            cwd=ctx.cwd if Path(ctx.cwd).is_dir() else None,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return default_statusline_text(ctx)

    if completed.returncode != 0:
        return default_statusline_text(ctx)

    decoded = completed.stdout.decode("utf-8", errors="replace")
    for line in decoded.splitlines():
        cleaned = line.rstrip("\r\n")
        if cleaned.strip():
            return cleaned[:MAX_STATUSLINE_CHARS]
    return default_statusline_text(ctx)


def build_osc52_sequence(text: str, *, selection: str = "c", tmux_passthrough: bool | None = None) -> bytes:
    """Encode `text` as an OSC 52 clipboard escape sequence (with optional tmux DCS passthrough)."""
    encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
    use_tmux = bool(os.environ.get("TMUX")) if tmux_passthrough is None else tmux_passthrough
    if use_tmux:
        seq = f"\x1bPtmux;\x1b\x1b]52;{selection};{encoded}\x07\x1b\\"
    else:
        seq = f"\x1b]52;{selection};{encoded}\x07"
    return seq.encode("ascii")


def extract_osc52_payloads(data: bytes) -> list[tuple[str, str]]:
    """Decode `(selection, decoded_utf8_text)` pairs from raw terminal output bytes."""
    results: list[tuple[str, str]] = []
    for match in OSC52_PATTERN.finditer(data):
        sel = match.group(1).decode("ascii", errors="ignore") or "c"
        b64_raw = match.group(2)
        try:
            decoded = base64.b64decode(b64_raw, validate=False).decode("utf-8", errors="replace")
            results.append((sel, decoded))
        except Exception:
            continue
    return results


def _copy_to_local_clipboard(text: str) -> None:
    """Best-effort local OS clipboard sync when OSC 52 is intercepted locally (never invokes Keychain)."""
    if os.environ.get("CODNA_WRAP_NO_LOCAL_CLIPBOARD") == "1":
        return
    if sys.platform == "darwin":
        pbcopy = shutil.which("pbcopy")
        if pbcopy:
            try:
                subprocess.run([pbcopy], input=text.encode("utf-8"), timeout=1.0, check=False)
            except (OSError, subprocess.TimeoutExpired):
                pass
    elif shutil.which("wl-copy"):
        try:
            subprocess.run(["wl-copy"], input=text.encode("utf-8"), timeout=1.0, check=False)
        except (OSError, subprocess.TimeoutExpired):
            pass
    elif shutil.which("xclip"):
        try:
            subprocess.run(
                ["xclip", "-selection", "clipboard"],
                input=text.encode("utf-8"),
                timeout=1.0,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass


def run_pty_wrapped(
    command: list[str],
    *,
    on_clipboard: Callable[[str, str], None] | None = None,
) -> int:
    """Run `command` inside a POSIX PTY, relaying I/O and intercepting/forwarding OSC 52 clipboard frames."""
    if not command:
        raise WrapError("wrap_command_missing", "codna wrap requires a command after `--` (e.g. `codna wrap -- bash`).")

    if os.name == "nt":
        proc = subprocess.run(command, check=False)
        return int(proc.returncode)

    import fcntl
    import pty
    import struct
    import termios
    import tty

    stdin_fd: int | None
    stdout_fd: int | None
    try:
        stdin_fd = sys.stdin.fileno()
    except (AttributeError, OSError, ValueError):
        stdin_fd = None
    try:
        stdout_fd = sys.stdout.fileno()
    except (AttributeError, OSError, ValueError):
        stdout_fd = None

    is_tty = (
        stdin_fd is not None
        and stdout_fd is not None
        and os.isatty(stdin_fd)
        and os.isatty(stdout_fd)
    )

    if not is_tty:
        # Non-interactive pipe fallback: run subprocess, scan output for OSC 52, forward bytes verbatim.
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        assert proc.stdout is not None
        tail = b""
        while True:
            chunk = proc.stdout.read(4096)
            if not chunk:
                break
            if stdout_fd is not None:
                os.write(stdout_fd, chunk)
            else:
                sys.stdout.write(chunk.decode("utf-8", errors="replace"))
                sys.stdout.flush()
            combined = tail + chunk
            for sel, text in extract_osc52_payloads(combined):
                if on_clipboard is not None:
                    on_clipboard(sel, text)
                else:
                    _copy_to_local_clipboard(text)
            tail = combined[-2048:]
        return proc.wait()

    assert stdin_fd is not None and stdout_fd is not None

    orig_attrs = termios.tcgetattr(stdin_fd)
    pid, master_fd = pty.fork()
    if pid == 0:
        try:
            os.execvp(command[0], command)
        except OSError as exc:
            sys.stderr.write(f"codna wrap: failed to exec {command[0]!r}: {exc}\n")
            os._exit(127)

    def _sync_winsize(*_args: Any) -> None:
        try:
            packed = fcntl.ioctl(stdout_fd, termios.TIOCGWINSZ, struct.pack("HHHH", 0, 0, 0, 0))
            fcntl.ioctl(master_fd, termios.TIOCSWINSZ, packed)
        except OSError:
            pass

    _sync_winsize()
    prev_winch = signal.getsignal(signal.SIGWINCH)
    signal.signal(signal.SIGWINCH, _sync_winsize)

    sel = selectors.DefaultSelector()
    sel.register(master_fd, selectors.EVENT_READ)
    sel.register(stdin_fd, selectors.EVENT_READ)
    osc_tail = b""

    try:
        tty.setraw(stdin_fd)
        while True:
            events = sel.select(timeout=0.2)
            for key, _mask in events:
                if key.fd == master_fd:
                    try:
                        data = os.read(master_fd, 8192)
                    except OSError:
                        data = b""
                    if not data:
                        raise EOFError
                    os.write(stdout_fd, data)
                    combined = osc_tail + data
                    for clip_sel, clip_text in extract_osc52_payloads(combined):
                        if on_clipboard is not None:
                            on_clipboard(clip_sel, clip_text)
                        else:
                            _copy_to_local_clipboard(clip_text)
                        if os.environ.get("TMUX"):
                            os.write(stdout_fd, build_osc52_sequence(clip_text, selection=clip_sel, tmux_passthrough=True))
                    osc_tail = combined[-2048:]
                elif key.fd == stdin_fd:
                    try:
                        user_bytes = os.read(stdin_fd, 4096)
                    except OSError:
                        user_bytes = b""
                    if not user_bytes:
                        sel.unregister(stdin_fd)
                        continue
                    os.write(master_fd, user_bytes)
    except EOFError:
        pass
    finally:
        sel.close()
        try:
            termios.tcsetattr(stdin_fd, termios.TCSAFLUSH, orig_attrs)
        except OSError:
            pass
        signal.signal(signal.SIGWINCH, prev_winch)
        try:
            os.close(master_fd)
        except OSError:
            pass

    _, wait_status = os.waitpid(pid, 0)
    if os.WIFEXITED(wait_status):
        return os.WEXITSTATUS(wait_status)
    if os.WIFSIGNALED(wait_status):
        return 128 + os.WTERMSIG(wait_status)
    return 1


def cmd_wrap(args: argparse.Namespace) -> int:
    raw_cmd = list(getattr(args, "wrap_command", None) or [])
    if raw_cmd and raw_cmd[0] == "--":
        raw_cmd = raw_cmd[1:]
    try:
        return run_pty_wrapped(raw_cmd)
    except WrapError as exc:
        print(json.dumps(exc.to_dict(), indent=2), file=sys.stderr)
        return 1


def register_wrap(subparsers: Any) -> None:
    p = subparsers.add_parser(
        "wrap",
        help="Run a command in an OSC 52 clipboard-aware PTY wrapper (`codna wrap -- <cmd>`).",
    )
    p.add_argument(
        "wrap_command",
        nargs=argparse.REMAINDER,
        help="Command and arguments to wrap (prefix with `--`)",
    )
    p.set_defaults(func=cmd_wrap)
