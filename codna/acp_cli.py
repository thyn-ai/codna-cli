"""Agent Client Protocol (`ACP`) CLI (`codna agent {stdio,install-jetbrains,install-zed}`).

- `codna agent stdio`: Ensures an ephemeral or active loopback `codna-sidecar` is running
  and launches `agent-core/vendor/cline/algenta/acp-stdio-server.ts` over stdio.
- `codna agent install-jetbrains [--dry-run] [--print] [--config-path ...]`: Generates or
  merges the Codna ACP agent server block into `~/.jetbrains/acp.json`.
- `codna agent install-zed [--dry-run] [--print] [--config-path ...]`: Generates or merges
  the Codna ACP agent server block into `~/.config/zed/settings.json`.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Mapping

from .prompt_cli import PromptCliError, managed_sidecar_url

__all__ = [
    "AcpCliError",
    "build_jetbrains_acp_config",
    "build_zed_acp_config",
    "cmd_agent",
    "install_editor_acp_config",
    "locate_acp_stdio_script",
    "register",
]


class AcpCliError(RuntimeError):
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


def locate_acp_stdio_script() -> Path:
    override = os.environ.get("CODNA_ACP_STDIO_SCRIPT", "").strip()
    if override:
        candidate = Path(override).expanduser().resolve()
        if candidate.is_file():
            return candidate
        raise AcpCliError(
            "acp_script_not_found",
            f"CODNA_ACP_STDIO_SCRIPT does not point to an existing file: {candidate}",
            {"path": str(candidate)},
        )

    # Walk up from cli/codna/acp_cli.py -> repo root -> agent-core/vendor/cline/algenta/acp-stdio-server.ts
    here = Path(__file__).resolve()
    for ancestor in here.parents:
        candidate = ancestor / "agent-core" / "vendor" / "cline" / "algenta" / "acp-stdio-server.ts"
        if candidate.is_file():
            return candidate
    raise AcpCliError(
        "acp_script_not_found",
        "Could not locate agent-core/vendor/cline/algenta/acp-stdio-server.ts.",
    )


def _resolve_ts_runner() -> list[str]:
    bun = shutil.which("bun")
    if bun:
        return [bun, "run"]
    node = shutil.which("node")
    if node:
        return [node, "--experimental-strip-types"]
    raise AcpCliError(
        "acp_runtime_missing",
        "Neither `bun` nor `node` (>=22) was found on PATH to run acp-stdio-server.ts.",
    )


def build_jetbrains_acp_config(
    *,
    agent_name: str = "codna",
    command: str = "codna",
    args: list[str] | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "command": command,
        "args": list(args) if args is not None else ["agent", "stdio"],
    }
    if env:
        spec["env"] = dict(env)
    return {"agent_servers": {agent_name: spec}}


def build_zed_acp_config(
    *,
    agent_name: str = "codna",
    command: str = "codna",
    args: list[str] | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "command": command,
        "args": list(args) if args is not None else ["agent", "stdio"],
    }
    if env:
        spec["env"] = dict(env)
    return {"agent_servers": {agent_name: spec}}


def default_editor_config_path(editor: str, *, home: Path | None = None) -> Path:
    base_home = home if home is not None else Path.home()
    if editor == "jetbrains":
        return base_home / ".jetbrains" / "acp.json"
    if editor == "zed":
        xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
        if xdg and home is None:
            return Path(xdg).expanduser() / "zed" / "settings.json"
        return base_home / ".config" / "zed" / "settings.json"
    raise AcpCliError("acp_unknown_editor", f"Unsupported ACP editor target: {editor!r}")


def install_editor_acp_config(
    editor: str,
    *,
    config_path: Path | None = None,
    agent_name: str = "codna",
    command: str = "codna",
    dry_run: bool = False,
    print_only: bool = False,
) -> dict[str, Any]:
    target = (config_path or default_editor_config_path(editor)).expanduser().resolve()
    snippet = (
        build_jetbrains_acp_config(agent_name=agent_name, command=command)
        if editor == "jetbrains"
        else build_zed_acp_config(agent_name=agent_name, command=command)
    )

    existing: dict[str, Any] = {}
    if target.is_file():
        if target.is_symlink():
            raise AcpCliError(
                "acp_config_symlink_rejected",
                f"Refusing to modify symlinked editor config: {target}",
                {"path": str(target)},
            )
        raw = target.read_text(encoding="utf-8").strip()
        if raw:
            try:
                loaded = json.loads(raw)
            except ValueError as exc:
                raise AcpCliError(
                    "acp_config_invalid_json",
                    f"Existing config at {target} is not strict JSON: {exc}",
                    {"path": str(target)},
                ) from exc
            if not isinstance(loaded, dict):
                raise AcpCliError(
                    "acp_config_not_object",
                    f"Existing config at {target} must be a JSON object.",
                    {"path": str(target)},
                )
            existing = loaded

    merged = dict(existing)
    agent_servers = dict(merged.get("agent_servers") or {}) if isinstance(merged.get("agent_servers"), Mapping) else {}
    agent_servers[agent_name] = snippet["agent_servers"][agent_name]
    merged["agent_servers"] = agent_servers

    written = False
    if not dry_run and not print_only:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.parent / f".{target.name}.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, target)
        written = True

    return {
        "editor": editor,
        "config_path": str(target),
        "written": written,
        "dry_run": bool(dry_run or print_only),
        "snippet": snippet,
        "merged_config": merged,
    }


def run_acp_stdio(*, sidecar_url: str | None = None) -> int:
    script = locate_acp_stdio_script()
    runner = _resolve_ts_runner()

    with managed_sidecar_url(explicit_url=sidecar_url) as handle:
        child_env = dict(os.environ)
        child_env["CODNA_SIDECAR_URL"] = handle.url
        if handle.auth_token:
            child_env["AGENT_CORE_AUTH_TOKEN"] = handle.auth_token
        proc = subprocess.run(
            [*runner, str(script)],
            stdin=sys.stdin,
            stdout=sys.stdout,
            stderr=sys.stderr,
            env=child_env,
            check=False,
        )
        return int(proc.returncode)


def cmd_agent(args: argparse.Namespace) -> int:
    action = getattr(args, "agent_action", None)
    try:
        if action == "stdio":
            return run_acp_stdio(sidecar_url=getattr(args, "sidecar_url", None))

        if action in ("install-jetbrains", "install-zed"):
            editor = "jetbrains" if action == "install-jetbrains" else "zed"
            cfg_override = getattr(args, "config_path", None)
            dry_run = bool(getattr(args, "dry_run", False))
            print_only = bool(getattr(args, "print_config", False))
            command = getattr(args, "command", "codna") or "codna"
            agent_name = getattr(args, "name", "codna") or "codna"
            res = install_editor_acp_config(
                editor,
                config_path=Path(cfg_override) if cfg_override else None,
                agent_name=agent_name,
                command=command,
                dry_run=dry_run,
                print_only=print_only,
            )
            if print_only:
                sys.stdout.write(json.dumps(res["snippet"], indent=2) + "\n")
            else:
                sys.stdout.write(json.dumps(res, indent=2) + "\n")
            return 0

        raise AcpCliError(
            "acp_action_required",
            "Specify an agent subcommand: `stdio`, `install-jetbrains`, or `install-zed`.",
        )
    except (AcpCliError, PromptCliError) as exc:
        print(json.dumps(exc.to_dict(), indent=2), file=sys.stderr)
        return 1


def register(subparsers: Any) -> None:
    p = subparsers.add_parser(
        "agent",
        help="Agent Client Protocol (ACP) stdio server and editor config installers.",
    )
    sub = p.add_subparsers(dest="agent_action")

    p_stdio = sub.add_parser("stdio", help="Start the ACP JSON-RPC 2.0 newline-delimited stdio server.")
    p_stdio.add_argument("--sidecar-url", default=None, help="Optional running codna-sidecar URL")
    p_stdio.set_defaults(func=cmd_agent, agent_action="stdio")

    for sub_name, label in (
        ("install-jetbrains", "Install or print JetBrains ~/.jetbrains/acp.json configuration."),
        ("install-zed", "Install or print Zed ~/.config/zed/settings.json ACP agent configuration."),
    ):
        p_inst = sub.add_parser(sub_name, help=label)
        p_inst.add_argument("--dry-run", action="store_true", help="Preview merged config without writing to disk")
        p_inst.add_argument("--print", dest="print_config", action="store_true", help="Print standalone JSON config snippet to stdout")
        p_inst.add_argument("--config-path", default=None, help="Override target editor config file path")
        p_inst.add_argument("--command", default="codna", help="Command executable to register (default: codna)")
        p_inst.add_argument("--name", default="codna", help="Agent server key name (default: codna)")
        p_inst.set_defaults(func=cmd_agent, agent_action=sub_name)

    p.set_defaults(func=cmd_agent)
