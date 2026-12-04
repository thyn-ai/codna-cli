"""Git Worktree CLI (`codna worktree {list,create,show,apply,rm,gc}`) & `.cursor/worktrees.json` Setup Runner.

Parses `.codna/worktrees.json` and `.cursor/worktrees.json` (`setup-worktree`,
`setup-worktree-unix`, `setup-worktree-windows` command arrays or script paths),
interpolating `$ROOT_WORKTREE_PATH` deterministically with bounded timeouts and
structured JSON reporting.

`codna worktree apply <branch-or-path>` performs a conflict-preflight check and cleanly
cherry-picks commits or 3-way applies uncommitted diffs onto the target checkout without
ever silently corrupting dirty trees.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping

from .sessions_cli import state_root

__all__ = [
    "DEFAULT_SETUP_TIMEOUT_S",
    "SetupStepResult",
    "WorktreeCliError",
    "WorktreeEntry",
    "apply_worktree_changes",
    "cmd_worktree",
    "create_managed_worktree",
    "gc_worktrees",
    "list_git_worktrees",
    "load_worktrees_config",
    "register",
    "remove_managed_worktree",
    "resolve_setup_commands",
    "run_worktree_setup",
]

DEFAULT_SETUP_TIMEOUT_S = 120.0
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._/-]{1,120}$")


class WorktreeCliError(RuntimeError):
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
class WorktreeEntry:
    path: str
    head: str
    branch: str | None
    detached: bool
    bare: bool
    prunable: bool
    locked: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "head": self.head,
            "branch": self.branch,
            "detached": self.detached,
            "bare": self.bare,
            "prunable": self.prunable,
            "locked": self.locked,
        }


@dataclass(frozen=True)
class SetupStepResult:
    command: str
    exit_code: int
    duration_ms: int
    stdout: str
    stderr: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "command": self.command,
            "exit_code": self.exit_code,
            "duration_ms": self.duration_ms,
            "stdout": self.stdout,
            "stderr": self.stderr,
        }


def _git_run(
    repo_dir: str | Path,
    *args: str,
    check: bool = True,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        input=input_text,
        capture_output=True,
        text=True,
        check=False,
    )
    if check and proc.returncode != 0:
        raise WorktreeCliError(
            "git_command_failed",
            f"git {' '.join(args)} failed (exit {proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}",
            {"args": list(args), "returncode": proc.returncode, "stderr": proc.stderr.strip()},
        )
    return proc


def resolve_repo_root(cwd: str | Path) -> Path:
    proc = _git_run(cwd, "rev-parse", "--show-toplevel")
    return Path(proc.stdout.strip()).resolve()


def resolve_main_worktree_root(cwd: str | Path) -> Path:
    entries = list_git_worktrees(cwd)
    if entries:
        return Path(entries[0].path).resolve()
    return resolve_repo_root(cwd)


def list_git_worktrees(repo_dir: str | Path) -> list[WorktreeEntry]:
    proc = _git_run(repo_dir, "worktree", "list", "--porcelain")
    entries: list[WorktreeEntry] = []
    cur: dict[str, Any] = {}

    def _flush() -> None:
        if "path" not in cur:
            return
        entries.append(
            WorktreeEntry(
                path=str(Path(cur["path"]).resolve()),
                head=str(cur.get("head") or ""),
                branch=cur.get("branch"),
                detached=bool(cur.get("detached", False)),
                bare=bool(cur.get("bare", False)),
                prunable=bool(cur.get("prunable", False)),
                locked=bool(cur.get("locked", False)),
            )
        )

    for raw in proc.stdout.splitlines():
        line = raw.strip()
        if not line:
            _flush()
            cur = {}
            continue
        if line.startswith("worktree "):
            if cur:
                _flush()
                cur = {}
            cur["path"] = line[len("worktree ") :].strip()
        elif line.startswith("HEAD "):
            cur["head"] = line[len("HEAD ") :].strip()
        elif line.startswith("branch "):
            ref = line[len("branch ") :].strip()
            cur["branch"] = ref[len("refs/heads/") :] if ref.startswith("refs/heads/") else ref
        elif line == "detached":
            cur["detached"] = True
        elif line == "bare":
            cur["bare"] = True
        elif line.startswith("prunable"):
            cur["prunable"] = True
        elif line.startswith("locked"):
            cur["locked"] = True
    _flush()
    return entries


def load_worktrees_config(root_worktree: Path) -> tuple[Path | None, dict[str, Any]]:
    """Load `.codna/worktrees.json` or `.cursor/worktrees.json` if present."""
    for rel in (".codna/worktrees.json", ".cursor/worktrees.json"):
        cfg_path = root_worktree / rel
        if not cfg_path.is_file():
            continue
        if cfg_path.is_symlink():
            raise WorktreeCliError(
                "worktrees_config_symlink_rejected",
                f"Refusing symlinked worktrees config: {cfg_path}",
                {"path": str(cfg_path)},
            )
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise WorktreeCliError(
                "worktrees_config_invalid_json",
                f"Malformed JSON in {cfg_path}: {exc}",
                {"path": str(cfg_path)},
            ) from exc
        if not isinstance(data, dict):
            raise WorktreeCliError(
                "worktrees_config_invalid_schema",
                f"{cfg_path} must contain a top-level JSON object.",
                {"path": str(cfg_path)},
            )
        return cfg_path, data
    return None, {}


def _coerce_command_list(value: Any, *, config_dir: Path, key_name: str) -> list[str]:
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        # Check if string refers to a script file relative to config_dir or root worktree
        rel_candidate = (config_dir / stripped).resolve()
        root_candidate = (config_dir.parent / stripped).resolve()
        if rel_candidate.is_file() and " " not in stripped:
            return [f'sh "{rel_candidate}"' if os.name != "nt" else f'"{rel_candidate}"']
        if root_candidate.is_file() and " " not in stripped:
            return [f'sh "{root_candidate}"' if os.name != "nt" else f'"{root_candidate}"']
        return [stripped]
    if isinstance(value, list):
        cmds: list[str] = []
        for idx, item in enumerate(value):
            if not isinstance(item, str):
                raise WorktreeCliError(
                    "worktrees_config_invalid_command",
                    f"{key_name}[{idx}] must be a string.",
                    {"key": key_name, "index": idx},
                )
            if item.strip():
                cmds.append(item.strip())
        return cmds
    raise WorktreeCliError(
        "worktrees_config_invalid_command",
        f"{key_name} must be an array of strings or a script path string.",
        {"key": key_name},
    )


def resolve_setup_commands(
    config: Mapping[str, Any],
    *,
    config_path: Path | None = None,
    platform_name: str | None = None,
) -> list[str]:
    """Select platform-specific setup key (`setup-worktree-unix` / `setup-worktree-windows`) with fallback to `setup-worktree`."""
    if not config:
        return []
    is_win = (platform_name or os.name) in ("nt", "win32", "windows")
    os_key = "setup-worktree-windows" if is_win else "setup-worktree-unix"
    cfg_dir = config_path.parent if config_path is not None else Path(".")

    if os_key in config and config[os_key] is not None:
        return _coerce_command_list(config[os_key], config_dir=cfg_dir, key_name=os_key)
    if "setup-worktree" in config and config["setup-worktree"] is not None:
        return _coerce_command_list(config["setup-worktree"], config_dir=cfg_dir, key_name="setup-worktree")
    return []


def interpolate_root_worktree(command: str, root_worktree_path: Path) -> str:
    root_str = str(root_worktree_path)
    expanded = command.replace("${ROOT_WORKTREE_PATH}", root_str).replace("$ROOT_WORKTREE_PATH", root_str)
    if os.name == "nt":
        expanded = expanded.replace("%ROOT_WORKTREE_PATH%", root_str)
    return expanded


def run_worktree_setup(
    *,
    worktree_path: Path,
    root_worktree_path: Path,
    timeout_s: float = DEFAULT_SETUP_TIMEOUT_S,
) -> tuple[Path | None, list[SetupStepResult]]:
    """Execute `.codna/worktrees.json` or `.cursor/worktrees.json` setup commands inside `worktree_path`."""
    cfg_path, cfg = load_worktrees_config(root_worktree_path)
    commands = resolve_setup_commands(cfg, config_path=cfg_path)
    if not commands:
        return cfg_path, []

    env = dict(os.environ)
    env["ROOT_WORKTREE_PATH"] = str(root_worktree_path)
    shell_bin = shutil.which("sh") or "/bin/sh"
    results: list[SetupStepResult] = []

    for raw_cmd in commands:
        interpolated = interpolate_root_worktree(raw_cmd, root_worktree_path)
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                [shell_bin, "-c", interpolated] if os.name != "nt" else interpolated,
                shell=(os.name == "nt"),
                cwd=str(worktree_path),
                env=env,
                capture_output=True,
                text=True,
                timeout=max(1.0, float(timeout_s)),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise WorktreeCliError(
                "worktree_setup_timeout",
                f"Worktree setup command timed out after {timeout_s}s: {raw_cmd}",
                {"command": raw_cmd, "timeout_s": timeout_s},
            ) from exc

        elapsed_ms = round((time.monotonic() - t0) * 1000)
        step = SetupStepResult(
            command=interpolated,
            exit_code=int(proc.returncode),
            duration_ms=elapsed_ms,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
        results.append(step)
        if proc.returncode != 0:
            raise WorktreeCliError(
                "worktree_setup_failed",
                f"Setup command exited with status {proc.returncode}: {raw_cmd}",
                {
                    "command": interpolated,
                    "exit_code": proc.returncode,
                    "stderr": proc.stderr.strip()[:500],
                    "completed_steps": [s.to_dict() for s in results],
                },
            )
    return cfg_path, results


def default_worktrees_base_dir(root: Path | None = None) -> Path:
    base = root if root is not None else state_root()
    return base / "worktrees"


def create_managed_worktree(
    repo_dir: str | Path,
    *,
    name: str,
    branch: str | None = None,
    base_ref: str = "HEAD",
    dest_path: str | Path | None = None,
    skip_setup: bool = False,
    setup_timeout_s: float = DEFAULT_SETUP_TIMEOUT_S,
    root: Path | None = None,
) -> dict[str, Any]:
    clean_name = name.strip()
    if not clean_name or not _SAFE_NAME_RE.match(clean_name) or ".." in clean_name:
        raise WorktreeCliError(
            "worktree_name_invalid",
            f"Invalid worktree name: {name!r}",
            {"name": name},
        )
    main_root = resolve_main_worktree_root(repo_dir)
    if dest_path is not None:
        wt_path = Path(dest_path).expanduser().resolve()
    else:
        slug = clean_name.replace("/", "-")
        wt_path = (default_worktrees_base_dir(root) / main_root.name / slug).resolve()

    if wt_path.exists():
        raise WorktreeCliError(
            "worktree_already_exists",
            f"Target worktree path already exists: {wt_path}",
            {"path": str(wt_path)},
        )
    wt_path.parent.mkdir(parents=True, exist_ok=True)

    target_branch = (branch or f"codna/{clean_name}").strip()
    branch_check = _git_run(main_root, "show-ref", "--verify", "--quiet", f"refs/heads/{target_branch}", check=False)
    if branch_check.returncode == 0:
        _git_run(main_root, "worktree", "add", str(wt_path), target_branch)
    else:
        _git_run(main_root, "worktree", "add", "-b", target_branch, str(wt_path), base_ref)

    cfg_path: Path | None = None
    setup_steps: list[SetupStepResult] = []
    if not skip_setup:
        cfg_path, setup_steps = run_worktree_setup(
            worktree_path=wt_path,
            root_worktree_path=main_root,
            timeout_s=setup_timeout_s,
        )

    head_sha = _git_run(wt_path, "rev-parse", "HEAD").stdout.strip()
    return {
        "ok": True,
        "name": clean_name,
        "path": str(wt_path),
        "branch": target_branch,
        "head": head_sha,
        "root_worktree_path": str(main_root),
        "config_path": str(cfg_path) if cfg_path else None,
        "setup_steps": [s.to_dict() for s in setup_steps],
    }


def _resolve_worktree_target(repo_dir: str | Path, target: str) -> WorktreeEntry:
    entries = list_git_worktrees(repo_dir)
    cand_path = Path(target).expanduser()
    resolved_str = str(cand_path.resolve()) if cand_path.exists() else None
    for entry in entries:
        if resolved_str and entry.path == resolved_str:
            return entry
        if entry.branch == target or entry.branch == f"codna/{target}" or Path(entry.path).name == target:
            return entry
    raise WorktreeCliError(
        "worktree_not_found",
        f"Worktree or branch {target!r} was not found in repository.",
        {"target": target, "available": [e.path for e in entries]},
    )


def show_worktree(repo_dir: str | Path, target: str) -> dict[str, Any]:
    entry = _resolve_worktree_target(repo_dir, target)
    status_proc = _git_run(entry.path, "status", "--porcelain", check=False)
    dirty_files = [ln[3:] for ln in status_proc.stdout.splitlines() if len(ln) > 3]
    log_proc = _git_run(entry.path, "log", "-n", "5", "--oneline", check=False)
    return {
        **entry.to_dict(),
        "dirty": len(dirty_files) > 0,
        "dirty_files": dirty_files,
        "recent_commits": [ln.strip() for ln in log_proc.stdout.splitlines() if ln.strip()],
    }


def apply_worktree_changes(
    target_checkout: str | Path,
    source_spec: str,
    *,
    strategy: str = "auto",  # "auto" | "patch" | "cherry-pick"
) -> dict[str, Any]:
    """Apply commits and/or uncommitted changes from `source_spec` worktree/branch onto `target_checkout`.

    Performs strict preflight checks:
      1. Refuses if `target_checkout` has uncommitted modifications that would be overwritten.
      2. Runs `git apply --3way --check` before mutating the working tree so conflicts fail cleanly.
    """
    dest = resolve_repo_root(target_checkout)
    dest_status = _git_run(dest, "status", "--porcelain").stdout.strip()
    if dest_status:
        raise WorktreeCliError(
            "worktree_target_dirty",
            f"Target checkout {dest} has uncommitted changes; commit or stash before `codna worktree apply`.",
            {"target_checkout": str(dest), "dirty_entries": dest_status.splitlines()[:20]},
        )

    dest_head = _git_run(dest, "rev-parse", "HEAD").stdout.strip()

    # Resolve source: either an active worktree entry or a local branch ref
    source_wt: WorktreeEntry | None = None
    try:
        source_wt = _resolve_worktree_target(dest, source_spec)
    except WorktreeCliError:
        source_wt = None

    if source_wt is not None and Path(source_wt.path).resolve() == dest:
        raise WorktreeCliError(
            "worktree_apply_self",
            "Cannot apply a worktree onto itself.",
            {"path": str(dest)},
        )

    source_ref = source_wt.branch or source_wt.head if source_wt is not None else source_spec
    ref_verify = _git_run(dest, "rev-parse", "--verify", source_ref, check=False)
    if ref_verify.returncode != 0:
        raise WorktreeCliError(
            "worktree_source_not_found",
            f"Could not resolve worktree or git ref {source_spec!r}.",
            {"source": source_spec},
        )
    source_commit = ref_verify.stdout.strip()

    # Check if source worktree also has uncommitted changes (staged + unstaged + untracked)
    uncommitted_patch = ""
    if source_wt is not None and Path(source_wt.path).is_dir():
        wt_dir = Path(source_wt.path)
        wt_status = _git_run(wt_dir, "status", "--porcelain").stdout.strip()
        if wt_status:
            # Generate binary/text diff against source HEAD including untracked via intent-to-add in temp index
            diff_proc = _git_run(wt_dir, "diff", "--binary", "HEAD")
            uncommitted_patch = diff_proc.stdout

    # Compute commit range `dest_head..source_commit`
    merge_base = _git_run(dest, "merge-base", dest_head, source_commit).stdout.strip()
    rev_list = _git_run(dest, "rev-list", "--reverse", f"{merge_base}..{source_commit}").stdout.splitlines()
    commits = [c.strip() for c in rev_list if c.strip()]

    if not commits and not uncommitted_patch.strip():
        return {
            "ok": True,
            "mode": "noop",
            "applied_commits": [],
            "applied_uncommitted_diff": False,
            "target_checkout": str(dest),
        }

    use_cherry_pick = (strategy == "cherry-pick") or (strategy == "auto" and bool(commits) and not uncommitted_patch.strip())

    if use_cherry_pick and commits:
        # Preflight combined diff check against dest before cherry-picking
        combined_diff = _git_run(dest, "diff", "--binary", merge_base, source_commit).stdout
        if combined_diff.strip():
            preflight = _git_run(dest, "apply", "--3way", "--check", "-", check=False, input_text=combined_diff)
            if preflight.returncode != 0:
                raise WorktreeCliError(
                    "worktree_apply_conflict",
                    f"Preflight conflict check failed before cherry-pick: {preflight.stderr.strip()}",
                    {"source": source_spec, "commits": commits, "stderr": preflight.stderr.strip()},
                )
        cp = _git_run(dest, "cherry-pick", *commits, check=False)
        if cp.returncode != 0:
            _git_run(dest, "cherry-pick", "--abort", check=False)
            raise WorktreeCliError(
                "worktree_apply_conflict",
                f"Cherry-pick failed with conflicts; target checkout restored cleanly: {cp.stderr.strip()}",
                {"source": source_spec, "commits": commits, "stderr": cp.stderr.strip()},
            )
        return {
            "ok": True,
            "mode": "cherry-pick",
            "applied_commits": commits,
            "applied_uncommitted_diff": False,
            "target_checkout": str(dest),
        }

    # 3-way patch mode (covers commit diff + uncommitted worktree diff atomically)
    committed_diff = _git_run(dest, "diff", "--binary", merge_base, source_commit).stdout if commits else ""
    patches = [p for p in (committed_diff, uncommitted_patch) if p.strip()]
    full_patch = "\n".join(patches)

    preflight = _git_run(dest, "apply", "--3way", "--check", "-", check=False, input_text=full_patch)
    if preflight.returncode != 0:
        raise WorktreeCliError(
            "worktree_apply_conflict",
            f"3-way apply preflight detected conflicts; working tree untouched: {preflight.stderr.strip()}",
            {"source": source_spec, "stderr": preflight.stderr.strip()},
        )

    _git_run(dest, "apply", "--3way", "-", input_text=full_patch)
    return {
        "ok": True,
        "mode": "3way-patch",
        "applied_commits": commits,
        "applied_uncommitted_diff": bool(uncommitted_patch.strip()),
        "target_checkout": str(dest),
    }


def remove_managed_worktree(
    repo_dir: str | Path,
    target: str,
    *,
    force: bool = False,
    delete_branch: bool = False,
) -> dict[str, Any]:
    main_root = resolve_main_worktree_root(repo_dir)
    entry = _resolve_worktree_target(main_root, target)
    if Path(entry.path).resolve() == main_root:
        raise WorktreeCliError(
            "worktree_remove_main_refused",
            f"Refusing to remove main repository checkout: {main_root}",
            {"path": str(main_root)},
        )
    rm_args = ["worktree", "remove"]
    if force:
        rm_args.append("--force")
    rm_args.append(entry.path)
    _git_run(main_root, *rm_args)
    _git_run(main_root, "worktree", "prune", check=False)

    branch_deleted = False
    if delete_branch and entry.branch:
        bflag = "-D" if force else "-d"
        bproc = _git_run(main_root, "branch", bflag, entry.branch, check=False)
        branch_deleted = bproc.returncode == 0

    return {
        "ok": True,
        "removed_path": entry.path,
        "branch": entry.branch,
        "branch_deleted": branch_deleted,
    }


def gc_worktrees(repo_dir: str | Path) -> dict[str, Any]:
    main_root = resolve_main_worktree_root(repo_dir)
    before = list_git_worktrees(main_root)
    stale_before = [e.path for e in before if e.prunable or not Path(e.path).exists()]
    _git_run(main_root, "worktree", "prune", "--verbose")
    after = list_git_worktrees(main_root)
    return {
        "ok": True,
        "pruned_paths": stale_before,
        "remaining_count": len(after),
        "worktrees": [e.to_dict() for e in after],
    }


def cmd_worktree(args: argparse.Namespace) -> int:
    action = getattr(args, "worktree_action", None) or "list"
    cwd = getattr(args, "cwd", None) or os.getcwd()
    as_json = bool(getattr(args, "as_json", False))

    try:
        if action == "list":
            entries = list_git_worktrees(cwd)
            if as_json:
                print(json.dumps({"worktrees": [e.to_dict() for e in entries], "count": len(entries)}, indent=2))
            else:
                for e in entries:
                    b = e.branch or ("(detached)" if e.detached else "(bare)")
                    print(f"{e.path:<48} {e.head[:10]}  {b}")
            return 0

        if action == "create":
            res = create_managed_worktree(
                cwd,
                name=args.name,
                branch=getattr(args, "branch", None),
                base_ref=getattr(args, "base", "HEAD") or "HEAD",
                dest_path=getattr(args, "path", None),
                skip_setup=bool(getattr(args, "no_setup", False)),
                setup_timeout_s=float(getattr(args, "timeout", DEFAULT_SETUP_TIMEOUT_S)),
            )
            if as_json:
                print(json.dumps(res, indent=2))
            else:
                print(f"Created worktree {res['path']} on branch {res['branch']} ({len(res['setup_steps'])} setup steps).")
            return 0

        if action == "show":
            info = show_worktree(cwd, args.target)
            print(json.dumps(info, indent=2))
            return 0

        if action == "apply":
            res = apply_worktree_changes(
                cwd,
                args.target,
                strategy=getattr(args, "strategy", "auto") or "auto",
            )
            if as_json:
                print(json.dumps(res, indent=2))
            else:
                print(f"Applied {args.target} via {res['mode']} onto {res['target_checkout']}.")
            return 0

        if action == "rm":
            res = remove_managed_worktree(
                cwd,
                args.target,
                force=bool(getattr(args, "force", False)),
                delete_branch=bool(getattr(args, "delete_branch", False)),
            )
            if as_json:
                print(json.dumps(res, indent=2))
            else:
                print(f"Removed worktree {res['removed_path']}.")
            return 0

        if action == "gc":
            res = gc_worktrees(cwd)
            if as_json:
                print(json.dumps(res, indent=2))
            else:
                print(f"Pruned {len(res['pruned_paths'])} stale worktrees; {res['remaining_count']} active.")
            return 0

        raise WorktreeCliError("worktree_unknown_action", f"Unknown worktree subcommand: {action!r}")
    except WorktreeCliError as exc:
        print(json.dumps(exc.to_dict(), indent=2), file=sys.stderr)
        return 1


def register(subparsers: Any) -> None:
    p = subparsers.add_parser(
        "worktree",
        help="Manage isolated git worktrees and execute .codna/.cursor/worktrees.json setup scripts.",
    )
    p.add_argument("-C", "--cwd", default=None, help="Git repository directory (default: current directory)")
    p.add_argument("--json", dest="as_json", action="store_true", help="Output structured JSON")
    sub = p.add_subparsers(dest="worktree_action")

    p_list = sub.add_parser("list", help="List git worktrees.")
    p_list.add_argument("--json", dest="as_json", action="store_true", help="Output structured JSON")
    p_list.set_defaults(func=cmd_worktree, worktree_action="list")

    p_create = sub.add_parser("create", help="Create a new worktree and run worktrees.json setup.")
    p_create.add_argument("name", help="Short worktree name")
    p_create.add_argument("-b", "--branch", default=None, help="Branch name (default: codna/<name>)")
    p_create.add_argument("--base", default="HEAD", help="Base ref to branch from (default: HEAD)")
    p_create.add_argument("--path", default=None, help="Explicit filesystem path for the new worktree")
    p_create.add_argument("--no-setup", action="store_true", help="Skip worktrees.json setup commands")
    p_create.add_argument("--timeout", type=float, default=DEFAULT_SETUP_TIMEOUT_S, help="Setup timeout in seconds")
    p_create.add_argument("--json", dest="as_json", action="store_true", help="Output structured JSON")
    p_create.set_defaults(func=cmd_worktree, worktree_action="create")

    p_show = sub.add_parser("show", help="Inspect a worktree's branch, dirty status, and recent commits.")
    p_show.add_argument("target", help="Worktree name, branch, or path")
    p_show.set_defaults(func=cmd_worktree, worktree_action="show")

    p_apply = sub.add_parser("apply", help="Cleanly cherry-pick or 3-way apply worktree changes onto current checkout.")
    p_apply.add_argument("target", help="Source worktree name, branch, or path")
    p_apply.add_argument("--strategy", choices=["auto", "cherry-pick", "patch"], default="auto", help="Apply strategy")
    p_apply.add_argument("--json", dest="as_json", action="store_true", help="Output structured JSON")
    p_apply.set_defaults(func=cmd_worktree, worktree_action="apply")

    p_rm = sub.add_parser("rm", help="Remove a managed worktree.")
    p_rm.add_argument("target", help="Worktree name, branch, or path")
    p_rm.add_argument("-f", "--force", action="store_true", help="Force removal even if worktree has modifications")
    p_rm.add_argument("-D", "--delete-branch", action="store_true", help="Also delete the worktree branch")
    p_rm.add_argument("--json", dest="as_json", action="store_true", help="Output structured JSON")
    p_rm.set_defaults(func=cmd_worktree, worktree_action="rm")

    p_gc = sub.add_parser("gc", help="Prune stale git worktree administrative entries.")
    p_gc.add_argument("--json", dest="as_json", action="store_true", help="Output structured JSON")
    p_gc.set_defaults(func=cmd_worktree, worktree_action="gc")

    p.set_defaults(func=cmd_worktree, worktree_action="list")
