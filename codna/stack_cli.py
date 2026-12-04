"""Stacked PRs Manager (`stack view`, `stack create`, `stack sync`, `stack restack`, `stack push`, `stack submit`).

Maintains deterministic parent-child branch DAG metadata in `.git/codna-stacks.json` (`0600` permissions)
and performs topological rebasing (`git rebase --onto <parent_tip> <old_parent_tip> <child_branch>`)
so amending or rebasing a lower branch cleanly restacks every descendant branch without conflict
contamination from squashed/amended parent commits.

Subcommands supported both programmatically (`StackManager`) and via CLI handler (`run_stack_cli`):
- `stack view`: Render ASCII tree of tracked stacks, commit counts, and PR numbers/URLs.
- `stack create <branch> [--parent <branch>]`: Create a new stacked git branch off current/parent branch
  and record its base tip in `.git/codna-stacks.json` (`0600`).
- `stack restack`: Topologically rebase all descendant branches onto their updated parent branch tips.
- `stack sync [--trunk <main>]`: Fetch/fast-forward trunk, prune merged branches, reparent children of
  merged branches onto trunk, and run `restack`.
- `stack push [--remote origin]`: Push tracked stack branches in topological order with `--force-with-lease`.
- `stack submit`: Open or update chained Pull Requests where each branch's `base` points to its parent
  branch in the stack (supports injected `StackPrPublisher` or `gh` CLI).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Mapping, Protocol, Sequence

__all__ = [
    "STACK_METADATA_FILENAME",
    "StackBranchNode",
    "StackError",
    "StackManager",
    "StackPrPublisher",
    "StackPrRecord",
    "run_stack_cli",
]

STACK_METADATA_FILENAME: Final = "codna-stacks.json"
SCHEMA_VERSION: Final = 1


class StackError(RuntimeError):
    """Structured error raised on invalid git stack operations or rebase conflicts."""

    def __init__(self, message: str, *, code: str, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.details: dict[str, Any] = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": {
                "code": self.code,
                "message": str(self),
                "details": self.details,
            }
        }


@dataclass(frozen=True)
class StackPrRecord:
    number: int
    url: str
    base_branch: str
    head_branch: str
    title: str


@dataclass(frozen=True)
class StackBranchNode:
    branch: str
    parent: str
    parent_sha_at_fork: str
    pr_number: int | None = None
    pr_url: str = ""
    title: str = ""


class StackPrPublisher(Protocol):
    """Pluggable publisher for opening or updating chained Pull Requests."""

    def upsert_pr(
        self,
        *,
        head_branch: str,
        base_branch: str,
        title: str,
        body: str,
        existing_pr_number: int | None = None,
    ) -> StackPrRecord: ...


class GhCliStackPublisher:
    """Default `gh` CLI PR publisher when no custom `StackPrPublisher` is injected."""

    def __init__(self, repo_root: Path) -> None:
        self._repo_root = repo_root

    def upsert_pr(
        self,
        *,
        head_branch: str,
        base_branch: str,
        title: str,
        body: str,
        existing_pr_number: int | None = None,
    ) -> StackPrRecord:
        if existing_pr_number is not None:
            proc = subprocess.run(
                [
                    "gh",
                    "pr",
                    "edit",
                    str(existing_pr_number),
                    "--base",
                    base_branch,
                    "--title",
                    title,
                    "--body",
                    body,
                ],
                cwd=str(self._repo_root),
                text=True,
                capture_output=True,
                check=False,
            )
            if proc.returncode != 0:
                raise StackError(
                    f"gh pr edit failed: {proc.stderr.strip()}",
                    code="stack_pr_edit_failed",
                )
            url = proc.stdout.strip() or f"PR#{existing_pr_number}"
            return StackPrRecord(
                number=existing_pr_number,
                url=url,
                base_branch=base_branch,
                head_branch=head_branch,
                title=title,
            )

        proc = subprocess.run(
            [
                "gh",
                "pr",
                "create",
                "--head",
                head_branch,
                "--base",
                base_branch,
                "--title",
                title,
                "--body",
                body,
            ],
            cwd=str(self._repo_root),
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            raise StackError(
                f"gh pr create failed: {proc.stderr.strip()}",
                code="stack_pr_create_failed",
            )
        url = proc.stdout.strip().splitlines()[-1].strip() if proc.stdout.strip() else ""
        pr_num = 0
        if "/pull/" in url:
            tail = url.rsplit("/pull/", 1)[-1].split("/", 1)[0]
            if tail.isdigit():
                pr_num = int(tail)
        return StackPrRecord(
            number=pr_num,
            url=url,
            base_branch=base_branch,
            head_branch=head_branch,
            title=title,
        )


class StackManager:
    """Git stacked-branch state & rebase engine."""

    def __init__(self, repo_root: str | Path, *, trunk: str = "main") -> None:
        self._repo_root = Path(repo_root).resolve()
        self._git_dir = self._resolve_git_dir()
        self._default_trunk = trunk

    @property
    def metadata_path(self) -> Path:
        return self._git_dir / STACK_METADATA_FILENAME

    def _resolve_git_dir(self) -> Path:
        proc = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=str(self._repo_root),
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            raise StackError(
                f"{self._repo_root} is not a git repository.",
                code="stack_not_git_repo",
            )
        raw = proc.stdout.strip()
        cand = Path(raw)
        return cand if cand.is_absolute() else (self._repo_root / cand).resolve()

    def _git(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(self._repo_root),
            text=True,
            capture_output=True,
            check=False,
        )
        if check and proc.returncode != 0:
            raise StackError(
                f"git {' '.join(args)} failed: {(proc.stderr or proc.stdout).strip()}",
                code="stack_git_command_failed",
                details={"args": list(args), "returncode": proc.returncode},
            )
        return proc

    def current_branch(self) -> str:
        proc = self._git("symbolic-ref", "--short", "HEAD")
        return proc.stdout.strip()

    def rev_parse(self, rev: str) -> str:
        return self._git("rev-parse", "--verify", rev).stdout.strip()

    def branch_exists(self, branch: str) -> bool:
        proc = self._git("show-ref", "--verify", "--quiet", f"refs/heads/{branch}", check=False)
        return proc.returncode == 0

    def load_state(self) -> tuple[str, dict[str, StackBranchNode]]:
        path = self.metadata_path
        if not path.is_file():
            return self._default_trunk, {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise StackError(
                f"corrupted stack metadata at {path}: {exc}",
                code="stack_metadata_corrupt",
            ) from exc
        if not isinstance(data, Mapping):
            raise StackError("stack metadata must be a JSON object.", code="stack_metadata_corrupt")

        trunk = str(data.get("trunk") or self._default_trunk)
        nodes: dict[str, StackBranchNode] = {}
        for branch_name, raw_node in (data.get("branches") or {}).items():
            if not isinstance(raw_node, Mapping):
                continue
            nodes[str(branch_name)] = StackBranchNode(
                branch=str(branch_name),
                parent=str(raw_node["parent"]),
                parent_sha_at_fork=str(raw_node["parent_sha_at_fork"]),
                pr_number=int(raw_node["pr_number"]) if raw_node.get("pr_number") is not None else None,
                pr_url=str(raw_node.get("pr_url") or ""),
                title=str(raw_node.get("title") or ""),
            )
        return trunk, nodes

    def save_state(self, trunk: str, nodes: Mapping[str, StackBranchNode]) -> None:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "trunk": trunk,
            "branches": {
                b: {
                    "parent": n.parent,
                    "parent_sha_at_fork": n.parent_sha_at_fork,
                    "pr_number": n.pr_number,
                    "pr_url": n.pr_url,
                    "title": n.title,
                }
                for b, n in sorted(nodes.items())
            },
        }
        serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        path = self.metadata_path
        tmp_path = path.with_suffix(".json.tmp")
        fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            os.fchmod(handle.fileno(), 0o600)
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        os.chmod(path, 0o600)

    def topological_order(self, nodes: Mapping[str, StackBranchNode]) -> list[StackBranchNode]:
        """Return tracked stack branches ordered parent-before-child; detects cycles."""
        visited: dict[str, int] = {}  # 0=visiting, 1=done
        ordered: list[StackBranchNode] = []

        def _visit(branch: str) -> None:
            state = visited.get(branch)
            if state == 1:
                return
            if state == 0:
                raise StackError(
                    f"cycle detected in stack metadata involving branch {branch!r}",
                    code="stack_cycle_detected",
                )
            visited[branch] = 0
            node = nodes[branch]
            if node.parent in nodes:
                _visit(node.parent)
            visited[branch] = 1
            ordered.append(node)

        for b in sorted(nodes.keys()):
            _visit(b)
        return ordered

    def create(
        self,
        branch: str,
        *,
        parent: str | None = None,
        title: str = "",
    ) -> StackBranchNode:
        clean_branch = branch.strip()
        if not clean_branch or " " in clean_branch or clean_branch.startswith("-"):
            raise StackError(f"invalid branch name {branch!r}", code="stack_branch_invalid")
        if self.branch_exists(clean_branch):
            raise StackError(
                f"branch {clean_branch!r} already exists.",
                code="stack_branch_exists",
            )

        trunk, nodes = self.load_state()
        base_branch = (parent or self.current_branch()).strip()
        if base_branch == clean_branch:
            raise StackError("branch cannot be its own parent.", code="stack_parent_invalid")
        if not self.branch_exists(base_branch):
            raise StackError(
                f"parent branch {base_branch!r} does not exist.",
                code="stack_parent_missing",
            )

        parent_sha = self.rev_parse(base_branch)
        self._git("checkout", "-b", clean_branch, base_branch)

        node = StackBranchNode(
            branch=clean_branch,
            parent=base_branch,
            parent_sha_at_fork=parent_sha,
            title=title.strip() or clean_branch,
        )
        nodes[clean_branch] = node
        # Validate acyclic before persisting
        self.topological_order(nodes)
        self.save_state(trunk, nodes)
        return node

    def view(self) -> dict[str, Any]:
        trunk, nodes = self.load_state()
        current = self.current_branch()
        topo = self.topological_order(nodes)

        children_map: dict[str, list[StackBranchNode]] = {}
        for n in topo:
            children_map.setdefault(n.parent, []).append(n)

        lines: list[str] = [f"* {trunk} (trunk)"]

        def _render_children(parent_name: str, indent: str) -> None:
            kids = children_map.get(parent_name, [])
            for idx, kid in enumerate(kids):
                is_last = idx == len(kids) - 1
                connector = "└── " if is_last else "├── "
                marker = " (current)" if kid.branch == current else ""
                pr_tag = f" [#{kid.pr_number}]" if kid.pr_number else ""
                ahead = self._commit_count(kid.parent, kid.branch)
                lines.append(f"{indent}{connector}{kid.branch}{marker}{pr_tag} (+{ahead} commits)")
                next_indent = indent + ("    " if is_last else "│   ")
                _render_children(kid.branch, next_indent)

        _render_children(trunk, "")
        # Also render stacks rooted on non-trunk branches
        for root_parent in sorted(children_map.keys()):
            if root_parent != trunk and root_parent not in nodes:
                lines.append(f"* {root_parent}")
                _render_children(root_parent, "")

        return {
            "trunk": trunk,
            "current_branch": current,
            "tree": "\n".join(lines),
            "branches": [
                {
                    "branch": n.branch,
                    "parent": n.parent,
                    "parent_sha_at_fork": n.parent_sha_at_fork,
                    "pr_number": n.pr_number,
                    "pr_url": n.pr_url,
                }
                for n in topo
            ],
        }

    def _commit_count(self, base: str, head: str) -> int:
        if not (self.branch_exists(base) and self.branch_exists(head)):
            return 0
        proc = self._git("rev-list", "--count", f"{base}..{head}", check=False)
        if proc.returncode != 0:
            return 0
        try:
            return int(proc.stdout.strip())
        except ValueError:
            return 0

    def restack(self) -> list[str]:
        """Topologically rebase every child branch whose parent tip moved."""
        status = self._git("status", "--porcelain").stdout.strip()
        if status:
            raise StackError(
                "working tree has uncommitted changes; commit or stash before restacking.",
                code="stack_dirty_worktree",
            )

        orig_branch = self.current_branch()
        trunk, nodes = self.load_state()
        topo = self.topological_order(nodes)
        rebased: list[str] = []

        try:
            for node in topo:
                if not self.branch_exists(node.branch) or not self.branch_exists(node.parent):
                    continue
                parent_tip = self.rev_parse(node.parent)
                is_anc = (
                    self._git(
                        "merge-base",
                        "--is-ancestor",
                        parent_tip,
                        node.branch,
                        check=False,
                    ).returncode
                    == 0
                )
                if is_anc and node.parent_sha_at_fork == parent_tip:
                    continue

                old_base = node.parent_sha_at_fork
                rebase_proc = self._git(
                    "rebase",
                    "--onto",
                    parent_tip,
                    old_base,
                    node.branch,
                    check=False,
                )
                if rebase_proc.returncode != 0:
                    self._git("rebase", "--abort", check=False)
                    raise StackError(
                        f"conflict restacking {node.branch!r} onto {node.parent!r}: "
                        f"{(rebase_proc.stderr or rebase_proc.stdout).strip()}",
                        code="stack_rebase_conflict",
                        details={"branch": node.branch, "parent": node.parent},
                    )
                nodes[node.branch] = StackBranchNode(
                    branch=node.branch,
                    parent=node.parent,
                    parent_sha_at_fork=parent_tip,
                    pr_number=node.pr_number,
                    pr_url=node.pr_url,
                    title=node.title,
                )
                rebased.append(node.branch)
        finally:
            self.save_state(trunk, nodes)
            if self.branch_exists(orig_branch):
                self._git("checkout", orig_branch, check=False)

        return rebased

    def sync(self, *, trunk: str | None = None, fetch_remote: str | None = None) -> dict[str, Any]:
        """Fast-forward trunk (if remote given), prune branches merged into trunk, reparent children, and restack."""
        saved_trunk, nodes = self.load_state()
        effective_trunk = trunk or saved_trunk

        if fetch_remote:
            self._git("fetch", fetch_remote, effective_trunk)
            orig = self.current_branch()
            self._git("checkout", effective_trunk)
            self._git("merge", "--ff-only", f"{fetch_remote}/{effective_trunk}")
            if orig != effective_trunk and self.branch_exists(orig):
                self._git("checkout", orig)

        trunk_tip = self.rev_parse(effective_trunk)
        pruned: list[str] = []

        for node in list(self.topological_order(nodes)):
            if not self.branch_exists(node.branch):
                pruned.append(node.branch)
                del nodes[node.branch]
                continue
            branch_tip = self.rev_parse(node.branch)
            # Merged if branch_tip is ancestor of trunk_tip AND branch was forked earlier or equal
            is_merged = (
                self._git("merge-base", "--is-ancestor", branch_tip, trunk_tip, check=False).returncode == 0
                and branch_tip != node.parent_sha_at_fork
            )
            if is_merged:
                old_tip = branch_tip
                # Reparent direct children onto effective_trunk
                for child_name, child_node in list(nodes.items()):
                    if child_node.parent == node.branch:
                        nodes[child_name] = StackBranchNode(
                            branch=child_node.branch,
                            parent=effective_trunk,
                            parent_sha_at_fork=old_tip,
                            pr_number=child_node.pr_number,
                            pr_url=child_node.pr_url,
                            title=child_node.title,
                        )
                if self.current_branch() == node.branch:
                    self._git("checkout", effective_trunk)
                self._git("branch", "-D", node.branch)
                pruned.append(node.branch)
                del nodes[node.branch]

        self.save_state(effective_trunk, nodes)
        rebased = self.restack()
        return {"trunk": effective_trunk, "pruned": pruned, "rebased": rebased}

    def push(self, *, remote: str = "origin") -> list[str]:
        """Push all tracked stack branches in topological order with `--force-with-lease`."""
        _trunk, nodes = self.load_state()
        pushed: list[str] = []
        for node in self.topological_order(nodes):
            if not self.branch_exists(node.branch):
                continue
            self._git("push", "--force-with-lease", "-u", remote, node.branch)
            pushed.append(node.branch)
        return pushed

    def submit(
        self,
        *,
        publisher: StackPrPublisher | None = None,
        push_remote: str | None = None,
    ) -> list[StackPrRecord]:
        """Submit/update chained PRs for all branches in the stack (`base` = parent branch)."""
        if push_remote:
            self.push(remote=push_remote)

        trunk, nodes = self.load_state()
        pub = publisher or GhCliStackPublisher(self._repo_root)
        topo = self.topological_order(nodes)
        records: list[StackPrRecord] = []

        for idx, node in enumerate(topo, start=1):
            last_subject = (
                self._git("log", "-1", "--format=%s", node.branch).stdout.strip() or node.branch
            )
            title = node.title if (node.title and node.title != node.branch) else last_subject
            stack_nav = self._build_stack_navigation_markdown(trunk, topo, active_branch=node.branch)
            rec = pub.upsert_pr(
                head_branch=node.branch,
                base_branch=node.parent,
                title=title,
                body=stack_nav,
                existing_pr_number=node.pr_number,
            )
            nodes[node.branch] = StackBranchNode(
                branch=node.branch,
                parent=node.parent,
                parent_sha_at_fork=node.parent_sha_at_fork,
                pr_number=rec.number,
                pr_url=rec.url,
                title=title,
            )
            records.append(rec)
            _ = idx

        self.save_state(trunk, nodes)
        return records

    @staticmethod
    def _build_stack_navigation_markdown(
        trunk: str,
        topo: Sequence[StackBranchNode],
        *,
        active_branch: str,
    ) -> str:
        lines = [
            "### Codna Stacked PR Chain",
            "",
            f"- Base trunk: `{trunk}`",
        ]
        for idx, n in enumerate(topo, start=1):
            here = " **(this PR)**" if n.branch == active_branch else ""
            pr_ref = f" ({n.pr_url})" if n.pr_url else (f" (#{n.pr_number})" if n.pr_number else "")
            lines.append(f"{idx}. `{n.branch}` <- `{n.parent}`{pr_ref}{here}")
        return "\n".join(lines)


def run_stack_cli(
    argv: Sequence[str],
    *,
    repo_root: str | Path = ".",
    publisher: StackPrPublisher | None = None,
) -> dict[str, Any]:
    """CLI handler ready to mount as `codna stack <view|create|restack|sync|push|submit>`."""
    parser = argparse.ArgumentParser(prog="codna stack", add_help=False)
    sub = parser.add_subparsers(dest="subcommand", required=True)

    sub.add_parser("view")

    p_create = sub.add_parser("create")
    p_create.add_argument("branch")
    p_create.add_argument("--parent", default=None)
    p_create.add_argument("--title", default="")

    sub.add_parser("restack")

    p_sync = sub.add_parser("sync")
    p_sync.add_argument("--trunk", default=None)
    p_sync.add_argument("--remote", default=None)

    p_push = sub.add_parser("push")
    p_push.add_argument("--remote", default="origin")

    p_submit = sub.add_parser("submit")
    p_submit.add_argument("--push-remote", default=None)

    ns = parser.parse_args(list(argv))
    mgr = StackManager(repo_root)

    if ns.subcommand == "view":
        return mgr.view()
    if ns.subcommand == "create":
        node = mgr.create(ns.branch, parent=ns.parent, title=ns.title)
        return {
            "created": node.branch,
            "parent": node.parent,
            "parent_sha_at_fork": node.parent_sha_at_fork,
        }
    if ns.subcommand == "restack":
        return {"rebased": mgr.restack()}
    if ns.subcommand == "sync":
        return mgr.sync(trunk=ns.trunk, fetch_remote=ns.remote)
    if ns.subcommand == "push":
        return {"pushed": mgr.push(remote=ns.remote)}
    if ns.subcommand == "submit":
        prs = mgr.submit(publisher=publisher, push_remote=ns.push_remote)
        return {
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
    raise StackError(f"unknown stack subcommand: {ns.subcommand!r}", code="stack_subcommand_unknown")
