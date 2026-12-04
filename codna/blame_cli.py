"""AI Code Attribution & `Codna Blame` (`Tab` vs `Agent` vs `Human`).

Provides deterministic line-signature attribution across edits and Git history:
1. Records normalized line-hash attribution ledgers in `.git/codna-attribution/ledger.jsonl` (`0600`)
   whenever an Agent turn (`origin="agent"`) or Tab completion (`origin="tab"`) edits files.
2. Reconstructs attribution across Git commits by intersecting `git blame --line-porcelain`
   line content hashes, file paths, and optional sidecar/thread edit transcripts.
3. Exposes:
   - `blame_file(repo_root, file_path)` -> per-line `{ line, sha, author, origin, session_id, model, content }`
   - `compute_blame_stats(repo_root, since=..., format="json"|"csv")` -> repository & per-commit
     AI vs Tab vs Human line breakdowns matching `/analytics/ai-code/commits`.
   - `run_blame_cli(argv, repo_root=...)` -> ready-to-mount CLI handler for `codna blame`.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Iterable, Literal, Mapping, Sequence

__all__ = [
    "ATTRIBUTION_DIRNAME",
    "AttributionOrigin",
    "AttributionRecord",
    "BlameError",
    "BlameLineAttribution",
    "CommitAttributionStats",
    "attribution_line_hash",
    "blame_file",
    "compute_blame_stats",
    "format_blame_stats_csv",
    "ingest_transcript_edits",
    "load_attribution_ledger",
    "normalize_code_line",
    "record_ai_edit",
    "run_blame_cli",
]

ATTRIBUTION_DIRNAME: Final = "codna-attribution"
LEDGER_FILENAME: Final = "ledger.jsonl"

AttributionOrigin = Literal["agent", "tab", "human"]


class BlameError(RuntimeError):
    """Structured error raised on invalid blame paths, git failures, or ledger corruption."""

    def __init__(self, message: str, *, code: str, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.details: dict[str, Any] = dict(details or {})


@dataclass(frozen=True)
class AttributionRecord:
    file_path: str
    line_hash: str
    origin: AttributionOrigin
    session_id: str
    model: str
    timestamp_epoch_ms: int


@dataclass(frozen=True)
class BlameLineAttribution:
    line: int
    sha: str
    author: str
    origin: AttributionOrigin
    session_id: str | None
    model: str | None
    content: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "line": self.line,
            "sha": self.sha,
            "author": self.author,
            "origin": self.origin,
            "session_id": self.session_id,
            "model": self.model,
            "content": self.content,
        }


@dataclass(frozen=True)
class CommitAttributionStats:
    commit_sha: str
    author: str
    committed_at: int
    agent_lines: int
    tab_lines: int
    human_lines: int
    total_added_lines: int
    models: tuple[str, ...]

    @property
    def ai_share(self) -> float:
        if self.total_added_lines == 0:
            return 0.0
        return round((self.agent_lines + self.tab_lines) / self.total_added_lines, 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "commit_sha": self.commit_sha,
            "author": self.author,
            "committed_at": self.committed_at,
            "agent_lines": self.agent_lines,
            "tab_lines": self.tab_lines,
            "human_lines": self.human_lines,
            "total_added_lines": self.total_added_lines,
            "ai_share": self.ai_share,
            "models": list(self.models),
        }


def normalize_code_line(line: str) -> str:
    """Normalize trailing whitespace while preserving indentation/tokens for stable line hashing."""
    return line.rstrip("\r\n").strip()


def attribution_line_hash(line: str) -> str:
    """Compute SHA-256 hex digest (first 24 hex chars = 96 bits) of normalized code line."""
    norm = normalize_code_line(line)
    if not norm:
        return ""
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24]


def _resolve_git_common_dir(repo_root: Path) -> Path:
    proc = subprocess.run(
        ["git", "rev-parse", "--git-common-dir"],
        cwd=str(repo_root),
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise BlameError(f"{repo_root} is not a git repository.", code="blame_not_git_repo")
    cand = Path(proc.stdout.strip())
    return cand if cand.is_absolute() else (repo_root / cand).resolve()


def _normalize_rel_path(repo_root: Path, file_path: str | Path) -> str:
    p = Path(file_path)
    if p.is_absolute():
        try:
            rel = p.resolve().relative_to(repo_root.resolve())
            return rel.as_posix()
        except ValueError as exc:
            raise BlameError(
                f"file {file_path} is outside repository {repo_root}",
                code="blame_file_outside_repo",
            ) from exc
    return p.as_posix().lstrip("./")


def _ledger_path(repo_root: Path) -> Path:
    git_dir = _resolve_git_common_dir(repo_root)
    attr_dir = git_dir / ATTRIBUTION_DIRNAME
    attr_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(attr_dir, 0o700)
    return attr_dir / LEDGER_FILENAME


def record_ai_edit(
    repo_root: str | Path,
    *,
    file_path: str | Path,
    added_lines: Sequence[str] | str,
    origin: Literal["agent", "tab"],
    session_id: str,
    model: str,
    timestamp_epoch_ms: int | None = None,
) -> int:
    """Append normalized line signatures for an Agent or Tab edit into `.git/codna-attribution/ledger.jsonl` (`0600`)."""
    if origin not in ("agent", "tab"):
        raise BlameError(
            f"origin must be 'agent' or 'tab' when recording AI edits (got {origin!r})",
            code="blame_invalid_origin",
        )
    root = Path(repo_root).resolve()
    rel_file = _normalize_rel_path(root, file_path)
    lines = added_lines.splitlines() if isinstance(added_lines, str) else list(added_lines)
    now_ms = timestamp_epoch_ms if timestamp_epoch_ms is not None else int(time.time() * 1000)

    seen_hashes: set[str] = set()
    serialized_rows: list[str] = []
    for raw in lines:
        lh = attribution_line_hash(raw)
        if not lh or lh in seen_hashes:
            continue
        seen_hashes.add(lh)
        row = {
            "file_path": rel_file,
            "line_hash": lh,
            "origin": origin,
            "session_id": session_id.strip() or "unknown-session",
            "model": model.strip() or "unknown-model",
            "timestamp_epoch_ms": now_ms,
        }
        serialized_rows.append(json.dumps(row, separators=(",", ":"), sort_keys=True))

    if not serialized_rows:
        return 0

    path = _ledger_path(root)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as handle:
        os.fchmod(handle.fileno(), 0o600)
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            handle.write("\n".join(serialized_rows) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    return len(serialized_rows)


def ingest_transcript_edits(
    repo_root: str | Path,
    transcript_events: Iterable[Mapping[str, Any]],
) -> int:
    """Ingest sidecar/thread edit transcript events (`write_file`, `replace_in_file`, `tab_completion`) into the ledger."""
    total_recorded = 0
    for ev in transcript_events:
        origin_raw = str(ev.get("origin") or "agent").lower()
        origin: Literal["agent", "tab"] = "tab" if origin_raw == "tab" else "agent"
        file_path = ev.get("file_path") or ev.get("path")
        content = ev.get("new_string") or ev.get("content") or ev.get("added_lines")
        if not file_path or content is None:
            continue
        session_id = str(ev.get("session_id") or ev.get("thread_id") or "transcript-session")
        model = str(ev.get("model") or "codna-agent")
        ts = ev.get("timestamp_epoch_ms")
        total_recorded += record_ai_edit(
            repo_root,
            file_path=str(file_path),
            added_lines=content if isinstance(content, (str, list, tuple)) else str(content),
            origin=origin,
            session_id=session_id,
            model=model,
            timestamp_epoch_ms=int(ts) if isinstance(ts, int) else None,
        )
    return total_recorded


def load_attribution_ledger(
    repo_root: str | Path,
) -> tuple[dict[tuple[str, str], AttributionRecord], dict[str, AttributionRecord]]:
    """Load attribution ledger indexed by `(file_path, line_hash)` and fallback global `line_hash` (for file moves)."""
    root = Path(repo_root).resolve()
    path = _ledger_path(root)
    by_file_and_hash: dict[tuple[str, str], AttributionRecord] = {}
    by_hash_only: dict[str, AttributionRecord] = {}

    if not path.is_file():
        return by_file_and_hash, by_hash_only

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, Mapping):
            continue
        origin_val = str(obj.get("origin") or "")
        if origin_val not in ("agent", "tab"):
            continue
        rec = AttributionRecord(
            file_path=str(obj.get("file_path") or ""),
            line_hash=str(obj.get("line_hash") or ""),
            origin="tab" if origin_val == "tab" else "agent",
            session_id=str(obj.get("session_id") or ""),
            model=str(obj.get("model") or ""),
            timestamp_epoch_ms=int(obj.get("timestamp_epoch_ms") or 0),
        )
        if rec.line_hash:
            by_file_and_hash[(rec.file_path, rec.line_hash)] = rec
            by_hash_only[rec.line_hash] = rec

    return by_file_and_hash, by_hash_only


def _parse_line_porcelain(output: str) -> list[tuple[int, str, str, str, str]]:
    """Parse `git blame --line-porcelain` into `(final_line_no, sha, author, orig_filename, code_line)`."""
    entries: list[tuple[int, str, str, str, str]] = []
    lines = output.splitlines()
    idx = 0
    n = len(lines)

    while idx < n:
        header_parts = lines[idx].split()
        if len(header_parts) < 3 or len(header_parts[0]) < 7:
            idx += 1
            continue
        sha = header_parts[0]
        final_line = int(header_parts[2])
        idx += 1
        author = "unknown"
        orig_filename = ""
        code_line = ""
        while idx < n:
            row = lines[idx]
            idx += 1
            if row.startswith("\t"):
                code_line = row[1:]
                break
            if row.startswith("author "):
                author = row[len("author ") :].strip()
            elif row.startswith("filename "):
                orig_filename = row[len("filename ") :].strip()
        entries.append((final_line, sha, author, orig_filename, code_line))

    return entries


def blame_file(
    repo_root: str | Path,
    file_path: str | Path,
    *,
    rev: str | None = None,
) -> list[BlameLineAttribution]:
    """Return per-line attribution (`agent` | `tab` | `human`) for `file_path` across Git commits."""
    root = Path(repo_root).resolve()
    rel_file = _normalize_rel_path(root, file_path)
    by_file_hash, by_hash = load_attribution_ledger(root)

    cmd = ["git", "blame", "--line-porcelain"]
    if rev:
        cmd.append(rev)
    cmd.extend(["--", rel_file])

    proc = subprocess.run(cmd, cwd=str(root), text=True, capture_output=True, check=False)
    if proc.returncode != 0:
        raise BlameError(
            f"git blame failed for {rel_file!r}: {(proc.stderr or proc.stdout).strip()}",
            code="blame_git_failed",
        )

    parsed = _parse_line_porcelain(proc.stdout)
    results: list[BlameLineAttribution] = []

    for line_no, sha, author, orig_filename, content in parsed:
        lh = attribution_line_hash(content)
        matched: AttributionRecord | None = None
        if lh:
            matched = (
                by_file_hash.get((rel_file, lh))
                or (by_file_hash.get((orig_filename, lh)) if orig_filename else None)
                or by_hash.get(lh)
            )
        if matched is not None:
            results.append(
                BlameLineAttribution(
                    line=line_no,
                    sha=sha,
                    author=author,
                    origin=matched.origin,
                    session_id=matched.session_id,
                    model=matched.model,
                    content=content,
                )
            )
        else:
            results.append(
                BlameLineAttribution(
                    line=line_no,
                    sha=sha,
                    author=author,
                    origin="human",
                    session_id=None,
                    model=None,
                    content=content,
                )
            )

    return results


def compute_blame_stats(
    repo_root: str | Path,
    *,
    since: str | None = None,
) -> dict[str, Any]:
    """Compute commit-level and aggregate AI vs Tab vs Human attribution matching `/analytics/ai-code/commits`."""
    root = Path(repo_root).resolve()
    by_file_hash, by_hash = load_attribution_ledger(root)

    rev_range = f"{since}..HEAD" if since else "HEAD"
    log_proc = subprocess.run(
        ["git", "log", "--format=%H%x09%an%x09%ct", rev_range],
        cwd=str(root),
        text=True,
        capture_output=True,
        check=False,
    )
    if log_proc.returncode != 0:
        raise BlameError(
            f"git log failed for range {rev_range!r}: {(log_proc.stderr or log_proc.stdout).strip()}",
            code="blame_stats_log_failed",
        )

    commits_out: list[CommitAttributionStats] = []
    tot_agent = 0
    tot_tab = 0
    tot_human = 0

    for raw in log_proc.stdout.splitlines():
        parts = raw.split("\t")
        if len(parts) < 3:
            continue
        sha, author, ts_str = parts[0], parts[1], parts[2]
        committed_at = int(ts_str) if ts_str.isdigit() else 0

        show_proc = subprocess.run(
            ["git", "show", "--format=", "--unified=0", sha],
            cwd=str(root),
            text=True,
            capture_output=True,
            check=False,
        )
        c_agent = 0
        c_tab = 0
        c_human = 0
        c_models: set[str] = set()
        current_file = ""

        for diff_line in show_proc.stdout.splitlines():
            if diff_line.startswith("+++ b/"):
                current_file = diff_line[len("+++ b/") :].strip()
                continue
            if diff_line.startswith("+") and not diff_line.startswith("+++"):
                code = diff_line[1:]
                lh = attribution_line_hash(code)
                if not lh:
                    continue
                matched = by_file_hash.get((current_file, lh)) or by_hash.get(lh)
                if matched is not None:
                    if matched.origin == "tab":
                        c_tab += 1
                    else:
                        c_agent += 1
                    if matched.model:
                        c_models.add(matched.model)
                else:
                    c_human += 1

        total_added = c_agent + c_tab + c_human
        tot_agent += c_agent
        tot_tab += c_tab
        tot_human += c_human
        commits_out.append(
            CommitAttributionStats(
                commit_sha=sha,
                author=author,
                committed_at=committed_at,
                agent_lines=c_agent,
                tab_lines=c_tab,
                human_lines=c_human,
                total_added_lines=total_added,
                models=tuple(sorted(c_models)),
            )
        )

    grand_total = tot_agent + tot_tab + tot_human
    ai_share = round((tot_agent + tot_tab) / grand_total, 4) if grand_total > 0 else 0.0
    return {
        "endpoint_schema": "/analytics/ai-code/commits",
        "since": since,
        "summary": {
            "total_commits": len(commits_out),
            "agent_lines": tot_agent,
            "tab_lines": tot_tab,
            "human_lines": tot_human,
            "total_added_lines": grand_total,
            "ai_share": ai_share,
        },
        "commits": [c.to_dict() for c in commits_out],
    }


def format_blame_stats_csv(stats_payload: Mapping[str, Any]) -> str:
    """Serialize `compute_blame_stats(...)` output to deterministic CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "commit_sha",
            "author",
            "committed_at",
            "agent_lines",
            "tab_lines",
            "human_lines",
            "total_added_lines",
            "ai_share",
            "models",
        ]
    )
    for c in stats_payload.get("commits", []):
        writer.writerow(
            [
                c.get("commit_sha", ""),
                c.get("author", ""),
                c.get("committed_at", 0),
                c.get("agent_lines", 0),
                c.get("tab_lines", 0),
                c.get("human_lines", 0),
                c.get("total_added_lines", 0),
                c.get("ai_share", 0.0),
                ";".join(c.get("models", [])),
            ]
        )
    return buf.getvalue()


def run_blame_cli(
    argv: Sequence[str],
    *,
    repo_root: str | Path = ".",
) -> dict[str, Any] | str:
    """CLI handler ready to mount as `codna blame <file>` or `codna blame stats [--since <ref>] [--format json|csv]`."""
    args = list(argv)
    if args and args[0] == "stats":
        parser = argparse.ArgumentParser(prog="codna blame stats", add_help=False)
        parser.add_argument("--since", default=None)
        parser.add_argument("--format", choices=("json", "csv"), default="json")
        ns = parser.parse_args(args[1:])
        stats = compute_blame_stats(repo_root, since=ns.since)
        if ns.format == "csv":
            return format_blame_stats_csv(stats)
        return stats

    parser = argparse.ArgumentParser(prog="codna blame", add_help=False)
    parser.add_argument("file")
    parser.add_argument("--rev", default=None)
    ns = parser.parse_args(args)
    lines = blame_file(repo_root, ns.file, rev=ns.rev)
    counts = {"agent": 0, "tab": 0, "human": 0}
    for item in lines:
        counts[item.origin] += 1
    return {
        "file": ns.file,
        "summary": counts,
        "lines": [item.to_dict() for item in lines],
    }
