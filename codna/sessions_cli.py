"""Shared persistence, search, and export for Codna interactive sessions & transcripts.

Reads and writes owner-only (`0700` dir / `0600` file) interactive threads under
``~/.codna/threads/`` (matching ``codna-interactive-thread-service.ts``), plus sidecar
transcript pointers under ``~/.codna/transcripts/``.

Implements ``codna sessions {list,search,export}``.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import errno
import json
import os
from pathlib import Path
import re
import secrets
import stat
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

__all__ = [
    "InteractiveSessionRecord",
    "SearchMatch",
    "SessionsCliError",
    "append_thread_record",
    "cmd_sessions",
    "create_thread_file",
    "export_session",
    "extract_conversation_history",
    "find_latest_session",
    "fork_thread_file",
    "list_all_sessions",
    "load_session_by_id",
    "mint_thread_id",
    "register",
    "search_sessions",
    "state_root",
    "threads_dir",
    "transcripts_dir",
    "update_thread_file",
]

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
_OWNER_DIR_MODE = stat.S_IRWXU
_OWNER_FILE_MODE = stat.S_IRUSR | stat.S_IWUSR
_MAX_HISTORY_MESSAGES = 80
_MAX_HISTORY_CHARS = 32_000
_MAX_RECORDS_PER_THREAD = 2_000
_SYMLINK_ERRNOS = frozenset(
    code
    for code in (getattr(errno, "ELOOP", None), getattr(errno, "EFTYPE", None))
    if code is not None
)


class SessionsCliError(RuntimeError):
    """Structured error surfaced by ``codna sessions`` and session helpers."""

    def __init__(
        self,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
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


@dataclass
class InteractiveSessionRecord:
    """Normalized representation of an interactive thread or sidecar transcript."""

    session_id: str
    engine_session_id: str | None
    title: str
    repo_dir: str
    branch: str | None
    mode: str
    permission: str
    provider: str | None
    model: str | None
    status: str
    created_at_ms: int
    updated_at_ms: int
    additions: int = 0
    deletions: int = 0
    messages: list[dict[str, str]] = field(default_factory=list)
    records: list[dict[str, Any]] = field(default_factory=list)
    pending_ask: dict[str, Any] | None = None
    source: str = "thread"
    source_path: str = ""

    def as_summary_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "engine_session_id": self.engine_session_id,
            "title": self.title,
            "repo_dir": self.repo_dir,
            "branch": self.branch,
            "mode": self.mode,
            "permission": self.permission,
            "provider": self.provider,
            "model": self.model,
            "status": self.status,
            "created_at": _iso_from_ms(self.created_at_ms),
            "updated_at": _iso_from_ms(self.updated_at_ms),
            "created_at_ms": self.created_at_ms,
            "updated_at_ms": self.updated_at_ms,
            "message_count": len(self.messages),
            "additions": self.additions,
            "deletions": self.deletions,
            "source": self.source,
            **(
                {"pending_ask": self.pending_ask}
                if self.pending_ask is not None
                else {}
            ),
        }


@dataclass(frozen=True)
class SearchMatch:
    """One full-text match across sessions and transcripts."""

    session_id: str
    title: str
    repo_dir: str
    updated_at: str
    role: str
    snippet: str
    match_count: int
    source: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "title": self.title,
            "repo_dir": self.repo_dir,
            "updated_at": self.updated_at,
            "role": self.role,
            "snippet": self.snippet,
            "match_count": self.match_count,
            "source": self.source,
        }


def state_root() -> Path:
    for env_name in ("CODNA_RUNTIME_ROOT", "CODNA_HOME"):
        override = (os.environ.get(env_name) or "").strip()
        if override:
            return Path(override).expanduser().resolve()
    return (Path.home() / ".codna").resolve()


def threads_dir(root: Path | None = None) -> Path:
    base = root if root is not None else state_root()
    return base / "threads"


def transcripts_dir(root: Path | None = None) -> Path:
    override = (os.environ.get("CODNA_TRANSCRIPT_ROOT") or "").strip()
    if override and root is None:
        return Path(override).expanduser().resolve() / "transcripts"
    base = root if root is not None else state_root()
    return base / "transcripts"


def _iso_from_ms(ms: int) -> str:
    if ms <= 0:
        return datetime.fromtimestamp(0, tz=timezone.utc).isoformat()
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).isoformat()


def _ensure_owner_dir(path: Path) -> None:
    if path.is_symlink():
        raise SessionsCliError(
            "sessions_symlink_rejected",
            f"Refusing symlinked sessions directory: {path}",
            {"path": str(path)},
        )
    path.mkdir(parents=True, exist_ok=True, mode=_OWNER_DIR_MODE)
    if os.name != "nt":
        try:
            os.chmod(path, _OWNER_DIR_MODE)
        except OSError:
            pass


def _read_json_nofollow(path: Path) -> Any:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(path), flags)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno in _SYMLINK_ERRNOS:
            return None
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None
        with os.fdopen(fd, "r", encoding="utf-8", errors="replace") as handle:
            fd = -1
            return json.load(handle)
    except (OSError, ValueError):
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        return None


def _write_owner_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    _ensure_owner_dir(path.parent)
    tmp_name = f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    tmp_path = path.parent / tmp_name
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(tmp_path), flags, _OWNER_FILE_MODE)
    try:
        if os.name != "nt":
            try:
                os.fchmod(fd, _OWNER_FILE_MODE)
            except OSError:
                pass
        data = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        os.write(fd, data)
        os.fsync(fd)
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    os.close(fd)
    os.replace(tmp_path, path)


def mint_thread_id(now_ms: int | None = None, suffix: str | None = None) -> str:
    ts_ms = now_ms if now_ms is not None else int(time.time() * 1000)
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    stamp = dt.strftime("%Y%m%dT%H%M%SZ")
    raw_token = suffix if suffix is not None else secrets.token_hex(3)
    token = re.sub(r"[^A-Za-z0-9]", "", raw_token)[:8] or "000000"
    return f"thread-{stamp}-{token}"


def _derive_title(prompt: str, fallback: str) -> str:
    first_line = ""
    for line in (prompt or "").splitlines():
        cleaned = line.strip()
        if cleaned:
            first_line = cleaned
            break
    if not first_line:
        return fallback
    return first_line[:77] + "..." if len(first_line) > 80 else first_line


def _detect_git_branch(repo_dir: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", repo_dir, "symbolic-ref", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0:
            branch = proc.stdout.strip()
            return branch or None
    except OSError:
        return None
    except subprocess.TimeoutExpired:
        return None
    return None


def permission_for_mode(mode: str) -> str:
    normalized = (mode or "agent").strip().lower()
    if normalized == "ask":
        return "read-only"
    if normalized == "plan":
        return "default"
    return "full-access"


def mode_from_permission(permission: str, explicit_mode: str | None = None) -> str:
    if explicit_mode in ("ask", "plan", "agent"):
        return explicit_mode
    if permission == "read-only":
        return "ask"
    if permission == "default":
        return "plan"
    return "agent"


def extract_conversation_history(
    records: Sequence[Mapping[str, Any]],
    prior_history: Sequence[Mapping[str, Any]] | None = None,
    *,
    exclude_trailing_user: bool = False,
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    if prior_history:
        for item in prior_history:
            if not isinstance(item, Mapping):
                continue
            role = item.get("role")
            content = item.get("content")
            if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                out.append({"role": role, "content": content.strip()[:_MAX_HISTORY_CHARS]})

    assistant_by_id: dict[str, str] = {}
    ordered: list[tuple[str, str]] = []
    for rec in records:
        if not isinstance(rec, Mapping):
            continue
        ev = rec.get("event")
        if not isinstance(ev, Mapping):
            continue
        ev_type = ev.get("type")
        if ev_type not in ("agent.message", "turn.message"):
            continue
        chunk = ev.get("chunk")
        if not isinstance(chunk, Mapping):
            continue
        text = chunk.get("text")
        role = chunk.get("role")
        if not isinstance(text, str) or not text.strip():
            continue
        trimmed = text.strip()
        if role == "user":
            ordered.append(("user", trimmed))
        elif role == "assistant":
            msg_id = chunk.get("message_id")
            key = msg_id if isinstance(msg_id, str) and msg_id else f"m_{len(ordered)}"
            if key not in assistant_by_id:
                ordered.append(("assistant", key))
            assistant_by_id[key] = trimmed

    if exclude_trailing_user and ordered and ordered[-1][0] == "user":
        ordered.pop()

    for kind, val in ordered:
        if kind == "user":
            out.append({"role": "user", "content": val[:_MAX_HISTORY_CHARS]})
        else:
            body = assistant_by_id.get(val, "")
            if body:
                out.append({"role": "assistant", "content": body[:_MAX_HISTORY_CHARS]})

    return out[-_MAX_HISTORY_MESSAGES:]


def _extract_pending_ask(records: Sequence[Mapping[str, Any]], status: str) -> dict[str, Any] | None:
    resolved_ids: set[str] = set()
    open_asks: list[dict[str, Any]] = []
    for rec in records:
        if not isinstance(rec, Mapping):
            continue
        ev = rec.get("event")
        if not isinstance(ev, Mapping):
            continue
        ev_type = ev.get("type")
        if ev_type == "agent.ask":
            ask = ev.get("ask")
            if isinstance(ask, Mapping) and isinstance(ask.get("ask_id"), str):
                open_asks.append(dict(ask))
        elif ev_type in ("turn.ask_resolved", "session.ask_resolved"):
            ask_id = ev.get("ask_id")
            if isinstance(ask_id, str):
                resolved_ids.add(ask_id)
    for ask in reversed(open_asks):
        if ask["ask_id"] not in resolved_ids:
            if status in ("needs-input", "working"):
                return ask
    return None


def _parse_thread_file(path: Path) -> InteractiveSessionRecord | None:
    raw = _read_json_nofollow(path)
    if not isinstance(raw, dict):
        return None
    thread_id = raw.get("threadId")
    if raw.get("version") != 1 or not isinstance(thread_id, str) or not _SAFE_ID_RE.match(thread_id):
        return None
    repo_dir = raw.get("repoDir")
    title = raw.get("title")
    created_at = raw.get("createdAt")
    updated_at = raw.get("updatedAt")
    if not isinstance(repo_dir, str) or not isinstance(title, str):
        return None
    if not isinstance(created_at, (int, float)) or not isinstance(updated_at, (int, float)):
        return None
    raw_records = raw.get("records") if isinstance(raw.get("records"), list) else []
    records: list[dict[str, Any]] = [
        dict(r)
        for r in raw_records
        if isinstance(r, Mapping) and isinstance(r.get("event"), Mapping)
    ]
    prior = raw.get("priorHistory") if isinstance(raw.get("priorHistory"), list) else None
    messages = extract_conversation_history(records, prior, exclude_trailing_user=False)
    permission = str(raw.get("permission") or "default")
    explicit_mode = raw.get("mode") if isinstance(raw.get("mode"), str) else None
    status = str(raw.get("status") or "done")
    engine_session_id = raw.get("engineSessionId")
    pending_ask = _extract_pending_ask(records, status)
    return InteractiveSessionRecord(
        session_id=thread_id,
        engine_session_id=engine_session_id if isinstance(engine_session_id, str) and engine_session_id else None,
        title=title,
        repo_dir=repo_dir,
        branch=raw.get("branch") if isinstance(raw.get("branch"), str) else None,
        mode=mode_from_permission(permission, explicit_mode),
        permission=permission,
        provider=raw.get("provider") if isinstance(raw.get("provider"), str) else None,
        model=raw.get("model") if isinstance(raw.get("model"), str) else None,
        status=status,
        created_at_ms=int(created_at),
        updated_at_ms=int(updated_at),
        additions=int(raw.get("additions") or 0),
        deletions=int(raw.get("deletions") or 0),
        messages=messages,
        records=records,
        pending_ask=pending_ask,
        source="thread",
        source_path=str(path),
    )


def _normalise_sdk_message(entry: Any) -> dict[str, str] | None:
    if not isinstance(entry, Mapping):
        return None
    role = entry.get("role")
    if role not in ("user", "assistant"):
        return None
    content = entry.get("content")
    text = ""
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, Mapping) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        text = "".join(parts)
    trimmed = text.strip()
    if not trimmed:
        return None
    return {"role": role, "content": trimmed[:_MAX_HISTORY_CHARS]}


def _parse_transcript_pointer(pointer_file: Path, seen_engine_ids: set[str]) -> InteractiveSessionRecord | None:
    raw = _read_json_nofollow(pointer_file)
    if not isinstance(raw, Mapping):
        return None
    session_id = raw.get("sessionId")
    messages_path_str = raw.get("messagesPath")
    if not isinstance(session_id, str) or not _SAFE_ID_RE.match(session_id):
        return None
    if session_id in seen_engine_ids:
        return None
    if not isinstance(messages_path_str, str) or not messages_path_str.strip():
        return None
    msg_path = Path(messages_path_str.strip())
    msg_doc = _read_json_nofollow(msg_path)
    if msg_doc is None:
        return None
    raw_list: list[Any] | None = None
    if isinstance(msg_doc, list):
        raw_list = msg_doc
    elif isinstance(msg_doc, Mapping) and isinstance(msg_doc.get("messages"), list):
        raw_list = msg_doc["messages"]
    if not raw_list:
        return None
    messages = [m for m in (_normalise_sdk_message(x) for x in raw_list) if m is not None]
    if not messages:
        return None
    try:
        st = pointer_file.stat()
        mtime_ms = int(st.st_mtime * 1000)
    except OSError:
        mtime_ms = 0
    first_user = next((m["content"] for m in messages if m["role"] == "user"), "")
    title = _derive_title(first_user, session_id)
    repo_dir = ""
    manifest_candidate = msg_path.parent / "runtime_manifest.json"
    manifest = _read_json_nofollow(manifest_candidate)
    if isinstance(manifest, Mapping):
        wd = manifest.get("working_dir") or manifest.get("repository_root")
        if isinstance(wd, str):
            repo_dir = wd
    return InteractiveSessionRecord(
        session_id=session_id,
        engine_session_id=session_id,
        title=title,
        repo_dir=repo_dir,
        branch=None,
        mode="agent",
        permission="default",
        provider=manifest.get("provider") if isinstance(manifest, Mapping) and isinstance(manifest.get("provider"), str) else None,
        model=manifest.get("model") if isinstance(manifest, Mapping) and isinstance(manifest.get("model"), str) else None,
        status="done",
        created_at_ms=mtime_ms,
        updated_at_ms=mtime_ms,
        messages=messages,
        records=[],
        source="transcript",
        source_path=str(pointer_file),
    )


def list_all_sessions(
    *,
    root: Path | None = None,
    workspace_dir: str | Path | None = None,
) -> list[InteractiveSessionRecord]:
    t_dir = threads_dir(root)
    tr_dir = transcripts_dir(root)
    sessions: list[InteractiveSessionRecord] = []
    seen_engine_ids: set[str] = set()

    if t_dir.is_dir() and not t_dir.is_symlink():
        try:
            entries = sorted(t_dir.iterdir())
        except OSError:
            entries = []
        for entry in entries:
            if not entry.name.endswith(".json") or entry.name.endswith(".tmp"):
                continue
            parsed = _parse_thread_file(entry)
            if parsed is not None:
                sessions.append(parsed)
                seen_engine_ids.add(parsed.session_id)
                if parsed.engine_session_id:
                    seen_engine_ids.add(parsed.engine_session_id)

    if tr_dir.is_dir() and not tr_dir.is_symlink():
        try:
            tr_entries = sorted(tr_dir.iterdir())
        except OSError:
            tr_entries = []
        for entry in tr_entries:
            if not entry.name.endswith(".json") or entry.name.endswith(".tmp"):
                continue
            parsed = _parse_transcript_pointer(entry, seen_engine_ids)
            if parsed is not None:
                sessions.append(parsed)

    if workspace_dir is not None:
        ws_resolved = str(Path(workspace_dir).expanduser().resolve())
        sessions = [
            s
            for s in sessions
            if s.repo_dir and str(Path(s.repo_dir).expanduser().resolve()) == ws_resolved
        ]

    sessions.sort(key=lambda s: (s.updated_at_ms, s.created_at_ms, s.session_id), reverse=True)
    return sessions


def load_session_by_id(
    session_id: str,
    *,
    root: Path | None = None,
) -> InteractiveSessionRecord:
    clean = (session_id or "").strip()
    if not clean or not _SAFE_ID_RE.match(clean):
        raise SessionsCliError(
            "session_id_invalid",
            f"Invalid session id: {session_id!r}",
            {"session_id": session_id},
        )
    all_sessions = list_all_sessions(root=root)
    for rec in all_sessions:
        if rec.session_id == clean or rec.engine_session_id == clean:
            return rec
    # Allow unique prefix matching when >= 6 chars
    if len(clean) >= 6:
        prefix_matches = [
            rec
            for rec in all_sessions
            if rec.session_id.startswith(clean)
            or (rec.engine_session_id and rec.engine_session_id.startswith(clean))
        ]
        if len(prefix_matches) == 1:
            return prefix_matches[0]
        if len(prefix_matches) > 1:
            raise SessionsCliError(
                "session_id_ambiguous",
                f"Session prefix {clean!r} matched {len(prefix_matches)} sessions.",
                {"candidates": [m.session_id for m in prefix_matches[:10]]},
            )
    raise SessionsCliError(
        "session_not_found",
        f"Session {clean!r} was not found.",
        {"session_id": clean},
    )


def find_latest_session(
    workspace_dir: str | Path,
    *,
    root: Path | None = None,
) -> InteractiveSessionRecord:
    scoped = list_all_sessions(root=root, workspace_dir=workspace_dir)
    if scoped:
        return scoped[0]
    raise SessionsCliError(
        "no_recent_session",
        f"No previous interactive session found in workspace {Path(workspace_dir).resolve()}.",
        {"workspace_dir": str(Path(workspace_dir).resolve())},
    )


def create_thread_file(
    *,
    repo_dir: str | Path,
    prompt: str,
    mode: str = "agent",
    provider: str | None = None,
    model: str | None = None,
    engine_session_id: str | None = None,
    prior_history: Sequence[Mapping[str, str]] | None = None,
    root: Path | None = None,
    thread_id: str | None = None,
) -> dict[str, Any]:
    resolved_repo = str(Path(repo_dir).expanduser().resolve())
    now_ms = int(time.time() * 1000)
    tid = thread_id or mint_thread_id(now_ms)
    t_dir = threads_dir(root)
    _ensure_owner_dir(t_dir)
    while (t_dir / f"{tid}.json").exists() and thread_id is None:
        tid = mint_thread_id(now_ms)
    permission = permission_for_mode(mode)
    branch = _detect_git_branch(resolved_repo)
    doc: dict[str, Any] = {
        "version": 1,
        "threadId": tid,
        "title": _derive_title(prompt, tid),
        "repoDir": resolved_repo,
        "permission": permission,
        "mode": mode,
        "createdAt": now_ms,
        "updatedAt": now_ms,
        "status": "working",
        "additions": 0,
        "deletions": 0,
        "nextSeq": 1,
        "records": [],
    }
    if branch:
        doc["branch"] = branch
    if provider:
        doc["provider"] = provider
    if model:
        doc["model"] = model
    if engine_session_id:
        doc["engineSessionId"] = engine_session_id
    if prior_history:
        doc["priorHistory"] = [
            {"role": str(m["role"]), "content": str(m["content"])}
            for m in prior_history
            if m.get("role") in ("user", "assistant") and m.get("content")
        ]
    _write_owner_json_atomic(t_dir / f"{tid}.json", doc)
    return doc


def fork_thread_file(
    source: InteractiveSessionRecord,
    *,
    repo_dir: str | Path | None = None,
    mode: str | None = None,
    model: str | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    target_repo = str(Path(repo_dir or source.repo_dir or ".").expanduser().resolve())
    effective_mode = mode or source.mode
    effective_model = model or source.model
    now_ms = int(time.time() * 1000)
    tid = mint_thread_id(now_ms)
    t_dir = threads_dir(root)
    _ensure_owner_dir(t_dir)
    while (t_dir / f"{tid}.json").exists():
        tid = mint_thread_id(now_ms)
    doc: dict[str, Any] = {
        "version": 1,
        "threadId": tid,
        "title": f"{source.title} (fork)",
        "forkedFrom": source.session_id,
        "repoDir": target_repo,
        "permission": permission_for_mode(effective_mode),
        "mode": effective_mode,
        "createdAt": now_ms,
        "updatedAt": now_ms,
        "status": "done",
        "additions": 0,
        "deletions": 0,
        "nextSeq": 1,
        "priorHistory": list(source.messages),
        "records": [],
    }
    branch = _detect_git_branch(target_repo) or source.branch
    if branch:
        doc["branch"] = branch
    if source.provider:
        doc["provider"] = source.provider
    if effective_model:
        doc["model"] = effective_model
    _write_owner_json_atomic(t_dir / f"{tid}.json", doc)
    return doc


def append_thread_record(
    thread_doc: dict[str, Any],
    event: Mapping[str, Any],
    *,
    status: str | None = None,
    engine_session_id: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    root: Path | None = None,
    flush: bool = True,
) -> dict[str, Any]:
    records = thread_doc.setdefault("records", [])
    last_seq = records[-1]["seq"] if records and isinstance(records[-1].get("seq"), int) else 0
    next_seq = max(int(thread_doc.get("nextSeq") or 1), last_seq + 1)
    now_ms = int(time.time() * 1000)
    rec = {"seq": next_seq, "at": now_ms, "event": dict(event)}
    records.append(rec)
    if len(records) > _MAX_RECORDS_PER_THREAD:
        thread_doc["records"] = [records[0], *records[-(_MAX_RECORDS_PER_THREAD - 1) :]]
    thread_doc["nextSeq"] = next_seq + 1
    thread_doc["updatedAt"] = now_ms
    if status is not None:
        thread_doc["status"] = status
    if engine_session_id:
        thread_doc["engineSessionId"] = engine_session_id
    if provider:
        thread_doc["provider"] = provider
    if model:
        thread_doc["model"] = model
    if flush:
        update_thread_file(thread_doc, root=root)
    return rec


def update_thread_file(thread_doc: Mapping[str, Any], *, root: Path | None = None) -> None:
    tid = str(thread_doc.get("threadId") or "")
    if not tid or not _SAFE_ID_RE.match(tid):
        raise SessionsCliError("session_id_invalid", f"Invalid threadId: {tid!r}")
    target = threads_dir(root) / f"{tid}.json"
    _write_owner_json_atomic(target, thread_doc)


def _highlight_snippet(text: str, pattern: re.Pattern[str], context_chars: int = 60) -> tuple[str, int]:
    matches = list(pattern.finditer(text))
    if not matches:
        return "", 0
    first = matches[0]
    start = max(0, first.start() - context_chars)
    end = min(len(text), first.end() + context_chars)
    window = text[start:end].replace("\n", " ").replace("\r", " ")
    highlighted = pattern.sub(lambda m: f"<<{m.group(0)}>>", window)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    return f"{prefix}{highlighted}{suffix}", len(matches)


def search_sessions(
    query: str,
    *,
    root: Path | None = None,
    workspace_dir: str | Path | None = None,
    limit: int = 50,
) -> list[SearchMatch]:
    cleaned = (query or "").strip()
    if not cleaned:
        raise SessionsCliError("search_query_empty", "Search query must be non-empty.")
    if limit < 1:
        raise SessionsCliError("search_limit_invalid", "--limit must be >= 1.")

    pattern = re.compile(re.escape(cleaned), re.IGNORECASE)
    sessions = list_all_sessions(root=root, workspace_dir=workspace_dir)
    results: list[SearchMatch] = []

    for session in sessions:
        # Check title first
        title_snippet, title_count = _highlight_snippet(session.title, pattern)
        session_hits = 0
        best_snippet = ""
        best_role = "title"

        if title_count > 0:
            session_hits += title_count
            best_snippet = title_snippet

        for msg in session.messages:
            snippet, count = _highlight_snippet(msg["content"], pattern)
            if count > 0:
                session_hits += count
                if not best_snippet or best_role == "title":
                    best_snippet = snippet
                    best_role = msg["role"]

        # Also check tool titles / ask prompts in raw records
        for rec in session.records:
            ev = rec.get("event") or {}
            extra_text = ""
            if ev.get("type") == "agent.tool" and isinstance(ev.get("activity"), Mapping):
                extra_text = str(ev["activity"].get("title") or "")
            elif ev.get("type") == "agent.ask" and isinstance(ev.get("ask"), Mapping):
                extra_text = str(ev["ask"].get("prompt") or "")
            if extra_text:
                snippet, count = _highlight_snippet(extra_text, pattern)
                if count > 0:
                    session_hits += count
                    if not best_snippet:
                        best_snippet = snippet
                        best_role = str(ev.get("type"))

        if session_hits > 0:
            results.append(
                SearchMatch(
                    session_id=session.session_id,
                    title=session.title,
                    repo_dir=session.repo_dir,
                    updated_at=_iso_from_ms(session.updated_at_ms),
                    role=best_role,
                    snippet=best_snippet,
                    match_count=session_hits,
                    source=session.source,
                )
            )
            if len(results) >= limit:
                break

    return results


def export_session(
    session_id: str,
    *,
    fmt: str = "md",
    root: Path | None = None,
) -> str:
    normalized_fmt = (fmt or "md").strip().lower()
    if normalized_fmt not in ("md", "markdown", "json"):
        raise SessionsCliError(
            "export_format_invalid",
            f"Unsupported export format {fmt!r}; expected 'md' or 'json'.",
            {"format": fmt},
        )
    session = load_session_by_id(session_id, root=root)
    if normalized_fmt == "json":
        payload = {
            **session.as_summary_dict(),
            "messages": session.messages,
            "records": session.records,
        }
        return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"

    lines = [
        f"# {session.title}",
        "",
        f"- **Session ID**: `{session.session_id}`",
        *([f"- **Engine Session ID**: `{session.engine_session_id}`"] if session.engine_session_id and session.engine_session_id != session.session_id else []),
        *([f"- **Workspace**: `{session.repo_dir}`"] if session.repo_dir else []),
        *([f"- **Branch**: `{session.branch}`"] if session.branch else []),
        f"- **Mode**: `{session.mode}`",
        *([f"- **Model**: `{session.model}`"] if session.model else []),
        f"- **Updated**: `{_iso_from_ms(session.updated_at_ms)}`",
        "",
        "---",
        "",
    ]
    for msg in session.messages:
        lines.extend(["## User" if msg["role"] == "user" else "## Assistant", "", msg["content"], ""])
    return "\n".join(lines).rstrip() + "\n"


def cmd_sessions(args: argparse.Namespace) -> int:
    action = getattr(args, "sessions_action", None) or "list"
    try:
        if action == "list":
            ws = getattr(args, "workspace", None)
            rows = list_all_sessions(workspace_dir=ws if ws else None)
            limit = int(getattr(args, "limit", 50) or 50)
            rows = rows[: max(1, limit)]
            if getattr(args, "as_json", False):
                print(json.dumps({"sessions": [r.as_summary_dict() for r in rows], "count": len(rows)}, indent=2))
                return 0
            if not rows:
                print("No persisted sessions found.")
                return 0
            for r in rows:
                model_tag = f" [{r.model}]" if r.model else ""
                print(
                    f"{r.session_id}  {r.status:<16}  {_iso_from_ms(r.updated_at_ms)}  "
                    f"{r.title}{model_tag}"
                )
            return 0

        if action == "search":
            query = getattr(args, "query", "")
            ws = getattr(args, "workspace", None)
            limit = int(getattr(args, "limit", 50) or 50)
            matches = search_sessions(query, workspace_dir=ws if ws else None, limit=limit)
            if getattr(args, "as_json", False):
                print(json.dumps({"query": query, "matches": [m.as_dict() for m in matches], "count": len(matches)}, indent=2))
                return 0
            if not matches:
                print(f"No sessions matched {query!r}.")
                return 0
            for m in matches:
                print(f"{m.session_id} ({m.match_count} hit{'s' if m.match_count != 1 else ''}) — {m.title}")
                print(f"  [{m.role}] {m.snippet}")
            return 0

        if action == "export":
            target_id = getattr(args, "session_id", "")
            fmt = getattr(args, "format", "md")
            out_path = getattr(args, "output", None)
            rendered = export_session(target_id, fmt=fmt)
            if out_path:
                dest = Path(out_path).expanduser().resolve()
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(rendered, encoding="utf-8")
                print(json.dumps({"ok": True, "session_id": target_id, "format": fmt, "output": str(dest)}))
            else:
                sys.stdout.write(rendered)
            return 0

        raise SessionsCliError("sessions_unknown_action", f"Unknown sessions action: {action!r}")
    except SessionsCliError as exc:
        print(json.dumps(exc.to_dict(), indent=2), file=sys.stderr)
        return 1


def register(subparsers: Any) -> None:
    p = subparsers.add_parser(
        "sessions",
        help="List, search, and export local interactive sessions and sidecar transcripts.",
    )
    sub = p.add_subparsers(dest="sessions_action")

    p_list = sub.add_parser("list", help="List persisted local sessions.")
    p_list.add_argument("--workspace", help="Filter sessions to a specific workspace directory")
    p_list.add_argument("--limit", type=int, default=50, help="Maximum sessions to return (default: 50)")
    p_list.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output")
    p_list.set_defaults(func=cmd_sessions, sessions_action="list")

    p_search = sub.add_parser("search", help="Full-text search across session transcripts.")
    p_search.add_argument("query", help="Case-insensitive search text")
    p_search.add_argument("--workspace", help="Filter search to a specific workspace directory")
    p_search.add_argument("--limit", type=int, default=50, help="Maximum matching sessions (default: 50)")
    p_search.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output")
    p_search.set_defaults(func=cmd_sessions, sessions_action="search")

    p_export = sub.add_parser("export", help="Export a session transcript as Markdown or JSON.")
    p_export.add_argument("session_id", help="Session or thread ID (or unique prefix)")
    p_export.add_argument("--format", choices=["md", "json"], default="md", help="Export format (default: md)")
    p_export.add_argument("-o", "--output", help="Write exported transcript to file instead of stdout")
    p_export.set_defaults(func=cmd_sessions, sessions_action="export")

    p.add_argument("--workspace", help="Filter sessions to a specific workspace directory")
    p.add_argument("--limit", type=int, default=50, help="Maximum sessions to return (default: 50)")
    p.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output")
    p.set_defaults(func=cmd_sessions, sessions_action="list")
