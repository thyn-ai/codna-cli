"""Which checkout a run works in, read back from its ledger (Run API `GET /runs`).

**Why this is its own module.** The Run API's list route needs one fact per ledger — "which repository
does this run belong to?" — and that fact lives at the FRONT of the file, while every other list fact
(ended / outcome / stalled / last_seq) is read from the TAIL. Two opposite windows, two different
questions. `run_api_support` holds the tail readers and had reached the repository's 1000-line
ceiling; a front-of-file reader is a genuine separate concern rather than a slice taken for size, so
it lives here.

**Why the answer can be `None`, and why that is not a failure.** `repo_dir` was added to a run's
opening notification after the first runs were written, so a ledger that predates it has nothing to
report. The honest answer for such a run is "this ledger does not say" — a caller must present that as
unknown, because the bug this field exists to remove was exactly the opposite: every durable row was
labelled with whichever folder the IDE window happened to have open, so a run from repo A appeared
under repo B after the window was reopened elsewhere.

**Why the read is bounded.** The value is written once, by the `run.started` notification that is a
run's FIRST record. Scanning only the first 64 KiB keeps a list read independent of how large a run's
ledger has grown (a long run writes one line per streamed event), and it is what makes the answer
cheap for the ledgers that have nothing to find.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Final

from .ledger import LedgerError, LedgerRecord
from .run_contracts import derive_run_title

__all__ = ["head_facts_of", "repo_dir_of", "title_of"]

# How far FORWARD the scan looks. Older ledgers that predate `title` on `run.started` record the
# user's task brief in `session.turn_requested` around record 12-16, so 40 records inside the
# bounded 64 KiB head window covers both new and legacy ledgers in O(1) disk I/O.
_HEAD_SCAN_RECORDS: Final = 40
_HEAD_WINDOW_BYTES: Final = 64 * 1024
_EPISODE_READ_BYTES: Final = 16 * 1024


def _brief_from_turn_prompt(raw_prompt: str) -> str:
    """Extract the user's brief from a wrapped `plan_prompt` / `implement_prompt`, or return raw text."""
    text = raw_prompt.split("<codna-turn-memory>", 1)[0].strip()
    marker = "\n\nTask:\n"
    idx = text.find(marker)
    if idx >= 0:
        after = text[idx + len(marker) :]
        for end_marker in (
            "\n\nIf the task asks for a change,",
            "\n\nIf the task asks for NO change",
            "\n\nHuman steering (oldest first):",
        ):
            end_idx = after.find(end_marker)
            if end_idx >= 0:
                after = after[:end_idx]
                break
        return after.strip()
    return text


def _episode_facts_of(ledger_path: Path) -> tuple[str | None, str | None]:
    """Fallback ``(repo_dir, title)`` from ``<run_dir>/episodes/task-1.json`` for older runs."""
    ep_path = ledger_path.parent / "episodes" / "task-1.json"
    try:
        if not ep_path.is_file():
            return None, None
        with ep_path.open("rb") as handle:
            raw = handle.read(_EPISODE_READ_BYTES)
        parsed = json.loads(raw.decode("utf-8"))
        if isinstance(parsed, dict):
            repo_dir: str | None = None
            raw_repo = parsed.get("repo_dir") or parsed.get("working_dir")
            if isinstance(raw_repo, str) and raw_repo.startswith("/"):
                repo_dir = raw_repo
            title: str | None = None
            brief = parsed.get("brief")
            if isinstance(brief, str):
                derived = derive_run_title(brief)
                if derived:
                    title = derived
            return repo_dir, title
    except (OSError, UnicodeDecodeError, ValueError):
        return None, None
    return None, None


def head_facts_of(path: Path) -> tuple[str | None, str | None]:
    """Read ``(repo_dir, title)`` from the ledger's opening records in one bounded 64 KiB pass."""
    records = _head_records(path, limit=_HEAD_SCAN_RECORDS)
    repo_dir: str | None = None
    title: str | None = None
    for record in records:
        if record.kind == "note":
            if repo_dir is None:
                raw_repo = record.payload.get("repo_dir")
                if isinstance(raw_repo, str) and raw_repo.startswith("/"):
                    repo_dir = raw_repo
            if title is None:
                raw_title = record.payload.get("title")
                if isinstance(raw_title, str):
                    derived = derive_run_title(raw_title)
                    if derived:
                        title = derived
        elif title is None and record.kind == "turn.event":
            event_type = record.payload.get("event_type")
            inner = record.payload.get("payload")
            if event_type in ("user.message", "turn.user_message") and isinstance(inner, dict):
                raw_text = inner.get("text") or inner.get("prompt")
                if isinstance(raw_text, str):
                    derived = derive_run_title(raw_text)
                    if derived:
                        title = derived
            elif event_type == "session.turn_requested" and isinstance(inner, dict):
                raw_prompt = inner.get("prompt")
                if isinstance(raw_prompt, str):
                    derived = derive_run_title(_brief_from_turn_prompt(raw_prompt))
                    if derived:
                        title = derived
        if repo_dir is not None and title is not None:
            break
    if repo_dir is None or title is None:
        ep_repo, ep_title = _episode_facts_of(path)
        if repo_dir is None:
            repo_dir = ep_repo
        if title is None:
            title = ep_title
    return repo_dir, title


def repo_dir_of(path: Path) -> str | None:
    """The checkout the run works in, from the ledger's opening notification. ``None`` when unrecorded.

    The FIRST absolute ``repo_dir`` on a run-level record wins. A ledger can hold several — a resumed
    run re-notifies on ``continue_as_new`` — and they are the same checkout by construction (the run's
    spec is carried across the boundary), so taking the first is deterministic and independent of how
    many generations the run needed.

    Only a ``note`` is a candidate: ``turn.event`` records wrap the engine's own payload, so a
    ``repo_dir`` inside one describes the engine's message rather than the run.
    """
    repo_dir, _ = head_facts_of(path)
    return repo_dir


def title_of(path: Path) -> str | None:
    """Human-readable run title from the ledger's opening notification, or ``None`` when unrecorded."""
    _, title = head_facts_of(path)
    return title


def _head_records(path: Path, *, limit: int) -> list[LedgerRecord]:
    """Up to ``limit`` complete records from the START of the file, reading only the first 64 KiB.

    The mirror of `run_api_support._tail_records`, and bounded the same way.

    EVERY chunk is considered, including a final one with no trailing newline — the same rule the tail
    reader follows, and it matters here: a run that has only just started may have exactly one record,
    and dropping the last chunk unconditionally would report "no repository" for the one ledger that
    definitely has one. A record that is genuinely half-written fails to decode as a `LedgerRecord`
    (it is missing `seq`/`hash`/…) and is skipped, so tolerance here does not admit a partial row.
    """
    try:
        with path.open("rb") as handle:
            head = handle.read(_HEAD_WINDOW_BYTES)
    except OSError:
        return []
    if not head:
        return []
    found: list[LedgerRecord] = []
    for raw in head.split(b"\n"):
        text = raw.strip()
        if not text:
            continue
        try:
            decoded = json.loads(text.decode("utf-8"))
            if not isinstance(decoded, dict):
                continue
            found.append(LedgerRecord.from_payload(decoded))
        except (UnicodeDecodeError, json.JSONDecodeError, LedgerError):
            # A damaged leading line must not hide the rest of the window: the repository is a
            # convenience for a sidebar, and `ledger_problems` is where an integrity failure is
            # reported. Stopping here would turn one bad line into "this run has no repository".
            continue
        if len(found) >= limit:
            break
    return found
