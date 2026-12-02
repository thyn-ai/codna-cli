"""Deterministic detection of conversational / read-only tasks that require zero repository edits.

A durable task starts with ``plan_task`` (a read-only turn with full repository read/search tools).
When the user's prompt is a greeting, a question, or an explanation request — or when ``plan_task``
explicitly concludes that no file modification is needed — routing directly to completion finishes
in one fast turn without creating git branches, running test suites, or opening pull requests.

Pure stdlib leaf module: no clock, no randomness, no I/O, safe inside the Temporal workflow sandbox.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Final

__all__ = [
    "extract_turn_assistant_text",
    "is_conversational_query",
    "is_no_change_plan",
    "is_trivial_greeting",
    "reply_declares_no_change",
]

# Short standalone greetings, acknowledgements, and pleasantries that need neither Telys indexing
# nor a multi-step code-mutation pipeline.
_TRIVIAL_GREETING_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:"
    r"hi|hello|hey|yo|sup|howdy|hola|bonjour|"
    r"hi\s+there|hello\s+there|hey\s+there|"
    r"good\s+(?:morning|afternoon|evening|day)|"
    r"thanks|thank\s+you|thx|ty|"
    r"ping|test|are\s+you\s+there|who\s+are\s+you|what\s+can\s+you\s+do"
    r")[\s!.,?]*$",
    re.IGNORECASE,
)

# Action verbs indicating the user is asking for code, file, git, or command mutations.
_MUTATION_INTENT_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:"
    r"fix|fixes|fixing|add|adds|adding|update|updates|updating|"
    r"remove|removes|removing|delete|deletes|deleting|"
    r"edit|edits|editing|modify|modifies|modifying|change|changes|changing|"
    r"create|creates|creating|write|writes|writing|"
    r"implement|implements|implementing|refactor|refactors|refactoring|"
    r"rename|renames|renaming|replace|replaces|replacing|"
    r"patch|patches|patching|upgrade|upgrades|upgrading|"
    r"install|configure|commit|push|merge|revert|"
    r"wire|expose|migrate|port|convert|scaffold|"
    r"build\s+(?:a|an|the)\b|make\s+(?:a|an|the|it)\b|apply\b|clean\s+up"
    r")\b",
    re.IGNORECASE,
)

# Negated mutation phrases ("without modifying", "do not change", "don't edit") that reinforce read-only intent.
_NEGATED_MUTATION_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:without|do\s+not|don't|never|no\s+need\s+to)\s+"
    r"(?:changing|modifying|editing|touching|writing|updating|creating|deleting|"
    r"change|modify|edit|touch|write|update|create|delete)\b",
    re.IGNORECASE,
)

# Read-only interrogative / explanatory openings.
_READONLY_QUERY_LEAD_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:@file:\S+\s+)*(?:"
    r"what\s+(?:is|are|does|do|packages|files|modules|classes|functions|commands|happens|makes)\b|"
    r"how\s+(?:does|do|is|are|many|much)\b|"
    r"where\s+(?:is|are|does|do|can\s+i\s+find)\b|"
    r"why\s+(?:does|do|is|are|did)\b|"
    r"which\s+(?:files?|packages?|modules?|functions?|classes?|endpoints?|routes?)\b|"
    r"who\s+(?:calls|owns|uses|wrote)\b|"
    r"(?:can|could)\s+you\s+(?:explain|describe|summarize|tell\s+me|walk\s+me\s+through|list)\b|"
    r"(?:please\s+)?(?:explain|summarize|describe|walk\s+me\s+through|tell\s+me\s+about)\b|"
    r"list\s+(?:all\s+|the\s+)?(?:packages|files|modules|extensions|routes|endpoints|commands|tests)\b"
    r")",
    re.IGNORECASE,
)

# Phrases in a `plan_task` assistant reply explicitly declaring that no repository edits are needed.
_NO_CHANGE_REPLY_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:"
    r"no\s+(?:file\s+|code\s+|repository\s+)?changes?\s+(?:is|are)\s+(?:needed|required|necessary|requested)|"
    r"no\s+(?:file\s+|code\s+|repository\s+)?(?:modifications?|edits?)\s+(?:is|are)\s+(?:needed|required|necessary)|"
    r"no\s+change\s+needed|no\s+changes\s+needed|no\s+edits\s+needed|"
    r"nothing\s+(?:in\s+the\s+repository\s+)?(?:needs?|needed)\s+to\s+(?:change|be\s+changed|be\s+modified)|"
    r"asks?\s+for\s+no\s+change|not\s+a\s+change\s+request"
    r")\b",
    re.IGNORECASE,
)

# Ordered file-modification plan pattern ("1. Update `foo.ts`...", "1. **Edit `bar.py`**...").
_ORDERED_EDIT_PLAN_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:^|\n)\s*1[.)]\s+[^\n]{0,120}\b(?:"
    r"create|edit|modify|update|add|remove|delete|write|refactor|patch|replace|wire"
    r")\b[^\n]*`[^`\n]+\.[A-Za-z0-9]{1,8}`",
    re.IGNORECASE,
)


def is_trivial_greeting(brief: str, steer: Sequence[str] = ()) -> bool:
    """True when the task brief is a short standalone greeting/pleasantry with no steering notes."""
    if steer:
        return False
    text = (brief or "").strip()
    if not text or len(text) > 80 or "\n" in text:
        return False
    return bool(_TRIVIAL_GREETING_RE.match(text))


def _has_mutation_intent(text: str) -> bool:
    scrubbed = _NEGATED_MUTATION_RE.sub(" ", text)
    return bool(_MUTATION_INTENT_RE.search(scrubbed))


def is_conversational_query(brief: str, steer: Sequence[str] = ()) -> bool:
    """True when the brief (plus any steering) is unambiguously a greeting or read-only question."""
    if is_trivial_greeting(brief, steer):
        return True
    combined = "\n".join([brief or "", *(steer or ())]).strip()
    if not combined or len(combined) > 1_000:
        return False
    if _has_mutation_intent(combined):
        return False
    if _READONLY_QUERY_LEAD_RE.match(brief or ""):
        return True
    # Single-line pure question with no mutation verbs (e.g. "Is Temporal enabled by default?").
    lines = [line.strip() for line in combined.splitlines() if line.strip()]
    if len(lines) == 1 and lines[0].endswith("?") and len(lines[0]) <= 240:
        return True
    return False


def reply_declares_no_change(reply_text: str) -> bool:
    """True when the plan turn's reply explicitly states that no file/code change is needed."""
    text = (reply_text or "").strip()
    if not text:
        return False
    if _ORDERED_EDIT_PLAN_RE.search(text):
        return False
    return bool(_NO_CHANGE_REPLY_RE.search(text))


def is_no_change_plan(brief: str, steer: Sequence[str], reply_text: str) -> bool:
    """Decide deterministically whether ``plan_task`` answered a non-mutating request in full."""
    if _ORDERED_EDIT_PLAN_RE.search(reply_text or ""):
        return False
    if is_trivial_greeting(brief, steer):
        return True
    if reply_declares_no_change(reply_text):
        return True
    if is_conversational_query(brief, steer):
        return True
    return False


def extract_turn_assistant_text(
    records: Iterable[Any],
    *,
    session_id: str,
    turn_id: str,
) -> str:
    """Reconstruct the assistant's text blocks emitted during ``(session_id, turn_id)`` from the ledger."""
    in_turn = False
    blocks: list[str] = []
    latest_delta = ""
    for record in records:
        kind = getattr(record, "kind", None)
        payload = getattr(record, "payload", None)
        if not isinstance(payload, Mapping):
            continue
        if kind == "turn.started":
            in_turn = payload.get("turn_id") == turn_id and payload.get("session_id") == session_id
            continue
        if kind == "turn.finished" and payload.get("turn_id") == turn_id:
            if in_turn:
                break
            continue
        if not in_turn or kind != "turn.event":
            continue
        if getattr(record, "session_id", None) != session_id:
            continue
        event_type = payload.get("event_type")
        inner = payload.get("payload")
        if not isinstance(inner, Mapping):
            continue
        if event_type == "agent.content_start" and inner.get("contentType") == "text":
            acc = inner.get("accumulated")
            if isinstance(acc, str):
                latest_delta = acc
        elif event_type == "agent.content_end" and inner.get("contentType") == "text":
            text = inner.get("text")
            final_block = text if isinstance(text, str) and text else latest_delta
            if final_block:
                blocks.append(final_block)
            latest_delta = ""
    if latest_delta and not blocks:
        blocks.append(latest_delta)
    return "\n\n".join(blocks).strip()
