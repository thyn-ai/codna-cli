"""Structured, secret-redacted, host-path-free failure summaries for durable runs.

When a child task or activity fails inside ``RunWorkflow``, the terminal ``run.finished`` ledger
record must carry a machine-readable ``error_code`` and a concise, human-actionable
``error_message`` so the IDE can explain what happened (and offer ``Open Model Settings`` when a
credential or model is misconfigured) instead of masking every failure behind
``Something went wrong.``.

Pure stdlib leaf module: no clock, no randomness, no I/O, safe inside the Temporal workflow sandbox.
"""
from __future__ import annotations

import re
from typing import Any, Final

__all__ = [
    "NON_RETRYABLE_ERROR_CODES",
    "classify_non_retryable_code",
    "sanitize_failure_message",
    "summarize_workflow_failure",
]

MAX_ERROR_MESSAGE_CHARS: Final = 220

# Deterministic configuration/policy/toolchain failures that will NEVER succeed on an automatic
# Temporal activity retry — failing immediately saves 2-3 wasted attempts and surfaces the cause
# in milliseconds.
NON_RETRYABLE_ERROR_CODES: Final[frozenset[str]] = frozenset(
    {
        "provider_api_key_missing",
        "policy_missing",
        "policy_denied",
        "policy_denies_all",
        "policy_denies_all_tools",
        "policy_unparseable",
        "policy_unknown_key",
        "policy_missing_field",
        "policy_request_invalid",
        "model_not_found",
        "contract_invalid",
        "contract_contains_secret",
        "activity_verify_toolchain_missing",
        "activity_verify_undetectable",
        "activity_pr_token_missing",
        "activity_turn_tool_loop",
        "activity_branch_conflict",
    }
)

_KEY_VALUE_SECRET_RE: Final[re.Pattern[str]] = re.compile(
    r"""(["']?(?:api[_-]?key|token|secret|password|authorization|credential)["']?\s*[:=]\s*)(?!\[redacted\])["']?[^"',\s\}]{4,}["']?""",
    re.IGNORECASE,
)

_TOKEN_SECRET_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}\b"),
    re.compile(r"\bAIza[A-Za-z0-9_\-]{8,}\b"),
    re.compile(r"\bxai-[A-Za-z0-9_\-]{8,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{12,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{12,}\b"),
    re.compile(r"\bglpat-[A-Za-z0-9_\-]{8,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9_\-]{8,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{12,}\b"),
    re.compile(r"\bBearer\s+(?!\[redacted\])[A-Za-z0-9._\-]{8,}", re.IGNORECASE),
)

_BRAND_RE: Final[re.Pattern[str]] = re.compile(r"\b(?:cline|algenta)\b", re.IGNORECASE)

_UNIX_HOST_ROOTS: Final[frozenset[str]] = frozenset(
    {"Users", "home", "var", "tmp", "private", "opt", "usr", "etc", "root", "Volumes"}
)

_CODE_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_.-]{1,63}$")
_INLINE_SIDECAR_CODE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:create_session|start_turn|capabilities)\s+failed:\s+\d{3}\s+([a-z][a-z0-9_.-]{1,63}):\s*(.+)$",
    re.IGNORECASE,
)
_APPLICATION_PREFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:ApplicationError|ActivityError|SidecarClientError|ChildWorkflowError):\s*",
    re.IGNORECASE,
)
_MODEL_NOT_FOUND_RE: Final[re.Pattern[str]] = re.compile(
    r"\bmodel\b.{0,40}\b(?:not\s+found|not\s+available|does\s+not\s+exist|unknown|unsupported)\b",
    re.IGNORECASE,
)


def classify_non_retryable_code(exc: BaseException) -> str | None:
    """Return a stable error code when ``exc`` is deterministic and must not be retried."""
    raw_code = str(getattr(exc, "code", "") or "").strip().lower()
    if raw_code in NON_RETRYABLE_ERROR_CODES or raw_code.startswith("policy_"):
        return raw_code
    status = getattr(exc, "status", None)
    text = str(exc)
    if _MODEL_NOT_FOUND_RE.search(text):
        return "model_not_found"
    if status in (401, 403):
        match = _INLINE_SIDECAR_CODE_RE.search(text)
        if match:
            return match.group(1).lower()
        return raw_code or "auth_failed"
    return None


def _strip_host_paths(text: str) -> str:
    """Linear O(n) host-path sanitizer without regex backtracking."""
    out: list[str] = []
    for token in text.split():
        policy_idx = token.find(".codna/policy.yaml")
        if policy_idx == -1:
            policy_idx = token.find(".codna\\policy.yaml")
        if policy_idx > 0 and ("/" in token or "\\" in token):
            lead = token[0] if token[0] in ("'", '"', "(") else ""
            out.append(f"{lead}.codna/policy.yaml")
            continue
        lead = token[0] if token and token[0] in ("'", '"', "(") else ""
        body = token[1:] if lead else token
        if body.startswith("/"):
            second_slash = body.find("/", 1)
            root = body[1:second_slash] if second_slash > 1 else ""
            if root in _UNIX_HOST_ROOTS:
                stripped = body.rstrip("'\".,;:)")
                trail = body[len(stripped) :]
                out.append(f"{lead}this workspace{trail}")
                continue
        if len(body) >= 3 and body[0].isalpha() and body[1:3] == ":\\":
            stripped = body.rstrip("'\".,;:)")
            trail = body[len(stripped) :]
            out.append(f"{lead}this workspace{trail}")
            continue
        out.append(token)
    return " ".join(out)


def sanitize_failure_message(raw: str) -> str:
    """Redact secrets, strip absolute host paths & internal brand names, and bound to one line."""
    text = (raw or "").strip()
    if not text:
        return ""
    while True:
        stripped = _APPLICATION_PREFIX_RE.sub("", text).strip()
        if stripped == text:
            break
        text = stripped
    text = _KEY_VALUE_SECRET_RE.sub(r"\1[redacted]", text)
    for pattern in _TOKEN_SECRET_PATTERNS:
        text = pattern.sub("[redacted]", text)
    text = _strip_host_paths(text)
    text = _BRAND_RE.sub("Codna", text)
    text = " ".join(text.split())
    if len(text) > MAX_ERROR_MESSAGE_CHARS:
        text = text[: MAX_ERROR_MESSAGE_CHARS - 1].rstrip(" ,;:-") + "…"
    return text


def _friendly_message_for(code: str, raw_message: str) -> str:
    """Map low-level error codes onto clear, actionable user-facing explanations."""
    clean = sanitize_failure_message(raw_message)
    if code == "provider_api_key_missing" and clean:
        return clean
    if code == "policy_missing":
        return (
            "Repository policy .codna/policy.yaml is missing for this governed run. "
            "Add .codna/policy.yaml or start the task from the IDE workspace."
        )
    if code.startswith("policy_"):
        detail = clean.split(":", 2)[-1].strip() if ":" in clean else clean
        return sanitize_failure_message(
            f"Repository policy (.codna/policy.yaml) refused this run ({code}): {detail}"
        )
    if code == "activity_pr_token_missing":
        return (
            "Opening a pull request requires GITHUB_TOKEN (or GH_TOKEN). "
            "Configure a GitHub token or use local review to commit changes."
        )
    if code == "activity_verify_undetectable":
        return (
            "No test command could be detected automatically for this repository. "
            "Specify a verify command in New Task or codna.yaml."
        )
    match = _INLINE_SIDECAR_CODE_RE.search(clean)
    if match:
        inner_msg = match.group(2).strip()
        if inner_msg:
            return sanitize_failure_message(inner_msg)
    return clean


def _unwrap_leaf(exc: BaseException) -> tuple[str, str]:
    """Walk Temporal's ``cause`` / ``__cause__`` chain to the innermost root cause."""
    seen: set[int] = set()
    current: Any = exc
    best_code = ""
    best_msg = ""
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        for attr in ("code", "type"):
            candidate = getattr(current, attr, None)
            if isinstance(candidate, str):
                norm = candidate.strip().lower()
                if (
                    norm
                    and _CODE_TOKEN_RE.match(norm)
                    and norm not in ("applicationerror", "activityerror", "childworkflowerror", "sidecarclienterror")
                ):
                    best_code = norm
        msg = str(getattr(current, "message", None) or current or "").strip()
        if msg and msg.lower() not in ("activity task failed", "child workflow execution failed"):
            best_msg = msg
        nxt = getattr(current, "cause", None) or getattr(current, "__cause__", None)
        if nxt is None:
            break
        current = nxt

    if not best_code and best_msg:
        match = _INLINE_SIDECAR_CODE_RE.search(best_msg)
        if match:
            best_code = match.group(1).lower()
        elif _MODEL_NOT_FOUND_RE.search(best_msg):
            best_code = "model_not_found"
        elif any(tok in best_msg.lower() for tok in ("401", "unauthorized", "invalid api key", "invalid_api_key", "api key")):
            best_code = "auth_failed"
    return best_code or "task_failed", best_msg


def summarize_workflow_failure(exc: BaseException) -> tuple[str, str]:
    """Return ``(error_code, sanitized_human_message)`` for a failed ``RunWorkflow`` execution."""
    code, raw_message = _unwrap_leaf(exc)
    friendly = _friendly_message_for(code, raw_message)
    if not friendly:
        friendly = "The task failed before completing; check the Codna logs for details."
    return code, friendly
