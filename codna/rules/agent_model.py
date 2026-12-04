"""Model parameter syntax parser and types for subagent definitions.

Supports deterministic parsing of ``model[effort=high,fast=true,context=200k]`` in
``.codna/agents/*.md`` and ``.cursor/agents/*.md``.
"""
from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass, field
from enum import Enum

__all__ = [
    "AGENT_NAME_PATTERN",
    "Agent",
    "AgentModelParameters",
    "AgentRefusal",
    "AgentScope",
    "AgentWarning",
    "BUILTIN_AGENT_IDS",
    "MAX_NAME_LENGTH",
    "SCOPE_RANK",
    "parse_model_spec",
    "validate_name",
]

AGENT_NAME_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
MAX_NAME_LENGTH = 64

_MODEL_SPEC_RE = re.compile(r"^([^\[\]\s]+)(?:\[(.*)\])?$")
_EFFORT_VALUES = frozenset({"off", "minimal", "low", "medium", "high"})
_CONTEXT_RE = re.compile(r"^([1-9][0-9]*)(k|m)?$", re.IGNORECASE)


class AgentScope(str, Enum):
    """Where a subagent came from. Lower rank in ``SCOPE_RANK`` wins a name conflict."""

    CODNA = "codna"                    # .codna/agents
    CURSOR = "cursor"                  # .cursor/agents
    CLAUDE = "claude"                  # .claude/agents
    CODEX = "codex"                    # .codex/agents
    PLUGIN = "plugin"                  # plugin agents
    USER_CODNA = "user-codna"          # ~/.codna/agents
    USER_CURSOR = "user-cursor"        # ~/.cursor/agents
    USER_CLAUDE = "user-claude"        # ~/.claude/agents
    USER_CODEX = "user-codex"          # ~/.codex/agents

    @property
    def is_user(self) -> bool:
        return self in (
            AgentScope.USER_CODNA,
            AgentScope.USER_CURSOR,
            AgentScope.USER_CLAUDE,
            AgentScope.USER_CODEX,
        )


SCOPE_RANK: dict[AgentScope, int] = {
    AgentScope.CODNA: 0,
    AgentScope.CURSOR: 1,
    AgentScope.CLAUDE: 2,
    AgentScope.CODEX: 3,
    AgentScope.PLUGIN: 4,
    AgentScope.USER_CODNA: 5,
    AgentScope.USER_CURSOR: 6,
    AgentScope.USER_CLAUDE: 7,
    AgentScope.USER_CODEX: 8,
}

BUILTIN_AGENT_IDS: frozenset[str] = frozenset({
    "architect",
    "projectinfo",
    "explore",
    "code-reviewer",
    "pr-reviewer",
    "universal",
    "orchestrator",
    "chat session naming",
    "chat-session-summary-agent",
    "coder",
    "apptester",
    "command",
    "github",
    "createskill",
})


@dataclass(frozen=True)
class AgentModelParameters:
    """Parsed bracket parameters from ``model[effort=high,fast=true,context=200k]``."""

    effort: str | None = None
    fast: bool | None = None
    context_tokens: int | None = None

    def is_empty(self) -> bool:
        return self.effort is None and self.fast is None and self.context_tokens is None

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {}
        if self.effort is not None:
            out["effort"] = self.effort
        if self.fast is not None:
            out["fast"] = self.fast
        if self.context_tokens is not None:
            out["context"] = self.context_tokens
        return out


def parse_model_spec(raw: str) -> tuple[str, AgentModelParameters]:
    """Deterministically parse ``model_id`` or ``model_id[effort=high,fast=true,context=200k]``.

    Raises :class:`ValueError` on malformed syntax, unknown parameter keys, duplicate keys,
    or invalid parameter values.
    """
    text = raw.strip()
    if not text:
        return "inherit", AgentModelParameters()
    if "[" in text or "]" in text:
        match = _MODEL_SPEC_RE.fullmatch(text)
        if not match or match.group(2) is None:
            raise ValueError(f"invalid model specification {raw!r}: expected 'model[key=value,...]'")
        base_model = match.group(1).strip()
        params_body = match.group(2).strip()
        if not params_body:
            raise ValueError(f"invalid model specification {raw!r}: empty parameter bracket '[]'")
    else:
        return text, AgentModelParameters()

    seen: set[str] = set()
    effort: str | None = None
    fast: bool | None = None
    context_tokens: int | None = None

    for item in params_body.split(","):
        part = item.strip()
        if not part or "=" not in part:
            raise ValueError(
                f"invalid model parameter {item!r} in {raw!r}: expected 'key=value'"
            )
        key_raw, val_raw = part.split("=", 1)
        key = key_raw.strip().casefold()
        val = val_raw.strip()
        if not key or not val:
            raise ValueError(
                f"invalid model parameter {item!r} in {raw!r}: empty key or value"
            )
        if key in seen:
            raise ValueError(f"duplicate model parameter {key!r} in {raw!r}")
        seen.add(key)

        if key == "effort":
            lowered = val.casefold()
            if lowered not in _EFFORT_VALUES:
                allowed = ", ".join(sorted(_EFFORT_VALUES))
                raise ValueError(
                    f"invalid effort={val!r} in {raw!r}: must be one of {allowed}"
                )
            effort = lowered
        elif key == "fast":
            lowered = val.casefold()
            if lowered == "true":
                fast = True
            elif lowered == "false":
                fast = False
            else:
                raise ValueError(
                    f"invalid fast={val!r} in {raw!r}: must be 'true' or 'false'"
                )
        elif key == "context":
            ctx_match = _CONTEXT_RE.fullmatch(val)
            if not ctx_match:
                raise ValueError(
                    f"invalid context={val!r} in {raw!r}: expected positive integer with optional 'k' or 'm' suffix (e.g. '200k')"
                )
            amount = int(ctx_match.group(1))
            unit = (ctx_match.group(2) or "").casefold()
            multiplier = 1_000 if unit == "k" else (1_000_000 if unit == "m" else 1)
            context_tokens = amount * multiplier
        else:
            raise ValueError(
                f"unknown model parameter {key_raw.strip()!r} in {raw!r}: supported keys are effort, fast, context"
            )

    return base_model, AgentModelParameters(
        effort=effort,
        fast=fast,
        context_tokens=context_tokens,
    )


@dataclass(frozen=True)
class AgentWarning:
    """A structured, non-fatal problem found while reading agents."""

    code: str
    message: str
    source_path: str = ""


@dataclass(frozen=True)
class AgentRefusal:
    """A file that did NOT become an agent, and exactly why."""

    code: str
    message: str
    source_path: str = ""


@dataclass(frozen=True)
class Agent:
    """One subagent, normalised."""

    name: str
    description: str
    body: str
    source_path: str
    scope: AgentScope
    #: ``inherit`` (run on the parent's model) or an explicit model id (without bracket params).
    model: str = "inherit"
    #: Raw model string as written in frontmatter (preserves ``model[...]`` when supplied).
    raw_model: str = "inherit"
    #: Parsed model bracket parameters (``effort``, ``fast``, ``context``).
    model_params: AgentModelParameters = field(default_factory=AgentModelParameters)
    #: No file edits and no state-changing shell commands — mapped to ``repository_review``.
    readonly: bool = False
    #: Run asynchronously in an isolated child session when invoked by default.
    is_background: bool = False
    #: Frontmatter keys Codna does not act on.
    extra: dict[str, object] = field(default_factory=dict)

    def name_key(self) -> str:
        return self.name.casefold()

    def sort_key(self) -> tuple[int, str, str]:
        return (SCOPE_RANK[self.scope], self.source_path, self.name)

    @property
    def inherits_model(self) -> bool:
        return self.model.strip().casefold() == "inherit"

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "name": self.name,
            "description": self.description,
            "body": self.body,
            "source_path": self.source_path,
            "scope": self.scope.value,
            "model": self.raw_model if not self.model_params.is_empty() else self.model,
            "readonly": self.readonly,
        }
        if self.is_background:
            payload["is_background"] = True
        if not self.model_params.is_empty():
            payload["model_id"] = self.model
            payload["model_params"] = self.model_params.to_dict()
        return payload

    @staticmethod
    def normalise_rel(path: str) -> str:
        text = str(path or "").replace("\\", "/").strip()
        if not text:
            return ""
        text = posixpath.normpath(text)
        while text.startswith("./"):
            text = text[2:]
        if text.startswith("/"):
            text = text.lstrip("/")
        if text == "." or text.startswith("../"):
            return ""
        return text


def validate_name(name: str) -> str | None:
    if not name:
        return "a subagent name must not be empty"
    if len(name) > MAX_NAME_LENGTH:
        return f"a subagent name must be at most {MAX_NAME_LENGTH} characters (got {len(name)})"
    if not AGENT_NAME_PATTERN.fullmatch(name):
        return (
            f"{name!r} is not a valid subagent name: use lowercase letters, digits and single "
            "hyphens (e.g. 'security-auditor')"
        )
    return None
