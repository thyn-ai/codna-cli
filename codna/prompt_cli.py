"""Direct headless conversational CLI (`codna -p` / `codna prompt`) over `codna-sidecar`.

Executes multi-turn interactive prompts directly against `/v1/sessions` and `/v1/sessions/:id/turns`
without requiring Temporal. Auto-spawns an ephemeral loopback `codna-sidecar` if none is running
and cleanly reaps it on exit when spawned by this invocation.
"""
from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import secrets
import sys
from typing import Any, Callable, Iterator, Mapping, Sequence

import httpx

from . import keystore
from .agent_core_runtime import (
    ensure_agent_core_running,
    inspect_agent_core_runtime,
    stop_agent_core_runtime,
)
from .durable.sidecar_client import (
    SESSIONS_PATH,
    SidecarClient,
    SidecarClientError,
)
from .prompt_events import TurnNormalizer as _TurnNormalizer, normalize_sse_event
from .runtime.config import ConfigValue, parse_keys_file_values
from .runtime.local_stack import LocalRuntimeError
from .sessions_cli import (
    InteractiveSessionRecord,
    SessionsCliError,
    append_thread_record,
    create_thread_file,
    find_latest_session,
    fork_thread_file,
    load_session_by_id,
)

__all__ = [
    "APPROVAL_PROFILE_BY_MODE",
    "MODES",
    "OUTPUT_FORMATS",
    "PromptCliError",
    "PromptTurnOutcome",
    "SidecarSessionHandle",
    "add_prompt_arguments",
    "approval_spec_for_mode",
    "cmd_prompt",
    "managed_sidecar_url",
    "normalize_sse_event",
    "register",
    "resolve_provider_and_model",
    "run_prompt_turn",
]

MODES: tuple[str, ...] = ("ask", "plan", "agent")
OUTPUT_FORMATS: tuple[str, ...] = ("plain", "json", "streaming-json")

APPROVAL_PROFILE_BY_MODE: dict[str, str] = {
    "ask": "repository_review",
    "plan": "local_validation",
    "agent": "repository_fix_gated",
}

_PROVIDER_KEY_PRECEDENCE: tuple[tuple[str, str], ...] = (
    ("anthropic", "ANTHROPIC_API_KEY"),
    ("openai", "OPENAI_API_KEY"),
    ("xai", "XAI_API_KEY"),
    ("gemini", "GEMINI_API_KEY"),
    ("google", "GOOGLE_API_KEY"),
    ("openrouter", "OPENROUTER_API_KEY"),
    ("deepseek", "DEEPSEEK_API_KEY"),
    ("groq", "GROQ_API_KEY"),
    ("mistral", "MISTRAL_API_KEY"),
    ("together", "TOGETHER_API_KEY"),
    ("qwen", "QWEN_API_KEY"),
    ("moonshot", "MOONSHOT_API_KEY"),
    ("minimax", "MINIMAX_API_KEY"),
    ("zai", "ZHIPU_API_KEY"),
)

_PROVIDER_PREFIX_BY_MODEL: tuple[tuple[str, str], ...] = (
    ("claude-", "anthropic"),
    ("gpt-", "openai"),
    ("o1-", "openai"),
    ("o3-", "openai"),
    ("o4-", "openai"),
    ("grok-", "xai"),
    ("gemini-", "gemini"),
    ("deepseek-", "deepseek"),
    ("mistral-", "mistral"),
    ("codestral-", "mistral"),
    ("qwen", "qwen"),
)


class PromptCliError(RuntimeError):
    """Structured error surfaced by `codna -p` / `codna prompt`."""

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
class PromptTurnOutcome:
    """Deterministic result of one headless or interactive turn."""

    session_id: str
    engine_session_id: str
    turn_id: str
    mode: str
    approval_profile: str
    provider: str | None
    model: str | None
    text: str
    finish_reason: str
    status: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    cost_usd: float | None = None
    context_tokens: int | None = None
    resumed: bool = False
    forked_from: str | None = None
    error: dict[str, Any] | None = None

    def to_json_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": self.error is None and self.status == "completed",
            "session_id": self.session_id,
            "engine_session_id": self.engine_session_id,
            "turn_id": self.turn_id,
            "mode": self.mode,
            "approval_profile": self.approval_profile,
            "provider": self.provider,
            "model": self.model,
            "status": self.status,
            "finish_reason": self.finish_reason,
            "text": self.text,
            "tool_calls": self.tool_calls,
            "usage": self.usage,
            "cost_usd": self.cost_usd,
            "context_tokens": self.context_tokens,
            "resumed": self.resumed,
        }
        if self.forked_from:
            payload["forked_from"] = self.forked_from
        if self.error is not None:
            payload["error"] = self.error
        return payload


@dataclass(frozen=True)
class SidecarSessionHandle:
    url: str
    spawned_ephemeral: bool
    auth_token: str | None = None


def _collect_runtime_keys() -> dict[str, ConfigValue]:
    merged: dict[str, ConfigValue] = {}
    keys_override = (os.environ.get("CODNA_KEYS_FILE") or "").strip()
    if keys_override:
        kp = Path(keys_override).expanduser()
        if kp.is_file():
            merged.update(parse_keys_file_values(kp))
    merged.update(keystore.config_values())
    for env_key in keystore.MANAGED_KEYS:
        val = (os.environ.get(env_key) or "").strip()
        if val:
            merged[env_key] = ConfigValue(key=env_key, value=val, source="env")
    return merged


def resolve_provider_and_model(
    model_arg: str | None = None,
    provider_arg: str | None = None,
    *,
    keys: Mapping[str, ConfigValue] | None = None,
) -> tuple[str | None, str | None, str | None]:
    """Resolve `(provider, model, api_key)` deterministically from args, env, and 0600 keystore."""
    effective_keys = keys if keys is not None else _collect_runtime_keys()
    raw_model = (model_arg or os.environ.get("CODNA_MODEL") or "").strip() or None
    raw_provider = (provider_arg or os.environ.get("CODNA_PROVIDER") or "").strip().lower() or None

    if raw_model and "/" in raw_model and not raw_provider:
        prefix, rest = raw_model.split("/", 1)
        if prefix.lower() in keystore.PROVIDER_ALIASES or prefix.lower() in ("ollama", "lmstudio", "openai-compatible"):
            raw_provider = prefix.lower()
            raw_model = rest

    if raw_model and not raw_provider:
        lower_m = raw_model.lower()
        for prefix, inferred in _PROVIDER_PREFIX_BY_MODEL:
            if lower_m.startswith(prefix):
                raw_provider = inferred
                break

    if not raw_provider:
        for prov_name, env_key in _PROVIDER_KEY_PRECEDENCE:
            cv = effective_keys.get(env_key)
            if cv and cv.value:
                raw_provider = prov_name
                break

    api_key: str | None = None
    if raw_provider:
        env_key_name = keystore.PROVIDER_ALIASES.get(raw_provider)
        if env_key_name:
            cv = effective_keys.get(env_key_name)
            if cv and cv.value:
                api_key = cv.value

    return raw_provider, raw_model, api_key


def approval_spec_for_mode(
    mode: str,
    *,
    headless: bool,
) -> tuple[str, dict[str, Any]]:
    """Return `(approval_profile, extra_session_fields)` for `ask`, `plan`, or `agent`."""
    normalized = (mode or "agent").strip().lower()
    if normalized not in APPROVAL_PROFILE_BY_MODE:
        raise PromptCliError(
            "mode_invalid",
            f"Unsupported mode {mode!r}; expected one of {', '.join(MODES)}.",
            {"mode": mode, "allowed": list(MODES)},
        )
    profile = APPROVAL_PROFILE_BY_MODE[normalized]
    extra: dict[str, Any] = {
        "task_kind": "review" if normalized == "ask" else "chat",
        "suppress_exploration": False,
    }
    if normalized == "ask":
        extra["allowed_write_paths"] = []
    elif normalized == "plan":
        extra["allowed_write_paths"] = []
    elif normalized == "agent" and headless:
        # Headless autonomous agent uses OS sandbox unattended execution so shell doesn't stall waiting on TTY
        extra["unattended"] = {"enabled": True}
    return profile, extra


def answer_sidecar_ask(
    base_url: str,
    session_id: str,
    ask_id: str,
    *,
    approved: bool,
    answer: str | None = None,
    auth_token: str | None = None,
    owner: str = "codna-cli",
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    headers: dict[str, str] = {
        "content-type": "application/json",
        "x-session-owner": owner,
    }
    if auth_token:
        headers["authorization"] = f"Bearer {auth_token}"
    body: dict[str, Any] = {"approved": bool(approved), "identity": owner}
    if answer is not None and answer.strip():
        body["answer"] = answer.strip()
    url = f"{base_url.rstrip('/')}{SESSIONS_PATH}/{session_id}/asks/{ask_id}"
    own_client = http_client is None
    client = http_client or httpx.Client(timeout=15.0)
    try:
        resp = client.post(url, headers=headers, content=json.dumps(body))
        if not (200 <= resp.status_code < 300):
            raise PromptCliError(
                "ask_resolution_failed",
                f"Failed to resolve ask {ask_id}: HTTP {resp.status_code}",
                {"status": resp.status_code, "session_id": session_id, "ask_id": ask_id},
            )
        return resp.json()
    finally:
        if own_client:
            client.close()


@contextlib.contextmanager
def managed_sidecar_url(
    *,
    explicit_url: str | None = None,
    keys: Mapping[str, ConfigValue] | None = None,
) -> Iterator[SidecarSessionHandle]:
    """Connect to an explicit sidecar URL or auto-spawn an ephemeral local sidecar and reap on exit."""
    url_override = (explicit_url or os.environ.get("CODNA_SIDECAR_URL") or "").strip()
    auth_token = (os.environ.get("AGENT_CORE_AUTH_TOKEN") or "").strip() or None
    if url_override:
        yield SidecarSessionHandle(url=url_override.rstrip("/"), spawned_ephemeral=False, auth_token=auth_token)
        return

    effective_keys = keys if keys is not None else _collect_runtime_keys()
    try:
        before = inspect_agent_core_runtime(keys=effective_keys)
    except LocalRuntimeError as exc:
        raise PromptCliError(exc.code, str(exc), exc.details) from exc

    already_healthy = before.get("status") in ("healthy_owned", "remote_override")
    try:
        endpoint = ensure_agent_core_running(keys=effective_keys, guard_parent=False)
    except LocalRuntimeError as exc:
        raise PromptCliError(exc.code, str(exc), exc.details) from exc

    spawned_by_us = not already_healthy and endpoint.pid is not None
    try:
        yield SidecarSessionHandle(
            url=endpoint.url.rstrip("/"),
            spawned_ephemeral=spawned_by_us,
            auth_token=auth_token,
        )
    finally:
        if spawned_by_us:
            with contextlib.suppress(Exception):
                stop_agent_core_runtime(keys=effective_keys)


def _load_project_rules_text(working_dir: str) -> str:
    with contextlib.suppress(Exception):
        from .project_rules import load_project_rules

        res = load_project_rules(working_dir)
        if res and getattr(res, "text", ""):
            return str(res.text).strip()
    return ""


def run_prompt_turn(
    *,
    prompt: str,
    working_dir: str | Path,
    sidecar_url: str,
    auth_token: str | None = None,
    mode: str = "agent",
    model: str | None = None,
    provider: str | None = None,
    max_cost_usd: float | None = None,
    continue_latest: bool = False,
    resume_session_id: str | None = None,
    fork_session: bool = False,
    headless: bool = True,
    owner: str = "codna-cli",
    state_root_dir: Path | None = None,
    on_envelope: Callable[[dict[str, Any]], None] | None = None,
    on_ask: Callable[[dict[str, Any]], tuple[bool, str | None]] | None = None,
    http_client: httpx.Client | None = None,
    existing_engine_session_id: str | None = None,
    existing_thread_doc: dict[str, Any] | None = None,
) -> tuple[PromptTurnOutcome, dict[str, Any]]:
    """Execute one conversational turn against `codna-sidecar` and persist thread state."""
    cleaned_prompt = (prompt or "").strip()
    if not cleaned_prompt:
        raise PromptCliError("prompt_empty", "Prompt must be a non-empty string.")
    if max_cost_usd is not None and (max_cost_usd <= 0 or max_cost_usd != max_cost_usd):
        raise PromptCliError(
            "max_cost_invalid",
            "--max-cost must be a positive number in USD.",
            {"max_cost": max_cost_usd},
        )
    if continue_latest and resume_session_id:
        raise PromptCliError(
            "conflicting_session_flags",
            "Cannot combine --continue (-c) with --resume (-r).",
        )

    ws_dir = str(Path(working_dir).expanduser().resolve())
    if not Path(ws_dir).is_dir():
        raise PromptCliError(
            "working_dir_not_found",
            f"Workspace directory does not exist: {ws_dir}",
            {"working_dir": ws_dir},
        )

    approval_profile, extra_spec = approval_spec_for_mode(mode, headless=headless)
    resolved_provider, resolved_model, provider_api_key = resolve_provider_and_model(model, provider)

    source_record: InteractiveSessionRecord | None = None
    resumed_flag = False
    forked_from_id: str | None = None

    try:
        if resume_session_id:
            source_record = load_session_by_id(resume_session_id, root=state_root_dir)
        elif continue_latest:
            source_record = find_latest_session(ws_dir, root=state_root_dir)
    except SessionsCliError as exc:
        raise PromptCliError(exc.code, str(exc), exc.details) from exc

    thread_doc: dict[str, Any]
    prior_history: list[dict[str, str]] = []
    resume_engine_candidate: str | None = existing_engine_session_id

    if existing_thread_doc is not None:
        thread_doc = existing_thread_doc
        resumed_flag = True
    elif source_record is not None:
        if fork_session:
            forked_from_id = source_record.session_id
            thread_doc = fork_thread_file(
                source_record,
                repo_dir=ws_dir,
                mode=mode,
                model=resolved_model,
                root=state_root_dir,
            )
            prior_history = list(source_record.messages)
            resume_engine_candidate = None
        else:
            resumed_flag = True
            prior_history = list(source_record.messages)
            resume_engine_candidate = source_record.engine_session_id
            if source_record.source == "thread" and source_record.source_path:
                raw_loaded = json.loads(Path(source_record.source_path).read_text(encoding="utf-8"))
                thread_doc = raw_loaded
                thread_doc["mode"] = mode
            else:
                thread_doc = create_thread_file(
                    repo_dir=ws_dir,
                    prompt=cleaned_prompt,
                    mode=mode,
                    provider=resolved_provider or source_record.provider,
                    model=resolved_model or source_record.model,
                    prior_history=prior_history,
                    root=state_root_dir,
                    thread_id=source_record.session_id,
                )
    else:
        if fork_session:
            raise PromptCliError(
                "fork_requires_source_session",
                "--fork-session requires --continue (-c) or --resume (-r <session_id>).",
            )
        thread_doc = create_thread_file(
            repo_dir=ws_dir,
            prompt=cleaned_prompt,
            mode=mode,
            provider=resolved_provider,
            model=resolved_model,
            root=state_root_dir,
        )

    session_id = str(thread_doc["threadId"])
    rules_text = _load_project_rules_text(ws_dir)

    spec: dict[str, Any] = {
        "approval_profile": approval_profile,
        "multi_turn": True,
        "channel": "cli",
        **extra_spec,
    }
    if resolved_provider:
        spec["provider"] = resolved_provider
    if resolved_model:
        spec["model"] = resolved_model
    if provider_api_key:
        spec["provider_api_key"] = provider_api_key
    if max_cost_usd is not None:
        spec["limits"] = {"maxCostUsd": float(max_cost_usd)}
    if prior_history:
        spec["history"] = prior_history
    if rules_text:
        spec["injected_context"] = rules_text

    client = SidecarClient(
        sidecar_url,
        auth_token=auth_token,
        owner=owner,
        client=http_client,
        backoff_s=0.05,
    )
    try:
        if existing_engine_session_id:
            engine_session_id = existing_engine_session_id
        else:
            created = client.create_session(
                working_dir=ws_dir,
                resume_from=resume_engine_candidate,
                spec=spec,
            )
            engine_session_id = created.session_id
            if created.resumed:
                resumed_flag = True

        append_thread_record(
            thread_doc,
            {
                "type": "agent.message",
                "chunk": {
                    "message_id": f"msg_{secrets.token_hex(4)}",
                    "role": "user",
                    "text": cleaned_prompt,
                },
            },
            status="working",
            engine_session_id=engine_session_id,
            provider=resolved_provider,
            model=resolved_model,
            root=state_root_dir,
            flush=True,
        )

        turn_key = f"tk_{secrets.token_hex(8)}"
        write_scope: Sequence[str] | None = [] if mode in ("ask", "plan") else None
        try:
            turn_start = client.start_turn(
                engine_session_id,
                cleaned_prompt,
                turn_key=turn_key,
                allowed_write_paths=write_scope,
            )
        except SidecarClientError as exc:
            if exc.status == 404 and existing_engine_session_id:
                recreated = client.create_session(working_dir=ws_dir, spec=spec)
                engine_session_id = recreated.session_id
                turn_start = client.start_turn(
                    engine_session_id,
                    cleaned_prompt,
                    turn_key=turn_key,
                    allowed_write_paths=write_scope,
                )
            else:
                raise

        started_envelope: dict[str, Any] = {
            "type": "session.started",
            "session_id": session_id,
            "engine_session_id": engine_session_id,
            "turn_id": turn_start.turn_id,
            "mode": mode,
            "approval_profile": approval_profile,
            "provider": resolved_provider,
            "model": resolved_model,
            "resumed": resumed_flag,
        }
        if forked_from_id:
            started_envelope["forked_from"] = forked_from_id
        if on_envelope is not None:
            on_envelope(started_envelope)

        normalizer = _TurnNormalizer()
        final_status = "completed"
        final_finish_reason = "stop"
        final_error: dict[str, Any] | None = None
        msg_id = f"asst_{secrets.token_hex(4)}"

        for sse_ev in client.stream_turn(engine_session_id, turn_start.turn_id, after=0):
            envelopes = normalizer.feed(sse_ev)
            for env_item in envelopes:
                if on_envelope is not None:
                    on_envelope(env_item)
                etype = env_item["type"]
                if etype == "tool.started":
                    append_thread_record(
                        thread_doc,
                        {
                            "type": "agent.tool",
                            "activity": {
                                "id": env_item["tool_call_id"],
                                "kind": env_item["tool"],
                                "state": "running",
                                "title": f"{env_item['tool']}",
                            },
                        },
                        root=state_root_dir,
                        flush=False,
                    )
                elif etype == "tool.completed":
                    append_thread_record(
                        thread_doc,
                        {
                            "type": "agent.tool",
                            "activity": {
                                "id": env_item["tool_call_id"],
                                "kind": env_item["tool"],
                                "state": "failed" if env_item["status"] == "failed" else "done",
                                "title": f"{env_item['tool']}",
                            },
                        },
                        root=state_root_dir,
                        flush=False,
                    )
                elif etype == "session.ask":
                    ask_id = str(env_item.get("ask_id") or "")
                    append_thread_record(
                        thread_doc,
                        {
                            "type": "agent.ask",
                            "ask": {
                                "ask_id": ask_id,
                                "kind": env_item.get("kind") or "tool",
                                "tool": env_item.get("tool") or "",
                                "prompt": env_item.get("prompt") or "",
                            },
                        },
                        status="needs-input",
                        root=state_root_dir,
                        flush=True,
                    )
                    if on_ask is not None and ask_id:
                        approved, ans = on_ask(env_item)
                        answer_sidecar_ask(
                            sidecar_url,
                            engine_session_id,
                            ask_id,
                            approved=approved,
                            answer=ans,
                            auth_token=auth_token,
                            owner=owner,
                            http_client=http_client,
                        )
                        append_thread_record(
                            thread_doc,
                            {
                                "type": "turn.ask_resolved",
                                "ask_id": ask_id,
                                "approved": approved,
                                **({"answer": ans} if ans else {}),
                            },
                            status="working",
                            root=state_root_dir,
                            flush=True,
                        )
                elif etype == "error":
                    final_error = env_item["error"]
                elif etype == "turn.completed":
                    final_status = str(env_item["status"])
                    final_finish_reason = str(env_item["finish_reason"])

        if normalizer.accumulated_text:
            append_thread_record(
                thread_doc,
                {
                    "type": "agent.message",
                    "chunk": {
                        "message_id": msg_id,
                        "role": "assistant",
                        "text": normalizer.accumulated_text,
                        "streaming": False,
                    },
                },
                root=state_root_dir,
                flush=False,
            )

        persisted_status = (
            "failed"
            if final_status == "failed"
            else "needs-input"
            if final_status == "needs_input"
            else "done"
        )
        terminal_record_type = (
            "agent.failed"
            if final_status == "failed"
            else "agent.aborted"
            if final_status == "aborted"
            else "agent.completed"
        )
        append_thread_record(
            thread_doc,
            {"type": terminal_record_type, "finish_reason": final_finish_reason},
            status=persisted_status,
            root=state_root_dir,
            flush=True,
        )

        ordered_tools = [normalizer.tool_calls[cid] for cid in normalizer.tool_order if cid in normalizer.tool_calls]
        outcome = PromptTurnOutcome(
            session_id=session_id,
            engine_session_id=engine_session_id,
            turn_id=turn_start.turn_id,
            mode=mode,
            approval_profile=approval_profile,
            provider=resolved_provider,
            model=resolved_model,
            text=normalizer.accumulated_text,
            finish_reason=final_finish_reason,
            status=final_status,
            tool_calls=ordered_tools,
            usage=normalizer.usage,
            cost_usd=normalizer.cost_usd,
            context_tokens=normalizer.context_tokens,
            resumed=resumed_flag,
            forked_from=forked_from_id,
            error=final_error,
        )
        return outcome, thread_doc
    except SidecarClientError as exc:
        raise PromptCliError(exc.code, str(exc), dict(exc.details)) from exc
    finally:
        if http_client is None:
            client.close()


def add_prompt_arguments(
    parser: argparse.ArgumentParser,
    *,
    positional_prompt: bool = False,
    include_short_prompt_flag: bool = False,
) -> None:
    if positional_prompt:
        parser.add_argument("prompt_text", nargs="?", help="Prompt text to send to the agent")
    if include_short_prompt_flag:
        parser.add_argument(
            "-p",
            "--prompt",
            dest="prompt",
            metavar="PROMPT",
            help="Run a headless conversational prompt directly against codna-sidecar",
        )
    parser.add_argument(
        "--output-format",
        dest="output_format",
        choices=list(OUTPUT_FORMATS),
        default="plain",
        help="Output format: plain (default), json, or streaming-json (NDJSON)",
    )
    parser.add_argument(
        "-c",
        "--continue",
        dest="continue_session",
        action="store_true",
        help="Resume the most recent interactive session in the current workspace",
    )
    parser.add_argument(
        "-r",
        "--resume",
        dest="resume_session",
        metavar="SESSION_ID",
        help="Resume a specific session by ID",
    )
    parser.add_argument(
        "--fork-session",
        dest="fork_session",
        action="store_true",
        help="Branch a new session from the resumed session's transcript",
    )
    parser.add_argument("--model", dest="prompt_model", help="Model identifier (e.g., grok-4, claude-sonnet-4-5)")
    parser.add_argument("--provider", dest="prompt_provider", help="Provider override (e.g., xai, anthropic, openai)")
    parser.add_argument(
        "--mode",
        dest="prompt_mode",
        choices=list(MODES),
        default="agent",
        help="Execution mode: ask (read-only), plan (local_validation), or agent (autonomous)",
    )
    parser.add_argument(
        "--max-cost",
        dest="max_cost",
        type=float,
        help="Maximum session spend in USD",
    )
    parser.add_argument(
        "-C",
        "--cwd",
        dest="working_dir",
        default=".",
        help="Working directory for the session (default: current directory)",
    )


def cmd_prompt(args: argparse.Namespace) -> int:
    raw_prompt = getattr(args, "prompt", None) or getattr(args, "prompt_text", None)
    if not raw_prompt and not sys.stdin.isatty():
        raw_prompt = sys.stdin.read()
    output_format = getattr(args, "output_format", "plain") or "plain"
    mode = getattr(args, "prompt_mode", "agent") or "agent"
    model = getattr(args, "prompt_model", None) or getattr(args, "model", None)
    provider = getattr(args, "prompt_provider", None)
    max_cost = getattr(args, "max_cost", None)
    continue_latest = bool(getattr(args, "continue_session", False))
    resume_id = getattr(args, "resume_session", None)
    fork_session = bool(getattr(args, "fork_session", False))
    working_dir = getattr(args, "working_dir", ".") or "."

    def _emit_ndjson(envelope: dict[str, Any]) -> None:
        sys.stdout.write(json.dumps(envelope, ensure_ascii=False) + "\n")
        sys.stdout.flush()

    def _emit_plain(envelope: dict[str, Any]) -> None:
        if envelope.get("type") == "assistant.delta":
            delta = envelope.get("delta")
            if isinstance(delta, str) and delta:
                sys.stdout.write(delta)
                sys.stdout.flush()

    envelope_cb: Callable[[dict[str, Any]], None] | None = None
    if output_format == "streaming-json":
        envelope_cb = _emit_ndjson
    elif output_format == "plain":
        envelope_cb = _emit_plain

    try:
        with managed_sidecar_url() as handle:
            outcome, _doc = run_prompt_turn(
                prompt=raw_prompt or "",
                working_dir=working_dir,
                sidecar_url=handle.url,
                auth_token=handle.auth_token,
                mode=mode,
                model=model,
                provider=provider,
                max_cost_usd=max_cost,
                continue_latest=continue_latest,
                resume_session_id=resume_id,
                fork_session=fork_session,
                headless=True,
                on_envelope=envelope_cb,
            )
    except PromptCliError as exc:
        err_dict = exc.to_dict()
        if output_format == "streaming-json":
            _emit_ndjson({"type": "error", **err_dict})
        elif output_format == "json":
            print(json.dumps({"ok": False, **err_dict}, indent=2))
        else:
            print(json.dumps(err_dict, indent=2), file=sys.stderr)
        return 1

    if output_format == "json":
        print(json.dumps(outcome.to_json_dict(), indent=2, ensure_ascii=False))
    elif output_format == "plain":
        if outcome.text and not outcome.text.endswith("\n"):
            sys.stdout.write("\n")
            sys.stdout.flush()
        if outcome.error is not None:
            print(json.dumps({"error": outcome.error}, indent=2), file=sys.stderr)

    return 0 if outcome.error is None and outcome.status in ("completed", "needs_input") else 1


def register(subparsers: Any) -> None:
    p = subparsers.add_parser(
        "prompt",
        help="Run a direct conversational prompt against codna-sidecar without Temporal.",
    )
    add_prompt_arguments(p, positional_prompt=True)
    p.set_defaults(func=cmd_prompt, uses_config=True)
