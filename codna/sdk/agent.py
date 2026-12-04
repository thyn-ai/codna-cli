"""Sync and Async `Agent` / `AgentRun` implementations for `codna.sdk`.

Supports two wire backends transparently:
1. `backend="sidecar"` (default, or auto-detected via `/v1/capabilities`):
   - `POST /v1/sessions`
   - `POST /v1/sessions/:id/turns`
   - `GET  /v1/sessions/:id/events?turn_id=...&after=0` (SSE stream)
   - `POST /v1/sessions/:id/steer`
   - `POST /sessions/:id/abort`
   - `POST /v1/sessions/:id/summarize`
   - Automatic in-process `CustomTool` dispatch via `LoopbackMcpToolServer` + inline `session.ask` tool callbacks!
2. `backend="serve"` (remote `codna serve` Run API):
   - `POST /runs`
   - `GET  /runs/:id/events?follow=true` (SSE stream)
   - `POST /runs/:id/steer`
   - `POST /runs/:id/cancel`
   - `GET  /runs/:id`
"""
from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Final, Iterator, Literal, Mapping, Sequence

import httpx

from codna.durable.sidecar_client import SSE_TERMINAL_TURN_EVENTS, parse_sse_frames
from codna.eval_cli import EvalCase, ToolCallTrace, TrajectoryRecord
from codna.sdk.tools import (
    CustomTool,
    FileSystem,
    LoopbackMcpToolServer,
    VirtualFileSystem,
    build_filesystem_tools,
)

__all__ = [
    "Agent",
    "AgentEvent",
    "AgentMode",
    "AgentResult",
    "AgentRun",
    "AgentSdkError",
    "AsyncAgent",
    "AsyncAgentRun",
]

AgentMode = Literal["agent", "plan", "ask"]
BackendKind = Literal["auto", "sidecar", "serve"]

_RUN_TERMINAL_EVENTS: Final[frozenset[str]] = frozenset(
    {
        "run.completed",
        "run.failed",
        "run.cancelled",
        "run.stopped",
        "run.stream_error",
    }
)


class AgentSdkError(RuntimeError):
    """Structured error raised on SDK configuration, transport, or turn execution failures."""

    def __init__(
        self,
        message: str,
        *,
        code: str,
        status: int | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status = status
        self.details: dict[str, Any] = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": {
                "code": self.code,
                "message": str(self),
                "status": self.status,
                "details": self.details,
            }
        }


@dataclass(frozen=True)
class AgentEvent:
    event_type: str
    payload: Mapping[str, Any] = field(default_factory=dict)
    event_index: int | None = None
    turn_id: str | None = None
    session_id: str | None = None

    @property
    def text_delta(self) -> str:
        val = self.payload.get("text") or self.payload.get("delta") or ""
        return str(val) if isinstance(val, str) else ""

    @property
    def is_terminal(self) -> bool:
        return self.event_type in SSE_TERMINAL_TURN_EVENTS or self.event_type in _RUN_TERMINAL_EVENTS


@dataclass(frozen=True)
class AgentResult:
    session_id: str
    turn_id: str
    status: Literal["completed", "failed", "aborted"]
    output_text: str
    tool_calls: tuple[ToolCallTrace, ...] = ()
    turns: int = 1
    cost_usd: float = 0.0
    events: tuple[AgentEvent, ...] = ()


def _trim_base_url(url: str) -> str:
    clean = url.strip()
    while clean.endswith("/"):
        clean = clean[:-1]
    if not clean.startswith(("http://", "https://")):
        raise AgentSdkError(
            f"base_url must start with http:// or https:// (got {url!r})",
            code="sdk_invalid_base_url",
        )
    return clean


def _build_headers(api_key: str | None, extra: Mapping[str, str] | None = None) -> dict[str, str]:
    headers: dict[str, str] = {"accept": "application/json"}
    if api_key:
        headers["authorization"] = f"Bearer {api_key}"
    if extra:
        headers.update(extra)
    return headers


class AgentRun:
    """Handle for an in-flight synchronous agent turn supporting `.stream()`, `.result()`, `.steer()`, and `.cancel()`."""

    def __init__(
        self,
        *,
        agent: "Agent",
        session_id: str,
        turn_id: str,
        backend: Literal["sidecar", "serve"],
    ) -> None:
        self._agent = agent
        self.session_id = session_id
        self.turn_id = turn_id
        self._backend = backend
        self._cached_result: AgentResult | None = None
        self._consumed = False

    def stream(self) -> Iterator[AgentEvent]:
        """Stream live `AgentEvent` frames for this run, dispatching any in-process `CustomTool` asks."""
        if self._consumed:
            if self._cached_result is not None:
                for ev in self._cached_result.events:
                    yield ev
            return

        self._consumed = True
        collected_events: list[AgentEvent] = []
        text_chunks: list[str] = []
        tool_traces: list[ToolCallTrace] = []
        status: Literal["completed", "failed", "aborted"] = "completed"
        cost_usd = 0.0
        turns = 1

        if self._backend == "sidecar":
            url = f"{self._agent.base_url}/v1/sessions/{self.session_id}/events"
            params = {"turn_id": self.turn_id, "after": "0"}
        else:
            url = f"{self._agent.base_url}/runs/{self.session_id}/events"
            params = {"after": "0", "follow": "true"}

        headers = _build_headers(self._agent.api_key, {"accept": "text/event-stream"})
        with self._agent._http.stream("GET", url, params=params, headers=headers) as resp:
            if resp.status_code >= 400:
                body = resp.read().decode("utf-8", errors="replace")
                raise AgentSdkError(
                    f"events stream failed ({resp.status_code}): {body}",
                    code="sdk_stream_failed",
                    status=resp.status_code,
                )
            buffer = ""
            for chunk in resp.iter_text():
                buffer += chunk
                frames, buffer = parse_sse_frames(buffer)
                for sse in frames:
                    ev = AgentEvent(
                        event_type=sse.event_type,
                        payload=sse.payload,
                        event_index=sse.event_index,
                        turn_id=sse.turn_id or self.turn_id,
                        session_id=sse.session_id or self.session_id,
                    )
                    collected_events.append(ev)

                    if ev.event_type in ("assistant.delta", "message.delta", "text.delta", "assistant.message"):
                        delta = ev.text_delta
                        if delta:
                            text_chunks.append(delta)
                    elif ev.event_type in ("tool.call", "tool.completed"):
                        t_name = str(ev.payload.get("name") or ev.payload.get("tool_name") or "")
                        if t_name and ev.event_type == "tool.call":
                            t_args = ev.payload.get("arguments") or ev.payload.get("input") or {}
                            tool_traces.append(
                                ToolCallTrace(
                                    name=t_name,
                                    arguments=dict(t_args) if isinstance(t_args, Mapping) else {},
                                )
                            )
                    elif ev.event_type == "custom_tool.invoke":
                        self._agent._dispatch_inline_custom_tool(self.session_id, ev.payload, tool_traces)
                    elif ev.event_type in ("session.turn_completed", "run.completed"):
                        final_txt = ev.payload.get("output_text") or ev.payload.get("text")
                        if isinstance(final_txt, str) and final_txt and not text_chunks:
                            text_chunks.append(final_txt)
                        if isinstance(ev.payload.get("cost_usd"), (int, float)):
                            cost_usd = float(ev.payload["cost_usd"])
                        if isinstance(ev.payload.get("turns"), int):
                            turns = int(ev.payload["turns"])
                        status = "completed"
                    elif ev.event_type in ("session.turn_failed", "run.failed", "run.stream_error"):
                        status = "failed"
                    elif ev.event_type in ("session.turn_aborted", "session.aborted", "run.cancelled", "run.stopped"):
                        status = "aborted"

                    yield ev
                    if ev.is_terminal:
                        break
                if collected_events and collected_events[-1].is_terminal:
                    break

        self._cached_result = AgentResult(
            session_id=self.session_id,
            turn_id=self.turn_id,
            status=status,
            output_text="".join(text_chunks),
            tool_calls=tuple(tool_traces),
            turns=turns,
            cost_usd=cost_usd,
            events=tuple(collected_events),
        )

    def result(self) -> AgentResult:
        """Consume the stream to completion and return the final `AgentResult`."""
        if self._cached_result is None:
            for _ in self.stream():
                pass
        assert self._cached_result is not None
        return self._cached_result

    def steer(self, message: str) -> dict[str, Any]:
        """Inject a mid-run steering instruction into the active session or durable run."""
        if not message.strip():
            raise AgentSdkError("steer message must be non-empty", code="sdk_steer_empty")
        if self._backend == "sidecar":
            url = f"{self._agent.base_url}/v1/sessions/{self.session_id}/steer"
            body: dict[str, Any] = {"message": message, "turn_id": self.turn_id}
        else:
            url = f"{self._agent.base_url}/runs/{self.session_id}/steer"
            body = {"message": message, "task_id": "main"}
        resp = self._agent._http.post(
            url,
            headers=_build_headers(self._agent.api_key, {"content-type": "application/json"}),
            content=json.dumps(body),
        )
        if resp.status_code >= 400:
            raise AgentSdkError(
                f"steer failed ({resp.status_code}): {resp.text}",
                code="sdk_steer_failed",
                status=resp.status_code,
            )
        return resp.json() if resp.content else {"ok": True}

    def cancel(self) -> dict[str, Any]:
        """Explicitly abort/cancel the running turn or run."""
        if self._backend == "sidecar":
            url = f"{self._agent.base_url}/sessions/{self.session_id}/abort"
        else:
            url = f"{self._agent.base_url}/runs/{self.session_id}/cancel"
        resp = self._agent._http.post(
            url,
            headers=_build_headers(self._agent.api_key, {"content-type": "application/json"}),
            content=b"{}",
        )
        if resp.status_code >= 400:
            raise AgentSdkError(
                f"cancel failed ({resp.status_code}): {resp.text}",
                code="sdk_cancel_failed",
                status=resp.status_code,
            )
        return resp.json() if resp.content else {"aborted": True}


class Agent:
    """Synchronous Codna Coding-Agent SDK client (`Agent.create(...)`)."""

    def __init__(
        self,
        *,
        cwd: str | Path,
        base_url: str,
        model: str = "",
        mode: AgentMode = "agent",
        system_prompt: str = "",
        custom_tools: Sequence[CustomTool] = (),
        file_system: FileSystem | None = None,
        api_key: str | None = None,
        backend: BackendKind = "auto",
        timeout_s: float = 60.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.cwd = str(Path(cwd).resolve())
        self.base_url = _trim_base_url(base_url)
        self.model = model
        self.mode: AgentMode = mode
        self.system_prompt = system_prompt
        self.api_key = api_key
        self.file_system = file_system

        all_tools: list[CustomTool] = list(custom_tools)
        if file_system is not None:
            all_tools.extend(build_filesystem_tools(file_system))
        self._tools_by_name: dict[str, CustomTool] = {t.name: t for t in all_tools}

        self._mcp_server: LoopbackMcpToolServer | None = None
        if all_tools:
            self._mcp_server = LoopbackMcpToolServer(all_tools)
            self._mcp_server.start()

        self._http = http_client or httpx.Client(timeout=timeout_s, follow_redirects=False)
        self._owns_http = http_client is None
        self._backend_pref: BackendKind = backend
        self._resolved_backend: Literal["sidecar", "serve"] | None = (
            None if backend == "auto" else backend
        )
        self._session_id: str | None = None

    @classmethod
    def create(
        cls,
        *,
        cwd: str | Path = ".",
        base_url: str = "http://127.0.0.1:4318",
        model: str = "",
        mode: AgentMode = "agent",
        system_prompt: str = "",
        custom_tools: Sequence[CustomTool] = (),
        file_system: FileSystem | None = None,
        api_key: str | None = None,
        backend: BackendKind = "auto",
        timeout_s: float = 60.0,
        http_client: httpx.Client | None = None,
    ) -> "Agent":
        if mode not in ("agent", "plan", "ask"):
            raise AgentSdkError(f"invalid mode {mode!r}; expected 'agent', 'plan', or 'ask'", code="sdk_invalid_mode")
        return cls(
            cwd=cwd,
            base_url=base_url,
            model=model,
            mode=mode,
            system_prompt=system_prompt,
            custom_tools=custom_tools,
            file_system=file_system,
            api_key=api_key,
            backend=backend,
            timeout_s=timeout_s,
            http_client=http_client,
        )

    @property
    def custom_tools_mcp_url(self) -> str | None:
        return self._mcp_server.url if self._mcp_server is not None else None

    def _detect_backend(self) -> Literal["sidecar", "serve"]:
        if self._resolved_backend is not None:
            return self._resolved_backend
        resp = self._http.get(
            f"{self.base_url}/v1/capabilities",
            headers=_build_headers(self.api_key),
        )
        if resp.status_code == 200:
            self._resolved_backend = "sidecar"
        else:
            self._resolved_backend = "serve"
        return self._resolved_backend

    def _ensure_sidecar_session(self) -> str:
        if self._session_id is not None:
            return self._session_id
        spec: dict[str, Any] = {
            "working_dir": self.cwd,
            "mode": self.mode,
        }
        if self.model:
            spec["model"] = self.model
        if self.system_prompt:
            spec["system_prompt"] = self.system_prompt
        if self._mcp_server is not None:
            spec["mcp_servers"] = {
                "codna_sdk_custom_tools": {
                    "type": "http",
                    "url": self._mcp_server.url,
                    "tools": [t.to_mcp_tool_descriptor() for t in self._tools_by_name.values()],
                }
            }
        resp = self._http.post(
            f"{self.base_url}/v1/sessions",
            headers=_build_headers(self.api_key, {"content-type": "application/json"}),
            content=json.dumps(spec),
        )
        if resp.status_code >= 400:
            raise AgentSdkError(
                f"create_session failed ({resp.status_code}): {resp.text}",
                code="sdk_session_create_failed",
                status=resp.status_code,
            )
        data = resp.json()
        sid = str(data.get("session_id") or "")
        if not sid:
            raise AgentSdkError("sidecar returned empty session_id", code="sdk_session_id_missing")
        self._session_id = sid
        return sid

    def _dispatch_inline_custom_tool(
        self,
        session_id: str,
        payload: Mapping[str, Any],
        tool_traces: list[ToolCallTrace],
    ) -> None:
        call_id = str(payload.get("call_id") or payload.get("ask_id") or "")
        tool_name = str(payload.get("name") or "")
        raw_args = payload.get("arguments") or {}
        args = dict(raw_args) if isinstance(raw_args, Mapping) else {}
        tool = self._tools_by_name.get(tool_name)
        if tool is None:
            out_text = f"Unknown custom tool: {tool_name}"
            is_err = True
        else:
            try:
                out_text = tool.invoke_sync(args)
                is_err = False
            except Exception as exc:  # noqa: BLE001
                out_text = f"CustomTool error: {exc}"
                is_err = True
        tool_traces.append(ToolCallTrace(name=tool_name, arguments=args, output=out_text, is_error=is_err))
        if call_id:
            self._http.post(
                f"{self.base_url}/v1/sessions/{session_id}/tool-results",
                headers=_build_headers(self.api_key, {"content-type": "application/json"}),
                content=json.dumps({"call_id": call_id, "output": out_text, "is_error": is_err}),
            )

    def send(self, prompt: str, *, turn_key: str | None = None) -> AgentRun:
        """Start an agent turn (`sidecar`) or durable run (`serve`) and return its streaming `AgentRun`."""
        if not prompt or not prompt.strip():
            raise AgentSdkError("prompt must be non-empty", code="sdk_prompt_empty")

        backend = self._detect_backend()
        if backend == "sidecar":
            sid = self._ensure_sidecar_session()
            headers = _build_headers(
                self.api_key,
                {
                    "content-type": "application/json",
                    "x-codna-turn-key": turn_key or f"sdk-{uuid.uuid4().hex}",
                },
            )
            body: dict[str, Any] = {"prompt": prompt}
            if self.mode == "plan" or self.mode == "ask":
                body["allowed_write_paths"] = []
            resp = self._http.post(
                f"{self.base_url}/v1/sessions/{sid}/turns",
                headers=headers,
                content=json.dumps(body),
            )
            if resp.status_code >= 400:
                raise AgentSdkError(
                    f"start_turn failed ({resp.status_code}): {resp.text}",
                    code="sdk_turn_start_failed",
                    status=resp.status_code,
                )
            data = resp.json()
            turn_id = str(data.get("turn_id") or "")
            if not turn_id:
                raise AgentSdkError("sidecar returned empty turn_id", code="sdk_turn_id_missing")
            return AgentRun(agent=self, session_id=sid, turn_id=turn_id, backend="sidecar")

        # backend == "serve"
        run_id = f"run-{uuid.uuid4().hex[:16]}"
        run_body: dict[str, Any] = {
            "run_id": run_id,
            "goal": prompt,
            "repo_path": self.cwd,
        }
        if self.model:
            run_body["model"] = self.model
        resp = self._http.post(
            f"{self.base_url}/runs",
            headers=_build_headers(self.api_key, {"content-type": "application/json"}),
            content=json.dumps(run_body),
        )
        if resp.status_code >= 400:
            raise AgentSdkError(
                f"create_run failed ({resp.status_code}): {resp.text}",
                code="sdk_run_create_failed",
                status=resp.status_code,
            )
        data = resp.json()
        resolved_run_id = str(data.get("run_id") or run_id)
        self._session_id = resolved_run_id
        return AgentRun(agent=self, session_id=resolved_run_id, turn_id=resolved_run_id, backend="serve")

    def summarize(self) -> dict[str, Any]:
        """Compact/summarize the current session context window and return summary metadata."""
        if self._session_id is None:
            raise AgentSdkError("no active session to summarize; call send() first", code="sdk_no_active_session")
        backend = self._detect_backend()
        if backend == "sidecar":
            resp = self._http.post(
                f"{self.base_url}/v1/sessions/{self._session_id}/summarize",
                headers=_build_headers(self.api_key, {"content-type": "application/json"}),
                content=b"{}",
            )
            if resp.status_code >= 400:
                raise AgentSdkError(
                    f"summarize failed ({resp.status_code}): {resp.text}",
                    code="sdk_summarize_failed",
                    status=resp.status_code,
                )
            return resp.json()

        resp = self._http.get(
            f"{self.base_url}/runs/{self._session_id}",
            headers=_build_headers(self.api_key),
        )
        if resp.status_code >= 400:
            raise AgentSdkError(
                f"get_run summary failed ({resp.status_code}): {resp.text}",
                code="sdk_summarize_failed",
                status=resp.status_code,
            )
        return resp.json()

    def as_eval_runner(self) -> Any:
        """Adapt this SDK `Agent` directly into an `EvalRunner` for `run_eval_suite` / `hillclimb_eval_suite`."""

        def _run_case(case: EvalCase, *, system_prompt: str, model: str) -> TrajectoryRecord:
            sub_agent = Agent.create(
                cwd=self.cwd,
                base_url=self.base_url,
                model=model or self.model,
                mode=self.mode,
                system_prompt=system_prompt or self.system_prompt,
                custom_tools=list(self._tools_by_name.values()),
                api_key=self.api_key,
                backend=self._backend_pref,
                http_client=self._http,
            )
            try:
                res = sub_agent.send(case.prompt).result()
                vfs_snap = (
                    self.file_system.snapshot()
                    if isinstance(self.file_system, VirtualFileSystem)
                    else {}
                )
                return TrajectoryRecord(
                    output_text=res.output_text,
                    tool_calls=res.tool_calls,
                    turns=res.turns,
                    cost_usd=res.cost_usd,
                    working_dir=self.cwd,
                    virtual_files=vfs_snap,
                )
            finally:
                if sub_agent._mcp_server is not None:
                    sub_agent._mcp_server.close()

        return _run_case

    def close(self) -> None:
        if self._mcp_server is not None:
            self._mcp_server.close()
            self._mcp_server = None
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> "Agent":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class AsyncAgentRun:
    """Async counterpart to `AgentRun` supporting `async for ev in run.stream()`, `await run.result()`, `await run.steer()`, `await run.cancel()`."""

    def __init__(self, sync_run: AgentRun) -> None:
        self._sync_run = sync_run
        self.session_id = sync_run.session_id
        self.turn_id = sync_run.turn_id

    async def stream(self) -> AsyncIterator[AgentEvent]:
        events = await asyncio.to_thread(lambda: list(self._sync_run.stream()))
        for ev in events:
            yield ev

    async def result(self) -> AgentResult:
        return await asyncio.to_thread(self._sync_run.result)

    async def steer(self, message: str) -> dict[str, Any]:
        return await asyncio.to_thread(self._sync_run.steer, message)

    async def cancel(self) -> dict[str, Any]:
        return await asyncio.to_thread(self._sync_run.cancel)


class AsyncAgent:
    """Async Codna Coding-Agent SDK client (`await AsyncAgent.create(...)`)."""

    def __init__(self, sync_agent: Agent) -> None:
        self._sync = sync_agent

    @classmethod
    async def create(
        cls,
        *,
        cwd: str | Path = ".",
        base_url: str = "http://127.0.0.1:4318",
        model: str = "",
        mode: AgentMode = "agent",
        system_prompt: str = "",
        custom_tools: Sequence[CustomTool] = (),
        file_system: FileSystem | None = None,
        api_key: str | None = None,
        backend: BackendKind = "auto",
        timeout_s: float = 60.0,
    ) -> "AsyncAgent":
        agent = await asyncio.to_thread(
            lambda: Agent.create(
                cwd=cwd,
                base_url=base_url,
                model=model,
                mode=mode,
                system_prompt=system_prompt,
                custom_tools=custom_tools,
                file_system=file_system,
                api_key=api_key,
                backend=backend,
                timeout_s=timeout_s,
            )
        )
        return cls(agent)

    async def send(self, prompt: str, *, turn_key: str | None = None) -> AsyncAgentRun:
        run = await asyncio.to_thread(lambda: self._sync.send(prompt, turn_key=turn_key))
        return AsyncAgentRun(run)

    async def summarize(self) -> dict[str, Any]:
        return await asyncio.to_thread(self._sync.summarize)

    async def close(self) -> None:
        await asyncio.to_thread(self._sync.close)

    async def __aenter__(self) -> "AsyncAgent":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.close()
