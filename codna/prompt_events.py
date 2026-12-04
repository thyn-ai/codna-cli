"""Normalizer converting `codna-sidecar` SSE frames into structured NDJSON envelopes."""
from __future__ import annotations

from typing import Any, Mapping

from .durable.sidecar_client import SseEvent

__all__ = ["TurnNormalizer", "normalize_sse_event"]


def _looks_like_internal_envelope(text: str) -> bool:
    s = text.strip()
    return (
        len(s) > 2
        and s.startswith("{")
        and s.endswith("}")
        and ('"contentType":' in s or '"toolCallId":' in s)
    )


class TurnNormalizer:
    """Stateful normalizer converting sidecar `SseEvent` frames into structured NDJSON envelopes."""

    def __init__(self) -> None:
        self.accumulated_text = ""
        self.text_block_closed = False
        self.tool_calls: dict[str, dict[str, Any]] = {}
        self.tool_order: list[str] = []
        self.usage: dict[str, Any] = {}
        self.cost_usd: float | None = None
        self.context_tokens: int | None = None
        self.failure_message: str | None = None

    def feed(self, event: SseEvent) -> list[dict[str, Any]]:
        et = event.event_type
        p = dict(event.payload)
        out: list[dict[str, Any]] = []

        if et == "agent.error":
            err_obj = p.get("error")
            if isinstance(err_obj, Mapping) and isinstance(err_obj.get("message"), str):
                self.failure_message = err_obj["message"]
            elif isinstance(err_obj, str):
                self.failure_message = err_obj

        if et == "chunk.agent":
            chunk = p.get("chunk") if isinstance(p.get("chunk"), str) else p.get("text")
            if isinstance(chunk, str) and chunk and not _looks_like_internal_envelope(chunk):
                self.accumulated_text += chunk
                out.append(
                    {
                        "type": "assistant.delta",
                        "delta": chunk,
                        "accumulated": self.accumulated_text,
                    }
                )
            return out

        if et == "agent.content_start":
            ct = p.get("contentType")
            if ct == "text":
                if self.text_block_closed and self.accumulated_text:
                    self.accumulated_text += "\n"
                    self.text_block_closed = False
                acc = p.get("accumulated")
                delta_str = p.get("text")
                if isinstance(acc, str):
                    new_piece = (
                        acc[len(self.accumulated_text) :]
                        if acc.startswith(self.accumulated_text)
                        else (delta_str if isinstance(delta_str, str) else acc)
                    )
                    self.accumulated_text = acc
                    if new_piece:
                        out.append(
                            {
                                "type": "assistant.delta",
                                "delta": new_piece,
                                "accumulated": self.accumulated_text,
                            }
                        )
                elif isinstance(delta_str, str) and delta_str:
                    self.accumulated_text += delta_str
                    out.append(
                        {
                            "type": "assistant.delta",
                            "delta": delta_str,
                            "accumulated": self.accumulated_text,
                        }
                    )
            elif ct == "tool":
                tool_name = str(p.get("toolName") or "tool")
                call_id = str(
                    p.get("toolCallId")
                    or p.get("toolCallID")
                    or p.get("callId")
                    or f"{tool_name}_{event.event_index or 0}"
                )
                inp = p.get("input") if isinstance(p.get("input"), Mapping) else {}
                rec = {
                    "tool_call_id": call_id,
                    "tool": tool_name,
                    "input": dict(inp),
                    "status": "running",
                }
                self.tool_calls[call_id] = rec
                if call_id not in self.tool_order:
                    self.tool_order.append(call_id)
                out.append(
                    {
                        "type": "tool.started",
                        "tool_call_id": call_id,
                        "tool": tool_name,
                        "input": dict(inp),
                    }
                )
            return out

        if et == "agent.content_end":
            ct = p.get("contentType")
            if ct == "text":
                final_txt = p.get("text")
                if isinstance(final_txt, str) and final_txt:
                    if not self.accumulated_text:
                        self.accumulated_text = final_txt
                        out.append(
                            {
                                "type": "assistant.delta",
                                "delta": final_txt,
                                "accumulated": self.accumulated_text,
                            }
                        )
                    elif final_txt.startswith(self.accumulated_text) and len(final_txt) > len(self.accumulated_text):
                        diff = final_txt[len(self.accumulated_text) :]
                        self.accumulated_text = final_txt
                        out.append(
                            {
                                "type": "assistant.delta",
                                "delta": diff,
                                "accumulated": self.accumulated_text,
                            }
                        )
                self.text_block_closed = True
            elif ct == "tool":
                tool_name = str(p.get("toolName") or "tool")
                call_id = str(
                    p.get("toolCallId")
                    or p.get("toolCallID")
                    or p.get("callId")
                    or f"{tool_name}_{event.event_index or 0}"
                )
                err = p.get("error")
                failed = err is not None and err != ""
                duration_ms = p.get("durationMs")
                status = "failed" if failed else "completed"
                existing = self.tool_calls.get(call_id, {"tool_call_id": call_id, "tool": tool_name, "input": {}})
                existing["status"] = status
                if isinstance(duration_ms, (int, float)):
                    existing["duration_ms"] = round(float(duration_ms))
                if failed:
                    existing["error"] = str(err)
                self.tool_calls[call_id] = existing
                if call_id not in self.tool_order:
                    self.tool_order.append(call_id)
                envelope: dict[str, Any] = {
                    "type": "tool.completed",
                    "tool_call_id": call_id,
                    "tool": tool_name,
                    "status": status,
                }
                if isinstance(duration_ms, (int, float)):
                    envelope["duration_ms"] = round(float(duration_ms))
                if failed:
                    envelope["error"] = str(err)
                out.append(envelope)
            return out

        if et == "agent.done":
            done_txt = p.get("text")
            if isinstance(done_txt, str) and done_txt and not self.accumulated_text:
                self.accumulated_text = done_txt
                out.append(
                    {
                        "type": "assistant.delta",
                        "delta": done_txt,
                        "accumulated": self.accumulated_text,
                    }
                )
            return out

        if et == "agent.usage":
            self.usage = dict(p["usage"]) if isinstance(p.get("usage"), Mapping) else dict(p)
            cost = self.usage.get("totalCost") or self.usage.get("costUsd")
            if isinstance(cost, (int, float)):
                self.cost_usd = float(cost)
            return out

        if et == "session.ask":
            out.append(
                {
                    "type": "session.ask",
                    "ask_id": p.get("ask_id"),
                    "kind": p.get("kind"),
                    "tool": p.get("tool"),
                    "prompt": p.get("prompt") or p.get("question") or "",
                }
            )
            return out

        if et in ("session.turn_completed", "session.turn_failed", "session.turn_aborted"):
            if isinstance(p.get("usage"), Mapping) and p["usage"]:
                self.usage = dict(p["usage"])
            budget = p.get("budget")
            if isinstance(budget, Mapping):
                spend = budget.get("spend")
                if isinstance(spend, Mapping) and isinstance(spend.get("usd"), (int, float)):
                    self.cost_usd = float(spend["usd"])
            if self.cost_usd is None and isinstance(self.usage.get("totalCost"), (int, float)):
                self.cost_usd = float(self.usage["totalCost"])
            ctx_used = p.get("context_used")
            if isinstance(ctx_used, int):
                self.context_tokens = ctx_used
            elif isinstance(self.usage.get("inputTokens"), int):
                self.context_tokens = int(self.usage["inputTokens"])

            finish_reason = str(p.get("finish_reason") or ("aborted" if et == "session.turn_aborted" else "stop"))
            if et == "session.turn_completed":
                status = "needs_input" if finish_reason == "ask" else "completed"
            elif et == "session.turn_aborted":
                status = "aborted"
            else:
                status = "failed"

            err_msg = (
                p.get("error")
                or p.get("reason")
                or self.failure_message
                or ("Turn failed" if status == "failed" else None)
            )
            err_code = str(p.get("code") or ("turn_aborted" if status == "aborted" else "turn_failed"))

            if status == "failed":
                out.append(
                    {
                        "type": "error",
                        "error": {
                            "code": err_code,
                            "message": str(err_msg),
                            "details": {"turn_id": event.turn_id, "finish_reason": finish_reason},
                        },
                    }
                )
            out.append(
                {
                    "type": "turn.completed",
                    "turn_id": event.turn_id,
                    "status": status,
                    "finish_reason": finish_reason,
                    "text": self.accumulated_text,
                    "usage": self.usage,
                    "cost_usd": self.cost_usd,
                    "context_tokens": self.context_tokens,
                }
            )
            return out

        return out


def normalize_sse_event(event: SseEvent) -> list[dict[str, Any]]:
    """Stateless single-event helper for tests."""
    return TurnNormalizer().feed(event)
