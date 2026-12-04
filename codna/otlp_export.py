"""OpenTelemetry OTLP/HTTP JSON Metrics & Logs exporter (`/v1/metrics` and `/v1/logs`).

Exports structured OpenTelemetry payloads for Codna sessions, hooks, skills, plugins, and token/cost
counters with zero external OTel SDK dependencies.

Design guarantees:
- Pure stdlib JSON + `urllib.request` transport with explicit timeouts and structured `OtlpExportError`.
- TLS enforcement (`https://` required for remote hosts; `http://127.0.0.1`, `http://localhost`, and
  `http://[::1]` permitted for local OpenTelemetry Collectors / tests).
- Strictly follows the OTLP/HTTP JSON Protobuf mapping:
  - 64-bit integer timestamps (`timeUnixNano`, `startTimeUnixNano`) and integer `asInt` / `intValue`
    fields serialized as decimal strings per OTLP JSON specification.
  - `ExportMetricsServiceRequest` (`resourceMetrics` -> `scopeMetrics` -> `metrics`) with monotonic
    `sum` counters and `gauge` / `histogram` data points.
  - `ExportLogsServiceRequest` (`resourceLogs` -> `scopeLogs` -> `logRecords`) with `severityNumber`,
    `severityText`, `traceId`, `spanId`, and structured `attributes`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Final, Mapping, Sequence

__all__ = [
    "CODNA_METRIC_NAMES",
    "OTLP_LOGS_ENDPOINT_ENV",
    "OTLP_METRICS_ENDPOINT_ENV",
    "OTLP_HEADERS_ENV",
    "HookTelemetryRecord",
    "OtlpExporter",
    "OtlpExportError",
    "OtlpLogEntry",
    "OtlpResourceConfig",
    "PluginTelemetryRecord",
    "SessionTelemetryRecord",
    "SkillTelemetryRecord",
    "TokenCostRecord",
    "build_otlp_exporter_from_env",
    "derive_span_id",
    "derive_trace_id",
]

OTLP_METRICS_ENDPOINT_ENV: Final = "CODNA_OTLP_METRICS_ENDPOINT"
OTLP_LOGS_ENDPOINT_ENV: Final = "CODNA_OTLP_LOGS_ENDPOINT"
OTLP_HEADERS_ENV: Final = "CODNA_OTLP_HEADERS"

SCOPE_NAME: Final = "codna.observability"
SCOPE_VERSION: Final = "1.0.0"

SEVERITY_NUMBERS: Final[Mapping[str, int]] = {
    "TRACE": 1,
    "DEBUG": 5,
    "INFO": 9,
    "WARN": 13,
    "WARNING": 13,
    "ERROR": 17,
    "FATAL": 21,
}

CODNA_METRIC_NAMES: Final[Mapping[str, str]] = {
    "sessions_total": "codna.sessions.count",
    "session_duration_ms": "codna.sessions.duration_ms",
    "hooks_total": "codna.hooks.invocations",
    "hook_duration_ms": "codna.hooks.duration_ms",
    "skills_total": "codna.skills.invocations",
    "plugins_total": "codna.plugins.invocations",
    "input_tokens": "gen_ai.client.token.usage.input",
    "output_tokens": "gen_ai.client.token.usage.output",
    "cache_read_tokens": "gen_ai.client.token.usage.cache_read",
    "cost_usd": "codna.usage.cost_usd",
}


class OtlpExportError(RuntimeError):
    """Structured error raised when configuration or OTLP HTTP export fails."""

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
                "details": {
                    **self.details,
                    **({"status": self.status} if self.status is not None else {}),
                },
            }
        }


def derive_trace_id(seed: str) -> str:
    """Deterministic 32-hex-char OpenTelemetry traceId from a session/run seed."""
    if not seed or not seed.strip():
        raise ValueError("seed must not be empty")
    return hashlib.sha256(f"trace:{seed}".encode("utf-8")).hexdigest()[:32]


def derive_span_id(seed: str) -> str:
    """Deterministic 16-hex-char OpenTelemetry spanId from an event/turn seed."""
    if not seed or not seed.strip():
        raise ValueError("seed must not be empty")
    return hashlib.sha256(f"span:{seed}".encode("utf-8")).hexdigest()[:16]


def _unix_nano_str(ts_seconds: float) -> str:
    if not math.isfinite(ts_seconds) or ts_seconds < 0:
        raise ValueError(f"timestamp must be finite and non-negative, got {ts_seconds!r}")
    return str(int(round(ts_seconds * 1_000_000_000)))


def _encode_any_value(value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float attribute not allowed in OTLP: {value!r}")
        return {"doubleValue": value}
    if isinstance(value, str):
        return {"stringValue": value}
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return {"arrayValue": {"values": [_encode_any_value(item) for item in value]}}
    if isinstance(value, Mapping):
        return {
            "kvlistValue": {
                "values": [
                    {"key": str(k), "value": _encode_any_value(v)}
                    for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
                    if v is not None
                ]
            }
        }
    return {"stringValue": str(value)}


def _encode_attributes(attrs: Mapping[str, Any]) -> list[dict[str, Any]]:
    encoded: list[dict[str, Any]] = []
    for key in sorted(attrs.keys()):
        val = attrs[key]
        if val is None:
            continue
        encoded.append({"key": str(key), "value": _encode_any_value(val)})
    return encoded


def _validate_otlp_endpoint(endpoint: str | None, *, kind: str) -> str | None:
    if endpoint is None:
        return None
    cleaned = endpoint.strip()
    if not cleaned:
        return None
    parsed = urllib.parse.urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme not in ("https", "http") or not host:
        raise OtlpExportError(
            f"invalid OTLP {kind} endpoint {cleaned!r}; expected https://<host>/v1/{kind}",
            code="otlp_endpoint_invalid",
            details={"kind": kind, "endpoint": cleaned},
        )
    if scheme == "http" and host not in ("127.0.0.1", "localhost", "::1"):
        raise OtlpExportError(
            f"OTLP {kind} endpoint must use HTTPS for non-loopback hosts: {cleaned!r}",
            code="otlp_tls_required",
            details={"kind": kind, "endpoint": cleaned, "host": host},
        )
    if parsed.username or parsed.password:
        raise OtlpExportError(
            f"OTLP {kind} endpoint must not embed credentials in URL.",
            code="otlp_endpoint_credentials_forbidden",
            details={"kind": kind, "host": host},
        )
    return cleaned


@dataclass(frozen=True)
class OtlpResourceConfig:
    service_name: str = "codna"
    service_version: str = "0.2.114"
    deployment_environment: str = "production"
    host_name: str = ""
    extra_attributes: Mapping[str, Any] = field(default_factory=dict)

    def to_otlp_resource(self) -> dict[str, Any]:
        attrs: dict[str, Any] = {
            "service.name": self.service_name,
            "service.version": self.service_version,
            "deployment.environment": self.deployment_environment,
        }
        if self.host_name:
            attrs["host.name"] = self.host_name
        for k, v in self.extra_attributes.items():
            if v is not None:
                attrs[str(k)] = v
        return {"attributes": _encode_attributes(attrs)}


@dataclass(frozen=True)
class SessionTelemetryRecord:
    session_id: str
    mode: str
    model: str
    provider: str
    outcome: str  # "completed" | "failed" | "aborted"
    duration_ms: float
    turns: int = 1
    timestamp_s: float | None = None


@dataclass(frozen=True)
class HookTelemetryRecord:
    hook_event: str
    hook_name: str
    decision: str  # "allow" | "deny" | "ask" | "error"
    duration_ms: float
    session_id: str = ""
    timestamp_s: float | None = None


@dataclass(frozen=True)
class SkillTelemetryRecord:
    skill_name: str
    source: str  # "project" | "user" | "plugin" | "builtin"
    outcome: str  # "ok" | "error"
    session_id: str = ""
    timestamp_s: float | None = None


@dataclass(frozen=True)
class PluginTelemetryRecord:
    plugin_id: str
    component_kind: str  # "mcp" | "hook" | "skill" | "agent"
    outcome: str  # "ok" | "error"
    session_id: str = ""
    timestamp_s: float | None = None


@dataclass(frozen=True)
class TokenCostRecord:
    session_id: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0
    cost_usd: float = 0.0
    turn_id: str = ""
    timestamp_s: float | None = None

    def __post_init__(self) -> None:
        if self.input_tokens < 0 or self.output_tokens < 0 or self.cache_read_tokens < 0:
            raise ValueError("token counts must be non-negative")
        if not math.isfinite(self.cost_usd) or self.cost_usd < 0.0:
            raise ValueError("cost_usd must be finite and non-negative")


@dataclass(frozen=True)
class OtlpLogEntry:
    event_name: str
    body: str
    severity: str = "INFO"
    attributes: Mapping[str, Any] = field(default_factory=dict)
    session_id: str = ""
    turn_id: str = ""
    trace_id: str = ""
    span_id: str = ""
    timestamp_s: float | None = None


class OtlpExporter:
    """Accumulates and exports structured OpenTelemetry `/v1/metrics` and `/v1/logs` payloads."""

    def __init__(
        self,
        *,
        metrics_endpoint: str | None = None,
        logs_endpoint: str | None = None,
        headers: Mapping[str, str] | None = None,
        resource: OtlpResourceConfig | None = None,
        timeout_s: float = 10.0,
        clock: Callable[[], float] = time.time,
        transport: Callable[[urllib.request.Request, float], tuple[int, bytes]] | None = None,
    ) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")
        self._metrics_endpoint = _validate_otlp_endpoint(metrics_endpoint, kind="metrics")
        self._logs_endpoint = _validate_otlp_endpoint(logs_endpoint, kind="logs")
        self._headers = {str(k): str(v) for k, v in (headers or {}).items()}
        self._resource = resource or OtlpResourceConfig(host_name=_safe_hostname())
        self._timeout_s = float(timeout_s)
        self._clock = clock
        self._transport = transport or _default_otlp_transport
        self._start_time_s = float(self._clock())
        self._lock = threading.Lock()

        # Monotonic cumulative counters keyed by (metric_key, frozen_attrs_tuple)
        self._int_counters: dict[tuple[str, tuple[tuple[str, Any], ...]], int] = {}
        self._float_counters: dict[tuple[str, tuple[tuple[str, Any], ...]], float] = {}
        # Histograms keyed by (metric_key, frozen_attrs_tuple) -> [count, sum, min, max]
        self._histograms: dict[tuple[str, tuple[tuple[str, Any], ...]], list[float]] = {}
        # Buffered log records
        self._logs: list[dict[str, Any]] = []
        self._exported_metric_batches = 0
        self._exported_log_batches = 0

    @property
    def metrics_endpoint(self) -> str | None:
        return self._metrics_endpoint

    @property
    def logs_endpoint(self) -> str | None:
        return self._logs_endpoint

    @property
    def exported_metric_batches(self) -> int:
        return self._exported_metric_batches

    @property
    def exported_log_batches(self) -> int:
        return self._exported_log_batches

    def record_session(self, record: SessionTelemetryRecord) -> None:
        ts = record.timestamp_s if record.timestamp_s is not None else self._clock()
        attrs = (
            ("codna.mode", record.mode),
            ("codna.outcome", record.outcome),
            ("gen_ai.provider.name", record.provider),
            ("gen_ai.request.model", record.model),
        )
        with self._lock:
            self._inc_int("sessions_total", attrs, 1)
            self._observe_hist("session_duration_ms", attrs, float(record.duration_ms))
        self.record_log(
            OtlpLogEntry(
                event_name="codna.session.completed",
                body=f"Session {record.session_id} finished with outcome={record.outcome}",
                severity="ERROR" if record.outcome == "failed" else "INFO",
                session_id=record.session_id,
                timestamp_s=ts,
                attributes={
                    "codna.session.id": record.session_id,
                    "codna.mode": record.mode,
                    "codna.outcome": record.outcome,
                    "codna.turns": record.turns,
                    "codna.duration_ms": float(record.duration_ms),
                    "gen_ai.provider.name": record.provider,
                    "gen_ai.request.model": record.model,
                },
            )
        )

    def record_hook(self, record: HookTelemetryRecord) -> None:
        ts = record.timestamp_s if record.timestamp_s is not None else self._clock()
        attrs = (
            ("codna.hook.decision", record.decision),
            ("codna.hook.event", record.hook_event),
            ("codna.hook.name", record.hook_name),
        )
        with self._lock:
            self._inc_int("hooks_total", attrs, 1)
            self._observe_hist("hook_duration_ms", attrs, float(record.duration_ms))
        self.record_log(
            OtlpLogEntry(
                event_name="codna.hook.executed",
                body=f"Hook {record.hook_event}:{record.hook_name} -> {record.decision}",
                severity="WARN" if record.decision in ("deny", "error") else "INFO",
                session_id=record.session_id,
                timestamp_s=ts,
                attributes={
                    "codna.hook.event": record.hook_event,
                    "codna.hook.name": record.hook_name,
                    "codna.hook.decision": record.decision,
                    "codna.duration_ms": float(record.duration_ms),
                },
            )
        )

    def record_skill(self, record: SkillTelemetryRecord) -> None:
        ts = record.timestamp_s if record.timestamp_s is not None else self._clock()
        attrs = (
            ("codna.outcome", record.outcome),
            ("codna.skill.name", record.skill_name),
            ("codna.skill.source", record.source),
        )
        with self._lock:
            self._inc_int("skills_total", attrs, 1)
        self.record_log(
            OtlpLogEntry(
                event_name="codna.skill.invoked",
                body=f"Skill {record.skill_name} ({record.source}) -> {record.outcome}",
                severity="ERROR" if record.outcome == "error" else "INFO",
                session_id=record.session_id,
                timestamp_s=ts,
                attributes={
                    "codna.skill.name": record.skill_name,
                    "codna.skill.source": record.source,
                    "codna.outcome": record.outcome,
                },
            )
        )

    def record_plugin(self, record: PluginTelemetryRecord) -> None:
        ts = record.timestamp_s if record.timestamp_s is not None else self._clock()
        attrs = (
            ("codna.outcome", record.outcome),
            ("codna.plugin.component", record.component_kind),
            ("codna.plugin.id", record.plugin_id),
        )
        with self._lock:
            self._inc_int("plugins_total", attrs, 1)
        self.record_log(
            OtlpLogEntry(
                event_name="codna.plugin.invoked",
                body=f"Plugin {record.plugin_id} ({record.component_kind}) -> {record.outcome}",
                severity="ERROR" if record.outcome == "error" else "INFO",
                session_id=record.session_id,
                timestamp_s=ts,
                attributes={
                    "codna.plugin.id": record.plugin_id,
                    "codna.plugin.component": record.component_kind,
                    "codna.outcome": record.outcome,
                },
            )
        )

    def record_token_cost(self, record: TokenCostRecord) -> None:
        ts = record.timestamp_s if record.timestamp_s is not None else self._clock()
        attrs = (
            ("gen_ai.provider.name", record.provider),
            ("gen_ai.request.model", record.model),
        )
        with self._lock:
            self._inc_int("input_tokens", attrs, record.input_tokens)
            self._inc_int("output_tokens", attrs, record.output_tokens)
            if record.cache_read_tokens > 0:
                self._inc_int("cache_read_tokens", attrs, record.cache_read_tokens)
            self._inc_float("cost_usd", attrs, record.cost_usd)
        self.record_log(
            OtlpLogEntry(
                event_name="codna.usage.recorded",
                body=f"Usage {record.provider}/{record.model}: in={record.input_tokens} out={record.output_tokens} cost=${record.cost_usd:.6f}",
                severity="INFO",
                session_id=record.session_id,
                turn_id=record.turn_id,
                timestamp_s=ts,
                attributes={
                    "gen_ai.provider.name": record.provider,
                    "gen_ai.request.model": record.model,
                    "gen_ai.usage.input_tokens": record.input_tokens,
                    "gen_ai.usage.output_tokens": record.output_tokens,
                    "gen_ai.usage.cache_read.input_tokens": record.cache_read_tokens,
                    "codna.usage.cost_usd": record.cost_usd,
                },
            )
        )

    def record_log(self, entry: OtlpLogEntry) -> None:
        ts = entry.timestamp_s if entry.timestamp_s is not None else self._clock()
        sev_upper = entry.severity.strip().upper() or "INFO"
        sev_num = SEVERITY_NUMBERS.get(sev_upper, 9)
        trace_id = entry.trace_id or (derive_trace_id(entry.session_id) if entry.session_id else "")
        span_id = entry.span_id or (
            derive_span_id(f"{entry.session_id}:{entry.turn_id}")
            if (entry.session_id and entry.turn_id)
            else ""
        )
        merged_attrs: dict[str, Any] = {"event.name": entry.event_name, **dict(entry.attributes)}
        if entry.session_id:
            merged_attrs.setdefault("gen_ai.conversation.id", entry.session_id)
        if entry.turn_id:
            merged_attrs.setdefault("codna.turn.id", entry.turn_id)

        nano_str = _unix_nano_str(ts)
        log_record: dict[str, Any] = {
            "timeUnixNano": nano_str,
            "observedTimeUnixNano": _unix_nano_str(self._clock()),
            "severityNumber": sev_num,
            "severityText": sev_upper,
            "body": {"stringValue": entry.body},
            "attributes": _encode_attributes(merged_attrs),
        }
        if trace_id:
            log_record["traceId"] = trace_id
        if span_id:
            log_record["spanId"] = span_id

        with self._lock:
            self._logs.append(log_record)

    def build_metrics_payload(self, *, now_s: float | None = None) -> dict[str, Any]:
        """Build OTLP/HTTP JSON `ExportMetricsServiceRequest` (`/v1/metrics`)."""
        now_val = now_s if now_s is not None else self._clock()
        start_nano = _unix_nano_str(self._start_time_s)
        now_nano = _unix_nano_str(now_val)

        with self._lock:
            int_snapshot = dict(self._int_counters)
            float_snapshot = dict(self._float_counters)
            hist_snapshot = {k: list(v) for k, v in self._histograms.items()}

        metrics_by_key: dict[str, dict[str, Any]] = {}

        def _ensure_sum_metric(metric_key: str, unit: str, description: str) -> list[dict[str, Any]]:
            otel_name = CODNA_METRIC_NAMES[metric_key]
            if otel_name not in metrics_by_key:
                metrics_by_key[otel_name] = {
                    "name": otel_name,
                    "description": description,
                    "unit": unit,
                    "sum": {
                        "aggregationTemporality": 2,  # AGGREGATION_TEMPORALITY_CUMULATIVE
                        "isMonotonic": True,
                        "dataPoints": [],
                    },
                }
            return metrics_by_key[otel_name]["sum"]["dataPoints"]

        descriptions = {
            "sessions_total": ("1", "Total Codna agent sessions completed"),
            "hooks_total": ("1", "Total Codna lifecycle hook invocations"),
            "skills_total": ("1", "Total Codna skill invocations"),
            "plugins_total": ("1", "Total Codna plugin component invocations"),
            "input_tokens": ("{token}", "Cumulative input tokens consumed"),
            "output_tokens": ("{token}", "Cumulative output tokens generated"),
            "cache_read_tokens": ("{token}", "Cumulative cached input tokens read"),
            "cost_usd": ("USD", "Cumulative model spend in USD"),
        }

        for (metric_key, attrs_tuple), count in sorted(int_snapshot.items()):
            unit, desc = descriptions.get(metric_key, ("1", metric_key))
            points = _ensure_sum_metric(metric_key, unit, desc)
            points.append(
                {
                    "attributes": _encode_attributes(dict(attrs_tuple)),
                    "startTimeUnixNano": start_nano,
                    "timeUnixNano": now_nano,
                    "asInt": str(count),
                }
            )

        for (metric_key, attrs_tuple), total in sorted(float_snapshot.items()):
            unit, desc = descriptions.get(metric_key, ("USD", metric_key))
            points = _ensure_sum_metric(metric_key, unit, desc)
            points.append(
                {
                    "attributes": _encode_attributes(dict(attrs_tuple)),
                    "startTimeUnixNano": start_nano,
                    "timeUnixNano": now_nano,
                    "asDouble": round(total, 10),
                }
            )

        hist_descriptions = {
            "session_duration_ms": ("ms", "Session execution duration in milliseconds"),
            "hook_duration_ms": ("ms", "Hook execution duration in milliseconds"),
        }
        for (metric_key, attrs_tuple), stats in sorted(hist_snapshot.items()):
            otel_name = CODNA_METRIC_NAMES[metric_key]
            unit, desc = hist_descriptions.get(metric_key, ("ms", metric_key))
            if otel_name not in metrics_by_key:
                metrics_by_key[otel_name] = {
                    "name": otel_name,
                    "description": desc,
                    "unit": unit,
                    "histogram": {
                        "aggregationTemporality": 2,
                        "dataPoints": [],
                    },
                }
            cnt, total, min_v, max_v = stats
            metrics_by_key[otel_name]["histogram"]["dataPoints"].append(
                {
                    "attributes": _encode_attributes(dict(attrs_tuple)),
                    "startTimeUnixNano": start_nano,
                    "timeUnixNano": now_nano,
                    "count": str(int(cnt)),
                    "sum": float(total),
                    "min": float(min_v),
                    "max": float(max_v),
                    "explicitBounds": [],
                    "bucketCounts": [str(int(cnt))],
                }
            )

        metrics_list = [metrics_by_key[k] for k in sorted(metrics_by_key.keys())]
        return {
            "resourceMetrics": [
                {
                    "resource": self._resource.to_otlp_resource(),
                    "scopeMetrics": [
                        {
                            "scope": {"name": SCOPE_NAME, "version": SCOPE_VERSION},
                            "metrics": metrics_list,
                        }
                    ],
                }
            ]
        }

    def build_logs_payload(self, *, drain: bool = False) -> dict[str, Any]:
        """Build OTLP/HTTP JSON `ExportLogsServiceRequest` (`/v1/logs`)."""
        with self._lock:
            records = list(self._logs)
            if drain:
                self._logs.clear()
        return {
            "resourceLogs": [
                {
                    "resource": self._resource.to_otlp_resource(),
                    "scopeLogs": [
                        {
                            "scope": {"name": SCOPE_NAME, "version": SCOPE_VERSION},
                            "logRecords": records,
                        }
                    ],
                }
            ]
        }

    def flush_metrics(self) -> dict[str, Any]:
        if not self._metrics_endpoint:
            raise OtlpExportError(
                "OTLP metrics endpoint is not configured.",
                code="otlp_metrics_endpoint_missing",
            )
        payload = self.build_metrics_payload()
        self._post_json(self._metrics_endpoint, payload, kind="metrics")
        with self._lock:
            self._exported_metric_batches += 1
        return payload

    def flush_logs(self) -> dict[str, Any]:
        if not self._logs_endpoint:
            raise OtlpExportError(
                "OTLP logs endpoint is not configured.",
                code="otlp_logs_endpoint_missing",
            )
        with self._lock:
            records = list(self._logs)
        payload = {
            "resourceLogs": [
                {
                    "resource": self._resource.to_otlp_resource(),
                    "scopeLogs": [
                        {
                            "scope": {"name": SCOPE_NAME, "version": SCOPE_VERSION},
                            "logRecords": records,
                        }
                    ],
                }
            ]
        }
        if not records:
            return payload
        self._post_json(self._logs_endpoint, payload, kind="logs")
        with self._lock:
            del self._logs[: len(records)]
            self._exported_log_batches += 1
        return payload

    def flush_all(self) -> dict[str, bool]:
        results = {"metrics": False, "logs": False}
        if self._metrics_endpoint:
            self.flush_metrics()
            results["metrics"] = True
        if self._logs_endpoint:
            self.flush_logs()
            results["logs"] = True
        return results

    def _inc_int(self, key: str, attrs: tuple[tuple[str, Any], ...], delta: int) -> None:
        map_key = (key, attrs)
        self._int_counters[map_key] = self._int_counters.get(map_key, 0) + int(delta)

    def _inc_float(self, key: str, attrs: tuple[tuple[str, Any], ...], delta: float) -> None:
        map_key = (key, attrs)
        self._float_counters[map_key] = self._float_counters.get(map_key, 0.0) + float(delta)

    def _observe_hist(self, key: str, attrs: tuple[tuple[str, Any], ...], value: float) -> None:
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"histogram value must be finite and non-negative, got {value!r}")
        map_key = (key, attrs)
        existing = self._histograms.get(map_key)
        if existing is None:
            self._histograms[map_key] = [1.0, value, value, value]
        else:
            existing[0] += 1.0
            existing[1] += value
            if value < existing[2]:
                existing[2] = value
            if value > existing[3]:
                existing[3] = value

    def _post_json(self, endpoint: str, payload: Mapping[str, Any], *, kind: str) -> None:
        body = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        req_headers = {
            "Content-Type": "application/json",
            "User-Agent": "codna-otlp-exporter/1.0",
            **self._headers,
        }
        req = urllib.request.Request(endpoint, data=body, headers=req_headers, method="POST")
        try:
            status, resp_bytes = self._transport(req, self._timeout_s)
        except urllib.error.HTTPError as exc:
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:200]
            except Exception:  # noqa: BLE001
                err_body = ""
            raise OtlpExportError(
                f"OTLP {kind} export failed with HTTP {exc.code}: {err_body}".strip(),
                code="otlp_http_error",
                status=exc.code,
                details={"kind": kind, "endpoint": endpoint},
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise OtlpExportError(
                f"OTLP {kind} export transport failed: {exc}",
                code="otlp_transport_error",
                details={"kind": kind, "endpoint": endpoint, "cause": str(exc)},
            ) from exc

        if not (200 <= status < 300):
            snippet = resp_bytes.decode("utf-8", errors="replace")[:200]
            raise OtlpExportError(
                f"OTLP {kind} export returned HTTP {status}: {snippet}".strip(),
                code="otlp_http_error",
                status=status,
                details={"kind": kind, "endpoint": endpoint},
            )


def parse_otlp_headers(raw: str) -> dict[str, str]:
    """Parse W3C/OTel `OTEL_EXPORTER_OTLP_HEADERS` comma-delimited `k=v,k2=v2` format."""
    headers: dict[str, str] = {}
    if not raw or not raw.strip():
        return headers
    for pair in raw.split(","):
        item = pair.strip()
        if not item:
            continue
        if "=" not in item:
            raise OtlpExportError(
                f"malformed OTLP header entry {item!r}; expected key=value",
                code="otlp_headers_invalid",
            )
        k, v = item.split("=", 1)
        key = k.strip()
        val = urllib.parse.unquote(v.strip())
        if not key:
            raise OtlpExportError(
                f"empty OTLP header key in {item!r}",
                code="otlp_headers_invalid",
            )
        headers[key] = val
    return headers


def build_otlp_exporter_from_env(
    *,
    service_version: str = "0.2.114",
    transport: Callable[[urllib.request.Request, float], tuple[int, bytes]] | None = None,
) -> OtlpExporter:
    metrics_ep = os.environ.get(OTLP_METRICS_ENDPOINT_ENV, "").strip() or None
    logs_ep = os.environ.get(OTLP_LOGS_ENDPOINT_ENV, "").strip() or None
    headers = parse_otlp_headers(os.environ.get(OTLP_HEADERS_ENV, ""))
    return OtlpExporter(
        metrics_endpoint=metrics_ep,
        logs_endpoint=logs_ep,
        headers=headers,
        resource=OtlpResourceConfig(service_version=service_version, host_name=_safe_hostname()),
        transport=transport,
    )


class _OtlpNoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, ARG002
        raise urllib.error.HTTPError(req.full_url, code, f"OTLP redirect refused: {msg}", headers, fp)


def _default_otlp_transport(request: urllib.request.Request, timeout_s: float) -> tuple[int, bytes]:
    opener = urllib.request.build_opener(_OtlpNoRedirectHandler())
    with opener.open(request, timeout=timeout_s) as response:
        status = int(getattr(response, "status", 200))
        return status, response.read()


def _safe_hostname() -> str:
    try:
        return os.uname().nodename
    except (AttributeError, OSError):  # pragma: no cover
        return ""
