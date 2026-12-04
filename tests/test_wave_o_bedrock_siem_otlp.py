"""Comprehensive tests for Wave O Deliverables 7 & 8:
- `codna.bedrock_sigv4`: AWS SigV4 canonical vectors, STS AssumeRole + ExternalId + 0600 file caching,
  Bedrock Converse & binary EventStream CRC32 framing.
- `codna.durable.siem`: `RemoteSiemSink` HMAC-SHA256 signing, Bearer auth, TLS enforcement,
  bounded exponential backoff retry, `0600` dead-letter spooling, and `replay_dead_letters`.
- `codna.otlp_export`: OpenTelemetry `/v1/metrics` & `/v1/logs` OTLP/HTTP JSON export for sessions,
  hooks, skills, plugins, and token/cost counters.
"""
from __future__ import annotations

import json
import stat
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from codna.bedrock_sigv4 import (
    AwsCredentials,
    BedrockError,
    BedrockRuntimeClient,
    StsAssumeRoleClient,
    StsRoleConfig,
    build_canonical_query_string,
    build_canonical_uri,
    decode_bedrock_event_stream,
    derive_sigv4_signing_key,
    encode_bedrock_event_frame,
    parse_sts_assume_role_xml,
    sign_sigv4_request,
)
from codna.durable.roles import Principal
from codna.durable.siem import (
    RemoteSiemSink,
    SiemDeliveryError,
    SiemEvent,
    compute_siem_hmac_signature,
)
from codna.otlp_export import (
    HookTelemetryRecord,
    OtlpExporter,
    OtlpExportError,
    OtlpResourceConfig,
    PluginTelemetryRecord,
    SessionTelemetryRecord,
    SkillTelemetryRecord,
    TokenCostRecord,
    derive_span_id,
    derive_trace_id,
)

AWS_EXAMPLE_CREDS = AwsCredentials(
    access_key_id="AKIAIOSFODNN7EXAMPLE",
    secret_access_key="wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
)

VALID_STS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<AssumeRoleResponse xmlns="https://sts.amazonaws.com/doc/2011-06-15/">
  <AssumeRoleResult>
    <Credentials>
      <AccessKeyId>ASIAIOSFODNN7EXAMPLE</AccessKeyId>
      <SecretAccessKey>tempSecretKey123/abc+xyz</SecretAccessKey>
      <SessionToken>AQoDYXdzEJr//session-token-val</SessionToken>
      <Expiration>2026-12-04T15:00:00Z</Expiration>
    </Credentials>
  </AssumeRoleResult>
</AssumeRoleResponse>
"""


# ── 1. AWS SigV4 & Bedrock Runtime Tests ──────────────────────────────────────


def test_sigv4_official_aws_test_vector() -> None:
    signing_key = derive_sigv4_signing_key(
        secret_access_key="wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
        date_stamp="20150830",
        region="us-east-1",
        service="iam",
    )
    assert signing_key.hex() == "c4afb1cc5771d871763a393e44b703571b55cc28424d1a5e86da6ed3c154a4b9"

    signed = sign_sigv4_request(
        method="GET",
        url="https://iam.amazonaws.com/?Action=ListUsers&Version=2010-05-08",
        region="us-east-1",
        service="iam",
        credentials=AWS_EXAMPLE_CREDS,
        headers={
            "Content-Type": "application/x-www-form-urlencoded; charset=utf-8",
            "X-Amz-Date": "20150830T123600Z",
        },
        body=b"",
    )
    assert signed.signature == "5d672d79c15b13162d9279b0855cfba6789a8edb4c82c400e06b5924a6f2b5d7"
    assert signed.headers["Authorization"] == (
        "AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20150830/us-east-1/iam/aws4_request, "
        "SignedHeaders=content-type;host;x-amz-date, "
        "Signature=5d672d79c15b13162d9279b0855cfba6789a8edb4c82c400e06b5924a6f2b5d7"
    )
    assert build_canonical_uri("/model/anthropic.claude-sonnet-4:0/converse", double_encode=False) == (
        "/model/anthropic.claude-sonnet-4%3A0/converse"
    )
    assert build_canonical_query_string("b=2&a=1&a=0") == "a=0&a=1&b=2"


def test_sts_assume_role_external_id_and_0600_cache(tmp_path: Path) -> None:
    now_epoch = 1796392800.0  # 2026-12-04T14:00:00Z
    seen_bodies: list[str] = []

    def fake_sts_transport(req: Any, _timeout: float) -> tuple[int, dict[str, str], bytes]:
        seen_bodies.append(req.data.decode("utf-8"))
        return 200, {}, VALID_STS_XML.encode("utf-8")

    cache_file = tmp_path / "sts-cache.json"
    sts = StsAssumeRoleClient(
        base_credentials=AWS_EXAMPLE_CREDS,
        role_config=StsRoleConfig(
            role_arn="arn:aws:iam::123456789012:role/CodnaBedrockRole",
            external_id="ext-tenant-42",
            role_session_name="codna-unit",
            region="us-west-2",
        ),
        cache_file=cache_file,
        clock=lambda: now_epoch,
        transport=fake_sts_transport,
    )

    c1 = sts.get_credentials()
    c2 = sts.get_credentials()
    assert c1.access_key_id == "ASIAIOSFODNN7EXAMPLE"
    assert c2.session_token == "AQoDYXdzEJr//session-token-val"
    assert len(seen_bodies) == 1
    assert "ExternalId=ext-tenant-42" in seen_bodies[0]
    assert cache_file.is_file()
    assert stat.S_IMODE(cache_file.stat().st_mode) == 0o600

    # Reject XXE XML
    with pytest.raises(BedrockError):
        parse_sts_assume_role_xml(
            b'<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><AssumeRoleResponse/>'
        )


def test_bedrock_converse_and_eventstream_crc32() -> None:
    f1 = encode_bedrock_event_frame("messageStart", {"role": "assistant"})
    f2 = encode_bedrock_event_frame("contentBlockDelta", {"delta": {"text": "Bedrock Python OK"}})
    f3 = encode_bedrock_event_frame("messageStop", {"stopReason": "end_turn"})
    stream_bytes = f1 + f2 + f3

    events = list(decode_bedrock_event_stream(stream_bytes))
    assert len(events) == 3
    assert events[1].payload["delta"]["text"] == "Bedrock Python OK"

    corrupted = bytearray(f2)
    corrupted[-6] ^= 0xFF
    with pytest.raises(BedrockError) as exc_info:
        list(decode_bedrock_event_stream(bytes(corrupted)))
    assert "crc" in exc_info.value.code

    def fake_bedrock_transport(req: Any, _timeout: float) -> tuple[int, dict[str, str], bytes]:
        assert "X-Amz-Security-Token" in req.headers or "X-amz-security-token" in req.headers
        if req.full_url.endswith("/converse"):
            return 200, {}, json.dumps(
                {
                    "output": {"message": {"role": "assistant", "content": [{"text": "Direct reply"}]}},
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 15, "outputTokens": 4},
                }
            ).encode("utf-8")
        return 200, {}, stream_bytes

    client = BedrockRuntimeClient(
        region="us-east-1",
        credentials=AwsCredentials(
            access_key_id="ASIA123",
            secret_access_key="secret456",
            session_token="tok789",
        ),
        transport=fake_bedrock_transport,
    )
    resp = client.converse(
        model_id="anthropic.claude-sonnet-4-20250514-v1:0",
        messages=[{"role": "user", "content": [{"text": "Hi"}]}],
    )
    assert resp.output_text == "Direct reply"
    assert resp.input_tokens == 15

    streamed = list(
        client.converse_stream(
            model_id="anthropic.claude-sonnet-4-20250514-v1:0",
            messages=[{"role": "user", "content": [{"text": "Stream"}]}],
        )
    )
    assert any(ev.payload.get("delta", {}).get("text") == "Bedrock Python OK" for ev in streamed)


# ── 2. RemoteSiemSink HTTP + HMAC + Retry + 0600 Dead-Letter Spool ───────────


def _sample_siem_event(name: str = "run.started") -> SiemEvent:
    principal = Principal(identity="alice@example.com", roles=frozenset({"operator"}), source="jwt")
    return SiemEvent.action(
        name,
        principal=principal,
        route="runs.start",
        run_id="run-101",
        clock=lambda: 1796392800.0,
        host="codna-node-1",
    )


def test_remote_siem_sink_tls_hmac_retry_and_dead_letter_spool(tmp_path: Path) -> None:
    # 1. Non-loopback HTTP must be rejected
    with pytest.raises(SiemDeliveryError) as tls_err:
        RemoteSiemSink(endpoint="http://siem.corp.example.com/ingest", spool_dir=tmp_path)
    assert tls_err.value.code == "siem_tls_required"

    # 2. Empty endpoint preserves siem_remote_not_implemented contract
    unconfigured = RemoteSiemSink(endpoint="", spool_dir=tmp_path)
    with pytest.raises(SiemDeliveryError) as unconf_err:
        unconfigured.record(_sample_siem_event())
    assert unconf_err.value.code == "siem_remote_not_implemented"

    # 3. Real local HTTP server testing transient 503 -> 200 retry + HMAC verification
    received_batches: list[tuple[dict[str, str], bytes]] = []
    attempt_counter = {"count": 0}

    class _SiemHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(length)
            attempt_counter["count"] += 1
            if attempt_counter["count"] == 1:
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b"Service Unavailable")
                return
            received_batches.append(({k.lower(): v for k, v in self.headers.items()}, body))
            self.send_response(202)
            self.end_headers()
            self.wfile.write(b'{"accepted":true}')

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _SiemHandler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    port = httpd.server_address[1]

    try:
        sleeps: list[float] = []
        sink = RemoteSiemSink(
            endpoint=f"http://127.0.0.1:{port}/v1/siem",
            bearer_token="siem-secret-token",
            hmac_secret="hmac-signing-key-99",
            batch_size=2,
            max_retries=2,
            base_backoff_s=0.05,
            spool_dir=tmp_path / "spool",
            clock=lambda: 1796392800.0,
            sleeper=sleeps.append,
        )

        sink.record(_sample_siem_event("run.started"))
        assert len(received_batches) == 0  # buffered until batch_size == 2
        sink.record(_sample_siem_event("run.approved"))

        assert len(received_batches) == 1
        assert len(sleeps) == 1  # retried once after 503
        headers, body = received_batches[0]
        assert headers["authorization"] == "Bearer siem-secret-token"
        expected_sig = compute_siem_hmac_signature(
            secret="hmac-signing-key-99",
            timestamp=headers["x-codna-siem-timestamp"],
            body=body,
        )
        assert headers["x-codna-signature-256"] == expected_sig
        assert len(body.decode("utf-8").strip().splitlines()) == 2
    finally:
        httpd.shutdown()
        httpd.server_close()

    # 4. Persistent failure spools to 0600 dead-letter file, then replay_dead_letters recovers!
    fail_mode = {"fail": True}
    replayed_bodies: list[bytes] = []

    def flaky_transport(req: Any, _timeout: float) -> tuple[int, bytes]:
        if fail_mode["fail"]:
            return 502, b"Bad Gateway"
        replayed_bodies.append(req.data)
        return 200, b"ok"

    spool_dir = tmp_path / "dlq"
    dlq_sink = RemoteSiemSink(
        endpoint="https://siem.example.com/ingest",
        hmac_secret="dlq-key",
        max_retries=1,
        base_backoff_s=0.0,
        spool_dir=spool_dir,
        transport=flaky_transport,
    )
    with pytest.raises(SiemDeliveryError) as dlq_err:
        dlq_sink.record(_sample_siem_event("run.controlled"))
    assert dlq_err.value.code == "siem_remote_delivery_failed"
    assert dlq_sink.dead_letter_path.is_file()
    assert stat.S_IMODE(dlq_sink.dead_letter_path.stat().st_mode) == 0o600
    assert dlq_sink.spooled_events == 1

    # Recover remote & replay
    fail_mode["fail"] = False
    replayed_count = dlq_sink.replay_dead_letters()
    assert replayed_count == 1
    assert len(replayed_bodies) == 1
    assert not dlq_sink.dead_letter_path.exists()


# ── 3. OpenTelemetry OTLP/HTTP Metrics & Logs Exporter ───────────────────────


def test_otlp_exporter_metrics_and_logs_schema() -> None:
    captured_requests: list[tuple[str, dict[str, Any]]] = []

    def fake_otlp_transport(req: Any, _timeout: float) -> tuple[int, bytes]:
        captured_requests.append((req.full_url, json.loads(req.data.decode("utf-8"))))
        return 200, b"{}"

    with pytest.raises(OtlpExportError):
        OtlpExporter(metrics_endpoint="http://otel.remote.corp/v1/metrics")

    exporter = OtlpExporter(
        metrics_endpoint="http://127.0.0.1:4318/v1/metrics",
        logs_endpoint="http://127.0.0.1:4318/v1/logs",
        headers={"Authorization": "Bearer otlp-tok"},
        resource=OtlpResourceConfig(service_name="codna-cli", service_version="0.1.3", deployment_environment="test"),
        transport=fake_otlp_transport,
    )

    exporter.record_session(
        SessionTelemetryRecord(
            session_id="sess-42",
            mode="agent",
            model="claude-sonnet-4",
            provider="anthropic",
            outcome="completed",
            duration_ms=1450.5,
        )
    )
    exporter.record_hook(
        HookTelemetryRecord(
            hook_event="preToolUse",
            hook_name="security-gate",
            decision="allow",
            duration_ms=18.2,
            session_id="sess-42",
        )
    )
    exporter.record_skill(SkillTelemetryRecord(skill_name="aws-deploy", source="project", outcome="ok", session_id="sess-42"))
    exporter.record_plugin(PluginTelemetryRecord(plugin_id="datadog", component_kind="mcp", outcome="ok", session_id="sess-42"))
    exporter.record_token_cost(
        TokenCostRecord(
            model="claude-sonnet-4",
            provider="anthropic",
            input_tokens=1200,
            output_tokens=350,
            cache_read_tokens=800,
            cost_usd=0.0114,
            session_id="sess-42",
        )
    )

    res = exporter.flush_all()
    assert res["metrics"] is True
    assert res["logs"] is True
    assert len(captured_requests) == 2

    metrics_url, metrics_payload = captured_requests[0]
    logs_url, logs_payload = captured_requests[1]
    assert metrics_url.endswith("/v1/metrics")
    assert logs_url.endswith("/v1/logs")

    metric_names = {
        m["name"]
        for m in metrics_payload["resourceMetrics"][0]["scopeMetrics"][0]["metrics"]
    }
    assert "codna.sessions.count" in metric_names
    assert "codna.hooks.invocations" in metric_names
    assert "codna.skills.invocations" in metric_names
    assert "codna.plugins.invocations" in metric_names
    assert "gen_ai.client.token.usage.input" in metric_names
    assert "codna.usage.cost_usd" in metric_names

    log_records = logs_payload["resourceLogs"][0]["scopeLogs"][0]["logRecords"]
    assert len(log_records) == 5
    assert log_records[0]["traceId"] == derive_trace_id("sess-42")
    assert len(derive_span_id("turn-1")) == 16
