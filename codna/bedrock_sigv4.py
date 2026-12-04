"""Pure stdlib AWS SigV4 (`AWS4-HMAC-SHA256`), STS `AssumeRole` (`ExternalId`), and Bedrock Runtime client.

Zero external AWS SDK (`boto3`/`botocore`) bloat and zero OS Keychain calls:
- Implements exact RFC-3986 / AWS SigV4 canonical URI, query string, header canonicalization,
  signing key derivation, and `Authorization` header generation.
- Implements AWS STS `AssumeRole` (`Action=AssumeRole&Version=2011-06-15`) with `RoleArn`,
  `RoleSessionName`, optional `ExternalId`, XML response parsing via `defusedxml` (fallback to
  entity-stripped `xml.etree.ElementTree`), and thread-safe temporary credential caching with
  proactive expiry refresh.
- Implements Amazon Bedrock Runtime `Converse` (`/model/{modelId}/converse`) and `ConverseStream`
  (`/model/{modelId}/converse-stream`) binary AWS event-stream frame decoding (CRC32 prelude +
  message verification, header decoding, base64 `bytes` JSON chunk extraction).
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import os
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Final, Iterator, Mapping, Sequence

try:
    import defusedxml.ElementTree as SafeET
except ImportError:  # pragma: no cover
    import xml.etree.ElementTree as SafeET  # type: ignore[no-redef]

__all__ = [
    "AwsCredentials",
    "BedrockConverseResponse",
    "BedrockError",
    "BedrockRuntimeClient",
    "BedrockStreamEvent",
    "SigV4SignedRequest",
    "StsAssumeRoleClient",
    "StsRoleConfig",
    "build_canonical_query_string",
    "build_canonical_uri",
    "decode_bedrock_event_stream",
    "derive_sigv4_signing_key",
    "encode_bedrock_event_frame",
    "parse_sts_assume_role_xml",
    "sign_sigv4_request",
]

ALGORITHM: Final = "AWS4-HMAC-SHA256"
STS_API_VERSION: Final = "2011-06-15"
CREDENTIAL_EXPIRY_SKEW_SECONDS: Final = 60.0


class BedrockError(RuntimeError):
    """Structured error for AWS SigV4, STS AssumeRole, or Bedrock Runtime failures."""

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


@dataclass(frozen=True)
class AwsCredentials:
    access_key_id: str
    secret_access_key: str
    session_token: str | None = None
    expiration_epoch: float | None = None

    def __post_init__(self) -> None:
        if not self.access_key_id or not self.access_key_id.strip():
            raise BedrockError("AWS access_key_id must not be empty.", code="aws_credentials_invalid")
        if not self.secret_access_key or not self.secret_access_key.strip():
            raise BedrockError("AWS secret_access_key must not be empty.", code="aws_credentials_invalid")

    def is_expired(self, *, now_epoch: float, skew_s: float = CREDENTIAL_EXPIRY_SKEW_SECONDS) -> bool:
        if self.expiration_epoch is None:
            return False
        return (now_epoch + skew_s) >= self.expiration_epoch

    @classmethod
    def from_env_or_file(
        cls,
        *,
        env: Mapping[str, str] | None = None,
        credentials_file: Path | None = None,
    ) -> "AwsCredentials":
        """Load credentials from env vars or `0600` `~/.codna/aws-credentials.json` (never Keychain)."""
        source_env = env if env is not None else os.environ
        ak = source_env.get("AWS_ACCESS_KEY_ID", "").strip()
        sk = source_env.get("AWS_SECRET_ACCESS_KEY", "").strip()
        tok = source_env.get("AWS_SESSION_TOKEN", "").strip() or None
        if ak and sk:
            return cls(access_key_id=ak, secret_access_key=sk, session_token=tok)

        path = credentials_file or (Path.home() / ".codna" / "aws-credentials.json")
        if path.is_file():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise BedrockError(
                    f"failed to read AWS credentials file {path}: {exc}",
                    code="aws_credentials_file_invalid",
                ) from exc
            if isinstance(raw, Mapping):
                file_ak = str(raw.get("access_key_id") or "").strip()
                file_sk = str(raw.get("secret_access_key") or "").strip()
                file_tok = str(raw.get("session_token") or "").strip() or None
                exp = raw.get("expiration_epoch")
                exp_val = float(exp) if isinstance(exp, (int, float)) else None
                if file_ak and file_sk:
                    return cls(
                        access_key_id=file_ak,
                        secret_access_key=file_sk,
                        session_token=file_tok,
                        expiration_epoch=exp_val,
                    )
        raise BedrockError(
            "AWS credentials not found in environment (AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY) or ~/.codna/aws-credentials.json.",
            code="aws_credentials_missing",
        )


@dataclass(frozen=True)
class StsRoleConfig:
    role_arn: str
    role_session_name: str = "codna-bedrock-session"
    external_id: str | None = None
    duration_seconds: int = 3600
    region: str = "us-east-1"

    def __post_init__(self) -> None:
        if not self.role_arn.startswith("arn:aws") or ":role/" not in self.role_arn:
            raise BedrockError(
                f"invalid IAM RoleArn: {self.role_arn!r}",
                code="sts_role_arn_invalid",
                details={"role_arn": self.role_arn},
            )
        if not self.role_session_name or len(self.role_session_name) < 2:
            raise BedrockError("role_session_name must be at least 2 characters.", code="sts_session_name_invalid")
        if self.duration_seconds < 900 or self.duration_seconds > 43200:
            raise BedrockError(
                "STS duration_seconds must be between 900 and 43200.",
                code="sts_duration_invalid",
                details={"duration_seconds": self.duration_seconds},
            )


@dataclass(frozen=True)
class SigV4SignedRequest:
    method: str
    url: str
    headers: dict[str, str]
    canonical_request: str
    string_to_sign: str
    signature: str


def _uri_encode(value: str, *, encode_slash: bool = True) -> str:
    safe = "-_.~" if encode_slash else "-_.~/"
    return urllib.parse.quote(value, safe=safe)


def build_canonical_uri(path: str, *, double_encode: bool = True) -> str:
    """Build AWS SigV4 canonical URI path.

    Note: S3 disables double-encoding, while standard AWS services (STS, Bedrock) normalize
    and URI-encode path segments. Bedrock model ARNs/IDs in `/model/{modelId}/converse` contain
    colons (`anthropic.claude-sonnet-4-5-20250929-v1:0`), which must be percent-encoded properly.
    """
    if not path:
        return "/"
    # Collapse redundant slashes if not double_encode; preserve leading/trailing slash semantics
    leading = path.startswith("/")
    trailing = path.endswith("/") and len(path) > 1
    raw_segments = path.split("/")
    if leading:
        raw_segments = raw_segments[1:]
    if trailing and raw_segments and raw_segments[-1] == "":
        raw_segments = raw_segments[:-1]

    normalized: list[str] = []
    for seg in raw_segments:
        if seg == "." or seg == "":
            if seg == "" and not double_encode:
                continue
            if seg == ".":
                continue
        if seg == "..":
            if normalized:
                normalized.pop()
            continue
        decoded = seg if double_encode else urllib.parse.unquote(seg)
        normalized.append(_uri_encode(decoded, encode_slash=True))

    joined = "/" + "/".join(normalized)
    if trailing and not joined.endswith("/"):
        joined += "/"
    return joined or "/"


def build_canonical_query_string(query: str | Mapping[str, str | Sequence[str]] | None) -> str:
    """Sort encoded query parameters by key codepoint, then value codepoint per AWS SigV4."""
    if not query:
        return ""
    pairs: list[tuple[str, str]] = []
    if isinstance(query, str):
        for item in query.split("&"):
            if not item:
                continue
            if "=" in item:
                raw_k, raw_v = item.split("=", 1)
            else:
                raw_k, raw_v = item, ""
            dec_k = urllib.parse.unquote_plus(raw_k)
            dec_v = urllib.parse.unquote_plus(raw_v)
            pairs.append((_uri_encode(dec_k), _uri_encode(dec_v)))
    else:
        for k, v in query.items():
            enc_k = _uri_encode(str(k))
            if isinstance(v, Sequence) and not isinstance(v, (str, bytes, bytearray)):
                for sub in v:
                    pairs.append((enc_k, _uri_encode(str(sub))))
            else:
                pairs.append((enc_k, _uri_encode(str(v))))
    pairs.sort(key=lambda kv: (kv[0], kv[1]))
    return "&".join(f"{k}={v}" for k, v in pairs)


def _hmac_sha256(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def derive_sigv4_signing_key(
    *,
    secret_access_key: str,
    date_stamp: str,
    region: str,
    service: str,
) -> bytes:
    k_date = _hmac_sha256(("AWS4" + secret_access_key).encode("utf-8"), date_stamp)
    k_region = _hmac_sha256(k_date, region)
    k_service = _hmac_sha256(k_region, service)
    return _hmac_sha256(k_service, "aws4_request")


def _format_amz_timestamps(timestamp: datetime | float | int | None) -> tuple[str, str]:
    if timestamp is None:
        dt = datetime.now(timezone.utc)
    elif isinstance(timestamp, datetime):
        dt = timestamp.astimezone(timezone.utc)
    else:
        dt = datetime.fromtimestamp(float(timestamp), tz=timezone.utc)
    amz_date = dt.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = dt.strftime("%Y%m%d")
    return amz_date, date_stamp


def _collapse_header_whitespace(value: str) -> str:
    return " ".join(value.strip().split())


def sign_sigv4_request(
    *,
    method: str,
    url: str,
    region: str,
    service: str,
    credentials: AwsCredentials,
    headers: Mapping[str, str] | None = None,
    body: bytes = b"",
    timestamp: datetime | float | int | None = None,
    double_encode_path: bool = False,
) -> SigV4SignedRequest:
    """Sign an HTTP request with `AWS4-HMAC-SHA256`."""
    parsed = urllib.parse.urlsplit(url)
    if not parsed.scheme or not parsed.netloc:
        raise BedrockError(f"invalid URL for SigV4 signing: {url!r}", code="sigv4_url_invalid")

    upper_method = method.strip().upper()
    amz_date, date_stamp = _format_amz_timestamps(timestamp)
    payload_hash = hashlib.sha256(body).hexdigest()

    out_headers: dict[str, str] = {}
    for k, v in (headers or {}).items():
        out_headers[str(k)] = str(v)

    lower_keys = {k.lower(): k for k in out_headers}
    if "host" not in lower_keys:
        out_headers["Host"] = parsed.netloc
    if "x-amz-date" not in lower_keys:
        out_headers["X-Amz-Date"] = amz_date
    else:
        amz_date = out_headers[lower_keys["x-amz-date"]].strip()
        date_stamp = amz_date[:8]

    if credentials.session_token and "x-amz-security-token" not in lower_keys:
        out_headers["X-Amz-Security-Token"] = credentials.session_token

    if service == "bedrock" and "x-amz-content-sha256" not in lower_keys:
        out_headers["X-Amz-Content-Sha256"] = payload_hash

    canonical_headers_map: dict[str, list[str]] = {}
    for k, v in out_headers.items():
        lk = k.strip().lower()
        if lk == "authorization":
            continue
        canonical_headers_map.setdefault(lk, []).append(_collapse_header_whitespace(v))

    sorted_header_names = sorted(canonical_headers_map.keys())
    canonical_headers_str = "".join(
        f"{name}:{','.join(canonical_headers_map[name])}\n" for name in sorted_header_names
    )
    signed_headers_str = ";".join(sorted_header_names)

    canonical_uri = build_canonical_uri(parsed.path or "/", double_encode=double_encode_path)
    canonical_query = build_canonical_query_string(parsed.query)

    canonical_request = "\n".join(
        [
            upper_method,
            canonical_uri,
            canonical_query,
            canonical_headers_str,
            signed_headers_str,
            payload_hash,
        ]
    )

    credential_scope = f"{date_stamp}/{region}/{service}/aws4_request"
    string_to_sign = "\n".join(
        [
            ALGORITHM,
            amz_date,
            credential_scope,
            hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
        ]
    )

    signing_key = derive_sigv4_signing_key(
        secret_access_key=credentials.secret_access_key,
        date_stamp=date_stamp,
        region=region,
        service=service,
    )
    signature = hmac.new(signing_key, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()

    out_headers["Authorization"] = (
        f"{ALGORITHM} Credential={credentials.access_key_id}/{credential_scope}, "
        f"SignedHeaders={signed_headers_str}, Signature={signature}"
    )

    return SigV4SignedRequest(
        method=upper_method,
        url=url,
        headers=out_headers,
        canonical_request=canonical_request,
        string_to_sign=string_to_sign,
        signature=signature,
    )


def _parse_iso8601_epoch(raw: str) -> float:
    cleaned = raw.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError as exc:
        raise BedrockError(f"invalid STS Expiration timestamp: {raw!r}", code="sts_xml_invalid") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def parse_sts_assume_role_xml(xml_bytes: bytes) -> AwsCredentials:
    """Parse STS `AssumeRoleResponse` XML safely (defending against XXE via `defusedxml`)."""
    if b"<!DOCTYPE" in xml_bytes or b"<!ENTITY" in xml_bytes:
        raise BedrockError("XML entity/DOCTYPE declarations refused in STS response.", code="sts_xml_unsafe")
    try:
        root = SafeET.fromstring(xml_bytes.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise BedrockError(f"failed to parse STS XML response: {exc}", code="sts_xml_invalid") from exc

    def _strip_ns(tag: str) -> str:
        return tag.split("}", 1)[-1] if "}" in tag else tag

    if _strip_ns(root.tag) == "ErrorResponse":
        err_code = "sts_error"
        err_msg = "STS AssumeRole failed"
        for elem in root.iter():
            name = _strip_ns(elem.tag)
            if name == "Code" and elem.text:
                err_code = elem.text.strip()
            elif name == "Message" and elem.text:
                err_msg = elem.text.strip()
        raise BedrockError(err_msg, code=err_code)

    creds_elem = None
    for elem in root.iter():
        if _strip_ns(elem.tag) == "Credentials":
            creds_elem = elem
            break
    if creds_elem is None:
        raise BedrockError("STS AssumeRole XML missing <Credentials> element.", code="sts_xml_invalid")

    fields: dict[str, str] = {}
    for child in creds_elem:
        fields[_strip_ns(child.tag)] = (child.text or "").strip()

    ak = fields.get("AccessKeyId", "")
    sk = fields.get("SecretAccessKey", "")
    tok = fields.get("SessionToken", "")
    exp_raw = fields.get("Expiration", "")
    if not ak or not sk or not tok or not exp_raw:
        raise BedrockError(
            "STS <Credentials> missing required AccessKeyId/SecretAccessKey/SessionToken/Expiration.",
            code="sts_xml_invalid",
        )
    return AwsCredentials(
        access_key_id=ak,
        secret_access_key=sk,
        session_token=tok,
        expiration_epoch=_parse_iso8601_epoch(exp_raw),
    )


class StsAssumeRoleClient:
    """Thread-safe STS `AssumeRole` credential provider with `ExternalId` and proactive caching."""

    def __init__(
        self,
        *,
        base_credentials: AwsCredentials,
        role_config: StsRoleConfig,
        sts_endpoint: str | None = None,
        timeout_s: float = 15.0,
        clock: Callable[[], float] = time.time,
        transport: Callable[[urllib.request.Request, float], tuple[int, Mapping[str, str], bytes]] | None = None,
        cache_file: Path | None = None,
    ) -> None:
        self._base_credentials = base_credentials
        self._role_config = role_config
        self._endpoint = (
            sts_endpoint.rstrip("/")
            if sts_endpoint
            else f"https://sts.{role_config.region}.amazonaws.com/"
        )
        self._timeout_s = float(timeout_s)
        self._clock = clock
        self._transport = transport or _default_aws_transport
        self._cache_file = cache_file
        self._cached: AwsCredentials | None = None
        self._lock = threading.Lock()
        self._assume_calls = 0

    @property
    def assume_calls(self) -> int:
        return self._assume_calls

    def get_credentials(self, *, force_refresh: bool = False) -> AwsCredentials:
        now = float(self._clock())
        with self._lock:
            if not force_refresh and self._cached is not None and not self._cached.is_expired(now_epoch=now):
                return self._cached
            if not force_refresh and self._cached is None and self._cache_file and self._cache_file.is_file():
                loaded = self._load_disk_cache(now)
                if loaded is not None:
                    self._cached = loaded
                    return loaded

            assumed = self._fetch_assumed_credentials(now)
            self._cached = assumed
            if self._cache_file is not None:
                self._save_disk_cache(assumed)
            return assumed

    def _fetch_assumed_credentials(self, now: float) -> AwsCredentials:
        form_params: dict[str, str] = {
            "Action": "AssumeRole",
            "Version": STS_API_VERSION,
            "RoleArn": self._role_config.role_arn,
            "RoleSessionName": self._role_config.role_session_name,
            "DurationSeconds": str(self._role_config.duration_seconds),
        }
        if self._role_config.external_id:
            form_params["ExternalId"] = self._role_config.external_id

        body = urllib.parse.urlencode(sorted(form_params.items())).encode("utf-8")
        url = self._endpoint if self._endpoint.endswith("/") else f"{self._endpoint}/"
        signed = sign_sigv4_request(
            method="POST",
            url=url,
            region=self._role_config.region,
            service="sts",
            credentials=self._base_credentials,
            headers={"Content-Type": "application/x-www-form-urlencoded; charset=utf-8"},
            body=body,
            timestamp=now,
        )
        req = urllib.request.Request(url, data=body, headers=signed.headers, method="POST")
        try:
            status, _headers, resp_bytes = self._transport(req, self._timeout_s)
        except urllib.error.HTTPError as exc:
            err_xml = exc.read()
            if err_xml:
                parse_sts_assume_role_xml(err_xml)
            raise BedrockError(
                f"STS AssumeRole failed with HTTP {exc.code}",
                code="sts_http_error",
                status=exc.code,
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise BedrockError(
                f"STS AssumeRole transport error: {exc}",
                code="sts_transport_error",
            ) from exc

        if not (200 <= status < 300):
            if resp_bytes:
                parse_sts_assume_role_xml(resp_bytes)
            raise BedrockError(
                f"STS AssumeRole returned HTTP {status}",
                code="sts_http_error",
                status=status,
            )

        self._assume_calls += 1
        return parse_sts_assume_role_xml(resp_bytes)

    def _load_disk_cache(self, now: float) -> AwsCredentials | None:
        if self._cache_file is None or not self._cache_file.is_file():
            return None
        try:
            data = json.loads(self._cache_file.read_text(encoding="utf-8"))
            if data.get("role_arn") != self._role_config.role_arn:
                return None
            creds = AwsCredentials(
                access_key_id=str(data["access_key_id"]),
                secret_access_key=str(data["secret_access_key"]),
                session_token=str(data["session_token"]),
                expiration_epoch=float(data["expiration_epoch"]),
            )
            if creds.is_expired(now_epoch=now):
                return None
            return creds
        except Exception:  # noqa: BLE001
            return None

    def _save_disk_cache(self, creds: AwsCredentials) -> None:
        if self._cache_file is None:
            return
        self._cache_file.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {
                "role_arn": self._role_config.role_arn,
                "access_key_id": creds.access_key_id,
                "secret_access_key": creds.secret_access_key,
                "session_token": creds.session_token,
                "expiration_epoch": creds.expiration_epoch,
            },
            sort_keys=True,
        )
        fd = os.open(str(self._cache_file), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            os.fchmod(handle.fileno(), 0o600)
            handle.write(payload)


# -- AWS Binary EventStream framing (`application/vnd.amazon.eventstream`) ----------------------


@dataclass(frozen=True)
class BedrockStreamEvent:
    event_type: str
    headers: dict[str, Any]
    payload: dict[str, Any]


@dataclass(frozen=True)
class BedrockConverseResponse:
    output_text: str
    stop_reason: str
    input_tokens: int
    output_tokens: int
    raw: dict[str, Any] = field(default_factory=dict)


def encode_bedrock_event_frame(
    event_type: str,
    payload_obj: Mapping[str, Any],
    *,
    message_type: str = "event",
    content_type: str = "application/json",
) -> bytes:
    """Encode an AWS `vnd.amazon.eventstream` binary frame (useful for deterministic test servers)."""
    hdr_chunks: list[bytes] = []
    for k, v in (
        (":message-type", message_type),
        (":event-type", event_type),
        (":content-type", content_type),
    ):
        kb = k.encode("utf-8")
        vb = v.encode("utf-8")
        hdr_chunks.append(bytes([len(kb)]) + kb + bytes([7]) + struct.pack(">H", len(vb)) + vb)
    headers_bytes = b"".join(hdr_chunks)

    payload_bytes = json.dumps(payload_obj, separators=(",", ":")).encode("utf-8")
    total_len = 12 + len(headers_bytes) + len(payload_bytes) + 4
    prelude = struct.pack(">II", total_len, len(headers_bytes))
    prelude_crc = binascii.crc32(prelude) & 0xFFFFFFFF
    frame_without_crc = prelude + struct.pack(">I", prelude_crc) + headers_bytes + payload_bytes
    msg_crc = binascii.crc32(frame_without_crc) & 0xFFFFFFFF
    return frame_without_crc + struct.pack(">I", msg_crc)


def _parse_event_stream_headers(buf: bytes) -> dict[str, Any]:
    headers: dict[str, Any] = {}
    offset = 0
    end = len(buf)
    while offset < end:
        name_len = buf[offset]
        offset += 1
        name = buf[offset : offset + name_len].decode("utf-8")
        offset += name_len
        val_type = buf[offset]
        offset += 1
        if val_type == 0:
            headers[name] = True
        elif val_type == 1:
            headers[name] = False
        elif val_type == 2:
            headers[name] = struct.unpack(">b", buf[offset : offset + 1])[0]
            offset += 1
        elif val_type == 3:
            headers[name] = struct.unpack(">h", buf[offset : offset + 2])[0]
            offset += 2
        elif val_type == 4:
            headers[name] = struct.unpack(">i", buf[offset : offset + 4])[0]
            offset += 4
        elif val_type in (5, 8):
            headers[name] = struct.unpack(">q", buf[offset : offset + 8])[0]
            offset += 8
        elif val_type == 6:
            vlen = struct.unpack(">H", buf[offset : offset + 2])[0]
            offset += 2
            headers[name] = buf[offset : offset + vlen]
            offset += vlen
        elif val_type == 7:
            vlen = struct.unpack(">H", buf[offset : offset + 2])[0]
            offset += 2
            headers[name] = buf[offset : offset + vlen].decode("utf-8")
            offset += vlen
        elif val_type == 9:
            headers[name] = buf[offset : offset + 16].hex()
            offset += 16
        else:
            raise BedrockError(
                f"unsupported AWS eventstream header type {val_type}",
                code="bedrock_eventstream_invalid",
            )
    return headers


def decode_bedrock_event_stream(stream_bytes: bytes) -> list[BedrockStreamEvent]:
    """Decode binary `application/vnd.amazon.eventstream` frames with CRC32 verification."""
    events: list[BedrockStreamEvent] = []
    offset = 0
    total_size = len(stream_bytes)

    while offset < total_size:
        if offset + 16 > total_size:
            raise BedrockError("truncated AWS eventstream frame prelude.", code="bedrock_eventstream_truncated")
        total_len, headers_len, expected_prelude_crc = struct.unpack(">III", stream_bytes[offset : offset + 12])
        if total_len < 16 or offset + total_len > total_size:
            raise BedrockError("invalid AWS eventstream frame length.", code="bedrock_eventstream_truncated")

        actual_prelude_crc = binascii.crc32(stream_bytes[offset : offset + 8]) & 0xFFFFFFFF
        if actual_prelude_crc != expected_prelude_crc:
            raise BedrockError("AWS eventstream prelude CRC32 mismatch.", code="bedrock_eventstream_crc_mismatch")

        frame = stream_bytes[offset : offset + total_len]
        expected_msg_crc = struct.unpack(">I", frame[-4:])[0]
        actual_msg_crc = binascii.crc32(frame[:-4]) & 0xFFFFFFFF
        if actual_msg_crc != expected_msg_crc:
            raise BedrockError("AWS eventstream message CRC32 mismatch.", code="bedrock_eventstream_crc_mismatch")

        headers_buf = frame[12 : 12 + headers_len]
        payload_buf = frame[12 + headers_len : -4]
        headers = _parse_event_stream_headers(headers_buf)

        msg_type = str(headers.get(":message-type", "event"))
        if msg_type in ("exception", "error"):
            exc_type = str(headers.get(":exception-type") or headers.get(":error-code") or "bedrock_stream_exception")
            try:
                err_payload = json.loads(payload_buf.decode("utf-8")) if payload_buf else {}
            except json.JSONDecodeError:
                err_payload = {"message": payload_buf.decode("utf-8", errors="replace")}
            raise BedrockError(
                str(err_payload.get("message") or exc_type),
                code=exc_type,
                details=err_payload if isinstance(err_payload, Mapping) else {},
            )

        event_type = str(headers.get(":event-type", "unknown"))
        decoded_payload: dict[str, Any] = {}
        if payload_buf:
            raw_json = json.loads(payload_buf.decode("utf-8"))
            if isinstance(raw_json, Mapping):
                # Bedrock InvokeModelWithResponseStream wraps base64 `bytes`, whereas ConverseStream sends direct JSON
                if "bytes" in raw_json and isinstance(raw_json["bytes"], str) and len(raw_json) == 1:
                    inner = base64.b64decode(raw_json["bytes"]).decode("utf-8")
                    decoded_payload = json.loads(inner)
                else:
                    decoded_payload = dict(raw_json)

        events.append(BedrockStreamEvent(event_type=event_type, headers=headers, payload=decoded_payload))
        offset += total_len

    return events


class BedrockRuntimeClient:
    """Pure stdlib SigV4 client for Amazon Bedrock Runtime `Converse` & `ConverseStream`."""

    def __init__(
        self,
        *,
        region: str,
        credentials: AwsCredentials | None = None,
        sts_client: StsAssumeRoleClient | None = None,
        endpoint: str | None = None,
        timeout_s: float = 120.0,
        clock: Callable[[], float] = time.time,
        transport: Callable[[urllib.request.Request, float], tuple[int, Mapping[str, str], bytes]] | None = None,
    ) -> None:
        if not region or not region.strip():
            raise BedrockError("Bedrock region is required.", code="bedrock_region_missing")
        if credentials is None and sts_client is None:
            raise BedrockError(
                "either static AwsCredentials or StsAssumeRoleClient must be supplied.",
                code="bedrock_credentials_missing",
            )
        self._region = region.strip()
        self._credentials = credentials
        self._sts_client = sts_client
        self._endpoint = (
            endpoint.rstrip("/")
            if endpoint
            else f"https://bedrock-runtime.{self._region}.amazonaws.com"
        )
        self._timeout_s = float(timeout_s)
        self._clock = clock
        self._transport = transport or _default_aws_transport

    def _active_credentials(self) -> AwsCredentials:
        if self._sts_client is not None:
            return self._sts_client.get_credentials()
        assert self._credentials is not None
        return self._credentials

    def _model_url(self, model_id: str, action: str) -> str:
        if not model_id or not model_id.strip():
            raise BedrockError("model_id is required.", code="bedrock_model_invalid")
        encoded_model = _uri_encode(model_id.strip(), encode_slash=True)
        return f"{self._endpoint}/model/{encoded_model}/{action}"

    def converse(
        self,
        *,
        model_id: str,
        messages: Sequence[Mapping[str, Any]],
        system: Sequence[Mapping[str, Any]] | None = None,
        inference_config: Mapping[str, Any] | None = None,
        tool_config: Mapping[str, Any] | None = None,
    ) -> BedrockConverseResponse:
        url = self._model_url(model_id, "converse")
        payload: dict[str, Any] = {"messages": [dict(m) for m in messages]}
        if system:
            payload["system"] = [dict(s) for s in system]
        if inference_config:
            payload["inferenceConfig"] = dict(inference_config)
        if tool_config:
            payload["toolConfig"] = dict(tool_config)

        body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        signed = sign_sigv4_request(
            method="POST",
            url=url,
            region=self._region,
            service="bedrock",
            credentials=self._active_credentials(),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            body=body,
            timestamp=self._clock(),
            double_encode_path=False,
        )
        req = urllib.request.Request(url, data=body, headers=signed.headers, method="POST")
        status, _resp_headers, resp_bytes = self._execute(req)
        try:
            data = json.loads(resp_bytes.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise BedrockError(
                f"invalid JSON from Bedrock Converse (HTTP {status})",
                code="bedrock_response_invalid",
                status=status,
            ) from exc

        content_blocks = (((data.get("output") or {}).get("message") or {}).get("content")) or []
        text_parts = [str(block["text"]) for block in content_blocks if isinstance(block, Mapping) and "text" in block]
        usage = data.get("usage") or {}
        return BedrockConverseResponse(
            output_text="".join(text_parts),
            stop_reason=str(data.get("stopReason") or "end_turn"),
            input_tokens=int(usage.get("inputTokens") or 0),
            output_tokens=int(usage.get("outputTokens") or 0),
            raw=data if isinstance(data, dict) else {},
        )

    def converse_stream(
        self,
        *,
        model_id: str,
        messages: Sequence[Mapping[str, Any]],
        system: Sequence[Mapping[str, Any]] | None = None,
        inference_config: Mapping[str, Any] | None = None,
        tool_config: Mapping[str, Any] | None = None,
    ) -> Iterator[BedrockStreamEvent]:
        url = self._model_url(model_id, "converse-stream")
        payload: dict[str, Any] = {"messages": [dict(m) for m in messages]}
        if system:
            payload["system"] = [dict(s) for s in system]
        if inference_config:
            payload["inferenceConfig"] = dict(inference_config)
        if tool_config:
            payload["toolConfig"] = dict(tool_config)

        body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        signed = sign_sigv4_request(
            method="POST",
            url=url,
            region=self._region,
            service="bedrock",
            credentials=self._active_credentials(),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/vnd.amazon.eventstream",
            },
            body=body,
            timestamp=self._clock(),
            double_encode_path=False,
        )
        req = urllib.request.Request(url, data=body, headers=signed.headers, method="POST")
        _status, _resp_headers, resp_bytes = self._execute(req)
        for event in decode_bedrock_event_stream(resp_bytes):
            yield event

    def _execute(self, req: urllib.request.Request) -> tuple[int, Mapping[str, str], bytes]:
        try:
            status, resp_headers, resp_bytes = self._transport(req, self._timeout_s)
        except urllib.error.HTTPError as exc:
            raw_err = exc.read()
            msg = f"Bedrock HTTP {exc.code}"
            err_code = f"bedrock_http_{exc.code}"
            try:
                parsed = json.loads(raw_err.decode("utf-8"))
                if isinstance(parsed, Mapping):
                    msg = str(parsed.get("message") or parsed.get("Message") or msg)
            except Exception:  # noqa: BLE001
                pass
            raise BedrockError(msg, code=err_code, status=exc.code) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise BedrockError(f"Bedrock transport error: {exc}", code="bedrock_transport_error") from exc

        if not (200 <= status < 300):
            msg = f"Bedrock HTTP {status}"
            try:
                parsed = json.loads(resp_bytes.decode("utf-8"))
                if isinstance(parsed, Mapping):
                    msg = str(parsed.get("message") or parsed.get("Message") or msg)
            except Exception:  # noqa: BLE001
                pass
            raise BedrockError(msg, code=f"bedrock_http_{status}", status=status)
        return status, resp_headers, resp_bytes


class _AwsNoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, ARG002
        raise urllib.error.HTTPError(req.full_url, code, f"AWS SigV4 redirect refused: {msg}", headers, fp)


def _default_aws_transport(
    request: urllib.request.Request, timeout_s: float
) -> tuple[int, Mapping[str, str], bytes]:
    opener = urllib.request.build_opener(_AwsNoRedirectHandler())
    with opener.open(request, timeout=timeout_s) as response:
        status = int(getattr(response, "status", 200))
        headers = {k.lower(): v for k, v in response.headers.items()}
        return status, headers, response.read()
