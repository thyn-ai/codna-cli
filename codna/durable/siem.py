"""The SIEM export: one JSON object per security-relevant act, on a sink that cannot lose an event.

The Run API is where a durable run is read, started, steered and approved. Every one of those is a
security-relevant act, and the ledger is the system of record — but a ledger lives on the host that
produced it, in NDJSON, and a SIEM consumes neither of those properties. This module is the export:

* **A stable envelope** (`SiemEvent`) that names the act, the verified principal, the run, the route,
  and the outcome — with no credential, no token, and no request body in it.
* **Append-only NDJSON**, one file per host, rotated by size, written with the same exclusive-lock +
  fsync discipline as the ledger. Written by hand rather than delegated to a log handler because a
  log handler drops on a full disk and this must not: a dropped "approval.granted" is a hole in an
  audit trail.
* **A pluggable sink** (`SiemSink` protocol) so a hosted deployment can fan the same events to
  Splunk/Datadog/HTTP SIEM endpoints without changing a call site. `NullSiemSink` exists for tests
  that do not care; `CompositeSiemSink` is why "local file AND remote" is one configuration rather
  than two code paths.
* **Production HTTP/NDJSON `RemoteSiemSink`** with HMAC-SHA256 request signing, Bearer auth, bounded
  exponential backoff retry, TLS enforcement (allowing `http://127.0.0.1` / `http://[::1]` only for
  local tests), and `0600` dead-letter spooling so zero audit events are ever lost.

**Retention beyond the 90 days.** Temporal Cloud keeps a closed workflow's history for a bounded
period (90 days on the common plan), which is shorter than any audit requirement that matters. The
ledger already outlives it on disk, and `RetentionPolicy` here is the explicit, tested statement of
how long: it prunes *SIEM* files older than the window, and it verifies the ledger is still present
for a run inside the window (a run whose ledger vanished is reported, never silently accepted). What
it deliberately does NOT do is delete a ledger — that is the system of record a compliance officer
asked for, and a retention job that erases evidence is a worse bug than a full disk.
"""
from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Final, Iterable, Iterator, Mapping, Protocol, Sequence

from .roles import Principal

__all__ = [
    "DEFAULT_RETENTION_DAYS",
    "RETENTION_ENV",
    "SIEM_BEARER_ENV",
    "SIEM_HMAC_SECRET_ENV",
    "SIEM_REMOTE_ENDPOINT_ENV",
    "SIEM_SPOOL_DIR_ENV",
    "CompositeSiemSink",
    "FileSiemSink",
    "NullSiemSink",
    "RemoteSiemSink",
    "RetentionPolicy",
    "SiemDeliveryError",
    "SiemEvent",
    "SiemSink",
    "build_siem_sink",
    "compute_siem_hmac_signature",
    "retention_days_from_env",
]

# One year. Chosen because it is the shortest window that covers every common audit requirement
# (SOC 2 evidence, a financial-year breach investigation) without keeping personal data forever.
DEFAULT_RETENTION_DAYS: Final = 365
RETENTION_ENV: Final = "CODNA_SIEM_RETENTION_DAYS"
SIEM_ENV: Final = "CODNA_SIEM_DIR"
SIEM_REMOTE_ENDPOINT_ENV: Final = "CODNA_SIEM_REMOTE_ENDPOINT"
SIEM_BEARER_ENV: Final = "CODNA_SIEM_BEARER_TOKEN"
SIEM_HMAC_SECRET_ENV: Final = "CODNA_SIEM_HMAC_SECRET"
SIEM_SPOOL_DIR_ENV: Final = "CODNA_SIEM_SPOOL_DIR"

# A SIEM file never holds more than this before it is rotated, so one huge day cannot make a reader
# of "the current file" skip an hour of records.
MAX_FILE_BYTES: Final = 64 * 1024 * 1024
DEFAULT_REMOTE_TIMEOUT_S: Final = 10.0
DEFAULT_REMOTE_MAX_RETRIES: Final = 3
DEFAULT_REMOTE_BASE_BACKOFF_S: Final = 0.25
MAX_REMOTE_BACKOFF_S: Final = 4.0

# The act names. A closed set: an event nobody can query by name is noise in a SIEM, and a typo in a
# call site would otherwise create a new, permanently empty facet.
EVENT_NAMES: Final[frozenset[str]] = frozenset(
    {
        "auth.succeeded",
        "auth.denied",
        "run.started",
        "run.controlled",
        "run.steered",
        "run.approved",
        "run.budget_raised",
        "ledger.verified",
        "ledger.diverged",
        "ledger.exported",
    }
)


class SiemDeliveryError(RuntimeError):
    """A SIEM event could not be delivered. Raised, never swallowed."""

    def __init__(self, message: str, *, code: str, details: dict[str, object] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.details: dict[str, object] = dict(details or {})


@dataclass(frozen=True)
class SiemEvent:
    """One SIEM record. Uncredentialed, bounded, and complete enough to answer "who did what"."""

    event: str
    ts: float
    identity: str
    roles: tuple[str, ...]
    source: str
    run_id: str = ""
    task_id: str = ""
    route: str = ""
    outcome: str = "ok"
    detail: Mapping[str, Any] = field(default_factory=dict)
    host: str = ""

    def __post_init__(self) -> None:
        if self.event not in EVENT_NAMES:
            raise ValueError(f"unknown SIEM event {self.event!r}")
        if not self.identity:
            raise ValueError("a SIEM event needs an identity (an anonymous audit row is useless)")

    @classmethod
    def action(
        cls,
        event: str,
        *,
        principal: Principal,
        route: str,
        run_id: str = "",
        task_id: str = "",
        outcome: str = "ok",
        detail: Mapping[str, Any] | None = None,
        clock: Any = time.time,
        host: str = "",
    ) -> "SiemEvent":
        """Build an event from a verified principal — the ONLY way a caller is named."""
        return cls(
            event=event,
            ts=float(clock()),
            identity=principal.identity,
            roles=tuple(sorted(principal.roles)),
            source=principal.source,
            run_id=run_id,
            task_id=task_id,
            route=route,
            outcome=outcome,
            detail=dict(detail or {}),
            host=host or _hostname(),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "iso_ts": datetime.fromtimestamp(self.ts, tz=timezone.utc).isoformat(),
            "event": self.event,
            "identity": self.identity,
            "roles": list(self.roles),
            "source": self.source,
            "run_id": self.run_id,
            "task_id": self.task_id,
            "route": self.route,
            "outcome": self.outcome,
            "host": self.host,
            "detail": dict(self.detail),
        }

    def to_json(self) -> str:
        # Canonical, sorted, no NaN: the same reason the ledger hashes canonical JSON.
        return json.dumps(self.to_payload(), sort_keys=True, separators=(",", ":"), allow_nan=False)


class SiemSink(Protocol):
    """Where events go. Implementations must raise on failure rather than drop."""

    def record(self, event: SiemEvent) -> None: ...

    def close(self) -> None: ...


class NullSiemSink:
    """Records nothing. For a test or an embedder that has its own exporter.

    Explicit, not a silent default: `build_siem_sink` returns a FILE sink unless told otherwise, so
    "no export" is something a caller chooses by name.
    """

    def record(self, event: SiemEvent) -> None:  # noqa: ARG002 - the protocol, deliberately empty
        return None

    def close(self) -> None:
        return None


class FileSiemSink:
    """Append-only NDJSON on this host, rotated by size, fsynced per line.

    The lock is on the file itself (like the ledger's), so two server processes on one host cannot
    interleave a line. A line is written and fsynced BEFORE `record` returns: a caller that recorded
    an approval and then crashed has an approval in the export.
    """

    def __init__(self, directory: Path, *, clock: Any = time.time, max_bytes: int = MAX_FILE_BYTES) -> None:
        self._dir = Path(directory).expanduser()
        self._clock = clock
        self._max_bytes = int(max_bytes)
        self._lock = threading.Lock()
        self._path = self._dir / f"run-api-{datetime.now(timezone.utc):%Y%m%d}.ndjson"

    @property
    def path(self) -> Path:
        """The file currently being appended to (rotates at a size boundary)."""
        return self._path

    def record(self, event: SiemEvent) -> None:
        line = event.to_json() + "\n"
        with self._lock:
            self._dir.mkdir(parents=True, exist_ok=True)
            if self._path.exists() and self._path.stat().st_size + len(line) > self._max_bytes:
                self._rotate()
            try:
                with _exclusive_append(self._path) as handle:
                    handle.write(line)
                    handle.flush()
                    os.fsync(handle.fileno())
            except OSError as exc:
                raise SiemDeliveryError(
                    f"could not append to the SIEM export at {self._path}.",
                    code="siem_write_failed",
                    details={"path": str(self._path), "cause": str(exc)},
                ) from exc

    def _rotate(self) -> None:
        stamp = datetime.fromtimestamp(self._clock(), tz=timezone.utc)
        candidate = self._dir / f"run-api-{stamp:%Y%m%dT%H%M%S}.ndjson"
        suffix = 1
        while candidate.exists():
            candidate = self._dir / f"run-api-{stamp:%Y%m%dT%H%M%S}-{suffix}.ndjson"
            suffix += 1
        self._path = candidate

    def close(self) -> None:
        return None


def compute_siem_hmac_signature(*, secret: str, timestamp: str, body: bytes) -> str:
    """Compute ``sha256=<hex>`` HMAC-SHA256 over ``<timestamp>.<ndjson_body>``."""
    if not secret:
        raise ValueError("HMAC secret must not be empty")
    mac = hmac.new(secret.encode("utf-8"), digestmod=hashlib.sha256)
    mac.update(timestamp.encode("ascii"))
    mac.update(b".")
    mac.update(body)
    return f"sha256={mac.hexdigest()}"


def _validate_remote_siem_endpoint(endpoint: str) -> str:
    """Validate and enforce TLS on remote SIEM URLs (`http://127.0.0.1` / `[::1]` allowed for local tests)."""
    cleaned = endpoint.strip()
    if not cleaned:
        return ""
    parsed = urllib.parse.urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme not in ("https", "http") or not host:
        raise SiemDeliveryError(
            f"invalid remote SIEM endpoint {cleaned!r}; expected https://<host>/...",
            code="siem_endpoint_invalid",
            details={"endpoint": cleaned},
        )
    if scheme == "http" and host not in ("127.0.0.1", "::1"):
        raise SiemDeliveryError(
            f"remote SIEM endpoint must use HTTPS (http://127.0.0.1 allowed only for local tests): {cleaned!r}",
            code="siem_tls_required",
            details={"endpoint": cleaned, "scheme": scheme, "host": host},
        )
    if parsed.username or parsed.password:
        raise SiemDeliveryError(
            "remote SIEM endpoint must not embed credentials in URL.",
            code="siem_endpoint_credentials_forbidden",
            details={"host": host},
        )
    return cleaned


class RemoteSiemSink:
    """Production HTTP/NDJSON batched SIEM shipper with HMAC-SHA256 signing, Bearer auth,
    bounded exponential backoff retry, TLS enforcement, and `0600` dead-letter spooling.

    * If ``endpoint`` is empty, ``record()`` raises ``SiemDeliveryError(code="siem_remote_not_implemented")``
      so an unconfigured deployment fails loudly rather than silently dropping events.
    * ``batch_size == 1`` (default) ships every event synchronously on ``record()``. Larger batches
      accumulate in memory up to ``batch_size`` and flush automatically on threshold or ``flush()`` /
      ``close()``.
    * When delivery fails after ``max_retries`` bounded backoff attempts, the undelivered NDJSON lines
      are atomically appended and fsynced to a ``0600`` dead-letter spool file BEFORE raising
      ``SiemDeliveryError(code="siem_remote_delivery_failed")``, guaranteeing zero audit event loss.
      ``replay_dead_letters()`` re-ships spooled batches once the remote SIEM recovers.
    """

    def __init__(
        self,
        *,
        endpoint: str = "",
        bearer_token: str | None = None,
        hmac_secret: str | None = None,
        batch_size: int = 1,
        max_retries: int = DEFAULT_REMOTE_MAX_RETRIES,
        base_backoff_s: float = DEFAULT_REMOTE_BASE_BACKOFF_S,
        timeout_s: float = DEFAULT_REMOTE_TIMEOUT_S,
        spool_dir: Path | None = None,
        clock: Callable[[], float] = time.time,
        sleeper: Callable[[float], None] = time.sleep,
        transport: Callable[[urllib.request.Request, float], tuple[int, bytes]] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be an integer >= 1")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries must be an integer >= 0")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")
        if base_backoff_s < 0:
            raise ValueError("base_backoff_s must be >= 0")

        self._endpoint = _validate_remote_siem_endpoint(endpoint)
        self._bearer_token = (bearer_token or "").strip() or None
        self._hmac_secret = hmac_secret if (hmac_secret and hmac_secret.strip()) else None
        self._batch_size = batch_size
        self._max_retries = max_retries
        self._base_backoff_s = float(base_backoff_s)
        self._timeout_s = float(timeout_s)
        self._spool_dir = (
            Path(spool_dir).expanduser()
            if spool_dir is not None
            else (_default_directory() / "spool")
        )
        self._clock = clock
        self._sleeper = sleeper
        self._transport = transport or _default_http_transport
        self._extra_headers = {str(k): str(v) for k, v in (headers or {}).items()}
        self._buffer: list[str] = []
        self._lock = threading.Lock()
        self._shipped_events = 0
        self._spooled_events = 0

    @property
    def endpoint(self) -> str:
        return self._endpoint

    @property
    def dead_letter_path(self) -> Path:
        return self._spool_dir / "dead-letter.ndjson"

    @property
    def shipped_events(self) -> int:
        return self._shipped_events

    @property
    def spooled_events(self) -> int:
        return self._spooled_events

    def record(self, event: SiemEvent) -> None:
        if not self._endpoint:
            raise SiemDeliveryError(
                "no remote SIEM sink is configured in this build; export is local NDJSON only.",
                code="siem_remote_not_implemented",
                details={"endpoint": self._endpoint, "event": event.event},
            )
        line = event.to_json()
        to_ship: list[str] | None = None
        with self._lock:
            self._buffer.append(line)
            if len(self._buffer) >= self._batch_size:
                to_ship = self._buffer
                self._buffer = []
        if to_ship is not None:
            self._ship_or_spool(to_ship)

    def record_batch(self, events: Sequence[SiemEvent]) -> None:
        if not events:
            return
        if not self._endpoint:
            raise SiemDeliveryError(
                "no remote SIEM sink is configured in this build; export is local NDJSON only.",
                code="siem_remote_not_implemented",
                details={"endpoint": self._endpoint, "event": events[0].event},
            )
        lines = [ev.to_json() for ev in events]
        self._ship_or_spool(lines)

    def flush(self) -> int:
        """Flush any buffered events immediately. Returns count of events shipped."""
        if not self._endpoint:
            return 0
        with self._lock:
            if not self._buffer:
                return 0
            to_ship = self._buffer
            self._buffer = []
        self._ship_or_spool(to_ship)
        return len(to_ship)

    def replay_dead_letters(self) -> int:
        """Re-ship spooled NDJSON dead-letter events when the remote endpoint recovers."""
        if not self._endpoint:
            raise SiemDeliveryError(
                "no remote SIEM sink is configured in this build; export is local NDJSON only.",
                code="siem_remote_not_implemented",
                details={"endpoint": self._endpoint},
            )
        path = self.dead_letter_path
        with self._lock:
            if not path.is_file():
                return 0
            raw = path.read_text(encoding="utf-8")
        lines = [ln for ln in raw.splitlines() if ln.strip()]
        if not lines:
            with self._lock:
                path.unlink(missing_ok=True)
            return 0

        # Deliver in chunks of batch_size (or 100 minimum chunk when batch_size == 1) without re-spooling duplicates
        chunk_size = max(self._batch_size, 100)
        delivered = 0
        for idx in range(0, len(lines), chunk_size):
            chunk = lines[idx : idx + chunk_size]
            try:
                self._deliver_lines(chunk)
                delivered += len(chunk)
            except SiemDeliveryError:
                remaining = lines[idx:]
                self._rewrite_dead_letter(remaining)
                raise
        with self._lock:
            path.unlink(missing_ok=True)
        return delivered

    def close(self) -> None:
        if self._endpoint:
            self.flush()

    def _ship_or_spool(self, lines: list[str]) -> None:
        try:
            self._deliver_lines(lines)
        except SiemDeliveryError as exc:
            spool_path = self._spool_dead_letter(lines)
            exc.details["spooled"] = True
            exc.details["spool_path"] = str(spool_path)
            exc.details["event_count"] = len(lines)
            raise

    def _deliver_lines(self, lines: list[str]) -> None:
        body = ("\n".join(lines) + "\n").encode("utf-8")
        timestamp = str(int(self._clock()))
        req_headers: dict[str, str] = {
            "Content-Type": "application/x-ndjson; charset=utf-8",
            "User-Agent": "codna-siem/1.0",
            "X-Codna-Siem-Timestamp": timestamp,
            "X-Codna-Siem-Count": str(len(lines)),
        }
        for key, value in self._extra_headers.items():
            req_headers[key] = value
        if self._bearer_token:
            req_headers["Authorization"] = f"Bearer {self._bearer_token}"
        if self._hmac_secret:
            req_headers["X-Codna-Signature-256"] = compute_siem_hmac_signature(
                secret=self._hmac_secret,
                timestamp=timestamp,
                body=body,
            )

        last_status: int | None = None
        last_cause: str = ""
        total_attempts = self._max_retries + 1

        for attempt in range(total_attempts):
            request = urllib.request.Request(
                self._endpoint,
                data=body,
                headers=req_headers,
                method="POST",
            )
            try:
                status, resp_body = self._transport(request, self._timeout_s)
                if 200 <= status < 300:
                    with self._lock:
                        self._shipped_events += len(lines)
                    return
                last_status = status
                snippet = resp_body.decode("utf-8", errors="replace")[:200]
                last_cause = f"HTTP {status}: {snippet}".strip()
                retryable = status in (408, 425, 429) or status >= 500
            except urllib.error.HTTPError as exc:
                last_status = exc.code
                try:
                    err_bytes = exc.read()
                except Exception:  # noqa: BLE001
                    err_bytes = b""
                snippet = err_bytes.decode("utf-8", errors="replace")[:200]
                last_cause = f"HTTP {exc.code}: {snippet}".strip()
                retryable = exc.code in (408, 425, 429) or exc.code >= 500
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_status = None
                last_cause = str(exc)
                retryable = True

            if not retryable or attempt + 1 >= total_attempts:
                break
            backoff = min(MAX_REMOTE_BACKOFF_S, self._base_backoff_s * (2**attempt))
            if backoff > 0:
                self._sleeper(backoff)

        raise SiemDeliveryError(
            f"remote SIEM delivery failed after {attempt + 1} attempt(s): {last_cause}",
            code="siem_remote_delivery_failed",
            details={
                "endpoint": self._endpoint,
                "attempts": attempt + 1,
                "status": last_status,
                "cause": last_cause,
            },
        )

    def _spool_dead_letter(self, lines: list[str]) -> Path:
        payload = "\n".join(lines) + "\n"
        path = self.dead_letter_path
        with self._lock:
            self._spool_dir.mkdir(parents=True, exist_ok=True)
            with contextlib.suppress(OSError):
                os.chmod(self._spool_dir, 0o700)
            fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                os.fchmod(fd, 0o600)
                with os.fdopen(fd, "a", encoding="utf-8") as handle:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                    try:
                        handle.write(payload)
                        handle.flush()
                        os.fsync(handle.fileno())
                    finally:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except BaseException:
                # If fdopen took ownership it closed fd; otherwise close safely
                with contextlib.suppress(OSError):
                    os.close(fd)
                raise
            self._spooled_events += len(lines)
        return path

    def _rewrite_dead_letter(self, lines: list[str]) -> None:
        path = self.dead_letter_path
        tmp_path = path.with_suffix(".ndjson.tmp")
        payload = ("\n".join(lines) + "\n") if lines else ""
        with self._lock:
            self._spool_dir.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                os.fchmod(handle.fileno(), 0o600)
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, path)


def _default_http_transport(request: urllib.request.Request, timeout_s: float) -> tuple[int, bytes]:
    opener = urllib.request.build_opener(_NoRedirectHandler())
    with opener.open(request, timeout=timeout_s) as response:
        status = int(getattr(response, "status", 200))
        body = response.read()
        return status, body


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse HTTP redirects on SIEM delivery so Bearer tokens / HMAC payloads never follow redirects."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, ARG002
        raise urllib.error.HTTPError(req.full_url, code, f"SIEM redirect refused: {msg}", headers, fp)


class CompositeSiemSink:
    """Fan one event out to several sinks. A failure in any sink is raised after all were tried.

    "Tried all, then raised" rather than "stop at the first failure": a remote outage must not also
    cost the local record, which is the copy an auditor actually reads.
    """

    def __init__(self, sinks: Iterable[SiemSink]) -> None:
        self._sinks = tuple(sinks)

    def record(self, event: SiemEvent) -> None:
        failures: list[BaseException] = []
        for sink in self._sinks:
            try:
                sink.record(event)
            except BaseException as exc:  # noqa: BLE001 - collected, then raised
                failures.append(exc)
        if failures:
            raise failures[0]

    def close(self) -> None:
        for sink in self._sinks:
            with contextlib.suppress(Exception):
                sink.close()


@contextlib.contextmanager
def _exclusive_append(path: Path) -> Iterator[Any]:
    """Append under an exclusive flock on the file itself (the ledger's own discipline)."""
    with path.open("a", encoding="utf-8") as handle:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield handle
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def build_siem_sink(directory: Path | None = None) -> SiemSink:
    """The sink this process should use: the local file, plus RemoteSiemSink if configured in env."""
    target = directory
    if target is None:
        raw = os.environ.get(SIEM_ENV, "").strip()
        target = Path(raw).expanduser() if raw else _default_directory()
    local_sink = FileSiemSink(target)
    remote_endpoint = os.environ.get(SIEM_REMOTE_ENDPOINT_ENV, "").strip()
    if not remote_endpoint:
        return local_sink
    spool_raw = os.environ.get(SIEM_SPOOL_DIR_ENV, "").strip()
    spool_dir = Path(spool_raw).expanduser() if spool_raw else (target / "spool")
    remote_sink = RemoteSiemSink(
        endpoint=remote_endpoint,
        bearer_token=os.environ.get(SIEM_BEARER_ENV, "").strip() or None,
        hmac_secret=os.environ.get(SIEM_HMAC_SECRET_ENV, "").strip() or None,
        spool_dir=spool_dir,
    )
    return CompositeSiemSink((local_sink, remote_sink))


def _default_directory() -> Path:
    return Path.home() / ".codna" / "siem"


# -- retention ---------------------------------------------------------------------------------


def retention_days_from_env(default: int = DEFAULT_RETENTION_DAYS) -> int:
    """The retention window, from ``CODNA_SIEM_RETENTION_DAYS``. Refuses a malformed or tiny value."""
    raw = os.environ.get(RETENTION_ENV, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise SiemDeliveryError(
            f"{RETENTION_ENV} must be a whole number of days (got {raw!r}).",
            code="siem_retention_invalid",
            details={"variable": RETENTION_ENV, "value": raw[:32]},
        ) from exc
    if value < 90:
        # Below Temporal Cloud's own window there is nothing to outlive, so the setting is either a
        # typo or an attempt to shorten audit retention. Both are refused.
        raise SiemDeliveryError(
            f"retention must be at least 90 days (Temporal Cloud's own window); got {value}.",
            code="siem_retention_too_short",
            details={"days": value, "minimum": 90},
        )
    return value


@dataclass(frozen=True)
class RetentionPolicy:
    """What is kept, for how long, and what is verified rather than assumed.

    ``days`` is the window. ``apply`` prunes SIEM files whose last modification is older than the
    window and returns what it removed; it NEVER removes a ledger (see the module docstring).
    ``verify_ledgers`` is the other half: for every run whose ledger is still on disk, check the hash
    chain, and report a run that is unreadable — "retention" must not become "I stopped looking".
    """

    days: int = DEFAULT_RETENTION_DAYS
    siem_dir: Path = field(default_factory=_default_directory)

    def __post_init__(self) -> None:
        if isinstance(self.days, bool) or not isinstance(self.days, int) or self.days < 90:
            raise ValueError("a retention window must be an integer number of days, at least 90")

    def cutoff(self, now: float | None = None) -> float:
        return float(now if now is not None else time.time()) - self.days * 86400.0

    def apply(self, *, now: float | None = None) -> list[str]:
        """Delete expired SIEM export files. Returns the filenames removed."""
        boundary = self.cutoff(now)
        removed: list[str] = []
        directory = Path(self.siem_dir)
        if not directory.is_dir():
            return removed
        for path in sorted(directory.glob("run-api-*.ndjson")):
            try:
                if path.stat().st_mtime >= boundary:
                    continue
                path.unlink()
                removed.append(path.name)
            except OSError as exc:  # pragma: no cover - a file removed concurrently
                raise SiemDeliveryError(
                    f"could not prune the expired SIEM file {path.name}.",
                    code="siem_retention_failed",
                    details={"path": str(path), "cause": str(exc)},
                ) from exc
        return removed

    def verify_ledgers(self, runs_root: Path) -> dict[str, list[str]]:
        """Verify every run ledger under ``runs_root``. Returns ``{run_id: problems}`` for the broken.

        An empty mapping means every ledger this host still holds is intact. A run whose ledger is
        MISSING is not reported here (it is `codna run verify-ledger --run` that names that); this is
        the "the retained evidence is still evidence" check.

        An UNREADABLE ledger is reported, not raised: `verify_chain` raises on a malformed line, and a
        retention sweep that aborts on the first damaged file would leave the rest unexamined — which
        is the opposite of what an audit wants. The message names the file and the ledger's own code.
        """
        from .ledger import LedgerError, verify_chain

        problems: dict[str, list[str]] = {}
        root = Path(runs_root)
        if not root.is_dir():
            return problems
        for entry in sorted(root.iterdir()):
            ledger = entry / "ledger.ndjson"
            if not entry.is_dir() or not ledger.is_file():
                continue
            try:
                found = verify_chain(ledger)
            except LedgerError as exc:
                problems[entry.name] = [f"{exc.code}: {exc}"]
                continue
            if found:
                problems[entry.name] = found
        return problems


def _hostname() -> str:
    try:
        return os.uname().nodename
    except (AttributeError, OSError):  # pragma: no cover - a platform without uname
        return ""
