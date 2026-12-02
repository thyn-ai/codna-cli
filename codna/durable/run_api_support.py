"""Primitives the Run API is built from: its error type, its token, its SSE framing, its inputs.

Split out of `run_api.py` for the repository's 1000-line ceiling (`tests/test_modularity.py`), on
the seam that already exists elsewhere in this package (`contract_primitives.py`,
`activity_support.py`): the things whose CORRECTNESS is independent of HTTP live here, and the
transport lives in `run_api.py`. A reviewer asking "is the token really 0600 and compared in
constant time?" or "is this frame byte-identical to the sidecar's?" reads one file.

**The SSE constants are copies, not choices.** `agent-core/vendor/cline/algenta/server/http.ts`
(``streamSessionEventsLive``) is the framing the IDE's `streamClient.ts` parser has been proven
against, so the header set, the frame template and the heartbeat template are transcribed from it
verbatim. `tests/durable/test_run_api.py` asserts each one equals the literal in that TypeScript
file: a "reasonable" SSE stream is not the acceptance criterion — THIS shape is.

**Validation never coerces.** An external caller's JSON is untrusted data: ``True`` is not the
integer 1, ``"4.5"`` is not a number, and an unexpected field is an ERROR rather than something
quietly dropped (a caller whose field was ignored believes it took effect). Every refusal carries a
stable ``code`` and an HTTP status, and the body is the repository's documented
``{"error": {code, message, details}}`` shape.
"""
from __future__ import annotations

import json
import os
import secrets
import stat
import time
from dataclasses import dataclass, field
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Mapping

from .config import DurableConfigError, validate_run_id
from .ledger import LedgerError, LedgerRecord
from . import repo_validation
from ..runtime.processes import ensure_directories

if TYPE_CHECKING:  # pragma: no cover - typing only; `config` reaches httpx, which a leaf must not
    from .config import DurableConfig

__all__ = [
    "ACTIVITY_TURN_TIMEOUT_S",
    "DEFAULT_HEARTBEAT_S",
    "DEFAULT_HOST",
    "DEFAULT_LIST_LIMIT",
    "DEFAULT_MAX_STREAMS",
    "DEFAULT_POLL_INTERVAL_S",
    "DEFAULT_PORT",
    "DEFAULT_REQUEST_TIMEOUT_S",
    "DEFAULT_WRITE_TIMEOUT_S",
    "LOOPBACK_HOSTS",
    "MAX_BODY_BYTES",
    "MAX_IDENTITY_CHARS",
    "MAX_LIST_LIMIT",
    "MUTATION_ROUTES",
    "RunApiError",
    "RunApiSettings",
    "SSE_EVENT_TEMPLATE",
    "SSE_HEADERS",
    "SSE_HEARTBEAT_TEMPLATE",
    "TERMINAL_EVENT",
    "TERMINAL_EVENT_TYPES",
    "TOKEN_FILENAME",
    "TURN_ABORTED_EVENT_TYPES",
    "TURN_COMPLETED_EVENT",
    "TURN_FAILED_EVENT_TYPES",
    "TURN_TERMINAL_EVENT_TYPES",
    "TURN_VERDICT_EVENT_TYPES",
    "INERT_EVENT_TYPES",
    "LEDGER_OUTCOMES",
    "NOTIFICATION_KIND_TASK_FINISHED",
    "STALLED_AFTER_S",
    "LedgerTail",
    "constant_time_token_equals",
    "event_frame_payload",
    "event_type_of",
    "last_seq_of",
    "ledger_problems",
    "ledger_verdict",
    "load_or_create_token",
    "optional_positive_int",
    "optional_positive_number",
    "optional_string_list",
    "outcome_of",
    "outcome_of_turn_terminal",
    "parse_bearer",
    "reject_unknown_fields",
    "require_identity",
    "require_positive_number",
    "require_string_list",
    "require_task_id",
    "run_outcome_of_task_outcome",
    "terminal_verdict",
    "validated_run_id",
]

DEFAULT_HOST: Final = "127.0.0.1"
# A fixed default port so the IDE can be configured once. `--port 0` asks the OS for an ephemeral
# one, which is what the tests and any second server on one host need.
DEFAULT_PORT: Final = 8790
TOKEN_FILENAME: Final = "run-api.token"

# `localhost` is accepted as a spelling of loopback; anything else is refused outright. A hostname
# that HAPPENS to resolve to 127.0.0.1 today (or an empty string, meaning INADDR_ANY) is not enough:
# the bind must be loopback by construction, not by DNS resolution at start time.
LOOPBACK_HOSTS: Final[frozenset[str]] = frozenset({"127.0.0.1", "::1", "localhost"})

# One megabyte is far more than a run spec needs and far less than a client can make the server
# buffer. The sidecar's cap is 8 MiB because it carries chat payloads; this surface carries specs.
MAX_BODY_BYTES: Final = 1 * 1024 * 1024

# Every mutating route. Declared once so the router, the tests and the docs cannot disagree about
# how many there are or what they are called.
MUTATION_ROUTES: Final[frozenset[str]] = frozenset(
    {"steer", "approve", "pause", "resume", "budget", "cancel"}
)

DEFAULT_HEARTBEAT_S: Final = 15.0
DEFAULT_POLL_INTERVAL_S: Final = 0.25
# How many concurrent SSE streams a server will serve before answering 503. RAISED FROM 8 for a product reason:
# several conversations in one window are normal now and each holds a stream, so 8 was reachable by ordinary use.
# Measured cost per stream: one thread and ~0.1 MB RSS (`ThreadingHTTPServer` holds a thread per stream and
# allocates nothing else per stream), so 16 is ~1.6 MB — and still a HARD bound: past it a stream is a 503.
# Reported by the capability document as `max_streams` (see `run_api.capabilities_payload_for`), so a client reads
# the number instead of assuming it.
DEFAULT_MAX_STREAMS: Final = 16
DEFAULT_REQUEST_TIMEOUT_S: Final = 30.0
DEFAULT_WRITE_TIMEOUT_S: Final = 10.0
DEFAULT_LIST_LIMIT: Final = 50
MAX_LIST_LIMIT: Final = 500
MAX_IDENTITY_CHARS: Final = 320
MAX_TASK_ID_CHARS: Final = 128


# -- SSE framing, transcribed from server/http.ts:44-158 ----------------------------------------
#
# The four headers `streamSessionEventsLive` writes, in its order. `x-accel-buffering: no` is not
# decoration: without it a proxy buffers the stream and the client sees nothing until it ends.
SSE_HEADERS: Final[tuple[tuple[str, str], ...]] = (
    ("content-type", "text/event-stream"),
    ("cache-control", "no-cache"),
    ("connection", "keep-alive"),
    ("x-accel-buffering", "no"),
)
# One data frame: `id:` (so an EventSource can resume), `event:` (always session_event, the name the
# IDE's parser ignores), then the JSON. The blank line ends the frame.
SSE_EVENT_TEMPLATE: Final = "id: {event_index}\nevent: session_event\ndata: {data}\n\n"
# Keepalive: an SSE COMMENT (a line starting with `:`), which every SSE parser drops and which keeps
# a read timeout from firing on an idle run.
SSE_HEARTBEAT_TEMPLATE: Final = ": heartbeat {now_ms}\n\n"

# The event that ends a run's stream. Exactly one terminal ends the stream, and one already in the
# backlog ends the replay — the rule `streamSessionEventsLive` applies to a turn's terminal.
# `run.finished` is the run's own final notification (`RunWorkflow.run` emits it before returning).
TERMINAL_EVENT: Final = "run.finished"
TERMINAL_EVENT_TYPES: Final[frozenset[str]] = frozenset({TERMINAL_EVENT})

# -- the ledger as the event source ---------------------------------------------------------------
#
# The TAIL-of-the-file readers — how a run ended, whether it is over, whether it is quiet, the frame a
# record serialises to — live in `run_verdict`: they are a question about a ledger, not about HTTP, and
# this module's other concern is the transport. Re-exported here so every caller keeps one import site
# (the same rule `run_repo`'s `repo_dir_of` follows), and so the two readers a route needs — head and
# tail — are named in one place.
from .run_verdict import (  # noqa: E402 - re-export, after the leaf imports it depends on
    ACTIVITY_TURN_TIMEOUT_S,
    INERT_EVENT_TYPES,
    LEDGER_OUTCOMES,
    NOTIFICATION_KIND_TASK_FINISHED,
    STALLED_AFTER_S,
    TURN_ABORTED_EVENT_TYPES,
    TURN_COMPLETED_EVENT,
    TURN_FAILED_EVENT_TYPES,
    TURN_TERMINAL_EVENT_TYPES,
    TURN_VERDICT_EVENT_TYPES,
    event_frame_payload,
    event_type_of,
    last_seq_of,
    ledger_problems,
    ledger_verdict,
    outcome_of,
    outcome_of_turn_terminal,
    run_outcome_of_task_outcome,
    terminal_verdict,
)

# -- the token ---------------------------------------------------------------------------------


class RunApiError(RuntimeError):
    """A request that cannot be served: an HTTP status plus a stable, machine-readable ``code``.

    The body is the repository's documented error shape, so a caller parses a Run API failure the
    same way it parses the CLI's — one error contract, two transports.
    """

    def __init__(
        self,
        message: str,
        *,
        code: str,
        status: int = 400,
        details: dict[str, object] | None = None,
        hint: str = "",
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status = int(status)
        self.details: dict[str, object] = dict(details or {})
        self.hint = hint

    def as_body(self) -> dict[str, object]:
        error: dict[str, object] = {
            "code": self.code,
            "message": str(self),
            "details": self.details,
        }
        if self.hint:
            error["hint"] = self.hint
        return {"error": error}


class ClientGone(Exception):
    """The peer closed the connection mid-response. Not an error; never logged as one."""


def load_or_create_token(path: Path) -> str:
    """Return the bearer token at ``path``, creating it 0600 the first time.

    Created with ``O_EXCL`` plus an explicit ``fchmod`` so the mode is 0600 regardless of the
    process umask: a token another local user can read is not a bearer token. An EXISTING file is
    restricted to 0600 as well (an operator's ``cp`` or ``install`` can widen it) and the result is
    VERIFIED — unable to secure it is a hard error, never a warning.

    Two servers on one host share one token: that is what lets the IDE hold a single credential.
    """
    target = Path(path).expanduser()
    ensure_directories(target.parent)
    if target.exists():
        _restrict_token_mode(target)
        return _read_token(target)
    token = secrets.token_urlsafe(48)
    try:
        descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        _restrict_token_mode(target)
        return _read_token(target)
    try:
        os.fchmod(descriptor, 0o600)
        os.write(descriptor, (token + "\n").encode("utf-8"))
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return token


def _read_token(path: Path) -> str:
    try:
        value = path.read_text(encoding="utf-8").strip()
    except OSError as exc:  # pragma: no cover - an unreadable file on a working disk
        raise RunApiError(
            f"cannot read the run API token at {path}.",
            code="run_api_token_unreadable",
            status=HTTPStatus.INTERNAL_SERVER_ERROR,
            details={"path": str(path), "cause": str(exc)},
        ) from exc
    if not value:
        raise RunApiError(
            f"the run API token at {path} is empty; delete it and restart to generate a new one.",
            code="run_api_token_empty",
            status=HTTPStatus.INTERNAL_SERVER_ERROR,
            details={"path": str(path)},
        )
    return value


def _restrict_token_mode(path: Path) -> None:
    """Force 0600 and verify it. A wider mode is a local credential leak, not a preference."""
    mode = stat.S_IMODE(os.stat(path).st_mode)
    if not mode & 0o077:
        return
    try:
        os.chmod(path, 0o600)
    except OSError as exc:  # pragma: no cover - a foreign-owned file
        raise RunApiError(
            f"the run API token at {path} is mode {mode:04o} and cannot be restricted.",
            code="run_api_token_insecure",
            status=HTTPStatus.INTERNAL_SERVER_ERROR,
            details={"path": str(path), "mode": f"{mode:04o}", "cause": str(exc)},
            hint=f"chmod 600 {path}",
        ) from exc
    restricted = stat.S_IMODE(os.stat(path).st_mode)
    if restricted & 0o077:
        raise RunApiError(
            f"the run API token at {path} is still mode {restricted:04o}.",
            code="run_api_token_insecure",
            status=HTTPStatus.INTERNAL_SERVER_ERROR,
            details={"path": str(path), "mode": f"{restricted:04o}"},
            hint=f"chmod 600 {path}",
        )


def parse_bearer(header: str | None) -> str | None:
    """The token from ``Authorization: Bearer <token>``, or None.

    The scheme is matched case-insensitively (RFC 7235 does not require lowercase) and a header with
    a different scheme is "absent" — an unauthenticated caller must not learn how its header parsed.
    """
    if not header:
        return None
    scheme, separator, value = header.partition(" ")
    if not separator or scheme.strip().lower() != "bearer":
        return None
    token = value.strip()
    return token or None


def constant_time_token_equals(expected: str, provided: str) -> bool:
    """Compare two tokens with ``hmac.compare_digest``, never ``==``.

    Encoded to bytes first: ``compare_digest`` accepts ``str`` only when both are ASCII, so a
    non-ASCII header would raise instead of failing closed.
    """
    import hmac

    return hmac.compare_digest(expected.encode("utf-8"), provided.encode("utf-8"))


# -- settings ----------------------------------------------------------------------------------


# The spelling lives in `repo_validation`, beside the refusal that tells a reader which variable widens the
# boundary; re-exported here so the settings layer and every caller keep one import site.
ALLOWED_REPO_ROOTS_ENV: Final = repo_validation.ALLOWED_REPO_ROOTS_ENV


def allowed_repo_roots_from_env(env: Mapping[str, str] | None = None) -> tuple[Path, ...]:
    """Operator-approved local workspace roots, defaulting to the server's current repository."""
    source = os.environ if env is None else env
    raw = (source.get(ALLOWED_REPO_ROOTS_ENV) or "").strip()
    if not raw:
        return (Path.cwd(),)
    roots = tuple(Path(part.strip()).expanduser().resolve() for part in raw.split(os.pathsep) if part.strip())
    return roots or (Path.cwd(),)


@dataclass(frozen=True)
class RunApiSettings:
    """Everything the server's behaviour depends on, validated at construction.

    Frozen and fully validated so a bad value fails where it is configured rather than on whichever
    request happens to reach the code that uses it. ``host`` is validated here, which is what makes
    "loopback only" a property of the type rather than a check somebody can forget.
    """

    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    token_path: Path = Path.home() / ".codna" / TOKEN_FILENAME
    heartbeat_s: float = DEFAULT_HEARTBEAT_S
    poll_interval_s: float = DEFAULT_POLL_INTERVAL_S
    max_streams: int = DEFAULT_MAX_STREAMS
    max_body_bytes: int = MAX_BODY_BYTES
    request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S
    write_timeout_s: float = DEFAULT_WRITE_TIMEOUT_S
    allowed_repo_roots: tuple[Path, ...] = field(default_factory=lambda: (Path.cwd(),))
    sidecar_token: Any = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.host not in LOOPBACK_HOSTS:
            raise RunApiError(
                f"the run API binds loopback only; refusing host {self.host!r}.",
                code="run_api_bind_not_loopback",
                status=HTTPStatus.BAD_REQUEST,
                details={"host": self.host, "allowed": sorted(LOOPBACK_HOSTS)},
                hint="this surface carries a local bearer token; put a proxy in front of it",
            )
        if isinstance(self.port, bool) or not isinstance(self.port, int) or not 0 <= self.port <= 65535:
            raise RunApiError(
                f"port must be 0..65535 (got {self.port!r}).",
                code="run_api_port_invalid",
                status=HTTPStatus.BAD_REQUEST,
                details={"port": repr(self.port)},
            )
        for name, value in (
            ("heartbeat_s", self.heartbeat_s),
            ("poll_interval_s", self.poll_interval_s),
            ("request_timeout_s", self.request_timeout_s),
            ("write_timeout_s", self.write_timeout_s),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
                raise RunApiError(
                    f"{name} must be a positive number (got {value!r}).",
                    code="run_api_settings_invalid",
                    status=HTTPStatus.BAD_REQUEST,
                    details={"field": name, "value": repr(value)},
                )
        for name, value in (
            ("max_streams", self.max_streams),
            ("max_body_bytes", self.max_body_bytes),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise RunApiError(
                    f"{name} must be a positive integer (got {value!r}).",
                    code="run_api_settings_invalid",
                    status=HTTPStatus.BAD_REQUEST,
                    details={"field": name, "value": repr(value)},
                )
        if not self.allowed_repo_roots or any(not root.is_absolute() for root in self.allowed_repo_roots):
            raise RunApiError(
                "allowed repository roots must be absolute and non-empty.",
                code="run_api_settings_invalid",
                status=HTTPStatus.BAD_REQUEST,
                details={"field": "allowed_repo_roots"},
            )

    @classmethod
    def for_config(
        cls,
        config: DurableConfig,
        *,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        token_path: Path | None = None,
        allowed_repo_roots: tuple[Path, ...] | None = None,
        **overrides: Any,
    ) -> "RunApiSettings":
        """Defaults derived from the resolved durable config: the token lives beside the runs."""
        if "sidecar_token" not in overrides:
            overrides["sidecar_token"] = lambda: _default_sidecar_token(config)
        return cls(
            host=host,
            port=port,
            token_path=token_path or (config.paths.root / TOKEN_FILENAME),
            allowed_repo_roots=allowed_repo_roots_from_env() if allowed_repo_roots is None else allowed_repo_roots,
            **overrides,
        )


# -- request validation ------------------------------------------------------------------------
#
# Every function raises `RunApiError` with a stable code and the status that belongs to it. Nothing
# here coerces: see the module docstring.


def validated_run_id(raw: Any) -> str:
    try:
        return validate_run_id(raw)
    except DurableConfigError as exc:
        raise RunApiError(
            "run id must match ^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$.",
            code="run_api_run_id_invalid",
            status=HTTPStatus.BAD_REQUEST,
            details={"value": raw if isinstance(raw, str) else type(raw).__name__},
        ) from exc


def require_identity(body: Mapping[str, Any]) -> str:
    """Who is acting. Required on every mutation: an approval is an audit record, not a click."""
    raw = body.get("identity")
    if not isinstance(raw, str) or not raw.strip():
        raise RunApiError(
            "this route needs an identity: who is acting?",
            code="run_api_identity_required",
            status=HTTPStatus.BAD_REQUEST,
            details={"field": "identity"},
            hint="approvals and steering notes are audit records; an anonymous one is refused",
        )
    identity = raw.strip()
    if len(identity) > MAX_IDENTITY_CHARS:
        raise RunApiError(
            f"identity must be at most {MAX_IDENTITY_CHARS} characters.",
            code="run_api_identity_invalid",
            status=HTTPStatus.BAD_REQUEST,
            details={"length": len(identity), "max": MAX_IDENTITY_CHARS},
        )
    return identity


def require_task_id(body: Mapping[str, Any]) -> str:
    """The task an Update addresses. Bounded and path-free: it becomes part of a workflow id."""
    raw = body.get("task_id")
    if not isinstance(raw, str) or not raw.strip():
        raise RunApiError(
            "this route addresses a task: pass task_id (for example task-1).",
            code="run_api_task_required",
            status=HTTPStatus.BAD_REQUEST,
            details={"field": "task_id"},
        )
    value = raw.strip()
    if "/" in value or "\\" in value or ".." in value or len(value) > MAX_TASK_ID_CHARS:
        raise RunApiError(
            "task_id must not contain a path separator.",
            code="run_api_task_invalid",
            status=HTTPStatus.BAD_REQUEST,
            details={"task_id": value[:MAX_TASK_ID_CHARS]},
        )
    return value


def require_positive_number(body: Mapping[str, Any], field: str) -> float:
    raw = body.get(field)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not raw > 0:
        raise RunApiError(
            f"{field} must be a positive number.",
            code="run_api_number_invalid",
            status=HTTPStatus.BAD_REQUEST,
            details={"field": field, "value": repr(raw)},
        )
    return float(raw)


def optional_positive_number(body: Mapping[str, Any], field: str) -> float | None:
    if body.get(field) is None:
        return None
    return require_positive_number(body, field)


def optional_positive_int(body: Mapping[str, Any], field: str, *, default: int) -> int:
    """A positive integer, ``default`` when absent. ``True``/``1.5``/``"2"`` are all refused."""
    if body.get(field) is None:
        return default
    raw = body[field]
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise RunApiError(
            f"{field} must be a positive integer.",
            code="run_api_number_invalid",
            status=HTTPStatus.BAD_REQUEST,
            details={"field": field, "value": repr(raw)},
        )
    return raw


def optional_positive_int_or_none(body: Mapping[str, Any], field: str) -> int | None:
    if body.get(field) is None:
        return None
    return optional_positive_int(body, field, default=0)


def optional_bool(body: Mapping[str, Any], field: str, *, default: bool) -> bool:
    """A JSON boolean, ``default`` when absent.

    Strict on the TYPE for the same reason the numeric helpers are: ``"true"``, ``1`` and ``0`` are
    each a plausible thing for a caller to send and each one means something different from the
    boolean it looks like. A flag whose value is silently coerced is a flag whose effect cannot be
    predicted from the request, and this particular flag decides whether a run creates one full
    checkout per task — the wrong guess leaves checkouts on a user's disk.
    """
    if body.get(field) is None:
        return default
    raw = body[field]
    if not isinstance(raw, bool):
        raise RunApiError(
            f"{field} must be a boolean.",
            code="run_api_field_invalid",
            status=HTTPStatus.BAD_REQUEST,
            details={"field": field, "value": repr(raw), "type": type(raw).__name__},
        )
    return raw


def require_string_list(body: Mapping[str, Any], field: str) -> list[str]:
    if body.get(field) is None:
        raise RunApiError(
            f"{field} is required.",
            code="run_api_field_required",
            status=HTTPStatus.BAD_REQUEST,
            details={"field": field},
        )
    return _string_list(body, field)


def optional_string_list(body: Mapping[str, Any], field: str) -> list[str]:
    if body.get(field) is None:
        return []
    return _string_list(body, field)


def _string_list(body: Mapping[str, Any], field: str) -> list[str]:
    raw = body[field]
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise RunApiError(
            f"{field} must be a list of strings.",
            code="run_api_field_invalid",
            status=HTTPStatus.BAD_REQUEST,
            details={"field": field},
        )
    return list(raw)


def reject_unknown_fields(body: Mapping[str, Any], allowed: frozenset[str], *, route: str) -> None:
    """Refuse a field this route does not consume.

    Dropping it silently is worse than refusing it: the caller would believe the value took effect.
    """
    unknown = sorted(set(body) - set(allowed))
    if unknown:
        raise RunApiError(
            f"{route} does not accept {', '.join(unknown)}.",
            code="run_api_field_unknown",
            status=HTTPStatus.BAD_REQUEST,
            details={"route": route, "unknown": unknown, "allowed": sorted(allowed)},
        )


# -- query parameters --------------------------------------------------------------------------


def after_param(query: Mapping[str, list[str]]) -> int:
    """``?after=`` — the last ledger seq the caller already has. Validated, never coerced.

    A mistyped resume point silently SKIPS records, and the records it would skip are exactly the
    ones the caller has not seen. So a bad value is a 400 on every run, not only on one whose ledger
    happens to exist.
    """
    raw = query.get("after")
    if raw is None:
        return 0
    value = raw[-1].strip() if raw else ""
    if not value.isdigit():
        raise RunApiError(
            "after must be a non-negative integer (the last seq you already have).",
            code="run_api_after_invalid",
            status=HTTPStatus.BAD_REQUEST,
            details={"after": value[:32]},
        )
    return int(value)


def follow_param(query: Mapping[str, list[str]]) -> bool:
    raw = query.get("follow")
    if not raw:
        return True
    value = raw[-1].strip().lower()
    if value in ("1", "true", "yes"):
        return True
    if value in ("0", "false", "no"):
        return False
    raise RunApiError(
        "follow must be 0 or 1.",
        code="run_api_follow_invalid",
        status=HTTPStatus.BAD_REQUEST,
        details={"follow": value[:16]},
    )


def limit_param(query: Mapping[str, list[str]], *, default: int = DEFAULT_LIST_LIMIT) -> int:
    raw = query.get("limit")
    if not raw:
        return default
    value = raw[-1].strip()
    if not value.isdigit():
        raise RunApiError(
            "limit must be a positive integer.",
            code="run_api_limit_invalid",
            status=HTTPStatus.BAD_REQUEST,
            details={"limit": value[:16]},
        )
    parsed = int(value)
    if not 1 <= parsed <= MAX_LIST_LIMIT:
        raise RunApiError(
            f"limit must be 1..{MAX_LIST_LIMIT}.",
            code="run_api_limit_invalid",
            status=HTTPStatus.BAD_REQUEST,
            details={"limit": parsed, "max": MAX_LIST_LIMIT},
        )
    return parsed


# -- the ledger as the event source ------------------------------------------------------------


class LedgerTail:
    """Incremental reader of an append-only NDJSON ledger.

    Reads only bytes appended since the last poll, keeping a trailing partial line buffered. Both
    properties matter:

    * re-reading the whole file every ``poll_interval_s`` is O(n²) over a long run;
    * parsing a half-written last line would report a confident "malformed ledger" for a record that
      is merely still being written — the one failure mode a tail must not have.

    A file that shrinks (truncated or replaced) restarts from zero rather than seeking past EOF.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._offset = 0
        self._buffer = b""

    @property
    def path(self) -> Path:
        return self._path

    def poll(self) -> list[LedgerRecord]:
        try:
            size = self._path.stat().st_size
        except FileNotFoundError:
            return []
        if size < self._offset:
            self._offset = 0
            self._buffer = b""
        if size == self._offset:
            return []
        with self._path.open("rb") as handle:
            handle.seek(self._offset)
            chunk = handle.read(size - self._offset)
        self._offset += len(chunk)
        self._buffer += chunk
        *lines, self._buffer = self._buffer.split(b"\n")
        records: list[LedgerRecord] = []
        for raw in lines:
            text = raw.strip()
            if not text:
                continue
            try:
                decoded = json.loads(text.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise LedgerError(
                    "a ledger record is not valid JSON",
                    code="ledger_line_invalid",
                    details={"path": str(self._path), "error": str(exc)},
                ) from exc
            if not isinstance(decoded, dict):
                raise LedgerError(
                    "a ledger record is not an object",
                    code="ledger_line_invalid",
                    details={"path": str(self._path)},
                )
            records.append(LedgerRecord.from_payload(decoded))
        return records


def now_ms() -> int:
    """Wall-clock milliseconds for a heartbeat comment. Injectable by callers that care."""
    return int(time.time() * 1000)


def _default_sidecar_token(config: "DurableConfig") -> str | None:
    """Resolve the sidecar bearer token from worker config or local keystore."""
    try:
        from .worker import settings_from_config

        configured = settings_from_config(config).sidecar_token
        if configured:
            return configured
    except Exception:  # noqa: BLE001 - best-effort lookup
        pass
    try:
        from .. import keystore

        stored = keystore.get_key("AGENT_CORE_AUTH_TOKEN")
        if stored and stored.strip():
            return stored.strip()
    except Exception:  # noqa: BLE001 - keystore may be absent
        pass
    return None


def abort_active_run_session(
    config: "DurableConfig",
    run_id: str,
    *,
    sidecar_token: Any = None,
) -> bool:
    """Best-effort abort of any unfinished sidecar turn for ``run_id`` (`POST /v1/sessions/:id/abort`).

    Called when `POST /runs/:id/cancel` signals `stop` so an active sidecar stream halts immediately
    instead of continuing to generate tokens until the next Temporal heartbeat window. Never raises.
    """
    import logging

    log = logging.getLogger("codna.durable.run_api")
    ledger_path = config.ledger_path(run_id)
    if not ledger_path.is_file():
        return False
    try:
        from .sidecar_client import SidecarClient

        started_sessions: dict[str, str] = {}
        finished_turns: set[str] = set()
        for record in LedgerTail(ledger_path).poll():
            if record.kind == "turn.started":
                turn_id = record.payload.get("turn_id")
                session_id = record.payload.get("session_id")
                if isinstance(turn_id, str) and turn_id and isinstance(session_id, str) and session_id:
                    started_sessions[turn_id] = session_id
            elif record.kind == "turn.finished":
                turn_id = record.payload.get("turn_id")
                if isinstance(turn_id, str) and turn_id:
                    finished_turns.add(turn_id)
        active_sessions = [
            session_id
            for turn_id, session_id in started_sessions.items()
            if turn_id not in finished_turns
        ]
        if not active_sessions:
            return False
        resolved_token = sidecar_token() if callable(sidecar_token) else sidecar_token
        if not resolved_token:
            resolved_token = _default_sidecar_token(config)
        client = SidecarClient(
            config.sidecar_url,
            auth_token=str(resolved_token) if resolved_token else None,
            owner=f"codna-run-{run_id}",
            request_timeout_s=2.0,
        )
        aborted_any = False
        try:
            for session_id in dict.fromkeys(active_sessions):
                try:
                    client.abort(session_id)
                    aborted_any = True
                except Exception as exc:  # noqa: BLE001 - log and continue remaining sessions
                    log.warning(
                        "run_api.sidecar_abort_failed run_id=%s session_id=%s error=%s",
                        run_id,
                        session_id,
                        exc,
                    )
        finally:
            client.close()
        return aborted_any
    except Exception as exc:  # noqa: BLE001 - never block or fail a cancel response
        log.warning("run_api.sidecar_abort_error run_id=%s error=%s", run_id, exc)
        return False


def abort_active_run_session_async(
    config: "DurableConfig",
    run_id: str,
    *,
    sidecar_token: Any = None,
) -> None:
    """Dispatch `abort_active_run_session` on a background daemon thread so HTTP cancel returns immediately."""
    import threading

    threading.Thread(
        target=abort_active_run_session,
        args=(config, run_id),
        kwargs={"sidecar_token": sidecar_token},
        daemon=True,
    ).start()
