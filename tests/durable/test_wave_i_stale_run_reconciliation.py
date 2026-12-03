"""Tests for Wave I stale dead 'Working' run reconciliation in `run_verdict` and `GET /runs`."""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("temporalio", reason="the `durable` extra (temporalio) is not installed")

from codna.durable.config import load_durable_config  # noqa: E402
from codna.durable.identity import AUTH_MODE_TOKEN, IdentityConfig, IdentityResolver  # noqa: E402
from codna.durable.ledger import RunLedger  # noqa: E402
from codna.durable.run_api import RunApiServer  # noqa: E402
from codna.durable.run_api_backend import RunBackend, durable_capabilities, ledger_only_capabilities  # noqa: E402
from codna.durable.run_api_support import RunApiSettings  # noqa: E402
from codna.durable.run_verdict import DEAD_WORKFLOW_STALE_AFTER_S, reconciled_list_entry_verdict  # noqa: E402
from codna.durable.siem import NullSiemSink  # noqa: E402


class _StubBackend(RunBackend):
    def __init__(self, *, durable: bool = True, statuses: dict[str, dict[str, Any] | None] | None = None) -> None:
        self._durable = durable
        self.statuses: dict[str, dict[str, Any] | None] = dict(statuses or {})
        self.queried: list[str] = []

    def capabilities(self) -> Any:
        return durable_capabilities("127.0.0.1:7233") if self._durable else ledger_only_capabilities()

    def status(self, run_id: str) -> dict[str, Any] | None:
        self.queried.append(run_id)
        return self.statuses.get(run_id)

    def start_run(self, *, payload: Any, run_id: str, run_timeout_s: int) -> dict[str, Any]:
        return {"run_id": run_id}

    def update(self, run_id: str, *, task_id: str, action: str, payload: Any) -> Any:
        return {"applied": True}

    def signal(self, run_id: str, action: str) -> None:
        return None

    def close(self) -> None:
        return None


def _make_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    root = tmp_path / "runtime"
    monkeypatch.setenv("CODNA_RUNTIME_ROOT", str(root))
    env = dict(os.environ)
    env["CODNA_RUNTIME_ROOT"] = str(root)
    return load_durable_config(env=env, hostname="wave-i-test")


def test_stale_unended_ledger_with_no_temporal_workflow_reconciles_to_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _make_config(tmp_path, monkeypatch)
    run_id = "run-20261107T023135Z"
    ledger = RunLedger.for_run(config.paths, run_id)
    ledger.append("note", payload={"event": "notification", "kind": "run.started", "repo_dir": "/repo"})
    path = config.ledger_path(run_id)

    three_weeks_ago = time.time() - (21 * 24 * 3600)
    os.utime(path, (three_weeks_ago, three_weeks_ago))

    backend = _StubBackend(durable=True, statuses={})
    verdict = reconciled_list_entry_verdict(
        path,
        stat_mtime=path.stat().st_mtime,
        durable_execution=True,
        lookup_status=lambda: backend.status(run_id),
    )
    assert backend.queried == [run_id]
    assert verdict["ended"] is True
    assert verdict["outcome"] == "stopped"
    assert verdict["stalled"] is False


def test_copied_profile_recovers_record_timestamp_instead_of_showing_now_working(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulates `cp -R ~/.codna /tmp/clone` bumping `st_mtime` to `now` on a 3-week-old ledger."""
    config = _make_config(tmp_path, monkeypatch)
    run_id = "run-20261107T041200Z"
    three_weeks_ago = time.time() - (21 * 24 * 3600)
    ledger = RunLedger.for_run(config.paths, run_id, clock=lambda: three_weeks_ago)
    ledger.append("note", payload={"event": "notification", "kind": "run.started", "repo_dir": "/repo"})
    path = config.ledger_path(run_id)

    # Bump filesystem mtime to `now` as `cp -R` without `-p` does.
    now_ts = time.time()
    os.utime(path, (now_ts, now_ts))

    backend = _StubBackend(durable=True, statuses={})
    verdict = reconciled_list_entry_verdict(
        path,
        stat_mtime=path.stat().st_mtime,
        durable_execution=True,
        lookup_status=lambda: backend.status(run_id),
        now=now_ts,
    )
    assert abs(float(verdict["updated_ts"]) - three_weeks_ago) < 2.0
    assert verdict["ended"] is True
    assert verdict["outcome"] == "stopped"
    assert verdict["stalled"] is False


def test_subhour_mtime_drift_does_not_probe_early_while_historical_copy_reconciles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _make_config(tmp_path, monkeypatch)
    now_ts = time.time()
    ten_min_ago = now_ts - 600.0
    three_hours_ago = now_ts - (3 * 3600.0)

    # Sub-hour mtime drift (e.g. NFS/antivirus touch) on a live run does NOT probe early or alter updated_ts.
    live_id = "run-subhour-touch-live"
    RunLedger.for_run(config.paths, live_id, clock=lambda: ten_min_ago).append(
        "note", payload={"event": "notification", "kind": "run.started"}
    )
    live_path = config.ledger_path(live_id)
    os.utime(live_path, (now_ts, now_ts))

    # Historical >2h ledger copied via `cp -R` (`st_mtime` bumped to `now`) probes Temporal and restores record ts.
    dead_id = "run-historical-copy-dead"
    RunLedger.for_run(config.paths, dead_id, clock=lambda: three_hours_ago).append(
        "note", payload={"event": "notification", "kind": "run.started"}
    )
    dead_path = config.ledger_path(dead_id)
    os.utime(dead_path, (now_ts, now_ts))

    backend = _StubBackend(durable=True, statuses={})
    live_verdict = reconciled_list_entry_verdict(
        live_path,
        stat_mtime=live_path.stat().st_mtime,
        durable_execution=True,
        lookup_status=lambda: backend.status(live_id),
        now=now_ts,
    )
    dead_verdict = reconciled_list_entry_verdict(
        dead_path,
        stat_mtime=dead_path.stat().st_mtime,
        durable_execution=True,
        lookup_status=lambda: backend.status(dead_id),
        now=now_ts,
    )

    assert backend.queried == [dead_id]
    assert live_verdict["ended"] is False
    assert live_verdict["outcome"] is None
    assert abs(float(live_verdict["updated_ts"]) - now_ts) < 2.0

    assert dead_verdict["ended"] is True
    assert dead_verdict["outcome"] == "stopped"
    assert abs(float(dead_verdict["updated_ts"]) - three_hours_ago) < 2.0


def test_active_temporal_workflow_stays_working_even_when_quiet_past_five_minutes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _make_config(tmp_path, monkeypatch)
    run_id = "run-active-long-turn"
    ten_min_ago = time.time() - (DEAD_WORKFLOW_STALE_AFTER_S + 300)
    ledger = RunLedger.for_run(config.paths, run_id, clock=lambda: ten_min_ago)
    ledger.append("note", payload={"event": "notification", "kind": "run.started"})
    path = config.ledger_path(run_id)
    os.utime(path, (ten_min_ago, ten_min_ago))

    backend = _StubBackend(
        durable=True,
        statuses={run_id: {"tasks_total": 1, "tasks_done": 0, "paused": False, "stopped": False, "completed": []}},
    )
    verdict = reconciled_list_entry_verdict(
        path,
        stat_mtime=path.stat().st_mtime,
        durable_execution=True,
        lookup_status=lambda: backend.status(run_id),
    )
    assert backend.queried == [run_id]
    assert verdict["ended"] is False
    assert verdict["outcome"] is None
    assert verdict["stalled"] is False


def test_fresh_run_skips_temporal_status_rpc_on_list_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import http.client
    import json

    config = _make_config(tmp_path, monkeypatch)
    fresh_id = "run-fresh-live"
    stale_dead_id = "run-20261107T050000Z"

    RunLedger.for_run(config.paths, fresh_id).append("note", payload={"event": "notification", "kind": "run.started"})
    old_ts = time.time() - 3600
    old_ledger = RunLedger.for_run(config.paths, stale_dead_id, clock=lambda: old_ts)
    old_ledger.append("note", payload={"event": "notification", "kind": "run.started"})
    os.utime(config.ledger_path(stale_dead_id), (old_ts, old_ts))

    backend = _StubBackend(durable=True, statuses={})
    token = "wave-i-token-0123456789"
    settings = RunApiSettings(host="127.0.0.1", port=0, token_path=tmp_path / "run-api.token")
    identity = IdentityResolver(IdentityConfig(mode=AUTH_MODE_TOKEN, local_token=token))
    with RunApiServer(config=config, backend=backend, settings=settings, identity=identity, siem=NullSiemSink()) as srv:
        conn = http.client.HTTPConnection(srv.host, srv.port, timeout=5)
        conn.request("GET", "/runs", headers={"Authorization": f"Bearer {token}"})
        resp = conn.getresponse()
        body = json.loads(resp.read().decode("utf-8"))
        conn.close()

    assert resp.status == 200
    # Fresh run was NOT queried against Temporal; stale unended run WAS queried and reconciled!
    assert backend.queried == [stale_dead_id]
    by_id = {entry["run_id"]: entry for entry in body["runs"]}
    assert by_id[fresh_id]["ended"] is False
    assert by_id[fresh_id]["outcome"] is None
    assert by_id[stale_dead_id]["ended"] is True
    assert by_id[stale_dead_id]["outcome"] == "stopped"


def test_unreachable_temporal_circuit_breaks_after_first_probe_on_list_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import http.client
    import json

    class _TimeoutBackend(_StubBackend):
        def probe_status(self, run_id: str, *, timeout_s: float = 2.0) -> dict[str, Any] | None:
            self.queried.append(run_id)
            raise RuntimeError(f"temporal unreachable (timeout_s={timeout_s})")

    config = _make_config(tmp_path, monkeypatch)
    old_ts = time.time() - 3600
    for idx in range(5):
        rid = f"run-20261107T05000{idx}Z"
        RunLedger.for_run(config.paths, rid, clock=lambda: old_ts).append(
            "note", payload={"event": "notification", "kind": "run.started"}
        )
        os.utime(config.ledger_path(rid), (old_ts, old_ts))

    backend = _TimeoutBackend(durable=True)
    token = "wave-i-token-0123456789"
    settings = RunApiSettings(host="127.0.0.1", port=0, token_path=tmp_path / "run-api.token")
    identity = IdentityResolver(IdentityConfig(mode=AUTH_MODE_TOKEN, local_token=token))
    with RunApiServer(config=config, backend=backend, settings=settings, identity=identity, siem=NullSiemSink()) as srv:
        conn = http.client.HTTPConnection(srv.host, srv.port, timeout=5)
        conn.request("GET", "/runs", headers={"Authorization": f"Bearer {token}"})
        resp = conn.getresponse()
        body = json.loads(resp.read().decode("utf-8"))
        conn.close()

    assert resp.status == 200
    assert body["count"] == 5
    # Circuit breaker probed at most ONCE across all 5 stale runs!
    assert len(backend.queried) == 1
