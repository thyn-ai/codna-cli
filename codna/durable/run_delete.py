"""Deleting a durable run from the local host (`DELETE /runs/:id`).

Stops any in-flight Temporal workflow and sidecar turn best-effort, reclaims any per-task git
worktrees recorded under ``<runs_root>/<run_id>``, verifies the directory is an un-symlinked child
of ``runs_root``, removes it cleanly, and writes an authenticated ``run.controlled`` SIEM audit row.
"""
from __future__ import annotations

import logging
import shutil
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import validate_run_id
from .roles import Principal
from .run_api_backend import is_not_found
from .run_api_support import RunApiError, abort_active_run_session
from .run_repo import repo_dir_of
from .worktree import remove_run_worktrees

if TYPE_CHECKING:  # pragma: no cover
    from .run_api import RunApi

__all__ = ["delete_run"]

_logger = logging.getLogger("codna.durable.run_api")


def _validated_run_dir(runs_root: Path, run_id: str) -> Path:
    canonical_id = validate_run_id(run_id)
    resolved_root = runs_root.resolve()
    candidate = runs_root / canonical_id
    if candidate.is_symlink():
        raise RunApiError(
            f"refusing to delete symlinked run directory for {canonical_id}.",
            code="run_api_delete_refused",
            status=HTTPStatus.BAD_REQUEST,
            details={"run_id": canonical_id},
        )
    resolved_candidate = (resolved_root / canonical_id).resolve()
    if resolved_candidate.parent != resolved_root:
        raise RunApiError(
            f"run directory for {canonical_id} resolves outside runs_root.",
            code="run_api_delete_refused",
            status=HTTPStatus.BAD_REQUEST,
            details={"run_id": canonical_id},
        )
    return candidate


def delete_run(
    api: "RunApi",
    run_id: str,
    *,
    principal: Principal | None = None,
) -> dict[str, Any]:
    """Delete ``run_id`` from ``runs_root`` after stopping any live execution and worktrees."""
    canonical_id = validate_run_id(run_id)
    run_dir = _validated_run_dir(api.config.runs_root, canonical_id)
    ledger_path = run_dir / "ledger.ndjson"

    live_status: dict[str, Any] | None = None
    try:
        live_status = api.backend.status(canonical_id)
    except Exception:  # noqa: BLE001 - ledger presence still decides 404 vs delete
        live_status = None

    if not run_dir.exists() and live_status is None:
        raise RunApiError(
            f"run {canonical_id} does not exist on this host.",
            code="run_not_found",
            status=HTTPStatus.NOT_FOUND,
            details={"run_id": canonical_id, "workflow_id": api.config.run_workflow_id(canonical_id)},
            hint="GET /runs lists the runs whose ledgers are on disk",
        )

    # 1. Best-effort stop any live workflow + active sidecar session before removing files.
    if live_status is not None:
        try:
            api.backend.signal(canonical_id, "stop")
        except Exception as exc:  # noqa: BLE001 - workflow may have closed concurrently
            if not is_not_found(exc):
                _logger.warning(
                    "delete_run %s: workflow stop signal failed (%s); continuing local cleanup",
                    canonical_id,
                    type(exc).__name__,
                )
    if ledger_path.is_file():
        abort_active_run_session(api.config, canonical_id)

    # 2. Best-effort reclaim any per-task git worktrees under `<runs_root>/<run_id>`.
    repo_dir = repo_dir_of(ledger_path) if ledger_path.is_file() else None
    if repo_dir and Path(repo_dir).is_dir():
        try:
            remove_run_worktrees(
                repo_dir=repo_dir,
                runs_root=api.config.runs_root,
                run_id=canonical_id,
            )
        except Exception:  # noqa: BLE001 - directory removal still proceeds
            pass

    # 3. Remove `<runs_root>/<run_id>` from disk.
    if run_dir.exists():
        if run_dir.is_symlink() or not run_dir.is_dir():
            raise RunApiError(
                f"refusing to delete non-directory entry for {canonical_id}.",
                code="run_api_delete_refused",
                status=HTTPStatus.BAD_REQUEST,
                details={"run_id": canonical_id},
            )
        try:
            shutil.rmtree(run_dir)
        except OSError as exc:
            raise RunApiError(
                f"could not remove run directory for {canonical_id}: {exc.strerror or type(exc).__name__}",
                code="run_api_delete_failed",
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
                details={"run_id": canonical_id},
            ) from exc

    identity = principal.identity if principal is not None else "local"
    if principal is not None:
        api.note_control(canonical_id, action="delete", identity=identity, principal=principal)

    return {
        "deleted": True,
        "run_id": canonical_id,
        "identity": identity,
    }
