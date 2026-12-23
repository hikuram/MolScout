"""Google Drive folder-based Colab execution bridge (no Streamlit dependency).

Supports three container build/runtime modes controlled by MOLSCOUT_COLAB_MODE:
  - "off"      : Colab integration completely disabled (local-only).
  - "optional" : User can toggle Colab sync mode per browser session (default).
  - "only"     : Colab-only lightweight GUI container (no local worker/GPU).
"""
from __future__ import annotations

from contextvars import ContextVar
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from .paths import LOCK_DIR
from .session_manager import get_job, job_dir, save_job
from .utils import locked_file, now_iso
from .worker_contract import REQUEST, STATUS, atomic_json, make_request, read_json

DEFAULT_COLAB_SYNC_DIR = "/opt/MolScout/colab_sync"
COLAB_READY_MARKER = "COLAB_READY.json"
COLAB_META_FILE = "colab_meta.json"
COLAB_LOCK_FILE = LOCK_DIR / "colab_sync.lock"
COLAB_ACTIVE_STATUSES = {"colab_pending", "colab_running"}
COLAB_TERMINAL_STATUSES = {"completed", "failed", "cancelled", "deleted"}
COLAB_SUPPORTED_WORKERS = {"orbmol", "main", "legacy"}
COLAB_SUPPORTED_UI_METHODS = ("orbmol", "pyscf", "pyscf_high")
COLAB_EXPORT_SKIP_NAMES = {
    "run_output",
    "stdout.log",
    REQUEST,
    STATUS,
    "execution_cancel.json",
    "refinement_launch.json",
    "colab_execution_request.json",
}
COLAB_IMPORT_FILES = (
    "stdout.log",
    STATUS,
    "worker_environment.json",
    "worker_config.json",
    "refinement_launch.json",
)

_MODE_ALIASES = {
    "off": "off",
    "none": "off",
    "disabled": "off",
    "false": "off",
    "0": "off",
    "optional": "optional",
    "hybrid": "optional",
    "toggle": "optional",
    "on": "optional",
    "true": "optional",
    "1": "optional",
    "only": "only",
    "colab-only": "only",
    "colab_only": "only",
}

# Per-execution-context hook used by queue_manager.enqueue_jobs().
# Never persisted to PostgreSQL; set only for the current Streamlit rerun.
_COLAB_EXPORT_TARGET: ContextVar[str | None] = ContextVar(
    "molscout_colab_export_target", default=None
)


def colab_mode() -> str:
    """Return the active Colab integration mode: 'off', 'optional', or 'only'."""
    raw = os.environ.get("MOLSCOUT_COLAB_MODE", "optional").strip().lower()
    return _MODE_ALIASES.get(raw, "optional")


def colab_feature_enabled() -> bool:
    """Return True when Colab integration is compiled/configured ('optional' or 'only')."""
    return colab_mode() in {"optional", "only"}


def is_colab_only_mode() -> bool:
    """Return True when running in the lightweight Colab-only container."""
    return colab_mode() == "only"


def set_colab_export_target(sync_dir: str | Path | None) -> None:
    """Enable or disable Colab export redirection for the current execution context."""
    if colab_mode() == "off":
        _COLAB_EXPORT_TARGET.set(None)
        return
    text = str(sync_dir).strip() if sync_dir is not None else ""
    _COLAB_EXPORT_TARGET.set(text or None)


def get_colab_export_target() -> str | None:
    """Return the active Colab sync directory for this rerun, or None when OFF."""
    mode = colab_mode()
    if mode == "off":
        return None
    target = _COLAB_EXPORT_TARGET.get()
    if target:
        return target
    if mode == "only":
        return default_sync_dir()
    return None


def clear_colab_export_target() -> None:
    """Reset the Colab export redirection target."""
    _COLAB_EXPORT_TARGET.set(None)


def default_sync_dir() -> str:
    """Return the default container/host path for the Google Drive sync folder."""
    return os.environ.get("MOLSCOUT_COLAB_DIR", DEFAULT_COLAB_SYNC_DIR)


def queue_dirs(sync_dir: str | Path) -> dict[str, Path]:
    """Return standardized queue directory paths under the sync root."""
    root = Path(sync_dir).expanduser()
    queue_root = root / "queue"
    return {
        "root": root,
        "queue": queue_root,
        "pending": queue_root / "pending",
        "running": queue_root / "running",
        "done": queue_root / "done",
        "failed": queue_root / "failed",
    }


def _rmtree_retry(path: Path, *, attempts: int = 5, delay: float = 0.25) -> bool:
    """Remove a directory tree with retries for Google Drive sync locks / FUSE races."""
    if not path.exists():
        return True
    for attempt in range(attempts):
        try:
            shutil.rmtree(path)
            return True
        except FileNotFoundError:
            return True
        except OSError:
            if attempt + 1 < attempts:
                time.sleep(delay * (attempt + 1))
    for root, dirs, files in os.walk(path, topdown=False):
        for fname in files:
            try:
                (Path(root) / fname).unlink(missing_ok=True)
            except OSError:
                pass
        for dname in dirs:
            try:
                (Path(root) / dname).rmdir()
            except OSError:
                pass
    try:
        path.rmdir()
    except OSError:
        return not path.exists()
    return True


def ensure_sync_dirs(sync_dir: str | Path) -> dict[str, Path]:
    """Verify the sync mount root exists and ensure queue subfolders exist."""
    if not str(sync_dir).strip():
        raise ValueError("Colab sync folder path is empty.")
    dirs = queue_dirs(sync_dir)
    root = dirs["root"]
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(
            f"Colab sync folder does not exist: {root}. "
            "Check the MOLSCOUT_COLAB_DIR bind mount in compose.yaml."
        )
    for key in ("queue", "pending", "running", "done", "failed"):
        dirs[key].mkdir(parents=True, exist_ok=True)
    probe = dirs["queue"] / f".write_probe_{uuid.uuid4().hex}"
    try:
        probe.write_text("ok\n", encoding="utf-8")
    except OSError as exc:
        raise PermissionError(f"Colab sync folder is not writable: {root} ({exc})") from exc
    finally:
        probe.unlink(missing_ok=True)
    return dirs


def bundle_name(session_id: str, job_id: str) -> str:
    """Return a flat, unique directory name for a Colab job bundle."""
    return f"{session_id}__{job_id}"


def _visible_bundle_dirs(folder: Path) -> list[Path]:
    if not folder.exists() or not folder.is_dir():
        return []
    return sorted(
        p for p in folder.iterdir() if p.is_dir() and not p.name.startswith(".")
    )


def colab_queue_counts(sync_dir: str | Path) -> dict[str, int]:
    """Count visible job bundles in each Colab queue folder."""
    dirs = queue_dirs(sync_dir)
    return {
        stage: len(_visible_bundle_dirs(dirs[stage]))
        for stage in ("pending", "running", "done", "failed")
    }


def _copy_job_inputs_to_staging(job_root: Path, staging_dir: Path) -> None:
    staging_dir.mkdir(parents=True, exist_ok=True)
    for entry in sorted(job_root.iterdir()):
        if entry.name.startswith(".") or entry.name in COLAB_EXPORT_SKIP_NAMES:
            continue
        if entry.suffix in {".exit", ".tmp"} or entry.name.endswith(".runtime.json"):
            continue
        target = staging_dir / entry.name
        if entry.is_dir():
            shutil.copytree(entry, target, dirs_exist_ok=True)
        elif entry.is_file():
            shutil.copy2(entry, target)


def export_job_to_colab(job: dict[str, Any], sync_dir: str | Path) -> dict[str, Any]:
    """Export one staged MolScout job as a self-contained v3 Colab bundle.

    execution_request.json is written ONLY inside the Colab sync folder,
    never into local data/sessions/.../jobs/<job_id>/, so the local Docker
    dispatcher never picks up a Colab job.
    """
    dirs = ensure_sync_dirs(sync_dir)
    session_id = str(job["session_id"])
    job_id = str(job["job_id"])
    job_root = job_dir(session_id, job_id)
    if not job_root.exists():
        raise FileNotFoundError(f"Job directory does not exist: {job_root}")

    request = make_request(job, job_root)
    worker = str(request.get("worker") or "")
    if worker not in COLAB_SUPPORTED_WORKERS:
        raise ValueError(
            f"Colab worker currently supports OrbMol / GPU4PySCF ({sorted(COLAB_SUPPORTED_WORKERS)}), "
            f"not '{worker}' (method={job.get('method')!r})."
        )

    name = bundle_name(session_id, job_id)
    pending_target = dirs["pending"] / name
    if pending_target.exists():
        raise FileExistsError(f"Colab bundle already exists in pending/: {name}")

    staging_dir = dirs["pending"] / f".staging_{name}_{uuid.uuid4().hex[:8]}"
    try:
        _copy_job_inputs_to_staging(job_root, staging_dir)
        atomic_json(staging_dir / REQUEST, request)
        exported_at = now_iso()
        meta = {
            "schema_version": 1,
            "bundle_name": name,
            "session_id": session_id,
            "job_id": job_id,
            "request_id": request["request_id"],
            "worker": worker,
            "deferred_refine": bool(request.get("deferred_refine")),
            "method": str(job.get("method") or ""),
            "workflow": str(job.get("workflow") or ""),
            "exported_at": exported_at,
        }
        atomic_json(staging_dir / COLAB_META_FILE, meta)
        staging_dir.rename(pending_target)
        # Write readiness marker last so Drive sync sees complete files first.
        atomic_json(
            pending_target / COLAB_READY_MARKER,
            {
                "stage": "pending",
                "request_id": request["request_id"],
                "session_id": session_id,
                "job_id": job_id,
                "ready_at": exported_at,
            },
        )
    except Exception:
        _rmtree_retry(staging_dir)
        raise

    stdout_log = Path(job["stdout_log"])
    stdout_log.parent.mkdir(parents=True, exist_ok=True)
    stdout_log.write_text(
        f"Exported to Colab sync folder: {pending_target}\n"
        f"Worker: {worker} (deferred_refine={bool(request.get('deferred_refine'))})\n",
        encoding="utf-8",
    )

    updated = dict(job)
    updated.update(
        status="colab_pending",
        execution_mode="colab",
        execution_request_id=request["request_id"],
        worker_kind=worker,
        deferred_refine=bool(request.get("deferred_refine")),
        execution_stage="primary",
        colab_bundle=name,
        colab_sync_dir=str(dirs["root"]),
        colab_exported_at=exported_at,
        queue_position=None,
        pid=None,
        process_group_id=None,
        exit_code=None,
        completion_reason="",
        status_message=f"Exported to Colab queue ({worker}).",
    )
    save_job(updated)
    return updated


def export_jobs_to_colab(jobs: list[dict[str, Any]], sync_dir: str | Path) -> list[dict[str, Any]]:
    """Export one or more staged jobs to the Colab sync folder."""
    ensure_sync_dirs(sync_dir)
    return [export_job_to_colab(job, sync_dir) for job in jobs]


def cancel_colab_pending(job: dict[str, Any], sync_dir: str | Path) -> bool:
    """Remove a pending bundle before Colab picks it up and mark the job cancelled."""
    dirs = queue_dirs(sync_dir)
    name = str(job.get("colab_bundle") or bundle_name(str(job["session_id"]), str(job["job_id"])))
    pending_target = dirs["pending"] / name
    if not pending_target.exists():
        return False
    _rmtree_retry(pending_target)
    updated = dict(job)
    updated.update(
        status="cancelled",
        exit_code=143,
        finished_at=now_iso(),
        queue_position=None,
        completion_reason="cancelled_before_colab_start",
        status_message="Removed from Colab pending folder before execution.",
    )
    save_job(updated)
    return True


def _bundle_identity(bundle_dir: Path) -> tuple[str, str, str]:
    req = read_json(bundle_dir / REQUEST)
    meta = read_json(bundle_dir / COLAB_META_FILE)
    session_id = str(req.get("session_id") or meta.get("session_id") or "")
    job_id = str(req.get("job_id") or meta.get("job_id") or "")
    request_id = str(req.get("request_id") or meta.get("request_id") or "")
    if (not session_id or not job_id) and "__" in bundle_dir.name:
        parts = bundle_dir.name.split("__", 1)
        session_id = session_id or parts[0]
        job_id = job_id or parts[1]
    return session_id, job_id, request_id


def _copy_colab_outputs_to_job(bundle_dir: Path, job_root: Path) -> None:
    src_run = bundle_dir / "run_output"
    dst_run = job_root / "run_output"
    if src_run.exists() and src_run.is_dir():
        shutil.copytree(src_run, dst_run, dirs_exist_ok=True)
    for filename in COLAB_IMPORT_FILES:
        src = bundle_dir / filename
        if src.is_file():
            shutil.copy2(src, job_root / filename)
    req_src = bundle_dir / REQUEST
    if req_src.is_file():
        shutil.copy2(req_src, job_root / "colab_execution_request.json")


def _extract_runtime_and_exit_code(
    bundle_dir: Path, stage_name: str
) -> tuple[dict[str, Any], int | None]:
    status_payload = read_json(bundle_dir / STATUS)
    ready_payload = read_json(bundle_dir / COLAB_READY_MARKER)
    phase = str(
        status_payload.get("phase")
        or ready_payload.get("phase")
        or ("finished" if stage_name == "done" else "failed")
    )
    raw_code = status_payload.get("exit_code")
    if raw_code is None:
        raw_code = ready_payload.get("exit_code")
    if raw_code is None:
        exit_code: int | None = 0 if stage_name == "done" and phase == "finished" else 1
    else:
        exit_code = int(raw_code)
    runtime = {
        "phase": phase,
        "finished_at": status_payload.get("finished_at")
        or ready_payload.get("finished_at")
        or now_iso(),
        "exit_code": exit_code,
        "signal": str(status_payload.get("error") or ""),
    }
    return runtime, exit_code


def _finalize_imported_job(
    job: dict[str, Any], runtime: dict[str, Any], exit_code: int | None
) -> dict[str, Any]:
    from .job_runner import finalize_job

    return finalize_job(job, runtime, exit_code, process_group_running=False)


def _stage_and_export_automatic_cross(
    job: dict[str, Any], sync_dir: str | Path
) -> dict[str, Any] | None:
    if job.get("status") != "completed" or job.get("delete_requested"):
        return None
    from .additional_jobs import automatic_evaluation

    try:
        child = automatic_evaluation(job)
    except Exception as exc:
        job["cross_worker_status"] = f"Automatic evaluation not queued: {exc}"
        save_job(job)
        return None
    if child and child.get("status") == "queued":
        exported = export_job_to_colab(child, sync_dir)
        job["cross_worker_status"] = f"Colab pending: {exported['job_id']}"
        job["cross_worker_job_id"] = exported["job_id"]
        save_job(job)
        return exported
    return None


def _is_empty_or_metadata_free_dir(path: Path) -> bool:
    try:
        entries = [p for p in path.iterdir() if not p.name.startswith(".")]
    except OSError:
        return False
    if not entries:
        return True
    return not any((path / name).is_file() for name in (REQUEST, COLAB_META_FILE, STATUS))


def sync_colab_results(
    sync_dir: str | Path,
    *,
    session_id: str | None = None,
    delete_after_import: bool = True,
) -> dict[str, list[Any]]:
    """Sync running status, import finished/failed bundles, and clean stale running/ ghosts."""
    dirs = ensure_sync_dirs(sync_dir)
    summary: dict[str, list[Any]] = {
        "running": [],
        "imported": [],
        "auto_exported": [],
        "cleaned_running": [],
        "in_progress": [],
        "orphaned": [],
        "errors": [],
    }

    with locked_file(COLAB_LOCK_FILE):
        # 1. Import completed/failed bundles first so terminal DB states are current.
        for stage_name in ("done", "failed"):
            for bundle_dir in _visible_bundle_dirs(dirs[stage_name]):
                if not (bundle_dir / COLAB_READY_MARKER).is_file():
                    summary["in_progress"].append(bundle_dir.name)
                    continue

                sid, jid, req_id = _bundle_identity(bundle_dir)
                if not sid or not jid:
                    summary["orphaned"].append(bundle_dir.name)
                    continue
                if session_id and sid != session_id:
                    continue

                job = get_job(sid, jid)
                if not job:
                    summary["orphaned"].append(f"{sid}/{jid}")
                    continue

                try:
                    job_root = job_dir(sid, jid)
                    job_root.mkdir(parents=True, exist_ok=True)
                    _copy_colab_outputs_to_job(bundle_dir, job_root)
                    runtime, exit_code = _extract_runtime_and_exit_code(bundle_dir, stage_name)
                    job["execution_mode"] = "colab"
                    if req_id and not job.get("execution_request_id"):
                        job["execution_request_id"] = req_id
                    if not job.get("started_at"):
                        job["started_at"] = runtime.get("finished_at") or now_iso()
                    finalized = _finalize_imported_job(job, runtime, exit_code)
                    finalized["colab_imported_at"] = now_iso()
                    finalized["colab_source_stage"] = stage_name
                    save_job(finalized)

                    child = _stage_and_export_automatic_cross(finalized, sync_dir)
                    if child:
                        summary["auto_exported"].append(f"{sid}/{child['job_id']}")

                    if delete_after_import:
                        _rmtree_retry(bundle_dir)
                        stale_running = dirs["running"] / bundle_dir.name
                        if stale_running.exists() and _rmtree_retry(stale_running):
                            summary["cleaned_running"].append(bundle_dir.name)

                    summary["imported"].append(
                        {"session_id": sid, "job_id": jid, "status": finalized["status"]}
                    )
                except Exception as exc:
                    summary["errors"].append(f"{sid}/{jid}: {type(exc).__name__}: {exc}")

        # 2. Reconcile running/: clean stale ghosts & reflect active running status.
        for bundle_dir in _visible_bundle_dirs(dirs["running"]):
            sid, jid, _ = _bundle_identity(bundle_dir)
            if session_id and sid and sid != session_id:
                continue

            if _is_empty_or_metadata_free_dir(bundle_dir):
                if delete_after_import and _rmtree_retry(bundle_dir):
                    summary["cleaned_running"].append(bundle_dir.name)
                continue

            if not sid or not jid:
                continue

            job = get_job(sid, jid)
            if not job:
                continue

            if job.get("status") in COLAB_TERMINAL_STATUSES:
                if delete_after_import and _rmtree_retry(bundle_dir):
                    summary["cleaned_running"].append(bundle_dir.name)
                continue

            if job.get("status") in COLAB_ACTIVE_STATUSES:
                status_payload = read_json(bundle_dir / STATUS)
                changed = job.get("status") != "colab_running"
                job["status"] = "colab_running"
                job["execution_mode"] = "colab"
                if not job.get("started_at"):
                    job["started_at"] = status_payload.get("updated_at") or now_iso()
                    changed = True
                stage_msg = status_payload.get("stage") or "primary"
                msg = f"Running on Colab ({stage_msg})."
                if job.get("status_message") != msg:
                    job["status_message"] = msg
                    changed = True
                src_log = bundle_dir / "stdout.log"
                if src_log.is_file():
                    try:
                        shutil.copy2(src_log, Path(job["stdout_log"]))
                    except OSError:
                        pass
                if changed:
                    save_job(job)
                summary["running"].append(f"{sid}/{jid}")

    return summary
