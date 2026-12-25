"""Google Drive folder-based Colab execution bridge (no Streamlit dependency).

Supports three container build/runtime modes controlled by MOLSCOUT_COLAB_MODE:
  - "off"      : Colab integration completely disabled (local-only).
  - "optional" : User can toggle Colab sync mode per browser session (default).
  - "only"     : Colab-only lightweight GUI container (no local worker/GPU).
"""
from __future__ import annotations

from contextvars import ContextVar
from datetime import datetime, timezone
import os
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from .colab_transfer import INPUT_MARKER, IncompleteTransfer, pack, read_marker, transfer_name, unpack
from .paths import LOCK_DIR
from .session_manager import get_job, job_dir, save_job
from .utils import locked_file, now_iso
from .worker_contract import REQUEST, STATUS, atomic_json, make_request, read_json

DEFAULT_COLAB_SYNC_DIR = "/opt/MolScout/colab_sync"
COLAB_LOCK_FILE = LOCK_DIR / "colab_sync.lock"
COLAB_ACTIVE_STATUSES = {"colab_pending", "colab_running"}
COLAB_SUPPORTED_WORKERS = {"orbmol", "tauri", "upet", "hyff", "main", "legacy"}
COLAB_SUPPORTED_UI_METHODS = ("so3lr-tauri", "orbmol", "upet-omol", "hyff-mol-pro", "pyscf", "pyscf_high")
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


def validate_colab_method(method: str, config: dict) -> None:
    """Apply the same capability check to forms, JSON and automatic children."""
    from .additional_settings import model_spec

    supported = {*COLAB_SUPPORTED_UI_METHODS, "orbmol+alpb"}
    if method not in supported:
        raise ValueError(
            f"Colab does not support {method!r}. "
            "Select SO3LR Tauri, OrbMol, PET-OMol, HyFF-Mol-Pro, or PySCF."
        )
    if config.get("SCAN_MF_ON") and config.get("SCAN_MF_MLIP_CALC_TYPE", "orbmol") not in {"orbmol", "orbmol+alpb"}:
        raise ValueError("Colab MF-SCAN requires an OrbMol guide.")
    if config.get("CROSS_BACKEND_MODELS"):
        raise ValueError(
            "Legacy inline PET cross-backend evaluation is unavailable on Colab. "
            "Use independent cross-worker evaluation instead."
        )
    model = config.get("CROSS_WORKER_MODEL")
    if model not in (None, "", "none") and model_spec(model)[0] not in supported:
        raise ValueError(f"Colab does not support automatic evaluation with {model!r}.")
    if config.get("REFINE_ENERGY_ON") and config.get("REFINE_CALC_TYPE", "pyscf_high") not in supported:
        raise ValueError("Unsupported Colab refinement method.")


def _prepare(job, dirs, *, retry=False):
    sid, jid = job["session_id"], job["job_id"]
    current = get_job(sid, jid)
    if not retry and current and current.get("status") in COLAB_ACTIVE_STATUSES:
        raise ValueError(f"Already sent to Colab: {sid}/{jid}")
    root = job_dir(sid, jid)
    try:
        request = make_request(job, root)
    except SystemExit as exc:
        raise ValueError("Invalid worker arguments") from exc
    args = request["arguments"]
    config = dict(job.get("config_overrides") or {})
    if args.get("config"):
        config.update(read_json(root / args["config"]))
    config.setdefault("REFINE_ENERGY_ON", args.get("refine", False))
    validate_colab_method(args["method"], config)
    if request["worker"] not in COLAB_SUPPORTED_WORKERS:
        raise ValueError(f"Unsupported Colab worker: {request['worker']}")
    name = transfer_name(request)
    if any((dirs[stage] / name).exists() for stage in ("pending", "running", "done", "failed")):
        raise FileExistsError(f"Colab request already exists: {name}")
    return job, root, request


def _publish(prepared, dirs):
    """Prepare the whole group before exposing the first request to a runner."""
    staged = []
    try:
        for job, root, request in prepared:
            name = transfer_name(request)
            stage = dirs["pending"] / f".staging_{name}"
            stage.mkdir()
            updated = dict(job, status="colab_pending", execution_mode="colab",
                           execution_request_id=request["request_id"], worker_kind=request["worker"],
                           deferred_refine=bool(request.get("deferred_refine")), execution_stage="primary",
                           colab_bundle=name, colab_sync_dir=str(dirs["root"].resolve()),
                           colab_exported_at=now_iso(), colab_heartbeat=None, colab_stale=False,
                           colab_imported_at=None, colab_source_stage=None,
                           started_at=None, finished_at=None, queue_position=None, pid=None,
                           process_group_id=None, exit_code=None, completion_reason="",
                           status_message=f"Exported to Colab queue ({request['worker']}).")
            staged.append((job, updated, stage))
            with tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / "input"
                _copy_job_inputs_to_staging(root, source)
                atomic_json(source / REQUEST, request)
                archive = Path(tmp) / "input.zip"
                marker = pack(source, archive, request, "pending")
                shutil.copyfile(archive, stage / "input.zip")
                atomic_json(stage / INPUT_MARKER, marker)

        for previous, updated, stage in staged:
            target = dirs["pending"] / updated["colab_bundle"]
            save_job(updated)
            try:
                stage.rename(target)
            except Exception:
                save_job(previous)
                raise
        return [updated for _, updated, _ in staged]
    finally:
        for _, _, stage in staged:
            if stage.exists():
                _rmtree_retry(stage)


def export_job_to_colab(job: dict, sync_dir: str | Path) -> dict:
    return export_jobs_to_colab([job], sync_dir)[0]


def export_jobs_to_colab(jobs: list[dict], sync_dir: str | Path) -> list[dict]:
    if len({(j["session_id"], j["job_id"]) for j in jobs}) != len(jobs):
        raise ValueError("Duplicate Colab job in submission.")
    with locked_file(COLAB_LOCK_FILE):
        dirs = ensure_sync_dirs(sync_dir)
        return _publish([_prepare(job, dirs) for job in jobs], dirs)


def _matches(job, marker, dirs):
    return (job and job.get("execution_mode") == "colab"
            and job.get("execution_request_id") == marker["request_id"]
            and job.get("colab_bundle") == transfer_name(marker)
            and job.get("colab_sync_dir") == str(dirs["root"].resolve()))


def _stale(heartbeat):
    stamp = datetime.fromisoformat(heartbeat)
    return (datetime.now(timezone.utc) - stamp).total_seconds() > 600


def retry_interrupted(job: dict, sync_dir: str | Path) -> dict:
    """Only an explicit operator action may replace an interrupted request."""
    with locked_file(COLAB_LOCK_FILE):
        dirs = ensure_sync_dirs(sync_dir)
        current = get_job(job["session_id"], job["job_id"])
        name = job["colab_bundle"]
        running = dirs["running"] / name
        if not running.is_dir():
            raise ValueError("No matching interrupted job. Sync again.")
        marker = read_marker(running, "pending")
        if (not _matches(current, marker, dirs) or current.get("status") != "colab_running"
                or not current.get("colab_stale") or any((dirs[s] / name).exists()
                                                         for s in ("done", "failed", "pending"))):
            raise ValueError("Request changed or results are arriving. Sync again.")
        status = read_json(running / STATUS)
        heartbeat = status.get("updated_at") or current["colab_heartbeat"]
        if not _stale(heartbeat):
            raise ValueError("Colab heartbeat resumed. Sync again.")
        # Rebuild from the original, local job files. A late result will have a different ID.
        new = _publish([_prepare(current, dirs, retry=True)], dirs)[0]
        _rmtree_retry(running)
        return new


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


def _finalize_imported_job(
    job: dict[str, Any], runtime: dict[str, Any], exit_code: int | None
) -> dict[str, Any]:
    from .job_runner import finalize_job

    return finalize_job(job, runtime, exit_code, process_group_running=False)


def _stage_and_export_automatic_cross(job, dirs, summary):
    if job["status"] != "completed" or job.get("delete_requested"):
        return
    from .additional_jobs import automatic_evaluation

    child = None
    try:
        child = automatic_evaluation(job)
        if child and child["status"] == "queued":
            exported = _publish([_prepare(child, dirs)], dirs)[0]
            job["cross_worker_status"] = f"Colab pending: {exported['job_id']}"
            job["cross_worker_job_id"] = exported["job_id"]
            save_job(job)
            summary["auto_exported"].append(f"{job['session_id']}/{child['job_id']}")
    except Exception as exc:
        message = f"Automatic evaluation not queued: {exc}"
        if child:
            saved = get_job(child["session_id"], child["job_id"])
            if saved and saved["status"] == "queued":
                save_job(dict(saved, status="failed", status_message=message, finished_at=now_iso()))
        job["cross_worker_status"] = message
        save_job(job)
        summary["errors"].append(message)


def _import_result(bundle, marker, job, dirs, summary):
    stage = marker["stage"]
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "result"
        unpack(bundle, marker, source)
        status = read_json(source / STATUS)
        code = status.get("exit_code")
        phase = "finished" if stage == "done" else "failed"
        if (status.get("request_id") != marker["request_id"] or status.get("phase") != phase
                or not isinstance(code, int) or (code == 0) != (stage == "done")):
            raise ValueError("Inconsistent Colab result status")
        root = job_dir(job["session_id"], job["job_id"])
        if not root.is_dir():
            raise ValueError("Local job files missing")
        _copy_colab_outputs_to_job(source, root)
    job["started_at"] = job.get("started_at") or status.get("started_at") or status.get("finished_at")
    runtime = dict(status, signal=status.get("error") or "")
    final = _finalize_imported_job(job, runtime, code)
    final.update(colab_imported_at=now_iso(), colab_source_stage=stage, colab_stale=False)
    if status.get("error"):
        final["status_message"] = status["error"]
    save_job(final)
    summary["imported"].append({k: final[k] for k in ("session_id", "job_id", "status")})
    _stage_and_export_automatic_cross(final, dirs, summary)
    return final


def _sync_running(bundle, marker, job, summary):
    status = read_json(bundle / STATUS)
    if status and status.get("request_id") != marker["request_id"]:
        raise ValueError("Heartbeat request ID mismatch")
    stamp = status.get("updated_at") or job.get("colab_heartbeat") or now_iso()
    stale = _stale(stamp)
    message = ("Heartbeat missing for over 10 minutes. Check the Colab runtime before retrying."
               if stale else f"Colab running ({status.get('stage', 'primary')}).")
    if (job.get("colab_heartbeat"), job.get("colab_stale")) != (stamp, stale):
        job.update(status="colab_running", status_message=message, colab_heartbeat=stamp,
                   colab_stale=stale, started_at=job.get("started_at") or stamp)
        save_job(job)
        log = bundle / "stdout.log"
        if log.is_file():
            shutil.copyfile(log, job["stdout_log"])
    key = f"{job['session_id']}/{job['job_id']}"
    summary["running"].append(key)
    if stale:
        summary["interrupted"].append(key)


def sync_colab_results(sync_dir: str | Path, *, session_id: str | None = None,
                       delete_after_import: bool = True) -> dict[str, list[Any]]:
    dirs = ensure_sync_dirs(sync_dir)
    summary = {k: [] for k in ("running", "imported", "auto_exported", "cleaned_running",
                               "in_progress", "orphaned", "errors", "interrupted")}
    with locked_file(COLAB_LOCK_FILE):
        for stage in ("done", "failed", "running"):
            for bundle in _visible_bundle_dirs(dirs[stage]):
                try:
                    marker = read_marker(bundle, "pending" if stage == "running" else stage)
                    sid, jid = marker["session_id"], marker["job_id"]
                    if session_id and session_id != sid:
                        continue
                    job = get_job(sid, jid)
                    if not _matches(job, marker, dirs):
                        summary["orphaned"].append(bundle.name)
                        continue
                    if stage == "running":
                        if job["status"] in COLAB_ACTIVE_STATUSES:
                            _sync_running(bundle, marker, job, summary)
                        elif job.get("colab_imported_at") and delete_after_import and _rmtree_retry(bundle):
                            summary["cleaned_running"].append(bundle.name)
                        continue

                    if job["status"] in COLAB_ACTIVE_STATUSES:
                        job = _import_result(bundle, marker, job, dirs, summary)
                    if not job.get("colab_imported_at") or job.get("colab_source_stage") != stage:
                        summary["orphaned"].append(bundle.name)
                        continue
                    # A complete transfer with invalid calculation outputs still needs inspection.
                    if stage == "done" and job["status"] != "completed":
                        summary["errors"].append(f"{sid}/{jid}: outputs failed validation. Drive copy retained.")
                        continue
                    if delete_after_import and not _rmtree_retry(bundle):
                        summary["errors"].append(f"{sid}/{jid}: Drive cleanup pending")
                except IncompleteTransfer:
                    summary["in_progress"].append(bundle.name)
                except Exception as exc:
                    summary["errors"].append(f"{bundle.name}: {type(exc).__name__}: {exc}")
    return summary
