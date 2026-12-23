"""Shared queue operations."""

from __future__ import annotations

from .job_runner import start_job_process, sync_job_status, advance_refinement, stop_job
from .paths import WORKER_PID_FILE
from .session_manager import delete_job_files, get_job, get_session, list_jobs, reorder_session_jobs, save_job, save_session
from .system_monitor import storage_admission_status
from .storage import mutate_queue_state, read_queue_state
from .utils import now_iso, pid_is_running


def queue_key(session_id: str, job_id: str) -> str:
    return f"{session_id}:{job_id}"


def queue_snapshot() -> dict:
    return read_queue_state()


def enqueue_job(job: dict) -> dict:
    return enqueue_jobs([job])


def enqueue_jobs(jobs: list[dict]) -> dict:
    """Publish a group of independently staged jobs in one queue mutation."""
    from .colab_bridge import export_jobs_to_colab, get_colab_export_target
    colab_target = get_colab_export_target()
    if colab_target:
        try:
            export_jobs_to_colab(jobs, colab_target)
        except Exception as exc:
            # A published request remains active even if the next Drive rename failed.
            sent = []
            for item in jobs:
                saved = get_job(item["session_id"], item["job_id"])
                if saved and saved.get("status") in {"colab_pending", "colab_running"}:
                    sent.append(item["job_id"])
                elif saved and saved.get("status") == "queued":
                    save_job(dict(saved, status="failed", finished_at=now_iso(),
                                  completion_reason="colab_export_failed", status_message=str(exc)))
            detail = f" Already published: {', '.join(sent)}." if sent else ""
            raise ValueError(f"Colab export failed: {exc}.{detail}") from exc
        return read_queue_state()
    def mutator(state: dict):
        keys = [queue_key(job["session_id"], job["job_id"]) for job in jobs]
        if len(set(keys)) != len(keys) or state.get("running_job_id") in keys:
            raise ValueError("Duplicate or already running job in submission")
        state["jobs"] = [item for item in state["jobs"] if item.get("queue_key") not in keys]
        for key, job in zip(keys, jobs):
            job["status"] = "queued"
            save_job(job)
            state["jobs"].append({"queue_key": key, "job_id": job["job_id"],
                "session_id": job["session_id"], "status": "queued", "queued_at": now_iso()})
        return state
    return mutate_queue_state(mutator)


def remove_from_queue(session_id: str, job_id: str) -> dict:
    def mutator(state: dict):
        key = queue_key(session_id, job_id)
        state["jobs"] = [item for item in state["jobs"] if item.get("queue_key") != key]
        if state.get("running_job_id") == key:
            state["running_job_id"] = None
        return state

    return mutate_queue_state(mutator)


def queued_items_for_session(session_id: str) -> list[dict]:
    jobs = []
    state = read_queue_state()
    for item in state["jobs"]:
        if item["session_id"] == session_id and item["status"] == "queued":
            jobs.append(item)
    return jobs


def reorder_queue_for_session(session_id: str, job_ids: list[str]) -> None:

    def mutator(state: dict):
        queued = [item for item in state["jobs"] if item["status"] == "queued"]
        others = [item for item in state["jobs"] if item["status"] != "queued"]
        session_queue = [item for item in queued if item["session_id"] == session_id]
        remaining = [item for item in queued if item["session_id"] != session_id]
        ordered = []
        queued_by_id = {item["job_id"]: item for item in session_queue}
        for job_id in job_ids:
            if job_id in queued_by_id:
                ordered.append(queued_by_id.pop(job_id))
        ordered.extend(queued_by_id.values())
        state["jobs"] = others + ordered + remaining
        reorder_session_jobs(session_id, job_ids)
        for index, job_id in enumerate(job_ids):
            job = get_job(session_id, job_id)
            if job and job["status"] == "queued":
                job["queue_position"] = index + 1
                save_job(job)
        return state

    mutate_queue_state(mutator)


def delete_job_record(session_id: str, job_id: str) -> None:
    remove_from_queue(session_id, job_id)
    session = get_session(session_id)
    if session:
        session["job_order"] = [item for item in session.get("job_order", []) if item != job_id]
        save_session(session)
    delete_job_files(session_id, job_id)


def request_stop_job(session_id: str, job_id: str) -> str:
    result = "not_running"
    def mutator(state):
        nonlocal result
        job = get_job(session_id, job_id)
        if job and job.get("status") in {"running", "cancel_requested"}:
            job = sync_job_status(job)
            result = stop_job(job) if job.get("status") in {"running", "cancel_requested"} else "not_running"
        return state
    mutate_queue_state(mutator)
    return result


def delete_job_from_queue(session_id: str, job_id: str) -> str:
    result = "missing"
    def mutator(state):
        nonlocal result
        job = get_job(session_id, job_id)
        if not job:
            return state
        if job["status"] in {"colab_pending", "colab_running"}:
            result = "colab_active"
            return state
        job = sync_job_status(job)
        if job["status"] in {"running", "cancel_requested"}:
            job.update(delete_requested=True, delete_requested_at=now_iso())
            save_job(job)
            result = "deferred"
        else:
            key = queue_key(session_id, job_id)
            state["jobs"] = [i for i in state["jobs"] if i.get("queue_key") != key]
            if state.get("running_job_id") == key:
                state["running_job_id"] = None
            result = "deleted"
        return state
    mutate_queue_state(mutator)
    if result == "deleted":
        delete_job_record(session_id, job_id)
    return result


def sync_queue_state() -> dict:
    deferred_deletes: list[tuple[str, str]] = []

    def mutator(state: dict):
        running_id = state.get("running_job_id")
        if running_id:
            match = next((item for item in state["jobs"] if item.get("queue_key") == running_id), None)
            if match:
                job = get_job(match["session_id"], match["job_id"])
                if job:
                    synced = advance_refinement(sync_job_status(job))
                    match["status"] = synced["status"]
                    if synced["status"] not in {"running", "cancel_requested"}:
                        state["running_job_id"] = None
                        if synced["status"] == "completed" and not synced.get("delete_requested"):
                            from .additional_jobs import automatic_evaluation
                            try:
                                child = automatic_evaluation(synced)
                                if child and child.get("status") == "queued":
                                    key = queue_key(child["session_id"], child["job_id"])
                                    if not any(item.get("queue_key") == key for item in state["jobs"]):
                                        state["jobs"].append({"queue_key": key, "session_id": child["session_id"],
                                            "job_id": child["job_id"], "status": "queued", "queued_at": now_iso()})
                            except Exception as exc:
                                synced["cross_worker_status"] = f"Automatic evaluation not queued: {exc}"
                                save_job(synced)
                        if synced.get("delete_requested"):
                            deferred_deletes.append((synced["session_id"], synced["job_id"]))
            else:
                state["running_job_id"] = None
        state["jobs"] = [
            item
            for item in state["jobs"]
            if item["status"] in {"queued", "running", "cancel_requested"}
        ]
        if not any(item["status"] == "queued" for item in state["jobs"]):
            state["dispatch_hold"] = None
        return state

    state = mutate_queue_state(mutator)
    for session_id, job_id in deferred_deletes:
        delete_job_record(session_id, job_id)
    return state


def run_next_queued_job() -> dict:
    def mutator(state: dict):
        if state.get("running_job_id"):
            state["dispatch_hold"] = None
            return state
        next_item = next((item for item in state["jobs"] if item["status"] == "queued"), None)
        if not next_item:
            state["dispatch_hold"] = None
            return state

        admission = storage_admission_status()
        if not admission["allowed"]:
            existing_hold = state.get("dispatch_hold") or {}
            state["dispatch_hold"] = {
                "reason": admission["reason"],
                "code": admission["code"],
                "since": existing_hold.get("since") or now_iso(),
                "checked_at": now_iso(),
                "used_pct": admission["disk"].get("used_pct"),
                "free_gb": admission["disk"].get("free_gb"),
            }
            return state

        state["dispatch_hold"] = None
        job = get_job(next_item["session_id"], next_item["job_id"])
        if not job:
            state["jobs"] = [item for item in state["jobs"] if item.get("queue_key") != next_item.get("queue_key")]
            return state
        started = start_job_process(job)
        next_item["status"] = started["status"]
        if started["status"] in {"running", "cancel_requested"}:
            state["running_job_id"] = queue_key(started["session_id"], started["job_id"])
        return state

    return mutate_queue_state(mutator)


def worker_is_running() -> bool:
    if not WORKER_PID_FILE.exists():
        return False
    try:
        pid = int(WORKER_PID_FILE.read_text(encoding="utf-8").strip())
    except ValueError:
        WORKER_PID_FILE.unlink(missing_ok=True)
        return False
    if not pid_is_running(pid):
        WORKER_PID_FILE.unlink(missing_ok=True)
        return False

    cmdline_path = f"/proc/{pid}/cmdline"
    try:
        with open(cmdline_path, "rb") as handle:
            cmdline = handle.read().replace(b"\x00", b" ").decode("utf-8", errors="replace")
    except OSError:
        return True
    if "app_core.queue_worker" not in cmdline:
        WORKER_PID_FILE.unlink(missing_ok=True)
        return False
    return True
