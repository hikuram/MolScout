"""Google Colab Drive-queue runner for MolScout (OrbMol + GPU4PySCF).

Reads v3 execution_request.json bundles exported by the on-prem MolScout GUI,
runs them on local Colab SSD using the isolated uv virtualenv, and writes
results back to Drive (done/ or failed/) with a final COLAB_READY.json marker.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

SUPPORTED_WORKERS = {"orbmol", "main", "legacy"}


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def build_worker_env(
    *,
    repo_dir: Path,
    drive_root: Path,
    worker_kind: str,
    env_dir: Path,
) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": f"{repo_dir / 'app'}:{repo_dir / 'core'}",
            "MOLSCOUT_WORKER_KIND": worker_kind,
            "MOLSCOUT_COLAB_RUNNER": "1",
            "SELLA_DISABLE_GPU": "1",
            "MPLBACKEND": "Agg",
            "PYTHONUNBUFFERED": "1",
            "CUPY_ACCELERATORS": "cutensor,cub",
            "HF_HOME": str(drive_root / "cache" / "huggingface"),
            "TORCH_HOME": str(drive_root / "cache" / "torch"),
            "PATH": f"{env_dir / 'bin'}:{env.get('PATH', '')}",
        }
    )
    lib_candidates = []
    for sp in (env_dir / "lib").glob("python*/site-packages"):
        for pattern in ("nvidia/cutensor/lib", "cutensor/lib", "tblite.libs"):
            cand = sp / pattern
            if cand.is_dir():
                lib_candidates.append(str(cand))
    if lib_candidates:
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(lib_candidates + ([existing] if existing else []))
    return env


def run_stage_subprocess(
    *,
    python_bin: Path,
    module_name: str,
    work_dir: Path,
    running_dir: Path,
    stdout_log: Path,
    env: dict[str, str],
    req: dict,
    stage: str,
    append_log: bool = False,
    heartbeat_sec: float = 15.0,
) -> int:
    from app_core.colab_transfer import STATUS
    mode = "a" if append_log else "w"
    stdout_log.parent.mkdir(parents=True, exist_ok=True)
    with stdout_log.open(mode, encoding="utf-8") as handle:
        prefix = "\n" if append_log else ""
        handle.write(f"{prefix}--- Colab stage: {stage} ({now_iso()}) ---\n")
        handle.flush()

        proc = subprocess.Popen(
            [str(python_bin), "-m", module_name, str(work_dir)],
            cwd=str(work_dir),
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
        )

        last_push = 0.0
        while True:
            ret = proc.poll()
            now = time.monotonic()
            if ret is None and (now - last_push) >= heartbeat_sec:
                try:
                    write_json_atomic(
                        running_dir / STATUS,
                        {
                            "schema_version": 1,
                            "request_id": req["request_id"],
                            "phase": "running",
                            "stage": stage,
                            "updated_at": now_iso(),
                        },
                    )
                    shutil.copy2(stdout_log, running_dir / "stdout.log")
                except OSError as exc:
                    print(f"[Colab] Heartbeat delayed: {exc}", flush=True)
                last_push = now
            if ret is not None:
                return int(ret)
            time.sleep(2.0)


def process_one_bundle(
    *,
    pending_bundle: Path,
    drive_root: Path,
    repo_dir: Path,
    env_dir: Path,
    work_root: Path,
    python_bin: Path | None = None,
) -> tuple[str, int]:
    from app_core.colab_transfer import RESULT_MARKER, STATUS, IncompleteTransfer, pack, read_marker, unpack

    queue = drive_root / "queue"
    running_dir = queue / "running" / pending_bundle.name
    for stage in ("running", "done", "failed"):
        (queue / stage).mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)
    # Verify before claiming. A partial Drive download must remain pending.
    try:
        marker = read_marker(pending_bundle, "pending")
        scratch = Path(tempfile.mkdtemp(prefix="job-", dir=work_root))
        work_dir = scratch / "work"
        try:
            req = unpack(pending_bundle, marker, work_dir)
        except Exception:
            shutil.rmtree(scratch, ignore_errors=True)
            raise
    except IncompleteTransfer as exc:
        print(f"[Colab] {pending_bundle.name}: {exc}", flush=True)
        return "pending", 0

    # One runner per sync root. Do not replay an old pending folder after Drive resync.
    claims = queue / ".claims"
    claims.mkdir(exist_ok=True)
    claim = claims / pending_bundle.name
    if claim.exists() or running_dir.exists():
        shutil.rmtree(scratch, ignore_errors=True)
        return "claimed", 0
    try:
        # Move first. A disconnect from here onwards leaves a recoverable input.
        pending_bundle.rename(running_dir)
        claim.touch(exist_ok=False)
    except OSError:
        shutil.rmtree(scratch, ignore_errors=True)
        raise

    started = now_iso()
    rid = req["request_id"]
    worker = req.get("worker")
    stdout_log = work_dir / "stdout.log"
    error_msg = ""
    try:
        write_json_atomic(running_dir / STATUS, {
            "schema_version": 1, "request_id": rid, "phase": "running",
            "stage": "primary", "updated_at": started,
        })
        if worker not in SUPPORTED_WORKERS:
            raise ValueError(f"Unsupported Colab worker {worker!r}")
        stages = [("primary", worker, "app_core.container_worker")]
        if req.get("deferred_refine"):
            stages.append(("refinement", "main", "app_core.refinement_runner"))
        for stage, kind, module in stages:
            print(f"[Colab] {pending_bundle.name} | {kind} | {stage}", flush=True)
            env = build_worker_env(repo_dir=repo_dir, drive_root=drive_root,
                                   worker_kind=kind, env_dir=env_dir)
            exit_code = run_stage_subprocess(
                python_bin=python_bin or env_dir / "bin" / "python", module_name=module,
                work_dir=work_dir, running_dir=running_dir, stdout_log=stdout_log,
                env=env, req=req, stage=stage, append_log=stage == "refinement",
            )
            if exit_code:
                break
    except Exception as exc:
        exit_code = 1
        error_msg = f"{type(exc).__name__}: {exc}"
        with stdout_log.open("a", encoding="utf-8") as handle:
            print(error_msg, file=handle)

    finished = now_iso()
    result_stage = "done" if exit_code == 0 else "failed"
    write_json_atomic(work_dir / STATUS, {
        "schema_version": 1, "request_id": rid, "started_at": started,
        "phase": "finished" if exit_code == 0 else "failed", "exit_code": exit_code,
        "finished_at": finished, "updated_at": finished, "error": error_msg,
        "code_revision": os.environ.get("MOLSCOUT_CODE_REVISION", ""),
    })
    archive = scratch / "result.zip"
    result = pack(work_dir, archive, req, result_stage)
    dest = queue / result_stage / pending_bundle.name
    upload = dest.with_name(".uploading_" + dest.name)
    upload.mkdir()
    shutil.copyfile(archive, upload / "result.zip")
    write_json_atomic(upload / RESULT_MARKER, result)
    upload.rename(dest)
    # Keep the original inputs until the GUI acknowledges this exact request.
    shutil.rmtree(scratch, ignore_errors=True)
    print(f"[Colab] Completed {pending_bundle.name} -> {result_stage}/ (exit={exit_code})", flush=True)
    return result_stage, exit_code


def find_ready_pending(drive_root: Path) -> list[Path]:
    from app_core.colab_transfer import INPUT_MARKER
    pending_root = drive_root / "queue" / "pending"
    if not pending_root.is_dir():
        return []
    ready = []
    for entry in sorted(pending_root.iterdir()):
        if entry.is_dir() and not entry.name.startswith(".") and (entry / INPUT_MARKER).is_file():
            if (drive_root / "queue" / ".claims" / entry.name).exists():
                continue
            ready.append(entry)
    return ready


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, required=True)
    parser.add_argument("--repo-dir", type=Path, required=True)
    parser.add_argument("--env-dir", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, default=Path("/content/molscout_work"))
    parser.add_argument("--poll-seconds", type=float, default=15.0)
    parser.add_argument("--run-once", action="store_true", help="Drain current pending queue and exit")
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo_dir.resolve() / "app"))

    for sub in ("pending", "running", "done", "failed"):
        (args.drive_root / "queue" / sub).mkdir(parents=True, exist_ok=True)

    print(
        f"[Colab] Watching {args.drive_root / 'queue' / 'pending'} "
        f"(run_once={args.run_once}, poll={args.poll_seconds}s)",
        flush=True,
    )
    processed = 0
    failures = 0
    while True:
        ready = find_ready_pending(args.drive_root)
        if ready:
            for bundle in ready:
                try:
                    state, _ = process_one_bundle(
                        pending_bundle=bundle,
                        drive_root=args.drive_root,
                        repo_dir=args.repo_dir,
                        env_dir=args.env_dir,
                        work_root=args.work_root,
                    )
                    processed += int(state in {"failed", "done"})
                    failures += int(state == "failed")
                except Exception as exc:
                    failures += 1
                    print(f"[Colab] {bundle.name}: {type(exc).__name__}: {exc}", flush=True)
        if args.run_once:
            break
        time.sleep(args.poll_seconds)
    print(f"[Colab] Processed {processed}, failed {failures}.", flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
