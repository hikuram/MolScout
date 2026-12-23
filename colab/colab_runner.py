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
import time
from datetime import datetime, timezone
from pathlib import Path

REQUEST = "execution_request.json"
STATUS = "execution_status.json"
META_FILE = "colab_meta.json"
READY_MARKER = "COLAB_READY.json"
SUPPORTED_WORKERS = {"orbmol", "main", "legacy"}


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def rmtree_with_retry(path: Path, *, attempts: int = 6, delay: float = 1.0) -> bool:
    """Reliably delete a Google Drive FUSE directory, retrying transient EBUSY/ENOTEMPTY."""
    if not path.exists():
        return True
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            shutil.rmtree(path)
            return True
        except FileNotFoundError:
            return True
        except OSError as exc:
            last_exc = exc
            # Remove individual files first so Drive FUSE sees an empty dir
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
                return True
            except FileNotFoundError:
                return True
            except OSError as exc2:
                last_exc = exc2
            time.sleep(delay * (attempt + 1))
    print(f"[Colab][Warn] Could not fully delete {path}: {last_exc}", flush=True)
    return not path.exists()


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
            # Only push heartbeat while still running so we don't write to running_dir
            # right before deleting it at job completion (avoids Drive FUSE races).
            if ret is None and (now - last_push) >= heartbeat_sec:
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
                try:
                    shutil.copy2(stdout_log, running_dir / "stdout.log")
                except OSError:
                    pass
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
    queue_root = drive_root / "queue"
    running_dir = queue_root / "running" / pending_bundle.name
    done_dir = queue_root / "done" / pending_bundle.name
    failed_dir = queue_root / "failed" / pending_bundle.name
    for d in (queue_root / "running", queue_root / "done", queue_root / "failed", work_root):
        d.mkdir(parents=True, exist_ok=True)

    # Copy bundle to fast local SSD first, then create a lightweight running/ status dir
    # (only metadata + heartbeat/log) instead of moving heavy input trees on Drive FUSE.
    work_dir = work_root / pending_bundle.name
    if work_dir.exists():
        shutil.rmtree(work_dir)
    shutil.copytree(pending_bundle, work_dir)
    (work_dir / READY_MARKER).unlink(missing_ok=True)

    if running_dir.exists():
        rmtree_with_retry(running_dir)
    running_dir.mkdir(parents=True, exist_ok=True)
    for meta_name in (REQUEST, META_FILE):
        src_meta = work_dir / meta_name
        if src_meta.is_file():
            shutil.copy2(src_meta, running_dir / meta_name)
    rmtree_with_retry(pending_bundle)

    req = read_json(work_dir / REQUEST)
    worker = str(req.get("worker") or "")
    rid = str(req.get("request_id") or "")
    deferred = bool(req.get("deferred_refine"))
    stdout_log = work_dir / "stdout.log"
    py = python_bin or (env_dir / "bin" / "python")

    write_json_atomic(
        running_dir / STATUS,
        {
            "schema_version": 1,
            "request_id": rid,
            "phase": "running",
            "stage": "primary",
            "updated_at": now_iso(),
        },
    )

    error_msg = ""
    exit_code = 1

    if worker not in SUPPORTED_WORKERS:
        error_msg = (
            f"Unsupported worker '{worker}' for this Colab notebook. "
            f"Supported: {sorted(SUPPORTED_WORKERS)}"
        )
        stdout_log.write_text(error_msg + "\n", encoding="utf-8")
        exit_code = 2
    else:
        print(
            f"[Colab] Starting {pending_bundle.name} | worker={worker} | deferred_refine={deferred}",
            flush=True,
        )
        env = build_worker_env(
            repo_dir=repo_dir,
            drive_root=drive_root,
            worker_kind=worker,
            env_dir=env_dir,
        )
        exit_code = run_stage_subprocess(
            python_bin=py,
            module_name="app_core.container_worker",
            work_dir=work_dir,
            running_dir=running_dir,
            stdout_log=stdout_log,
            env=env,
            req=req,
            stage="primary",
            append_log=False,
        )

        # Primary subprocess exited -> PyTorch/OrbMol VRAM is fully released before GPU4PySCF.
        if exit_code == 0 and deferred:
            print(f"[Colab] Starting deferred DFT refinement for {pending_bundle.name}", flush=True)
            env_dft = build_worker_env(
                repo_dir=repo_dir,
                drive_root=drive_root,
                worker_kind="main",
                env_dir=env_dir,
            )
            exit_code = run_stage_subprocess(
                python_bin=py,
                module_name="app_core.refinement_runner",
                work_dir=work_dir,
                running_dir=running_dir,
                stdout_log=stdout_log,
                env=env_dft,
                req=req,
                stage="refinement",
                append_log=True,
            )

    finished_at = now_iso()
    phase = "finished" if exit_code == 0 else "failed"
    write_json_atomic(
        work_dir / STATUS,
        {
            "schema_version": 1,
            "request_id": rid,
            "phase": phase,
            "exit_code": exit_code,
            "finished_at": finished_at,
            "updated_at": finished_at,
            "error": error_msg,
        },
    )

    dest = done_dir if exit_code == 0 else failed_dir
    if dest.exists():
        rmtree_with_retry(dest)
    staging_dest = dest.parent / f".uploading_{dest.name}"
    if staging_dest.exists():
        rmtree_with_retry(staging_dest)

    shutil.copytree(work_dir, staging_dest)
    staging_dest.rename(dest)
    # Write COLAB_READY.json last so the on-prem GUI only imports complete outputs.
    write_json_atomic(
        dest / READY_MARKER,
        {
            "stage": "done" if exit_code == 0 else "failed",
            "request_id": rid,
            "phase": phase,
            "exit_code": exit_code,
            "finished_at": finished_at,
        },
    )

    rmtree_with_retry(running_dir)
    shutil.rmtree(work_dir, ignore_errors=True)
    print(f"[Colab] Completed {pending_bundle.name} -> {dest.parent.name}/ (exit={exit_code})", flush=True)
    return dest.parent.name, exit_code


def find_ready_pending(drive_root: Path) -> list[Path]:
    pending_root = drive_root / "queue" / "pending"
    if not pending_root.is_dir():
        return []
    ready = []
    for entry in sorted(pending_root.iterdir()):
        if entry.is_dir() and not entry.name.startswith(".") and (entry / READY_MARKER).is_file():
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

    for sub in ("pending", "running", "done", "failed"):
        (args.drive_root / "queue" / sub).mkdir(parents=True, exist_ok=True)

    print(
        f"[Colab] Watching {args.drive_root / 'queue' / 'pending'} "
        f"(run_once={args.run_once}, poll={args.poll_seconds}s)",
        flush=True,
    )
    processed = 0
    while True:
        ready = find_ready_pending(args.drive_root)
        if ready:
            for bundle in ready:
                process_one_bundle(
                    pending_bundle=bundle,
                    drive_root=args.drive_root,
                    repo_dir=args.repo_dir,
                    env_dir=args.env_dir,
                    work_root=args.work_root,
                )
                processed += 1
            if args.run_once:
                break
        else:
            if args.run_once:
                print(f"[Colab] Queue empty (processed {processed} job(s)). Exiting.", flush=True)
                break
            time.sleep(args.poll_seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
