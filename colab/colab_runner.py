"""Google Colab Drive-queue runner for MolScout (Multi-MLIP + GPU4PySCF).

Reads v3 execution_request.json bundles exported by the on-prem MolScout GUI,
selects (and restores or builds on demand) the matching isolated Python 3.12
environment for each stage, runs them on local Colab SSD, and writes results
back to Drive (done/ or failed/) with a final COLAB_READY.json marker.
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
from typing import Callable

from colab_env_manager import (
    DEFAULT_ENV_ROOT,
    DEFAULT_SO3LR_REF,
    DEFAULT_TAURI_ROOT,
    GPU4PYSCF_ENV_KEYS,
    LOCAL_CUPY_CACHE_DIR,
    WORKER_TO_ENV,
    build_worker_env,
    ensure_environment,
    env_key_for_worker,
    get_env_spec,
    is_env_ready,
    sync_cupy_cache_from_drive,
    sync_cupy_cache_to_drive,
)

SUPPORTED_WORKERS = set(WORKER_TO_ENV)
IDLE_EXIT_CODE = 42


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read_request_config(work_dir: Path, req: dict) -> dict:
    args = req.get("arguments") or {}
    cfg_rel = args.get("config")
    candidates = []
    if cfg_rel:
        candidates.append(work_dir / cfg_rel)
    candidates.extend([work_dir / "runtime_config.json", work_dir / "submitted_config.json"])
    for path in candidates:
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, json.JSONDecodeError):
                pass
    return {}


def _requested_upet_sizes(work_dir: Path, req: dict) -> tuple[str, ...]:
    cfg = _read_request_config(work_dir, req)
    size = str(cfg.get("UPET_SIZE") or "s").strip().lower()
    return (size,) if size in {"s", "l"} else ("s",)


def _push_heartbeat(running_dir: Path, stdout_log: Path, req: dict, stage: str) -> None:
    from app_core.colab_transfer import STATUS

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
        if stdout_log.is_file():
            shutil.copy2(stdout_log, running_dir / "stdout.log")
    except OSError as exc:
        print(f"[Colab] Heartbeat delayed: {exc}", flush=True)


def _preflight_deferred_pyscf_profile(
    *,
    work_dir: Path,
    req: dict,
    repo_dir: Path,
    drive_root: Path,
    main_env_dir: Path,
    stdout_log: Path,
    running_dir: Path,
) -> int:
    """Validate pyscf_config.json before spending time on a non-PySCF primary MLIP."""
    py = main_env_dir / "bin" / "python"
    if not py.exists() or not (work_dir / "pyscf_config.json").is_file():
        return 0
    cfg = _read_request_config(work_dir, req)
    method = str(cfg.get("REFINE_CALC_TYPE") or "pyscf_high")
    if method not in {"pyscf", "pyscf_high"}:
        return 0

    check_code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from app_core.worker_contract import atomic_json, read_json\n"
        "from input_validation import split_issues, validate_pyscf_config_for_save\n"
        "p = Path(sys.argv[1]) / 'pyscf_config.json'\n"
        "s = read_json(p)\n"
        "errs, warns = split_issues(validate_pyscf_config_for_save(s, profiles=(sys.argv[2],)))\n"
        "for w in warns:\n"
        "    print(w, flush=True)\n"
        "if errs:\n"
        "    raise SystemExit('\\n'.join(errs))\n"
        "atomic_json(p, s)\n"
    )
    env = build_worker_env(
        repo_dir=repo_dir,
        drive_root=drive_root,
        worker_kind="main",
        env_dir=main_env_dir,
    )
    stdout_log.parent.mkdir(parents=True, exist_ok=True)
    with stdout_log.open("a", encoding="utf-8") as handle:
        handle.write(f"--- Colab stage: preflight_pyscf ({now_iso()}) ---\n")
        handle.flush()
        proc = subprocess.run(
            [str(py), "-c", check_code, str(work_dir), method],
            cwd=str(work_dir),
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
    _push_heartbeat(running_dir, stdout_log, req, "preflight_pyscf")
    return int(proc.returncode)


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
            if ret is None and (now - last_push) >= heartbeat_sec:
                _push_heartbeat(running_dir, stdout_log, req, stage)
                last_push = now
            if ret is not None:
                return int(ret)
            time.sleep(2.0)


def _resolve_stage_env(
    *,
    worker_kind: str,
    drive_root: Path,
    work_dir: Path,
    req: dict,
    running_dir: Path,
    stdout_log: Path,
    env_dir: Path | None,
    env_root: Path,
    tauri_root: Path,
    python_bin: Path | None,
    auto_setup: bool,
    install_tblite: bool,
    so3lr_ref: str,
    rebuild_envs: set[str],
    env_resolver: Callable[[str, dict], tuple[Path, Path]] | None,
) -> tuple[Path, Path]:
    """Return (resolved_env_dir, resolved_python_bin) for the requested worker kind."""
    env_key = env_key_for_worker(worker_kind)
    if env_resolver is not None:
        return env_resolver(worker_kind, req)

    if python_bin is not None:
        return (env_dir or env_root / env_key), python_bin

    main_env = env_dir if env_dir is not None else (env_root / "orbmol_gpu4pyscf")
    spec = get_env_spec(
        env_key,
        env_root=env_root,
        main_env_dir=main_env,
        tauri_root=tauri_root,
    )
    if not auto_setup:
        return spec.env_dir, spec.python_bin

    setup_stage = f"setup_{env_key}"
    force_rebuild = env_key in rebuild_envs
    upet_sizes = _requested_upet_sizes(work_dir, req) if env_key == "upet" else ("s",)

    stdout_log.parent.mkdir(parents=True, exist_ok=True)
    with stdout_log.open("a", encoding="utf-8") as handle:
        if force_rebuild or not is_env_ready(spec):
            handle.write(f"\n--- Colab stage: {setup_stage} ({now_iso()}) ---\n")
            handle.flush()
            _push_heartbeat(running_dir, stdout_log, req, setup_stage)
        ensured = ensure_environment(
            env_key,
            drive_root=drive_root,
            env_root=env_root,
            main_env_dir=main_env,
            tauri_root=tauri_root,
            rebuild=force_rebuild,
            install_tblite=install_tblite,
            so3lr_ref=so3lr_ref,
            upet_sizes=upet_sizes,
            log_handle=handle,
            heartbeat_cb=lambda: _push_heartbeat(running_dir, stdout_log, req, setup_stage),
        )
    rebuild_envs.discard(env_key)
    return ensured.env_dir, ensured.python_bin


def process_one_bundle(
    *,
    pending_bundle: Path,
    drive_root: Path,
    repo_dir: Path,
    env_dir: Path | None = None,
    work_root: Path,
    python_bin: Path | None = None,
    env_root: Path | None = None,
    tauri_root: Path = DEFAULT_TAURI_ROOT,
    auto_setup: bool = False,
    install_tblite: bool = True,
    so3lr_ref: str = DEFAULT_SO3LR_REF,
    rebuild_envs: set[str] | None = None,
    env_resolver: Callable[[str, dict], tuple[Path, Path]] | None = None,
) -> tuple[str, int]:
    from app_core.colab_transfer import RESULT_MARKER, STATUS, IncompleteTransfer, pack, read_marker, unpack

    resolved_env_root = env_root if env_root is not None else (
        env_dir.parent if env_dir is not None else DEFAULT_ENV_ROOT
    )
    active_rebuilds = rebuild_envs if rebuild_envs is not None else set()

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
    exit_code = 0
    try:
        write_json_atomic(running_dir / STATUS, {
            "schema_version": 1, "request_id": rid, "phase": "running",
            "stage": "primary", "updated_at": started,
        })
        if worker not in SUPPORTED_WORKERS:
            raise ValueError(f"Unsupported Colab worker {worker!r}")

        # Fail fast on invalid PySCF profiles when deferred DFT refinement is requested
        # and a GPU4PySCF environment is already available on local SSD.
        if req.get("deferred_refine") and auto_setup and env_resolver is None and python_bin is None:
            preflight_spec = None
            for candidate_key in (env_key_for_worker("main"), "orbmol_gpu4pyscf"):
                cand = get_env_spec(
                    candidate_key,
                    env_root=resolved_env_root,
                    main_env_dir=env_dir,
                    tauri_root=tauri_root,
                )
                if cand.python_bin.exists():
                    preflight_spec = cand
                    break
            if preflight_spec is not None:
                exit_code = _preflight_deferred_pyscf_profile(
                    work_dir=work_dir,
                    req=req,
                    repo_dir=repo_dir,
                    drive_root=drive_root,
                    main_env_dir=preflight_spec.env_dir,
                    stdout_log=stdout_log,
                    running_dir=running_dir,
                )

        stages = [("primary", worker, "app_core.container_worker")]
        if req.get("deferred_refine"):
            stages.append(("refinement", "main", "app_core.refinement_runner"))

        if exit_code == 0:
            for idx, (stage, kind, module) in enumerate(stages):
                stage_env_dir, stage_python = _resolve_stage_env(
                    worker_kind=kind,
                    drive_root=drive_root,
                    work_dir=work_dir,
                    req=req,
                    running_dir=running_dir,
                    stdout_log=stdout_log,
                    env_dir=env_dir,
                    env_root=resolved_env_root,
                    tauri_root=tauri_root,
                    python_bin=python_bin,
                    auto_setup=auto_setup,
                    install_tblite=install_tblite,
                    so3lr_ref=so3lr_ref,
                    rebuild_envs=active_rebuilds,
                    env_resolver=env_resolver,
                )
                stage_env_key = env_key_for_worker(kind)
                use_cupy_cache = (
                    stage_env_key in GPU4PYSCF_ENV_KEYS
                    and env_resolver is None
                    and python_bin is None
                )
                cupy_cache_dir = work_root / "cupy_cache" if use_cupy_cache else LOCAL_CUPY_CACHE_DIR
                if use_cupy_cache:
                    warmed = sync_cupy_cache_from_drive(drive_root, cupy_cache_dir)
                    if warmed:
                        print(f"[Colab] Warmed {warmed} cached CuPy kernel(s) onto local SSD", flush=True)
                print(
                    f"[Colab] {pending_bundle.name} | {kind} ({stage_env_key}) | {stage}",
                    flush=True,
                )
                env = build_worker_env(
                    repo_dir=repo_dir,
                    drive_root=drive_root,
                    worker_kind=kind,
                    env_dir=stage_env_dir,
                    cupy_cache_dir=cupy_cache_dir,
                )
                append_log = idx > 0 or stdout_log.is_file()
                try:
                    exit_code = run_stage_subprocess(
                        python_bin=stage_python,
                        module_name=module,
                        work_dir=work_dir,
                        running_dir=running_dir,
                        stdout_log=stdout_log,
                        env=env,
                        req=req,
                        stage=stage,
                        append_log=append_log,
                    )
                finally:
                    if use_cupy_cache:
                        saved_kernels = sync_cupy_cache_to_drive(drive_root, cupy_cache_dir)
                        if saved_kernels:
                            print(f"[Colab] Saved {saved_kernels} new CuPy kernel(s) to Drive cache", flush=True)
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


def has_unclaimed_pending_activity(drive_root: Path) -> bool:
    """Return True if queue/pending contains any unclaimed or staging bundle.

    Prevents the idle timer from firing while Google Drive is still uploading
    an input bundle or marker file.
    """
    pending_root = drive_root / "queue" / "pending"
    if not pending_root.is_dir():
        return False
    claims = drive_root / "queue" / ".claims"
    for entry in pending_root.iterdir():
        if not entry.is_dir():
            continue
        if entry.name.startswith(".staging_"):
            return True
        if entry.name.startswith("."):
            continue
        if not (claims / entry.name).exists():
            return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, required=True)
    parser.add_argument("--repo-dir", type=Path, required=True)
    parser.add_argument(
        "--env-dir",
        type=Path,
        default=None,
        help="Optional override for the primary orbmol_gpu4pyscf environment directory",
    )
    parser.add_argument(
        "--env-root",
        type=Path,
        default=DEFAULT_ENV_ROOT,
        help="Base directory for isolated MLIP virtual environments",
    )
    parser.add_argument("--tauri-root", type=Path, default=DEFAULT_TAURI_ROOT)
    parser.add_argument("--so3lr-ref", default=os.environ.get("MOLSCOUT_SO3LR_REF", DEFAULT_SO3LR_REF))
    parser.add_argument("--no-tblite", action="store_true", help="Skip installing tblite when building main env")
    parser.add_argument(
        "--no-auto-setup",
        action="store_true",
        help="Disable on-demand restore/build of missing MLIP environments",
    )
    parser.add_argument(
        "--rebuild-envs",
        nargs="*",
        default=[],
        help="Environment keys to force-rebuild on first use (e.g. tauri upet hyff)",
    )
    parser.add_argument("--work-root", type=Path, default=Path("/content/molscout_work"))
    parser.add_argument("--poll-seconds", type=float, default=15.0)
    parser.add_argument(
        "--idle-timeout-minutes",
        type=float,
        default=0.0,
        help=(
            "Exit with code 42 after this many consecutive idle minutes with no "
            "pending or syncing jobs (0 = disabled)."
        ),
    )
    parser.add_argument("--run-once", action="store_true", help="Drain current pending queue and exit")
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo_dir.resolve() / "app"))
    sys.path.insert(0, str(args.repo_dir.resolve() / "colab"))

    for sub in ("pending", "running", "done", "failed"):
        (args.drive_root / "queue" / sub).mkdir(parents=True, exist_ok=True)

    env_root = args.env_root
    if args.env_dir is not None and args.env_root == DEFAULT_ENV_ROOT:
        env_root = args.env_dir.parent
    rebuild_set = {name.strip() for name in args.rebuild_envs if name.strip()}
    idle_limit_sec = max(0.0, float(args.idle_timeout_minutes)) * 60.0

    print(
        f"[Colab] Watching {args.drive_root / 'queue' / 'pending'} "
        f"(workers={sorted(SUPPORTED_WORKERS)}, auto_setup={not args.no_auto_setup}, "
        f"run_once={args.run_once}, poll={args.poll_seconds}s, "
        f"idle_timeout={args.idle_timeout_minutes:g}m)",
        flush=True,
    )
    return watch_queue(
        drive_root=args.drive_root,
        repo_dir=args.repo_dir,
        env_dir=args.env_dir,
        env_root=env_root,
        tauri_root=args.tauri_root,
        work_root=args.work_root,
        poll_seconds=args.poll_seconds,
        run_once=args.run_once,
        idle_timeout_seconds=idle_limit_sec,
        auto_setup=not args.no_auto_setup,
        install_tblite=not args.no_tblite,
        so3lr_ref=args.so3lr_ref,
        rebuild_envs=rebuild_set,
    )


def watch_queue(
    *,
    drive_root: Path,
    repo_dir: Path,
    env_dir: Path | None,
    env_root: Path,
    tauri_root: Path,
    work_root: Path,
    poll_seconds: float = 15.0,
    run_once: bool = False,
    idle_timeout_seconds: float = 0.0,
    auto_setup: bool = True,
    install_tblite: bool = True,
    so3lr_ref: str = DEFAULT_SO3LR_REF,
    rebuild_envs: set[str] | None = None,
    process_fn=None,
) -> int:
    runner_fn = process_fn or process_one_bundle
    processed = 0
    failures = 0
    idle_since: float | None = None
    last_idle_log = 0.0

    while True:
        ready = find_ready_pending(drive_root)
        activity = bool(ready)
        if ready:
            for bundle in ready:
                try:
                    state, _ = runner_fn(
                        pending_bundle=bundle,
                        drive_root=drive_root,
                        repo_dir=repo_dir,
                        env_dir=env_dir,
                        env_root=env_root,
                        tauri_root=tauri_root,
                        work_root=work_root,
                        auto_setup=auto_setup,
                        install_tblite=install_tblite,
                        so3lr_ref=so3lr_ref,
                        rebuild_envs=rebuild_envs,
                    )
                    processed += int(state in {"failed", "done"})
                    failures += int(state == "failed")
                except Exception as exc:
                    failures += 1
                    print(f"[Colab] {bundle.name}: {type(exc).__name__}: {exc}", flush=True)
        if run_once:
            break

        if activity or has_unclaimed_pending_activity(drive_root):
            idle_since = None
            last_idle_log = 0.0
        elif idle_timeout_seconds > 0.0:
            now = time.monotonic()
            if idle_since is None:
                idle_since = now
                last_idle_log = now
                print(
                    f"[Colab] Queue is idle. Auto-stop timer started "
                    f"({idle_timeout_seconds / 60.0:g} min).",
                    flush=True,
                )
            else:
                elapsed = now - idle_since
                if elapsed >= idle_timeout_seconds:
                    print(
                        f"[Colab] Idle timeout reached ({elapsed / 60.0:.1f} min with no pending jobs). "
                        f"Processed {processed}, failed {failures}. Exiting with code {IDLE_EXIT_CODE}.",
                        flush=True,
                    )
                    return IDLE_EXIT_CODE
                if (now - last_idle_log) >= 60.0:
                    remaining = max(0.0, (idle_timeout_seconds - elapsed) / 60.0)
                    print(
                        f"[Colab] Idle {elapsed / 60.0:.1f}/{idle_timeout_seconds / 60.0:g} min "
                        f"(auto-stop in {remaining:.1f} min)...",
                        flush=True,
                    )
                    last_idle_log = now

        time.sleep(poll_seconds)

    print(f"[Colab] Processed {processed}, failed {failures}.", flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
