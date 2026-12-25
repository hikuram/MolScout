"""Dynamic per-MLIP virtual environment manager for Google Colab (stdlib only).

Maps MolScout v3 worker kinds to isolated Python 3.12 virtual environments on
local Colab SSD, with Google Drive .tar.zst archive caching and persistent
model-weight caches:

  - orbmol / main / legacy -> orbmol_gpu4pyscf  (OrbMol + TBLite + PySCF/GPU4PySCF)
  - tauri                  -> tauri             (SO3LR Tauri, JAX CUDA 12, uv.lock)
  - upet                   -> upet              (UPET 0.3.1 / PET-OMol-S/L, Torch 2.12)
  - hyff                   -> hyff              (HyFF-Mol-Pro v1.5, Torch 2.7.1 cu128)
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Callable, Iterable, Sequence

DEFAULT_ENV_ROOT = Path("/opt/molscout_envs")
DEFAULT_TAURI_ROOT = Path("/opt/so3lr")
DEFAULT_TAURI_REVISION_FILE = Path("/opt/so3lr-revision.txt")
DEFAULT_SO3LR_REF = "main"

DEFAULT_MAIN_TORCH_SPEC = "torch==2.12.1"
DEFAULT_MAIN_TORCH_INDEX = "https://download.pytorch.org/whl/cu126"
DEFAULT_UPET_TORCH_SPEC = "torch==2.12.1"
DEFAULT_UPET_TORCH_INDEX = "https://download.pytorch.org/whl/cu126"
DEFAULT_HYFF_TORCH_SPEC = "torch==2.7.1"
DEFAULT_HYFF_TORCH_INDEX = "https://download.pytorch.org/whl/cu128"

ORBMOL_REF_DEFAULT = "main"
UPET_VERSION = "0.3.1"
NVALCHEMI_VERSION = "0.4.1"
HYFF_REV = "1dda2f365b10283dadb24752941e601a76778c2b"
HYFF_WEIGHTS_SHA256 = "ff790d86792a3dadc64c103ebbe752a1555f0693154119e39ffb0f717bf58d50"

UPET_CHECKPOINTS: dict[str, tuple[str, str]] = {
    "s": (
        "pet-omol-s-v1.0.0.ckpt",
        "9a78baeb288751490bb351371fc4df41505b7165b6f74ef2d61125d28fe3d298",
    ),
    "l": (
        "pet-omol-l-v1.0.0.ckpt",
        "aba2ca84306e9c51abe9172df05fb950507391c5412716c9a81883c320500093",
    ),
}

WORKER_TO_ENV: dict[str, str] = {
    "orbmol": "orbmol_gpu4pyscf",
    "main": "orbmol_gpu4pyscf",
    "legacy": "orbmol_gpu4pyscf",
    "tauri": "tauri",
    "upet": "upet",
    "hyff": "hyff",
}

ENV_KEYS: tuple[str, ...] = ("orbmol_gpu4pyscf", "tauri", "upet", "hyff")

COMMON_SCI_PACKAGES: tuple[str, ...] = (
    "ase>=3.28.0",
    "basis-set-exchange",
    "cyipopt>=1.6.1",
    "matplotlib>=3.10.0",
    "numpy>=2.1.0",
    "pandas>=2.2.0",
    "pillow>=11.0.0",
    "pydmf>=1.2.1",
    "pyscf>=2.13.0",
    "rmsd>=1.6.5",
    "scipy>=1.14.0",
    "seaborn>=0.13.2",
    "sella>=2.6.0",
)

TAURI_EXTRA_PACKAGES: tuple[str, ...] = (
    "pydmf>=1.2.1",
    "cyipopt>=1.6.1",
    "sella>=2.6.0",
    "pandas>=2.2.0",
    "matplotlib>=3.10.0",
    "seaborn>=0.13.2",
    "rmsd>=1.6.5",
    "pyscf>=2.13.0",
    "pillow>=11.0.0",
    "basis-set-exchange",
)

APT_MARKER = Path("/tmp/.molscout_colab_apt_ready")
READY_MARKER_NAME = ".molscout_env_ready"

ENV_IMPORT_PROBES: dict[str, str] = {
    "orbmol_gpu4pyscf": "import orb_models, pyscf",
    "tauri": "import so3lr",
    "upet": "import upet",
    "hyff": "import hyff",
}


@dataclass(frozen=True)
class EnvSpec:
    env_key: str
    env_dir: Path
    python_bin: Path
    archive_name: str
    archive_targets: tuple[Path, ...]
    tauri_root: Path | None = None
    tauri_revision_file: Path | None = None


def env_key_for_worker(worker_kind: str) -> str:
    if worker_kind not in WORKER_TO_ENV:
        raise ValueError(f"Unsupported Colab worker {worker_kind!r}")
    return WORKER_TO_ENV[worker_kind]


def get_env_spec(
    env_key: str,
    *,
    env_root: Path = DEFAULT_ENV_ROOT,
    main_env_dir: Path | None = None,
    tauri_root: Path = DEFAULT_TAURI_ROOT,
) -> EnvSpec:
    if env_key == "orbmol_gpu4pyscf":
        target = main_env_dir if main_env_dir is not None else (env_root / "orbmol_gpu4pyscf")
        return EnvSpec(
            env_key=env_key,
            env_dir=target,
            python_bin=target / "bin" / "python",
            archive_name="orbmol_gpu4pyscf.tar.zst",
            archive_targets=(target,),
        )
    if env_key == "tauri":
        rev_file = tauri_root.parent / "so3lr-revision.txt"
        venv_dir = tauri_root / ".venv"
        return EnvSpec(
            env_key=env_key,
            env_dir=venv_dir,
            python_bin=venv_dir / "bin" / "python",
            archive_name="tauri.tar.zst",
            archive_targets=(tauri_root, rev_file),
            tauri_root=tauri_root,
            tauri_revision_file=rev_file,
        )
    if env_key in {"upet", "hyff"}:
        target = env_root / env_key
        return EnvSpec(
            env_key=env_key,
            env_dir=target,
            python_bin=target / "bin" / "python",
            archive_name=f"{env_key}.tar.zst",
            archive_targets=(target,),
        )
    raise ValueError(f"Unknown Colab environment key: {env_key!r}")


def _ready_marker_path(spec: EnvSpec) -> Path:
    return spec.env_dir / READY_MARKER_NAME


def _cleanup_env_targets(spec: EnvSpec) -> None:
    for target in spec.archive_targets:
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
        elif target.is_file() or target.is_symlink():
            target.unlink(missing_ok=True)


def _mark_env_ready(spec: EnvSpec) -> None:
    _ready_marker_path(spec).write_text(f"{spec.env_key}\n", encoding="utf-8")


def is_env_ready(spec: EnvSpec) -> bool:
    """Return True only when the venv exists AND its key backend package is importable.

    Prevents a half-built environment left behind by a failed setup from being
    mistaken for a healthy environment on subsequent jobs.
    """
    if not spec.python_bin.exists():
        return False
    if spec.env_key == "hyff" and not (spec.env_dir / "bin" / "hyff").is_file():
        return False
    if _ready_marker_path(spec).is_file():
        return True
    probe = ENV_IMPORT_PROBES.get(spec.env_key)
    if not probe:
        return True
    try:
        res = subprocess.run(
            [str(spec.python_bin), "-c", probe],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if res.returncode == 0:
        try:
            _mark_env_ready(spec)
        except OSError:
            pass
        return True
    return False


def env_archive_path(drive_root: Path, env_key: str) -> Path:
    return drive_root / "envs" / f"{env_key}.tar.zst"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_cache_dirs(drive_root: Path) -> None:
    for rel in (
        ("envs",),
        ("cache", "huggingface"),
        ("cache", "torch"),
        ("cache", "upet_models", "models"),
        ("cache", "hyff"),
        ("queue", "pending"),
        ("queue", "running"),
        ("queue", "done"),
        ("queue", "failed"),
    ):
        drive_root.joinpath(*rel).mkdir(parents=True, exist_ok=True)


def run_logged_command(
    cmd: Sequence[str] | str,
    *,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
    shell: bool = False,
    log_handle=None,
    heartbeat_cb: Callable[[], None] | None = None,
    heartbeat_sec: float = 15.0,
) -> None:
    display = cmd if isinstance(cmd, str) else " ".join(map(str, cmd))
    header = f">> {display}\n"
    print(header, end="", flush=True)
    if log_handle is not None:
        log_handle.write(header)
        log_handle.flush()

    proc = subprocess.Popen(
        cmd if shell else [str(part) for part in cmd],
        shell=shell,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None

    last_hb = time.monotonic()
    for line in proc.stdout:
        print(line, end="", flush=True)
        if log_handle is not None:
            log_handle.write(line)
            log_handle.flush()
        if heartbeat_cb is not None and (time.monotonic() - last_hb) >= heartbeat_sec:
            heartbeat_cb()
            last_hb = time.monotonic()

    ret = proc.wait()
    if heartbeat_cb is not None:
        heartbeat_cb()
    if ret != 0:
        raise subprocess.CalledProcessError(ret, cmd)


def ensure_system_deps(
    *,
    need_git_lfs: bool = False,
    log_handle=None,
    heartbeat_cb: Callable[[], None] | None = None,
) -> None:
    has_base = APT_MARKER.is_file() and shutil.which("zstd") is not None
    has_lfs = (not need_git_lfs) or (
        subprocess.run(["git", "lfs", "version"], capture_output=True).returncode == 0
    )
    if has_base and has_lfs:
        return

    pkgs = [
        "build-essential",
        "gfortran",
        "pkg-config",
        "libblas-dev",
        "liblapack-dev",
        "coinor-libipopt1v5",
        "coinor-libipopt-dev",
        "libgomp1",
        "zstd",
        "git",
        "git-lfs",
        "ca-certificates",
    ]
    run_logged_command(
        "apt-get update -qq && apt-get install -y -qq " + " ".join(pkgs),
        shell=True,
        log_handle=log_handle,
        heartbeat_cb=heartbeat_cb,
    )
    APT_MARKER.write_text("ok\n", encoding="utf-8")


def ensure_uv(
    *,
    log_handle=None,
    heartbeat_cb: Callable[[], None] | None = None,
) -> str:
    uv_bin = shutil.which("uv")
    if uv_bin:
        ver = subprocess.run([uv_bin, "--version"], capture_output=True, text=True)
        if ver.returncode == 0:
            match = re.search(r"(\d+)\.(\d+)", ver.stdout)
            if match and (int(match.group(1)), int(match.group(2))) >= (0, 11):
                return uv_bin
    run_logged_command(
        ["pip", "install", "-q", "uv>=0.11.26"],
        log_handle=log_handle,
        heartbeat_cb=heartbeat_cb,
    )
    uv_bin = shutil.which("uv")
    if not uv_bin:
        raise RuntimeError("Failed to locate `uv` after installation.")
    return uv_bin


def register_cutensor_ldconfig(
    env_dir: Path,
    *,
    log_handle=None,
    heartbeat_cb: Callable[[], None] | None = None,
) -> None:
    so_files = list((env_dir / "lib").glob("python*/site-packages/**/libcutensor.so*"))
    if so_files:
        lib_dir = str(so_files[0].parent)
        Path("/etc/ld.so.conf.d/cutensor.conf").write_text(lib_dir + "\n", encoding="utf-8")
        run_logged_command(["ldconfig"], log_handle=log_handle, heartbeat_cb=heartbeat_cb)
        msg = f"[Colab] Registered cuTENSOR: {lib_dir}\n"
        print(msg, end="", flush=True)
        if log_handle is not None:
            log_handle.write(msg)
            log_handle.flush()


def _find_python_312(
    *,
    log_handle=None,
    heartbeat_cb: Callable[[], None] | None = None,
) -> str:
    for candidate in ("/usr/bin/python3.12", shutil.which("python3.12")):
        if candidate and Path(candidate).is_file():
            return str(Path(candidate).resolve())
    uv_bin = ensure_uv(log_handle=log_handle, heartbeat_cb=heartbeat_cb)
    proc = subprocess.run([uv_bin, "python", "find", "3.12"], capture_output=True, text=True)
    if proc.returncode == 0 and proc.stdout.strip() and Path(proc.stdout.strip()).exists():
        return proc.stdout.strip()
    run_logged_command(
        [uv_bin, "python", "install", "3.12"],
        log_handle=log_handle,
        heartbeat_cb=heartbeat_cb,
    )
    return subprocess.check_output([uv_bin, "python", "find", "3.12"], text=True).strip()


def repair_venv_python_symlink(
    env_dir: Path,
    *,
    log_handle=None,
    heartbeat_cb: Callable[[], None] | None = None,
) -> None:
    """Repair broken python symlinks if a cached venv referenced a missing uv-managed Python."""
    bin_dir = env_dir / "bin"
    py = bin_dir / "python"
    if py.exists():
        return
    if not py.is_symlink():
        return
    target = _find_python_312(log_handle=log_handle, heartbeat_cb=heartbeat_cb)
    for name in ("python", "python3", "python3.12"):
        link = bin_dir / name
        if link.is_symlink() and not link.exists():
            link.unlink()
            link.symlink_to(target)
    msg = f"[Colab] Repaired venv Python symlink in {env_dir} -> {target}\n"
    print(msg, end="", flush=True)
    if log_handle is not None:
        log_handle.write(msg)
        log_handle.flush()


def _archive_environment(
    spec: EnvSpec,
    drive_root: Path,
    *,
    log_handle=None,
    heartbeat_cb: Callable[[], None] | None = None,
) -> Path:
    archive_dest = env_archive_path(drive_root, spec.env_key)
    archive_dest.parent.mkdir(parents=True, exist_ok=True)
    local_tmp = Path(f"/content/.{spec.env_key}.tar.zst.tmp")
    drive_tmp = archive_dest.with_name(f".{archive_dest.name}.tmp")
    rel_targets = [str(p.resolve().relative_to("/")) for p in spec.archive_targets if p.exists()]
    if not rel_targets:
        raise FileNotFoundError(f"Nothing to archive for environment {spec.env_key}")
    try:
        run_logged_command(
            ["tar", "--zstd", "-cf", str(local_tmp), "-C", "/", *rel_targets],
            log_handle=log_handle,
            heartbeat_cb=heartbeat_cb,
        )
        shutil.copy2(local_tmp, drive_tmp)
        os.replace(drive_tmp, archive_dest)
    finally:
        local_tmp.unlink(missing_ok=True)
        drive_tmp.unlink(missing_ok=True)
    return archive_dest


def _restore_environment(
    spec: EnvSpec,
    archive: Path,
    *,
    log_handle=None,
    heartbeat_cb: Callable[[], None] | None = None,
) -> None:
    for target in spec.archive_targets:
        if target.is_dir():
            shutil.rmtree(target)
        elif target.is_file() or target.is_symlink():
            target.unlink()
    spec.env_dir.parent.mkdir(parents=True, exist_ok=True)
    run_logged_command(
        ["tar", "--zstd", "-xf", str(archive), "-C", "/"],
        log_handle=log_handle,
        heartbeat_cb=heartbeat_cb,
    )
    repair_venv_python_symlink(spec.env_dir, log_handle=log_handle, heartbeat_cb=heartbeat_cb)
    if not is_env_ready(spec):
        _cleanup_env_targets(spec)
        raise RuntimeError(
            f"Restored cache {archive} is incomplete or broken for '{spec.env_key}'. "
            f"Rebuild with REBUILD_ENVS=['{spec.env_key}']."
        )
    if spec.env_key == "orbmol_gpu4pyscf":
        register_cutensor_ldconfig(spec.env_dir, log_handle=log_handle, heartbeat_cb=heartbeat_cb)


def _create_venv_and_install_torch(
    uv_bin: str,
    spec: EnvSpec,
    *,
    torch_spec: str,
    torch_index: str,
    constraint_file: Path,
    log_handle=None,
    heartbeat_cb: Callable[[], None] | None = None,
) -> None:
    if spec.env_dir.exists():
        shutil.rmtree(spec.env_dir)
    spec.env_dir.parent.mkdir(parents=True, exist_ok=True)
    run_logged_command(
        [uv_bin, "venv", "--python", "3.12", "--python-preference", "system", str(spec.env_dir)],
        log_handle=log_handle,
        heartbeat_cb=heartbeat_cb,
    )
    py = str(spec.python_bin)
    run_logged_command(
        [uv_bin, "pip", "install", "--python", py, torch_spec, "--index-url", torch_index],
        log_handle=log_handle,
        heartbeat_cb=heartbeat_cb,
    )
    torch_ver = subprocess.check_output(
        [py, "-c", 'from importlib.metadata import version; print("torch==" + version("torch"))'],
        text=True,
    ).strip()
    constraint_file.write_text(torch_ver + "\n", encoding="utf-8")


def _build_orbmol_gpu4pyscf(
    spec: EnvSpec,
    drive_root: Path,
    *,
    install_tblite: bool = True,
    log_handle=None,
    heartbeat_cb: Callable[[], None] | None = None,
) -> None:
    uv_bin = ensure_uv(log_handle=log_handle, heartbeat_cb=heartbeat_cb)
    torch_spec = os.environ.get("MOLSCOUT_MAIN_TORCH_SPEC", DEFAULT_MAIN_TORCH_SPEC)
    torch_index = os.environ.get("MOLSCOUT_MAIN_TORCH_INDEX", DEFAULT_MAIN_TORCH_INDEX)
    orbmol_ref = os.environ.get("MOLSCOUT_ORBMOL_REF", ORBMOL_REF_DEFAULT)
    constraint_file = Path("/tmp/colab-torch-constraint.txt")

    _create_venv_and_install_torch(
        uv_bin,
        spec,
        torch_spec=torch_spec,
        torch_index=torch_index,
        constraint_file=constraint_file,
        log_handle=log_handle,
        heartbeat_cb=heartbeat_cb,
    )
    pkgs = [
        *COMMON_SCI_PACKAGES,
        "pyscf-dispersion",
        f"orb-models @ git+https://github.com/orbital-materials/orb-models.git@{orbmol_ref}",
        f"nvalchemi-toolkit-ops=={NVALCHEMI_VERSION}",
        "cupy-cuda12x",
        "cutensor-cu12",
        "gpu4pyscf-cuda12x",
    ]
    if install_tblite:
        pkgs.append("tblite>=0.6.0")
    run_logged_command(
        [
            uv_bin,
            "pip",
            "install",
            "--python",
            str(spec.python_bin),
            "--extra-index-url",
            torch_index,
            "--index-strategy",
            "unsafe-best-match",
            "-c",
            str(constraint_file),
            *pkgs,
        ],
        log_handle=log_handle,
        heartbeat_cb=heartbeat_cb,
    )
    register_cutensor_ldconfig(spec.env_dir, log_handle=log_handle, heartbeat_cb=heartbeat_cb)

    cache_env = os.environ.copy()
    cache_env["HF_HOME"] = str(drive_root / "cache" / "huggingface")
    run_logged_command(
        [
            str(spec.python_bin),
            "-c",
            'from orb_models.forcefield import pretrained; pretrained.orbmol_v2(device="cpu", precision="float64")',
        ],
        env=cache_env,
        log_handle=log_handle,
        heartbeat_cb=heartbeat_cb,
    )


def _build_tauri(
    spec: EnvSpec,
    drive_root: Path,
    *,
    so3lr_ref: str = DEFAULT_SO3LR_REF,
    log_handle=None,
    heartbeat_cb: Callable[[], None] | None = None,
) -> None:
    del drive_root
    assert spec.tauri_root is not None and spec.tauri_revision_file is not None
    uv_bin = ensure_uv(log_handle=log_handle, heartbeat_cb=heartbeat_cb)
    if spec.tauri_root.exists():
        shutil.rmtree(spec.tauri_root)
    spec.tauri_root.parent.mkdir(parents=True, exist_ok=True)

    run_logged_command(
        ["git", "clone", "https://github.com/general-molecular-simulations/so3lr.git", str(spec.tauri_root)],
        log_handle=log_handle,
        heartbeat_cb=heartbeat_cb,
    )
    run_logged_command(
        ["git", "checkout", so3lr_ref],
        cwd=spec.tauri_root,
        log_handle=log_handle,
        heartbeat_cb=heartbeat_cb,
    )
    run_logged_command(
        ["git", "lfs", "pull"],
        cwd=spec.tauri_root,
        log_handle=log_handle,
        heartbeat_cb=heartbeat_cb,
    )
    rev = subprocess.check_output(["git", "-C", str(spec.tauri_root), "rev-parse", "HEAD"], text=True).strip()
    spec.tauri_revision_file.write_text(rev + "\n", encoding="utf-8")

    run_logged_command(
        [
            uv_bin,
            "sync",
            "--locked",
            "--no-default-groups",
            "--extra",
            "cuda12",
            "--python",
            "3.12",
            "--python-preference",
            "system",
        ],
        cwd=spec.tauri_root,
        log_handle=log_handle,
        heartbeat_cb=heartbeat_cb,
    )
    models_dir = spec.tauri_root / "so3lr" / "models"
    if (models_dir / "SHA256SUMS").is_file():
        run_logged_command(
            ["sha256sum", "-c", "SHA256SUMS"],
            cwd=models_dir,
            log_handle=log_handle,
            heartbeat_cb=heartbeat_cb,
        )

    freeze_out = subprocess.check_output(
        [uv_bin, "pip", "freeze", "--python", str(spec.python_bin)],
        text=True,
    )
    constraints = [
        line for line in freeze_out.splitlines() if re.match(r"^[a-zA-Z0-9_.-]+==", line)
    ]
    constraint_file = Path("/tmp/so3lr-constraints.txt")
    constraint_file.write_text("\n".join(constraints) + "\n", encoding="utf-8")

    run_logged_command(
        [
            uv_bin,
            "pip",
            "install",
            "--python",
            str(spec.python_bin),
            "-c",
            str(constraint_file),
            *TAURI_EXTRA_PACKAGES,
        ],
        log_handle=log_handle,
        heartbeat_cb=heartbeat_cb,
    )
    run_logged_command(
        [
            str(spec.python_bin),
            "-c",
            "import inspect; from so3lr import So3lrCalculator; print(inspect.signature(So3lrCalculator))",
        ],
        log_handle=log_handle,
        heartbeat_cb=heartbeat_cb,
    )


def ensure_upet_checkpoints(
    drive_root: Path,
    python_bin: Path,
    sizes: Iterable[str] = ("s",),
    *,
    log_handle=None,
    heartbeat_cb: Callable[[], None] | None = None,
) -> Path:
    cache_base = drive_root / "cache" / "upet_models"
    models_dir = cache_base / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    for raw_size in sizes:
        size = str(raw_size).strip().lower()
        if size not in UPET_CHECKPOINTS:
            raise ValueError(f"Unknown PET-OMol size: {size!r}")
        filename, expected_sha = UPET_CHECKPOINTS[size]
        ckpt_path = models_dir / filename
        if ckpt_path.is_file() and sha256_file(ckpt_path) == expected_sha:
            continue
        msg = f"[Colab] Downloading PET-OMol-{size.upper()} checkpoint into Drive cache...\n"
        print(msg, end="", flush=True)
        if log_handle is not None:
            log_handle.write(msg)
            log_handle.flush()
        dl_script = (
            "from huggingface_hub import hf_hub_download; "
            f"hf_hub_download(repo_id='lab-cosmo/upet', filename='models/{filename}', "
            f"local_dir={str(cache_base)!r})"
        )
        run_logged_command(
            [str(python_bin), "-c", dl_script],
            log_handle=log_handle,
            heartbeat_cb=heartbeat_cb,
        )
        actual_sha = sha256_file(ckpt_path)
        if actual_sha != expected_sha:
            ckpt_path.unlink(missing_ok=True)
            raise ValueError(
                f"SHA-256 mismatch for {filename}: expected {expected_sha}, got {actual_sha}"
            )
    return models_dir


def _build_upet(
    spec: EnvSpec,
    drive_root: Path,
    *,
    upet_sizes: Iterable[str] = ("s",),
    log_handle=None,
    heartbeat_cb: Callable[[], None] | None = None,
) -> None:
    uv_bin = ensure_uv(log_handle=log_handle, heartbeat_cb=heartbeat_cb)
    torch_spec = os.environ.get("MOLSCOUT_UPET_TORCH_SPEC", DEFAULT_UPET_TORCH_SPEC)
    torch_index = os.environ.get("MOLSCOUT_UPET_TORCH_INDEX", DEFAULT_UPET_TORCH_INDEX)
    constraint_file = Path("/tmp/colab-upet-torch-constraint.txt")

    _create_venv_and_install_torch(
        uv_bin,
        spec,
        torch_spec=torch_spec,
        torch_index=torch_index,
        constraint_file=constraint_file,
        log_handle=log_handle,
        heartbeat_cb=heartbeat_cb,
    )
    pkgs = [
        *COMMON_SCI_PACKAGES,
        f"upet=={UPET_VERSION}",
        f"nvalchemi-toolkit-ops=={NVALCHEMI_VERSION}",
        "huggingface_hub",
    ]
    run_logged_command(
        [
            uv_bin,
            "pip",
            "install",
            "--python",
            str(spec.python_bin),
            "--extra-index-url",
            torch_index,
            "--index-strategy",
            "unsafe-best-match",
            "-c",
            str(constraint_file),
            *pkgs,
        ],
        log_handle=log_handle,
        heartbeat_cb=heartbeat_cb,
    )
    run_logged_command(
        [
            str(spec.python_bin),
            "-c",
            "from upet.ase import UPETCalculator; import inspect; print(inspect.signature(UPETCalculator))",
        ],
        log_handle=log_handle,
        heartbeat_cb=heartbeat_cb,
    )
    ensure_upet_checkpoints(
        drive_root,
        spec.python_bin,
        sizes=upet_sizes,
        log_handle=log_handle,
        heartbeat_cb=heartbeat_cb,
    )


def _download_hyff_source(
    hyff_rev: str,
    dest_dir: Path,
    *,
    log_handle=None,
    heartbeat_cb: Callable[[], None] | None = None,
) -> Path:
    """Download and extract the HyFF source subdirectory locally.

    Avoids uv's inability to infer archive format on extensionless GitHub
    codeload URLs (`.../tar.gz/<sha>#subdirectory=AI4Science/hyff`).
    """
    url = f"https://codeload.github.com/Tencent-Hunyuan/Hyra-results/tar.gz/{hyff_rev}"
    tarball = dest_dir / f"hyra-{hyff_rev}.tar.gz"
    msg = f"[Colab] Fetching HyFF source archive: {url}\n"
    print(msg, end="", flush=True)
    if log_handle is not None:
        log_handle.write(msg)
        log_handle.flush()
    urllib.request.urlretrieve(url, tarball)
    if heartbeat_cb is not None:
        heartbeat_cb()

    extract_root = dest_dir / "extracted"
    extract_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tarball, "r:gz") as tf:
        root_resolved = extract_root.resolve()
        for member in tf.getmembers():
            target = (root_resolved / member.name).resolve()
            if not target.is_relative_to(root_resolved):
                raise ValueError(f"Unsafe tar member: {member.name}")
        tf.extractall(extract_root)

    candidates = list(extract_root.glob("*/AI4Science/hyff"))
    if not candidates or not candidates[0].is_dir():
        raise FileNotFoundError(
            f"AI4Science/hyff subdirectory not found in archive for rev {hyff_rev}"
        )
    return candidates[0]


def ensure_hyff_weights(
    drive_root: Path,
    env_dir: Path,
    *,
    log_handle=None,
    heartbeat_cb: Callable[[], None] | None = None,
) -> Path:
    hyff_home = drive_root / "cache" / "hyff"
    hyff_home.mkdir(parents=True, exist_ok=True)
    weights = hyff_home / "checkpoints" / "mol-pro" / "weights.safetensors"
    if weights.is_file() and sha256_file(weights) == HYFF_WEIGHTS_SHA256:
        return hyff_home
    hyff_bin = env_dir / "bin" / "hyff"
    if not hyff_bin.is_file():
        raise RuntimeError(
            f"HyFF CLI not found at {hyff_bin}; the hyff environment is incomplete. "
            "Rebuild it with REBUILD_ENVS=['hyff']."
        )
    msg = "[Colab] Downloading HyFF-Mol-Pro v1.5 weights into Drive cache...\n"
    print(msg, end="", flush=True)
    if log_handle is not None:
        log_handle.write(msg)
        log_handle.flush()
    dl_env = os.environ.copy()
    dl_env["HYFF_HOME"] = str(hyff_home)
    dl_env["PATH"] = f"{env_dir / 'bin'}:{dl_env.get('PATH', '')}"
    run_logged_command(
        [str(hyff_bin), "download", "mol-pro"],
        env=dl_env,
        log_handle=log_handle,
        heartbeat_cb=heartbeat_cb,
    )
    if not weights.is_file():
        raise FileNotFoundError(f"HyFF weights not found after download: {weights}")
    actual_sha = sha256_file(weights)
    if actual_sha != HYFF_WEIGHTS_SHA256:
        weights.unlink(missing_ok=True)
        raise ValueError(
            f"SHA-256 mismatch for HyFF weights: expected {HYFF_WEIGHTS_SHA256}, got {actual_sha}"
        )
    return hyff_home


def _build_hyff(
    spec: EnvSpec,
    drive_root: Path,
    *,
    log_handle=None,
    heartbeat_cb: Callable[[], None] | None = None,
) -> None:
    uv_bin = ensure_uv(log_handle=log_handle, heartbeat_cb=heartbeat_cb)
    torch_spec = os.environ.get("MOLSCOUT_HYFF_TORCH_SPEC", DEFAULT_HYFF_TORCH_SPEC)
    torch_index = os.environ.get("MOLSCOUT_HYFF_TORCH_INDEX", DEFAULT_HYFF_TORCH_INDEX)
    hyff_rev = os.environ.get("MOLSCOUT_HYFF_REV", HYFF_REV)
    constraint_file = Path("/tmp/colab-hyff-torch-constraint.txt")

    _create_venv_and_install_torch(
        uv_bin,
        spec,
        torch_spec=torch_spec,
        torch_index=torch_index,
        constraint_file=constraint_file,
        log_handle=log_handle,
        heartbeat_cb=heartbeat_cb,
    )
    run_logged_command(
        [
            uv_bin,
            "pip",
            "install",
            "--python",
            str(spec.python_bin),
            "--extra-index-url",
            torch_index,
            "--index-strategy",
            "unsafe-best-match",
            "-c",
            str(constraint_file),
            *COMMON_SCI_PACKAGES,
        ],
        log_handle=log_handle,
        heartbeat_cb=heartbeat_cb,
    )
    with tempfile.TemporaryDirectory(prefix="hyff_src_") as tmp_dir:
        hyff_pkg_dir = _download_hyff_source(
            hyff_rev,
            Path(tmp_dir),
            log_handle=log_handle,
            heartbeat_cb=heartbeat_cb,
        )
        run_logged_command(
            [
                uv_bin,
                "pip",
                "install",
                "--python",
                str(spec.python_bin),
                "--extra-index-url",
                torch_index,
                "--index-strategy",
                "unsafe-best-match",
                "-c",
                str(constraint_file),
                str(hyff_pkg_dir),
                "safetensors==0.6.2",
            ],
            log_handle=log_handle,
            heartbeat_cb=heartbeat_cb,
        )
    run_logged_command(
        [str(spec.python_bin), "-c", "import hyff; print('HyFF import OK')"],
        log_handle=log_handle,
        heartbeat_cb=heartbeat_cb,
    )
    ensure_hyff_weights(
        drive_root,
        spec.env_dir,
        log_handle=log_handle,
        heartbeat_cb=heartbeat_cb,
    )


def ensure_environment(
    env_key: str,
    *,
    drive_root: Path,
    env_root: Path = DEFAULT_ENV_ROOT,
    main_env_dir: Path | None = None,
    tauri_root: Path = DEFAULT_TAURI_ROOT,
    rebuild: bool = False,
    install_tblite: bool = True,
    so3lr_ref: str = DEFAULT_SO3LR_REF,
    upet_sizes: Iterable[str] = ("s",),
    log_handle=None,
    heartbeat_cb: Callable[[], None] | None = None,
) -> EnvSpec:
    """Ensure the requested environment is ready on local SSD (restore or build + cache)."""
    ensure_cache_dirs(drive_root)
    spec = get_env_spec(
        env_key,
        env_root=env_root,
        main_env_dir=main_env_dir,
        tauri_root=tauri_root,
    )

    if not rebuild and is_env_ready(spec):
        if env_key == "orbmol_gpu4pyscf":
            register_cutensor_ldconfig(spec.env_dir, log_handle=log_handle, heartbeat_cb=heartbeat_cb)
        elif env_key == "upet":
            ensure_upet_checkpoints(
                drive_root,
                spec.python_bin,
                sizes=upet_sizes,
                log_handle=log_handle,
                heartbeat_cb=heartbeat_cb,
            )
        elif env_key == "hyff":
            ensure_hyff_weights(
                drive_root,
                spec.env_dir,
                log_handle=log_handle,
                heartbeat_cb=heartbeat_cb,
            )
        return spec
    if not rebuild and spec.python_bin.exists():
        warn_msg = (
            f"[Colab] Detected incomplete local '{env_key}' environment at {spec.env_dir}; "
            "cleaning up and rebuilding/restoring...\n"
        )
        print(warn_msg, end="", flush=True)
        if log_handle is not None:
            log_handle.write(warn_msg)
            log_handle.flush()
        _cleanup_env_targets(spec)

    ensure_system_deps(
        need_git_lfs=(env_key == "tauri"),
        log_handle=log_handle,
        heartbeat_cb=heartbeat_cb,
    )

    archive = env_archive_path(drive_root, env_key)
    if archive.is_file() and not rebuild:
        msg = f"[Colab] Restoring cached '{env_key}' environment from {archive} ...\n"
        print(msg, end="", flush=True)
        if log_handle is not None:
            log_handle.write(msg)
            log_handle.flush()
        _restore_environment(spec, archive, log_handle=log_handle, heartbeat_cb=heartbeat_cb)
        if env_key == "upet":
            ensure_upet_checkpoints(
                drive_root,
                spec.python_bin,
                sizes=upet_sizes,
                log_handle=log_handle,
                heartbeat_cb=heartbeat_cb,
            )
        elif env_key == "hyff":
            ensure_hyff_weights(
                drive_root,
                spec.env_dir,
                log_handle=log_handle,
                heartbeat_cb=heartbeat_cb,
            )
        return spec

    msg = f"[Colab] Building '{env_key}' environment on demand (first time only; caching to Drive)...\n"
    print(msg, end="", flush=True)
    if log_handle is not None:
        log_handle.write(msg)
        log_handle.flush()

    try:
        if env_key == "orbmol_gpu4pyscf":
            _build_orbmol_gpu4pyscf(
                spec,
                drive_root,
                install_tblite=install_tblite,
                log_handle=log_handle,
                heartbeat_cb=heartbeat_cb,
            )
        elif env_key == "tauri":
            _build_tauri(
                spec,
                drive_root,
                so3lr_ref=so3lr_ref,
                log_handle=log_handle,
                heartbeat_cb=heartbeat_cb,
            )
        elif env_key == "upet":
            _build_upet(
                spec,
                drive_root,
                upet_sizes=upet_sizes,
                log_handle=log_handle,
                heartbeat_cb=heartbeat_cb,
            )
        elif env_key == "hyff":
            _build_hyff(
                spec,
                drive_root,
                log_handle=log_handle,
                heartbeat_cb=heartbeat_cb,
            )
        else:
            raise ValueError(f"Unsupported environment key: {env_key!r}")
        _mark_env_ready(spec)
    except Exception:
        _cleanup_env_targets(spec)
        raise

    saved = _archive_environment(spec, drive_root, log_handle=log_handle, heartbeat_cb=heartbeat_cb)
    done_msg = f"[Colab] Built and cached '{env_key}' at {saved}\n"
    print(done_msg, end="", flush=True)
    if log_handle is not None:
        log_handle.write(done_msg)
        log_handle.flush()
    return spec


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
            "HF_HOME": str(drive_root / "cache" / "huggingface"),
            "TORCH_HOME": str(drive_root / "cache" / "torch"),
            "PATH": f"{env_dir / 'bin'}:{env.get('PATH', '')}",
        }
    )

    if worker_kind in {"orbmol", "main", "legacy"}:
        env["CUPY_ACCELERATORS"] = "cutensor,cub"
    elif worker_kind == "tauri":
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        env["JAX_ENABLE_X64"] = "true"
        env.pop("JAX_PLATFORM_NAME", None)
    elif worker_kind == "upet":
        env["MOLSCOUT_UPET_CHECKPOINT_DIR"] = str(drive_root / "cache" / "upet_models" / "models")
    elif worker_kind == "hyff":
        env["HYFF_HOME"] = str(drive_root / "cache" / "hyff")

    lib_candidates: list[str] = []
    for sp in (env_dir / "lib").glob("python*/site-packages"):
        for pattern in ("nvidia/cutensor/lib", "cutensor/lib", "tblite.libs"):
            cand = sp / pattern
            if cand.is_dir():
                lib_candidates.append(str(cand))
    if lib_candidates:
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(lib_candidates + ([existing] if existing else []))
    return env


def environment_status_rows(
    drive_root: Path,
    *,
    env_root: Path = DEFAULT_ENV_ROOT,
    main_env_dir: Path | None = None,
    tauri_root: Path = DEFAULT_TAURI_ROOT,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for key in ENV_KEYS:
        spec = get_env_spec(key, env_root=env_root, main_env_dir=main_env_dir, tauri_root=tauri_root)
        archive = env_archive_path(drive_root, key)
        if is_env_ready(spec):
            local_state = "ready"
        elif spec.python_bin.exists():
            local_state = "incomplete"
        else:
            local_state = "on-demand"
        if archive.is_file():
            size_mb = archive.stat().st_size / (1024 * 1024)
            cache_state = f"cached ({size_mb:.0f} MB)"
        else:
            cache_state = "not built yet"
        rows.append(
            {
                "env": key,
                "local_ssd": local_state,
                "drive_cache": cache_state,
                "python": str(spec.python_bin),
            }
        )
    return rows
