"""Prepare independent coordinate snapshots and a new job's settings."""
from __future__ import annotations

import io
import math
from pathlib import Path

from ase.io import read, write
from ase.io.trajectory import Trajectory, TrajectoryReader

from .additional_jobs import source_configuration
from .config import WORKFLOW_LABELS
from .json_submission import gui_defaults_from_config
from .worker_contract import read_json

# The follow-up label and the existing Submit preset have different purposes.
PATH_PRESETS = {
    "Path search": ("Lite workflow", {"initial_path", "ts_opt", "irc", "vib"}),
    "TS optimization": ("TS Opt", {"ts_opt"}),
    "TS optimization + IRC": ("IRC workflow only", {"ts_opt", "irc"}),
    "IRC from optimized TS": ("IRC", {"irc"}),
    "Vibration": ("VIB workflow only", {"vib"}),
}
CAT_PRESETS = ("Geometry optimization", "Single point", "CAT")
RELOAD_PRESET = "Reload same inputs"
ENV_KEYS = ("DEVICE", "PYTORCH_GPU_MEMORY_FRACTION", "THERMO_ATOMOSPHERE",
            "THERMO_EXTRA_CSV_COLUMNS", "SELLA_INTERNAL_MIN_ATOMS",
            "TAURI_RELEASE", "TAURI_LR_CUTOFF")
STRUCTURE_SUFFIXES = {".xyz", ".traj", ".extxyz"}
XYZ_SUFFIXES = {".xyz", ".extxyz"}


def _artifact_priority(path_text: str, preset: str | None = None) -> tuple[int, str]:
    """Return a sort key favoring chemically useful .xyz structures over animations."""
    lower = path_text.lower()
    name = Path(lower).name
    suffix = Path(lower).suffix

    is_vib = "_vib_" in name and suffix == ".xyz"
    is_ts_conv = name.endswith("_tsopt.xyz") and not name.endswith("_tsopt_unconverged.xyz")
    is_ts_unconv = name.endswith("_tsopt_unconverged.xyz")
    is_irc_end = name.endswith(("_forward.xyz", "_reverse.xyz"))
    is_opt_xyz = name.endswith("_opt.xyz") and not is_ts_conv and not is_ts_unconv
    is_optpoints_xyz = name == "optpoints.xyz"
    is_init_xyz = name == "init_path.xyz"
    is_irc_traj = name == "irc.traj"
    is_optpoints_traj = name == "optpoints.traj"
    is_init_traj = name == "init_path.traj"

    if is_vib:
        return (90, lower)

    if preset in ("TS optimization", "TS optimization + IRC", "IRC from optimized TS"):
        if is_ts_conv:
            return (0, lower)
        if is_ts_unconv:
            return (1, lower)
        if is_optpoints_xyz:
            return (2, lower)
        if is_irc_end:
            return (3, lower)
        if is_opt_xyz:
            return (4, lower)
        if is_init_xyz:
            return (5, lower)
        if suffix in XYZ_SUFFIXES:
            return (6, lower)
        if is_optpoints_traj:
            return (7, lower)
        if is_init_traj:
            return (8, lower)
        return (9, lower)

    if preset == "Geometry optimization":
        if is_irc_end:
            return (0, lower)
        if is_opt_xyz:
            return (1, lower)
        if is_ts_unconv:
            return (2, lower)
        if is_ts_conv:
            return (3, lower)
        if is_optpoints_xyz:
            return (4, lower)
        if is_init_xyz:
            return (5, lower)
        if suffix in XYZ_SUFFIXES:
            return (6, lower)
        return (8, lower)

    if preset == "Vibration":
        if is_opt_xyz:
            return (0, lower)
        if is_ts_conv:
            return (1, lower)
        if is_irc_end:
            return (2, lower)
        if is_optpoints_xyz:
            return (3, lower)
        if is_ts_unconv:
            return (4, lower)
        if suffix in XYZ_SUFFIXES:
            return (5, lower)
        return (8, lower)

    if preset == "CAT":
        if is_irc_traj:
            return (0, lower)
        if is_optpoints_traj:
            return (1, lower)
        if is_init_traj:
            return (2, lower)
        if suffix == ".traj":
            return (3, lower)
        if is_irc_end:
            return (4, lower)
        if is_ts_conv:
            return (5, lower)
        if is_opt_xyz:
            return (6, lower)
        if suffix in XYZ_SUFFIXES:
            return (7, lower)
        return (8, lower)

    # Default global priority across Follow-up: key .xyz outputs first, vib animations last.
    if is_ts_conv:
        return (0, lower)
    if is_irc_end:
        return (1, lower)
    if is_opt_xyz:
        return (2, lower)
    if is_optpoints_xyz:
        return (3, lower)
    if is_ts_unconv:
        return (4, lower)
    if is_init_xyz:
        return (5, lower)
    if suffix in XYZ_SUFFIXES:
        return (6, lower)
    if is_optpoints_traj:
        return (7, lower)
    if is_irc_traj:
        return (8, lower)
    if is_init_traj:
        return (9, lower)
    return (10, lower)


def artifact_choices(parent):
    root = Path(parent["output_dir"]).resolve()
    if not root.is_dir():
        return []
    files = [
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.suffix.lower() in STRUCTURE_SUFFIXES
        and p.is_file()
        and p.resolve().is_relative_to(root)
    ]
    return sorted(files, key=lambda name: _artifact_priority(name))


def order_artifacts_for_preset(available, preset=None, *, preferred=()):
    """Order available artifacts, pinning any explicit preferred files at the front."""
    ranked = sorted(available, key=lambda name: _artifact_priority(name, preset=preset))
    pinned = [item for item in preferred if item in available]
    return list(dict.fromkeys([*pinned, *ranked]))


def xyz_artifact_choices(available):
    """Return .xyz / .extxyz artifacts in priority order (for Follow-up preferred XYZ selector)."""
    return [item for item in available if Path(item).suffix.lower() in XYZ_SUFFIXES]


def _job_root_for(parent) -> Path:
    return Path(parent["output_dir"]).resolve().parent


def reload_source_configuration(parent) -> dict:
    """Recover the fullest available config even for queued/running/failed jobs."""
    job_root = _job_root_for(parent)
    merged: dict = {}
    for filename in ("submitted_config.json", "runtime_config.json"):
        data = read_json(job_root / filename)
        if isinstance(data, dict):
            merged.update(data)
    merged.update(source_configuration(parent))
    return merged


def original_input_records(parent) -> list[dict]:
    """Return reusable original structure input records from the job directory."""
    job_root = _job_root_for(parent)
    if not job_root.is_dir():
        return []

    records: list[dict] = []
    seen_paths: set[Path] = set()

    def _add(role: str, original_name: str, path: Path) -> None:
        try:
            resolved = path.resolve()
        except OSError:
            return
        if not resolved.is_file() or resolved.suffix.lower() not in STRUCTURE_SUFFIXES:
            return
        if not resolved.is_relative_to(job_root):
            return
        if resolved in seen_paths:
            return
        seen_paths.add(resolved)
        records.append({
            "role": role,
            "original_name": original_name or resolved.name,
            "path": resolved,
            "artifact": resolved.relative_to(job_root).as_posix(),
        })

    manifest = read_json(job_root / "job_manifest.json")
    for item in manifest.get("inputs", []) if isinstance(manifest, dict) else []:
        if not isinstance(item, dict):
            continue
        stored = item.get("stored_path")
        if not stored:
            continue
        candidate = Path(str(stored))
        if not candidate.is_absolute():
            candidate = job_root / candidate
        _add(str(item.get("role") or "input"), str(item.get("original_name") or candidate.name), candidate)

    if not records:
        for raw_path in parent.get("inputs", []) or []:
            candidate = Path(str(raw_path))
            if not candidate.is_absolute():
                candidate = job_root / candidate
            role = (
                "reactant" if candidate.name.lower().startswith("reactant")
                else "product" if candidate.name.lower().startswith("product")
                else "input"
            )
            _add(role, candidate.name, candidate)

    if not records and (job_root / "inputs").is_dir():
        for candidate in sorted((job_root / "inputs").iterdir()):
            role = (
                "reactant" if candidate.name.lower().startswith("reactant")
                else "product" if candidate.name.lower().startswith("product")
                else "input"
            )
            _add(role, candidate.name, candidate)

    return records


def select_frame(frames, how, index=0):
    if not len(frames):
        raise ValueError("Empty trajectory.")
    if how == "Last":
        index = len(frames) - 1
    elif how in ("Maximum energy", "Minimum energy"):
        energies = []
        for atoms in frames:
            result = getattr(atoms.calc, "results", {})
            value = result.get("energy", atoms.info.get("energy", atoms.info.get("tauri_energy_eV")))
            if value is None or not math.isfinite(float(value)):
                raise ValueError("Missing frame energy. Choose Last or Frame index.")
            energies.append(float(value))
        index = energies.index((max if how == "Maximum energy" else min)(energies))
    elif how != "Frame index":
        raise ValueError("Unknown frame selection.")
    if not 0 <= index < len(frames):
        raise ValueError(f"Frame index must be between 0 and {len(frames) - 1}.")
    return index


def snapshot(root, artifact, how, index, name):
    path = (root / artifact).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Invalid source artifact.")
    if path.suffix.lower() == ".traj":
        frames = Trajectory(str(path))
    else:
        try:
            frames = read(path, index=":", format="extxyz")
        except (ValueError, KeyError, IndexError):
            frames = read(path, index=":", format="xyz")
    try:
        buffer = io.StringIO()
        if how == "All frames":
            if not len(frames):
                raise ValueError("Empty trajectory.")
            numbers = frames[0].numbers
            for atoms in frames:
                if not (atoms.numbers.shape == numbers.shape and (atoms.numbers == numbers).all()):
                    raise ValueError("Inconsistent atom order in trajectory.")
                write(buffer, atoms, format="xyz")
            selected = {"frames": len(frames)}
        else:
            i = select_frame(frames, how, index)
            write(buffer, frames[i], format="xyz")
            selected = {"frame": i}
        return (name, buffer.getvalue().encode()), {"artifact": artifact, **selected}
    finally:
        if isinstance(frames, TrajectoryReader):
            frames.close()


def _base_inherited_values(parent, cfg, defaults):
    config = {
        "CALC_TYPE": parent.get("method") or cfg.get("CALC_TYPE") or "orbmol",
        "CHARGE": parent.get("charge", 0),
        "MULT": parent.get("mult", 1),
        "THERMO_TEMPERATURE": parent.get("temperature", 298.15),
        "TBLITE_METHOD": parent.get("tblite_method", "hybrid"),
        **cfg,
    }
    _, mapped = gui_defaults_from_config(config)
    values = {key: mapped.get(key, default) for key, default in defaults.items()}
    values.update(
        result_name="result.csv",
        population_export_mode="fast" if cfg.get("POPULATION_FAST_EXPORT") else "compatible",
        population_grid_level=cfg.get("POPULATION_GRID_LEVEL", 5),
        population_hirshfeld_xc=cfg.get("POPULATION_HIRSHFELD_XC", "PBE"),
    )
    if "POPULATION_ANALYSES" in cfg:
        for key in ("mulliken", "mbis", "hirshfeld"):
            values["population_" + key] = key in cfg["POPULATION_ANALYSES"]
    return values, mapped


def inherited_values(parent, cfg, preset, defaults, *, container):
    values, _ = _base_inherited_values(parent, cfg, defaults)
    if preset in CAT_PRESETS:
        values.update(do_opt=preset == "Geometry optimization", do_vib=False, do_refine=False)
    else:
        workflow, steps = PATH_PRESETS[preset]
        values["preset"] = workflow
        for key in values:
            if key.startswith("workflow_step_"):
                values[key] = key.removeprefix("workflow_step_") in steps
        # A pair represents a fresh path. Do not rerun a previous one-sided SCAN.
        values.update(
            init_path_method="NEB" if preset == "Path search" and cfg.get("INIT_PATH_METHOD") == "NEB" else "DMF",
            scan_mf_on=False,
            refine_input_on=preset == "Path search",
            pick_optpoints_on=True,
            opt_optpoints_again_on=False,
        )
    # Never schedule a comparison against an unavailable trajectory.
    if preset not in ("Geometry optimization", "IRC from optimized TS", "Vibration"):
        models = cfg.get("CROSS_BACKEND_MODELS") or []
        if container:
            values["cross_model"] = cfg.get("CROSS_WORKER_MODEL", "none")
            values["cross_source"] = "initial_path" if preset in CAT_PRESETS else "optpoints"
        elif values["method"] == "orbmol" and len(models) == 1:
            values.update(
                cross_model=models[0],
                cross_precision=cfg.get("CROSS_BACKEND_PRECISION", "float32"),
                cross_source="auto" if preset in CAT_PRESETS else cfg.get("CROSS_BACKEND_SOURCE", "auto"),
            )
    return values


def _infer_reload_target(parent, cfg, records, mapped) -> tuple[bool, str]:
    """Return (is_cat, submit_preset) for reloading the parent's original inputs."""
    workflow = str(parent.get("workflow") or "")
    init_method = str(cfg.get("INIT_PATH_METHOD") or "").upper()
    roles = [r["role"] for r in records]
    steps = parent.get("workflow_steps") if isinstance(parent.get("workflow_steps"), dict) else {}

    if (
        workflow in {"Concatenation & Batch", "Single-point Evaluation", "Energy Refinement"}
        or init_method == "CAT"
        or len(records) > 2
        or any(role.startswith("input_") for role in roles)
    ):
        return True, "Concatenation & Batch"

    if workflow in WORKFLOW_LABELS and workflow != "Figure refresh only":
        candidate = workflow
    elif mapped.get("preset") in WORKFLOW_LABELS and mapped.get("preset") != "Figure refresh only":
        candidate = str(mapped["preset"])
    else:
        do_path = bool(steps.get("initial_path", cfg.get("INIT_PATH_SEARCH_ON", False)))
        do_ts = bool(steps.get("ts_opt", cfg.get("TSOPT_ON", False)))
        do_irc = bool(steps.get("irc", cfg.get("IRC_ON", False)))
        do_vib = bool(steps.get("vib", cfg.get("VIB_ON", False)))
        do_refine = bool(steps.get("refine", cfg.get("REFINE_ENERGY_ON", False)))
        if do_path or "reactant" in roles or len(records) == 2:
            if do_refine:
                candidate = "Full workflow"
            elif do_ts or do_irc or do_vib:
                candidate = "Lite workflow"
            else:
                candidate = "Path only"
        elif do_ts and do_irc:
            candidate = "IRC workflow only"
        elif do_ts:
            candidate = "TS Opt"
        elif do_irc:
            candidate = "IRC"
        else:
            candidate = "VIB workflow only"

    # Reconcile preset input_mode with available input files.
    is_scan = init_method == "SCAN"
    if WORKFLOW_LABELS[candidate]["input_mode"] == "reactant_product" and len(records) < 2 and not is_scan:
        do_ts = bool(steps.get("ts_opt", cfg.get("TSOPT_ON", False)))
        do_irc = bool(steps.get("irc", cfg.get("IRC_ON", False)))
        if do_ts and do_irc:
            candidate = "IRC workflow only"
        elif do_ts:
            candidate = "TS Opt"
        elif do_irc:
            candidate = "IRC"
        else:
            candidate = "VIB workflow only"

    return False, candidate


def prepare_reload_same_inputs(parent, path_defaults, concat_defaults, *, container):
    """Build a Submit prefill draft that reloads the job's original inputs and settings.

    Works regardless of job status (queued, running, completed, failed, cancelled).
    """
    records = original_input_records(parent)
    if not records:
        raise ValueError("Original input files were not found for this job.")

    cfg = reload_source_configuration(parent)
    _, mapped = _base_inherited_values(parent, cfg, path_defaults)
    is_cat, submit_preset = _infer_reload_target(parent, cfg, records, mapped)
    defaults = concat_defaults if is_cat else path_defaults
    values, _ = _base_inherited_values(parent, cfg, defaults)
    values["result_name"] = str(parent.get("result_name") or "result.csv")

    steps = parent.get("workflow_steps") if isinstance(parent.get("workflow_steps"), dict) else {}
    workflow = str(parent.get("workflow") or "")
    init_method = str(cfg.get("INIT_PATH_METHOD") or values.get("init_path_method") or "DMF").upper()
    is_scan = init_method == "SCAN"

    if is_cat:
        selected_records = records
        if workflow == "Single-point Evaluation":
            values.update(do_opt=False, do_vib=False, do_refine=False)
        elif workflow == "Energy Refinement":
            values.update(do_opt=False, do_vib=False, do_refine=True)
        else:
            values.update(
                do_opt=bool(cfg.get("REFINE_INPUT_ON", values.get("do_opt", False))),
                do_vib=bool(steps.get("vib", cfg.get("VIB_ON", values.get("do_vib", False)))),
                do_refine=bool(steps.get("refine", cfg.get("REFINE_ENERGY_ON", values.get("do_refine", False)))),
            )
    else:
        values["preset"] = submit_preset
        mode = WORKFLOW_LABELS[submit_preset]["input_mode"]
        flag_map = (
            ("initial_path", "INIT_PATH_SEARCH_ON"),
            ("ts_opt", "TSOPT_ON"),
            ("irc", "IRC_ON"),
            ("vib", "VIB_ON"),
            ("refine", "REFINE_ENERGY_ON"),
        )
        for step_key, cfg_key in flag_map:
            if step_key in steps:
                values[f"workflow_step_{step_key}"] = bool(steps[step_key])
            elif cfg_key in cfg:
                values[f"workflow_step_{step_key}"] = bool(cfg[cfg_key])
        if mode != "reactant_product":
            values["workflow_step_initial_path"] = False

        if mode == "reactant_product":
            reactant = next((r for r in records if r["role"] == "reactant"), records[0])
            others = [r for r in records if r is not reactant]
            product = next((r for r in others if r["role"] == "product"), others[0] if others else None)
            selected_records = [reactant] if (is_scan or product is None) else [reactant, product]
        else:
            chosen = next((r for r in records if r["role"] == "input"), records[0])
            selected_records = [chosen]

    if container:
        values["cross_model"] = cfg.get("CROSS_WORKER_MODEL", "none")
        values["cross_source"] = "initial_path" if is_cat else cfg.get("CROSS_WORKER_SOURCE", "optpoints")
    else:
        models = cfg.get("CROSS_BACKEND_MODELS") or []
        if values.get("method") == "orbmol" and len(models) == 1:
            values.update(
                cross_model=models[0],
                cross_precision=cfg.get("CROSS_BACKEND_PRECISION", "float32"),
                cross_source="auto" if is_cat else cfg.get("CROSS_BACKEND_SOURCE", "auto"),
            )

    files: list[tuple[str, bytes]] = []
    sources: list[dict] = []
    for rec in selected_records:
        path: Path = rec["path"]
        files.append((rec["original_name"], path.read_bytes()))
        sources.append({
            "artifact": rec["artifact"],
            "role": rec["role"],
            "original_input": True,
        })

    job_root = _job_root_for(parent)
    note = str(parent.get("notes") or "").strip() or f"{parent.get('name') or parent['job_id']}_reload"
    return {
        "session_id": parent["session_id"],
        "parent_job_id": parent["job_id"],
        "name": note,
        "preset": RELOAD_PRESET,
        "cat": is_cat,
        "reload": True,
        "irc_from_ts": bool(cfg.get("IRC_FROM_TS", False) or submit_preset == "IRC"),
        "init_recalc": bool(cfg.get("INIT_RECALC_MODE_ON", False)),
        "values": values,
        "files": files,
        "sources": sources,
        "irc_sources": [],
        "irc_files": [],
        "pyscf_config": read_json(job_root / "pyscf_config.json"),
        "environment": {key: cfg[key] for key in ENV_KEYS if key in cfg},
    }


def prepare_followup(parent, preset, selections, defaults, *, container):
    root = Path(parent["output_dir"]).resolve()
    allowed = set(artifact_choices(parent))
    if not selections or any(a not in allowed for a, _, _ in selections):
        raise ValueError("Select an available structure.")
    if preset != "CAT" and len(selections) != (2 if preset == "Path search" else 1):
        raise ValueError("Incorrect number of inputs.")
    files, sources, irc_sources, irc_files = [], [], [], []
    for n, (artifact, how, index) in enumerate(selections):
        if how == "All frames" and preset not in ("Single point", "CAT"):
            raise ValueError("Select one frame per structure.")
        name = ("reactant.xyz", "product.xyz")[n] if preset == "Path search" else f"source_{n+1:03d}.xyz"
        file, source = snapshot(root, artifact, how, index, name)
        if preset == "CAT" and how == "All frames" and artifact.lower().endswith(".traj"):
            from .irc_jobs import source_record
            irc_sources.append(source_record(root, parent["job_id"], artifact))
            irc_files.append((name.replace(".xyz", ".traj"), (root / artifact).read_bytes()))
        files.append(file)
        sources.append(source)
    cfg = reload_source_configuration(parent)
    values = inherited_values(parent, cfg, preset, defaults, container=container)
    return {
        "session_id": parent["session_id"],
        "parent_job_id": parent["job_id"],
        "name": f"{parent.get('name') or parent['job_id']}_{preset}",
        "preset": preset,
        "cat": preset in CAT_PRESETS,
        "values": values,
        "files": files,
        "sources": sources,
        "irc_sources": irc_sources,
        "irc_files": irc_files,
        "pyscf_config": read_json(root.parent / "pyscf_config.json"),
        "environment": {key: cfg[key] for key in ENV_KEYS if key in cfg},
    }


def attach_parent(job, draft):
    if not draft:
        return None
    source = {
        "session_id": draft["session_id"],
        "job_id": draft["parent_job_id"],
        "preset": draft["preset"],
        "inputs": draft["sources"],
    }
    job.update(
        name=draft["name"],
        parent_job_id=source["job_id"],
        source_artifact=draft["sources"][0]["artifact"],
        source_inputs=draft["sources"],
    )
    init_recalc = bool(draft.get("init_recalc", True))
    job["config_overrides"].update(draft["environment"], INIT_RECALC_MODE_ON=init_recalc)
    return source
