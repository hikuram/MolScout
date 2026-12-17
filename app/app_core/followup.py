"""Prepare independent coordinate snapshots and a new job's settings."""
from __future__ import annotations

import io
import math
from pathlib import Path

from ase.io import read, write
from ase.io.trajectory import Trajectory, TrajectoryReader

from .additional_jobs import source_configuration
from .json_submission import gui_defaults_from_config
from .worker_contract import read_json

# The follow-up label and the existing Submit preset have different purposes.
PATH_PRESETS = {
    "Path search": ("Lite workflow", {"initial_path", "ts_opt", "irc", "vib"}),
    "TS optimization": ("IRC workflow only", {"ts_opt"}),
    "TS optimization + IRC": ("IRC workflow only", {"ts_opt", "irc"}),
    "IRC from optimized TS": ("IRC workflow only", {"irc"}),
    "Vibration": ("VIB workflow only", {"vib"}),
}
CAT_PRESETS = ("Geometry optimization", "Single point", "CAT")
ENV_KEYS = ("DEVICE", "PYTORCH_GPU_MEMORY_FRACTION", "THERMO_ATOMOSPHERE",
            "THERMO_EXTRA_CSV_COLUMNS", "SELLA_INTERNAL_MIN_ATOMS",
            "TAURI_RELEASE", "TAURI_LR_CUTOFF")


def artifact_choices(parent):
    root = Path(parent["output_dir"]).resolve()
    files = [p.relative_to(root).as_posix() for p in root.rglob("*")
             if p.suffix.lower() in {".xyz", ".traj", ".extxyz"}
             and p.is_file() and p.resolve().is_relative_to(root)]
    return sorted(files, key=lambda name: (not name.endswith(("_forward.xyz", "_reverse.xyz")),
                                            not name.endswith("_tsopt.xyz"), name))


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


def inherited_values(parent, cfg, preset, defaults, *, container):
    config = {"CALC_TYPE": parent.get("method", "orbmol"), "CHARGE": parent.get("charge", 0),
              "MULT": parent.get("mult", 1), "THERMO_TEMPERATURE": parent.get("temperature", 298.15),
              "TBLITE_METHOD": parent.get("tblite_method", "hybrid"), **cfg}
    _, mapped = gui_defaults_from_config(config)
    values = {key: mapped.get(key, default) for key, default in defaults.items()}
    values.update(result_name="result.csv",
                  population_export_mode="fast" if cfg.get("POPULATION_FAST_EXPORT") else "compatible",
                  population_grid_level=cfg.get("POPULATION_GRID_LEVEL", 5),
                  population_hirshfeld_xc=cfg.get("POPULATION_HIRSHFELD_XC", "PBE"))
    if "POPULATION_ANALYSES" in cfg:
        for key in ("mulliken", "mbis", "hirshfeld"):
            values["population_" + key] = key in cfg["POPULATION_ANALYSES"]
    if preset in CAT_PRESETS:
        values.update(do_opt=preset == "Geometry optimization", do_vib=False, do_refine=False)
    else:
        workflow, steps = PATH_PRESETS[preset]
        values["preset"] = workflow
        for key in values:
            if key.startswith("workflow_step_"):
                values[key] = key.removeprefix("workflow_step_") in steps
        # A pair represents a fresh path. Do not rerun a previous one-sided SCAN.
        values.update(init_path_method="NEB" if preset == "Path search" and cfg.get("INIT_PATH_METHOD") == "NEB" else "DMF",
                      scan_mf_on=False, refine_input_on=preset == "Path search",
                      pick_optpoints_on=True, opt_optpoints_again_on=False)
    # Never schedule a comparison against an unavailable trajectory.
    if preset not in ("Geometry optimization", "IRC from optimized TS", "Vibration"):
        models = cfg.get("CROSS_BACKEND_MODELS") or []
        if container:
            values["cross_model"] = cfg.get("CROSS_WORKER_MODEL", "none")
            values["cross_source"] = "initial_path" if preset in CAT_PRESETS else "optpoints"
        elif values["method"] == "orbmol" and len(models) == 1:
            values.update(cross_model=models[0], cross_precision=cfg.get("CROSS_BACKEND_PRECISION", "float32"),
                          cross_source="auto" if preset in CAT_PRESETS else cfg.get("CROSS_BACKEND_SOURCE", "auto"))
    return values


def prepare_followup(parent, preset, selections, defaults, *, container):
    if parent.get("status") != "completed":
        raise ValueError("Select a completed job.")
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
    cfg = source_configuration(parent)
    values = inherited_values(parent, cfg, preset, defaults, container=container)
    return {"session_id": parent["session_id"], "parent_job_id": parent["job_id"],
            "name": f"{parent.get('name') or parent['job_id']}_{preset}",
            "preset": preset, "cat": preset in CAT_PRESETS, "values": values,
            "files": files, "sources": sources, "irc_sources": irc_sources, "irc_files": irc_files,
            "pyscf_config": read_json(root.parent / "pyscf_config.json"),
            "environment": {key: cfg[key] for key in ENV_KEYS if key in cfg}}


def attach_parent(job, draft):
    if not draft:
        return None
    source = {"session_id": draft["session_id"], "job_id": draft["parent_job_id"],
              "preset": draft["preset"], "inputs": draft["sources"]}
    job.update(name=draft["name"], parent_job_id=source["job_id"],
               source_artifact=draft["sources"][0]["artifact"], source_inputs=draft["sources"])
    job["config_overrides"].update(draft["environment"], INIT_RECALC_MODE_ON=True)
    return source
