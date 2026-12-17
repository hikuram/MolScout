"""Read IRC provenance before staging, while source paths still identify jobs."""
from __future__ import annotations

from io import BytesIO
import re
from pathlib import Path

from ase.io.trajectory import Trajectory

from .worker_contract import read_json


def source_record(root, job_id, artifact):
    cfg = read_json(root / "resolved_config.json") or read_json(root / "Json/resolved_config.json")
    method = cfg.get("CALC_TYPE")
    source = dict(artifact=artifact, job_id=job_id, method=method,
                  charge=cfg.get("CHARGE"), mult=cfg.get("MULT"))
    summary = read_json(root / "irc_summary.json") or read_json(root / "Json/irc_summary.json")
    for path in summary.get("paths", []):
        for tr in path.get("trajectories", {}).values():
            if tr["file"] == artifact:
                source.update(ts_frame=tr["ts_frame"], identity=f"{job_id}/{path['ts_xyz']}",
                              unconverged=any(not e["converged"] for e in path["endpoints"].values()))
    if re.search(r"_irc[01]/irc\.traj$", artifact):
        source.setdefault("identity", job_id + "/" + artifact.rsplit("_irc", 1)[0])
    if "identity" in source and method:
        keys = {
            "orbmol": ("ORBMOL_VERSION",),
            "orbmol+alpb": ("ORBMOL_VERSION", "ALPB_SOLVENT", "TBLITE_METHOD", "TBLITE_ACCURACY"),
            "so3lr-tauri": ("TAURI_RELEASE", "TAURI_SIZE", "TAURI_LR_CUTOFF"),
            "upet-omol": ("UPET_SIZE",),
            "hyff-mol-pro": (),
        }
        if method in keys and all(k in cfg for k in keys[method]):
            source["level"] = {k: cfg[k] for k in ("CALC_TYPE", *keys[method])}
        elif method in ("pyscf", "pyscf_high"):
            profile = read_json(root.parent / "pyscf_config.json").get(method)
            if profile:
                source["level"] = {method: profile}
    return source


def prepare_chain(items, draft, settings, charge, mult):
    from irc_chain import plan_chain
    options = dict(settings)
    manual = options.pop("ts_indices", "").strip()
    indices = manual.split(",") if manual else [""] * len(items)
    if len(indices) != len(items):
        raise ValueError("Enter one TS index per trajectory, separated by commas.")
    paths, sources = [], []
    for i, item in enumerate(items):
        if not item.name.lower().endswith(".traj"):
            raise ValueError("Use complete .traj files for IRC stitching.")
        source = {"artifact": item.name}
        if draft:
            source = dict(draft["irc_sources"][i])
        elif isinstance(item, Path):
            root = next((p for p in item.parents if p.name == "run_output"), None)
            if root:
                source = source_record(root, root.parent.name, item.relative_to(root).as_posix())
        if indices[i].strip():
            source.update(ts_frame=int(indices[i]), ts_origin="manual")
        if not source.get("level") and options.get("same_level"):
            source["level"] = "user-confirmed"
        sources.append(source)
        with Trajectory(str(item) if isinstance(item, Path) else BytesIO(item.getvalue())) as traj:
            paths.append(list(traj))
    options["sources"] = sources
    _, _, plan = plan_chain(paths, options, charge, mult)
    return options, plan
