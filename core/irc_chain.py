"""Plan, thin and index ordered IRC segments without moving their coordinates."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import write

from irc_summary import aligned_rmsd

KCAL = 23.0605


def _energy(atoms):
    energy = getattr(atoms.calc, "results", {}).get("energy", atoms.info.get("energy"))
    return float(energy) * KCAL if energy is not None and math.isfinite(float(energy)) else None


def _orient(paths, first):
    # Each row keeps the best prefix ending with each possible direction.
    states = {r: (0., [r]) for r in (False, True) if first == "auto" or r == (first == "reverse")}
    for left, right in zip(paths, paths[1:]):
        states = {
            r: min((cost + aligned_rmsd(left[0 if prev else -1], right[-1 if r else 0]),
                    directions + [r]) for prev, (cost, directions) in states.items())
            for r in (False, True)
        }
    return min(states.values())[1]


def _retained(path, ts, opts):
    mode = opts.get("thin", "none")
    stride = int(opts.get("stride", 1))
    if mode not in ("none", "stride", "rmsd", "energy", "either") or stride < 1:
        raise ValueError("Invalid IRC thinning settings.")
    if mode in ("energy", "either") and any(_energy(a) is None for a in path):
        raise ValueError("Energy thinning needs an energy on every frame.")
    result = [0]
    for index in range(1, len(path) - 1):
        keep = index == ts or mode == "none" or (mode == "stride" and index % stride == 0)
        if not keep and mode in ("rmsd", "either"):
            keep = aligned_rmsd(path[result[-1]], path[index]) >= opts["step_A"]
        if not keep and mode in ("energy", "either"):
            a, b = _energy(path[result[-1]]), _energy(path[index])
            keep = abs(a - b) >= opts["step_kcal"]
        if keep:
            result.append(index)
    return [*result, len(path) - 1]


def plan_chain(paths, opts, charge, mult):
    sources = opts["sources"]
    if opts.get("first", "auto") not in {"auto", "forward", "reverse"}:
        raise ValueError("Invalid first segment direction.")
    if not paths or len(paths) != len(sources):
        raise ValueError("Expected one IRC source record per trajectory.")
    seen = set()
    notes = []
    ts_indices = []
    for n, (path, src) in enumerate(zip(paths, sources), 1):
        if len(path) < 3:
            raise ValueError(f"IRC {n}: at least three frames are required.")
        if src.get("identity"):
            if src["identity"] in seen:
                raise ValueError("An IRC and its reverse are the same path. Select only one orientation.")
            seen.add(src["identity"])
        for atoms in path:
            if not np.array_equal(atoms.numbers, paths[0][0].numbers) or np.any(atoms.pbc):
                raise ValueError(f"IRC {n}: molecular atom order or composition differs, or PBC is active.")
            info = atoms.info
            q = info.get("charge")
            m = info.get("multiplicity", info.get("spin_multiplicity", info.get("spin")))
            if (any(float(v) != charge for v in (src.get("charge"), q) if v is not None)
                    or any(float(v) != mult for v in (src.get("mult"), m) if v is not None)):
                raise ValueError(f"IRC {n}: charge or multiplicity differs from the CAT job.")
        if src.get("unconverged"):
            notes.append(f"IRC {n}: at least one endpoint did not converge.")
        ts = src.get("ts_frame")
        if ts is None:
            energies = [_energy(a) for a in path]
            if None in energies or energies.count(max(energies)) != 1:
                raise ValueError(f"IRC {n}: provide a TS index. No unique energy maximum.")
            ts = int(np.argmax(energies))
            notes.append(f"IRC {n}: TS inferred from source energy maximum at #{ts}.")
        if not 0 < ts < len(path) - 1:
            raise ValueError(f"IRC {n}: TS must be an interior frame. Specify its original index.")
        ts_indices.append(ts)

    directions = _orient(paths, opts.get("first", "auto"))
    segments, joins, mapping, frames = [], [], [], []
    for i, (original, reverse, source, ts) in enumerate(zip(paths, directions, sources, ts_indices)):
        path = original[::-1] if reverse else original
        ts_local = len(path)-1-ts if reverse else ts
        selected = _retained(path, ts_local, opts)
        start = len(frames)
        if i:
            a, b = frames[-1], path[0]
            rmsd = aligned_rmsd(a, b)
            comparable = bool(source.get("level")) and sources[i-1].get("level") == source["level"]
            ea, eb = _energy(a), _energy(b)
            de = abs(ea-eb) if comparable and ea is not None and eb is not None else None
            ok = (rmsd <= opts["join_A"] and de is not None and de <= opts["join_kcal"]
                  and not (source.get("unconverged") or sources[i-1].get("unconverged")))
            joins.append(dict(after_segment=i, rmsd_A=rmsd, abs_delta_kcal=de, same_level=comparable,
                              merged=ok, left_frame=start-1, right_frame=start-1 if ok else start))
            if ok:
                start -= 1
            else:
                notes.append(f"Junction {i}: kept both endpoints. Verify geometry, levels, energies and convergence.")
        segments.append({"ts_origin": "recorded" if source.get("ts_frame") is not None else "maximum",
                         **source, "segment": i+1, "reversed": reverse, "source_frames": len(original),
                         "source_ts": ts, "start": start, "end": start + len(selected)-1,
                         "ts_frame": start + selected.index(ts_local)})
        for j, idx in enumerate(selected):
            local = len(path)-1-idx if reverse else idx
            shared = j == 0 and start < len(frames)
            mapping.append(dict(global_frame=start+j, segment=i+1, source_job_id=source.get("job_id"),
                                original_file=source["artifact"], original_frame=local, shared=shared))
            if not shared:
                frames.append(path[idx])
    settings = {k: v for k, v in opts.items() if k != "sources"}
    return frames, mapping, dict(segments=segments, junctions=joins, warnings=notes, settings=settings,
                                source_frames=sum(map(len, paths)), retained_frames=len(frames))


def write_chain(paths, options, charge, mult):
    originals, mapping, plan = plan_chain(paths, options, charge, mult)
    frames = []
    for original, row in zip(originals, (r for r in mapping if not r["shared"]), strict=True):
        atoms = Atoms(numbers=original.numbers, positions=original.positions)
        atoms.info.update(row, charge=charge, spin=mult, multiplicity=mult, irc_point="-")
        frames.append(atoms)
    block = 1
    for i, segment in enumerate(plan["segments"]):
        if i and not plan["junctions"][i-1]["merged"]:
            block += 1
        for idx in range(segment["start"], segment["end"]+1):
            frames[idx].info["irc_block"] = block
    for point in stationary_points(plan):
        frames[point["frame"]].info["irc_point"] = point["label"]
    write("init_path.traj", frames)
    write("init_path.xyz", frames)
    with open("concat_mapping.csv", "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=mapping[0].keys())
        writer.writeheader()
        writer.writerows(mapping)
    return plan


def stationary_points(plan, energies=None):
    points = []

    def add(label, frame, start=None):
        row = dict(label=label, frame=frame)
        if energies is not None:
            row.update(relative_kcal=float(energies[frame]-energies[0]), energy_kcal=float(energies[frame]))
            if start is not None:
                row["barrier_kcal"] = float(energies[frame]-energies[start])
        points.append(row)

    last = len(plan["segments"])
    for i, seg in enumerate(plan["segments"], 1):
        if i == 1:
            add("R", seg["start"])
        elif not plan["junctions"][i-2]["merged"]:
            add(f"R{i}", seg["start"])
        add(f"TS{i}", seg["ts_frame"], seg["start"])
        if i == last:
            add("P", seg["end"])
        else:
            add(f"Int{i}" if plan["junctions"][i-1]["merged"] else f"P{i}", seg["end"])
    return points


def report_chain(plan, table, method, figures, output=".", suffix="", column="energy [kcal/mol]"):
    energies = table[column].to_numpy(dtype=float)
    if len(energies) != plan["retained_frames"] or not np.isfinite(energies).all():
        raise ValueError("Missing or unmatched IRC energies. Cannot build the energy profile.")
    points = stationary_points(plan, energies)
    shifted = []
    for seg in plan["segments"]:
        peak = seg["start"] + int(np.argmax(energies[seg["start"]:seg["end"]+1]))
        if energies[peak] > energies[seg["ts_frame"]] + 1e-6:
            shifted.append(dict(ts=f"TS{seg['segment']}", ts_frame=seg["ts_frame"], peak_frame=peak))
    data = {**plan, "method": method, "stationary_points": points, "shifted_peaks": shifted}
    out = Path(output)
    (out / f"irc_chain{suffix}.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    with (out / f"stationary_points{suffix}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["label","frame","energy_kcal","relative_kcal","barrier_kcal"])
        writer.writeheader()
        writer.writerows(points)
    if figures:
        from irc_plots import draw_chain
        draw_chain(data, energies-energies[0], out, suffix)


def report_refined(plan, table, method, figures, output="."):
    column = "energy_refine [kcal/mol]"
    if column in table and np.isfinite(table[column].to_numpy(dtype=float)).all():
        report_chain(plan, table, method, figures, output, "_refined", column)
    else:
        print("Incomplete refinement. No refined diagram generated.", flush=True)
