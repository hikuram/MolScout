"""IRC endpoint diagnostics. Frame indices are zero-based, energies in eV."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from ase.io import read


def aligned_rmsd(left, right, *, heavy=False):
    """Proper rotation only, with atom correspondence fixed by the input order."""
    if not np.array_equal(left.numbers, right.numbers):
        raise ValueError("Element order differs from optpoints.")
    mask = left.numbers > 1 if heavy else slice(None)
    a, b = left.positions[mask], right.positions[mask]
    if not len(a):
        return None
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    u, _, vt = np.linalg.svd(a.T @ b)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    return float(np.sqrt(np.sum((a @ (u @ vt) - b) ** 2) / len(a)))


def compare_endpoints(record, refs):
    if len(refs) < 2:
        return
    matrix = {}
    for direction, endpoint in record["endpoints"].items():
        atoms = read(endpoint["xyz"], format="xyz")
        matrix[direction] = {
            name: {"all_A": aligned_rmsd(atoms, target),
                   "heavy_A": aligned_rmsd(atoms, target, heavy=True)}
            for name, target in (("R", refs[0]), ("P", refs[-1]))
        }
    record["rmsd_to_optpoints"] = matrix
    if len(matrix) != 2:
        return
    f, r = matrix["forward"], matrix["reverse"]
    normal = f["R"]["all_A"] + r["P"]["all_A"]
    flipped = f["P"]["all_A"] + r["R"]["all_A"]
    if not np.isclose(normal, flipped, rtol=1e-7, atol=1e-8):
        record["assignment"] = ({"forward": "R", "reverse": "P"} if normal < flipped
                                else {"forward": "P", "reverse": "R"})
        record["preferred_path"] = "irc0" if normal < flipped else "irc1"


def write_summary(records, optpoints=None):
    refs = read(optpoints, index=":") if optpoints else []
    for record in records:
        try:
            compare_endpoints(record, refs)
        except (ValueError, OSError, np.linalg.LinAlgError) as exc:
            record["comparison_error"] = str(exc)
    data = {"reference": optpoints if len(refs) >= 2 else None, "paths": records}
    Path("irc_summary.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
