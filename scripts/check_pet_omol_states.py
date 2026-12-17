#!/usr/bin/env python3
"""Probe PET-OMol electronic-state inputs and ASE cache reuse, outside production jobs."""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

import numpy as np
from ase.build import molecule

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'core'))
from cross_backend import PET_OMOL_VERSION, _default_calculator_factory


def _evaluate(atoms):
    e = float(atoms.get_potential_energy())
    f = atoms.get_forces()
    if f.shape != (len(atoms), 3) or not np.isfinite(f).all() or not np.isfinite(e):
        raise ValueError("Invalid energy or forces")
    return e, f.copy()


def _matches(x, y):
    return abs(x[0] - y[0]) <= 1e-5 and np.allclose(x[1], y[1], rtol=0, atol=1e-5)


def check_states(calc):
    """Change only q or multiplicity from the same reference. Keep all coordinates fixed."""
    atoms = molecule('H2O')
    atoms.set_cell([20., 20., 20.])  # finite volume for stress, still nonperiodic
    atoms.calc = calc
    rows, fresh = [], []
    for charge, mult in [(0, 1), (2, 1), (0, 1), (0, 3), (1, 2), (-1, 2), (0, 1)]:
        atoms.info.update(charge=charge, spin_multiplicity=mult, spin=mult, multiplicity=mult)
        changes = calc.check_state(atoms)
        cached = _evaluate(atoms)
        calc.reset()
        value = _evaluate(atoms)
        fresh.append(value)
        rows.append(dict(charge=charge, multiplicity=mult, changes=list(changes),
                         energy_eV=value[0], force_norm_eV_A=float(np.linalg.norm(value[1])),
                         cached_energy_eV=cached[0],
                         max_force_difference_eV_A=float(np.max(np.abs(cached[1] - value[1]))),
                         matches_after_reset=_matches(cached, value)))
    return dict(states=rows, charge_response=not _matches(fresh[0], fresh[1]),
                multiplicity_response=not _matches(fresh[2], fresh[3]),
                repeat=all(_matches(fresh[0], fresh[i]) for i in (2, -1)),
                cache_safe_for_state_changes=all(r['matches_after_reset'] for r in rows[1:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size', required=True, choices=['s', 'l'])
    parser.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    parser.add_argument('--output', type=Path, help='Optional JSON report')
    args = parser.parse_args()
    import torch
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA requested but not available')
    name = 'pet-omol-' + args.size
    folder = Path(os.getenv('MOLSCOUT_UPET_CHECKPOINT_DIR', ROOT / '.cache/upet_models/models'))
    path = folder / f'{name}-v{PET_OMOL_VERSION}.ckpt'
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    calc = _default_calculator_factory(name, 'float64', args.device)
    inputs = sorted(calc.calculator._model.requested_inputs(use_new_names=True))
    report = dict(checkpoint=path.name, sha256=digest, device=args.device, requested_inputs=inputs,
                  versions={k: version(k) for k in ('upet', 'torch', 'ase', 'metatomic-ase', 'metatrain')},
                  **check_states(calc))
    data = json.dumps(report, indent=2, allow_nan=False)
    print(data)
    if args.output:
        args.output.write_text(data + '\n', encoding='utf-8')
    if not report['cache_safe_for_state_changes']:
        print('State changes at fixed geometry produced stale ASE results. Reset before reuse.', file=sys.stderr)
    if not ({'charge', 'spin_multiplicity'} <= set(inputs)
            and report['charge_response'] and report['multiplicity_response'] and report['repeat']):
        raise SystemExit('Fresh electronic-state response or repeatability check failed.')


if __name__ == '__main__':
    main()
