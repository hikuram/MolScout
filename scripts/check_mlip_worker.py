#!/usr/bin/env python3
"""Real-device E/F and per-image ASE calculator smoke check (not DFT accuracy)."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from ase import Atoms

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'core'))
import default_config as g
from ase_calculators import make_calculator


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', choices=['orbmol', 'upet-omol', 'hyff-mol-pro'], required=True)
    p.add_argument('--variant', required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--alpb', default=None)
    args = p.parse_args()
    if args.method == 'orbmol' and args.variant not in {'v1', 'v2'}:
        p.error('OrbMol variant must be v1/v2')
    if args.method == 'hyff-mol-pro' and (args.variant != 'mol-pro' or args.alpb):
        p.error('HyFF variant must be mol-pro, vacuum only')
    if args.method == 'upet-omol' and (args.variant not in {'s', 'l'} or args.alpb):
        p.error('UPET variant must be s/l, vacuum only')
    import torch
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available')
    g.DEVICE = args.device
    g.CHARGE, g.MULT = 0, 1
    g.ORBMOL_VERSION = args.variant if args.method == 'orbmol' else 'v2'
    g.UPET_SIZE = args.variant if args.method == 'upet-omol' else 's'
    g.CALC_TYPE = args.method + ('+alpb' if args.alpb else '')
    if args.alpb:
        g.ALPB_SOLVENT = args.alpb
        g.TBLITE_METHOD = 'GFN2-xTB'
    a = Atoms('OH2', positions=[[0,0,0],[0.756,0,0.586],[-0.756,0,0.586]])
    b = a.copy()
    b.positions[1,0] += 0.05
    for frame in [a, b]:
        frame.info.update(charge=0, spin=1, spin_multiplicity=1)
        frame.calc = make_calculator(g.CALC_TYPE, frame, 'smoke')
    assert a.calc is not b.calc, 'ASE images must have independent calculator state'
    energies = []
    for frame in [a, b, a]:
        energy = float(frame.get_potential_energy())
        forces = np.asarray(frame.get_forces())
        assert np.isfinite(energy) and forces.shape == (3,3) and np.isfinite(forces).all()
        energies.append(energy)
        print(json.dumps({'energy_eV': energy, 'force_norm_eV_A': float(np.linalg.norm(forces))}))
    assert abs(energies[0] - energies[2]) < 1e-6, 'calculator cache changed across images'
    assert abs(energies[0] - energies[1]) > 1e-8, 'energy did not respond to a displaced atom'
    # Numerical consistency diagnostic; no model accuracy claim.
    f = float(a.get_forces()[1,0]); x = a.positions[1,0]
    h = 1e-3
    a.positions[1,0] = x+h; eplus = a.get_potential_energy()
    a.positions[1,0] = x-h; eminus = a.get_potential_energy()
    a.positions[1,0] = x
    print(json.dumps({'method': g.CALC_TYPE, 'variant': args.variant, 'torch': torch.__version__,
        'cuda': torch.version.cuda, 'analytic_force_eV_A': f,
        'finite_difference_force_eV_A': -(eplus-eminus)/(2*h),
        'device': args.device, 'gpu': torch.cuda.get_device_name() if args.device=='cuda' else None}))

if __name__ == '__main__':
    main()
