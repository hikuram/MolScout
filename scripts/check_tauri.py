"""Run in the Tauri image; actual GPU and auxiliary observable smoke test."""
import argparse
import json
import numpy as np
from ase import Atoms
import default_config as g
from tauri_aux import make_tauri_calculator, ATOMIC_OBSERVABLES, ENERGY_TERMS, model_name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sizes', nargs='+', choices=['s', 'm', 'l'], default=['l'])
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    g.DEVICE = args.device
    g.CHARGE, g.MULT = 0, 1
    for size in args.sizes:
        g.TAURI_SIZE = size
        atoms = Atoms('H2', positions=[[0., 0., 0.], [0., 0., 0.74]])
        atoms.calc = make_tauri_calculator(atoms, auxiliary=True)
        energy = float(atoms.get_potential_energy())
        forces = np.asarray(atoms.get_forces())
        assert np.isfinite(energy) and forces.shape == (2, 3) and np.isfinite(forces).all()
        aux = atoms.calc.results['aux']
        sums = {}
        for name in ATOMIC_OBSERVABLES:
            a = np.asarray(aux[name]).reshape(-1)
            assert a.shape == (2,) and np.isfinite(a).all(), name
            sums[name] = float(a.sum())
        dipole = np.asarray(aux['dipole_vec']).reshape(3)
        assert np.isfinite(dipole).all()
        residual = energy - sum(sums[k] for k in ENERGY_TERMS)
        print(json.dumps({'model': model_name(), 'energy_eV': energy,
                          'force_norm': float(np.linalg.norm(forces)),
                          'charge_sum_e': sums['partial_charges'],
                          'decomposition_residual_eV': residual,
                          'observables': list(aux)}, ensure_ascii=False), flush=True)
        assert abs(sums['partial_charges']) < 1e-5, 'charge sum'
        assert abs(residual) < 1e-5, 'energy decomposition'


if __name__ == '__main__':
    main()
