"""SO3LR Tauri calculator and optional, geometry-aligned observables export.

The original trajectories are never modified by the auxiliary pass. The
model's own energy decomposition is not a SAPT/DFT decomposition.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import default_config as g

ATOMIC_OBSERVABLES = (
    'partial_charges', 'a0_ratios', 'c6_ratios', 'nn_energy',
    'electrostatic_energy', 'dispersion_energy', 'nlh_repulsion',
    'electrostatic_energy_undamped', 'dispersion_energy_undamped',
)
ENERGY_TERMS = ('nn_energy', 'electrostatic_energy', 'dispersion_energy', 'nlh_repulsion')


def model_name():
    size = str(g.TAURI_SIZE).lower()
    release = str(g.TAURI_RELEASE)
    if size not in {'s', 'm', 'l'} or release not in {'2602', '2606'}:
        raise ValueError('Invalid Tauri model size/release')
    return f'so3lr-tauri-{size}-{release}'


def apply_electronic_state(atoms):
    # OrbMol uses spin; SO3LR uses multiplicity. Set both explicitly, including
    # on reread/copy of a structure and when a new calculator is attached.
    atoms.info['charge'] = float(g.CHARGE)
    atoms.info['multiplicity'] = int(g.MULT)
    atoms.info['spin'] = int(g.MULT)


def make_tauri_calculator(atoms, *, auxiliary=False):
    from jax import config
    config.update('jax_enable_x64', True)
    device = str(g.DEVICE).lower()
    if device not in {'cpu', 'cuda'}:
        raise ValueError('Tauri DEVICE must be cpu or cuda')
    # Explicit platform selection; do not silently fall back from GPU to CPU.
    config.update('jax_platforms', 'cpu' if device == 'cpu' else 'cuda')
    import jax
    backend = jax.default_backend()
    if device == 'cuda' and backend not in {'gpu', 'cuda'}:
        raise RuntimeError(f'Tauri CUDA requested but JAX backend is {backend}')
    from so3lr import So3lrCalculator
    apply_electronic_state(atoms)
    cutoff = float(g.TAURI_LR_CUTOFF)
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError('TAURI_LR_CUTOFF must be finite and positive')
    if np.any(atoms.pbc):
        raise ValueError('MolScout Tauri worker currently supports isolated molecules only')
    from run_metrics import instrument
    return instrument(So3lrCalculator(model=model_name(), lr_cutoff=cutoff,
                           calculate_stress=False, precision='float64',
                           has_aux=auxiliary,
                           observables=list(ATOMIC_OBSERVABLES) + ['dipole_vec'] if auxiliary else None))


def geometry_digest(atoms):
    h = hashlib.sha256()
    h.update(np.asarray(atoms.numbers, dtype='<i8').tobytes())
    h.update(np.asarray(atoms.positions, dtype='<f8').tobytes())
    h.update(np.asarray(atoms.cell, dtype='<f8').tobytes())
    h.update(np.asarray(atoms.pbc, dtype=np.uint8).tobytes())
    return h.hexdigest()


def selected_sources(root):
    """Stable source paths, not optimizer histories or derived XYZ duplicates."""
    candidates = [(Path(g.I_TRAJ), False), (Path('optpoints/optpoints.traj'), False)]
    candidates += [(p, False) for p in sorted(root.glob('*/irc.traj'))]
    # Use final frames of successful optimization trajectories, never XYZ
    # files that will later be moved by the artifact organizer.
    candidates += [(p, True) for p in sorted(root.glob('lmax_*_tsopt.traj'))
                   if p.with_suffix('.xyz').is_file()]
    if str(g.INIT_PATH_METHOD).upper() == 'CAT':
        candidates += [(p, True) for p in sorted(root.glob('frame_*_opt.traj'))
                       if p.with_suffix('.xyz').is_file()]
    seen = set()
    for candidate, last_only in candidates:
        path = (root / candidate).resolve()
        if path.is_file() and path.is_relative_to(root) and path not in seen:
            seen.add(path)
            yield path, last_only


def export_tauri_aux():
    from ase import Atoms
    from ase.io import iread, write
    from ase.io.trajectory import Trajectory
    from utils import log
    root = Path.cwd().resolve()
    out = root / 'tauri_aux'
    out.mkdir(exist_ok=True)
    rows, errors, series = [], [], []
    for source, last_only in selected_sources(root):
        rel = source.relative_to(root).as_posix()
        # Keep paths unique, even when separate IRC directories have identical basenames.
        target = out / (source.relative_to(root).with_suffix('').as_posix().replace('/', '__') + '.extxyz')
        tmp = target.with_suffix('.tmp')
        tmp.unlink(missing_ok=True)
        calc = None
        previous_numbers = None
        count = 0
        try:
            if last_only:
                with Trajectory(source) as trajectory:
                    frames = [(len(trajectory) - 1, trajectory[-1])] if len(trajectory) else []
            else:
                frames = enumerate(iread(source, index=':'))
            for index, original in frames:
                atoms = Atoms(numbers=original.numbers, positions=original.positions,
                              cell=original.cell, pbc=original.pbc)
                apply_electronic_state(atoms)
                signature = tuple(atoms.numbers)
                if calc is None or signature != previous_numbers:
                    calc = make_tauri_calculator(atoms, auxiliary=True)
                    previous_numbers = signature
                atoms.calc = calc
                energy = float(atoms.get_potential_energy())
                aux = calc.results['aux']
                row = {'source_trajectory': rel, 'source_frame': index,
                       'geometry_sha256': geometry_digest(original), 'model': model_name(),
                       'charge': int(g.CHARGE), 'multiplicity': int(g.MULT), 'energy_eV': energy,
                       'export_file': target.name, 'export_frame': count}
                for name in ATOMIC_OBSERVABLES:
                    a = np.asarray(aux[name], dtype=float).reshape(-1)
                    if a.shape != (len(atoms),) or not np.all(np.isfinite(a)):
                        raise ValueError(f'Unexpected Tauri observable shape/value: {name}')
                    atoms.set_array('tauri_' + name, a)
                    if 'energy' in name or name == 'nlh_repulsion':
                        row[name + '_eV'] = float(a.sum())
                dip = np.asarray(aux['dipole_vec'], dtype=float).reshape(3)
                if not np.isfinite(energy) or not np.all(np.isfinite(dip)):
                    raise ValueError('Nonfinite Tauri energy/dipole')
                row.update(dipole_x_eAng=float(dip[0]), dipole_y_eAng=float(dip[1]),
                           dipole_z_eAng=float(dip[2]), dipole_norm_eAng=float(np.linalg.norm(dip)),
                           charge_sum_e=float(np.sum(atoms.arrays['tauri_partial_charges'])))
                row['decomposition_residual_eV'] = energy - sum(row[name + '_eV'] for name in ENERGY_TERMS)
                if abs(row['decomposition_residual_eV']) > 1e-5 or abs(row['charge_sum_e'] - g.CHARGE) > 1e-5:
                    log('Warn', f'Tauri auxiliary consistency check: {rel} frame {index}')
                # Strip unrelated input metadata and cached results from the separate export.
                atoms.info = {'source_trajectory': rel, 'source_frame': index,
                              'geometry_sha256': row['geometry_sha256'], 'tauri_model': model_name(),
                              'charge': int(g.CHARGE), 'multiplicity': int(g.MULT),
                              **{('tauri_' + k): v for k, v in row.items() if k.endswith('_eV') or k.endswith('_eAng') or k == 'charge_sum_e'}}
                atoms.calc = None
                atoms.set_constraint()
                write(tmp, atoms, format='extxyz', append=True)
                rows.append(row)
                count += 1
        except Exception as exc:
            errors.append({'source_trajectory': rel, 'successful_frames': count,
                           'error': f'{type(exc).__name__}: {exc}'})
            log('Warn', f'Tauri auxiliary export stopped for {rel}: {exc}')
        if count:
            tmp.replace(target)
            series.append({'source_trajectory': rel, 'file': target.name, 'frames': count})
        else:
            tmp.unlink(missing_ok=True)
    if rows:
        with (out / 'tauri_aux_summary.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (out / 'tauri_aux_manifest.json').write_text(json.dumps({
        'schema_version': 1, 'model': model_name(), 'precision': 'float64',
        'lr_cutoff_A': float(g.TAURI_LR_CUTOFF), 'series': series, 'errors': errors,
        'source_frame_index_base': 0, 'energy_unit': 'eV', 'dipole_unit': 'e*Angstrom',
        'partial_charge_unit': 'e', 'ratio_unit': 'dimensionless',
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    log('I/O', f'Tauri auxiliary export: {len(rows)} frames, {len(errors)} source errors')
