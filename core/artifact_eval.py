"""Fixed-geometry evaluation and exact VIB/refinement target handoff."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from ase import Atoms
from ase.io import read, write
from ase.io.trajectory import Trajectory
from ase.calculators.singlepoint import SinglePointCalculator

import default_config as g
from tauri_aux import geometry_digest

TARGET_DIR = 'refinement_targets'
THERMAL = 'thermal_corr_G [kcal/mol]'
G_REFINE = 'G_refine [kcal/mol] (HL//LL)'


def record_target(xyz, csv_path, row, correction, energy_ll):
    """Capture exactly the structure read by vib_img/refine_energy_img (not a nearby frame)."""
    from utils import read as read_structure
    atoms = read_structure(xyz)
    atoms.calc = None
    if energy_ll is not None and np.isfinite(energy_ll):
        atoms.calc = SinglePointCalculator(atoms, energy=float(energy_ll) / g.EV_TO_KCAL_MOL)
    atoms.info.update(charge=int(g.CHARGE), spin=int(g.MULT), multiplicity=int(g.MULT))
    path = Path(TARGET_DIR)
    path.mkdir(exist_ok=True)
    index_path = path / 'targets.json'
    records = json.loads(index_path.read_text()) if index_path.exists() else []
    frame = len(records)
    # Generic append can leave the ULM frame index at one entry (ASE 3.29).
    with Trajectory(str(path / 'targets.traj'), 'a' if records else 'w') as traj:
        traj.write(atoms)
    records.append({'frame': frame, 'geometry_sha256': geometry_digest(atoms),
                    'csv': Path(csv_path).as_posix(), 'row': int(row),
                    'thermal_corr_G_kcal_mol': float(correction) if correction is not None and np.isfinite(correction) else None,
                    'energy_LL_vib_kcal_mol': float(energy_ll) if energy_ll is not None and np.isfinite(energy_ll) else None,
                    'charge': int(g.CHARGE), 'multiplicity': int(g.MULT),
                    'method': g.CALC_TYPE, 'temperature_K': float(g.THERMO_TEMPERATURE)})
    index_path.write_text(json.dumps(records, indent=2, allow_nan=False) + '\n')


def _records(path):
    return json.loads(Path(path).read_text()) if path and Path(path).is_file() else []


def _correction(records, atoms, frame=None):
    digest = geometry_digest(atoms)
    matches = [r for r in records if r['geometry_sha256'] == digest
               and r['charge'] == int(g.CHARGE) and r['multiplicity'] == int(g.MULT)
               and (frame is None or r['frame'] == frame)]
    # Do not guess a correction when geometrically identical points have different assignments.
    if len(matches) != 1:
        return None
    return matches[0]


def evaluate(source, out, method, *, forces=False, auxiliary=False, thermal_records=None,
             source_job_id='', source_artifact='', result_name='result.csv', refinement=False,
             exact_target_series=False):
    """Re-evaluate fixed frames, never trust the source calculator cache as a new result."""
    from ase_calculators import make_calculator
    from tauri_aux import make_tauri_calculator, ATOMIC_OBSERVABLES, ENERGY_TERMS, apply_electronic_state
    from utils import log_ase_version

    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    log_ase_version(out)
    frames = read(str(source), index=':')
    if not frames:
        raise ValueError('No structures in evaluation source')
    records = _records(thermal_records)
    rows = []
    calc = None
    signature = None
    target = out / 'evaluated.traj'
    aux_path = out / 'observables.extxyz'
    for path in (target, aux_path):
        path.unlink(missing_ok=True)
    for i, original in enumerate(frames):
        from input_validation import validate_charge_spin, split_issues
        errors, _ = split_issues(validate_charge_spin(original, int(g.CHARGE), int(g.MULT), label=f'Frame {i}'))
        if errors:
            raise ValueError('; '.join(errors))
        if np.any(original.numbers <= 0) or np.any(original.pbc):
            raise ValueError(f'Frame {i}: dummy atoms or PBC unsupported in fixed-geometry evaluation')
        atoms = Atoms(numbers=original.numbers, positions=original.positions, cell=original.cell, pbc=original.pbc)
        atoms.info.update(charge=int(g.CHARGE), spin=int(g.MULT), multiplicity=int(g.MULT), spin_multiplicity=int(g.MULT))
        if method == 'so3lr-tauri':
            apply_electronic_state(atoms)
        base = out / f'frame_{i:05d}'
        t0 = perf_counter()
        new_signature = tuple(atoms.numbers)
        if calc is None or signature != new_signature or method.startswith('pyscf') or method == 'orbmol+alpb':
            calc = make_tauri_calculator(atoms, auxiliary=True) if method == 'so3lr-tauri' and auxiliary else make_calculator(method, atoms, str(base))
            signature = new_signature
        atoms.calc = calc
        energy = float(atoms.get_potential_energy())
        if not np.isfinite(energy):
            raise ValueError(f'Frame {i}: nonfinite energy')
        f = np.asarray(atoms.get_forces(apply_constraint=False)) if forces else None
        if f is not None and not np.all(np.isfinite(f)):
            raise ValueError(f'Frame {i}: nonfinite forces')
        row = {'source_job_id': source_job_id, 'source_artifact': source_artifact,
               'source_frame': i, 'geometry_sha256': geometry_digest(original),
               'charge': int(g.CHARGE), 'multiplicity': int(g.MULT), 'method': method,
               'energy [eV]': energy, 'energy [hartree]': energy * g.EV_TO_HARTREE,
               'energy [kcal/mol]': energy * g.EV_TO_KCAL_MOL,
               'time_evaluation [s]': perf_counter() - t0}
        source_charge = original.info.get('charge', g.CHARGE)
        source_mult = original.info.get('multiplicity', original.info.get('spin_multiplicity', original.info.get('spin', g.MULT)))
        try:
            same_state = float(source_charge) == int(g.CHARGE) and float(source_mult) == int(g.MULT)
        except (TypeError, ValueError):
            same_state = False
        if original.calc is not None and same_state:
            source_e = original.calc.results.get('energy')
            if source_e is not None and np.isfinite(source_e):
                row['source_energy [eV]'] = float(source_e)
        if f is not None:
            row['fmax [eV/Ang]'] = float(np.linalg.norm(f, axis=1).max())
        if method.startswith('pyscf'):
            from pyscf_exporter import _resolve_pyscf_method, export_pyscf_single_point
            try:
                mf = _resolve_pyscf_method(calc)
            except RuntimeError:
                mf = None
            if mf is not None and getattr(mf, 'converged', None) is not None and not bool(mf.converged):
                raise RuntimeError(f'Frame {i}: DFT SCF did not converge')
            if auxiliary or refinement:
                try:
                    export_pyscf_single_point(atoms, prefix=str(base) + '_refine',
                        population_analyses=g.POPULATION_ANALYSES, population_grid_level=g.POPULATION_GRID_LEVEL,
                        hirshfeld_xc=g.POPULATION_HIRSHFELD_XC, fast_export=g.POPULATION_FAST_EXPORT)
                except Exception as exc:
                    # As in the existing refinement path, electronic-structure
                    # exports are optional; retain a valid converged energy.
                    row['export_warning'] = str(exc)
                    print(f'[Warn] PySCF export failed for frame {i}: {exc}', flush=True)
        aux_atoms = atoms.copy()
        if auxiliary and method == 'so3lr-tauri':
            aux = calc.results['aux']
            for name in ATOMIC_OBSERVABLES:
                values = np.asarray(aux[name], dtype=float).reshape(-1)
                if values.shape != (len(atoms),) or not np.all(np.isfinite(values)):
                    raise ValueError(f'Frame {i}: invalid Tauri observable {name}')
                aux_atoms.set_array('tauri_' + name, values)
                if name in ENERGY_TERMS or name.endswith('_undamped'):
                    row[name + '_eV'] = float(values.sum())
            dip = np.asarray(aux['dipole_vec'], dtype=float).reshape(3)
            if not np.all(np.isfinite(dip)):
                raise ValueError(f'Frame {i}: nonfinite dipole')
            row.update(dipole_x_eAng=float(dip[0]), dipole_y_eAng=float(dip[1]), dipole_z_eAng=float(dip[2]),
                       charge_sum_e=float(aux_atoms.arrays['tauri_partial_charges'].sum()),
                       decomposition_residual_eV=energy - sum(row[n + '_eV'] for n in ENERGY_TERMS))
        if refinement:
            rec = _correction(records, original, i if exact_target_series else None)
            if exact_target_series and rec is None:
                raise ValueError(f'Frame {i}: refinement target identity mismatch')
            correction = rec.get('thermal_corr_G_kcal_mol') if rec else None
            row[THERMAL] = correction
            row[G_REFINE] = energy * g.EV_TO_KCAL_MOL + correction if correction is not None else None
            if rec:
                row.update(thermal_method=rec['method'], thermal_temperature_K=rec['temperature_K'])
        atoms.info.update(source_frame=i, geometry_sha256=row['geometry_sha256'])
        atoms.calc = SinglePointCalculator(atoms, energy=energy, **({'forces': f} if f is not None else {}))
        with Trajectory(str(target), 'a' if i else 'w') as traj:
            traj.write(atoms)
        if auxiliary and method == 'so3lr-tauri':
            aux_atoms.info.update(source_trajectory=source_artifact, source_frame=i,
                                  geometry_sha256=row['geometry_sha256'], tauri_energy_eV=energy)
            aux_atoms.info.update({'tauri_' + k: v for k, v in row.items()
                                  if k.endswith('_eV') or k.endswith('_eAng') or k == 'charge_sum_e'})
            write(aux_path, aux_atoms, format='extxyz', append=i > 0)
        row['time_evaluation [s]'] = perf_counter() - t0
        rows.append(row)
        pd.DataFrame(rows).to_csv(out / result_name, index=False)
    df = pd.DataFrame(rows)
    same = all(np.array_equal(frames[0].numbers, a.numbers) for a in frames)
    if len(df) > 1 and same:
        df['Delta E vs. reactant [kcal/mol]'] = df['energy [kcal/mol]'] - df['energy [kcal/mol]'].iloc[0]
        if 'source_energy [eV]' in df and df['source_energy [eV]'].notna().all():
            df['source Delta E [kcal/mol]'] = (df['source_energy [eV]'] - df['source_energy [eV]'].iloc[0]) * g.EV_TO_KCAL_MOL
            # A vacuum evaluation is not a like-for-like difference against ALPB.
            if not getattr(g, 'SOURCE_ALPB_SOLVENT', None) and not method.startswith('pyscf'):
                df['Delta E difference [kcal/mol]'] = df['Delta E vs. reactant [kcal/mol]'] - df['source Delta E [kcal/mol]']
        if refinement and pd.notna(df[G_REFINE].iloc[0]):
            df['Delta G_refine vs. reactant [kcal/mol] (HL//LL)'] = df[G_REFINE] - df[G_REFINE].iloc[0]
    df.to_csv(out / result_name, index=False)
    return df


def merge_refinement(run_dir, df, records):
    """Only update the original CSV rows explicitly recorded by the Primary."""
    run_dir = Path(run_dir).resolve()
    if len(records) != len(df):
        raise ValueError('Refinement target count mismatch')
    tables = {}
    for rec, (_, row) in zip(records, df.iterrows()):
        if rec['geometry_sha256'] != row['geometry_sha256']:
            raise ValueError('Refinement geometry mismatch')
        path = (run_dir / rec['csv']).resolve()
        path.relative_to(run_dir)
        if path not in tables:
            tables[path] = pd.read_csv(path)
        table = tables[path]
        idx = int(rec['row'])
        if idx < 0 or idx >= len(table):
            raise ValueError('Invalid refinement CSV row')
        table.loc[idx, 'time_refine [s]'] = row['time_evaluation [s]']
        table.loc[idx, 'energy_refine [eV]'] = row['energy [eV]']
        table.loc[idx, 'energy_refine [kcal/mol]'] = row['energy [kcal/mol]']
        if rec['thermal_corr_G_kcal_mol'] is not None:
            table.loc[idx, G_REFINE] = row[G_REFINE]
    for path, table in tables.items():
        if G_REFINE in table:
            table['Delta G_refine vs. reactant [kcal/mol] (HL//LL)'] = table[G_REFINE] - table[G_REFINE].iloc[0] if len(table) > 1 else None
        tmp = path.with_suffix('.csv.tmp')
        table.to_csv(tmp, index=False)
        tmp.replace(path)
    return tables
