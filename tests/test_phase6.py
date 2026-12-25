"""HyFF and PET-OMol integration without downloading ML weights."""
import json
from pathlib import Path
import sys
from threading import RLock

import numpy as np
import pytest
from ase import Atoms, __version__ as ase_version
from ase.calculators.calculator import Calculator
from ase.io import read, write

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ('app', 'core', 'scripts')]
import default_config as g
import hyff_primary
from app_core.backend_settings import primary_specs, method_display
from app_core.json_submission import parse_json_config, JsonSubmissionError, gui_defaults_from_config
from app_core.worker_contract import execution_plan
from ase_calculators import make_calculator
from check_pet_omol_states import check_states

METHOD = 'hyff-mol-pro'


def test_primary_specs_and_json():
    cfg = parse_json_config(json.dumps(dict(CALC_TYPE=METHOD, CHARGE=1, MULT=2)).encode())
    _, defaults = gui_defaults_from_config(cfg)
    assert defaults['method'] == METHOD
    assert method_display({'method': METHOD}) == 'HyFF-Mol-Pro'
    jobs = primary_specs('orbmol', [METHOD], orbmol_version='v2', tauri_size='l',
                         upet_size='s', alpb_solvent='water')
    assert [key for key, _ in jobs] == ['orbmol+alpb', METHOD]
    assert jobs[1][1]['ALPB_SOLVENT'] == 'None'
    args = dict(method=METHOD, workflow='Full workflow', charge=1, refine=True)
    assert execution_plan(args, cfg) == ('hyff', True)
    assert execution_plan(dict(args, workflow='Figure refresh only'), cfg) == ('main', False)


@pytest.mark.parametrize('bad', [dict(ALPB_SOLVENT='water'), dict(DEVICE='invalid'),
    dict(CROSS_BACKEND_MODELS=['pet-omol-l']), dict(SCAN_MF_ON=True),
    dict(REFINE_ENERGY_ON=True, REFINE_CALC_TYPE='orbmol')])
def test_unsupported_settings(bad):
    cfg = dict(CALC_TYPE=METHOD, CHARGE=0, MULT=1, **bad)
    with pytest.raises(JsonSubmissionError):
        parse_json_config(json.dumps(cfg).encode())
    with pytest.raises(ValueError):
        execution_plan(dict(method=METHOD, charge=0, workflow='Lite workflow'), cfg)


@pytest.mark.parametrize('q,m', [(1, 2), (0, 3), (2, 1)])
def test_pet_guard_primary_and_evaluation(q, m):
    for method in ('upet-omol', METHOD):
        cfg = dict(CALC_TYPE=method, CHARGE=q, MULT=m)
        if method == METHOD:
            cfg['CROSS_WORKER_MODEL'] = 'pet-omol-l'
        with pytest.raises(JsonSubmissionError, match='neutral singlets'):
            parse_json_config(json.dumps(cfg).encode())
        cfg.pop('CHARGE')
        with pytest.raises(ValueError, match='neutral singlets'):
            execution_plan(dict(method=method, charge=q, workflow='Lite workflow'), cfg)


@pytest.fixture
def engine(monkeypatch):
    calls = []

    class Model:
        def energy_forces(self, positions, numbers, *, cell, charge, multiplicity):
            assert cell is None
            calls.append((charge, multiplicity))
            return float((positions ** 2).sum()), -2 * positions

    shared = Model(), RLock()
    monkeypatch.setattr(hyff_primary, '_engine', lambda device: shared)
    monkeypatch.setattr(g, 'CHARGE', 1, raising=False)
    monkeypatch.setattr(g, 'MULT', 2)
    monkeypatch.setattr(g, 'DEVICE', 'cpu')
    return calls


def test_hyff_per_image_and_state(engine):
    a = Atoms('H2', positions=[[0, 0, 0], [0, 0, 1]], info=dict(charge=0, multiplicity=1))
    b = a.copy()
    b.positions[1, 2] = 2
    for atoms in (a, b):
        atoms.calc = make_calculator(METHOD, atoms, 'test')
    assert a.calc is not b.calc and a.calc.model is b.calc.model
    assert a.get_potential_energy() == 1
    assert b.get_potential_energy(force_consistent=True) == 4
    assert a.get_forces()[1, 2] == -2
    assert engine == [(1, 2), (1, 2)]
    a.positions[1, 2] = 3
    assert a.get_potential_energy() == 9 and len(engine) == 3
    for invalid in (Atoms('Po'), Atoms('X'), Atoms('H', pbc=True)):
        with pytest.raises(ValueError):
            make_calculator(METHOD, invalid, 'bad')


def test_hyff_fixed_geometry(engine, tmp_path):
    from artifact_eval import evaluate
    frames = [Atoms('H2', positions=[[0, 0, 0], [0, 0, r]], info={'charge': 0}) for r in (1, 2)]
    path = tmp_path / 'source.traj'
    write(path, frames)
    original = path.read_bytes()
    evaluate(path, tmp_path, METHOD, forces=True)
    assert (tmp_path / "molscout.log").read_text().count(f"ASE version: {ase_version}") == 1
    assert original == path.read_bytes()
    results = read(tmp_path / 'evaluated.traj', ':')
    assert len(results) == 2
    for i, frame in enumerate(results):
        assert frame.info['source_frame'] == i
        assert frame.info['charge'] == 1 and frame.info['multiplicity'] == 2
        np.testing.assert_equal(frame.positions, frames[i].positions)
        np.testing.assert_equal(frame.get_forces(), -2 * frame.positions)
    assert engine == [(1, 2), (1, 2)]


def test_pet_diagnostic_distinguishes_stale_cache():
    class StateModel(Calculator):
        implemented_properties = ['energy', 'forces']

        def calculate(self, atoms, properties, system_changes):
            super().calculate(atoms, properties, system_changes)
            e = atoms.info['charge'] + 10 * atoms.info['spin_multiplicity']
            self.results = {'energy': e, 'forces': np.full((len(atoms), 3), float(e))}
    report = check_states(StateModel())
    assert report['charge_response'] and report['multiplicity_response'] and report['repeat']
    assert not report['cache_safe_for_state_changes']
