"""No JAX/GPU required: model names, electronic metadata and frame identity."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def aux(monkeypatch):
    cfg = SimpleNamespace(TAURI_SIZE='l', TAURI_RELEASE='2606', CHARGE=-1, MULT=2,
                          I_TRAJ='init_path.traj', INIT_PATH_METHOD='CAT')
    monkeypatch.setitem(sys.modules, 'default_config', cfg)
    spec = importlib.util.spec_from_file_location('test_tauri_aux', ROOT / 'core/tauri_aux.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_model_and_state(aux):
    assert aux.model_name() == 'so3lr-tauri-l-2606'
    aux.g.TAURI_SIZE = 's'
    assert aux.model_name() == 'so3lr-tauri-s-2606'
    atoms = SimpleNamespace(info={})
    aux.apply_electronic_state(atoms)
    assert atoms.info == {'charge': -1.0, 'multiplicity': 2, 'spin': 2}


def test_geometry_id(aux):
    atoms = SimpleNamespace(numbers=[1, 1], positions=np.array([[0.,0.,0.],[0.,0.,0.74]]),
                            cell=np.zeros((3,3)), pbc=[False,False,False])
    before = aux.geometry_digest(atoms)
    assert len(before) == 64 and before == aux.geometry_digest(atoms)
    atoms.positions[1,2] += 1e-6
    assert before != aux.geometry_digest(atoms)


def test_selected_sources(aux, tmp_path):
    (tmp_path / 'init_path.traj').touch()
    (tmp_path / 'frame_0_opt.traj').touch()
    (tmp_path / 'frame_0_opt.xyz').touch()
    (tmp_path / 'frame_1_opt.traj').touch()  # incomplete optimization
    (tmp_path / 'branch').mkdir()
    (tmp_path / 'branch/irc.traj').touch()
    got = {p.relative_to(tmp_path).as_posix(): last for p,last in aux.selected_sources(tmp_path)}
    assert got == {'init_path.traj': False, 'branch/irc.traj': False, 'frame_0_opt.traj': True}
