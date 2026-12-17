"""Pure CPU tests for the filesystem contract and mocked Docker lifecycle."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
from app_core.worker_contract import (make_request, worker_args, read_json,
    atomic_json, REQUEST, STATUS, CANCEL)
from app_core.tauri_settings import validate_tauri_job


def request_for(root, method='so3lr-tauri'):
    root.mkdir(parents=True, exist_ok=True)
    return make_request({'session_id': 's', 'job_id': 'j', 'command': [
        'python3', '-m', 'app_core.workflow_runner', '--workflow', 'IRC workflow only',
        '--directory', str(root / 'run_output'), '--charge', '0', '--method', method,
        '--input', str(root / 'input.xyz'), '--config', str(root / 'job_config.json'),
        '--tauri-size', 'm', '--irc']}, root)


def test_worker_roundtrip(tmp_path):
    root = tmp_path / 's' / 'jobs' / 'j'
    req = request_for(root)
    assert req['worker'] == 'tauri'
    assert req['arguments']['input'] == 'input.xyz'
    args = worker_args(req, root)
    assert args.input == str(root / 'input.xyz')
    assert args.tauri_size == 'm' and args.irc
    assert request_for(root, 'orbmol')['worker'] == 'orbmol'


@pytest.mark.parametrize('bad', ['../outside.xyz', '/tmp/outside.xyz'])
def test_path_escape(tmp_path, bad):
    req = request_for(tmp_path)
    req['arguments']['input'] = bad
    with pytest.raises(ValueError):
        worker_args(req, tmp_path)


def test_worker_mismatch(tmp_path):
    req = request_for(tmp_path)
    req['worker'] = 'legacy'
    with pytest.raises(ValueError, match='mismatch'):
        worker_args(req, tmp_path)


@pytest.mark.parametrize('config,refine', [({'TAURI_SIZE': 'xl'}, False),
    ({'TAURI_LR_CUTOFF': -1}, False), ({'CROSS_BACKEND_MODELS': ['pet']}, False),
    ({'SCAN_MF_ON': True}, False), ({}, True)])
def test_tauri_unsupported(config, refine):
    with pytest.raises(ValueError):
        validate_tauri_job(config, refine=refine)


@pytest.mark.parametrize('method,image', [('so3lr-tauri','molscout-tauri:local'),
    ('orbmol','molscout-orbmol:local'), ('upet-omol','molscout-upet:local'),
    ('hyff-mol-pro','molscout-hyff:local')])
def test_dispatcher_lifecycle(tmp_path, monkeypatch, method, image):
    monkeypatch.setenv('MOLSCOUT_HOST_DATA_DIR', str(tmp_path))
    spec = importlib.util.spec_from_file_location('test_dispatcher', ROOT / 'workers/dispatcher.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.DATA = tmp_path
    root = tmp_path / 'sessions/s/jobs/j'
    req = request_for(root, method)
    atomic_json(root / REQUEST, req)
    state = None
    calls = []

    def inspect(name):
        if state is None:
            return None
        return {'Image': 'sha256:test', 'State': {'Status': state,
                'Running': state == 'running', 'ExitCode': 143 if state == 'exited' else 0}}

    def docker(*args, **kwargs):
        nonlocal state
        calls.append(args)
        if args[0] == 'create':
            assert image in args
            assert '--network' in args and 'none' in args
            assert f'type=bind,src={root},dst={root}' in args
            state = 'created'
        elif args[0] == 'start':
            state = 'running'
        elif args[0] == 'stop':
            state = 'exited'
        elif args[0] == 'rm':
            state = None
        return SimpleNamespace(returncode=0, stdout='test\n', stderr='')

    monkeypatch.setattr(mod, 'inspect', inspect)
    monkeypatch.setattr(mod, 'docker', docker)
    assert mod.process(root) is True
    assert state == 'running'
    assert mod.process(root) is True
    assert read_json(root / STATUS)['phase'] == 'running'
    atomic_json(root / CANCEL, {'request_id': req['request_id']})
    assert mod.process(root) is True
    assert read_json(root / STATUS)['phase'] == 'cancelling'
    assert mod.process(root) is False
    assert read_json(root / STATUS)['phase'] == 'cancelled'
    assert read_json(root / STATUS)['exit_code'] == 143
    assert mod.process(root) is False
    assert sum(c[0] == 'create' for c in calls) == 1


@pytest.mark.parametrize('method,config,expected', [
    ('orbmol', {}, 'orbmol'),
    ('orbmol+alpb', {}, 'orbmol'),
    ('orbmol', {'REFINE_ENERGY_ON': True}, 'orbmol'),
    ('orbmol', {'CROSS_BACKEND_MODELS': ['pet-omol-s']}, 'legacy'),
    ('pyscf', {}, 'main'),
    ('pyscf_high', {'REFINE_ENERGY_ON': True}, 'main'),
    ('pyscf', {'SCAN_MF_ON': True}, 'legacy'),
    ('upet-omol', {'UPET_SIZE': 'l', 'MULT': 1, 'ALPB_SOLVENT': 'None'}, 'upet'),
    ('so3lr-tauri', {'TAURI_SIZE': 's'}, 'tauri'),
])
def test_phase3_routing(tmp_path, method, config, expected):
    atomic_json(tmp_path / 'job_config.json', config)
    req = request_for(tmp_path, method)
    assert req['schema_version'] == 3
    assert req['worker'] == expected
    assert worker_args(req, tmp_path).method == method


@pytest.mark.parametrize('config', [
    {'MULT': 3}, {'UPET_SIZE': 'm'}, {'ALPB_SOLVENT': 'water'},
    {'REFINE_ENERGY_ON': True, 'REFINE_CALC_TYPE': 'orbmol'}, {'CROSS_BACKEND_MODELS': ['pet-omol-l']},
])
def test_upet_primary_unsupported(tmp_path, config):
    atomic_json(tmp_path / 'job_config.json', config)
    with pytest.raises(ValueError):
        request_for(tmp_path, 'upet-omol')


def test_charge_rejection_and_figure_refresh():
    from app_core.worker_contract import route_worker
    with pytest.raises(ValueError, match='neutral singlets'):
        route_worker({'method': 'upet-omol', 'charge': -1}, {})
    assert route_worker({'method': 'so3lr-tauri', 'workflow': 'Figure refresh only', 'charge': 0}, {}) == 'main'


def test_v1_compatibility(tmp_path):
    req = request_for(tmp_path, 'orbmol')
    req['schema_version'] = 1
    req['worker'] = 'legacy'
    assert worker_args(req, tmp_path).method == 'orbmol'


def test_dispatcher_ignores_main(tmp_path, monkeypatch):
    monkeypatch.setenv('MOLSCOUT_HOST_DATA_DIR', str(tmp_path))
    spec = importlib.util.spec_from_file_location('test_dispatcher_main', ROOT / 'workers/dispatcher.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.DATA = tmp_path
    root = tmp_path / 'sessions/s/jobs/j'
    req = request_for(root, 'pyscf')
    atomic_json(root / REQUEST, req)
    def forbidden(*args, **kwargs):
        raise AssertionError('Main job must not invoke Docker')
    monkeypatch.setattr(mod, 'docker', forbidden)
    monkeypatch.setattr(mod, 'inspect', forbidden)
    assert mod.process(root) is False
    assert not (root / STATUS).exists()


def test_primary_specs_independent():
    from app_core.backend_settings import primary_specs
    specs = primary_specs('orbmol', ['so3lr-tauri', 'upet-omol'], orbmol_version='v1',
        tauri_size='l', upet_size='s', alpb_solvent='water', extra_tauri_size='m', extra_upet_size='l')
    assert [m for m, cfg in specs] == ['orbmol+alpb', 'so3lr-tauri', 'upet-omol']
    assert specs[0][1]['ORBMOL_VERSION'] == 'v1'
    assert specs[1][1]['TAURI_SIZE'] == 'm'
    assert specs[2][1]['UPET_SIZE'] == 'l'
    assert [cfg['ALPB_SOLVENT'] for m, cfg in specs] == ['water', 'None', 'None']
    assert len({id(cfg) for m, cfg in specs}) == 3


def test_workflow_and_method_display():
    from app_core.backend_settings import workflow_display, method_display
    job = {'method':'upet-omol', 'workflow':'Lite workflow', 'config_overrides': {'UPET_SIZE':'l'},
           'workflow_steps': {'initial_path':True, 'ts_opt':True, 'irc':True, 'vib':False, 'refine':False}}
    assert method_display(job) == 'PET-OMol-L'
    assert workflow_display(job) == 'ITR--'
    assert workflow_display({'workflow':'Figure refresh only'}) == 'FIG'
    assert workflow_display({'workflow':'Concatenation & Batch', 'workflow_steps':{'vib':True}}) == 'CAT V-'
    assert workflow_display({'workflow':'Old job'}) == 'Old job'
