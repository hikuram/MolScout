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
    assert request_for(root, 'orbmol')['worker'] == 'legacy'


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


def test_dispatcher_lifecycle(tmp_path, monkeypatch):
    monkeypatch.setenv('MOLSCOUT_HOST_DATA_DIR', str(tmp_path))
    spec = importlib.util.spec_from_file_location('test_dispatcher', ROOT / 'workers/dispatcher.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.DATA = tmp_path
    root = tmp_path / 'sessions/s/jobs/j'
    req = request_for(root)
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
            assert 'molscout-tauri:local' in args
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
