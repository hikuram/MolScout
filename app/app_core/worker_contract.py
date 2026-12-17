"""Versioned, filesystem-based job contract (no ML dependencies)."""
from __future__ import annotations
import json
import os
import uuid
from pathlib import Path

SCHEMA_VERSION = 3
REQUEST = 'execution_request.json'
STATUS = 'execution_status.json'
CANCEL = 'execution_cancel.json'
PATH_FIELDS = ('directory', 'reactant', 'product', 'input', 'config')
METHODS = {'orbmol', 'orbmol+alpb', 'pyscf', 'pyscf_high', 'so3lr-tauri', 'upet-omol', 'hyff-mol-pro'}


def atomic_json(path, payload):
    path = Path(path)
    tmp = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except FileNotFoundError:
        return {}


def relative_path(root, value):
    if value is None:
        return None
    root = Path(root).resolve()
    p = Path(value)
    if not p.is_absolute():
        p = root / p
    return p.resolve().relative_to(root).as_posix()


def resolve_path(root, value):
    if value is None:
        return None
    if Path(value).is_absolute():
        raise ValueError('Worker request paths must be relative to the job directory')
    return str(Path(root).resolve() / relative_path(root, value))


def validate_arguments(args):
    if args['method'] not in METHODS:
        raise ValueError(f"Unsupported method: {args['method']}")
    if args['directory'] != 'run_output':
        raise ValueError('Expected run_output directory')
    name = args['result']
    if not name or Path(name).name != name or not name.lower().endswith('.csv'):
        raise ValueError('Invalid result CSV basename')


def route_worker(args, config):
    """Route pure MLIP jobs independently; keep old coupled jobs intact."""
    method = args['method']
    refine = bool(config.get('REFINE_ENERGY_ON', args.get('refine', False)))
    if args.get('workflow') == 'Figure refresh only':
        return 'main'
    if method == 'so3lr-tauri':
        from .tauri_settings import validate_tauri_job
        validate_tauri_job(config, refine=refine)
        return 'tauri'
    if method == 'hyff-mol-pro':
        from .backend_settings import validate_hyff_job
        validate_hyff_job(config, refine=refine)
        return 'hyff'
    if method == 'upet-omol':
        from .backend_settings import validate_upet_job
        validate_upet_job(config, charge=args['charge'], refine=refine)
        return 'upet'
    if config.get('SCAN_MF_ON') or config.get('CROSS_BACKEND_MODELS'):
        return 'legacy'
    if method in {'orbmol', 'orbmol+alpb'}:
        return 'legacy' if refine else 'orbmol'
    # DFT uses the existing main environment, in a short-lived process group.
    # Explicitly retain compatibility if a DFT job requests MLIP refinement.
    if refine and config.get('REFINE_CALC_TYPE', 'pyscf_high') not in {'pyscf', 'pyscf_high'}:
        return 'legacy'
    return 'main'



def execution_plan(args, config):
    """Plan v3 worker and optional same-job DFT stage; old coupled jobs stay compatible."""
    cfg = dict(config)
    method = args['method']
    refine = bool(cfg.get('REFINE_ENERGY_ON', args.get('refine', False)))
    deferred = (method in {'orbmol', 'orbmol+alpb', 'so3lr-tauri', 'upet-omol', 'hyff-mol-pro'}
                and refine and cfg.get('REFINE_CALC_TYPE', 'pyscf_high') in {'pyscf', 'pyscf_high'}
                and not cfg.get('SCAN_MF_ON') and not cfg.get('CROSS_BACKEND_MODELS')
                and args.get('workflow') not in {'Figure refresh only', 'Single-point Evaluation', 'Energy Refinement'})
    if deferred:
        cfg['REFINE_ENERGY_ON'] = False
    worker = route_worker(args, cfg)
    from .additional_settings import reserved_cross_model
    if reserved_cross_model(cfg, charge=args.get('charge')):
        if cfg.get('CROSS_BACKEND_MODELS'):
            raise ValueError('Do not combine legacy and independent cross-backend requests.')
        if cfg.get('CROSS_WORKER_SOURCE', 'optpoints') not in {'optpoints', 'initial_path'}:
            raise ValueError('Invalid cross-worker source')
        if cfg.get('SCAN_MF_ON') or args.get('workflow') in {'Figure refresh only', 'Single-point Evaluation', 'Energy Refinement'}:
            raise ValueError('Automatic cross-worker evaluation requires a Primary workflow.')
    return worker, deferred

def request_config(args, root):
    path = resolve_path(root, args.get('config'))
    return read_json(path) if path else {}


def make_request(job, root):
    from .workflow_runner import parse_args
    command = job['command']
    if command[1:3] != ['-m', 'app_core.workflow_runner']:
        raise ValueError('Unsupported legacy command format')
    args = vars(parse_args(command[3:]))
    for key in PATH_FIELDS:
        args[key] = relative_path(root, args[key])
    args['catfiles'] = [relative_path(root, p) for p in (args['catfiles'] or [])]
    validate_arguments(args)
    worker, deferred = execution_plan(args, request_config(args, root))
    return {'schema_version': SCHEMA_VERSION, 'request_id': uuid.uuid4().hex,
            'session_id': str(job['session_id']), 'job_id': str(job['job_id']),
            'worker': worker, 'deferred_refine': deferred, 'arguments': args,
            'outputs': {'directory': 'run_output', 'stdout': 'stdout.log', 'status': STATUS}}


def worker_args(request, root):
    import argparse
    if request['schema_version'] not in {1, 2, SCHEMA_VERSION}:
        raise ValueError('Unsupported worker schema')
    args = dict(request['arguments'])
    validate_arguments(args)
    if request['schema_version'] == 1:
        expected = 'tauri' if args['method'] == 'so3lr-tauri' else 'legacy'
    elif request['schema_version'] == 2:
        expected = route_worker(args, request_config(args, root))
    else:
        expected, deferred = execution_plan(args, request_config(args, root))
        if request.get('deferred_refine', False) != deferred:
            raise ValueError('Refinement plan mismatch')
    if request['worker'] != expected:
        raise ValueError('Worker/method mismatch')
    for key in PATH_FIELDS:
        args[key] = resolve_path(root, args[key])
    args['catfiles'] = [resolve_path(root, p) for p in args['catfiles']]
    return argparse.Namespace(**args)
