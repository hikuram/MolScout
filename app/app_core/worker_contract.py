"""Versioned, filesystem-based job contract (no ML dependencies)."""
from __future__ import annotations
import json
import os
import uuid
from pathlib import Path

SCHEMA_VERSION = 1
REQUEST = 'execution_request.json'
STATUS = 'execution_status.json'
CANCEL = 'execution_cancel.json'
PATH_FIELDS = ('directory', 'reactant', 'product', 'input', 'config')
METHODS = {'orbmol', 'orbmol+alpb', 'pyscf', 'pyscf_high', 'so3lr-tauri'}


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
    worker = 'tauri' if args['method'] == 'so3lr-tauri' else 'legacy'
    return {'schema_version': SCHEMA_VERSION, 'request_id': uuid.uuid4().hex,
            'session_id': str(job['session_id']), 'job_id': str(job['job_id']),
            'worker': worker, 'arguments': args,
            'outputs': {'directory': 'run_output', 'stdout': 'stdout.log', 'status': STATUS}}


def worker_args(request, root):
    import argparse
    if request['schema_version'] != SCHEMA_VERSION:
        raise ValueError('Unsupported worker schema')
    args = dict(request['arguments'])
    validate_arguments(args)
    expected = 'tauri' if args['method'] == 'so3lr-tauri' else 'legacy'
    if request['worker'] != expected:
        raise ValueError('Worker/method mismatch')
    for key in PATH_FIELDS:
        args[key] = resolve_path(root, args[key])
    args['catfiles'] = [resolve_path(root, p) for p in args['catfiles']]
    return argparse.Namespace(**args)
