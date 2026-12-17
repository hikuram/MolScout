"""Trusted single-host dispatcher. Docker socket is NEVER exposed to Streamlit.
Only fixed worker images, entrypoint and the individual job directory are used.
Persistent request/status files and Docker names permit reconciliation on restart.
"""
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, '/opt/MolScout/app')
from app_core.worker_contract import REQUEST, STATUS, CANCEL, atomic_json, read_json, worker_args

DATA = Path('/opt/MolScout/data')
HOST_DATA = Path(os.environ['MOLSCOUT_HOST_DATA_DIR'])
IMAGES = {'legacy': os.environ.get('MOLSCOUT_LEGACY_IMAGE', 'molscout-legacy:local'),
          'tauri': os.environ.get('MOLSCOUT_TAURI_IMAGE', 'molscout-tauri:local'),
          'orbmol': os.environ.get('MOLSCOUT_ORBMOL_IMAGE', 'molscout-orbmol:local'),
          'hyff': os.environ.get('MOLSCOUT_HYFF_IMAGE', 'molscout-hyff:local'),
          'upet': os.environ.get('MOLSCOUT_UPET_IMAGE', 'molscout-upet:local')}
TERMINAL = {'finished', 'failed', 'cancelled'}


def docker(*args, timeout=30):
    return subprocess.run(['docker', *args], capture_output=True, text=True, timeout=timeout)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def status(root, req, phase, **kwargs):
    atomic_json(root / STATUS, {'schema_version': 1, 'request_id': req['request_id'],
                               'phase': phase, 'updated_at': stamp(), **kwargs})


def inspect(name):
    p = docker('container', 'inspect', name)
    if p.returncode == 0:
        return json.loads(p.stdout)[0]
    if 'No such container' in p.stderr or 'No such object' in p.stderr:
        return None
    raise RuntimeError(p.stderr.strip())


def process(root):
    req = read_json(root / REQUEST)
    if req.get('worker') == 'main':
        return False  # handled only by the app's serial queue/process group
    rid = req['request_id']
    if not re.fullmatch(r'[0-9a-f]{32}', rid):
        raise ValueError('invalid request ID')
    previous = read_json(root / STATUS)
    if previous.get('request_id') == rid and previous.get('phase') in TERMINAL:
        return False
    root = root.resolve()
    relative = root.relative_to(DATA.resolve())
    if len(relative.parts) != 4 or relative.parts[0] != 'sessions' or relative.parts[2] != 'jobs':
        raise ValueError('invalid job root')
    if req['session_id'] != relative.parts[1] or req['job_id'] != relative.parts[3]:
        raise ValueError('job identity mismatch')
    worker_args(req, root)  # validate all paths before giving Docker access
    name = 'molscout-job-' + rid
    image = IMAGES[req['worker']]
    cancel = read_json(root / CANCEL).get('request_id') == rid
    info = inspect(name)
    if info is None:
        if cancel:
            status(root, req, 'cancelled', exit_code=143, finished_at=stamp())
            return False
        # Never rerun a job whose container vanished after creation.
        if previous.get('request_id') == rid and previous.get('phase') in {'created', 'running', 'cancelling'}:
            status(root, req, 'failed', exit_code=1, finished_at=stamp(), error='Worker container disappeared')
            return False
        source = str(HOST_DATA / relative)
        if ',' in source or ',' in str(root):
            raise ValueError('comma in bind mount path')
        p = docker('create', '--name', name, '--label', 'molscout.worker=1',
                   '--label', 'molscout.request=' + rid, '--pull', 'never', '--init', '--network', 'none',
                   '--gpus', 'all', '--security-opt', 'no-new-privileges', '--cap-drop', 'ALL',
                   '--env', 'TZ=Asia/Tokyo', '--env', 'PYTHONUNBUFFERED=1', '--mount', f'type=bind,src={source},dst={root}',
                   '--env', 'MOLSCOUT_WORKER_KIND=' + req['worker'],
                   '--entrypoint', 'python3', image, '-m', 'app_core.container_worker', str(root))
        if p.returncode:
            # Docker create can fail after creating a container; reconcile before finalizing.
            if inspect(name) is not None:
                return True
            (root / 'stdout.log').write_text(p.stderr, encoding='utf-8')
            status(root, req, 'failed', exit_code=1, finished_at=stamp(), error=p.stderr.strip())
            return False
        info = inspect(name)
        status(root, req, 'created', container=name, image_id=info['Image'])
    state = info['State']
    if state['Status'] == 'created' and not cancel:
        p = docker('start', name)
        if p.returncode:
            # A Docker/GPU start failure is terminal only when inspect confirms
            # that the container never started (or has already stopped).
            current = inspect(name)
            if current is not None and not current['State']['Running'] and current['State']['Status'] == 'created':
                (root / 'stdout.log').write_text(p.stderr, encoding='utf-8')
                status(root, req, 'failed', exit_code=1, finished_at=stamp(), container=name,
                       image_id=current['Image'], error=p.stderr.strip())
                docker('rm', name)
                return False
            raise RuntimeError(p.stderr.strip())
        return True
    if state['Running'] and cancel:
        status(root, req, 'cancelling', container=name, image_id=info['Image'])
        p = docker('stop', '--time', os.environ.get('MOLSCOUT_CANCEL_GRACE_SECONDS', '15'), name, timeout=90)
        if p.returncode:
            raise RuntimeError(p.stderr.strip())
        return True
    if state['Running'] or state.get('Restarting'):
        status(root, req, 'running', container=name, image_id=info['Image'])
        p = docker('logs', '--tail', '300', name)
        if p.returncode == 0:
            (root / 'stdout.log').write_text(p.stdout + p.stderr, encoding='utf-8')
        return True
    if state['Status'] not in {'exited', 'dead', 'created'}:
        return True
    p = docker('logs', name, timeout=60)
    if p.returncode == 0:
        (root / 'stdout.log').write_text(p.stdout + p.stderr, encoding='utf-8')
    code = int(state['ExitCode'])
    if state['Status'] == 'dead' and code == 0:
        code = 1
    phase = 'cancelled' if cancel and (code != 0 or state['Status'] == 'created') else ('finished' if code == 0 else 'failed')
    if phase == 'cancelled' and code == 0:
        code = 143
    # Terminal state is published only after Docker confirms the container stopped.
    status(root, req, phase, exit_code=code, container=name, image_id=info['Image'],
           finished_at=stamp(), error=state.get('Error', ''))
    docker('rm', name)
    return False


def loop():
    # The app queue admits exactly one job; also enforce serial execution here.
    (DATA / "queue").mkdir(parents=True, exist_ok=True)
    if not HOST_DATA.is_absolute():
        raise ValueError("MOLSCOUT_HOST_DATA_DIR must be an absolute host path")
    while True:
        try:
            atomic_json(DATA / "queue" / "dispatcher_heartbeat.json", {"updated_at": stamp()})
            for path in sorted(DATA.glob('sessions/*/jobs/*/' + REQUEST)):
                try:
                    if process(path.parent):
                        break
                except Exception as exc:
                    print(f'{path.parent.name}: {type(exc).__name__}: {exc}', flush=True)
                    # Fail closed for Docker connectivity / uncertain state.
                    break
        except Exception as exc:
            print(f'Dispatcher error: {exc}', flush=True)
        time.sleep(3)


if __name__ == '__main__':
    loop()
