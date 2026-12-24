"""Stage independent, immutable copies of selected calculation artifacts."""
from __future__ import annotations

import shutil
from pathlib import Path

from .additional_settings import model_spec, reserved_cross_model
from .backend_settings import validate_upet_job
from .job_runner import build_command
from .job_manifest import manifest_input, write_job_manifest
from .session_manager import (default_job_payload, default_pyscf_config, get_job, get_session,
                              insert_job_payload, job_dir, list_job_payloads, next_job_id, save_job)
from .worker_contract import atomic_json, read_json


def source_configuration(parent):
    root = Path(parent['output_dir'])
    config = dict(parent.get('config_overrides') or {})
    config.update(read_json(root / 'resolved_config.json'))
    return config


def trajectory_choices(parent):
    root = Path(parent['output_dir']).resolve()
    return sorted(p.relative_to(root).as_posix() for p in root.rglob('*')
                  if p.is_file() and p.suffix.lower() in {'.traj', '.extxyz'}
                  and p.resolve().is_relative_to(root))


def stage_additional_job(parent, artifact, model, *, refinement=False, forces=False,
                         auxiliary=False, automatic=False, inherit_profile=False):
    if parent.get('status') != 'completed':
        raise ValueError('Additional calculation requires a completed source job.')
    sid = parent['session_id']
    source_root = Path(parent['output_dir']).resolve()
    source = (source_root / artifact).resolve()
    if artifact not in trajectory_choices(parent) or not source.is_relative_to(source_root):
        raise ValueError('Select a trajectory artifact from this job.')
    method, variant = model_spec(model)
    if refinement and method not in {'pyscf', 'pyscf_high'}:
        raise ValueError('Energy Refinement requires a DFT method.')
    source_cfg = source_configuration(parent)
    charge = int(source_cfg.get('CHARGE', parent.get('charge', 0)))
    mult = int(source_cfg.get('MULT', parent.get('mult', 1)))
    workflow = 'Energy Refinement' if refinement else 'Single-point Evaluation'
    if automatic:
        # The queue/Colab sync lock serializes callbacks. A crash can leave the
        # child committed before the parent link is saved. Also accept old IDs.
        linked = parent.get('cross_worker_job_id') or parent['job_id'] + '-cross'
        existing = get_job(sid, linked)
        if not existing:
            existing = next((j for j in list_job_payloads(sid)
                             if j.get('automatic_evaluation') and j.get('source_job_id') == parent['job_id']), None)
        if existing:
            if existing.get('source_job_id') != parent['job_id'] or existing.get('source_artifact') != artifact or existing.get('evaluation_model') != model:
                raise ValueError('Automatic evaluation identity mismatch')
            return existing
    jid = next_job_id(sid)
    job = default_job_payload(sid, jid)
    root = job_dir(sid, jid)
    session = get_session(sid)
    if not session:
        raise ValueError('Source session no longer exists')
    cfg = {'CALC_TYPE': method, 'MULT': mult, 'CHARGE': charge,
           'DEVICE': source_cfg.get('DEVICE', 'cuda'), 'ALPB_SOLVENT': 'None',
           'EVALUATION_FORCES': bool(forces), 'EVALUATION_AUX': bool(auxiliary),
           'SOURCE_JOB_ID': parent['job_id'], 'SOURCE_ARTIFACT': artifact,
           'SOURCE_METHOD': parent.get('method', ''),
           'SOURCE_ALPB_SOLVENT': source_cfg.get('ALPB_SOLVENT') if parent.get('method') == 'orbmol+alpb' else None,
           'REFINE_ENERGY_ON': False, 'VIB_ON': False, 'SCAN_MF_ON': False,
           'CROSS_BACKEND_MODELS': [], **variant}
    if method == 'upet-omol':
        validate_upet_job(cfg, charge=charge)
    for key in ('POPULATION_ANALYSES', 'POPULATION_GRID_LEVEL', 'POPULATION_HIRSHFELD_XC', 'POPULATION_FAST_EXPORT'):
        if key in source_cfg:
            cfg[key] = source_cfg[key]
    temp = float(source_cfg.get('THERMO_TEMPERATURE', parent.get('temperature', 298.15)))
    root.mkdir(parents=True, exist_ok=True)
    input_dir = root / 'inputs'
    input_dir.mkdir(exist_ok=True)
    (root / 'artifacts').mkdir(exist_ok=True)
    try:
        snapshot = input_dir / ('source' + source.suffix)
        shutil.copy2(source, snapshot)
        records = source_root / 'refinement_targets' / 'targets.json'
        if refinement and records.is_file():
            shutil.copy2(records, input_dir / 'targets.json')
            cfg['EVALUATION_EXACT_TARGETS'] = artifact == 'refinement_targets/targets.traj'
        profile_path = root / 'pyscf_config.json'
        profile = read_json(source_root.parent / 'pyscf_config.json') if inherit_profile else None
        profile = profile or session.get('pyscf_config') or default_pyscf_config()
        atomic_json(profile_path, profile)
        cfg['PYSCF_CONFIG_FILE'] = str(profile_path)
        job.update(name=workflow, workflow=workflow, owner_label=parent.get('owner_label', ''),
                   method=method, charge=charge, mult=mult, temperature=temp,
                   config_overrides=cfg, inputs=[str(snapshot)], script_name='molscout.py',
                   source_job_id=parent['job_id'], source_artifact=artifact,
                   evaluation_model=model, automatic_evaluation=automatic,
                   notes=f"Source: {parent['job_id']} / {artifact}")
        job['command'] = build_command(workflow=workflow, script_name='molscout.py',
            output_dir=Path(job['output_dir']), charge=charge, method=method, result_name='result.csv',
            reactant_path=None, product_path=None, input_path=snapshot,
            temperature=temp, config_overrides=cfg)
        write_job_manifest(job, submission_source='automatic_evaluation' if automatic else 'artifact_evaluation',
            config_original_name=None, config_stored_path=root / 'submitted_config.json',
            inputs=[manifest_input(role='input', original_name=source.name, stored_path=snapshot, job_root=root)],
            source_job={'session_id': sid, 'job_id': parent['job_id'], 'artifact': artifact}, pyscf_config=profile)
        insert_job_payload(job)
    except Exception:
        # Remove only an unpublished draft. Its number stays reserved.
        if not get_job(sid, jid):
            shutil.rmtree(root, ignore_errors=True)
        raise
    return job


def automatic_evaluation(parent):
    """Called only under the queue lock, on normal Primary completion."""
    model = reserved_cross_model(source_configuration(parent))
    if not model or parent.get('source_job_id') or parent.get('delete_requested'):
        return None
    source = source_configuration(parent).get('CROSS_WORKER_SOURCE', 'optpoints')
    artifact = 'init_path.traj' if source == 'initial_path' else 'optpoints/optpoints.traj'
    if artifact not in trajectory_choices(parent):
        parent['cross_worker_status'] = f'Skipped: {artifact} unavailable; use Results to select another artifact.'
        save_job(parent)
        return None
    child = stage_additional_job(parent, artifact, model, forces=model == 'hyff-mol-pro',
                                 auxiliary=model.startswith('tauri-'), automatic=True)
    parent['cross_worker_status'] = child['status'].capitalize() + ': ' + child['job_id']
    parent['cross_worker_job_id'] = child['job_id']
    save_job(parent)
    return child
