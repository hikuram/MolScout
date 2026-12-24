"""CPU-only checks of the Phase 3.5 handoff and result identity contracts."""
import ast
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
from app_core.worker_contract import execution_plan, atomic_json, read_json, STATUS


@pytest.mark.parametrize('method,worker', [('orbmol','orbmol'), ('orbmol+alpb','orbmol'),
    ('so3lr-tauri','tauri'), ('upet-omol','upet'), ('hyff-mol-pro','hyff')])
def test_same_job_dft_plan(method, worker):
    args = dict(method=method, charge=0, refine=True, workflow='IRC workflow only')
    config = dict(MULT=1, REFINE_CALC_TYPE='pyscf_high')
    assert execution_plan(args, config) == (worker, True)
    assert 'REFINE_ENERGY_ON' not in config
    assert execution_plan({**args, 'refine': False}, config) == (worker, False)


def test_legacy_refine_plan():
    args = dict(method='orbmol', charge=0, refine=True, workflow='IRC workflow only')
    assert execution_plan(args, {'SCAN_MF_ON':True}) == ('legacy',False)
    assert execution_plan(args, {'CROSS_BACKEND_MODELS':['pet-omol-s']}) == ('legacy',False)


def test_handoff_only_after_confirmed_stop(tmp_path):
    calls = []
    tree = ast.parse((ROOT / 'app/app_core/job_runner.py').read_text())
    node = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='advance_refinement')
    def start(job, refinement=False):
        calls.append(refinement)
        return {**job,'execution_mode':'local'}
    ns = dict(__name__='app_core.job_runner', __package__='app_core', Path=Path,
              validate_job_outputs=lambda j:(True,''), find_failure_marker=lambda j:None,
              start_job_process=start, sync_job_status=lambda j:j, save_job=lambda j:None)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'job_runner.py','exec'),ns)
    advance=ns['advance_refinement']
    job=dict(execution_mode='container',status='running',deferred_refine=True,
             execution_request_id='req',stdout_log=str(tmp_path/'stdout.log'))
    for phase in ['running','cancelling','failed','cancelled']:
        atomic_json(tmp_path/STATUS,dict(request_id='req',phase=phase,exit_code=0))
        assert advance(job) == job
    atomic_json(tmp_path/STATUS,dict(request_id='wrong',phase='finished',exit_code=0))
    assert advance(job)==job
    atomic_json(tmp_path/STATUS,dict(request_id='req',phase='finished',exit_code=0))
    assert advance({**job,'status':'cancel_requested'})['status']=='cancel_requested'
    assert not calls
    assert advance(job)['execution_mode']=='local'
    assert calls == [True]
    assert read_json(tmp_path/'refinement_launch.json')['request_id']=='req'
    assert advance(job)==job
    assert calls == [True]


@pytest.fixture
def evaluation(monkeypatch):
    cfg=SimpleNamespace(CHARGE=0,MULT=1,EV_TO_KCAL_MOL=23.0605,EV_TO_HARTREE=1/27.2114)
    monkeypatch.setitem(sys.modules,'default_config',cfg)
    spec=importlib.util.spec_from_file_location('tauri_aux',ROOT/'core/tauri_aux.py')
    aux=importlib.util.module_from_spec(spec);spec.loader.exec_module(aux)
    monkeypatch.setitem(sys.modules,'tauri_aux',aux)
    monkeypatch.setitem(sys.modules,'ase',SimpleNamespace(Atoms=object))
    monkeypatch.setitem(sys.modules,'ase.io',SimpleNamespace(read=None,write=None))
    monkeypatch.setitem(sys.modules,'ase.calculators.singlepoint',SimpleNamespace(SinglePointCalculator=object))
    spec=importlib.util.spec_from_file_location('test_artifact_eval',ROOT/'core/artifact_eval.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def test_thermal_identity(evaluation):
    a=SimpleNamespace(numbers=[1,1],positions=np.array([[0.,0.,0.],[0.,0.,0.74]]),cell=np.zeros((3,3)),pbc=[False]*3)
    rec=dict(frame=0,geometry_sha256=evaluation.geometry_digest(a),charge=0,multiplicity=1,thermal_corr_G_kcal_mol=2.)
    assert evaluation._correction([rec],a)==rec
    assert evaluation._correction([rec,{**rec,'frame':1}],a) is None
    assert evaluation._correction([rec,{**rec,'frame':1}],a,0)==rec
    assert evaluation._correction([{**rec,'charge':1}],a) is None
    a.positions[1,2]+=1e-6
    assert evaluation._correction([rec],a) is None


def test_refinement_only_updates_mapped_rows(evaluation,tmp_path):
    p=tmp_path/'result.csv'
    pd.DataFrame({'energy [eV]':[1.,2.,3.]}).to_csv(p,index=False)
    records=[dict(geometry_sha256='a',csv='result.csv',row=0,thermal_corr_G_kcal_mol=2.),dict(geometry_sha256='b',csv='result.csv',row=2,thermal_corr_G_kcal_mol=3.)]
    df=pd.DataFrame({'geometry_sha256':['a','b'],'time_evaluation [s]':[1.,2.],'energy [eV]':[3.,4.],'energy [kcal/mol]':[30.,40.],evaluation.G_REFINE:[32.,43.]})
    before=p.read_bytes()
    with pytest.raises(ValueError,match='geometry'):
        evaluation.merge_refinement(tmp_path,df.assign(geometry_sha256=['a','wrong']),records)
    assert p.read_bytes()==before
    evaluation.merge_refinement(tmp_path,df,records)
    result=pd.read_csv(p)
    assert result['energy [eV]'].tolist()==[1.,2.,3.]
    assert result.loc[2,'energy_refine [eV]']==4.
    assert pd.isna(result.loc[1,'energy_refine [eV]'])
    assert result.loc[2,'Delta G_refine vs. reactant [kcal/mol] (HL//LL)']==11.


def test_automatic_job_stages_one_snapshot(tmp_path, monkeypatch):
    db={}
    root=tmp_path/'jobs'
    source=root/'parent'/'run_output'
    source.mkdir(parents=True)
    (source/'optpoints').mkdir()
    traj=source/'optpoints/optpoints.traj'
    traj.write_bytes(b'original trajectory')
    atomic_json(source/'resolved_config.json', {'CROSS_WORKER_MODEL':'tauri-l','MULT':1,'CHARGE':0})
    def job_dir(sid,jid): return root/jid
    def save(job): db[job['job_id']]=dict(job)
    monkeypatch.setitem(sys.modules,'app_core.session_manager',SimpleNamespace(
        default_job_payload=lambda sid,jid:dict(session_id=sid,job_id=jid,status='queued',output_dir=str(root/jid/'run_output')),
        default_pyscf_config=lambda:{},get_job=lambda sid,jid:db.get(jid),get_session=lambda sid:{'pyscf_config':{'profile':'test'}},
        job_dir=job_dir,next_job_id=lambda sid:'002',save_job=save,insert_job_payload=save,
        list_job_payloads=lambda sid:list(db.values())))
    monkeypatch.setitem(sys.modules,'app_core.job_runner',SimpleNamespace(build_command=lambda **kw:['mock']))
    monkeypatch.setitem(sys.modules,'app_core.job_manifest',SimpleNamespace(manifest_input=lambda **kw:{},write_job_manifest=lambda *a,**kw:None))
    spec=importlib.util.spec_from_file_location('app_core.test_additional_jobs',ROOT/'app/app_core/additional_jobs.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    parent=dict(session_id='s',job_id='parent',status='completed',output_dir=str(source),method='orbmol')
    child=mod.automatic_evaluation(parent)
    assert child['job_id']=='002'
    assert child['source_job_id']=='parent' and child['evaluation_model']=='tauri-l'
    assert child['config_overrides']['EVALUATION_AUX'] is True
    assert Path(child['inputs'][0]).read_bytes()==b'original trajectory'
    traj.write_bytes(b'changed source')
    assert mod.automatic_evaluation(parent)['job_id']==child['job_id']
    assert Path(child['inputs'][0]).read_bytes()==b'original trajectory'
    parent.pop('cross_worker_job_id')
    assert mod.automatic_evaluation(parent)['job_id']=='002'
    assert len(db)==2
