"""Fixed worker entrypoint. Only the selected job directory is mounted."""
import os
import hashlib
import importlib.metadata
import platform
import sys
from pathlib import Path
from .worker_contract import REQUEST, atomic_json, read_json, worker_args
from .workflow_runner import run_workflow


def validate_colab_profiles(root, args, config):
    if args.workflow == "Figure refresh only":
        return
    levels = [args.method]
    if config.get("REFINE_ENERGY_ON", args.refine):
        levels.append(config.get("REFINE_CALC_TYPE", "pyscf_high"))
    profiles = tuple(k for k in ("pyscf", "pyscf_high") if k in levels)
    if profiles:
        from input_validation import split_issues, validate_pyscf_config_for_save
        path = root / "pyscf_config.json"
        settings = read_json(path)
        errors, warnings = split_issues(validate_pyscf_config_for_save(settings, profiles=profiles))
        for warning in warnings:
            print(warning)
        if errors:
            raise ValueError("\n".join(errors))
        atomic_json(path, settings)


def main():
    root = Path(sys.argv[1]).resolve()
    request = read_json(root / REQUEST)
    args = worker_args(request, root)
    if request['worker'] != os.environ.get('MOLSCOUT_WORKER_KIND'):
        raise RuntimeError('Wrong worker image for requested method')
    config = read_json(args.config) if args.config else {}
    if request.get('schema_version', 1) >= 3:
        # Save the exact VIB/refinement geometries and the thermal correction for
        # subsequent main-environment or manually submitted evaluation stages.
        config['RECORD_REFINEMENT_TARGETS'] = True
        config['DEFERRED_REFINE_ON'] = bool(request.get('deferred_refine'))
        columns = list(config.get('THERMO_EXTRA_CSV_COLUMNS', []))
        if 'thermal_corr_G [kcal/mol]' not in columns:
            columns.append('thermal_corr_G [kcal/mol]')
        config['THERMO_EXTRA_CSV_COLUMNS'] = columns
    if request.get('deferred_refine'):
        config['DEFERRED_REFINE_ON'] = True
        config['REFINE_ENERGY_ON'] = False
        args.refine = False
    # Validate only PySCF profiles that execute in this worker environment.
    # Deferred DFT refinement validates its profile in the GPU4PySCF environment.
    if os.environ.get("MOLSCOUT_COLAB_RUNNER") == "1":
        validate_colab_profiles(root, args, config)
    if request['worker'] == 'tauri':
        from .tauri_settings import validate_tauri_job
        validate_tauri_job(config, refine=bool(config.get('REFINE_ENERGY_ON', args.refine)))
    if (root / 'pyscf_config.json').is_file():
        config['PYSCF_CONFIG_FILE'] = str(root / 'pyscf_config.json')
    runtime_config = root / 'worker_config.json'
    atomic_json(runtime_config, config)
    args.config = str(runtime_config)
    packages = {}
    for name in (
        'ase', 'sella', 'pydmf', 'cyipopt', 'pyscf', 'gpu4pyscf', 'orb-models',
        'upet', 'hyff', 'torch', 'so3lr', 'jax', 'jaxlib', 'flax', 'jax-md',
        'numpy', 'scipy',
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    revision = Path('/opt/so3lr-revision.txt')
    lock = Path('/opt/so3lr/uv.lock')
    provenance = {
        'schema_version': 1,
        'request_id': request['request_id'],
        'worker': request['worker'],
        'method': args.method,
        'python': platform.python_version(),
        'packages': packages,
    }
    if request['worker'] == 'tauri':
        provenance.update(
            model=f"so3lr-tauri-{args.tauri_size or config.get('TAURI_SIZE', 'l')}-{config.get('TAURI_RELEASE', '2606')}",
            model_license='CC BY-NC 4.0',
            precision='float64',
            lr_cutoff_A=config.get('TAURI_LR_CUTOFF', 100.0),
            so3lr_revision=revision.read_text().strip() if revision.is_file() else None,
            upstream_lock_sha256=hashlib.sha256(lock.read_bytes()).hexdigest() if lock.is_file() else None,
        )
    if request['worker'] == 'orbmol':
        provenance.update(
            model=f"orbmol-{args.orbmol_version or config.get('ORBMOL_VERSION', 'v2')}",
            precision='float64',
        )
    if request['worker'] == 'hyff':
        from hyff_primary import WEIGHTS_SHA256
        provenance.update(
            model='hyff-mol-pro-1.5',
            precision='float32',
            engine='eager',
            weights_sha256=WEIGHTS_SHA256,
            charge=args.charge,
            multiplicity=config.get('MULT', 1),
        )
    if request['worker'] == 'upet':
        provenance.update(
            model=f"pet-omol-{config.get('UPET_SIZE', 's')}-1.0.0",
            precision='float64',
            electronic_state='neutral singlet only',
        )
    atomic_json(root / 'worker_environment.json', provenance)
    os.chdir(root)
    run_workflow(args)


if __name__ == '__main__':
    main()
