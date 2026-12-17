"""Phase 3 job routing and display helpers, independent of ML libraries."""
from __future__ import annotations

MLIP_METHODS = ('so3lr-tauri', 'orbmol', 'upet-omol', 'hyff-mol-pro')
UPET_SIZES = ('s', 'l')
DEFAULT_UPET_SIZE = 's'


def validate_hyff_job(config, *, refine=False):
    if str(config.get('ALPB_SOLVENT', 'None')) != 'None':
        raise ValueError('HyFF-Mol-Pro is vacuum-only. Disable ALPB.')
    if config.get('SCAN_MF_ON') or config.get('CROSS_BACKEND_MODELS'):
        raise ValueError('HyFF-Mol-Pro requires a separate worker for cross-backend evaluation and cannot run MF-SCAN.')
    if refine:
        raise ValueError('Use deferred PySCF refinement after the HyFF worker exits.')
    if config.get('DEVICE', 'cuda') not in ('cpu', 'cuda'):
        raise ValueError('HyFF DEVICE must be cpu or cuda')


def validate_upet_job(config, *, charge, refine=False):
    if config.get('UPET_SIZE', DEFAULT_UPET_SIZE) not in UPET_SIZES:
        raise ValueError('UPET_SIZE must be s or l')
    # The 1.0.0 checkpoints respond to charge and spin after reset, but the
    # UPET 0.3.1 ASE cache misses state-only changes. See check_pet_omol_states.
    if int(charge) != 0 or int(config.get('MULT', 1)) != 1:
        raise ValueError('PET-OMol Primary is limited to neutral singlets until charge/spin conditioning is verified.')
    if refine or config.get('SCAN_MF_ON') or config.get('CROSS_BACKEND_MODELS'):
        raise ValueError('UPET Primary does not yet support inline DFT, MF-SCAN or cross-worker comparison.')
    if str(config.get('ALPB_SOLVENT', 'None')) != 'None' and 'ALPB_SOLVENT' in config:
        raise ValueError('UPET Primary is vacuum-only; ALPB is not available.')


def method_display(job):
    method = str(job.get('method') or '-')
    cfg = job.get('config_overrides') or {}
    if method in ('orbmol', 'orbmol+alpb'):
        return 'OrbMol-' + str(cfg.get('ORBMOL_VERSION', 'v2')) + ('+ALPB' if method.endswith('+alpb') else '')
    if method == 'so3lr-tauri':
        return 'Tauri-' + str(cfg.get('TAURI_SIZE', 'l')).upper()
    if method == 'hyff-mol-pro':
        return 'HyFF-Mol-Pro'
    if method == 'upet-omol':
        return 'PET-OMol-' + str(cfg.get('UPET_SIZE', DEFAULT_UPET_SIZE)).upper()
    return method


def workflow_display(job):
    name = str(job.get('workflow') or job.get('name') or '-')
    if name == 'Single-point Evaluation':
        return 'SPC'
    if name == 'Energy Refinement':
        return 'ER'
    if name == 'Figure refresh only':
        return 'FIG'
    steps = job.get('workflow_steps')
    if not isinstance(steps, dict) or not steps:
        return name
    if name == 'Concatenation & Batch' or (job.get('config_overrides') or {}).get('INIT_PATH_METHOD') == 'CAT':
        # CAT is not a reaction-path search; retain the special job type.
        return 'CAT ' + ''.join(c if steps.get(k) else '-' for c, k in [('V','vib'),('E','refine')])
    return ''.join(c if steps.get(k) else '-' for c, k in [('I','initial_path'),('T','ts_opt'),('R','irc'),('V','vib'),('E','refine')])


def primary_specs(method, extras, *, orbmol_version, tauri_size, upet_size, alpb_solvent,
                  extra_orbmol_version='v2', extra_tauri_size='l', extra_upet_size='s'):
    """Return one independent method/config per selected Primary; no shared paths."""
    if len(set(extras)) != len(extras) or any(m not in MLIP_METHODS or m == method for m in extras):
        raise ValueError('Invalid additional Primary method selection.')
    specs = []
    for i, m in enumerate([method, *extras]):
        solvent = alpb_solvent if i == 0 else 'None'
        effective = 'orbmol+alpb' if m == 'orbmol' and solvent != 'None' else m
        specs.append((effective, {
            'ORBMOL_VERSION': str(orbmol_version if i == 0 else extra_orbmol_version),
            'TAURI_SIZE': str(tauri_size if i == 0 else extra_tauri_size),
            'UPET_SIZE': str(upet_size if i == 0 else extra_upet_size),
            'ALPB_SOLVENT': str(solvent),
        }))
    return specs
