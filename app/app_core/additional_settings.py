"""Single backend reservation, without importing any model libraries."""
MODELS = {
    'orbmol-v1': ('orbmol', {'ORBMOL_VERSION': 'v1'}),
    'orbmol-v2': ('orbmol', {'ORBMOL_VERSION': 'v2'}),
    'tauri-s': ('so3lr-tauri', {'TAURI_SIZE': 's'}),
    'tauri-m': ('so3lr-tauri', {'TAURI_SIZE': 'm'}),
    'tauri-l': ('so3lr-tauri', {'TAURI_SIZE': 'l'}),
    'pet-omol-s': ('upet-omol', {'UPET_SIZE': 's'}),
    'pet-omol-l': ('upet-omol', {'UPET_SIZE': 'l'}),
    'hyff-mol-pro': ('hyff-mol-pro', {}),
    'pyscf': ('pyscf', {}),
    'pyscf_high': ('pyscf_high', {}),
}


def model_spec(model):
    if not isinstance(model, str) or model not in MODELS:
        raise ValueError(f'Unknown evaluation model: {model}')
    method, cfg = MODELS[model]
    return method, dict(cfg)


def reserved_cross_model(config, *, charge=None):
    value = config.get('CROSS_WORKER_MODEL')
    if value in (None, '', 'none'):
        return None
    method, _ = model_spec(value)
    if method.startswith('pyscf'):
        raise ValueError('Use Energy Refinement or Results for DFT evaluation.')
    if method == 'upet-omol':
        q = config.get('CHARGE', 0) if charge is None else charge
        if int(q) != 0 or int(config.get('MULT', 1)) != 1:
            raise ValueError('PET-OMol evaluation is limited to neutral singlets.')
    return value
