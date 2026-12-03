"""Tauri configuration and Phase 1/2 capability limits."""
import math

TAURI_SIZES = ('s', 'm', 'l')
DEFAULT_TAURI_SIZE = 'l'


def validate_tauri_job(config, *, refine=False):
    if config.get('TAURI_SIZE', DEFAULT_TAURI_SIZE) not in TAURI_SIZES:
        raise ValueError('TAURI_SIZE must be s, m or l')
    if str(config.get('TAURI_RELEASE', '2606')) not in {'2602', '2606'}:
        raise ValueError('TAURI_RELEASE must be 2602 or 2606')
    cutoff = config.get('TAURI_LR_CUTOFF', 100.0)
    if isinstance(cutoff, bool) or not isinstance(cutoff, (int, float)) or not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError('TAURI_LR_CUTOFF must be finite and positive')
    if not isinstance(config.get('TAURI_EXPORT_AUX', True), bool):
        raise ValueError('TAURI_EXPORT_AUX must be boolean')
    if config.get('SCAN_MF_ON') or config.get('CROSS_BACKEND_MODELS'):
        raise ValueError('Tauri cross-worker evaluation / MF-SCAN is not supported in Phase 1/2')
    if refine:
        raise ValueError('Tauri worker cannot run DFT refinement yet; submit DFT as a separate main-environment job')
