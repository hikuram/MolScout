"""Shared Streamlit GUI for MolScout remote usage."""

from __future__ import annotations

import hashlib
import html
import inspect
import importlib.metadata
import importlib.util
import json
import math
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from app_ui.i18n import t, tf
from app_ui.colab_ui import evaluation_models, independent_workers, is_colab_mode
from app_core.colab_bridge import COLAB_SUPPORTED_UI_METHODS, is_colab_only_mode, validate_colab_method
from app_ui.log_viewer import render_log_viewer
from app_ui.chain_controls import chain_controls, preview_chain
from app_core.irc_jobs import prepare_chain
from app_ui.submit_inputs import queue_button, memory_file, guard_change, request_reset, require_one_frame, show_snapshot, xyz_input
from app_core.followup import attach_parent

from app_core.archive_manager import (
    build_job_archive,
    build_merged_csv_archive,
    build_selected_jobs_archive,
    build_session_archive,
)
from app_core.presets import (
    DEFAULT_PRESET, PRESETS, PRESET_STEPS as WORKFLOW_PRESET_STEPS,
    STEP_FIELDS as WORKFLOW_STEP_FIELDS,
)
from app_core.config import (
    DEFAULT_ALPB_SOLVENT,
    DEFAULT_ORBMOL_VERSION,
    DEFAULT_METHOD,
    DEFAULT_TBLITE_ACCURACY,
    IMAGE_EXTENSIONS,
    INPUT_EXTENSIONS,
    JSON_EXTENSIONS,
    LOG_EXTENSIONS,
    METHOD_OPTIONS,
    ORBMOL_VERSION_OPTIONS,
    PACKAGE_CHECKS,
    RESULT_CANDIDATES,
    SAMPLE_INPUT_ROOT,
    TABLE_EXTENSIONS,
    WORKFLOW_LABELS,
    XYZ_EXTENSIONS,
)
from app_core.job_runner import build_command, reload_job, workflow_script_name
from app_core.job_manifest import manifest_input, write_job_manifest
from app_core.paths import APP_DIR, AUTO_REFRESH_SECONDS, SESSION_RETENTION_DAYS, WORKER_LOG_FILE, ensure_app_dirs
from app_core.cross_backend_settings import (
    CROSS_BACKEND_UI_DEFAULTS,
    cross_backend_config_overrides,
    cross_backend_defaults_for_save,
    selected_models as selected_cross_backend_models,
)
from app_core.tauri_settings import DEFAULT_TAURI_SIZE, TAURI_SIZES, validate_tauri_job
from app_core.backend_settings import (MLIP_METHODS, DEFAULT_UPET_SIZE, UPET_SIZES,
    validate_upet_job, validate_hyff_job, primary_specs, method_display, workflow_display)
from app_core.population_settings import (
    POPULATION_UI_DEFAULTS,
    population_config_overrides,
    selected_population_methods,
)
from app_core.queue_manager import (
    delete_job_from_queue,
    request_stop_job,
    enqueue_job,
    enqueue_jobs,
    delete_job_record,
    queue_snapshot,
    remove_from_queue,
    reorder_queue_for_session,
    sync_queue_state,
    worker_is_running,
)
from app_core.session_manager import (
    create_job,
    create_session,
    default_pyscf_config,
    get_job,
    get_session,
    job_dir,
    list_existing_inputs,
    list_jobs,
    list_sessions,
    save_job,
    save_session,
    session_dir,
    touch_session,
)
from app_core.system_monitor import storage_admission_status, system_snapshot
from app_core.utils import file_size_label, now_iso, safe_name, tail_text
from input_validation import (
    ALPB_TO_SMD_SOLVENT,
    read_structure_bytes_strict,
    read_structure_file_strict,
    split_issues,
    validate_charge_spin,
    validate_endpoint_pair,
    validate_mixed_level_solvation,
    validate_pyscf_config_for_save,
    validate_scan_constraints,
    validate_dmf_constraint_fallback,
)

REFRESHABLE_JOB_STATUSES = {"running", "cancel_requested", "queued"}
APP_TZ = ZoneInfo("Asia/Tokyo")
APP_TIME_LABEL = "JST"
ISO_TIMESTAMP_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}"
    r"(?::\d{2}(?:\.\d{1,6})?)?"
    r"(?:Z|[+-]\d{2}:?\d{2})?"
)


def parse_app_time(value: object) -> datetime | None:
    if isinstance(value, datetime):
        stamp = value
    else:
        text = str(value or "").strip()
        if not text or text == "-":
            return None
        match = ISO_TIMESTAMP_RE.search(text)
        if match:
            text = match.group(0)
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            stamp = datetime.fromisoformat(text)
        except ValueError:
            return None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.astimezone(APP_TZ)


def format_app_time(value: object, fallback: str = "-") -> str:
    stamp = parse_app_time(value)
    if stamp is None:
        return fallback
    return stamp.strftime(f"%Y-%m-%d %H:%M {APP_TIME_LABEL}")


def format_worker_log_time(text: str) -> str:
    def replace_match(match: re.Match[str]) -> str:
        following = text[match.end():match.end() + 8]
        if following.lstrip().startswith(APP_TIME_LABEL):
            return match.group(0)
        converted = format_app_time(match.group(0), fallback=match.group(0))
        return converted

    return ISO_TIMESTAMP_RE.sub(replace_match, text)

WORKFLOW_DISPLAY_LABELS = {name: spec[0] for name, spec in PRESETS.items()}


SUBMIT_DEFAULTS_KEY = "submit_defaults"
PATH_SUBMIT_SECTION = "path_search"
CONCAT_SUBMIT_SECTION = "concat"

INITIAL_PATH_DEFAULTS = {
    "init_path_method": "DMF",
    "nmove": 40,
    "dmf_convergence": "tight",
    "update_teval": False,
    "neb_images": 10,
    "neb_spring_constant": 0.1,
    "neb_climb": True,
    "scan_preset": "custom",
    "scan_type": "bond",
    "scan_type_previous": "bond",
    "scan_indices_text": "0,1",
    "scan_steps": 10,
    "scan_step_mode": "steps",
    "scan_step_size": 0.05,
    "scan_range_mode": "auto_to_absolute",
    "scan_start_auto": True,
    "scan_start_val": 0.0,
    "scan_end_val": 2.0,
    "scan_start_delta": 0.0,
    "scan_end_delta": 1.0,
    "scan_mf_on": False,
    "scan_mf_interval": 2,
}

MODULE_DEFAULTS = {
    "use_sella_in_opt": False,
    "opt_fmax": 0.01,
    "tsopt_fmax": 0.0004,
    "refine_calc_type": "pyscf_high",
    "sella_internal_auto": True,
    "sella_internal": True,
    "irc_dx_init": 0.06,
    "irc_dx_max": 0.12,
    "irc_dx_min": 0.02,
    "opt_optpoints_again_on": False,
    "fixed_atoms_text": "",
}

METHOD_DEFAULTS = {
    "method": DEFAULT_METHOD,
    "custom": DEFAULT_METHOD,
    "orbmol_version": DEFAULT_ORBMOL_VERSION,
    "tauri_size": DEFAULT_TAURI_SIZE,
    "upet_size": DEFAULT_UPET_SIZE,
    "tauri_export_aux": True,
    "alpb_solvent": "None",
    "tblite": "hybrid",
    "tblite_accuracy": DEFAULT_TBLITE_ACCURACY,
}

PATH_SUBMIT_DEFAULTS = {
    "preset": DEFAULT_PRESET,
    **INITIAL_PATH_DEFAULTS,
    **METHOD_DEFAULTS,
    **{f"workflow_step_{name}": value for name, value in WORKFLOW_PRESET_STEPS[DEFAULT_PRESET].items()},
    "charge": 0,
    "mult": 1,
    "temp": 298.15,
    "result_name": "result.csv",
    "refine_input_on": True,
    "pick_optpoints_on": True,
    "save_fig_on": True,
    **POPULATION_UI_DEFAULTS,
    **CROSS_BACKEND_UI_DEFAULTS,
    **MODULE_DEFAULTS,
}

CONCAT_SUBMIT_DEFAULTS = {
    **METHOD_DEFAULTS,
    "do_opt": False,
    "do_vib": False,
    "do_refine": False,
    "charge": 0,
    "mult": 1,
    "temp": 298.15,
    "result_name": "result.csv",
    "save_fig_on": True,
    "pick_optpoints_on": False,
    **POPULATION_UI_DEFAULTS,
    **CROSS_BACKEND_UI_DEFAULTS,
    **MODULE_DEFAULTS,
}


def session_submit_defaults(session: dict, section: str) -> dict[str, object]:
    defaults = session.get(SUBMIT_DEFAULTS_KEY, {})
    if not isinstance(defaults, dict):
        return {}
    section_defaults = defaults.get(section, {})
    if not isinstance(section_defaults, dict):
        return {}
    result = dict(section_defaults)
    # One-time compatibility for defaults saved by the previous two-checkbox UI.
    # If both were checked, prefer the new explicit OFF default rather than
    # arbitrarily choosing S or L.
    if "cross_model" not in result:
        old_s = result.get("cross_pet_omol_s") is True
        old_l = result.get("cross_pet_omol_l") is True
        if old_s != old_l:
            result["cross_model"] = "pet-omol-s" if old_s else "pet-omol-l"
    return result


def prefixed_state_keys(prefix: str, names: list[str]) -> dict[str, str]:
    return {name: f"{prefix}_{name}" for name in names}


def path_submit_state_keys(session_id: str) -> dict[str, str]:
    path_prefix = f"{session_id}_path"
    keys = {
        "preset": f"{session_id}_preset",
        **prefixed_state_keys(path_prefix, list(INITIAL_PATH_DEFAULTS)),
        **prefixed_state_keys(session_id, list(METHOD_DEFAULTS)),
        **{f"workflow_step_{name}": workflow_step_key(session_id, name) for name in WORKFLOW_STEP_FIELDS},
        "charge": f"{session_id}_charge",
        "mult": f"{session_id}_mult",
        "temp": f"{session_id}_temp",
        "result_name": f"{session_id}_res",
        "refine_input_on": f"{session_id}_refine_input_on",
        "pick_optpoints_on": f"{session_id}_pick_optpoints",
        "save_fig_on": f"{session_id}_savefig",
    }
    keys.update(prefixed_state_keys(session_id, list(POPULATION_UI_DEFAULTS)))
    keys.update(prefixed_state_keys(session_id, list(CROSS_BACKEND_UI_DEFAULTS)))
    keys.update(prefixed_state_keys(path_prefix, list(MODULE_DEFAULTS)))
    return keys


def concat_submit_state_keys(session_id: str) -> dict[str, str]:
    prefix = f"{session_id}_cat"
    keys = {
        **prefixed_state_keys(prefix, list(METHOD_DEFAULTS)),
        "do_opt": f"{prefix}_do_opt",
        "do_vib": f"{prefix}_do_vib",
        "do_refine": f"{prefix}_do_refine",
        "charge": f"{prefix}_charge",
        "mult": f"{prefix}_mult",
        "temp": f"{prefix}_temp",
        "result_name": f"{prefix}_res",
        "save_fig_on": f"{prefix}_savefig",
        "pick_optpoints_on": f"{prefix}_pick_optpoints",
    }
    keys.update(prefixed_state_keys(prefix, list(POPULATION_UI_DEFAULTS)))
    keys.update(prefixed_state_keys(prefix, list(CROSS_BACKEND_UI_DEFAULTS)))
    keys.update(prefixed_state_keys(prefix, list(MODULE_DEFAULTS)))
    return keys


def apply_submit_defaults(
    session: dict,
    section: str,
    built_in_defaults: dict[str, object],
    state_keys: dict[str, str],
    *,
    force: bool = False,
) -> dict[str, object]:
    defaults = {**built_in_defaults, **session_submit_defaults(session, section)}
    for name, key in state_keys.items():
        if name in defaults and (force or key not in st.session_state):
            st.session_state[key] = defaults[name]
    return defaults


def save_submit_defaults(session: dict, section: str, values: dict[str, object]) -> None:
    updated = dict(session)
    defaults = dict(updated.get(SUBMIT_DEFAULTS_KEY, {}))
    defaults[section] = values
    updated[SUBMIT_DEFAULTS_KEY] = defaults
    save_session(updated)


def submit_reset_pending_key(session_id: str, section: str) -> str:
    return f"{session_id}_{section}_reset_pending"


def sync_submit_default_trackers(session_id: str, preset: str) -> None:
    st.session_state[f"{session_id}_workflow_dependent_preset_applied"] = preset
    st.session_state[f"{session_id}_workflow_step_preset_applied"] = preset


def workflow_step_key(session_id: str, step_name: str) -> str:
    return f"{session_id}_workflow_step_{step_name}"


def workflow_step_defaults(preset: str, mode: str) -> dict[str, bool]:
    defaults = dict(WORKFLOW_PRESET_STEPS.get(preset, WORKFLOW_PRESET_STEPS["Full workflow"]))
    if mode != "reactant_product":
        defaults["initial_path"] = False
    return defaults


def sync_workflow_step_state(session_id: str, preset: str, mode: str) -> None:
    defaults = workflow_step_defaults(preset, mode)
    tracker_key = f"{session_id}_workflow_step_preset_applied"
    preset_changed = st.session_state.get(tracker_key) != preset
    if preset_changed or f"{session_id}_from_ts" not in st.session_state:
        st.session_state[f"{session_id}_from_ts"] = preset == "IRC"
    for step_name, default_value in defaults.items():
        key = workflow_step_key(session_id, step_name)
        if preset_changed or key not in st.session_state:
            st.session_state[key] = default_value
    if mode != "reactant_product":
        st.session_state[workflow_step_key(session_id, "initial_path")] = False
    st.session_state[tracker_key] = preset


def reset_scan_settings(prefix: str) -> None:
    st.session_state[f"{prefix}_scan_type"] = "bond"
    st.session_state[f"{prefix}_scan_type_previous"] = "bond"
    st.session_state[f"{prefix}_scan_indices_text"] = "0,1"
    st.session_state[f"{prefix}_scan_steps"] = 10
    st.session_state[f"{prefix}_scan_step_mode"] = "steps"
    st.session_state[f"{prefix}_scan_step_size"] = 0.05
    st.session_state[f"{prefix}_scan_range_mode"] = "auto_to_absolute"
    st.session_state[f"{prefix}_scan_start_auto"] = True
    st.session_state[f"{prefix}_scan_start_val"] = 0.0
    st.session_state[f"{prefix}_scan_end_val"] = 2.0
    st.session_state[f"{prefix}_scan_start_delta"] = 0.0
    st.session_state[f"{prefix}_scan_end_delta"] = 1.0
    st.session_state[f"{prefix}_scan_preset"] = "custom"
    st.session_state[f"{prefix}_scan_mf_on"] = False
    st.session_state[f"{prefix}_scan_mf_interval"] = 2


def reset_initial_path_detail_settings(prefix: str) -> None:
    st.session_state[f"{prefix}_nmove"] = 40
    st.session_state[f"{prefix}_dmf_convergence"] = "tight"
    st.session_state[f"{prefix}_update_teval"] = False
    st.session_state[f"{prefix}_neb_images"] = 10
    st.session_state[f"{prefix}_neb_spring_constant"] = 0.1
    st.session_state[f"{prefix}_neb_climb"] = True
    reset_scan_settings(prefix)


def sync_workflow_dependent_state(session_id: str, preset: str) -> None:
    tracker_key = f"{session_id}_workflow_dependent_preset_applied"
    previous = st.session_state.get(tracker_key)
    if previous == preset:
        return

    # Switching steps with the same input should preserve the selected model and solvent.
    same_input = previous in WORKFLOW_LABELS and (
        WORKFLOW_LABELS[previous]["input_mode"] == WORKFLOW_LABELS[preset]["input_mode"]
    )
    if same_input or st.session_state.get(f"{session_id}_followup"):
        st.session_state[tracker_key] = preset
        return
    path_prefix = f"{session_id}_path"
    st.session_state[f"{path_prefix}_init_path_method"] = "DMF"
    reset_initial_path_detail_settings(path_prefix)
    st.session_state[f"{session_id}_method"] = DEFAULT_METHOD
    st.session_state[f"{session_id}_custom"] = DEFAULT_METHOD
    st.session_state[f"{session_id}_orbmol_version"] = DEFAULT_ORBMOL_VERSION
    st.session_state[f"{session_id}_tauri_size"] = DEFAULT_TAURI_SIZE
    st.session_state[f"{session_id}_upet_size"] = DEFAULT_UPET_SIZE
    st.session_state[f"{session_id}_alpb_solvent"] = "None"
    st.session_state[f"{session_id}_tblite"] = "hybrid"
    st.session_state[f"{session_id}_tblite_accuracy"] = DEFAULT_TBLITE_ACCURACY

    st.session_state[tracker_key] = preset


def _supports_st_param(fn, name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def theme_mode() -> str:
    """Return active theme ('light' or 'dark'), honoring the user's browser toggle."""
    try:
        ctx_theme = getattr(st.context, "theme", None)
        ctx_type = getattr(ctx_theme, "type", None)
        if ctx_type in {"light", "dark"}:
            return str(ctx_type)
    except Exception:
        pass
    base = st.get_option("theme.base")
    return base if base in {"light", "dark"} else "light"


def inject_css() -> None:
    """Apply balanced spacing and theme-variable styles without overriding text line-height or colors."""
    st.html(
        """
<style>
/* Moderate layout spacing: preserve Streamlit default text line-height & Light/Dark colors */
.block-container {
  padding-top: 2.4rem;
  padding-bottom: 1.8rem;
}
section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] {
  padding-top: 1.0rem;
  padding-bottom: 1.25rem;
}
div[data-testid="stVerticalBlock"] {
  gap: 0.72rem;
}
div[data-testid="stHorizontalBlock"] {
  gap: 0.75rem;
}
div[data-testid="stVerticalBlockBorderWrapper"],
div[data-testid="stForm"] {
  padding: 0.85rem 1.0rem;
}
.block-container hr,
section[data-testid="stSidebar"] hr {
  margin: 0.65rem 0;
}
/* Compact single-DOM 2x2 SVG sidebar monitor */
.mon-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.42rem;
  margin: 0.25rem 0 0.35rem 0;
}
.mon-card {
  border: 1px solid color-mix(in srgb, var(--text-color) 16%, transparent);
  border-radius: 0.5rem;
  background: var(--secondary-background-color);
  padding: 0.42rem 0.52rem 0.36rem 0.52rem;
  min-width: 0;
}
.mon-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 0.25rem;
}
.mon-label {
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 0.02em;
  text-transform: uppercase;
  opacity: 0.75;
}
.mon-val {
  font-size: 0.94rem;
  font-weight: 700;
  line-height: 1.25;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.mon-sub {
  font-size: 0.72rem;
  opacity: 0.72;
  line-height: 1.3;
  margin-top: 0.08rem;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.mon-chart {
  margin-top: 0.24rem;
  height: 24px;
}
.mon-chart svg {
  width: 100%;
  height: 24px;
  display: block;
}
.mon-chart path.area {
  opacity: 0.16;
}
.mon-chart path.line {
  fill: none;
  stroke-width: 1.7;
  stroke-linecap: round;
  stroke-linejoin: round;
}
.app-badge {
  display: inline-block;
  padding: 0.18rem 0.5rem;
  border-radius: 999px;
  background: var(--secondary-background-color);
  color: var(--text-color);
  border: 1px solid color-mix(in srgb, var(--text-color) 18%, transparent);
  font-size: 0.8rem;
  margin-right: 0.35rem;
}
.workflow-summary {
  border: 1px solid color-mix(in srgb, var(--text-color) 16%, transparent);
  border-radius: 0.5rem;
  background: var(--secondary-background-color);
  padding: 0.5rem 0.7rem;
}
.workflow-summary-label {
  color: var(--primary-color);
  font-size: 0.74rem;
  font-weight: 700;
  text-transform: uppercase;
  line-height: 1.3;
}
.workflow-summary-value {
  margin-top: 0.16rem;
  font-size: 0.92rem;
  font-weight: 600;
  line-height: 1.35;
  overflow-wrap: anywhere;
}
.workflow-step {
  display: grid;
  grid-template-columns: 2.6rem 3.8rem minmax(0, 1fr);
  gap: 0.65rem;
  align-items: center;
  border: 1px solid color-mix(in srgb, var(--text-color) 16%, transparent);
  border-left: 3px solid var(--primary-color);
  border-radius: 0.5rem;
  background: var(--background-color);
  padding: 0.5rem 0.7rem;
  margin-bottom: 0.38rem;
}
.workflow-step.inactive {
  opacity: 0.48;
  border-left-color: color-mix(in srgb, var(--text-color) 20%, transparent);
  border-style: dashed;
}
.workflow-step.base {
  border-left-color: var(--primary-color);
}
.workflow-step-number {
  font-size: 0.86rem;
  font-weight: 700;
  opacity: 0.72;
}
.workflow-step-badge {
  justify-self: start;
  min-width: 3rem;
  text-align: center;
  border-radius: 999px;
  padding: 0.14rem 0.45rem;
  font-size: 0.72rem;
  font-weight: 700;
  border: 1px solid color-mix(in srgb, var(--primary-color) 40%, transparent);
  background: color-mix(in srgb, var(--primary-color) 12%, transparent);
  color: var(--primary-color);
}
.workflow-step-badge.off {
  background: transparent;
  border-color: color-mix(in srgb, var(--text-color) 20%, transparent);
  color: inherit;
}
.workflow-step-title {
  font-size: 0.92rem;
  font-weight: 600;
  line-height: 1.35;
  overflow-wrap: anywhere;
}
.workflow-step-detail {
  margin-top: 0.12rem;
  font-size: 0.8rem;
  line-height: 1.4;
  opacity: 0.78;
  overflow-wrap: anywhere;
}
.workflow-methods {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.4rem;
  margin: -0.1rem 0 0.4rem 7rem;
}
.workflow-method {
  border: 1px solid color-mix(in srgb, var(--text-color) 18%, transparent);
  border-radius: 999px;
  padding: 0.18rem 0.5rem;
  text-align: center;
  font-size: 0.76rem;
  font-weight: 600;
  opacity: 0.62;
}
.workflow-method.active {
  color: var(--primary-color);
  border-color: color-mix(in srgb, var(--primary-color) 45%, transparent);
  background: color-mix(in srgb, var(--primary-color) 12%, transparent);
  opacity: 1;
}
.workflow-method.disabled {
  opacity: 0.35;
}
</style>
"""
    )


def ensure_worker_running() -> None:
    if is_colab_only_mode():
        return
    if worker_is_running():
        return
    cmd = [sys.executable, "-m", "app_core.queue_worker"]
    WORKER_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with WORKER_LOG_FILE.open("a", encoding="utf-8") as worker_log:
        worker_log.write(f"[{datetime.now(timezone.utc).replace(microsecond=0).isoformat()}] launching worker: {' '.join(cmd)}\n")
        worker_log.flush()
        subprocess.Popen(  # noqa: S603
            cmd,
            cwd=str(APP_DIR),
            stdout=worker_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def _first_available_import(module_names: list[str]) -> tuple[str | None, str | None]:
    errors = []
    for module_name in module_names:
        try:
            if importlib.util.find_spec(module_name) is not None:
                return module_name, None
        except Exception as exc:
            errors.append(f"{module_name}: {exc}")
    return None, "\n".join(errors)


def _first_distribution_version(distribution_names: list[str]) -> tuple[str | None, str | None]:
    for distribution_name in distribution_names:
        try:
            return importlib.metadata.version(distribution_name), distribution_name
        except importlib.metadata.PackageNotFoundError:
            continue
    return None, None


def dependency_rows() -> list[dict[str, str]]:
    rows = []
    for check in PACKAGE_CHECKS:
        package = str(check["package"])
        imports = [str(name) for name in check.get("imports", [package])]
        distributions = [str(name) for name in check.get("distributions", [package])]
        required = bool(check.get("required", True))
        import_name, import_error = _first_available_import(imports)
        version, distribution_name = _first_distribution_version(distributions)
        installed = import_name is not None
        status = "ready" if installed else "missing"
        if not installed and not required:
            status = "optional"
        rows.append(
            {
                "package": package,
                "label": str(check["label"]),
                "status": status,
                "version": version or "-",
                "import": import_name or ", ".join(imports),
                "distribution": distribution_name or ", ".join(distributions),
                "note": import_error or "",
            }
        )
    return rows


def list_sample_cases() -> list[str]:
    if not SAMPLE_INPUT_ROOT.exists():
        return []
    return sorted(path.name for path in SAMPLE_INPUT_ROOT.iterdir() if path.is_dir())


def sample_case_files(case_name: str) -> tuple[Path | None, Path | None]:
    case_dir = SAMPLE_INPUT_ROOT / case_name
    reactant = case_dir / "reactant.xyz"
    product = case_dir / "product.xyz"
    return (reactant if reactant.exists() else None, product if product.exists() else None)


def list_session_files(session_id: str, extensions: set[str]) -> list[Path]:
    root = session_dir(session_id)
    if not root.exists():
        return []
    return sorted(
        [path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in extensions],
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )


def write_uploaded_file(uploaded_file, target_dir: Path, filename: str) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / safe_name(filename, fallback="input.xyz")
    with target_path.open("wb") as out:
        uploaded_file.seek(0)
        shutil.copyfileobj(uploaded_file, out)
    return target_path


def copy_source_file(source_path: Path, target_dir: Path, filename: str | None = None) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    target_name = safe_name(filename or source_path.name, fallback=source_path.name)
    target_path = target_dir / target_name
    shutil.copy2(source_path, target_path)
    return target_path


def all_result_files(run_dir: Path) -> list[Path]:
    if not run_dir.exists():
        return []
    files: list[Path] = []
    for name in RESULT_CANDIDATES:
        path = run_dir / name
        if path.exists():
            files.append(path)
        categorized_path = run_dir / category_for_result_candidate(name) / name
        if categorized_path.exists():
            files.append(categorized_path)
    for pattern in ["*.csv", "*.png", "*.jpg", "*.jpeg", "*.log", "*.txt", "*.json", "*.xyz", "*.traj"]:
        files.extend(sorted(run_dir.rglob(pattern)))
    unique = {}
    for path in files:
        unique[path.resolve()] = path
    return sorted(unique.values(), key=lambda item: str(item.relative_to(run_dir)))


def all_job_json_files(job: dict) -> tuple[Path, list[Path]]:
    """Return JSON files from the complete job directory."""
    root = job_dir(str(job["session_id"]), str(job["job_id"]))
    if not root.exists():
        return root, []
    files = sorted(
        [path for path in root.rglob("*.json") if path.is_file()],
        key=lambda item: str(item.relative_to(root)),
    )
    return root, files


def category_for_result_candidate(name: str) -> str:
    suffix = Path(name).suffix.lower()
    if suffix in LOG_EXTENSIONS:
        return "Logs"
    if suffix in JSON_EXTENSIONS:
        return "Json"
    if suffix in XYZ_EXTENSIONS:
        return "XYZ"
    if suffix in TABLE_EXTENSIONS:
        return "Tables"
    return ""


def find_molscout_log(files: list[Path], run_dir: Path) -> Path | None:
    preferred = [run_dir / "Logs" / "molscout.log", run_dir / "molscout.log"]
    for path in preferred:
        if path.exists():
            return path
    matches = [path for path in files if path.name == "molscout.log"]
    return matches[0] if matches else None


def render_molscout_log_expander(files: list[Path], run_dir: Path, *, key: str) -> None:
    log_path = find_molscout_log(files, run_dir)
    with st.expander(t('Show molscout.log'), expanded=False):
        if log_path is None:
            st.info(t('molscout.log is not available yet.'))
            return
        st.caption(f"log file: `{log_path.relative_to(run_dir)}`")
        render_log_viewer(
            tail_text(log_path, max_lines=500) or "(empty file)",
            key=key,
            height=320,
        )


def parse_int_list(value: str) -> list[int]:
    if not value.strip():
        return []
    items = []
    for chunk in value.split(","):
        text = chunk.strip()
        if not text:
            continue
        items.append(int(text))
    return items


def workflow_preview_badge(active: bool | None) -> tuple[str, str]:
    if active is True:
        return "ON", t('This stage will run.')
    if active is False:
        return "OFF", t('This stage will be skipped.')
    return "BASE", t('This is a shared workflow stage.')


def workflow_preview_title(detail: str, outputs: str = "") -> str:
    tooltip = detail
    if outputs:
        tooltip = f"{tooltip}\nOutputs: {outputs}"
    return html.escape(tooltip, quote=True)


def render_workflow_summary_item(label: str, value: str) -> None:
    st.markdown(
        f"""
<div class="workflow-summary">
  <div class="workflow-summary-label">{html.escape(label)}</div>
  <div class="workflow-summary-value">{html.escape(value)}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_workflow_preview_step(
    number: int,
    title: str,
    active: bool | None,
    detail: str,
    outputs: str = "",
) -> None:
    badge, status_help = workflow_preview_badge(active)
    state_class = "inactive" if active is False else "base" if active is None else "active"
    badge_class = "off" if active is False else ""
    tooltip = workflow_preview_title(status_help, outputs)
    st.markdown(
        f"""
<div class="workflow-step {state_class}" title="{tooltip}">
  <div class="workflow-step-number">{number:02d}</div>
  <div class="workflow-step-badge {badge_class}">{badge}</div>
  <div>
    <div class="workflow-step-title">{html.escape(title)}</div>
    <div class="workflow-step-detail">{html.escape(detail)}</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_initial_path_method_preview(selected_method: str, enabled: bool) -> None:
    methods = ["DMF", "NEB", "SCAN"] if selected_method != "CAT" else ["CAT"]
    items = []
    for method_name in methods:
        state_class = "active" if selected_method == method_name else "disabled" if not enabled else ""
        tooltip = (
            f"{method_name} is selected."
            if selected_method == method_name
            else f"{method_name} is available."
            if enabled
            else f"{method_name} is unavailable while Initial Path is OFF."
        )
        items.append(
            f'<div class="workflow-method {state_class}" title="{html.escape(tooltip, quote=True)}">'
            f"{html.escape(method_name)}</div>"
        )
    st.markdown(f'<div class="workflow-methods">{"".join(items)}</div>', unsafe_allow_html=True)


SCAN_TYPE_SPECS = {
    "bond": {
        "example": "0,1",
        "count": 2,
        "unit": "Angstrom",
        "unit_label": "Å",
        "default_step_size": 0.05,
        "default_end_delta": 1.0,
        "help": t('Bond scan requires 2 atom indices. Example: 0,1'),
    },
    "angle": {
        "example": "0,1,2",
        "count": 3,
        "unit": "degree",
        "unit_label": "deg",
        "default_step_size": 5.0,
        "default_end_delta": 30.0,
        "help": t('Angle scan requires 3 atom indices. Example: 0,1,2'),
    },
    "dihedral": {
        "example": "0,1,2,3",
        "count": 4,
        "unit": "degree",
        "unit_label": "deg",
        "default_step_size": 10.0,
        "default_end_delta": 360.0,
        "help": t('Dihedral scan requires 4 atom indices. Example: 0,1,2,3'),
    },
}

SCAN_PRESET_OPTIONS = {
    "custom": {
        "label": "Custom",
        "scan_type": None,
        "range_mode": None,
        "step_mode": None,
        "start_delta": None,
        "end_delta": None,
        "start_val": None,
        "end_val": None,
        "step_size": None,
        "steps": None,
        "description": t('Manually set the scan type, atom indices, range, and step spacing.'),
    },
    "dihedral_twist_pm360": {
        "label": "Dihedral twist ±360 deg / 10 deg",
        "scan_type": "dihedral",
        "range_mode": "relative_window",
        "step_mode": "step_size",
        "start_delta": -360.0,
        "end_delta": 360.0,
        "start_val": None,
        "end_val": None,
        "step_size": 10.0,
        "steps": None,
        "description": t('Select four atoms and scan -360 -> +360 deg around the current dihedral.'),
    },
    "dihedral_twist_plus360": {
        "label": "Dihedral twist current -> +360 deg / 10 deg",
        "scan_type": "dihedral",
        "range_mode": "relative_forward",
        "step_mode": "step_size",
        "start_delta": 0.0,
        "end_delta": 360.0,
        "start_val": None,
        "end_val": None,
        "step_size": 10.0,
        "steps": None,
        "description": t('Rotate from the current dihedral to +360 deg for conformer searches or rotational barriers.'),
    },
    "dihedral_twist_minus360": {
        "label": "Dihedral twist current -> -360 deg / 10 deg",
        "scan_type": "dihedral",
        "range_mode": "relative_forward",
        "step_mode": "step_size",
        "start_delta": 0.0,
        "end_delta": -360.0,
        "start_val": None,
        "end_val": None,
        "step_size": 10.0,
        "steps": None,
        "description": t('Rotate in the reverse direction from the current dihedral to -360 deg.'),
    },
    "angle_wag_60_180": {
        "label": "Angle wag / bend 60 -> 180 deg",
        "scan_type": "angle",
        "range_mode": "absolute",
        "step_mode": "step_size",
        "start_delta": None,
        "end_delta": None,
        "start_val": 60.0,
        "end_val": 180.0,
        "step_size": 5.0,
        "steps": None,
        "description": t('Scan a three-atom angle over the absolute range 60 -> 180 deg.'),
    },
    "angle_wag_pm30": {
        "label": "Angle wag / bend ±30 deg / 5 deg",
        "scan_type": "angle",
        "range_mode": "relative_window",
        "step_mode": "step_size",
        "start_delta": -30.0,
        "end_delta": 30.0,
        "start_val": None,
        "end_val": None,
        "step_size": 5.0,
        "steps": None,
        "description": t('Wag around the central atom over +/-30 deg around the current angle.'),
    },
    "bond_stretch_plus1": {
        "label": "Bond stretch current -> +1.0 Å / 0.05 Å",
        "scan_type": "bond",
        "range_mode": "relative_forward",
        "step_mode": "step_size",
        "start_delta": 0.0,
        "end_delta": 1.0,
        "start_val": None,
        "end_val": None,
        "step_size": 0.05,
        "steps": None,
        "description": t('Stretch a two-atom distance from the current value to +1.0 Å.'),
    },
    "bond_compress_minus05": {
        "label": "Bond compression current -> -0.5 Å / 0.05 Å",
        "scan_type": "bond",
        "range_mode": "relative_forward",
        "step_mode": "step_size",
        "start_delta": 0.0,
        "end_delta": -0.5,
        "start_val": None,
        "end_val": None,
        "step_size": 0.05,
        "steps": None,
        "description": t('Compress a two-atom distance from the current value to -0.5 Å.'),
    },
}

SCAN_RANGE_MODE_OPTIONS = {
    "auto_to_absolute": "current -> absolute end",
    "absolute": "absolute start -> absolute end",
    "relative_forward": "current -> current + delta",
    "relative_window": "current + start delta -> current + end delta",
}

SCAN_STEP_MODE_OPTIONS = {
    "steps": t('Specify by number of steps'),
    "step_size": t('Specify by step size'),
}


def scan_type_spec(scan_type: str) -> dict[str, object]:
    return SCAN_TYPE_SPECS.get(scan_type, SCAN_TYPE_SPECS["bond"])


def sync_scan_indices_to_type(prefix: str) -> None:
    scan_type_key = f"{prefix}_scan_type"
    previous_key = f"{prefix}_scan_type_previous"
    indices_key = f"{prefix}_scan_indices_text"
    step_size_key = f"{prefix}_scan_step_size"
    end_delta_key = f"{prefix}_scan_end_delta"
    scan_type = str(st.session_state.get(scan_type_key, "bond"))
    previous = str(st.session_state.get(previous_key, "bond"))
    current_indices = str(st.session_state.get(indices_key, "")).strip()
    previous_default = str(scan_type_spec(previous)["example"])

    if not current_indices or current_indices == previous_default:
        st.session_state[indices_key] = str(scan_type_spec(scan_type)["example"])
    st.session_state[step_size_key] = float(scan_type_spec(scan_type)["default_step_size"])
    st.session_state[end_delta_key] = float(scan_type_spec(scan_type)["default_end_delta"])
    st.session_state[previous_key] = scan_type


def sync_scan_preset(prefix: str) -> None:
    preset_key = f"{prefix}_scan_preset"
    preset_name = str(st.session_state.get(preset_key, "custom"))
    preset = SCAN_PRESET_OPTIONS.get(preset_name, SCAN_PRESET_OPTIONS["custom"])
    if preset_name == "custom":
        return

    scan_type = preset.get("scan_type")
    if scan_type:
        st.session_state[f"{prefix}_scan_type"] = str(scan_type)
        st.session_state[f"{prefix}_scan_type_previous"] = str(scan_type)
        st.session_state[f"{prefix}_scan_indices_text"] = str(scan_type_spec(str(scan_type))["example"])

    for preset_field, state_suffix in [
        ("range_mode", "scan_range_mode"),
        ("step_mode", "scan_step_mode"),
        ("start_delta", "scan_start_delta"),
        ("end_delta", "scan_end_delta"),
        ("start_val", "scan_start_val"),
        ("end_val", "scan_end_val"),
        ("step_size", "scan_step_size"),
        ("steps", "scan_steps"),
    ]:
        value = preset.get(preset_field)
        if value is not None:
            st.session_state[f"{prefix}_{state_suffix}"] = value
    if preset.get("range_mode") == "auto_to_absolute":
        st.session_state[f"{prefix}_scan_start_auto"] = True
    elif preset.get("range_mode"):
        st.session_state[f"{prefix}_scan_start_auto"] = False


def _xyz_coordinates_from_text(text: str) -> list[tuple[float, float, float]]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("XYZ file is empty.")
    try:
        atom_count = int(lines[0].split()[0])
        atom_lines = lines[2 : 2 + atom_count]
    except (ValueError, IndexError):
        atom_lines = lines

    coordinates: list[tuple[float, float, float]] = []
    for line in atom_lines:
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            coordinates.append((float(parts[1]), float(parts[2]), float(parts[3])))
        except ValueError:
            continue
    if not coordinates:
        raise ValueError("XYZ coordinates could not be parsed.")
    return coordinates


def _vector(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (b[0] - a[0], b[1] - a[1], b[2] - a[2])


def _dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm(a: tuple[float, float, float]) -> float:
    return math.sqrt(_dot(a, a))


def _scale(a: tuple[float, float, float], value: float) -> tuple[float, float, float]:
    return (a[0] * value, a[1] * value, a[2] * value)


def _normalize(a: tuple[float, float, float]) -> tuple[float, float, float]:
    length = _norm(a)
    if length <= 0:
        raise ValueError("Zero-length vector in selected coordinate.")
    return _scale(a, 1.0 / length)


def scan_coordinate_from_xyz_text(text: str, scan_type: str, indices: list[int]) -> float:
    coordinates = _xyz_coordinates_from_text(text)
    if any(index < 0 or index >= len(coordinates) for index in indices):
        raise ValueError(f"Atom index is out of range for {len(coordinates)} atoms.")

    if scan_type == "bond":
        return _norm(_vector(coordinates[indices[0]], coordinates[indices[1]]))

    if scan_type == "angle":
        center = coordinates[indices[1]]
        v1 = _vector(center, coordinates[indices[0]])
        v2 = _vector(center, coordinates[indices[2]])
        denom = _norm(v1) * _norm(v2)
        if denom <= 0:
            raise ValueError("Zero-length vector in selected angle.")
        cosine = max(-1.0, min(1.0, _dot(v1, v2) / denom))
        return math.degrees(math.acos(cosine))

    if scan_type == "dihedral":
        p0, p1, p2, p3 = [coordinates[index] for index in indices]
        b0 = _scale(_vector(p0, p1), -1.0)
        b1 = _vector(p1, p2)
        b2 = _vector(p2, p3)
        b1_unit = _normalize(b1)
        v = tuple(b0[i] - _dot(b0, b1_unit) * b1_unit[i] for i in range(3))
        w = tuple(b2[i] - _dot(b2, b1_unit) * b1_unit[i] for i in range(3))
        angle = math.degrees(math.atan2(_dot(_cross(b1_unit, v), w), _dot(v, w)))
        return angle + 360.0 if angle < 0 else angle

    raise ValueError(f"Unknown scan type: {scan_type}")


def current_scan_coordinate_from_source(
    *,
    source_mode: str,
    mode: str,
    sample_case: str | None,
    reactant_file: object | None,
    scan_type: str,
    scan_indices: list[int],
) -> tuple[float | None, str | None]:
    if mode != "reactant_product" or not scan_indices:
        return None, None

    try:
        if source_mode == t('Use built-in sample') and sample_case:
            reactant_path, _ = sample_case_files(sample_case)
            if reactant_path is None:
                return None, t('Sample reactant XYZ was not found.')
            text = reactant_path.read_text(encoding="utf-8")
        elif reactant_file is not None:
            text = reactant_file.getvalue().decode("utf-8", errors="replace")
        else:
            return None, None
        return scan_coordinate_from_xyz_text(text, scan_type, scan_indices), None
    except Exception as exc:
        return None, str(exc)


def resolve_scan_settings(module_settings: dict[str, object], current_value: float | None) -> tuple[dict[str, object], list[str], list[str]]:
    scan_type = str(module_settings["scan_type"])
    spec = scan_type_spec(scan_type)
    range_mode = str(module_settings.get("scan_range_mode", "auto_to_absolute"))
    step_mode = str(module_settings.get("scan_step_mode", "steps"))
    errors: list[str] = []
    notes: list[str] = []

    if range_mode == "auto_to_absolute":
        start_auto = True
        start_val = None
        end_val = float(module_settings["scan_end_val"])
    elif range_mode == "absolute":
        start_auto = False
        start_val = float(module_settings["scan_start_val"])
        end_val = float(module_settings["scan_end_val"])
    else:
        if current_value is None:
            errors.append(t('Relative SCAN requires reading the current value from the reactant XYZ. Check the reactant file and atom indices.'))
            current_value = 0.0
        start_auto = False
        start_val = current_value + float(module_settings.get("scan_start_delta", 0.0))
        end_val = current_value + float(module_settings.get("scan_end_delta", 0.0))

    steps = int(module_settings["scan_steps"])
    if step_mode == "step_size":
        step_size = abs(float(module_settings.get("scan_step_size", 0.0)))
        if step_size <= 0:
            errors.append(t('SCAN step size must be greater than 0.'))
        else:
            if start_auto and current_value is None:
                errors.append(t('Step-size mode requires reading the current value from the reactant XYZ.'))
            else:
                effective_start = current_value if start_auto else float(start_val)
                span = abs(float(end_val) - float(effective_start))
                if span <= 0:
                    errors.append(t('SCAN range is zero. Change the start and end values.'))
                else:
                    steps = max(1, int(round(span / step_size)))
                    effective = span / steps
                    if abs(effective - step_size) > max(1e-6, step_size * 0.01):
                        notes.append(tf(
                            "Step size {step_size:g} {unit_label} is adjusted to an effective {effective:g} {unit_label} to fit the range.",
                            step_size=step_size,
                            effective=effective,
                            unit_label=spec["unit_label"],
                        ))

    if scan_type == "bond" and not start_auto and (float(start_val) <= 0 or float(end_val) <= 0):
        errors.append(t('Bond-scan distances must be greater than 0 Å.'))
    if steps < 1:
        errors.append(t('SCAN steps must be at least 1.'))

    resolved = {
        "scan_start_auto": start_auto,
        "scan_start_val": None if start_auto else float(start_val),
        "scan_end_val": float(end_val),
        "scan_steps": int(steps),
    }
    return resolved, errors, notes


def scan_preview_details(module_settings: dict[str, object], current_value: float | None) -> dict[str, object]:
    scan_type = str(module_settings["scan_type"])
    spec = scan_type_spec(scan_type)
    range_mode = str(module_settings.get("scan_range_mode", "auto_to_absolute"))
    step_mode = str(module_settings.get("scan_step_mode", "steps"))
    unit = str(spec["unit_label"])

    if range_mode == "auto_to_absolute":
        range_text = f"current -> {float(module_settings['scan_end_val']):g} {unit}"
    elif range_mode == "absolute":
        range_text = f"{float(module_settings['scan_start_val']):g} -> {float(module_settings['scan_end_val']):g} {unit}"
    else:
        start_delta = float(module_settings.get("scan_start_delta", 0.0))
        end_delta = float(module_settings.get("scan_end_delta", 0.0))
        if current_value is None:
            range_text = f"current {start_delta:+g} -> current {end_delta:+g} {unit}"
        else:
            range_text = f"{current_value + start_delta:g} -> {current_value + end_delta:g} {unit} (current {current_value:g})"

    if step_mode == "step_size":
        step_size = abs(float(module_settings.get("scan_step_size", 0.0)))
        step_text = f"spacing {step_size:g} {unit}"
        if range_mode == "auto_to_absolute":
            start_val = current_value
            end_val = float(module_settings["scan_end_val"])
        elif range_mode == "absolute":
            start_val = float(module_settings["scan_start_val"])
            end_val = float(module_settings["scan_end_val"])
        elif current_value is not None:
            start_val = current_value + float(module_settings.get("scan_start_delta", 0.0))
            end_val = current_value + float(module_settings.get("scan_end_delta", 0.0))
        else:
            start_val = None
            end_val = None
        if start_val is not None and end_val is not None and step_size > 0:
            steps = max(1, int(round(abs(end_val - start_val) / step_size)))
            image_count = steps + 1
        else:
            steps = None
            image_count = None
    else:
        steps = int(module_settings["scan_steps"])
        image_count = steps + 1
        step_text = f"{steps} SCAN steps"
    return {
        "range_text": range_text,
        "step_text": step_text,
        "steps": steps,
        "image_count": image_count,
    }


def format_scan_range_preview(module_settings: dict[str, object], current_value: float | None) -> str:
    details = scan_preview_details(module_settings, current_value)
    image_text = (
        f"{details['image_count']} images / {details['steps']} SCAN steps"
        if details["image_count"] is not None and details["steps"] is not None
        else "image count pending current value"
    )
    return f"{details['range_text']} / {details['step_text']} / {image_text}"


def mfscan_anchor_steps(steps: int, interval: int) -> list[int]:
    """Return MF-SCAN DFT anchor steps, always including the first and last point."""
    if interval < 1:
        return []
    anchors = set(range(0, steps + 1, interval))
    anchors.add(0)
    anchors.add(steps)
    return sorted(anchors)


def format_mfscan_anchor_steps(steps: int | None, interval: int) -> str:
    if steps is None:
        return tf("every {interval} SCAN steps, plus the first and last point", interval=interval)
    return ", ".join(str(step) for step in mfscan_anchor_steps(steps, interval))


def sync_initial_path_method_defaults(prefix: str, refine_input_key: str) -> None:
    if st.session_state.get(f"{prefix}_init_path_method") == "SCAN":
        st.session_state[refine_input_key] = False


def render_initial_path_live_controls(prefix: str, *, refine_input_key: str | None = None) -> str:
    key = f"{prefix}_init_path_method"
    st.session_state.setdefault(key, "DMF")
    kwargs = {}
    if refine_input_key is not None:
        kwargs = {
            "on_change": sync_initial_path_method_defaults,
            "args": (prefix, refine_input_key),
        }
    init_path_method = st.selectbox("Initial path method", ["DMF", "NEB", "SCAN"], key=key, **kwargs)
    if init_path_method == "SCAN":
        mf_on_key = f"{prefix}_scan_mf_on"
        st.session_state.setdefault(mf_on_key, False)
        st.toggle(
            t("Multi-Fidelity SCAN (MF-SCAN)"),
            key=mf_on_key,
            help=t(
                "Optimize each SCAN point with OrbMol first, then run PySCF constrained "
                "optimization at periodic DFT anchor points."
            ),
        )
    return init_path_method


def widget_default_kwargs(key: str, **defaults) -> dict:
    return {} if key in st.session_state else defaults


def selectbox_default_kwargs(key: str, options: list[str], default: str) -> dict:
    if key in st.session_state or default not in options:
        return {}
    return {"index": options.index(default)}


def render_dmf_settings(prefix: str, *, inline: bool = True) -> dict[str, object]:
    nmove_key = f"{prefix}_nmove"
    convergence_key = f"{prefix}_dmf_convergence"
    update_key = f"{prefix}_update_teval"
    convergence_options = ["tight", "normal", "loose"]

    if inline:
        dmf_cols = st.columns(2, vertical_alignment="bottom")
        nmove = dmf_cols[0].number_input(
            "NMOVE",
            min_value=1,
            step=1,
            key=nmove_key,
            **widget_default_kwargs(nmove_key, value=40),
        )
        dmf_convergence = dmf_cols[1].selectbox(
            "DMF convergence",
            convergence_options,
            key=convergence_key,
            **selectbox_default_kwargs(convergence_key, convergence_options, "tight"),
        )
        update_teval = st.checkbox(
            "UPDATE_TEVAL",
            key=update_key,
            **widget_default_kwargs(update_key, value=False),
        )
    else:
        with st.expander("DMF settings", expanded=True):
            dmf_cols = st.columns(3, vertical_alignment="bottom")
            nmove = dmf_cols[0].number_input(
                "NMOVE",
                min_value=1,
                step=1,
                key=nmove_key,
                **widget_default_kwargs(nmove_key, value=40),
            )
            dmf_convergence = dmf_cols[1].selectbox(
                "DMF convergence",
                convergence_options,
                key=convergence_key,
                **selectbox_default_kwargs(convergence_key, convergence_options, "tight"),
            )
            update_teval = dmf_cols[2].checkbox(
                "UPDATE_TEVAL",
                key=update_key,
                **widget_default_kwargs(update_key, value=False),
            )
    return {
        "nmove": nmove,
        "dmf_convergence": dmf_convergence,
        "update_teval": update_teval,
    }


def render_neb_settings(prefix: str, *, inline: bool = True) -> dict[str, object]:
    images_key = f"{prefix}_neb_images"
    spring_key = f"{prefix}_neb_spring_constant"
    climb_key = f"{prefix}_neb_climb"

    if inline:
        neb_cols = st.columns(2, vertical_alignment="bottom")
        neb_images = neb_cols[0].number_input(
            "NEB images",
            min_value=2,
            step=1,
            key=images_key,
            **widget_default_kwargs(images_key, value=10),
        )
        neb_spring_constant = neb_cols[1].number_input(
            "NEB spring constant",
            min_value=0.01,
            step=0.01,
            format="%.3f",
            key=spring_key,
            **widget_default_kwargs(spring_key, value=0.1),
        )
        neb_climb = st.checkbox(
            "NEB climb",
            key=climb_key,
            **widget_default_kwargs(climb_key, value=True),
        )
    else:
        with st.expander("NEB settings", expanded=True):
            neb_cols = st.columns(3, vertical_alignment="bottom")
            neb_images = neb_cols[0].number_input(
                "NEB images",
                min_value=2,
                step=1,
                key=images_key,
                **widget_default_kwargs(images_key, value=10),
            )
            neb_spring_constant = neb_cols[1].number_input(
                "NEB spring constant",
                min_value=0.01,
                step=0.01,
                format="%.3f",
                key=spring_key,
                **widget_default_kwargs(spring_key, value=0.1),
            )
            neb_climb = neb_cols[2].checkbox(
                "NEB climb",
                key=climb_key,
                **widget_default_kwargs(climb_key, value=True),
            )
    return {
        "neb_images": neb_images,
        "neb_spring_constant": neb_spring_constant,
        "neb_climb": neb_climb,
    }


def render_scan_settings(prefix: str, current_scan_value: float | None = None, current_scan_error: str | None = None) -> dict[str, object]:
    scan_type_key = f"{prefix}_scan_type"
    previous_key = f"{prefix}_scan_type_previous"
    indices_key = f"{prefix}_scan_indices_text"
    steps_key = f"{prefix}_scan_steps"
    step_mode_key = f"{prefix}_scan_step_mode"
    step_size_key = f"{prefix}_scan_step_size"
    range_mode_key = f"{prefix}_scan_range_mode"
    start_auto_key = f"{prefix}_scan_start_auto"
    start_val_key = f"{prefix}_scan_start_val"
    end_val_key = f"{prefix}_scan_end_val"
    start_delta_key = f"{prefix}_scan_start_delta"
    end_delta_key = f"{prefix}_scan_end_delta"
    preset_key = f"{prefix}_scan_preset"
    mf_on_key = f"{prefix}_scan_mf_on"
    mf_interval_key = f"{prefix}_scan_mf_interval"

    st.session_state.setdefault(scan_type_key, "bond")
    st.session_state.setdefault(previous_key, st.session_state[scan_type_key])
    st.session_state.setdefault(indices_key, str(scan_type_spec(str(st.session_state[scan_type_key]))["example"]))
    st.session_state.setdefault(steps_key, 10)
    st.session_state.setdefault(step_mode_key, "steps")
    st.session_state.setdefault(step_size_key, float(scan_type_spec(str(st.session_state[scan_type_key]))["default_step_size"]))
    st.session_state.setdefault(range_mode_key, "auto_to_absolute")
    st.session_state.setdefault(start_auto_key, True)
    st.session_state.setdefault(start_val_key, 0.0)
    st.session_state.setdefault(end_val_key, 2.0)
    st.session_state.setdefault(start_delta_key, 0.0)
    st.session_state.setdefault(end_delta_key, float(scan_type_spec(str(st.session_state[scan_type_key]))["default_end_delta"]))
    st.session_state.setdefault(preset_key, "custom")
    st.session_state.setdefault(mf_on_key, False)
    st.session_state.setdefault(mf_interval_key, 2)

    with st.expander("SCAN settings", expanded=True):
        preset_options = list(SCAN_PRESET_OPTIONS.keys())
        preset = st.selectbox(
            "SCAN quick preset",
            preset_options,
            key=preset_key,
            format_func=lambda value: SCAN_PRESET_OPTIONS[value]["label"],
            on_change=sync_scan_preset,
            args=(prefix,),
            help=t('Template for intuitive input. Atom indices and ranges can still be adjusted after selection.'),
        )
        preset_description = str(SCAN_PRESET_OPTIONS[str(preset)]["description"])
        if preset_description:
            st.caption(preset_description)

        scan_cols = st.columns([1, 1.4, 1])
        scan_type = scan_cols[0].selectbox(
            "SCAN type",
            list(SCAN_TYPE_SPECS.keys()),
            key=scan_type_key,
            on_change=sync_scan_indices_to_type,
            args=(prefix,),
        )
        spec = scan_type_spec(str(scan_type))
        scan_cols[1].text_input(
            "SCAN indices",
            key=indices_key,
            placeholder=str(spec["example"]),
            help=str(spec["help"]),
        )
        scan_cols[2].selectbox(
            "Range mode",
            list(SCAN_RANGE_MODE_OPTIONS.keys()),
            key=range_mode_key,
            format_func=lambda value: SCAN_RANGE_MODE_OPTIONS[value],
        )

        range_mode = str(st.session_state.get(range_mode_key, "auto_to_absolute"))
        step = 0.05 if scan_type == "bond" else 1.0
        if range_mode == "auto_to_absolute":
            st.session_state[start_auto_key] = True
            value_cols = st.columns(2)
            value_cols[0].metric("SCAN start", "current")
            value_cols[1].number_input(f"SCAN end value [{spec['unit']}]", step=step, format="%.3f", key=end_val_key)
        elif range_mode == "absolute":
            st.session_state[start_auto_key] = False
            value_cols = st.columns(2)
            value_cols[0].number_input(f"SCAN start value [{spec['unit']}]", step=step, format="%.3f", key=start_val_key)
            value_cols[1].number_input(f"SCAN end value [{spec['unit']}]", step=step, format="%.3f", key=end_val_key)
        elif range_mode == "relative_forward":
            st.session_state[start_auto_key] = False
            value_cols = st.columns(2)
            value_cols[0].number_input(f"Start delta [{spec['unit']}]", step=step, format="%.3f", key=start_delta_key)
            value_cols[1].number_input(f"End delta [{spec['unit']}]", step=step, format="%.3f", key=end_delta_key)
        else:
            st.session_state[start_auto_key] = False
            value_cols = st.columns(2)
            value_cols[0].number_input(f"Window start delta [{spec['unit']}]", step=step, format="%.3f", key=start_delta_key)
            value_cols[1].number_input(f"Window end delta [{spec['unit']}]", step=step, format="%.3f", key=end_delta_key)

        step_cols = st.columns([1, 1])
        step_cols[0].selectbox(
            "Spacing",
            list(SCAN_STEP_MODE_OPTIONS.keys()),
            key=step_mode_key,
            format_func=lambda value: SCAN_STEP_MODE_OPTIONS[value],
        )
        if st.session_state.get(step_mode_key) == "step_size":
            step_cols[1].number_input(f"Step size [{spec['unit']}]", min_value=0.0001, step=step, format="%.4f", key=step_size_key)
        else:
            step_cols[1].number_input("SCAN steps", min_value=1, step=1, key=steps_key)

        scan_settings = collect_scan_settings(prefix)
        st.caption(f"{spec['count']} atom indices / unit: {spec['unit']} / preview: {format_scan_range_preview(scan_settings, current_scan_value)}")
        if current_scan_error:
            st.caption(f"Current value preview unavailable: {current_scan_error}")
        elif current_scan_value is not None:
            st.caption(f"Current {scan_type}: {current_scan_value:.4f} {spec['unit_label']}")

        mf_scan_on = bool(st.session_state.get(mf_on_key, False))
        if mf_scan_on:
            st.divider()
            mf_cols = st.columns([1, 2.2])
            mf_interval = mf_cols[0].number_input(
                t("DFT anchor interval"),
                min_value=1,
                step=1,
                key=mf_interval_key,
                help=t("The first and last SCAN points are always DFT anchors."),
            )
            mf_details = scan_preview_details(collect_scan_settings(prefix), current_scan_value)
            mf_steps = mf_details.get("steps")
            anchor_text = format_mfscan_anchor_steps(
                int(mf_steps) if mf_steps is not None else None,
                int(mf_interval),
            )
            with mf_cols[1]:
                st.markdown(t("**DFT anchors**"))
                st.caption(anchor_text)
            if mf_steps is not None and int(mf_interval) > int(mf_steps):
                st.caption(
                    t(
                        "DFT anchor interval exceeds the number of SCAN steps; "
                        "only the first and last points will be DFT anchors."
                    )
                )
            st.caption(
                t(
                    "Each SCAN step is optimized with OrbMol first. At a DFT anchor, PySCF "
                    "optimization follows immediately and that DFT geometry is propagated to "
                    "the next SCAN step. `init_path` stores DFT anchors only."
                )
            )

    return collect_scan_settings(prefix)


def collect_scan_settings(prefix: str) -> dict[str, object]:
    return {
        "scan_preset": st.session_state.get(f"{prefix}_scan_preset", "custom"),
        "scan_type": st.session_state.get(f"{prefix}_scan_type", "bond"),
        "scan_indices_text": st.session_state.get(f"{prefix}_scan_indices_text", "0,1"),
        "scan_steps": st.session_state.get(f"{prefix}_scan_steps", 10),
        "scan_step_mode": st.session_state.get(f"{prefix}_scan_step_mode", "steps"),
        "scan_step_size": st.session_state.get(f"{prefix}_scan_step_size", 0.05),
        "scan_range_mode": st.session_state.get(f"{prefix}_scan_range_mode", "auto_to_absolute"),
        "scan_start_auto": st.session_state.get(f"{prefix}_scan_start_auto", True),
        "scan_start_val": st.session_state.get(f"{prefix}_scan_start_val", 0.0),
        "scan_end_val": st.session_state.get(f"{prefix}_scan_end_val", 2.0),
        "scan_start_delta": st.session_state.get(f"{prefix}_scan_start_delta", 0.0),
        "scan_end_delta": st.session_state.get(f"{prefix}_scan_end_delta", 1.0),
        "scan_mf_on": st.session_state.get(f"{prefix}_scan_mf_on", False),
        "scan_mf_interval": st.session_state.get(f"{prefix}_scan_mf_interval", 2),
    }


def collect_initial_path_settings(prefix: str) -> dict[str, object]:
    values: dict[str, object] = {
        "init_path_method": st.session_state.get(f"{prefix}_init_path_method", "DMF"),
        "nmove": st.session_state.get(f"{prefix}_nmove", 40),
        "dmf_convergence": st.session_state.get(f"{prefix}_dmf_convergence", "tight"),
        "update_teval": st.session_state.get(f"{prefix}_update_teval", False),
        "neb_images": st.session_state.get(f"{prefix}_neb_images", 10),
        "neb_spring_constant": st.session_state.get(f"{prefix}_neb_spring_constant", 0.1),
        "neb_climb": st.session_state.get(f"{prefix}_neb_climb", True),
    }
    values.update(collect_scan_settings(prefix))
    return values


def render_initial_path_selected_settings(
    prefix: str,
    init_path_method: str,
    current_scan_value: float | None = None,
    current_scan_error: str | None = None,
    *,
    inline: bool = True,
) -> dict[str, object]:
    if init_path_method == "DMF":
        render_dmf_settings(prefix, inline=inline)
    elif init_path_method == "NEB":
        render_neb_settings(prefix, inline=inline)
    elif init_path_method == "SCAN":
        render_scan_settings(prefix, current_scan_value=current_scan_value, current_scan_error=current_scan_error)
    return collect_initial_path_settings(prefix)


def render_method_live_controls(
    prefix: str,
    *,
    mf_scan_on: bool = False,
    bordered: bool = True,
) -> tuple[str, str, str, bool]:
    method_key = f"{prefix}_method"
    custom_key = f"{prefix}_custom"
    orbmol_key = f"{prefix}_orbmol_version"
    alpb_key = f"{prefix}_alpb_solvent"
    if is_colab_mode():
        ui_method_options = list(COLAB_SUPPORTED_UI_METHODS)
        if st.session_state.get(method_key) not in ui_method_options:
            previous = st.session_state.get(method_key)
            if previous:
                st.caption(f"{previous} is unavailable on Colab. Check the selected method before submitting.")
            st.session_state[method_key] = (
                DEFAULT_METHOD if DEFAULT_METHOD in ui_method_options else ui_method_options[0]
            )
    else:
        ui_method_options = [m for m in METHOD_OPTIONS if m != "orbmol+alpb"]
    alpb_options = ["None", *ALPB_TO_SMD_SOLVENT]
    alpb_labels = {
        "ch2cl2": "ch2cl2 (dichloromethane)",
    }
    st.session_state.setdefault(custom_key, DEFAULT_METHOD)

    if DEFAULT_ORBMOL_VERSION in ORBMOL_VERSION_OPTIONS:
        orbmol_index = ORBMOL_VERSION_OPTIONS.index(DEFAULT_ORBMOL_VERSION)
    else:
        orbmol_index = 0

    with st.container(border=bordered):
        if mf_scan_on:
            if bordered:
                st.markdown(t("**MF-SCAN calculation levels**"))
            mf_cols = st.columns([1, 1.1, 1.35, 1.9], vertical_alignment="bottom")
            mf_cols[0].selectbox(
                t("DFT level"),
                ["pyscf"],
                key=f"{prefix}_mfscan_dft_level",
                disabled=True,
            )
            orbmol_version = mf_cols[1].selectbox(
                t("MLIP guide"),
                ORBMOL_VERSION_OPTIONS,
                key=orbmol_key,
                format_func=lambda value: f"OrbMol {value}",
                **({} if orbmol_key in st.session_state else {"index": orbmol_index}),
            )
            alpb_solvent = mf_cols[2].selectbox(
                t("Add ALPB solvent"),
                alpb_options,
                key=alpb_key,
                format_func=lambda value: alpb_labels.get(value, value),
                **selectbox_default_kwargs(alpb_key, alpb_options, "None"),
            )
            with mf_cols[3]:
                guide_label = f"OrbMol {orbmol_version}"
                if alpb_solvent != "None":
                    guide_label += f" + ALPB ({alpb_solvent})"
                st.caption(tf("{guide} → periodic PySCF anchor optimization", guide=guide_label))
            st.caption(
                t(
                    "MF-SCAN fixes the primary calculation level to `pyscf`. "
                    "OrbMol/ALPB guide settings remain visible and are preserved when MF-SCAN is toggled."
                )
            )
            return "pyscf", str(orbmol_version), str(alpb_solvent), alpb_solvent != "None"

        if bordered:
            st.markdown("**Calculation method**")
        show_custom = st.session_state.get(method_key) == "custom"
        method_cols = st.columns(
            [1.15, 1.0, 1.0, 1.1] if show_custom else [1.25, 1.0, 1.15],
            vertical_alignment="bottom",
        )
        method_choice = method_cols[0].selectbox("Method", ui_method_options, key=method_key)
        if method_choice == "custom":
            custom_col = method_cols[1] if show_custom else method_cols[0]
            method = custom_col.text_input("custom method", key=custom_key)
            variant_col = method_cols[2] if show_custom else method_cols[1]
            alpb_col = method_cols[3] if show_custom else method_cols[2]
        else:
            method = str(method_choice)
            variant_col = method_cols[2] if show_custom else method_cols[1]
            alpb_col = method_cols[3] if show_custom else method_cols[2]
        is_orbmol = method == "orbmol"
        if not is_orbmol:
            st.session_state[alpb_key] = "None"
        if method == "so3lr-tauri":
            tauri_key = f"{prefix}_tauri_size"
            st.session_state.setdefault(tauri_key, DEFAULT_TAURI_SIZE)
            variant_col.selectbox("Tauri size", list(TAURI_SIZES), key=tauri_key,
                                  format_func=lambda size: size.upper())
            orbmol_version = st.session_state.get(orbmol_key, DEFAULT_ORBMOL_VERSION)
        elif method == "upet-omol":
            upet_key = f"{prefix}_upet_size"
            st.session_state.setdefault(upet_key, DEFAULT_UPET_SIZE)
            variant_col.selectbox("PET-OMol size", list(UPET_SIZES), key=upet_key,
                                  format_func=lambda size: size.upper())
            orbmol_version = st.session_state.get(orbmol_key, DEFAULT_ORBMOL_VERSION)
        elif method == "hyff-mol-pro":
            orbmol_version = st.session_state.get(orbmol_key, DEFAULT_ORBMOL_VERSION)
            variant_col.caption(t("HyFF-Mol-Pro v1.5 · vacuum · FP32"))
        else:
            orbmol_version = variant_col.selectbox(
                "OrbMol version", ORBMOL_VERSION_OPTIONS, key=orbmol_key,
                disabled=not is_orbmol,
                **({} if orbmol_key in st.session_state else {"index": orbmol_index}),
            )
        alpb_solvent = alpb_col.selectbox(
            "Add ALPB solvent",
            alpb_options,
            key=alpb_key,
            disabled=not is_orbmol,
            format_func=lambda value: alpb_labels.get(value, value),
            **selectbox_default_kwargs(alpb_key, alpb_options, "None"),
        )
        if method == "so3lr-tauri":
            st.caption(t("Tauri worker: isolated molecules, FP64. Model weights: CC BY-NC 4.0. DFT refinement follows Worker completion."))
        if method == "upet-omol":
            st.caption("PET-OMol Primary: vacuum, neutral singlets, conservative forces, FP64 (experimental).")
        if method == "orbmol":
            st.caption("OrbMol calculations use an independent Worker. DFT refinement runs in the main environment after the Worker stops.")
    return method, str(orbmol_version), str(alpb_solvent), is_orbmol and alpb_solvent != "None"


@st.dialog("Step preview")
def render_workflow_preview_dialog(
    *,
    preset: str,
    mode: str,
    source_mode: str,
    init_path_method: str,
    do_path: bool,
    do_ts: bool,
    do_irc: bool,
    do_vib: bool,
    do_refine: bool,
    refine_input_on: bool,
    pick_optpoints_on: bool,
    save_fig_on: bool,
    scan_mf_on: bool,
    scan_mf_interval: int,
    scan_mf_steps: int | None,
    orbmol_version: str,
    alpb_solvent: str,
    population_settings: dict[str, object],
    cross_backend_settings: dict[str, object],
) -> None:
    summary_cols = st.columns(3)
    with summary_cols[0]:
        render_workflow_summary_item("Preset", WORKFLOW_DISPLAY_LABELS.get(preset, preset))
    with summary_cols[1]:
        render_workflow_summary_item("Input mode", mode.replace("_", " "))
    with summary_cols[2]:
        render_workflow_summary_item("Source", source_mode)
    st.write("")

    if preset == "Figure refresh only":
        render_workflow_preview_step(
            1,
            "Load existing trajectory and result CSV",
            None,
            t('Load the existing trajectory and result CSV without running calculation stages.'),
            "existing result.csv",
        )
        render_workflow_preview_step(
            2,
            "Regenerate profile figure",
            save_fig_on,
            t('Regenerate figures according to `SAVE_FIG_ON`.'),
            "fig_result.png",
        )
        render_workflow_preview_step(
            3,
            "Finalize run",
            None,
            t('Save the timing log and job metadata, then finish.'),
            "timing.log / molscout.log",
        )
        return

    input_detail = {
        "reactant_product": t('Create an initial path from reactant.xyz and product.xyz.'),
        "single_input": t('Load an existing trajectory or coordinate file.'),
        "single_input_with_result": t('Load an existing trajectory and result CSV.'),
    }.get(mode, t('Load the selected input files.'))

    render_workflow_preview_step(1, "Input files", None, input_detail)
    initial_path_detail = (
        tf(
            "`INIT_PATH_METHOD = {method}`. Initial-structure optimization is {state}.",
            method=init_path_method,
            state="ON" if refine_input_on else "OFF",
        )
        if do_path
        else t('Initial-path generation is skipped because an existing trajectory or coordinate input is used.')
    )
    initial_path_outputs = "init_path.traj / init_path.xyz" if do_path else ""
    if do_path and init_path_method == "SCAN" and scan_mf_on:
        anchor_text = format_mfscan_anchor_steps(scan_mf_steps, scan_mf_interval)
        guide_label = f"OrbMol {orbmol_version}"
        if alpb_solvent != "None":
            guide_label += f" + ALPB ({alpb_solvent})"
        initial_path_detail = tf(
            "MF-SCAN: {guide} guides every SCAN step; PySCF follows at DFT anchors ({anchors}). "
            "Each DFT-optimized anchor is propagated into the next SCAN step.",
            guide=guide_label,
            anchors=anchor_text,
        )
        initial_path_outputs = "init_path.traj / init_path.xyz / mfscan_trace.csv"

    render_workflow_preview_step(
        2,
        "Initial path search",
        do_path,
        initial_path_detail,
        initial_path_outputs,
    )
    render_initial_path_method_preview(init_path_method, do_path)
    if do_path and init_path_method == "SCAN" and scan_mf_on:
        anchor_count = len(mfscan_anchor_steps(scan_mf_steps, scan_mf_interval)) if scan_mf_steps is not None else None
        frame_text = (
            tf("`init_path`: {count} DFT anchor frames only.", count=anchor_count)
            if anchor_count is not None
            else t("`init_path`: DFT anchor frames only; frame count is resolved when the SCAN range is known.")
        )
        st.caption(frame_text)
    render_workflow_preview_step(
        3,
        "Evaluate single point energies",
        None,
        t('Evaluate single-point energies for the input path or generated initial path.'),
        "result.csv",
    )
    render_workflow_preview_step(
        4,
        "Extract local maxima and endpoints",
        None,
        t('Extract candidate points for TS optimization and downstream analysis from result.csv.'),
    )
    render_workflow_preview_step(
        5,
        "TS optimization",
        do_ts,
        t('Controlled by `TSOPT_ON`. When ON, run TS optimization with Sella.'),
        "*_tsopt.xyz / *_tsopt.traj" if do_ts else "",
    )
    if not do_path and do_ts:
        st.caption(t("For a single-frame input, TS optimization runs directly and saves one optimized optpoint, regardless of the optpoints option. IRC runs only after successful TS optimization."))
    render_workflow_preview_step(
        6,
        "IRC forward and reverse",
        do_irc,
        t('Controlled by `IRC_ON`. When ON, run forward and reverse AdaptiveIRC.'),
        "*_irc0/1 / irc.traj" if do_irc else "",
    )
    render_workflow_preview_step(
        7,
        "Pick and re-optimize optpoints",
        pick_optpoints_on,
        t('Controlled by `PICK_OPTPOINTS_ON`. Extract candidate points and re-optimize them when needed.'),
        "optpoints.traj / optpoints.xyz" if pick_optpoints_on else "",
    )
    render_workflow_preview_step(
        8,
        "Vibration and thermo",
        do_vib,
        t('Controlled by `VIB_ON`. Calculate vibrational analysis and thermochemical corrections.'),
        "*_vibsummary.txt / *_vib_*.xyz" if do_vib else "",
    )
    render_workflow_preview_step(
        9,
        "High-level energy refine",
        do_refine,
        (
            t('Controlled by `REFINE_ENERGY_ON`. Run high-level single points with PySCF.')
            + (" " + population_refinement_preview(population_settings) if do_refine else "")
        ),
        population_refinement_files(population_settings) if do_refine else "",
    )
    render_workflow_preview_step(
        10,
        "Cross-backend MLIP Delta E",
        bool(selected_cross_backend_models(cross_backend_settings)),
        "Evaluate the completed Primary artifact in an independent job." if cross_backend_settings.get("cross_worker") else t("PET-OMol evaluates the completed Primary OrbMol energy series, without replacing the original results."),
        ("Additional job / result.csv" if cross_backend_settings.get("cross_worker") else "cross_backend.csv") if selected_cross_backend_models(cross_backend_settings) else "",
    )
    render_workflow_preview_step(
        11,
        "Figure and final logs",
        save_fig_on,
        t('Controlled by `SAVE_FIG_ON`. Save the profile figure and logs at the end.'),
        "fig_result.png / timing.log / molscout.log" if save_fig_on else "timing.log / molscout.log",
    )


@st.dialog("Concatenation workflow preview")
def render_concat_workflow_preview_dialog(
    *,
    source_mode: str,
    do_opt: bool,
    do_vib: bool,
    do_refine: bool,
    save_fig_on: bool,
    population_settings: dict[str, object],
    cross_backend_settings: dict[str, object],
) -> None:
    summary_cols = st.columns(3)
    with summary_cols[0]:
        render_workflow_summary_item("Preset", "Concatenation & Batch")
    with summary_cols[1]:
        render_workflow_summary_item("Input mode", "catfiles")
    with summary_cols[2]:
        render_workflow_summary_item("Source", source_mode)
    st.write("")

    render_workflow_preview_step(
        1,
        "Input files",
        None,
        t('Load multiple .xyz / .traj files in the selected order.'),
        "uploaded files / selected session files",
    )
    render_workflow_preview_step(
        2,
        "Concatenate frames",
        None,
        t('Concatenate the input files into one trajectory with `INIT_PATH_METHOD = CAT`.'),
        "init_path.traj / init_path.xyz",
    )
    render_initial_path_method_preview("CAT", False)
    render_workflow_preview_step(
        3,
        "Evaluate single point energies",
        None,
        t('Evaluate single-point energies for all concatenated frames.'),
        "result.csv",
    )
    render_workflow_preview_step(
        4,
        "Structure optimization",
        do_opt,
        t('Controlled by `REFINE_INPUT_ON`. When ON, run structure optimization for each frame.'),
    )
    render_workflow_preview_step(
        5,
        "Vibration and thermo",
        do_vib,
        t('Controlled by `VIB_ON`. Calculate vibrational analysis and thermochemical corrections for batch targets.'),
        "*_vibsummary.txt / *_vib_*.xyz" if do_vib else "",
    )
    render_workflow_preview_step(
        6,
        "High-level energy refine",
        do_refine,
        (
            t('Controlled by `REFINE_ENERGY_ON`. Run high-level single points with PySCF.')
            + (" " + population_refinement_preview(population_settings) if do_refine else "")
        ),
        population_refinement_files(population_settings) if do_refine else "",
    )
    render_workflow_preview_step(
        7,
        "Cross-backend MLIP Delta E",
        bool(selected_cross_backend_models(cross_backend_settings)),
        "Evaluate the completed Primary artifact in an independent job." if cross_backend_settings.get("cross_worker") else t("PET-OMol evaluates the completed Primary OrbMol energy series, without replacing the original results."),
        ("Additional job / result.csv" if cross_backend_settings.get("cross_worker") else "cross_backend.csv") if selected_cross_backend_models(cross_backend_settings) else "",
    )
    render_workflow_preview_step(
        8,
        "Figure and final logs",
        save_fig_on,
        t('Controlled by `SAVE_FIG_ON`. Save the profile figure and logs at the end.'),
        "fig_result.png / timing.log / molscout.log" if save_fig_on else "timing.log / molscout.log",
    )


def render_cross_backend_settings(
    prefix: str,
    *,
    eligible: bool = True,
    allow_optpoints: bool = True,
    cross_worker: bool = False,
    use_popover: bool = False,
) -> dict[str, object]:
    """Optional secondary MLIP single points, independent of the Primary path."""
    if not eligible:
        # These widget keys are deliberately not rendered in this branch.
        # Re-save their existing values to interrupt Streamlit's widget cleanup
        # without changing the user's pending choice or saved defaults.
        for name in CROSS_BACKEND_UI_DEFAULTS:
            key = f"{prefix}_{name}"
            if key in st.session_state:
                st.session_state[key] = st.session_state[key]
        container = (
            st.popover(t("Cross-backend ΔE") + ": N/A", icon=":material/compare_arrows:", disabled=True)
            if use_popover and hasattr(st, "popover")
            else st.expander(t("Cross-backend MLIP Delta E (optional)"), expanded=False)
        )
        with container:
            st.radio(
                t("Evaluation model"), ["none"],
                format_func=lambda _: t("None (default)"), horizontal=True,
                key=f"{prefix}_cross_model_unavailable", disabled=True,
            )
            st.caption(t(
                "Cross-backend evaluation is unavailable for this workflow. "
                "Your saved preferences are retained."
            ))
        return dict(CROSS_BACKEND_UI_DEFAULTS)

    if cross_worker:
        options = ["none", *[m for m in evaluation_models() if not m.startswith("pyscf")]]
        model_key = f"{prefix}_cross_model"
        if st.session_state.get(model_key, "none") not in options:
            st.session_state[model_key] = "none"
        target = "optpoints" if allow_optpoints else "initial_path"
        current_model = str(st.session_state.get(model_key, "none"))
        pop_label = f"{t('Cross-backend ΔE')}: {current_model}"
        container = (
            st.popover(pop_label, icon=":material/compare_arrows:")
            if use_popover and hasattr(st, "popover")
            else st.expander(t("Cross-backend MLIP Delta E (optional)"), expanded=False)
        )
        with container:
            model = st.selectbox("Evaluation model", options, key=model_key,
                **selectbox_default_kwargs(model_key, options, "none"))
            precision = "float32" if model == "hyff-mol-pro" else "float64"
            label = "FP32, energy and forces" if model == "hyff-mol-pro" else "FP64"
            st.caption(f"After Primary completion: evaluate {target} in one independent job ({label}). "
                       "Tauri includes auxiliary observables. Other artifacts can be evaluated from Results.")
        return {"cross_worker": True, "cross_model": model, "cross_precision": precision, "cross_source": target}

    values: dict[str, object] = {}
    model_key = f"{prefix}_cross_model"
    current_model = str(st.session_state.get(model_key, "none"))
    container = (
        st.popover(f"{t('Cross-backend ΔE')}: {current_model}", icon=":material/compare_arrows:")
        if use_popover and hasattr(st, "popover")
        else st.expander(t("Cross-backend MLIP Delta E (optional)"), expanded=False)
    )
    with container:
        st.caption(t(
            "Evaluate existing Primary OrbMol Delta E structures with PET-OMol-S/L. "
            "PET is vacuum-only; an ALPB Primary is not a like-for-like energy model."
        ))
        model_options = ["none", "pet-omol-s", "pet-omol-l"]
        model_labels = {
            "none": t("None (default)"),
            "pet-omol-s": "PET-OMol-S",
            "pet-omol-l": "PET-OMol-L",
        }
        values["cross_model"] = st.radio(
            t("Evaluation model"), model_options,
            format_func=lambda value: model_labels[value], horizontal=True,
            key=model_key,
            **selectbox_default_kwargs(model_key, model_options, "none"),
        )
        cols = st.columns(2)
        precision_key = f"{prefix}_cross_precision"
        source_key = f"{prefix}_cross_source"
        values["cross_precision"] = cols[0].selectbox(
            t("PET inference precision"),
            ["float32", "float64"],
            format_func=lambda value: "FP32 (highest)" if value == "float32" else "FP64",
            key=precision_key,
            **selectbox_default_kwargs(precision_key, ["float32", "float64"], "float32"),
        )
        source_options = (
            ["auto", "optpoints", "initial_path", "both"]
            if allow_optpoints else ["auto", "initial_path"]
        )
        source_labels = {
            "auto": t("Auto: optpoints if available, otherwise Primary path"),
            "optpoints": t("Optimized points only"),
            "initial_path": t("Primary path trajectory"),
            "both": t("Both (Primary path + optpoints)"),
        }
        # A saved standard-job "both" selection is not valid for Concatenation.
        if source_key in st.session_state and st.session_state[source_key] not in source_options:
            st.session_state[source_key] = "auto"
        values["cross_source"] = cols[1].selectbox(
            t("Comparison structures"),
            source_options,
            format_func=lambda value: source_labels[value],
            key=source_key,
            **selectbox_default_kwargs(source_key, source_options, "auto"),
        )
        st.caption(t("No PET model is selected by default; results are saved to cross_backend.csv."))
    return values


def render_population_output_settings(prefix: str, *, use_popover: bool = False) -> dict[str, object]:
    """PySCF export options shared by regular jobs and concatenation jobs.

    Always show editable controls, even when Energy Refine is currently off:
    form widgets do not cause reruns until the form's submit button is pressed.
    The selected options are therefore staged for the next refinement job.
    """
    settings: dict[str, object] = {}
    container = (
        st.popover(t("Atomic charge (PySCF)"), icon=":material/electric_bolt:")
        if use_popover and hasattr(st, "popover")
        else st.expander(t("Atomic charge analysis (PySCF Energy Refine)"), expanded=False)
    )
    with container:
        st.caption(t(
            "Applies only when Energy Refine is enabled. These options do not "
            "start an additional calculation stage."
        ))
        st.markdown(t("**Population analysis methods**"))
        cols = st.columns(3)
        method_labels = (
            ("mulliken", "Mulliken (direct AO)"),
            ("mbis", "MBIS"),
            ("hirshfeld", "Hirshfeld"),
        )
        for col, (method, label) in zip(cols, method_labels):
            name = f"population_{method}"
            key = f"{prefix}_{name}"
            settings[name] = col.checkbox(
                t(label),
                key=key,
                **widget_default_kwargs(key, value=bool(POPULATION_UI_DEFAULTS[name])),
            )

        mode_key = f"{prefix}_population_export_mode"
        settings["population_export_mode"] = st.radio(
            t("Population export mode"),
            ("compatible", "fast"),
            key=mode_key,
            horizontal=True,
            format_func=lambda mode: t(
                "Compatible (legacy meta-Lowdin + Molden)"
                if mode == "compatible" else "Lightweight (JSON only)"
            ),
            **widget_default_kwargs(mode_key, index=0),
        )
        st.caption(t(
            "Compatible mode retains the historical `mulliken_charge` "
            "(meta-Lowdin) and Molden output, regardless of whether direct "
            "Mulliken is selected. Lightweight mode skips both."
        ))

        detail_cols = st.columns([1, 2])
        grid_key = f"{prefix}_population_grid_level"
        settings["population_grid_level"] = detail_cols[0].number_input(
            t("MBIS / Hirshfeld grid level"),
            min_value=0,
            max_value=9,
            step=1,
            key=grid_key,
            **widget_default_kwargs(grid_key, value=5),
        )
        xc_key = f"{prefix}_population_hirshfeld_xc"
        settings["population_hirshfeld_xc"] = detail_cols[1].text_input(
            t("Hirshfeld reference XC"),
            key=xc_key,
            **widget_default_kwargs(xc_key, value="PBE"),
        )
        st.caption(t(
            "Grid and reference XC settings affect MBIS / Hirshfeld only. "
            "These methods can require substantial GPU memory and runtime."
        ))
    return settings


def population_refinement_preview(settings: dict[str, object]) -> str:
    methods = selected_population_methods(settings)
    return tf(
        "Atomic charge methods: {methods}; export mode: {mode}.",
        methods=", ".join(methods) if methods else t("none"),
        mode=str(settings.get("population_export_mode", "compatible")),
    )


def population_refinement_files(settings: dict[str, object]) -> str:
    if settings.get("population_export_mode") == "fast":
        return "*_refine_pyscf.json"
    return "*_refine_pyscf.json / *.molden"


def render_refine_method_control(prefix: str) -> str:
    """Render the PySCF refinement level selector for 3. Method Settings."""
    refine_calc_key = f"{prefix}_refine_calc_type"
    refine_calc_options = ["pyscf_high", "pyscf"]
    return str(
        st.selectbox(
            "Refine method",
            refine_calc_options,
            key=refine_calc_key,
            **selectbox_default_kwargs(refine_calc_key, refine_calc_options, "pyscf_high"),
        )
    )


def render_module_settings(
    prefix: str,
    *,
    include_initial_path_method: bool,
    current_scan_value: float | None = None,
    current_scan_error: str | None = None,
    inline: bool = True,
    include_refine_method: bool = True,
) -> dict:
    del current_scan_value, current_scan_error
    values: dict[str, object] = {}
    if include_initial_path_method:
        values.update(collect_initial_path_settings(prefix))
    else:
        values["init_path_method"] = "CAT"
        values["nmove"] = 40
        values["dmf_convergence"] = "tight"
        values["update_teval"] = False
        values["neb_images"] = 10
        values["neb_spring_constant"] = 0.1
        values["neb_climb"] = True
        values["scan_preset"] = "custom"
        values["scan_type"] = "bond"
        values["scan_indices_text"] = "0,1"
        values["scan_steps"] = 10
        values["scan_step_mode"] = "steps"
        values["scan_step_size"] = 0.05
        values["scan_range_mode"] = "auto_to_absolute"
        values["scan_start_auto"] = True
        values["scan_start_val"] = 0.0
        values["scan_end_val"] = 2.0
        values["scan_start_delta"] = 0.0
        values["scan_end_delta"] = 1.0

    use_sella_key = f"{prefix}_use_sella_in_opt"
    opt_fmax_key = f"{prefix}_opt_fmax"
    tsopt_fmax_key = f"{prefix}_tsopt_fmax"
    refine_calc_key = f"{prefix}_refine_calc_type"
    sella_auto_key = f"{prefix}_sella_internal_auto"
    sella_internal_key = f"{prefix}_sella_internal"
    irc_dx_init_key = f"{prefix}_irc_dx_init"
    irc_dx_max_key = f"{prefix}_irc_dx_max"
    irc_dx_min_key = f"{prefix}_irc_dx_min"
    optpoints_again_key = f"{prefix}_opt_optpoints_again_on"
    fixed_atoms_key = f"{prefix}_fixed_atoms_text"

    def _render_body() -> None:
        if include_refine_method:
            values["refine_calc_type"] = render_refine_method_control(prefix)
        else:
            values["refine_calc_type"] = str(st.session_state.get(refine_calc_key, "pyscf_high"))

        # Convergence tolerances (OPT / TSOPT fmax)
        fmax_cols = st.columns(2, vertical_alignment="bottom")
        values["opt_fmax"] = fmax_cols[0].number_input(
            "OPT fmax",
            min_value=0.0001,
            step=0.001,
            format="%.4f",
            key=opt_fmax_key,
            **widget_default_kwargs(opt_fmax_key, value=0.01),
        )
        values["tsopt_fmax"] = fmax_cols[1].number_input(
            "TSOPT fmax",
            min_value=0.0001,
            step=0.0001,
            format="%.4f",
            key=tsopt_fmax_key,
            **widget_default_kwargs(tsopt_fmax_key, value=0.0004),
        )

        # Optimizer options & fixed atoms
        if include_initial_path_method:
            opt_flag_cols = st.columns(2)
            values["use_sella_in_opt"] = opt_flag_cols[0].checkbox(
                t('Use Sella for optimization'),
                key=use_sella_key,
                **widget_default_kwargs(use_sella_key, value=False),
            )
            values["opt_optpoints_again_on"] = opt_flag_cols[1].checkbox(
                t('Re-optimize optpoints'),
                key=optpoints_again_key,
                **widget_default_kwargs(optpoints_again_key, value=False),
            )
        else:
            values["use_sella_in_opt"] = st.checkbox(
                t('Use Sella for optimization'),
                key=use_sella_key,
                **widget_default_kwargs(use_sella_key, value=False),
            )
            values["opt_optpoints_again_on"] = False

        values["fixed_atoms_text"] = st.text_input(
            "Fixed atoms",
            key=fixed_atoms_key,
            placeholder="0,1,2",
            help=t('Comma-separated atom indices. Example: 0,1,2'),
            **widget_default_kwargs(fixed_atoms_key, value=""),
        )

        # Secondary Sella internal & IRC step parameters
        with st.expander(t("Sella internal & IRC step settings"), expanded=False):
            s_cols = st.columns(2)
            values["sella_internal_auto"] = s_cols[0].checkbox(
                "SELLA internal auto",
                key=sella_auto_key,
                **widget_default_kwargs(sella_auto_key, value=True),
            )
            values["sella_internal"] = s_cols[1].checkbox(
                "SELLA internal",
                key=sella_internal_key,
                **widget_default_kwargs(sella_internal_key, value=True),
            )
            dx_cols = st.columns(3)
            values["irc_dx_init"] = dx_cols[0].number_input(
                "IRC dx init",
                min_value=0.001,
                step=0.01,
                format="%.3f",
                key=irc_dx_init_key,
                **widget_default_kwargs(irc_dx_init_key, value=0.06),
            )
            values["irc_dx_max"] = dx_cols[1].number_input(
                "IRC dx max",
                min_value=0.001,
                step=0.01,
                format="%.3f",
                key=irc_dx_max_key,
                **widget_default_kwargs(irc_dx_max_key, value=0.12),
            )
            values["irc_dx_min"] = dx_cols[2].number_input(
                "IRC dx min",
                min_value=0.001,
                step=0.01,
                format="%.3f",
                key=irc_dx_min_key,
                **widget_default_kwargs(irc_dx_min_key, value=0.02),
            )

    if inline:
        _render_body()
    else:
        with st.expander("Detailed Module Settings", expanded=False):
            st.caption(t('Module settings equivalent to `core/default_config.py`, applied only to this job.'))
            _render_body()

    return values


def section_switch(label: str, options: list[str], *, key: str, captions: dict[str, str] | None = None, guard_session=None) -> str:
    if key not in st.session_state or st.session_state.get(key) not in options:
        st.session_state[key] = options[0]
    callback = dict(on_change=guard_change, args=(guard_session, key, st.session_state[key])) if guard_session else {}
    if hasattr(st, "segmented_control"):
        choice = st.segmented_control(label, options, key=key, label_visibility="collapsed", **callback)
    else:
        choice = st.radio(label, options, horizontal=True, key=key, label_visibility="collapsed", **callback)
    if captions:
        st.caption(captions.get(choice, ""))
    return choice


def append_monitor_history(name: str, value: float | None, *, max_points: int = 24) -> list[float | None]:
    key = f"monitor_history_{name}"
    history = list(st.session_state.get(key, []))
    history.append(value)
    st.session_state[key] = history[-max_points:]
    return st.session_state[key]


def sparkline_svg(
    history: list[float | None],
    *,
    color: str,
    width: int = 240,
    height: int = 42,
    min_value: float | None = None,
    max_value: float | None = None,
) -> str:
    points = [point for point in history if point is not None and math.isfinite(point)]
    if len(points) < 2:
        return ""

    clean_history: list[float] = []
    last = float(points[0])
    for point in history:
        if point is None or not math.isfinite(point):
            clean_history.append(last)
        else:
            last = float(point)
            clean_history.append(last)

    minimum = min(clean_history) if min_value is None else float(min_value)
    maximum = max(clean_history) if max_value is None else float(max_value)
    span = maximum - minimum
    if span <= 0:
        pad = max(abs(maximum) * 0.1, 1.0)
        minimum -= pad
        maximum += pad
        span = maximum - minimum

    step_x = width / max(len(clean_history) - 1, 1)
    coords: list[tuple[float, float]] = []
    for index, value in enumerate(clean_history):
        x = index * step_x
        normalized = (value - minimum) / span
        y = height - normalized * (height - 4) - 2
        coords.append((x, y))

    line_d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in coords)
    area_d = f"{line_d} L {coords[-1][0]:.1f} {height:.1f} L {coords[0][0]:.1f} {height:.1f} Z"
    return f"""
<div class="status-card-chart" aria-hidden="true">
  <svg viewBox="0 0 {width} {height}" preserveAspectRatio="none">
    <path class="area" d="{area_d}" fill="{color}"></path>
    <path class="line" d="{line_d}" stroke="{color}"></path>
  </svg>
</div>
"""


def _compact_monitor_card_html(
    label: str,
    main_text: str,
    sub_text: str,
    history: list[float | None] | None,
    *,
    color: str,
    chart_min: float | None = 0.0,
    chart_max: float | None = 100.0,
) -> str:
    """Build one compact, theme-adaptive HTML/SVG monitor tile."""
    svg_html = ""
    if history:
        raw_svg = sparkline_svg(
            history,
            color=color,
            width=160,
            height=24,
            min_value=chart_min,
            max_value=chart_max,
        )
        if raw_svg:
            svg_html = raw_svg.replace('class="status-card-chart"', 'class="mon-chart"')
    title_attr = html.escape(f"{label}: {main_text} ({sub_text})", quote=True)
    return (
        f'<div class="mon-card" title="{title_attr}">'
        f'<div class="mon-head">'
        f'<span class="mon-label">{html.escape(label)}</span>'
        f'<span class="mon-val">{html.escape(main_text)}</span>'
        f'</div>'
        f'<div class="mon-sub">{html.escape(sub_text)}</div>'
        f'{svg_html}'
        f'</div>'
    )


def render_resource_card(
    label: str,
    main_text: str,
    sub_text: str,
    history: list[float | None] | None = None,
    *,
    color: str = "#0F766E",
    chart_min: float | None = None,
    chart_max: float | None = None,
) -> None:
    """Render a single compact, theme-adaptive HTML/SVG resource card."""
    st.html(
        _compact_monitor_card_html(
            label,
            main_text,
            sub_text,
            history,
            color=color,
            chart_min=chart_min,
            chart_max=chart_max,
        )
    )


def render_queue_status_card(queue_state_label: str, queued_count: int, running_count: int, stopping_count: int) -> None:
    extra_bits = []
    if running_count:
        extra_bits.append(f"{running_count} running")
    if stopping_count:
        extra_bits.append(f"{stopping_count} stopping")
    if extra_bits:
        extra_text = " · ".join(extra_bits)
    elif queue_state_label == "Held":
        extra_text = "paused (storage protection)"
    else:
        extra_text = "idle"
    badge_color = {
        "Running": "blue",
        "Stopping": "orange",
        "Held": "red",
    }.get(queue_state_label, "gray")
    st.markdown(f":{badge_color}-badge[{queue_state_label}] **{queued_count}** waiting · {extra_text}")


@st.fragment(run_every=AUTO_REFRESH_SECONDS)
def sidebar_monitor_fragment() -> None:
    if is_colab_only_mode():
        snapshot = system_snapshot()
        disk = snapshot["disk"]
        storage_admission = snapshot.get("storage_admission", {})
        st.markdown("### :material/monitoring: Monitor")
        st.caption(t("Colab-only GUI container (local GPU worker disabled)"))
        disk_used = disk.get("used_gb")
        disk_total = disk.get("total_gb")
        disk_free = disk.get("free_gb")
        disk_pct = disk.get("used_pct")
        if all(isinstance(value, (int, float)) for value in (disk_used, disk_total, disk_free, disk_pct)):
            st.caption(f"Disk: {disk_used:.1f}/{disk_total:.1f} GB ({disk_pct:.0f}% used · {disk_free:.1f} GB free)")
        if not storage_admission.get("allowed", True):
            st.warning(f"Storage protection is active: {storage_admission.get('reason', 'storage status unavailable')}")
        return

    snapshot = system_snapshot()
    queue = queue_snapshot()
    queued_count = sum(item["status"] == "queued" for item in queue["jobs"])
    running_count = sum(item["status"] == "running" for item in queue["jobs"])
    stopping_count = sum(item["status"] == "cancel_requested" for item in queue["jobs"])
    dispatch_hold = queue.get("dispatch_hold")

    st.markdown("### :material/monitoring: Monitor")
    memory = snapshot["memory"]
    disk = snapshot["disk"]
    gpu_rows = snapshot["gpus"]

    queue_state = "Running" if running_count else "Idle"
    if stopping_count:
        queue_state = "Stopping"
    elif dispatch_hold and queued_count:
        queue_state = "Held"
    render_queue_status_card(queue_state, queued_count, running_count, stopping_count)
    if dispatch_hold and queued_count:
        st.warning(f"Queue dispatch paused by storage protection: {dispatch_hold.get('reason', 'storage limit reached')}")

    # CPU
    cpu_util = snapshot.get("cpu_util_pct")
    cpu_history = append_monitor_history("cpu_util_pct", cpu_util)
    cpu_val = "-" if cpu_util is None else f"{cpu_util:.0f}%"
    cpu_load_val = snapshot.get("cpu_load")
    cpu_sub = f"load {cpu_load_val:.2f}" if isinstance(cpu_load_val, (int, float)) else "host CPU"

    # GPU
    if gpu_rows:
        gpu = gpu_rows[0]
        gpu_load = gpu.get("util_pct", None)
        gpu_val = f"{gpu_load:.0f}%" if isinstance(gpu_load, (int, float)) else (str(gpu_load) if gpu_load is not None else "N/A")
        temp_c = gpu.get("temp_c")
        gpu_sub = f"{temp_c:.0f}°C" if isinstance(temp_c, (int, float)) else str(gpu.get("name") or "GPU")
    else:
        gpu_load = None
        gpu_val = "-"
        gpu_sub = "no GPU"
    gpu_history = append_monitor_history("gpu_util_pct", gpu_load)

    # RAM
    mem_history = append_monitor_history("memory_used_pct", memory["used_pct"])
    mem_val = "-" if memory["used_gb"] is None else f"{memory['used_gb']:.0f}/{memory['total_gb']:.0f}G"
    mem_sub = "-" if memory["used_pct"] is None else f"{memory['used_pct']:.0f}% used"

    # VRAM
    if gpu_rows:
        gpu = gpu_rows[0]
        mem_used = gpu.get("mem_used_mb", None)
        mem_total = gpu.get("mem_total_mb", None)
        if isinstance(mem_used, (int, float)) and isinstance(mem_total, (int, float)):
            vram_val = f"{mem_used/1024:.1f}/{mem_total/1024:.0f}G"
            vram_pct = (mem_used / mem_total * 100.0) if mem_total else None
            vram_sub = f"{vram_pct:.0f}% used" if vram_pct is not None else "-"
        else:
            vram_val = f"{mem_used}/{mem_total}" if mem_used is not None and mem_total is not None else "N/A"
            vram_pct = None
            vram_sub = "VRAM"
        vram_history = append_monitor_history("gpu_mem_pct", vram_pct)
    else:
        vram_val = "-"
        vram_sub = "no GPU"
        vram_history = None

    # Render all 4 compact sparkline tiles in ONE lightweight st.html DOM block
    grid_html = (
        '<div class="mon-grid">'
        + _compact_monitor_card_html("CPU", cpu_val, cpu_sub, cpu_history, color="#0f766e")
        + _compact_monitor_card_html("GPU", gpu_val, gpu_sub, gpu_history, color="#2563eb")
        + _compact_monitor_card_html("RAM", mem_val, mem_sub, mem_history, color="#d97706")
        + _compact_monitor_card_html("VRAM", vram_val, vram_sub, vram_history, color="#7c3aed")
        + "</div>"
    )
    st.html(grid_html)

    # Compact Disk line
    storage_admission = snapshot.get("storage_admission", {})
    disk_used = disk.get("used_gb")
    disk_total = disk.get("total_gb")
    disk_free = disk.get("free_gb")
    disk_pct = disk.get("used_pct")
    if all(isinstance(value, (int, float)) for value in (disk_used, disk_total, disk_free, disk_pct)):
        st.caption(f"Disk: {disk_used:.1f}/{disk_total:.1f} GB ({disk_pct:.0f}% · {disk_free:.1f} GB free)")
    else:
        st.caption("Disk: Storage usage unavailable")

    if not storage_admission.get("allowed", True):
        st.warning(
            "Storage protection is active. New submissions and queued-job dispatch are blocked: "
            f"{storage_admission.get('reason', 'storage status unavailable')}"
        )

    with st.expander("GPU details", expanded=False):
        if gpu_rows:
            alt_kw = {"alt": "GPU utilization, memory, and temperature details."} if _supports_st_param(st.dataframe, "alt") else {}
            st.dataframe(pd.DataFrame(gpu_rows), hide_index=True, height=150, **alt_kw)
        else:
            st.caption(t('No GPU metrics were detected in this environment.'))

    with st.expander("Worker log", expanded=False):
        log_text = tail_text(WORKER_LOG_FILE, max_lines=80) or "No worker log yet."
        log_text = format_worker_log_time(log_text)
        render_log_viewer(log_text, key="monitor_worker_log", height=170)


def _render_job_row_card(
    job: dict,
    *,
    scope_prefix: str,
    index: int,
    time_field: str,
    show_chemiscope: bool,
) -> None:
    from app_ui.badges import method_badge_md, priority_badge_md, status_badge_md, workflow_badges_md
    from app_ui.sidebar import database_page_url, open_in_database_page

    session_id = str(job.get("session_id") or "")
    job_id = str(job.get("job_id") or "")
    status = str(job.get("status") or "")
    note = str(job.get("notes") or "").strip()
    owner = str(job.get("owner_label") or "anonymous")
    stamp = format_app_time(
        job.get(time_field) or job.get("updated_at") or job.get("created_at")
    )

    badges = " ".join(
        part
        for part in (
            status_badge_md(status),
            priority_badge_md(job),
            f"**`{job_id}`**",
            method_badge_md(method_display(job)),
            workflow_badges_md(job),
        )
        if part
    )

    with st.container(border=True):
        info_col, action_col = st.columns([3.4, 1.6], vertical_alignment="center")
        with info_col:
            st.markdown(badges)
            meta_bits = [f"`{session_id}`", owner, stamp]
            source = job.get("source_job_id") or job.get("parent_job_id")
            if source:
                meta_bits.append(f"from `{source}`")
            if note:
                meta_bits.append(note)
            st.caption(" · ".join(meta_bits))
            if status in {"running", "cancel_requested"} and job.get("status_message"):
                st.caption(str(job["status_message"]))

        with action_col:
            with st.container(horizontal=True, horizontal_alignment="right"):
                if st.button(
                    t("Results"),
                    icon=":material/monitoring:",
                    key=f"{scope_prefix}_res_{index}_{session_id}_{job_id}",
                ):
                    open_in_database_page("app_pages/results.py", session_id, [job_id])

                if show_chemiscope and status == "completed":
                    if st.button(
                        t("Chemiscope"),
                        icon=":material/animation:",
                        key=f"{scope_prefix}_chemi_{index}_{session_id}_{job_id}",
                    ):
                        open_in_database_page("app_pages/chemiscope.py", session_id, [job_id])

                results_url = database_page_url("results", session_id, job_id)
                if results_url:
                    st.link_button(
                        "",
                        results_url,
                        icon=":material/open_in_new:",
                        help=t("Open Results in a new tab"),
                    )


def _active_colab_jobs() -> list[dict]:
    from app_core.colab_bridge import COLAB_ACTIVE_STATUSES, colab_feature_enabled
    if not colab_feature_enabled():
        return []
    active: list[dict] = []
    for session in list_sessions():
        for job in list_jobs(session["session_id"]):
            if job.get("status") in COLAB_ACTIVE_STATUSES:
                active.append(job)
    active.sort(
        key=lambda j: (
            0 if j.get("status") == "colab_running" else 1,
            str(j.get("colab_exported_at") or j.get("created_at") or ""),
        )
    )
    return active


def render_queue_panel() -> list[dict]:
    from app_ui.job_tables import render_compact_job_table

    cols = st.columns([3, 1], vertical_alignment="center")
    cols[0].markdown("## :material/lan: Shared queue")
    with cols[1]:
        if st.button(t(':material/refresh: Refresh view'), width="stretch"):
            st.rerun()

    queue_jobs: list[dict] = []
    seen_keys: set[tuple[str, str]] = set()
    if not is_colab_only_mode():
        state = sync_queue_state()
        for item in state["jobs"]:
            job = get_job(item["session_id"], item["job_id"])
            if job:
                key = (str(job["session_id"]), str(job["job_id"]))
                if key not in seen_keys:
                    seen_keys.add(key)
                    queue_jobs.append(job)

    for job in _active_colab_jobs():
        key = (str(job["session_id"]), str(job["job_id"]))
        if key not in seen_keys:
            seen_keys.add(key)
            queue_jobs.append(job)

    if not queue_jobs:
        st.info(t('No jobs are currently in the queue.'))
        return []

    st.caption(
        t("Steps: I = Path, T = TS Opt, R = IRC, V = Vib, E = Refine, - = Off.")
    )
    render_compact_job_table(
        queue_jobs,
        table_key="shared_queue_table",
        time_field="started_at",
        time_label=t("Updated"),
        alt="Shared active calculation queue with status, method, workflow stages, and Results links.",
        format_time=format_app_time,
        show_owner=True,
        show_chemiscope=False,
    )
    return queue_jobs


def render_recent_finished_panel(selected_session_id: str = "") -> None:
    from app_core.database import list_recent_jobs
    from app_ui.job_tables import render_compact_job_table

    header_cols = st.columns([2.2, 1.8], vertical_alignment="center")
    header_cols[0].markdown("### :material/history: " + t("Recently finished"))

    scope_options = [t("All sessions"), t("Selected session")] if selected_session_id else [t("All sessions")]
    scope_key = "queue_recent_scope"
    if st.session_state.get(scope_key) not in scope_options:
        st.session_state[scope_key] = scope_options[0]
    with header_cols[1]:
        scope = (
            st.segmented_control(
                "recent scope",
                scope_options,
                key=scope_key,
                label_visibility="collapsed",
            )
            or scope_options[0]
        )

    expand_key = "queue_recent_expanded"
    expanded = bool(st.session_state.get(expand_key, False))
    target_limit = 20 if expanded else 5
    filter_session = selected_session_id if scope == t("Selected session") else ""

    fetched = list_recent_jobs(
        session_id=filter_session,
        statuses=("completed", "failed", "cancelled"),
        order_by="finished",
        limit=target_limit + 1,
    )
    has_more = len(fetched) > target_limit
    recent_jobs = fetched[:target_limit]

    if not recent_jobs:
        st.caption(t("No finished jobs yet."))
        return

    render_compact_job_table(
        recent_jobs,
        table_key="recent_finished_table",
        time_field="finished_at",
        time_label=t("Finished"),
        alt="Recently finished calculation jobs with status, method, workflow stages, and Results or Chemiscope links.",
        format_time=format_app_time,
        show_owner=False,
        show_chemiscope=True,
    )

    with st.container(horizontal=True, horizontal_alignment="right"):
        if expanded:
            if st.button(t("Show latest 5"), icon=":material/expand_less:", key="queue_recent_collapse"):
                st.session_state[expand_key] = False
                st.rerun()
        elif has_more:
            if st.button(t("Show more (up to 20)"), icon=":material/expand_more:", key="queue_recent_expand"):
                st.session_state[expand_key] = True
                st.rerun()

        if st.button(t("Search all in Data"), icon=":material/database:", key="queue_recent_to_data"):
            st.switch_page("app_pages/data_catalog.py")


def refresh_jobs(session_id: str, jobs: list[dict], *, only_job_id: str | None = None) -> dict[str, dict]:
    refreshed: dict[str, dict] = {}
    for job in jobs:
        if only_job_id and job["job_id"] != only_job_id:
            continue
        if job.get("status") not in REFRESHABLE_JOB_STATUSES:
            continue
        updated = reload_job(session_id, job["job_id"])
        if updated:
            refreshed[job["job_id"]] = updated
    return refreshed


@st.cache_data(ttl="10m", max_entries=64, show_spinner=False)
def cached_selected_jobs_archive(
    session_id: str,
    job_ids: tuple[str, ...],
    flat: bool,
    include_merged_csv: bool,
    signature: tuple[tuple[str, str, str], ...],
) -> str:
    del signature
    archive_path = build_selected_jobs_archive(
        session_id,
        list(job_ids),
        flat=flat,
        include_merged_csv=include_merged_csv,
    )
    return str(archive_path)


@st.cache_data(ttl="10m", max_entries=64, show_spinner=False)
def cached_merged_csv_archive(
    session_id: str,
    job_ids: tuple[str, ...],
    flat: bool,
    signature: tuple[tuple[str, str, str], ...],
) -> str | None:
    del signature
    archive_path = build_merged_csv_archive(session_id, list(job_ids), flat=flat)
    return str(archive_path) if archive_path else None


def render_job_detail(
    session_id: str,
    job: dict,
    jobs: list[dict],
    index: int,
    *,
    show_summary: bool = True,
) -> None:
    if show_summary:
        meta = st.columns(5)
        meta[0].metric("Status", job["status"])
        meta[1].metric("Method", method_display(job))
        meta[2].metric("Charge", job.get("charge", 0))
        meta[3].metric("Created", format_app_time(job.get("created_at")))
        meta[4].metric(
            "Exit code",
            "-" if job.get("exit_code") is None else str(job["exit_code"]),
        )
        if job.get("completion_reason") or job.get("status_message"):
            st.caption(
                tf(
                    "Result: {reason}",
                    reason=job.get("completion_reason") or "-",
                )
                + (f" | {job['status_message']}" if job.get("status_message") else "")
            )

        st.caption(f"Steps: {workflow_display(job)}")
        st.caption(
            f"Thermo temperature: {job.get('temperature', 298.15):.2f} K | "
            f"Multiplicity: {job.get('mult', 1)} | "
            f"TBLITE method: {job.get('tblite_method', 'hybrid')}"
        )
        overrides = job.get("config_overrides", {})
        st.caption(
            f"Model: {method_display(job)} | "
            f"Worker: {job.get('worker_kind', '-')} | "
            f"ALPB solvent: {overrides.get('ALPB_SOLVENT', DEFAULT_ALPB_SOLVENT)} | "
            f"TBLITE accuracy: {overrides.get('TBLITE_ACCURACY', DEFAULT_TBLITE_ACCURACY)}"
        )
        st.caption(
            f"Refine input: {overrides.get('REFINE_INPUT_ON', False)} | "
            f"Pick opt points: {overrides.get('PICK_OPTPOINTS_ON', True)} | "
            f"Save figures: {overrides.get('SAVE_FIG_ON', True)} | "
            f"Initial path method: {overrides.get('INIT_PATH_METHOD', 'DMF')}"
        )

        if job.get("source_job_id"):
            st.caption(f"Source: {job['source_job_id']} / {job.get('source_artifact', '')}")
        if job.get("cross_worker_status"):
            st.caption(job["cross_worker_status"])
        if job.get("notes"):
            st.caption(job["notes"])

    action_shell = st.columns([1, 4], vertical_alignment="center")
    with action_shell[1]:
        st.caption(t('Job actions'))
        action_cols = st.columns([1, 1, 1, 1, 2])
    if action_cols[0].button(t(':material/arrow_upward: Move up'), key=f"up_{job['job_id']}", disabled=index == 0 or job["status"] != "queued"):
        order = [item["job_id"] for item in jobs]
        order[index - 1], order[index] = order[index], order[index - 1]
        reorder_queue_for_session(session_id, order)
        st.rerun()
    if action_cols[1].button(t(':material/arrow_downward: Move down'), key=f"down_{job['job_id']}", disabled=index == len(jobs) - 1 or job["status"] != "queued"):
        order = [item["job_id"] for item in jobs]
        order[index + 1], order[index] = order[index], order[index + 1]
        reorder_queue_for_session(session_id, order)
        st.rerun()
    if action_cols[2].button(t(':material/stop_circle: Stop'), key=f"stop_{job['job_id']}", disabled=job["status"] != "running"):
        stop_result = request_stop_job(session_id, job["job_id"])
        if stop_result == "signaled":
            st.warning(t('Stop signal sent. The queue will advance after stop confirmation.'))
        elif stop_result == "error":
            st.error(job.get("status_message") or "Failed to signal the job process group.")
        else:
            st.info(t('This job is not running. Refreshing the view.'))
        st.rerun()
    if action_cols[3].button(t(':material/delete: Delete'), key=f"delete_{job['job_id']}", disabled=job["status"] in {"running", "colab_pending", "colab_running"}):
        delete_result = delete_job_from_queue(session_id, job["job_id"])
        if delete_result == "colab_active":
            st.warning(t("Active Colab jobs cannot be deleted."))
        elif delete_result == "deleted":
            st.warning(t('Job deleted.'))
        elif delete_result == "deferred":
            st.info(t('Delete requested. The job will be removed automatically after a safe stop.'))
        else:
            st.info(t('This job no longer exists.'))
        st.rerun()

    with action_cols[4]:
        zip_cols = st.columns([0.75, 1.25], vertical_alignment="center")
        flat_job_zip = zip_cols[0].checkbox("flat", key=f"flat_zip_{job['job_id']}")
        archive_path = build_job_archive(session_id, job["job_id"], flat=flat_job_zip)
        zip_cols[1].download_button(
            t(':material/folder_zip: Job ZIP'),
            archive_path.read_bytes(),
            file_name=archive_path.name,
            mime="application/zip",
            key=f"zip_{job['job_id']}",
        )

    st.code(" ".join(job.get("command", [])), language="bash")
    if Path(job["stdout_log"]).exists():
        with st.expander("stdout", expanded=job["status"] in {"running", "cancel_requested", "failed"}):
            st.text_area("stdout content", value=tail_text(Path(job["stdout_log"]), max_lines=160), height=300, disabled=True, label_visibility="collapsed", key=f"log_area_{job['job_id']}")
    render_job_results(job)


def render_session_overview(session: dict) -> None:
    jobs = list_jobs(session["session_id"])
    cols = st.columns(4)
    cols[0].metric("Owner", session.get("owner_label", "anonymous"))
    cols[1].metric("Jobs", len(jobs))
    cols[2].metric("Updated", format_app_time(session.get("updated_at")))
    cols[3].metric("Last seen", format_app_time(session.get("last_accessed_at")))
    if session.get("notes"):
        st.caption(session["notes"])

    zip_path = build_session_archive(session["session_id"])
    st.download_button(
        t(':material/folder_zip: Download session ZIP'),
        zip_path.read_bytes(),
        file_name=zip_path.name,
        mime="application/zip",
    )


def render_pyscf_profile_editor(label: str, profile: dict, *, prefix: str) -> dict:
    def clean_optional_text(value: str) -> str | None:
        text = value.strip()
        return text or None
    
    def number_default(value, fallback):
        return fallback if value is None else value

    st.markdown(f"### {label}")
    cols = st.columns(3)
    profile["xc"] = cols[0].text_input("XC", value=str(profile.get("xc", "")), key=f"{prefix}_xc")
    profile["basis"] = clean_optional_text(cols[1].text_input("Basis", value="" if profile.get("basis") is None else str(profile.get("basis", "")), key=f"{prefix}_basis"))
    profile["ecp"] = clean_optional_text(cols[2].text_input("ECP", value="" if profile.get("ecp") is None else str(profile.get("ecp", "")), key=f"{prefix}_ecp"))

    cols = st.columns(4)
    profile["with_df"] = cols[0].checkbox("Density fitting", value=bool(profile.get("with_df", False)), key=f"{prefix}_with_df")
    profile["with_solvent"] = cols[1].checkbox("Solvent model", value=bool(profile.get("with_solvent", False)), key=f"{prefix}_with_solvent")
    profile["max_cycle"] = int(cols[2].number_input("Max cycle", min_value=1, value=int(profile.get("max_cycle", 200)), step=1, key=f"{prefix}_max_cycle"))
    profile["verbose"] = int(cols[3].number_input("Verbose", min_value=0, value=int(profile.get("verbose", 4)), step=1, key=f"{prefix}_verbose"))

    cols = st.columns(4)
    profile["auxbasis"] = clean_optional_text(cols[0].text_input("Auxbasis", value="" if profile.get("auxbasis") is None else str(profile.get("auxbasis", "")), key=f"{prefix}_auxbasis", disabled=not profile["with_df"]))
    if not profile["with_df"]:
        profile["auxbasis"] = None
    profile["solvent_model"] = clean_optional_text(cols[1].text_input("Solvent model", value="" if profile.get("solvent_model") is None else str(profile.get("solvent_model", "")), key=f"{prefix}_solvent_model", disabled=not profile["with_solvent"]))
    profile["solvent"] = clean_optional_text(cols[2].text_input("Solvent", value="" if profile.get("solvent") is None else str(profile.get("solvent", "")), key=f"{prefix}_solvent", disabled=not profile["with_solvent"]))
    eps_default = 78.3553 if profile.get("eps") is None else float(profile.get("eps"))
    eps_enabled = cols[3].checkbox("custom eps", value=profile.get("eps") is not None, key=f"{prefix}_eps_enabled", disabled=not profile["with_solvent"])

    cols = st.columns(4)
    conv_tol_default = profile.get("conv_tol")
    conv_enabled = cols[0].checkbox("custom conv_tol", value=conv_tol_default is not None, key=f"{prefix}_conv_tol_enabled")
    profile["conv_tol"] = None
    if conv_enabled:
        profile["conv_tol"] = float(cols[1].number_input("conv_tol", min_value=1e-12, value=float(number_default(conv_tol_default, 1e-8)), step=1e-8, format="%.2e", key=f"{prefix}_conv_tol"))
    else:
        cols[1].caption("conv_tol: default")

    level_shift_default = profile.get("scf_level_shift")
    level_shift_enabled = cols[2].checkbox(t('Use level shift'), value=level_shift_default is not None, key=f"{prefix}_scf_level_shift_enabled")
    profile["scf_level_shift"] = None
    if level_shift_enabled:
        profile["scf_level_shift"] = float(cols[3].number_input(t('Level-shift value'), min_value=0.0, value=float(number_default(level_shift_default, 0.1)), step=0.1, format="%.6g", key=f"{prefix}_scf_level_shift"))
    else:
        cols[3].caption(t('Level shift: none'))

    cols = st.columns(4)
    disp_default = profile.get("disp")
    disp_enabled = cols[0].checkbox("dispersion keyword", value=disp_default is not None, key=f"{prefix}_disp_enabled")
    profile["disp"] = None
    if disp_enabled:
        profile["disp"] = clean_optional_text(cols[1].text_input("Dispersion", value=str(disp_default or ""), key=f"{prefix}_disp"))
    else:
        cols[1].caption("disp: none")

    cols = st.columns(3)
    grids_enabled = cols[0].checkbox("custom grids", value=profile.get("grids_level") is not None, key=f"{prefix}_grids_enabled")
    if grids_enabled:
        profile["grids_level"] = int(cols[1].number_input("grids level", min_value=0, value=int(profile.get("grids_level", 5)), step=1, key=f"{prefix}_grids_level"))
    else:
        profile["grids_level"] = None
        cols[1].caption("grids: default")
    nlc_enabled = cols[2].checkbox("custom nlc grids", value=profile.get("nlcgrids_level") is not None, key=f"{prefix}_nlcgrids_enabled")

    cols = st.columns(3)
    if nlc_enabled:
        profile["nlcgrids_level"] = int(cols[0].number_input("NLC grids level", min_value=0, value=int(profile.get("nlcgrids_level", 4)), step=1, key=f"{prefix}_nlcgrids_level"))
    else:
        profile["nlcgrids_level"] = None
        cols[0].caption("nlc grids: default")

    if profile["with_solvent"] and eps_enabled:
        profile["eps"] = float(cols[1].number_input("eps", min_value=0.0, value=eps_default, step=0.1, key=f"{prefix}_eps"))
    else:
        profile["eps"] = None
        cols[1].caption("eps: default")

    return {key: value for key, value in profile.items() if value not in ("", None)}


PYSCF_XC_CANDIDATES = [
    "hf",
    "pbe0",
    "b3lyp",
    "m06-x",
    "wb97m-v",
    "wb97x-d",
    "skala-1.1",
    "b973c",
    "r2scan3c",
    "wb97x3c",
    "b97-d3bj/vdzp",
    "r2scan-d4/vdzp",
    "wb97x-d4/vdzp",
    "b3lyp-d4/vdzp",
]


PYSCF_BASIS_CANDIDATES = [
    "sto-3g",
    "6-31g*",
    "6-311++g**",
    "def2-svp",
    "def2-tzvp",
    "def2-tzvpp",
    "def2-tzvpd",
    "ma-def2-svp",
    "ma-def2-tzvp",
    "aug-cc-pvtz",
]


@st.dialog(t('XC / basis candidates'))
def render_pyscf_candidate_dialog() -> None:
    cols = st.columns(2)
    with cols[0]:
        st.markdown("#### XC")
        st.dataframe(
            pd.DataFrame({"candidate": PYSCF_XC_CANDIDATES}),
            hide_index=True,
            width="stretch",
        )
    with cols[1]:
        st.markdown("#### Basis")
        st.dataframe(
            pd.DataFrame({"candidate": PYSCF_BASIS_CANDIDATES}),
            hide_index=True,
            width="stretch",
        )


PYSCF_PROFILE_WIDGET_FIELDS = [
    "xc",
    "basis",
    "ecp",
    "with_df",
    "auxbasis",
    "with_solvent",
    "solvent_model",
    "solvent",
    "eps",
    "eps_enabled",
    "conv_tol",
    "conv_tol_enabled",
    "scf_level_shift",
    "scf_level_shift_enabled",
    "disp",
    "disp_enabled",
    "grids_level",
    "grids_enabled",
    "nlcgrids_level",
    "nlcgrids_enabled",
    "max_cycle",
    "verbose",
]


def clear_pyscf_profile_state(prefix: str) -> None:
    base_keys = {f"{prefix}_{field}" for field in PYSCF_PROFILE_WIDGET_FIELDS}
    revision_prefix = f"{prefix}_r"
    for key in list(st.session_state):
        if key in base_keys or (
            key.startswith(revision_prefix)
            and any(key.endswith(f"_{field}") for field in PYSCF_PROFILE_WIDGET_FIELDS)
        ):
            st.session_state.pop(key, None)
    st.session_state.pop(f"{prefix}_pending_profile", None)


def queue_pyscf_profile_copy(prefix: str, profile: dict) -> None:
    clear_pyscf_profile_state(prefix)
    st.session_state[f"{prefix}_pending_profile"] = json.loads(json.dumps(profile))
    st.session_state[f"{prefix}_widget_revision"] = int(st.session_state.get(f"{prefix}_widget_revision", 0)) + 1


def profile_with_pending_copy(prefix: str, profile: dict) -> dict:
    pending = st.session_state.pop(f"{prefix}_pending_profile", None)
    if isinstance(pending, dict):
        return pending
    return profile


def pyscf_widget_prefix(prefix: str) -> str:
    revision = int(st.session_state.get(f"{prefix}_widget_revision", 0))
    return f"{prefix}_r{revision}"


def pyscf_profile_from_state(prefix: str, fallback: dict) -> dict:
    def text_value(field: str):
        value = st.session_state.get(f"{prefix}_{field}", fallback.get(field))
        if value in ("", None):
            return None
        return value
    
    def state_number(field: str, fallback_value):
        value = st.session_state.get(f"{prefix}_{field}", fallback.get(field))
        return fallback_value if value is None else value

    profile = {
        "xc": text_value("xc"),
        "basis": text_value("basis"),
        "ecp": text_value("ecp"),
        "with_df": bool(st.session_state.get(f"{prefix}_with_df", fallback.get("with_df", False))),
        "auxbasis": text_value("auxbasis"),
        "max_cycle": int(st.session_state.get(f"{prefix}_max_cycle", fallback.get("max_cycle", 200))),
        "with_solvent": bool(st.session_state.get(f"{prefix}_with_solvent", fallback.get("with_solvent", False))),
        "solvent_model": text_value("solvent_model"),
        "solvent": text_value("solvent"),
        "verbose": int(st.session_state.get(f"{prefix}_verbose", fallback.get("verbose", 4))),
    }
    if not profile["with_df"]:
        profile["auxbasis"] = None
    if st.session_state.get(f"{prefix}_eps_enabled", fallback.get("eps") is not None):
        profile["eps"] = float(state_number("eps", 78.3553))
    if st.session_state.get(f"{prefix}_conv_tol_enabled", fallback.get("conv_tol") is not None):
        profile["conv_tol"] = float(state_number("conv_tol", 1e-8))
    if st.session_state.get(f"{prefix}_scf_level_shift_enabled", fallback.get("scf_level_shift") is not None):
        level_shift = st.session_state.get(f"{prefix}_scf_level_shift", fallback.get("scf_level_shift"))
        profile["scf_level_shift"] = float(0.1 if level_shift is None else level_shift)
    if st.session_state.get(f"{prefix}_disp_enabled", fallback.get("disp") is not None):
        profile["disp"] = text_value("disp")
    if st.session_state.get(f"{prefix}_grids_enabled", fallback.get("grids_level") is not None):
        profile["grids_level"] = int(state_number("grids_level", 5))
    if st.session_state.get(f"{prefix}_nlcgrids_enabled", fallback.get("nlcgrids_level") is not None):
        profile["nlcgrids_level"] = int(state_number("nlcgrids_level", 4))
    return {key: value for key, value in profile.items() if value not in ("", None)}


def render_pyscf_copy_controls(session_id: str, config: dict, presets: dict) -> None:
    labels = {f"preset:{name}": f"preset: {name}" for name in presets}
    labels["profile:pyscf"] = "profile: pyscf"
    labels["profile:pyscf_high"] = "profile: pyscf_high"
    pyscf_prefix = f"{session_id}_pyscf"
    pyscf_high_prefix = f"{session_id}_pyscf_high"
    profiles = {
        "profile:pyscf": pyscf_profile_from_state(pyscf_widget_prefix(pyscf_prefix), dict(config.get("pyscf", {}))),
        "profile:pyscf_high": pyscf_profile_from_state(pyscf_widget_prefix(pyscf_high_prefix), dict(config.get("pyscf_high", {}))),
    }

    cols = st.columns([1.2, 1.2, 1])
    targets = [
        ("pyscf", pyscf_prefix),
        ("pyscf_high", pyscf_high_prefix),
    ]
    for index, (target_name, target_prefix) in enumerate(targets):
        source_options = [key for key in labels if key != f"profile:{target_name}"]
        selected_source = cols[index].selectbox(
            tf("Copy settings to {target_name} from", target_name=target_name),
            source_options,
            format_func=lambda value: labels[value],
            key=f"{session_id}_{target_name}_copy_source",
        )
        if cols[index].button(":material/content_copy: copy", key=f"{session_id}_{target_name}_copy_button", width="stretch"):
            source_profile = presets[selected_source.removeprefix("preset:")] if selected_source.startswith("preset:") else profiles[selected_source]
            queue_pyscf_profile_copy(target_prefix, source_profile)
            st.success(tf(
                "Applied {source_label} to {target_name}. Save the config to persist the change.",
                source_label=labels[selected_source],
                target_name=target_name,
            ))
            st.rerun()
    cols[2].caption(t('Copy only updates the values shown on this screen. Use the save button to persist them.'))


def render_session_config(session: dict) -> None:
    st.markdown("## :material/settings: Session config")
    st.caption(t('PySCF settings are stored in this session metadata. Job-local JSON files are generated from these values.'))

    state_version_key = f"{session['session_id']}_pyscf_config_state_version"
    if st.session_state.get(state_version_key) != 3:
        clear_pyscf_profile_state(f"{session['session_id']}_pyscf")
        clear_pyscf_profile_state(f"{session['session_id']}_pyscf_high")
        st.session_state[state_version_key] = 3

    config = json.loads(json.dumps(session.get("pyscf_config", default_pyscf_config())))
    presets = dict(config.get("presets", {}))
    with st.container(border=True):
        if st.button(t(':material/help: XC / basis candidates'), key=f"{session['session_id']}_pyscf_candidates_help"):
            render_pyscf_candidate_dialog()
        if presets:
            st.divider()
            render_pyscf_copy_controls(session["session_id"], config, presets)
            st.divider()
        pyscf_prefix = f"{session['session_id']}_pyscf"
        pyscf_high_prefix = f"{session['session_id']}_pyscf_high"
        pyscf_profile = profile_with_pending_copy(pyscf_prefix, dict(config.get("pyscf", {})))
        pyscf_high_profile = profile_with_pending_copy(pyscf_high_prefix, dict(config.get("pyscf_high", {})))
        config["pyscf"] = render_pyscf_profile_editor("Profile: pyscf", pyscf_profile, prefix=pyscf_widget_prefix(pyscf_prefix))
        st.divider()
        config["pyscf_high"] = render_pyscf_profile_editor("Profile: pyscf_high", pyscf_high_profile, prefix=pyscf_widget_prefix(pyscf_high_prefix))

        with st.expander("Advanced JSON preview", expanded=False):
            st.code(json.dumps(config, ensure_ascii=False, indent=2), language="json")

        if is_colab_only_mode():
            st.caption(t("PySCF basis, XC and solvent availability will be checked by the Colab worker."))
        actions = st.columns(3)
        save_pressed = actions[0].button(t(':material/save: Save config'), type="primary", width="stretch")
        reset_pressed = actions[1].button(t(':material/restart_alt: Restore defaults'), width="stretch")
        reload_pressed = actions[2].button(t(':material/refresh: Reload session values'), width="stretch")

    if save_pressed:
        validation_errors, validation_warnings = split_issues(validate_pyscf_config_for_save(config, structural_only=is_colab_only_mode()))
        if validation_errors:
            for message in validation_errors:
                st.error(message)
        else:
            for message in validation_warnings:
                st.warning(message, icon=":material/warning:")
            updated = dict(session)
            updated["pyscf_config"] = config
            save_session(updated)
            st.success(t('Session PySCF settings saved.'))
            st.rerun()
    if reset_pressed:
        updated = dict(session)
        updated["pyscf_config"] = default_pyscf_config()
        save_session(updated)
        clear_pyscf_profile_state(f"{session['session_id']}_pyscf")
        clear_pyscf_profile_state(f"{session['session_id']}_pyscf_high")
        st.success(t('PySCF settings for this session were restored to defaults.'))
        st.rerun()
    if reload_pressed:
        clear_pyscf_profile_state(f"{session['session_id']}_pyscf")
        clear_pyscf_profile_state(f"{session['session_id']}_pyscf_high")
        st.rerun()


def render_job_submission(session: dict) -> None:
    session_id = session["session_id"]
    sample_cases = list_sample_cases()
    existing_inputs = list_existing_inputs(session_id)
    existing_result_files = list_session_files(session_id, TABLE_EXTENSIONS)
    path_state_keys = path_submit_state_keys(session_id)
    path_was_initialized = path_state_keys["preset"] in st.session_state
    path_reset_applied = bool(st.session_state.pop(submit_reset_pending_key(session_id, PATH_SUBMIT_SECTION), False))
    path_defaults = apply_submit_defaults(
        session,
        PATH_SUBMIT_SECTION,
        PATH_SUBMIT_DEFAULTS,
        path_state_keys,
        force=path_reset_applied,
    )
    if path_reset_applied:
        st.session_state[f"{session_id}_from_ts"] = path_defaults["preset"] == "IRC"
        for key in list(st.session_state.keys()):
            if key.startswith(f"{session_id}_additional_primary_") or key in {
                f"{session_id}_extra_orbmol_version", f"{session_id}_extra_tauri_size", f"{session_id}_extra_upet_size"
            }:
                st.session_state.pop(key, None)
    if path_reset_applied or not path_was_initialized:
        sync_submit_default_trackers(session_id, str(path_defaults["preset"]))

    if path_reset_applied:
        st.success(t('Restored the session default settings.'))

    workflow_key = f"{session_id}_preset"
    source_key = f"{session_id}_source_mode"
    path_prefix = f"{session_id}_path"
    refine_input_key = f"{session_id}_refine_input_on"
    pick_optpoints_key = f"{session_id}_pick_optpoints"
    save_fig_key = f"{session_id}_savefig"
    st.session_state.setdefault(f"{path_prefix}_init_path_method", "DMF")

    reactant_file = product_file = input_file = result_file = None
    sample_case = None
    existing_input = existing_result = None

    # Top row: 1. Preset & Steps (left) | 2. Input files (right)
    # Bottom row: Module Settings (left) | 3. Method Settings + Parameters/Output Form (right)
    top_left, top_right = st.columns([1.0, 1.12], gap="medium")
    bottom_left, bottom_right = st.columns([1.0, 1.12], gap="medium")

    # ======================== TOP LEFT: 1. Preset & Steps ========================
    with top_left:
        with st.container(border=True):
            st.markdown("**1. Preset & Steps**")
            preset = st.selectbox(
                "Preset", list(WORKFLOW_LABELS), key=workflow_key,
                on_change=guard_change, args=(session_id, workflow_key, st.session_state[workflow_key]),
                format_func=lambda value: WORKFLOW_DISPLAY_LABELS.get(value, value),
            )
            mode = WORKFLOW_LABELS[preset]["input_mode"]
            sync_workflow_dependent_state(session_id, preset)

            if st.session_state.get(f"{session_id}_followup"):
                st.caption(t("Check the selected steps below."))
            else:
                st.caption(t(WORKFLOW_LABELS[preset]["help"]))

            sync_workflow_step_state(session_id, preset, mode)
            step_keys = {name: workflow_step_key(session_id, name) for name in WORKFLOW_STEP_FIELDS}

            if preset == "Figure refresh only":
                do_path = do_ts = do_irc = do_vib = do_refine = False
                st.info(
                    t('Figure refresh only redraws plots from an existing trajectory and CSV. Calculation stages are not run.'),
                    icon=":material/info:",
                )
            else:
                step_cols = st.columns(5)
                do_path = step_cols[0].checkbox(
                    WORKFLOW_STEP_FIELDS["initial_path"],
                    key=step_keys["initial_path"],
                    disabled=mode != "reactant_product",
                )
                do_ts = step_cols[1].checkbox(
                    WORKFLOW_STEP_FIELDS["ts_opt"],
                    key=step_keys["ts_opt"],
                )
                do_irc = step_cols[2].checkbox(
                    WORKFLOW_STEP_FIELDS["irc"],
                    key=step_keys["irc"],
                )
                do_vib = step_cols[3].checkbox(
                    WORKFLOW_STEP_FIELDS["vib"],
                    key=step_keys["vib"],
                )
                do_refine = step_cols[4].checkbox(
                    WORKFLOW_STEP_FIELDS["refine"],
                    key=step_keys["refine"],
                )
                if mode != "reactant_product":
                    do_path = False

            current_init_method = str(st.session_state.get(f"{path_prefix}_init_path_method", "DMF")).upper()
            if refine_input_key not in st.session_state:
                st.session_state[refine_input_key] = mode == "reactant_product" and current_init_method != "SCAN"
            refine_input_applicable = (
                mode == "reactant_product"
                and bool(do_path)
                and current_init_method in {"DMF", "NEB"}
            )
            if not refine_input_applicable:
                st.session_state[refine_input_key] = False

            opt_step_cols = st.columns(2)
            refine_input_on = opt_step_cols[0].checkbox(
                t('Optimize initial structures'),
                key=refine_input_key,
                disabled=not refine_input_applicable,
            )
            pick_optpoints_on = opt_step_cols[1].checkbox(
                t('Extract optimized points (optpoints)'),
                key=pick_optpoints_key,
                **widget_default_kwargs(pick_optpoints_key, value=True),
            )

            from_ts = False
            if mode == "single_input":
                from_ts = st.checkbox(
                    t("Allow IRC without TS optimization for one supplied TS"),
                    key=f"{session_id}_from_ts",
                    **widget_default_kwargs(f"{session_id}_from_ts", value=False),
                )

    # ======================== TOP RIGHT: 2. Input files ========================
    with top_right:
        source_options = [t('Upload new files')]
        if mode != "single_input_with_result":
            source_options.append(t("Paste XYZ"))
        draft = st.session_state.get(f"{session_id}_followup")
        if draft and not draft["cat"]:
            source_options.append(t("Follow-up"))
        else:
            draft = None
        if mode == "reactant_product" and sample_cases:
            source_options.append(t('Use built-in sample'))
        elif mode != "reactant_product" and existing_inputs:
            source_options.append(t('Use existing session file'))

        current_source = st.session_state.get(source_key)
        if current_source not in source_options:
            st.session_state[source_key] = source_options[0]

        with st.container(border=True):
            st.markdown("**2. Input files**")
            if hasattr(st, "segmented_control"):
                source_mode = st.segmented_control(
                    "Input source",
                    source_options,
                    key=source_key,
                    label_visibility="collapsed",
                    on_change=guard_change,
                    args=(session_id, source_key, st.session_state[source_key]),
                )
            else:
                source_mode = st.radio(
                    "Input source",
                    source_options,
                    key=source_key,
                    horizontal=True,
                    label_visibility="collapsed",
                    on_change=guard_change,
                    args=(session_id, source_key, st.session_state[source_key]),
                )

            if source_mode != t("Follow-up"):
                draft = None

            if source_mode == t("Follow-up"):
                draft, inputs = show_snapshot(draft)
                if mode == "reactant_product":
                    reactant_file = inputs[0] if len(inputs) >= 1 else None
                    product_file = inputs[1] if len(inputs) >= 2 else None
                else:
                    input_file = inputs[0] if inputs else None
            elif source_mode == t("Paste XYZ"):
                st.caption(t("Include the atom count and a comment line (which may be empty)."))
                if mode == "reactant_product":
                    cols = st.columns(2)
                    with cols[0]:
                        reactant_file = xyz_input(session_id, "reactant.xyz")
                    with cols[1]:
                        product_file = xyz_input(
                            session_id,
                            "product.xyz",
                            disabled=current_init_method == "SCAN",
                        )
                else:
                    input_file = xyz_input(session_id, "input.xyz")
            elif source_mode == t('Upload new files'):
                if mode == "reactant_product":
                    is_scan = current_init_method == "SCAN"
                    cols = st.columns(2)
                    reactant_file = cols[0].file_uploader("Reactant XYZ (Initial XYZ)", type=["xyz"], key=f"{session_id}_reactant")
                    product_file = cols[1].file_uploader("Product XYZ", type=["xyz"], key=f"{session_id}_product", disabled=is_scan)
                elif mode == "single_input":
                    input_file = st.file_uploader(t('Input `.traj` or `.xyz`'), type=["traj", "xyz"], key=f"{session_id}_input")
                else:
                    st.caption(t('Figure refresh requires both a trajectory file and the CSV to redraw.'))
                    cols = st.columns(2)
                    input_file = cols[0].file_uploader(t('Input `.traj` or `.xyz`'), type=["traj", "xyz"], key=f"{session_id}_fig_input")
                    result_file = cols[1].file_uploader(t('Existing result CSV'), type=["csv"], key=f"{session_id}_fig_csv")
            else:
                if mode == "reactant_product":
                    sample_case = st.selectbox("Sample case", sample_cases, key=f"{session_id}_sample")
                    if sample_case:
                        ref_path = SAMPLE_INPUT_ROOT / sample_case / "sample_reference.json"
                        if ref_path.exists():
                            ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
                            label = ref_data.get("display_name") or ref_data.get("reaction_label") or sample_case
                            ref_bits = []
                            if "formula" in ref_data:
                                ref_bits.append(f"`{ref_data['formula']}`")
                            if "charge" in ref_data:
                                ref_bits.append(f"Q={ref_data['charge']}")
                            if "multiplicity" in ref_data:
                                ref_bits.append(f"M={ref_data['multiplicity']}")
                            if "difficulty" in ref_data:
                                ref_bits.append(str(ref_data["difficulty"]))
                            if "recommended_initial_path_methods" in ref_data:
                                ref_bits.append("/".join(ref_data["recommended_initial_path_methods"]))
                            if ref_bits:
                                st.caption(" · ".join(ref_bits) + (f" — {ref_data['ui_note']}" if ref_data.get("ui_note") else ""))

                            with st.expander(f"Sample details: {label}", expanded=False, icon=":material/info:"):
                                if ref_data.get("description"):
                                    st.write(ref_data["description"])
                                status_bits = []
                                if ref_data.get("curation_status"):
                                    status_bits.append(f"Curation: `{ref_data['curation_status']}`")
                                if ref_data.get("reference_value_status"):
                                    status_bits.append(f"Reference: `{ref_data['reference_value_status']}`")
                                if status_bits:
                                    st.caption(" | ".join(status_bits))
                                if ref_data.get("recommended_use"):
                                    st.caption(ref_data["recommended_use"])
                                suggested_scan = ref_data.get("suggested_scan") or {}
                                indices_1_based = suggested_scan.get("atom_indices_1_based")
                                if indices_1_based:
                                    indices_0_based = [int(index) - 1 for index in indices_1_based]
                                    coordinate = suggested_scan.get("coordinate", "scan")
                                    st.caption(
                                        "Suggested SCAN: "
                                        f"`{coordinate}` with atom indices "
                                        f"`{','.join(map(str, indices_0_based))}` "
                                        "(0-based; converted from JSON 1-based indices)."
                                    )
                                if "notes" in ref_data:
                                    for note in ref_data["notes"]:
                                        st.write(f"- {note}")
                                if ref_data.get("reference_values"):
                                    df_ref = pd.DataFrame(ref_data["reference_values"])
                                    cols_to_show = [c for c in ["quantity", "value", "unit", "method"] if c in df_ref.columns]
                                    st.dataframe(df_ref[cols_to_show], hide_index=True)
                elif mode == "single_input":
                    labels = [f"{path.relative_to(session_dir(session_id))} ({file_size_label(path)})" for path in existing_inputs]
                    if labels:
                        existing_choice = st.selectbox(t('Use existing session file'), labels, key=f"{session_id}_existing")
                        existing_input = existing_inputs[labels.index(existing_choice)]
                    else:
                        st.caption(t('This session does not have any existing `.traj` or `.xyz` files yet.'))
                else:
                    st.caption(t('Figure refresh requires both a trajectory file and the CSV to redraw.'))
                    cols = st.columns(2)
                    input_labels = [f"{path.relative_to(session_dir(session_id))} ({file_size_label(path)})" for path in existing_inputs]
                    result_labels = [f"{path.relative_to(session_dir(session_id))} ({file_size_label(path)})" for path in existing_result_files]
                    if input_labels:
                        existing_input_choice = cols[0].selectbox(t('Existing trajectory / XYZ'), input_labels, key=f"{session_id}_fig_existing_input")
                        existing_input = existing_inputs[input_labels.index(existing_input_choice)]
                    else:
                        cols[0].caption(t('This session does not have any existing `.traj` or `.xyz` files yet.'))
                    if result_labels:
                        existing_result_choice = cols[1].selectbox(t('Existing result CSV'), result_labels, key=f"{session_id}_fig_existing_csv")
                        existing_result = existing_result_files[result_labels.index(existing_result_choice)]
                    else:
                        cols[1].caption(t('This session does not have any existing `.csv` files yet.'))

    # ======================== BOTTOM LEFT: Module Settings (Initial path + Optimization/IRC) ========================
    with bottom_left:
        with st.container(border=True):
            st.markdown(t("**Module Settings**"))
            init_path_method = render_initial_path_live_controls(
                path_prefix, refine_input_key=refine_input_key
            )
            mf_scan_requested = (
                init_path_method == "SCAN"
                and bool(st.session_state.get(f"{path_prefix}_scan_mf_on", False))
            )

            preview_scan_indices: list[int] = []
            preview_scan_error: str | None = None
            if mode == "reactant_product":
                try:
                    preview_scan_indices = parse_int_list(str(st.session_state.get(f"{path_prefix}_scan_indices_text", "0,1")))
                except ValueError:
                    preview_scan_error = t('SCAN indices could not be read as an integer list.')
            preview_scan_value, source_scan_error = current_scan_coordinate_from_source(
                source_mode=str(source_mode),
                mode=str(mode),
                sample_case=sample_case,
                reactant_file=reactant_file,
                scan_type=str(st.session_state.get(f"{path_prefix}_scan_type", "bond")),
                scan_indices=preview_scan_indices,
            )
            initial_path_values = render_initial_path_selected_settings(
                path_prefix,
                init_path_method,
                current_scan_value=preview_scan_value,
                current_scan_error=preview_scan_error or source_scan_error,
                inline=True,
            )
            st.divider()
            module_settings = render_module_settings(
                path_prefix,
                include_initial_path_method=True,
                inline=True,
                include_refine_method=False,
            )
            module_settings.update(initial_path_values)
            mf_scan_active = (
                str(module_settings["init_path_method"]).upper() == "SCAN"
                and bool(module_settings.get("scan_mf_on", False))
            )

    if mode == "reactant_product" and st.session_state.get(f"{path_prefix}_init_path_method") == "SCAN":
        product_file = None
        if draft:
            draft = {**draft, "sources": draft["sources"][:1]}

    # ======================== BOTTOM RIGHT: 3. Method Settings + Parameters/Output Form ========================
    with bottom_right:
        with st.container(border=True):
            st.markdown("**3. Method Settings**")
            method, orbmol_version, alpb_solvent, tblite_enabled = render_method_live_controls(
                session_id,
                mf_scan_on=mf_scan_requested,
                bordered=False,
            )

            # TBLite settings live inside 3. Method Settings when ALPB is active
            tblite_key = f"{session_id}_tblite"
            tblite_accuracy_key = f"{session_id}_tblite_accuracy"
            if tblite_enabled:
                tb_cols = st.columns(2, vertical_alignment="bottom")
                tblite_method = tb_cols[0].selectbox("TBLITE method", ["hybrid", "GFN2-xTB", "GFN1-xTB"], key=tblite_key)
                tblite_accuracy = tb_cols[1].number_input(
                    "TBLITE accuracy",
                    min_value=0.0001,
                    step=0.001,
                    format="%.4f",
                    key=tblite_accuracy_key,
                    **widget_default_kwargs(tblite_accuracy_key, value=DEFAULT_TBLITE_ACCURACY),
                )
            else:
                tblite_method = str(st.session_state.get(tblite_key, "hybrid"))
                tblite_accuracy = float(st.session_state.get(tblite_accuracy_key, DEFAULT_TBLITE_ACCURACY))

            additional_methods = []
            extra_orbmol_version, extra_tauri_size, extra_upet_size = "v2", "l", "s"
            if mode == "reactant_product" and not mf_scan_requested and method in MLIP_METHODS:
                extra_key = f"{session_id}_additional_primary_{method}"
                additional_methods = st.multiselect(
                    "Additional Primary methods (independent jobs)",
                    [m for m in MLIP_METHODS if m != method], key=extra_key,
                    help="Same structures and workflow settings; a separate queue job for each selected method. Additional methods are vacuum-only.")
                if additional_methods:
                    variant_cols = st.columns(len(additional_methods), vertical_alignment="bottom")
                    for col, extra in zip(variant_cols, additional_methods):
                        if extra == "orbmol":
                            extra_orbmol_version = col.selectbox("Additional OrbMol version", ORBMOL_VERSION_OPTIONS, key=f"{session_id}_extra_orbmol_version")
                        elif extra == "so3lr-tauri":
                            extra_tauri_size = col.selectbox("Additional Tauri size", list(TAURI_SIZES), index=2, key=f"{session_id}_extra_tauri_size", format_func=str.upper)
                        elif extra == "upet-omol":
                            extra_upet_size = col.selectbox("Additional PET-OMol size", list(UPET_SIZES), key=f"{session_id}_extra_upet_size", format_func=str.upper)
                        elif extra == "hyff-mol-pro":
                            col.caption(t("HyFF-Mol-Pro v1.5 · vacuum · FP32"))
                    st.caption(f"{1 + len(additional_methods)} independent Primary jobs. Each job can include DFT refinement and a reserved cross-backend evaluation.")

            # Refine method at the bottom of 3. Method Settings
            module_settings["refine_calc_type"] = render_refine_method_control(path_prefix)

        # --- Parameters & Output Settings Form ---
        with st.form(f"new_job_{session_id}", border=True):
            st.markdown("**4. Calculation Parameters**")
            param_cols = st.columns(3, vertical_alignment="bottom")
            charge_key = f"{session_id}_charge"
            mult_key = f"{session_id}_mult"
            temp_key = f"{session_id}_temp"
            charge = param_cols[0].number_input("Charge", step=1, key=charge_key, **widget_default_kwargs(charge_key, value=0))
            mult = param_cols[1].number_input("Multiplicity", min_value=1, step=1, key=mult_key, **widget_default_kwargs(mult_key, value=1))
            temp = param_cols[2].number_input("Temperature [K]", key=temp_key, **widget_default_kwargs(temp_key, value=298.15))

            st.markdown("**5. Output Settings**")
            output_cols = st.columns([1.0, 1.8], vertical_alignment="bottom")
            with output_cols[0]:
                result_key = f"{session_id}_res"
                result_name = Path(st.text_input("result CSV name", key=result_key, **widget_default_kwargs(result_key, value="result.csv"))).name
            with output_cols[1]:
                note = st.text_input("job note", key=f"{session_id}_note")

            tauri_prefix = session_id
            tauri_size = str(st.session_state.get(f"{tauri_prefix}_tauri_size", DEFAULT_TAURI_SIZE))
            upet_size = str(st.session_state.get(f"{tauri_prefix}_upet_size", DEFAULT_UPET_SIZE))
            aux_key = f"{tauri_prefix}_tauri_export_aux"
            out_flags = st.columns([0.85, 1.65])
            save_fig_on = out_flags[0].checkbox(
                t('Save figures'),
                key=save_fig_key,
                **widget_default_kwargs(save_fig_key, value=True),
            )
            tauri_export_aux = out_flags[1].checkbox(
                t("Export Tauri observables (selected trajectories, extxyz + CSV)"),
                key=aux_key,
                disabled=method != "so3lr-tauri" and "so3lr-tauri" not in additional_methods,
                **widget_default_kwargs(aux_key, value=True),
            )

            cross_worker_mode = independent_workers()
            cross_backend_eligible = (method in MLIP_METHODS or method in {"pyscf", "pyscf_high"}) if cross_worker_mode else method == "orbmol"
            cross_backend_eligible = cross_backend_eligible and not mf_scan_active and preset != "Figure refresh only"

            with st.container(horizontal=True):
                population_settings = render_population_output_settings(session_id, use_popover=True)
                cross_backend_settings = render_cross_backend_settings(
                    session_id,
                    eligible=cross_backend_eligible,
                    cross_worker=cross_worker_mode,
                    use_popover=True,
                )

            with st.container(horizontal=True, horizontal_alignment="right"):
                reset_defaults_pressed = st.form_submit_button(t('Reset'), icon=":material/restart_alt:")
                save_defaults_pressed = st.form_submit_button(t('Set as session default'), icon=":material/save:")
                preview_pressed = st.form_submit_button(t('Preview steps'), icon=":material/account_tree:")
                submitted = queue_button(st.form_submit_button, t('Add job to queue'), session_id + '_path', type="primary", icon=":material/queue:")

    if reset_defaults_pressed:
        request_reset(session_id, submit_reset_pending_key(session_id, PATH_SUBMIT_SECTION),
                      preset, path_defaults["preset"])
        st.rerun()

    if save_defaults_pressed:
        try:
            population_config_overrides(population_settings)
            cross_backend_config_overrides(cross_backend_settings)
        except ValueError as exc:
            st.error(str(exc))
            return
        save_submit_defaults(
            session,
            PATH_SUBMIT_SECTION,
            {
                "preset": preset,
                **module_settings,
                "method": st.session_state.get(f"{session_id}_method", DEFAULT_METHOD),
                "custom": st.session_state.get(f"{session_id}_custom", method),
                "orbmol_version": orbmol_version,
                "tauri_size": tauri_size,
                "upet_size": upet_size,
                "tauri_export_aux": bool(tauri_export_aux),
                "alpb_solvent": st.session_state.get(f"{session_id}_alpb_solvent", alpb_solvent),
                "tblite": tblite_method,
                "tblite_accuracy": tblite_accuracy,
                **{f"workflow_step_{name}": bool(st.session_state.get(key)) for name, key in step_keys.items()},
                "charge": int(charge),
                "mult": int(mult),
                "temp": float(temp),
                "result_name": result_name,
                **population_settings,
                **cross_backend_defaults_for_save(
                    cross_backend_settings,
                    session_submit_defaults(session, PATH_SUBMIT_SECTION),
                    eligible=cross_backend_eligible,
                ),
                "refine_input_on": bool(refine_input_on),
                "pick_optpoints_on": bool(pick_optpoints_on),
                "save_fig_on": bool(save_fig_on),
            },
        )
        st.success(t('Saved these settings as the session defaults.'))
        st.rerun()

    if preview_pressed:
        render_workflow_preview_dialog(
            preset=preset,
            mode=mode,
            source_mode=source_mode,
            init_path_method=str(module_settings["init_path_method"]),
            do_path=bool(do_path),
            do_ts=bool(do_ts),
            do_irc=bool(do_irc),
            do_vib=bool(do_vib),
            do_refine=bool(do_refine),
            refine_input_on=bool(refine_input_on),
            pick_optpoints_on=bool(pick_optpoints_on),
            save_fig_on=bool(save_fig_on),
            scan_mf_on=bool(mf_scan_active),
            scan_mf_interval=int(module_settings.get("scan_mf_interval", 2)),
            scan_mf_steps=(
                int(scan_preview_details(module_settings, preview_scan_value)["steps"])
                if scan_preview_details(module_settings, preview_scan_value)["steps"] is not None
                else None
            ),
            orbmol_version=str(orbmol_version),
            alpb_solvent=str(alpb_solvent),
            population_settings=population_settings,
            cross_backend_settings=cross_backend_settings,
        )
        return

    if not submitted:
        return

    submit_path(
        session=session, method=method, orbmol_version=orbmol_version, tauri_size=tauri_size,
        upet_size=upet_size, tauri_export_aux=tauri_export_aux, alpb_solvent=alpb_solvent, tblite_method=tblite_method,
        tblite_accuracy=tblite_accuracy, charge=charge, mult=mult, temp=temp,
        result_name=result_name, note=note, population_settings=population_settings, cross_backend_settings=cross_backend_settings,
        module_settings=module_settings, save_fig_on=save_fig_on, do_vib=do_vib, do_refine=do_refine,
        source_mode=source_mode, draft=draft, preset=preset, mode=mode,
        do_path=do_path, do_ts=do_ts, do_irc=do_irc, from_ts=from_ts,
        refine_input_on=refine_input_on, pick_optpoints_on=pick_optpoints_on, reactant_file=reactant_file, product_file=product_file,
        input_file=input_file, result_file=result_file, sample_case=sample_case, existing_input=existing_input,
        existing_result=existing_result, additional_methods=additional_methods, extra_orbmol_version=extra_orbmol_version, extra_tauri_size=extra_tauri_size,
        extra_upet_size=extra_upet_size,
    )


def submit_path(*,
        session, method, orbmol_version, tauri_size,
        upet_size, tauri_export_aux, alpb_solvent, tblite_method,
        tblite_accuracy, charge, mult, temp,
        result_name, note, population_settings, cross_backend_settings,
        module_settings, save_fig_on, do_vib, do_refine,
        source_mode, draft, preset, mode,
        do_path, do_ts, do_irc, from_ts,
        refine_input_on, pick_optpoints_on, reactant_file, product_file,
        input_file, result_file, sample_case, existing_input,
        existing_result, additional_methods, extra_orbmol_version, extra_tauri_size,
        extra_upet_size,
):
    session_id = session["session_id"]
    owner_label = session.get("owner_label", "anonymous")
    cross_worker_mode = independent_workers()
    profile = (draft or {}).get("pyscf_config") or session.get("pyscf_config") or default_pyscf_config()
    use_files = source_mode in (t("Upload new files"), t("Paste XYZ"), t("Follow-up"))
    mf_scan_active = module_settings["init_path_method"] == "SCAN" and bool(module_settings.get("scan_mf_on"))
    errors: list[str] = []
    try:
        population_overrides = population_config_overrides(population_settings)
        cross_backend_overrides = cross_backend_config_overrides(cross_backend_settings)
    except ValueError as exc:
        population_overrides = {}
        cross_backend_overrides = {}
        errors.append(str(exc))
    if not method:
        errors.append(t('Method is required.'))
    if not result_name.endswith(".csv"):
        errors.append(t('Result CSV name must end with `.csv`.'))
    effective_method = (
        "pyscf"
        if mf_scan_active
        else "orbmol+alpb" if method == "orbmol" and alpb_solvent != "None" else method
    )
    specs = primary_specs(method, additional_methods, orbmol_version=orbmol_version,
        tauri_size=tauri_size, upet_size=upet_size, alpb_solvent=alpb_solvent,
        extra_orbmol_version=extra_orbmol_version, extra_tauri_size=extra_tauri_size, extra_upet_size=extra_upet_size)
    if mf_scan_active:
        specs = [(effective_method, specs[0][1])]
    if additional_methods and (not do_path or (not cross_worker_mode and (do_refine or selected_cross_backend_models(cross_backend_settings)))):
        errors.append("Multiple Primary methods require Initial Path; additional evaluation requires container execution.")
    for candidate, overrides in specs:
        try:
            if candidate == "so3lr-tauri":
                validate_tauri_job({**overrides, "TAURI_EXPORT_AUX": bool(tauri_export_aux)}, refine=bool(do_refine and not cross_worker_mode))
            if candidate == "hyff-mol-pro":
                inline = do_refine and (not cross_worker_mode or module_settings["refine_calc_type"] not in {"pyscf", "pyscf_high"})
                validate_hyff_job({**overrides, **cross_backend_overrides}, refine=inline)
            if candidate == "upet-omol":
                validate_upet_job({**overrides, "MULT": int(mult), **cross_backend_overrides}, charge=int(charge), refine=bool(do_refine and not cross_worker_mode))
        except ValueError as exc:
            errors.append(str(exc))
    if effective_method == "so3lr-tauri":
        try:
            validate_tauri_job({"TAURI_SIZE": tauri_size, "TAURI_EXPORT_AUX": bool(tauri_export_aux)}, refine=bool(do_refine and not cross_worker_mode))
        except ValueError as exc:
            errors.append(str(exc))
    if alpb_solvent != "None" and method != "orbmol" and not mf_scan_active:
        errors.append("Add ALPB solvent is only available when Method is 'orbmol'. Select 'None' or choose 'orbmol'.")
    if selected_cross_backend_models(cross_backend_settings):
        if not cross_worker_mode and (method != "orbmol" or mf_scan_active or preset == "Figure refresh only"):
            errors.append("PET-OMol cross-check requires a regular OrbMol Primary Delta E series.")
        if cross_worker_mode and str(cross_backend_settings.get("cross_model", "")).startswith("pet-omol-") and (int(charge) != 0 or int(mult) != 1):
            errors.append("PET-OMol evaluation is limited to neutral singlets.")
    try:
        scan_indices = parse_int_list(str(module_settings["scan_indices_text"]))
    except ValueError:
        errors.append(t('Specify SCAN indices as a comma-separated list of integers.'))
        scan_indices = []
    if module_settings["init_path_method"] == "SCAN" and scan_indices:
        scan_spec = scan_type_spec(str(module_settings["scan_type"]))
        expected_count = int(scan_spec["count"])
        if len(scan_indices) != expected_count:
            errors.append(tf(
                "{scan_type} SCAN requires {expected_count} atom indices.",
                scan_type=module_settings["scan_type"],
                expected_count=expected_count,
            ))
    current_scan_value, current_scan_error = current_scan_coordinate_from_source(
        source_mode=str(source_mode),
        mode=str(mode),
        sample_case=sample_case,
        reactant_file=reactant_file,
        scan_type=str(module_settings["scan_type"]),
        scan_indices=scan_indices,
    )
    resolved_scan_settings, scan_resolution_errors, scan_resolution_notes = resolve_scan_settings(module_settings, current_scan_value)
    if module_settings["init_path_method"] == "SCAN":
        if current_scan_error and str(module_settings.get("scan_range_mode")) in {"relative_forward", "relative_window"}:
            errors.append(tf(
                "Could not read the current SCAN value: {error}",
                error=current_scan_error,
            ))
        errors.extend(scan_resolution_errors)
    try:
        fixed_atoms = parse_int_list(str(module_settings["fixed_atoms_text"]))
    except ValueError:
        errors.append(t('Specify fixed atoms as a comma-separated list of integers.'))
        fixed_atoms = []
    if not any([do_path, do_ts, do_irc, do_vib, do_refine]) and preset != "Figure refresh only":
        errors.append(t('Select at least one workflow step.'))
    if do_irc and not do_ts and not (from_ts and mode == "single_input"):
        errors.append(t("Select TS Opt or explicitly supply one optimized TS for IRC."))
    is_scan = module_settings["init_path_method"] == "SCAN"
    if mode == "reactant_product":
        if not do_path:
            errors.append(t('Enable Initial Path for reactant/product workflows.'))
        if use_files:
            if reactant_file is None:
                errors.append(t('Reactant file (Initial XYZ) is required.'))
            elif product_file is None and not is_scan:
                errors.append(t('Product file upload is required except in SCAN mode.'))
        else:
            reactant_path, product_path = sample_case_files(sample_case or "")
            if reactant_path is None or (product_path is None and not is_scan):
                errors.append(t('The selected sample case is incomplete.'))
    elif mode == "single_input":
        if use_files and input_file is None:
            errors.append(t('An input trajectory or XYZ file is required.'))
        if source_mode == t('Use existing session file') and existing_input is None:
            errors.append(t('Select an existing `.traj` or `.xyz` file from this session.'))
    else:
        if use_files:
            if input_file is None:
                errors.append(t('An input trajectory or XYZ file is required.'))
            if result_file is None:
                errors.append(t('Figure refresh requires an existing result CSV.'))
        else:
            if existing_input is None:
                errors.append(t('Select an existing `.traj` or `.xyz` file from this session.'))
            if existing_result is None:
                errors.append(t('Select an existing `.csv` file from this session.'))

    validation_warnings: list[str] = []
    validation_config = {
        "CALC_TYPE": effective_method,
        "REFINE_ENERGY_ON": bool(do_refine),
        "REFINE_CALC_TYPE": str(module_settings["refine_calc_type"]),
        "SCAN_MF_ON": bool(mf_scan_active),
        "SCAN_MF_MLIP_CALC_TYPE": (
            "orbmol+alpb" if mf_scan_active and alpb_solvent != "None" else "orbmol"
        ),
        "ALPB_SOLVENT": str(alpb_solvent),
    }
    _, solvent_warnings = split_issues(
        validate_mixed_level_solvation(validation_config, profile)
    )
    validation_warnings.extend(solvent_warnings)
    if mode == "reactant_product" and do_path:
        _, dmf_constraint_warnings = split_issues(
            validate_dmf_constraint_fallback(module_settings["init_path_method"], fixed_atoms)
        )
        validation_warnings.extend(dmf_constraint_warnings)

    representative_atoms = None
    if not errors and preset != "Figure refresh only":
        try:
            if mode == "reactant_product":
                if use_files:
                    if source_mode == t("Paste XYZ"):
                        require_one_frame(reactant_file, "Reactant")
                        if product_file is not None:
                            require_one_frame(product_file, "Product")
                    reactant_atoms = read_structure_bytes_strict(
                        reactant_file.getvalue(), suffix=".xyz", label="Reactant XYZ"
                    )
                    product_atoms = (
                        read_structure_bytes_strict(
                            product_file.getvalue(), suffix=".xyz", label="Product XYZ"
                        )
                        if product_file is not None
                        else None
                    )
                else:
                    reactant_source, product_source = sample_case_files(sample_case or "")
                    reactant_atoms = read_structure_file_strict(reactant_source, label="Reactant XYZ")
                    product_atoms = (
                        read_structure_file_strict(product_source, label="Product XYZ")
                        if product_source is not None
                        else None
                    )
                representative_atoms = reactant_atoms
                pair_issues = validate_endpoint_pair(reactant_atoms, product_atoms) if product_atoms is not None else []
                pair_errors, pair_warnings = split_issues(pair_issues)
                errors.extend(pair_errors)
                validation_warnings.extend(pair_warnings)
                charge_errors, charge_warnings = split_issues(
                    validate_charge_spin(reactant_atoms, int(charge), int(mult), label="Reactant")
                )
                errors.extend(charge_errors)
                validation_warnings.extend(charge_warnings)
                constraint_scan_indices = (
                    scan_indices if module_settings["init_path_method"] == "SCAN" else []
                )
                scan_errors, scan_warnings = split_issues(
                    validate_scan_constraints(constraint_scan_indices, fixed_atoms, len(reactant_atoms))
                )
                errors.extend(scan_errors)
                validation_warnings.extend(scan_warnings)
            elif mode == "single_input":
                if from_ts and do_irc and not do_ts:
                    require_one_frame(input_file if use_files else existing_input, "TS")
                if use_files:
                    suffix = Path(input_file.name).suffix or ".xyz"
                    representative_atoms = read_structure_bytes_strict(
                        input_file.getvalue(), suffix=suffix, label="Input structure"
                    )
                else:
                    representative_atoms = read_structure_file_strict(existing_input, label="Input structure")
                charge_errors, charge_warnings = split_issues(
                    validate_charge_spin(representative_atoms, int(charge), int(mult), label="Input structure")
                )
                errors.extend(charge_errors)
                validation_warnings.extend(charge_warnings)
                fixed_errors, fixed_warnings = split_issues(
                    validate_scan_constraints([], fixed_atoms, len(representative_atoms))
                )
                errors.extend(fixed_errors)
                validation_warnings.extend(fixed_warnings)

        except Exception as exc:
            errors.append(f"Input validation failed: {exc}")

    if is_colab_mode():
        for candidate_method, candidate_overrides in specs:
            try:
                validate_colab_method(
                    candidate_method,
                    {**validation_config, **candidate_overrides, **cross_backend_overrides},
                )
            except ValueError as exc:
                errors.append(str(exc))
    if do_vib and fixed_atoms:
        validation_warnings.append(t("Fixed atoms are excluded from displacements. Free-molecule thermochemistry will be skipped."))
    if errors:
        for message in errors:
            st.error(message)
        return
    for message in validation_warnings:
        st.warning(message, icon=":material/warning:")
    for message in scan_resolution_notes:
        st.info(message, icon=":material/info:")

    storage_status = storage_admission_status()
    if not storage_status["allowed"]:
        st.error(
            "New job submission is blocked by storage protection: "
            f"{storage_status['reason']}"
        )
        return

    staged_jobs = []
    created_jobs = []
    try:
        for candidate_method, candidate_overrides in specs:
            job = create_job(session_id=session_id, owner_label=owner_label, workflow=preset)
            created_jobs.append(job)
            job["charge"] = int(charge)
            job["method"] = candidate_method
            job["result_name"] = result_name
            job["notes"] = note
            job["script_name"] = workflow_script_name(preset)
    
            job["workflow_steps"] = {
                "initial_path": do_path,
                "ts_opt": do_ts,
                "irc": do_irc,
                "vib": do_vib,
                "refine": do_refine
            }
            job["temperature"] = float(temp)
            job["mult"] = int(mult)
            job["tblite_method"] = tblite_method
            job["config_overrides"] = {
                "ORBMOL_VERSION": str(orbmol_version),
                "TAURI_SIZE": tauri_size,
                "UPET_SIZE": upet_size,
                "TAURI_RELEASE": "2606",
                "TAURI_LR_CUTOFF": 100.0,
                "TAURI_EXPORT_AUX": bool(tauri_export_aux),
                "ALPB_SOLVENT": str(alpb_solvent),
                "TBLITE_ACCURACY": float(tblite_accuracy),
                "INIT_PATH_METHOD": module_settings["init_path_method"],
                "REFINE_INPUT_ON": bool(refine_input_on),
                "PICK_OPTPOINTS_ON": bool(pick_optpoints_on),
                "SAVE_FIG_ON": bool(save_fig_on),
                "MULT": int(mult),
                "NMOVE": int(module_settings["nmove"]),
                "UPDATE_TEVAL": bool(module_settings["update_teval"]),
                "DMF_CONVERGENCE": str(module_settings["dmf_convergence"]),
                "NEB_IMAGES": int(module_settings["neb_images"]),
                "NEB_SPRING_CONSTANT": float(module_settings["neb_spring_constant"]),
                "NEB_CLIMB": bool(module_settings["neb_climb"]),
                "SCAN_TYPE": str(module_settings["scan_type"]),
                "SCAN_INDICES": scan_indices,
                "SCAN_START_VAL": resolved_scan_settings["scan_start_val"],
                "SCAN_END_VAL": float(resolved_scan_settings["scan_end_val"]),
                "SCAN_STEPS": int(resolved_scan_settings["scan_steps"]),
                "SCAN_MF_ON": bool(mf_scan_active),
                "SCAN_MF_INTERVAL": int(module_settings.get("scan_mf_interval", 2)),
                "SCAN_MF_MLIP_CALC_TYPE": (
                    "orbmol+alpb" if mf_scan_active and alpb_solvent != "None" else "orbmol"
                ),
                "USE_SELLA_IN_OPT": bool(module_settings["use_sella_in_opt"]),
                "SELLA_INTERNAL_AUTO": bool(module_settings["sella_internal_auto"]),
                "SELLA_INTERNAL": bool(module_settings["sella_internal"]),
                "IRC_DX_INIT": float(module_settings["irc_dx_init"]),
                "IRC_DX_MAX": float(module_settings["irc_dx_max"]),
                "IRC_DX_MIN": float(module_settings["irc_dx_min"]),
                "OPT_FMAX": float(module_settings["opt_fmax"]),
                "TSOPT_FMAX": float(module_settings["tsopt_fmax"]),
                "REFINE_CALC_TYPE": str(module_settings["refine_calc_type"]),
                "OPT_OPTPOINTS_AGAIN_ON": bool(module_settings["opt_optpoints_again_on"]),
                "FIXED_ATOMS": fixed_atoms,
                **population_overrides,
                **cross_backend_overrides,
            }

            if source_mode == t("Paste XYZ") and mode == "single_input":
                job["config_overrides"]["INIT_RECALC_MODE_ON"] = True
            if from_ts and do_irc and not do_ts:
                job["config_overrides"]["IRC_FROM_TS"] = True
            source_job = attach_parent(job, draft)
            job["config_overrides"].update(candidate_overrides)
            job["config_overrides"]["CALC_TYPE"] = candidate_method
            job_root = job_dir(session_id, job["job_id"])
            input_root = job_root / "inputs"
            output_dir = job_root / "run_output"
            pyscf_config_path = job_root / "pyscf_config.json"
            pyscf_config_path.write_text(json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            job["config_overrides"]["PYSCF_CONFIG_FILE"] = str(pyscf_config_path)

            reactant_path = product_path = input_path = result_path = None
            manifest_inputs: list[dict[str, str]] = []
            if mode == "reactant_product":
                if use_files:
                    reactant_path = write_uploaded_file(reactant_file, input_root, reactant_file.name or "reactant.xyz")
                    manifest_inputs.append(manifest_input(
                        role="reactant",
                        original_name=reactant_file.name or "reactant.xyz",
                        stored_path=reactant_path,
                        job_root=job_root,
                    ))
                    if product_file is not None:
                        product_path = write_uploaded_file(product_file, input_root, product_file.name or "product.xyz")
                        manifest_inputs.append(manifest_input(
                            role="product",
                            original_name=product_file.name or "product.xyz",
                            stored_path=product_path,
                            job_root=job_root,
                        ))
                else:
                    sample_reactant, sample_product = sample_case_files(sample_case or "")
                    reactant_path = copy_source_file(sample_reactant, input_root, "reactant.xyz")
                    manifest_inputs.append(manifest_input(
                        role="reactant",
                        original_name=sample_reactant.name,
                        stored_path=reactant_path,
                        job_root=job_root,
                    ))
                    if sample_product is not None:
                        product_path = copy_source_file(sample_product, input_root, "product.xyz")
                        manifest_inputs.append(manifest_input(
                            role="product",
                            original_name=sample_product.name,
                            stored_path=product_path,
                            job_root=job_root,
                        ))
        
                job["inputs"] = [str(reactant_path)]
                if product_path:
                    job["inputs"].append(str(product_path))
            elif mode == "single_input":
                if use_files:
                    input_path = write_uploaded_file(input_file, input_root, input_file.name or "input.traj")
                    original_input_name = input_file.name or "input.traj"
                else:
                    input_path = copy_source_file(existing_input, input_root, existing_input.name)
                    original_input_name = existing_input.name
                manifest_inputs.append(manifest_input(
                    role="input",
                    original_name=original_input_name,
                    stored_path=input_path,
                    job_root=job_root,
                ))
                job["inputs"] = [str(input_path)]
            else:
                if use_files:
                    input_path = write_uploaded_file(input_file, input_root, input_file.name or "input.traj")
                    result_path = write_uploaded_file(result_file, output_dir, result_name)
                    original_input_name = input_file.name or "input.traj"
                else:
                    input_path = copy_source_file(existing_input, input_root, existing_input.name)
                    result_path = copy_source_file(existing_result, output_dir, result_name)
                    original_input_name = existing_input.name
                manifest_inputs.append(manifest_input(
                    role="input",
                    original_name=original_input_name,
                    stored_path=input_path,
                    job_root=job_root,
                ))
                job["inputs"] = [str(input_path), str(result_path)]

            stdout_log = job_root / "stdout.log"
            job["output_dir"] = str(output_dir)
            job["stdout_log"] = str(stdout_log)
            job["command"] = build_command(
                workflow=preset,
                script_name=job["script_name"],
                output_dir=output_dir,
                charge=job["charge"],
                method=job["method"],
                result_name=job["result_name"],
                reactant_path=reactant_path,
                product_path=product_path,
                input_path=input_path,
                workflow_steps=job["workflow_steps"],
                temperature=job["temperature"],
                tblite_method=job["tblite_method"],
                config_overrides=job["config_overrides"],
            )
            manifest_path = write_job_manifest(
                job,
                submission_source="followup" if draft else "gui",
                source_job=source_job,
                config_original_name=None,
                config_stored_path=job_root / "submitted_config.json",
                inputs=manifest_inputs,
            )
            job["manifest_path"] = str(manifest_path)
            save_job(job)
            staged_jobs.append(job)
    except Exception as exc:
        # None of these records has been published to the queue yet.
        for created in created_jobs:
            try:
                delete_job_record(session_id, created["job_id"])
            except Exception as cleanup_exc:
                st.warning(f"Could not remove draft {created['job_id']}: {cleanup_exc}")
        st.error(f"Job staging failed: {exc}")
        return
    try:
        enqueue_jobs(staged_jobs)
    except ValueError as exc:
        st.error(str(exc))
        return
    ensure_worker_running()
    st.success("Added to queue: " + ", ".join(f"{job['job_id']} ({method_display(job)})" for job in staged_jobs))
    return staged_jobs


def render_concat_submission(session: dict) -> None:
    session_id = session["session_id"]
    existing_inputs = list_existing_inputs(session_id)
    concat_state_keys = concat_submit_state_keys(session_id)
    concat_reset_applied = bool(st.session_state.pop(submit_reset_pending_key(session_id, CONCAT_SUBMIT_SECTION), False))
    apply_submit_defaults(
        session,
        CONCAT_SUBMIT_SECTION,
        CONCAT_SUBMIT_DEFAULTS,
        concat_state_keys,
        force=concat_reset_applied,
    )

    if concat_reset_applied:
        st.success(t('Restored the session default settings.'))

    source_key = f"{session_id}_cat_source_mode"
    source_options = [t('Upload files'), t("Paste XYZ")]
    draft = st.session_state.get(f"{session_id}_followup")
    if draft and draft["cat"]:
        source_options.append(t("Follow-up"))
    else:
        draft = None
    if existing_inputs:
        source_options.append(t('Select existing session files'))

    current_source = st.session_state.get(source_key)
    if current_source not in source_options:
        st.session_state[source_key] = source_options[0]

    do_opt_key = f"{session_id}_cat_do_opt"
    do_vib_key = f"{session_id}_cat_do_vib"
    do_refine_key = f"{session_id}_cat_do_refine"
    # Read IRC chain toggle state before instantiating do_opt so Streamlit never
    # mutates a widget key after instantiation.
    irc_chain_active = bool(st.session_state.get(f"{session_id}_irc_chain", False))
    if irc_chain_active:
        st.session_state[do_opt_key] = False

    # Top row: 1. Batch processing steps (left) | 2. Input files (right)
    # Bottom row: Module Settings (left) | 3. Method Settings + Parameters/Output Form (right)
    top_left, top_right = st.columns([1.0, 1.12], gap="medium")
    bottom_left, bottom_right = st.columns([1.0, 1.12], gap="medium")

    # ======================== TOP LEFT: 1. Batch processing steps (optional) ========================
    with top_left:
        with st.container(border=True):
            st.markdown("**1. Batch processing steps (optional)**")
            step_cols = st.columns(3)
            do_opt = step_cols[0].checkbox(
                "structure optimization",
                disabled=irc_chain_active,
                key=do_opt_key,
                **widget_default_kwargs(do_opt_key, value=False),
            )
            do_vib = step_cols[1].checkbox("Vib", key=do_vib_key, **widget_default_kwargs(do_vib_key, value=False))
            do_refine = step_cols[2].checkbox("Refine", key=do_refine_key, **widget_default_kwargs(do_refine_key, value=False))
            if irc_chain_active:
                st.caption(t("Structure optimization is disabled while joining IRC trajectories."))

    # ======================== TOP RIGHT: 2. Input files ========================
    with top_right:
        with st.container(border=True):
            st.markdown("**2. Input files**")
            if hasattr(st, "segmented_control"):
                source_mode = st.segmented_control(
                    "Input source",
                    source_options,
                    key=source_key,
                    label_visibility="collapsed",
                    on_change=guard_change,
                    args=(session_id, source_key, st.session_state[source_key]),
                )
            else:
                source_mode = st.radio(
                    "Input source",
                    source_options,
                    key=source_key,
                    horizontal=True,
                    label_visibility="collapsed",
                    on_change=guard_change,
                    args=(session_id, source_key, st.session_state[source_key]),
                )

            if source_mode != t("Follow-up"):
                draft = None

            uploaded_files = None
            selected_existing = []

            if source_mode == t("Follow-up"):
                draft, uploaded_files = show_snapshot(draft)
            elif source_mode == t("Paste XYZ"):
                st.caption(t("Include the atom count and a comment line (which may be empty)."))
                item = xyz_input(f"{session_id}_cat", "input.xyz")
                uploaded_files = [item] if item else []
            elif source_mode == t('Upload files'):
                uploaded_files = st.file_uploader(t('Upload `.traj` or `.xyz` files'), type=["traj", "xyz"], accept_multiple_files=True, key=f"{session_id}_cat_upload")
            else:
                labels = [f"{path.relative_to(session_dir(session_id))} ({file_size_label(path)})" for path in existing_inputs]
                if labels:
                    selected_labels = st.multiselect(t('Select existing files (order is preserved)'), labels, key=f"{session_id}_cat_existing")
                    for label in selected_labels:
                        selected_existing.append(existing_inputs[labels.index(label)])
                else:
                    st.caption(t('This session does not have any existing `.traj` or `.xyz` files yet.'))

            items = selected_existing or uploaded_files or []
            chain_settings = chain_controls(session_id, items, draft)
            if chain_settings:
                if draft and len(draft.get("irc_files", [])) == len(items):
                    items = uploaded_files = [memory_file(*item) for item in draft["irc_files"]]
                do_opt = False

    # ======================== BOTTOM LEFT: Module Settings ========================
    with bottom_left:
        with st.container(border=True):
            st.markdown(t("**Module Settings**"))
            module_settings = render_module_settings(
                f"{session_id}_cat",
                include_initial_path_method=False,
                inline=True,
                include_refine_method=False,
            )

    # ======================== BOTTOM RIGHT: 3. Method Settings + Parameters/Output Form ========================
    with bottom_right:
        with st.container(border=True):
            st.markdown("**3. Method Settings**")
            method, orbmol_version, alpb_solvent, tblite_enabled = render_method_live_controls(
                f"{session_id}_cat", bordered=False
            )
            tblite_key = f"{session_id}_cat_tblite"
            tblite_accuracy_key = f"{session_id}_cat_tblite_accuracy"
            if tblite_enabled:
                tb_cols = st.columns(2, vertical_alignment="bottom")
                tblite_method = tb_cols[0].selectbox("TBLITE method", ["hybrid", "GFN2-xTB", "GFN1-xTB"], key=tblite_key)
                tblite_accuracy = tb_cols[1].number_input(
                    "TBLITE accuracy",
                    min_value=0.0001,
                    step=0.001,
                    format="%.4f",
                    key=tblite_accuracy_key,
                    **widget_default_kwargs(tblite_accuracy_key, value=DEFAULT_TBLITE_ACCURACY),
                )
            else:
                tblite_method = str(st.session_state.get(tblite_key, "hybrid"))
                tblite_accuracy = float(st.session_state.get(tblite_accuracy_key, DEFAULT_TBLITE_ACCURACY))

            module_settings["refine_calc_type"] = render_refine_method_control(f"{session_id}_cat")

        with st.form(f"new_concat_job_{session_id}", border=True):
            st.markdown("**4. Parameters**")
            param_cols = st.columns(3, vertical_alignment="bottom")
            charge_key = f"{session_id}_cat_charge"
            mult_key = f"{session_id}_cat_mult"
            temp_key = f"{session_id}_cat_temp"
            charge = param_cols[0].number_input("Charge", step=1, key=charge_key, **widget_default_kwargs(charge_key, value=0))
            mult = param_cols[1].number_input("Multiplicity", min_value=1, step=1, key=mult_key, **widget_default_kwargs(mult_key, value=1))
            temp = param_cols[2].number_input("Temperature [K]", key=temp_key, **widget_default_kwargs(temp_key, value=298.15))

            st.markdown("**5. Output Settings**")
            output_cols = st.columns([1.0, 1.8], vertical_alignment="bottom")
            with output_cols[0]:
                result_key = f"{session_id}_cat_res"
                result_name = Path(st.text_input("result CSV name", key=result_key, **widget_default_kwargs(result_key, value="result.csv"))).name
            with output_cols[1]:
                note = st.text_input("job note", key=f"{session_id}_cat_note")

            tauri_prefix = f"{session_id}_cat"
            tauri_size = str(st.session_state.get(f"{tauri_prefix}_tauri_size", DEFAULT_TAURI_SIZE))
            upet_size = str(st.session_state.get(f"{tauri_prefix}_upet_size", DEFAULT_UPET_SIZE))
            aux_key = f"{tauri_prefix}_tauri_export_aux"
            save_fig_key = f"{session_id}_cat_savefig"
            out_flags = st.columns([0.85, 1.65])
            save_fig_on = out_flags[0].checkbox(
                t('Save figures'),
                key=save_fig_key,
                **widget_default_kwargs(save_fig_key, value=True),
            )
            tauri_export_aux = out_flags[1].checkbox(
                t("Export Tauri observables (selected trajectories, extxyz + CSV)"),
                key=aux_key,
                disabled=method != "so3lr-tauri",
                **widget_default_kwargs(aux_key, value=True),
            )

            cross_worker_mode = independent_workers()
            cross_backend_eligible = ((method in MLIP_METHODS or method in {"pyscf", "pyscf_high"}) if cross_worker_mode else method == "orbmol") and not bool(do_opt)
            with st.container(horizontal=True):
                population_settings = render_population_output_settings(f"{session_id}_cat", use_popover=True)
                cross_backend_settings = render_cross_backend_settings(
                    f"{session_id}_cat",
                    eligible=cross_backend_eligible,
                    allow_optpoints=False,
                    cross_worker=cross_worker_mode,
                    use_popover=True,
                )

            with st.container(horizontal=True, horizontal_alignment="right"):
                reset_defaults_pressed = st.form_submit_button(t('Reset'), icon=":material/restart_alt:")
                save_defaults_pressed = st.form_submit_button(t('Set as session default'), icon=":material/save:")
                preview_pressed = st.form_submit_button(t('Preview steps'), icon=":material/account_tree:")
                check_chain = chain_settings and st.form_submit_button(t("Preview IRC junctions"))
                submitted = queue_button(st.form_submit_button, t('Add job to queue'), session_id + '_cat', type="primary", icon=":material/queue:")

    if reset_defaults_pressed:
        st.session_state[submit_reset_pending_key(session_id, CONCAT_SUBMIT_SECTION)] = True
        st.rerun()

    if save_defaults_pressed:
        try:
            population_config_overrides(population_settings)
            cross_backend_config_overrides(cross_backend_settings)
        except ValueError as exc:
            st.error(str(exc))
            return
        save_submit_defaults(
            session,
            CONCAT_SUBMIT_SECTION,
            {
                **module_settings,
                "method": st.session_state.get(f"{session_id}_cat_method", DEFAULT_METHOD),
                "custom": st.session_state.get(f"{session_id}_cat_custom", method),
                "orbmol_version": orbmol_version,
                "tauri_size": tauri_size,
                "upet_size": upet_size,
                "tauri_export_aux": bool(tauri_export_aux),
                "alpb_solvent": alpb_solvent,
                "tblite": tblite_method,
                "tblite_accuracy": tblite_accuracy,
                "do_opt": bool(do_opt),
                "do_vib": bool(do_vib),
                "do_refine": bool(do_refine),
                "charge": int(charge),
                "mult": int(mult),
                "temp": float(temp),
                "result_name": result_name,
                **population_settings,
                **cross_backend_defaults_for_save(
                    cross_backend_settings,
                    session_submit_defaults(session, CONCAT_SUBMIT_SECTION),
                    eligible=cross_backend_eligible,
                ),
                "save_fig_on": bool(save_fig_on),
                "pick_optpoints_on": False,
            },
        )
        st.success(t('Saved these settings as the session defaults.'))
        st.rerun()

    if check_chain:
        preview_chain(items, draft, chain_settings, charge, mult)
        return

    if preview_pressed:
        render_concat_workflow_preview_dialog(
            source_mode=source_mode,
            do_opt=bool(do_opt),
            do_vib=bool(do_vib),
            do_refine=bool(do_refine),
            save_fig_on=bool(save_fig_on),
            population_settings=population_settings,
            cross_backend_settings=cross_backend_settings,
        )
        return

    if not submitted:
        return

    submit_concat(
        session=session, method=method, orbmol_version=orbmol_version, tauri_size=tauri_size,
        upet_size=upet_size, tauri_export_aux=tauri_export_aux, alpb_solvent=alpb_solvent, tblite_method=tblite_method,
        tblite_accuracy=tblite_accuracy, charge=charge, mult=mult, temp=temp,
        result_name=result_name, note=note, population_settings=population_settings, cross_backend_settings=cross_backend_settings,
        module_settings=module_settings, save_fig_on=save_fig_on, do_vib=do_vib, do_refine=do_refine,
        source_mode=source_mode, draft=draft, do_opt=do_opt, uploaded_files=uploaded_files,
        selected_existing=selected_existing, chain_settings=chain_settings,
    )


def submit_concat(*,
        session, method, orbmol_version, tauri_size,
        upet_size, tauri_export_aux, alpb_solvent, tblite_method,
        tblite_accuracy, charge, mult, temp,
        result_name, note, population_settings, cross_backend_settings,
        module_settings, save_fig_on, do_vib, do_refine,
        source_mode, draft, do_opt, uploaded_files,
        selected_existing, chain_settings=None,
):
    session_id = session["session_id"]
    owner_label = session.get("owner_label", "anonymous")
    cross_worker_mode = independent_workers()
    profile = (draft or {}).get("pyscf_config") or session.get("pyscf_config") or default_pyscf_config()
    use_files = source_mode != t("Select existing session files")
    errors: list[str] = []
    try:
        population_overrides = population_config_overrides(population_settings)
        cross_backend_overrides = cross_backend_config_overrides(cross_backend_settings)
    except ValueError as exc:
        population_overrides = {}
        cross_backend_overrides = {}
        errors.append(str(exc))
    if not method:
        errors.append(t('Method is required.'))
    if not result_name.endswith(".csv"):
        errors.append(t('Result CSV name must end with `.csv`.'))
    effective_method = "orbmol+alpb" if method == "orbmol" and alpb_solvent != "None" else method
    if effective_method == "hyff-mol-pro":
        try:
            inline = do_refine and (not cross_worker_mode or module_settings["refine_calc_type"] not in {"pyscf", "pyscf_high"})
            validate_hyff_job({"ALPB_SOLVENT": alpb_solvent, **cross_backend_overrides}, refine=inline)
        except ValueError as exc:
            errors.append(str(exc))
    if effective_method == "upet-omol":
        try:
            validate_upet_job({"UPET_SIZE": upet_size, "MULT": int(mult), "ALPB_SOLVENT": alpb_solvent, **cross_backend_overrides}, charge=int(charge), refine=bool(do_refine and not cross_worker_mode))
        except ValueError as exc:
            errors.append(str(exc))
    if effective_method == "so3lr-tauri":
        try:
            validate_tauri_job({"TAURI_SIZE": tauri_size, "TAURI_EXPORT_AUX": bool(tauri_export_aux)}, refine=bool(do_refine and not cross_worker_mode))
        except ValueError as exc:
            errors.append(str(exc))
    if alpb_solvent != "None" and method != "orbmol":
        errors.append("Add ALPB solvent is only available when Method is 'orbmol'. Select 'None' or choose 'orbmol'.")
    if selected_cross_backend_models(cross_backend_settings):
        if (not cross_worker_mode and method != "orbmol") or bool(do_opt):
            errors.append("CAT cross-check requires structure optimization OFF.")
        if cross_worker_mode and str(cross_backend_settings.get("cross_model", "")).startswith("pet-omol-") and (int(charge) != 0 or int(mult) != 1):
            errors.append("PET-OMol evaluation is limited to neutral singlets.")
        if cross_backend_settings.get("cross_source") in {"optpoints", "both"}:
            errors.append("Concatenation has no evaluated optpoints pair; use auto or initial_path.")
    try:
        fixed_atoms = parse_int_list(str(module_settings["fixed_atoms_text"]))
    except ValueError:
        errors.append(t('Specify fixed atoms as a comma-separated list of integers.'))
        fixed_atoms = []
    
    if use_files:
        if not uploaded_files:
            errors.append(t('Upload at least one file.'))
    else:
        if not selected_existing:
            errors.append(t('Select at least one existing file.'))

    validation_warnings: list[str] = []
    validation_config = {
        "CALC_TYPE": effective_method,
        "REFINE_ENERGY_ON": bool(do_refine),
        "REFINE_CALC_TYPE": str(module_settings["refine_calc_type"]),
        "SCAN_MF_ON": False,
        "ALPB_SOLVENT": str(alpb_solvent),
    }
    _, solvent_warnings = split_issues(
        validate_mixed_level_solvation(validation_config, profile)
    )
    validation_warnings.extend(solvent_warnings)

    chain_options = None
    if chain_settings and result_name in {"stationary_points.csv", "stationary_points_refined.csv", "concat_mapping.csv"}:
        errors.append(f"{result_name} is an IRC output. Choose another result CSV name.")
    if chain_settings and not errors:
        try:
            if do_opt:
                raise ValueError("Disable optimization for IRC trajectories.")
            chain_options, plan = prepare_chain(uploaded_files if use_files else selected_existing,
                                                draft, chain_settings, charge, mult)
            validation_warnings.extend(plan["warnings"])
        except Exception as exc:
            errors.append(str(exc))

    representative_atoms = None
    if not errors:
        try:
            structure_sources = []
            if use_files:
                for uploaded in uploaded_files or []:
                    suffix = Path(uploaded.name).suffix or ".xyz"
                    structure_sources.append((
                        uploaded.name,
                        read_structure_bytes_strict(
                            uploaded.getvalue(), suffix=suffix, label=f"CAT input '{uploaded.name}'"
                        ),
                    ))
            else:
                for existing in selected_existing:
                    structure_sources.append((
                        existing.name,
                        read_structure_file_strict(existing, label=f"CAT input '{existing.name}'"),
                    ))

            for index, (name, atoms) in enumerate(structure_sources):
                if representative_atoms is None:
                    representative_atoms = atoms
                else:
                    pair_errors, pair_warnings = split_issues(
                        validate_endpoint_pair(
                            representative_atoms,
                            atoms,
                            left_label="First CAT input",
                            right_label=f"CAT input '{name}'",
                        )
                    )
                    errors.extend(pair_errors)
                    validation_warnings.extend(pair_warnings)
                charge_errors, charge_warnings = split_issues(
                    validate_charge_spin(atoms, int(charge), int(mult), label=f"CAT input '{name}'")
                )
                errors.extend(charge_errors)
                validation_warnings.extend(charge_warnings)

            if representative_atoms is not None and not errors:
                fixed_errors, fixed_warnings = split_issues(
                    validate_scan_constraints([], fixed_atoms, len(representative_atoms))
                )
                errors.extend(fixed_errors)
                validation_warnings.extend(fixed_warnings)
        except Exception as exc:
            errors.append(f"Input validation failed: {exc}")

    if is_colab_mode():
        try:
            validate_colab_method(effective_method, {**validation_config, **cross_backend_overrides})
        except ValueError as exc:
            errors.append(str(exc))
    if do_vib and fixed_atoms:
        validation_warnings.append(t("Fixed atoms are excluded from displacements. Free-molecule thermochemistry will be skipped."))
    if errors:
        for message in errors:
            st.error(message)
        return
    for message in validation_warnings:
        st.warning(message, icon=":material/warning:")

    storage_status = storage_admission_status()
    if not storage_status["allowed"]:
        st.error(
            "New job submission is blocked by storage protection: "
            f"{storage_status['reason']}"
        )
        return

    job = create_job(session_id=session_id, owner_label=owner_label, workflow="Concatenation & Batch")
    job["charge"] = int(charge)
    job["method"] = effective_method
    job["result_name"] = result_name
    job["notes"] = note
    job["script_name"] = "molscout.py"
    
    job["workflow_steps"] = {
        "initial_path": False,
        "ts_opt": False,
        "irc": False,
        "vib": do_vib,
        "refine": do_refine
    }
    job["temperature"] = float(temp)
    job["mult"] = int(mult)
    job["tblite_method"] = tblite_method
    job_root = job_dir(session_id, job["job_id"])
    input_root = job_root / "inputs"
    output_dir = job_root / "run_output"
    pyscf_config_path = job_root / "pyscf_config.json"
    pyscf_config_path.write_text(json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    cat_paths = []
    items = uploaded_files if use_files else selected_existing
    names = [safe_name(item.name) for item in items]
    # IRC jobs commonly have the same basename. Never overwrite a prior input.
    if chain_options or len(set(names)) < len(names):
        names = [f"{i:03d}_{item.name}" for i, item in enumerate(items, 1)]
    manifest_inputs: list[dict[str, str]] = []
    if use_files:
        for index, uf in enumerate(uploaded_files, start=1):
            saved_path = write_uploaded_file(uf, input_root, names[index-1])
            cat_paths.append(saved_path)
            manifest_inputs.append(manifest_input(
                role=f"input_{index:03d}",
                original_name=uf.name,
                stored_path=saved_path,
                job_root=job_root,
            ))
    else:
        for index, ef in enumerate(selected_existing, start=1):
            saved_path = copy_source_file(ef, input_root, names[index-1])
            cat_paths.append(saved_path)
            manifest_inputs.append(manifest_input(
                role=f"input_{index:03d}",
                original_name=ef.name,
                stored_path=saved_path,
                job_root=job_root,
            ))
            
    job["inputs"] = [str(p) for p in cat_paths]

    job["config_overrides"] = {
        "ORBMOL_VERSION": str(orbmol_version),
        "TAURI_SIZE": tauri_size,
        "UPET_SIZE": upet_size,
        "TAURI_RELEASE": "2606",
        "TAURI_LR_CUTOFF": 100.0,
        "TAURI_EXPORT_AUX": bool(tauri_export_aux),
        "ALPB_SOLVENT": str(alpb_solvent),
        "TBLITE_ACCURACY": float(tblite_accuracy),
        "INIT_PATH_METHOD": "CAT",
        "CONCAT_FILES": [path.name for path in cat_paths],
        "REFINE_INPUT_ON": bool(do_opt),
        "PICK_OPTPOINTS_ON": False,
        "SAVE_FIG_ON": bool(save_fig_on),
        "MULT": int(mult),
        "USE_SELLA_IN_OPT": bool(module_settings["use_sella_in_opt"]),
        "SELLA_INTERNAL_AUTO": bool(module_settings["sella_internal_auto"]),
        "SELLA_INTERNAL": bool(module_settings["sella_internal"]),
        "IRC_DX_INIT": float(module_settings["irc_dx_init"]),
        "IRC_DX_MAX": float(module_settings["irc_dx_max"]),
        "IRC_DX_MIN": float(module_settings["irc_dx_min"]),
        "OPT_FMAX": float(module_settings["opt_fmax"]),
        "TSOPT_FMAX": float(module_settings["tsopt_fmax"]),
        "REFINE_CALC_TYPE": str(module_settings["refine_calc_type"]),
        "OPT_OPTPOINTS_AGAIN_ON": bool(module_settings["opt_optpoints_again_on"]),
        "FIXED_ATOMS": fixed_atoms,
        "PYSCF_CONFIG_FILE": str(pyscf_config_path),
        **population_overrides,
        **cross_backend_overrides,
    }

    source_job = attach_parent(job, draft)
    if chain_options:
        job["config_overrides"].update(IRC_CHAIN=chain_options, INIT_RECALC_MODE_ON=True)
    stdout_log = job_root / "stdout.log"
    job["output_dir"] = str(output_dir)
    job["stdout_log"] = str(stdout_log)

    # For CAT mode, we bypass adding --input or --reactant since CONCAT_FILES controls the inputs
    command = build_command(
        workflow="Full workflow", # Use standard flags setup without reactant/product requirements
        script_name=job["script_name"],
        output_dir=output_dir,
        charge=job["charge"],
        method=job["method"],
        result_name=job["result_name"],
        reactant_path=None,
        product_path=None,
        input_path=None,
        cat_paths=cat_paths,
        workflow_steps=job["workflow_steps"],
        temperature=job["temperature"],
        tblite_method=job["tblite_method"],
        config_overrides=job["config_overrides"],
    )

    job["command"] = command
    manifest_path = write_job_manifest(
        job,
        submission_source="followup" if draft else "gui",
        source_job=source_job,
        config_original_name=None,
        config_stored_path=job_root / "submitted_config.json",
        inputs=manifest_inputs,
    )
    job["manifest_path"] = str(manifest_path)

    save_job(job)
    try:
        enqueue_job(job)
    except ValueError as exc:
        st.error(str(exc))
        return
    ensure_worker_running()
    st.success(tf(
        "Job `{job_id}` added to the queue.",
        job_id=job["job_id"],
    ))
    return [job]


def render_session_jobs(session: dict) -> None:
    header_cols = st.columns([4, 1])
    with header_cols[0]:
        st.markdown("## :material/view_list: Session jobs")
        
    jobs = list_jobs(session["session_id"])
    refreshed_jobs: dict[str, dict] = {}
    
    with header_cols[1]:
        if st.button(t(':material/refresh: Refresh jobs'), width="stretch"):
            refreshed_jobs = refresh_jobs(session["session_id"], jobs)

    if not jobs:
        st.info(t('This session has no jobs yet.'))
        return

    jobs = [refreshed_jobs.get(job["job_id"], job) for job in jobs]

    df = pd.DataFrame(jobs)
    for col in ["job_id", "workflow", "status", "created_at", "notes"]:
        if col not in df.columns:
            df[col] = ""

    display_df = df[["job_id", "workflow", "status", "created_at", "notes"]].copy()
    display_df["workflow"] = [workflow_display(job) for job in jobs]
    display_df.insert(1, "method", [method_display(job) for job in jobs])
    display_df["source"] = [job.get("source_job_id") or job.get("parent_job_id") or "-" for job in jobs]
    st.caption(t("Steps: I = Path, T = TS Opt, R = IRC, V = Vib, E = Refine, - = Off."))
    display_df["created_at"] = display_df["created_at"].map(format_app_time)

    st.markdown(t('### Select jobs to inspect'))

    job_id_signature = hashlib.sha1(
        "|".join(display_df["job_id"].astype(str).tolist()).encode("utf-8")
    ).hexdigest()[:12]
    selection_key = f"{session['session_id']}_job_selection_{job_id_signature}"
    selection_event = st.dataframe(
        display_df,
        hide_index=True,
        on_select="rerun",
        selection_mode="multi-row",
        key=selection_key,
        height=250,
        column_config={
            "job_id": "Job ID",
            "method": "Method",
            "workflow": "Steps",
            "source": "Source",
            "status": "Status",
            "created_at": "Created",
            "notes": "Job Note",
        }
    )

    raw_selected_indices = selection_event.selection.rows
    selected_indices = [
        index
        for index in raw_selected_indices
        if isinstance(index, int) and 0 <= index < len(display_df)
    ]

    if not selected_indices:
        st.info(t('👆 Select one or more jobs in the table above to view details.'))
        return

    selected_job_ids = display_df.iloc[selected_indices]["job_id"].tolist()

    st.markdown("### Download")
    download_cols = st.columns([1, 1.2, 1.8, 1.8], vertical_alignment="center")
    flat_selected_zip = download_cols[0].checkbox("flat ZIP", key=f"{session['session_id']}_flat_selected_zip", value=True)
    include_merged_csv = download_cols[1].checkbox(t('Include merged CSV'), key=f"{session['session_id']}_include_merged_csv", value=True)
    selected_job_ids_tuple = tuple(selected_job_ids)
    selected_job_signature = tuple(
        (
            job["job_id"],
            str(job.get("status", "")),
            str(job.get("updated_at") or job.get("finished_at") or job.get("created_at", "")),
        )
        for job in jobs
        if job["job_id"] in selected_job_ids_tuple
    )
    archive_state_key = (
        f"{session['session_id']}_selected_archive_"
        f"{'-'.join(selected_job_ids_tuple)}_{int(flat_selected_zip)}_{int(include_merged_csv)}"
    )
    merged_state_key = (
        f"{session['session_id']}_merged_archive_"
        f"{'-'.join(selected_job_ids_tuple)}_{int(flat_selected_zip)}"
    )

    if download_cols[2].button(
        t(':material/folder_zip: Generate selected jobs ZIP'),
        key=f"{session['session_id']}_generate_selected_jobs_zip",
        width="stretch",
    ):
        with st.spinner(t('Building ZIP for selected jobs...')):
            archive_path = cached_selected_jobs_archive(
                session["session_id"],
                selected_job_ids_tuple,
                flat_selected_zip,
                include_merged_csv,
                selected_job_signature,
            )
        st.session_state[archive_state_key] = archive_path
        st.success(t('ZIP for selected jobs has been created.'))

    if download_cols[3].button(
        t(':material/table: Generate merged CSV ZIP'),
        key=f"{session['session_id']}_generate_merged_csv_zip",
        width="stretch",
    ):
        with st.spinner(t('Building merged CSV ZIP...')):
            merged_archive_path = cached_merged_csv_archive(
                session["session_id"],
                selected_job_ids_tuple,
                flat_selected_zip,
                selected_job_signature,
            )
        if merged_archive_path:
            st.session_state[merged_state_key] = merged_archive_path
            st.success(t('Merged CSV ZIP has been created.'))
        else:
            st.session_state.pop(merged_state_key, None)
            st.info(t('No matching CSV file names were found.'))

    selected_archive_raw = st.session_state.get(archive_state_key)
    selected_archive_path = Path(selected_archive_raw) if selected_archive_raw else None
    if selected_archive_path and selected_archive_path.exists():
        st.download_button(
            t(':material/download: Download selected jobs ZIP'),
            selected_archive_path.read_bytes(),
            file_name=selected_archive_path.name,
            mime="application/zip",
            key=f"{session['session_id']}_selected_jobs_zip_{archive_state_key}",
        )

    merged_archive_raw = st.session_state.get(merged_state_key)
    merged_archive_path = Path(merged_archive_raw) if merged_archive_raw else None
    if merged_archive_path and merged_archive_path.exists():
        st.download_button(
            t(':material/download: Download merged CSV ZIP'),
            merged_archive_path.read_bytes(),
            file_name=merged_archive_path.name,
            mime="application/zip",
            key=f"{session['session_id']}_merged_csv_zip_{merged_state_key}",
        )

    st.divider()
    st.markdown("### Job details")

    if len(selected_job_ids) > 1:
        target_job_id = st.selectbox(
            t('Select job to inspect:'),
            options=selected_job_ids,
            key=f"{session['session_id']}_target_job_dropdown"
        )
    else:
        target_job_id = selected_job_ids[0]
        st.caption(tf("Showing: **{job_id}**", job_id=target_job_id))

    target_job = next(job for job in jobs if job["job_id"] == target_job_id)
    target_index = jobs.index(target_job)

    previous_key = f"{session['session_id']}_previous_job_id"
    previous_job_id = st.session_state.get(previous_key)
    st.session_state[previous_key] = target_job_id

    if target_job_id != previous_job_id and target_job.get("status") in REFRESHABLE_JOB_STATUSES:
        refreshed = reload_job(session["session_id"], target_job_id)
        if refreshed:
            target_job = refreshed
            jobs[target_index] = refreshed

    st.markdown(f"#### :material/visibility: {target_job['job_id']} | {method_display(target_job)} | {workflow_display(target_job)} | {target_job['status']}")
    render_job_detail(session["session_id"], target_job, jobs, target_index)



def render_artifact_evaluation(job: dict) -> None:
    from app_core.additional_jobs import trajectory_choices, stage_additional_job
    if not independent_workers():
        return
    related = [item for item in list_jobs(job['session_id']) if item.get('source_job_id') == job['job_id']]
    if related:
        with st.expander("Additional calculation results", expanded=False):
            st.dataframe(pd.DataFrame([{"Job ID": item['job_id'], "Method": method_display(item),
                "Steps": workflow_display(item), "Artifact": item.get('source_artifact'), "Status": item['status']}
                for item in related]), hide_index=True)
            # Comparison is only defined within the very same source series.
            completed = [item for item in related if item['status'] == 'completed']
            for artifact in sorted({item.get('source_artifact', '') for item in completed}):
                merged = None
                for item in completed:
                    if item.get('source_artifact') != artifact:
                        continue
                    run = Path(item['output_dir'])
                    csv_file = next((p for p in (run/'Tables/result.csv', run/'result.csv') if p.is_file()), None)
                    if not csv_file:
                        continue
                    frame = pd.read_csv(csv_file)
                    keys = ['source_frame', 'geometry_sha256', 'charge', 'multiplicity']
                    delta = 'Delta E vs. reactant [kcal/mol]'
                    if not set(keys + [delta]).issubset(frame.columns):
                        continue
                    series = frame[keys + [delta]].rename(columns={delta: f"{method_display(item)} ({item['job_id']})"})
                    if merged is None:
                        if 'source Delta E [kcal/mol]' in frame:
                            series['Source Delta E'] = frame['source Delta E [kcal/mol]']
                        merged = series
                    else:
                        merged = merged.merge(series, on=keys, how='outer', validate='one_to_one')
                if merged is not None:
                    st.caption(f"{artifact} — Delta E [kcal/mol]; vacuum MLIP unless specified otherwise. DFT profiles may use SMD.")
                    st.dataframe(merged, hide_index=True)
                    st.download_button("Download comparison CSV", merged.to_csv(index=False),
                        file_name='cross_backend.csv', mime='text/csv', key=f"comparison_{job['job_id']}_{artifact}")
    if job.get('status') != 'completed':
        return
    choices = trajectory_choices(job)
    if not choices:
        return
    prefix = f"eval_{job['session_id']}_{job['job_id']}"
    with st.expander("Additional calculation", expanded=False):
        kind = st.radio("Calculation", ["Single-point Evaluation", "Energy Refinement"], key=prefix+'_kind')
        refine = kind == 'Energy Refinement'
        default_target = ('refinement_targets/targets.traj' if refine and 'refinement_targets/targets.traj' in choices
                          else 'optpoints/optpoints.traj' if 'optpoints/optpoints.traj' in choices else choices[0])
        # Independent keys retain a chosen artifact within each operation.
        with st.form(prefix + ('_er' if refine else '_spc')):
            artifact = st.selectbox("Target trajectory", choices, index=choices.index(default_target),
                                    key=prefix+('_target_er' if refine else '_target_spc'))
            options = ['pyscf_high', 'pyscf'] if refine else evaluation_models()
            model = st.selectbox("Method / model", options, key=prefix+('_method_er' if refine else '_method_spc'))
            forces = st.checkbox("Export forces", value=False, key=prefix+('_forces_er' if refine else '_forces_spc'))
            auxiliary = st.checkbox("Model-specific observables (Tauri / PySCF)", value=True,
                                    key=prefix+('_aux_er' if refine else '_aux_spc'))
            st.caption("Charge and multiplicity are inherited from the source. MLIP evaluation is vacuum-only. "
                       "DFT uses the current session profile; thermal corrections are reused only for exact matching structures.")
            if refine:
                st.caption("Select refinement_targets/targets.traj to reuse the original vibrational structures and their corrections.")
            submit = queue_button(st.form_submit_button, "Add evaluation job to queue",
                                  prefix + ("_er" if refine else "_spc"))
        if submit:
            try:
                admission = storage_admission_status()
                if not admission['allowed']:
                    raise ValueError(admission['reason'])
                child = stage_additional_job(job, artifact, model, refinement=refine, forces=forces, auxiliary=auxiliary)
                enqueue_job(child)
                ensure_worker_running()
                st.success(f"Added to queue: {child['job_id']}")
            except Exception as exc:
                st.error(f"Additional calculation could not be submitted: {exc}")

def render_job_results(job: dict) -> None:
    run_dir = Path(job["output_dir"])
    files = all_result_files(run_dir)
    job_root, job_json_files = all_job_json_files(job)
    if not files and not job_json_files:
        st.info(t('No outputs yet.'))
        return

    st.caption(f"result folder: `{run_dir}`")
    render_artifact_evaluation(job)
    result_view = section_switch(
        "result view",
        [t('Overview'), "Logs", "Json", "XYZ", "Tables", "Images"],
        key=f"result_view_{job['job_id']}",
        captions={
            t('Overview'): t('Output folder overview and main log'),
            "Logs": ".log files",
            "Json": ".json files",
            "XYZ": ".xyz files",
            "Tables": t('CSV preview of reaction profiles and derived data'),
            "Images": t('Saved figures and plots'),
        },
    )

    if result_view == t('Overview'):
        rows = [{"path": str(path.relative_to(run_dir)), "size": file_size_label(path)} for path in files]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, height=220)
            render_molscout_log_expander(
                files,
                run_dir,
                key=f"overview_molscout_log_{job['job_id']}",
            )
        else:
            st.info("Calculation outputs are not available yet. Job JSON files can be viewed in the Json tab.")
    elif result_view == "Logs":
        log_files = [path for path in files if path.suffix.lower() in LOG_EXTENSIONS]
        if log_files:
            labels = [str(path.relative_to(run_dir)) for path in log_files]
            selected_label = st.selectbox("Log file", labels, key=f"log_{job['job_id']}")
            selected_index = labels.index(selected_label)
            selected = log_files[selected_index]
            render_log_viewer(
                tail_text(selected, max_lines=500) or "(empty file)",
                key=f"result_log_{job['job_id']}_{selected_index}",
                height=360,
            )
        else:
            st.info(t('No .log files.'))
    elif result_view == "Json":
        if job_json_files:
            labels = [str(path.relative_to(job_root)) for path in job_json_files]
            selected = job_json_files[
                labels.index(st.selectbox("JSON file", labels, key=f"json_{job['job_id']}"))
            ]
            st.code(tail_text(selected, max_lines=280) or "(empty file)", language="json")
        else:
            st.info("No JSON files are available for this job.")
    elif result_view == "XYZ":
        xyz_files = [path for path in files if path.suffix.lower() in XYZ_EXTENSIONS]
        if xyz_files:
            labels = [str(path.relative_to(run_dir)) for path in xyz_files]
            selected = xyz_files[labels.index(st.selectbox("XYZ file", labels, key=f"xyz_{job['job_id']}"))]
            st.code(tail_text(selected, max_lines=280) or "(empty file)", language="text")
        else:
            st.info(t('No XYZ files.'))
    elif result_view == "Tables":
        csv_files = [path for path in files if path.suffix.lower() in TABLE_EXTENSIONS]
        if csv_files:
            labels = [str(path.relative_to(run_dir)) for path in csv_files]
            selected = csv_files[labels.index(st.selectbox("CSV file", labels, key=f"csv_{job['job_id']}"))]
            df = pd.read_csv(selected)
            st.dataframe(df, hide_index=True, height=320)
        else:
            st.info(t('No CSV files.'))
    elif result_view == "Images":
        image_files = [path for path in files if path.suffix.lower() in IMAGE_EXTENSIONS]
        if image_files:
            labels = [str(path.relative_to(run_dir)) for path in image_files]
            selected = image_files[labels.index(st.selectbox("Image file", labels, key=f"img_{job['job_id']}"))]
            st.image(str(selected))
        else:
            st.info(t('No image files.'))
