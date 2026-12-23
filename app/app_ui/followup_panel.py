"""Shared Results / Chemiscope controls for reusing calculated structures."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from app_core.additional_jobs import source_configuration, stage_additional_job
from app_ui.colab_ui import evaluation_models, independent_workers
from app_core.config import WORKFLOW_LABELS
from app_core.followup import CAT_PRESETS, PATH_PRESETS, artifact_choices, inherited_values, prepare_followup
from app_core.queue_manager import enqueue_job
from app_core.session_manager import get_job
from app_core.system_monitor import storage_admission_status
from app_core.worker_contract import read_json
from app_ui import views
from app_ui.i18n import t
from app_ui.submit_inputs import memory_file, queue_button


def render_irc_summary(job):
    root = Path(job["output_dir"])
    try:
        data = read_json(root / "irc_summary.json") or read_json(root / "Json/irc_summary.json")
    except (ValueError, OSError) as exc:
        st.warning(str(exc))
        return
    if not data:
        return
    with st.expander(t("IRC endpoints"), expanded=True):
        for path in data["paths"]:
            st.markdown(f"**{path['ts_xyz']}**")
            if path.get("error") or path.get("comparison_error"):
                st.warning(path.get("error") or path["comparison_error"])
            rows = []
            for direction, endpoint in path["endpoints"].items():
                rmsd = path.get("rmsd_to_optpoints", {}).get(direction, {})
                target = path.get("assignment", {}).get(direction)
                row = {t("Direction"): direction, t("Converged"): endpoint["converged"],
                       t("Steps"): endpoint["steps"], "E [eV]": endpoint["energy_eV"]}
                if rmsd:
                    for label in ("R", "P"):
                        row[f"{label} [Å]"] = rmsd[label]["all_A"]
                        row[f"{label} · {t('heavy')} [Å]"] = rmsd[label]["heavy_A"]
                    row[t("Candidate")] = target or "—"
                rows.append(row)
            if rows:
                st.dataframe(rows, hide_index=True, width="stretch")
                if not all(e["converged"] for e in path["endpoints"].values()):
                    st.warning(t("An IRC endpoint did not converge. Consider optimizing it separately."))
            for key, item in path["trajectories"].items():
                star = "★ R → P " if key == path.get("preferred_path") else ""
                st.caption(f"{star}{item['file']} · TS #{item['ts_frame']}")
            if not data["reference"]:
                st.caption(t("No optpoints endpoint pair available."))
            elif path.get("rmsd_to_optpoints"):
                st.caption(t("Assignment minimizes summed all-atom RMSD. Heavy atoms are aligned separately. A tie is left unassigned."))
                if any(path["rmsd_to_optpoints"][d][label]["all_A"] > 0.5
                       for d, label in path.get("assignment", {}).items()):
                    st.info(t("RMSD exceeds 0.5 Å. Check conformers and possible intermediates before assigning the endpoint."))


def queue_followup(session, draft):
    """Use the very same validation, snapshots, worker flags and queue as Submit."""
    v = draft["values"]
    files = [memory_file(*item) for item in draft["files"]]
    cross = {k: v[k] for k in views.CROSS_BACKEND_UI_DEFAULTS}
    cross["cross_worker"] = independent_workers()
    common = dict(session=session, draft=draft, source_mode=t("Follow-up"),
                  method=v["custom"] if v["method"] == "custom" else v["method"],
                  tblite_method=v["tblite"], note=draft["name"], module_settings=v,
                  cross_backend_settings=cross, population_settings=v,
                  **{k: v[k] for k in ("charge", "mult", "temp", "orbmol_version", "tauri_size",
                                      "upet_size", "alpb_solvent", "tauri_export_aux",
                                      "tblite_accuracy", "result_name", "save_fig_on")})
    if draft["cat"]:
        return views.submit_concat(**common, uploaded_files=files, selected_existing=[],
                                   do_opt=v["do_opt"], do_vib=v["do_vib"], do_refine=v["do_refine"])
    mode = WORKFLOW_LABELS[v["preset"]]["input_mode"]
    pair = mode == "reactant_product"
    return views.submit_path(
        **common, preset=v["preset"], mode=mode, from_ts=draft["preset"] == "IRC from optimized TS",
        do_path=v["workflow_step_initial_path"], do_ts=v["workflow_step_ts_opt"],
        do_irc=v["workflow_step_irc"], do_vib=v["workflow_step_vib"], do_refine=v["workflow_step_refine"],
        refine_input_on=v["refine_input_on"], pick_optpoints_on=v["pick_optpoints_on"],
        reactant_file=files[0] if pair else None, product_file=files[1] if pair else None,
        input_file=None if pair else files[0], result_file=None, sample_case=None,
        existing_input=None, existing_result=None, additional_methods=[],
        extra_orbmol_version="v2", extra_tauri_size="l", extra_upet_size="s")


def _select_frame(key, label, choices, default, preferred, frame, allow_all=False):
    source = st.selectbox(label, choices, index=default, key=key + "_source")
    modes = ["Last", "Maximum energy", "Minimum energy", "Frame index"]
    if allow_all:
        modes.insert(0, "All frames")
    selected = frame is not None and source == preferred
    how = st.selectbox(t("Frame selection"), modes, index=modes.index("Frame index") if selected else 0,
                       format_func={mode: t(mode) for mode in modes}.get, key=key + "_mode_" + source)
    index = 0
    if how == "Frame index":
        index = st.number_input(t("Frame index (0-based)"), min_value=0,
                                value=frame if selected else 0, key=key + "_index_" + source)
    return source, how, index


def _queue_cross(parent, artifact, model, forces, auxiliary):
    status = storage_admission_status()
    if not status["allowed"]:
        raise ValueError(status["reason"])
    child = stage_additional_job(parent, artifact, model, forces=forces, auxiliary=auxiliary,
                                 inherit_profile=True)
    enqueue_job(child)
    views.ensure_worker_running()
    st.success(child["job_id"])
    st.page_link("app_pages/queue.py", label="Queue")


def render_cross_submit(session):
    """The evaluation worker has a fixed geometry and electronic state."""
    sid = session["session_id"]
    key = f"{sid}_cross_draft"
    info = st.session_state.get(key)
    if not info:
        return False
    parent = get_job(sid, info["job_id"])
    st.subheader(t("Cross-backend evaluation"))
    st.caption(f"{info['job_id']} · {info['artifact']}")
    if st.button(t("Back to regular Submit")):
        st.session_state.pop(key)
        st.rerun()
    if not parent or parent.get("status") != "completed":
        st.error(t("Select a completed job."))
        return True
    options = evaluation_models()
    if info["model"] not in options:
        st.warning(t("The previous evaluation model is unavailable. Select a supported model."))
    model = st.selectbox(t("Evaluation model"), options, index=options.index(info["model"]) if info["model"] in options else 0)
    forces = st.checkbox(t("Export forces"))
    auxiliary = st.checkbox(t("Model-specific observables"), value=True)
    if queue_button(st.button, t("Add job to queue"), key, type="primary"):
        try:
            _queue_cross(parent, info["artifact"], model, forces, auxiliary)
            st.session_state.pop(key)
        except Exception as exc:
            st.error(str(exc))
    return True


def render_followup(session, job, *, preferred=(), frame=None):
    if job.get("status") != "completed":
        return
    available = artifact_choices(job)
    if not available:
        return
    sid = session["session_id"]
    choices = list(dict.fromkeys([p for p in preferred if p in available] + available))
    prefix = f"follow_{sid}_{job['job_id']}_{choices[0]}_{frame}"
    container = independent_workers()
    options = ["Geometry optimization", *PATH_PRESETS, "Single point", "CAT"]
    trajectories = [a for a in choices if Path(a).suffix.lower() in {".traj", ".extxyz"}] if container else []
    if trajectories:
        options.append("Cross-backend evaluation")
    with st.expander(t("Follow-up"), expanded=False):
        st.caption(job["job_id"])
        preset = st.selectbox(t("Next calculation"), options, format_func={v: t(v) for v in options}.get, key=prefix + "_preset")
        key = prefix + "_" + preset
        if preset == "Cross-backend evaluation":
            source = st.selectbox(t("Target trajectory"), trajectories, key=key + "_source")
            model = st.selectbox(t("Evaluation model"), evaluation_models(), key=key + "_model")
            st.caption(t("Fixed structures and electronic state. MLIP evaluations use vacuum."))
        else:
            if not preferred and preset in ("TS optimization", "TS optimization + IRC", "IRC from optimized TS"):
                choices.sort(key=lambda p: not p.endswith("_tsopt.xyz"))
            if preset == "CAT":
                selected = st.multiselect(t("Select trajectories in order"), choices,
                                          default=[choices[0]], key=key + "_paths")
                selections = [(a, "All frames", 0) for a in selected]
            elif preset == "Path search":
                cols = st.columns(2)
                selections = []
                for i, label in enumerate(("Reactant", "Product")):
                    with cols[i]:
                        selections.append(_select_frame(key + str(i), t(label), choices,
                                                         min(i, len(choices)-1), choices[0], frame if not i else None))
            else:
                selections = [_select_frame(key, t("Source structure"), choices, 0, choices[0],
                                            frame, allow_all=preset == "Single point")]
            defaults = views.CONCAT_SUBMIT_DEFAULTS if preset in CAT_PRESETS else views.PATH_SUBMIT_DEFAULTS
            config = source_configuration(job)
            values = inherited_values(job, config, preset, defaults, container=container)
            st.caption(f"{views.method_display(job)} · Q={values['charge']} · M={values['mult']} · "
                       f"{values['temp']} K · Cross: {values['cross_model']}")
            if preset == "IRC from optimized TS":
                st.warning(t("Use only a verified TS at the selected level. TS optimization is skipped."))
            if preset == "Path search":
                st.caption(f"{values['init_path_method']} · {t('Lite workflow (no refine)')}")
            st.caption(t("Open Submit to change inherited settings before queuing."))
        cols = st.columns(2)
        edit = cols[0].button(t("Open in Submit"), key=key + "_edit", type="primary")
        now = queue_button(cols[1].button, t("Queue now"), key + "_now")
        if not (edit or now):
            return
        try:
            if preset == "Cross-backend evaluation":
                if now:
                    _queue_cross(job, source, model, model == "hyff-mol-pro", True)
                    return
                st.session_state[f"{sid}_cross_draft"] = dict(job_id=job["job_id"], artifact=source, model=model)
            else:
                draft = prepare_followup(job, preset, selections, defaults, container=container)
                if now:
                    if queue_followup(session, draft):
                        st.page_link("app_pages/queue.py", label="Queue")
                    return
                st.session_state.pop(f"{sid}_cross_draft", None)
                st.session_state["followup_prefill"] = draft
        except Exception as exc:
            st.error(str(exc))
            return
        st.switch_page("app_pages/submit.py")
