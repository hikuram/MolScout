"""Shared Results / Chemiscope controls for reusing calculated structures."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from app_core.additional_jobs import stage_additional_job
from app_ui.colab_ui import evaluation_models, independent_workers
from app_core.config import WORKFLOW_LABELS
from app_core.followup import (
    CAT_PRESETS,
    PATH_PRESETS,
    RELOAD_PRESET,
    artifact_choices,
    inherited_values,
    order_artifacts_for_preset,
    original_input_records,
    prepare_followup,
    prepare_reload_same_inputs,
    reload_source_configuration,
    xyz_artifact_choices,
)
from app_core.queue_manager import enqueue_job
from app_core.session_manager import get_job
from app_core.system_monitor import storage_admission_status
from app_core.worker_contract import read_json
from app_ui import views
from app_ui.i18n import t
from app_ui.submit_inputs import memory_file, queue_button

_AUTO_XYZ_TOKEN = "__auto__"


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
    common = dict(
        session=session, draft=draft, source_mode=t("Follow-up"),
        method=v["custom"] if v["method"] == "custom" else v["method"],
        tblite_method=v["tblite"], note=draft["name"], module_settings=v,
        cross_backend_settings=cross, population_settings=v,
        **{k: v[k] for k in ("charge", "mult", "temp", "orbmol_version", "tauri_size",
                             "upet_size", "alpb_solvent", "tauri_export_aux",
                             "tblite_accuracy", "result_name", "save_fig_on")},
    )
    if draft["cat"]:
        return views.submit_concat(
            **common, uploaded_files=files, selected_existing=[],
            do_opt=v["do_opt"], do_vib=v["do_vib"], do_refine=v["do_refine"],
        )
    mode = WORKFLOW_LABELS[v["preset"]]["input_mode"]
    pair = mode == "reactant_product"
    return views.submit_path(
        **common, preset=v["preset"], mode=mode,
        from_ts=(draft["preset"] == "IRC from optimized TS" or bool(draft.get("irc_from_ts"))),
        do_path=v["workflow_step_initial_path"], do_ts=v["workflow_step_ts_opt"],
        do_irc=v["workflow_step_irc"], do_vib=v["workflow_step_vib"], do_refine=v["workflow_step_refine"],
        refine_input_on=v["refine_input_on"], pick_optpoints_on=v["pick_optpoints_on"],
        reactant_file=files[0] if pair and len(files) >= 1 else None,
        product_file=files[1] if pair and len(files) >= 2 else None,
        input_file=files[0] if not pair and files else None,
        result_file=None, sample_case=None,
        existing_input=None, existing_result=None, additional_methods=[],
        extra_orbmol_version="v2", extra_tauri_size="l", extra_upet_size="s",
    )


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


def _open_reload_in_submit(sid: str, job: dict, *, container: bool) -> None:
    draft = prepare_reload_same_inputs(
        job,
        views.PATH_SUBMIT_DEFAULTS,
        views.CONCAT_SUBMIT_DEFAULTS,
        container=container,
    )
    st.session_state.pop(f"{sid}_cross_draft", None)
    st.session_state["followup_prefill"] = draft
    st.switch_page("app_pages/submit.py")


def render_followup(session, job, *, preferred=(), frame=None):
    sid = session["session_id"]
    container = independent_workers()
    available = artifact_choices(job)
    reload_records = original_input_records(job)
    has_reload = bool(reload_records)
    is_completed = job.get("status") == "completed"
    from_chemiscope = bool(preferred) or frame is not None

    base_choices = order_artifacts_for_preset(available, preferred=preferred)
    trajectories = (
        [a for a in base_choices if Path(a).suffix.lower() in {".traj", ".extxyz"}]
        if (container and is_completed)
        else []
    )

    options: list[str] = []
    if available:
        options.extend(["Geometry optimization", *PATH_PRESETS, "Single point", "CAT"])
        if trajectories:
            options.append("Cross-backend evaluation")
    if has_reload:
        options.append(RELOAD_PRESET)

    with st.expander(t("Follow-up"), expanded=False):
        header_cols = st.columns([2.4, 1.6], vertical_alignment="center")
        with header_cols[0]:
            status = str(job.get("status") or "-")
            st.caption(f"{job['job_id']} · {status}")
        with header_cols[1]:
            if not from_chemiscope:
                if has_reload:
                    if st.button(
                        t("Reload same inputs in Submit"),
                        icon=":material/replay:",
                        key=f"follow_quick_reload_{sid}_{job['job_id']}",
                        width="stretch",
                    ):
                        try:
                            _open_reload_in_submit(sid, job, container=container)
                        except Exception as exc:
                            st.error(str(exc))
                else:
                    if st.button(
                        t("Open Submit"),
                        icon=":material/upload_file:",
                        key=f"follow_quick_submit_{sid}_{job['job_id']}",
                        width="stretch",
                    ):
                        st.switch_page("app_pages/submit.py")

        if not options:
            st.caption(t("No reusable structures or original inputs were found for this job."))
            return

        if not is_completed and available:
            st.caption(t("Job is not completed. Generated structures and original inputs can still be sent to Submit."))

        effective_preferred: tuple[str, ...] = tuple(preferred)
        if not from_chemiscope and available:
            xyz_list = xyz_artifact_choices(available)
            if xyz_list:
                pref_key = f"follow_pref_xyz_{sid}_{job['job_id']}"
                pref_options = [_AUTO_XYZ_TOKEN, *xyz_list]
                if st.session_state.get(pref_key) not in pref_options:
                    st.session_state[pref_key] = _AUTO_XYZ_TOKEN
                chosen_pref = st.selectbox(
                    t("Preferred .xyz (shared across follow-up)"),
                    pref_options,
                    format_func=lambda value: t("Auto (recommended)") if value == _AUTO_XYZ_TOKEN else value,
                    key=pref_key,
                    help=t(
                        "Choose one .xyz structure to preselect across all Follow-up workflows. "
                        "Auto prioritizes converged TS, IRC endpoints, and optimized structures."
                    ),
                )
                if chosen_pref != _AUTO_XYZ_TOKEN:
                    effective_preferred = (chosen_pref,)

        preset_key = f"follow_{sid}_{job['job_id']}_{frame}_preset"
        if st.session_state.get(preset_key) not in options:
            st.session_state[preset_key] = options[0]
        preset = st.selectbox(
            t("Next calculation"),
            options,
            format_func={v: t(v) for v in options}.get,
            key=preset_key,
        )

        choices = order_artifacts_for_preset(available, preset, preferred=effective_preferred) if available else []
        anchor = choices[0] if choices else "reload"
        key = f"follow_{sid}_{job['job_id']}_{anchor}_{frame}_{preset}"

        if preset == RELOAD_PRESET:
            config = reload_source_configuration(job)
            st.caption(
                f"{views.method_display(job)} · Q={job.get('charge', config.get('CHARGE', 0))} · "
                f"M={job.get('mult', config.get('MULT', 1))} · {job.get('temperature', 298.15)} K"
            )
            for rec in reload_records:
                st.code(f"{rec['artifact']}  ·  {rec['role']} ({rec['original_name']})")
            st.caption(t("Reload the original input files and settings into Submit to edit or rerun immediately."))
        elif preset == "Cross-backend evaluation":
            source = st.selectbox(t("Target trajectory"), trajectories, key=key + "_source")
            model = st.selectbox(t("Evaluation model"), evaluation_models(), key=key + "_model")
            st.caption(t("Fixed structures and electronic state. MLIP evaluations use vacuum."))
        else:
            if preset == "CAT":
                selected = st.multiselect(
                    t("Select trajectories in order"),
                    choices,
                    default=[choices[0]],
                    key=key + "_paths",
                )
                selections = [(a, "All frames", 0) for a in selected]
            elif preset == "Path search":
                cols = st.columns(2)
                selections = []
                for i, label in enumerate(("Reactant", "Product")):
                    with cols[i]:
                        selections.append(
                            _select_frame(
                                key + str(i),
                                t(label),
                                choices,
                                min(i, len(choices) - 1),
                                choices[0],
                                frame if not i else None,
                            )
                        )
            else:
                selections = [
                    _select_frame(
                        key,
                        t("Source structure"),
                        choices,
                        0,
                        choices[0],
                        frame,
                        allow_all=preset == "Single point",
                    )
                ]
            defaults = views.CONCAT_SUBMIT_DEFAULTS if preset in CAT_PRESETS else views.PATH_SUBMIT_DEFAULTS
            config = reload_source_configuration(job)
            values = inherited_values(job, config, preset, defaults, container=container)
            st.caption(
                f"{views.method_display(job)} · Q={values['charge']} · M={values['mult']} · "
                f"{values['temp']} K · Cross: {values['cross_model']}"
            )
            if preset == "IRC from optimized TS":
                st.warning(t("Use only a verified TS at the selected level. TS optimization is skipped."))
            if preset == "Path search":
                st.caption(f"{values['init_path_method']} · Standard")
            st.caption(t("Open Submit to change inherited settings before queuing."))

        cols = st.columns(2)
        edit = cols[0].button(t("Open in Submit"), key=key + "_edit", type="primary")
        now = queue_button(cols[1].button, t("Queue now"), key + "_now")
        if not (edit or now):
            return
        try:
            if preset == RELOAD_PRESET:
                draft = prepare_reload_same_inputs(
                    job,
                    views.PATH_SUBMIT_DEFAULTS,
                    views.CONCAT_SUBMIT_DEFAULTS,
                    container=container,
                )
                if now:
                    if queue_followup(session, draft):
                        st.page_link("app_pages/queue.py", label="Queue")
                    return
                st.session_state.pop(f"{sid}_cross_draft", None)
                st.session_state["followup_prefill"] = draft
            elif preset == "Cross-backend evaluation":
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
