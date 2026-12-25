"""Submit source selection and lossless workflow changes."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path

import streamlit as st
from ase.io.trajectory import Trajectory

from input_validation import parse_xyz_frames_strict

from app_core.config import WORKFLOW_LABELS
from app_ui.i18n import t, tf


def memory_file(name, data):
    stream = BytesIO(data)
    stream.name = name
    return stream


def xyz_input(prefix, name, *, disabled=False):
    text = st.text_area(name, height=175, key=f"{prefix}_xyz_{name}", disabled=disabled,
                        placeholder="2\nH2\nH 0 0 0\nH 0 0 0.74")
    if not disabled and text.strip():
        return memory_file(name, text.lstrip("\ufeff\r\n").encode("utf-8"))
    return None


def require_one_frame(source, label):
    """Check the complete file before a single-TS or endpoint submission."""
    if source.name.lower().endswith(".traj"):
        with Trajectory(str(source) if isinstance(source, Path) else source) as frames:
            count = len(frames)
    else:
        data = source.read_bytes() if isinstance(source, Path) else source.getvalue()
        count = len(parse_xyz_frames_strict(data, label=label))
    if count != 1:
        raise ValueError(f"{label}: {t('Exactly one structure is required.')} ({count})")


def _input_keys(sid):
    for suffix in ("reactant", "product", "input", "fig_input", "fig_csv", "sample",
                   "existing", "fig_existing_input", "fig_existing_csv", "cat_upload",
                   "cat_existing", "xyz_reactant.xyz", "xyz_product.xyz", "xyz_input.xyz",
                   "cat_xyz_input.xyz", "followup"):
        yield f"{sid}_{suffix}"


def guard_change(sid, key, previous):
    state = st.session_state
    target = state[key]
    state.pop(f"{sid}_pending_change", None)
    if not target:
        state[key] = previous
        return
    if key == f"{sid}_preset" and WORKFLOW_LABELS[previous]["input_mode"] == WORKFLOW_LABELS[target]["input_mode"]:
        return
    if any(state.get(k) for k in _input_keys(sid)):
        state[f"{sid}_pending_change"] = (key, target)
        state[key] = previous


def request_reset(sid, key, preset, default_preset):
    if (WORKFLOW_LABELS[preset]["input_mode"] != WORKFLOW_LABELS[default_preset]["input_mode"]
            and any(st.session_state.get(k) for k in _input_keys(sid))):
        st.session_state[f"{sid}_pending_change"] = (key, True)
    else:
        st.session_state[key] = True


def _finish_change(sid, accept):
    state = st.session_state
    key, value = state.pop(f"{sid}_pending_change")
    if accept:
        for k in _input_keys(sid):
            state.pop(k, None)
        state.pop(f"{sid}_source_mode", None)
        state.pop(f"{sid}_cat_source_mode", None)
        state[key] = value


def change_warning(sid):
    pending = st.session_state.get(f"{sid}_pending_change")
    if pending:
        st.warning(tf("Switching to {target} clears the current input.", target=t("Reset") if pending[1] is True else pending[1]))
        cols = st.columns(2)
        for col, accept, label in zip(cols, (True, False), ("Switch and clear", "Cancel")):
            col.button(t(label), key=f"{sid}_change_{accept}", on_click=_finish_change, args=(sid, accept))


def activate_followup(session):
    from app_ui.views import (concat_submit_state_keys, path_submit_state_keys,
                              sync_submit_default_trackers)
    sid = session["session_id"]
    state = st.session_state
    draft = state.pop("followup_prefill", None)
    if draft and draft["session_id"] != sid:
        st.error(t("The source session has changed. Select the source again."))
        return
    if not draft:
        if f"{sid}_submit_view" not in state:
            state.pop(f"{sid}_followup", None)
            state.pop(f"{sid}_pending_change", None)
        return
    for key in _input_keys(sid):
        state.pop(key, None)
    for key in list(state):
        if key.startswith(f"{sid}_additional_primary_"):
            state.pop(key)
    state.pop(f"{sid}_pending_change", None)
    state[f"{sid}_session_profile"] = False
    state[f"{sid}_followup"] = draft
    cat = draft["cat"]
    prefix = f"{sid}_cat" if cat else sid
    state[f"{sid}_submit_view"] = t("CAT / Batch" if cat else "Path / TS")
    state[f"{prefix}_source_mode"] = t("Follow-up")
    state[f"{prefix}_note"] = draft["name"]
    keys = concat_submit_state_keys(sid) if cat else path_submit_state_keys(sid)
    for name, key in keys.items():
        state[key] = draft["values"][name]
    if not cat:
        state[f"{sid}_from_ts"] = (
            draft["preset"] == "IRC from optimized TS" or bool(draft.get("irc_from_ts"))
        )
        sync_submit_default_trackers(sid, draft["values"]["preset"])


def show_snapshot(draft):
    st.caption(f"{draft['parent_job_id']} · {t(draft['preset'])}")
    for source in draft["sources"]:
        if "frame" in source:
            detail = f"#{source['frame']}"
        elif "frames" in source:
            detail = f"{source['frames']} frames"
        else:
            detail = str(source.get("role") or "original input")
        st.code(f"{source['artifact']}  ·  {detail}")
    if draft["pyscf_config"]:
        use_session = st.checkbox(t("Use the current session PySCF profile instead"),
                                  key=f"{draft['session_id']}_session_profile")
        with st.expander(t("Inherited PySCF profile")):
            st.json(draft["pyscf_config"])
        if use_session:
            draft = {**draft, "pyscf_config": None}
    else:
        st.caption(t("No parent profile available. Using the session PySCF profile."))
    return draft, [memory_file(*item) for item in draft["files"]]


def _accept_click(counter, generation):
    # A retry from the same rendered button carries the previous generation.
    if st.session_state.get(counter, 0) == generation:
        st.session_state[counter] = generation + 1
        st.session_state[counter + "_clicked"] = True


def queue_button(widget, label, scope, **kwargs):
    """Consume one click per rendered button, allowing deliberate resubmission."""
    counter = "_queue_generation_" + scope
    generation = st.session_state.get(counter, 0)
    widget(label, key=f"enqueue_{scope}_{generation}", on_click=_accept_click,
           args=(counter, generation), **kwargs)
    return st.session_state.pop(counter + "_clicked", False)
