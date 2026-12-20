"""Results page for the database-selected jobs."""

from __future__ import annotations

import hashlib

import streamlit as st

from app_core.backend_settings import method_display, workflow_display
from app_core.session_manager import get_job, get_session, list_jobs
from app_ui.badges import method_badge_md, priority_badge_md, status_badge_md, workflow_badges_md
from app_ui.chain_controls import render_run_data
from app_ui.followup_panel import render_followup, render_irc_summary
from app_ui.i18n import t
from app_ui.sidebar import (
    database_job_selection,
    database_selection,
    queue_database_selection,
)
from app_ui.views import render_job_detail

st.markdown("## :material/monitoring: Results")
st.caption(t("View jobs, logs, generated outputs, and downloads for the selected session."))

session_id, selected_job_ids = database_job_selection()
_, focused_job_id = database_selection()

if not session_id:
    st.info(t("Select a session from the Database sidebar."))
    st.stop()
if not selected_job_ids:
    st.info(t("Select one or more jobs from the Session Jobs table in the Database sidebar."))
    st.stop()

session = get_session(session_id)
if not session:
    st.warning(t("The selected session does not exist in the database. Use Refresh in the sidebar to reload the options."))
    st.stop()

jobs = list_jobs(session_id)
job_by_id = {str(item.get("job_id") or ""): item for item in jobs}
selected_jobs = [job_by_id[job_id] for job_id in selected_job_ids if job_id in job_by_id]
if not selected_jobs:
    st.warning(t("The selected job does not exist in the database. Use Refresh in the sidebar to reload the options."))
    st.stop()

selected_job_ids = [str(item["job_id"]) for item in selected_jobs]
if focused_job_id not in selected_job_ids:
    focused_job_id = selected_job_ids[0]

job = get_job(session_id, focused_job_id)
if not job:
    st.warning(t("The target job does not exist in the database. Use Refresh in the sidebar to reload the options."))
    st.stop()

job_index = next(
    (index for index, item in enumerate(jobs) if str(item.get("job_id")) == focused_job_id),
    None,
)
if job_index is None:
    jobs = [*jobs, job]
    job_index = len(jobs) - 1

st.set_page_config(page_title="MolScout [Results]")

badge_line = " ".join(
    part
    for part in (
        status_badge_md(job.get("status")),
        priority_badge_md(job),
        f"**`{focused_job_id}`**",
        method_badge_md(method_display(job)),
        workflow_badges_md(job),
    )
    if part
)
st.markdown(badge_line)
st.caption(
    f"Session `{session_id}` / Selected jobs {len(selected_job_ids)} / Target Job `{focused_job_id}`"
)

if len(selected_jobs) > 1:
    sig = hashlib.sha1("|".join(selected_job_ids).encode("utf-8")).hexdigest()[:12]
    table_key = f"results_selected_jobs_table_{session_id}_{sig}"
    focus_tracker_key = f"{table_key}_focused"
    rows_tracker_key = f"{table_key}_rows"
    focused_row_index = selected_job_ids.index(focused_job_id)

    # Keep table highlight aligned when Target Job is changed from the sidebar.
    if st.session_state.get(focus_tracker_key) != focused_job_id:
        st.session_state[table_key] = {"selection": {"rows": [focused_row_index]}}
        st.session_state[focus_tracker_key] = focused_job_id
        st.session_state[rows_tracker_key] = [focused_row_index]

    selection = st.dataframe(
        [
            {
                "Target": "▶" if str(item.get("job_id")) == focused_job_id else "",
                "Job": str(item.get("job_id") or "-"),
                "Method": method_display(item),
                "Workflow": workflow_display(item),
                "Status": str(item.get("status") or "-"),
                "Job Note": str(item.get("notes") or ""),
            }
            for item in selected_jobs
        ],
        hide_index=True,
        width="stretch",
        height=min(210, 36 + 35 * len(selected_jobs)),
        on_select="rerun",
        selection_mode="single-row",
        key=table_key,
    )
    chosen_rows = [
        idx
        for idx in selection.selection.rows
        if isinstance(idx, int) and 0 <= idx < len(selected_job_ids)
    ]
    if chosen_rows != st.session_state.get(rows_tracker_key):
        st.session_state[rows_tracker_key] = chosen_rows
        if chosen_rows:
            chosen_job_id = selected_job_ids[chosen_rows[0]]
            if chosen_job_id != focused_job_id:
                queue_database_selection(
                    session_id,
                    selected_job_ids,
                    focused_job_id=chosen_job_id,
                    multi_mode=True,
                )
                st.rerun()

if job.get("parent_job_id"):
    st.caption(f"Follow-up · {job['parent_job_id']} · {job.get('source_artifact', '')}")

render_irc_summary(job)
render_run_data(job)
render_job_detail(session_id, job, jobs, job_index, show_summary=False)
render_followup(session, job)
