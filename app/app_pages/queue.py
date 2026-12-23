"""Queue page."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from app_core.job_runner import molscout_log_candidates
from app_core.utils import tail_text
from app_ui.i18n import t
from app_ui.log_viewer import render_log_viewer
from app_ui.sidebar import get_selected_session
from app_ui.colab_ui import render_colab_queue_panel
from app_ui.views import (
    render_queue_panel,
    render_recent_finished_panel,
    render_session_overview,
)

st.set_page_config(page_title="MolScout [Queue]")
st.markdown("## :material/lan: Queue")
st.caption(t("View the shared queue, recently finished jobs, and the selected session overview."))

session = get_selected_session()
selected_session_id = str(session["session_id"]) if session else ""

queue_jobs = render_queue_panel()
render_colab_queue_panel(selected_session_id, queue_jobs)

st.divider()
render_recent_finished_panel(selected_session_id)

st.divider()
st.markdown("### :material/terminal: Running Logs")
running_jobs = [job for job in queue_jobs if job["status"] in {"running", "colab_running"}]
if not running_jobs:
    st.caption(t("No job is currently running."))
for job in running_jobs:
    st.markdown(f"**Job ID:** `{job['job_id']}` (Session: `{job['session_id']}`)")
    if job["status"] == "colab_running":
        log_path = Path(job["stdout_log"])
        if not log_path.is_file():
            st.caption(t("Waiting for the Colab log."))
            continue
        label = log_path.name
    else:
        output_dir = Path(job["output_dir"])
        log_path = next((p for p in molscout_log_candidates(output_dir) if p.is_file()), None)
        if log_path is None:
            st.caption(t("molscout.log has not been generated yet."))
            continue
        label = log_path.relative_to(output_dir)
    st.caption(f"log file: `{label}`")
    render_log_viewer(
        tail_text(log_path, max_lines=500) or "(empty file)",
        key=f"queue_running_log_{job['session_id']}_{job['job_id']}",
        height=300,
    )

st.divider()
st.markdown(t("### :material/group_work: Selected session"))
if session:
    render_session_overview(session)
else:
    st.info(t("Create a session from the sidebar."))
