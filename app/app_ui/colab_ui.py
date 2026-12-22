"""Streamlit UI helpers for the non-persistent Colab Drive sync toggle."""
from __future__ import annotations

from typing import Any

import streamlit as st

from app_core.backend_settings import method_display
from app_core.colab_bridge import (
    COLAB_ACTIVE_STATUSES,
    cancel_colab_pending,
    clear_colab_export_target,
    colab_queue_counts,
    default_sync_dir,
    ensure_sync_dirs,
    set_colab_export_target,
    sync_colab_results,
)
from app_core.session_manager import list_jobs
from app_ui.badges import method_badge_md, status_badge_md, workflow_badges_md
from app_ui.i18n import t

# Browser-tab-only keys (intentionally never persisted to PostgreSQL).
COLAB_ENABLED_KEY = "_molscout_colab_mode_enabled"
COLAB_SYNC_DIR_KEY = "_molscout_colab_sync_dir"
COLAB_LAST_SYNC_KEY = "_molscout_colab_last_sync"


def is_colab_mode() -> bool:
    """Return whether Colab Drive export/sync mode is active in this browser session."""
    return bool(st.session_state.get(COLAB_ENABLED_KEY, False))


def colab_sync_dir_value() -> str:
    """Return the configured Colab sync folder path for this browser session."""
    value = st.session_state.get(COLAB_SYNC_DIR_KEY)
    if not value:
        value = default_sync_dir()
        st.session_state[COLAB_SYNC_DIR_KEY] = value
    return str(value).strip()


def sync_colab_context_for_run() -> None:
    """Propagate this browser session's toggle into the current rerun's ContextVar."""
    if is_colab_mode():
        set_colab_export_target(colab_sync_dir_value())
    else:
        clear_colab_export_target()


def sync_colab_on_page_load() -> dict[str, list[Any]] | None:
    """Auto-import finished Colab bundles when Colab mode is ON."""
    if not is_colab_mode():
        return None
    sync_dir = colab_sync_dir_value()
    try:
        result = sync_colab_results(sync_dir, delete_after_import=True)
    except Exception as exc:
        st.session_state[COLAB_LAST_SYNC_KEY] = {"errors": [str(exc)]}
        return None
    st.session_state[COLAB_LAST_SYNC_KEY] = result
    return result


def render_colab_submit_banner() -> None:
    """Display a clear indicator on Submit pages while Colab export mode is active."""
    if not is_colab_mode():
        return
    sync_dir = colab_sync_dir_value()
    try:
        ensure_sync_dirs(sync_dir)
    except Exception as exc:
        st.error(f"Colab sync folder error: {exc}")
        return
    st.info(
        f"**Colab sync mode ON** — Submitting exports a recipe bundle to `{sync_dir}/queue/pending` "
        "(supported backends: `orbmol`, `orbmol+alpb`, `pyscf`, `pyscf_high`, MF-SCAN)."
    )


def render_colab_sidebar() -> None:
    """Render the non-persistent Colab toggle and sync controls in the shared sidebar."""
    with st.container(border=True):
        enabled = st.toggle(
            t("Colab sync mode"),
            value=bool(st.session_state.get(COLAB_ENABLED_KEY, False)),
            key=COLAB_ENABLED_KEY,
            help=t(
                "Session-only switch. Export submitted jobs to the Google Drive sync folder "
                "and auto-import finished Colab results into Results / Chemiscope."
            ),
        )
        if not enabled:
            clear_colab_export_target()
            return

        if COLAB_SYNC_DIR_KEY not in st.session_state:
            st.session_state[COLAB_SYNC_DIR_KEY] = default_sync_dir()

        sync_dir = st.text_input(
            t("Colab sync folder"),
            key=COLAB_SYNC_DIR_KEY,
            help=t("Container path mounted to your Google Drive sync directory."),
        ).strip()

        set_colab_export_target(sync_dir)

        try:
            ensure_sync_dirs(sync_dir)
            counts = colab_queue_counts(sync_dir)
        except Exception as exc:
            st.error(str(exc))
            return

        st.caption(
            f"Pending: **{counts['pending']}** · Running: **{counts['running']}** · "
            f"Done: **{counts['done']}** · Failed: **{counts['failed']}**"
        )

        if st.button(
            t(":material/sync: Sync Colab now"),
            key="colab_sidebar_sync_now",
            width="stretch",
        ):
            summary = sync_colab_results(sync_dir, delete_after_import=True)
            st.session_state[COLAB_LAST_SYNC_KEY] = summary
            st.rerun()

        last = st.session_state.get(COLAB_LAST_SYNC_KEY)
        if isinstance(last, dict):
            imported = last.get("imported") or []
            errors = last.get("errors") or []
            if imported:
                st.success(f"Imported {len(imported)} Colab job(s) and cleaned Drive.")
            for err in errors:
                st.warning(err)


def render_colab_queue_panel(session_id: str) -> None:
    """Show Colab pending/running jobs on the Queue page."""
    jobs = list_jobs(session_id) if session_id else []
    active = [job for job in jobs if job.get("status") in COLAB_ACTIVE_STATUSES]
    if not is_colab_mode() and not active:
        return

    st.markdown("### :material/cloud_sync: Colab Sync Queue")
    if is_colab_mode():
        st.caption(f"Sync folder: `{colab_sync_dir_value()}`")
    if not active:
        st.caption(t("No pending or running Colab jobs in this session."))
        return

    for job in active:
        cols = st.columns([4, 1])
        with cols[0]:
            st.markdown(
                f"{status_badge_md(job.get('status'))} **`{job['job_id']}`** "
                f"{method_badge_md(method_display(job))} {workflow_badges_md(job)}"
            )
            if job.get("status_message"):
                st.caption(job["status_message"])
        with cols[1]:
            if job.get("status") == "colab_pending":
                target_dir = job.get("colab_sync_dir") or colab_sync_dir_value()
                if st.button(
                    t("Cancel"),
                    key=f"cancel_colab_{session_id}_{job['job_id']}",
                    width="stretch",
                ):
                    if cancel_colab_pending(job, target_dir):
                        st.rerun()
                    else:
                        st.warning(t("Job already picked up by Colab."))
