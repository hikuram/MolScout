"""Streamlit UI helpers for the 3-mode Colab Drive sync sidebar and banners."""
from __future__ import annotations

from typing import Any

import streamlit as st

from app_core.colab_bridge import (
    clear_colab_export_target,
    colab_mode,
    colab_queue_counts,
    default_sync_dir,
    ensure_sync_dirs,
    set_colab_export_target,
    sync_colab_results,
    retry_interrupted,
)
from app_ui.i18n import t

# Browser-tab-only keys (intentionally never persisted to PostgreSQL).
COLAB_ENABLED_KEY = "_molscout_colab_mode_enabled"
COLAB_SYNC_DIR_KEY = "_molscout_colab_sync_dir"
COLAB_LAST_SYNC_KEY = "_molscout_colab_last_sync"


def is_colab_mode() -> bool:
    """Return whether Colab export/sync is active in this browser session."""
    mode = colab_mode()
    if mode == "off":
        return False
    if mode == "only":
        return True
    return bool(st.session_state.get(COLAB_ENABLED_KEY, False))


def independent_workers() -> bool:
    import os
    return is_colab_mode() or os.environ.get("MOLSCOUT_EXECUTION_MODE") == "container"


def evaluation_models() -> list[str]:
    from app_core.additional_settings import MODELS
    from app_core.colab_bridge import COLAB_SUPPORTED_UI_METHODS
    if not is_colab_mode():
        return list(MODELS)
    return [name for name, (method, _) in MODELS.items() if method in COLAB_SUPPORTED_UI_METHODS]


def colab_sync_dir_value() -> str:
    """Return the configured Colab sync folder path for this browser session."""
    value = st.session_state.get(COLAB_SYNC_DIR_KEY)
    if not value:
        value = default_sync_dir()
        st.session_state[COLAB_SYNC_DIR_KEY] = value
    return str(value).strip()


def sync_colab_context_for_run() -> None:
    """Propagate this browser session's Colab state into the current rerun's ContextVar."""
    if is_colab_mode():
        set_colab_export_target(colab_sync_dir_value())
    else:
        clear_colab_export_target()


def sync_colab_on_page_load() -> dict[str, list[Any]] | None:
    """Auto-import finished Colab bundles when Colab mode is active."""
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
    mode_label = t("Colab-only mode") if colab_mode() == "only" else t("Colab sync mode ON")
    st.info(
        f"Jobs will be exported to `{sync_dir}/queue/pending` "
        "(supported backends: `so3lr-tauri`, `orbmol`, `orbmol+alpb`, `upet-omol`, "
        "`hyff-mol-pro`, `pyscf`, `pyscf_high`, MF-SCAN).",
        icon=":material/cloud_upload:",
    )
    st.caption(mode_label)


def render_colab_sidebar() -> None:
    """Render the compact Colab sidebar control for 'off', 'optional', and 'only' modes."""
    mode = colab_mode()
    if mode == "off":
        clear_colab_export_target()
        return

    with st.container(border=True):
        if mode == "only":
            st.markdown(":violet-badge[:material/cloud_sync: Colab Only]")
            active = True
        else:
            active = st.toggle(
                t("Colab sync mode"),
                value=bool(st.session_state.get(COLAB_ENABLED_KEY, False)),
                key=COLAB_ENABLED_KEY,
                help=t(
                    "Session-only switch. Export submitted jobs to the Google Drive sync folder "
                    "and auto-import finished Colab results into Results / Chemiscope."
                ),
            )

        if not active:
            clear_colab_export_target()
            return

        if COLAB_SYNC_DIR_KEY not in st.session_state:
            st.session_state[COLAB_SYNC_DIR_KEY] = default_sync_dir()

        sync_dir = colab_sync_dir_value()
        set_colab_export_target(sync_dir)

        mount_error = ""
        counts = None
        try:
            ensure_sync_dirs(sync_dir)
            counts = colab_queue_counts(sync_dir)
        except Exception as exc:
            mount_error = str(exc)

        if counts is not None:
            st.caption(
                f"Pending: **{counts['pending']}** · Running: **{counts['running']}** · "
                f"Done: **{counts['done']}** · Failed: **{counts['failed']}**"
            )
            if st.button(
                t("Sync Colab now"),
                icon=":material/sync:",
                key="colab_sidebar_sync_now",
                width="stretch",
            ):
                summary = sync_colab_results(sync_dir, delete_after_import=True)
                st.session_state[COLAB_LAST_SYNC_KEY] = summary
                st.rerun()
        else:
            st.error(mount_error)

        # Keep the path input tucked away unless the user opens it or there is a mount error.
        with st.expander(t("Sync folder"), expanded=bool(mount_error), icon=":material/folder:"):
            updated_dir = st.text_input(
                t("Colab sync folder"),
                key=COLAB_SYNC_DIR_KEY,
                help=t("Container path mounted to your Google Drive sync directory."),
            ).strip()
            if updated_dir != sync_dir:
                set_colab_export_target(updated_dir)

        last = st.session_state.get(COLAB_LAST_SYNC_KEY)
        if isinstance(last, dict):
            imported = last.get("imported") or []
            errors = last.get("errors") or []
            if imported:
                st.success(f"Imported {len(imported)} job(s).")
            if last.get("in_progress"):
                st.caption(t("Waiting for complete Drive files.") + f" ({len(last['in_progress'])})")
            if last.get("orphaned"):
                st.warning(t("Unmatched Colab results were kept on Drive.") + " " + ", ".join(last["orphaned"]))
            for err in errors:
                st.warning(err)


def render_colab_queue_panel(session_id: str, jobs: list[dict]) -> None:
    if not session_id or not is_colab_mode():
        return
    for job in jobs:
        if job.get("session_id") != session_id or job.get("status") != "colab_running" or not job.get("colab_stale"):
            continue
        key = job["execution_request_id"]
        st.warning(f"{job['job_id']} · " + t("No Colab heartbeat for over 10 minutes. Check the runtime and Drive sync."))
        confirmed = st.checkbox(t("I confirmed the old runtime stopped and no results are uploading."), key=f"stop_{key}")
        if st.button(t("Retry interrupted Colab job"), key=f"retry_{key}", disabled=not confirmed):
            try:
                retry_interrupted(job, colab_sync_dir_value())
            except Exception as exc:
                st.error(str(exc))
            else:
                st.rerun()
