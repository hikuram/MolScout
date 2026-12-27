"""Sidebar controls shared by all pages."""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
from urllib.parse import urlencode, urlsplit, urlunsplit

import streamlit as st

from app_ui.i18n import t, tf

from app_core.backend_settings import method_display, workflow_display
from app_core.paths import WORKER_LOG_FILE
from app_core.session_manager import create_session, list_jobs, list_sessions, touch_session
from app_core.utils import tail_text
from app_ui.log_viewer import render_log_viewer
from app_ui.views import (
    dependency_rows,
    format_app_time,
    format_worker_log_time,
    list_sample_cases,
    sidebar_monitor_fragment,
    cached_selected_jobs_archive,
)

SELECTED_SESSION_STATE_KEY = "selected_session_id"
SESSION_SELECTOR_WIDGET_KEY = "session_selector_id"
SESSION_QUERY_PARAM_KEY = "session"
APPLIED_QUERY_SESSION_STATE_KEY = "selected_session_query_applied"
PENDING_WIDGET_SESSION_STATE_KEY = "selected_session_widget_pending"

DB_SELECTED_SESSION_STATE_KEY = "database_selected_session_id"
DB_SELECTED_JOB_STATE_KEY = "database_selected_job_id"
DB_JOB_SELECTOR_WIDGET_KEY = "database_job_selector_id"
DB_REFRESH_GENERATION_STATE_KEY = "database_refresh_generation"
DB_SESSION_QUERY_PARAM_KEY = "db_session"
DB_JOB_QUERY_PARAM_KEY = "db_job"
DB_JOBS_QUERY_PARAM_KEY = "db_jobs"
DB_QUERY_TARGET_APPLIED_STATE_KEY = "database_query_target_applied"
DB_MULTI_JOB_MODE_STATE_KEY = "database_multi_job_mode"
DB_MULTI_JOB_MODE_WIDGET_KEY = "database_multi_job_mode_widget"
DB_SELECTED_JOB_IDS_STATE_KEY = "database_selected_job_ids"
DB_ARCHIVE_FLAT_STATE_KEY = "database_archive_flat"
DB_ARCHIVE_MERGED_STATE_KEY = "database_archive_merged_csv"
DB_PENDING_MULTI_SELECTION_STATE_KEY = "database_pending_multi_selection"
DB_PENDING_SELECTION_STATE_KEY = "database_pending_selection"
DB_JOB_TABLE_SYNC_STATE_KEY = "database_job_table_sync"


def _supports_param(fn, name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _session_jobs_column_config(job_ids: list[str]) -> dict:
    """Build compact column widths tailored to 3-digit numeric IDs and legacy IDs."""
    max_len = max((len(str(jid)) for jid in job_ids if jid), default=3)
    text_col = st.column_config.TextColumn
    pinned_kw = {"pinned": True} if _supports_param(text_col, "pinned") else {}

    if max_len <= 4:
        job_width: int | str = 58
    elif max_len <= 10:
        job_width = 96
    else:
        job_width = "small"

    return {
        "Job": text_col("Job", width=job_width, **pinned_kw),
        "Method": text_col("Method", width=96),
        "Steps": text_col(
            "Steps",
            width=64,
            help="I=Initial Path, T=TSopt, R=IRC, V=Vibration/Thermo, E=Energy Refinement; -=disabled",
        ),
        "Status": text_col("Status", width=84),
        "Job Note": text_col("Job Note", width="medium"),
    }


def current_query_session_id() -> str:
    """Return the session ID from the current URL query parameter."""
    raw_value = st.query_params.get(SESSION_QUERY_PARAM_KEY)
    if isinstance(raw_value, list):
        raw_value = raw_value[0] if raw_value else ""
    return str(raw_value or "")


def _reset_database_job_selection() -> None:
    """Clear database-page job focus after the shared session changes."""
    st.session_state[DB_SELECTED_JOB_STATE_KEY] = ""
    st.session_state[DB_MULTI_JOB_MODE_STATE_KEY] = False
    st.session_state[DB_MULTI_JOB_MODE_WIDGET_KEY] = False
    st.session_state[DB_SELECTED_JOB_IDS_STATE_KEY] = []
    st.session_state.pop(DB_JOB_TABLE_SYNC_STATE_KEY, None)


def persist_selected_session(session_id: str) -> None:
    """Keep the browser-local session choice and URL params in sync."""
    previous = str(st.session_state.get(SELECTED_SESSION_STATE_KEY) or "")
    normalized = str(session_id or "")
    if previous and previous != normalized:
        _reset_database_job_selection()
    st.session_state[SELECTED_SESSION_STATE_KEY] = normalized
    st.session_state[DB_SELECTED_SESSION_STATE_KEY] = normalized
    st.session_state[APPLIED_QUERY_SESSION_STATE_KEY] = normalized
    if normalized:
        st.query_params[SESSION_QUERY_PARAM_KEY] = normalized
    else:
        st.query_params.pop(SESSION_QUERY_PARAM_KEY, None)


def sync_selected_session_from_widget() -> None:
    """Sync state from sidebar selectbox."""
    selected = st.session_state.get(SESSION_SELECTOR_WIDGET_KEY)
    if selected:
        st.session_state[PENDING_WIDGET_SESSION_STATE_KEY] = str(selected)
        persist_selected_session(str(selected))


def resolve_selected_session_id(sessions: list[dict], *, use_query_param: bool = True) -> str:
    """Resolve active session ID safely for each browser session.

    A just-clicked selectbox value is protected so it cannot be overwritten by
    a stale query parameter during the same rerun. URL values are still honored
    on initial load and when the browser URL changes externally.
    """
    session_ids = [item["session_id"] for item in sessions]
    url_session = current_query_session_id() if use_query_param else ""

    # 1. Trust a widget change that was just delivered by the selectbox callback.
    pending_widget_session = st.session_state.get(PENDING_WIDGET_SESSION_STATE_KEY, "")
    if pending_widget_session in session_ids:
        if url_session == pending_widget_session:
            st.session_state.pop(PENDING_WIDGET_SESSION_STATE_KEY, None)
        persist_selected_session(str(pending_widget_session))
        return str(pending_widget_session)

    # 2. Honor URL only when it has not already been applied. This keeps
    #    initial deep links and browser navigation working without making a
    #    stale URL win over a fresh selectbox change.
    applied_url_session = st.session_state.get(APPLIED_QUERY_SESSION_STATE_KEY)
    if url_session in session_ids and url_session != applied_url_session:
        persist_selected_session(url_session)
        return url_session

    # 3. Prefer the canonical per-browser selection. Database-style pages also
    #    update this state, so page navigation keeps the user's own session.
    local_session = st.session_state.get(SELECTED_SESSION_STATE_KEY)
    if local_session in session_ids:
        persist_selected_session(str(local_session))
        return str(local_session)

    # 4. Fall back to the queue widget state. This primarily preserves state
    #    across hot reloads or older browser sessions where only the widget key
    #    was populated. Fresh widget changes are handled by step 1 above.
    widget_session = st.session_state.get(SESSION_SELECTOR_WIDGET_KEY)
    if widget_session in session_ids:
        persist_selected_session(str(widget_session))
        return str(widget_session)

    # 5. Fallback to first session only when this browser has no valid choice.
    fallback = session_ids[0] if session_ids else ""
    if fallback:
        persist_selected_session(fallback)

    return fallback

@st.dialog(t('Create new session'))
def open_create_session_dialog() -> None:
    owner_label = st.text_input(t('Display name'), value="")
    notes = st.text_input(t('Session notes'), value="")
    if st.button(t(':material/add: Create'), type="primary", width="stretch"):
        session = create_session(owner_label=owner_label or "anonymous", notes=notes)
        persist_selected_session(session["session_id"])
        st.session_state[SESSION_SELECTOR_WIDGET_KEY] = session["session_id"]
        st.rerun()


@st.dialog(t('Environment check'))
def open_dependency_dialog() -> None:
    rows = dependency_rows()
    st.dataframe(
        [
            {
                "package": row["package"],
                "status": row["status"],
                "version": row["version"],
                "import": row["import"],
                "purpose": row["label"],
            }
            for row in rows
        ],
        hide_index=True,
        width="stretch",
    )
    optional_missing = [row["package"] for row in rows if row["status"] == "optional"]
    if optional_missing:
        st.caption(tf(
            "Optional dependencies: {packages}. These are only required for the corresponding features.",
            packages=", ".join(optional_missing),
        ))
    import_notes = [row["note"] for row in rows if row.get("note")]
    if import_notes:
        with st.expander("Import diagnostics", expanded=False):
            st.code("\n".join(import_notes), language="text")


@st.dialog(t('Sample inputs'))
def open_samples_dialog() -> None:
    sample_cases = list_sample_cases()
    if not sample_cases:
        st.info(t('No bundled sample pairs were found under `core/sample_input/`.'))
        return
    for name in sample_cases:
        st.write(f"- `{name}`")


@st.dialog("Worker log")
def open_worker_log_dialog() -> None:
    log_text = tail_text(WORKER_LOG_FILE, max_lines=160) or "No worker log yet."
    render_log_viewer(
        format_worker_log_time(log_text),
        key="worker_log_dialog",
        height=420,
    )


def get_selected_session() -> dict | None:
    """Return the browser-local session selected by the shared sidebar widget."""
    sessions = list_sessions()
    if not sessions:
        return None

    selected = resolve_selected_session_id(sessions)
    return touch_session(str(selected))


def render_session_sidebar(
    *,
    database_mode: bool = False,
    sessions: list[dict] | None = None,
) -> dict | None:
    """Render the one session selector shared by every MolScout page.

    This function is intended to be called from the application entrypoint
    before ``page.run()``. Keeping one widget alive across ``st.navigation``
    page changes makes its state browser-local and stable across pages.
    """
    if sessions is None:
        sessions = list_sessions()

    with st.container(border=True):
        st.markdown("## :material/group_work: Session")
        if not sessions:
            st.info(t('No sessions yet.'))
            if st.button(t(':material/add: Create session'), type="primary", width="stretch"):
                open_create_session_dialog()
            return None

        session_ids = [str(item["session_id"]) for item in sessions]
        selected = resolve_selected_session_id(
            sessions,
            use_query_param=not database_mode,
        )
        widget_selection = st.session_state.get(SESSION_SELECTOR_WIDGET_KEY)
        if widget_selection not in session_ids or widget_selection != selected:
            # This assignment occurs before the widget is created.
            st.session_state[SESSION_SELECTOR_WIDGET_KEY] = selected

        labels = {
            str(item["session_id"]): (
                f"{item['session_id']} | "
                f"jobs {len(item.get('job_order', []))}"
            )
            for item in sessions
        }
        selected_id = st.selectbox(
            t('Select session'),
            session_ids,
            key=SESSION_SELECTOR_WIDGET_KEY,
            format_func=lambda session_id: labels[session_id],
            on_change=sync_selected_session_from_widget,
        )

        # The shared widget is the canonical browser-local choice. Database
        # pages keep a compatibility mirror for their existing job helpers.
        st.session_state[SELECTED_SESSION_STATE_KEY] = selected_id
        st.session_state[DB_SELECTED_SESSION_STATE_KEY] = selected_id

        if st.button(t(':material/add: Add new session'), type="primary", width="stretch"):
            open_create_session_dialog()

        session = touch_session(selected_id)
        jobs = list_jobs(selected_id)
        owner = session.get("owner_label", "anonymous")
        updated = format_app_time(session.get("updated_at"))
        st.caption(f"{owner} · **{len(jobs)}** jobs · {updated}")
        if session.get("notes"):
            st.caption(session["notes"])
        return session


def _query_param_text(key: str) -> str:
    raw_value = st.query_params.get(key)
    if isinstance(raw_value, list):
        raw_value = raw_value[0] if raw_value else ""
    return str(raw_value or "")


def _query_param_values(key: str) -> list[str]:
    """Return every value for a repeated URL query parameter."""
    try:
        raw_values = st.query_params.get_all(key)
    except (AttributeError, TypeError):
        raw_value = st.query_params.get(key)
        if isinstance(raw_value, list):
            raw_values = raw_value
        elif raw_value is None:
            raw_values = []
        else:
            raw_values = [raw_value]

    values: list[str] = []
    seen: set[str] = set()
    for raw_value in raw_values:
        value = str(raw_value or "")
        if value and value not in seen:
            values.append(value)
            seen.add(value)
    return values


def _database_query_token(session_id: str, job_id: str, job_ids: list[str]) -> str:
    return f"{session_id}|{job_id}|{'|'.join(job_ids)}"


def _persist_database_query_target(
    session_id: str,
    job_id: str = "",
    job_ids: list[str] | None = None,
    *,
    sync_job_ids: bool = True,
) -> None:
    """Persist the database deep-link target into the browser URL.

    Session and focused Target Job can be synchronized immediately. Multi-job
    selection is intentionally committed only when ``sync_job_ids`` is true
    (normally the explicit Refresh action), so row-by-row selection does not
    rewrite the address bar on every click.
    """
    if session_id:
        st.query_params[DB_SESSION_QUERY_PARAM_KEY] = session_id
    else:
        st.query_params.pop(DB_SESSION_QUERY_PARAM_KEY, None)
    if job_id:
        st.query_params[DB_JOB_QUERY_PARAM_KEY] = job_id
    else:
        st.query_params.pop(DB_JOB_QUERY_PARAM_KEY, None)

    if sync_job_ids:
        if job_ids is None:
            if bool(st.session_state.get(DB_MULTI_JOB_MODE_STATE_KEY, False)):
                job_ids = [
                    str(selected_job_id)
                    for selected_job_id in st.session_state.get(DB_SELECTED_JOB_IDS_STATE_KEY, [])
                    if str(selected_job_id)
                ]
            else:
                job_ids = []
        else:
            job_ids = [
                str(selected_job_id) for selected_job_id in job_ids if str(selected_job_id)
            ]

        # Repeated query parameters preserve the complete multi-job selection while
        # db_job remains the focused Target Job. Legacy single-job URLs omit db_jobs.
        if job_ids:
            st.query_params[DB_JOBS_QUERY_PARAM_KEY] = job_ids
        else:
            st.query_params.pop(DB_JOBS_QUERY_PARAM_KEY, None)

    committed_job_ids = _query_param_values(DB_JOBS_QUERY_PARAM_KEY)
    st.session_state[DB_QUERY_TARGET_APPLIED_STATE_KEY] = _database_query_token(
        session_id, job_id, committed_job_ids
    )


def _apply_database_query_target(sessions: list[dict]) -> None:
    session_id = _query_param_text(DB_SESSION_QUERY_PARAM_KEY)
    requested_target_job_id = _query_param_text(DB_JOB_QUERY_PARAM_KEY)
    requested_job_ids = _query_param_values(DB_JOBS_QUERY_PARAM_KEY)
    token = _database_query_token(session_id, requested_target_job_id, requested_job_ids)
    applied_token = str(st.session_state.get(DB_QUERY_TARGET_APPLIED_STATE_KEY) or "")
    if token == applied_token:
        # The current URL has already been applied. Local row-selection state is
        # allowed to diverge until the user explicitly commits it with Refresh.
        return

    session_ids = {str(item.get("session_id") or "") for item in sessions}
    if session_id in session_ids:
        jobs = list_jobs(session_id)
        available_job_ids = [str(item.get("job_id") or "") for item in jobs]
        available_job_id_set = set(available_job_ids)
        valid_requested_job_ids = [
            job_id for job_id in requested_job_ids if job_id in available_job_id_set
        ]

        # A database deep link is an explicit browser-local session choice.
        persist_selected_session(session_id)
        # Safe because database targets are prepared before the shared widget
        # is rendered by the application entrypoint.
        st.session_state[SESSION_SELECTOR_WIDGET_KEY] = session_id

        if valid_requested_job_ids:
            target_job_id = (
                requested_target_job_id
                if requested_target_job_id in valid_requested_job_ids
                else valid_requested_job_ids[0]
            )
            st.session_state[DB_SELECTED_JOB_STATE_KEY] = target_job_id
            st.session_state[DB_JOB_SELECTOR_WIDGET_KEY] = target_job_id
            st.session_state[DB_MULTI_JOB_MODE_STATE_KEY] = True
            st.session_state[DB_MULTI_JOB_MODE_WIDGET_KEY] = True
            st.session_state[DB_SELECTED_JOB_IDS_STATE_KEY] = valid_requested_job_ids
            st.session_state[DB_JOB_TABLE_SYNC_STATE_KEY] = {
                "session_id": session_id,
                "job_ids": valid_requested_job_ids,
            }
        elif requested_target_job_id in available_job_id_set:
            st.session_state[DB_SELECTED_JOB_STATE_KEY] = requested_target_job_id
            st.session_state[DB_JOB_SELECTOR_WIDGET_KEY] = requested_target_job_id
            st.session_state[DB_MULTI_JOB_MODE_STATE_KEY] = False
            st.session_state[DB_MULTI_JOB_MODE_WIDGET_KEY] = False
            st.session_state[DB_SELECTED_JOB_IDS_STATE_KEY] = [requested_target_job_id]
            st.session_state[DB_JOB_TABLE_SYNC_STATE_KEY] = {
                "session_id": session_id,
                "job_ids": [requested_target_job_id],
            }

    st.session_state[DB_QUERY_TARGET_APPLIED_STATE_KEY] = token


def database_page_url(
    page_path: str,
    session_id: str,
    job_id: str,
    job_ids: list[str] | None = None,
) -> str:
    """Build an absolute database deep link that opens in a new browser tab."""
    try:
        current_url = str(st.context.url or "")
    except Exception:
        return ""
    if not current_url:
        return ""

    parsed = urlsplit(current_url)
    current_path = parsed.path.rstrip("/")
    if "/" in current_path:
        root_path = current_path.rsplit("/", 1)[0]
    else:
        root_path = ""
    target_path = f"{root_path}/{page_path.lstrip('/')}"
    query_items: list[tuple[str, str]] = [
        (DB_SESSION_QUERY_PARAM_KEY, str(session_id)),
        (DB_JOB_QUERY_PARAM_KEY, str(job_id)),
    ]
    if job_ids:
        seen_job_ids: set[str] = set()
        for selected_job_id in job_ids:
            normalized_job_id = str(selected_job_id or "")
            if not normalized_job_id or normalized_job_id in seen_job_ids:
                continue
            query_items.append((DB_JOBS_QUERY_PARAM_KEY, normalized_job_id))
            seen_job_ids.add(normalized_job_id)
    query = urlencode(query_items)
    return urlunsplit((parsed.scheme, parsed.netloc, target_path, query, ""))


def _database_committed_share_url() -> str:
    """Return a copy-ready URL for the last committed database selection."""
    try:
        current_url = str(st.context.url or "")
    except Exception:
        return ""
    if not current_url:
        return ""

    parsed = urlsplit(current_url)
    query_items: list[tuple[str, str]] = []
    session_id = _query_param_text(DB_SESSION_QUERY_PARAM_KEY)
    job_id = _query_param_text(DB_JOB_QUERY_PARAM_KEY)
    job_ids = _query_param_values(DB_JOBS_QUERY_PARAM_KEY)
    if session_id:
        query_items.append((DB_SESSION_QUERY_PARAM_KEY, session_id))
    if job_id:
        query_items.append((DB_JOB_QUERY_PARAM_KEY, job_id))
    query_items.extend((DB_JOBS_QUERY_PARAM_KEY, selected_job_id) for selected_job_id in job_ids)
    query = urlencode(query_items)
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, query, ""))


def _database_selection_needs_refresh(
    session_id: str,
    job_id: str,
    job_ids: list[str],
    *,
    multi_enabled: bool,
) -> bool:
    """Whether local multi-job state differs from the share URL snapshot."""
    committed_session = _query_param_text(DB_SESSION_QUERY_PARAM_KEY)
    committed_job = _query_param_text(DB_JOB_QUERY_PARAM_KEY)
    committed_job_ids = _query_param_values(DB_JOBS_QUERY_PARAM_KEY)
    desired_job_ids = [str(value) for value in job_ids if str(value)] if multi_enabled else []
    return (
        committed_session != str(session_id or "")
        or committed_job != str(job_id or "")
        or committed_job_ids != desired_job_ids
    )


def _resolve_database_session_id(sessions: list[dict]) -> str:
    """Resolve the database page session from the browser-wide selection.

    Session choice is shared across MolScout pages within one Streamlit browser
    session, while job focus remains specific to the database-style pages.
    """
    session_ids = [str(item["session_id"]) for item in sessions]

    # The browser-wide selection is canonical across Queue/Submit/PySCF and
    # Results/Chemiscope/Data.
    selected = str(st.session_state.get(SELECTED_SESSION_STATE_KEY) or "")
    if selected in session_ids:
        st.session_state[DB_SELECTED_SESSION_STATE_KEY] = selected
        return selected

    # Compatibility fallback for a browser session created by an older build.
    database_selected = str(st.session_state.get(DB_SELECTED_SESSION_STATE_KEY) or "")
    if database_selected in session_ids:
        st.session_state[SELECTED_SESSION_STATE_KEY] = database_selected
        return database_selected

    # Only a browser with no valid prior choice falls back to the newest session.
    fallback = session_ids[0] if session_ids else ""
    if fallback:
        st.session_state[SELECTED_SESSION_STATE_KEY] = fallback
        st.session_state[DB_SELECTED_SESSION_STATE_KEY] = fallback
    return fallback



def _resolve_database_job_id(jobs: list[dict]) -> str:
    job_ids = [str(item["job_id"]) for item in jobs]
    selected = str(st.session_state.get(DB_SELECTED_JOB_STATE_KEY) or "")
    if selected in job_ids:
        return selected

    fallback = job_ids[-1] if job_ids else ""
    if fallback:
        st.session_state[DB_SELECTED_JOB_STATE_KEY] = fallback
    return fallback


def _sync_database_job_from_widget() -> None:
    selected = str(st.session_state.get(DB_JOB_SELECTOR_WIDGET_KEY) or "")
    if selected:
        st.session_state[DB_SELECTED_JOB_STATE_KEY] = selected
        if not bool(st.session_state.get(DB_MULTI_JOB_MODE_STATE_KEY, False)):
            st.session_state[DB_SELECTED_JOB_IDS_STATE_KEY] = [selected]
        session_id = str(st.session_state.get(DB_SELECTED_SESSION_STATE_KEY) or "")
        _persist_database_query_target(session_id, selected, sync_job_ids=False)


def database_selection() -> tuple[str, str]:
    """Return the database sidebar session and focused job selection."""
    return (
        str(st.session_state.get(DB_SELECTED_SESSION_STATE_KEY) or ""),
        str(st.session_state.get(DB_SELECTED_JOB_STATE_KEY) or ""),
    )


def database_job_selection() -> tuple[str, list[str]]:
    """Return the database sidebar session and selected job set."""
    session_id = str(st.session_state.get(DB_SELECTED_SESSION_STATE_KEY) or "")
    focused_job_id = str(st.session_state.get(DB_SELECTED_JOB_STATE_KEY) or "")
    if not bool(st.session_state.get(DB_MULTI_JOB_MODE_STATE_KEY, False)):
        return session_id, [focused_job_id] if focused_job_id else []

    selected_job_ids = [
        str(job_id)
        for job_id in st.session_state.get(DB_SELECTED_JOB_IDS_STATE_KEY, [])
        if str(job_id)
    ]
    return session_id, selected_job_ids


def set_database_selection(session_id: str, job_id: str = "") -> None:
    """Set database browsing state for the next rerun/page render."""
    normalized_session_id = str(session_id or "")
    normalized_job_id = str(job_id or "")
    persist_selected_session(normalized_session_id)
    st.session_state[DB_SELECTED_JOB_STATE_KEY] = normalized_job_id
    st.session_state[DB_MULTI_JOB_MODE_STATE_KEY] = False
    st.session_state[DB_MULTI_JOB_MODE_WIDGET_KEY] = False
    st.session_state[DB_SELECTED_JOB_IDS_STATE_KEY] = [normalized_job_id] if normalized_job_id else []
    st.session_state[DB_JOB_TABLE_SYNC_STATE_KEY] = {
        "session_id": normalized_session_id,
        "job_ids": [normalized_job_id] if normalized_job_id else [],
    }
    _persist_database_query_target(normalized_session_id, normalized_job_id)


def queue_database_selection(
    session_id: str,
    job_ids: list[str],
    *,
    focused_job_id: str = "",
    multi_mode: bool | None = None,
) -> None:
    """Queue a single- or multi-job database selection for the next rerun."""
    normalized: list[str] = []
    seen: set[str] = set()
    for job_id in job_ids:
        value = str(job_id or "")
        if value and value not in seen:
            normalized.append(value)
            seen.add(value)
    st.session_state[DB_PENDING_SELECTION_STATE_KEY] = {
        "session_id": str(session_id or ""),
        "job_ids": normalized,
        "focused_job_id": str(focused_job_id or ""),
        "multi_mode": multi_mode,
    }


def open_in_database_page(
    page_path: str,
    session_id: str,
    job_ids: list[str],
    *,
    focused_job_id: str = "",
    multi_mode: bool | None = None,
) -> None:
    """Queue selection state and switch directly to Results or Chemiscope."""
    queue_database_selection(
        session_id,
        job_ids,
        focused_job_id=focused_job_id,
        multi_mode=multi_mode,
    )
    st.switch_page(page_path)


def set_database_multi_selection(session_id: str, job_ids: list[str]) -> None:
    """Queue a multi-job table selection for the next sidebar render."""
    queue_database_selection(session_id, job_ids, multi_mode=True)


def _apply_pending_database_selection(sessions: list[dict]) -> None:
    pending = st.session_state.pop(DB_PENDING_SELECTION_STATE_KEY, None)
    if pending is None:
        legacy = st.session_state.pop(DB_PENDING_MULTI_SELECTION_STATE_KEY, None)
        if isinstance(legacy, dict):
            pending = {**legacy, "multi_mode": True}
    if not isinstance(pending, dict):
        return

    session_id = str(pending.get("session_id") or "")
    requested_job_ids = [str(job_id) for job_id in pending.get("job_ids", []) if str(job_id)]
    requested_focus = str(pending.get("focused_job_id") or "")
    session_ids = {str(item.get("session_id") or "") for item in sessions}
    if session_id not in session_ids:
        return

    jobs = list_jobs(session_id)
    available_job_ids = {str(item.get("job_id") or "") for item in jobs}
    selected_job_ids = [job_id for job_id in requested_job_ids if job_id in available_job_ids]
    if not selected_job_ids:
        return

    active_job_id = requested_focus if requested_focus in selected_job_ids else selected_job_ids[0]
    requested_multi = pending.get("multi_mode")
    multi_enabled = (len(selected_job_ids) > 1) if requested_multi is None else bool(requested_multi)

    # Clear any stale selectbox callback marker so explicit navigation wins.
    st.session_state.pop(PENDING_WIDGET_SESSION_STATE_KEY, None)
    persist_selected_session(session_id)
    # Safe because pending database state is applied before the shared widget.
    st.session_state[SESSION_SELECTOR_WIDGET_KEY] = session_id
    st.session_state[DB_SELECTED_JOB_STATE_KEY] = active_job_id
    st.session_state[DB_JOB_SELECTOR_WIDGET_KEY] = active_job_id
    st.session_state[DB_MULTI_JOB_MODE_STATE_KEY] = multi_enabled
    st.session_state[DB_MULTI_JOB_MODE_WIDGET_KEY] = multi_enabled
    st.session_state[DB_SELECTED_JOB_IDS_STATE_KEY] = selected_job_ids if multi_enabled else [active_job_id]
    st.session_state[DB_JOB_TABLE_SYNC_STATE_KEY] = {
        "session_id": session_id,
        "job_ids": selected_job_ids if multi_enabled else [active_job_id],
    }
    _persist_database_query_target(
        session_id,
        active_job_id,
        selected_job_ids if multi_enabled else [],
        sync_job_ids=True,
    )


def prepare_database_sidebar_state() -> list[dict]:
    """Apply database deep-link/pending state before the shared widget exists."""
    sessions = list_sessions()
    _apply_database_query_target(sessions)
    _apply_pending_database_selection(sessions)
    return sessions

def _archive_signature(jobs: list[dict], job_ids: tuple[str, ...]) -> tuple[tuple[str, str, str], ...]:
    selected = set(job_ids)
    return tuple(
        (
            str(job.get("job_id") or ""),
            str(job.get("status") or ""),
            str(job.get("updated_at") or job.get("finished_at") or job.get("created_at") or ""),
        )
        for job in jobs
        if str(job.get("job_id") or "") in selected
    )


def _render_multi_job_mode_toggle(session_id: str, active_job_id: str) -> bool:
    previous_enabled = bool(st.session_state.get(DB_MULTI_JOB_MODE_STATE_KEY, False))
    st.session_state.setdefault(DB_MULTI_JOB_MODE_WIDGET_KEY, previous_enabled)
    enabled = bool(
        st.toggle(
            "Select multiple jobs",
            key=DB_MULTI_JOB_MODE_WIDGET_KEY,
        )
    )
    st.session_state[DB_MULTI_JOB_MODE_STATE_KEY] = enabled

    if enabled != previous_enabled:
        selected_job_ids = [active_job_id] if active_job_id else []
        st.session_state[DB_SELECTED_JOB_IDS_STATE_KEY] = selected_job_ids
        if enabled:
            st.session_state[DB_JOB_TABLE_SYNC_STATE_KEY] = {
                "session_id": session_id,
                "job_ids": selected_job_ids,
            }
        else:
            st.session_state.pop(DB_JOB_TABLE_SYNC_STATE_KEY, None)
    elif not enabled:
        st.session_state[DB_SELECTED_JOB_IDS_STATE_KEY] = [active_job_id] if active_job_id else []

    return enabled


def _render_session_jobs_selector(
    session_id: str,
    jobs: list[dict],
    active_job_id: str,
    *,
    multi_enabled: bool,
) -> list[str]:
    job_ids = [str(item.get("job_id") or "") for item in jobs]
    rows = [
        {
            "Job": str(item.get("job_id") or "-"),
            "Method": method_display(item),
            "Steps": workflow_display(item),
            "Status": str(item.get("status") or "-"),
            "Job Note": str(item.get("notes") or ""),
        }
        for item in jobs
    ]
    table_height = min(220, 38 + 35 * len(rows))
    column_config = _session_jobs_column_config(job_ids)
    alt_kw = (
        {"alt": "Session jobs list with ID, method, workflow steps, status, and note."}
        if _supports_param(st.dataframe, "alt")
        else {}
    )

    st.markdown("**Session Jobs**")
    if not multi_enabled:
        st.dataframe(
            rows,
            hide_index=True,
            width="stretch",
            height=table_height,
            column_config=column_config,
            **alt_kw,
        )
        selected_job_ids = [active_job_id] if active_job_id in job_ids else []
        st.session_state[DB_SELECTED_JOB_IDS_STATE_KEY] = selected_job_ids
        return selected_job_ids

    signature = hashlib.sha1("|".join(job_ids).encode("utf-8")).hexdigest()[:12]
    table_key = f"database_session_jobs_{session_id}_{signature}"
    state_selected = [
        str(job_id)
        for job_id in st.session_state.get(DB_SELECTED_JOB_IDS_STATE_KEY, [])
        if str(job_id) in job_ids
    ]
    if not state_selected and active_job_id in job_ids:
        state_selected = [active_job_id]
        st.session_state[DB_SELECTED_JOB_IDS_STATE_KEY] = state_selected

    pending = st.session_state.get(DB_JOB_TABLE_SYNC_STATE_KEY)
    if isinstance(pending, dict) and str(pending.get("session_id") or "") == session_id:
        requested = [str(job_id) for job_id in pending.get("job_ids", [])]
        selected_rows = [index for index, job_id in enumerate(job_ids) if job_id in requested]
        st.session_state[table_key] = {"selection": {"rows": selected_rows}}
        st.session_state.pop(DB_JOB_TABLE_SYNC_STATE_KEY, None)
    elif table_key not in st.session_state and state_selected:
        selected_rows = [index for index, job_id in enumerate(job_ids) if job_id in state_selected]
        st.session_state[table_key] = {"selection": {"rows": selected_rows}}

    selection_event = st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        height=table_height,
        on_select="rerun",
        selection_mode="multi-row",
        key=table_key,
        column_config=column_config,
        **alt_kw,
    )
    raw_selected_rows = selection_event.selection.rows
    selected_rows = [
        index
        for index in raw_selected_rows
        if isinstance(index, int) and 0 <= index < len(job_ids)
    ]
    selected_job_ids = [job_ids[index] for index in selected_rows]
    st.session_state[DB_SELECTED_JOB_IDS_STATE_KEY] = selected_job_ids

    if selected_job_ids:
        focused_job_id = str(st.session_state.get(DB_SELECTED_JOB_STATE_KEY) or "")
        if focused_job_id not in selected_job_ids:
            focused_job_id = selected_job_ids[0]
            st.session_state[DB_SELECTED_JOB_STATE_KEY] = focused_job_id
            st.session_state[DB_JOB_SELECTOR_WIDGET_KEY] = focused_job_id

    # Do not update db_jobs here. Multi-row selection can involve several rapid
    # reruns; the share/deep-link selection is committed explicitly by Refresh.
    return selected_job_ids


def _render_selected_jobs_archive(
    session_id: str,
    jobs: list[dict],
    selected_job_ids: list[str],
) -> None:
    if not selected_job_ids:
        return

    st.caption(f"Selected jobs: {len(selected_job_ids)}")
    with st.expander("Archive options", expanded=False):
        st.session_state.setdefault(DB_ARCHIVE_FLAT_STATE_KEY, True)
        st.session_state.setdefault(DB_ARCHIVE_MERGED_STATE_KEY, True)
        flat = st.toggle("Flat ZIP", key=DB_ARCHIVE_FLAT_STATE_KEY)
        merged = st.toggle("Include merged CSV", key=DB_ARCHIVE_MERGED_STATE_KEY)

    selected_tuple = tuple(selected_job_ids)
    state_key = (
        "database_selected_jobs_archive::"
        + session_id
        + "::"
        + "|".join(selected_tuple)
        + f"::{int(bool(flat))}:{int(bool(merged))}"
    )
    if st.button(
        ":material/folder_zip: Generate ZIP",
        width="stretch",
        key="database_generate_selected_jobs_zip",
    ):
        with st.spinner("Building ZIP..."):
            archive_path = cached_selected_jobs_archive(
                session_id,
                selected_tuple,
                bool(flat),
                bool(merged),
                _archive_signature(jobs, selected_tuple),
            )
        st.session_state[state_key] = archive_path

    archive_raw = st.session_state.get(state_key)
    archive_path = Path(str(archive_raw)) if archive_raw else None
    if archive_path and archive_path.exists():
        st.download_button(
            ":material/download: Download ZIP",
            data=archive_path.read_bytes(),
            file_name=archive_path.name,
            mime="application/zip",
            width="stretch",
            key="database_download_selected_jobs_zip",
        )


def render_database_sidebar(sessions: list[dict] | None = None) -> dict | None:
    """Render database job controls for the shared browser-local session."""
    if sessions is None:
        sessions = list_sessions()

    with st.sidebar:
        with st.container(border=True):
            st.markdown("## :material/database: Database")
            if not sessions:
                st.info(t('No sessions yet.'))
                if st.button(
                    ":material/refresh: Refresh",
                    width="stretch",
                    key="database_refresh_empty",
                ):
                    st.session_state[DB_REFRESH_GENERATION_STATE_KEY] = (
                        int(st.session_state.get(DB_REFRESH_GENERATION_STATE_KEY, 0)) + 1
                    )
                return None

            selected_session_id = _resolve_database_session_id(sessions)
            if not selected_session_id:
                st.info(t('Select a session above.'))
                return None
            st.caption(f"Jobs for `{selected_session_id}`")

            jobs = list_jobs(selected_session_id)
            selected_job = None
            selected_job_ids: list[str] = []
            selected_job_id = ""
            multi_enabled = False
            if jobs:
                job_ids = [str(item["job_id"]) for item in jobs]
                active_job_id = _resolve_database_job_id(jobs)
                multi_enabled = _render_multi_job_mode_toggle(selected_session_id, active_job_id)
                selected_job_ids = _render_session_jobs_selector(
                    selected_session_id,
                    jobs,
                    active_job_id,
                    multi_enabled=multi_enabled,
                )

                job_labels = {
                    str(item["job_id"]): (
                        f"{item['job_id']} | {workflow_display(item)} | "
                        f"{item.get('status') or '-'}"
                    )
                    for item in jobs
                }
                target_options = selected_job_ids if multi_enabled else job_ids
                if multi_enabled:
                    _render_selected_jobs_archive(selected_session_id, jobs, selected_job_ids)

                if target_options:
                    focused_job_id = str(st.session_state.get(DB_SELECTED_JOB_STATE_KEY) or "")
                    if focused_job_id not in target_options:
                        focused_job_id = target_options[0]
                    if st.session_state.get(DB_JOB_SELECTOR_WIDGET_KEY) != focused_job_id:
                        st.session_state[DB_JOB_SELECTOR_WIDGET_KEY] = focused_job_id

                    selected_job_id = st.selectbox(
                        "Target Job",
                        target_options,
                        key=DB_JOB_SELECTOR_WIDGET_KEY,
                        format_func=lambda job_id: job_labels[job_id],
                        on_change=_sync_database_job_from_widget,
                    )
                    st.session_state[DB_SELECTED_JOB_STATE_KEY] = selected_job_id
                    if not multi_enabled:
                        selected_job_ids = [selected_job_id]
                        st.session_state[DB_SELECTED_JOB_IDS_STATE_KEY] = selected_job_ids
                    _persist_database_query_target(
                        selected_session_id, selected_job_id, sync_job_ids=False
                    )
                    selected_job = next(
                        (item for item in jobs if str(item["job_id"]) == selected_job_id),
                        None,
                    )

                    if selected_job:
                        from app_ui.badges import method_badge_md, status_badge_md, workflow_badges_md
                        badge_line = " ".join(
                            part for part in (
                                status_badge_md(selected_job.get("status")),
                                method_badge_md(method_display(selected_job)),
                                workflow_badges_md(selected_job),
                            ) if part
                        )
                        st.markdown(badge_line)
                        exit_label = "-" if selected_job.get("exit_code") is None else selected_job.get("exit_code")
                        files_count = int(selected_job.get("artifact_catalog_count") or 0)
                        st.caption(
                            f"Q={selected_job.get('charge', 0)} · M={selected_job.get('mult', 1)} · "
                            f"Exit: {exit_label} · Files: {files_count} · "
                            f"{format_app_time(selected_job.get('created_at'))}"
                        )
                        if selected_job.get("notes"):
                            st.caption(f"Note: {selected_job['notes']}")

                        with st.expander("Run Settings", expanded=False):
                            st.caption(
                                f"Temperature: {selected_job.get('temperature', 298.15):.2f} K"
                            )
                            st.caption(
                                f"TBLITE: {selected_job.get('tblite_method', 'hybrid')}"
                            )
                            overrides = selected_job.get("config_overrides", {})
                            st.caption(
                                f"Model: {method_display(selected_job)} | "
                                f"Worker: {selected_job.get('worker_kind', '-')} | "
                                f"ALPB: {overrides.get('ALPB_SOLVENT', '-')}"
                            )
                            st.caption(
                                f"TBLITE accuracy: {overrides.get('TBLITE_ACCURACY', '-')}"
                            )
                            st.caption(
                                f"Refine input: {overrides.get('REFINE_INPUT_ON', False)} | "
                                f"Pick opt points: {overrides.get('PICK_OPTPOINTS_ON', True)}"
                            )
                            st.caption(
                                f"Save figures: {overrides.get('SAVE_FIG_ON', True)} | "
                                f"Initial path: {overrides.get('INIT_PATH_METHOD', 'DMF')}"
                            )

                        if selected_job.get("completion_reason") or selected_job.get("status_message"):
                            st.caption(
                                f"Result: {selected_job.get('completion_reason') or '-'}"
                                + (
                                    f" | {selected_job.get('status_message')}"
                                    if selected_job.get("status_message")
                                    else ""
                                )
                            )
                elif multi_enabled:
                    st.caption(t('Select one or more jobs from the Session Jobs table.'))
            else:
                st.session_state[DB_SELECTED_JOB_IDS_STATE_KEY] = []
                st.session_state[DB_MULTI_JOB_MODE_STATE_KEY] = False
                st.session_state[DB_MULTI_JOB_MODE_WIDGET_KEY] = False
                st.session_state.pop(DB_SELECTED_JOB_STATE_KEY, None)
                st.session_state.pop(DB_JOB_SELECTOR_WIDGET_KEY, None)
                st.info(t('This session has no jobs.'))

            if st.button(
                ":material/refresh: Refresh",
                width="stretch",
                key="database_refresh",
                help=t('Reload the database and files from their current state.'),
            ):
                selected_job_id = str(
                    st.session_state.get(DB_SELECTED_JOB_STATE_KEY) or selected_job_id or ""
                )
                committed_job_ids = selected_job_ids if multi_enabled else []
                _persist_database_query_target(
                    selected_session_id,
                    selected_job_id,
                    committed_job_ids,
                    sync_job_ids=True,
                )
                st.session_state[DB_REFRESH_GENERATION_STATE_KEY] = (
                    int(st.session_state.get(DB_REFRESH_GENERATION_STATE_KEY, 0)) + 1
                )

            selected_job_id = str(
                st.session_state.get(DB_SELECTED_JOB_STATE_KEY) or selected_job_id or ""
            )
            if _database_selection_needs_refresh(
                selected_session_id,
                selected_job_id,
                selected_job_ids,
                multi_enabled=multi_enabled,
            ):
                st.caption("Selection changed — Refresh to update Share URL.")

            share_url = _database_committed_share_url()
            if share_url:
                with st.expander("Share URL", expanded=False):
                    st.code(
                        share_url,
                        language=None,
                        wrap_lines=False,
                        height="content",
                    )
            return selected_job


def render_admin_sidebar() -> None:
    st.markdown("## :material/admin_panel_settings: Admin")
    cols = st.columns(2)
    if cols[0].button(t(':material/fact_check: Environment'), width="stretch"):
        open_dependency_dialog()
    if cols[1].button(t(':material/science: Samples'), width="stretch"):
        open_samples_dialog()
    cols = st.columns(2)
    if cols[0].button(":material/article: Log", width="stretch"):
        open_worker_log_dialog()
    cols[1].button(
        ":material/delete_sweep: Cleanup",
        width="stretch",
        disabled=True,
        help=t('Cleanup is disabled during the PostgreSQL migration.'),
    )


def render_queue_sidebar() -> None:
    """Render queue monitoring/admin controls below the shared session widget."""
    with st.sidebar:
        sidebar_monitor_fragment()
        st.divider()
        render_admin_sidebar()


def render_sidebar() -> None:
    """Backward-compatible alias for queue monitoring/admin controls."""
    render_queue_sidebar()
