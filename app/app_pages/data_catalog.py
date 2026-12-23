"""Cross-session artifact catalog and storage diagnostics."""

from __future__ import annotations

import csv
import hashlib
import io
from datetime import datetime, timedelta, timezone

import streamlit as st

from app_ui.i18n import t, tf

from app_core.artifact_manager import (
    artifact_path,
    diagnose_artifact_catalog,
    scan_all_artifacts,
)
from app_core.backend_settings import method_display, workflow_display
from app_core.database import (
    artifact_filter_values,
    artifact_summary,
    list_recent_jobs,
    search_artifact_records,
)
from app_core.session_manager import list_sessions
from app_ui.badges import method_badge_md, priority_badge_md, status_badge_md, workflow_badges_md
from app_ui.sidebar import (
    database_page_url,
    database_selection,
    open_in_database_page,
    set_database_multi_selection,
)
from app_ui.views import format_app_time

MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024
DIAGNOSTIC_STATE_KEY = "artifact_catalog_diagnostic"


def format_bytes(value: int) -> str:
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{int(value)} B"


def issues_csv(issues: list[dict]) -> bytes:
    output = io.StringIO()
    fieldnames = ["issue", "session_id", "job_id", "relative_path", "detail"]
    writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(issues)
    return output.getvalue().encode("utf-8-sig")


def render_summary() -> None:
    summary = artifact_summary()
    cols = st.columns(5)
    cols[0].metric("Indexed Files", summary["artifact_count"])
    cols[1].metric("Indexed File Size", format_bytes(summary["available_bytes"]))
    cols[2].metric("Missing Files", summary["missing_count"])
    cols[3].metric("Sessions", summary["session_count"])
    cols[4].metric("Jobs", summary["job_count"])



def render_catalog() -> None:
    render_summary()
    filter_values = artifact_filter_values()
    sessions = list_sessions()
    session_ids = [str(item["session_id"]) for item in sessions]

    st.markdown(t('### :material/search: Cross-session search'))
    row1 = st.columns([2.5, 1.5, 1.3])
    search_text = row1[0].text_input(
        t('Search'),
        placeholder=t('Filename, path, job name, job note, workflow, method, owner'),
    )
    selected_session = row1[1].selectbox(
        t('Session'),
        [""] + session_ids,
        format_func=lambda value: t('All') if not value else value,
    )
    selected_type = row1[2].selectbox(
        t('File type'),
        [""] + filter_values["artifact_types"],
        format_func=lambda value: t('All') if not value else value,
    )

    row2 = st.columns([1.3, 1.3, 1])
    availability = row2[0].selectbox(
        t('File status'),
        ["", "available", "missing"],
        index=1,
        format_func=lambda value: {"": t('All'), "available": t('Available'), "missing": t('Missing')}[value],
    )
    job_status = row2[1].selectbox(
        t('Job status'),
        [""] + filter_values["job_statuses"],
        format_func=lambda value: t('All') if not value else value,
    )
    limit = row2[2].selectbox(t('Result limit'), [100, 300, 500, 1000], index=2)

    records = search_artifact_records(
        text=search_text,
        session_id=selected_session,
        artifact_type=selected_type,
        availability_status=availability,
        job_status=job_status,
        limit=limit,
    )
    st.caption(tf(
        "Showing {count} records. File contents are not stored in the database; entries reference files under the data directory.",
        count=len(records),
    ))

    table_rows = [
        {
            "modified": format_app_time(item.get("modified_at")),
            "session": item["session_id"],
            "job": item.get("job_id") or "-",
            "status": item.get("job_status") or "-",
            "Job Note": item.get("job_notes") or "",
            "workflow": item.get("workflow") or "-",
            "method": item.get("method") or "-",
            "type": item["artifact_type"],
            "role": item["artifact_role"],
            "size": format_bytes(item["size_bytes"]),
            "file": item["filename"],
            "path": item["relative_path"],
            "availability": item["availability_status"],
        }
        for item in records
    ]
    selection = st.dataframe(
        table_rows,
        hide_index=True,
        width="stretch",
        height=460,
        on_select="rerun",
        selection_mode="multi-row",
        key="artifact_catalog_search_results",
    )

    if not records:
        return

    path_options = [item["relative_path"] for item in records]
    selected_rows = [
        index
        for index in selection.selection.rows
        if isinstance(index, int) and 0 <= index < len(records)
    ]
    if selected_rows:
        st.session_state["artifact_catalog_selected_path"] = records[selected_rows[0]]["relative_path"]
    if st.session_state.get("artifact_catalog_selected_path") not in path_options:
        st.session_state["artifact_catalog_selected_path"] = path_options[0]

    selected_jobs: list[dict] = []
    seen_jobs: set[tuple[str, str]] = set()
    for index in selected_rows:
        item = records[index]
        session_id = str(item.get("session_id") or "")
        job_id = str(item.get("job_id") or "")
        key = (session_id, job_id)
        if not session_id or not job_id or key in seen_jobs:
            continue
        seen_jobs.add(key)
        selected_jobs.append(item)

    if selected_rows:
        st.caption(
            f"Selected artifacts: {len(selected_rows)} | Selected jobs: {len(selected_jobs)}"
        )

    if selected_jobs:
        st.markdown("### :material/open_in_new: Selected Jobs")
        st.caption("Each link opens in a new browser tab with an independent Database context.")
        for index, item in enumerate(selected_jobs):
            session_id = str(item.get("session_id") or "")
            job_id = str(item.get("job_id") or "")
            info_col, results_col, chemiscope_col = st.columns([2.4, 1, 1])
            note = str(item.get("job_notes") or "")
            info_col.markdown(
                f"`{job_id}`  \n{session_id} | {item.get('workflow') or '-'} | {item.get('job_status') or '-'}"
                + (f"  \nJob Note: {note}" if note else "")
            )
            results_url = database_page_url("results", session_id, job_id)
            chemiscope_url = database_page_url("chemiscope", session_id, job_id)
            if results_url:
                results_col.link_button(
                    "Results",
                    results_url,
                    icon=":material/open_in_new:",
                    width="stretch",
                )
            else:
                results_col.button(
                    "Results",
                    disabled=True,
                    width="stretch",
                    key=f"artifact_results_link_unavailable_{index}",
                )
            if chemiscope_url:
                chemiscope_col.link_button(
                    "Chemiscope",
                    chemiscope_url,
                    icon=":material/open_in_new:",
                    width="stretch",
                )
            else:
                chemiscope_col.button(
                    "Chemiscope",
                    disabled=True,
                    width="stretch",
                    key=f"artifact_chemiscope_link_unavailable_{index}",
                )

        selected_sessions = {str(item.get("session_id") or "") for item in selected_jobs}
        if len(selected_sessions) == 1:
            archive_session_id = next(iter(selected_sessions))
            archive_job_ids = [str(item.get("job_id") or "") for item in selected_jobs]
            if len(archive_job_ids) > 1:
                target_job_id = archive_job_ids[0]
                multi_results_url = database_page_url(
                    "results",
                    archive_session_id,
                    target_job_id,
                    archive_job_ids,
                )
                multi_chemiscope_url = database_page_url(
                    "chemiscope",
                    archive_session_id,
                    target_job_id,
                    archive_job_ids,
                )
                multi_cols = st.columns(2)
                if multi_results_url:
                    multi_cols[0].link_button(
                        "Open selected in Results",
                        multi_results_url,
                        icon=":material/open_in_new:",
                        width="stretch",
                    )
                if multi_chemiscope_url:
                    multi_cols[1].link_button(
                        "Open selected in Chemiscope",
                        multi_chemiscope_url,
                        icon=":material/open_in_new:",
                        width="stretch",
                    )

            if st.button(
                ":material/checklist: Select jobs in sidebar",
                width="stretch",
                key="artifact_use_selected_jobs_for_archive",
            ):
                set_database_multi_selection(archive_session_id, archive_job_ids)
                st.rerun()
        else:
            st.caption("Sidebar job selection is session-scoped; selected jobs span multiple sessions.")

    st.markdown(t('### :material/draft: File details'))
    selected_path = st.selectbox(
        t('Selected file'),
        path_options,
        key="artifact_catalog_selected_path",
        format_func=lambda value: value,
    )
    selected = next(item for item in records if item["relative_path"] == selected_path)
    cols = st.columns(4)
    cols[0].metric("Artifact Type", selected["artifact_type"])
    cols[1].metric("Role", selected["artifact_role"])
    cols[2].metric("File Size", format_bytes(selected["size_bytes"]))
    cols[3].metric("Status", selected["availability_status"])
    st.code(selected["relative_path"], language="text")

    target_job_id = str(selected.get("job_id") or "")
    if target_job_id:
        target_session_id = str(selected.get("session_id") or "")
        results_url = database_page_url("results", target_session_id, target_job_id)
        chemiscope_url = database_page_url("chemiscope", target_session_id, target_job_id)
        action_cols = st.columns(2)
        if results_url:
            action_cols[0].link_button(
                "Open Job in Results",
                results_url,
                icon=":material/open_in_new:",
                width="stretch",
            )
        if chemiscope_url:
            action_cols[1].link_button(
                "Open Job in Chemiscope",
                chemiscope_url,
                icon=":material/open_in_new:",
                width="stretch",
            )
        if not results_url or not chemiscope_url:
            st.caption("New-tab links are unavailable because the current app URL could not be resolved.")
    else:
        st.caption(t('This artifact has no Job ID, so Results / Chemiscope links are not available.'))

    metadata = selected.get("metadata") or {}
    if metadata:
        with st.expander(t('Catalog metadata'), expanded=False):
            st.json(metadata)

    try:
        path = artifact_path(selected["relative_path"])
    except ValueError as exc:
        st.error(str(exc))
        return
    if not path.exists() or not path.is_file():
        st.warning(t('The file is missing. Run diagnostics or rescan from the maintenance tab.'))
        return
    current_size = path.stat().st_size
    if current_size > MAX_DOWNLOAD_BYTES:
        st.info(
            tf(
                "{size} exceeds the download limit for this page. Use the file directly from the data directory.",
                size=format_bytes(current_size),
            )
        )
        return
    st.download_button(
        t(':material/download: Download this file'),
        data=path.read_bytes(),
        file_name=path.name,
        mime="application/octet-stream",
        width="stretch",
    )


def render_maintenance() -> None:
    st.info(
        t('This page only updates the artifact catalog and runs diagnostics. It does not delete files or database records, or automatically repair orphaned data.')
    )
    cols = st.columns(2)
    if cols[0].button(t(':material/sync: Rescan data'), type="primary", width="stretch"):
        try:
            with st.spinner(t('Scanning the data directory...')):
                result = scan_all_artifacts(source="admin_page", dry_run=False)
        except Exception as exc:
            st.error(tf(
                "Rescan failed: {error_type}: {error}",
                error_type=type(exc).__name__,
                error=exc,
            ))
        else:
            st.session_state.pop(DIAGNOSTIC_STATE_KEY, None)
            if result["errors"]:
                st.warning(
                    tf(
                        "Found {artifact_count} artifacts with {error_count} errors.",
                        artifact_count=result["artifacts_found"],
                        error_count=len(result["errors"]),
                    )
                )
                st.code("\n".join(result["errors"]), language="text")
            else:
                st.success(tf(
                    "Scanned {session_count} sessions, {job_count} jobs, and {artifact_count} files.",
                    session_count=result["sessions_scanned"],
                    job_count=result["jobs_scanned"],
                    artifact_count=result["artifacts_found"],
                ))

    if cols[1].button(t(':material/fact_check: Run consistency diagnostics'), width="stretch"):
        try:
            with st.spinner(t('Comparing database records with files...')):
                st.session_state[DIAGNOSTIC_STATE_KEY] = diagnose_artifact_catalog()
        except Exception as exc:
            st.error(tf(
                "Diagnostics failed: {error_type}: {error}",
                error_type=type(exc).__name__,
                error=exc,
            ))

    report = st.session_state.get(DIAGNOSTIC_STATE_KEY)
    if not report:
        st.caption(t('Diagnostics run only when explicitly requested. Scanning may take time for a large data directory.'))
        return

    st.markdown(t('### :material/health_and_safety: Diagnostic results'))
    cols = st.columns(3)
    cols[0].metric(t('Catalog entries'), report["registered_count"])
    cols[1].metric(t('Files in scope'), report["eligible_files_found"])
    cols[2].metric(t('Potential issues'), report["issue_count"])

    issues = report["issues"]
    if not issues:
        st.success(t('No inconsistencies were found for cataloged artifacts.'))
        return

    st.dataframe(issues, hide_index=True, width="stretch", height=430)
    st.download_button(
        t(':material/download: Download diagnostics CSV'),
        data=issues_csv(issues),
        file_name="molscout_artifact_diagnostics.csv",
        mime="text/csv",
        width="stretch",
    )
    with st.expander(t('Issue counts by type'), expanded=False):
        st.json(report["issue_counts"])


TIME_WINDOW_DAYS = {
    "24h": 1,
    "7d": 7,
    "30d": 30,
    "All": None,
}


def render_recent_jobs() -> None:
    current_session_id, _ = database_selection()

    window_options = list(TIME_WINDOW_DAYS)
    window_key = "data_recent_window"
    if st.session_state.get(window_key) not in window_options:
        st.session_state[window_key] = "7d"

    scope_options = [t("All sessions"), t("Selected session")] if current_session_id else [t("All sessions")]
    scope_key = "data_recent_scope"
    if st.session_state.get(scope_key) not in scope_options:
        st.session_state[scope_key] = scope_options[0]

    kind_options = [t("All"), t("Primary only")]
    kind_key = "data_recent_kind"
    if st.session_state.get(kind_key) not in kind_options:
        st.session_state[kind_key] = kind_options[0]

    status_options = ["completed", "running", "queued", "failed", "cancelled"]
    from app_core.colab_bridge import colab_feature_enabled
    if colab_feature_enabled():
        status_options.extend(["colab_running", "colab_pending"])
    status_key = "data_recent_statuses"
    if status_key not in st.session_state:
        st.session_state[status_key] = ["completed"]

    filter_cols = st.columns([1.3, 1.2, 1.1], vertical_alignment="bottom")
    with filter_cols[0]:
        window = (
            st.segmented_control(
                t("Period"),
                window_options,
                key=window_key,
            )
            or "7d"
        )
    with filter_cols[1]:
        scope = (
            st.segmented_control(
                t("Scope"),
                scope_options,
                key=scope_key,
            )
            or scope_options[0]
        )
    with filter_cols[2]:
        kind = (
            st.segmented_control(
                t("Job type"),
                kind_options,
                key=kind_key,
            )
            or kind_options[0]
        )

    row2 = st.columns([2.2, 1.8, 0.8], vertical_alignment="bottom")
    with row2[0]:
        selected_statuses = st.pills(
            t("Status"),
            status_options,
            selection_mode="multi",
            key=status_key,
        )
    with row2[1]:
        search_text = st.text_input(
            t("Filter"),
            placeholder=t("Job ID, note, method, owner, session"),
            key="data_recent_search",
        )
    with row2[2]:
        limit = st.selectbox(
            t("Limit"),
            [50, 100, 200, 500],
            index=1,
            key="data_recent_limit",
        )

    days = TIME_WINDOW_DAYS[window]
    since_iso = (
        (datetime.now(timezone.utc) - timedelta(days=days)).replace(microsecond=0).isoformat()
        if days is not None
        else ""
    )

    jobs = list_recent_jobs(
        session_id=current_session_id if scope == t("Selected session") else "",
        statuses=selected_statuses or None,
        since_iso=since_iso,
        primary_only=(kind == t("Primary only")),
        text=search_text,
        order_by="finished",
        limit=int(limit),
    )

    if not jobs:
        st.info(t("No jobs matched the current filters."))
        return

    table_rows = [
        {
            "Updated": format_app_time(
                item.get("finished_at") or item.get("started_at") or item.get("created_at")
            ),
            "Session": str(item.get("session_id") or "-"),
            "Job ID": str(item.get("job_id") or "-"),
            "Status": str(item.get("status") or "-"),
            "Method": method_display(item),
            "Workflow": workflow_display(item),
            "Source": str(item.get("source_job_id") or item.get("parent_job_id") or "-"),
            "Owner": str(item.get("owner_label") or "anonymous"),
            "Job Note": str(item.get("notes") or ""),
        }
        for item in jobs
    ]

    sig = hashlib.sha1(
        "|".join(f"{item.get('session_id')}:{item.get('job_id')}" for item in jobs).encode("utf-8")
    ).hexdigest()[:12]
    selection = st.dataframe(
        table_rows,
        hide_index=True,
        width="stretch",
        height=440,
        on_select="rerun",
        selection_mode="multi-row",
        key=f"data_recent_jobs_table_{sig}",
        column_config={
            "Workflow": st.column_config.TextColumn(
                "Workflow",
                width="small",
                help="I=Initial Path, T=TSopt, R=IRC, V=Vibration/Thermo, E=Energy Refine; -=off",
            ),
            "Job Note": st.column_config.TextColumn("Job Note", width="large"),
        },
    )

    selected_indices = [
        idx
        for idx in selection.selection.rows
        if isinstance(idx, int) and 0 <= idx < len(jobs)
    ]
    selected_jobs = [jobs[idx] for idx in selected_indices]

    if not selected_jobs:
        st.caption(
            tf("Showing {count} jobs. Select one or more rows to open in Results or Chemiscope.", count=len(jobs))
        )
        return

    focused = selected_jobs[0]
    selected_sessions = {str(item.get("session_id") or "") for item in selected_jobs}
    same_session = len(selected_sessions) == 1
    target_session_id = str(focused.get("session_id") or "")
    target_job_ids = [str(item.get("job_id") or "") for item in selected_jobs]

    with st.container(border=True):
        preview_badges = " ".join(
            part
            for part in (
                status_badge_md(focused.get("status")),
                priority_badge_md(focused),
                f"**`{focused.get('job_id')}`**",
                method_badge_md(method_display(focused)),
                workflow_badges_md(focused),
            )
            if part
        )
        st.markdown(preview_badges)
        if not same_session:
            st.caption(
                t("Selected jobs span multiple sessions. Actions below will open the first selected job; pick jobs within one session to compare together.")
            )
            open_ids = [str(focused.get("job_id") or "")]
        else:
            st.caption(
                tf("Selected {count} job(s) in session `{session_id}`.", count=len(target_job_ids), session_id=target_session_id)
            )
            open_ids = target_job_ids

        with st.container(horizontal=True):
            if st.button(
                t("Open in Results"),
                type="primary",
                icon=":material/monitoring:",
                key="data_recent_open_results",
            ):
                open_in_database_page("app_pages/results.py", target_session_id, open_ids)

            if st.button(
                t("Open in Chemiscope"),
                icon=":material/animation:",
                key="data_recent_open_chemiscope",
            ):
                open_in_database_page("app_pages/chemiscope.py", target_session_id, open_ids)

            results_url = database_page_url(
                "results",
                target_session_id,
                open_ids[0],
                open_ids if len(open_ids) > 1 else None,
            )
            if results_url:
                st.link_button(
                    t("Results (new tab)"),
                    results_url,
                    icon=":material/open_in_new:",
                )
            chemi_url = database_page_url(
                "chemiscope",
                target_session_id,
                open_ids[0],
                open_ids if len(open_ids) > 1 else None,
            )
            if chemi_url:
                st.link_button(
                    t("Chemiscope (new tab)"),
                    chemi_url,
                    icon=":material/open_in_new:",
                )


st.set_page_config(page_title="MolScout [Data]")
st.markdown("## :material/database: Data Catalog")
st.caption(t("Open recent jobs across sessions, search artifacts, and run storage consistency checks."))

jobs_tab, catalog_tab, maintenance_tab = st.tabs(
    [t("Recent Jobs"), t("Artifacts"), t("Maintenance / diagnostics")]
)
with jobs_tab:
    render_recent_jobs()
with catalog_tab:
    render_catalog()
with maintenance_tab:
    render_maintenance()
