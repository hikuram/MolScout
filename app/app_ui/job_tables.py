"""Compact native st.dataframe job tables following Streamlit official data-display guidance.

Uses:
  - st.column_config.MultiselectColumn for colored status, execution, method, and workflow badges
  - st.column_config.ButtonColumn (with automatic LinkColumn fallback on older Streamlit)
    for one-click Results / Chemiscope navigation without verbose vertical cards
  - Version-safe alt= support for accessible table naming
"""
from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import pandas as pd
import streamlit as st

from app_core.backend_settings import method_display, workflow_display
from app_core.colab_bridge import COLAB_ACTIVE_STATUSES, colab_mode
from app_ui.i18n import t

STATUS_LABEL_MAP = {
    "running": "Running",
    "cancel_requested": "Stopping",
    "queued": "Queued",
    "colab_running": "Colab Running",
    "colab_pending": "Colab Pending",
    "completed": "Completed",
    "failed": "Failed",
    "cancelled": "Cancelled",
}

STATUS_OPTIONS = [
    "Running",
    "Stopping",
    "Queued",
    "Colab Running",
    "Colab Pending",
    "Completed",
    "Failed",
    "Cancelled",
]

STATUS_COLORS = [
    "blue",
    "orange",
    "gray",
    "blue",
    "violet",
    "green",
    "red",
    "gray",
]

WORKFLOW_CHIP_OPTIONS = ["I", "T", "R", "V", "E", "CAT", "SPC", "ER", "FIG"]
WORKFLOW_CHIP_COLORS = ["blue", "blue", "blue", "blue", "orange", "gray", "violet", "orange", "gray"]

EXEC_OPTIONS = ["Local", "Colab"]
EXEC_COLORS = ["gray", "violet"]


def status_chip_label(status: object) -> str:
    key = str(status or "").strip().lower()
    return STATUS_LABEL_MAP.get(key, key.replace("_", " ").title() or "Unknown")


def exec_chip_label(job: Mapping[str, object]) -> str:
    mode = str(job.get("execution_mode") or "").strip().lower()
    status = str(job.get("status") or "").strip().lower()
    if mode == "colab" or status in COLAB_ACTIVE_STATUSES or job.get("colab_exported_at"):
        return "Colab"
    return "Local"


def workflow_chip_tokens(job: Mapping[str, object]) -> list[str]:
    """Return compact badge tokens matching badges.py color semantics."""
    name = str(job.get("workflow") or job.get("name") or "").strip()
    if name == "Single-point Evaluation":
        return ["SPC"]
    if name == "Energy Refinement":
        return ["ER"]
    if name == "Figure refresh only":
        return ["FIG"]

    steps = job.get("workflow_steps")
    if isinstance(steps, Mapping) and steps:
        overrides = job.get("config_overrides") or {}
        is_cat = (
            name == "Concatenation & Batch"
            or (isinstance(overrides, Mapping) and overrides.get("INIT_PATH_METHOD") == "CAT")
        )
        if is_cat:
            tokens = ["CAT"]
            for code, key in (("V", "vib"), ("E", "refine")):
                if steps.get(key):
                    tokens.append(code)
            return tokens
        tokens = [
            code
            for code, key in (
                ("I", "initial_path"),
                ("T", "ts_opt"),
                ("R", "irc"),
                ("V", "vib"),
                ("E", "refine"),
            )
            if steps.get(key)
        ]
        if tokens:
            return tokens

    fallback = workflow_display(job)
    return [fallback] if fallback and fallback != "-" else []


def _supports_param(fn: Any, name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _extract_clicked_row(click_state: Any) -> int | None:
    if click_state is None:
        return None
    row = getattr(click_state, "row", None)
    if row is None and isinstance(click_state, Mapping):
        row = click_state.get("row")
    if isinstance(row, int):
        return row
    return None


def _build_multiselect_column(
    label: str,
    *,
    options: list[str] | None = None,
    color: str | list[str] | None = "auto",
    width: str | None = None,
):
    col_cls = getattr(st.column_config, "MultiselectColumn", None)
    if col_cls is None:
        return st.column_config.ListColumn(label)
    kwargs: dict[str, Any] = {}
    if options is not None and _supports_param(col_cls, "options"):
        kwargs["options"] = options
    if color is not None and _supports_param(col_cls, "color"):
        kwargs["color"] = color
    if width is not None and _supports_param(col_cls, "width"):
        kwargs["width"] = width
    return col_cls(label, **kwargs)


def _build_button_column(label: str, *, key: str, width: str | None = "small"):
    col_cls = getattr(st.column_config, "ButtonColumn", None)
    if col_cls is None:
        return None
    kwargs: dict[str, Any] = {"key": key}
    if _supports_param(col_cls, "type"):
        kwargs["type"] = "tertiary"
    if width is not None and _supports_param(col_cls, "width"):
        kwargs["width"] = width
    return col_cls(label, **kwargs)


def build_job_table_rows(
    jobs: Sequence[Mapping[str, Any]],
    *,
    time_field: str,
    format_time: Callable[[object], str],
    show_exec: bool,
    show_owner: bool,
    show_chemiscope: bool,
    use_button_column: bool,
    url_builder: Callable[[str, str, str], str],
) -> tuple[pd.DataFrame, list[str], bool]:
    """Build a compact DataFrame for st.dataframe along with dynamic method options."""
    has_source = any(job.get("source_job_id") or job.get("parent_job_id") for job in jobs)
    method_options: list[str] = []
    seen_methods: set[str] = set()
    rows: list[dict[str, Any]] = []

    for job in jobs:
        sid = str(job.get("session_id") or "")
        jid = str(job.get("job_id") or "")
        status = str(job.get("status") or "")
        method = str(method_display(job) or "-")
        if method not in seen_methods:
            seen_methods.add(method)
            method_options.append(method)

        time_val = job.get(time_field) or job.get("updated_at") or job.get("created_at")
        note = str(job.get("notes") or "").strip()
        if not note and status in {"running", "cancel_requested", "colab_running", "colab_pending"}:
            note = str(job.get("status_message") or "").strip()

        row: dict[str, Any] = {
            "status": [status_chip_label(status)],
        }
        if show_exec:
            row["exec"] = [exec_chip_label(job)]
        row["job_id"] = jid
        row["method"] = [method]
        row["workflow"] = workflow_chip_tokens(job)
        row["session"] = sid
        if show_owner:
            row["owner"] = str(job.get("owner_label") or "anonymous")
        if has_source:
            row["source"] = str(job.get("source_job_id") or job.get("parent_job_id") or "-")
        row["time"] = format_time(time_val)

        if use_button_column:
            row["results"] = ":material/monitoring: " + t("Results")
            if show_chemiscope:
                row["chemiscope"] = (
                    ":material/animation: " + t("Chemiscope")
                    if status == "completed"
                    else None
                )
        else:
            row["results"] = url_builder("results", sid, jid) or None
            if show_chemiscope:
                row["chemiscope"] = (
                    (url_builder("chemiscope", sid, jid) or None)
                    if status == "completed"
                    else None
                )

        row["note"] = note
        rows.append(row)

    return pd.DataFrame(rows), method_options, has_source


def render_compact_job_table(
    jobs: Sequence[Mapping[str, Any]],
    *,
    table_key: str,
    time_field: str,
    time_label: str,
    alt: str,
    format_time: Callable[[object], str],
    show_owner: bool = False,
    show_chemiscope: bool = False,
) -> None:
    """Render a compact native dataframe with colored badges and Results/Chemiscope links."""
    from app_ui.sidebar import database_page_url, open_in_database_page

    if not jobs:
        return

    show_exec = colab_mode() != "off" or any(exec_chip_label(j) == "Colab" for j in jobs)
    # A rerun can prepend a newly finished job before processing a button click.
    # Resolve the row against what the browser actually displayed.
    snapshot_key = f"_{table_key}_targets"
    displayed = st.session_state.get(snapshot_key, [])
    st.session_state[snapshot_key] = [
        {k: item.get(k) for k in ("session_id", "job_id", "status")} for item in jobs
    ]
    res_btn_key = f"{table_key}_res_btn"
    chemi_btn_key = f"{table_key}_chemi_btn"
    res_btn_col = _build_button_column(t("Results"), key=res_btn_key)
    use_button_column = res_btn_col is not None

    df, method_options, has_source = build_job_table_rows(
        jobs,
        time_field=time_field,
        format_time=format_time,
        show_exec=show_exec,
        show_owner=show_owner,
        show_chemiscope=show_chemiscope,
        use_button_column=use_button_column,
        url_builder=database_page_url,
    )

    pinned_kwargs = {"pinned": True} if _supports_param(st.column_config.TextColumn, "pinned") else {}
    column_config: dict[str, Any] = {
        "status": _build_multiselect_column(
            t("Status"),
            options=STATUS_OPTIONS,
            color=STATUS_COLORS,
            width="small",
        ),
        "job_id": st.column_config.TextColumn("Job ID", **pinned_kwargs),
        "method": _build_multiselect_column(
            "Method",
            options=method_options or None,
            color="auto",
            width="small",
        ),
        "workflow": _build_multiselect_column(
            "Workflow",
            options=WORKFLOW_CHIP_OPTIONS,
            color=WORKFLOW_CHIP_COLORS,
            width="small",
        ),
        "session": st.column_config.TextColumn("Session"),
        "time": st.column_config.TextColumn(time_label, width="small"),
        "note": st.column_config.TextColumn(t("Job Note")),
    }
    if show_exec:
        column_config["exec"] = _build_multiselect_column(
            "Exec",
            options=EXEC_OPTIONS,
            color=EXEC_COLORS,
            width="small",
        )
    if show_owner:
        column_config["owner"] = st.column_config.TextColumn("Owner", width="small")
    if has_source:
        column_config["source"] = st.column_config.TextColumn("Source", width="small")

    if use_button_column:
        column_config["results"] = res_btn_col
        if show_chemiscope:
            column_config["chemiscope"] = _build_button_column(t("Chemiscope"), key=chemi_btn_key)
    else:
        column_config["results"] = st.column_config.LinkColumn(
            t("Results"),
            display_text=t("Results"),
            width="small",
        )
        if show_chemiscope:
            column_config["chemiscope"] = st.column_config.LinkColumn(
                t("Chemiscope"),
                display_text=t("Chemiscope"),
                width="small",
            )

    df_kwargs: dict[str, Any] = {
        "column_config": column_config,
        "hide_index": True,
        "key": table_key,
        "height": min(420, 38 + 35 * len(jobs)),
    }
    if _supports_param(st.dataframe, "alt"):
        df_kwargs["alt"] = alt

    st.dataframe(df, **df_kwargs)

    if use_button_column:
        res_row = _extract_clicked_row(st.session_state.get(res_btn_key))
        if res_row is not None and 0 <= res_row < len(displayed):
            target = displayed[res_row]
            open_in_database_page(
                "app_pages/results.py",
                str(target["session_id"]),
                [str(target["job_id"])],
            )
        if show_chemiscope:
            chemi_row = _extract_clicked_row(st.session_state.get(chemi_btn_key))
            if chemi_row is not None and 0 <= chemi_row < len(displayed):
                target = displayed[chemi_row]
                if str(target.get("status") or "") == "completed":
                    open_in_database_page(
                        "app_pages/chemiscope.py",
                        str(target["session_id"]),
                        [str(target["job_id"])],
                    )
