"""Native Streamlit badge helpers for workflow steps, job status, and priority."""

from __future__ import annotations

from collections.abc import Mapping

from app_core.presets import step_tokens

STEP_COLORS = {"I": "blue", "T": "blue", "R": "blue", "V": "blue", "E": "orange",
               "-": "gray", "CAT": "gray", "SPC": "violet", "ER": "orange", "FIG": "gray"}

STATUS_BADGES = {
    "completed": ":green-badge[:material/check_circle: Completed]",
    "running": ":blue-badge[:material/play_circle: Running]",
    "queued": ":gray-badge[:material/schedule: Queued]",
    "colab_pending": ":violet-badge[:material/cloud_upload: Colab Pending]",
    "colab_running": ":blue-badge[:material/cloud_sync: Colab Running]",
    "cancel_requested": ":orange-badge[:material/hourglass_top: Stopping]",
    "cancelled": ":gray-badge[:material/cancel: Cancelled]",
    "failed": ":red-badge[:material/error: Failed]",
}

PRIORITY_BADGES = {
    3: ":orange-badge[P3]",
    2: ":blue-badge[P2]",
    1: ":gray-badge[P1]",
    0: ":violet-badge[P0]",
}


def safe_badge_text(value: object) -> str:
    return str(value or "-").replace("[", "(").replace("]", ")")


def method_badge_md(label: object) -> str:
    return f":gray-badge[{safe_badge_text(label)}]"


def status_badge_md(status: object) -> str:
    key = str(status or "").strip().lower()
    if key in STATUS_BADGES:
        return STATUS_BADGES[key]
    return f":gray-badge[{safe_badge_text(status or '-')}]"


def priority_badge_md(job: Mapping[str, object], *, show_when_unset: bool = False) -> str:
    """Render priority badge when present (forward-compatible with priority control)."""
    if "priority" not in job and not show_when_unset:
        return ""
    try:
        level = int(job.get("priority", 2))
    except (TypeError, ValueError):
        level = 2
    level = max(0, min(level, 3))
    return PRIORITY_BADGES[level]


def workflow_badges_md(job: Mapping[str, object]) -> str:
    """Render workflow stages as compact native Markdown badges."""
    return " ".join(
        f":{STEP_COLORS.get(token, 'gray')}-badge[{safe_badge_text(token)}]"
        for token in step_tokens(job)
    )
