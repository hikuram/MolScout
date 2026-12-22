"""Native Streamlit badge helpers for workflow steps, job status, and priority."""

from __future__ import annotations

from collections.abc import Mapping

WORKFLOW_STEP_SPECS = (
    ("I", "initial_path", "blue"),
    ("T", "ts_opt", "blue"),
    ("R", "irc", "blue"),
    ("V", "vib", "blue"),
    ("E", "refine", "orange"),
)

CAT_STEP_SPECS = (
    ("V", "vib", "blue"),
    ("E", "refine", "orange"),
)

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
    name = str(job.get("workflow") or job.get("name") or "-")
    if name == "Single-point Evaluation":
        return ":violet-badge[SPC]"
    if name == "Energy Refinement":
        return ":orange-badge[ER]"
    if name == "Figure refresh only":
        return ":gray-badge[FIG]"

    steps = job.get("workflow_steps")
    if not isinstance(steps, Mapping) or not steps:
        return f":gray-badge[{safe_badge_text(name)}]"

    overrides = job.get("config_overrides") or {}
    is_cat = (
        name == "Concatenation & Batch"
        or (isinstance(overrides, Mapping) and overrides.get("INIT_PATH_METHOD") == "CAT")
    )
    if is_cat:
        tokens = [":gray-badge[CAT]"]
        for code, key, color in CAT_STEP_SPECS:
            badge_color = color if steps.get(key) else "gray"
            tokens.append(f":{badge_color}-badge[{code}]")
        return " ".join(tokens)

    tokens = []
    for code, key, color in WORKFLOW_STEP_SPECS:
        badge_color = color if steps.get(key) else "gray"
        tokens.append(f":{badge_color}-badge[{code}]")
    return " ".join(tokens)
