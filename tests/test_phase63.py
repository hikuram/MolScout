"""Shared presets, compact step labels, and session-scoped job numbers."""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from app_core.backend_settings import workflow_display
from app_core.json_submission import infer_workflow_preset
from app_core.presets import PRESET_STEPS, step_tokens
from app_core import session_manager as sm
from app_ui.badges import workflow_badges_md


@pytest.mark.parametrize("preset,expected", [
    ("Path only", "I----"), ("Lite workflow", "ITRV-"), ("Full workflow", "ITRVE"),
    ("TS Opt", "-T---"), ("IRC workflow only", "-TR--"), ("IRC", "--R--"),
    ("VIB workflow only", "---V-"), ("Figure refresh only", "FIG"),
])
def test_step_roundtrip(preset, expected):
    job = {"workflow": preset}
    assert workflow_display(job) == expected
    job["workflow_steps"] = PRESET_STEPS[preset]
    assert "".join(step_tokens(job)) == expected
    if expected != "FIG":
        keys = ["INIT_PATH_SEARCH_ON", "TSOPT_ON", "IRC_ON", "VIB_ON", "REFINE_ENERGY_ON"]
        assert infer_workflow_preset(dict(zip(keys, PRESET_STEPS[preset].values()))) == preset
    assert workflow_badges_md(job).count(":gray-badge[-]") == expected.count("-")


def test_edited_steps_and_cat():
    job = {"workflow": "Full workflow", "workflow_steps": {"irc": True, "ts_opt": True, "vib": True}}
    assert workflow_display(job) == "-TRV-"
    for vib, refine, label in [(False, False, 'CAT--'), (True, False, 'CATV-'),
                               (True, True, 'CATVE'), (False, True, 'CAT-E')]:
        assert workflow_display({"workflow": "JSON submission", "config_overrides": {"INIT_PATH_METHOD": "CAT"},
                                 "workflow_steps": {"vib": vib, "refine": refine}}) == label


def test_legacy_folders_and_deleted_numbers(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "SESSIONS_DIR", tmp_path)
    counters = {"other": 6}
    def reserve(sid, floor):
        counters[sid] = max(floor, counters.get(sid, 0)) + 1
        return counters[sid]
    monkeypatch.setattr(sm, "reserve_job_number", reserve)
    monkeypatch.setattr(sm, "insert_job_payload", lambda job: None)
    for name in ("001-lite-workflow", "001-full-workflow", "998-irc-workflow-only-cross", "notes"):
        sm.job_dir("test", name).mkdir(parents=True)
    assert sm.create_job("test", "", "Full workflow")["job_id"] == "999"
    import shutil
    shutil.rmtree(sm.job_dir("test", "999"))
    assert sm.create_job("test", "", "JSON submission")["job_id"] == "1000"
    assert sm.create_job("other", "", "Concatenation & Batch")["job_id"] == "007"
    assert sm.create_job("fresh", "", "Path only")["job_id"] == "001"
