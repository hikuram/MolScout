"""CPU checks for endpoint evaluation, snapshots and GUI submission."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "core")]
from irc_summary import aligned_rmsd, write_summary
from app_core.artifact_manager import artifact_role_for
from app_core.followup import prepare_followup, select_frame, CAT_PRESETS, PATH_PRESETS
from app_core.worker_contract import make_request, worker_args
from app_core import session_manager as sm


def molecule(length):
    return Atoms("COHH", positions=[[0, 0, 0], [length, 0, 0], [0, 1, 0], [0, 0, 1]])


def test_align():
    a = molecule(1)
    b = a.copy()
    b.rotate(67, (1, 3, 2))
    b.translate([3, 4, -5])
    assert aligned_rmsd(a, b) < 1e-12
    b.positions[:, 0] *= -1
    assert aligned_rmsd(a, b) > .1
    assert aligned_rmsd(a, b, heavy=True) < 1e-12
    assert aligned_rmsd(Atoms("H"), Atoms("H"), heavy=True) is None
    with pytest.raises(ValueError):
        aligned_rmsd(a, b[::-1])


@pytest.mark.parametrize("orientation", ["irc0", "irc1", "tie", "TS", "missing"])
def test_irc_summary(tmp_path, monkeypatch, orientation):
    monkeypatch.chdir(tmp_path)
    a, b = molecule(1), molecule(2)
    write("optpoints.traj", [a] if orientation == "TS" else [a, molecule(1.5), b])
    if orientation == "irc1":
        a, b = b, a
    if orientation == "tie":
        b = a
    endpoints = {}
    for direction, atoms in [("forward", a), ("reverse", b)]:
        filename = f"lmax_4_tsopt_{direction}.xyz"
        write(filename, atoms)
        endpoints[direction] = {"xyz": filename}
        assert artifact_role_for(Path(filename)) == "irc_endpoint"
    write_summary([{"endpoints": endpoints}], "optpoints.traj" if orientation != "missing" else None)
    data = json.loads(Path("irc_summary.json").read_text())
    record = data["paths"][0]
    if orientation in ("TS", "missing"):
        assert data["reference"] is None and "rmsd_to_optpoints" not in record
    else:
        assert record.get("preferred_path") == (None if orientation == "tie" else orientation)
        assert record["rmsd_to_optpoints"]["forward"]["R"]["heavy_A"] == pytest.approx(.5 if orientation == "irc1" else 0)


@pytest.fixture
def parent(tmp_path):
    out = tmp_path / "parent" / "run_output"
    out.mkdir(parents=True)
    frames = []
    for length, energy in [(1, 4), (1.3, 6), (2, -2)]:
        atoms = molecule(length)
        atoms.calc = SinglePointCalculator(atoms, energy=energy)
        frames.append(atoms)
    write(out / "path.traj", frames)
    write(out / "single.xyz", frames[-1])
    (out / "resolved_config.json").write_text(json.dumps(dict(
        CALC_TYPE="orbmol+alpb", MULT=1, CHARGE=0, ALPB_SOLVENT="water",
        ORBMOL_VERSION="v1", THERMO_TEMPERATURE=321., OPT_FMAX=.03, FIXED_ATOMS=[1],
        DEVICE="cpu", INIT_PATH_METHOD="NEB", TSOPT_ON=False, IRC_ON=False,
        PYSCF_CONFIG_FILE="/old/path", TBLITE_METHOD="GFN2-xTB")))
    (out.parent / "pyscf_config.json").write_text('{"origin":"parent"}')
    return dict(session_id="test", job_id="original", status="completed", output_dir=str(out),
                method="orbmol+alpb", config_overrides={"CROSS_WORKER_MODEL": "tauri-l"})


def test_selection(parent):
    frames = read(Path(parent["output_dir"]) / "path.traj", index=":")
    assert [select_frame(frames, how) for how in ("Last", "Maximum energy", "Minimum energy", "Frame index")] == [2, 1, 2, 0]
    with pytest.raises(ValueError):
        select_frame(frames, "Frame index", -1)
    with pytest.raises(ValueError):
        select_frame([molecule(1)], "Maximum energy")
    with pytest.raises(ValueError):
        prepare_followup(parent, "CAT", [("../path.traj", "All frames", 0)], {}, container=True)


@pytest.fixture
def gui(monkeypatch, tmp_path):
    pytest.importorskip("streamlit")
    from app_ui import views
    from app_ui.followup_panel import queue_followup
    monkeypatch.setenv("MOLSCOUT_EXECUTION_MODE", "container")
    monkeypatch.setattr(sm, "SESSIONS_DIR", tmp_path)
    from app_core import additional_jobs
    import itertools
    numbers = itertools.count(1)
    monkeypatch.setattr(sm, "reserve_job_number", lambda sid, floor: next(numbers))
    monkeypatch.setattr(sm, "insert_job_payload", lambda job: None)
    monkeypatch.setattr(additional_jobs, "insert_job_payload", lambda job: None)
    monkeypatch.setattr(additional_jobs, "list_job_payloads", lambda sid: [])
    monkeypatch.setattr(sm, "write_job_payload", lambda job: None)
    monkeypatch.setattr(sm, "list_job_payloads", lambda sid: [])
    monkeypatch.setattr(sm, "get_session", lambda sid: None)
    monkeypatch.setattr(views, "list_existing_inputs", lambda sid: [])
    monkeypatch.setattr(views, "list_session_files", lambda *a: [])
    monkeypatch.setattr(views, "ensure_worker_running", lambda: None)
    monkeypatch.setattr(views, "storage_admission_status", lambda: {"allowed": True})
    queued = []
    monkeypatch.setattr(views, "enqueue_jobs", queued.extend)
    monkeypatch.setattr(views, "enqueue_job", queued.append)
    return views, queue_followup, queued


def make_draft(views, parent, preset):
    how = "All frames" if preset in ("Single point", "CAT") else "Maximum energy"
    selection = [("path.traj", how, 0)]
    if preset in ("Path search", "CAT"):
        selection.append(("single.xyz", "Last", 0))
    defaults = views.CONCAT_SUBMIT_DEFAULTS if preset in CAT_PRESETS else views.PATH_SUBMIT_DEFAULTS
    return prepare_followup(parent, preset, selection, defaults, container=True)


@pytest.mark.parametrize("preset", [*PATH_PRESETS, *CAT_PRESETS])
def test_immediate_job(gui, parent, preset):
    views, queue, queued = gui
    draft = make_draft(views, parent, preset)
    session = dict(session_id="test", pyscf_config={"origin":"session"})
    (Path(parent["output_dir"]) / "path.traj").unlink()
    queue(session, draft)
    assert len(queued) == 1
    job, = queued
    root = Path(job["output_dir"]).parent
    args = worker_args(make_request(job, root), root)
    assert job["parent_job_id"] == "original" and "source_job_id" not in job
    assert args.method == "orbmol+alpb" and args.temperature == 321.
    assert json.loads((root / "pyscf_config.json").read_text()) == {"origin":"parent"}
    cfg = json.loads(Path(args.config).read_text())
    assert cfg["ALPB_SOLVENT"] == "water" and cfg["ORBMOL_VERSION"] == "v1"
    assert cfg["DEVICE"] == "cpu" and cfg["FIXED_ATOMS"] == [1]
    assert cfg["INIT_RECALC_MODE_ON"] and cfg["OPT_FMAX"] == .03
    assert cfg["PYSCF_CONFIG_FILE"] == str(root / "pyscf_config.json")
    assert json.loads(Path(job["manifest_path"]).read_text())["source_job"]["inputs"] == draft["sources"]
    assert all(Path(p).is_relative_to(root / "inputs") for p in job["inputs"])
    if preset in CAT_PRESETS:
        assert cfg["REFINE_INPUT_ON"] == (preset == "Geometry optimization")
        assert len(read(args.catfiles[0], index=":")) == (1 if preset == "Geometry optimization" else 3)
        assert len(args.catfiles) == (2 if preset == "CAT" else 1)
    else:
        assert {k for k,v in job["workflow_steps"].items() if v} == PATH_PRESETS[preset][1]
        assert bool(cfg.get("IRC_FROM_TS")) == (preset == "IRC from optimized TS")
        assert read(args.input or args.reactant).get_distance(0,1) == pytest.approx(1.3)
        if preset == "Path search":
            assert cfg["INIT_PATH_METHOD"] == "NEB" and args.reactant != args.product
            assert cfg["CROSS_WORKER_MODEL"] == "tauri-l"


def submit_app(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from app_ui import sidebar
    monkeypatch.setattr(sidebar, "get_selected_session", lambda: {"session_id": "test"})
    return AppTest.from_file(str(ROOT / "app/app_pages/submit.py"), default_timeout=15)


@pytest.mark.parametrize("preset", ["TS optimization", "IRC from optimized TS", "Geometry optimization", "Path search"])
def test_prefill(gui, parent, preset, monkeypatch):
    views, _, queued = gui
    app = submit_app(monkeypatch)
    app.session_state["followup_prefill"] = make_draft(views, parent, preset)
    app.run()
    assert not app.exception
    assert "followup_prefill" not in app.session_state
    assert not queued
    prefix = "test_cat" if preset in CAT_PRESETS else "test"
    assert app.selectbox(key=prefix + "_method").value == "orbmol"
    assert app.number_input(key=prefix + "_temp").value == 321.
    app.number_input(key=prefix + "_temp").set_value(330.)
    next(b for b in app.button if b.label == "Add job to queue").click().run()
    assert not app.exception and not app.error
    job, = queued
    assert job["temperature"] == 330. and job["method"] == "orbmol+alpb"
    if preset not in CAT_PRESETS:
        assert {k for k,v in job["workflow_steps"].items() if v} == PATH_PRESETS[preset][1]


def test_xyz_guard(gui, monkeypatch):
    app = submit_app(monkeypatch).run()
    (app.get("segmented_control") or app.get("button_group"))[1].select("Paste XYZ").run()
    text = "2\n\nH 0 0 0\nH 0 0 0.8"
    app.text_area[0].input(text).run()
    app.selectbox[0].select("Full workflow").run()
    assert app.text_area[0].value == text and not app.warning
    app.selectbox[0].select("IRC workflow only").run()
    assert app.warning and app.selectbox[0].value == "Full workflow"
    app.button(key="test_change_False").click().run()
    assert app.text_area[0].value == text
    (app.get("segmented_control") or app.get("button_group"))[0].select("CAT / Batch").run()
    app.button(key="test_change_True").click().run()
    assert not app.exception and not app.text_area
    (app.get("segmented_control") or app.get("button_group"))[1].select("Paste XYZ").run()
    app.text_area[0].input(text + "\n" + text).run()
    next(b for b in app.button if b.label == "Add job to queue").click().run()
    assert not app.error and not app.exception
    assert len(read(gui[2][0]["inputs"][0], index=":")) == 2


def test_selected_frame_to_submit(gui, parent, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from app_ui import sidebar
    import streamlit as st
    session = {"session_id": "test"}
    monkeypatch.setattr(sidebar, "get_selected_session", lambda: session)
    monkeypatch.setattr(st, "switch_page", lambda path: st.session_state.update(page=path))
    app = AppTest.from_string(f"""
import streamlit as st
from app_ui.followup_panel import render_followup
from app_ui.i18n import set_language
set_language("ja")
if 'page' in st.session_state:
    exec(open({str(ROOT / 'app/app_pages/submit.py')!r}, encoding='utf-8').read())
else:
    render_followup({session!r}, {parent!r}, preferred=["path.traj"], frame=1)
""", default_timeout=15).run()
    assert not app.exception
    assert app.number_input[0].value == 1
    next(b for b in app.button if b.label == "Submitで編集").click().run()
    assert app.session_state["page"] == "app_pages/submit.py"
    app.run()
    assert not app.exception
    assert app.checkbox(key="test_cat_do_opt").value
    assert app.session_state["test_followup"]["sources"] == [{"artifact":"path.traj", "frame":1}]
    assert not gui[2]


def test_direct_irc_rejects_multiple_frames(gui, parent, monkeypatch):
    app = submit_app(monkeypatch)
    app.session_state["followup_prefill"] = make_draft(gui[0], parent, "IRC from optimized TS")
    app.run()
    (app.get("segmented_control") or app.get("button_group"))[1].select("Paste XYZ").run()
    app.button(key="test_change_True").click().run()
    text = "2\n\nH 0 0 0\nH 0 0 0.8\n"
    app.text_area[0].input(text * 2).run()
    next(b for b in app.button if b.label == "Add job to queue").click().run()
    assert not app.exception
    assert any("Exactly one" in e.value for e in app.error)
    assert not gui[2]


def test_cross_followup(gui, parent, monkeypatch):
    from app_core import additional_jobs
    from app_ui import followup_panel as panel
    monkeypatch.setattr(panel, "storage_admission_status", lambda: {"allowed": True})
    monkeypatch.setattr(panel, "enqueue_job", gui[2].append)
    monkeypatch.setattr(additional_jobs, "get_session", lambda sid: {"pyscf_config":{"origin":"new"}})
    monkeypatch.setattr(panel.st, "page_link", lambda *args, **kwargs: None)
    panel._queue_cross(parent, "path.traj", "tauri-m", True, True)
    job, = gui[2]
    root = Path(job["output_dir"]).parent
    assert make_request(job, root)["worker"] == "tauri"
    assert job["config_overrides"]["EVALUATION_FORCES"]
    assert json.loads((root / "pyscf_config.json").read_text())["origin"] == "parent"
    assert job["source_job_id"] == "original"
    assert Path(job["inputs"][0]).read_bytes() == (Path(parent["output_dir"]) / "path.traj").read_bytes()


def test_cat_irc_submit_and_preview(gui, parent, monkeypatch):
    views, _, queued = gui
    app = submit_app(monkeypatch)
    app.session_state["followup_prefill"] = prepare_followup(
        parent, "CAT", [("path.traj", "All frames", 0)], views.CONCAT_SUBMIT_DEFAULTS, container=True)
    app.run()
    app.checkbox(key="test_irc_chain").check().run()
    app.selectbox(key="test_irc_chain_thin").select("stride").run()
    assert app.checkbox(key="test_cat_do_opt").disabled
    next(b for b in app.button if b.label == "Preview IRC junctions").click().run()
    assert not app.error and not app.exception and not queued
    next(b for b in app.button if b.label == "Add job to queue").click().run()
    assert not app.error and not app.exception
    job, = queued
    root = Path(job["output_dir"]).parent
    args = worker_args(make_request(job, root), root)
    cfg = json.loads(Path(args.config).read_text())
    assert not cfg["REFINE_INPUT_ON"] and cfg["INIT_RECALC_MODE_ON"]
    assert cfg["IRC_CHAIN"]["thin"] == "stride"
    assert cfg["IRC_CHAIN"]["sources"][0]["artifact"] == "path.traj"
    assert read(args.catfiles[0], 1).get_potential_energy() == 6.


def test_distinct_cat_inputs(gui, parent):
    views, queue, queued = gui
    draft = make_draft(views, parent, "CAT")
    draft["files"] = [("irc.traj", draft["irc_files"][0][1])] * 2
    queue(dict(session_id="test"), draft)
    job, = queued
    assert len(set(job["inputs"])) == 2


def test_repeated_click_generation(gui, parent, monkeypatch):
    app = submit_app(monkeypatch)
    app.session_state["followup_prefill"] = make_draft(gui[0], parent, "TS optimization + IRC")
    app.run()
    key = "enqueue_test_path_"
    app.button(key=key+"0").click().run()
    assert len(gui[2]) == 1 and not app.exception
    app.run()
    assert len(gui[2]) == 1
    app.button(key=key+"1").click().run()
    assert len(gui[2]) == 2 and not app.exception


def test_ignore_old_button_callback(monkeypatch):
    from app_ui import submit_inputs
    state = {}
    monkeypatch.setattr(submit_inputs.st, "session_state", state)
    callbacks = []
    def button(label, **kwargs):
        callbacks.append((kwargs["on_click"], kwargs["args"]))
    assert not submit_inputs.queue_button(button, "Queue", "submit")
    first, args = callbacks[0]
    first(*args)
    assert submit_inputs.queue_button(button, "Queue", "submit")
    first(*args)
    assert not submit_inputs.queue_button(button, "Queue", "submit")
    second, args = callbacks[1]
    second(*args)
    assert submit_inputs.queue_button(button, "Queue", "submit")


@pytest.mark.parametrize("preset", ["TS optimization + IRC", "Geometry optimization"])
def test_hyff_submit_from_solvated_source(gui, parent, preset, monkeypatch):
    views, _, queued = gui
    app = submit_app(monkeypatch)
    app.session_state["followup_prefill"] = make_draft(views, parent, preset)
    app.run()
    prefix = "test_cat" if preset in CAT_PRESETS else "test"
    app.selectbox(key=prefix + "_method").select("hyff-mol-pro").run()
    assert not app.exception
    next(b for b in app.button if b.label == "Add job to queue").click().run()
    assert not app.exception and not app.error
    job, = queued
    assert job["method"] == "hyff-mol-pro"
    assert job["config_overrides"]["ALPB_SOLVENT"] == "None"
    assert make_request(job, Path(job["output_dir"]).parent)["worker"] == "hyff"


def test_hyff_automatic_evaluation(gui, parent, monkeypatch):
    from app_core import additional_jobs as jobs
    monkeypatch.setattr(jobs, "get_session", lambda sid: {"session_id": sid, "pyscf_config": {}})
    monkeypatch.setattr(jobs, "get_job", lambda *args: None)
    parent["config_overrides"].update(CROSS_WORKER_MODEL="hyff-mol-pro", CROSS_WORKER_SOURCE="initial_path")
    root = Path(parent["output_dir"])
    (root / "path.traj").rename(root / "init_path.traj")
    child = jobs.automatic_evaluation(parent)
    assert child["config_overrides"]["EVALUATION_FORCES"]
    assert child["config_overrides"]["ALPB_SOLVENT"] == "None"
    assert Path(child["inputs"][0]).read_bytes() == (root / "init_path.traj").read_bytes()
    assert make_request(child, Path(child["output_dir"]).parent)["worker"] == "hyff"


def test_hyff_additional_primary(gui, parent, monkeypatch):
    views, _, queued = gui
    app = submit_app(monkeypatch)
    app.session_state["followup_prefill"] = make_draft(views, parent, "Path search")
    app.run()
    app.multiselect(key="test_additional_primary_orbmol").select("hyff-mol-pro").run()
    next(b for b in app.button if b.label == "Add job to queue").click().run()
    assert not app.exception and not app.error
    assert [j["method"] for j in queued] == ["orbmol+alpb", "hyff-mol-pro"]
    assert [j["config_overrides"]["ALPB_SOLVENT"] for j in queued] == ["water", "None"]
    assert len({j["output_dir"] for j in queued}) == 2


@pytest.mark.parametrize("mode", ["only", "optional"])
def test_colab_methods_match_worker_capabilities(gui, monkeypatch, mode):
    from app_ui.colab_ui import COLAB_ENABLED_KEY
    monkeypatch.setenv("MOLSCOUT_COLAB_MODE", mode)
    if mode == "only":
        monkeypatch.setenv("MOLSCOUT_EXECUTION_MODE", "colab")
    app = submit_app(monkeypatch)
    app.session_state[COLAB_ENABLED_KEY] = True
    app.run()
    assert not app.exception
    assert next(w for w in app.selectbox if w.label == "Method").options == ["orbmol", "pyscf", "pyscf_high"]
    assert not any("Additional Primary" in w.label for w in app.multiselect)
    assert next(w for w in app.selectbox if w.label == "Evaluation model").options == ["none", "orbmol-v1", "orbmol-v2"]


def test_lightweight_profile_validation(monkeypatch):
    from input_validation import validate_pyscf_config_for_save
    monkeypatch.setitem(sys.modules, "pyscf", None)
    config = sm.default_pyscf_config()
    assert not validate_pyscf_config_for_save(config, structural_only=True)
    assert validate_pyscf_config_for_save(config)[0].code == "pyscf_unavailable"
    for patch in ({"xc": ""}, {"xc": "pbe", "basis": ""}, {"eps": -1}, {"solvent_model": "bad"}):
        invalid = dict(config, pyscf={**config["pyscf"], **patch})
        assert validate_pyscf_config_for_save(invalid, structural_only=True)


@pytest.mark.parametrize("status", ["colab_pending", "colab_running"])
def test_active_colab_job_cannot_be_deleted(monkeypatch, status):
    from app_core import queue_manager as queue
    monkeypatch.setattr(queue, "get_job", lambda *args: {"status": status})
    monkeypatch.setattr(queue, "mutate_queue_state", lambda fn: fn({"jobs": []}))
    monkeypatch.setattr(queue, "delete_job_record", lambda *args: pytest.fail("active job deleted"))
    assert queue.delete_job_from_queue("s", "j") == "colab_active"


def test_colab_pyscf_save_button(gui, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from app_ui import sidebar
    views, _, _ = gui
    session = dict(session_id="test", pyscf_config=sm.default_pyscf_config())
    stored = []
    monkeypatch.setenv("MOLSCOUT_COLAB_MODE", "only")
    monkeypatch.setitem(sys.modules, "pyscf", None)
    monkeypatch.setattr(sidebar, "get_selected_session", lambda: session)
    monkeypatch.setattr(views, "save_session", stored.append)
    app = AppTest.from_file(str(ROOT / "app/app_pages/pyscf.py"), default_timeout=15).run()
    assert not app.exception
    next(b for b in app.button if "Save config" in b.label).click().run()
    assert not app.exception and not app.error
    assert stored[0]["pyscf_config"]["pyscf"]["xc"] == session["pyscf_config"]["pyscf"]["xc"]


def test_submit_preset_steps_and_irc_input(gui, monkeypatch):
    from app_core.backend_settings import workflow_display

    app = submit_app(monkeypatch).run()
    selector = app.selectbox(key="test_preset")
    assert selector.label == "Preset" and selector.value == "Lite workflow"
    assert selector.options == ["Path only", "Standard", "Full", "TS Opt",
                                "TS Opt + IRC", "IRC", "Vib", "Replot"]
    for key, mask in [("Lite workflow", "ITRV-"), ("Full workflow", "ITRVE"),
                      ("Path only", "I----"), ("TS Opt", "-T---"),
                      ("IRC workflow only", "-TR--"), ("VIB workflow only", "---V-"),
                      ("Figure refresh only", "FIG"), ("IRC", "--R--")]:
        app.selectbox(key="test_preset").select(key).run()
        assert not app.exception
        if mask != "FIG":
            for name, code in zip(("initial_path", "ts_opt", "irc", "vib", "refine"), mask):
                assert app.checkbox(key="test_workflow_step_" + name).value == (code != "-")
    app.selectbox(key="test_method").select("orbmol").run()
    app.selectbox(key="test_preset").select("TS Opt").run()
    assert not app.checkbox(key="test_from_ts").value
    app.selectbox(key="test_preset").select("IRC").run()
    assert app.selectbox(key="test_method").value == "orbmol"
    assert app.checkbox(key="test_from_ts").value
    (app.get("segmented_control") or app.get("button_group"))[1].select("Paste XYZ").run()
    app.text_area[0].input("2\n\nH 0 0 0\nH 0 0 0.74\n").run()
    next(b for b in app.button if b.label == "Add job to queue").click().run()
    assert not app.exception and not app.error
    job, = gui[2]
    assert job["job_id"] == "001"
    assert job["config_overrides"]["IRC_FROM_TS"]
    assert workflow_display(job) == "--R--"
    assert make_request(job, Path(job["output_dir"]).parent)["arguments"]["workflow"] == "IRC"
