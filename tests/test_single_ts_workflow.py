"""CPU-only workflow contract tests; no MLIP, Sella or DFT accuracy claim.

Execute the actual Core functions with small I/O and calculator doubles, as
MolScout's top-level imports require the full GPU/quantum chemistry stack.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from time import perf_counter
from typing import List

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_functions(namespace, filename, names):
    tree = ast.parse((ROOT / filename).read_text(encoding="utf-8"))
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in selected} == set(names)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(ROOT / filename), "exec"), namespace)


class Frame:
    def __init__(self, coordinate):
        self.coordinate = coordinate
        self.calc = None
        self.info = {}

    def get_potential_energy(self):
        return self.coordinate * 0.1


@pytest.fixture
def core(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    cfg = SimpleNamespace(
        R_CSV="result.csv", I_TRAJ="input.traj", INIT_PATH_SEARCH_ON=False,
        INIT_PATH_METHOD="DMF", TSOPT_ON=True, IRC_ON=True,
        PICK_OPTPOINTS_ON=False, OPT_OPTPOINTS_AGAIN_ON=True,
        CHARGE=0, MULT=1, CURRENT_DIR=str(tmp_path), SUGGESTIONS=[],
        TIME_LOG_NAME="timing.log", VIB_ON=True, REFINE_ENERGY_ON=True,
        REFINE_CALC_TYPE="pyscf_high", CALC_TYPE="orbmol", SAVE_FIG_ON=False,
        WRITE_SUGGESTIONS_ON=False, PRESERVE_CSV_ON=False,
        EV_TO_KCAL_MOL=23.0605, EV_TO_HARTREE=1 / 27.2114,
        FIXED_ATOMS=[], SELLA_INTERNAL_AUTO=False, SELLA_INTERNAL=False,
        TSOPT_FMAX=0.0004, REFINE_INPUT_ON=False,
        THERMO_EXTRA_CSV_COLUMNS=["energy_LL_vib [kcal/mol]", "thermal_corr_G [kcal/mol]"],
    )
    calls, messages = [], []
    unit = 0.000123984

    def write(name, frames):
        if isinstance(frames, Frame):
            frames = [frames]
        path = Path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([f.coordinate for f in frames]))

    def read(name, index=None):
        frames = [Frame(x) for x in json.loads(Path(name).read_text())]
        return frames if index == ":" else frames[-1]

    def split(name, prefix):
        files = []
        for i, f in enumerate(read(name, index=":")):
            filename = f"{prefix}_{i}.xyz"
            write(filename, f)
            files.append(filename)
        return files

    def energies(name, csv_name=None, energy_recalc=False, previous_image=None):
        frames = read(name, index=":")
        calls.append(("energies", name, [f.coordinate for f in frames], energy_recalc))
        df = pd.DataFrame({"# image": range(len(frames)),
                           "energy [kcal/mol]": [f.get_potential_energy() * cfg.EV_TO_KCAL_MOL for f in frames]})
        if previous_image is not None:
            df["previous_#image"] = previous_image
        df["Delta E vs. reactant [kcal/mol]"] = df["energy [kcal/mol]"] - df["energy [kcal/mol]"].iloc[0]
        df.to_csv(csv_name or "irc_energy.csv", index=False)

    def peaks(name, *args, **kwargs):
        files = split(name, "lmax")
        cfg.HIGHEST_PEAK_FILE = files[1] if len(files) == 3 else None
        return files, np.arange(len(files))

    def tsopt(name):
        calls.append(("tsopt", name, read(name).coordinate))
        result = Frame(read(name).coordinate + 10)
        write(os.path.splitext(name)[0] + "_tsopt.xyz", result)
        return result

    def irc(name, record):
        calls.append(("irc", name, read(name).coordinate))
        return [3.0, 4.0]

    def vib(name, is_ts=None):
        calls.append(("vib", name, read(name).coordinate, is_ts))
        return [1.0] * 6, 5.0, 2.0

    def refine(name, refine_type):
        calls.append(("refine", name, read(name).coordinate))
        return [-1.0, -23.0605]

    monkeypatch.syspath_prepend(str(ROOT / "core"))
    from run_metrics import stage
    ns = dict(os=os, pd=pd, np=np, List=List, Atoms=Frame, g=cfg, stage=stage,
              units=SimpleNamespace(invcm=unit), timepfc=perf_counter,
              log=lambda tag, msg: messages.append((tag, msg)),
              read=read, write=write, split_traj_to_xyz=split,
              traj_to_xyz=write_as_xyz(write),
              write_line=lambda name, text: open_append(name, text),
              extract_peaks_from_traj=peaks, write_energies=energies,
              tsopt_img=tsopt, irc_img=irc, write_summary=lambda *args: None, vib_img=vib,
              refine_energy_img=refine, log_thermochemistry_context=lambda: None,
              opt_img=lambda name: (_ for _ in ()).throw(AssertionError("unexpected re-optimization")))
    load_functions(ns, "core/molscout.py", {
        "process_local_maxima", "make_optpoints_traj", "build_thermo_csv_output",
        "classify_vibration_modes", "finalize_run", "process_batch_frames",
    })
    ns.update(calls=calls, messages=messages)
    return ns


def write_as_xyz(write):
    return lambda frames, name: write(name, frames)


def open_append(name, text):
    with open(name, "a", encoding="utf-8") as f:
        f.write(text)


def prepare(core, values):
    core["write"]("input.traj", [Frame(x) for x in values])
    core["write_energies"]("input.traj", "result.csv")
    core["calls"].clear()


@pytest.mark.parametrize("pick,irc,vib,refine", [
    (False, True, True, True), (True, False, True, True),
    (False, False, False, False), (True, True, False, True),
])
def test_direct_ts_uses_optimized_structure_and_preserves_input(core, pick, irc, vib, refine):
    g = core["g"]
    g.PICK_OPTPOINTS_ON, g.IRC_ON, g.VIB_ON, g.REFINE_ENERGY_ON = pick, irc, vib, refine
    prepare(core, [1])
    core["process_local_maxima"]()
    core["finalize_run"]()
    events = core["calls"]
    assert [e for e in events if e[0] == "tsopt"] == [("tsopt", "lmax_0.xyz", 1)]
    assert [e for e in events if e[0] == "irc"] == ([("irc", "lmax_0_tsopt.xyz", 11)] if irc else [])
    assert [e for e in events if e[0] == "vib"] == ([("vib", "optpoints/optpoints_0.xyz", 11, True)] if vib else [])
    assert [e for e in events if e[0] == "refine"] == ([("refine", "optpoints/optpoints_0.xyz", 11)] if refine else [])
    assert ("energies", "optpoints/optpoints.traj", [11], True) in events
    assert g.ORIG_R_CSV == "result.csv" and g.R_CSV == "optpoints/result_optpoints.csv"
    assert core["read"]("input.traj").coordinate == 1
    assert core["read"]("optpoints/optpoints.traj").coordinate == 11
    before, after = pd.read_csv("result.csv"), pd.read_csv(g.R_CSV)
    assert len(before) == len(after) == 1
    assert after["previous_#image"].tolist() == [0]
    assert after["energy [kcal/mol]"].iloc[0] == pytest.approx(11 * .1 * g.EV_TO_KCAL_MOL)
    assert before["time_TSopt [s]"].iloc[0] >= 0
    for df in (before, after):
        for col in df.columns:
            if col.startswith("Delta ") and " vs. reactant " in col:
                assert df[col].isna().all()


def test_direct_ts_failure_never_uses_old_success_file(core):
    prepare(core, [1])
    core["write"]("lmax_0_tsopt.xyz", Frame(999))
    def fail(name):
        core["calls"].append(("failed", name))
        raise RuntimeError("not converged")
    core["tsopt_img"] = fail
    core["process_local_maxima"]()
    core["finalize_run"]()
    assert core["calls"] == [("failed", "lmax_0.xyz")]
    assert not Path("optpoints/optpoints.traj").exists()
    assert not core["g"].PICK_OPTPOINTS_ON
    assert any(tag == "Warn" and "skipping optpoints" in msg for tag, msg in core["messages"])
    assert pd.isna(pd.read_csv("result.csv")["time_IRC [s]"].iloc[0])


@pytest.mark.parametrize("ts,irc", [(False, False), (False, True)])
def test_single_input_without_tsopt_remains_unoptimized(core, ts, irc):
    prepare(core, [2])
    g = core["g"]
    g.TSOPT_ON, g.IRC_ON, g.PICK_OPTPOINTS_ON = ts, irc, True
    core["process_local_maxima"]()
    assert core["calls"] == [("vib", "lmax_0.xyz", 2, False), ("refine", "lmax_0.xyz", 2)]
    assert not g.PICK_OPTPOINTS_ON
    if irc:
        assert any(tag == "Warn" and "requires TSOPT_ON" in msg for tag, msg in core["messages"])


@pytest.mark.parametrize("generated", [False, True])
def test_two_endpoints_are_not_ts_candidates(core, generated):
    prepare(core, [1, 3])
    core["g"].INIT_PATH_SEARCH_ON = generated
    core["process_local_maxima"]()
    assert not any(e[0] in {"tsopt", "irc"} for e in core["calls"])
    assert [e[-1] for e in core["calls"] if e[0] == "vib"] == [False, False]


def test_legacy_three_frame_path(core):
    prepare(core, [1, 2, 3])
    g = core["g"]
    g.INIT_PATH_SEARCH_ON, g.PICK_OPTPOINTS_ON, g.OPT_OPTPOINTS_AGAIN_ON = True, True, False
    core["process_local_maxima"]()
    core["finalize_run"]()
    assert [e for e in core["calls"] if e[0] == "tsopt"] == [("tsopt", "lmax_1.xyz", 2)]
    assert [e[2:] for e in core["calls"] if e[0] == "vib"] == [(1, False), (12, True), (3, False)]
    df = pd.read_csv(g.R_CSV)
    assert df["previous_#image"].tolist() == [0, 1, 2]
    assert df["Delta G vs. reactant [kcal/mol]"].tolist() == [0, 0, 0]


def test_figure_refresh_does_not_change_csv(core):
    prepare(core, [1])
    core["g"].PRESERVE_CSV_ON = True
    before = Path("result.csv").read_bytes()
    core["finalize_run"]()
    assert Path("result.csv").read_bytes() == before
    assert not core["calls"]


@pytest.mark.parametrize("frequencies,role,expected", [
    ([273j, 3j, 80], True, (True, 0)),
    ([40j, 80], True, None),
    ([20j, 80], False, (False, None)),
    ([426j, 80], False, None),
    ([280j, 75j, 80], True, None),
    ([280j, 75j, 80], None, None),
    ([280j, 3j, 80], None, (True, 0)),
    ([80, 100], None, (False, None)),
    ([-100, 80], True, (True, 0)),
    ([float("nan"), 80], None, None),
])
def test_imaginary_mode_policy(core, frequencies, role, expected):
    values = [f * core["units"].invcm for f in frequencies]
    result = core["classify_vibration_modes"](values, role, "structure")
    assert result == expected
    if expected is None:
        assert any(tag == "Warn" and "skipped" in msg for tag, msg in core["messages"])
    if 3j in frequencies or 20j in frequencies:
        assert any(tag == "Warn" and "small imaginary" in msg for tag, msg in core["messages"])


def test_rejected_thermo_keeps_raw_vibrations_and_energy(core):
    prepare(core, [1])
    clean = []
    class FakeVibrations:
        def __init__(self, img, name):
            self.img = img
        def run(self):
            pass
        def summary(self, log):
            Path(log).write_text("raw: 426i")
        def get_frequencies(self):
            return np.array([426j, 3j, 80])
        def get_energies(self):
            return self.get_frequencies() * core["units"].invcm
        def clean(self):
            clean.append(True)
    core.update(Vibrations=FakeVibrations, make_calculator=lambda *args: None,
                generate_vibration_xyz=lambda *args, output: Path(output).touch())
    load_functions(core, "core/molscout.py", {"vib_img"})
    raw = core["vib_img"]("input.traj", is_ts=False)
    assert raw[0] == [None] * 6 and raw[2] is None
    assert raw[1] == pytest.approx(0.1 * core["g"].EV_TO_KCAL_MOL)
    assert Path("input_vibsummary.txt").exists() and clean == [True]
    assert len(list(Path(".").glob("input_vib_*.xyz"))) == 3


def test_invalid_thermo_does_not_suppress_refinement(core):
    prepare(core, [1])
    core["vib_img"] = lambda *a, **kw: ([None] * 6, 5.0, None)
    core["process_local_maxima"]()
    core["finalize_run"]()
    df = pd.read_csv(core["g"].R_CSV)
    assert df["energy_refine [kcal/mol]"].iloc[0] == pytest.approx(-23.0605)
    assert df["G [kcal/mol]"].isna().all()
    assert df["G_refine [kcal/mol] (HL//LL)"].isna().all()
    assert df["energy_LL_vib [kcal/mol]"].iloc[0] == 5.0


@pytest.mark.parametrize("converged", [True, False, None])
def test_tsopt_success_artifact_only_after_convergence(core, converged):
    core["write"]("candidate.xyz", Frame(2))
    core["write"]("candidate_tsopt.xyz", Frame(999))
    class FakeSella:
        def __init__(self, atoms, trajectory, **kwargs):
            self.atoms, self.trajectory = atoms, trajectory
        def run(self, fmax, steps):
            self.atoms.coordinate = 3
            core["write"](self.trajectory, self.atoms)
            return converged
        def converged(self):
            return True
    core.update(Sella=FakeSella, make_calculator=lambda *args: None)
    load_functions(core, "core/molscout.py", {"tsopt_img"})
    if converged is False:
        with pytest.raises(RuntimeError, match="did not converge"):
            core["tsopt_img"]("candidate.xyz")
        assert not Path("candidate_tsopt.xyz").exists()
        assert core["read"]("candidate_tsopt_unconverged.xyz").coordinate == 3
    else:
        core["tsopt_img"]("candidate.xyz")
        assert core["read"]("candidate_tsopt.xyz").coordinate == 3
    assert Path("candidate_tsopt.traj").exists()


@pytest.mark.parametrize("do_opt", [False, True])
def test_cat_remains_batch_with_expected_vibration_role(core, do_opt):
    prepare(core, [1, 2])
    g = core["g"]
    g.INIT_PATH_SEARCH_ON, g.INIT_PATH_METHOD, g.REFINE_INPUT_ON = True, "CAT", do_opt
    def optimize(name):
        result = Frame(core["read"](name).coordinate + 20)
        core["write"](os.path.splitext(name)[0] + "_opt.xyz", result)
        return result
    core["opt_img"] = optimize
    core["process_batch_frames"]()
    events = core["calls"]
    assert [e[-1] for e in events if e[0] == "vib"] == ([False, False] if do_opt else [None, None])
    assert not any(e[0] in {"tsopt", "irc"} for e in events)
    assert not Path("optpoints").exists()
    assert len(pd.read_csv(g.R_CSV)) == 2


def test_one_frame_energy_reference_is_blank(core):
    class FakeTrajectory:
        def __init__(self, path, mode="r"):
            self.frames = core["read"](path, index=":")
        def __iter__(self):
            return iter(self.frames)
        def close(self):
            pass
    prepare(core, [1])
    core.update(Trajectory=FakeTrajectory, HAS_RMSD=False)
    load_functions(core, "core/traj_utils.py", {"write_energies"})
    core["write_energies"]("input.traj", "new.csv")
    assert pd.isna(pd.read_csv("new.csv")["Delta E vs. reactant [kcal/mol]"].iloc[0])
    core["write"]("input.traj", [Frame(1), Frame(2)])
    core["write_energies"]("input.traj", "new.csv")
    assert pd.read_csv("new.csv")["Delta E vs. reactant [kcal/mol]"].tolist() == pytest.approx([0.0, 2.30605])


def test_single_frame_plot_renders_marker_and_no_blank_delta_panel(monkeypatch, tmp_path):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    utils = ModuleType("utils")
    utils.log = lambda *args: None
    monkeypatch.setitem(sys.modules, "utils", utils)
    spec = importlib.util.spec_from_file_location("ms_plot_under_test", ROOT / "core/instant_plot.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    figures = []
    actual_save = plt.savefig
    def capture(*a, **kw):
        figures.append(plt.gcf())
        return actual_save(*a, **kw)
    monkeypatch.setattr(plt, "savefig", capture)
    df = pd.DataFrame({"# image": [0], "previous_#image": [0],
                       "energy [kcal/mol]": [-200.0],
                       "Delta E vs. reactant [kcal/mol]": [np.nan]})
    output = tmp_path / "single.png"
    module.instant_plot(df, None, str(output))
    axes = [a for a in figures[0].axes if a.get_visible()]
    assert output.stat().st_size > 0 and len(axes) == 1
    assert any(line.get_marker() == "o" and list(line.get_xdata()) == [0.0] for line in axes[0].lines)


def test_cat_gui_and_json_flags():
    sys.path.insert(0, str(ROOT / "app"))
    from app_core import json_submission
    ns = vars(json_submission)
    config = {"INIT_PATH_METHOD": "CAT", "INIT_PATH_SEARCH_ON": True,
              "PICK_OPTPOINTS_ON": True, "OPT_OPTPOINTS_AGAIN_ON": True,
              "TSOPT_ON": True, "IRC_ON": True}
    normalized = ns["normalize_runtime_config"](config)
    for key in ("PICK_OPTPOINTS_ON", "OPT_OPTPOINTS_AGAIN_ON", "TSOPT_ON", "IRC_ON"):
        assert normalized[key] is False and config[key] is True
    section, defaults = ns["gui_defaults_from_config"](config)
    assert section == "concat" and defaults["pick_optpoints_on"] is False
    assert defaults["opt_optpoints_again_on"] is False
    tree = ast.parse((ROOT / "app/app_ui/views.py").read_text())
    by_name = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    for name in ("render_concat_submission", "render_concat_workflow_preview_dialog"):
        assert "Extract optimized points (optpoints)" not in ast.unparse(by_name[name])
        assert "Pick and re-optimize optpoints" not in ast.unparse(by_name[name])


def test_direct_irc_requires_explicit_opt_in(core):
    prepare(core, [2])
    g = core["g"]
    g.TSOPT_ON, g.IRC_FROM_TS, g.IRC_ON = False, True, True
    core["process_local_maxima"]()
    assert core["calls"] == [
        ("irc", "lmax_0.xyz", 2), ("vib", "lmax_0.xyz", 2, True), ("refine", "lmax_0.xyz", 2)]
    prepare(core, [1, 2, 3])
    with pytest.raises(ValueError, match="exactly one"):
        core["process_local_maxima"]()
    assert not core["calls"]


def test_fixed_atoms_vibrate_mobile_coordinates_only(core):
    from ase.build import molecule
    from ase.calculators.emt import EMT
    from ase.constraints import FixAtoms
    from ase.vibrations import Vibrations

    atoms = molecule("H2O")
    captured = []
    core["g"].FIXED_ATOMS = [0]
    core.update(read=lambda path: atoms, FixAtoms=FixAtoms, Vibrations=Vibrations,
                make_calculator=lambda *args: EMT(), get_symmetry_info=lambda *args, **kw: ("nonlinear", 2, False),
                generate_vibration_xyz=lambda img, result, i, **kw: captured.append(result))
    load_functions(core, "core/molscout.py", {"vib_img"})
    values, energy, correction = core["vib_img"]("water.xyz")
    assert values == [None] * 6 and correction is None and np.isfinite(energy)
    assert len(captured) == 3
    spectrum = captured[0]
    assert not spectrum.projected and len(spectrum.get_energies()) == 6
    assert all(np.allclose(mode[0], 0) for mode in spectrum.modes_cart)
    assert "thermochemistry skipped" in Path("water_vibsummary.txt").read_text()
    core["g"].FIXED_ATOMS = [0, 1, 2]
    assert core["vib_img"]("water.xyz")[2] is None
    assert len(captured) == 3
