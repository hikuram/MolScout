"""CPU checks for IRC planning, profiles, legend identifiers and ASE counts."""
import csv
import json
from pathlib import Path
import sys
from threading import RLock

import numpy as np
import pandas as pd
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "core")]
from irc_chain import plan_chain, write_chain, report_chain, report_refined
from run_metrics import instrument, measure, stage
from upet_primary import UPETPrimaryCalculator
from app_core.irc_jobs import prepare_chain


def segment(a, b):
    frames = []
    for x, energy in zip(np.linspace(a, b, 5), [0., .04, .08, .07, 0.]):
        mol = Atoms("H2", positions=[[0, 0, 0], [x, 0, 0]])
        mol.calc = SinglePointCalculator(mol, energy=energy)
        frames.append(mol)
    return frames


def options():
    return dict(join_A=.05, join_kcal=.2, thin="stride", stride=10, step_A=2., step_kcal=3.,
                sources=[dict(artifact="irc.traj", job_id=k, level="same", ts_frame=1) for k in ("a", "b")])


@pytest.mark.parametrize("mode", ["none", "stride", "energy", "rmsd", "either"])
def test_protect_recorded_ts_in_both_directions(mode):
    opts = dict(options(), thin=mode)
    frames, mapping, data = plan_chain([segment(1, 2), segment(3, 2)], opts, 0, 1)
    assert len(frames) == (9 if mode == "none" else 5)
    assert [s["reversed"] for s in data["segments"]] == [False, True]
    assert [frames[s["ts_frame"]].get_distance(0, 1) for s in data["segments"]] == [1.25, 2.75]
    join, = data["junctions"]
    assert join["merged"] and join["left_frame"] == join["right_frame"]
    assert [r["original_frame"] for r in mapping if r["global_frame"] == join["left_frame"]] == [4, 4]


def test_orientation_uses_whole_chain():
    opts = options()
    opts["sources"].append(dict(opts["sources"][0]))
    _, _, plan = plan_chain([segment(1, 5), segment(5, 4.9), segment(5, 8)], opts, 0, 1)
    assert [s["reversed"] for s in plan["segments"]] == [False, False, False]
    # The middle trajectory has a locally perfect match at its first end.
    _, _, plan = plan_chain([segment(1, 4.9), segment(5, 4), segment(5, 8)], opts, 0, 1)
    assert [s["reversed"] for s in plan["segments"]] == [False, True, False]


@pytest.mark.parametrize("why", ["method", "rmsd", "energy", "convergence", "unknown"])
def test_unverified_junction_is_not_bridged(why):
    opts = options()
    paths = [segment(1, 2), segment(2, 3)]
    if why == "method":
        opts["sources"][1]["level"] = "other"
    if why == "rmsd":
        paths[1] = segment(2.2, 3)
    if why == "energy":
        paths[1][0].calc.results["energy"] = .1
    if why == "convergence":
        opts["sources"][0]["unconverged"] = True
    if why == "unknown":
        opts["sources"][1].pop("level")
    frames, _, plan = plan_chain(paths, opts, 0, 1)
    assert len(frames) == 6 and plan["warnings"]
    assert not plan["junctions"][0]["merged"]
    from irc_chain import stationary_points
    table = stationary_points(plan, [1, 3, 2, 4, 7, 6])
    assert [p["label"] for p in table] == ["R", "TS1", "P1", "R2", "TS2", "P"]
    assert table[4]["barrier_kcal"] == 3


def test_chain_outputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plan = write_chain([segment(1, 2), segment(3, 2)], options(), 0, 1)
    frames = read("init_path.traj", ":")
    assert len(frames) == 5 and all(a.calc is None for a in frames)
    assert len(pd.read_csv("concat_mapping.csv")) == 6
    assert [a.info["irc_point"] for a in frames] == ["R", "TS1", "Int1", "TS2", "P"]
    assert all(a.info["irc_block"] == 1 for a in frames)
    table = pd.DataFrame({"energy [kcal/mol]": [-10, -5, -9, 0, -7]})
    report_chain(plan, table, "model", True)
    data = json.loads(Path("irc_chain.json").read_text())
    assert [p["label"] for p in data["stationary_points"]] == ["R", "TS1", "Int1", "TS2", "P"]
    assert data["stationary_points"][3]["barrier_kcal"] == 9.
    for plot in ("irc_profile", "irc_levels"):
        assert Path(plot+".png").read_bytes().startswith(b"\x89PNG")
        assert Path(plot+".pdf").read_bytes().startswith(b"%PDF")
    table["energy_refine [kcal/mol]"] = [0, 4, np.nan, 7, 1]
    report_refined(plan, table, "DFT", False)
    assert not Path("irc_chain_refined.json").exists()
    report_refined(plan, table.fillna(-1.), "DFT", False)
    assert pd.read_csv("stationary_points_refined.csv").barrier_kcal.iloc[3] == 8.


def test_trajectory_provenance(tmp_path):
    inputs = []
    for job, frames in [("a", segment(1, 2)), ("b", segment(3, 2))]:
        root = tmp_path / job / "run_output"
        artifact = "ts_irc0/irc.traj"
        (root / "Json").mkdir(parents=True)
        (root / artifact).parent.mkdir()
        write(root / artifact, frames)
        (root / "resolved_config.json").write_text(json.dumps(dict(
            CALC_TYPE="upet-omol", UPET_SIZE="l", CHARGE=0, MULT=1)))
        record = dict(ts_xyz="ts.xyz", endpoints={"forward": {"converged": True}},
                      trajectories={"irc0": dict(file=artifact, ts_frame=1)})
        (root / "Json/irc_summary.json").write_text(json.dumps({"paths":[record]}))
        inputs.append(root / artifact)
    opts, plan = prepare_chain(inputs, None, options(), 0, 1)
    assert plan["retained_frames"] == 5 and plan["segments"][1]["source_ts"] == 1
    assert [s["job_id"] for s in opts["sources"]] == ["a", "b"]
    with pytest.raises(ValueError, match="charge or multiplicity"):
        prepare_chain(inputs, None, options(), 1, 1)
    with pytest.raises(ValueError, match="same path"):
        prepare_chain(inputs * 2, None, options(), 0, 1)


def test_legacy_fallback_and_manual(tmp_path):
    f = tmp_path / "a.traj"
    frames = segment(1, 2)
    write(f, frames)
    _, plan = prepare_chain([f], None, options(), 0, 1)
    assert plan["segments"][0]["source_ts"] == 2 and plan["warnings"]
    frames[-1].calc = None
    write(f, frames)
    with pytest.raises(ValueError, match="unique"):
        prepare_chain([f], None, options(), 0, 1)
    _, plan = prepare_chain([f], None, dict(options(), ts_indices="3"), 0, 1)
    assert plan["segments"][0]["source_ts"] == 3
    with pytest.raises(ValueError, match="every frame"):
        prepare_chain([f], None, dict(options(), thin="energy", ts_indices="1"), 0, 1)


class Model(Calculator):
    implemented_properties = ["energy", "forces"]
    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results = {"energy": 1.}
        if "forces" in properties:
            self.results["forces"] = np.ones((len(atoms), 3))


def test_metrics_caches_and_stages(tmp_path):
    a = Atoms("H")
    with measure(tmp_path, "synthetic") as session:
        engine = instrument(Model())
        with stage("opt"):
            a.calc = instrument(engine)
            a.get_potential_energy()
            a.get_forces()
            a.get_forces()
            with stage("nested"):
                a.get_potential_energy()
            a.positions += 1.
            a.get_forces()
    table = pd.read_csv(tmp_path / "performance.csv").set_index("stage")
    assert session.rows["opt"].calculate_calls == 3
    assert table.loc["opt", "force_evaluations"] == 2
    assert table.loc["opt", "energy_only"] == 1
    assert table.loc["nested", "calculate_calls"] == 0
    assert (table.wall_s >= table.calculator_s).all()
    with measure(tmp_path, "PET", "deferred") as session:
        for _ in range(2):
            b = Atoms("H", calculator=UPETPrimaryCalculator(instrument(engine), RLock()))
            b.get_forces()
    assert session.rows["deferred"].force_evaluations == 1
    assert session.rows["deferred"].calculate_calls == 2
    assert (tmp_path / "performance_refinement.csv").exists()


def test_error_metrics(tmp_path):
    class Broken(Model):
        def calculate(self, *args, **kwargs):
            raise RuntimeError("failed")
    with pytest.raises(RuntimeError), measure(tmp_path, "model"):
        Atoms("H", calculator=instrument(Broken())).get_forces()
    with (tmp_path / "performance.csv").open() as stream:
        row, = csv.DictReader(stream)
    assert row["status"] == "interrupted" and row["failures"] == "1"


def test_legend_and_dataset():
    pytest.importorskip("chemiscope")
    from app_core.trajectory_viewer import legend_labels, build_chemiscope_dataset
    names = {"a": "同じ長い計算条件の名前", "b": "同じ長い計算条件の名前", "c": "PET-OMol-L"}
    labels = legend_labels(names)
    assert len(set(labels.values())) == 3 and len(labels["a"]) <= 7
    assert labels["c"] == names["c"]
    assert legend_labels(names, "Numbered")["b"] == "S2"
    assert legend_labels(names, "Full")["a"] == names["a"]
    for values in (list(labels.values()), ["1", "2", "3"]):
        data, settings = build_chemiscope_dataset([Atoms("H")]*3, pd.DataFrame(
            dict(source=list(names), series_label=values)), "test", False, 50)
        assert settings["map"]["symbol"] == "series_label"
        assert data["properties"]["series_label"]["values"] == values
        assert data["properties"]["source"]["values"] == list(names)


def test_multiple_targets_and_evaluated_trajectory(tmp_path, monkeypatch):
    import default_config as g
    import artifact_eval as ae
    import ase_calculators
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(g, "MULT", 1)
    monkeypatch.setattr(g, "CHARGE", 0, raising=False)
    monkeypatch.setattr(ase_calculators, "make_calculator", lambda *args: Model())
    frames = segment(1., 2.)
    for i, frame in enumerate(frames):
        write("current.xyz", frame)
        ae.record_target("current.xyz", "result.csv", i, i * .1, 1.)
    path = tmp_path / ae.TARGET_DIR
    targets = path / "targets.traj"
    records = path / "targets.json"
    assert len(read(targets, ":")) == len(frames)
    table = ae.evaluate(targets, tmp_path, "orbmol", thermal_records=records,
                        refinement=True, exact_target_series=True)
    assert table[ae.THERMAL].to_list() == pytest.approx([0, .1, .2, .3, .4])
    result = read("evaluated.traj", ":")
    assert [a.info["source_frame"] for a in result] == list(range(5))
    assert [a.info["geometry_sha256"] for a in result] == table.geometry_sha256.to_list()


def test_metrics_preserve_user_named_result(tmp_path):
    f = tmp_path / "performance.csv"
    f.write_text("original")
    with measure(tmp_path, "model"):
        pass
    assert f.read_text() == "original"
    assert (tmp_path / "molscout_performance.csv").exists()


def test_scf_energy_scanner_and_cache(tmp_path):
    pytest.importorskip("pyscf")
    from pyscf import gto, dft, lib
    from pyscf_3c import PySCFCalculator
    from pyscf_exporter import _resolve_pyscf_method
    with lib.with_omp_threads(1), measure(tmp_path, "pyscf") as session:
        mol = gto.M(atom="H 0 0 0; H 0 0 0.81", basis="sto-3g", verbose=0)
        mf = dft.RKS(mol, xc="PBE")
        mf.grids.level = 1
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, .81]], calculator=instrument(PySCFCalculator(mf)))
        energy = atoms.get_potential_energy()
        assert _resolve_pyscf_method(atoms.calc).converged
        forces = atoms.get_forces()
        assert np.isfinite(forces).all()
        assert atoms.get_potential_energy() == pytest.approx(energy, abs=1e-5)
        np.testing.assert_allclose(atoms.get_forces(), forces)
    counts = session.rows["other"]
    assert (counts.calculate_calls, counts.energy_only, counts.force_evaluations) == (2, 1, 1)


def test_discontinuity_and_recalculated_peak(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plan = write_chain([segment(1, 2), segment(2.5, 3)], options(), 0, 1)
    assert [a.info["irc_block"] for a in read("init_path.traj", ":")] == [1, 1, 1, 2, 2, 2]
    table = pd.DataFrame({"energy [kcal/mol]": [0., 2., 4., 3., 6., 2.]})
    report_chain(plan, table, "model", False)
    data = json.loads(Path("irc_chain.json").read_text())
    assert data["shifted_peaks"] == [dict(ts="TS1", ts_frame=1, peak_frame=2)]
