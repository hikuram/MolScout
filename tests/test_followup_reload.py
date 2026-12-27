"""Pure-CPU tests for Follow-up priority XYZ selection and Reload same inputs."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))


class FollowupReloadTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self._saved_modules: dict[str, object | None] = {}

        # Stub lightweight app_core dependencies not present in patch-only test shims
        if "app_core.json_submission" not in sys.modules:
            def fake_gui_defaults(cfg: dict):
                method = str(cfg.get("CALC_TYPE", "orbmol"))
                alpb = str(cfg.get("ALPB_SOLVENT", "None"))
                if method == "orbmol+alpb":
                    method = "orbmol"
                mapped = {
                    "method": method,
                    "alpb_solvent": alpb,
                    "charge": int(cfg.get("CHARGE", 0)),
                    "mult": int(cfg.get("MULT", 1)),
                    "temp": float(cfg.get("THERMO_TEMPERATURE", 298.15)),
                    "init_path_method": str(cfg.get("INIT_PATH_METHOD", "DMF")),
                    "scan_mf_on": bool(cfg.get("SCAN_MF_ON", False)),
                    "tauri_size": str(cfg.get("TAURI_SIZE", "l")),
                    "upet_size": str(cfg.get("UPET_SIZE", "s")),
                    "orbmol_version": str(cfg.get("ORBMOL_VERSION", "v2")),
                }
                return "path_search", mapped

            self._saved_modules["app_core.json_submission"] = None
            sys.modules["app_core.json_submission"] = SimpleNamespace(
                gui_defaults_from_config=fake_gui_defaults
            )

        if "app_core.additional_jobs" not in sys.modules:
            def fake_source_cfg(parent: dict):
                cfg = dict(parent.get("config_overrides") or {})
                resolved = Path(parent["output_dir"]) / "resolved_config.json"
                if resolved.is_file():
                    cfg.update(json.loads(resolved.read_text(encoding="utf-8")))
                return cfg

            self._saved_modules["app_core.additional_jobs"] = None
            sys.modules["app_core.additional_jobs"] = SimpleNamespace(
                source_configuration=fake_source_cfg
            )

        if "app_core.config" not in sys.modules:
            self._saved_modules["app_core.config"] = None
            sys.modules["app_core.config"] = SimpleNamespace(
                WORKFLOW_LABELS={
                    "Path only": {"input_mode": "reactant_product"},
                    "Lite workflow": {"input_mode": "reactant_product"},
                    "Full workflow": {"input_mode": "reactant_product"},
                    "TS Opt": {"input_mode": "single_input"},
                    "IRC workflow only": {"input_mode": "single_input"},
                    "IRC": {"input_mode": "single_input"},
                    "VIB workflow only": {"input_mode": "single_input"},
                    "Figure refresh only": {"input_mode": "single_input_with_result"},
                }
            )

        if "app_core.worker_contract" not in sys.modules:
            def fake_read_json(path: Path):
                try:
                    return json.loads(Path(path).read_text(encoding="utf-8"))
                except FileNotFoundError:
                    return {}

            self._saved_modules["app_core.worker_contract"] = None
            sys.modules["app_core.worker_contract"] = SimpleNamespace(read_json=fake_read_json)

        sys.modules.pop("app_core.followup", None)
        import app_core.followup as fu
        self.fu = fu

        self.path_defaults = {
            "preset": "Lite workflow",
            "method": "so3lr-tauri",
            "custom": "so3lr-tauri",
            "orbmol_version": "v2",
            "tauri_size": "l",
            "upet_size": "s",
            "tauri_export_aux": True,
            "alpb_solvent": "None",
            "tblite": "hybrid",
            "tblite_accuracy": 0.02,
            "init_path_method": "DMF",
            "scan_mf_on": False,
            "workflow_step_initial_path": True,
            "workflow_step_ts_opt": True,
            "workflow_step_irc": True,
            "workflow_step_vib": True,
            "workflow_step_refine": False,
            "charge": 0,
            "mult": 1,
            "temp": 298.15,
            "result_name": "result.csv",
            "refine_input_on": True,
            "pick_optpoints_on": True,
            "opt_optpoints_again_on": False,
            "save_fig_on": True,
            "population_mulliken": True,
            "population_mbis": False,
            "population_hirshfeld": False,
            "population_export_mode": "compatible",
            "population_grid_level": 5,
            "population_hirshfeld_xc": "PBE",
            "cross_model": "none",
            "cross_precision": "float32",
            "cross_source": "auto",
        }
        self.concat_defaults = {
            **{k: v for k, v in self.path_defaults.items() if not k.startswith("workflow_step_") and k != "preset"},
            "do_opt": False,
            "do_vib": False,
            "do_refine": False,
        }

    def tearDown(self) -> None:
        for name, orig in self._saved_modules.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig
        sys.modules.pop("app_core.followup", None)
        self._tmp.cleanup()

    def test_xyz_priority_and_shared_preferred_override(self) -> None:
        out = self.tmp_path / "job_prio" / "run_output"
        for rel in (
            "XYZ/lmax_3_tsopt_vib_00.xyz",
            "init_path.traj",
            "init_path.xyz",
            "XYZ/lmax_3_tsopt_unconverged.xyz",
            "optpoints/optpoints.xyz",
            "XYZ/frame_0_opt.xyz",
            "XYZ/lmax_3_tsopt_forward.xyz",
            "XYZ/lmax_3_tsopt.xyz",
            "lmax_3_irc0/irc.traj",
        ):
            p = out / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("2\nH2\nH 0 0 0\nH 0 0 0.74\n", encoding="utf-8")

        parent = {"output_dir": str(out)}
        choices = self.fu.artifact_choices(parent)
        # Global default: converged TS first, vib animation dead last
        self.assertEqual(choices[0], "XYZ/lmax_3_tsopt.xyz")
        self.assertEqual(choices[-1], "XYZ/lmax_3_tsopt_vib_00.xyz")
        self.assertLess(choices.index("XYZ/lmax_3_tsopt_forward.xyz"), choices.index("init_path.traj"))

        # Preset-specific defaults
        self.assertEqual(
            self.fu.order_artifacts_for_preset(choices, "Geometry optimization")[0],
            "XYZ/lmax_3_tsopt_forward.xyz",
        )
        self.assertEqual(
            self.fu.order_artifacts_for_preset(choices, "Vibration")[0],
            "XYZ/frame_0_opt.xyz",
        )
        self.assertEqual(
            self.fu.order_artifacts_for_preset(choices, "CAT")[0],
            "lmax_3_irc0/irc.traj",
        )

        # User-selected preferred .xyz overrides ALL presets consistently
        chosen_xyz = "XYZ/lmax_3_tsopt_unconverged.xyz"
        for preset in ("Geometry optimization", "TS optimization", "Vibration", "Single point", "CAT", "Path search"):
            ordered = self.fu.order_artifacts_for_preset(choices, preset, preferred=(chosen_xyz,))
            self.assertEqual(ordered[0], chosen_xyz)

    def test_reload_same_inputs_works_for_running_and_failed_jobs(self) -> None:
        # 1. Queued / running reactant + product job with no run_output yet
        job_root = self.tmp_path / "jobs" / "001"
        (job_root / "inputs").mkdir(parents=True)
        (job_root / "inputs" / "reactant.xyz").write_text("2\nR\nH 0 0 0\nH 0 0 0.74\n", encoding="utf-8")
        (job_root / "inputs" / "product.xyz").write_text("2\nP\nH 0 0 0\nH 0 0 0.80\n", encoding="utf-8")
        (job_root / "pyscf_config.json").write_text('{"pyscf": {"xc": "pbe0"}}\n', encoding="utf-8")
        (job_root / "job_manifest.json").write_text(
            json.dumps({
                "inputs": [
                    {"role": "reactant", "original_name": "r_orig.xyz", "stored_path": "inputs/reactant.xyz"},
                    {"role": "product", "original_name": "p_orig.xyz", "stored_path": "inputs/product.xyz"},
                ]
            }),
            encoding="utf-8",
        )
        job = {
            "session_id": "s1",
            "job_id": "001",
            "name": "Full workflow",
            "workflow": "Full workflow",
            "status": "colab_running",
            "method": "so3lr-tauri",
            "charge": -1,
            "mult": 2,
            "temperature": 310.0,
            "notes": "SN2 test",
            "output_dir": str(job_root / "run_output"),
            "workflow_steps": {"initial_path": True, "ts_opt": True, "irc": True, "vib": True, "refine": True},
            "config_overrides": {"CALC_TYPE": "so3lr-tauri", "TAURI_SIZE": "m", "CHARGE": -1, "MULT": 2},
        }
        draft = self.fu.prepare_reload_same_inputs(
            job, self.path_defaults, self.concat_defaults, container=True
        )
        self.assertFalse(draft["cat"])
        self.assertTrue(draft["reload"])
        self.assertEqual(draft["preset"], self.fu.RELOAD_PRESET)
        self.assertEqual(draft["values"]["preset"], "Full workflow")
        self.assertEqual(draft["values"]["method"], "so3lr-tauri")
        self.assertEqual(draft["values"]["tauri_size"], "m")
        self.assertEqual(draft["values"]["charge"], -1)
        self.assertEqual(draft["values"]["mult"], 2)
        self.assertTrue(draft["values"]["workflow_step_refine"])
        self.assertEqual([name for name, _ in draft["files"]], ["r_orig.xyz", "p_orig.xyz"])
        self.assertEqual(draft["name"], "SN2 test")
        self.assertEqual(draft["pyscf_config"], {"pyscf": {"xc": "pbe0"}})

        # 2. Failed single-file MF-SCAN job (1 input file only)
        scan_root = self.tmp_path / "jobs" / "002"
        (scan_root / "inputs").mkdir(parents=True)
        (scan_root / "inputs" / "reactant.xyz").write_text("2\nR\nH 0 0 0\nH 0 0 0.74\n", encoding="utf-8")
        scan_job = {
            "session_id": "s1",
            "job_id": "002",
            "workflow": "Path only",
            "status": "failed",
            "method": "pyscf",
            "charge": 0,
            "mult": 1,
            "output_dir": str(scan_root / "run_output"),
            "inputs": [str(scan_root / "inputs" / "reactant.xyz")],
            "workflow_steps": {"initial_path": True, "ts_opt": False, "irc": False, "vib": False, "refine": False},
            "config_overrides": {"CALC_TYPE": "pyscf", "INIT_PATH_METHOD": "SCAN", "SCAN_MF_ON": True},
        }
        scan_draft = self.fu.prepare_reload_same_inputs(
            scan_job, self.path_defaults, self.concat_defaults, container=True
        )
        self.assertFalse(scan_draft["cat"])
        self.assertEqual(scan_draft["values"]["preset"], "Path only")
        self.assertEqual(scan_draft["values"]["init_path_method"], "SCAN")
        self.assertTrue(scan_draft["values"]["scan_mf_on"])
        self.assertEqual(len(scan_draft["files"]), 1)

        # 3. Cancelled multi-file CAT job
        cat_root = self.tmp_path / "jobs" / "003"
        (cat_root / "inputs").mkdir(parents=True)
        for i in range(1, 4):
            (cat_root / "inputs" / f"00{i}_s.xyz").write_text("2\nS\nH 0 0 0\nH 0 0 0.74\n", encoding="utf-8")
        cat_job = {
            "session_id": "s1",
            "job_id": "003",
            "workflow": "Concatenation & Batch",
            "status": "cancelled",
            "method": "hyff-mol-pro",
            "charge": 0,
            "mult": 1,
            "output_dir": str(cat_root / "run_output"),
            "workflow_steps": {"vib": True, "refine": False},
            "config_overrides": {"CALC_TYPE": "hyff-mol-pro", "INIT_PATH_METHOD": "CAT", "REFINE_INPUT_ON": True},
        }
        cat_draft = self.fu.prepare_reload_same_inputs(
            cat_job, self.path_defaults, self.concat_defaults, container=True
        )
        self.assertTrue(cat_draft["cat"])
        self.assertEqual(len(cat_draft["files"]), 3)
        self.assertTrue(cat_draft["values"]["do_opt"])
        self.assertTrue(cat_draft["values"]["do_vib"])
        self.assertFalse(cat_draft["values"]["do_refine"])



    def test_submit_layout_order_theme_and_invariants(self) -> None:
        import ast

        views_src = (ROOT / "app" / "app_ui" / "views.py").read_text(encoding="utf-8")
        tree = ast.parse(views_src)
        fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}

        # Required by test_population_settings.py and test_colab_ui_and_modes.py
        assert "5. Output Settings" in views_src
        for required in (
            "render_queue_panel",
            "render_recent_finished_panel",
            "render_job_submission",
            "submit_path",
            "render_concat_submission",
            "submit_concat",
            "inject_css",
        ):
            self.assertIn(required, fns)

        # inject_css must not hardcode light/dark background hex colors
        css_src = ast.get_source_segment(views_src, fns["inject_css"]) or ""
        for forbidden in ("#ffffff", "#111827", "#dbe4ea", "#d97706", "stBaseButton-primary", "stMetric"):
            self.assertNotIn(forbidden, css_src)

        # In render_job_submission: Preset & Steps comes BEFORE Input files and Method Settings
        sub_src = ast.get_source_segment(views_src, fns["render_job_submission"]) or ""
        pos_preset = sub_src.index("**1. Preset & Steps**")
        pos_steps = sub_src.index('WORKFLOW_STEP_FIELDS["initial_path"]')
        pos_refine_in = sub_src.index("Optimize initial structures")
        pos_optpts = sub_src.index("Extract optimized points (optpoints)")
        pos_inputs = sub_src.index("**2. Input files**")
        pos_module_hdr = sub_src.index('"**Module Settings**"')
        pos_init_path = sub_src.index("render_initial_path_live_controls(")
        pos_init_detail = sub_src.index("render_initial_path_selected_settings(")
        pos_mod_body = sub_src.index("render_module_settings(")
        pos_method = sub_src.index("**3. Method Settings**")
        pos_tblite = sub_src.index('"TBLITE method"')
        pos_refine_method = sub_src.index("render_refine_method_control(")
        pos_params = sub_src.index("**4. Calculation Parameters**")
        pos_output = sub_src.index("**5. Output Settings**")
        self.assertTrue(
            pos_preset
            < pos_steps
            < pos_refine_in
            < pos_optpts
            < pos_inputs
            < pos_module_hdr
            < pos_init_path
            < pos_init_detail
            < pos_mod_body
            < pos_method
            < pos_tblite
            < pos_refine_method
            < pos_params
            < pos_output
        )
        self.assertNotIn("6. Extra Options", sub_src)
        self.assertIn("top_left, top_right = st.columns([1.0, 1.12]", sub_src)
        self.assertIn("bottom_left, bottom_right = st.columns([1.0, 1.12]", sub_src)
        self.assertIn("include_refine_method=False", sub_src)
        self.assertNotIn("stCaptionContainer", css_src)

        # v9: CAT / Batch mirrors the exact same 2-row x 2-column order
        cat_src = ast.get_source_segment(views_src, fns["render_concat_submission"]) or ""
        c_steps = cat_src.index("**1. Batch processing steps (optional)**")
        c_inputs = cat_src.index("**2. Input files**")
        c_module = cat_src.index('"**Module Settings**"')
        c_method = cat_src.index("**3. Method Settings**")
        c_refine = cat_src.index("render_refine_method_control(")
        c_params = cat_src.index("**4. Parameters**")
        c_output = cat_src.index("**5. Output Settings**")
        self.assertTrue(c_steps < c_inputs < c_module < c_method < c_refine < c_params < c_output)
        self.assertIn("top_left, top_right = st.columns([1.0, 1.12]", cat_src)
        self.assertIn("bottom_left, bottom_right = st.columns([1.0, 1.12]", cat_src)
        # Ensure do_opt state is cleared BEFORE do_opt checkbox is instantiated
        self.assertLess(
            cat_src.index("st.session_state[do_opt_key] = False"),
            cat_src.index('"structure optimization"'),
        )

        # No hardcoded theme.base or backgroundColor in .streamlit/config.toml
        cfg_txt = (ROOT / "app" / ".streamlit" / "config.toml").read_text(encoding="utf-8")
        self.assertNotIn("backgroundColor", cfg_txt)
        self.assertNotIn("secondaryBackgroundColor", cfg_txt)

    def test_sidebar_job_column_widths_adapt_to_3digit_and_legacy_ids(self) -> None:
        import ast

        sb_src = (ROOT / "app" / "app_ui" / "sidebar.py").read_text(encoding="utf-8")
        tree = ast.parse(sb_src)
        target_fns = [
            n for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name in {"_supports_param", "_session_jobs_column_config"}
        ]

        class FakeTextColumn:
            def __init__(self, label, *, width=None, pinned=False, help=None):
                self.label = label
                self.width = width
                self.pinned = pinned
                self.help = help

        import inspect as _inspect
        ns = {
            "inspect": _inspect,
            "st": SimpleNamespace(column_config=SimpleNamespace(TextColumn=FakeTextColumn)),
        }
        mod = ast.fix_missing_locations(ast.Module(body=target_fns, type_ignores=[]))
        exec(compile(mod, "sidebar.py", "exec"), ns)

        cfg_3digit = ns["_session_jobs_column_config"](["001", "012", "999"])
        self.assertEqual(cfg_3digit["Job"].width, 58)
        self.assertTrue(cfg_3digit["Job"].pinned)
        self.assertEqual(cfg_3digit["Steps"].width, 64)

        cfg_legacy = ns["_session_jobs_column_config"](["001", "002-lite-workflow"])
        self.assertEqual(cfg_legacy["Job"].width, "small")



    def test_population_settings_isolated_ast_and_monitor_svg_card(self) -> None:
        import ast
        import html as _html
        import math as _math

        views_src = (ROOT / "app" / "app_ui" / "views.py").read_text(encoding="utf-8")
        tree = ast.parse(views_src)
        fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}

        # 1. Replicate test_population_settings.py's exact isolated FakeStreamlit test
        class FakeStreamlit:
            def __init__(self):
                self.session_state = {
                    "job_population_mulliken": True,
                    "job_population_mbis": True,
                    "job_population_hirshfeld": False,
                    "job_population_export_mode": "fast",
                    "job_population_grid_level": 3,
                    "job_population_hirshfeld_xc": "PBE0",
                }
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def expander(self, *args, **kwargs): return self
            def columns(self, spec): return [self] * (spec if isinstance(spec, int) else len(spec))
            def caption(self, *_): pass
            def markdown(self, *_): pass
            def checkbox(self, label, *, key, **kwargs): return self.session_state.get(key, kwargs.get("value", False))
            def radio(self, label, options, *, key, **kwargs): return self.session_state.get(key, options[kwargs.get("index", 0)])
            def number_input(self, label, *, key, **kwargs): return self.session_state.get(key, kwargs.get("value", 0))
            def text_input(self, label, *, key, **kwargs): return self.session_state.get(key, kwargs.get("value", ""))

        fake_st = FakeStreamlit()
        pop_defaults = {
            "population_mulliken": True,
            "population_mbis": False,
            "population_hirshfeld": False,
            "population_export_mode": "compatible",
            "population_grid_level": 5,
            "population_hirshfeld_xc": "PBE",
        }
        ns = {
            "st": fake_st,
            "t": lambda value: value,
            "POPULATION_UI_DEFAULTS": pop_defaults,
            "widget_default_kwargs": lambda key, **defaults: {} if key in fake_st.session_state else defaults,
        }
        mod = ast.fix_missing_locations(ast.Module(body=[fns["render_population_output_settings"]], type_ignores=[]))
        exec(compile(mod, "views.py", "exec"), ns)
        vals = ns["render_population_output_settings"]("job")
        self.assertTrue(vals["population_mbis"])
        self.assertEqual(vals["population_export_mode"], "fast")
        self.assertEqual(vals["population_grid_level"], 3)

        # 2. Verify compact SVG monitor tile builder produces valid HTML + SVG
        mon_ns = {"html": _html, "math": _math}
        mon_mod = ast.fix_missing_locations(
            ast.Module(body=[fns["sparkline_svg"], fns["_compact_monitor_card_html"]], type_ignores=[])
        )
        exec(compile(mon_mod, "views.py", "exec"), mon_ns)
        card = mon_ns["_compact_monitor_card_html"]("CPU", "42%", "load 1.20", [10.0, 25.0, 42.0], color="#0f766e")
        self.assertIn('class="mon-card"', card)
        self.assertIn('class="mon-chart"', card)
        self.assertIn("<svg ", card)
        self.assertIn("42%", card)


if __name__ == "__main__":
    unittest.main()
