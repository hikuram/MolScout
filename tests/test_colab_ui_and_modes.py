"""Pure-CPU tests for 3-mode Colab configuration and compact native job tables."""
from __future__ import annotations

import ast
import importlib
import json
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))


class ColabModesAndJobTablesTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self._saved_env = os.environ.get("MOLSCOUT_COLAB_MODE")
        self._saved_modules: dict[str, object | None] = {}

        lock_dir = self.tmp_path / "locks"
        lock_dir.mkdir(parents=True)

        @contextmanager
        def fake_locked_file(path: Path):
            yield

        stubs = {
            "app_core.paths": SimpleNamespace(LOCK_DIR=lock_dir),
            "app_core.session_manager": SimpleNamespace(
                get_job=lambda s, j: None,
                job_dir=lambda s, j: self.tmp_path / s / j,
                save_job=lambda p: None,
            ),
            "app_core.utils": SimpleNamespace(
                locked_file=fake_locked_file,
                now_iso=lambda: "2026-12-23T12:00:00+00:00",
            ),
            "app_core.worker_contract": SimpleNamespace(
                REQUEST="execution_request.json",
                STATUS="execution_status.json",
                atomic_json=lambda p, d: None,
                make_request=lambda j, r: {},
                read_json=lambda p: {},
            ),
            "app_core.backend_settings": SimpleNamespace(
                method_display=lambda j: "OrbMol-v2" if j.get("method") == "orbmol" else str(j.get("method", "-")),
                workflow_display=lambda j: "ITRV-",
            ),
            "app_ui.i18n": SimpleNamespace(t=lambda s: s),
        }
        for name, mod in stubs.items():
            self._saved_modules[name] = sys.modules.get(name)
            sys.modules[name] = mod

        # Stub streamlit minimally so job_tables imports cleanly without Streamlit installed
        class FakeColumnConfig:
            class TextColumn:
                def __init__(self, label, *, pinned=False, width=None):
                    self.label = label
            class ListColumn:
                def __init__(self, label):
                    self.label = label
            class MultiselectColumn:
                def __init__(self, label, *, options=None, color="auto", width=None):
                    self.label = label
                    self.options = options
                    self.color = color
            class LinkColumn:
                def __init__(self, label, *, display_text=None, width=None):
                    self.label = label
            class ButtonColumn:
                def __init__(self, label, *, key, type="secondary", width=None):
                    self.label = label
                    self.key = key
                    self.type = type

        self.st_calls: list[dict] = []
        self.fake_st = SimpleNamespace(
            session_state={},
            column_config=FakeColumnConfig,
            dataframe=lambda df, **kw: self.st_calls.append({"df": df, "kw": kw}),
        )
        self._saved_modules["streamlit"] = sys.modules.get("streamlit")
        sys.modules["streamlit"] = self.fake_st

        self.opened: list[tuple] = []
        self._saved_modules["app_ui.sidebar"] = sys.modules.get("app_ui.sidebar")
        sys.modules["app_ui.sidebar"] = SimpleNamespace(
            database_page_url=lambda page, sid, jid: f"http://localhost:8501/{page}?db_session={sid}&db_job={jid}",
            open_in_database_page=lambda page, sid, jids: self.opened.append((page, sid, jids)),
        )

        sys.modules.pop("app_core.colab_bridge", None)
        sys.modules.pop("app_ui.job_tables", None)
        import app_core.colab_bridge as bridge
        import app_ui.job_tables as jt

        self.bridge = importlib.reload(bridge)
        self.jt = importlib.reload(jt)

    def tearDown(self) -> None:
        if self._saved_env is None:
            os.environ.pop("MOLSCOUT_COLAB_MODE", None)
        else:
            os.environ["MOLSCOUT_COLAB_MODE"] = self._saved_env
        for name, orig in self._saved_modules.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig
        sys.modules.pop("app_core.colab_bridge", None)
        sys.modules.pop("app_ui.job_tables", None)
        self._tmp.cleanup()

    def test_three_colab_modes(self) -> None:
        os.environ["MOLSCOUT_COLAB_MODE"] = "off"
        self.assertEqual(self.bridge.colab_mode(), "off")
        self.assertFalse(self.bridge.colab_feature_enabled())
        self.bridge.set_colab_export_target("/tmp/sync")
        self.assertIsNone(self.bridge.get_colab_export_target())

        os.environ["MOLSCOUT_COLAB_MODE"] = "optional"
        self.assertEqual(self.bridge.colab_mode(), "optional")
        self.assertTrue(self.bridge.colab_feature_enabled())
        self.assertFalse(self.bridge.is_colab_only_mode())
        self.bridge.clear_colab_export_target()
        self.assertIsNone(self.bridge.get_colab_export_target())
        self.bridge.set_colab_export_target("/tmp/sync")
        self.assertEqual(self.bridge.get_colab_export_target(), "/tmp/sync")

        os.environ["MOLSCOUT_COLAB_MODE"] = "only"
        self.assertEqual(self.bridge.colab_mode(), "only")
        self.assertTrue(self.bridge.is_colab_only_mode())
        self.bridge.clear_colab_export_target()
        # Even when ContextVar is cleared, 'only' mode always resolves to default_sync_dir()
        self.assertEqual(self.bridge.get_colab_export_target(), self.bridge.default_sync_dir())

    def test_workflow_chip_tokens(self) -> None:
        j_lite = {
            "workflow": "Lite workflow",
            "workflow_steps": {"initial_path": True, "ts_opt": True, "irc": True, "vib": True, "refine": False},
        }
        self.assertEqual(self.jt.workflow_chip_tokens(j_lite), ["I", "T", "R", "V", "-"])

        j_full = {
            "workflow": "Full workflow",
            "workflow_steps": {"initial_path": True, "ts_opt": True, "irc": True, "vib": True, "refine": True},
        }
        self.assertEqual(self.jt.workflow_chip_tokens(j_full), ["I", "T", "R", "V", "E"])

        j_cat = {
            "workflow": "Concatenation & Batch",
            "workflow_steps": {"vib": True, "refine": False},
        }
        self.assertEqual(self.jt.workflow_chip_tokens(j_cat), ["CAT", "V", "-"])

        self.assertEqual(self.jt.workflow_chip_tokens({"workflow": "Single-point Evaluation"}), ["SPC"])
        self.assertEqual(self.jt.workflow_chip_tokens({"workflow": "Energy Refinement"}), ["ER"])
        self.assertEqual(self.jt.workflow_chip_tokens({"workflow": "Figure refresh only"}), ["FIG"])

    def test_compact_table_uses_multiselect_badges_and_button_navigation(self) -> None:
        os.environ["MOLSCOUT_COLAB_MODE"] = "optional"
        jobs = [
            {
                "session_id": "sess-1",
                "job_id": "001-lite-workflow",
                "status": "completed",
                "execution_mode": "colab",
                "method": "orbmol",
                "workflow": "Full workflow",
                "workflow_steps": {"initial_path": True, "ts_opt": True, "irc": True, "vib": True, "refine": True},
                "finished_at": "2026-12-23T10:00:00+00:00",
                "notes": "HCN",
            },
            {
                "session_id": "sess-1",
                "job_id": "002-failed",
                "status": "failed",
                "execution_mode": "local",
                "method": "pyscf",
                "workflow": "Lite workflow",
                "workflow_steps": {"initial_path": True, "ts_opt": False, "irc": False, "vib": False, "refine": False},
                "finished_at": "2026-12-23T10:05:00+00:00",
                "notes": "",
            },
        ]
        self.jt.render_compact_job_table(
            jobs, table_key="recent_tbl", time_field="finished_at", time_label="Finished",
            alt="Recently finished jobs", format_time=str, show_chemiscope=True)
        # A new job replaces row 0 before the next rerun handles the old click.
        jobs[0] = dict(jobs[0], job_id="003-new")
        self.st_calls.clear()
        # Simulate user clicking Chemiscope button on row 0
        self.fake_st.session_state["recent_tbl_chemi_btn"] = SimpleNamespace(row=0, label=":material/animation: Chemiscope")
        self.jt.render_compact_job_table(
            jobs,
            table_key="recent_tbl",
            time_field="finished_at",
            time_label="Finished",
            alt="Recently finished jobs",
            format_time=lambda x: str(x),
            show_chemiscope=True,
        )
        self.assertEqual(len(self.st_calls), 1)
        df = self.st_calls[0]["df"]
        kw = self.st_calls[0]["kw"]
        self.assertEqual(list(df["status"]), [["Completed"], ["Failed"]])
        self.assertEqual(list(df["exec"]), [["Colab"], ["Local"]])
        self.assertEqual(list(df["workflow"]), [["I", "T", "R", "V", "E"], ["I", "-", "-", "-", "-"]])
        self.assertIsNotNone(df["chemiscope"].iloc[0])
        import pandas as pd
        self.assertTrue(pd.isna(df["chemiscope"].iloc[1]))
        self.assertTrue(kw["hide_index"])
        self.assertEqual(self.opened, [("app_pages/chemiscope.py", "sess-1", ["001-lite-workflow"])])

    def test_compact_table_falls_back_to_link_column_when_button_column_missing(self) -> None:
        os.environ["MOLSCOUT_COLAB_MODE"] = "off"
        orig_btn = self.fake_st.column_config.ButtonColumn
        delattr(self.fake_st.column_config, "ButtonColumn")
        try:
            jobs = [
                {
                    "session_id": "sess-1",
                    "job_id": "001-job",
                    "status": "completed",
                    "method": "orbmol",
                    "workflow": "Lite workflow",
                    "workflow_steps": {"initial_path": True, "ts_opt": True, "irc": True, "vib": True, "refine": False},
                    "finished_at": "2026-12-23T10:00:00+00:00",
                }
            ]
            self.jt.render_compact_job_table(
                jobs,
                table_key="fallback_tbl",
                time_field="finished_at",
                time_label="Finished",
                alt="Fallback links",
                format_time=lambda x: str(x),
                show_chemiscope=True,
            )
            df = self.st_calls[-1]["df"]
            self.assertNotIn("exec", df.columns)  # Hidden when colab_mode == off and no Colab jobs
            self.assertIn("results?db_session=sess-1&db_job=001-job", df["results"].iloc[0])
            self.assertIn("chemiscope?db_session=sess-1&db_job=001-job", df["chemiscope"].iloc[0])
        finally:
            self.fake_st.column_config.ButtonColumn = orig_btn

    def test_views_py_ast_invariants_preserved(self) -> None:
        views_src = (ROOT / "app" / "app_ui" / "views.py").read_text(encoding="utf-8")
        tree = ast.parse(views_src)
        fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        for required in (
            "render_queue_panel",
            "render_recent_finished_panel",
            "render_job_submission",
            "submit_path",
            "render_concat_submission",
            "submit_concat",
            "render_population_output_settings",
            "ensure_worker_running",
        ):
            self.assertIn(required, fns)
        # Ensure deprecated use_container_width was NOT introduced in new code
        self.assertNotIn("use_container_width", (ROOT / "app/app_ui/job_tables.py").read_text(encoding="utf-8"))
        self.assertNotIn("use_container_width", (ROOT / "app/app_ui/colab_ui.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
