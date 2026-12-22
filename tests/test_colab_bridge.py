"""Pure-CPU tests for the Google Drive Colab bridge and runner contract.

Works with both `pytest tests/test_colab_bridge.py` and `python3 -m unittest discover -s tests -p test_colab_bridge.py`.
"""
from __future__ import annotations

import importlib
import json
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "colab"))


class ColabBridgeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.data_dir = self.tmp_path / "data"
        self.sessions_dir = self.data_dir / "sessions"
        self.lock_dir = self.data_dir / "locks"
        self.sync_dir = self.tmp_path / "colab_sync"
        self.sync_dir.mkdir(parents=True)
        self.lock_dir.mkdir(parents=True)

        self.db: dict[tuple[str, str], dict] = {}
        self.finalized_calls: list[dict] = []
        self._saved_modules: dict[str, object | None] = {}

        def job_dir(sid: str, jid: str) -> Path:
            return self.sessions_dir / sid / "jobs" / jid

        def get_job(sid: str, jid: str):
            rec = self.db.get((sid, jid))
            return dict(rec) if rec else None

        def save_job(payload: dict):
            self.db[(payload["session_id"], payload["job_id"])] = dict(payload)

        def fake_make_request(job: dict, root: Path) -> dict:
            method = job.get("method", "orbmol")
            worker_map = {
                "orbmol": "orbmol",
                "orbmol+alpb": "orbmol",
                "pyscf": "main",
                "pyscf_high": "main",
                "so3lr-tauri": "tauri",
            }
            return {
                "schema_version": 3,
                "request_id": "a" * 32,
                "session_id": job["session_id"],
                "job_id": job["job_id"],
                "worker": worker_map[method],
                "deferred_refine": bool(job.get("deferred_refine_test", False)),
                "arguments": {"directory": "run_output", "method": method},
                "outputs": {
                    "directory": "run_output",
                    "stdout": "stdout.log",
                    "status": "execution_status.json",
                },
            }

        def fake_finalize_job(
            job: dict, runtime: dict, exit_code: int | None, *, process_group_running: bool
        ):
            self.assertFalse(process_group_running)
            self.finalized_calls.append({"job_id": job["job_id"], "exit_code": exit_code})
            out = dict(job)
            out["status"] = "completed" if exit_code == 0 else "failed"
            out["exit_code"] = exit_code
            out["finished_at"] = runtime.get("finished_at")
            return out

        @contextmanager
        def fake_locked_file(path: Path):
            yield

        def atomic_json(path: Path, payload: dict):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        def read_json(path: Path):
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                return {}

        stubs = {
            "app_core.paths": SimpleNamespace(LOCK_DIR=self.lock_dir),
            "app_core.session_manager": SimpleNamespace(
                get_job=get_job, job_dir=job_dir, save_job=save_job
            ),
            "app_core.job_runner": SimpleNamespace(finalize_job=fake_finalize_job),
            "app_core.utils": SimpleNamespace(
                locked_file=fake_locked_file,
                now_iso=lambda: "2026-12-22T09:00:00+00:00",
            ),
            "app_core.worker_contract": SimpleNamespace(
                REQUEST="execution_request.json",
                STATUS="execution_status.json",
                atomic_json=atomic_json,
                make_request=fake_make_request,
                read_json=read_json,
            ),
            "app_core.additional_jobs": SimpleNamespace(automatic_evaluation=lambda job: None),
        }
        for name, mod in stubs.items():
            self._saved_modules[name] = sys.modules.get(name)
            sys.modules[name] = mod

        sys.modules.pop("app_core.colab_bridge", None)
        import app_core.colab_bridge as bridge

        self.bridge = importlib.reload(bridge)
        self.bridge.clear_colab_export_target()
        self.job_dir_fn = job_dir
        self.save_job_fn = save_job

    def tearDown(self) -> None:
        self.bridge.clear_colab_export_target()
        for name, orig in self._saved_modules.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig
        sys.modules.pop("app_core.colab_bridge", None)
        self._tmp.cleanup()

    def seed_job(
        self, jid: str = "001-full-workflow", method: str = "orbmol", deferred_refine: bool = True
    ) -> tuple[Path, dict]:
        sid = "sess-01"
        root = self.job_dir_fn(sid, jid)
        (root / "inputs").mkdir(parents=True)
        (root / "inputs" / "reactant.xyz").write_text("2\nH2\nH 0 0 0\nH 0 0 0.74\n", encoding="utf-8")
        (root / "submitted_config.json").write_text(json.dumps({"CALC_TYPE": method}) + "\n", encoding="utf-8")
        (root / "pyscf_config.json").write_text('{"pyscf": {}}\n', encoding="utf-8")
        job = {
            "session_id": sid,
            "job_id": jid,
            "method": method,
            "workflow": "Full workflow" if deferred_refine else "Lite workflow",
            "status": "queued",
            "output_dir": str(root / "run_output"),
            "stdout_log": str(root / "stdout.log"),
            "command": ["python3", "-m", "app_core.workflow_runner"],
            "deferred_refine_test": deferred_refine,
        }
        self.save_job_fn(job)
        return root, job

    def test_export_orbmol_and_pyscf_isolate_from_local_dispatcher(self) -> None:
        root, job = self.seed_job("001-orbmol-dft", method="orbmol", deferred_refine=True)
        exported = self.bridge.export_job_to_colab(job, self.sync_dir)
        self.assertEqual(exported["status"], "colab_pending")
        self.assertEqual(exported["worker_kind"], "orbmol")
        self.assertTrue(exported["deferred_refine"])
        self.assertFalse((root / "execution_request.json").exists())

        bundle = self.sync_dir / "queue" / "pending" / "sess-01__001-orbmol-dft"
        self.assertTrue((bundle / "execution_request.json").is_file())
        self.assertTrue((bundle / "COLAB_READY.json").is_file())

        root_dft, job_dft = self.seed_job("002-pyscf", method="pyscf", deferred_refine=False)
        exported_dft = self.bridge.export_job_to_colab(job_dft, self.sync_dir)
        self.assertEqual(exported_dft["worker_kind"], "main")
        self.assertFalse((root_dft / "execution_request.json").exists())
        self.assertEqual(
            self.bridge.colab_queue_counts(self.sync_dir),
            {"pending": 2, "running": 0, "done": 0, "failed": 0},
        )

    def test_export_rejects_unconfigured_worker(self) -> None:
        _, job_tauri = self.seed_job("003-tauri", method="so3lr-tauri", deferred_refine=False)
        with self.assertRaisesRegex(ValueError, "OrbMol / GPU4PySCF"):
            self.bridge.export_job_to_colab(job_tauri, self.sync_dir)

    def test_context_var_toggle(self) -> None:
        self.assertIsNone(self.bridge.get_colab_export_target())
        self.bridge.set_colab_export_target(self.sync_dir)
        self.assertEqual(self.bridge.get_colab_export_target(), str(self.sync_dir))
        self.bridge.clear_colab_export_target()
        self.assertIsNone(self.bridge.get_colab_export_target())

    def test_sync_ignores_half_synced_done_folder(self) -> None:
        _, job = self.seed_job()
        self.bridge.export_job_to_colab(job, self.sync_dir)
        done_bundle = self.sync_dir / "queue" / "done" / "sess-01__001-full-workflow"
        (self.sync_dir / "queue" / "pending" / "sess-01__001-full-workflow").rename(done_bundle)
        (done_bundle / "COLAB_READY.json").unlink()
        summary = self.bridge.sync_colab_results(self.sync_dir, delete_after_import=True)
        self.assertEqual(summary["in_progress"], ["sess-01__001-full-workflow"])
        self.assertTrue(done_bundle.exists())
        self.assertEqual(self.finalized_calls, [])

    def test_end_to_end_export_colab_runner_and_import_cleanup(self) -> None:
        import colab_runner

        mock_repo = self.tmp_path / "mock_repo"
        (mock_repo / "app" / "app_core").mkdir(parents=True)
        (mock_repo / "core").mkdir(parents=True)
        (mock_repo / "app" / "app_core" / "__init__.py").write_text("", encoding="utf-8")
        (mock_repo / "app" / "app_core" / "container_worker.py").write_text(
            "import os, sys\n"
            "from pathlib import Path\n"
            "r = Path(sys.argv[1])\n"
            "(r / 'run_output').mkdir(exist_ok=True)\n"
            "(r / 'run_output' / 'result.csv').write_text('# image,energy [eV]\\n0,-1.0\\n', encoding='utf-8')\n"
            "print('PRIMARY OK worker=' + os.environ['MOLSCOUT_WORKER_KIND'])\n",
            encoding="utf-8",
        )
        (mock_repo / "app" / "app_core" / "refinement_runner.py").write_text(
            "import os, sys\n"
            "from pathlib import Path\n"
            "r = Path(sys.argv[1])\n"
            "(r / 'run_output' / 'refined.flag').write_text('ok\\n', encoding='utf-8')\n"
            "print('REFINE OK worker=' + os.environ['MOLSCOUT_WORKER_KIND'])\n",
            encoding="utf-8",
        )

        root, job = self.seed_job("001-e2e", method="orbmol", deferred_refine=True)
        self.bridge.export_job_to_colab(job, self.sync_dir)

        ready = colab_runner.find_ready_pending(self.sync_dir)
        self.assertEqual(len(ready), 1)
        stage_out, code = colab_runner.process_one_bundle(
            pending_bundle=ready[0],
            drive_root=self.sync_dir,
            repo_dir=mock_repo,
            env_dir=self.tmp_path / "fake_env",
            work_root=self.tmp_path / "colab_work",
            python_bin=Path(sys.executable),
        )
        self.assertEqual((stage_out, code), ("done", 0))

        summary = self.bridge.sync_colab_results(self.sync_dir, delete_after_import=True)
        self.assertEqual(len(summary["imported"]), 1)
        self.assertEqual(summary["imported"][0]["status"], "completed")
        self.assertFalse((self.sync_dir / "queue" / "done" / "sess-01__001-e2e").exists())
        self.assertTrue((root / "run_output" / "result.csv").is_file())
        self.assertTrue((root / "run_output" / "refined.flag").is_file())
        log_text = (root / "stdout.log").read_text(encoding="utf-8")
        self.assertIn("PRIMARY OK worker=orbmol", log_text)
        self.assertIn("REFINE OK worker=main", log_text)
        self.assertFalse((root / "execution_request.json").exists())

    def test_sync_keeps_drive_bundle_on_error(self) -> None:
        _, job = self.seed_job()
        self.bridge.export_job_to_colab(job, self.sync_dir)
        done_bundle = self.sync_dir / "queue" / "done" / "sess-01__001-full-workflow"
        (self.sync_dir / "queue" / "pending" / "sess-01__001-full-workflow").rename(done_bundle)
        orig = self.bridge._finalize_imported_job
        self.bridge._finalize_imported_job = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("DB error"))
        try:
            summary = self.bridge.sync_colab_results(self.sync_dir, delete_after_import=True)
        finally:
            self.bridge._finalize_imported_job = orig
        self.assertEqual(summary["imported"], [])
        self.assertEqual(len(summary["errors"]), 1)
        self.assertTrue(done_bundle.exists())

    def test_cancel_pending_job(self) -> None:
        _, job = self.seed_job()
        exported = self.bridge.export_job_to_colab(job, self.sync_dir)
        self.assertTrue(self.bridge.cancel_colab_pending(exported, self.sync_dir))
        self.assertFalse((self.sync_dir / "queue" / "pending" / "sess-01__001-full-workflow").exists())
        self.assertEqual(self.db[("sess-01", "001-full-workflow")]["status"], "cancelled")

    def test_missing_sync_root_fails_loudly(self) -> None:
        _, job = self.seed_job()
        with self.assertRaisesRegex(FileNotFoundError, "compose.yaml"):
            self.bridge.export_job_to_colab(job, self.sync_dir / "not_mounted")


if __name__ == "__main__":
    unittest.main()
