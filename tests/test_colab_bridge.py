"""Pure-CPU tests for the Google Drive Colab bridge and runner contract."""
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
                "upet-omol": "upet",
                "hyff-mol-pro": "hyff",
                "unsupported-mlip": "unsupported",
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
                now_iso=lambda: "2026-12-23T11:00:00+00:00",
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

    def test_group_preflight_before_first_publication(self):
        _, good = self.seed_job("good")
        _, bad = self.seed_job("bad", "unsupported-mlip")
        with self.assertRaises(ValueError):
            self.bridge.export_jobs_to_colab([good, bad], self.sync_dir)
        self.assertEqual(self.bridge.colab_queue_counts(self.sync_dir)["pending"], 0)
        self.assertEqual(self.db["sess-01", "good"]["status"], "queued")
        with self.assertRaises(ValueError):
            self.bridge.export_job_to_colab(
                dict(good, config_overrides={"CROSS_BACKEND_MODELS": ["pet-omol-l"]}),
                self.sync_dir,
            )

    def test_ready_alone_or_wrong_request_never_finalizes(self):
        root, job = self.seed_job("early")
        saved = self.bridge.export_job_to_colab(job, self.sync_dir)
        done = self.sync_dir / "queue" / "done" / saved["colab_bundle"]
        done.mkdir()
        marker = done / "COLAB_READY.json"
        marker.write_text(json.dumps(dict(stage="done", exit_code=0)))
        self.bridge.sync_colab_results(self.sync_dir)
        self.assertTrue(done.exists())
        self.assertFalse(self.finalized_calls)
        self.make_result(saved)
        zip_path = done / "result.zip"
        good = zip_path.read_bytes()
        zip_path.write_bytes(good[:-1])
        self.bridge.sync_colab_results(self.sync_dir)
        zip_path.write_bytes(b"X" + good[1:])
        self.bridge.sync_colab_results(self.sync_dir)
        zip_path.write_bytes(good)
        self.save_job_fn(dict(saved, execution_request_id="another"))
        self.bridge.sync_colab_results(self.sync_dir)
        self.assertFalse(self.finalized_calls)
        self.assertFalse((root / 'run_output').exists())
        self.save_job_fn(saved)
        for _ in range(2):
            self.bridge.sync_colab_results(self.sync_dir, delete_after_import=False)
        self.assertEqual(len(self.finalized_calls), 1)

    def make_result(self, saved):
        from app_core.colab_transfer import pack, unpack, read_marker
        pending = self.sync_dir / "queue/pending" / saved["colab_bundle"]
        dest = self.sync_dir / "queue/done" / pending.name
        dest.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory() as path:
            work = Path(path) / "work"
            req = unpack(pending, read_marker(pending, "pending"), work)
            (work / "run_output").mkdir()
            (work / "run_output/result.csv").write_text("x,y\n1,2\n")
            (work / "execution_status.json").write_text(json.dumps({
                "request_id": req["request_id"], "phase": "finished", "exit_code": 0}))
            marker = pack(work, dest / "result.zip", req, "done")
            (dest / "COLAB_READY.json").write_text(json.dumps(marker))
        return pending

    def test_sync_cleans_only_matching_running_after_import(self):
        _, job = self.seed_job("ghost")
        saved = self.bridge.export_job_to_colab(job, self.sync_dir)
        pending = self.make_result(saved)
        running = self.sync_dir / "queue/running"
        pending.rename(running / pending.name)
        other = running / "still_syncing"
        other.mkdir()
        (other / "stdout.log").write_text("partial")
        summary = self.bridge.sync_colab_results(self.sync_dir)
        self.assertEqual(len(summary["imported"]), 1)
        self.assertEqual(summary["cleaned_running"], [pending.name])
        self.assertTrue(other.exists())

    def test_runner_checks_inputs_and_returns_launch_failure(self):
        import colab_runner
        _, job = self.seed_job("launch")
        saved = self.bridge.export_job_to_colab(job, self.sync_dir)
        pending = self.sync_dir / "queue/pending" / saved["colab_bundle"]
        args = dict(pending_bundle=pending, drive_root=self.sync_dir, repo_dir=ROOT,
                    env_dir=self.tmp_path / "missing", work_root=self.tmp_path / "local")
        path = pending / "input.zip"
        original = path.read_bytes()
        path.write_bytes(original[:40])
        self.assertEqual(colab_runner.process_one_bundle(**args)[0], "pending")
        self.assertTrue(pending.exists())
        path.write_bytes(original)
        self.assertEqual(colab_runner.process_one_bundle(**args)[0], "failed")
        self.assertTrue((self.sync_dir / "queue/running" / pending.name / "input.zip").exists())
        summary = self.bridge.sync_colab_results(self.sync_dir)
        self.assertEqual(summary["imported"][0]["status"], "failed")
        self.assertIn("FileNotFoundError", Path(job["stdout_log"]).read_text())

    def test_retry_rechecks_heartbeat_and_rejects_old_results(self):
        from datetime import datetime, timezone
        from unittest.mock import patch
        _, job = self.seed_job("stale")
        saved = self.bridge.export_job_to_colab(job, self.sync_dir)
        name = saved["colab_bundle"]
        pending = self.sync_dir / "queue/pending" / name
        running = self.sync_dir / "queue/running" / name
        pending.rename(running)
        status = running / "execution_status.json"
        def heartbeat(stamp):
            status.write_text(json.dumps({"request_id": saved["execution_request_id"], "updated_at": stamp}))
        heartbeat("2000-01-01T00:00:00+00:00")
        result = self.bridge.sync_colab_results(self.sync_dir)
        self.assertTrue(result["interrupted"])
        heartbeat(datetime.now(timezone.utc).isoformat())
        with self.assertRaises(ValueError):
            self.bridge.retry_interrupted(saved, self.sync_dir)
        heartbeat("2000-01-01T00:00:00+00:00")
        req = self.bridge.make_request(job, None)
        req["request_id"] = "b" * 32
        with patch.object(self.bridge, "make_request", return_value=req):
            new = self.bridge.retry_interrupted(saved, self.sync_dir)
        self.assertNotEqual(name, new["colab_bundle"])
        self.assertTrue((pending.parent / new["colab_bundle"] / "input.zip").exists())
        with self.assertRaises(ValueError):
            self.bridge.retry_interrupted(saved, self.sync_dir)

    def test_metadata_mismatch_does_not_block_other_results(self):
        from app_core.colab_transfer import pack, read_marker, unpack
        _, job = self.seed_job("bad")
        bad = self.bridge.export_job_to_colab(job, self.sync_dir)
        pending = self.make_result(bad)
        done = self.sync_dir / "queue/done" / pending.name
        work = self.tmp_path / "scratch" / "input"
        work.parent.mkdir()
        req = unpack(pending, read_marker(pending, "pending"), work)
        (work / "execution_status.json").write_text(json.dumps({
            "request_id": "old", "phase": "finished", "exit_code": 0}))
        marker = pack(work, done / "result.zip", req, "done")
        (done / "COLAB_READY.json").write_text(json.dumps(marker))
        _, other = self.seed_job("good")
        self.make_result(self.bridge.export_job_to_colab(other, self.sync_dir))
        result = self.bridge.sync_colab_results(self.sync_dir)
        self.assertTrue(result["errors"])
        self.assertEqual([x["job_id"] for x in result["imported"]], ["good"])
        self.assertTrue(done.exists())
        self.assertEqual(self.db["sess-01", "bad"]["status"], "colab_pending")

    def test_child_failure_does_not_replay_parent(self):
        from unittest.mock import patch
        _, job = self.seed_job("parent")
        self.make_result(self.bridge.export_job_to_colab(job, self.sync_dir))
        _, child = self.seed_job("child", "unsupported-mlip")
        with patch.object(sys.modules["app_core.additional_jobs"], "automatic_evaluation",
                          return_value=child):
            self.assertTrue(self.bridge.sync_colab_results(self.sync_dir)["errors"])
            self.assertFalse(self.bridge.sync_colab_results(self.sync_dir)["errors"])
        self.assertEqual(len(self.finalized_calls), 1)
        self.assertEqual(self.db["sess-01", "child"]["status"], "failed")
        self.assertEqual(self.db["sess-01", "parent"]["status"], "completed")

    def test_retain_archive_on_output_validation_failure(self):
        from unittest.mock import patch
        _, job = self.seed_job("no-output")
        saved = self.bridge.export_job_to_colab(job, self.sync_dir)
        pending = self.make_result(saved)
        with patch.object(self.bridge, "_finalize_imported_job", return_value=dict(saved, status="failed")):
            result = self.bridge.sync_colab_results(self.sync_dir)
        self.assertTrue(result["errors"])
        self.assertTrue((self.sync_dir / "queue/done" / pending.name / "result.zip").is_file())

    def test_end_to_end_export_colab_runner_leaves_zero_running(self) -> None:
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
            "print('PRIMARY OK')\n",
            encoding="utf-8",
        )
        (mock_repo / "app" / "app_core" / "refinement_runner.py").write_text(
            "import sys\nfrom pathlib import Path\n"
            "(Path(sys.argv[1]) / 'run_output' / 'refined.flag').write_text('ok\\n', encoding='utf-8')\n",
            encoding="utf-8",
        )

        root, job = self.seed_job("003-e2e", method="orbmol", deferred_refine=True)
        self.bridge.export_job_to_colab(job, self.sync_dir)

        ready = colab_runner.find_ready_pending(self.sync_dir)
        stage_out, code = colab_runner.process_one_bundle(
            pending_bundle=ready[0],
            drive_root=self.sync_dir,
            repo_dir=mock_repo,
            env_dir=self.tmp_path / "fake_env",
            work_root=self.tmp_path / "colab_work",
            python_bin=Path(sys.executable),
        )
        self.assertEqual((stage_out, code), ("done", 0))
        self.assertEqual(self.bridge.colab_queue_counts(self.sync_dir), {"pending": 0, "running": 1, "done": 1, "failed": 0})

        summary = self.bridge.sync_colab_results(self.sync_dir, delete_after_import=True)
        self.assertEqual(len(summary["imported"]), 1)
        self.assertEqual(self.bridge.colab_queue_counts(self.sync_dir), {"pending": 0, "running": 0, "done": 0, "failed": 0})
        self.assertTrue((root / "run_output" / "refined.flag").is_file())
        # Even if a sync client resurrects an old request, do not run it twice.
        ready[0].mkdir()
        (ready[0] / "COLAB_INPUT.json").write_text("{}")
        self.assertEqual(colab_runner.find_ready_pending(self.sync_dir), [])



    def test_multi_mlip_export_and_cross_worker_models_supported(self) -> None:
        jobs = []
        for idx, method in enumerate(("so3lr-tauri", "orbmol", "upet-omol", "hyff-mol-pro"), start=1):
            _, j = self.seed_job(f"multi-{idx}-{method}", method=method, deferred_refine=True)
            j["config_overrides"] = {"CROSS_WORKER_MODEL": "tauri-l" if method != "so3lr-tauri" else "pet-omol-l"}
            self.save_job_fn(j)
            jobs.append(j)
        exported = self.bridge.export_jobs_to_colab(jobs, self.sync_dir)
        self.assertEqual(len(exported), 4)
        self.assertEqual(self.bridge.colab_queue_counts(self.sync_dir)["pending"], 4)
        self.assertEqual(
            [j["worker_kind"] for j in exported],
            ["tauri", "orbmol", "upet", "hyff"],
        )

    def test_dynamic_env_switching_for_heterogeneous_primary_and_refinement(self) -> None:
        import colab_env_manager
        import colab_runner

        mock_repo = self.tmp_path / "mock_repo"
        (mock_repo / "app" / "app_core").mkdir(parents=True)
        (mock_repo / "core").mkdir(parents=True)
        (mock_repo / "app" / "app_core" / "__init__.py").write_text("", encoding="utf-8")
        (mock_repo / "app" / "app_core" / "container_worker.py").write_text(
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "r = Path(sys.argv[1])\n"
            "(r / 'run_output').mkdir(exist_ok=True)\n"
            "info = {\n"
            "  'worker': os.environ.get('MOLSCOUT_WORKER_KIND'),\n"
            "  'jax_x64': os.environ.get('JAX_ENABLE_X64'),\n"
            "  'xla_prealloc': os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE'),\n"
            "  'upet_dir': os.environ.get('MOLSCOUT_UPET_CHECKPOINT_DIR'),\n"
            "  'hyff_home': os.environ.get('HYFF_HOME'),\n"
            "  'path_head': os.environ.get('PATH', '').split(':')[0],\n"
            "}\n"
            "(r / 'run_output' / 'primary_env.json').write_text(json.dumps(info), encoding='utf-8')\n",
            encoding="utf-8",
        )
        (mock_repo / "app" / "app_core" / "refinement_runner.py").write_text(
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "r = Path(sys.argv[1])\n"
            "info = {\n"
            "  'worker': os.environ.get('MOLSCOUT_WORKER_KIND'),\n"
            "  'cupy': os.environ.get('CUPY_ACCELERATORS'),\n"
            "  'path_head': os.environ.get('PATH', '').split(':')[0],\n"
            "}\n"
            "(r / 'run_output' / 'refine_env.json').write_text(json.dumps(info), encoding='utf-8')\n",
            encoding="utf-8",
        )

        for method, expected_worker, expected_env_key in (
            ("so3lr-tauri", "tauri", "tauri"),
            ("upet-omol", "upet", "upet"),
            ("hyff-mol-pro", "hyff", "hyff"),
        ):
            root, job = self.seed_job(f"relay-{expected_worker}", method=method, deferred_refine=True)
            self.bridge.export_job_to_colab(job, self.sync_dir)
            ready = colab_runner.find_ready_pending(self.sync_dir)
            self.assertEqual(len(ready), 1)

            resolved_calls: list[str] = []

            def fake_resolver(worker_kind: str, req: dict) -> tuple[Path, Path]:
                resolved_calls.append(worker_kind)
                env_key = colab_env_manager.env_key_for_worker(worker_kind)
                fake_dir = self.tmp_path / "envs" / env_key
                (fake_dir / "bin").mkdir(parents=True, exist_ok=True)
                return fake_dir, Path(sys.executable)

            stage_out, code = colab_runner.process_one_bundle(
                pending_bundle=ready[0],
                drive_root=self.sync_dir,
                repo_dir=mock_repo,
                work_root=self.tmp_path / "colab_work",
                env_resolver=fake_resolver,
            )
            self.assertEqual((stage_out, code), ("done", 0))
            self.assertEqual(resolved_calls, [expected_worker, "main"])

            summary = self.bridge.sync_colab_results(self.sync_dir, delete_after_import=True)
            self.assertEqual(len(summary["imported"]), 1)

            primary_info = json.loads((root / "run_output" / "primary_env.json").read_text(encoding="utf-8"))
            refine_info = json.loads((root / "run_output" / "refine_env.json").read_text(encoding="utf-8"))
            self.assertEqual(primary_info["worker"], expected_worker)
            self.assertTrue(primary_info["path_head"].endswith(f"envs/{expected_env_key}/bin"))
            if expected_worker == "tauri":
                self.assertEqual(primary_info["jax_x64"], "true")
                self.assertEqual(primary_info["xla_prealloc"], "false")
            elif expected_worker == "upet":
                self.assertTrue(primary_info["upet_dir"].endswith("cache/upet_models/models"))
            elif expected_worker == "hyff":
                self.assertTrue(primary_info["hyff_home"].endswith("cache/hyff"))

            self.assertEqual(refine_info["worker"], "main")
            self.assertEqual(refine_info["cupy"], "cutensor,cub,nvmath")
            self.assertTrue(refine_info["path_head"].endswith("envs/gpu4pyscf/bin"))

    def test_auto_setup_invokes_env_manager_with_upet_size_and_heartbeat(self) -> None:
        from unittest.mock import patch
        import colab_env_manager
        import colab_runner

        mock_repo = self.tmp_path / "mock_repo_upet"
        (mock_repo / "app" / "app_core").mkdir(parents=True)
        (mock_repo / "core").mkdir(parents=True)
        (mock_repo / "app" / "app_core" / "__init__.py").write_text("", encoding="utf-8")
        (mock_repo / "app" / "app_core" / "container_worker.py").write_text(
            "import sys; from pathlib import Path\n"
            "(Path(sys.argv[1]) / 'run_output').mkdir(exist_ok=True)\n",
            encoding="utf-8",
        )

        root, job = self.seed_job("upet-large", method="upet-omol", deferred_refine=False)
        (root / "submitted_config.json").write_text(
            json.dumps({"CALC_TYPE": "upet-omol", "UPET_SIZE": "l"}) + "\n",
            encoding="utf-8",
        )
        self.bridge.export_job_to_colab(job, self.sync_dir)
        ready = colab_runner.find_ready_pending(self.sync_dir)

        seen_calls: list[dict] = []

        def fake_ensure(env_key: str, **kwargs):
            seen_calls.append({"env_key": env_key, "upet_sizes": tuple(kwargs.get("upet_sizes", ()))})
            if kwargs.get("heartbeat_cb"):
                kwargs["heartbeat_cb"]()
            fake_dir = self.tmp_path / "auto_envs" / env_key
            return colab_env_manager.EnvSpec(
                env_key=env_key,
                env_dir=fake_dir,
                python_bin=Path(sys.executable),
                archive_name=f"{env_key}.tar.zst",
                archive_targets=(fake_dir,),
            )

        with patch.object(colab_runner, "ensure_environment", side_effect=fake_ensure):
            stage_out, code = colab_runner.process_one_bundle(
                pending_bundle=ready[0],
                drive_root=self.sync_dir,
                repo_dir=mock_repo,
                env_root=self.tmp_path / "auto_envs",
                work_root=self.tmp_path / "colab_work",
                auto_setup=True,
            )
        self.assertEqual((stage_out, code), ("done", 0))
        self.assertEqual(seen_calls, [{"env_key": "upet", "upet_sizes": ("l",)}])



    def test_partial_hyff_venv_is_detected_cleaned_and_rebuilt(self) -> None:
        from unittest.mock import patch
        import colab_env_manager as mgr

        env_root = self.tmp_path / "envs"
        drive_root = self.tmp_path / "drive"
        spec = mgr.get_env_spec("hyff", env_root=env_root)
        # Simulate a half-built venv left over from a failed build (bin/python exists, hyff missing)
        (spec.env_dir / "bin").mkdir(parents=True)
        spec.python_bin.symlink_to(sys.executable)
        self.assertFalse(mgr.is_env_ready(spec))

        built: list[str] = []

        def fake_build_hyff(s, d, **kw):
            built.append(s.env_key)
            self.assertFalse(s.env_dir.exists(), "Partial directory must be cleaned before rebuild")
            (s.env_dir / "bin").mkdir(parents=True)
            s.python_bin.symlink_to(sys.executable)
            (s.env_dir / "bin" / "hyff").write_text("#!/bin/sh\n", encoding="utf-8")

        with (
            patch.object(mgr, "ensure_system_deps"),
            patch.object(mgr, "_build_hyff", side_effect=fake_build_hyff),
            patch.object(mgr, "_archive_environment", return_value=drive_root / "envs" / "hyff.tar.zst"),
        ):
            out = mgr.ensure_environment("hyff", drive_root=drive_root, env_root=env_root)
        self.assertEqual(built, ["hyff"])
        self.assertTrue(mgr.is_env_ready(out))

    def test_failed_build_cleans_up_partial_venv(self) -> None:
        from unittest.mock import patch
        import colab_env_manager as mgr

        env_root = self.tmp_path / "envs_fail"
        drive_root = self.tmp_path / "drive_fail"

        def failing_build(s, d, **kw):
            (s.env_dir / "bin").mkdir(parents=True)
            s.python_bin.symlink_to(sys.executable)
            raise RuntimeError("simulated install failure")

        with (
            patch.object(mgr, "ensure_system_deps"),
            patch.object(mgr, "_build_hyff", side_effect=failing_build),
        ):
            with self.assertRaises(RuntimeError):
                mgr.ensure_environment("hyff", drive_root=drive_root, env_root=env_root)
        spec = mgr.get_env_spec("hyff", env_root=env_root)
        self.assertFalse(spec.env_dir.exists())

    def test_download_hyff_source_extracts_subdirectory(self) -> None:
        from unittest.mock import patch
        import shutil
        import tarfile
        import colab_env_manager as mgr

        sample_tar = self.tmp_path / "sample_hyra.tar.gz"
        src_tree = self.tmp_path / "src_tree" / "Hyra-results-abc" / "AI4Science" / "hyff"
        src_tree.mkdir(parents=True)
        (src_tree / "pyproject.toml").write_text("[project]\nname='hyff'\n", encoding="utf-8")
        with tarfile.open(sample_tar, "w:gz") as tf:
            tf.add(self.tmp_path / "src_tree" / "Hyra-results-abc", arcname="Hyra-results-abc")

        def fake_urlretrieve(url, filename):
            shutil.copyfile(sample_tar, filename)
            return filename, None

        dest = self.tmp_path / "dl"
        dest.mkdir()
        with patch.object(mgr.urllib.request, "urlretrieve", side_effect=fake_urlretrieve):
            pkg_dir = mgr._download_hyff_source("abc", dest)
        self.assertTrue((pkg_dir / "pyproject.toml").is_file())



    def test_idle_timeout_exits_with_code_42_and_resets_on_activity(self) -> None:
        import colab_runner

        # 1. Empty queue triggers IDLE_EXIT_CODE after timeout
        code = colab_runner.watch_queue(
            drive_root=self.sync_dir,
            repo_dir=ROOT,
            env_dir=self.tmp_path / "env",
            env_root=self.tmp_path / "envs",
            tauri_root=self.tmp_path / "so3lr",
            work_root=self.tmp_path / "work",
            poll_seconds=0.01,
            run_once=False,
            idle_timeout_seconds=0.05,
        )
        self.assertEqual(code, colab_runner.IDLE_EXIT_CODE)

        # 2. Unclaimed staging/pending directory counts as activity (no false idle exit)
        staging = self.sync_dir / "queue" / "pending" / ".staging_uploading_job"
        staging.mkdir(parents=True)
        self.assertTrue(colab_runner.has_unclaimed_pending_activity(self.sync_dir))
        staging.rmdir()
        self.assertFalse(colab_runner.has_unclaimed_pending_activity(self.sync_dir))

        # 3. After processing a job, idle timer starts fresh and exits with 42
        _, job = self.seed_job("idle-reset")
        self.bridge.export_job_to_colab(job, self.sync_dir)
        processed_bundles: list[str] = []

        def fake_process(**kwargs):
            b = kwargs["pending_bundle"]
            processed_bundles.append(b.name)
            (self.sync_dir / "queue" / ".claims").mkdir(parents=True, exist_ok=True)
            (self.sync_dir / "queue" / ".claims" / b.name).touch()
            return "done", 0

        code2 = colab_runner.watch_queue(
            drive_root=self.sync_dir,
            repo_dir=ROOT,
            env_dir=self.tmp_path / "env",
            env_root=self.tmp_path / "envs",
            tauri_root=self.tmp_path / "so3lr",
            work_root=self.tmp_path / "work",
            poll_seconds=0.01,
            run_once=False,
            idle_timeout_seconds=0.05,
            process_fn=fake_process,
        )
        self.assertEqual(len(processed_bundles), 1)
        self.assertEqual(code2, colab_runner.IDLE_EXIT_CODE)



    def test_preflight_deferred_pyscf_profile_passes_and_rejects(self) -> None:
        import colab_runner

        mock_repo = self.tmp_path / "mock_preflight_repo"
        (mock_repo / "app" / "app_core").mkdir(parents=True)
        (mock_repo / "core").mkdir(parents=True)
        (mock_repo / "app" / "app_core" / "__init__.py").write_text("", encoding="utf-8")
        (mock_repo / "app" / "app_core" / "worker_contract.py").write_text(
            "import json\nfrom pathlib import Path\n"
            "def read_json(p): return json.loads(Path(p).read_text(encoding='utf-8'))\n"
            "def atomic_json(p, d): Path(p).write_text(json.dumps(d), encoding='utf-8')\n",
            encoding="utf-8",
        )
        (mock_repo / "core" / "input_validation.py").write_text(
            "def validate_pyscf_config_for_save(settings, profiles=()):\n"
            "    issues = []\n"
            "    for prof in profiles:\n"
            "        if settings.get(prof, {}).get('xc') == 'INVALID':\n"
            "            issues.append(('error', f'invalid xc in {prof}'))\n"
            "        else:\n"
            "            issues.append(('warning', f'checked {prof}'))\n"
            "    return issues\n"
            "def split_issues(issues):\n"
            "    return [m for k, m in issues if k == 'error'], [m for k, m in issues if k != 'error']\n",
            encoding="utf-8",
        )

        fake_env = self.tmp_path / "fake_main_env"
        (fake_env / "bin").mkdir(parents=True)
        (fake_env / "bin" / "python").symlink_to(sys.executable)

        work_dir = self.tmp_path / "preflight_work"
        running_dir = self.tmp_path / "preflight_running"
        work_dir.mkdir()
        running_dir.mkdir()
        stdout_log = work_dir / "stdout.log"
        req = {"request_id": "c" * 32, "arguments": {}}

        # 1. Valid profile passes
        (work_dir / "pyscf_config.json").write_text(
            json.dumps({"pyscf_high": {"xc": "wb97x-d4/vdzp"}}), encoding="utf-8"
        )
        rc_ok = colab_runner._preflight_deferred_pyscf_profile(
            work_dir=work_dir,
            req=req,
            repo_dir=mock_repo,
            drive_root=self.sync_dir,
            main_env_dir=fake_env,
            stdout_log=stdout_log,
            running_dir=running_dir,
        )
        self.assertEqual(rc_ok, 0)
        self.assertIn("checked pyscf_high", stdout_log.read_text(encoding="utf-8"))

        # 2. Invalid profile fails cleanly with the validation error message (not SyntaxError)
        (work_dir / "pyscf_config.json").write_text(
            json.dumps({"pyscf_high": {"xc": "INVALID"}}), encoding="utf-8"
        )
        rc_bad = colab_runner._preflight_deferred_pyscf_profile(
            work_dir=work_dir,
            req=req,
            repo_dir=mock_repo,
            drive_root=self.sync_dir,
            main_env_dir=fake_env,
            stdout_log=stdout_log,
            running_dir=running_dir,
        )
        self.assertNotEqual(rc_bad, 0)
        log_txt = stdout_log.read_text(encoding="utf-8")
        self.assertNotIn("SyntaxError", log_txt)
        self.assertIn("invalid xc in pyscf_high", log_txt)



    def test_plan_a_gpu4pyscf_env_routing_cutensor_discovery_and_cupy_cache_sync(self) -> None:
        import colab_env_manager as mgr

        # 1. Worker-to-env routing separates `main` into dedicated `gpu4pyscf`
        self.assertEqual(mgr.env_key_for_worker("main"), "gpu4pyscf")
        self.assertEqual(mgr.env_key_for_worker("orbmol"), "orbmol_gpu4pyscf")
        self.assertEqual(mgr.env_key_for_worker("legacy"), "orbmol_gpu4pyscf")
        self.assertEqual(mgr.env_key_for_worker("tauri"), "tauri")
        self.assertEqual(mgr.env_key_for_worker("upet"), "upet")
        self.assertEqual(mgr.env_key_for_worker("hyff"), "hyff")

        # 2. Dynamic libcutensor discovery works across nested wheel and bundled layouts
        fake_env = self.tmp_path / "envs" / "gpu4pyscf"
        self.assertIn("nvidia-cublas-cu12", mgr.GPU4PYSCF_PACKAGES)
        nested_cutensor = fake_env / "lib" / "python3.12" / "site-packages" / "cutensor" / "lib" / "12"
        cublas_lib = fake_env / "lib" / "python3.12" / "site-packages" / "nvidia" / "cublas" / "lib"
        nvrtc_lib = fake_env / "lib" / "python3.12" / "site-packages" / "nvidia" / "cuda_nvrtc" / "lib"
        bundled_cutensor = fake_env / "share" / "cupy_cuda_lib" / "12.x" / "cutensor" / "2.2" / "lib"
        for d in (nested_cutensor, cublas_lib, nvrtc_lib, bundled_cutensor):
            d.mkdir(parents=True)
        (nested_cutensor / "libcutensor.so.2").write_bytes(b"")
        (cublas_lib / "libcublasLt.so.12").write_bytes(b"")
        (bundled_cutensor / "libcutensor.so.2").write_bytes(b"")

        local_cache = self.tmp_path / "local_cupy_cache"
        env_vars = mgr.build_worker_env(
            repo_dir=ROOT,
            drive_root=self.sync_dir,
            worker_kind="main",
            env_dir=fake_env,
            cupy_cache_dir=local_cache,
        )
        ld_parts = env_vars.get("LD_LIBRARY_PATH", "").split(":")
        self.assertIn(str(nested_cutensor), ld_parts)
        self.assertIn(str(cublas_lib), ld_parts)
        self.assertIn(str(nvrtc_lib), ld_parts)
        self.assertIn(str(bundled_cutensor), ld_parts)
        self.assertEqual(env_vars["CUPY_ACCELERATORS"], "cutensor,cub,nvmath")
        self.assertEqual(env_vars["CUPY_CACHE_DIR"], str(local_cache))

        # 3. CuPy kernel cache bidirectional sync (Drive <-> local SSD)
        drive_cupy = self.sync_dir / "cache" / "cupy_cache"
        drive_cupy.mkdir(parents=True, exist_ok=True)
        (drive_cupy / "kernel_a.cubin").write_bytes(b"AAA")
        self.assertEqual(mgr.sync_cupy_cache_from_drive(self.sync_dir, local_cache), 1)
        self.assertEqual((local_cache / "kernel_a.cubin").read_bytes(), b"AAA")
        # Second warm is a no-op
        self.assertEqual(mgr.sync_cupy_cache_from_drive(self.sync_dir, local_cache), 0)

        (local_cache / "kernel_b.cubin").write_bytes(b"BBB")
        self.assertEqual(mgr.sync_cupy_cache_to_drive(self.sync_dir, local_cache), 1)
        self.assertEqual((drive_cupy / "kernel_b.cubin").read_bytes(), b"BBB")
        self.assertEqual(mgr.sync_cupy_cache_to_drive(self.sync_dir, local_cache), 0)


if __name__ == "__main__":
    unittest.main()
