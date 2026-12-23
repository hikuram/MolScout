#!/usr/bin/env python3
"""Safely wire the 3-mode Colab Drive sync bridge into a MolScout repository.

Usage (from the MolScout repository root):
    python3 scripts/apply_colab_bridge.py --dry-run
    python3 scripts/apply_colab_bridge.py
"""
from __future__ import annotations

import argparse
import difflib
import json
import py_compile
import re
import shutil
import sys
from pathlib import Path

JA_ADDITIONS = {
    "Colab sync mode": "Colab連携モード",
    "Colab-only mode": "Colab専用モード",
    "Colab sync mode ON": "Colab連携モード ON",
    "Colab sync folder": "Colab同期フォルダ",
    "Sync folder": "同期フォルダ",
    "Sync Colab now": "今すぐColab結果を同期",
    ":material/sync: Sync Colab now": ":material/sync: 今すぐColab結果を同期",
    "Colab-only GUI container (local GPU worker disabled)": "Colab専用GUIコンテナ（ローカルGPUワーカー無効）",
    "Colab sync mode currently supports OrbMol and PySCF/GPU4PySCF. Switch Method or turn off Colab sync mode.": "Colab連携モードは現在 OrbMol と PySCF/GPU4PySCF に対応しています。Methodを変更するかColab連携モードをOFFにしてください。",
    "Workflow badges: I = Initial Path, T = TSopt, R = IRC, V = Vib/Thermo, E = Energy Refine.": "ワークフロー: I = 初期経路, T = TS最適化, R = IRC, V = 振動/熱化学, E = エネルギー精密化",
    "Updated": "更新時刻",
    "Finished": "完了時刻",
    "No pending or running Colab jobs in this session.": "このセッションにColab待機・実行中のジョブはありません。",
    "Job already picked up by Colab.": "すでにColab側で実行が開始されています。",
}


def patch_dockerfile(text: str) -> str:
    if "MOLSCOUT_COLAB_MODE" in text:
        return text
    anchor = "ARG INSTALL_LEGACY_MLIP=1\n"
    if anchor in text:
        insertion = (
            anchor
            + "# Colab backend integration mode baked into the image: optional | off | only\n"
            + "ARG MOLSCOUT_COLAB_MODE=optional\n"
            + "ENV MOLSCOUT_COLAB_MODE=${MOLSCOUT_COLAB_MODE}\n"
        )
        return text.replace(anchor, insertion, 1)
    # Fallback: add before CMD
    return re.sub(
        r"(^CMD )",
        "ARG MOLSCOUT_COLAB_MODE=optional\nENV MOLSCOUT_COLAB_MODE=${MOLSCOUT_COLAB_MODE}\n\\1",
        text,
        count=1,
        flags=re.MULTILINE,
    )


def patch_compose(text: str) -> str:
    out = text
    # 1. Build arg MOLSCOUT_COLAB_MODE
    if "MOLSCOUT_COLAB_MODE" not in out:
        out = re.sub(
            r"(^[ \t]*- INSTALL_LEGACY_MLIP=[^\n]*\n)",
            r"\1        - MOLSCOUT_COLAB_MODE=${MOLSCOUT_COLAB_MODE:-optional}\n",
            out,
            count=1,
            flags=re.MULTILINE,
        )
        # Environment variable MOLSCOUT_COLAB_MODE
        if "MOLSCOUT_COLAB_DIR:" in out:
            out = re.sub(
                r"(^[ \t]*MOLSCOUT_COLAB_DIR:[^\n]*\n)",
                r"      MOLSCOUT_COLAB_MODE: ${MOLSCOUT_COLAB_MODE:-optional}\n\1",
                out,
                count=1,
                flags=re.MULTILINE,
            )
        else:
            out = re.sub(
                r"(^[ \t]*MOLSCOUT_DISK_MIN_FREE_GB:[^\n]*\n)",
                r"\1      MOLSCOUT_COLAB_MODE: ${MOLSCOUT_COLAB_MODE:-optional}\n",
                out,
                count=1,
                flags=re.MULTILINE,
            )
    # 2. MOLSCOUT_COLAB_DIR env + mount (if not already applied by v1)
    if "MOLSCOUT_COLAB_DIR" not in out:
        out = re.sub(
            r"(^[ \t]*MOLSCOUT_COLAB_MODE:[^\n]*\n)",
            r"\1      MOLSCOUT_COLAB_DIR: /opt/MolScout/colab_sync\n",
            out,
            count=1,
            flags=re.MULTILINE,
        )
        out = re.sub(
            r"(^[ \t]*- \./data:/opt/MolScout/data[^\n]*\n)",
            r"\1      - ${MOLSCOUT_COLAB_DIR:-./colab_sync}:/opt/MolScout/colab_sync\n",
            out,
            count=1,
            flags=re.MULTILINE,
        )
    return out


def patch_badges(text: str) -> str:
    if '"colab_pending"' in text:
        return text
    m = re.search(r'^([ \t]*)"queued":[^\n]*\n', text, flags=re.MULTILINE)
    if not m:
        raise RuntimeError("Could not locate 'queued' badge in app/app_ui/badges.py")
    indent = m.group(1)
    insertion = (
        f'{indent}"colab_pending": ":violet-badge[:material/cloud_upload: Colab Pending]",\n'
        f'{indent}"colab_running": ":blue-badge[:material/cloud_sync: Colab Running]",\n'
    )
    return text[: m.end()] + insertion + text[m.end() :]


def patch_queue_manager(text: str) -> str:
    if "get_colab_export_target" in text:
        return text
    m = re.search(
        r'(^def enqueue_jobs\([^)]*\)[^:]*:\n(?:[ \t]*"""[\s\S]*?"""\n)?)',
        text,
        flags=re.MULTILINE,
    )
    if not m:
        raise RuntimeError("Could not locate enqueue_jobs() in app/app_core/queue_manager.py")
    hook = (
        "    from .colab_bridge import export_jobs_to_colab, get_colab_export_target\n"
        "    colab_target = get_colab_export_target()\n"
        "    if colab_target:\n"
        "        export_jobs_to_colab(jobs, colab_target)\n"
        "        return read_queue_state()\n"
    )
    return text[: m.end()] + hook + text[m.end() :]


def patch_app_main(text: str) -> str:
    if "render_colab_sidebar" in text:
        return text
    out = text
    m_imp = re.search(
        r"^([ \t]*)from app_ui\.views import ensure_worker_running, inject_css\n",
        out,
        flags=re.MULTILINE,
    )
    if not m_imp:
        raise RuntimeError("Could not locate app_ui.views import in app/app_main.py")
    indent = m_imp.group(1)
    imp_insert = (
        f"{indent}from app_ui.colab_ui import (\n"
        f"{indent}    clear_colab_export_target,\n"
        f"{indent}    render_colab_sidebar,\n"
        f"{indent}    sync_colab_context_for_run,\n"
        f"{indent}    sync_colab_on_page_load,\n"
        f"{indent})\n"
    )
    out = out[: m_imp.end()] + imp_insert + out[m_imp.end() :]

    m_db = re.search(r'^([ \t]*)database_pages\s*=', out, flags=re.MULTILINE)
    if not m_db:
        raise RuntimeError("Could not locate database_pages in app/app_main.py")
    db_indent = m_db.group(1)
    sync_block = (
        f"{db_indent}sync_colab_context_for_run()\n"
        f'{db_indent}if page.title in {{"Queue", "Results", "Chemiscope", "Data"}}:\n'
        f"{db_indent}    sync_colab_on_page_load()\n"
    )
    out = out[: m_db.start()] + sync_block + out[m_db.start() :]

    m_sb = re.search(
        r"^([ \t]*)if database_mode:\n([ \t]*)render_database_sidebar",
        out,
        flags=re.MULTILINE,
    )
    if not m_sb:
        raise RuntimeError("Could not locate sidebar branch in app/app_main.py")
    sb_indent = m_sb.group(1)
    out = out[: m_sb.start()] + f"{sb_indent}render_colab_sidebar()\n" + out[m_sb.start() :]

    m_run = re.search(r"^([ \t]*)page\.run\(\)\s*$", out, flags=re.MULTILINE)
    if not m_run:
        raise RuntimeError("Could not locate page.run() in app/app_main.py")
    r_indent = m_run.group(1)
    wrapped = (
        f"{r_indent}try:\n"
        f"{r_indent}    page.run()\n"
        f"{r_indent}finally:\n"
        f"{r_indent}    clear_colab_export_target()"
    )
    out = out[: m_run.start()] + wrapped + out[m_run.end() :]
    return out


def patch_submit_page(text: str) -> str:
    if "render_colab_submit_banner" in text:
        return text
    out = text
    m_imp = re.search(r"^from app_ui\.sidebar import .*\n", out, flags=re.MULTILINE)
    if not m_imp:
        raise RuntimeError("Could not locate sidebar import in app/app_pages/submit.py")
    out = out[: m_imp.end()] + "from app_ui.colab_ui import render_colab_submit_banner\n" + out[m_imp.end() :]
    m_stop = re.search(r"^([ \t]*)st\.stop\(\)\n", out, flags=re.MULTILINE)
    if not m_stop:
        raise RuntimeError("Could not locate session guard st.stop() in app/app_pages/submit.py")
    out = out[: m_stop.end()] + "render_colab_submit_banner()\n" + out[m_stop.end() :]
    return out


def patch_submit_json_page(text: str) -> str:
    if "render_colab_submit_banner" in text:
        return text
    out = text
    m_imp = re.search(r"^from app_ui\.sidebar import .*\n", out, flags=re.MULTILINE)
    if not m_imp:
        raise RuntimeError("Could not locate sidebar import in app/app_pages/submit_json.py")
    out = out[: m_imp.end()] + "from app_ui.colab_ui import render_colab_submit_banner\n" + out[m_imp.end() :]
    m_title = re.search(r'^([ \t]*)st\.markdown\("## :material/data_object: Submit \(JSON\)"\)\n', out, flags=re.MULTILINE)
    if not m_title:
        raise RuntimeError("Could not locate page header in app/app_pages/submit_json.py")
    indent = m_title.group(1)
    out = out[: m_title.end()] + f"{indent}render_colab_submit_banner()\n" + out[m_title.end() :]
    return out


def patch_ja_locale(text: str) -> str:
    data = json.loads(text)
    changed = False
    for key, val in JA_ADDITIONS.items():
        if key not in data:
            data[key] = val
            changed = True
    if not changed:
        return text
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


TARGETS = [
    ("Dockerfile", patch_dockerfile, True),
    ("compose.yaml", patch_compose, True),
    ("app/app_ui/badges.py", patch_badges, True),
    ("app/app_core/queue_manager.py", patch_queue_manager, True),
    ("app/app_main.py", patch_app_main, True),
    ("app/app_pages/submit.py", patch_submit_page, True),
    ("app/app_pages/submit_json.py", patch_submit_json_page, True),
    ("app/app_ui/locales/ja.json", patch_ja_locale, False),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."), help="Path to MolScout repository root")
    parser.add_argument("--dry-run", action="store_true", help="Print unified diffs without modifying files")
    parser.add_argument("--no-backup", action="store_true", help="Skip saving .colab_bridge_backup copies")
    args = parser.parse_args()

    repo = args.repo.resolve()
    required_new = [
        repo / "app/app_core/colab_bridge.py",
        repo / "app/app_ui/colab_ui.py",
        repo / "app/app_ui/job_tables.py",
    ]
    missing_new = [p for p in required_new if not p.is_file()]
    if missing_new:
        print("ERROR: Copy the new files from the ZIP into the repository first:", file=sys.stderr)
        for p in missing_new:
            print(f"  missing: {p}", file=sys.stderr)
        return 1

    backup_root = repo / ".colab_bridge_backup_v2"
    changed_count = 0

    for rel, patcher, required in TARGETS:
        path = repo / rel
        if not path.exists():
            if required:
                print(f"ERROR: Required file not found: {path}", file=sys.stderr)
                return 1
            print(f"[skip] optional file not found: {rel}")
            continue

        original = path.read_text(encoding="utf-8")
        updated = patcher(original)
        if updated == original:
            print(f"[ok]   already patched: {rel}")
            continue

        changed_count += 1
        diff = "".join(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
            )
        )
        if args.dry_run:
            print(diff)
            continue

        if not args.no_backup:
            bkp = backup_root / rel
            bkp.parent.mkdir(parents=True, exist_ok=True)
            if not bkp.exists():
                shutil.copy2(path, bkp)

        path.write_text(updated, encoding="utf-8")
        if path.suffix == ".py":
            py_compile.compile(str(path), doraise=True)
        print(f"[done] patched: {rel}")

    if args.dry_run:
        print(f"Dry run complete: {changed_count} file(s) would be updated.")
    else:
        print(f"Complete: {changed_count} file(s) updated.")
        if changed_count and not args.no_backup:
            print(f"Originals backed up under: {backup_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
