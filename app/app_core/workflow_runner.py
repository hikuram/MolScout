"""Wrapper for applying GUI workflow options before running MolScout."""

from __future__ import annotations

import argparse
import runpy
import sys

from .config import WORKFLOW_LABELS, INTERNAL_WORKFLOWS
from .paths import CORE_DIR


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a MolScout workflow with GUI-provided overrides.")
    parser.add_argument("--workflow", choices=list(WORKFLOW_LABELS) + list(INTERNAL_WORKFLOWS), required=True)
    parser.add_argument("--directory", required=True)
    parser.add_argument("--charge", type=int, required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--tauri-size", choices=["s", "m", "l"], default=None)
    parser.add_argument("--orbmol-version", choices=["v1", "v2"], default=None)
    parser.add_argument("--result", default="result.csv")
    parser.add_argument("--temperature", type=float, default=298.15)
    parser.add_argument("--tblite-method", default="hybrid")
    parser.add_argument("--initial-path", action="store_true")
    parser.add_argument("--ts-opt", action="store_true")
    parser.add_argument("--irc", action="store_true")
    parser.add_argument("--vib", action="store_true")
    parser.add_argument("--refine", action="store_true")
    parser.add_argument("--reactant")
    parser.add_argument("--product")
    parser.add_argument("--input")
    parser.add_argument("--catfiles", nargs="+")
    parser.add_argument("--config")
    return parser.parse_args(argv)


def apply_workflow_flags(args: argparse.Namespace) -> None:
    if str(CORE_DIR) not in sys.path:
        sys.path.insert(0, str(CORE_DIR))

    import default_config as g
    from config_manager import apply_config, apply_config_file

    is_cat_mode = bool(args.catfiles)
    workflow_overrides = {
        "INIT_PATH_SEARCH_ON": bool(args.initial_path or is_cat_mode),
        "INIT_RECALC_MODE_ON": False,
        "REFINE_INPUT_ON": bool(args.initial_path or is_cat_mode),
        "USE_SELLA_IN_OPT": False,
        "TSOPT_ON": bool(args.ts_opt),
        "IRC_ON": bool(args.irc),
        "VIB_ON": bool(args.vib),
        "REFINE_ENERGY_ON": bool(args.refine),
        "OTHER_JOBS_EXAMPLE_ON": False,
        "WRITE_SUGGESTIONS_ON": False,
        "SAVE_FIG_ON": True,
        "PRESERVE_CSV_ON": args.workflow == "Figure refresh only",
        "THERMO_TEMPERATURE": float(args.temperature),
        "TBLITE_METHOD": args.tblite_method,
    }

    if args.method == "hyff-mol-pro":
        workflow_overrides["ALPB_SOLVENT"] = "None"
    if args.workflow == "Figure refresh only":
        workflow_overrides.update({
            "TSOPT_ON": False,
            "IRC_ON": False,
            "VIB_ON": False,
            "REFINE_ENERGY_ON": False,
        })

    apply_config(g, workflow_overrides)
    config = apply_config_file(g, args.config)
    if args.method == "hyff-mol-pro" and not g.PRESERVE_CSV_ON:
        from .backend_settings import validate_hyff_job
        validate_hyff_job(config, refine=g.REFINE_ENERGY_ON)


def build_script_argv(args: argparse.Namespace) -> list[str]:
    argv = [
        str(CORE_DIR / "molscout.py"),
        "-d",
        args.directory,
        "-c",
        str(args.charge),
        "-m",
        args.method,
        "-rs",
        args.result,
    ]
    if args.tauri_size is not None:
        argv.extend(["--tauri-size", args.tauri_size])
    if args.orbmol_version is not None:
        argv.extend(["--orbmol-version", args.orbmol_version])
    if args.catfiles:
        argv.extend(["-cat", *args.catfiles])
    elif args.initial_path:
        if not args.reactant:
            raise SystemExit("reactant input is required when initial path is enabled")
        argv.extend(["-r", args.reactant])
        if args.product:
            argv.extend(["-p", args.product])
    else:
        if not args.input:
            raise SystemExit("this workflow requires an input trajectory or xyz file")
        argv.extend(["-i", args.input])
    return argv


def main() -> None:
    args = parse_args()
    run_workflow(args)


def run_workflow(args):
    apply_workflow_flags(args)
    if args.workflow in {'Single-point Evaluation', 'Energy Refinement'}:
        from pathlib import Path
        import default_config as g
        from config_manager import config_to_dict, save_config
        from artifact_eval import evaluate
        import os
        g.CHARGE, g.CALC_TYPE = args.charge, args.method
        g.MULT = int(g.MULT)
        if args.orbmol_version:
            g.ORBMOL_VERSION = args.orbmol_version
        if args.tauri_size:
            g.TAURI_SIZE = args.tauri_size
        out = Path(args.directory).resolve()
        out.mkdir(parents=True, exist_ok=True)
        os.chdir(out)
        save_config(config_to_dict(g), out / 'resolved_config.json')
        from run_metrics import measure
        with measure(out, args.method, "evaluation"):
            evaluate(args.input, out, args.method, forces=bool(getattr(g, 'EVALUATION_FORCES', False)),
                     auxiliary=bool(getattr(g, 'EVALUATION_AUX', False)),
                     thermal_records=Path(args.input).parent / 'targets.json',
                     source_job_id=getattr(g, 'SOURCE_JOB_ID', ''), source_artifact=getattr(g, 'SOURCE_ARTIFACT', ''),
                     result_name=args.result, refinement=args.workflow == 'Energy Refinement',
                     exact_target_series=bool(getattr(g, 'EVALUATION_EXACT_TARGETS', False)))
        return
    sys.argv = build_script_argv(args)
    runpy.run_path(str(CORE_DIR / "molscout.py"), run_name="__main__")


if __name__ == "__main__":
    main()
