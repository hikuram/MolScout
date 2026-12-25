"""The same job's main-environment DFT stage. No MLIP import/inference required."""
import sys
import json
import os
from pathlib import Path
from .worker_contract import REQUEST, atomic_json, read_json, request_config
from .paths import CORE_DIR


def run(root):
    sys.path.insert(0, str(CORE_DIR))
    from config_manager import apply_config, save_config, config_to_dict
    import default_config as g
    from artifact_eval import evaluate, merge_refinement, TARGET_DIR
    from instant_plot import instant_plot

    request = read_json(root / REQUEST)
    if not request.get('deferred_refine'):
        raise ValueError('No deferred refinement in request')
    primary = root / 'run_output'
    config = read_json(primary / 'resolved_config.json')
    if not config:
        raise ValueError('Missing resolved Primary configuration')
    submitted = request_config(request['arguments'], root)
    apply_config(g, config)
    g.CHARGE = int(request['arguments']['charge'])
    method = submitted.get('REFINE_CALC_TYPE', 'pyscf_high')
    if method not in {'pyscf', 'pyscf_high'}:
        raise ValueError('Expected DFT refinement level')
    profile_path = root / 'pyscf_config.json'
    if os.environ.get("MOLSCOUT_COLAB_RUNNER") == "1" and profile_path.is_file():
        from input_validation import split_issues, validate_pyscf_config_for_save
        settings = read_json(profile_path)
        errors, warnings = split_issues(validate_pyscf_config_for_save(settings, profiles=(method,)))
        for warning in warnings:
            print(warning, flush=True)
        if errors:
            raise ValueError("\n".join(errors))
        atomic_json(profile_path, settings)
    g.PYSCF_CONFIG_FILE = str(profile_path)
    g.REFINE_ENERGY_ON = True
    g.REFINE_CALC_TYPE = method
    g.PRIMARY_CALC_TYPE = g.CALC_TYPE
    g.CALC_TYPE = method
    records_file = primary / TARGET_DIR / 'targets.json'
    records = json.loads(records_file.read_text())
    if not records:
        raise ValueError('Primary produced no valid refinement targets; original results retained')
    out = primary / 'energy_refinement'
    out.mkdir(exist_ok=True)
    save_config(config_to_dict(g), out / 'refinement_config.json')
    os.chdir(out)
    from run_metrics import measure
    with measure(primary, method, "deferred"):
        df = evaluate(
            primary / TARGET_DIR / 'targets.traj',
            out,
            method,
            auxiliary=True,
            thermal_records=records_file,
            source_job_id=request['job_id'],
            source_artifact=TARGET_DIR + '/targets.traj',
            result_name='refinement.csv',
            refinement=True,
            exact_target_series=True,
        )
    tables = merge_refinement(primary, df, records)
    if config.get("IRC_CHAIN"):
        from irc_chain import report_refined
        plan = read_json(primary / "irc_chain.json")
        for path, table in tables.items():
            if path.name == Path(g.R_CSV).name:
                report_refined(plan, table, method, g.SAVE_FIG_ON, primary)
    elif g.SAVE_FIG_ON:
        for path, table in tables.items():
            instant_plot(
                table,
                None if path.parent.name == 'optpoints' else getattr(g, 'PEAK_IDX', None),
                str(primary / ('fig_' + path.stem + '.png')),
            )
    timing = primary / g.TIME_LOG_NAME
    with timing.open('a') as handle:
        handle.write(f"* Deferred_Refinement | {df['time_evaluation [s]'].sum():>12.2f} s *\n")
    print('Deferred DFT refinement completed; MLIP structures preserved.', flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]).resolve())
