import os
import sys
import shutil
import argparse
from datetime import datetime
from time import perf_counter as timepfc
from typing import List

# Third-party
import numpy as np
import scipy.constants as const
import pandas as pd
from ase import Atoms, units
from ase.io import write
from ase.io.trajectory import Trajectory
from ase.optimize import LBFGS
from ase.vibrations import Vibrations
from ase.thermochemistry import IdealGasThermo
from ase.constraints import FixAtoms, FixInternals
from ase.mep import NEB

# Project modules
import default_config as g
from instant_plot import instant_plot
from dmf import DirectMaxFlux, interpolate_fbenm
from sella import Sella, Constraints
from sella_ext_AdaptiveIRC import AdaptiveIRC

# --- Separated Modules ---
from ase_calculators import make_calculator, get_pyscf_profile, get_solvation_info, load_pyscf_config
from traj_utils import extract_peaks_from_traj, traj_to_xyz, write_energies, \
    split_traj_to_xyz, generate_path_concat, normalize_single_input_to_traj
from utils import log, log_ase_version, read
from irc_summary import write_summary
from run_metrics import measure, stage
from config_manager import apply_config, load_config, config_to_dict, save_config
from input_validation import (
    error as validation_error,
    read_structure_file_strict,
    split_issues,
    validate_charge_spin,
    validate_endpoint_pair,
    validate_mixed_level_solvation,
    validate_scan_constraints,
    validate_dmf_constraint_fallback,
)


def _workflow_uses_pyscf(config: dict[str, object]) -> bool:
    primary = str(config.get("CALC_TYPE", "")).lower()
    refine = str(config.get("REFINE_CALC_TYPE", "")).lower()
    return (
        primary in {"pyscf", "pyscf_high"}
        or (
            bool(config.get("REFINE_ENERGY_ON", False))
            and refine in {"pyscf", "pyscf_high"}
        )
        or bool(config.get("SCAN_MF_ON", False))
    )


def validate_runtime_inputs() -> None:
    """Run low-cost input guards before any calculator is constructed."""
    config = config_to_dict(g)
    issues = []
    representative_atoms = None
    init_path_on = bool(config.get("INIT_PATH_SEARCH_ON", True))
    init_method = str(config.get("INIT_PATH_METHOD", "DMF")).upper()

    try:
        if init_path_on and init_method == "CAT":
            concat_files = list(config.get("CONCAT_FILES", []) or [])
            reference_atoms = None
            for file_name in concat_files:
                atoms = read_structure_file_strict(file_name, label=f"CAT input '{file_name}'")
                issues.extend(
                    validate_charge_spin(
                        atoms,
                        int(config.get("CHARGE", 0)),
                        int(config.get("MULT", 1)),
                        label=f"CAT input '{file_name}'",
                    )
                )
                if reference_atoms is None:
                    reference_atoms = atoms
                    representative_atoms = atoms
                else:
                    issues.extend(
                        validate_endpoint_pair(
                            reference_atoms,
                            atoms,
                            left_label="First CAT input",
                            right_label=f"CAT input '{file_name}'",
                        )
                    )
            if representative_atoms is not None:
                issues.extend(
                    validate_scan_constraints(
                        [],
                        config.get("FIXED_ATOMS", []) or [],
                        len(representative_atoms),
                    )
                )

        elif init_path_on:
            reactant_atoms = read_structure_file_strict("reactant.xyz", label="Reactant XYZ")
            representative_atoms = reactant_atoms
            issues.extend(
                validate_charge_spin(
                    reactant_atoms,
                    int(config.get("CHARGE", 0)),
                    int(config.get("MULT", 1)),
                    label="Reactant",
                )
            )

            issues.extend(
                validate_scan_constraints(
                    (config.get("SCAN_INDICES", []) or []) if init_method == "SCAN" else [],
                    config.get("FIXED_ATOMS", []) or [],
                    len(reactant_atoms),
                )
            )
            issues.extend(
                validate_dmf_constraint_fallback(
                    init_method,
                    config.get("FIXED_ATOMS", []) or [],
                )
            )

            if init_method in {"DMF", "NEB"}:
                if not os.path.exists("product.xyz"):
                    issues.append(
                        validation_error(
                            "missing_product",
                            f"{init_method} path search requires product.xyz.",
                        )
                    )
                else:
                    product_atoms = read_structure_file_strict("product.xyz", label="Product XYZ")
                    issues.extend(validate_endpoint_pair(reactant_atoms, product_atoms))
        else:
            input_name = str(config.get("I_TRAJ", ""))
            atoms = read_structure_file_strict(input_name, label="Input structure")
            representative_atoms = atoms
            issues.extend(
                validate_charge_spin(
                    atoms,
                    int(config.get("CHARGE", 0)),
                    int(config.get("MULT", 1)),
                    label="Input structure",
                )
            )
            issues.extend(
                validate_scan_constraints(
                    [],
                    config.get("FIXED_ATOMS", []) or [],
                    len(atoms),
                )
            )
    except Exception as exc:
        log("Fail", f"Input validation failed while reading structures: {exc}")
        sys.exit("abort: input validation failed")

    errors, warnings = split_issues(issues)
    for message in warnings:
        log("Warn", f"Input validation: {message}")
    if errors:
        for message in errors:
            log("Fail", f"Input validation: {message}")
        sys.exit("abort: input validation failed")

    issues = []
    if _workflow_uses_pyscf(config):
        try:
            pyscf_config = load_pyscf_config()
        except Exception as exc:
            log("Fail", f"Could not load PySCF configuration for validation: {exc}")
            sys.exit("abort: PySCF configuration validation failed")

        issues.extend(validate_mixed_level_solvation(config, pyscf_config))

    errors, warnings = split_issues(issues)
    for message in warnings:
        log("Warn", f"Input validation: {message}")
    if errors:
        for message in errors:
            log("Fail", f"Input validation: {message}")
        sys.exit("abort: input validation failed")
    log("System", "Input validation passed.")


def build_thermo_csv_output(time_vib, vib_values, energy_ll_kcal, thermal_corr_g_kcal):
    """Build the configured CSV output for one vibrational analysis."""
    columns = [
        'time_vib [s]', 'ZPE [kcal/mol]', 'E_0K [kcal/mol]', 'H [kcal/mol]',
        'G [kcal/mol]', 'G_std [kcal/mol]', 'G_floor [kcal/mol]'
    ]
    values = [time_vib] + vib_values

    optional_values = {
        'energy_LL_vib [kcal/mol]': energy_ll_kcal,
        'thermal_corr_G [kcal/mol]': thermal_corr_g_kcal,
    }
    for column in getattr(g, 'THERMO_EXTRA_CSV_COLUMNS', []):
        if column not in optional_values:
            log("Warn", f"Ignoring unsupported thermochemistry CSV column: {column}")
            continue
        columns.append(column)
        values.append(optional_values[column])

    return columns, values


def log_thermochemistry_context():
    """Log the standard-state and implicit-solvation assumptions used for thermochemistry."""
    pressure_atm = g.THERMO_ATOMOSPHERE / 101325.0
    log(
        "Thermo",
        f"Thermochemistry model: ideal-gas RRHO/qRRHO at "
        f"{g.THERMO_TEMPERATURE:.2f} K and {pressure_atm:.6g} atm."
    )

    vib_solvation = get_solvation_info(g.CALC_TYPE)
    if vib_solvation["enabled"]:
        log(
            "Thermo",
            f"Implicit solvation for vibrations: {vib_solvation['model']} "
            f"({vib_solvation['solvent']})."
        )
        log(
            "Thermo",
            "Translational, rotational, and standard-state terms remain ideal-gas at 1 atm; "
            "no 1 M correction is applied."
        )
    else:
        log("Thermo", "Implicit solvation for vibrations: disabled.")

    if not (getattr(g, 'VIB_ON', False) and getattr(g, 'REFINE_ENERGY_ON', False)):
        return

    refine_solvation = get_solvation_info(g.REFINE_CALC_TYPE)
    if refine_solvation["enabled"]:
        log(
            "Refine",
            f"Implicit solvation for refined electronic energies: "
            f"{refine_solvation['model']} ({refine_solvation['solvent']})."
        )
    else:
        log("Refine", "Implicit solvation for refined electronic energies: disabled.")

    if vib_solvation["enabled"] != refine_solvation["enabled"]:
        log(
            "Warn",
            "Solvation mismatch: vibrational and refined electronic energies do not use "
            "the same implicit-solvation state."
        )
    elif vib_solvation["enabled"]:
        vib_solvent = str(vib_solvation["solvent"]).strip().lower()
        refine_solvent = str(refine_solvation["solvent"]).strip().lower()
        if vib_solvent != refine_solvent:
            log(
                "Warn",
                f"Solvent mismatch: vibrations use {vib_solvation['model']}/"
                f"{vib_solvation['solvent']}, while refinement uses "
                f"{refine_solvation['model']}/{refine_solvation['solvent']}."
            )
        elif vib_solvation["model"] != refine_solvation["model"]:
            log(
                "Refine",
                f"G_refine combines {refine_solvation['model']} electronic energies with "
                f"{vib_solvation['model']} thermal corrections for the same solvent."
            )

    if g.REFINE_CALC_TYPE in ("pyscf", "pyscf_high"):
        refine_profile = get_pyscf_profile(g.REFINE_CALC_TYPE)
        if refine_profile.get("is_3c", False):
            log(
                "Refine",
                "Energy-only 3c refinement is enabled; nuclear gradients are skipped."
            )

# Overwrite global variables
#g.INIT_PATH_SEARCH_ON = False
# Example settings are described in README or default_config.py.

# FB-ENM/DMF optimization (first stage) -> Expanded for NEB/SCAN
def run_initial_path_search():
    method = getattr(g, 'INIT_PATH_METHOD', 'DMF')
    # Guard for CAT mode
    if method == "CAT":
        log("Fail", "run_initial_path_search should not be called in CAT mode.")
        sys.exit("abort: Invalid method route.")

    log("Path", "Reading reactant.xyz ...")
    reactant = read("reactant.xyz")
    
    product = None
    if getattr(g, 'INIT_PATH_METHOD', 'DMF') in ["DMF", "NEB"]:
        log("Path", "Reading product.xyz ...")
        product = read("product.xyz")

    # --- HYBRID MODE INTERCEPTION (Start) ---
    original_tblite_method = getattr(g, 'TBLITE_METHOD', 'GFN2-xTB')
    alpb_mode_active = "alpb" in str(getattr(g, 'CALC_TYPE', '')).lower()
    if alpb_mode_active and original_tblite_method == "hybrid":
        g.TBLITE_METHOD = "GFN1-xTB"
        log("Info", "Hybrid mode active: Temporarily downgrading TBLITE_METHOD to GFN1-xTB for initial path search (Opt & Path Gen).")
    # ----------------------------------------
    
    try:
        # == Refine input geometries ===================
        t_opt_start = timepfc()
        if g.REFINE_INPUT_ON:
            log("Opt", "Refining input geometries ...")
            if g.USE_SELLA_IN_OPT:
                reactant = opt_sella_img("reactant.xyz")
                if product is not None:
                    product = opt_sella_img("product.xyz")
            else:
                reactant = opt_img("reactant.xyz")
                if product is not None:
                    product = opt_img("product.xyz")
            t_opt = timepfc() - t_opt_start
            log("Opt", f"-> Input geometries refined in {t_opt:.2f} s")
            txt = f"* Optimize_Total        | {t_opt:>12.2f} s  *\n"
            write_line(g.TIME_LOG_NAME, txt)
        
        # == Run Initial Path Generation ===================
        t_path_start = timepfc()
        method = getattr(g, 'INIT_PATH_METHOD', 'DMF')
        log("Path", f"Generating initial path using {method} ...")
        
        if method == "DMF":
            mepopt_dmf(reactant, product)
        elif method == "NEB":
            generate_path_neb(reactant, product)
        elif method == "SCAN":
            generate_path_scan(reactant)
        elif method == "CAT":
            # Simple File Concatenation Mode
            # Read the list of target files from default_config.py
            # e.g. CONCAT_FILES = ["frag1.xyz", "scan.traj", "frag2.xyz"]
            concat_files = getattr(g, 'CONCAT_FILES', [])
            if not concat_files:
                # Fallback to standard input arguments if CONCAT_FILES is empty
                concat_files = ["reactant.xyz"]
                if product is not None:
                    concat_files.append("product.xyz")
            generate_path_concat(concat_files)
        else:
            sys.exit(f"abort: Unknown INIT_PATH_METHOD: {method}")
            
        t_path = timepfc() - t_path_start
        log("Path", f"-> {method} finished in {t_path:.2f} s")
        txt = f"* Path_Gen_Total        | {t_path:>12.2f} s  *\n"
        write_line(g.TIME_LOG_NAME, txt)
        
    finally:
        # --- HYBRID MODE INTERCEPTION (End) ---
        if alpb_mode_active and original_tblite_method == "hybrid":
            g.TBLITE_METHOD = "hybrid"
            log("Info", "Initial path search complete: Restored TBLITE_METHOD to hybrid (GFN2-xTB).")
        # --------------------------------------

# Repeat for each local maximum
def process_local_maxima():
    df_new = pd.read_csv(g.R_CSV)
    # Detect and save local maxima
    peak_files = []
    log("Info", f"Extracting peaks from {g.I_TRAJ} ...")
    peak_files, g.PEAK_IDX = extract_peaks_from_traj(g.I_TRAJ, "lmax.xyz", prominence=0.01)
    log("Info", f"Detected {len(peak_files)} peak(s) including endpoints.")
    single_input = not g.INIT_PATH_SEARCH_ON and len(df_new) == 1 and len(peak_files) == 1
    direct_ts_mode = single_input and g.TSOPT_ON
    direct_irc = g.IRC_ON and not g.TSOPT_ON and getattr(g, "IRC_FROM_TS", False)
    if direct_irc and not single_input:
        raise ValueError("IRC_FROM_TS requires exactly one input TS structure.")
    direct_ts_file = None
    if direct_ts_mode:
        g.HIGHEST_PEAK_FILE = peak_files[0]
        log("TS", "Single-frame input: direct TS optimization (no reactant reference).")
    elif direct_irc:
        log("IRC", "Using the supplied TS without re-optimization.")
    elif single_input and g.IRC_ON:
        log("Warn", "Skipping IRC: single-frame input requires TSOPT_ON.")

    # Write CSV (accepts a pair of elements or lists)
    def write_result(column_name, value):
        if not isinstance(column_name, list):
            column_name = [column_name]
            value = [value]
        for i, cn in enumerate(column_name):
            df_new.at[df_new.index[idx], column_name[i]] = value[i]
        try:
            df_new.to_csv(g.R_CSV, index=False)
        except Exception as e:
            log("Warn", f"An error occurred while writing {g.R_CSV}: {e}")

    # Sub-iteration 1: ignore endpoints except for an explicitly requested
    # single TS optimization or IRC from a supplied optimized TS.
    irc_records = []
    t_tsopt_irc_start = timepfc()
    for i, peak_file in enumerate(peak_files):
        if not (direct_ts_mode or direct_irc) and (i == 0 or i == len(peak_files) - 1):
            continue

        base_name = os.path.splitext(peak_file)[0]
        idx = int(base_name.split('_')[-1].split('.')[0])  # index of local maximum
        atoms = read(peak_file)
        atoms.info["charge"] = g.CHARGE
        atoms.info["spin"] = g.MULT

        # == Run TS optimization ===================
        tsopt_succeeded = False
        if g.TSOPT_ON:
            t_tsopt_start = timepfc()
            log("TS", f"Optimizing TS for {base_name} ...")
            try:
                tsopt_img(base_name + ".xyz")
                tsopt_succeeded = True
                if direct_ts_mode:
                    direct_ts_file = base_name + "_tsopt.xyz"
            except Exception as e:
                log("Warn", f"TSopt failed for {base_name}: {e}")
            t_tsopt = timepfc() - t_tsopt_start
            write_result('time_TSopt [s]', t_tsopt)
            status = "converged" if tsopt_succeeded else "not completed successfully"
            log("TS", f"-> TS optimization {status} in {t_tsopt:.2f} s")

        # == Run IRC ===================
        if g.IRC_ON:
            target_xyz = peak_file if direct_irc else base_name + "_tsopt.xyz"
            if not (direct_irc or tsopt_succeeded) or not os.path.exists(target_xyz):
                log("Warn", f"Skipping IRC for {base_name} (No successful TS structure).")
                write_result(['time_IRC [s]', 'deltaE_irc0 [kcal/mol]', 'deltaE_irc1 [kcal/mol]'], [None, None, None])
            else:
                t_irc_start = timepfc()
                log("IRC", f"Running IRC for {base_name} ...")
                record = {"ts_xyz": target_xyz, "source_frame": idx, "endpoints": {}, "trajectories": {}}
                irc_records.append(record)
                try:
                    irc_result = irc_img(target_xyz, record)
                    for path in record["trajectories"].values():
                        with stage("IRC setup and output"):
                            write_energies(path["file"])
                except Exception as e:
                    record["error"] = str(e) or type(e).__name__
                    log("Warn", f"IRC failed for {base_name}: {record['error']}")
                    irc_result = [None, None]
                    
                t_irc = timepfc() - t_irc_start
                write_result(
                    ['time_IRC [s]', 'deltaE_irc0 [kcal/mol]', 'deltaE_irc1 [kcal/mol]'],
                    [t_irc] + irc_result
                )
                log("IRC", f"-> IRC finished in {t_irc:.2f} s")
        # ==

    t_tsopt_irc = timepfc() - t_tsopt_irc_start
    txt = f"* TSopt/IRC_Total       | {t_tsopt_irc:>12.2f} s  *\n"
    write_line(g.TIME_LOG_NAME, txt)
    # Optional workflow: pick representative optimized points for thermochemistry.
    vib_files = peak_files
    if direct_ts_mode:
        if direct_ts_file is None:
            g.PICK_OPTPOINTS_ON = False
            log("Warn", "Direct TS optimization failed; skipping optpoints, VIB and refinement. "
                "The original input and optimization diagnostics are retained.")
            write_line(g.TIME_LOG_NAME, f"* Vibrations_Total      | {0.0:>12.2f} s  *\n")
            write_line(g.TIME_LOG_NAME, f"* Refinement_Total      | {0.0:>12.2f} s  *\n")
            return
        # A direct TS result always has an evaluated one-frame optpoints pair.
        # Preserve the original CSV/trajectory pair (input geometry), even when
        # PICK_OPTPOINTS_ON was false in the requested configuration.
        log("Info", "Direct TS: saving optimized structure to optpoints regardless of PICK_OPTPOINTS_ON; "
            "OPT_OPTPOINTS_AGAIN_ON is not applied to this structure.")
        vib_files, opt_indices = make_optpoints_traj(peak_files, direct_ts_file=direct_ts_file)
        optpoints_csv = "optpoints/result_optpoints.csv"
        with stage("optpoints energy"):
            write_energies("optpoints/optpoints.traj", csv_name=optpoints_csv,
                       previous_image=opt_indices, energy_recalc=True)
        df_new = pd.read_csv(optpoints_csv)
        g.ORIG_R_CSV = g.R_CSV
        g.R_CSV = optpoints_csv
        g.PICK_OPTPOINTS_ON = True
    elif g.PICK_OPTPOINTS_ON:
        if len(peak_files) < 2:
            log("Info", "Single-point trajectory detected. Bypassing PICK_OPTPOINTS_ON.")
            g.PICK_OPTPOINTS_ON = False
        else:
            log("Info", "Picking optimized points for thermochemistry ...")
            g.ORIG_R_CSV = g.R_CSV
            vib_files, opt_indices = make_optpoints_traj(peak_files)
            optpoints_csv = "optpoints/result_optpoints.csv"
            with stage("optpoints energy"):
                write_energies("optpoints/optpoints.traj", csv_name=optpoints_csv, previous_image=opt_indices, energy_recalc=True)
            df_new = pd.read_csv(optpoints_csv)
            g.R_CSV = optpoints_csv

    if irc_records:
        try:
            write_summary(irc_records, "optpoints/optpoints.traj" if g.PICK_OPTPOINTS_ON else None)
        except Exception as exc:
            log("Warn", f"Could not write IRC diagnostics: {exc}")

    if g.VIB_ON or g.REFINE_ENERGY_ON:
        if g.PICK_OPTPOINTS_ON:
            log("Thermo", "Vibration/refinement targets: selected optimized structures.")
        else:
            log("Thermo", "Vibration/refinement targets: initial-path peak structures (pre-TSOPT).")
    if g.VIB_ON:
        log_thermochemistry_context()

    # Sub-iteration 2: include endpoints or reduced representative points
    t_vib_sum = 0
    t_refine_sum = 0
    for i, peak_file in enumerate(vib_files):
        base_name = os.path.splitext(peak_file)[0]
        idx = i if g.PICK_OPTPOINTS_ON else int(base_name.split('_')[-1].split('.')[0])
        atoms = read(peak_file)
        atoms.info["charge"] = g.CHARGE
        atoms.info["spin"] = g.MULT
        energy_ll_vib_kcal = None
        thermal_corr_G = None

        # == Vibrations and IdealGasThermo ===================
        if g.VIB_ON:
            t_vib_start = timepfc()
            log("Vib", f"Running vibrations for {base_name} ...")
            try:
                is_ts_point = direct_ts_mode or direct_irc or (i != 0 and i != len(vib_files) - 1)
                vib_result, energy_ll_vib_kcal, thermal_corr_G = vib_img(
                    base_name + ".xyz", is_ts=is_ts_point
                )
            except Exception as e:
                log("Warn", f"Vibrations failed for {base_name}: {e}")
                vib_result = [None] * 6
            t_vib = timepfc() - t_vib_start
            t_vib_sum += t_vib
            
            thermo_columns, thermo_values = build_thermo_csv_output(
                t_vib, vib_result, energy_ll_vib_kcal, thermal_corr_G
            )
            write_result(thermo_columns, thermo_values)
            log("Vib", f"-> Vibrations finished in {t_vib:.2f} s")

        if getattr(g, 'RECORD_REFINEMENT_TARGETS', False) and (g.VIB_ON or getattr(g, 'DEFERRED_REFINE_ON', False)):
            from artifact_eval import record_target
            record_target(base_name + '.xyz', g.R_CSV, idx, thermal_corr_G, energy_ll_vib_kcal)

        # == Refinement ===================
        if g.REFINE_ENERGY_ON:
            t_refine_start = timepfc()
            log("Refine", f"Running energy refinement for {base_name} ...")
            try:
                refine_result = refine_energy_img(base_name + ".xyz", refine_type=g.REFINE_CALC_TYPE)
                energy_ref_eV, energy_ref_kcal = refine_result
            except Exception as e:
                log("Warn", f"Refinement failed for {base_name}: {e}")
                energy_ref_eV = None
                energy_ref_kcal = None

            t_refine = timepfc() - t_refine_start
            t_refine_sum += t_refine
            write_result(
                ['time_refine [s]', 'energy_refine [eV]', 'energy_refine [kcal/mol]'],
                [t_refine, energy_ref_eV, energy_ref_kcal]
            )

            # Reuse the correction from this exact vibrational calculation.
            if g.VIB_ON:
                G_refine_kcal = (energy_ref_kcal + thermal_corr_G
                                 if thermal_corr_G is not None and energy_ref_kcal is not None else None)
                write_result('G_refine [kcal/mol] (HL//LL)', G_refine_kcal)

            log("Refine", f"-> Refinement finished in {t_refine:.2f} s")
        # ==

    txt = f"* Vibrations_Total      | {t_vib_sum:>12.2f} s  *\n"
    write_line(g.TIME_LOG_NAME, txt)
    txt = f"* Refinement_Total      | {t_refine_sum:>12.2f} s  *\n"
    write_line(g.TIME_LOG_NAME, txt)


# Run MEP optimization with FB-ENM/DMF
@stage("DMF")
def mepopt_dmf(reactant_atoms: Atoms, product_atoms: Atoms) -> None:
    # PyDMF currently does not support ASE constraints. Work on unconstrained
    # copies so endpoint optimization can still use constraints while the DMF
    # stage itself remains compatible. The original Atoms objects are untouched.
    dmf_reactant = reactant_atoms.copy()
    dmf_product = product_atoms.copy()
    incoming_constraints = bool(dmf_reactant.constraints or dmf_product.constraints)
    dmf_reactant.set_constraint()
    dmf_product.set_constraint()
    ref_images = [dmf_reactant, dmf_product]
    if incoming_constraints or getattr(g, 'FIXED_ATOMS', []):
        log(
            "Warn",
            "DMF does not support ASE constraints; constraints are disabled for the DMF stage "
            "and restored for downstream stages.",
        )
    
    # Generate initial path using FB-ENM
    quiet_stdout = {"print_level": 0, "file_print_level": 5}
    mxflx_fbenm = interpolate_fbenm(ref_images, correlated=True, ipopt_options=quiet_stdout)
    write('DMF_init.xyz', mxflx_fbenm.images)
    log("I/O", "Wrote DMF_init.xyz")
    
    # Write initial path and its coefficients
    write('DMF_init.traj', mxflx_fbenm.images)
    log("I/O", "Wrote DMF_init.traj")
    coefs = mxflx_fbenm.coefs.copy()
    np.save('DMF_init_coefs', coefs)
    
    # Set up and solve Direct MaxFlux
    mxflx = DirectMaxFlux(ref_images, coefs=coefs, nmove=g.NMOVE, update_teval=g.UPDATE_TEVAL)
    
    # Set up calculator
    for img in mxflx.images:
        img.info["charge"] = g.CHARGE
        img.info["spin"] = g.MULT
        img.calc = make_calculator(g.CALC_TYPE, img, "DMF_init")
        
    # Solve
    mxflx.add_ipopt_options({'output_file': 'DMF_ipopt.out', "print_level": 0, "file_print_level": 5})
    try:
        mxflx.solve(tol=g.DMF_CONVERGENCE)
    except Exception as e:
        # run_initial_path_search() owns calculator-state restoration in its finally block.
        write("DMF_last_before_error.xyz", mxflx.images)
        write("DMF_last_before_error.traj", mxflx.images)
        log("Fail", f"abort: DirectMaxFlux.solve failed: {e}")
        sys.exit(f"abort: DirectMaxFlux.solve failed: {e}")

    # DMF_final.traj: Recompute SPC for mxflx.images (some frames lack energy)
    final_images = []
    for img in mxflx.images:
        # Copy atoms and info
        atoms = Atoms(positions=img.get_positions(), numbers=img.get_atomic_numbers())
        atoms.info["charge"] = g.CHARGE
        atoms.info["spin"] = g.MULT
        
        # Here, g.CALC_TYPE will correctly resolve to GFN2-xTB because g.TBLITE_METHOD was restored
        atoms.calc = make_calculator(g.CALC_TYPE, atoms, "DMF_final")
        try:
            # Explicitly calculate energy
            _ = atoms.get_potential_energy()
        except Exception as e:
            log("Warn", f"Failed to compute energy for image {len(final_images)}: {e}")
        if getattr(g, 'FIXED_ATOMS', []):
            atoms.set_constraint(FixAtoms(indices=g.FIXED_ATOMS))
        final_images.append(atoms)
    
    # x(tmax): path and history
    images_tmax = mxflx.history.images_tmax
    write('DMF_tmax.traj', images_tmax)
    traj_to_xyz(images_tmax, 'DMF_tmax.xyz')
    log("I/O", "Wrote DMF_tmax.traj and .xyz")
    # final_images: save images to .traj
    write('init_path.traj', final_images)
    traj_to_xyz(final_images, 'init_path.xyz')
    log("I/O", "Wrote init_path.traj and .xyz")
    # Write results
    write_energies('init_path.traj', g.R_CSV)
    g.SUGGESTIONS.append(f"ase gui {g.CURRENT_DIR}/init_path.traj")


# Run Nudged Elastic Band (NEB)
@stage("NEB")
def generate_path_neb(reactant_atoms: Atoms, product_atoms: Atoms) -> None:
    images = [reactant_atoms]
    for i in range(g.NEB_IMAGES - 2):
        images.append(reactant_atoms.copy())
    images.append(product_atoms)
    
    neb = NEB(images, k=g.NEB_SPRING_CONSTANT, climb=g.NEB_CLIMB, method="improvedtangent")
    try:
        neb.interpolate('idpp')
    except Exception as e:
        log("Warn", f"IDPP interpolation failed ({e}). Falling back to linear interpolation.")
        neb.interpolate('linear')
    
    # --- Apply Fixed Atoms Constraints ---
    constraints = []
    if getattr(g, 'FIXED_ATOMS', []):
        constraints.append(FixAtoms(indices=g.FIXED_ATOMS))
        log("Path", f"Applied FixAtoms constraint to NEB intermediate images: {g.FIXED_ATOMS}")
    # -------------------------------------
    
    for i, img in enumerate(images):
        img.info["charge"] = g.CHARGE
        img.info["spin"] = g.MULT
        if constraints and 0 < i < len(images) - 1:
            img.set_constraint(constraints)
        img.calc = make_calculator(g.CALC_TYPE, img, f"NEB_img_{i}")
        
    opt = LBFGS(neb, trajectory='NEB_history.traj', logfile='NEB_opt.log')
    opt.run(fmax=g.OPT_FMAX, steps=1000)
    
    write('init_path.traj', images)
    traj_to_xyz(images, 'init_path.xyz')
    write_energies('init_path.traj', g.R_CSV)
    g.SUGGESTIONS.append(f"ase gui {g.CURRENT_DIR}/init_path.traj")
    g.SUGGESTIONS.append(f"ase gui {g.CURRENT_DIR}/NEB_history.traj")
    log("I/O", "Wrote init_path.traj (final path) and NEB_history.traj (optimization history)")


# Run Relaxed PES Scan using ASE constraints (Elongation / Torsion)
def _expected_scan_index_count(scan_type: str) -> int:
    if scan_type == "bond":
        return 2
    if scan_type == "angle":
        return 3
    if scan_type == "dihedral":
        return 4
    sys.exit(f"abort: Unknown SCAN_TYPE: {scan_type}")


def _get_scan_coordinate(atoms: Atoms, scan_type: str, indices: List[int]) -> float:
    if scan_type == "bond":
        return atoms.get_distance(indices[0], indices[1])
    if scan_type == "angle":
        return atoms.get_angle(indices[0], indices[1], indices[2])
    if scan_type == "dihedral":
        return atoms.get_dihedral(indices[0], indices[1], indices[2], indices[3])
    sys.exit(f"abort: Unknown SCAN_TYPE: {scan_type}")


def _set_scan_coordinate(atoms: Atoms, scan_type: str, indices: List[int], value: float) -> FixInternals:
    indices = list(indices)

    if scan_type == "bond":
        atoms.set_distance(indices[0], indices[1], value, fix=0)
        return FixInternals(bonds=[[value, indices]])
    if scan_type == "angle":
        atoms.set_angle(indices[0], indices[1], indices[2], value)
        return FixInternals(angles_deg=[[value, indices]])
    if scan_type == "dihedral":
        atoms.set_dihedral(indices[0], indices[1], indices[2], indices[3], value)
        return FixInternals(dihedrals_deg=[[value, indices]])
    sys.exit(f"abort: Unknown SCAN_TYPE: {scan_type}")

def _make_scan_optimizer(atoms: Atoms, logfile: str):
    """Create the configured minimizer for constrained SCAN optimization.

    Sella reads supported ASE constraints (including FixInternals and FixAtoms)
    from ``atoms.constraints`` when its own ``constraints`` argument is left as
    ``None``. Using order=0 selects minimum optimization rather than TS search.
    """
    if getattr(g, "USE_SELLA_IN_OPT", False):
        return Sella(
            atoms,
            internal=g.SELLA_INTERNAL,
            order=0,
            constraints=None,
            logfile=logfile,
        )
    return LBFGS(atoms, logfile=logfile)


def _mfscan_anchor_steps(steps: int, interval: int) -> List[int]:
    """Return sorted MF-SCAN DFT anchor steps, always including both endpoints."""
    if interval < 1:
        sys.exit(f"abort: SCAN_MF_INTERVAL must be 1 or larger: {interval}")
    anchors = set(range(0, steps + 1, interval))
    anchors.add(0)
    anchors.add(steps)
    return sorted(anchors)


def _write_mfscan_trace(rows: list[dict]) -> None:
    """Write the per-step MF-SCAN trace without changing the canonical init_path output."""
    columns = [
        "scan_step",
        "scan_target",
        "scan_type",
        "is_dft_anchor",
        "mlip_calc_type",
        "mlip_orbmol_version",
        "mlip_alpb_solvent",
        "mlip_optimizer",
        "mlip_converged",
        "mlip_optimizer_steps",
        "mlip_time_s",
        "mlip_energy_ev",
        "dft_calc_type",
        "dft_optimizer",
        "dft_converged",
        "dft_optimizer_steps",
        "dft_time_s",
        "dft_energy_ev",
        "init_path_frame",
        "status",
        "message",
    ]
    trace_name = str(getattr(g, "SCAN_MF_TRACE_NAME", "mfscan_trace.csv"))
    pd.DataFrame(rows, columns=columns).to_csv(trace_name, index=False)
    log("I/O", f"Wrote {trace_name} (MF-SCAN execution trace, {len(rows)} rows)")


@stage("SCAN")
def generate_path_scan(reactant_atoms: Atoms) -> None:
    images = []
    current_atoms = reactant_atoms.copy()
    scan_type = g.SCAN_TYPE
    scan_indices = list(g.SCAN_INDICES)
    expected_count = _expected_scan_index_count(scan_type)

    if len(scan_indices) != expected_count:
        sys.exit(
            f"abort: {scan_type} SCAN requires {expected_count} atom indices, "
            f"but got {len(scan_indices)}: {scan_indices}"
        )

    if g.SCAN_STEPS < 1:
        sys.exit(f"abort: SCAN_STEPS must be 1 or larger: {g.SCAN_STEPS}")

    if g.SCAN_START_VAL is None:
        start_val = _get_scan_coordinate(current_atoms, scan_type, scan_indices)
    else:
        start_val = g.SCAN_START_VAL

    end_val = g.SCAN_END_VAL
    steps = g.SCAN_STEPS
    mf_scan_on = bool(getattr(g, "SCAN_MF_ON", False))
    mf_interval = int(getattr(g, "SCAN_MF_INTERVAL", 2))
    mf_mlip_calc_type = str(getattr(g, "SCAN_MF_MLIP_CALC_TYPE", "orbmol")).lower()
    mf_anchor_steps: list[int] = []
    scan_optimizer_name = "Sella" if getattr(g, "USE_SELLA_IN_OPT", False) else "LBFGS"
    log("SCAN", f"Constrained optimization uses {scan_optimizer_name} (fmax={g.OPT_FMAX}).")

    if mf_scan_on:
        if str(g.CALC_TYPE).lower() != "pyscf":
            sys.exit(
                "abort: MF-SCAN requires CALC_TYPE='pyscf' for DFT anchor optimization."
            )
        if mf_mlip_calc_type not in {"orbmol", "orbmol+alpb"}:
            sys.exit(
                "abort: MF-SCAN supports SCAN_MF_MLIP_CALC_TYPE='orbmol' or 'orbmol+alpb'."
            )
        if mf_mlip_calc_type == "orbmol+alpb" and str(getattr(g, "ALPB_SOLVENT", "None")) == "None":
            sys.exit(
                "abort: MF-SCAN orbmol+alpb guide requires ALPB_SOLVENT to be set."
            )
        mf_anchor_steps = _mfscan_anchor_steps(steps, mf_interval)
        mf_guide_details = f"{mf_mlip_calc_type} ({getattr(g, 'ORBMOL_VERSION', 'v2')})"
        if mf_mlip_calc_type == "orbmol+alpb":
            mf_guide_details += f", solvent={getattr(g, 'ALPB_SOLVENT', 'water')}"
        log(
            "MFSCAN",
            f"Enabled: MLIP guide={mf_guide_details}, "
            f"DFT anchors={g.CALC_TYPE}, interval={mf_interval}, anchors={mf_anchor_steps}",
        )
        log(
            "MFSCAN",
            "Each SCAN step is optimized with the MLIP first. At anchor steps, PySCF "
            "optimization follows immediately and its optimized geometry becomes the starting "
            "geometry for the next SCAN step. init_path stores DFT anchors only.",
        )

    # --- Prepare Fixed Atoms Constraint ---
    fixed_constraint = None
    if getattr(g, 'FIXED_ATOMS', []):
        fixed_constraint = FixAtoms(indices=g.FIXED_ATOMS)
        log("Path", f"Applied FixAtoms constraint to SCAN: {g.FIXED_ATOMS}")
    # --------------------------------------

    # Write directly to Trajectory to preserve computed energies and forces.
    # In MF-SCAN mode only DFT anchor structures are written here.
    traj_writer = Trajectory('init_path.traj', 'w')
    mf_trace_rows: list[dict] = []
    mf_mlip_total = 0.0
    mf_dft_total = 0.0
    init_path_frame = 0

    try:
        for step in range(steps + 1):
            val = start_val + (end_val - start_val) * step / steps
            is_dft_anchor = mf_scan_on and step in mf_anchor_steps
            log("SCAN", f"Step {step}/{steps} - Target {scan_type}: {val:.3f}")

            current_atoms.set_constraint()
            cons = _set_scan_coordinate(current_atoms, scan_type, scan_indices, val)

            all_constraints = [cons]
            if fixed_constraint:
                all_constraints.append(fixed_constraint)
            current_atoms.set_constraint(all_constraints)

            current_atoms.info["charge"] = g.CHARGE
            current_atoms.info["spin"] = g.MULT
            current_atoms.info["scan_step"] = step
            current_atoms.info["scan_target"] = float(val)
            current_atoms.info["scan_type"] = scan_type
            current_atoms.info["mfscan_anchor"] = bool(is_dft_anchor)

            if not mf_scan_on:
                current_atoms.calc = make_calculator(g.CALC_TYPE, current_atoms, f"SCAN_opt_{step}")
                try:
                    opt = _make_scan_optimizer(current_atoms, logfile=f"SCAN_opt_{step}.log")
                    converged = bool(opt.run(fmax=g.OPT_FMAX, steps=500))
                    if not converged:
                        log(
                            "Warn",
                            f"SCAN optimization reached the step limit at step {step} "
                            f"(target: {val:.3f}). Preserving the current structure.",
                        )

                    traj_writer.write(current_atoms)
                    images.append(current_atoms.copy())
                except Exception as e:
                    log("Warn", f"SCAN optimization failed at step {step} (target: {val:.3f}). Error: {e}")
                    log("Warn", "Stopping SCAN early, but preserving successfully generated path.")
                    break
                continue

            row = {
                "scan_step": step,
                "scan_target": float(val),
                "scan_type": scan_type,
                "is_dft_anchor": bool(is_dft_anchor),
                "mlip_calc_type": mf_mlip_calc_type,
                "mlip_orbmol_version": str(getattr(g, "ORBMOL_VERSION", "v2")),
                "mlip_alpb_solvent": (
                    str(getattr(g, "ALPB_SOLVENT", "water"))
                    if mf_mlip_calc_type == "orbmol+alpb"
                    else None
                ),
                "mlip_optimizer": scan_optimizer_name,
                "mlip_converged": None,
                "mlip_optimizer_steps": None,
                "mlip_time_s": None,
                "mlip_energy_ev": None,
                "dft_calc_type": str(g.CALC_TYPE) if is_dft_anchor else None,
                "dft_optimizer": scan_optimizer_name if is_dft_anchor else None,
                "dft_converged": None,
                "dft_optimizer_steps": None,
                "dft_time_s": None,
                "dft_energy_ev": None,
                "init_path_frame": None,
                "status": "running",
                "message": "",
            }

            mlip_start = timepfc()
            try:
                current_atoms.calc = make_calculator(
                    mf_mlip_calc_type,
                    current_atoms,
                    f"MFSCAN_mlip_{step}",
                )
                opt_mlip = _make_scan_optimizer(current_atoms, logfile=f"MFSCAN_mlip_{step}.log")
                mlip_converged = bool(opt_mlip.run(fmax=g.OPT_FMAX, steps=500))
                mlip_time = timepfc() - mlip_start
                mf_mlip_total += mlip_time
                row["mlip_converged"] = mlip_converged
                row["mlip_optimizer_steps"] = int(opt_mlip.get_number_of_steps())
                row["mlip_time_s"] = mlip_time
                row["mlip_energy_ev"] = float(current_atoms.get_potential_energy())
                if not mlip_converged:
                    log(
                        "Warn",
                        f"MF-SCAN MLIP optimization reached the step limit at step {step} "
                        f"(target: {val:.3f}). Continuing from the current structure.",
                    )
            except Exception as e:
                mlip_time = timepfc() - mlip_start
                mf_mlip_total += mlip_time
                row["mlip_time_s"] = mlip_time
                row["status"] = "mlip_failed"
                row["message"] = f"{type(e).__name__}: {e}"
                mf_trace_rows.append(row)
                log("Warn", f"MF-SCAN MLIP optimization failed at step {step} (target: {val:.3f}). Error: {e}")
                log("Warn", "Stopping MF-SCAN early, but preserving successfully generated DFT anchors.")
                break

            if is_dft_anchor:
                dft_start = timepfc()
                try:
                    current_atoms.calc = make_calculator(
                        g.CALC_TYPE,
                        current_atoms,
                        f"MFSCAN_dft_{step}",
                    )
                    opt_dft = _make_scan_optimizer(current_atoms, logfile=f"MFSCAN_dft_{step}.log")
                    dft_converged = bool(opt_dft.run(fmax=g.OPT_FMAX, steps=500))
                    dft_time = timepfc() - dft_start
                    mf_dft_total += dft_time
                    row["dft_converged"] = dft_converged
                    row["dft_optimizer_steps"] = int(opt_dft.get_number_of_steps())
                    row["dft_time_s"] = dft_time
                    row["dft_energy_ev"] = float(current_atoms.get_potential_energy())
                    if not dft_converged:
                        log(
                            "Warn",
                            f"MF-SCAN DFT optimization reached the step limit at anchor step {step} "
                            f"(target: {val:.3f}). Preserving the current DFT structure.",
                        )

                    # The DFT-optimized state is both the canonical output frame and the
                    # geometry propagated into the next MLIP SCAN step.
                    traj_writer.write(current_atoms)
                    images.append(current_atoms.copy())
                    row["init_path_frame"] = init_path_frame
                    init_path_frame += 1
                except Exception as e:
                    dft_time = timepfc() - dft_start
                    mf_dft_total += dft_time
                    row["dft_time_s"] = dft_time
                    row["status"] = "dft_failed"
                    row["message"] = f"{type(e).__name__}: {e}"
                    mf_trace_rows.append(row)
                    log("Warn", f"MF-SCAN DFT optimization failed at anchor step {step} (target: {val:.3f}). Error: {e}")
                    log("Warn", "Stopping MF-SCAN early, but preserving successfully generated DFT anchors.")
                    break

            row["status"] = "ok"
            mf_trace_rows.append(row)
    finally:
        traj_writer.close()
        if mf_scan_on:
            _write_mfscan_trace(mf_trace_rows)
            write_line(g.TIME_LOG_NAME, f"* MFSCAN_MLIP_Total      | {mf_mlip_total:>12.2f} s  *\n")
            write_line(g.TIME_LOG_NAME, f"* MFSCAN_DFT_Total       | {mf_dft_total:>12.2f} s  *\n")
            log(
                "MFSCAN",
                f"Timing summary: MLIP {mf_mlip_total:.2f} s / DFT {mf_dft_total:.2f} s / "
                f"DFT frames {len(images)}/{len(mf_anchor_steps)}",
            )

    if not images:
        log("Fail", "SCAN failed to generate any valid images.")
        sys.exit("abort: SCAN generated empty path.")

    traj_to_xyz(images, 'init_path.xyz')
    write_energies('init_path.traj', g.R_CSV)
    g.SUGGESTIONS.append(f"ase gui {g.CURRENT_DIR}/init_path.traj")
    if mf_scan_on:
        log(
            "I/O",
            f"Wrote init_path.traj and init_path.xyz with DFT anchors only "
            f"(frames: {len(images)}; planned anchors: {len(mf_anchor_steps)})",
        )
    else:
        log("I/O", f"Wrote init_path.traj and init_path.xyz (Total frames: {len(images)})")

# Write text file
def write_line(txtfile_name, txt):
    with open(txtfile_name, 'a', encoding='utf-8') as f:
        f.write(txt)


# Run optimization with ASE
@stage("optimization")
def opt_img(xyz_name: str) -> Atoms:
    img = read(xyz_name)
    img_name = os.path.splitext(xyz_name)[0]
    img.info["charge"] = g.CHARGE
    img.info["spin"] = g.MULT
    # --- Apply Constraints ---
    if getattr(g, 'FIXED_ATOMS', []):
        img.set_constraint(FixAtoms(indices=g.FIXED_ATOMS))
        log("Opt", f"Applied FixAtoms constraint to indices: {g.FIXED_ATOMS}")
    # -------------------------
    img.calc = make_calculator(g.CALC_TYPE, img, img_name)
    # Set up an ASE optimizer (L-BFGS)
    opt = LBFGS(img, trajectory=img_name+"_opt.traj", logfile=img_name+"_opt.log")
    opt.run(fmax=g.OPT_FMAX, steps=10000)
    write(img_name+"_opt.xyz", img)
    images = read(img_name+"_opt.traj", index=':')
    traj_to_xyz(images, img_name+"_opt.traj.xyz")
    log("I/O", f"Wrote {img_name}_opt files")
    
    g.SUGGESTIONS.append(f"ase gui {g.CURRENT_DIR}/{img_name}_opt.traj")
    return img


# Run optimization with Sella
@stage("optimization")
def opt_sella_img(xyz_name: str) -> Atoms:
    img = read(xyz_name)
    img_name = os.path.splitext(xyz_name)[0]
    img.info["charge"] = g.CHARGE
    img.info["spin"] = g.MULT
    
    # --- Apply Constraints ---
    if getattr(g, 'FIXED_ATOMS', []):
        img.set_constraint(FixAtoms(indices=g.FIXED_ATOMS))
        log("Opt", f"Applied FixAtoms constraint to indices: {g.FIXED_ATOMS}")
    # -------------------------
    img.calc = make_calculator(g.CALC_TYPE, img, img_name)
    # Set up a Sella Dynamics object (order=0)
    dyn = Sella(
        img, internal=g.SELLA_INTERNAL, order=0, constraints=None,
        trajectory=img_name+'_opt.traj', logfile=img_name+"_opt.log"
    )
    dyn.run(fmax=g.OPT_FMAX, steps=1000)
    write(img_name+"_opt.xyz", img)
    images = read(img_name+"_opt.traj", index=':')
    traj_to_xyz(images, img_name+"_opt.traj.xyz")
    log("I/O", f"Wrote {img_name}_opt files")
    
    g.SUGGESTIONS.append(f"ase gui {g.CURRENT_DIR}/{img_name}_opt.traj")
    return img


# Run TS optimization with Sella
@stage("TS optimization")
def tsopt_img(xyz_name: str) -> Atoms:
    img = read(xyz_name)
    img_name = os.path.splitext(xyz_name)[0]
    tsopt_file = img_name + "_tsopt.xyz"
    # Do not reuse an older success artifact if the current attempt fails.
    if os.path.exists(tsopt_file):
        os.remove(tsopt_file)
    img.info["charge"] = g.CHARGE
    img.info["spin"] = g.MULT
    # --- Apply Constraints ---
    if getattr(g, 'FIXED_ATOMS', []):
        img.set_constraint(FixAtoms(indices=g.FIXED_ATOMS))
        log("Opt", f"Applied FixAtoms constraint to indices: {g.FIXED_ATOMS}")
    # -------------------------
    img.calc = make_calculator(g.CALC_TYPE, img, img_name)
    if g.SELLA_INTERNAL_AUTO:
        # Check the symmetry of the initial structure
        _, _, g.SELLA_INTERNAL = get_symmetry_info(img, tol=1e-3)
    # Set up a Sella Dynamics object
    dyn = Sella(
        img, internal=g.SELLA_INTERNAL, order=1, constraints=None,
        trajectory=img_name+'_tsopt.traj', logfile=img_name+"_tsopt.log"
    )
    # Apply strict convergence criterion for TS optimization
    converged = dyn.run(fmax=g.TSOPT_FMAX, steps=1000)
    # ASE optimizers return a bool; also support Sella implementations that
    # expose convergence only through converged(). Never assume None is success.
    if converged is None:
        converged = dyn.converged()

    images = read(img_name+"_tsopt.traj", index=':')
    traj_to_xyz(images, img_name+"_tsopt.traj.xyz")
    g.SUGGESTIONS.append(f"ase gui {g.CURRENT_DIR}/{img_name}_tsopt.traj")
    if not converged:
        last_file = img_name + "_tsopt_unconverged.xyz"
        write(last_file, img)
        img.calc = None
        raise RuntimeError(f"TS optimization did not converge; saved {last_file}")

    write(tsopt_file, img)
    log("I/O", f"Wrote {img_name}_tsopt files")
    return img


# Run IRC with Sella
@stage("IRC setup and output")
def irc_img(xyz_name: str, record: dict) -> List[float]:
    img = read(xyz_name)
    img_name = os.path.splitext(xyz_name)[0]
    img.info["charge"] = g.CHARGE
    img.info["spin"] = g.MULT
    # --- Apply Constraints ---
    if getattr(g, 'FIXED_ATOMS', []):
        img.set_constraint(FixAtoms(indices=g.FIXED_ATOMS))
        log("Opt", f"Applied FixAtoms constraint to indices: {g.FIXED_ATOMS}")
    # -------------------------
    img.calc = make_calculator(g.CALC_TYPE, img, img_name)
    # Set up a Sella IRC object
    opt = AdaptiveIRC(
        img, trajectory=img_name+'_irc.traj', logfile=img_name+"_irc.log",
        dx=g.IRC_DX_INIT, max_dx=g.IRC_DX_MAX, min_dx=g.IRC_DX_MIN,
        # A larger finite-difference displacement reduces FP32 force noise
        # in the initial IRC Hessian. Keep the path step and tolerances unchanged.
        eta=1e-3 if g.CALC_TYPE == "hyff-mol-pro" else 1e-4, gamma=0.4
    )
    ts_positions = img.positions.copy()
    for direction in ("forward", "reverse"):
        with stage("IRC " + direction):
            converged = bool(opt.run(fmax=1e-2, steps=1000, direction=direction))
        xyz = f"{img_name}_{direction}.xyz"
        img.info.update(irc_direction=direction, irc_steps=opt.accepted_steps, irc_converged=converged)
        write(xyz, img)
        for key in ("irc_direction", "irc_steps", "irc_converged"):
            img.info.pop(key)
        frames = read(img_name + "_irc.traj", index=":")
        energy = float(frames[-1].get_potential_energy())
        record["endpoints"][direction] = {
            "xyz": xyz, "converged": converged, "steps": int(opt.accepted_steps),
            "energy_eV": energy if np.isfinite(energy) else None,
        }
        if direction == "forward":
            forward = frames

    # Use the actual split, independent of step counters and energy extrema.
    rearr_images = forward[::-1] + frames[len(forward):]
    ts_frame = len(forward) - 1
    if not np.allclose(forward[0].positions, ts_positions, rtol=0, atol=1e-7):
        ts_frame = None
        log("Warn", "Initial trajectory frame differs from TS. TS index unavailable.")
    for orientation in ("irc0", "irc1"):
        if orientation == "irc1":
            rearr_images.reverse()
            if ts_frame is not None:
                ts_frame = len(rearr_images) - 1 - ts_frame
        tgt_dir = f"{img_name}_{orientation}"
        os.makedirs(tgt_dir, exist_ok=True)
        filename = tgt_dir + "/irc.traj"
        write(filename, rearr_images)
        traj_to_xyz(rearr_images, filename + ".xyz")
        record["trajectories"][orientation] = {"file": filename, "ts_frame": ts_frame}
        log("I/O", f"Wrote {filename}")

    # Preserve the historical peak-based barriers. The actual TS index is
    # stored separately so re-evaluation never redefines the TS geometry.
    peak = max(frame.get_potential_energy() for frame in rearr_images)
    deltaE_irc0 = g.EV_TO_KCAL_MOL * (peak - forward[-1].get_potential_energy())
    deltaE_irc1 = g.EV_TO_KCAL_MOL * (peak - frames[-1].get_potential_energy())
    
    g.SUGGESTIONS.append(f"ase gui {g.CURRENT_DIR}/{img_name}_irc0/irc.traj")
    g.SUGGESTIONS.append(f"ase gui {g.CURRENT_DIR}/{img_name}_irc1/irc.traj")
    g.SUGGESTIONS.append(f"python3 molscout.py -d {g.CURRENT_DIR}/{img_name}_irc0 -c {g.CHARGE} -i {g.CURRENT_DIR}/{img_name}_irc0/irc.traj")
    g.SUGGESTIONS.append(f"python3 molscout.py -d {g.CURRENT_DIR}/{img_name}_irc1 -c {g.CHARGE} -i {g.CURRENT_DIR}/{img_name}_irc1/irc.traj")
    
    return [deltaE_irc0, deltaE_irc1]


@stage("refinement")
def refine_energy_img(xyz_name, refine_type="pyscf_high"):
    img = read(xyz_name)
    img_name = os.path.splitext(xyz_name)[0]
    img.info["charge"] = g.CHARGE
    img.info["spin"] = g.MULT

    try:
        img.calc = make_calculator(refine_type, img, img_name + "_refine")
        energy_eV = img.get_potential_energy()
        energy_kcal = energy_eV * g.EV_TO_KCAL_MOL

        try:
            from pyscf_exporter import export_pyscf_single_point
            export_pyscf_single_point(
                img,
                prefix=img_name + "_refine",
                population_analyses=g.POPULATION_ANALYSES,
                population_grid_level=g.POPULATION_GRID_LEVEL,
                hirshfeld_xc=g.POPULATION_HIRSHFELD_XC,
                fast_export=g.POPULATION_FAST_EXPORT,
            )
            log("I/O", f"Exported PySCF input to {img_name}_refine")
        except Exception as e:
            log("Warn", f"export_pyscf_single_point failed: {e}")

        return [energy_eV, energy_kcal]
    finally:
        img.calc = None

# 
def get_symmetry_info(atoms, tol=1e-3):
    """
    Analyze the point group of the molecule using PySCF and return
    the geometry type ('linear'/'nonlinear') and symmetry number (sigma)
    required for ASE's IdealGasThermo.
    """
    import re
    from pyscf import gto, symm
    
    if len(atoms) == 1:
        return 'monatomic', 1, False
    orig_tol = symm.geom.TOLERANCE
    symm.geom.TOLERANCE = tol
    
    try:
        # Convert ASE Atoms to PySCF atom list format
        atom_list = [[atom.symbol, atom.position] for atom in atoms]
        
        # Build a lightweight PySCF Mole object to detect symmetry
        mol = gto.Mole()
        mol.atom = atom_list
        mol.charge = g.CHARGE
        mol.spin = g.MULT - 1
        mol.basis = {'default': [[0, (1.0, 1.0)]]} # Dummy basis just to allow build() to pass
        mol.symmetry = True
        mol.verbose = 0     # Suppress PySCF output
        mol.build()
        
        pg = mol.topgroup
    except Exception as e:
        log("Warn", f"Failed to determine symmetry with PySCF ({e}). Falling back to nonlinear, sigma=1.")
        return 'nonlinear', 1, True
    finally:
        symm.geom.TOLERANCE = orig_tol
        
    # Determine if the molecule is linear
    linear_groups = ['Cinfv', 'Dinfh', 'Coov', 'Dooh']
    geometry = 'linear' if pg in linear_groups else 'nonlinear'
    
    # Calculate symmetry number from the Point Group symbol
    sym_num = 1
    if pg in ['Cinfv', 'Coov']:
        sym_num = 1
    elif pg in ['Dinfh', 'Dooh']:
        sym_num = 2
    elif pg in ['T', 'Td', 'Th']:
        sym_num = 12
    elif pg in ['O', 'Oh']:
        sym_num = 24
    elif pg in ['I', 'Ih']:
        sym_num = 60
    else:
        # Parse C_n, D_n, S_n groups (e.g., "C3v" -> letter="C", n=3)
        m = re.search(r'^([CDS])(\d+)', pg)
        if m:
            letter = m.group(1)
            n = int(m.group(2))
            if letter == 'C':
                sym_num = n
            elif letter == 'D':
                sym_num = 2 * n
            elif letter == 'S':
                sym_num = n // 2

    # Determine whether to use internal coordinates.
    # Internal coordinates mathematically fail for linear molecules.
    # High-symmetry planar/spherical groups (e.g., D3h, Oh) can also cause ODE solver singularities.
    # Cs, C2v, etc., are perfectly safe for internal coordinates.
    risky_point_groups = ['D3h', 'D4h', 'D6h', 'Td', 'Oh', 'Ih', 'C3v']
    internal_safe = True
    
    min_atoms = getattr(g, 'SELLA_INTERNAL_MIN_ATOMS', 16)
    if len(atoms) < min_atoms:
        internal_safe = False
    elif geometry == 'linear':
        internal_safe = False
    elif pg in risky_point_groups:
        internal_safe = False
    
    log("Thermo", f"Detected Point Group: {pg} -> geometry='{geometry}', symmetrynumber={sym_num}, internal_safe={internal_safe}")
    return geometry, sym_num, internal_safe


def generate_vibration_xyz(atoms, vib, mode_index, output, steps=5, scale=2.0):
    freqs = vib.get_frequencies()
    natoms = len(atoms)
    numbers = atoms.get_atomic_numbers()
    modes = [vib.get_mode(i) for i in range(len(freqs))]

    """
    Generate an .xyz animation of vibration along the selected mode.
    Parameters:
    - atoms: ASE Atoms object (original geometry)
    - vib: ASE Vibrations object
    - mode_index: Index of vibration mode to animate (default: 0)
    - steps: Number of steps for half cycle (default: 10)
    - scale: Scaling factor for mode displacement (default: 1.0)
    """
    mode = vib.get_mode(mode_index)  # (N_atoms, 3) displacement vectors
    mode = np.array(mode)
    original_positions = atoms.get_positions()
    images = []

    def generate_half_cycle(sign):
        for i in range(steps):
            factor = sign * (i + 1) / steps
            displaced = original_positions + factor * scale * mode
            new_atoms = atoms.copy()
            new_atoms.set_positions(displaced)
            images.append(new_atoms.copy())

        for i in range(steps):
            factor = sign * (steps - i - 1) / steps
            displaced = original_positions + factor * scale * mode
            new_atoms = atoms.copy()
            new_atoms.set_positions(displaced)
            images.append(new_atoms.copy())

    generate_half_cycle(+1)  # +mode -> original
    generate_half_cycle(-1)  # -mode -> original
    write(output, images)
    log("Info", f"Wrote {len(images)} frames to {output}")

def calc_qRRHO_entropy_correction(
    vib_energies_eV: list,
    atoms: Atoms,
    T: float,
    cutoff_cm1: float = 100.0,
    alpha: float = 4.0,
) -> float:
    """
    Calculate an ASE RRHOMode-like Grimme qRRHO entropy correction in eV/K.
    Returns the difference: S_qRRHO - S_harmonic.
    """
    if not vib_energies_eV:
        return 0.0

    if atoms.pbc.any():
        raise ValueError("Atoms object should not have periodic boundary conditions.")

    energies = np.array(vib_energies_eV, dtype=float)
    freqs_cm1 = energies / units.invcm
    freqs_cm1 = np.maximum(freqs_cm1, 1.0e-12)

    inertias = atoms.get_moments_of_inertia()
    mean_inertia = float(np.mean(inertias))

    kT_si = units._k * T
    R_si = units._k * units._Nav
    B_av = mean_inertia / (units.kg * units.m**2)

    x = energies / (units.kB * T)
    S_harm = units.kB * (
        x / (np.exp(x) - 1.0) - np.log(1.0 - np.exp(-x))
    )

    omega = units._c * freqs_cm1 * 1.0e2
    mu = units._hplanck / (8.0 * np.pi**2 * omega)
    mu_prime = (mu * B_av) / (mu + B_av)

    rotor_arg = np.sqrt(
        8.0 * np.pi**3 * mu_prime * kT_si / units._hplanck**2
    )
    rotor_arg = np.maximum(rotor_arg, 1.0e-300)

    S_rot = R_si * (0.5 + np.log(rotor_arg))
    S_rot *= units.J / units._Nav

    weight = 1.0 / (1.0 + (cutoff_cm1 / freqs_cm1) ** alpha)
    S_qRRHO = weight * S_harm + (1.0 - weight) * S_rot
    delta_S = np.sum(S_qRRHO - S_harm)

    return float(delta_S)


def calc_floor_entropy_correction(vib_energies_eV: list, T: float, cutoff_cm1: float = 100.0) -> float:
    """
    Calculate Truhlar's floor entropy correction (in eV/K).
    Returns the difference: S_floor - S_harmonic
    """
    if not vib_energies_eV:
        return 0.0
        
    cutoff_eV = cutoff_cm1 * units.invcm
    
    # 1. Harmonic oscillator entropy (S_v)
    x = np.array(vib_energies_eV) / (units.kB * T)
    S_v = units.kB * (x / (np.exp(x) - 1.0) - np.log(1.0 - np.exp(-x)))
    
    # 2. Floor entropy
    vib_floor = np.maximum(vib_energies_eV, cutoff_eV)
    x_floor = vib_floor / (units.kB * T)
    S_floor = units.kB * (x_floor / (np.exp(x_floor) - 1.0) - np.log(1.0 - np.exp(-x_floor)))
    
    delta_S = np.sum(S_floor - S_v)
    
    return delta_S


# Preserve the original 40 cm^-1 automatic classification threshold as a
# numerical screening convention, not proof of a chemically valid saddle point.
def classify_vibration_modes(raw_vib_energies, is_ts, img_name):
    """Return (expected TS role, excluded TS mode index), or None if invalid.

    Vibrational energies are in eV. The raw summary and mode animations are
    saved before this function is called; rejecting thermochemistry must not
    discard the electronic energy or suppress single-point refinement.
    """
    threshold_cm1 = 40.0
    if not np.all(np.isfinite(raw_vib_energies)):
        log("Warn", f"{img_name}: Non-finite vibration modes; thermochemical corrections skipped.")
        return None
    imag_indices = [
        idx for idx, e in enumerate(raw_vib_energies)
        if abs(e.imag) > 1e-10 or e.real < -1e-10
    ]
    significant = [idx for idx in imag_indices
                   if abs(raw_vib_energies[idx]) / units.invcm > threshold_cm1]
    n_significant = len(significant)
    def frequencies(indices):
        return ", ".join(f"{abs(raw_vib_energies[i]) / units.invcm:.1f} i cm^-1" for i in indices)

    if is_ts is None:
        is_ts = n_significant == 1
        log("Thermo", f"{img_name}: Automatic TS classification: {is_ts}; "
            f"{n_significant} significant imaginary mode(s) (> {threshold_cm1:g} cm^-1).")
    expected = 1 if is_ts else 0
    if n_significant != expected:
        log("Warn", f"{img_name}: Unexpected imaginary modes: expected={expected}, "
            f"found={n_significant} (> {threshold_cm1:g} cm^-1); "
            f"all imaginary modes: {frequencies(imag_indices) or 'none'}. "
            "Thermochemical corrections skipped; inspect structure and normal modes.")
        return None

    ts_mode_index = significant[0] if is_ts else None
    if is_ts:
        log("Thermo", f"{img_name}: Removing TS imaginary mode: {frequencies([ts_mode_index])}.")
    elif not imag_indices:
        log("Thermo", f"{img_name}: No imaginary modes found (assuming local minimum).")

    small = [idx for idx in imag_indices if idx != ts_mode_index]
    if small:
        log("Warn", f"{img_name}: {len(small)} small imaginary mode(s): {frequencies(small)}. "
            f"Treating as low-frequency noise candidates (<= {threshold_cm1:g} cm^-1); "
            "using positive magnitudes before mode selection. Inspect floppy modes/convergence.")
    return is_ts, ts_mode_index


# Run vibrations and thermodynamics
@stage("vibrations")
def vib_img(xyz_name, is_ts=None):
    from vib_eckart import (
        analyze_ase_vibrations,
        can_analyze_ase_vibrations,
        infer_linear_symmetry_number,
        log_eckart_diagnostics,
        write_vib_summary,
    )

    img = read(xyz_name)
    img_name = os.path.splitext(xyz_name)[0]
    img.info["charge"] = g.CHARGE
    img.info["spin"] = g.MULT
    fixed = set(getattr(g, "FIXED_ATOMS", []) or [])
    for constraint in getattr(img, "constraints", []):
        if isinstance(constraint, FixAtoms):
            fixed.update(constraint.get_indices())

    img.calc = make_calculator(g.CALC_TYPE, img, img_name)
    vib = None
    try:
        electronic_energy = img.get_potential_energy()
        if fixed:
            mobile = [i for i in range(len(img)) if i not in fixed]
            if not mobile:
                log("Warn", f"{img_name}: All atoms are fixed. Skipping vibrations and thermochemistry.")
                return [None] * 6, g.EV_TO_KCAL_MOL * electronic_energy, None
            vib = Vibrations(img, indices=mobile, name=f"{img_name}_vib_temp")
            log("Vib", f"{img_name}: Partial Hessian for {len(mobile)} of {len(img)} atoms.")
        else:
            vib = Vibrations(img, name=f"{img_name}_vib_temp")

        eq_forces = None
        if callable(getattr(img, "get_forces", None)):
            try:
                eq_forces = np.asarray(img.get_forces(), dtype=float)
            except Exception as exc:
                log("Warn", f"{img_name}: Could not read equilibrium forces for diagnostics: {exc}")

        vib.run()
        eckart_analysis = None
        geom_type = None
        sym_num = None
        if can_analyze_ase_vibrations(img, vib):
            is_constrained_or_pbc = bool(
                fixed
                or getattr(img, "constraints", None)
                or (getattr(img, "pbc", None) is not None and np.any(img.pbc))
            )
            if not is_constrained_or_pbc:
                geom_type, sym_num, _ = get_symmetry_info(img, tol=1e-3)
            eckart_analysis = analyze_ase_vibrations(
                img,
                vib,
                geometry=geom_type,
                fixed_atoms=sorted(fixed),
                forces=eq_forces,
            )
            if eckart_analysis.projected and eckart_analysis.geometry != geom_type:
                prev_geom = geom_type
                geom_type = eckart_analysis.geometry
                if geom_type == "linear" and callable(getattr(img, "get_atomic_numbers", None)):
                    sym_num = infer_linear_symmetry_number(
                        img.get_positions(),
                        img.get_atomic_numbers(),
                        img.get_masses(),
                    )
                    log(
                        "Thermo",
                        f"{img_name}: Adjusted geometry '{prev_geom}' -> 'linear' "
                        f"(recomputed linear symmetrynumber={sym_num}).",
                    )
                else:
                    log(
                        "Warn",
                        f"{img_name}: Adjusted geometry '{prev_geom}' -> '{geom_type}'; "
                        f"verify symmetrynumber={sym_num}.",
                    )
            else:
                geom_type = eckart_analysis.geometry
            write_vib_summary(img_name + '_vibsummary.txt', eckart_analysis)
            log("I/O", f"Wrote {img_name}_vibsummary.txt")
            log_eckart_diagnostics(
                eckart_analysis,
                img_name,
                is_ts=is_ts,
                opt_fmax=getattr(g, "OPT_FMAX", 0.01),
                tsopt_fmax=getattr(g, "TSOPT_FMAX", 4e-4),
                log_fn=log,
            )
            mode_source = eckart_analysis
            n_anim = min(3, len(eckart_analysis.modes_cart))
            raw_vib_energies = list(eckart_analysis.energies_eV)
        else:
            vib.summary(log=img_name+'_vibsummary.txt')
            log("I/O", f"Wrote {img_name}_vibsummary.txt")
            vib.get_frequencies()
            mode_source = vib
            raw_vib_energies = list(vib.get_energies()) # Units: eV
            n_anim = min(3, len(raw_vib_energies))

        for mode in range(0, n_anim):
            vib_filename = f"{img_name}_vib_{mode}.xyz"
            generate_vibration_xyz(img, mode_source, mode, output=vib_filename)
        g.SUGGESTIONS.append(f"ase gui {g.CURRENT_DIR}/{img_name}_vib_*.xyz")

        # Free-molecule translation/rotation and ideal-gas corrections are
        # undefined for this partial Hessian. Keep spectra and electronic energy.
        if fixed or (eckart_analysis is not None and not eckart_analysis.projected):
            log("Warn", f"{img_name}: Skipping free-molecule TS classification and thermochemistry "
                "for constrained, periodic or partial vibrations.")
            return [None] * 6, g.EV_TO_KCAL_MOL * electronic_energy, None

        # --- Explicit mode selection before thermochemistry ---

        mode_selection = classify_vibration_modes(raw_vib_energies, is_ts, img_name)
        if mode_selection is None:
            return [None] * 6, g.EV_TO_KCAL_MOL * electronic_energy, None
        is_ts, ts_mode_index = mode_selection

        # Convert all non-TS modes to positive magnitudes.
        # When Eckart projection was applied, every mode in raw_vib_energies is
        # already an internal mode (no near-zero TR modes remain to filter out).
        projected = bool(eckart_analysis is not None and eckart_analysis.projected)
        vib_energies_all = []
        for idx, e in enumerate(raw_vib_energies):
            if is_ts and ts_mode_index is not None and idx == ts_mode_index:
                continue
            magnitude_eV = abs(e)
            if projected:
                vib_energies_all.append(max(magnitude_eV, 1e-10))
            elif magnitude_eV > 1e-10:
                vib_energies_all.append(magnitude_eV)

        if geom_type is None or sym_num is None:
            geom_type, sym_num, _ = get_symmetry_info(img, tol=1e-3)

        natoms = len(img)
        if geom_type == "nonlinear":
            n_external = 6
        elif geom_type == "linear":
            n_external = 5
        elif geom_type == "monatomic":
            n_external = 3 if projected else 0
        else:
            raise ValueError(f"Unsupported geometry: {geom_type}")

        expected_modes = 3 * natoms - n_external
        if is_ts:
            expected_modes -= 1
        if expected_modes < 0:
            raise ValueError(f"Invalid thermochemistry mode count: {expected_modes}")
        if len(vib_energies_all) < expected_modes:
            raise ValueError(
                f"Too few vibration modes for thermochemistry: "
                f"expected {expected_modes}, got {len(vib_energies_all)}"
            )

        vib_energies_all.sort()
        if expected_modes == 0:
            vib_energies = []
        else:
            vib_energies = vib_energies_all[-expected_modes:]

        n_below_100 = sum(e < 100.0 * units.invcm for e in vib_energies)
        min_freq = min(vib_energies) / units.invcm if vib_energies else 0.0
        mode_origin = "eckart_internal" if projected else "raw"
        log(
            "Thermo",
            f"Mode selection ({mode_origin}): input={len(raw_vib_energies)}, selected={len(vib_energies)}, "
            f"expected={expected_modes}, is_ts={is_ts}, min={min_freq:.1f} cm^-1, "
            f"below_100cm-1={n_below_100}"
        )
        # --------------------------------------------------------------

        # 1. Standard (No correction)
        thermo_std = IdealGasThermo(
            vib_energies=vib_energies, potentialenergy=electronic_energy,
            atoms=img, geometry=geom_type, symmetrynumber=sym_num, spin=(g.MULT-1)/2,
            vib_selection="all", ignore_imag_modes=False
        )
        
        # Get raw enthalpy and entropy once
        H_eV_std = thermo_std.get_enthalpy(temperature=g.THERMO_TEMPERATURE, verbose=False)
        S_eV_std = thermo_std.get_entropy(temperature=g.THERMO_TEMPERATURE, pressure=g.THERMO_ATOMOSPHERE, verbose=False)
        G_eV_std = H_eV_std - g.THERMO_TEMPERATURE * S_eV_std

        # 2. Grimme's qRRHO Correction
        delta_S_qRRHO = calc_qRRHO_entropy_correction(
            vib_energies, img, g.THERMO_TEMPERATURE, cutoff_cm1=100.0
        )
        S_eV_qRRHO = S_eV_std + delta_S_qRRHO
        G_eV_qRRHO = H_eV_std - g.THERMO_TEMPERATURE * S_eV_qRRHO
        
        log("Thermo", "Applied Grimme's qRRHO entropy correction (nu_0: 100 cm^-1)")
        
        # 3. Truhlar's Floor Correction (Entropy only)
        delta_S_floor = calc_floor_entropy_correction(vib_energies, g.THERMO_TEMPERATURE, cutoff_cm1=100.0)
        S_eV_floor = S_eV_std + delta_S_floor
        G_eV_floor = H_eV_std - g.THERMO_TEMPERATURE * S_eV_floor
        
        log("Thermo", "Applied Truhlar's Floor entropy correction (floor: 100 cm^-1)")

        # Convert everything to kcal/mol
        zpe_eV = 0.5 * sum(vib_energies)
        zpe_kcal = g.EV_TO_KCAL_MOL * zpe_eV
        E_0K_kcal = g.EV_TO_KCAL_MOL * (zpe_eV + electronic_energy)
        H_kcal = g.EV_TO_KCAL_MOL * H_eV_std
        G_kcal_std = g.EV_TO_KCAL_MOL * G_eV_std
        G_kcal_qRRHO = g.EV_TO_KCAL_MOL * G_eV_qRRHO
        G_kcal_floor = g.EV_TO_KCAL_MOL * G_eV_floor
        
        # The main Gibbs free energy G uses the qRRHO method
        G_kcal = G_kcal_qRRHO
        energy_ll_kcal = g.EV_TO_KCAL_MOL * electronic_energy
        thermal_corr_G_kcal = G_kcal - energy_ll_kcal

        return (
            [zpe_kcal, E_0K_kcal, H_kcal, G_kcal, G_kcal_std, G_kcal_floor],
            energy_ll_kcal,
            thermal_corr_G_kcal,
        )
    finally:
        try:
            if vib is not None:
                vib.clean()
        finally:
            img.calc = None

@stage("optpoints")
def make_optpoints_traj(peak_files: List[str], out_traj: str = "optpoints/optpoints.traj",
                        *, direct_ts_file: str | None = None) -> tuple[List[str], List[int]]:
    """Build representative structures for downstream VIB/refinement.

    Normally select the endpoints and highest peak. A successful direct TS
    optimization explicitly supplies its final file and preserves frame ID 0.
    """

    out_dir = os.path.dirname(out_traj)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    if direct_ts_file is not None:
        if len(peak_files) != 1:
            raise ValueError("direct_ts_file requires exactly one input structure")
        middle_file = None
        branch_plan = [(direct_ts_file, 0)]
    else:
        if len(peak_files) < 2:
            raise ValueError("peak_files must contain at least the two endpoints")

        start_file = peak_files[0]
        end_file = peak_files[-1]
    
        middle_file = getattr(g, 'HIGHEST_PEAK_FILE', None)

        # Ensure unique files and preserve sequential order based on frame index
        def _get_idx(fname):
            return int(os.path.splitext(fname)[0].split('_')[-1].split('.')[0])

        branch_plan = [(start_file, _get_idx(start_file))]
    
        if middle_file is not None and middle_file != start_file and middle_file != end_file:
            branch_plan.append((middle_file, _get_idx(middle_file)))
        
        if end_file != start_file:
            branch_plan.append((end_file, _get_idx(end_file)))
        
        # Sort by frame index to maintain trajectory direction
        branch_plan.sort(key=lambda x: x[1])
    
    branch_indices = [prev_idx for _, prev_idx in branch_plan]
    
    branch_images = []
    for src_file, previous_idx in branch_plan:
        use_file = src_file
        if src_file == middle_file:
            base_name = os.path.splitext(middle_file)[0]
            tsopt_file = base_name + "_tsopt.xyz"
            if g.TSOPT_ON and os.path.exists(tsopt_file):
                use_file = tsopt_file
        
        # Optimize again if requested
        if direct_ts_file is None and g.OPT_OPTPOINTS_AGAIN_ON:
            if src_file == middle_file:
                atoms = tsopt_img(use_file)
            else:
                if g.USE_SELLA_IN_OPT:
                    atoms = opt_sella_img(use_file)
                else:
                    atoms = opt_img(use_file)
        else :
            atoms = read(use_file)
            atoms.info["charge"] = g.CHARGE
            atoms.info["spin"] = g.MULT
        
        atoms.calc = None
        branch_images.append(atoms)

    write(out_traj, branch_images)
    traj_to_xyz(branch_images, out_traj + ".xyz")
    log("I/O", f"Wrote {out_traj} and .xyz")

    xyz_prefix = os.path.splitext(out_traj)[0]
    branch_xyz_files = split_traj_to_xyz(out_traj, xyz_prefix)

    g.SUGGESTIONS.append(f"ase gui {g.CURRENT_DIR}/{out_traj}")
    g.SUGGESTIONS.append(
        f"python3 molscout.py -d {g.CURRENT_DIR}/optpoints "
        f"-c {g.CHARGE} -m {g.CALC_TYPE} -i {g.CURRENT_DIR}/{out_traj}"
    )

    return branch_xyz_files, branch_indices
    

# Finishing steps
@stage("finalize")
def finalize_run():
    log("System", "Finalizing run and updating CSV files ...")
    csv_targets = []
    if g.INIT_PATH_SEARCH_ON and getattr(g, 'INIT_PATH_METHOD', '') == 'CAT':
        # CAT processes every concatenated frame and does not run peak extraction,
        # so g.PEAK_IDX is intentionally undefined in this workflow.
        csv_targets.append((g.R_CSV, None))
    elif g.PICK_OPTPOINTS_ON and hasattr(g, 'ORIG_R_CSV'):
        csv_targets.append((g.ORIG_R_CSV, getattr(g, 'PEAK_IDX', None)))
        csv_targets.append((g.R_CSV, None))
    else:
        csv_targets.append((g.R_CSV, getattr(g, 'PEAK_IDX', None)))

    for csv_file, peak_idx in csv_targets:
        if not os.path.exists(csv_file):
            continue

        # No reaction-energy reference exists for a one-frame series.
        df = pd.read_csv(csv_file)
        if not getattr(g, 'PRESERVE_CSV_ON', False):
            try:
                changed = False
                if len(df) == 1:
                    relative_columns = [c for c in df.columns
                                        if c.startswith("Delta ") and " vs. reactant " in c]
                    for col in relative_columns:
                        df[col] = None
                        changed = True
                if g.VIB_ON:
                    for source, relative in (
                        ("E_0K [kcal/mol]", "Delta E_0K vs. reactant [kcal/mol]"),
                        ("H [kcal/mol]", "Delta H vs. reactant [kcal/mol]"),
                        ("G [kcal/mol]", "Delta G vs. reactant [kcal/mol]"),
                        ("G_refine [kcal/mol] (HL//LL)", "Delta G_refine vs. reactant [kcal/mol] (HL//LL)"),
                    ):
                        if source in df.columns:
                            values = pd.to_numeric(df[source], errors="coerce")
                            df[relative] = values - values.iloc[0] if len(df) > 1 else None
                            changed = True
                if changed:
                    df.to_csv(csv_file, index=False)
                    log("I/O", f"Updated {csv_file} with relative energies")
            except Exception as e:
                log("Warn", f"An error occurred while writing {csv_file}: {e}")

        # plot
        if g.SAVE_FIG_ON and not (getattr(g, "IRC_CHAIN", None) and g.INIT_PATH_SEARCH_ON and g.INIT_PATH_METHOD == "CAT"):
            figname = f"fig_{os.path.splitext(os.path.basename(csv_file))[0]}.png"
            instant_plot(df, peak_idx, figname)
            log("I/O", f"Saved plot to {figname}")
    
    # Suggest next steps
    if g.WRITE_SUGGESTIONS_ON and len(g.SUGGESTIONS)>0:
        log("Info", "Your next steps may be ...")
        with open("suggestions.txt", "a", encoding='utf-8') as f:
            for elem in g.SUGGESTIONS:
                print(f"  {elem}")
                f.write(f"{elem}\n")


def process_batch_frames():
    """
    Batch processing workflow dedicated to the CAT mode.
    Splits the concatenated trajectory into individual frames and applies 
    optimization, vibrational analysis, and/or high-level energy refinement 
    to all frames sequentially. Bypasses peak extraction and TS optimization.
    """
    df_new = pd.read_csv(g.R_CSV)
    
    log("Info", f"Splitting {g.I_TRAJ} into individual frames for batch processing ...")
    frame_files = split_traj_to_xyz(g.I_TRAJ, "frame")
    log("Info", f"Prepared {len(frame_files)} frames for processing.")

    def write_result(column_name, value, idx):
        if not isinstance(column_name, list):
            column_name = [column_name]
            value = [value]
        for i, cn in enumerate(column_name):
            df_new.at[df_new.index[idx], cn] = value[i]
        try:
            df_new.to_csv(g.R_CSV, index=False)
        except Exception as e:
            log("Warn", f"An error occurred while writing {g.R_CSV}: {e}")

    def optimized_energy_values(atoms, label):
        try:
            energy_ev = atoms.get_potential_energy()
        except Exception as e:
            log("Warn", f"Could not record optimized energy for {label}: {e}")
            return None
        return [
            energy_ev,
            energy_ev * g.EV_TO_HARTREE,
            energy_ev * g.EV_TO_KCAL_MOL,
        ]

    def refresh_relative_energies():
        if len(df_new) < 2 or "energy [kcal/mol]" not in df_new.columns or not df_new["energy [kcal/mol]"].notna().any():
            df_new["Delta E vs. reactant [kcal/mol]"] = None
            return
        ref = df_new.loc[0, "energy [kcal/mol]"]
        df_new["Delta E vs. reactant [kcal/mol]"] = df_new["energy [kcal/mol]"] - ref

    t_opt_sum = 0
    t_vib_sum = 0
    t_refine_sum = 0

    if getattr(g, 'VIB_ON', False) or getattr(g, 'REFINE_ENERGY_ON', False):
        log("Thermo", "Vibration/refinement targets: CAT frame structures after optional optimization.")
    if getattr(g, 'VIB_ON', False):
        log_thermochemistry_context()

    for idx, frame_file in enumerate(frame_files):
        base_name = os.path.splitext(frame_file)[0]
        target_xyz = frame_file
        energy_ll_vib_kcal = None
        thermal_corr_G = None
        
        # == 1. Structure Optimization (Standard Opt, NOT TS Opt) ==
        if getattr(g, 'REFINE_INPUT_ON', False):
            t_opt_start = timepfc()
            log("Opt", f"Optimizing structure for {base_name} ...")
            optimized_img = None
            try:
                if getattr(g, 'USE_SELLA_IN_OPT', False):
                    optimized_img = opt_sella_img(frame_file)
                else:
                    optimized_img = opt_img(frame_file)
                target_xyz = base_name + "_opt.xyz"
            except Exception as e:
                log("Warn", f"Optimization failed for {base_name}: {e}")
            
            t_opt = timepfc() - t_opt_start
            t_opt_sum += t_opt
            if optimized_img is None:
                write_result('time_opt [s]', t_opt, idx)
            else:
                opt_energy = optimized_energy_values(optimized_img, target_xyz)
                if opt_energy is None:
                    write_result('time_opt [s]', t_opt, idx)
                else:
                    write_result(
                        ['time_opt [s]', 'energy [eV]', 'energy [hartree]', 'energy [kcal/mol]'],
                        [t_opt] + opt_energy,
                        idx
                    )
                optimized_img.calc = None
                optimized_img = None

        # == 2. Vibrational Analysis ==
        if getattr(g, 'VIB_ON', False):
            if not os.path.exists(target_xyz):
                log("Warn", f"Skipping Vibrations for {base_name} (Missing structure).")
            else:
                t_vib_start = timepfc()
                log("Vib", f"Running vibrations for {base_name} ...")
                try:
                    # Unoptimized CAT frames can be imported reference TSs.
                    # An attempted minimum optimization must not be reclassified
                    # as a TS merely because a significant imaginary mode remains.
                    vib_result, energy_ll_vib_kcal, thermal_corr_G = vib_img(
                        target_xyz, is_ts=False if target_xyz != frame_file else None
                    )
                except Exception as e:
                    log("Warn", f"Vibrations failed for {base_name}: {e}")
                    vib_result = [None] * 6
                
                t_vib = timepfc() - t_vib_start
                t_vib_sum += t_vib
                thermo_columns, thermo_values = build_thermo_csv_output(
                    t_vib, vib_result, energy_ll_vib_kcal, thermal_corr_G
                )
                write_result(thermo_columns, thermo_values, idx)

        if getattr(g, 'RECORD_REFINEMENT_TARGETS', False) and (g.VIB_ON or getattr(g, 'DEFERRED_REFINE_ON', False)) and os.path.exists(target_xyz):
            from artifact_eval import record_target
            record_target(target_xyz, g.R_CSV, idx, thermal_corr_G, energy_ll_vib_kcal)

        # == 3. High-Level Energy Refinement ==
        if getattr(g, 'REFINE_ENERGY_ON', False):
            if not os.path.exists(target_xyz):
                log("Warn", f"Skipping Refinement for {base_name} (Missing structure).")
            else:
                t_refine_start = timepfc()
                log("Refine", f"Running energy refinement for {base_name} ...")
                try:
                    refine_result = refine_energy_img(target_xyz, refine_type=g.REFINE_CALC_TYPE)
                    energy_ref_eV, energy_ref_kcal = refine_result
                except Exception as e:
                    log("Warn", f"Refinement failed for {base_name}: {e}")
                    energy_ref_eV, energy_ref_kcal = None, None

                t_refine = timepfc() - t_refine_start
                t_refine_sum += t_refine
                write_result(
                    ['time_refine [s]', 'energy_refine [eV]', 'energy_refine [kcal/mol]'],
                    [t_refine, energy_ref_eV, energy_ref_kcal],
                    idx
                )
                
                # Reuse the correction from this exact vibrational calculation.
                if g.VIB_ON:
                    G_refine_kcal = (energy_ref_kcal + thermal_corr_G
                                     if thermal_corr_G is not None and energy_ref_kcal is not None else None)
                    write_result('G_refine [kcal/mol] (HL//LL)', G_refine_kcal, idx)

    refresh_relative_energies()
    try:
        df_new.to_csv(g.R_CSV, index=False)
    except Exception as e:
        log("Warn", f"An error occurred while writing {g.R_CSV}: {e}")

    # Log total times
    if getattr(g, 'REFINE_INPUT_ON', False):
        write_line(g.TIME_LOG_NAME, f"* Optimize_Total        | {t_opt_sum:>12.2f} s  *\n")
    if getattr(g, 'VIB_ON', False):
        write_line(g.TIME_LOG_NAME, f"* Vibrations_Total      | {t_vib_sum:>12.2f} s  *\n")
    if getattr(g, 'REFINE_ENERGY_ON', False):
        write_line(g.TIME_LOG_NAME, f"* Refinement_Total      | {t_refine_sum:>12.2f} s  *\n")


def csv_has_missing_initial_energies(csv_file):
    energy_columns = ["energy [eV]", "energy [hartree]", "energy [kcal/mol]"]
    try:
        df = pd.read_csv(csv_file)
    except Exception as e:
        log("Warn", f"Could not inspect initial energy CSV {csv_file}: {e}")
        return True

    if df.empty:
        return True
    if any(column not in df.columns for column in energy_columns):
        return True
    return df[energy_columns].isna().any().any()


def write_cat_initial_energies(traj_name, csv_name):
    if getattr(g, "INIT_RECALC_MODE_ON", False) or g.CALC_TYPE in {"so3lr-tauri", "upet-omol", "hyff-mol-pro"}:
        write_energies(traj_name, csv_name, energy_recalc=True)
        return
    write_energies(traj_name, csv_name)
    if getattr(g, 'REFINE_INPUT_ON', False):
        return
    if not csv_has_missing_initial_energies(csv_name):
        return

    log("Info", f"{csv_name} has missing CAT initial energies; recalculating frame energies.")
    write_energies(traj_name, csv_name, energy_recalc=True)
    if csv_has_missing_initial_energies(csv_name):
        log("Warn", f"{csv_name} still contains missing CAT initial energies after recalculation.")


def main():
    parser = argparse.ArgumentParser(description='Run full IRC jobs starting with reactant.xyz and product.xyz')
    parser.add_argument("-d", "--directory", type=str, required=True, help="path to the destination folder")
    parser.add_argument("--config", type=str, default=None, help="JSON configuration file applied before CLI overrides")
    parser.add_argument("-c", "--charge", type=int, required=True, help="system total charge")
    parser.add_argument("-m", "--method", type=str, default=None, help="calculation method of the PES")
    parser.add_argument("--tauri-size", choices=["s", "m", "l"], default=None)
    parser.add_argument("--orbmol-version", type=str, choices=["v1", "v2"], default=None, help="OrbMol model version")
    parser.add_argument("--alpb-solvent", type=str, default=None, help="ALPB solvent name")
    parser.add_argument("--tblite-accuracy", type=float, default=None, help="TBLite accuracy")
    parser.add_argument("-r", "--reactant", type=str, default=None, help="inputfile for the reactant .xyz file")
    parser.add_argument("-p", "--product", type=str, default=None, help="inputfile for the product .xyz file")
    parser.add_argument("-cat", "--catfiles", type=str, nargs='+', default=None, help="list of files to concatenate (.xyz/.traj)")
    parser.add_argument("-i", "--input", type=str, default=None, help="input .traj or .xyz file")
    parser.add_argument("-rs", "--result", type=str, default=None, help="resulting dataframe .csv file")
    args = parser.parse_args()
    file_config = load_config(args.config) if args.config else {}
    if file_config:
        apply_config(g, file_config)
    if (args.method or g.CALC_TYPE) == "hyff-mol-pro":
        solvent = args.alpb_solvent if args.alpb_solvent is not None else file_config.get("ALPB_SOLVENT", "None")
        if str(solvent) != "None":
            sys.exit("abort: HyFF-Mol-Pro is vacuum-only. Disable ALPB.")
    
    log("System", f"Starting MolScout at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    t_total_start = timepfc()
    if getattr(g, 'INIT_PATH_SEARCH_ON', True):
        if not os.path.exists(args.directory):
            os.makedirs(args.directory, exist_ok=True)
        else:
            log("Fail", f"Canceled: {args.directory} already exists")
            sys.exit()

        # File copy routing for CAT mode
        if getattr(g, 'INIT_PATH_METHOD', '') == 'CAT':
            if not args.catfiles:
                sys.exit("abort: -cat is required when INIT_PATH_METHOD is CAT")
            g.CONCAT_FILES = []
            names = [os.path.basename(path) for path in args.catfiles]
            if len(names) != len(set(names)):
                names = [f"{i:03d}_{name}" for i, name in enumerate(names, 1)]
            for fpath, name in zip(args.catfiles, names):
                if not os.path.exists(fpath):
                    sys.exit(f"abort: input file '{fpath}' does not exist")
                shutil.copy(fpath, os.path.join(args.directory, name))
                g.CONCAT_FILES.append(name)
            log("I/O", f"Copied files for concatenation to {args.directory}")
        
        # Standard path search copy routing
        else:
            if not args.reactant:
                sys.exit(f"abort: -r is required for {getattr(g, 'INIT_PATH_METHOD', 'DMF')} path search method")
            shutil.copy(args.reactant, args.directory)
            shutil.copy(args.reactant, args.directory+"/reactant.xyz")
            if getattr(args, 'product', None):
                shutil.copy(args.product, args.directory)
                shutil.copy(args.product, args.directory+"/product.xyz")
                log("I/O", f"Copied reactant and product to {args.directory}")
            else:
                log("I/O", f"Copied reactant to {args.directory}")
    else:
        if not args.input or not os.path.exists(args.input):
            log("Fail", f"Canceled: cannot load {args.input}")
            sys.exit()
        if not os.path.exists(args.directory):
            os.makedirs(args.directory, exist_ok=True)
        input_name = os.path.basename(args.input)
        if not os.path.exists(args.directory+"/"+input_name):
            shutil.copy(args.input, args.directory)
            log("I/O", f"Copied {input_name} to {args.directory}")
        g.I_TRAJ = input_name
        
    os.chdir(args.directory)
    log_ase_version()
    cli_overrides = {
        "CURRENT_DIR": args.directory,
        "CHARGE": args.charge,
    }
    if args.method is not None:
        cli_overrides["CALC_TYPE"] = args.method
    if args.result is not None:
        cli_overrides["R_CSV"] = args.result
    if args.tauri_size is not None:
        cli_overrides["TAURI_SIZE"] = args.tauri_size
    if args.orbmol_version is not None:
        cli_overrides["ORBMOL_VERSION"] = args.orbmol_version
    if args.alpb_solvent is not None:
        cli_overrides["ALPB_SOLVENT"] = args.alpb_solvent
    if args.tblite_accuracy is not None:
        cli_overrides["TBLITE_ACCURACY"] = args.tblite_accuracy
    apply_config(g, cli_overrides)
    if not hasattr(g, "R_CSV"):
        apply_config(g, {"R_CSV": "result.csv"})
    log("System", f"Charge: {g.CHARGE}, Method: {g.CALC_TYPE}")
    if os.path.exists(g.R_CSV):
        log("Info", f"{g.R_CSV} will be overwritten")
    else:
        log("Info", f"{g.R_CSV} will be made")
    if "alpb" in g.CALC_TYPE.lower() and getattr(g, 'TBLITE_METHOD', '') == "hybrid":
        if not getattr(g, 'OPT_OPTPOINTS_AGAIN_ON', False):
            log("Info", "Hybrid + ALPB mode detected: Forcing OPT_OPTPOINTS_AGAIN_ON=True to re-optimize geometries on the GFN2-xTB PES.")
            g.OPT_OPTPOINTS_AGAIN_ON = True

    initial_path_method = str(getattr(g, 'INIT_PATH_METHOD', 'DMF')).upper()
    refine_input_applicable = (
        bool(getattr(g, 'INIT_PATH_SEARCH_ON', True))
        and initial_path_method in {"DMF", "NEB", "CAT"}
    )
    if not refine_input_applicable:
        g.REFINE_INPUT_ON = False
    if g.INIT_PATH_SEARCH_ON and initial_path_method == "CAT":
        if getattr(g, "IRC_CHAIN", None):
            if g.REFINE_INPUT_ON:
                raise ValueError("Disable structure optimization for IRC trajectories.")
            if os.path.basename(g.R_CSV) in {"stationary_points.csv", "stationary_points_refined.csv", "concat_mapping.csv"}:
                raise ValueError("Select a result CSV name distinct from IRC outputs.")
            g.INIT_RECALC_MODE_ON = True
        if g.PICK_OPTPOINTS_ON or g.OPT_OPTPOINTS_AGAIN_ON or g.TSOPT_ON or g.IRC_ON:
            log("Info", "CAT: disabling inapplicable optpoints, TSopt and IRC settings.")
        g.PICK_OPTPOINTS_ON = False
        g.OPT_OPTPOINTS_AGAIN_ON = False
        g.TSOPT_ON = False
        g.IRC_ON = False

    if g.CALC_TYPE == "so3lr-tauri":
        if not g.PRESERVE_CSV_ON and (g.REFINE_ENERGY_ON or g.SCAN_MF_ON or g.CROSS_BACKEND_MODELS):
            sys.exit("abort: Tauri worker does not support inline DFT refinement, MF-SCAN or cross-backend evaluation in Phase 1/2")
    if g.CALC_TYPE == "hyff-mol-pro" and not g.PRESERVE_CSV_ON:
        if g.REFINE_ENERGY_ON or g.SCAN_MF_ON or g.CROSS_BACKEND_MODELS:
            sys.exit("abort: use the independent HyFF worker and deferred DFT or a separate evaluation")
        g.ALPB_SOLVENT = "None"
    if g.CALC_TYPE == "upet-omol" and not g.PRESERVE_CSV_ON:
        if g.CHARGE != 0 or g.MULT != 1 or g.UPET_SIZE not in {"s", "l"}:
            sys.exit("abort: PET-OMol Primary requires neutral singlet and size s/l")
        if g.REFINE_ENERGY_ON or g.SCAN_MF_ON or g.CROSS_BACKEND_MODELS:
            sys.exit("abort: UPET Primary does not support inline DFT, MF-SCAN or cross-backend evaluation yet")
    validate_runtime_inputs()

    save_config(config_to_dict(g), "resolved_config.json")
    log("System", "--- Global Configuration Dump ---")
    for key in dir(g):
        if key.isupper() and not key.startswith("_"):
            val = getattr(g, key)
            log("Config", f"{key} = {val}")
    log("System", "---------------------------------")

    with measure(".", g.CALC_TYPE):
        run_calculations()
    t_total = timepfc() - t_total_start
    txt = f"* Total_Time            | {t_total:>12.2f} s  *\n"
    write_line(g.TIME_LOG_NAME, txt)
    log("Time", f"* Total_Time | {t_total:>12.2f} s *")
    log("System", f"Finished at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")



def run_calculations():
    # Canonicalize non-path single-input workflows once at the Core boundary.
    # Validation above intentionally runs against the original user-supplied file;
    # downstream routines can continue to rely on ASE ULM trajectory semantics.
    if not getattr(g, 'INIT_PATH_SEARCH_ON', True):
        try:
            g.I_TRAJ = normalize_single_input_to_traj(g.I_TRAJ)
        except Exception as exc:
            log("Fail", f"Could not normalize single-input structure file: {exc}")
            sys.exit("abort: single-input normalization failed")
    
    # == Main Execution Flow ==
    if getattr(g, 'INIT_PATH_SEARCH_ON', True):
        # Branch for Batch Processing Route (CAT mode)
        if getattr(g, 'INIT_PATH_METHOD', '') == 'CAT':
            concat_files = getattr(g, 'CONCAT_FILES', [])
            chain = getattr(g, "IRC_CHAIN", None)
            if chain:
                from irc_chain import write_chain, report_chain, report_refined
                with stage("IRC stitching"):
                    plan = write_chain([read(path, index=":") for path in concat_files],
                                       chain, g.CHARGE, g.MULT)
            else:
                generate_path_concat(concat_files, output_traj="init_path.traj")
            g.I_TRAJ = "init_path.traj"
            with stage("CAT energy"):
                write_cat_initial_energies(g.I_TRAJ, g.R_CSV)
            process_batch_frames()
            if chain:
                with stage("IRC diagrams"):
                    table = pd.read_csv(g.R_CSV)
                    report_chain(plan, table, g.CALC_TYPE, g.SAVE_FIG_ON)
                    if g.REFINE_ENERGY_ON:
                        report_refined(plan, table, g.REFINE_CALC_TYPE, g.SAVE_FIG_ON)
        # Standard Route (Path Generation -> Peak Extraction -> TS/IRC)
        else:
            run_initial_path_search()
            g.I_TRAJ = "init_path.traj" # ignores args.input, unified output
            with stage("input energy"):
                write_energies(g.I_TRAJ, g.R_CSV)
            process_local_maxima()
            
    elif not getattr(g, 'PRESERVE_CSV_ON', False):
        if getattr(g, 'INIT_RECALC_MODE_ON', False) or g.CALC_TYPE in {"so3lr-tauri", "upet-omol", "hyff-mol-pro"}:
            #Ignore the file's energy, strictly recalculate
            with stage("input energy"):
                write_energies(g.I_TRAJ, g.R_CSV, energy_recalc=True)
        else:
            with stage("input energy"):
                write_energies(g.I_TRAJ, g.R_CSV)
        process_local_maxima()
    
    # Finish the Primary workflow before any optional secondary MLIP is loaded.
    finalize_run()
    if g.CALC_TYPE == "so3lr-tauri" and getattr(g, "TAURI_EXPORT_AUX", True) and not g.PRESERVE_CSV_ON:
        try:
            from tauri_aux import export_tauri_aux
            with stage("Tauri observables"):
                export_tauri_aux()
        except Exception as exc:
            log("Warn", f"Tauri auxiliary export failed: {type(exc).__name__}: {exc}")
    if getattr(g, "CROSS_BACKEND_MODELS", []):
        try:
            from cross_backend import compare_primary_with_pet

            with stage("cross-backend"):
                compare_primary_with_pet(g)
        except Exception as exc:
            # A secondary evaluator must never overturn the Primary result.
            log("Warn", f"Optional PET-OMol Delta E comparison skipped: {type(exc).__name__}: {exc}")


if __name__ == '__main__':
    main()
