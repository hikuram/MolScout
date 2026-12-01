# Workflow Details: MolScout

[日本語](ja/02_workflow_details.md)

MolScout controls reaction-path generation and follow-up molecular analysis through explicit workflow flags. The application wrapper sets those flags for each job, and `core/molscout.py` runs the selected stages.

## 1. Initial path search

The initial-path stage is mainly controlled by `INIT_PATH_SEARCH_ON` and `INIT_PATH_METHOD`.

- `DMF` generates an initial path from reactant/product structures through FB-ENM interpolation and DirectMaxFlux optimization.
- `NEB` uses ASE NEB and writes the final path and optimization history.
- `SCAN` performs constrained optimization along a specified bond, angle, or dihedral coordinate.
- `CAT` concatenates user-provided trajectories or coordinate files for batch-oriented processing.

SCAN can optionally enable `MF-SCAN` (`SCAN_MF_ON`). In this mode every SCAN point is first relaxed with the selected OrbMol guide; optional ALPB correction can be enabled for the guide as `orbmol+alpb`. At DFT anchor steps, the MLIP-relaxed structure is immediately re-optimized with the primary `pyscf` level, and that DFT geometry becomes the starting geometry for the next SCAN point. `SCAN_MF_INTERVAL` controls intermediate anchors while the first and last SCAN points are always anchors. The canonical `init_path.traj` / `init_path.xyz` contain only DFT anchor structures; the full mixed-fidelity execution history is written to `mfscan_trace.csv`.

The generated path is written as `init_path.traj`, converted to coordinate files where needed, and summarized in the result CSV.

## 2. Peak extraction

After a path is available, MolScout evaluates the energy profile and extracts local maxima as transition-state candidates. Endpoints and selected frames are also retained for optional optimization, vibrational analysis, and plotting.

## 3. TS optimization and IRC

When enabled, transition-state optimization is performed with Sella-based routines. The workflow includes safeguards for coordinate-system issues in highly symmetric or nearly linear structures and can fall back to Cartesian coordinates when internal-coordinate setup is unreliable.

When `INIT_PATH_SEARCH_ON=False` and the input contains exactly one structure, `TSOPT_ON=True` runs Sella directly on that structure. A converged result is saved as `lmax_0_tsopt.xyz` and a one-frame `optpoints/optpoints.traj` with `optpoints/result_optpoints.csv` (original frame ID 0), even if `PICK_OPTPOINTS_ON=False`. The original input/result CSV are retained separately. `OPT_OPTPOINTS_AGAIN_ON` is not applied to a direct TS, and VIB/refinement use its optimized coordinates. IRC is run only if enabled and the TS optimization succeeds. A nonconverged TS is not written as a successful TS artifact; the optimization trajectory and `*_tsopt_unconverged.xyz` remain available for inspection. Two endpoints alone still do not define an internal TS candidate.

IRC calculations use the `AdaptiveIRC` extension. Step sizes are adjusted dynamically, and rollback is used when convergence failures indicate that the path has become unstable.

## 4. Vibrational analysis and thermochemistry

Vibrational analysis calculates thermal corrections and free-energy terms for selected structures. The existing 40 cm⁻¹ imaginary-frequency threshold is used as a numerical screening convention: a requested TS must have exactly one significant imaginary mode (>40 cm⁻¹ in magnitude), and a requested minimum must have none. Other counts invalidate thermochemical corrections (including HL//LL Gibbs energy), but the raw vibrational outputs and electronic-energy refinement remain available. Small imaginary modes are logged as warnings and treated as noise candidates using the existing positive-magnitude and mode-selection procedure. A single negative mode alone is not proof of correct TS connectivity. CAT keeps automatic classification for unoptimized frames, while structures subjected to minimum optimization are analyzed as expected minima. CAT never extracts optpoints or runs TSopt/IRC.

The thermochemistry temperature and related options can be overridden per app job without editing `core/default_config.py`.

## 5. Energy refinement and export

Optional refinement stages can evaluate selected structures with higher-level settings. PySCF-based runs can export molecular orbital information, Mulliken charges, dipole moments, JSON summaries, and Molden files when the selected backend supports them.

## 6. Finalization

At the end of a run, MolScout updates the result CSV, writes log and timing information, records suggested follow-up inspections, and generates figures when enabled. One-frame series have no reactant reference, so relative-to-reactant energy columns are blank; valid absolute values are plotted as markers. The app validates the expected output files before marking a queued job as complete. Inspect optimization and vibration warnings: a completed job is not proof of a valid saddle point.
