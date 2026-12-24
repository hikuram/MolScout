# MolScout

> **Phase 6** · [HyFF-Mol-Pro worker, reaction paths and PET-OMol state checks (Japanese)](docs/11_hyff_pet.ja.md). Build the new HyFF worker before selecting `hyff-mol-pro`.

> **Phases 4.4, 4.5 and 5.1** · [IRC stitching and performance guide (Japanese)](docs/10_irc_performance.ja.md). Preview IRC junctions in CAT, preserve TS frames during thinning, export multistep energy diagrams and inspect uncached force counts and stage timings in Results. Chemiscope supports short and numbered legends.

> **Phase 4.1–4.3** · [Follow-up guide (Japanese)](docs/09_followup.ja.md). Paste XYZ into Submit, inspect IRC endpoint RMSDs in Results, or use Follow-up in Results and Chemiscope to queue a calculation or edit inherited settings in Submit. Select a row in Frame properties to reuse a specific frame. Rebuild the app and worker images together.

> **Experimental Phase 3.4-3.5:** [Artifact evaluation and same-job DFT refinement](docs/08_worker_phase3_4_5.ja.md). Update the application, dispatcher and worker images together.
>
> **Phase 3.1-3.3:** [Independent MLIP worker setup and migration](docs/07_worker_phase3_1_3.md). Default: Tauri-L. Read this before using the older installation instructions below. [Phase 1/2 notes](docs/06_worker_phase1_2.ja.md).

[日本語](README.ja.md)

Current application version: **v0.4.7**
Repository: <https://github.com/hikuram/MolScout/>

MolScout is a Python toolkit for automating reaction-path searches and follow-up molecular calculations. It treats initial-path generation, transition-state optimization, intrinsic reaction coordinate calculations, vibrational analysis, thermochemical evaluation, and optional high-level energy refinement as a connected workflow.

This repository is centered on a Streamlit application for shared execution and the `core/` directory containing the scientific workflow. The earlier standalone workflow variants have been consolidated; workflow-stage selection is controlled by the application wrapper and `core/default_config.py`.

## Key features

- Initial-path generation with DMF, NEB, SCAN, or concatenated trajectories
- Multi-fidelity SCAN (MF-SCAN) with OrbMol/optional-ALPB guide steps and periodic PySCF DFT anchors
- Transition-state optimization and adaptive IRC calculations with ASE / Sella
- Vibrational analysis and thermochemical evaluation with handling for low-frequency and numerical artifacts
- Calculator backends for OrbMol, xTB/ALPB delta correction, PySCF, and gpu4pyscf-assisted calculations
- File-based result handoff through `.traj`, `.xyz`, `.csv`, logs, figures, and related outputs
- A Streamlit queue designed for shared workstations or remote servers
- JSON-based submission for reusable or advanced configurations without rebuilding settings in the GUI
- Multi-job Chemiscope comparison with role-based companion CSV loading, common SCAN axes, compact series labels, and shareable selection URLs
- Cross-session artifact search and filesystem consistency diagnostics through a PostgreSQL artifact catalog

## Repository layout

```text
MolScout/
|-- app/                 # Streamlit UI, queue, session, and archive components
|-- core/                # Scientific workflow modules and sample inputs
|-- docs/                # Architecture, workflow, backend, and environment notes
|-- scripts/             # Metadata migration and artifact-catalog utilities
|-- requirements.txt     # Python dependencies for non-Docker environments
`-- Dockerfile           # Recommended environment definition
```

## Installation

For routine use, the provided Dockerfile is recommended. The calculation environment includes packages that depend on CUDA, compiled libraries, and optimizer backends. Using the Docker image reduces differences between the application and command-line workflows.

Build the image from the repository root:

```bash
docker build -t molscout .
```

Run an interactive container with GPU access:

```bash
docker run --gpus all -it --rm -p 8501:8501 molscout
```

Launch the default English Streamlit app inside the container:

```bash
streamlit run /opt/MolScout/app/streamlit_app.py --server.address 0.0.0.0
```

To launch the Japanese-assisted UI instead:

```bash
streamlit run /opt/MolScout/app/streamlit_app_ja.py --server.address 0.0.0.0
```

Direct setup with pip is also possible for development or lightweight checks, but backend behavior can depend on the platform.

```bash
pip install -r requirements.txt
```

MolScout v0.4.5 requires Sella >= 2.6.0. Pre-2.6 Sella releases are not supported by the current AdaptiveIRC integration.

## v0.4.7: Configuration and connection maintenance

- Honor `PYTORCH_GPU_MEMORY_FRACTION` for optional Skala CUDA calculations. `None` disables the cap; the default remains 0.50.
- Reuse PostgreSQL connections through a small per-process pool (min 1, max 4) without changing commit/rollback boundaries.
- No changes to GPU4PySCF/Dockerfile. The existing `gpu4pyscf-libxc-cuda13x==0.8.1` pin remains.

## v0.4.6: Optional PET-OMol Delta E cross-check

**Submit > 6. Extra Workflow Options** (and Concatenation > 5) can now run
a single optional PET-OMol-S **or** PET-OMol-L single-point evaluation on
an existing Primary OrbMol Delta E series. The radio selection defaults to **None**.
The source can be the Primary path, optpoints, or **both**. The new
`cross_backend.csv` identifies each series and uses its own Delta E baseline;
original Primary result files remain unchanged.
The integration pins UPET 0.3.1 and PET-OMol checkpoints v1.0.0, supports FP32
(highest) / FP64 and needs an image rebuild to install models.
[Details and limitations](docs/05_cross_backend_pet_omol.md).

## Reference environment

The v0.4.6 compatibility target uses the following package versions. Re-run full backend verification after rebuilding the production image.

| package | version |
|---|---|
| ase | 3.29.0 |
| streamlit | 1.60.0 |
| pydmf | 1.2.2 |
| sella | 2.6.0 |
| orb-models | 0.7.0 |
| pyscf | 2.14.0 |
| tblite | 0.7.0 |
| torch | 2.13.0a0+9186a08b2c.nv26.7.59513937 |
| gpu4pyscf | 1.9.0 |
| cupy | 13.6.0 |
| cupytensor | 2.3.1 |

### gpu4pyscf v1.9.0 population analysis

By default, PySCF refinement exports the original `mulliken_pop` and
`mulliken_charge` JSON fields **unchanged in definition** (meta-Lowdin
populations from the old `analyze()` behavior). It additionally runs
`mf.mulliken_pop()` **before** the GPU-to-CPU conversion and saves the true
Mulliken values as `mulliken_raw_pop` and `mulliken_raw_charge`.
Charge sums and residuals are included for diagnostics. The existing Molden
file is still written through the CPU converter.

Optional GPU4PySCF v1.9.0 MBIS and Hirshfeld atom-resolved multipoles are
intentionally disabled by default (potentially large GPU memory cost; Hirshfeld
also solves neutral-atom SCF calculations). Enable them in an **advanced JSON
configuration** for selected refinement jobs:

```json
{
  "POPULATION_ANALYSES": ["mulliken", "mbis", "hirshfeld"],
  "POPULATION_GRID_LEVEL": 5,
  "POPULATION_HIRSHFELD_XC": "PBE"
}
```

The optional results are saved as `mbis_charge` / `hirshfeld_charge` and
`*_dipoles`, `*_quadrupoles`, `*_octupoles`, `*_r2_moment`, `*_r3_moment`,
`*_r4_moment`. These atom-centered multipoles are not molecular dipole
moments. MolScout skips MBIS/Hirshfeld for ECP/pseudopotential and ghost-atom systems
because upstream cautions against or rejects those combinations; `*_error`
in JSON explains when an analysis was skipped or failed. MBIS can be unstable
for diffuse negative charges. Do not assume charge partitions from different
methods are numerically interchangeable. The `POPULATION_HIRSHFELD_XC` setting
controls neutral reference-atom calculations, not the SCF functional;
MolScout's PBE default is deliberately cheaper than upstream's `wB97X-V`.

**Optional population-only fast export:** set `"POPULATION_FAST_EXPORT": true`
in the advanced JSON configuration. This avoids `mf.to_cpu()` for the whole
SCF object and omits legacy meta-Lowdin fields and the `.molden` file;
JSON retains the new `mulliken_raw_*` fields, molecular dipole and orbitals.
The default is `false`, preserving the old export contract. The upstream
Mulliken API still transfers the density/overlap matrices to CPU, so actual
speed gains must be benchmarked rather than assumed.

After rebuilding the GPU image, validate both conventional/fast modes:

```bash
python /opt/MolScout/scripts/check_gpu4pyscf_190.py --include-open-shell
python /opt/MolScout/scripts/check_gpu4pyscf_190.py --fast-export --outdir gpu190_fast
```

## Launching the Streamlit app

PostgreSQL and the Streamlit app can be started together with Compose:

```bash
podman compose up -d --build
```

After the initial verification, set `POSTGRES_PASSWORD` in `.env` and do not use the default password in the Compose file for production operation.

Management metadata for sessions, jobs, the queue, and application state is stored in PostgreSQL. Input structures, trajectories, calculation results, logs, generated archives, and other file payloads are stored under `data/` at the project root. Scientific defaults remain in `core/default_config.py`, and per-job overrides are applied by `app_core.workflow_runner`. The application does not rewrite source files under `core/`.

When launching directly from a local checkout, configure `PGHOST`, `PGDATABASE`, `PGUSER`, and `PGPASSWORD` and provide an accessible PostgreSQL instance.

### Cataloging existing artifacts

Artifact files remain under `data/`; only metadata needed for search is registered in the PostgreSQL `artifacts` table. Existing data can be indexed with the single-purpose script below.

```bash
podman compose exec molscout \
  python /opt/MolScout/scripts/index_artifacts.py --dry-run

podman compose exec molscout \
  python /opt/MolScout/scripts/index_artifacts.py
```

New jobs are indexed automatically during finalization. The Streamlit `Data` page provides cross-session search, manual rescanning, and diagnostics for missing files, unregistered files, and orphaned directories. Rescanning and diagnostics do not delete or move files.

### Submit presets and job IDs (Phase 6.3)

**Path / TS** defaults to Standard (formerly Lite). Steps reflect the submitted Path, TS Opt, IRC, Vib and Refine settings in that order. A hyphen marks a disabled step. For IRC alone, supply one optimized transition state.

| Preset | Steps |
| --- | --- |
| Path only | `I----` |
| Standard | `ITRV-` |
| Full | `ITRVE` |
| TS Opt | `-T---` |
| TS Opt + IRC | `-TR--` |
| IRC | `--R--` |
| Vib | `---V-` |
| Replot | `FIG` |

**CAT / Batch** shows Vib and Refine in the last two positions (e.g. `CATV-`). Standalone single-point evaluations use `SPC` and energy refinements use `ER`.

New jobs, including automatic cross-evaluations, share one sequence per session (`001`, `002`, …, `1000`). Existing IDs stay intact and numbering continues above the highest existing number. Deleted IDs stay reserved. Failed submissions can leave gaps.

## Running the core workflow directly

For command-line operation, the reactant/product workflow can be launched directly:

```bash
python core/molscout.py -d <dest_dir> -c <charge> -m orbmol -r reactant.xyz -p product.xyz
```

For stage-specific runs such as IRC-only, VIB-only, or figure refresh, using the Streamlit app or the application wrapper is recommended so workflow flags remain internally consistent.

```bash
PYTHONPATH=app:core python -m app_core.workflow_runner \
  --workflow "VIB workflow only" \
  --directory <dest_dir> \
  --charge <charge> \
  --method orbmol \
  --input input.traj \
  --vib
```

## Documentation

- `docs/01_architecture.md`: repository structure and data flow
- `docs/02_workflow_details.md`: behavior of individual workflow stages
- `docs/03_calculators.md`: calculator-backend notes
- `docs/04_environment.md`: installation policy and verified package versions
- `app/README.md`: detailed Streamlit application behavior and usage notes

For the GUI and Google Drive GPU runner, see [Colab setup, migration and checks](README_COLAB_BRIDGE.md) (Japanese).

Japanese versions are available under `docs/ja/`. The Colab example is available in English as `colab_notebook_example.ipynb` and in Japanese-assisted form as `colab_notebook_example_ja.ipynb`.

## License

This project is distributed under the GPL-3.0 license. See `LICENSE` for details.

## Acknowledgments

Parts of the workflow design were informed by ColabReaction and redox_benchmark. For third-party projects and dependencies used in production calculations, review their licenses and citation requirements.
