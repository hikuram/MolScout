# Experimental Phase 3.1-3.3: independent MLIP workers

This document supersedes the installation and routing sections of `06_worker_phase1_2.ja.md`. The Phase 1/2 file-format and Tauri auxiliary-output notes still apply.

## Scope and routing

| Job | Execution environment |
| --- | --- |
| Pure OrbMol v1/v2, including ALPB | Independent `molscout-orbmol:local` container |
| SO3LR Tauri S/M/L | Independent `molscout-tauri:local` container |
| Pure PET-OMol S/L | Independent `molscout-upet:local` container |
| Standalone PySCF/GPU4PySCF and figure refresh | Short-lived child process in the main application container |
| Existing OrbMol + inline DFT refinement, MF-SCAN, or legacy PET cross-backend evaluation | Legacy compatibility container |

The main Dockerfile, including the NGC base tag and GPU4PySCF build settings, is unchanged. It still contains the older MLIP dependencies for the legacy compatibility route. Removing them is deferred until the coupled workflows are split across execution environments. No automatic cross-container refinement or cross-backend evaluation is introduced here. DPA4 is not included.

The two new MLIP images are based on Python 3.12 slim Bookworm with official PyTorch CUDA wheels (default torch 2.12.0/cu130), rather than NGC. They share a common Docker build stage but install their own model libraries. This is a candidate lighter configuration, not a measured image-size or performance guarantee. Native build dependencies are retained for cyipopt and related tools. The Tauri base and upstream uv lock are preserved; the build-time signature assertion is replaced with signature logging.

PET-OMol Primary uses the existing pinned S/L v1.0.0 checkpoints and conservative force evaluation with FP64. Charge/spin conditioning for these particular checkpoints has not been validated; Primary is therefore explicitly limited to neutral singlets in vacuum. Unsupported ALPB, inline refinement, MF-SCAN and cross-backend settings are rejected rather than silently ignored. Per-image ASE calculators retain independent result caches while sharing one model calculator within a job process. Existing legacy PET single-point comparison is not changed.

## Job contract and UI

The execution request is version 2 and has explicit worker routing. Version 1 requests remain readable using their old legacy/Tauri routing. The same job directory, input snapshots, queue and output artifacts remain in use. All app-managed calculations run serially through the existing queue. A main-environment calculation is a child process group, not a GPU calculation inside the Streamlit process. The dispatcher does not execute main requests. GPU memory must be checked on the real host; manual commands and unrelated external GPU jobs do not participate in queue exclusion.

In Submit, select the main Method and its variant as before. For regular reactant/product path jobs, use Additional Primary methods to generate independent jobs from the same submitted inputs and workflow. The primary method can use OrbMol ALPB; additional methods are vacuum calculations. If you want a physically matched cross-method comparison, use the same environment/solvent assumptions. Cross-backend and inline DFT refinement cannot be combined with this multiple-Primary submission yet. Concatenation and JSON submission support each individual method; multi-Primary submission is a GUI convenience. Default remains Tauri-L. Tauri auxiliary outputs remain available.

The job list displays Method (including model variant) and a compact planned workflow, e.g. `ITRV-`, `-TR--`, or `I----`. I = initial path, T = TS optimization, R = IRC, V = vibration/thermochemistry, E = energy refinement. A dash denotes an unselected step, not a failed step. CAT and FIG have special labels. Existing jobs without stored step flags retain their old workflow label.

## Migration and build

1. Finish/cancel active jobs and empty the pending queue before upgrading. Back up the existing data and PostgreSQL volume. Keep the same Compose project name, data directory and database configuration. Do not use `down -v`.
2. Preserve the working old image(s), for example `docker tag molscout-legacy:local molscout-legacy:phase12-tested` and `docker tag molscout-tauri:local molscout-tauri:phase12-tested`. Record the tested Tauri commit (`docker run --rm --entrypoint cat molscout-tauri:phase12-tested /opt/so3lr-revision.txt`). Set `SO3LR_REF` to that commit before rebuilding; set `ORBMOL_REF` to a verified commit when available. The defaults still follow main branches. Keep your tested GPU4PySCF build/cache settings.
3. Replace the source files with this version, retaining the existing persistent data. Rebuild all worker images because they contain the updated job contract.

```sh
mkdir -p data
export MOLSCOUT_HOST_DATA_DIR="$(realpath ./data)"
docker compose --progress plain --profile worker-images build tauri-worker orbmol-worker upet-worker
```

Override `ORBMOL_TORCH_VERSION`, `ORBMOL_TORCH_INDEX`, `UPET_TORCH_VERSION`, or `UPET_TORCH_INDEX` only when required by the corresponding upstream environment. Model downloads require network access during build; runtime workers are isolated from the network. No weights are shipped in the source ZIP. Model licenses apply independently; Tauri noncommercial restrictions still apply.

## Device smoke tests before starting the app

Run when no other GPU job is active. For each command, check finite energy and forces, and inspect the finite-difference force diagnostic. These smoke tests do not establish chemical accuracy or TS reliability.

```sh
docker run --rm --gpus all --network none --entrypoint python3 molscout-orbmol:local /opt/MolScout/scripts/check_mlip_worker.py --method orbmol --variant v2
docker run --rm --gpus all --network none --entrypoint python3 molscout-orbmol:local /opt/MolScout/scripts/check_mlip_worker.py --method orbmol --variant v1
docker run --rm --gpus all --network none --entrypoint python3 molscout-orbmol:local /opt/MolScout/scripts/check_mlip_worker.py --method orbmol --variant v2 --alpb water
docker run --rm --gpus all --network none --entrypoint python3 molscout-upet:local /opt/MolScout/scripts/check_mlip_worker.py --method upet-omol --variant s
docker run --rm --gpus all --network none --entrypoint python3 molscout-upet:local /opt/MolScout/scripts/check_mlip_worker.py --method upet-omol --variant l
docker run --rm --gpus all --network none --entrypoint python3 molscout-tauri:local /opt/MolScout/scripts/check_tauri.py --sizes l
```

Start the services (do not start the build-only worker services):

```sh
docker compose up -d --build molscout dispatcher postgres
```

Verify the existing GPU4PySCF environment while the queue is idle:

```sh
docker compose exec -T molscout python3 /opt/MolScout/scripts/check_gpu4pyscf_190.py --outdir /tmp/gpu_smoke --include-open-shell
```

Then submit a small neutral-singlet vacuum reaction with OrbMol and Tauri selected together. Check that two different jobs and output directories are created, and that the Method and Workflow columns match each configuration. Test an UPET path separately. Follow with a standalone PySCF job. Repeat with cancellation of an active MLIP worker and cancellation of a main-environment DFT job. Check that each process/container stops before the next job starts and GPU memory returns close to the idle baseline:

```sh
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv -l 1
```

Also test one known legacy OrbMol + DFT refinement or PET comparison job before retiring the previous installation. Check E/F, optimized geometry, IRC connectivity, frequencies and relative energies against the tested Phase 2 environment, not just the completed status. No Docker daemon, physical GPU or interactive Streamlit browser test was available in the development environment for this change. The lightweight worker builds and actual runtime compatibility remain to be confirmed.

## Next steps

Phase 3.4: replace the legacy cross-backend route with independent single-point child jobs using exact primary-frame identities and per-method relative-energy reference points. Phase 3.5: chain main-environment DFT refinement and MLIP results with explicit GPU handoff. Only after that, remove unused MLIP dependencies from the main image. DPA4 remains a later independent worker.
