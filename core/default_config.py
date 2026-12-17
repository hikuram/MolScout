# Workflow flags
INIT_PATH_METHOD: str = "DMF" # Options: "DMF", "NEB", "SCAN"
INIT_PATH_SEARCH_ON: bool = True
INIT_RECALC_MODE_ON: bool = False
REFINE_INPUT_ON: bool = True
USE_SELLA_IN_OPT: bool = False
TSOPT_ON: bool = True
IRC_ON: bool = True
IRC_FROM_TS: bool = False  # Explicitly accept one optimized TS without TSOPT.
PICK_OPTPOINTS_ON: bool = True
OPT_OPTPOINTS_AGAIN_ON: bool = False
VIB_ON: bool = True
REFINE_ENERGY_ON: bool = False
OTHER_JOBS_EXAMPLE_ON: bool = False
CALC_RMSD_ON: bool = True
WRITE_SUGGESTIONS_ON: bool = True
SUGGESTIONS: list = []
SAVE_FIG_ON: bool = True
PRESERVE_CSV_ON: bool = False
CURRENT_DIR: str = "."
TIME_LOG_NAME: str = "timing.log"

# Calculation settings
CALC_TYPE: str = "so3lr-tauri" # "orbmol", "orbmol+alpb", "upet-omol", "hyff-mol-pro", "pyscf", "pyscf_high"
REFINE_CALC_TYPE: str = "pyscf_high"
DEVICE: str = "cuda" # "cuda" or "cpu"

# Fraction of total CUDA memory available to PyTorch after the CUDA Skala
# backend is selected. The limit is applied once, immediately before
# skala.gpu4pyscf.SkalaKS is imported and constructed.
# It does not currently limit OrbMol, gpu4pyscf, or CuPy allocations.
# Set to None to disable. Valid range: 0 < value <= 1.
PYTORCH_GPU_MEMORY_FRACTION: float | None = 0.50

# Single-point electronic-structure exports (the existing meta-Lowdin fields
# and Molden file are retained for backward compatibility).
# Optional MBIS/Hirshfeld are GPU4PySCF >= 1.9.0 features, potentially costly
# in GPU memory; enable only for selected refinement jobs.
POPULATION_ANALYSES: list[str] = ["mulliken"]  # "mulliken", "mbis", "hirshfeld"
POPULATION_GRID_LEVEL: int = 5                 # Used for MBIS / Hirshfeld only
POPULATION_HIRSHFELD_XC: str = "PBE"           # Neutral-atom reference density
# True: JSON only, no whole-SCF to_cpu(), legacy meta-Lowdin, or Molden file.
# False (default): original export contract remains intact.
POPULATION_FAST_EXPORT: bool = False

# Optional secondary MLIP single-point check of an existing Primary Delta E
# series (never part of Primary path search/optimization).  Empty = disabled.
CROSS_BACKEND_MODELS: list[str] = []  # "pet-omol-s", "pet-omol-l"
CROSS_BACKEND_PRECISION: str = "float32"  # "float32" or "float64"
CROSS_BACKEND_SOURCE: str = "auto"  # "auto" (optpoints preferred), "optpoints", "initial_path", "both"

# SO3LR Tauri (explicit release for reproducibility).
TAURI_SIZE: str = "l"
TAURI_RELEASE: str = "2606"
TAURI_LR_CUTOFF: float = 100.0
TAURI_EXPORT_AUX: bool = True

# UPET Primary (neutral singlet only; pinned PET-OMol checkpoints)
UPET_SIZE: str = "s"

# OrbMol settings
ORBMOL_VERSION: str = "v2" # "v1", "v2"

# TBLite settings for MLIP + xTB solvation-delta correction
# Set to "hybrid" to use GFN1-xTB during DMF and GFN2-xTB for everything else.
TBLITE_METHOD: str = "hybrid" # "hybrid", "GFN1-xTB", "GFN2-xTB"
TBLITE_ACCURACY: float = 0.02
ALPB_SOLVENT: str = "water"

# Model settings
MULT: int = 1
THERMO_TEMPERATURE: float = 298.15
THERMO_ATOMOSPHERE: float = 101325.0
# Optional diagnostic columns written during vibrational analysis.
# Supported values: "energy_LL_vib [kcal/mol]", "thermal_corr_G [kcal/mol]"
THERMO_EXTRA_CSV_COLUMNS: list = []

# Module-specific settings
# -DMF
NMOVE: int = 40
UPDATE_TEVAL: bool = False
DMF_CONVERGENCE: str = "tight"
# NEB Settings
NEB_IMAGES: int = 10
NEB_SPRING_CONSTANT: float = 0.1
NEB_CLIMB: bool = True
# SCAN (Elongation/Torsion) Settings
SCAN_TYPE: str = "bond"  # Options: "bond", "angle", "dihedral"
SCAN_INDICES: list = [0, 1]  # Atom indices (0-indexed). e.g., [0, 1] for bond, [0, 1, 2, 3] for dihedral
SCAN_START_VAL: float = None # If None, the initial value of the reactant geometry is used
SCAN_END_VAL: float = 2.0    # Target value (Angstrom for bond, degree for angle/dihedral)
SCAN_STEPS: int = 10
# Multi-fidelity SCAN: OrbMol or OrbMol+ALPB guide optimization at every SCAN point,
# followed by PySCF optimization at periodic anchor points.
SCAN_MF_ON: bool = False
SCAN_MF_INTERVAL: int = 2
SCAN_MF_MLIP_CALC_TYPE: str = "orbmol"
SCAN_MF_TRACE_NAME: str = "mfscan_trace.csv"
# -Sella
SELLA_INTERNAL_AUTO: bool = True
SELLA_INTERNAL: bool = True
SELLA_INTERNAL_MIN_ATOMS: int = 16
IRC_DX_INIT: float = 0.06
IRC_DX_MAX: float = 0.12
IRC_DX_MIN: float = 0.02
# -Sella & ASE Optimization
OPT_FMAX: float = 0.01     # Convergence criterion for standard optimization
TSOPT_FMAX: float = 4e-4   # Convergence criterion for TS optimization
FIXED_ATOMS: list = []     # Fixed atoms constraints (list of integer indices, e.g., [0, 1, 2])

# Physical constants
EV_TO_KCAL_MOL: float = 23.0605
EV_TO_HARTREE: float = 1 / 27.2114  # approx. 0.0367493

def as_dict() -> dict[str, object]:
    """Return all public uppercase configuration values."""
    return {
        key: value
        for key, value in globals().items()
        if key.isupper() and not key.startswith("_")
    }
