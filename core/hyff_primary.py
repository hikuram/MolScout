"""HyFF-Mol-Pro v1.5 for isolated molecules, using native FP32 inference."""
from functools import lru_cache
from threading import RLock

import numpy as np
from ase.calculators.calculator import Calculator, all_changes

import default_config as g

MODEL = "mol-pro"
WEIGHTS_SHA256 = "ff790d86792a3dadc64c103ebbe752a1555f0693154119e39ffb0f717bf58d50"


@lru_cache(maxsize=1)
def _engine(device):
    # Share only the eager model. All images keep separate ASE result caches.
    import hyff
    import torch

    if device not in {"cpu", "cuda"}:
        raise ValueError("HyFF DEVICE must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("HyFF requested CUDA, but no CUDA device is available")
    torch.set_float32_matmul_precision("highest")
    model = hyff.load(MODEL, device=device)
    if model.sha256 != WEIGHTS_SHA256:
        raise ValueError("Unexpected HyFF-Mol-Pro v1.5 checkpoint")
    return model, RLock()


def _validate(atoms):
    if np.any(atoms.pbc):
        raise ValueError("HyFF-Mol-Pro in MolScout supports isolated molecules only")
    if not len(atoms) or np.any((atoms.numbers < 1) | (atoms.numbers > 83)):
        raise ValueError("HyFF-Mol-Pro requires elements H through Bi (Z=1..83)")


class HyFFPrimaryCalculator(Calculator):
    implemented_properties = ["energy", "free_energy", "forces"]

    def __init__(self, model, lock, charge, mult):
        super().__init__()
        self.model, self.lock = model, lock
        self.charge, self.mult = charge, mult

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        _validate(self.atoms)
        # Job settings override any electronic state left in a source trajectory.
        with self.lock:
            energy, forces = self.model.energy_forces(
                self.atoms.positions, self.atoms.numbers, cell=None,
                charge=self.charge, multiplicity=self.mult)
            forces = np.array(forces, dtype=float, copy=True)
        if (forces.shape != (len(self.atoms), 3) or not np.isfinite(energy)
                or not np.isfinite(forces).all()):
            raise ValueError("Invalid HyFF-Mol-Pro energy or forces")
        self.results = {"energy": float(energy), "free_energy": float(energy), "forces": forces}


def make_hyff_calculator(atoms):
    _validate(atoms)
    atoms.info.update(charge=g.CHARGE, spin=g.MULT, multiplicity=g.MULT, spin_multiplicity=g.MULT)
    return HyFFPrimaryCalculator(*_engine(str(g.DEVICE)), g.CHARGE, g.MULT)
