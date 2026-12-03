"""PET-OMol Primary calculator for serial ASE path optimizers.

Keep one large UPET model per process, but give each ASE image its own result
cache. This avoids loading dozens of copies during DMF/NEB and avoids sharing
an ASE Calculator instance between distinct NEB images. Conservative forces
are evaluated on the same electronic state and geometry as the energy.
"""
from functools import lru_cache
from threading import RLock

import numpy as np
from ase.calculators.calculator import Calculator, all_changes

import default_config as g


@lru_cache(maxsize=1)
def _engine(size, device):
    from cross_backend import _default_calculator_factory
    return _default_calculator_factory(f'pet-omol-{size}', 'float64', device), RLock()


class UPETPrimaryCalculator(Calculator):
    implemented_properties = ['energy', 'forces']

    def __init__(self, engine, lock):
        super().__init__()
        self._engine = engine
        self._lock = lock

    def calculate(self, atoms=None, properties=('energy', 'forces'), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        probe = self.atoms.copy()
        probe.info.update(charge=0, spin=1, spin_multiplicity=1, multiplicity=1)
        # Do not apply ASE constraints here: the caller applies them to the
        # raw potential energy and forces. Always copy outputs out of the
        # shared model's mutable results cache while holding its lock.
        with self._lock:
            energy = float(self._engine.get_property('energy', probe))
            forces = np.array(self._engine.get_property('forces', probe), dtype=float, copy=True)
        if not np.isfinite(energy) or forces.shape != (len(probe), 3) or not np.all(np.isfinite(forces)):
            raise ValueError('Nonfinite or invalid PET-OMol energy/forces')
        self.results = {'energy': energy, 'forces': forces}


def make_upet_calculator(atoms):
    size = str(getattr(g, 'UPET_SIZE', 's'))
    if size not in {'s', 'l'}:
        raise ValueError('UPET_SIZE must be s or l')
    if g.CHARGE != 0 or g.MULT != 1:
        raise ValueError('PET-OMol Primary is currently restricted to neutral singlets')
    if np.any(atoms.pbc):
        raise ValueError('PET-OMol Primary currently supports isolated molecules only')
    atoms.info.update(charge=0, spin=1, spin_multiplicity=1, multiplicity=1)
    return UPETPrimaryCalculator(*_engine(size, str(g.DEVICE)))
