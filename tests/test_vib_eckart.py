"""Pure-CPU tests for Eckart projection, gradient diagnostics, and MolScout vib_img integration.

Runnable with either:
    pytest tests/test_vib_eckart.py
    python3 -m unittest discover -s tests -p "test_vib_eckart.py" -v
"""
from __future__ import annotations

import ast
import os
import sys
import tempfile
import unittest
from contextlib import chdir, contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.constants as const
from ase import Atoms, units
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms
from ase.thermochemistry import (
    HarmonicThermo, IdealGasThermo, MSRRHOThermo, QuasiHarmonicThermo,
)
from ase.vibrations import Vibrations

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))

import vib_eckart as ve
from run_metrics import stage

_SQRT_EIG_TO_EV = float(const.hbar * 1.0e10 / np.sqrt(const.e * const.u))
_INVCM_EV = float(const.h * const.c * 100.0 / const.e)


def _cm1_to_eig(freq_cm1: float, *, imaginary: bool = False) -> float:
    e_ev = freq_cm1 * _INVCM_EV
    lam = (e_ev / _SQRT_EIG_TO_EV) ** 2
    return -lam if imaginary else lam


def _build_synthetic_hessian(
    positions: np.ndarray,
    masses: np.ndarray,
    internal_freqs_cm1: list[tuple[float, bool]],
    tr_freqs_cm1: list[tuple[float, bool]] | None = None,
    *,
    geometry: str | None = None,
) -> np.ndarray:
    """Build a Cartesian Hessian (eV/A^2) with exact internal and TR frequencies."""
    D, _, _ = ve.build_eckart_basis(positions, masses, geometry=geometry)
    dof = 3 * len(masses)
    n_ext = D.shape[1]
    n_int = dof - n_ext
    assert len(internal_freqs_cm1) == n_int

    u_full, _, _ = np.linalg.svd(D, full_matrices=True)
    Q_int = u_full[:, n_ext:]

    evals_int = np.array([_cm1_to_eig(f, imaginary=im) for f, im in internal_freqs_cm1])
    H_mw = Q_int @ np.diag(evals_int) @ Q_int.T

    if tr_freqs_cm1 is not None:
        assert len(tr_freqs_cm1) == n_ext
        evals_tr = np.array([_cm1_to_eig(f, imaginary=im) for f, im in tr_freqs_cm1])
        H_mw = H_mw + D @ np.diag(evals_tr) @ D.T

    sqrt_m = np.repeat(np.sqrt(masses), 3)
    H_cart = (sqrt_m[:, None] * H_mw) * sqrt_m[None, :]
    return 0.5 * (H_cart + H_cart.T)


def _load_molscout_functions(namespace: dict, names: set[str]) -> None:
    src = (ROOT / "core" / "molscout.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in selected} == names
    exec(compile(ast.Module(body=selected, type_ignores=[]), "core/molscout.py", "exec"), namespace)


class VibEckartTestCase(unittest.TestCase):
    def setUp(self) -> None:
        # Exact HCN->HNC TS coordinates & OrbMol forces from the observed failure job
        self.hcn_ts_pos = np.array(
            [
                [-0.55848181, -0.26950853, 0.00760413],
                [0.28974221, 0.14350557, 0.71200208],
                [0.26873960, 0.12600296, -0.71960621],
            ]
        )
        self.hcn_ts_forces = np.array(
            [
                [-0.00270912, 0.00562784, 0.00096100],
                [0.00397861, -0.00567163, -0.00046336],
                [-0.00126949, 0.00004379, -0.00049764],
            ]
        )
        self.hcn_masses = np.array([12.011, 14.007, 1.008])

    def test_hcn_ts_spurious_47i_rotation_removed_while_real_ts_preserved(self) -> None:
        H = _build_synthetic_hessian(
            self.hcn_ts_pos,
            self.hcn_masses,
            internal_freqs_cm1=[(1284.6, True), (2074.5, False), (2656.8, False)],
            tr_freqs_cm1=[
                (47.7, True),
                (25.8, True),
                (0.1, True),
                (0.1, False),
                (0.3, False),
                (24.8, False),
            ],
            geometry="nonlinear",
        )
        res = ve.project_eckart_hessian(
            self.hcn_ts_pos,
            self.hcn_masses,
            H,
            geometry="nonlinear",
            forces=self.hcn_ts_forces,
        )
        self.assertTrue(res.projected)
        self.assertEqual(res.geometry, "nonlinear")
        self.assertEqual(res.n_external, 6)
        self.assertEqual(len(res.energies_eV), 3)

        freqs = res.get_frequencies()
        self.assertAlmostEqual(freqs[0].imag, 1284.6, places=4)
        self.assertAlmostEqual(freqs[1].real, 2074.5, places=4)
        self.assertAlmostEqual(freqs[2].real, 2656.8, places=4)

        self.assertEqual(len(res.removed_tr_modes), 6)
        self.assertAlmostEqual(res.removed_tr_modes[0][0].imag / _INVCM_EV, 47.7, places=3)
        self.assertGreater(res.removed_tr_modes[0][1], 0.9999)

        self.assertIsNotNone(res.gradient_diag)
        assert res.gradient_diag is not None
        self.assertLess(res.gradient_diag.internal_fmax_eV_A, 1e-4)
        self.assertGreater(res.gradient_diag.net_torque_eV, 0.005)

        summary = ve.format_vib_summary(res)
        self.assertIn("Eckart-projected internal modes", summary)
        self.assertIn("1284.6i", summary)
        self.assertIn("47.7i cm^-1", summary)
        self.assertIn("TR overlap = 1.0000", summary)

    def test_true_second_order_saddle_still_rejected_by_guard(self) -> None:
        H = _build_synthetic_hessian(
            self.hcn_ts_pos,
            self.hcn_masses,
            internal_freqs_cm1=[(1200.0, True), (65.0, True), (2500.0, False)],
            tr_freqs_cm1=[(5.0, True), (0.0, False), (0.0, False), (0.0, False), (0.0, False), (4.0, False)],
            geometry="nonlinear",
        )
        res = ve.project_eckart_hessian(self.hcn_ts_pos, self.hcn_masses, H, geometry="nonlinear")
        freqs = res.get_frequencies()
        self.assertAlmostEqual(freqs[0].imag, 1200.0, places=4)
        self.assertAlmostEqual(freqs[1].imag, 65.0, places=4)

        messages: list[tuple[str, str]] = []
        ns = {
            "np": np,
            "units": SimpleNamespace(invcm=_INVCM_EV),
            "log": lambda tag, msg: messages.append((tag, msg)),
        }
        _load_molscout_functions(ns, {"classify_vibration_modes"})
        verdict = ns["classify_vibration_modes"](res.energies_eV, True, "ts_2nd_order")
        self.assertIsNone(verdict)
        self.assertTrue(any("expected=1, found=2" in msg for _, msg in messages))

    def test_linear_molecule_keeps_exact_3n_minus_5_modes(self) -> None:
        hcn_linear_pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.15], [0.0, 0.0, -1.06]])
        H = _build_synthetic_hessian(
            hcn_linear_pos,
            self.hcn_masses,
            internal_freqs_cm1=[(765.7, False), (768.3, False), (2238.3, False), (3462.0, False)],
            tr_freqs_cm1=[(11.9, True), (0.2, True), (0.0, False), (0.2, False), (9.6, False)],
            geometry="linear",
        )
        res = ve.project_eckart_hessian(hcn_linear_pos, self.hcn_masses, H, geometry="linear")
        self.assertEqual(res.geometry, "linear")
        self.assertEqual(res.n_external, 5)
        self.assertEqual(len(res.energies_eV), 4)
        freqs = [e.real / _INVCM_EV for e in res.energies_eV]
        for got, exp in zip(freqs, [765.7, 768.3, 2238.3, 3462.0]):
            self.assertAlmostEqual(got, exp, places=4)

    def test_fixed_atoms_skips_eckart_projection(self) -> None:
        H = _build_synthetic_hessian(
            self.hcn_ts_pos,
            self.hcn_masses,
            internal_freqs_cm1=[(1284.6, True), (2074.5, False), (2656.8, False)],
            geometry="nonlinear",
        )
        fake_atoms = SimpleNamespace(
            get_positions=lambda: self.hcn_ts_pos,
            get_masses=lambda: self.hcn_masses,
            pbc=np.array([False, False, False]),
            constraints=[],
        )
        raw_e = [complex(0.0, 1284.6 * _INVCM_EV)] + [complex(0.0, 0.0)] * 6 + [
            complex(2074.5 * _INVCM_EV, 0.0),
            complex(2656.8 * _INVCM_EV, 0.0),
        ]
        fake_vib = SimpleNamespace(
            get_vibrations=lambda: SimpleNamespace(get_hessian_2d=lambda: H),
            get_energies=lambda: raw_e,
            get_mode=lambda i: np.zeros((3, 3)),
        )
        res = ve.analyze_ase_vibrations(fake_atoms, fake_vib, geometry="nonlinear", fixed_atoms=[0])
        self.assertFalse(res.projected)
        self.assertIn("FIXED_ATOMS", res.skip_reason)
        self.assertEqual(len(res.energies_eV), 9)

    def test_unconverged_internal_gradient_emits_warning(self) -> None:
        bad_forces = np.array([[0.20, 0.0, 0.0], [-0.20, 0.0, 0.0], [0.0, 0.0, 0.0]])
        H = _build_synthetic_hessian(
            self.hcn_ts_pos,
            self.hcn_masses,
            internal_freqs_cm1=[(1284.6, True), (2074.5, False), (2656.8, False)],
            geometry="nonlinear",
        )
        res = ve.project_eckart_hessian(
            self.hcn_ts_pos, self.hcn_masses, H, geometry="nonlinear", forces=bad_forces
        )
        messages: list[tuple[str, str]] = []
        ve.log_eckart_diagnostics(
            res,
            "unconverged_ts",
            is_ts=True,
            opt_fmax=0.01,
            tsopt_fmax=0.0004,
            log_fn=lambda tag, msg: messages.append((tag, msg)),
        )
        self.assertTrue(
            any(tag == "Warn" and "Large residual internal gradient" in msg for tag, msg in messages)
        )

    def _run_ase_thermo(self, frequencies, *, is_ts):
        """Exercise real ASE finite differences, Eckart projection and vib_img."""
        atoms = Atoms("CNH", positions=self.hcn_ts_pos, masses=self.hcn_masses)
        hessian = _build_synthetic_hessian(
            atoms.positions, atoms.get_masses(),
            internal_freqs_cm1=[(abs(f), f < 0) for f in frequencies],
            tr_freqs_cm1=[(47.7, True), (25.8, True), (0.1, True),
                          (0.1, False), (0.3, False), (24.8, False)],
            geometry="nonlinear",
        )
        energy = -2540.4688
        origin = atoms.positions.copy()
        forces = self.hcn_ts_forces

        class QuadraticCalculator(Calculator):
            implemented_properties = ["energy", "forces"]

            def calculate(self, atoms=None, properties=None, system_changes=all_changes):
                super().calculate(atoms, properties, system_changes)
                dx = (atoms.positions - origin).ravel()
                self.results = {
                    "energy": energy - forces.ravel() @ dx + 0.5 * dx @ hessian @ dx,
                    "forces": forces - (hessian @ dx).reshape(-1, 3),
                }

        received = []

        def record_thermo(**kwargs):
            thermo = IdealGasThermo(**kwargs)
            received.append(thermo.vib_energies)
            return thermo

        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            config = SimpleNamespace(
                CHARGE=0, MULT=1, CALC_TYPE="orbmol", CURRENT_DIR=tmp, SUGGESTIONS=[],
                EV_TO_KCAL_MOL=23.0605, THERMO_TEMPERATURE=298.15, THERMO_ATOMOSPHERE=101325.0,
            )
            ns = dict(
                os=os, np=np, g=config, units=units, stage=stage, FixAtoms=FixAtoms,
                log=lambda *args: None, read=lambda name: atoms,
                make_calculator=lambda *args: QuadraticCalculator(),
                Vibrations=Vibrations, IdealGasThermo=record_thermo,
                get_symmetry_info=lambda img, tol: ("nonlinear", 1, False),
                generate_vibration_xyz=lambda *args, output: Path(output).touch(),
            )
            _load_molscout_functions(ns, {
                "classify_vibration_modes", "vib_img",
                "calc_qRRHO_entropy_correction", "calc_floor_entropy_correction",
            })
            values, e_ll, correction = ns["vib_img"]("optpoints_1.xyz", is_ts=is_ts)
            summary = Path("optpoints_1_vibsummary.txt").read_text(encoding="utf-8")
            self.assertIn("Eckart-projected internal modes", summary)
            self.assertIn("47.7i cm^-1", summary)

        self.assertEqual(len(received), 1)
        modes = received[0]
        self.assertEqual(len(modes), 3 * len(atoms) - (7 if is_ts else 6))
        np.testing.assert_allclose(modes / _INVCM_EV, [f for f in frequencies if f > 0],
                                   rtol=0, atol=1e-5)
        zpe, e0, enthalpy, g_main, g_std, g_floor = values
        self.assertAlmostEqual(e_ll, energy * config.EV_TO_KCAL_MOL)
        self.assertAlmostEqual(e0 - e_ll, zpe)
        self.assertAlmostEqual(correction, g_main - e_ll)
        return atoms, modes, np.array([zpe, enthalpy - e_ll, correction, g_std - e_ll, g_floor - e_ll])

    def test_vib_img_end_to_end_with_eckart_passes_hcn_ts_thermo(self) -> None:
        # Two real modes (3N-7) after removing the reaction coordinate.
        _, _, values = self._run_ase_thermo([-1284.6, 2074.5, 2656.8], is_ts=True)
        # ASE 3.28 reference in kcal/mol at 298.15 K, 101325 Pa, sigma=1.
        np.testing.assert_allclose(values, [6.76371888, 9.13393988, -6.40831682,
                                           -6.40831732, -6.40831732], rtol=0, atol=1e-6)

    def test_low_frequency_entropy_corrections_against_ase(self) -> None:
        # Artificial soft modes make an accidental switch to ASE's default tau=35 visible.
        cases = [
            (True, [-1284.6, 20, 65], [0.12151335, 3.56021081, -14.29197848, -15.24155424, -14.04153541]),
            (False, [20, 65, 800], [1.26516839, 4.75306453, -13.16097438, -14.11050805, -12.91048921]),
        ]
        for is_ts, freqs, expected in cases:
            with self.subTest(is_ts=is_ts):
                atoms, modes, values = self._run_ase_thermo(freqs, is_ts=is_ts)
                # Fixed answers catch a change shared by both MolScout and the ASE reference.
                np.testing.assert_allclose(values, expected, rtol=0, atol=1e-6)
                _, _, g_main, g_std, g_floor = values
                temperature = 298.15
                harmonic = HarmonicThermo(modes).get_entropy(temperature, verbose=False)
                qrrho = MSRRHOThermo(modes, atoms, tau=100.0, nu_scal=1.0, treat_int_energy=False)
                floor = QuasiHarmonicThermo(modes, raise_to=100.0 * units.invcm)
                for model, result in [(qrrho, g_main), (floor, g_floor)]:
                    # Only the vibrational entropy changes. Keep the original H and ZPE.
                    ds = model.get_entropy(temperature, verbose=False) - harmonic
                    self.assertAlmostEqual(result - g_std, -temperature * ds * 23.0605, places=8)

    def test_backwards_compatibility_with_single_ts_workflow_fake_vibrations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path.cwd()
            try:
                os.chdir(tmp)
                clean: list[bool] = []
                messages: list[tuple[str, str]] = []

                class Frame:
                    def __init__(self, c):
                        self.coordinate = c
                        self.calc = None
                        self.info = {}

                    def get_potential_energy(self):
                        return self.coordinate * 0.1

                class FakeVibrations:
                    def __init__(self, img, name):
                        self.img = img

                    def run(self):
                        pass

                    def summary(self, log):
                        Path(log).write_text("raw: 426i", encoding="utf-8")

                    def get_frequencies(self):
                        return np.array([426j, 3j, 80])

                    def get_energies(self):
                        return self.get_frequencies() * _INVCM_EV

                    def clean(self):
                        clean.append(True)

                @contextmanager
                def noop_stage(name):
                    yield

                ns = {
                    "os": os,
                    "np": np,
                    "g": SimpleNamespace(
                        CHARGE=0,
                        MULT=1,
                        CALC_TYPE="orbmol",
                        CURRENT_DIR=tmp,
                        SUGGESTIONS=[],
                        EV_TO_KCAL_MOL=23.0605,
                    ),
                    "units": SimpleNamespace(invcm=_INVCM_EV),
                    "stage": noop_stage,
                    "log": lambda tag, msg: messages.append((tag, msg)),
                    "read": lambda name: Frame(1),
                    "make_calculator": lambda *a: None,
                    "Vibrations": FakeVibrations,
                    "generate_vibration_xyz": lambda *a, output: Path(output).touch(),
                }
                _load_molscout_functions(ns, {"classify_vibration_modes", "vib_img"})
                raw = ns["vib_img"]("input.traj", is_ts=False)
                self.assertEqual(raw[0], [None] * 6)
                self.assertIsNone(raw[2])
                self.assertAlmostEqual(raw[1], 0.1 * 23.0605, places=6)
                self.assertTrue(Path("input_vibsummary.txt").is_file())
                self.assertEqual(clean, [True])
                self.assertEqual(len(list(Path(".").glob("input_vib_*.xyz"))), 3)
            finally:
                os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
