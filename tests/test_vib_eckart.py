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
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.constants as const

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))

import vib_eckart as ve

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

    def test_vib_img_end_to_end_with_eckart_passes_hcn_ts_thermo(self) -> None:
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
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path.cwd()
            try:
                os.chdir(tmp)
                messages: list[tuple[str, str]] = []
                thermo_received: list[list[float]] = []

                class MockAtoms:
                    def __init__(self):
                        self.calc = None
                        self.info = {}
                        self.pbc = np.array([False, False, False])
                        self.constraints = []

                    def __len__(self):
                        return 3

                    def get_positions(self):
                        return self.hcn_ts_pos

                    def get_masses(self):
                        return self.hcn_masses

                    def get_potential_energy(self):
                        return -2540.4688

                    def get_forces(self):
                        return self.hcn_ts_forces

                atoms = MockAtoms()
                atoms.hcn_ts_pos = self.hcn_ts_pos
                atoms.hcn_ts_masses = self.hcn_masses
                atoms.hcn_masses = self.hcn_masses
                atoms.hcn_ts_forces = self.hcn_ts_forces

                class MockVibrations:
                    def __init__(self, img, name):
                        self.img = img

                    def run(self):
                        pass

                    def get_vibrations(self):
                        return SimpleNamespace(get_hessian_2d=lambda: H)

                    def clean(self):
                        pass

                class MockIdealGasThermo:
                    def __init__(self, vib_energies, potentialenergy, **kwargs):
                        thermo_received.append(list(vib_energies))
                        self.e = potentialenergy

                    def get_enthalpy(self, temperature, verbose=False):
                        return self.e + 0.30

                    def get_entropy(self, temperature, pressure, verbose=False):
                        return 0.002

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
                        THERMO_TEMPERATURE=298.15,
                        THERMO_ATOMOSPHERE=101325.0,
                        OPT_FMAX=0.01,
                        TSOPT_FMAX=0.0004,
                        FIXED_ATOMS=[],
                    ),
                    "units": SimpleNamespace(invcm=_INVCM_EV),
                    "stage": noop_stage,
                    "log": lambda tag, msg: messages.append((tag, msg)),
                    "read": lambda name: atoms,
                    "make_calculator": lambda *a: None,
                    "Vibrations": MockVibrations,
                    "get_symmetry_info": lambda img, tol=1e-3: ("nonlinear", 1, False),
                    "IdealGasThermo": MockIdealGasThermo,
                    "calc_qRRHO_entropy_correction": lambda *a, **kw: 0.0,
                    "calc_floor_entropy_correction": lambda *a, **kw: 0.0,
                    "generate_vibration_xyz": lambda *a, output: Path(output).touch(),
                }
                _load_molscout_functions(ns, {"classify_vibration_modes", "vib_img"})
                vib_vals, e_ll, g_corr = ns["vib_img"]("optpoints_1.xyz", is_ts=True)

                # Must SUCCEED now instead of returning [None]*6!
                self.assertTrue(all(v is not None for v in vib_vals))
                self.assertIsNotNone(g_corr)
                self.assertEqual(len(thermo_received), 1)
                self.assertEqual(len(thermo_received[0]), 2)
                freqs_used = sorted(e / _INVCM_EV for e in thermo_received[0])
                self.assertAlmostEqual(freqs_used[0], 2074.5, places=3)
                self.assertAlmostEqual(freqs_used[1], 2656.8, places=3)

                summary_txt = Path("optpoints_1_vibsummary.txt").read_text(encoding="utf-8")
                self.assertIn("Eckart-projected internal modes", summary_txt)
                self.assertIn("47.7i cm^-1", summary_txt)
            finally:
                os.chdir(cwd)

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
