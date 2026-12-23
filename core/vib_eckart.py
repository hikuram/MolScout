"""Eckart translational/rotational projection and gradient diagnostics for ASE Vibrations.

Standard quantum-chemistry codes (Gaussian, ORCA, PySCF thermo) project out the
5 (linear) or 6 (nonlinear) external translational/rotational degrees of freedom
in mass-weighted coordinates before diagonalizing the harmonic Hessian. ASE's
Vibrations diagonalizes the unprojected 3N x 3N Cartesian Hessian, which can let
small rotational-invariance noise (e.g., from non-equivariant MLIPs or DFT grids)
appear as spurious imaginary frequencies above the 40 cm^-1 screening threshold.

This module implements Option C:
  1. Eckart projection for unconstrained, non-periodic molecules (len >= 2).
  2. Explicit preservation of unprojected TR raw frequencies and equilibrium
     gradient diagnostics (internal_fmax, raw_fmax, net_force, net_torque) so
     genuinely unconverged structures are never silently hidden.
  3. Standard quantum-chemistry-style vibsummary.txt reporting internal modes
     first, followed by the removed TR modes as an explicit reference section.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import scipy.constants as const

# Exact SI conversion factors matching ASE's VibrationsData conventions:
#   H_mw has units eV / (amu * Angstrom^2).
#   E [eV] = (hbar * 1e10 / sqrt(e * u)) * sqrt(lambda)
_SQRT_EIG_TO_EV = float(const.hbar * 1.0e10 / np.sqrt(const.e * const.u))
_INVCM_EV = float(const.h * const.c * 100.0 / const.e)
_EV_TO_KCAL_MOL = 23.0605
_IMAG_TOL_EV = 1.0e-10


@dataclass
class GradientDiagnostics:
    """Equilibrium force decomposition into internal vs external (T+R) components."""

    raw_fmax_eV_A: float
    internal_fmax_eV_A: float
    external_fnorm_eV_A: float
    internal_fnorm_eV_A: float
    net_force_eV_A: float
    net_torque_eV: float


@dataclass
class VibrationalAnalysisResult:
    """Result of Eckart-projected (or raw fallback) vibrational analysis."""

    projected: bool
    geometry: str
    n_atoms: int
    n_external: int
    energies_eV: list[complex]
    modes_cart: list[np.ndarray]
    raw_energies_eV: list[complex] = field(default_factory=list)
    removed_tr_modes: list[tuple[complex, float]] = field(default_factory=list)
    gradient_diag: GradientDiagnostics | None = None
    skip_reason: str = ""
    warnings: list[str] = field(default_factory=list)

    def get_energies(self) -> np.ndarray:
        return np.asarray(self.energies_eV, dtype=complex)

    def get_frequencies(self) -> np.ndarray:
        return self.get_energies() / _INVCM_EV

    def get_mode(self, index: int) -> np.ndarray:
        return np.asarray(self.modes_cart[index], dtype=float)


def _eigenvalues_to_energies_eV(evals: np.ndarray) -> list[complex]:
    """Convert mass-weighted Hessian eigenvalues to ASE-convention complex eV."""
    out: list[complex] = []
    for val in np.asarray(evals, dtype=float):
        if val < 0.0:
            out.append(complex(0.0, _SQRT_EIG_TO_EV * float(np.sqrt(-val))))
        else:
            out.append(complex(_SQRT_EIG_TO_EV * float(np.sqrt(val)), 0.0))
    return out


def _format_freq_cm1(energy_eV: complex) -> str:
    """Format a complex vibrational energy in cm^-1 using ASE's 'i' suffix."""
    if abs(energy_eV.imag) > _IMAG_TOL_EV:
        return f"{abs(energy_eV.imag) / _INVCM_EV:.1f}i"
    if energy_eV.real < -_IMAG_TOL_EV:
        return f"{abs(energy_eV.real) / _INVCM_EV:.1f}i"
    return f"{abs(energy_eV.real) / _INVCM_EV:.1f}"


def _format_energy_meV(energy_eV: complex) -> str:
    if abs(energy_eV.imag) > _IMAG_TOL_EV:
        return f"{abs(energy_eV.imag) * 1000.0:.1f}i"
    if energy_eV.real < -_IMAG_TOL_EV:
        return f"{abs(energy_eV.real) * 1000.0:.1f}i"
    return f"{abs(energy_eV.real) * 1000.0:.1f}"


def _is_imaginary(energy_eV: complex) -> bool:
    return abs(energy_eV.imag) > _IMAG_TOL_EV or energy_eV.real < -_IMAG_TOL_EV


def _inertia_decomposition(
    positions: np.ndarray, masses: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (com_rel_positions, sorted_inertia_evals, principal_axes_columns)."""
    total_mass = float(np.sum(masses))
    if total_mass <= 0.0:
        raise ValueError("Total molecular mass must be positive.")
    com = np.sum(positions * masses[:, None], axis=0) / total_mass
    rel = positions - com
    r2 = np.sum(rel * rel, axis=1)
    inertia = np.zeros((3, 3), dtype=float)
    for alpha in range(3):
        for beta in range(3):
            delta = 1.0 if alpha == beta else 0.0
            inertia[alpha, beta] = float(
                np.sum(masses * (r2 * delta - rel[:, alpha] * rel[:, beta]))
            )
    evals, evecs = np.linalg.eigh(inertia)
    evals = np.maximum(evals, 0.0)
    return rel, evals, evecs


def build_eckart_basis(
    positions: np.ndarray,
    masses: np.ndarray,
    *,
    geometry: str | None = None,
) -> tuple[np.ndarray, str, list[str]]:
    """Build orthonormal mass-weighted T+R basis D of shape (3N, n_ext).

    Returns (D, resolved_geometry, warnings).
    """
    pos = np.asarray(positions, dtype=float)
    m = np.asarray(masses, dtype=float)
    natoms = len(m)
    if pos.shape != (natoms, 3):
        raise ValueError(f"Expected positions shape ({natoms}, 3), got {pos.shape}")
    if np.any(m <= 0.0):
        raise ValueError("All atomic masses must be positive for Eckart projection.")

    warnings: list[str] = []
    sqrt_m = np.sqrt(m)
    vectors: list[np.ndarray] = []

    # 3 translational basis vectors in mass-weighted coordinates
    for axis in range(3):
        vec = np.zeros((natoms, 3), dtype=float)
        vec[:, axis] = sqrt_m
        vectors.append(vec.reshape(-1))

    if natoms == 1:
        D = _orthonormalize_columns(vectors)
        return D, "monatomic", warnings

    rel, inertia_evals, principal_axes = _inertia_decomposition(pos, m)
    imax = float(inertia_evals[-1])
    if imax <= 1.0e-12:
        raise ValueError("Degenerate coordinates: all moments of inertia are near zero.")

    # Rotational vectors along principal axes. ||d_rot_a||^2 == I_a exactly.
    collinear_tol = max(1.0e-10, 1.0e-6 * imax)
    inertia_is_linear = bool(inertia_evals[0] <= collinear_tol)

    if geometry == "linear":
        if inertia_evals[0] > 1.0e-3 * imax:
            warnings.append(
                f"Symmetry reported 'linear' but smallest moment of inertia is "
                f"I0/Imax={inertia_evals[0] / imax:.3e}; using inertia-based nonlinear TR basis."
            )
            resolved_geometry = "nonlinear"
            rot_axes = (0, 1, 2)
        else:
            resolved_geometry = "linear"
            rot_axes = (1, 2)
    elif geometry == "nonlinear":
        if inertia_is_linear:
            warnings.append(
                f"Symmetry reported 'nonlinear' but smallest moment of inertia is "
                f"near zero (I0/Imax={inertia_evals[0] / imax:.3e}); using linear TR basis (5 external modes)."
            )
            resolved_geometry = "linear"
            rot_axes = (1, 2)
        else:
            resolved_geometry = "nonlinear"
            rot_axes = (0, 1, 2)
    else:
        resolved_geometry = "linear" if inertia_is_linear else "nonlinear"
        rot_axes = (1, 2) if inertia_is_linear else (0, 1, 2)

    for axis_idx in rot_axes:
        axis_vec = principal_axes[:, axis_idx]
        # d_rot[i] = sqrt(m_i) * (r_i x e_a)
        rot = np.cross(rel, axis_vec) * sqrt_m[:, None]
        norm = float(np.linalg.norm(rot))
        if norm > 1.0e-8:
            vectors.append(rot.reshape(-1))

    D = _orthonormalize_columns(vectors)
    return D, resolved_geometry, warnings


def _orthonormalize_columns(vectors: list[np.ndarray], tol: float = 1.0e-10) -> np.ndarray:
    mat = np.column_stack(vectors)
    u, s, _ = np.linalg.svd(mat, full_matrices=False)
    keep = s > tol * (s[0] if len(s) else 1.0)
    return u[:, keep]


def decompose_forces(
    positions: np.ndarray,
    masses: np.ndarray,
    forces: np.ndarray,
    *,
    geometry: str | None = None,
) -> GradientDiagnostics:
    """Decompose Cartesian forces into internal vs rigid-body (T+R) components."""
    pos = np.asarray(positions, dtype=float)
    m = np.asarray(masses, dtype=float)
    f = np.asarray(forces, dtype=float)
    natoms = len(m)
    if f.shape != (natoms, 3):
        raise ValueError(f"Expected forces shape ({natoms}, 3), got {f.shape}")

    rel, inertia_evals, principal_axes = _inertia_decomposition(pos, m)
    net_force = float(np.linalg.norm(np.sum(f, axis=0)))
    net_torque = float(np.linalg.norm(np.sum(np.cross(rel, f), axis=0)))
    raw_fmax = float(np.max(np.linalg.norm(f, axis=1))) if natoms else 0.0

    # Unweighted Cartesian TR basis for force decomposition (work done by rigid motion)
    basis: list[np.ndarray] = []
    for axis in range(3):
        v = np.zeros((natoms, 3), dtype=float)
        v[:, axis] = 1.0
        basis.append(v.reshape(-1))
    if natoms >= 2:
        imax = float(inertia_evals[-1])
        is_linear = (geometry == "linear") or (inertia_evals[0] <= max(1.0e-10, 1.0e-6 * imax))
        rot_axes = (1, 2) if is_linear else (0, 1, 2)
        for axis_idx in rot_axes:
            v = np.cross(rel, principal_axes[:, axis_idx])
            if np.linalg.norm(v) > 1.0e-10:
                basis.append(v.reshape(-1))

    Q_ext = _orthonormalize_columns(basis)
    f_vec = f.reshape(-1)
    f_ext = Q_ext @ (Q_ext.T @ f_vec)
    f_int = f_vec - f_ext
    int_fmax = float(np.max(np.linalg.norm(f_int.reshape(natoms, 3), axis=1))) if natoms else 0.0

    return GradientDiagnostics(
        raw_fmax_eV_A=raw_fmax,
        internal_fmax_eV_A=int_fmax,
        external_fnorm_eV_A=float(np.linalg.norm(f_ext)),
        internal_fnorm_eV_A=float(np.linalg.norm(f_int)),
        net_force_eV_A=net_force,
        net_torque_eV=net_torque,
    )


def project_eckart_hessian(
    positions: np.ndarray,
    masses: np.ndarray,
    hessian_2d: np.ndarray,
    *,
    geometry: str | None = None,
    forces: np.ndarray | None = None,
) -> VibrationalAnalysisResult:
    """Project out translational/rotational modes from a Cartesian Hessian (eV/A^2)."""
    pos = np.asarray(positions, dtype=float)
    m = np.asarray(masses, dtype=float)
    H = np.asarray(hessian_2d, dtype=float)
    natoms = len(m)
    dof = 3 * natoms
    if H.shape != (dof, dof):
        raise ValueError(f"Expected Hessian shape ({dof}, {dof}), got {H.shape}")
    if not np.all(np.isfinite(H)):
        raise ValueError("Hessian contains non-finite values.")

    # Symmetrize Cartesian Hessian (matching ASE VibrationsData)
    H_sym = 0.5 * (H + H.T)
    inv_sqrt_m = np.repeat(1.0 / np.sqrt(m), 3)
    H_mw = (inv_sqrt_m[:, None] * H_sym) * inv_sqrt_m[None, :]
    H_mw = 0.5 * (H_mw + H_mw.T)

    # 1. Build orthonormal mass-weighted TR basis D of shape (3N, n_ext)
    D, resolved_geometry, warnings = build_eckart_basis(pos, m, geometry=geometry)
    n_ext = D.shape[1]
    n_int = dof - n_ext

    # 2. Raw unprojected diagonalization (for reference / TR diagnostics only)
    raw_evals, raw_evecs = np.linalg.eigh(H_mw)
    raw_energies = _eigenvalues_to_energies_eV(raw_evals)
    tr_overlaps = np.sum((D.T @ raw_evecs) ** 2, axis=0)
    tr_order = np.argsort(-tr_overlaps)[:n_ext]
    tr_order_sorted = sorted((int(i) for i in tr_order), key=lambda idx: raw_evals[idx])
    removed_tr = [(raw_energies[idx], float(tr_overlaps[idx])) for idx in tr_order_sorted]

    # 3. Diagonalize strictly inside orthogonal complement Q_int (3N x n_int)
    if n_int > 0:
        u_full, _, _ = np.linalg.svd(D, full_matrices=True)
        Q_int = u_full[:, n_ext:]
        H_int = Q_int.T @ H_mw @ Q_int
        H_int = 0.5 * (H_int + H_int.T)
        int_evals, int_evecs = np.linalg.eigh(H_int)
        proj_energies = _eigenvalues_to_energies_eV(int_evals)

        V_mw = Q_int @ int_evecs
        modes_cart: list[np.ndarray] = []
        for col in range(n_int):
            cart = V_mw[:, col] * inv_sqrt_m
            norm = float(np.linalg.norm(cart))
            if norm > 0.0:
                cart = cart / norm
            modes_cart.append(cart.reshape(natoms, 3))
    else:
        proj_energies = []
        modes_cart = []

    grad_diag = None
    if forces is not None:
        grad_diag = decompose_forces(pos, m, forces, geometry=resolved_geometry)

    return VibrationalAnalysisResult(
        projected=True,
        geometry=resolved_geometry,
        n_atoms=natoms,
        n_external=n_ext,
        energies_eV=proj_energies,
        modes_cart=modes_cart,
        raw_energies_eV=raw_energies,
        removed_tr_modes=removed_tr,
        gradient_diag=grad_diag,
        warnings=warnings,
    )


def can_analyze_ase_vibrations(atoms: Any, vib: Any) -> bool:
    """Return True for real ASE Atoms + Vibrations objects supporting 2D Hessian extraction."""
    return (
        callable(getattr(vib, "get_vibrations", None))
        and callable(getattr(atoms, "get_positions", None))
        and callable(getattr(atoms, "get_masses", None))
    )


def analyze_ase_vibrations(
    atoms: Any,
    vib: Any,
    *,
    geometry: str | None = None,
    fixed_atoms: list[int] | None = None,
    forces: np.ndarray | None = None,
) -> VibrationalAnalysisResult:
    """Extract Hessian from ASE Vibrations and apply Eckart projection when valid."""
    vib_data = vib.get_vibrations()
    hessian_2d = np.asarray(vib_data.get_hessian_2d(), dtype=float)
    positions = np.asarray(atoms.get_positions(), dtype=float)
    masses = np.asarray(atoms.get_masses(), dtype=float)
    natoms = len(masses)
    dof = 3 * natoms

    skip_reason = ""
    if getattr(atoms, "pbc", None) is not None and np.any(atoms.pbc):
        skip_reason = "periodic boundary conditions are active"
    elif fixed_atoms or getattr(atoms, "constraints", None):
        skip_reason = "atomic constraints / FIXED_ATOMS are active"
    elif hessian_2d.shape != (dof, dof):
        skip_reason = f"partial Hessian ({hessian_2d.shape[0]} != {dof} DOF)"

    if skip_reason:
        raw_energies = list(vib.get_energies())
        modes = [np.asarray(vib.get_mode(i), dtype=float) for i in range(len(raw_energies))]
        grad_diag = None
        if forces is not None and len(forces) == natoms:
            try:
                grad_diag = decompose_forces(positions, masses, forces, geometry=geometry)
            except Exception:
                grad_diag = None
        return VibrationalAnalysisResult(
            projected=False,
            geometry=geometry or "nonlinear",
            n_atoms=natoms,
            n_external=0,
            energies_eV=raw_energies,
            modes_cart=modes,
            raw_energies_eV=raw_energies,
            removed_tr_modes=[],
            gradient_diag=grad_diag,
            skip_reason=skip_reason,
        )

    return project_eckart_hessian(
        positions,
        masses,
        hessian_2d,
        geometry=geometry,
        forces=forces,
    )


def format_vib_summary(analysis: VibrationalAnalysisResult) -> str:
    """Format a standard quantum-chemistry-style vibrational summary table."""
    lines: list[str] = []
    n_modes = len(analysis.energies_eV)
    if analysis.projected:
        lines.append("Vibrational analysis summary (Eckart-projected internal modes)")
        lines.append(
            f"Projection : Eckart ({n_modes} internal modes, {analysis.geometry}; "
            f"{analysis.n_external} TR modes removed)"
        )
    else:
        lines.append("Vibrational analysis summary (unprojected Cartesian modes)")
        reason = analysis.skip_reason or "not applicable"
        lines.append("Free-molecule TS classification and thermochemistry skipped.")
        lines.append(f"Projection : skipped ({reason}; {n_modes} raw modes)")

    if analysis.gradient_diag is not None:
        gd = analysis.gradient_diag
        lines.append(
            f"Gradient   : internal_fmax = {gd.internal_fmax_eV_A:.6f} eV/A, "
            f"raw_fmax = {gd.raw_fmax_eV_A:.6f} eV/A, "
            f"net_force = {gd.net_force_eV_A:.6f} eV/A, "
            f"net_torque = {gd.net_torque_eV:.6f} eV"
        )

    lines.append("---------------------")
    lines.append("  #    meV     cm^-1")
    lines.append("---------------------")
    for idx, energy in enumerate(analysis.energies_eV):
        mev = _format_energy_meV(energy)
        cm1 = _format_freq_cm1(energy)
        lines.append(f"{idx:3d} {mev:>7s} {cm1:>9s}")
    lines.append("---------------------")

    real_energies = [
        float(e.real) for e in analysis.energies_eV if not _is_imaginary(e) and e.real > _IMAG_TOL_EV
    ]
    zpe_eV = 0.5 * sum(real_energies)
    zpe_kcal = zpe_eV * _EV_TO_KCAL_MOL
    label = "real internal modes" if analysis.projected else "real modes"
    lines.append(f"Zero-point energy ({label}): {zpe_eV:.3f} eV ({zpe_kcal:.2f} kcal/mol)")

    if analysis.projected and analysis.removed_tr_modes:
        lines.append("")
        lines.append("Removed translational/rotational modes (unprojected raw frequencies, reference only):")
        for idx, (energy, overlap) in enumerate(analysis.removed_tr_modes):
            lines.append(f"  TR {idx}: {_format_freq_cm1(energy):>8s} cm^-1  (TR overlap = {overlap:.4f})")

    return "\n".join(lines) + "\n"


def write_vib_summary(path: str | Path, analysis: VibrationalAnalysisResult) -> Path:
    target = Path(path)
    target.write_text(format_vib_summary(analysis), encoding="utf-8")
    return target


def log_eckart_diagnostics(
    analysis: VibrationalAnalysisResult,
    img_name: str,
    *,
    is_ts: bool | None,
    opt_fmax: float,
    tsopt_fmax: float,
    log_fn: Callable[[str, str], None],
    threshold_cm1: float = 40.0,
) -> None:
    """Emit transparent diagnostics for Eckart projection and equilibrium gradient."""
    for warn in analysis.warnings:
        log_fn("Warn", f"{img_name}: {warn}")

    if analysis.projected:
        tr_imag_sig = [
            _format_freq_cm1(e) + " cm^-1"
            for e, _ in analysis.removed_tr_modes
            if _is_imaginary(e) and abs(e) / _INVCM_EV > threshold_cm1
        ]
        tr_max_cm1 = max(
            (abs(e) / _INVCM_EV for e, _ in analysis.removed_tr_modes),
            default=0.0,
        )
        msg = (
            f"{img_name}: Eckart projection applied ({analysis.geometry}; "
            f"removed {analysis.n_external} TR modes, retained {len(analysis.energies_eV)} internal modes, "
            f"max raw |TR|={tr_max_cm1:.1f} cm^-1)."
        )
        log_fn("Thermo", msg)
        if tr_imag_sig:
            log_fn(
                "Thermo",
                f"{img_name}: Removed raw TR imaginary mode(s) > {threshold_cm1:g} cm^-1: "
                f"{', '.join(tr_imag_sig)} (rotational/translational non-invariance or residual torque).",
            )
    else:
        log_fn(
            "Thermo",
            f"{img_name}: Eckart projection skipped ({analysis.skip_reason}); "
            "using unprojected Cartesian vibration modes.",
        )

    gd = analysis.gradient_diag
    if gd is not None:
        log_fn(
            "Thermo",
            f"{img_name}: Equilibrium gradient: internal_fmax={gd.internal_fmax_eV_A:.6f} eV/A, "
            f"raw_fmax={gd.raw_fmax_eV_A:.6f} eV/A, net_torque={gd.net_torque_eV:.6f} eV.",
        )
        if is_ts is True:
            warn_limit = max(10.0 * float(tsopt_fmax), 0.02)
        else:
            warn_limit = max(5.0 * float(opt_fmax), 0.05)
        if gd.internal_fmax_eV_A > warn_limit:
            log_fn(
                "Warn",
                f"{img_name}: Large residual internal gradient before vibrations "
                f"(internal_fmax={gd.internal_fmax_eV_A:.6f} eV/A > {warn_limit:.4f} eV/A). "
                "Structure may not be converged at this level of theory; "
                "Eckart-projected frequencies and thermochemistry should be inspected carefully.",
            )
