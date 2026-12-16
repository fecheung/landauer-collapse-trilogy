# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "matplotlib>=3.8",
# ]
# ///
"""
Module 6 Verification & Figure 4 Suite for Paper 2 v2.0 (arXiv quant-ph edition):
"Timeless and Spaceless Pre-Geometric Bulk-Boundary Quantum Mechanics:
 Structural Obstructions, 4-Vector Projection Theorems, and Irreversible Gate Bounds"
(Cheung, 2026 — Paper 2, v2.0)

Zero-SciPy dependency (numpy>=1.26 + matplotlib>=3.8 only, headless Agg backend, fixed seed).
Verifies:
  6A: Non-circular (1+1)D timeless-and-spaceless joint null-space solve
      ker(C_0) cap ker(C_1) on H_T x H_X x H_S (576x576) + full 2x2 spacetime QFI metric g_uv^FS.
  6B: Exact continuous-time Born-rule invariance under asymmetric GKSL rates
      (gamma_1 / gamma_2 in [1e-2, 1e2] and one-sided gamma_2 = 0) vs. Paper 0 nonlinear hazard.
  6C: Irreversible gate stress-energy conservation on a tunnel-split double well:
      bare uncompensated projector drift (-gamma * Delta_t/2 * <X>) vs. exact
      energy-conserving bath-compensated jump operators [H_M + H_E, L_{j,w}] = 0.
  6D: Exact space-like joint-trigger positivity no-go (lambda_min = -p/4 < 0 on |00> and |++>).
Generates fig4_spaceless_and_irreversible_gate.pdf and timeless_bulk_v2.0_ext_results.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SEED = 20261216
BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
FIG_PDF = FIG_DIR / "fig4_spaceless_and_irreversible_gate.pdf"
FIG_PNG = FIG_DIR / "fig4_spaceless_and_irreversible_gate.png"
JSON_OUT = BASE_DIR / "timeless_bulk_v2.0_ext_results.json"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.8,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.8,
    "legend.fontsize": 7.4,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "lines.linewidth": 1.6,
    "axes.linewidth": 0.8,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_DARK = "#222222"


# ---------------------------------------------------------------------------
# 6A: (1+1)D Timeless-and-Spaceless 4-Vector Relational Null-Space Solve
# ---------------------------------------------------------------------------
def verify_module6a_spaceless_nullspace() -> dict:
    rng = np.random.default_rng(SEED)
    N_T = 12
    N_X = 12
    d_S = 4

    t_grid = np.arange(N_T) * (2.0 * np.pi / N_T)
    x_grid = np.arange(N_X) * (2.0 * np.pi / N_X)

    # Commuting non-diagonal H_S (P_0) and P_S (-P_1 in West-Coast) with asymmetric spectrum
    # so off-diagonal spacetime QFI component g_01^FS = Cov(P_0, P_1) != 0
    A = rng.normal(size=(d_S, d_S)) + 1j * rng.normal(size=(d_S, d_S))
    U_S, _ = np.linalg.qr(A)
    E_vals = np.array([0.0, 1.0, 2.0, 3.0])      # P_0^matter = H_S (hbar=c=1)
    p_vals = np.array([0.0, -1.0, 1.0, 2.0])     # non-collinear bidirectional momentum -> strictly positive-definite g_uv^FS
    H_S = U_S @ np.diag(E_vals) @ U_S.conj().T
    p_S = U_S @ np.diag(p_vals) @ U_S.conj().T
    H_S = 0.5 * (H_S + H_S.conj().T)
    p_S = 0.5 * (p_S + p_S.conj().T)
    P0_S = H_S
    P1_S = -p_S  # West-Coast covariant spatial momentum

    # Initial state at origin slice (t_0=0, x_0=0)
    psi0 = np.array([0.55, 0.45 * np.exp(0.6j), 0.50 * np.exp(-0.8j), 0.4949747468305833], dtype=complex)
    psi0 /= np.linalg.norm(psi0)

    # Discrete Fourier covariant frame momentum operators: <t,x|P_mu^frame = -i d_mu <t,x|
    # Note: for <t_n|P_0^frame = -i d_t <t_n|, eigenvectors in t-basis are exp(+i omega t_n)/sqrt(N_T)
    m_T = np.fft.fftfreq(N_T, d=1.0 / N_T)
    F_T = np.exp(1j * np.outer(t_grid, m_T)) / np.sqrt(N_T)
    P0_frame = F_T @ np.diag(m_T) @ F_T.conj().T
    P0_frame = 0.5 * (P0_frame + P0_frame.conj().T)

    m_X = np.fft.fftfreq(N_X, d=1.0 / N_X)
    F_X = np.exp(1j * np.outer(x_grid, m_X)) / np.sqrt(N_X)
    P1_frame = F_X @ np.diag(m_X) @ F_X.conj().T
    P1_frame = 0.5 * (P1_frame + P1_frame.conj().T)

    I_T = np.eye(N_T, dtype=complex)
    I_X = np.eye(N_X, dtype=complex)
    I_S = np.eye(d_S, dtype=complex)

    # Full 576x576 covariant constraint operators C_0 and C_1
    C0 = np.kron(np.kron(P0_frame, I_X), I_S) + np.kron(np.kron(I_T, I_X), P0_S)
    C1 = np.kron(np.kron(I_T, P1_frame), I_S) + np.kron(np.kron(I_T, I_X), P1_S)
    C0 = 0.5 * (C0 + C0.conj().T)
    C1 = 0.5 * (C1 + C1.conj().T)

    # Non-circular joint null-space solve: ker(C_0) cap ker(C_1) = ker(C_0^2 + C_1^2)
    K_joint = C0 @ C0 + C1 @ C1
    K_joint = 0.5 * (K_joint + K_joint.conj().T)
    evals, evecs = np.linalg.eigh(K_joint)
    null_mask = np.abs(evals) < 1e-10
    null_basis = evecs[:, null_mask]
    assert null_basis.shape == (N_T * N_X * d_S, d_S), f"Unexpected joint nullity: {null_basis.shape}"

    # Fix unique timeless-and-spaceless bulk state from single origin (t=0, x=0) slice only
    M_origin = np.sqrt(N_T * N_X) * null_basis[:d_S, :]
    alpha0 = np.linalg.solve(M_origin, psi0)
    Psi_bulk = null_basis @ alpha0

    res_C0 = float(np.linalg.norm(C0 @ Psi_bulk))
    res_C1 = float(np.linalg.norm(C1 @ Psi_bulk))
    comm_C0_C1 = float(np.linalg.norm(C0 @ C1 - C1 @ C0))

    # Project onto all 144 emergent spacetime events (t_n, x_m)
    Psi_tensor = Psi_bulk.reshape(N_T, N_X, d_S) * np.sqrt(N_T * N_X)

    # Independent unitary spacetime translation: exp(-i (H_S t - p_S x)) |psi0>
    max_state_err = 0.0
    max_norm_err = 0.0
    prob_grid = np.zeros((N_T, N_X))
    prob_exact = np.zeros((N_T, N_X))
    for n, tn in enumerate(t_grid):
        for m, xm in enumerate(x_grid):
            psi_proj = Psi_tensor[n, m, :]
            phase_vec = np.exp(-1j * (E_vals * tn - p_vals * xm))
            psi_ref = U_S @ (phase_vec * (U_S.conj().T @ psi0))
            max_state_err = max(max_state_err, float(np.linalg.norm(psi_proj - psi_ref)))
            max_norm_err = max(max_norm_err, abs(float(np.linalg.norm(psi_proj)) - 1.0))
            prob_grid[n, m] = abs(psi_proj[0]) ** 2
            prob_exact[n, m] = abs(psi_ref[0]) ** 2

    # Full 2x2 spacetime Fubini-Study / QFI metric g_uv^FS = Cov(P_u, P_v)
    def expval(op, v):
        return float(np.real(np.vdot(v, op @ v)))

    P_ops = [P0_S, P1_S]
    g_analytic = np.zeros((2, 2))
    for u in range(2):
        for v in range(2):
            anti = 0.5 * (P_ops[u] @ P_ops[v] + P_ops[v] @ P_ops[u])
            g_analytic[u, v] = expval(anti, psi0) - expval(P_ops[u], psi0) * expval(P_ops[v], psi0)

    # Compute g_uv^FS directly from spectral derivatives of projected Psi_tensor(t, x)
    # d_t Psi_tensor = i * F_T diag(m_T) F_T^H applied along axis 0? No: -i d_t = P0_frame => d_t = +i P0_frame
    # Wait: <t|P0_frame|Psi> = -i d_t psi(t) => d_t psi = +i <t|P0_frame|Psi>
    d0_psi = 1j * np.tensordot(P0_frame, Psi_tensor, axes=([1], [0]))
    d1_psi = 1j * np.tensordot(P1_frame, Psi_tensor, axes=([1], [1])).transpose(1, 0, 2)

    max_qfi_err = 0.0
    for n in range(N_T):
        for m in range(N_X):
            psi = Psi_tensor[n, m]
            ders = [d0_psi[n, m], d1_psi[n, m]]
            g_num = np.zeros((2, 2))
            for u in range(2):
                for v in range(2):
                    g_num[u, v] = np.real(np.vdot(ders[u], ders[v]) - np.vdot(ders[u], psi) * np.vdot(psi, ders[v]))
            max_qfi_err = max(max_qfi_err, float(np.max(np.abs(g_num - g_analytic))))

    return {
        "dim_kin": N_T * N_X * d_S,
        "N_T": N_T,
        "N_X": N_X,
        "d_S": d_S,
        "joint_nullity": int(null_basis.shape[1]),
        "res_C0": res_C0,
        "res_C1": res_C1,
        "comm_C0_C1": comm_C0_C1,
        "max_state_err": max_state_err,
        "max_norm_err": max_norm_err,
        "g_FS_analytic": g_analytic.tolist(),
        "max_qfi_err": max_qfi_err,
        "t_grid": t_grid.tolist(),
        "x_grid": x_grid.tolist(),
        "prob_grid_t0_row": prob_grid[3, :].tolist(),
        "prob_exact_t0_row": prob_exact[3, :].tolist(),
        "prob_grid_x0_col": prob_grid[:, 2].tolist(),
        "prob_exact_x0_col": prob_exact[:, 2].tolist(),
    }


# ---------------------------------------------------------------------------
# 6B: Continuous-Time Asymmetric GKSL Born-Rule Invariance
# ---------------------------------------------------------------------------
def verify_module6b_asymmetric_born() -> dict:
    p1_true = 0.30
    p2_true = 1.0 - p1_true
    phi = 0.7
    psi0 = np.array([np.sqrt(p1_true), np.sqrt(p2_true) * np.exp(1j * phi)], dtype=complex)
    rho0 = np.outer(psi0, psi0.conj())

    Pi1 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    Pi2 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)

    def D_op(L, rho):
        return L @ rho @ L.conj().T - 0.5 * (L.conj().T @ L @ rho + rho @ L.conj().T @ L)

    def integrate_asym(g1: float, g2: float, T: float = 2.0, steps: int = 400):
        dt = T / steps
        rho = rho0.copy()
        for _ in range(steps):
            def rhs(r):
                return g1 * D_op(Pi1, r) + g2 * D_op(Pi2, r)
            k1 = rhs(rho)
            k2 = rhs(rho + 0.5 * dt * k1)
            k3 = rhs(rho + 0.5 * dt * k2)
            k4 = rhs(rho + dt * k3)
            rho = rho + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return rho

    ratios = np.logspace(-2, 2, 41)
    p1_gksl = []
    p1_haz = []
    coh_err_max = 0.0
    p1_err_max = 0.0
    T_end = 1.5
    for r in ratios:
        g2 = 1.0
        g1 = r * g2
        # Normalize step count for stiff ratios
        steps = int(max(400, 40 * (g1 + g2) * T_end))
        rho_T = integrate_asym(g1, g2, T=T_end, steps=steps)
        p1_val = float(np.real(rho_T[0, 0]))
        p1_gksl.append(p1_val)
        p1_err_max = max(p1_err_max, abs(p1_val - p1_true))
        coh_ref = np.sqrt(p1_true * p2_true) * np.exp(-0.5 * (g1 + g2) * T_end)
        coh_err_max = max(coh_err_max, abs(abs(rho_T[0, 1]) - coh_ref))
        p1_haz.append(float((p1_true * r) / (p1_true * r + p2_true)))

    # Extreme one-sided case: gamma_1 = 2.0, gamma_2 = 0.0
    rho_onesided = integrate_asym(2.0, 0.0, T=1.0, steps=1000)
    onesided_p1_err = abs(float(np.real(rho_onesided[0, 0])) - p1_true)
    onesided_coh_ref = np.sqrt(p1_true * p2_true) * np.exp(-1.0)
    onesided_coh_err = abs(abs(rho_onesided[0, 1]) - onesided_coh_ref)

    return {
        "p1_true": p1_true,
        "ratios": ratios.tolist(),
        "p1_gksl": p1_gksl,
        "p1_haz": p1_haz,
        "max_p1_err": p1_err_max,
        "max_coh_err": coh_err_max,
        "onesided_p1_err": onesided_p1_err,
        "onesided_coh_err": onesided_coh_err,
        "p_sat_gamma1": float(1.0 - 2.0 ** (-p1_true)),
    }


# ---------------------------------------------------------------------------
# 6C: Irreversible Gate Stress-Energy Conservation (Bare vs. Bath-Compensated)
# ---------------------------------------------------------------------------
def verify_module6c_energy_conservation() -> dict:
    eps0 = 0.5
    Delta_t = 0.4
    gamma_gate = 1.0
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    H_M = eps0 * sz + 0.5 * Delta_t * sx
    evals_M, evecs_M = np.linalg.eigh(H_M)
    Omega_M = float(evals_M[1] - evals_M[0])  # sqrt(4*eps0^2 + Delta_t^2)

    # Bath ladder mode with exact resonance Omega_M
    N_E = 12
    H_E = np.diag(np.arange(N_E, dtype=float) * Omega_M).astype(complex)
    I_M = np.eye(2, dtype=complex)
    I_E = np.eye(N_E, dtype=complex)
    H_tot = np.kron(H_M, I_E) + np.kron(I_M, H_E)

    # Well projectors Pi_R = |0><0|, Pi_L = |1><1|
    Pi_R = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    Pi_L = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)

    # Unilateral shift operators on bath (energy-raising S_dag, energy-lowering S)
    S_dag = np.zeros((N_E, N_E), dtype=complex)
    for n in range(N_E - 1):
        S_dag[n + 1, n] = 1.0
    S_low = S_dag.conj().T

    # Secular Bohr-frequency decomposition of Pi_j in eigenbasis of H_M
    P_minus = np.outer(evecs_M[:, 0], evecs_M[:, 0].conj())
    P_plus = np.outer(evecs_M[:, 1], evecs_M[:, 1].conj())

    comp_jumps = []
    for Pi in (Pi_R, Pi_L):
        Pi_0 = P_minus @ Pi @ P_minus + P_plus @ Pi @ P_plus
        Pi_down = P_minus @ Pi @ P_plus   # lowers M by Omega_M -> raises E by Omega_M (S_dag)
        Pi_up = P_plus @ Pi @ P_minus     # raises M by Omega_M -> lowers E by Omega_M (S_low)
        comp_jumps.append(np.sqrt(gamma_gate) * np.kron(Pi_0, I_E))
        comp_jumps.append(np.sqrt(gamma_gate) * np.kron(Pi_down, S_dag))
        comp_jumps.append(np.sqrt(gamma_gate) * np.kron(Pi_up, S_low))

    # Check commutator [H_tot, L] on interior bath subspace (1 <= n <= N_E - 2)
    P_int = np.zeros((N_E, N_E), dtype=complex)
    for n in range(1, N_E - 1):
        P_int[n, n] = 1.0
    P_int_tot = np.kron(I_M, P_int)
    max_comm_int = max(
        float(np.linalg.norm((H_tot @ L - L @ H_tot) @ P_int_tot)) for L in comp_jumps
    )

    # Initial state: |psi_M> = (|R> + |L>)/sqrt(2) (<X> = +1.0) x bath centered at n=5
    psi_M = np.array([1.0, 1.0], dtype=complex) / np.sqrt(2.0)
    rho_M0 = np.outer(psi_M, psi_M.conj())
    rho_E0 = np.zeros((N_E, N_E), dtype=complex)
    rho_E0[5, 5] = 1.0
    rho0 = np.kron(rho_M0, rho_E0)

    def D_op(L, rho):
        return L @ rho @ L.conj().T - 0.5 * (L.conj().T @ L @ rho + rho @ L.conj().T @ L)

    bare_jumps = [np.sqrt(gamma_gate) * np.kron(Pi_R, I_E), np.sqrt(gamma_gate) * np.kron(Pi_L, I_E)]

    # Instantaneous energy drift at t=0
    drho_bare0 = sum(D_op(L, rho0) for L in bare_jumps)
    drho_comp0 = sum(D_op(L, rho0) for L in comp_jumps)
    dE_bare0 = float(np.real(np.trace(H_tot @ drho_bare0)))
    dE_bare_analytic = -gamma_gate * 0.5 * Delta_t * float(np.real(np.trace(sx @ rho_M0)))
    dE_comp0 = float(np.real(np.trace(H_tot @ drho_comp0)))

    # Time evolution comparison (t in [0, 2.0])
    T_end = 2.0
    steps = 200
    dt = T_end / steps
    t_vals = np.linspace(0.0, T_end, steps + 1)
    E0 = float(np.real(np.trace(H_tot @ rho0)))

    def evolve(jumps):
        rho = rho0.copy()
        dE_hist = [0.0]
        coh_hist = [float(abs(np.trace(np.kron(np.array([[0, 1], [0, 0]]), I_E) @ rho)))]
        for _ in range(steps):
            def rhs(r):
                return sum(D_op(L, r) for L in jumps)
            k1 = rhs(rho)
            k2 = rhs(rho + 0.5 * dt * k1)
            k3 = rhs(rho + 0.5 * dt * k2)
            k4 = rhs(rho + dt * k3)
            rho = rho + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            dE_hist.append(float(np.real(np.trace(H_tot @ rho))) - E0)
            coh_hist.append(float(abs(np.trace(np.kron(np.array([[0, 1], [0, 0]]), I_E) @ rho))))
        return dE_hist, coh_hist

    dE_bare_hist, coh_bare_hist = evolve(bare_jumps)
    dE_comp_hist, coh_comp_hist = evolve(comp_jumps)

    return {
        "Omega_M": Omega_M,
        "max_comm_interior": max_comm_int,
        "dE_bare0": dE_bare0,
        "dE_bare_analytic": dE_bare_analytic,
        "dE_bare_formula_err": abs(dE_bare0 - dE_bare_analytic),
        "dE_comp0": dE_comp0,
        "max_abs_dE_comp_over_T": float(np.max(np.abs(dE_comp_hist))),
        "final_dE_bare": dE_bare_hist[-1],
        "t_vals": t_vals.tolist(),
        "dE_bare_hist": dE_bare_hist,
        "dE_comp_hist": dE_comp_hist,
    }


# ---------------------------------------------------------------------------
# 6D: Space-Like Joint-Trigger Positivity Obstruction
# ---------------------------------------------------------------------------
def verify_module6d_positivity_nogo() -> dict:
    I2 = np.eye(2, dtype=complex)
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    p = 0.40
    # Marginal-preserving correlation-shrinking map on |00><00| and |++><++|
    rho_00_damped = 0.25 * (np.kron(I2, I2) + np.kron(sz, I2) + np.kron(I2, sz) + (1.0 - p) * np.kron(sz, sz))
    rho_pp_damped = 0.25 * (np.kron(I2, I2) + np.kron(sx, I2) + np.kron(I2, sx) + (1.0 - p) * np.kron(sx, sx))
    min_eig_00 = float(np.min(np.linalg.eigvalsh(rho_00_damped)))
    min_eig_pp = float(np.min(np.linalg.eigvalsh(rho_pp_damped)))
    return {
        "p_test": p,
        "expected_min_eig": -p / 4.0,
        "min_eig_00": min_eig_00,
        "min_eig_pp": min_eig_pp,
        "err_00": abs(min_eig_00 - (-p / 4.0)),
        "err_pp": abs(min_eig_pp - (-p / 4.0)),
    }


# ---------------------------------------------------------------------------
# Generate Publication-Grade Figure 4
# ---------------------------------------------------------------------------
def plot_figure4(res6a: dict, res6b: dict, res6c: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.75))

    # Panel (a): (1+1)D Timeless & Spaceless Null-Space Wavepacket Slice
    ax = axes[0]
    x_grid = np.array(res6a["x_grid"])
    t_grid = np.array(res6a["t_grid"])
    ax.plot(x_grid, res6a["prob_exact_t0_row"], color=C_BLUE, lw=1.6, label=r"Exact $U(t_3,x)|\psi_0\rangle$ (spatial cut)")
    ax.plot(x_grid, res6a["prob_grid_t0_row"], "o", color=C_BLUE, mfc="white", ms=4.5, mew=1.2, label=r"Bulk $\ker(\hat{\mathcal{C}}_0)\cap\ker(\hat{\mathcal{C}}_1)$")
    ax.plot(t_grid, res6a["prob_exact_x0_col"], color=C_ORANGE, lw=1.6, ls="--", label=r"Exact $U(t,x_2)|\psi_0\rangle$ (temporal cut)")
    ax.plot(t_grid, res6a["prob_grid_x0_col"], "s", color=C_ORANGE, mfc="white", ms=4.0, mew=1.2, label=r"Bulk $\ker(\hat{\mathcal{C}}_0)\cap\ker(\hat{\mathcal{C}}_1)$")
    ax.set_xlabel(r"Emergent relational coordinate $x$ or $t$ (rad)")
    ax.set_ylabel(r"Boundary probability $|\langle 0|\mathcal{P}_{t,x}\Psi_{\mathrm{bulk}}\rangle|^2$")
    ax.set_title(r"(a) $(1+1)$D Timeless & Spaceless Bulk Solve")
    ax.set_ylim(0.0, 0.85)
    ax.grid(True, alpha=0.25, ls=":")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.4)
    g01 = res6a["g_FS_analytic"][0][1]
    ax.text(
        0.50, 0.56,
        f"576x576 null err: {res6a['max_state_err']:.1e}\n$g_{{01}}^{{\\mathrm{{FS}}}} = {g01:.3f}$ (err {res6a['max_qfi_err']:.1e})",
        transform=ax.transAxes, fontsize=6.4, ha="center", va="top",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.92),
    )

    # Panel (b): Bath-Compensated vs. Bare Gate Energy Drift + Asymmetric Born Inset
    ax = axes[1]
    t_vals = np.array(res6c["t_vals"])
    ax.plot(t_vals, res6c["dE_bare_hist"], color=C_ORANGE, lw=1.8, ls="--", label=r"Bare $\hat{\Pi}_{R,L}$ (violates $\dot{E}=0$)")
    ax.plot(t_vals, res6c["dE_comp_hist"], color=C_GREEN, lw=1.8, label=r"Bath-compensated $\hat{L}_{j,\omega}$ ($\dot{E}\equiv 0$)")
    ax.axhline(0.0, color=C_DARK, lw=0.7, ls=":")
    ax.set_xlabel(r"Dimensionless time $\gamma_{\mathrm{gate}} t$")
    ax.set_ylabel(r"Total energy drift $\Delta\langle\hat{H}_M + \hat{H}_E\rangle$")
    ax.set_title(r"(b) Gate Energy Conservation & Born Invariance")
    ax.set_ylim(-0.26, 0.06)
    ax.grid(True, alpha=0.25, ls=":")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.7)
    ax.text(
        0.97, 0.74,
        f"Asym. GKSL Born err: {res6b['max_p1_err']:.1e}\nOne-sided ($\\gamma_2=0$) err: {res6b['onesided_p1_err']:.1e}\nComp. $|\\Delta E|$ max: {res6c['max_abs_dE_comp_over_T']:.1e}",
        transform=ax.transAxes, fontsize=6.4, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.92),
    )

    plt.tight_layout(w_pad=1.6)
    fig.savefig(FIG_PDF)
    fig.savefig(FIG_PNG, dpi=300)
    plt.close(fig)


def main() -> None:
    res6a = verify_module6a_spaceless_nullspace()
    res6b = verify_module6b_asymmetric_born()
    res6c = verify_module6c_energy_conservation()
    res6d = verify_module6d_positivity_nogo()

    plot_figure4(res6a, res6b, res6c)

    summary = {
        "module6a_spaceless_nullspace": {k: v for k, v in res6a.items() if not isinstance(v, list) or k == "g_FS_analytic"},
        "module6b_asymmetric_born": {k: v for k, v in res6b.items() if not isinstance(v, list)},
        "module6c_energy_conservation": {k: v for k, v in res6c.items() if not isinstance(v, list)},
        "module6d_positivity_nogo": res6d,
    }
    JSON_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
