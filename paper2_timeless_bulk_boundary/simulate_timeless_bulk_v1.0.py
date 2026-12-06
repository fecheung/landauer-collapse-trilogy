# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "matplotlib>=3.8",
# ]
# ///
"""
Reproducible Verification & Figure Generation Suite for:
"Timeless Pre-Geometric Bulk-Boundary Quantum Mechanics:
 Structural Obstructions, Exact Projection Theorems, and Covariant Instrument Bounds"
(Cheung, 2026 — Paper 2, v1.0)

Zero-SciPy dependency (numpy>=1.26 + matplotlib>=3.8 only, headless Agg backend, fixed seed).
Executes five exact, non-circular numerical verification modules backing Propositions 1-4
and Theorems 1-5, writes a JSON verification manifest, and generates 3 publication-grade
two-panel vector figures (PDF + 300 DPI PNG).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Global Styling & Paths
# ---------------------------------------------------------------------------
SEED = 20261206
BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
JSON_OUT = BASE_DIR / "timeless_bulk_v1.0_results.json"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.0,
    "axes.titlesize": 9.4,
    "axes.labelsize": 9.0,
    "legend.fontsize": 7.6,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "lines.linewidth": 1.6,
    "axes.linewidth": 0.8,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_DARK = "#222222"
C_GRAY = "#666666"


def fmt_sci(val: float) -> str:
    if val == 0.0:
        return "0"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0 ** exp)
    return rf"{mant:.1f}\times 10^{{{exp}}}"


# ---------------------------------------------------------------------------
# Module 1: Theorem 1 — Non-Circular Page-Wootters Null-Space Solve & QFI
# ---------------------------------------------------------------------------
def verify_module1_page_wootters() -> dict:
    rng = np.random.default_rng(SEED)
    N_C = 128
    omega0 = 1.0
    T = 2.0 * np.pi / omega0
    dt = T / N_C
    t_grid = np.arange(N_C) * dt

    # Deterministic nontrivial 4x4 Hermitian H_S with commensurate spectrum {0, 1, 2, 3}
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    U_rot, _ = np.linalg.qr(A)
    E_vals = np.array([0.0, 1.0, 2.0, 3.0]) * omega0
    H_S = U_rot @ np.diag(E_vals) @ U_rot.conj().T
    H_S = 0.5 * (H_S + H_S.conj().T)

    # Initial system state |psi_0>
    psi0 = np.array(
        [0.65, 0.45 * np.exp(0.7j), 0.45 * np.exp(-0.9j), 0.4153311931459037],
        dtype=complex,
    )
    psi0 /= np.linalg.norm(psi0)

    # Exact discrete Fourier clock momentum P_C on periodic interval [0, T)
    m_vals = np.fft.fftfreq(N_C, d=1.0 / N_C)
    p_vals = m_vals * omega0
    F_mat = np.exp(1j * np.outer(t_grid, p_vals)) / np.sqrt(N_C)
    P_C = F_mat @ np.diag(p_vals) @ F_mat.conj().T
    P_C = 0.5 * (P_C + P_C.conj().T)

    # NON-CIRCULAR SOLVE: Assemble full 512x512 Hermitian constraint matrix C = P_C x I_S + I_C x H_S
    # and extract ker(C) via direct eigendecomposition, then fix boundary condition at t_0 = 0 only.
    C_mat = np.kron(P_C, np.eye(4, dtype=complex)) + np.kron(np.eye(N_C, dtype=complex), H_S)
    C_mat = 0.5 * (C_mat + C_mat.conj().T)
    evals_C, evecs_C = np.linalg.eigh(C_mat)
    null_mask = np.abs(evals_C) < 1e-10
    null_basis = evecs_C[:, null_mask]
    assert null_basis.shape == (N_C * 4, 4), f"Unexpected nullity: {null_basis.shape}"

    # Fix unique timeless bulk vector |Psi_bulk>> in ker(C) satisfying sqrt(N_C)*<t_0|Psi_bulk>> = |psi_0>
    M_t0 = np.sqrt(N_C) * null_basis[:4, :]
    alpha0 = np.linalg.solve(M_t0, psi0)
    Psi_bulk = null_basis @ alpha0

    # Constraint residual ||C |Psi_bulk>>||
    constraint_residual = float(np.linalg.norm(C_mat @ Psi_bulk))

    # Conditional boundary projections |psi_PW(t_n)> = sqrt(N_C) <t_n|_C |Psi_bulk>>
    Psi_mat = Psi_bulk.reshape(N_C, 4)
    psi_PW = np.sqrt(N_C) * Psi_mat

    # Independent reference: exact unitary Schrodinger evolution e^{-i H_S t_n} |psi_0>
    c_E = U_rot.conj().T @ psi0
    psi_exact = np.array([U_rot @ (c_E * np.exp(-1j * E_vals * t)) for t in t_grid])

    max_state_err = float(np.max(np.linalg.norm(psi_PW - psi_exact, axis=1)))
    norms_sq = np.sum(np.abs(psi_PW) ** 2, axis=1)
    max_norm_err = float(np.max(np.abs(norms_sq - 1.0)))

    # Spectral derivative d/dt = i P_C and Schrodinger residual ||i d/dt psi_PW - H_S psi_PW||
    dpsi_dt = 1j * (P_C @ psi_PW)
    schrodinger_res = float(np.max(np.linalg.norm(1j * dpsi_dt - (psi_PW @ H_S.T), axis=1)))

    # Emergent Fubini-Study / QFI clock metric on P(H_S): g_tt^FS = Re(<dpsi|dpsi> - |<psi|dpsi>|^2)
    g_tt_num = np.real(
        np.sum(dpsi_dt.conj() * dpsi_dt, axis=1)
        - np.abs(np.sum(psi_PW.conj() * dpsi_dt, axis=1)) ** 2
    )
    E_mean = float(np.real(psi0.conj() @ H_S @ psi0))
    E2_mean = float(np.real(psi0.conj() @ (H_S @ H_S) @ psi0))
    g_tt_exact = E2_mean - E_mean ** 2
    max_gtt_err = float(np.max(np.abs(g_tt_num - g_tt_exact)))

    # Stationary eigenstate gives g_tt^FS = 0 identically (also solved from ker(C))
    eig0 = U_rot[:, 1]
    Psi_eig = null_basis @ np.linalg.solve(M_t0, eig0)
    psi_eig = np.sqrt(N_C) * Psi_eig.reshape(N_C, 4)
    dpsi_eig = 1j * (P_C @ psi_eig)
    g_tt_eig_max = float(np.max(np.abs(np.real(
        np.sum(dpsi_eig.conj() * dpsi_eig, axis=1)
        - np.abs(np.sum(psi_eig.conj() * dpsi_eig, axis=1)) ** 2
    ))))

    # Non-circular isometric embedding check |<<Psi_0|Psi_1>>| = |<psi_0|psi_1>|
    psi1 = U_rot @ np.array([0.2, 0.7j, -0.5, 0.4898979485566356], dtype=complex)
    psi1 /= np.linalg.norm(psi1)
    Psi_bulk1 = null_basis @ np.linalg.solve(M_t0, psi1)
    isometry_err = float(abs(np.vdot(Psi_bulk, Psi_bulk1) - np.vdot(psi0, psi1)))

    assert constraint_residual < 1e-12, f"PW constraint failed: {constraint_residual}"
    assert schrodinger_res < 1e-12, f"Schrodinger residual failed: {schrodinger_res}"
    assert max_state_err < 1e-12, f"PW state error too large: {max_state_err}"
    assert max_norm_err < 1e-12
    assert max_gtt_err < 1e-11
    assert g_tt_eig_max < 1e-12
    assert isometry_err < 1e-12

    return {
        "N_C": N_C,
        "nullspace_dim": int(null_basis.shape[1]),
        "constraint_residual": constraint_residual,
        "schrodinger_residual": schrodinger_res,
        "max_state_err": max_state_err,
        "max_norm_err": max_norm_err,
        "g_tt_exact": g_tt_exact,
        "qfi_exact": 4.0 * g_tt_exact,
        "max_gtt_err": max_gtt_err,
        "g_tt_eigenstate_max": g_tt_eig_max,
        "isometry_err": isometry_err,
        "t_grid": t_grid,
        "probs_PW": np.abs(psi_PW) ** 2,
        "probs_exact": np.abs(psi_exact) ** 2,
        "g_tt_num": g_tt_num,
    }


# ---------------------------------------------------------------------------
# Module 2: Theorem 2 — Hopf Fibration S^1 -> S^3 -> S^2, FHS c_1, & SL(2,C)
# ---------------------------------------------------------------------------
def verify_module2_hopf_and_sl2c() -> dict:
    rng = np.random.default_rng(SEED + 1)
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    I2 = np.eye(2, dtype=complex)

    # 1. Hopf map pi(chi) = chi^dag sigma chi : S^3 -> S^2 invariance & unit norm
    max_norm_s2_err = 0.0
    max_u1_invar_err = 0.0
    for _ in range(500):
        chi = rng.normal(size=2) + 1j * rng.normal(size=2)
        chi /= np.linalg.norm(chi)
        theta = rng.uniform(0, 2 * np.pi)
        chi_rot = np.exp(1j * theta) * chi
        n1 = np.array([np.real(chi.conj() @ s @ chi) for s in (sx, sy, sz)])
        n2 = np.array([np.real(chi_rot.conj() @ s @ chi_rot) for s in (sx, sy, sz)])
        max_norm_s2_err = max(max_norm_s2_err, abs(np.linalg.norm(n1) - 1.0))
        max_u1_invar_err = max(max_u1_invar_err, float(np.linalg.norm(n1 - n2)))

    # 2. Discrete Pancharatnam-Berry phase along latitude circles on S^2 lifted to S^3
    M_loop = 2000
    phis = np.linspace(0.0, 2.0 * np.pi, M_loop, endpoint=False)
    thetas = np.linspace(0.05, np.pi - 0.05, 45)
    gamma_num = []
    gamma_exact = []
    for th in thetas:
        chis = np.column_stack([
            np.full(M_loop, np.cos(th / 2.0), dtype=complex),
            np.exp(1j * phis) * np.sin(th / 2.0),
        ])
        overlaps = np.sum(chis.conj() * np.roll(chis, -1, axis=0), axis=1)
        g_b = -float(np.sum(np.angle(overlaps)))
        gamma_num.append(g_b)
        gamma_exact.append(-np.pi * (1.0 - np.cos(th)))
    gamma_num = np.array(gamma_num)
    gamma_exact = np.array(gamma_exact)
    max_berry_err = float(np.max(np.abs(gamma_num - gamma_exact)))

    # Equator loop (theta = pi/2, Omega = 2*pi => gamma_B = -pi => e^{i gamma_B} = -1)
    chis_eq = np.column_stack([
        np.full(M_loop, 1.0 / np.sqrt(2.0), dtype=complex),
        np.exp(1j * phis) / np.sqrt(2.0),
    ])
    overlaps_eq = np.sum(chis_eq.conj() * np.roll(chis_eq, -1, axis=0), axis=1)
    gamma_eq = -float(np.sum(np.angle(overlaps_eq)))
    equator_sign_err = abs(np.exp(1j * gamma_eq) - (-1.0))

    # 3. Exact gauge-invariant Fukui-Hatsugai-Suzuki (FHS) discrete plaquette Chern number
    # Computed directly from spinors chi(theta, phi) on S^2 (zero np.trapezoid; NumPy 1.26 safe)
    N_th, N_ph = 64, 128
    th_mesh = np.linspace(0.0, np.pi, N_th + 1)
    ph_mesh = np.linspace(0.0, 2.0 * np.pi, N_ph, endpoint=False)
    # Build spinor field on (N_th+1) x N_ph grid
    grid_chi = np.zeros((N_th + 1, N_ph, 2), dtype=complex)
    for i, th in enumerate(th_mesh):
        grid_chi[i, :, 0] = np.cos(th / 2.0)
        grid_chi[i, :, 1] = np.exp(1j * ph_mesh) * np.sin(th / 2.0)

    # Plaquette flux F_{ij} = -arg(<00|10><10|11><11|01><01|00>) for counterclockwise (dtheta, dphi)
    flux_sum = 0.0
    for i in range(N_th):
        for j in range(N_ph):
            jn = (j + 1) % N_ph
            c00 = grid_chi[i, j]
            c10 = grid_chi[i + 1, j]
            c11 = grid_chi[i + 1, jn]
            c01 = grid_chi[i, jn]
            U_plaq = np.vdot(c00, c10) * np.vdot(c10, c11) * np.vdot(c11, c01) * np.vdot(c01, c00)
            flux_sum += -float(np.angle(U_plaq))
    c1_fhs = flux_sum / (2.0 * np.pi)
    c1_err = abs(c1_fhs - (-1.0))

    # SU(2) 2pi and 4pi holonomy
    U_2pi = np.cos(np.pi) * I2 - 1j * np.sin(np.pi) * sz
    U_4pi = np.cos(2.0 * np.pi) * I2 - 1j * np.sin(2.0 * np.pi) * sz
    su2_2pi_err = float(np.linalg.norm(U_2pi + I2))
    su2_4pi_err = float(np.linalg.norm(U_4pi - I2))

    # 4. Relativistic SL(2,C) chiral boost splitting vs compact SU(2) & Weyl-vs-Dirac rest limit
    alpha_z_W = np.block([[-sz, np.zeros((2, 2))], [np.zeros((2, 2)), sz]])
    beta_W = np.block([[np.zeros((2, 2)), I2], [I2, np.zeros((2, 2))]])
    U_W2D = (1.0 / np.sqrt(2.0)) * np.block([[I2, I2], [-I2, I2]])
    beta_D = U_W2D @ beta_W @ U_W2D.conj().T
    dirac_beta_err = float(
        np.linalg.norm(beta_D - np.block([[I2, np.zeros((2, 2))], [np.zeros((2, 2)), -I2]]))
    )

    eta_grid = np.linspace(0.0, 3.0, 301)
    w_KL = np.zeros_like(eta_grid)
    w_KR = np.zeros_like(eta_grid)
    w_D_up = np.zeros_like(eta_grid)
    w_D_lo = np.zeros_like(eta_grid)
    max_dirac_eig_err = 0.0

    psi_rest_W = np.array([1.0, 0.0, 1.0, 0.0], dtype=complex) / np.sqrt(2.0)

    for idx, eta in enumerate(eta_grid):
        BL = np.diag([np.exp(-0.5 * eta), np.exp(+0.5 * eta)])
        BR = np.diag([np.exp(+0.5 * eta), np.exp(-0.5 * eta)])
        S_W = np.block([[BL, np.zeros((2, 2))], [np.zeros((2, 2)), BR]])
        psi_W = S_W @ psi_rest_W
        psi_W_norm = psi_W / np.linalg.norm(psi_W)

        H_W = np.sinh(eta) * alpha_z_W + beta_W
        eig_err = float(np.linalg.norm(H_W @ psi_W_norm - np.cosh(eta) * psi_W_norm))
        max_dirac_eig_err = max(max_dirac_eig_err, eig_err)

        w_KL[idx] = float(np.sum(np.abs(psi_W_norm[:2]) ** 2))
        w_KR[idx] = float(np.sum(np.abs(psi_W_norm[2:]) ** 2))

        psi_D_norm = U_W2D @ psi_W_norm
        w_D_up[idx] = float(np.sum(np.abs(psi_D_norm[:2]) ** 2))
        w_D_lo[idx] = float(np.sum(np.abs(psi_D_norm[2:]) ** 2))

    # Compact SU(2) rotation leaves ||K_L||^2 = ||K_R||^2 = 0.50 identically
    max_su2_chiral_drift = 0.0
    for _ in range(100):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        ang = rng.uniform(0, 4 * np.pi)
        U_su2 = np.cos(ang / 2.0) * I2 - 1j * np.sin(ang / 2.0) * (
            axis[0] * sx + axis[1] * sy + axis[2] * sz
        )
        S_rot = np.block([[U_su2, np.zeros((2, 2))], [np.zeros((2, 2)), U_su2]])
        psi_r = S_rot @ psi_rest_W
        max_su2_chiral_drift = max(max_su2_chiral_drift, abs(np.sum(np.abs(psi_r[:2]) ** 2) - 0.5))

    assert max_norm_s2_err < 1e-14
    assert max_u1_invar_err < 1e-14
    assert max_berry_err < 1e-5
    assert equator_sign_err < 1e-14
    assert c1_err < 1e-13, f"FHS Chern number failed: {c1_fhs} (err {c1_err})"
    assert su2_2pi_err < 1e-14 and su2_4pi_err < 1e-14
    assert dirac_beta_err < 1e-14
    assert max_dirac_eig_err < 1e-13
    assert max_su2_chiral_drift < 1e-14

    return {
        "max_norm_s2_err": max_norm_s2_err,
        "max_u1_invar_err": max_u1_invar_err,
        "max_berry_err": max_berry_err,
        "gamma_equator": gamma_eq,
        "equator_sign_err": float(equator_sign_err),
        "chern_c1": c1_fhs,
        "c1_err": c1_err,
        "su2_2pi_err": su2_2pi_err,
        "su2_4pi_err": su2_4pi_err,
        "dirac_beta_err": dirac_beta_err,
        "max_dirac_eig_err": max_dirac_eig_err,
        "max_su2_chiral_drift": max_su2_chiral_drift,
        "rest_weyl_KL": float(w_KL[0]),
        "rest_dirac_upper": float(w_D_up[0]),
        "eta_grid": eta_grid,
        "w_KL": w_KL,
        "w_KR": w_KR,
        "w_D_up": w_D_up,
        "w_D_lo": w_D_lo,
    }


# ---------------------------------------------------------------------------
# Module 3: No-Go 2 & Theorem 3 — QED Toy Fock Model & Unruh-Bogoliubov KMS
# ---------------------------------------------------------------------------
def verify_module3_qed_and_unruh() -> dict:
    I2 = np.eye(2, dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    sp = np.array([[0, 0], [1, 0]], dtype=complex)
    sm = sp.T

    def kron3(a, b, c):
        return np.kron(np.kron(a, b), c)

    c1_f = kron3(sm, I2, I2)
    c2_f = kron3(sz, sm, I2)
    d_f = kron3(sz, sz, sm)

    n_max = 16
    dim_b = n_max + 1
    I_f = np.eye(8, dtype=complex)
    I_b = np.eye(dim_b, dtype=complex)
    a_b = np.zeros((dim_b, dim_b), dtype=complex)
    for n in range(1, dim_b):
        a_b[n - 1, n] = math.sqrt(n)

    c1 = np.kron(c1_f, I_b)
    c2 = np.kron(c2_f, I_b)
    d = np.kron(d_f, I_b)
    a = np.kron(I_f, a_b)

    ac_err = float(
        np.linalg.norm(c1 @ c2 + c2 @ c1)
        + np.linalg.norm(c1 @ d + d @ c1)
        + np.linalg.norm(c1 @ c1.conj().T + c1.conj().T @ c1 - np.eye(8 * dim_b))
    )

    N_c1 = c1.conj().T @ c1
    N_c2 = c2.conj().T @ c2
    N_d = d.conj().T @ d
    N_a = a.conj().T @ a

    N_tot = N_c1 + N_c2 + N_d + N_a
    N_v32 = N_c1 + N_c2 + N_a
    Q_EM = N_c1 + N_c2 - N_d
    F_num = np.round(np.real(np.diag(N_c1 + N_c2 + N_d))).astype(int)
    P_F = np.diag((-1.0) ** F_num).astype(complex)

    E1, E2, Ed, omega = 0.40, 1.40, 0.60, 1.00
    g_em, g_pair, g_cr = 0.45, 0.45, 0.25
    H0 = E1 * N_c1 + E2 * N_c2 + Ed * N_d + omega * N_a
    H_em = g_em * (c2.conj().T @ c1 @ a + c1.conj().T @ c2 @ a.conj().T)
    H_pair = g_pair * (c2.conj().T @ d.conj().T @ a + a.conj().T @ d @ c2)
    H_cr = g_cr * (c2.conj().T @ c1 @ a.conj().T + c1.conj().T @ c2 @ a)
    H = H0 + H_em + H_pair + H_cr
    H = 0.5 * (H + H.conj().T)

    comm_Q = float(np.linalg.norm(Q_EM @ H - H @ Q_EM))
    comm_PF = float(np.linalg.norm(P_F @ H - H @ P_F))
    comm_Ntot = float(np.linalg.norm(N_tot @ H - H @ N_tot))
    comm_Nv32 = float(np.linalg.norm(N_v32 @ H - H @ N_v32))

    vac = np.zeros(8 * dim_b, dtype=complex)
    vac[0] = 1.0
    psi0 = c2.conj().T @ vac
    psi0 /= np.linalg.norm(psi0)

    evals, evecs = np.linalg.eigh(H)
    c_init = evecs.conj().T @ psi0

    t_qed = np.linspace(0.0, 12.0, 301)
    exp_Ntot = np.zeros_like(t_qed)
    exp_Na = np.zeros_like(t_qed)
    exp_Nd = np.zeros_like(t_qed)
    exp_Q = np.zeros_like(t_qed)
    exp_PF = np.zeros_like(t_qed)
    max_trunc_prob = 0.0
    max_trace_err = 0.0

    proj_top = np.zeros(8 * dim_b)
    for f_idx in range(8):
        proj_top[f_idx * dim_b + n_max] = 1.0

    for idx, t in enumerate(t_qed):
        psi_t = evecs @ (c_init * np.exp(-1j * evals * t))
        exp_Ntot[idx] = float(np.real(psi_t.conj() @ N_tot @ psi_t))
        exp_Na[idx] = float(np.real(psi_t.conj() @ N_a @ psi_t))
        exp_Nd[idx] = float(np.real(psi_t.conj() @ N_d @ psi_t))
        exp_Q[idx] = float(np.real(psi_t.conj() @ Q_EM @ psi_t))
        exp_PF[idx] = float(np.real(psi_t.conj() @ P_F @ psi_t))
        max_trace_err = max(max_trace_err, abs(float(np.real(np.vdot(psi_t, psi_t))) - 1.0))
        max_trunc_prob = max(max_trunc_prob, float(np.sum(proj_top * (np.abs(psi_t) ** 2))))

    max_Q_drift = float(np.max(np.abs(exp_Q - 1.0)))
    max_PF_drift = float(np.max(np.abs(exp_PF - (-1.0))))
    Ntot_min = float(np.min(exp_Ntot))
    Ntot_max = float(np.max(exp_Ntot))
    Nd_max = float(np.max(exp_Nd))

    # Regulated free-field single-mode bosonic Rindler-Minkowski two-mode squeezed vacuum
    n_U = 120
    n_idx = np.arange(n_U + 1, dtype=float)
    u_grid = np.linspace(0.4, 6.0, 200)
    N_R_num = np.zeros_like(u_grid)
    N_R_planck = np.zeros_like(u_grid)
    S_R_num = np.zeros_like(u_grid)
    S_R_exact = np.zeros_like(u_grid)
    global_purity_err = 0.0

    for i, u in enumerate(u_grid):
        coeffs = math.sqrt(1.0 - math.exp(-u)) * np.exp(-0.5 * n_idx * u)
        probs = coeffs ** 2
        global_purity_err = max(global_purity_err, abs(float(np.sum(probs)) ** 2 - 1.0))
        N_R_num[i] = float(np.sum(n_idx * probs))
        N_R_planck[i] = 1.0 / math.expm1(u)
        nz = probs > 1e-300
        S_R_num[i] = float(-np.sum(probs[nz] * np.log(probs[nz])))
        S_R_exact[i] = u / math.expm1(u) - math.log(1.0 - math.exp(-u))

    max_planck_err = float(np.max(np.abs(N_R_num - N_R_planck)))
    max_entropy_err = float(np.max(np.abs(S_R_num - S_R_exact)))

    assert ac_err < 1e-14
    assert comm_Q < 1e-14 and comm_PF < 1e-14
    assert comm_Ntot > 1.0
    assert max_Q_drift < 1e-13 and max_PF_drift < 1e-13
    assert max_trace_err < 1e-13
    assert max_trunc_prob < 1e-9
    assert max_planck_err < 1e-12
    assert max_entropy_err < 1e-12
    assert global_purity_err < 1e-13

    return {
        "ac_err": ac_err,
        "comm_Q": comm_Q,
        "comm_PF": comm_PF,
        "comm_Ntot": comm_Ntot,
        "comm_Nv32": comm_Nv32,
        "max_Q_drift": max_Q_drift,
        "max_PF_drift": max_PF_drift,
        "max_trace_err": max_trace_err,
        "max_trunc_prob": max_trunc_prob,
        "Ntot_min": Ntot_min,
        "Ntot_max": Ntot_max,
        "Nd_max": Nd_max,
        "t_qed": t_qed,
        "exp_Ntot": exp_Ntot,
        "exp_Na": exp_Na,
        "exp_Nd": exp_Nd,
        "exp_Q": exp_Q,
        "u_grid": u_grid,
        "N_R_num": N_R_num,
        "N_R_planck": N_R_planck,
        "S_R_num": S_R_num,
        "S_R_exact": S_R_exact,
        "max_planck_err": max_planck_err,
        "max_entropy_err": max_entropy_err,
        "global_purity_err": global_purity_err,
    }


# ---------------------------------------------------------------------------
# Module 4: No-Go 4 & Theorem 4 — Bell-CHSH S=2*sqrt(2) & Born Completion
# ---------------------------------------------------------------------------
def verify_module4_bell_and_born() -> dict:
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    I2 = np.eye(2, dtype=complex)

    psi_singlet = np.array([0.0, 1.0, -1.0, 0.0], dtype=complex) / np.sqrt(2.0)
    rho_bulk = np.outer(psi_singlet, psi_singlet.conj())

    def proj_axis(angle: float, outcome: int) -> np.ndarray:
        op = math.cos(angle) * sz + math.sin(angle) * sx
        return 0.5 * (I2 + outcome * op)

    def instr_A(rho: np.ndarray, angle: float, outcome: int) -> np.ndarray:
        K = np.kron(proj_axis(angle, outcome), I2)
        return K @ rho @ K.conj().T

    def instr_B(rho: np.ndarray, angle: float, outcome: int) -> np.ndarray:
        K = np.kron(I2, proj_axis(angle, outcome))
        return K @ rho @ K.conj().T

    theta_grid = np.linspace(0.0, np.pi, 361)
    S_vals = np.zeros_like(theta_grid)
    max_comm_err = 0.0
    max_nosig_err = 0.0

    for idx, th in enumerate(theta_grid):
        a_ang = [0.0, 2.0 * th]
        b_ang = [th, 3.0 * th]
        E_mat = np.zeros((2, 2))
        marg_A = np.zeros((2, 2))
        for ix, al in enumerate(a_ang):
            for iy, be in enumerate(b_ang):
                p_a_plus = 0.0
                corr = 0.0
                for a_out in (+1, -1):
                    for b_out in (+1, -1):
                        rho_AB = instr_A(instr_B(rho_bulk, be, b_out), al, a_out)
                        rho_BA = instr_B(instr_A(rho_bulk, al, a_out), be, b_out)
                        max_comm_err = max(max_comm_err, float(np.linalg.norm(rho_AB - rho_BA)))
                        p = float(np.real(np.trace(rho_AB)))
                        corr += a_out * b_out * p
                        if a_out == +1:
                            p_a_plus += p
                E_mat[ix, iy] = corr
                marg_A[ix, iy] = p_a_plus
            max_nosig_err = max(max_nosig_err, abs(marg_A[ix, 0] - marg_A[ix, 1]))
        S_vals[idx] = abs(E_mat[0, 0] + E_mat[1, 0] + E_mat[1, 1] - E_mat[0, 1])

    idx_peak = int(np.argmin(np.abs(theta_grid - np.pi / 4.0)))
    S_peak = float(S_vals[idx_peak])
    tsirelson_err = abs(S_peak - 2.0 * math.sqrt(2.0))

    p_ab_pp = float(np.real(np.trace(instr_A(instr_B(rho_bulk, 0.0, +1), 0.0, +1))))
    p_b_p = float(np.real(np.trace(instr_B(rho_bulk, 0.0, +1))))
    p_a_p = float(np.real(np.trace(instr_A(rho_bulk, 0.0, +1))))
    oi_violation = abs((p_ab_pp / p_b_p) - p_a_p)

    # Verify bounded bath-isometry (2-level unitary bath rotation) Kraus completion sum_k K_k^dag K_k = I
    theta_disp = 0.85
    V_bath = np.array(
        [[math.cos(theta_disp), -math.sin(theta_disp)], [math.sin(theta_disp), math.cos(theta_disp)]],
        dtype=complex,
    )
    P0 = np.diag([1.0, 0.0]).astype(complex)
    P1 = np.diag([0.0, 1.0]).astype(complex)
    K0 = np.kron(P0, V_bath)
    K1 = np.kron(P1, V_bath.conj().T)
    kraus_tp_err = float(np.linalg.norm(K0.conj().T @ K0 + K1.conj().T @ K1 - np.eye(4)))

    ratios = np.logspace(-2.0, 2.0, 401)
    p1_a, p1_b = 0.30, 0.50
    P_haz_a = (p1_a * ratios) / (p1_a * ratios + (1.0 - p1_a))
    P_haz_b = (p1_b * ratios) / (p1_b * ratios + (1.0 - p1_b))
    # Compute exact Kraus branching probabilities directly from K0 on rho_M x rho_bath
    rho_bath_0 = np.diag([1.0, 0.0]).astype(complex)
    rho_a = np.kron(np.diag([p1_a, 1.0 - p1_a]).astype(complex), rho_bath_0)
    rho_b = np.kron(np.diag([p1_b, 1.0 - p1_b]).astype(complex), rho_bath_0)
    p_kraus_a_val = float(np.real(np.trace(K0.conj().T @ K0 @ rho_a)))
    p_kraus_b_val = float(np.real(np.trace(K0.conj().T @ K0 @ rho_b)))
    P_kraus_a = np.full_like(ratios, p_kraus_a_val)
    P_kraus_b = np.full_like(ratios, p_kraus_b_val)
    P_sat_a = 1.0 - 2.0 ** (-1.0 * p1_a)
    P_sat_b = 1.0 - 2.0 ** (-1.0 * p1_b)

    assert max_comm_err < 1e-14
    assert max_nosig_err < 1e-14
    assert tsirelson_err < 1e-14
    assert abs(oi_violation - 0.5) < 1e-14
    assert kraus_tp_err < 1e-14

    return {
        "S_peak": S_peak,
        "tsirelson_err": tsirelson_err,
        "max_comm_err": max_comm_err,
        "max_nosig_err": max_nosig_err,
        "oi_violation": oi_violation,
        "kraus_tp_err": kraus_tp_err,
        "theta_grid": theta_grid,
        "S_vals": S_vals,
        "ratios": ratios,
        "P_haz_a": P_haz_a,
        "P_haz_b": P_haz_b,
        "P_kraus_a": P_kraus_a,
        "P_kraus_b": P_kraus_b,
        "P_sat_a": P_sat_a,
        "P_sat_b": P_sat_b,
        "haz_min_a": float(P_haz_a[0]),
        "haz_max_a": float(P_haz_a[-1]),
    }


# ---------------------------------------------------------------------------
# Module 5: No-Go 3 & Theorem 5 — Brouwer-Montina Dimension & PBR Basis
# ---------------------------------------------------------------------------
def verify_module5_pbr_dimension() -> dict:
    # Real manifold dimension of CP^{d-1} is 2d - 2.
    # For d = 3 (CP^2, dim 4), continuous injection into S^1 x S^3 ALSO fails topologically
    # because both are closed connected 4-manifolds with pi_1(CP^2)=0 != Z = pi_1(S^1 x S^3).
    dim_v32 = 4
    systems = [
        ("1 qubit", 2),
        ("1 qutrit", 3),
        ("2 qubits", 4),
        ("3 qubits", 8),
        ("4 qubits", 16),
        ("10 qubits", 1024),
    ]
    dim_table = []
    for name, d in systems:
        req = 2 * d - 2
        dim_table.append({
            "system": name,
            "hilbert_dim": d,
            "required_real_dim": req,
            "v32_dim": dim_v32,
            "dim_bound_satisfied": req <= dim_v32,
            "continuous_embedding_into_S1xS3": d <= 2,
        })

    s0 = np.array([1.0, 0.0], dtype=complex)
    sp = np.array([1.0, 1.0], dtype=complex) / math.sqrt(2.0)
    sm = np.array([1.0, -1.0], dtype=complex) / math.sqrt(2.0)
    s1 = np.array([0.0, 1.0], dtype=complex)

    xi_1 = (np.kron(s0, s1) + np.kron(s1, s0)) / math.sqrt(2.0)
    xi_2 = (np.kron(s0, sm) + np.kron(s1, sp)) / math.sqrt(2.0)
    xi_3 = (np.kron(sp, s1) + np.kron(sm, s0)) / math.sqrt(2.0)
    xi_4 = (np.kron(sp, sm) + np.kron(sm, sp)) / math.sqrt(2.0)

    basis = np.column_stack([xi_1, xi_2, xi_3, xi_4])
    unitarity_err = float(np.linalg.norm(basis.conj().T @ basis - np.eye(4)))
    preps = [np.kron(s0, s0), np.kron(s0, sp), np.kron(sp, s0), np.kron(sp, sp)]
    pbr_zero_probs = [float(abs(np.vdot(basis[:, k], preps[k])) ** 2) for k in range(4)]
    max_pbr_zero = max(pbr_zero_probs)

    assert unitarity_err < 1e-14
    assert max_pbr_zero < 1e-29

    return {
        "dim_table": dim_table,
        "pbr_basis_unitarity_err": unitarity_err,
        "pbr_max_forbidden_prob": max_pbr_zero,
    }


# ---------------------------------------------------------------------------
# Figure Generation (Zero Overlap, Zero Spine Clipping, Publication Polish)
# ---------------------------------------------------------------------------
def make_fig1(m1: dict, m2: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.15), dpi=300)
    fig.subplots_adjust(wspace=0.28)

    # --- Panel (a): Non-Circular Page-Wootters Timeless Bulk Projection ---
    t_pi = m1["t_grid"] / np.pi
    probs_ex = m1["probs_exact"]
    probs_pw = m1["probs_PW"]
    step = 6

    ax1.plot(t_pi, probs_ex[:, 0], color=C_BLUE, lw=1.6, label=r"$|0\rangle$ (lines: exact)")
    ax1.plot(t_pi[::step], probs_pw[::step, 0], "o", color=C_BLUE, ms=3.4, mfc="white", mew=1.0)
    ax1.plot(t_pi, probs_ex[:, 1], color=C_ORANGE, lw=1.6, label=r"$|1\rangle$ (markers: PW)")
    ax1.plot(t_pi[::step], probs_pw[::step, 1], "s", color=C_ORANGE, ms=3.2, mfc="white", mew=1.0)
    ax1.plot(t_pi, probs_ex[:, 2], color=C_GREEN, lw=1.4, ls="--", label=r"$|2\rangle$ projection")
    ax1.plot(t_pi[::step], probs_pw[::step, 2], "^", color=C_GREEN, ms=3.2, mfc="white", mew=0.9)

    ax1.set_xlim(-0.05, 2.05)
    ax1.set_ylim(-0.04, 1.08)
    ax1.set_xlabel(r"Conditional clock reading $\omega_0 t / \pi$")
    ax1.set_ylabel(r"Boundary prob. $P_j(t) = |\langle j|\mathcal{P}_t\Psi_{\mathrm{bulk}}\rangle|^2$")
    ax1.set_title(r"(a) Timeless constraint $\hat{\mathcal{C}}|\Psi_{\mathrm{bulk}}\rangle\!\rangle = 0$", pad=6)
    ax1.grid(True, ls=":", alpha=0.45)

    ax1.legend(loc="upper left", frameon=True, framealpha=0.94,
               edgecolor="#cccccc", handlelength=1.5, borderpad=0.30, fontsize=6.9)
    ax1.text(
        0.98, 0.96,
        f"$\\|\\hat{{\\mathcal{{C}}}}|\\Psi\\rangle\\!\\rangle\\| = {fmt_sci(m1['constraint_residual'])}$\n"
        f"$g_{{tt}}^{{\\mathrm{{FS}}}} = {m1['g_tt_exact']:.3f}\\,\\omega_0^2$",
        transform=ax1.transAxes, ha="right", va="top", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8f8f8", edgecolor="#bbbbbb", lw=0.7),
    )

    # --- Panel (b): SL(2,C) Chiral Boost Split vs Compact SU(2) & Weyl-Dirac Rest Limit ---
    eta = m2["eta_grid"]
    ax2.plot(eta, m2["w_KR"], color=C_BLUE, lw=1.8, label=r"Weyl $\|K_R\|^2/\|\Psi\|^2$")
    ax2.plot(eta, m2["w_KL"], color=C_ORANGE, lw=1.8, label=r"Weyl $\|K_L\|^2/\|\Psi\|^2$")
    ax2.plot(eta, m2["w_D_up"], color=C_GREEN, lw=1.6, ls="--", label=r"Dirac upper $\|\varphi_{\mathrm{up}}\|^2/\|\Psi\|^2$")
    ax2.axhline(0.5, color=C_GRAY, lw=1.1, ls=":", label=r"Compact $SU(2)\cong S^3$")

    ax2.scatter([0.0, 0.0], [0.5, 1.0], color=[C_ORANGE, C_GREEN], s=26, zorder=5)
    ax2.annotate(
        r"Rest ($\eta=0$): $\|\varphi_{\mathrm{up}}\|^2 = 1.00$",
        xy=(0.04, 1.00), xytext=(0.56, 1.06),
        fontsize=6.8, color=C_GREEN, va="center",
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.8),
    )
    ax2.annotate(
        "Weyl rest:\n" + r"$\|K_L\|^2 = \|K_R\|^2$" + "\n" + r"$= 0.50$",
        xy=(0.015, 0.48), xytext=(-0.03, 0.00),
        fontsize=6.4, color=C_ORANGE, va="bottom",
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.8),
    )

    ax2.set_xlim(-0.09, 3.05)
    ax2.set_ylim(-0.04, 1.16)
    ax2.set_xlabel(r"Lorentz boost rapidity $\eta = \operatorname{artanh}(v/c)$")
    ax2.set_ylabel(r"Normalized spinor weight")
    ax2.set_title(r"(b) $SL(2,\mathbb{C})$ chiral boost vs. $SU(2)\cong S^3$", pad=6)
    ax2.grid(True, ls=":", alpha=0.45)
    # Placed cleanly in empty band y in [0.16, 0.47], x in [1.35, 3.0] — zero curve overlap
    ax2.legend(loc="lower right", bbox_to_anchor=(0.99, 0.14), frameon=True, framealpha=0.95,
               edgecolor="#cccccc", handlelength=1.4, borderpad=0.28, fontsize=6.6)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_timeless_pw_and_hopf.{ext}", dpi=300)
    plt.close(fig)


def make_fig2(m3: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.15), dpi=300)
    fig.subplots_adjust(wspace=0.30)

    # --- Panel (a): Unitary Interacting QED Toy Model ---
    t = m3["t_qed"]
    ax1.plot(t, m3["exp_Ntot"], color=C_ORANGE, lw=1.8, label=r"Total $\langle \hat{N}_{\mathrm{tot}}\rangle$")
    ax1.plot(t, m3["exp_Na"], color=C_SKY, lw=1.5, ls="--", label=r"Photons $\langle \hat{N}_\gamma\rangle$")
    ax1.plot(t, m3["exp_Nd"], color=C_PURPLE, lw=1.5, ls="-.", label=r"Antifermions $\langle \hat{N}_{e^+}\rangle$")
    ax1.plot(t, m3["exp_Q"], color=C_BLUE, lw=2.0, label=r"Charge $\langle \hat{Q}_{\mathrm{EM}}\rangle/q$")

    ax1.set_xlim(0.0, 12.0)
    ax1.set_ylim(-0.10, 3.65)
    ax1.set_xlabel(r"Dimensionless time $\omega t$ (strictly unitary, $\dot{S}=0$)")
    ax1.set_ylabel(r"Expectation value")
    ax1.set_title(r"(a) Interacting QED Fock sector ($\dot{S}=0$)", pad=6)
    ax1.grid(True, ls=":", alpha=0.45)
    ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94,
               edgecolor="#cccccc", handlelength=1.4, columnspacing=0.8, borderpad=0.28, fontsize=6.9)
    ax1.text(
        0.50, 0.77,
        f"$\\max|\\Delta Q/q| = \\max|\\Delta(-1)^F| = {fmt_sci(m3['max_Q_drift'])}$",
        transform=ax1.transAxes, ha="center", va="top", fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#f8f8f8", edgecolor="#bbbbbb", lw=0.7),
    )

    # --- Panel (b): Regulated Single-Mode Rindler-Minkowski Unruh-Bogoliubov Compatibility ---
    u = m3["u_grid"]
    step = 10
    ax2.semilogy(u, m3["N_R_planck"], color=C_ORANGE, lw=1.8, label=r"Planck KMS $(e^u - 1)^{-1}$")
    ax2.semilogy(u[::step], m3["N_R_num"][::step], "o", color=C_ORANGE, ms=3.4, mfc="white", mew=1.0,
                 label=r"Rindler $\langle \hat{N}_R\rangle$ from $|\Omega_M\rangle$")
    ax2.semilogy(u, m3["S_R_exact"], color=C_BLUE, lw=1.6, ls="--", marker="s", markevery=step,
                 ms=3.1, mfc="white", mew=0.9, label=r"Mode entropy $S(\hat{\rho}_{R,\omega})/k_B$")
    ax2.axhline(1.0, color=C_GREEN, lw=1.4, ls=":", label=r"Global purity $\operatorname{Tr}(\hat{\rho}_{\mathrm{global}}^2)\equiv 1$")

    ax2.set_xlim(0.25, 6.15)
    ax2.set_ylim(1.2e-3, 48.0)
    ax2.set_xlabel(r"Unruh ratio $u = \hbar\omega/(k_B T_U) = 2\pi c\omega / a$")
    ax2.set_ylabel(r"Mode occupancy / entropy / purity")
    ax2.set_title("(b) Unruh\u2013Bogoliubov Rindler mode ($\\hat{Q}_{\\mathrm{global}}=0$)", pad=6)
    ax2.grid(True, which="both", ls=":", alpha=0.40)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94,
               edgecolor="#cccccc", handlelength=1.5, borderpad=0.30, fontsize=6.8)
    ax2.annotate(
        r"Inertial limit ($a\!\to\!0$):" + "\n" + r"$\langle \hat{N}_R\rangle \to 0$",
        xy=(5.45, 4.3e-3), xytext=(1.30, 2.2e-3),
        fontsize=6.9, color=C_DARK,
        arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.8),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#f8f8f8", edgecolor="#cccccc", lw=0.6),
    )

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_qft_charge_and_unruh.{ext}", dpi=300)
    plt.close(fig)


def make_fig3(m4: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.15), dpi=300)
    fig.subplots_adjust(wspace=0.28)

    # --- Panel (a): Algebraic Bell-CHSH Sweep ---
    th_pi = m4["theta_grid"] / np.pi
    ax1.plot(th_pi, m4["S_vals"], color=C_BLUE, lw=1.9, label=r"Singlet $S(\theta)$")
    ax1.axhline(2.0, color=C_ORANGE, lw=1.4, ls="--", label=r"Bell ($S=2$)")
    ax1.axhline(2.0 * math.sqrt(2.0), color=C_GREEN, lw=1.3, ls=":", label=r"Tsirelson ($2\sqrt{2}$)")
    ax1.fill_between(th_pi, 2.0, np.maximum(m4["S_vals"], 2.0), color=C_BLUE, alpha=0.14)
    ax1.scatter([0.25, 0.75], [2.0 * math.sqrt(2.0), 2.0 * math.sqrt(2.0)], color=C_BLUE, s=28, zorder=5)

    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 3.95)
    ax1.set_xlabel(r"Measurement angle ratio $\theta / \pi$")
    ax1.set_ylabel(r"CHSH parameter $S(\theta)$")
    ax1.set_title("(a) Microcausal Bell\u2013CHSH ($[\\mathcal{I}_A,\\mathcal{I}_B]=0$)", pad=6)
    ax1.grid(True, ls=":", alpha=0.45)
    # 2-column legend stays comfortably inside both vertical spines
    ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94,
               edgecolor="#cccccc", handlelength=1.3, columnspacing=0.8, borderpad=0.26, fontsize=6.8)
    ax1.text(
        0.04, 0.06,
        f"$S(\\pi/4) = {m4['S_peak']:.4f}$\n"
        f"No-sig. $< 10^{{-15}}$",
        transform=ax1.transAxes, ha="left", va="bottom", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8f8f8", edgecolor="#bbbbbb", lw=0.7),
    )

    # --- Panel (b): Born-Rule Distortion vs Kraus Completion ---
    r = m4["ratios"]
    ax2.semilogx(r, m4["P_haz_a"], color=C_ORANGE, lw=1.9, label=r"Hazard ($p_1=0.30$)")
    ax2.semilogx(r, m4["P_haz_b"], color=C_PURPLE, lw=1.7, ls="-.", label=r"Hazard ($p_1=0.50$)")
    ax2.semilogx(r, m4["P_kraus_a"], color=C_BLUE, lw=1.8, ls="--", label=r"Kraus ($p_1=0.30$)")
    ax2.semilogx(r, m4["P_kraus_b"], color=C_GREEN, lw=1.6, ls=":", label=r"Kraus ($p_1=0.50$)")
    ax2.scatter([1.0, 1.0], [0.30, 0.50], color=[C_BLUE, C_GREEN], s=26, zorder=5)

    ax2.set_xlim(1e-2, 1e2)
    ax2.set_ylim(-0.04, 1.12)
    ax2.set_xlabel(r"Detector dissipation asymmetry $\dot{S}_1 / \dot{S}_2$")
    ax2.set_ylabel(r"Detector $D_1$ branching prob. $P(D_1)$")
    ax2.set_title("(b) Born-rule violation vs. Kraus completion", pad=6)
    ax2.grid(True, which="both", ls=":", alpha=0.40)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94,
               edgecolor="#cccccc", handlelength=1.4, borderpad=0.30, fontsize=6.9)
    # 2-line wrapped callout stays strictly inside right spine x < 60
    ax2.annotate(
        "Symmetric only\n" + r"($\dot{S}_1=\dot{S}_2$)",
        xy=(1.0, 0.30), xytext=(4.0, 0.05),
        fontsize=6.8, color=C_DARK, va="bottom", ha="left",
        arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.8),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#f8f8f8", edgecolor="#cccccc", lw=0.6),
    )

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_bell_born_and_pbr.{ext}", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 74)
    print("Running Timeless Pre-Geometric Bulk-Boundary Verification Suite (v1.0)")
    print("=" * 74)

    m1 = verify_module1_page_wootters()
    print(f"[M1: Page-Wootters & QFI]   nullity={m1['nullspace_dim']}  ||C|Psi>>||={m1['constraint_residual']:.2e}  "
          f"state_err={m1['max_state_err']:.2e}  Schrod_res={m1['schrodinger_residual']:.2e}  "
          f"g_tt^FS={m1['g_tt_exact']:.6f}  isom_err={m1['isometry_err']:.2e}")

    m2 = verify_module2_hopf_and_sl2c()
    print(f"[M2: Hopf S^3 & SL(2,C)]    FHS_c1={m2['chern_c1']:.15f} (err={m2['c1_err']:.2e})  "
          f"berry_err={m2['max_berry_err']:.2e}  SU2_2pi_err={m2['su2_2pi_err']:.2e}  "
          f"Dirac_eig_err={m2['max_dirac_eig_err']:.2e}")

    m3 = verify_module3_qed_and_unruh()
    print(f"[M3: QED & Unruh-KMS]       ||[Q,H]||={m3['comm_Q']:.2e}  ||[(-1)^F,H]||={m3['comm_PF']:.2e}  "
          f"||[N_tot,H]||={m3['comm_Ntot']:.3f}  N_tot in [{m3['Ntot_min']:.3f}, {m3['Ntot_max']:.3f}]  "
          f"Unruh_Planck_err={m3['max_planck_err']:.2e}")

    m4 = verify_module4_bell_and_born()
    print(f"[M4: Bell-CHSH & Born]      S_peak={m4['S_peak']:.12f}  comm_err={m4['max_comm_err']:.2e}  "
          f"nosig_err={m4['max_nosig_err']:.2e}  kraus_tp_err={m4['kraus_tp_err']:.2e}  "
          f"P_haz(0.30) in [{m4['haz_min_a']:.4f}, {m4['haz_max_a']:.4f}]")

    m5 = verify_module5_pbr_dimension()
    print(f"[M5: Brouwer-Montina & PBR] PBR_unitarity_err={m5['pbr_basis_unitarity_err']:.2e}  "
          f"PBR_max_forbidden={m5['pbr_max_forbidden_prob']:.2e}")

    make_fig1(m1, m2)
    make_fig2(m3)
    make_fig3(m4)
    print(f"\nSaved 3 publication vector figures (PDF + PNG) to: {FIG_DIR}")

    summary = {
        "seed": SEED,
        "module1_page_wootters": {
            k: v for k, v in m1.items()
            if not isinstance(v, np.ndarray)
        },
        "module2_hopf_sl2c": {
            k: v for k, v in m2.items()
            if not isinstance(v, np.ndarray)
        },
        "module3_qed_unruh": {
            k: v for k, v in m3.items()
            if not isinstance(v, np.ndarray)
        },
        "module4_bell_born": {
            k: v for k, v in m4.items()
            if not isinstance(v, np.ndarray)
        },
        "module5_pbr_dimension": m5,
    }
    JSON_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved JSON verification manifest to: {JSON_OUT}")
    print("ALL 5 VERIFICATION MODULES PASSED.")


if __name__ == "__main__":
    main()
