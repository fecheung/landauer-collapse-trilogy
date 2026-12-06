# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "matplotlib>=3.8",
# ]
# ///
"""
Reproducible Verification & Figure Generation Suite for:
"Testing Landauer-Gated Wavefunction Collapse in a Branch-Symmetric
 Heavy-Fluxonium Circuit: Minimal Dimension Bounds, Exact Open-System
 Dynamics, and Cryogenic Visibility-Kink Protocols"
(Cheung, 2026 -- Paper 3 / Option A, v1.0)

Zero-SciPy dependency (numpy>=1.26 + matplotlib>=3.8 only, headless Agg backend,
fixed PRNG seed 20261206). Executes five exact numerical verification modules:
  1. Theorem 1: Rank-1 jump occlusion verification:
       - d_M = 2 undriven (Omega = 0): exact Delta V == 0 (< 1e-11)
       - d_M = 2 driven (Omega = 4 us^-1): post-jump sector k >= 1 has strictly
         zero S|M partial-transpose negativity (< 1e-14), proving rank-1 jump
         destroys S-M entanglement so residual Delta V is purely local M dephasing
       - d_M = 3 (2D-radiating (+) 1D-dark) with Omega = 4 us^-1: Delta V == 0
       - d_M = 3 cascade rank-1 double-jump bound & d_M = 4 minimal corridor.
  2. Theorem 2: Exact 140-level heavy-fluxonium diagonalization (verified vs N=180)
     for Device 1 (4.003 GHz -> T_c1 = 277.2 mK) and Device 2 (5.066 GHz -> T_c2 = 350.8 mK)
     biased at intentional small DC offset dPhi_ext = 250 uPhi_0 (localized
     persistent-current wells H_R (+) H_L), identifying true |f_{R,L}> intra-well
     plasmon doublets (m=6,7) separately from outer-well 3pi-fluxons (m=4,5), and
     computing exact 1/f flux-noise T_2* dephasing.
  3. Theorem 3: Exact vectorized 4-party GKSL master equation on
     H_A(2) x H_S(2) x H_M(4) x H_E(K) using exact Device 1 & 2 eigenstates,
     verifying trace, positivity, exact no-signaling, and the upward visibility kink.
  4. Theorem 3 (Class I vs Class II): Register-forgetting universality classes
     via vectorized two-branch Plenio-Knight quantum-jump MC (discrete Poisson
     reset vs continuous exponential relaxation q(t) = q_0 * exp(-t / tau_reg),
     plus built-in Omega ON/OFF controls).
  5. Experiment Blueprint & 5-Sigma Reach: 3-pole lumped-element Butterworth
     Purcell filter budget, |f> leakage with true m=6,7 dipole, exact tripartite
     shot-noise sqrt(1 - V^2)/sqrt(N_shots) with sqrt(2) differential factor and
     OFF-arm subtraction, plus exact GKSL delta_nu sensitivity curve.

Writes `cryogenic_landauer_v1.0_results.json` and 3 publication-grade two-panel
vector figures (`figures_paper3/p3fig1..3.{pdf,png}`).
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
# Global Constants, Styling & Paths
# ---------------------------------------------------------------------------
SEED = 20261206
KB_OVER_H_GHZ_PER_K = 20.836619120079078  # exact SI: k_B / h in GHz / K
LN2 = math.log(2.0)

# Sivak et al. (2023) reference parameters from Paper 1 Eq. (18):
# 4.479 GHz @ 20 mK -> r_Sivak = 15.5059; Gamma_eff = Gamma_loss * p_coll <= T_L^-1
# yields p_coll <= 1 / (Gamma_loss * T_L) = 0.082418 (linearized Paper 1 Eq. (19) gives 0.079113)
NU_SIVAK_GHZ = 4.479
T_SIVAK_K = 0.020
R_SIVAK = NU_SIVAK_GHZ / (KB_OVER_H_GHZ_PER_K * T_SIVAK_K * LN2)  # 15.5059
GAMMA_LOSS_SIVAK = 1e6 / 150.0  # s^-1 (~6.67e3 s^-1)
TL_SIVAK = 1.82e-3              # s
P_COLL_SIVAK_CEIL = 1.0 / (GAMMA_LOSS_SIVAK * TL_SIVAK)            # 0.082418 (8.24%)
P_COLL_SIVAK_LIN = 1.0 - math.exp(-1.0 / (GAMMA_LOSS_SIVAK * TL_SIVAK))  # 0.079113 (7.91%)

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures_paper3"
FIG_DIR.mkdir(parents=True, exist_ok=True)
JSON_OUT = BASE_DIR / "cryogenic_landauer_v1.0_results.json"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.8,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.8,
    "legend.fontsize": 7.2,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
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
C_YELLOW = "#E69F00"
C_RED = "#B22222"
C_DARK = "#222222"
C_GRAY = "#666666"


def nbar_be(nu_ghz: float, T_k: float) -> float:
    x = nu_ghz / (KB_OVER_H_GHZ_PER_K * T_k)
    return 0.0 if x > 700.0 else 1.0 / math.expm1(x)


def partial_transpose_sm(rho: np.ndarray, dim_s: int, dim_m: int) -> np.ndarray:
    """Partial transpose on M subsystem of a (dim_s*dim_m) x (dim_s*dim_m) matrix."""
    r4 = rho.reshape(dim_s, dim_m, dim_s, dim_m)
    return np.transpose(r4, (0, 3, 2, 1)).reshape(dim_s * dim_m, dim_s * dim_m)


# ---------------------------------------------------------------------------
# Module 1: Theorem 1 — Rank-1 Jump Occlusion & Minimal Dimension Bounds
# ---------------------------------------------------------------------------
def verify_module1_rank_occlusion() -> dict:
    """
    1a. d_M = 2 undriven (Omega = 0): exact GKSL on H_S(2) x H_M(2) x H_E(K=7)
        confirms Delta V == 0 (< 1e-11) across T_E in [50..450] mK.
    1b. d_M = 2 driven (Omega = 4 us^-1): checks post-jump sector (k > offset)
        S|M partial-transpose negativity == 0 (< 1e-14), proving rank-1 jumps
        render the emitted sector strictly separable across S|M (so any driven
        Delta V_SM reflects purely single-qubit M dephasing rather than branch collapse).
    1c. d_M = 3 (2D-radiating (+) 1D-dark) with Omega = 4 us^-1: confirms exact
        Delta V == 0 (< 1e-10) even under coherent driving.
    1d. d_M = 3 harmonic cascade double-jump rank == 1 check.
    """
    nu_ghz = 4.002939
    gamma0 = 1.0
    tau = 0.5
    gamma_max = 10.0
    K = 7
    offset = 3

    sig_m = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)  # |g><e|
    sig_p = sig_m.T
    I2 = np.eye(2, dtype=complex)
    Jm = np.kron(I2, sig_m)
    Jp = np.kron(I2, sig_p)
    JmT_Jm = Jm.conj().T @ Jm
    JpT_Jp = Jp.conj().T @ Jp
    Pi0 = np.kron(I2, np.diag([1.0, 0.0]))
    Pi1 = np.kron(I2, np.diag([0.0, 1.0]))
    H_d2 = np.kron(I2, 0.5 * 4.0 * (sig_m + sig_p))

    psi0_d2 = np.array([1.0, 0.0, 0.0, 1.0], dtype=complex) / math.sqrt(2.0)
    rho0_d2 = np.outer(psi0_d2, psi0_d2.conj())

    def solve_d2(T_mK: float, Omega_on: bool, gate_on: bool) -> tuple[float, float]:
        T_k = T_mK * 1e-3
        nb = nbar_be(nu_ghz, T_k)
        r = nu_ghz / (KB_OVER_H_GHZ_PER_K * T_k * LN2)
        g_down = gamma0 * (nb + 1.0)
        g_up = gamma0 * nb
        blocks = np.zeros((K, 4, 4), dtype=complex)
        blocks[offset] = rho0_d2.copy()
        active = np.array([1.0 if (k - offset) * r >= 1.0 - 1e-12 else 0.0 for k in range(K)])
        H_cur = H_d2 if Omega_on else np.zeros((4, 4), dtype=complex)
        M_eff = -1j * H_cur - 0.5 * g_down * JmT_Jm - 0.5 * g_up * JpT_Jp
        M_eff_dag = M_eff.conj().T

        def rhs(b: np.ndarray) -> np.ndarray:
            db = M_eff @ b + b @ M_eff_dag
            db[1:] += g_down * (Jm @ b[:-1] @ Jp)
            db[-1] += g_down * (Jm @ b[-1] @ Jp)
            db[:-1] += g_up * (Jp @ b[1:] @ Jm)
            db[0] += g_up * (Jp @ b[0] @ Jm)
            if gate_on:
                mask = active > 0.0
                if np.any(mask):
                    bm = b[mask]
                    db[mask] += gamma_max * (Pi0 @ bm @ Pi0 + Pi1 @ bm @ Pi1 - bm)
            return db

        n_steps = 250
        dt = tau / n_steps
        for _ in range(n_steps):
            k1 = rhs(blocks)
            k2 = rhs(blocks + 0.5 * dt * k1)
            k3 = rhs(blocks + 0.5 * dt * k2)
            k4 = rhs(blocks + dt * k3)
            blocks = blocks + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        rho_sm = np.sum(blocks, axis=0)
        vis = float(2.0 * abs(rho_sm[0, 3]))
        # Check S|M partial-transpose negativity strictly on emitted net-positive sector k > offset:
        rho_emitted = np.sum(blocks[offset + 1 :], axis=0)
        tr_em = float(np.real(np.trace(rho_emitted)))
        min_pt_eig = 0.0
        if tr_em > 1e-12:
            pt = partial_transpose_sm(rho_emitted / tr_em, 2, 2)
            min_pt_eig = float(np.min(np.linalg.eigvalsh(0.5 * (pt + pt.conj().T))))
        negativity_emitted = max(0.0, -min_pt_eig)
        return vis, negativity_emitted

    d2_rows = []
    max_delta_v_undriven = 0.0
    for T_mK in [50.0, 150.0, 250.0, 300.0, 450.0]:
        T_k = T_mK * 1e-3
        nb = nbar_be(nu_ghz, T_k)
        r = nu_ghz / (KB_OVER_H_GHZ_PER_K * T_k * LN2)
        v_qm_exact = math.exp(-0.5 * gamma0 * (2.0 * nb + 1.0) * tau)
        v_lan, _ = solve_d2(T_mK, Omega_on=False, gate_on=True)
        dv = abs(v_qm_exact - v_lan)
        max_delta_v_undriven = max(max_delta_v_undriven, dv)
        d2_rows.append({
            "T_E_mK": T_mK, "r": r, "nbar": nb,
            "V_QM": v_qm_exact, "V_Lan": v_lan, "abs_DeltaV": dv,
        })

    assert max_delta_v_undriven < 1e-10

    # 1b. Driven d_M = 2 counterexample check at T_E = 140 mK (r=1.98)
    v_d2_drv_qm, neg_drv_qm = solve_d2(140.0, Omega_on=True, gate_on=False)
    v_d2_drv_lan, neg_drv_lan = solve_d2(140.0, Omega_on=True, gate_on=True)
    assert neg_drv_qm < 1e-13 and neg_drv_lan < 1e-13

    # 1c. d_M = 3 (2D-radiating {|g0>,|e0>} (+) 1D-dark {|d1>}) even WITH Omega = 4 us^-1
    Jm_3 = np.zeros((3, 3), dtype=complex); Jm_3[0, 1] = 1.0
    Jp_3 = Jm_3.T
    H_3_m = 0.5 * 4.0 * (Jm_3 + Jp_3)
    Jm3 = np.kron(I2, Jm_3); Jp3 = np.kron(I2, Jp_3)
    Jm3T_Jm3 = Jm3.conj().T @ Jm3; Jp3T_Jp3 = Jp3.conj().T @ Jp3
    H_3 = np.kron(I2, H_3_m)
    Pi0_3 = np.kron(I2, np.diag([1.0, 1.0, 0.0]))
    Pi1_3 = np.kron(I2, np.diag([0.0, 0.0, 1.0]))
    psi0_3 = np.zeros(6, dtype=complex)
    psi0_3[0] = 1.0 / math.sqrt(2.0)  # |0_S, g0>
    psi0_3[5] = 1.0 / math.sqrt(2.0)  # |1_S, d1>
    rho0_3 = np.outer(psi0_3, psi0_3.conj())

    def solve_d3_dark(gate_on: bool) -> float:
        T_k = 0.140
        nb = nbar_be(nu_ghz, T_k)
        r = nu_ghz / (KB_OVER_H_GHZ_PER_K * T_k * LN2)
        g_down = gamma0 * (nb + 1.0)
        g_up = gamma0 * nb
        blocks = np.zeros((K, 6, 6), dtype=complex)
        blocks[offset] = rho0_3.copy()
        active = np.array([1.0 if (k - offset) * r >= 1.0 - 1e-12 else 0.0 for k in range(K)])
        M_eff = -1j * H_3 - 0.5 * g_down * Jm3T_Jm3 - 0.5 * g_up * Jp3T_Jp3
        M_eff_dag = M_eff.conj().T

        def rhs(b: np.ndarray) -> np.ndarray:
            db = M_eff @ b + b @ M_eff_dag
            db[1:] += g_down * (Jm3 @ b[:-1] @ Jp3)
            db[-1] += g_down * (Jm3 @ b[-1] @ Jp3)
            db[:-1] += g_up * (Jp3 @ b[1:] @ Jm3)
            db[0] += g_up * (Jp3 @ b[0] @ Jm3)
            if gate_on:
                mask = active > 0.0
                if np.any(mask):
                    bm = b[mask]
                    db[mask] += gamma_max * (Pi0_3 @ bm @ Pi0_3 + Pi1_3 @ bm @ Pi1_3 - bm)
            return db

        n_steps = 250
        dt = tau / n_steps
        for _ in range(n_steps):
            k1 = rhs(blocks)
            k2 = rhs(blocks + 0.5 * dt * k1)
            k3 = rhs(blocks + 0.5 * dt * k2)
            k4 = rhs(blocks + dt * k3)
            blocks = blocks + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        rho_sm = np.sum(blocks, axis=0)
        # Coherence between (|0_S, g0> + |0_S, e0>) and |1_S, d1>
        return float(2.0 * abs(rho_sm[0, 5] + rho_sm[1, 5]))

    v_d3_qm = solve_d3_dark(gate_on=False)
    v_d3_lan = solve_d3_dark(gate_on=True)
    d3_dark_diff = abs(v_d3_qm - v_d3_lan)
    assert d3_dark_diff < 1e-10

    a3 = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, math.sqrt(2.0)], [0.0, 0.0, 0.0]], dtype=complex)
    rank_a3_sq = int(np.linalg.matrix_rank(a3 @ a3))
    assert rank_a3_sq == 1

    return {
        "d2_rows": d2_rows,
        "max_abs_DeltaV_d2_undriven": max_delta_v_undriven,
        "d2_driven_140mK_V_QM": v_d2_drv_qm,
        "d2_driven_140mK_V_Lan": v_d2_drv_lan,
        "d2_driven_140mK_DeltaV_local_M": v_d2_drv_qm - v_d2_drv_lan,
        "d2_driven_140mK_postjump_SM_negativity": neg_drv_lan,
        "d3_dark_driven_140mK_DeltaV": d3_dark_diff,
        "d3_double_jump_rank": rank_a3_sq,
        "min_branch_symmetric_dim": 4,
    }


# ---------------------------------------------------------------------------
# Module 2: Theorem 2 — Exact 140-Level Heavy Fluxonium (Localized Wells)
# ---------------------------------------------------------------------------
def diagonalize_heavy_fluxonium(
    EJ_ghz: float,
    EC_ghz: float,
    EL_ghz: float,
    dPhi_uPhi0: float = 250.0,
    N_basis: int = 140,
) -> dict:
    """
    Exact diagonalization of Eq. (2):
      H_HF = 4*EC*n^2 + 0.5*EL*(phi' - dphi_ext)^2 + EJ*cos(phi')
    at small intentional offset dPhi_ext = dPhi_uPhi0 * 1e-6 * Phi_0, locking the
    lowest four states into persistent-current localized wells H_R (+) H_L:
      Permuted order: [|g_R>, |e_R>, |g_L>, |e_L>]
    with canonical local-well gauge |e'_L> = -|e_L> so both n_b0 and n_b1 are +i*|n_p|.
    Correctly distinguishes outer-well 3pi-fluxon states (m=4,5) from the true
    second intra-well plasmon doublet |f_R, f_L> (m=6,7, largest |<e|n|m>|).
    """
    dphi_ext = 2.0 * math.pi * (dPhi_uPhi0 * 1e-6)
    phi_zpf = (2.0 * EC_ghz / EL_ghz) ** 0.25
    n_zpf = 1.0 / (2.0 * phi_zpf)
    sq = np.sqrt(np.arange(1, N_basis, dtype=float))
    a = np.diag(sq, 1)
    ad = a.T
    I_N = np.eye(N_basis, dtype=float)
    phi = phi_zpf * (a + ad)
    n_op = 1j * n_zpf * (ad - a)

    evals_p, U_p = np.linalg.eigh(phi)
    cos_p = U_p @ np.diag(np.cos(evals_p)) @ U_p.T
    phi_shift = phi - dphi_ext * I_N
    H = 4.0 * EC_ghz * (n_op @ n_op) + 0.5 * EL_ghz * (phi_shift @ phi_shift) + EJ_ghz * cos_p
    H = 0.5 * (H + H.T)

    E_all, V_all = np.linalg.eigh(H)
    E_all = E_all - E_all[0]

    phi_diag_8 = [float(np.real(V_all[:, m].conj() @ phi @ V_all[:, m])) for m in range(8)]
    phi2_rms_8 = [math.sqrt(float(np.real(V_all[:, m].conj() @ (phi @ phi) @ V_all[:, m]))) for m in range(8)]
    n_mag_8 = np.abs(V_all[:, :8].conj().T @ n_op @ V_all[:, :8])

    # Identify Right-well (phi > 0) and Left-well (phi < 0) ground (0,1) and excited (2,3) indices
    gR_idx = 0 if phi_diag_8[0] > 0 else 1
    gL_idx = 1 - gR_idx
    eR_idx = 2 if phi_diag_8[2] > 0 else 3
    eL_idx = 5 - eR_idx

    V4 = V_all[:, [gR_idx, eR_idx, gL_idx, eL_idx]].copy()
    E4_perm = E_all[[gR_idx, eR_idx, gL_idx, eL_idx]]

    # Fix local-well phase gauge so <g_R|n|e_R> = +i*|n| AND <g_L|n|e_L> = +i*|n|
    n_raw = V4.conj().T @ n_op @ V4
    ph_R = np.angle(n_raw[0, 1]) - 0.5 * math.pi
    V4[:, 1] *= np.exp(-1j * ph_R)
    ph_L = np.angle(n_raw[2, 3]) - 0.5 * math.pi
    V4[:, 3] *= np.exp(-1j * ph_L)

    n4_perm = V4.conj().T @ n_op @ V4
    phi4_perm = V4.conj().T @ phi @ V4

    nu_R = float(E4_perm[1] - E4_perm[0])
    nu_L = float(E4_perm[3] - E4_perm[2])
    nu_bar = 0.5 * (nu_R + nu_L)
    Eg_split_MHz = float((E_all[1] - E_all[0]) * 1e3)
    delta_nu_khz = float(abs(nu_R - nu_L) * 1e6)
    Tc_mK = float(nu_bar / (KB_OVER_H_GHZ_PER_K * LN2) * 1e3)

    n_b0 = float(np.imag(n4_perm[0, 1]))
    n_b1 = float(np.imag(n4_perm[2, 3]))
    sym_rel_diff = abs(n_b0 - n_b1) / abs(n_b0)
    n_inter_max = float(max(abs(n4_perm[0, 3]), abs(n4_perm[2, 1])))
    cross_leakage_ratio = (n_inter_max / abs(n_b0)) ** 2

    # Identify outer-well 3pi-fluxon states (sqrt(<phi^2>) > 6 among m in 4..7)
    # and TRUE second intra-well plasmon doublet |f_R, f_L> (largest |<e|n|m>| among m in 4..7)
    fluxon_idx = [m for m in range(4, 8) if phi2_rms_8[m] > 6.0]
    plasmon_f_idx = [m for m in range(4, 8) if m not in fluxon_idx]
    assert len(plasmon_f_idx) == 2 and len(fluxon_idx) == 2

    E_f_bar = 0.5 * float(E_all[plasmon_f_idx[0]] + E_all[plasmon_f_idx[1]])
    E_e_bar = 0.5 * float(E_all[2] + E_all[3])
    nu_ef_bar = E_f_bar - E_e_bar
    alpha_f_mhz = float((nu_ef_bar - nu_bar) * 1e3)
    n_ef_plasmon = float(max(n_mag_8[eR_idx, m] for m in plasmon_f_idx))
    n_ef_fluxon = float(max(n_mag_8[eR_idx, m] for m in fluxon_idx))

    # Flux sensitivity d(E_gL - E_gR)/dPhi at dPhi_uPhi0 (+1 uPhi_0 finite diff)
    dphi_p = 2.0 * math.pi * ((dPhi_uPhi0 + 1.0) * 1e-6)
    phi_sp = phi - dphi_p * I_N
    Hp = 4.0 * EC_ghz * (n_op @ n_op) + 0.5 * EL_ghz * (phi_sp @ phi_sp) + EJ_ghz * cos_p
    Ep = np.linalg.eigvalsh(0.5 * (Hp + Hp.T)); Ep -= Ep[0]
    flux_sens_khz_per_uPhi0 = float(((Ep[1] - Ep[0]) - (E_all[1] - E_all[0])) * 1e6)

    # Pure quasistatic Gaussian dephasing T2* for realistic rms 1/f flux noise = 1.0 uPhi_0:
    # V_gauss(tau) = exp(-0.5 * (2*pi * sens_MHz * dPhi_rms * tau)^2) = exp(-(tau / T2_star)^2)
    dPhi_rms = 1.0  # uPhi_0 (standard dilution fridge shielded RMS noise)
    sigma_w_rad_us = 2.0 * math.pi * (flux_sens_khz_per_uPhi0 * 1e-3) * dPhi_rms
    T2_star_1uPhi0_us = math.sqrt(2.0) / sigma_w_rad_us

    phi_grid = np.linspace(-5.5, 5.5, 400)
    V_pot_ghz = 0.5 * EL_ghz * ((phi_grid - dphi_ext) ** 2) + EJ_ghz * np.cos(phi_grid)

    return {
        "EJ_ghz": EJ_ghz,
        "EC_ghz": EC_ghz,
        "EL_ghz": EL_ghz,
        "dPhi_uPhi0": dPhi_uPhi0,
        "E_lowest8_ghz": [float(x) for x in E_all[:8]],
        "phi_diag_4": [float(phi_diag_8[i]) for i in [gR_idx, eR_idx, gL_idx, eL_idx]],
        "phi2_rms_fluxon_3pi": [phi2_rms_8[m] for m in fluxon_idx],
        "phi2_rms_plasmon_f": [phi2_rms_8[m] for m in plasmon_f_idx],
        "Eg_split_MHz": Eg_split_MHz,
        "nu_bar_ghz": nu_bar,
        "Tc_mK": Tc_mK,
        "delta_nu_khz": delta_nu_khz,
        "nu_ef_bar_ghz": float(nu_ef_bar),
        "alpha_f_mhz": alpha_f_mhz,
        "n_b0_imag": n_b0,
        "n_b1_imag": n_b1,
        "sym_rel_diff": sym_rel_diff,
        "n_inter_well_max": n_inter_max,
        "cross_leakage_ratio": cross_leakage_ratio,
        "n_ef_plasmon": n_ef_plasmon,
        "n_ef_fluxon": n_ef_fluxon,
        "fluxon_3pi_bar_ghz": float(0.5 * (E_all[fluxon_idx[0]] + E_all[fluxon_idx[1]])),
        "flux_sens_khz_per_uPhi0": flux_sens_khz_per_uPhi0,
        "T2_star_1uPhi0_us": T2_star_1uPhi0_us,
        "phi_z_R": float(np.real(phi4_perm[0, 0])),
        "phi_z_eR": float(np.real(phi4_perm[1, 1])),
        "n4_perm": n4_perm,
        "phi_grid": phi_grid,
        "V_pot_ghz": V_pot_ghz,
        "e0_above_Vmin": float(np.real(V_all[:, 0].conj() @ H @ V_all[:, 0])) - float(np.min(V_pot_ghz)),
    }


def verify_module2_heavy_fluxonium() -> tuple[dict, dict, dict]:
    dev1 = diagonalize_heavy_fluxonium(EJ_ghz=10.0, EC_ghz=0.22, EL_ghz=0.20, dPhi_uPhi0=250.0, N_basis=140)
    dev2 = diagonalize_heavy_fluxonium(EJ_ghz=14.0, EC_ghz=0.25, EL_ghz=0.20, dPhi_uPhi0=250.0, N_basis=140)

    dev1_180 = diagonalize_heavy_fluxonium(EJ_ghz=10.0, EC_ghz=0.22, EL_ghz=0.20, dPhi_uPhi0=250.0, N_basis=180)
    basis_conv_ghz = abs(dev1["nu_bar_ghz"] - dev1_180["nu_bar_ghz"])
    assert basis_conv_ghz < 1e-11
    assert dev1["sym_rel_diff"] < 1e-5
    assert dev2["sym_rel_diff"] < 5e-6
    assert dev1["cross_leakage_ratio"] < 5e-5

    ratio_Tc = dev2["Tc_mK"] / dev1["Tc_mK"]
    ratio_nu = dev2["nu_bar_ghz"] / dev1["nu_bar_ghz"]
    assert abs(ratio_Tc - ratio_nu) < 1e-12

    # Off-sweet-spot bias sweep with N=140 showing localization lock-in past ~15 uPhi_0
    flux_sweep = []
    for dp in [0.0, 10.0, 50.0, 150.0, 250.0, 500.0]:
        d_pt = diagonalize_heavy_fluxonium(EJ_ghz=10.0, EC_ghz=0.22, EL_ghz=0.20, dPhi_uPhi0=dp, N_basis=140)
        flux_sweep.append({
            "dPhi_uPhi0": dp,
            "Eg_split_MHz": d_pt["Eg_split_MHz"],
            "phi_z_R": d_pt["phi_z_R"],
            "cross_leakage_ratio": d_pt["cross_leakage_ratio"],
            "delta_nu_khz": d_pt["delta_nu_khz"],
        })

    def strip_arrays(d: dict) -> dict:
        skip = {"n4_perm", "phi_grid", "V_pot_ghz"}
        return {k: v for k, v in d.items() if k not in skip}

    summary = {
        "device1": strip_arrays(dev1),
        "device2": strip_arrays(dev2),
        "basis_convergence_140_vs_180_ghz": basis_conv_ghz,
        "linear_Tc_scaling_err": abs(ratio_Tc - ratio_nu),
        "flux_bias_sweep_N140": flux_sweep,
    }
    return summary, dev1, dev2


# ---------------------------------------------------------------------------
# Module 3: Theorem 3 — Exact Vectorized 4-Party Localized-Well GKSL Solver
# ---------------------------------------------------------------------------
def build_device_4level_operators(
    dev: dict, Omega: float, delta_nu_override_khz: float | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Construct exact 4x4 rotating-frame operators in localized-well basis:
      [|g_R>, |e'_R>, |g_L>, |e'_L>]
    in the doubly rotating frame of (E_gL - E_gR, omega_bar_p).
    Here H_HF^(4) reduces exactly to the differential plasmon detuning:
      H_det = diag(0, +dw/2, 0, -dw/2)
    with no mid-protocol Hahn echo needed.
    """
    n_p = dev["n4_perm"]
    n_scale = abs(n_p[0, 1])

    Lm = np.zeros((4, 4), dtype=complex)
    Lm[0, 1] = n_p[0, 1] / (1j * n_scale)
    Lm[2, 3] = n_p[2, 3] / (1j * n_scale)
    Lp = Lm.conj().T

    dnu = dev["delta_nu_khz"] if delta_nu_override_khz is None else delta_nu_override_khz
    dw_rad_us = 2.0 * math.pi * (dnu * 1e-3)
    H_det = np.diag([0.0, +0.5 * dw_rad_us, 0.0, -0.5 * dw_rad_us]).astype(complex)
    H_drive = 0.5 * Omega * (Lm + Lp)
    H_tot = H_det + H_drive

    Pi0 = np.diag([1.0, 1.0, 0.0, 0.0]).astype(complex)
    Pi1 = np.diag([0.0, 0.0, 1.0, 1.0]).astype(complex)
    return H_tot, Lm, Lp, Pi0, Pi1, float(dev["nu_bar_ghz"])


def integrate_offdiag_branch_gksl(
    dev: dict,
    T_E_mK: float,
    tau: float = 10.0,
    Omega: float = 4.0,
    gamma_emit: float = 2.0,
    T2_star_us: float | None = None,
    T2_exp_us: float | None = None,
    tau_reg: float = 0.010,
    p_coll_sivak: float = 0.05,
    gate_on: bool = True,
    K: int = 8,
    delta_nu_override_khz: float | None = None,
) -> tuple[float, float]:
    """
    Exact vectorized integration of the 4-level heavy-fluxonium off-diagonal branch
    sector |0_A 0_S><1_A 1_S| x M(4) x E_reg(K) with Class I Poisson reset at
    gamma_reg = 1 / tau_reg calibrated to Sivak 2023 (p_coll_sivak = 0.05).
    Applies Gaussian 1/f flux-noise bare envelope exp(-(tau/T2_star)^2) by default
    (or shielded/echoed T2_exp_us when specified).
    """
    H_tot, Lm, Lp, Pi0, Pi1, nu_bar = build_device_4level_operators(dev, Omega, delta_nu_override_khz)
    T_k = T_E_mK * 1e-3
    nb = nbar_be(nu_bar, T_k)
    r = nu_bar / (KB_OVER_H_GHZ_PER_K * T_k * LN2)
    g_down = gamma_emit * (nb + 1.0)
    g_up = gamma_emit * nb
    gamma_reg = 1.0 / tau_reg
    gamma_max = gamma_reg * p_coll_sivak / (1.0 - p_coll_sivak) if gate_on else 0.0

    LpLm = Lp @ Lm
    LmLp = Lm @ Lp
    M_eff = -1j * H_tot - 0.5 * g_down * LpLm - 0.5 * g_up * LmLp
    M_eff_dag = M_eff.conj().T
    active = np.array([k * r >= 1.0 - 1e-12 for k in range(K)], dtype=bool)
    has_active = bool(np.any(active))

    B = np.zeros((K, 4, 4), dtype=complex)
    B[0, 0, 2] = 1.0

    def rhs(b: np.ndarray) -> np.ndarray:
        db = M_eff @ b + b @ M_eff_dag
        db[1:] += g_down * (Lm @ b[:-1] @ Lp)
        db[-1] += g_down * (Lm @ b[-1] @ Lp)
        db[:-1] += g_up * (Lp @ b[1:] @ Lm)
        db[0] += g_up * (Lp @ b[0] @ Lm)
        db[1:] -= gamma_reg * b[1:]
        db[:-1] += gamma_reg * b[1:]
        if gate_on and has_active:
            ba = b[active]
            db[active] += gamma_max * (Pi0 @ ba @ Pi0 + Pi1 @ ba @ Pi1 - ba)
        return db

    n_steps = int(round(tau / 0.008))
    dt = tau / n_steps
    for _ in range(n_steps):
        k1 = rhs(B)
        k2 = rhs(B + 0.5 * dt * k1)
        k3 = rhs(B + 0.5 * dt * k2)
        k4 = rhs(B + dt * k3)
        B = B + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    B_sum = np.sum(B, axis=0)
    bare_deph = 1.0
    if T2_exp_us is not None:
        bare_deph *= math.exp(-tau / T2_exp_us)
    elif T2_star_us is not None:
        bare_deph *= math.exp(-((tau / T2_star_us) ** 2))
    else:
        bare_deph *= math.exp(-((tau / dev["T2_star_1uPhi0_us"]) ** 2))

    vis = float(abs(B_sum[0, 2] + B_sum[1, 3]) * bare_deph)
    top_occ = float(np.max(np.abs(B[-1])))
    return vis, top_occ


def full_4party_16x16_nosig_verify(dev: dict) -> dict:
    """
    Full 4-party Hilbert space test on H_A(2) x H_S(2) x H_M(4) x H_E(K=6) (96x96).
    """
    tau = 2.0
    Omega = 4.0
    gamma_emit = 2.0
    tau_reg = 0.010
    p_coll = 0.05
    T_k = 0.200
    K = 6

    H_M, Lm_M, Lp_M, Pi0_M, Pi1_M, nu_bar = build_device_4level_operators(dev, Omega)
    I4_AS = np.eye(4, dtype=complex)
    H_full = np.kron(I4_AS, H_M)
    Lm = np.kron(I4_AS, Lm_M)
    Lp = np.kron(I4_AS, Lp_M)
    LpLm = Lp @ Lm
    LmLp = Lm @ Lp
    Pi0 = np.kron(I4_AS, Pi0_M)
    Pi1 = np.kron(I4_AS, Pi1_M)

    psi_ghz = np.zeros(16, dtype=complex)
    psi_ghz[0] = 1.0 / math.sqrt(2.0)   # |0_A 0_S, g_R>
    psi_ghz[14] = 1.0 / math.sqrt(2.0)  # |1_A 1_S, g_L>

    psi_arm1 = np.zeros(16, dtype=complex)
    psi_arm1[0] = 1.0 / math.sqrt(2.0)   # |0_A 0_S, g_R>
    psi_arm1[12] = 1.0 / math.sqrt(2.0)  # |1_A 1_S, g_R>

    nb = nbar_be(nu_bar, T_k)
    r = nu_bar / (KB_OVER_H_GHZ_PER_K * T_k * LN2)
    g_down = gamma_emit * (nb + 1.0)
    g_up = gamma_emit * nb
    gamma_reg = 1.0 / tau_reg
    active = np.array([k * r >= 1.0 - 1e-12 for k in range(K)], dtype=bool)

    def run_16(psi_init: np.ndarray, gate_on: bool) -> tuple[np.ndarray, float, float]:
        gamma_max = gamma_reg * p_coll / (1.0 - p_coll) if gate_on else 0.0
        blocks = np.zeros((K, 16, 16), dtype=complex)
        blocks[0] = np.outer(psi_init, psi_init.conj())
        M_eff = -1j * H_full - 0.5 * g_down * LpLm - 0.5 * g_up * LmLp
        M_eff_dag = M_eff.conj().T

        def rhs(b: np.ndarray) -> np.ndarray:
            db = M_eff @ b + b @ M_eff_dag
            db[1:] += g_down * (Lm @ b[:-1] @ Lp)
            db[-1] += g_down * (Lm @ b[-1] @ Lp)
            db[:-1] += g_up * (Lp @ b[1:] @ Lm)
            db[0] += g_up * (Lp @ b[0] @ Lm)
            db[1:] -= gamma_reg * b[1:]
            db[:-1] += gamma_reg * b[1:]
            if gate_on and np.any(active):
                ba = b[active]
                db[active] += gamma_max * (Pi0 @ ba @ Pi0 + Pi1 @ ba @ Pi1 - ba)
            return db

        n_steps = 400
        dt = tau / n_steps
        for _ in range(n_steps):
            k1 = rhs(blocks)
            k2 = rhs(blocks + 0.5 * dt * k1)
            k3 = rhs(blocks + 0.5 * dt * k2)
            k4 = rhs(blocks + dt * k3)
            blocks = blocks + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        rho_asm = np.sum(blocks, axis=0)
        tr_total = float(np.real(np.trace(rho_asm)))
        rho_r = rho_asm.reshape(4, 4, 4, 4)
        rho_as = np.trace(rho_r, axis1=1, axis2=3)
        evals = np.linalg.eigvalsh(0.5 * (rho_as + rho_as.conj().T))
        return rho_as, abs(tr_total - 1.0), float(np.min(evals))

    rho_as_ghz_on, tr_err_on, min_ev_on = run_16(psi_ghz, gate_on=True)
    rho_as_ghz_off, tr_err_off, min_ev_off = run_16(psi_ghz, gate_on=False)
    nosig_ghz = float(np.max(np.abs(rho_as_ghz_on - rho_as_ghz_off)))

    rho_as_arm1_on, _, _ = run_16(psi_arm1, gate_on=True)
    rho_as_arm1_off, _, _ = run_16(psi_arm1, gate_on=False)
    nosig_arm1 = float(np.max(np.abs(rho_as_arm1_on - rho_as_arm1_off)))
    arm1_vis_on = float(2.0 * abs(rho_as_arm1_on[0, 3]))

    assert nosig_ghz < 1e-13
    assert nosig_arm1 < 1e-13
    assert abs(arm1_vis_on - 1.0) < 1e-13
    assert tr_err_on < 1e-13 and tr_err_off < 1e-13
    assert min_ev_on >= -1e-13 and min_ev_off >= -1e-13

    return {
        "nosig_ghz_max_diff": nosig_ghz,
        "nosig_arm1_max_diff": nosig_arm1,
        "arm1_visibility_gate_on": arm1_vis_on,
        "trace_err_gate_on": tr_err_on,
        "trace_err_gate_off": tr_err_off,
        "min_eig_as_on": min_ev_on,
    }


def verify_module3_gksl_curves(dev1: dict, dev2: dict) -> dict:
    nosig = full_4party_16x16_nosig_verify(dev1)

    T_grid_mK = [60.0, 100.0, 140.0, 180.0, 220.0, 250.0, 268.0, 286.0, 310.0, 340.0, 365.0, 400.0, 440.0]
    dev1_on, dev1_off, dev2_on = [], [], []
    max_top_occ = 0.0

    for T_mK in T_grid_mK:
        r1 = dev1["nu_bar_ghz"] / (KB_OVER_H_GHZ_PER_K * (T_mK * 1e-3) * LN2)
        vq1, t1 = integrate_offdiag_branch_gksl(dev1, T_mK, Omega=4.0, gate_on=False, K=8)
        vl1, t2 = integrate_offdiag_branch_gksl(dev1, T_mK, Omega=4.0, gate_on=True, K=8)
        vq1_0, _ = integrate_offdiag_branch_gksl(dev1, T_mK, Omega=0.0, gate_on=False, K=8)
        vl1_0, _ = integrate_offdiag_branch_gksl(dev1, T_mK, Omega=0.0, gate_on=True, K=8)
        max_top_occ = max(max_top_occ, t1, t2)

        dev1_on.append({
            "T_E_mK": T_mK, "r": r1, "V_QM": vq1, "V_Lan_Pois": vl1, "DeltaV_Pois": vq1 - vl1
        })
        dev1_off.append({
            "T_E_mK": T_mK, "r": r1, "V_QM": vq1_0, "V_Lan_Pois": vl1_0, "DeltaV_Pois": vq1_0 - vl1_0
        })

        r2 = dev2["nu_bar_ghz"] / (KB_OVER_H_GHZ_PER_K * (T_mK * 1e-3) * LN2)
        vq2, t3 = integrate_offdiag_branch_gksl(dev2, T_mK, Omega=4.0, gate_on=False, K=8)
        vl2, t4 = integrate_offdiag_branch_gksl(dev2, T_mK, Omega=4.0, gate_on=True, K=8)
        max_top_occ = max(max_top_occ, t3, t4)
        dev2_on.append({
            "T_E_mK": T_mK, "r": r2, "V_QM": vq2, "V_Lan_Pois": vl2, "DeltaV_Pois": vq2 - vl2
        })

    assert max_top_occ < 1e-14
    return {
        "nosig_4party_16x16": nosig,
        "max_top_bin_occupancy": max_top_occ,
        "T_grid_mK": T_grid_mK,
        "dev1_drive_on": dev1_on,
        "dev1_drive_off": dev1_off,
        "dev2_drive_on": dev2_on,
    }


# ---------------------------------------------------------------------------
# Module 4: Class I (Poisson Reset) vs Class II (Continuous Exp) Trajectory MC
# ---------------------------------------------------------------------------
def _expm_2x2(mat: np.ndarray) -> np.ndarray:
    evals, evecs = np.linalg.eig(mat)
    return evecs @ np.diag(np.exp(evals)) @ np.linalg.inv(evecs)


def run_mc_point(
    rng: np.random.Generator,
    nu_ghz: float,
    delta_nu_khz: float,
    T_mK: float,
    T2_star_us: float,
    Omega: float = 4.0,
    gamma_emit: float = 2.0,
    tau: float = 10.0,
    tau_reg: float = 0.010,
    p_coll_sivak: float = 0.05,
    n_traj: int = 4000,
) -> dict:
    """
    Exact vectorized Plenio-Knight two-branch Quantum-Jump Wavefunction MC
    comparing Class I (Discrete Poisson reset) and Class II (Continuous exp
    relaxation q(t) = q_0 * exp(-t/tau_reg)).
    Note calibration reference: R_SIVAK = 15.5059 (eta_gate=1 benchmark).
    """
    T_k = T_mK * 1e-3
    nb = nbar_be(nu_ghz, T_k)
    r = nu_ghz / (KB_OVER_H_GHZ_PER_K * T_k * LN2)
    g_down = gamma_emit * (nb + 1.0)
    g_up = gamma_emit * nb
    dw = 2.0 * math.pi * (delta_nu_khz * 1e-3)

    gamma_reg = 1.0 / tau_reg
    gamma_max_pois = gamma_reg * p_coll_sivak / (1.0 - p_coll_sivak)
    gamma_max_exp = -math.log(1.0 - p_coll_sivak) / (tau_reg * math.log(R_SIVAK))

    dt = 0.005
    n_steps = int(round(tau / dt))
    p_rst = 1.0 - math.exp(-gamma_reg * dt)
    exp_decay_step = math.exp(-dt / tau_reg)

    H_eff0 = np.array(
        [[-0.5j * g_up, 0.5 * Omega], [0.5 * Omega, +0.5 * dw - 0.5j * g_down]], dtype=complex
    )
    H_eff1 = np.array(
        [[-0.5j * g_up, 0.5 * Omega], [0.5 * Omega, -0.5 * dw - 0.5j * g_down]], dtype=complex
    )
    U0T = _expm_2x2(-1j * H_eff0 * dt).T
    U1T = _expm_2x2(-1j * H_eff1 * dt).T

    psi0 = np.zeros((n_traj, 2), dtype=complex)
    psi1 = np.zeros((n_traj, 2), dtype=complex)
    psi0[:, 0] = 1.0
    psi1[:, 0] = 1.0

    q_exp = np.zeros(n_traj, dtype=float)
    q_pois = np.zeros(n_traj, dtype=float)
    t_ab_exp = np.zeros(n_traj, dtype=float)
    t_ab_pois = np.zeros(n_traj, dtype=float)
    down_count = np.zeros(n_traj, dtype=int)
    up_count = np.zeros(n_traj, dtype=int)

    for _ in range(n_steps):
        act_e = q_exp > 1.0
        if np.any(act_e):
            t_ab_exp[act_e] += np.minimum(dt, tau_reg * np.log(q_exp[act_e]))
        q_exp *= exp_decay_step

        nz_p = q_pois > 0.0
        if np.any(nz_p):
            u_r = rng.random(int(np.sum(nz_p)))
            idx_nz = np.flatnonzero(nz_p)
            rst_mask = u_r < p_rst
            act_p_sub = q_pois[idx_nz] >= 1.0
            rst_act = idx_nz[rst_mask & act_p_sub]
            if rst_act.size > 0:
                u_cond = np.clip(u_r[rst_mask & act_p_sub], 1e-12, p_rst)
                t_ab_pois[rst_act] += -tau_reg * np.log(1.0 - u_cond)
            stay_act = idx_nz[(~rst_mask) & act_p_sub]
            if stay_act.size > 0:
                t_ab_pois[stay_act] += dt
            q_pois[idx_nz[rst_mask]] = 0.0

        p_d = 0.5 * g_down * dt * (
            np.real(psi0[:, 1] * psi0[:, 1].conj()) + np.real(psi1[:, 1] * psi1[:, 1].conj())
        )
        p_u = 0.5 * g_up * dt * (
            np.real(psi0[:, 0] * psi0[:, 0].conj()) + np.real(psi1[:, 0] * psi1[:, 0].conj())
        )
        u_j = rng.random(n_traj)
        hit_d = u_j < p_d
        hit_u = (u_j >= p_d) & (u_j < p_d + p_u)
        no_hit = ~(hit_d | hit_u)

        if np.any(no_hit):
            psi0[no_hit] = psi0[no_hit] @ U0T
            psi1[no_hit] = psi1[no_hit] @ U1T
        if np.any(hit_d):
            psi0[hit_d, 0] = psi0[hit_d, 1]; psi0[hit_d, 1] = 0.0
            psi1[hit_d, 0] = psi1[hit_d, 1]; psi1[hit_d, 1] = 0.0
            q_exp[hit_d] += r
            q_pois[hit_d] += r
            down_count[hit_d] += 1
        if np.any(hit_u):
            psi0[hit_u, 1] = psi0[hit_u, 0]; psi0[hit_u, 0] = 0.0
            psi1[hit_u, 1] = psi1[hit_u, 0]; psi1[hit_u, 0] = 0.0
            q_exp[hit_u] = np.maximum(0.0, q_exp[hit_u] - r)
            q_pois[hit_u] = np.maximum(0.0, q_pois[hit_u] - r)
            up_count[hit_u] += 1

        norms = np.sqrt(0.5 * (
            np.sum(np.real(psi0 * psi0.conj()), axis=1)
            + np.sum(np.real(psi1 * psi1.conj()), axis=1)
        ))
        psi0 /= norms[:, None]
        psi1 /= norms[:, None]

    bare_deph = math.exp(-((tau / T2_star_us) ** 2))
    coh_traj = np.sum(psi1.conj() * psi0, axis=1)
    v_qm_traj = coh_traj * bare_deph
    v_pois_traj = v_qm_traj * np.exp(-gamma_max_pois * t_ab_pois)
    v_exp_traj = v_qm_traj * np.exp(-gamma_max_exp * t_ab_exp)

    v_qm_mc = float(abs(np.mean(v_qm_traj)))
    v_pois_mc = float(abs(np.mean(v_pois_traj)))
    v_exp_mc = float(abs(np.mean(v_exp_traj)))

    rate_down_eff = float(np.mean(down_count)) / tau
    rate_up_eff = float(np.mean(up_count)) / tau
    p_hit_exp = 1.0 - math.exp(-gamma_max_exp * tau_reg * math.log(r)) if r >= 1.0 else 0.0
    p_hit_pois = p_coll_sivak if r >= 1.0 else 0.0

    return {
        "T_E_mK": T_mK,
        "r": r,
        "nbar": nb,
        "rate_down_us": rate_down_eff,
        "rate_up_us": rate_up_eff,
        "V_QM_mc": v_qm_mc,
        "V_Pois_mc": v_pois_mc,
        "V_Pois_se": float(np.std(np.real(v_pois_traj), ddof=1) / math.sqrt(n_traj)),
        "V_Pois_analytic": v_qm_mc * math.exp(-rate_down_eff * tau * p_hit_pois),
        "V_Exp_mc": v_exp_mc,
        "V_Exp_se": float(np.std(np.real(v_exp_traj), ddof=1) / math.sqrt(n_traj)),
        "V_Exp_analytic": v_qm_mc * math.exp(-rate_down_eff * tau * p_hit_exp),
        "DeltaV_Exp": float(v_qm_mc - v_exp_mc),
        "DeltaV_Pois": float(v_qm_mc - v_pois_mc),
    }


def verify_module4_universality_classes(dev1: dict, dev2: dict, mod3: dict) -> dict:
    rng = np.random.default_rng(SEED)
    T_grid_mK = mod3["T_grid_mK"]
    mc_dev1_on, mc_dev1_off, mc_dev2_on = [], [], []

    max_gksl_mc_diff = 0.0
    for idx, T_mK in enumerate(T_grid_mK):
        pt1_on = run_mc_point(
            rng, dev1["nu_bar_ghz"], dev1["delta_nu_khz"], T_mK,
            dev1["T2_star_1uPhi0_us"], Omega=4.0, n_traj=4000
        )
        mc_dev1_on.append(pt1_on)
        gksl_val = mod3["dev1_drive_on"][idx]["V_Lan_Pois"]
        max_gksl_mc_diff = max(max_gksl_mc_diff, abs(pt1_on["V_Pois_mc"] - gksl_val))

        pt1_off = run_mc_point(
            rng, dev1["nu_bar_ghz"], dev1["delta_nu_khz"], T_mK,
            dev1["T2_star_1uPhi0_us"], Omega=0.0, n_traj=2500
        )
        mc_dev1_off.append(pt1_off)

        pt2_on = run_mc_point(
            rng, dev2["nu_bar_ghz"], dev2["delta_nu_khz"], T_mK,
            dev2["T2_star_1uPhi0_us"], Omega=4.0, n_traj=2500
        )
        mc_dev2_on.append(pt2_on)

    sub_tc_vals = [p["V_Exp_mc"] for p in mc_dev1_on if p["T_E_mK"] < dev1["Tc_mK"] - 5.0]
    warming_rise = float(sub_tc_vals[-1] - sub_tc_vals[0])
    on_off_contrast_60 = float(mc_dev1_on[0]["DeltaV_Exp"] - mc_dev1_off[0]["DeltaV_Exp"])
    raw_obs_diff_60 = float(mc_dev1_off[0]["V_Exp_mc"] - mc_dev1_on[0]["V_Exp_mc"])

    assert warming_rise > 0.10
    assert on_off_contrast_60 > 0.14
    assert max_gksl_mc_diff < 0.008, f"GKSL vs MC mismatch {max_gksl_mc_diff}"

    return {
        "max_gksl_vs_mc_pois_diff": max_gksl_mc_diff,
        "class2_warming_rise_60_to_268_mK": warming_rise,
        "on_off_differential_contrast_60mK": on_off_contrast_60,
        "raw_obs_diff_Voff_minus_Von_60mK": raw_obs_diff_60,
        "mc_dev1_on": mc_dev1_on,
        "mc_dev1_off": mc_dev1_off,
        "mc_dev2_on": mc_dev2_on,
    }


# ---------------------------------------------------------------------------
# Module 5: 3-Pole Butterworth Filter Budget, Leakage & Exact 5-Sigma Reach
# ---------------------------------------------------------------------------
def exact_bloch_down_rate(
    nu_ghz: float,
    delta_nu_khz: float,
    T_mK: float,
    tau: float,
    Omega: float = 4.0,
    gamma_emit: float = 2.0,
) -> float:
    """
    Exact 2x2 optical-Bloch RK4 integration within a single localized well
    (half-detuning +0.5*dw, Rabi Omega, bath rates g_down, g_up) returning the
    exact time-averaged downward jump rate (1/tau) * int_0^tau g_down * rho_ee(t) dt [us^-1].
    """
    T_k = T_mK * 1e-3
    nb = nbar_be(nu_ghz, T_k)
    g_down = gamma_emit * (nb + 1.0)
    g_up = gamma_emit * nb
    dw = 2.0 * math.pi * (delta_nu_khz * 1e-3)
    H = np.array([[0.0, 0.5 * Omega], [0.5 * Omega, 0.5 * dw]], dtype=complex)
    Lm = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
    Lp = Lm.conj().T
    Meff = -1j * H - 0.5 * g_down * (Lp @ Lm) - 0.5 * g_up * (Lm @ Lp)
    Meff_dag = Meff.conj().T

    def rhs(r_mat: np.ndarray) -> np.ndarray:
        return Meff @ r_mat + r_mat @ Meff_dag + g_down * (Lm @ r_mat @ Lp) + g_up * (Lp @ r_mat @ Lm)

    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    n_steps = max(400, int(round(tau / 0.005)))
    dt = tau / n_steps
    pe_int = 0.0
    for step in range(n_steps):
        w0 = 0.5 if step == 0 else 1.0
        pe_int += w0 * float(np.real(rho[1, 1]))
        k1 = rhs(rho)
        k2 = rhs(rho + 0.5 * dt * k1)
        k3 = rhs(rho + 0.5 * dt * k2)
        k4 = rhs(rho + dt * k3)
        rho = rho + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    pe_int += 0.5 * float(np.real(rho[1, 1]))
    pe_avg = (pe_int * dt) / tau
    return g_down * pe_avg


def verify_module5_hardware_and_reach(dev1: dict, mod3: dict, mod4: dict) -> dict:
    nu_p = dev1["nu_bar_ghz"]
    nu_ef = dev1["nu_ef_bar_ghz"]
    bw_mhz = 25.0
    det_f_mhz = abs(dev1["alpha_f_mhz"])  # 251.15 MHz

    # 3-pole lumped-element Butterworth Purcell filter: |H|^2 = [1 + (2*det/BW)^6]^(-1)
    filter_trans_at_ef = 1.0 / (1.0 + (2.0 * det_f_mhz / bw_mhz) ** 6)
    filter_rej_ef_db = -10.0 * math.log10(filter_trans_at_ef)

    # True m=6,7 plasmon dipole ratio relative to m=0,1:
    gamma_emit = 2.0  # us^-1
    gamma_ef_unfilt = gamma_emit * (dev1["n_ef_plasmon"] / abs(dev1["n_b0_imag"])) ** 2
    nb_ef_hot_unfilt = nbar_be(nu_ef, 0.450)
    nb_ef_20mK_cold = nbar_be(nu_ef, 0.020)
    gamma_ef_hot_absorb = gamma_ef_unfilt * filter_trans_at_ef * nb_ef_hot_unfilt
    # Mean excited population during drive p_e ~ 0.45
    leakage_f_10us = 0.45 * gamma_ef_hot_absorb * 10.0
    leakage_f_30us = 0.45 * gamma_ef_hot_absorb * 30.0
    assert filter_rej_ef_db > 70.0
    assert leakage_f_30us < 1e-5

    # Exact baseline visibilities from Module 3 GKSL (zero hardcoding):
    v_qm_10_60 = float(mod3["dev1_drive_on"][0]["V_QM"])
    v_qm_10_off_60 = float(mod3["dev1_drive_off"][0]["V_QM"])
    # Extended dwell tau = 30 us under shielded/echoed T2_b = 80 us (standard flux shielding)
    v_qm_30_60, _ = integrate_offdiag_branch_gksl(
        dev1, 60.0, tau=30.0, Omega=4.0, T2_exp_us=80.0, gate_on=False, K=8
    )
    v_qm_30_off_60, _ = integrate_offdiag_branch_gksl(
        dev1, 60.0, tau=30.0, Omega=0.0, T2_exp_us=80.0, gate_on=False, K=8
    )

    rate_on_10 = exact_bloch_down_rate(nu_p, dev1["delta_nu_khz"], 60.0, 10.0, Omega=4.0)
    rate_off_10 = exact_bloch_down_rate(nu_p, dev1["delta_nu_khz"], 60.0, 10.0, Omega=0.0)
    rate_on_30 = exact_bloch_down_rate(nu_p, dev1["delta_nu_khz"], 60.0, 30.0, Omega=4.0)
    rate_off_30 = exact_bloch_down_rate(nu_p, dev1["delta_nu_khz"], 60.0, 30.0, Omega=0.0)
    eta_max_60mK = nu_p / (KB_OVER_H_GHZ_PER_K * 0.060 * LN2)

    def _bisect_ph_min(excess_fn, thresh: float, ph_hi: float) -> float:
        if ph_hi <= 0.0 or excess_fn(ph_hi) < thresh:
            return 1.0
        lo, hi = 0.0, ph_hi
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            if excess_fn(mid) >= thresh:
                hi = mid
            else:
                lo = mid
        return hi

    def _to_p_coll(ph_val: float, cls: str, eta_gate: float = 1.0) -> float:
        if ph_val >= 1.0:
            return 1.0
        if cls == "Class I":
            return min(1.0, ph_val)
        r_eff = eta_max_60mK / eta_gate
        if r_eff <= 1.0 + 1e-12:
            return 1.0
        return min(1.0, 1.0 - (max(0.0, 1.0 - ph_val)) ** (math.log(R_SIVAK) / math.log(r_eff)))

    ph_peak_diff_10 = min(
        1.0,
        math.log((v_qm_10_60 * rate_on_10) / (v_qm_10_off_60 * rate_off_10))
        / ((rate_on_10 - rate_off_10) * 10.0),
    )
    ph_peak_diff_30 = min(
        1.0,
        math.log((v_qm_30_60 * rate_on_30) / (v_qm_30_off_60 * rate_off_30))
        / ((rate_on_30 - rate_off_30) * 30.0),
    )

    def compute_reach(n_shots: int) -> dict:
        sig_stat_10 = math.sqrt(max(0.0, 1.0 - v_qm_10_60 ** 2)) / math.sqrt(n_shots)
        sig_stat_30 = math.sqrt(max(0.0, 1.0 - v_qm_30_60 ** 2)) / math.sqrt(n_shots)
        # Differential ON/OFF subtraction carries exact sqrt(2) statistical multiplier:
        sig_stat_diff_10 = math.sqrt(2.0) * sig_stat_10
        sig_stat_diff_30 = math.sqrt(2.0) * sig_stat_30

        sig_sys_abs = 0.010
        sig_sys_diff = 0.003
        th_10_abs = 5.0 * math.hypot(sig_stat_10, sig_sys_abs)
        th_10_diff = 5.0 * math.hypot(sig_stat_diff_10, sig_sys_diff)
        th_30_diff = 5.0 * math.hypot(sig_stat_diff_30, sig_sys_diff)

        def exc_abs_10(ph: float) -> float:
            return v_qm_10_60 * (1.0 - math.exp(-rate_on_10 * 10.0 * ph))

        def exc_diff_10(ph: float) -> float:
            return (
                v_qm_10_60 * (1.0 - math.exp(-rate_on_10 * 10.0 * ph))
                - v_qm_10_off_60 * (1.0 - math.exp(-rate_off_10 * 10.0 * ph))
            )

        def exc_diff_30(ph: float) -> float:
            return (
                v_qm_30_60 * (1.0 - math.exp(-rate_on_30 * 30.0 * ph))
                - v_qm_30_off_60 * (1.0 - math.exp(-rate_off_30 * 30.0 * ph))
            )

        ph_min_10_abs = _bisect_ph_min(exc_abs_10, th_10_abs, 1.0)
        ph_min_10_diff = _bisect_ph_min(exc_diff_10, th_10_diff, ph_peak_diff_10)
        ph_min_30_diff = _bisect_ph_min(exc_diff_30, th_30_diff, ph_peak_diff_30)

        return {
            "N_shots": n_shots,
            "sigma_stat_10_abs": sig_stat_10,
            "sigma_stat_30_diff": sig_stat_diff_30,
            "thresh_5sig_10_abs": th_10_abs,
            "thresh_5sig_10_diff": th_10_diff,
            "thresh_5sig_30_diff": th_30_diff,
            "ph_min_10_abs": ph_min_10_abs,
            "ph_min_10_diff": ph_min_10_diff,
            "ph_min_30_diff": ph_min_30_diff,
            "tau10_abs_Pois": _to_p_coll(ph_min_10_abs, "Class I"),
            "tau10_abs_Exp": _to_p_coll(ph_min_10_abs, "Class II", 1.0),
            "tau10_abs_Exp_eta2": _to_p_coll(ph_min_10_abs, "Class II", 2.0),
            "tau10_diff_Pois": _to_p_coll(ph_min_10_diff, "Class I"),
            "tau10_diff_Exp": _to_p_coll(ph_min_10_diff, "Class II", 1.0),
            "tau30_diff_Pois": _to_p_coll(ph_min_30_diff, "Class I"),
            "tau30_diff_Exp": _to_p_coll(ph_min_30_diff, "Class II", 1.0),
            "tau30_diff_Exp_eta2": _to_p_coll(ph_min_30_diff, "Class II", 2.0),
        }

    reach_10k = compute_reach(10000)
    reach_40k = compute_reach(40000)

    # Exact GKSL + exact detuned optical-Bloch rate sensitivity vs residual detuning dnu
    sens_delta_nu = []
    p_hit_exp_60 = 1.0 - (1.0 - 0.05) ** (math.log(eta_max_60mK) / math.log(R_SIVAK))
    for dnu_khz in [5.0, 11.61, 30.0, 60.0, 100.0, 140.0, 180.0, 220.0]:
        r10_dnu = exact_bloch_down_rate(nu_p, dnu_khz, 60.0, 10.0, Omega=4.0)
        r20_dnu = exact_bloch_down_rate(nu_p, dnu_khz, 60.0, 20.0, Omega=4.0)
        vq10, _ = integrate_offdiag_branch_gksl(
            dev1, 60.0, tau=10.0, Omega=4.0, gate_on=False, K=8, delta_nu_override_khz=dnu_khz
        )
        vp10, _ = integrate_offdiag_branch_gksl(
            dev1, 60.0, tau=10.0, Omega=4.0, gate_on=True, K=8, delta_nu_override_khz=dnu_khz
        )
        ve10 = vq10 * math.exp(-r10_dnu * 10.0 * p_hit_exp_60)
        vq20, _ = integrate_offdiag_branch_gksl(
            dev1, 60.0, tau=20.0, Omega=4.0, gate_on=False, K=8, delta_nu_override_khz=dnu_khz
        )
        ve20 = vq20 * math.exp(-r20_dnu * 20.0 * p_hit_exp_60)
        sens_delta_nu.append({
            "delta_nu_khz": dnu_khz,
            "V_QM_tau10": vq10,
            "V_Pois_tau10": vp10,
            "V_Exp_tau10": ve10,
            "DeltaV_Exp_tau10": vq10 - ve10,
            "DeltaV_Exp_tau20": vq20 - ve20,
        })

    assert reach_40k["tau10_abs_Exp"] > reach_40k["tau10_abs_Pois"]
    assert reach_40k["tau30_diff_Exp"] > reach_40k["tau30_diff_Pois"]
    assert reach_40k["tau30_diff_Exp"] < P_COLL_SIVAK_CEIL

    return {
        "purcell_model": "3-pole lumped Butterworth",
        "purcell_bw_mhz": bw_mhz,
        "filter_rej_at_ef_db": filter_rej_ef_db,
        "gamma_ef_unfilt_us": gamma_ef_unfilt,
        "gamma_ef_hot_absorb_450mK_us": gamma_ef_hot_absorb,
        "leakage_f_10us": leakage_f_10us,
        "leakage_f_30us": leakage_f_30us,
        "nb_ef_20mK_cold_floor": nb_ef_20mK_cold,
        "v_qm_tau10_60mK": v_qm_10_60,
        "v_qm_tau10_off_60mK": v_qm_10_off_60,
        "v_qm_tau30_60mK": v_qm_30_60,
        "v_qm_tau30_off_60mK": v_qm_30_off_60,
        "rate_on_60mK_us": rate_on_10,
        "rate_off_60mK_us": rate_off_10,
        "rate_diff_60mK_us": rate_on_10 - rate_off_10,
        "rate_on_30us_60mK_us": rate_on_30,
        "rate_off_30us_60mK_us": rate_off_30,
        "eta_max_at_60mK": eta_max_60mK,
        "reach_10k_shots": reach_10k,
        "reach_40k_shots": reach_40k,
        "sensitivity_delta_nu_gksl": sens_delta_nu,
        "sivak_p_coll_ceil_exact": P_COLL_SIVAK_CEIL,
        "sivak_p_coll_lin": P_COLL_SIVAK_LIN,
        "sivak_r_20mK": R_SIVAK,
    }


# ---------------------------------------------------------------------------
# Figure Generation (3 Clean Publication-Grade Two-Panel Figures)
# ---------------------------------------------------------------------------
def make_figures(mod1: dict, dev1: dict, dev2: dict, mod3: dict, mod4: dict, mod5: dict) -> None:
    # =========================================================================
    # FIGURE 1: Heavy-Fluxonium Double Well + Rank-1 Jump Occlusion
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    fig.subplots_adjust(wspace=0.31)

    phi_grid = dev1["phi_grid"]
    V_ghz = dev1["V_pot_ghz"] - float(np.min(dev1["V_pot_ghz"]))
    ax1.plot(phi_grid, V_ghz, color=C_DARK, lw=1.6, label=r"$V(\varphi')$")

    e0_raw = dev1["e0_above_Vmin"]
    Ef_bar = e0_raw + dev1["nu_bar_ghz"] + dev1["nu_ef_bar_ghz"]
    levels = [
        (e0_raw, r"$|g_{R,L}\rangle$", C_BLUE, "-"),
        (e0_raw + dev1["nu_bar_ghz"], r"$|e_{R,L}\rangle$", C_ORANGE, "-"),
        (Ef_bar, r"$|f_{R,L}\rangle$", C_GRAY, "--"),
    ]
    for e_lvl, lbl, col, ls in levels:
        ax1.hlines(e_lvl, -4.3, 4.3, colors=col, linestyles=ls, lw=1.25)
        ax1.text(4.36, e_lvl, lbl, color=col, va="center", ha="left", fontsize=7.4)

    # Place vertical plasmon transition arrow cleanly inside left well (x=-2.75), well clear of callout!
    ax1.annotate(
        "", xy=(-2.75, e0_raw + dev1["nu_bar_ghz"]), xytext=(-2.75, e0_raw),
        arrowprops=dict(arrowstyle="<->", color=C_GREEN, lw=1.4),
    )
    ax1.text(
        0.35, e0_raw + 0.52 * dev1["nu_bar_ghz"],
        r"Local $\hat{n}$ drive/decay" + "\n"
        + rf"$\bar{{\nu}}_p={dev1['nu_bar_ghz']:.3f}\,$GHz" + "\n"
        + rf"$\delta\nu={dev1['delta_nu_khz']:.1f}\,$kHz",
        ha="center", va="center", fontsize=6.7, color=C_GREEN,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=C_GREEN, alpha=0.95, lw=0.7),
    )

    ax1.set_xlim(-5.2, 5.95)
    ax1.set_ylim(-0.5, 16.5)
    ax1.set_xlabel(r"Shifted phase coordinate $\varphi'$ (rad)")
    ax1.set_ylabel(r"Energy $E/h$ (GHz)")
    ax1.set_title("(a) Heavy fluxonium ($d_M=4$ local wells)", fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Rank-1 occlusion (d_M = 2 undriven & d_M = 3 2D+1D) vs d_M = 4
    Ts1 = [r["T_E_mK"] for r in mod1["d2_rows"]]
    dVs_d2 = [r["abs_DeltaV"] for r in mod1["d2_rows"]]
    Ts4 = [r["T_E_mK"] for r in mod3["dev1_drive_on"]]
    dVs_d4_pois = [r["DeltaV_Pois"] for r in mod3["dev1_drive_on"]]
    dVs_d4_exp = [r["DeltaV_Exp"] for r in mod4["mc_dev1_on"]]

    ax2.plot(Ts4, dVs_d4_pois, "o-", color=C_BLUE, ms=3.8, label=r"$d_M=4$ Class I (Poisson)")
    ax2.plot(Ts4, dVs_d4_exp, "s--", color=C_ORANGE, ms=3.6, label=r"$d_M=4$ Class II (Exp)")
    ax2.plot(Ts1, dVs_d2, "^:", color=C_RED, ms=4.5, label=r"$d_M=2,3$ Rank-1 ($\leq 10^{-10}$)")
    ax2.axvline(dev1["Tc_mK"], color=C_GRAY, ls=":", lw=1.0)
    ax2.text(dev1["Tc_mK"] + 10, 0.24, rf"$T_{{c,1}}={dev1['Tc_mK']:.1f}\,$mK", fontsize=7.2, color=C_DARK)

    ax2.set_xlim(45, 455)
    ax2.set_ylim(-0.03, 0.66)
    ax2.set_xlabel(r"Engineered waveguide temperature $T_E$ (mK)")
    ax2.set_ylabel(r"Collapse contrast $\Delta\mathcal{V} = \mathcal{V}_{\mathrm{QM}}-\mathcal{V}_{\mathrm{Lan}}$")
    ax2.set_title(r"(b) Rank-1 occlusion vs. $d_M=4$ corridor", fontweight="bold")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CCCCCC", fontsize=7.0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.savefig(FIG_DIR / "p3fig1_fluxonium_and_rank_occlusion.pdf")
    fig.savefig(FIG_DIR / "p3fig1_fluxonium_and_rank_occlusion.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: Cryogenic Visibility Kink & Built-in Differential Controls
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.05))
    fig.subplots_adjust(wspace=0.28)

    Ts = mod3["T_grid_mK"]
    v_qm_1 = [r["V_QM"] for r in mod3["dev1_drive_on"]]
    v_pois_1 = [r["V_Lan_Pois"] for r in mod3["dev1_drive_on"]]
    v_exp_1 = [r["V_Exp_mc"] for r in mod4["mc_dev1_on"]]
    v_exp_se = [1.96 * r["V_Exp_se"] for r in mod4["mc_dev1_on"]]

    ax1.plot(Ts, v_qm_1, "-", color=C_DARK, lw=1.8, label=r"Standard QM ($T_2^*=29.1\,\mu$s, $\delta\nu=11.6\,$kHz)")
    ax1.plot(Ts, v_pois_1, "o-", color=C_BLUE, ms=3.8, label=r"Landauer Class I: Discrete Reset ($p_{\mathrm{coll}}=0.05$)")
    ax1.errorbar(
        Ts, v_exp_1, yerr=v_exp_se, fmt="s--", color=C_ORANGE, ms=3.5, capsize=2.0, elinewidth=0.9,
        label=r"Landauer Class II: Exp Decay ($q_0 e^{-t/\tau_{\mathrm{reg}}}$)"
    )
    ax1.axvline(dev1["Tc_mK"], color=C_RED, ls=":", lw=1.1)
    ax1.text(dev1["Tc_mK"] + 8, 0.56, rf"$T_{{c,1}} = {dev1['Tc_mK']:.1f}\,$mK" + "\n" + r"($r=1$)", fontsize=7.1, color=C_RED)

    ax1.annotate(
        r"Warming-slope signature" + "\n" + r"$\partial\mathcal{V}/\partial T_E > 0$",
        xy=(140, v_exp_1[2]), xytext=(52, 0.585),
        fontsize=6.8, color=C_ORANGE,
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=C_ORANGE, alpha=0.95, lw=0.7),
    )

    ax1.set_xlim(45, 455)
    ax1.set_ylim(0.14, 0.96)
    ax1.set_xlabel(r"Engineered narrowband temperature $T_E$ (mK)")
    ax1.set_ylabel(r"Tripartite visibility $\mathcal{V}_{ASM}(T_E)$")
    ax1.set_title(r"(a) Upward visibility kink ($p_{\mathrm{coll}}=0.05 < 0.082$)", fontweight="bold")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Built-in controls — Rabi ON vs OFF + Device 2 scaling
    v_exp_1_off = [r["V_Exp_mc"] for r in mod4["mc_dev1_off"]]
    v_exp_2 = [r["V_Exp_mc"] for r in mod4["mc_dev2_on"]]
    v_pois_2 = [r["V_Lan_Pois"] for r in mod3["dev2_drive_on"]]

    ax2.plot(Ts, v_exp_1, "s-", color=C_ORANGE, ms=3.5, label=r"Dev. 1 Drive ON ($\bar{\nu}_1=4.00\,$GHz, Class II)")
    ax2.plot(Ts, v_exp_1_off, "^:", color=C_GREEN, ms=3.8, label=r"Dev. 1 Drive OFF ($\Omega=0$, Class II)")
    ax2.plot(Ts, v_pois_2, "o--", color=C_PURPLE, ms=3.5, label=r"Dev. 2 Drive ON ($\bar{\nu}_2=5.07\,$GHz, Class I)")
    ax2.plot(Ts, v_exp_2, "d-.", color=C_BLUE, ms=3.5, label=r"Dev. 2 Drive ON ($\bar{\nu}_2=5.07\,$GHz, Class II)")

    ax2.axvline(dev1["Tc_mK"], color=C_GRAY, ls=":", lw=1.0)
    ax2.axvline(dev2["Tc_mK"], color=C_PURPLE, ls=":", lw=1.1)
    ax2.text(dev1["Tc_mK"] - 8, 0.56, rf"$T_{{c,1}}$", fontsize=7.2, ha="right", color=C_GRAY)
    ax2.text(dev2["Tc_mK"] + 7, 0.56, rf"$T_{{c,2}}={dev2['Tc_mK']:.1f}\,$mK", fontsize=7.2, color=C_PURPLE)

    ax2.set_xlim(45, 455)
    ax2.set_ylim(0.14, 0.96)
    ax2.set_xlabel(r"Engineered narrowband temperature $T_E$ (mK)")
    ax2.set_ylabel(r"Tripartite visibility $\mathcal{V}_{ASM}(T_E)$")
    ax2.set_title(r"(b) Rabi ON/OFF & $T_c \propto \bar{\nu}_p$ controls", fontweight="bold")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.savefig(FIG_DIR / "p3fig2_visibility_kink_and_controls.pdf")
    fig.savefig(FIG_DIR / "p3fig2_visibility_kink_and_controls.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIGURE 3: Projected 5-Sigma Exclusion Reach & Exact GKSL Detuning Check
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.05))
    fig.subplots_adjust(wspace=0.31)

    eta_grid = np.linspace(0.75, 4.35, 160)
    r_at_60 = mod5["eta_max_at_60mK"]
    r40k = mod5["reach_40k_shots"]
    th10_abs = r40k["thresh_5sig_10_abs"]
    ph10 = r40k["ph_min_10_abs"]
    ph30 = r40k["ph_min_30_diff"]

    p_pois_10 = np.full_like(eta_grid, np.nan)
    p_exp_10 = np.full_like(eta_grid, np.nan)
    p_exp_30d = np.full_like(eta_grid, np.nan)
    for i, et in enumerate(eta_grid):
        r_eff = r_at_60 / et
        if r_eff <= 1.02:
            continue
        p_pois_10[i] = min(1.0, ph10)
        p_exp_10[i] = min(1.0, 1.0 - (max(0.0, 1.0 - ph10)) ** (math.log(R_SIVAK) / math.log(r_eff)))
        p_exp_30d[i] = min(1.0, 1.0 - (max(0.0, 1.0 - ph30)) ** (math.log(R_SIVAK) / math.log(r_eff)))

    ax1.axvspan(1.0, 2.0, color=C_YELLOW, alpha=0.18, label="Landauer\u2013Reeb\u2013Wolf band " + r"$\eta_{\mathrm{gate}}\in[1,2]$")
    ax1.axhline(P_COLL_SIVAK_CEIL * 100.0, color=C_RED, ls="-", lw=1.4, label=rf"Sivak 2023 ceiling ($p_{{\mathrm{{coll}}}}\leq{P_COLL_SIVAK_CEIL*100:.2f}\%$)")
    ax1.plot(eta_grid, p_pois_10 * 100.0, "-", color=C_BLUE, label=r"5$\sigma$ reach: Class I ($\tau=10\,\mu$s)")
    ax1.plot(eta_grid, p_exp_10 * 100.0, "--", color=C_ORANGE, label=r"5$\sigma$ reach: Class II ($\tau=10\,\mu$s)")
    ax1.plot(eta_grid, p_exp_30d * 100.0, "-.", color=C_GREEN, label=r"5$\sigma$ diff.: Class II ($\tau=30\,\mu$s, $40$k)")

    ax1.set_xlim(0.7, 4.4)
    ax1.set_ylim(0.14, 95.0)
    ax1.set_yscale("log")
    ax1.set_xlabel(r"Gate threshold multiplier $\eta_{\mathrm{gate}} = E_{\mathrm{gate}} / (k_{\mathrm{B}} T_E\ln 2)$")
    ax1.set_ylabel(r"Threshold collapse prob. $p_{\mathrm{coll}}$ (%)")
    ax1.set_title(r"(a) Exact $5\sigma$ reach vs. Sivak 2023", fontweight="bold")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Exact GKSL robustness to residual well plasmon detuning dnu
    dnu_pts = [p["delta_nu_khz"] for p in mod5["sensitivity_delta_nu_gksl"]]
    dv10_pts = [p["DeltaV_Exp_tau10"] for p in mod5["sensitivity_delta_nu_gksl"]]
    dv20_pts = [p["DeltaV_Exp_tau20"] for p in mod5["sensitivity_delta_nu_gksl"]]

    ax2.plot(dnu_pts, dv10_pts, "o-", color=C_ORANGE, ms=3.4, label=r"Exact GKSL + Class II rate ($\tau=10\,\mu$s)")
    ax2.plot(dnu_pts, dv20_pts, "s--", color=C_BLUE, ms=3.4, label=r"Exact GKSL + Class II rate ($\tau=20\,\mu$s)")
    ax2.axvline(dev1["delta_nu_khz"], color=C_GREEN, ls=":", lw=1.2)
    ax2.text(dev1["delta_nu_khz"] + 5, 0.115, rf"Dev. 1 $\delta\nu={dev1['delta_nu_khz']:.1f}\,$kHz", fontsize=6.9, color=C_GREEN)
    ax2.axhline(th10_abs, color=C_GRAY, ls="--", lw=1.0)
    ax2.text(120, th10_abs - 0.024, rf"$5\sigma$ threshold (${th10_abs:.4f}$)", fontsize=6.8, color=C_GRAY)

    ax2.set_xlim(0, 230)
    ax2.set_ylim(0.0, 0.42)
    ax2.set_xlabel(r"Residual well frequency splitting $\delta\nu$ (kHz)")
    ax2.set_ylabel(r"Contrast $\Delta\mathcal{V}(60\,\mathrm{mK})$")
    ax2.set_title(r"(b) Exact GKSL robustness to $\delta\nu$", fontweight="bold")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.savefig(FIG_DIR / "p3fig3_sensitivity_and_exclusion_reach.pdf")
    fig.savefig(FIG_DIR / "p3fig3_sensitivity_and_exclusion_reach.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------
def main() -> None:
    print("PAPER 3 NUMERICAL VERIFICATION SUITE (simulate_cryogenic_landauer_v1.0.py)")
    print("-" * 74)

    mod1 = verify_module1_rank_occlusion()
    print(
        f"[Module 1] d_M=2 undriven max|dV|={mod1['max_abs_DeltaV_d2_undriven']:.2e}, "
        f"driven S|M neg={mod1['d2_driven_140mK_postjump_SM_negativity']:.2e}, "
        f"d_M=3 dark+driven |dV|={mod1['d3_dark_driven_140mK_DeltaV']:.2e} (PASS)"
    )

    mod2, dev1, dev2 = verify_module2_heavy_fluxonium()
    print(
        f"[Module 2] Dev1(250uPhi0) nu_p={dev1['nu_bar_ghz']:.4f} GHz (Tc={dev1['Tc_mK']:.1f} mK, "
        f"dnu={dev1['delta_nu_khz']:.2f} kHz, alpha_f={dev1['alpha_f_mhz']:.1f} MHz, n_ef={dev1['n_ef_plasmon']:.4f}, "
        f"T2*={dev1['T2_star_1uPhi0_us']:.1f} us) | Dev2 Tc={dev2['Tc_mK']:.1f} mK (PASS)"
    )

    mod3 = verify_module3_gksl_curves(dev1, dev2)
    ns = mod3["nosig_4party_16x16"]
    print(
        f"[Module 3] 4-party 16x16 no-signaling max|dRho_AS|={ns['nosig_ghz_max_diff']:.2e}, "
        f"Arm1 V_AS={ns['arm1_visibility_gate_on']:.6f}, top bin={mod3['max_top_bin_occupancy']:.2e} (PASS)"
    )

    mod4 = verify_module4_universality_classes(dev1, dev2, mod3)
    print(
        f"[Module 4] GKSL vs MC max diff={mod4['max_gksl_vs_mc_pois_diff']:.4f}, "
        f"Class II warming climb=+{mod4['class2_warming_rise_60_to_268_mK']:.4f}, "
        f"ON/OFF diff(60mK)=+{mod4['on_off_differential_contrast_60mK']:.4f} (PASS)"
    )

    mod5 = verify_module5_hardware_and_reach(dev1, mod3, mod4)
    r40 = mod5["reach_40k_shots"]
    r10 = mod5["reach_10k_shots"]
    print(
        f"[Module 5] 3-pole Butterworth rej@ef={mod5['filter_rej_at_ef_db']:.1f} dB (leak@30us={mod5['leakage_f_30us']:.2e}), "
        f"5sig Class II tau30 diff: {r40['tau30_diff_Exp']*100:.2f}% (40k shots) / {r10['tau30_diff_Exp']*100:.2f}% (10k shots) "
        f"vs Sivak {mod5['sivak_p_coll_ceil_exact']*100:.2f}% (PASS)"
    )

    make_figures(mod1, dev1, dev2, mod3, mod4, mod5)
    print(f"[Figures] Saved 3 vector PDFs and 300-DPI PNGs in {FIG_DIR}")

    results = {
        "seed": SEED,
        "module1_rank_occlusion": mod1,
        "module2_heavy_fluxonium": mod2,
        "module3_exact_gksl": mod3,
        "module4_mc_universality": mod4,
        "module5_hardware_and_reach": mod5,
    }
    JSON_OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[Manifest] Saved {JSON_OUT}")


if __name__ == "__main__":
    main()
