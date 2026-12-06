# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "matplotlib>=3.8",
# ]
# ///
"""
Four Causal and Thermodynamic Barriers to Landauer-Gated Wavefunction Collapse
==============================================================================
Standalone, OS-independent, deterministic numerical verification suite
generating all quantitative checks and all 3 publication vector figures
(bfig1_causality_and_pinch, bfig2_isothermal_and_bimodal,
bfig3_empirical_exclusions) for landauer_collapse_barriers_v1.0.tex.

Dependencies: numpy, matplotlib (zero SciPy dependency; headless Agg backend).

Run with:
    uv run simulate_landauer_barriers_v1.0.py
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LN2 = math.log(2.0)
OUT_DIR = Path(__file__).resolve().parent / "figures_barriers"


# =============================================================================
# PILLAR 1: Exact 4-Party GKSL (K=64) — Remote-Bath Causality No-Go vs Local Gate
# =============================================================================
def run_pillar1_gksl(
    entangled_sm: bool,
    gamma_fric: float,
    gate_on_s_remote: bool = False,
    K: int = 64,
    dq: float = 0.25,
    e_gate: float = 1.0,
    gamma_max: float = 15.0,
    t_final: float = 0.5,
    n_steps: int = 100,
) -> dict:
    """
    Exact 4-party GKSL integration on H_A(2) x H_S(2) x H_M(2) x H_E(K)
    in the interaction picture (H_A = H_S = H_ME = 0) exploiting exact
    block-diagonality in register index k in {0, ..., K-1}.
      - gate_on_s_remote=False: strictly local ancilla-only gate I_A x I_S x Pi_j^(M) x |k><k|_E
      - gate_on_s_remote=True:  remote S-acting gate I_A x Pi_j^(S) x I_M x |k><k|_E (No-Go!)
    Initial state:
      - Uncoupled (Arm 1): |Phi^+_AS> |0_M> |0_E>
      - Entangled (Arm 2): CNOT_SM (|Phi^+_AS> |0_M>) |0_E> = (|000>+|111>)/sqrt(2) |0_E>
    Discrete step convention: Theta(0) = 1.
    """
    dim_asm = 8
    blocks = np.zeros((K, dim_asm, dim_asm), dtype=np.complex128)
    psi = np.zeros(dim_asm, dtype=np.complex128)
    if entangled_sm:
        psi[0] = 1.0 / math.sqrt(2.0)  # |0_A 0_S 0_M>
        psi[7] = 1.0 / math.sqrt(2.0)  # |1_A 1_S 1_M>
    else:
        psi[0] = 1.0 / math.sqrt(2.0)  # |0_A 0_S 0_M>
        psi[6] = 1.0 / math.sqrt(2.0)  # |1_A 1_S 0_M>
    blocks[0] = np.outer(psi, psi.conj())

    # Projector masks on H_A x H_S x H_M
    idx = np.arange(dim_asm)
    if gate_on_s_remote:
        bit = (idx >> 1) & 1  # S qubit bit
    else:
        bit = idx & 1         # M ancilla bit
    off_mask = (bit[:, None] != bit[None, :]).astype(float)

    q_vals = np.arange(K, dtype=float) * dq
    active = (q_vals >= e_gate - 1e-12).astype(float)

    def rhs(b: np.ndarray) -> np.ndarray:
        db = np.zeros_like(b)
        if gamma_fric > 0.0:
            db[:-1] -= gamma_fric * b[:-1]
            db[1:] += gamma_fric * b[:-1]
        # Sum_{j=0,1} D[Pi_j](rho) damps off-diagonal blocks between j=0 and j=1 at rate gamma_max
        db -= gamma_max * active[:, None, None] * (b * off_mask[None, :, :])
        return db

    dt = t_final / n_steps
    for _ in range(n_steps):
        k1 = rhs(blocks)
        k2 = rhs(blocks + 0.5 * dt * k1)
        k3 = rhs(blocks + 0.5 * dt * k2)
        k4 = rhs(blocks + dt * k3)
        blocks = blocks + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    rho_asm = np.sum(blocks, axis=0)
    rho_t = rho_asm.reshape(2, 2, 2, 2, 2, 2)
    rho_A = np.einsum("asmxsm->ax", rho_t)
    rho_S = np.einsum("asmaym->sy", rho_t)
    rho_AS = np.einsum("asmxym->asxy", rho_t).reshape(4, 4)

    # Ideal Arm-2 reversal CNOT_SM^dag: maps |1_S 1_M> <-> |1_S 0_M>
    cnot = np.eye(dim_asm, dtype=np.complex128)
    for a in (0, 1):
        i0 = (a << 2) | (1 << 1) | 0
        i1 = (a << 2) | (1 << 1) | 1
        cnot[i0, i0] = 0.0
        cnot[i1, i1] = 0.0
        cnot[i0, i1] = 1.0
        cnot[i1, i0] = 1.0
    rho_rev = cnot @ rho_asm @ cnot.T
    rho_AS_rev = np.einsum("asmxym->asxy", rho_rev.reshape(2, 2, 2, 2, 2, 2)).reshape(4, 4)

    eigs = np.linalg.eigvalsh(0.5 * (rho_asm + rho_asm.conj().T))
    return {
        "trace": float(np.real(np.trace(rho_asm))),
        "min_eig": float(np.min(eigs)),
        "top_pileup": float(np.real(np.trace(blocks[-1]))),
        "rho_A": rho_A,
        "rho_S": rho_S,
        "coh_AS_pre": float(2.0 * abs(rho_AS[0, 3])),
        "coh_AS_arm2": float(2.0 * abs(rho_AS_rev[0, 3])),
    }


# =============================================================================
# PILLAR 2: Exact Full Bosonic Pointer Parity Unmasking in H_S x H_P x H_E
# =============================================================================
def verify_pillar2_bosonic_parity_unmasking(
    d_val: float = 1.0,
    r: float = 1.73,
    lam: float = 12.0,
    N_p: int = 18,
    N_e: int = 18,
    kappa_t: float = 10.0,
) -> tuple[float, float]:
    """
    Exact three-party bosonic decay on H_S(2) x H_P(N_p) x H_E(N_e) starting from
    (|0_S>|+d_P> + |1_S>|-d_P>)/sqrt(2) |0_E> under cavity photon loss into bath
    Fock register n_E in {0, ..., N_e - 1} up to kappa*t = 10.0, followed by the
    S-acting Fock-conditioned gate
        L_{Fock,j}^{(S)} = sqrt(gamma_max) sum_{n >= n_th} Pi_j^(S) x I_P x |n><n|_E
    with n_th = ceil(1/r) = 1 and gamma_max * tau_gate = lam = 12.0.
    Demonstrates parity unmasking:
      - Unitary / local I_S x K_{PE} visibility: e^{-2|d|^2} = 0.135335
      - S-acting Fock-gated visibility:          -> e^{-|d|^2} = 0.367879 (num: 0.367861)
    """
    ns = np.arange(N_p, dtype=float)
    log_fact = np.array([math.lgamma(n + 1.0) for n in ns])
    c_plus = np.exp(-0.5 * d_val**2) * (d_val**ns) / np.exp(0.5 * log_fact)
    c_minus = np.exp(-0.5 * d_val**2) * ((-d_val) ** ns) / np.exp(0.5 * log_fact)

    # Off-diagonal S-coherence block rho_01^{(n_E)} on H_P for each bath Fock sector n_E
    blocks = np.zeros((N_e, N_p, N_p), dtype=np.complex128)
    blocks[0] = 0.5 * np.outer(c_plus, c_minus.conj())

    a_op = np.diag(np.sqrt(np.arange(1, N_p, dtype=float)), 1)
    ad_a = a_op.T @ a_op

    n_steps = 250
    dt = kappa_t / n_steps

    def rhs(b: np.ndarray) -> np.ndarray:
        db = np.zeros_like(b)
        for n in range(N_e):
            db[n] += -0.5 * (ad_a @ b[n] + b[n] @ ad_a)
            if n > 0:
                db[n] += a_op @ b[n - 1] @ a_op.T
        return db

    for _ in range(n_steps):
        k1 = rhs(blocks)
        k2 = rhs(blocks + 0.5 * dt * k1)
        k3 = rhs(blocks + 0.5 * dt * k2)
        k4 = rhs(blocks + dt * k3)
        blocks = blocks + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    # Unitary visibility = 2 | sum_{n_E} Tr_P(rho_01^{(n_E)}) |
    v_unitary = float(2.0 * abs(sum(np.trace(blocks[n]) for n in range(N_e))))

    # S-acting Fock-conditioned gate: damps off-diagonal S-coherence in sectors n_E * r >= 1
    n_th = math.ceil(1.0 / r)
    s_gated = 0.0 + 0.0j
    for n in range(N_e):
        damp = math.exp(-lam) if n >= n_th else 1.0
        s_gated += damp * np.trace(blocks[n])
    v_gated = float(2.0 * abs(s_gated))
    return v_unitary, v_gated


# =============================================================================
# PILLAR 3a: Exact Driven Finite-T Davies Master Eq vs Fisher-Rao Bound
# =============================================================================
def simulate_exact_davies_isothermal(
    gamma0_tau_list: list[float],
    F_target: float = 0.75,
    n_steps: int = 1200,
) -> list[dict]:
    """
    Exact driven finite-T secular Davies master equation for a 2-level ancilla
    starting at p_0(0) = 0.5 with linear dimensionless gap ramp beta*eps(t) = u_f*(t/tau)
    and constant total relaxation rate Gamma(t) = gamma_0:
        dp_0/dt = gamma_0 * (p_eq(t) - p_0(t)),   p_eq(t) = 1 / (1 + exp(-u(t)))
        V_QM(tau) = exp(-0.5 * gamma_0 * tau)
        beta*<Q> = int_0^tau u(t) * (dp_0/dt) dt
    For each gamma_0*tau, u_f is solved by bisection so p_0(tau) = F_target exactly.
    """
    H2_F = -(F_target * math.log2(F_target) + (1.0 - F_target) * math.log2(1.0 - F_target))
    x_min = 1.0 - H2_F
    L_fr = 2.0 * math.asin(math.sqrt(F_target)) - 0.5 * math.pi  # pi/6 for F=0.75

    def integrate_ramp(gt: float, u_f: float) -> tuple[float, float]:
        dt = gt / n_steps
        p = 0.5
        beta_q = 0.0
        for i in range(n_steps):
            u_m = u_f * ((i + 0.5) / n_steps)
            p_eq = 1.0 / (1.0 + math.exp(-u_m))
            p_new = p_eq + (p - p_eq) * math.exp(-dt)
            beta_q += u_m * (p_new - p)
            p = p_new
        return p, beta_q / LN2

    results = []
    for gt in gamma0_tau_list:
        lo, hi = 0.5, 40.0
        for _ in range(55):
            mid = 0.5 * (lo + hi)
            p_end, _ = integrate_ramp(gt, mid)
            if p_end < F_target:
                lo = mid
            else:
                hi = mid
        u_sol = 0.5 * (lo + hi)
        p_end, x_tot = integrate_ramp(gt, u_sol)
        x_exc = max(x_tot - x_min, 1e-9)
        v_exact = math.exp(-0.5 * gt)
        v_bound = math.exp(-(L_fr**2) / (2.0 * LN2 * x_exc))
        results.append({
            "gamma0_tau": gt,
            "u_f": u_sol,
            "p_end": p_end,
            "x_tot": x_tot,
            "x_exc": x_exc,
            "v_exact": v_exact,
            "v_bound": v_bound,
        })
    return results


# =============================================================================
# PILLAR 3b: Fine-Step Exact-Transition Quantum-Jump MC (Bimodal Quasistatic Heat)
# =============================================================================
def simulate_quasistatic_bimodal_mc(
    tau: float = 40.0,
    gamma_0: float = 2.0,
    F_target: float = 0.75,
    n_traj: int = 30000,
    n_steps: int = 4000,
    seed: int = 20261204,
) -> dict:
    """
    Fine-step discrete-time quantum-jump Monte Carlo (gamma_0 * dt = 0.02, using
    exact two-state exponential transition probabilities per step) for quasistatic
    partial erasure (p_0: 0.5 -> 0.75, gamma_0 * tau = 80):
      1. Jarzynski identity <exp(-Sigma)> = 1.000
      2. Irreducible bimodal quasistatic heat distribution:
           Q_qs/E_L in { +log2(2F) = +0.5850 (w.p. 0.75), log2(2(1-F)) = -1.0000 (w.p. 0.25) }
           sigma_{x,qs} = sqrt(F(1-F)) * log2(F/(1-F)) = 0.6863 (i.e. sigma_{Q,qs} = 0.6863 E_L).
    """
    rng = np.random.default_rng(seed)
    dt = tau / n_steps
    eps_f = math.log(F_target / (1.0 - F_target))  # quasistatic final gap ln(3)
    relax_factor = 1.0 - math.exp(-gamma_0 * dt)   # exact 2-state CTMC step factor

    state = rng.integers(0, 2, size=n_traj)
    beta_Q = np.zeros(n_traj, dtype=float)

    for i in range(n_steps):
        eps_m = eps_f * ((i + 0.5) / n_steps)
        p_eq = 1.0 / (1.0 + math.exp(-eps_m))
        p_down = p_eq * relax_factor          # exact 1 -> 0 transition prob over dt
        p_up = (1.0 - p_eq) * relax_factor    # exact 0 -> 1 transition prob over dt
        u = rng.random(n_traj)
        jump_down = (state == 1) & (u < p_down)
        jump_up = (state == 0) & (u < p_up)
        beta_Q[jump_down] += eps_m
        beta_Q[jump_up] -= eps_m
        state[jump_down] = 0
        state[jump_up] = 1

    F_end = float(np.mean(state == 0))
    ds_sys = np.where(state == 0, math.log(0.5 / F_end), math.log(0.5 / (1.0 - F_end)))
    sigma_traj = beta_Q + ds_sys   # exact dimensionless entropy production Sigma (nats)
    x_Q = beta_Q / LN2             # Q / E_L
    x_Sig = sigma_traj / LN2       # Sigma / ln 2 (bits)

    x_min = 1.0 - (-(F_end * math.log2(F_end) + (1.0 - F_end) * math.log2(1.0 - F_end)))
    x_exc_mc = float(np.mean(x_Q) - x_min)
    sigma_x_qs_exact = math.sqrt(F_target * (1.0 - F_target)) * math.log2(F_target / (1.0 - F_target))

    return {
        "F_end": F_end,
        "x_Q": x_Q,
        "x_Sig": x_Sig,
        "mean_x_Q": float(np.mean(x_Q)),
        "std_x_Q": float(np.std(x_Q)),
        "std_x_Sig": float(np.std(x_Sig)),
        "x_exc_mc": x_exc_mc,
        "sigma_fdt_pred": math.sqrt((2.0 / LN2) * max(x_exc_mc, 1e-9)),
        "sigma_x_qs_exact": sigma_x_qs_exact,
        "jarzynski_avg": float(np.mean(np.exp(-sigma_traj))),
    }


# =============================================================================
# FIGURE 1: Pillar 1 (Causality No-Go) & Pillar 2 (Few-Photon Pinch)
# =============================================================================
def make_bfig1_causality_and_pinch(fric_vals, coh_ent, coh_unc, coh_nogo):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4), constrained_layout=True)

    # Panel (a): Pillar 1 — Exact 4-party GKSL Causality No-Go (K=64, gamma_max=15)
    ax1.plot(fric_vals, coh_unc, color="#006d2c", lw=2.3,
             label=r"Local ancilla-only ($\hat{I}_S \otimes \hat{\Pi}_j^{(M)}$), uncoupled $U_{SM}=\hat{I}$: $\mathcal{V}_{AS}\equiv 1$")
    ax1.plot(fric_vals, coh_ent, color="#d94801", lw=2.3, marker="o", ms=4.2,
             label=r"Local ancilla-only ($\hat{I}_S \otimes \hat{\Pi}_j^{(M)}$), entangled $S$–$M$: Arm 2 $\mathcal{V}_{\mathrm{res}}$")
    ax1.plot(fric_vals, coh_nogo, color="#756bb1", lw=1.9, ls="--", marker="s", ms=3.8,
             label=r"Remote $S$-gate ($\hat{\Pi}_j^{(S)} \otimes |k\rangle\langle k|_E$), uncoupled $U_{SM}=\hat{I}$ (No-Go!)")

    ax1.text(
        10.2, 0.78,
        "Exact 4-party GKSL ($K=64$, $\\gamma_{\\max}=15$):\n"
        "Ancilla-only gate:\n"
        "$\\max_{i,j}|(\\Delta\\hat{\\rho}_A)_{ij}| = \\max_{i,j}|(\\Delta\\hat{\\rho}_S)_{ij}| < 10^{-15}$\n"
        "Remote $S$-gate collapses uncoupled $S$\n"
        "($1.000 \\rightarrow 0.253$ at $\\gamma_{\\mathrm{fric}}=12$)",
        fontsize=6.9, color="#1b4f72", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#eef6fc", edgecolor="#3182bd", lw=0.9),
    )
    ax1.set_xlim(0.0, 16.0)
    ax1.set_ylim(-0.04, 1.08)
    ax1.set_xlabel(r"Bath Excess-Dissipation Rate $\gamma_{\mathrm{fric}}$ ($\gamma_{\max}=15$, $t=0.5$, $\Delta q = 0.25\,E_L$)")
    ax1.set_ylabel(r"Recovered Coherence $\mathcal{V}$")
    ax1.set_title("(a) Pillar 1: Remote-Bath Causality No-Go vs. Ancilla-Only Gate", fontweight="bold", pad=6)
    ax1.grid(True, ls=":", alpha=0.45)
    ax1.legend(loc="lower left", framealpha=0.94, fontsize=6.7)

    # Panel (b): Pillar 2 — Few-Photon Visibility-Fluctuation Pinch across r = h*nu / (k_B T ln 2)
    r_grid = np.logspace(-2.0, 1.5, 300)
    v_unit_crit = np.exp(-2.0 / r_grid)
    sigma_th_ratio = r_grid * np.sqrt(2.0**r_grid) / (2.0**r_grid - 1.0)
    p_zero_at_crit = np.exp(-1.0 / r_grid)

    ax2.plot(r_grid, v_unit_crit, color="#d94801", lw=2.3,
             label=r"Coherent overlap at $x=1$: $\mathcal{V}_{\mathrm{unitary}} = e^{-2/r}$")
    ax2.plot(r_grid, p_zero_at_crit, color="#2b8cbe", lw=2.1, ls="-.",
             label=r"Poisson washout floor at $x=1$: $P(n=0) = e^{-1/r}$")
    ax2.plot(r_grid, sigma_th_ratio, color="#6a51a3", lw=2.1, ls="--",
             label=r"Equilibrium BE noise $\sigma_{\mathrm{th}}/E_L = r\sqrt{2^r}/(2^r-1)$")

    ax2.axvspan(1e-2, 0.25, color="#fee8c8", alpha=0.38, zorder=1)
    ax2.axvspan(1.0, 31.6, color="#efedf5", alpha=0.45, zorder=1)
    ax2.axvline(1.0, color="#555555", lw=1.0, ls=":")

    ax2.text(0.052, 0.55, "$r \\ll 1$ pinch:\n$e^{-2/r} \\ll 10^{-3}$\n& $\\sigma_{\\mathrm{th}}/E_L \\to 1.44$",
             fontsize=7.3, color="#8c2d04", ha="center", va="center", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff5eb", edgecolor="#d94801", lw=0.8))
    ax2.text(27.0, 1.40, "$r \\geq 1$ pinch:\nPoisson washout ($e^{-x/r}$)\n+ $S$-gate parity unmasking\n($e^{-2|d|^2} \\to e^{-|d|^2}$)",
             fontsize=6.8, color="#4a1486", ha="right", va="center", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#f2f0f7", edgecolor="#756bb1", lw=0.8))

    ax2.set_xscale("log")
    ax2.set_xlim(1e-2, 30.0)
    ax2.set_ylim(-0.04, 1.96)
    ax2.set_xlabel(r"Single-Photon Landauer Ratio $r = h\nu / (k_B T \ln 2)$")
    ax2.set_ylabel(r"Visibility / Normalized Fluctuation Ratio")
    ax2.set_title(r"(b) Pillar 2: Few-Photon Visibility–Fluctuation Pinch", fontweight="bold", pad=6)
    ax2.grid(True, which="major", ls=":", alpha=0.45)
    ax2.legend(loc="upper right", framealpha=0.94, fontsize=6.8)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "bfig1_causality_and_pinch.png", dpi=300)
    fig.savefig(OUT_DIR / "bfig1_causality_and_pinch.pdf")
    plt.close(fig)


# =============================================================================
# FIGURE 2: Pillar 3a (Fisher-Rao Bound + Exact Davies ODE) & Pillar 3b (MC Bimodal Heat)
# =============================================================================
def make_bfig2_isothermal_and_bimodal(davies_res: list[dict], mc_res: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4), constrained_layout=True)

    # Panel (a): Pillar 3a — Exact Fisher-Rao Cauchy-Schwarz Bound vs Exact Davies ODE
    x_exc_grid = np.logspace(-1.5, 1.0, 200)
    L_fr = math.pi / 6.0
    v_fr_bound = np.exp(-(L_fr**2) / (2.0 * LN2 * x_exc_grid))

    ax1.axhline(math.sqrt(0.5), color="#888888", lw=1.6, ls="--",
                label=r"Invalid $T=0$ amplitude-damping baseline ($\sqrt{1-p_{\mathrm{reset}}} = 0.707$)")
    ax1.plot(x_exc_grid, v_fr_bound, color="#08519c", lw=2.3,
             label=r"Exact Fisher–Rao QM bound: $\mathcal{V}_{\mathrm{QM}} \leq \exp(-0.1978/x_{\mathrm{excess}})$")
    ax1.fill_between(x_exc_grid, v_fr_bound, 1.0, color="#deebf7", alpha=0.45,
                     label=r"Forbidden in finite-$T$ Markovian QM")

    xs_ode = np.array([d["x_exc"] for d in davies_res])
    vs_ode = np.array([d["v_exact"] for d in davies_res])
    ax1.plot(xs_ode, vs_ode, color="#d94801", lw=2.2, marker="o", ms=4.5,
             label=r"Exact driven finite-$T$ Davies master eq. ($F = 0.75$)")

    ax1.text(
        0.13, 0.52,
        "Slow quasistatic limit\n($x_{\\mathrm{excess}} \\ll 1$):\nStandard QM ALREADY\ncrushes $\\mathcal{V}_{\\mathrm{QM}} \\to 0$!",
        fontsize=7.4, color="#084594", ha="center", va="center", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#eef6fc", edgecolor="#3182bd", lw=0.9),
    )

    ax1.set_xscale("log")
    ax1.set_xlim(0.04, 6.0)
    ax1.set_ylim(-0.02, 0.85)
    ax1.set_xlabel(r"Normalized Excess Dissipation $x_{\mathrm{excess}} = \langle Q_{\mathrm{excess}}\rangle / (k_B T \ln 2)$")
    ax1.set_ylabel(r"Standard-QM Coherence $\mathcal{V}_{\mathrm{QM}}$ ($F = 0.75$)")
    ax1.set_title("(a) Pillar 3a: Fisher–Rao Isothermal Coherence Bound", fontweight="bold", pad=6)
    ax1.grid(True, which="major", ls=":", alpha=0.45)
    ax1.legend(loc="lower right", framealpha=0.94, fontsize=6.7)

    # Panel (b): Pillar 3b — Fine-Step Quantum-Jump MC Quasistatic Bimodal Heat
    x_Q = mc_res["x_Q"]
    x_Sig = mc_res["x_Sig"]
    bins = np.linspace(-2.0, 2.0, 81)
    ax2.hist(x_Q, bins=bins, density=True, color="#fdae6b", edgecolor="#a63603", alpha=0.75,
             label=rf"Exact MC heat $Q/E_L$ ($\sigma_x = {mc_res['std_x_Q']:.3f}$, bimodal!)")
    ax2.hist(x_Sig, bins=bins, density=True, color="#6baed6", edgecolor="#08519c", alpha=0.60,
             label=rf"Exact MC entropy prod. $\Sigma/\ln 2$ ($\sigma_{{\Sigma/\ln 2}} = {mc_res['std_x_Sig']:.3f}$)")

    ax2.axvline(math.log2(1.5), color="#a63603", lw=1.4, ls="--")
    ax2.axvline(-1.0, color="#a63603", lw=1.4, ls="--")
    ax2.text(math.log2(1.5) + 0.08, 2.35, r"$+\log_2(1.5) = +0.585$" + "\n(w.p. 0.75)",
             fontsize=7.2, color="#8c2d04", ha="left", va="center", fontweight="bold")
    ax2.text(-1.05, 1.45, r"$-1.000$" + "\n(w.p. 0.25)",
             fontsize=7.2, color="#8c2d04", ha="right", va="center", fontweight="bold")

    ax2.text(
        -0.95, 2.95,
        f"Quasistatic limit ($x_{{\\mathrm{{excess}}}} = {mc_res['x_exc_mc']:.4f}$):\n"
        f"Jarzynski check: $\\langle e^{{-\\Sigma}}\\rangle = {mc_res['jarzynski_avg']:.4f}$\n"
        f"Naive FDT $\\sigma_x = {mc_res['sigma_fdt_pred']:.3f}$ (WRONG for $Q$!)\n"
        f"Exact $\\sigma_{{x,\\mathrm{{qs}}}} = {mc_res['sigma_x_qs_exact']:.3f}$",
        fontsize=7.0, color="#111111", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#666666", lw=0.9),
    )

    ax2.set_xlim(-1.85, 1.85)
    ax2.set_ylim(0.0, 4.10)
    ax2.set_xlabel(r"Single-Shot Stochastic Quantity ($Q/E_L$ or $\Sigma/\ln 2$)")
    ax2.set_ylabel(r"Probability Density")
    ax2.set_title("(b) Pillar 3b: Irreducible Bimodal Quasistatic Heat Variance", fontweight="bold", pad=6)
    ax2.grid(True, ls=":", alpha=0.45)
    ax2.legend(loc="upper right", framealpha=0.94, fontsize=6.6)

    fig.savefig(OUT_DIR / "bfig2_isothermal_and_bimodal.png", dpi=300)
    fig.savefig(OUT_DIR / "bfig2_isothermal_and_bimodal.pdf")
    plt.close(fig)


# =============================================================================
# FIGURE 3: Pillar 4 — Honest Published Empirical Exclusion Map (Latched-Register Limit)
# =============================================================================
def make_bfig3_empirical_exclusions():
    fig, ax = plt.subplots(figsize=(7.8, 5.0), constrained_layout=True)

    eta_grid = np.logspace(-1.0, 2.3, 300)
    g_min, g_max = 1e1, 1e10

    # 1. Macroscopic definiteness lower bound (non-extensive / constant-ceiling models): gamma_max >= 10^2 s^-1
    ax.fill_between(eta_grid, g_min, 1e2, color="#d9d9d9", alpha=0.85, zorder=1)
    ax.axhline(1e2, color="#555555", lw=1.2, zorder=2)
    ax.text(14.5, 3.0e1, r"Excluded (non-extensive models): Macroscopic definiteness ($\tau_{\mathrm{loc}} > 10$ ms)",
            fontsize=7.8, color="#333333", ha="center", va="center")

    # 2. Landauer-Reeb-Wolf theoretical target band eta_gate in [1.0, 2.0]
    ax.axvspan(1.0, 2.0, ymin=0.11, ymax=1.0, color="#fdae6b", alpha=0.38, zorder=1)
    ax.axvline(1.0, color="#d94801", lw=1.8, zorder=4, label=r"Landauer floor ($\eta_{\mathrm{gate}} = 1.0$)")
    ax.text(1.42, 1.8e9, "Landauer–\nReeb–Wolf\n$\\eta_{\\mathrm{gate}} \\in [1, 2]$",
            fontsize=7.4, color="#8c2d04", ha="center", va="center", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#fff7ec", edgecolor="#fdae6b", alpha=0.95), zorder=6)

    # 3. Bosonic QEC single-photon jump survival (latched-register limit tau_reg >= Gamma_loss^-1,
    #    for code-basis-localizing mode-agnostic gates):
    #    - Sivak et al. (Nature 2023): 4.479 GHz storage, T_L = 1.82 ms -> gamma >= 5.5e2 s^-1;
    #      Q/E_L = 15.5 @ 20 mK MXC (conservative T_eff = 50 mK: Q/E_L = 6.2)
    #    - Ni et al. (Nature 2023): 6.532 GHz storage, 2-layer binomial QEC T_L = 0.81 ms -> gamma >= 1.2e3 s^-1;
    #      Q/E_L = 22.6 @ 20 mK MXC (9.0 @ 50 mK)
    #    - Ofek et al. (Nature 2016): 8.3056 GHz storage, cat QEC T_L = 0.32 ms -> gamma >= 3.1e3 s^-1;
    #      Q/E_L = 28.8 @ 20 mK MXC (11.5 @ 50 mK)
    eta_sivak_20 = 15.5
    eta_sivak_50 = 6.2
    eta_ni_20 = 22.6
    eta_ofek_20 = 28.8
    ax.fill_between(np.logspace(-1.0, math.log10(eta_sivak_20), 150), 5.5e2, g_max,
                    color="#fcae91", alpha=0.42, zorder=2)
    ax.fill_between(np.logspace(math.log10(eta_sivak_20), math.log10(eta_ni_20), 50), 1.2e3, g_max,
                    color="#fcae91", alpha=0.30, zorder=2)
    ax.fill_between(np.logspace(math.log10(eta_ni_20), math.log10(eta_ofek_20), 50), 3.1e3, g_max,
                    color="#fcae91", alpha=0.20, zorder=2)

    ax.plot([0.1, eta_sivak_20], [5.5e2, 5.5e2], color="#cb181d", lw=2.0, zorder=5,
            label=r"GKP QEC (Sivak 2023, $T_L=1.82$ ms, $15.5\,E_L$ @ 20 mK)")
    ax.plot([eta_sivak_20, eta_sivak_20], [5.5e2, g_max], color="#cb181d", lw=1.5, zorder=5)
    ax.plot([eta_sivak_50, eta_sivak_50], [5.5e2, g_max], color="#cb181d", lw=1.2, ls=":", zorder=5,
            label=r"Conservative $T_{\mathrm{eff}}=50$ mK cutoff (Sivak: $6.2\,E_L$)")
    ax.plot([0.1, eta_ni_20], [1.2e3, 1.2e3], color="#fb6a4a", lw=1.5, ls="-.", zorder=5,
            label=r"Binomial QEC (Ni 2023, $T_L=0.81$ ms, $22.6\,E_L$ @ 20 mK)")
    ax.plot([eta_ni_20, eta_ni_20], [1.2e3, g_max], color="#fb6a4a", lw=1.3, ls="-.", zorder=4)
    ax.plot([0.1, eta_ofek_20], [3.1e3, 3.1e3], color="#a50f15", lw=1.4, ls="--", zorder=5,
            label=r"Cat QEC (Ofek 2016, $T_L=0.32$ ms, $28.8\,E_L$ @ 20 mK)")
    ax.plot([eta_ofek_20, eta_ofek_20], [3.1e3, g_max], color="#a50f15", lw=1.2, ls="--", zorder=4)

    ax.text(4.5, 3.5e6,
            "Excluded (Latched Register $\\tau_{\\mathrm{reg}} \\gtrsim \\Gamma_{\\mathrm{loss}}^{-1}$):\n"
            "Code-Basis Bosonic QEC Survival\n"
            "(Ofek 2016, Ni 2023, Sivak 2023)",
            fontsize=7.5, color="#7a0101", ha="center", va="center", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#fde5d9", edgecolor="none", alpha=0.92), zorder=6)

    # 4. Surviving narrow sliver annotation
    ax.annotate(
        "Latched non-extensive sliver:\n$10^2 \\leq \\gamma_{\\max} \\leq 5.5\\times 10^2\\,\\mathrm{s}^{-1}$\n"
        "(opens for short $\\tau_{\\mathrm{reg}}$,\nextensive $N\\gamma_{\\max}$, or\nsyndrome-basis gates)",
        xy=(2.5, 2.4e2), xytext=(182.0, 3.0e4), ha="right",
        arrowprops=dict(arrowstyle="->", color="#006d2c", lw=1.4),
        fontsize=7.2, color="#005a32", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#edf8e9", edgecolor="#31a354", lw=0.95), zorder=6,
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.1, 200.0)
    ax.set_ylim(g_min, g_max)
    ax.set_xlabel(r"Dimensionless Gate Threshold $\eta_{\mathrm{gate}} = E_{\mathrm{gate}} / (k_B T \ln 2)$")
    ax.set_ylabel(r"Post-Threshold Localization Rate $\gamma_{\max}$ [$\mathrm{s}^{-1}$]")
    ax.set_title(r"Pillar 4: Published Empirical Exclusions (Latched-Register Limit)",
                 fontweight="bold", pad=6)
    ax.grid(True, which="major", ls=":", alpha=0.45)
    ax.legend(loc="upper right", framealpha=0.95, fontsize=6.6)

    fig.savefig(OUT_DIR / "bfig3_empirical_exclusions.png", dpi=300)
    fig.savefig(OUT_DIR / "bfig3_empirical_exclusions.pdf")
    plt.close(fig)


def main():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 9.8,
        "axes.titlesize": 10.2,
        "legend.fontsize": 7.0,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "figure.dpi": 300,
    })

    print("=" * 84)
    print("FOUR-PILLAR BARRIERS VERIFICATION SUITE (simulate_landauer_barriers_v1.0.py)")
    print("=" * 84)

    # PILLAR 1 (gamma_max = 15.0)
    r_unc_off = run_pillar1_gksl(False, 0.0, gate_on_s_remote=False)
    r_unc_on = run_pillar1_gksl(False, 12.0, gate_on_s_remote=False)
    r_ent_off = run_pillar1_gksl(True, 0.0, gate_on_s_remote=False)
    r_ent_on = run_pillar1_gksl(True, 12.0, gate_on_s_remote=False)
    r_nogo_on = run_pillar1_gksl(False, 12.0, gate_on_s_remote=True)

    dA = float(np.max(np.abs(r_ent_on["rho_A"] - r_ent_off["rho_A"])))
    dS = float(np.max(np.abs(r_ent_on["rho_S"] - r_ent_off["rho_S"])))
    print(f"[PILLAR 1 — 4-Party GKSL (K=64, gamma_max=15.0, top-bin pileup={r_ent_on['top_pileup']:.2e})]")
    print(f"  Ancilla-only: Tr={r_ent_on['trace']:.16f}, min_eig={r_ent_on['min_eig']:.3e}")
    print(f"  max|dRho_A|={dA:.3e}, max|dRho_S|={dS:.3e}, uncoupled V_AS={r_unc_on['coh_AS_pre']:.16f}")
    print(f"  Entangled Arm 2 V_res: {r_ent_off['coh_AS_arm2']:.6f} -> {r_ent_on['coh_AS_arm2']:.6f}")
    print(f"  Remote S-gate (No-Go) uncoupled V_AS: 1.000000 -> {r_nogo_on['coh_AS_pre']:.6f}")

    fric_vals = np.linspace(0.0, 16.0, 17)
    coh_ent = [run_pillar1_gksl(True, float(g), gate_on_s_remote=False)["coh_AS_arm2"] for g in fric_vals]
    coh_unc = [run_pillar1_gksl(False, float(g), gate_on_s_remote=False)["coh_AS_pre"] for g in fric_vals]
    coh_nogo = [run_pillar1_gksl(False, float(g), gate_on_s_remote=True)["coh_AS_pre"] for g in fric_vals]

    # PILLAR 2 (N_p = N_e = 18, kappa*t = 10.0, lam = 12.0)
    v_u_bos, v_g_bos = verify_pillar2_bosonic_parity_unmasking(d_val=1.0, r=1.73, lam=12.0)
    print(f"\n[PILLAR 2 — Full Bosonic Parity Unmasking (N_p=N_e=18, |d|^2=1.0, r=1.73, kt=10, lam=12)]")
    print(f"  V_unitary (exact e^-2={math.exp(-2):.6f}) = {v_u_bos:.6f}")
    print(f"  V_gated   (exact e^-1={math.exp(-1):.6f}) = {v_g_bos:.6f}")
    print(f"  BE fluctuation limit r->0+: sigma_th/E_L -> 1/ln2 = {1.0/LN2:.4f}; Eq. Laplace sigma_x = sqrt(2)/ln2 = {math.sqrt(2.0)/LN2:.4f}, P(>=E_L)=25.0%")

    # PILLAR 3a
    gt_list = [0.75, 0.85, 1.0, 1.25, 1.6, 2.2, 3.0, 4.2, 6.0, 8.5]
    davies_res = simulate_exact_davies_isothermal(gt_list, F_target=0.75)
    print("\n[PILLAR 3a — Exact Driven Finite-T Davies Master Eq vs Fisher-Rao Bound (F=0.75, L=pi/6)]")
    print("  gamma0*tau |   x_tot |   x_exc |  V_Davies | V_FR_bound")
    for d in davies_res:
        print(f"  {d['gamma0_tau']:10.2f} | {d['x_tot']:7.4f} | {d['x_exc']:7.4f} | {d['v_exact']:9.5f} | {d['v_bound']:10.5f}")

    # PILLAR 3b (n_steps=4000, exact 2-state exponential transition step)
    mc_res = simulate_quasistatic_bimodal_mc(tau=40.0, gamma_0=2.0, F_target=0.75, n_traj=30000, n_steps=4000)
    print(f"\n[PILLAR 3b — Fine-Step Quantum-Jump MC Quasistatic Bimodal Heat (30,000 traj, 4000 steps, F=0.75)]")
    print(f"  F_end={mc_res['F_end']:.4f}, <exp(-Sigma)>={mc_res['jarzynski_avg']:.4f} (Jarzynski=1)")
    print(f"  x_exc_MC={mc_res['x_exc_mc']:.4f}, Naive FDT sigma_x={mc_res['sigma_fdt_pred']:.4f}")
    print(f"  Exact MC std(Sigma/ln2)={mc_res['std_x_Sig']:.4f} vs std(Q/E_L)={mc_res['std_x_Q']:.4f} (analytic qs={mc_res['sigma_x_qs_exact']:.4f})")

    make_bfig1_causality_and_pinch(fric_vals, coh_ent, coh_unc, coh_nogo)
    make_bfig2_isothermal_and_bimodal(davies_res, mc_res)
    make_bfig3_empirical_exclusions()
    print(f"\nAll 3 Four-Pillar vector figures written cleanly to: {OUT_DIR}")


if __name__ == "__main__":
    main()
