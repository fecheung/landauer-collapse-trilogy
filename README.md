# Landauer-Gated Wavefunction Collapse & Timeless Bulk–Boundary Quantum Mechanics

Open-access manuscripts, LaTeX sources, standalone zero-SciPy numerical verification suites, verified JSON manifests, and publication figures by **Kam Kwong Felix Cheung** (Sydney, NSW, Australia).

---

## Papers & Permanent Zenodo DOIs

| # | Title | Focus & Key Results | Preprint (PDF) | Code / Data | Zenodo DOI |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **0** | *Beyond Wavefunction Collapse: A Timeless Phase-Boundary Model with a Landauer Thermodynamic Gate* (`v3.2`) | Exploratory monograph proposing a timeless pre-geometric bulk and a Landauer thermodynamic collapse threshold ($E_{\text{gate}} \sim k_{\text{B}} T \ln 2$) | [PDF](paper0_monograph/paper0_beyond_wavefunction_collapse_v3.2.pdf) · [TeX](paper0_monograph/paper0_beyond_wavefunction_collapse_v3.2.tex) | — | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24745133.svg)](https://doi.org/10.5281/zenodo.24745133) |
| **1** | *Four Causal and Thermodynamic Barriers to Landauer-Gated Wavefunction Collapse* | Proves 4 exact barriers closing naive collapse models: remote-bath no-signaling, few-photon pinch, Fisher–Rao isothermal wall & bimodal heat variance ($\sigma_{x,\text{qs}} = 0.6863$), and bosonic QEC bounds ($p_{\text{coll}} \le 8.24\%$ against Sivak *et al.* 2023) | [PDF](paper1_landauer_barriers/paper1_landauer_collapse_barriers_v1.0.pdf) · [TeX](paper1_landauer_barriers/paper1_landauer_collapse_barriers_v1.0.tex) | [Python](paper1_landauer_barriers/simulate_landauer_barriers_v1.0.py) | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24831023.svg)](https://doi.org/10.5281/zenodo.24831023) |
| **2** | *Timeless and Spaceless Pre-Geometric Bulk–Boundary Quantum Mechanics: Structural Obstructions, 4-Vector Projection Theorems, and Irreversible Gate Bounds* (`v2.0`) | Establishes 4 structural no-go propositions ($g_{\text{bulk}}\equiv 0$, $N_{\text{bulk}}=\text{const}$, $S^1\times S^3$ Brouwer–Montina topological obstruction, $J^-(X)$ retrocausality) and constructs **6 exact theorems**: full 4-vector timeless-and-spaceless Poincaré constraint ($\hat{\mathcal{C}}_\mu\kket{\Psi_{\text{bulk}}}=0$) & $4\times 4$ spacetime QFI metric, Hopf/$SL(2,\mathbb{C})$, Bisognano–Wichmann KMS, microcausal Bell–CHSH ($S = 2\sqrt{2}$), **Reversible Empirical Equivalence**, and **Theorem 6** unifying bulk superselection ($\eta_{\text{gate}}=|c_1|=1$), asymmetric continuous-time Born invariance ($\dot{p}_j\equiv 0$), bath-compensated 4-momentum-conserving jumps, and the space-like joint-trigger positivity no-go | [PDF v2.0](paper2_timeless_bulk_boundary/paper2_timeless_bulk_boundary_v2.0.pdf) · [TeX v2.0](paper2_timeless_bulk_boundary/paper2_timeless_bulk_boundary_v2.0.tex) | [Python M1–5](paper2_timeless_bulk_boundary/simulate_timeless_bulk_v1.0.py) · [Python M6](paper2_timeless_bulk_boundary/simulate_spaceless_bulk_v2.0_ext.py) · [JSON M6](paper2_timeless_bulk_boundary/timeless_bulk_v2.0_ext_results.json) | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24889924.svg)](https://doi.org/10.5281/zenodo.24889924) *(v2.0: [`25287625`](https://doi.org/10.5281/zenodo.25287625))* |
| **3** | *Minimal Circuit-QED Test of Landauer-Gated Wavefunction Collapse Using Heavy Fluxonium* (`v1.1`) | Proves Rank-1 Jump Occlusion ($d_M \ge 4$ minimal ancilla), designs a $\delta\Phi_{\text{ext}} = 250\,\mu\Phi_0$ heavy-fluxonium double-well test predicting an **upward warming visibility kink** at $T_c = 277.2\text{ mK}$, with $78.2\text{ dB}$ $|f_{R,L}\rangle$ filtering and projected $5\sigma$ reach to $p_{\text{coll}} \ge 0.32\%\text{–}0.58\%$ (conditional on $\sigma_{\text{sys,diff}} = 0.003$; **$25.8\times$ below the model-dependent Sivak 2023 ceiling**, relaxing to $\approx 0.62\%\text{–}1.13\%$ at $0.010$), plus Caveat 6 on conditional local dephasing vs. objective collapse | [PDF v1.1](paper3_heavy_fluxonium_test/paper3_cryogenic_landauer_test_v1.1.pdf) · [TeX v1.1](paper3_heavy_fluxonium_test/paper3_cryogenic_landauer_test_v1.1.tex) | [Python](paper3_heavy_fluxonium_test/simulate_cryogenic_landauer_v1.0.py) · [JSON](paper3_heavy_fluxonium_test/cryogenic_landauer_v1.0_results.json) | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24891225.svg)](https://doi.org/10.5281/zenodo.24891225) *(v1.1: [`25289516`](https://doi.org/10.5281/zenodo.25289516))* |

---

## Selected Visual Highlights

### Paper 1 — Four Causal & Bosonic QEC Exclusions
![Paper 1 Empirical Exclusions](paper1_landauer_barriers/figures/bfig3_empirical_exclusions.png)

### Paper 2 — Timeless & Spaceless Bulk Projection, Spinor Holonomy & Gate Conservation
![Paper 2 Page-Wootters and Hopf](paper2_timeless_bulk_boundary/figures/fig1_timeless_pw_and_hopf.png)
![Paper 2 v2.0 Spaceless Bulk and Irreversible Gate](paper2_timeless_bulk_boundary/figures/fig4_spaceless_and_irreversible_gate.png)

### Paper 3 — Cryogenic Visibility Kink & Exact $5\sigma$ Reach
![Paper 3 Visibility Kink](paper3_heavy_fluxonium_test/figures/p3fig2_visibility_kink_and_controls.png)
![Paper 3 Exclusion Reach](paper3_heavy_fluxonium_test/figures/p3fig3_sensitivity_and_exclusion_reach.png)

---

## Reproducing All Numerical Results (One Command per Paper)

Every verification suite uses standard **PEP 723** inline metadata requiring **only `numpy>=1.26` and `matplotlib>=3.8`** (zero SciPy, deterministic fixed seed `20261206`). With [`uv`](https://docs.astral.sh/uv/) installed:

```bash
# Paper 1: Four Barriers (GKSL causality, bosonic Fock parity, driven Davies, 30k trajectory MC)
uv run paper1_landauer_barriers/simulate_landauer_barriers_v1.0.py

# Paper 2 (Modules 1-5): Timeless Bulk-Boundary (512x512 Page-Wootters, FHS plaquette c_1=-1, 136D QED, 121D Unruh, PBR)
uv run paper2_timeless_bulk_boundary/simulate_timeless_bulk_v1.0.py

# Paper 2 v2.0 (Module 6): 576x576 (1+1)D Spaceless Null-Space Solve, Asymmetric GKSL Born Invariance & Gate Energy Conservation
uv run paper2_timeless_bulk_boundary/simulate_spaceless_bulk_v2.0_ext.py

# Paper 3: Heavy-Fluxonium Test (Rank-1 d_M>=4 proof, 140-level fluxonium, 16x16x6 GKSL, Plenio-Knight MC, 5-sigma reach)
uv run paper3_heavy_fluxonium_test/simulate_cryogenic_landauer_v1.0.py
```

*(Alternatively, run any script directly with Python >= 3.11 in an environment containing `numpy>=1.26` and `matplotlib>=3.8`.)*

---

## Repository Layout

```text
landauer-collapse-trilogy/
├── paper0_monograph/
│   ├── paper0_beyond_wavefunction_collapse_v3.2.pdf
│   └── paper0_beyond_wavefunction_collapse_v3.2.tex
├── paper1_landauer_barriers/
│   ├── paper1_landauer_collapse_barriers_v1.0.{pdf,tex}
│   ├── simulate_landauer_barriers_v1.0.py
│   └── figures/bfig{1..3}_*.{pdf,png}
├── paper2_timeless_bulk_boundary/
│   ├── paper2_timeless_bulk_boundary_v2.0.{pdf,tex}
│   ├── paper2_timeless_bulk_boundary_v1.0.{pdf,tex}
│   ├── simulate_timeless_bulk_v1.0.py
│   ├── simulate_spaceless_bulk_v2.0_ext.py
│   ├── timeless_bulk_v1.0_results.json
│   ├── timeless_bulk_v2.0_ext_results.json
│   └── figures/fig{1..4}_*.{pdf,png}
├── paper3_heavy_fluxonium_test/
│   ├── paper3_cryogenic_landauer_test_v1.1.{pdf,tex}
│   ├── paper3_cryogenic_landauer_test_v1.0.{pdf,tex}
│   ├── simulate_cryogenic_landauer_v1.0.py
│   ├── cryogenic_landauer_v1.0_results.json
│   └── figures/p3fig{1..3}_*.{pdf,png}
├── LICENSE
└── README.md
```

---

## Citation (BibTeX)

```bibtex
@misc{cheung2026monograph,
  author = {Cheung, Kam Kwong Felix},
  title  = {Beyond Wavefunction Collapse: A Timeless Phase-Boundary Model with a Landauer Thermodynamic Gate (v3.2)},
  year   = {2026},
  doi    = {10.5281/zenodo.24745133}
}

@misc{cheung2026barriers,
  author = {Cheung, Kam Kwong Felix},
  title  = {Four Causal and Thermodynamic Barriers to Landauer-Gated Wavefunction Collapse},
  year   = {2026},
  doi    = {10.5281/zenodo.24831023}
}

@misc{cheung2026bulk,
  author = {Cheung, Kam Kwong Felix},
  title  = {Timeless and Spaceless Pre-Geometric Bulk--Boundary Quantum Mechanics: Structural Obstructions, 4-Vector Projection Theorems, and Irreversible Gate Bounds (v2.0)},
  year   = {2026},
  doi    = {10.5281/zenodo.25287625}
}

@misc{cheung2026fluxonium,
  author = {Cheung, Kam Kwong Felix},
  title  = {Minimal Circuit-QED Test of Landauer-Gated Wavefunction Collapse Using Heavy Fluxonium (v1.1)},
  year   = {2026},
  doi    = {10.5281/zenodo.25289516}
}
```
