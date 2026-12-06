# Landauer-Gated Wavefunction Collapse & Timeless Bulk–Boundary Quantum Mechanics

Open-access manuscripts, LaTeX sources, standalone zero-SciPy numerical verification suites, verified JSON manifests, and publication figures by **Kam Kwong Felix Cheung** (Sydney, NSW, Australia).

---

## Papers & Permanent Zenodo DOIs

| # | Title | Focus & Key Results | Preprint (PDF) | Code / Data | Zenodo DOI |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **0** | *Beyond Wavefunction Collapse: A Timeless Phase-Boundary Model with a Landauer Thermodynamic Gate* (`v3.2`) | Exploratory monograph proposing a timeless pre-geometric bulk and a Landauer thermodynamic collapse threshold ($E_{\text{gate}} \sim k_{\text{B}} T \ln 2$) | [PDF](paper0_monograph/paper0_beyond_wavefunction_collapse_v3.2.pdf) · [TeX](paper0_monograph/paper0_beyond_wavefunction_collapse_v3.2.tex) | — | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24745133.svg)](https://doi.org/10.5281/zenodo.24745133) |
| **1** | *Four Causal and Thermodynamic Barriers to Landauer-Gated Wavefunction Collapse* | Proves 4 exact barriers closing naive collapse models: remote-bath no-signaling, few-photon pinch, Fisher–Rao isothermal wall & bimodal heat variance ($\sigma_{x,\text{qs}} = 0.6863$), and bosonic QEC bounds ($p_{\text{coll}} \le 8.24\%$ against Sivak *et al.* 2023) | [PDF](paper1_landauer_barriers/paper1_landauer_collapse_barriers_v1.0.pdf) · [TeX](paper1_landauer_barriers/paper1_landauer_collapse_barriers_v1.0.tex) | [Python](paper1_landauer_barriers/simulate_landauer_barriers_v1.0.py) | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24831023.svg)](https://doi.org/10.5281/zenodo.24831023) |
| **2** | *Timeless Pre-Geometric Bulk–Boundary Quantum Mechanics: Structural Obstructions, Exact Projection Theorems, and Covariant Instrument Bounds* | Establishes 4 structural no-go propositions ($g_{\text{bulk}}\equiv 0$, $N_{\text{bulk}}=\text{const}$, $S^1\times S^3$ Brouwer–Montina topological obstruction, $J^-(X)$ retrocausality) and constructs Page–Wootters, Hopf/$SL(2,\mathbb{C})$, Bisognano–Wichmann KMS, microcausal Bell–CHSH ($S = 2\sqrt{2}$), and **Reversible Empirical Equivalence** | [PDF](paper2_timeless_bulk_boundary/paper2_timeless_bulk_boundary_v1.0.pdf) · [TeX](paper2_timeless_bulk_boundary/paper2_timeless_bulk_boundary_v1.0.tex) | [Python](paper2_timeless_bulk_boundary/simulate_timeless_bulk_v1.0.py) · [JSON](paper2_timeless_bulk_boundary/timeless_bulk_v1.0_results.json) | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24889925.svg)](https://doi.org/10.5281/zenodo.24889925) |
| **3** | *Minimal Circuit-QED Test of Landauer-Gated Wavefunction Collapse Using Heavy Fluxonium* | Proves Rank-1 Jump Occlusion ($d_M \ge 4$ minimal ancilla), designs a $\delta\Phi_{\text{ext}} = 250\,\mu\Phi_0$ heavy-fluxonium double-well test predicting an **upward warming visibility kink** at $T_c = 277.2\text{ mK}$, with $78.2\text{ dB}$ $|f_{R,L}\rangle$ filtering and $5\sigma$ reach to $p_{\text{coll}} \ge 0.32\%\text{–}0.58\%$ (**$25.8\times$ below Sivak 2023**) | [PDF](paper3_heavy_fluxonium_test/paper3_cryogenic_landauer_test_v1.0.pdf) · [TeX](paper3_heavy_fluxonium_test/paper3_cryogenic_landauer_test_v1.0.tex) | [Python](paper3_heavy_fluxonium_test/simulate_cryogenic_landauer_v1.0.py) · [JSON](paper3_heavy_fluxonium_test/cryogenic_landauer_v1.0_results.json) | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24891226.svg)](https://doi.org/10.5281/zenodo.24891226) |

---

## Selected Visual Highlights

### Paper 1 — Four Causal & Bosonic QEC Exclusions
![Paper 1 Empirical Exclusions](paper1_landauer_barriers/figures/bfig3_empirical_exclusions.png)

### Paper 2 — Timeless Page–Wootters Projection & Spinor Holonomy
![Paper 2 Page-Wootters and Hopf](paper2_timeless_bulk_boundary/figures/fig1_timeless_pw_and_hopf.png)

### Paper 3 — Cryogenic Visibility Kink & Exact $5\sigma$ Reach
![Paper 3 Visibility Kink](paper3_heavy_fluxonium_test/figures/p3fig2_visibility_kink_and_controls.png)
![Paper 3 Exclusion Reach](paper3_heavy_fluxonium_test/figures/p3fig3_sensitivity_and_exclusion_reach.png)

---

## Reproducing All Numerical Results (One Command per Paper)

Every verification suite uses standard **PEP 723** inline metadata requiring **only `numpy>=1.26` and `matplotlib>=3.8`** (zero SciPy, deterministic fixed seed `20261206`). With [`uv`](https://docs.astral.sh/uv/) installed:

```bash
# Paper 1: Four Barriers (GKSL causality, bosonic Fock parity, driven Davies, 30k trajectory MC)
uv run paper1_landauer_barriers/simulate_landauer_barriers_v1.0.py

# Paper 2: Timeless Bulk-Boundary (512x512 Page-Wootters, FHS plaquette c_1=-1, 136D QED, 121D Unruh, PBR)
uv run paper2_timeless_bulk_boundary/simulate_timeless_bulk_v1.0.py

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
│   ├── paper2_timeless_bulk_boundary_v1.0.{pdf,tex}
│   ├── simulate_timeless_bulk_v1.0.py
│   ├── timeless_bulk_v1.0_results.json
│   └── figures/fig{1..3}_*.{pdf,png}
├── paper3_heavy_fluxonium_test/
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
  title  = {Timeless Pre-Geometric Bulk--Boundary Quantum Mechanics: Structural Obstructions, Exact Projection Theorems, and Covariant Instrument Bounds},
  year   = {2026},
  doi    = {10.5281/zenodo.24889925}
}

@misc{cheung2026fluxonium,
  author = {Cheung, Kam Kwong Felix},
  title  = {Minimal Circuit-QED Test of Landauer-Gated Wavefunction Collapse Using Heavy Fluxonium},
  year   = {2026},
  doi    = {10.5281/zenodo.24891226}
}
```
