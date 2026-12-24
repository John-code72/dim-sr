# Dim-SR: Dimensional Constraints for Robust Symbolic Law Discovery Under Measurement Noise

**Dim-SR** is a lightweight, deterministic symbolic discovery engine that enforces International System (SI) dimensional homogeneity and Buckingham $\Pi$ dimensionless grouping *before* nonlinear optimization (Huber Gauss-Newton + complexity-penalized BIC selection).

> **Research Stage:** Stage 1 (Independent validation & external benchmarking).  
> See [`docs/MANUSCRIPT.md`](docs/MANUSCRIPT.md) for the full technical draft and [`docs/ONE_PAGER.md`](docs/ONE_PAGER.md) for the exploratory grant one-pager.

---

## Key Preliminary Results (Frozen Code, 30 Independent Seeds)

Toggling only `use_units=True` vs. `use_units=False` inside the frozen `DimensionalSymbolicEngine` (`feynman_ode_bench/dimensional_sr.py`) across **30 independent random seeds** and **7 Gaussian noise levels (`0%`–`20%`)**:

| Suite (Frozen Code, 30 Seeds) | Noise $\sigma$ | `Dim-SR` (With SI) $R^2_{\text{OOD}} > 0.99$ [95% CI] | `Dim-SR` (No SI) $R^2_{\text{OOD}} > 0.99$ [95% CI] | `SymMatch` (With SI) | Median NRMSE (With SI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DEV** (15 AI Feynman, 450 trials) | 5% | **79.3%** `[75.4, 82.8]` | 8.9% `[6.6, 11.9]` | — | 0.0067 |
| **DEV** (15 AI Feynman, 450 trials) | 20% | **66.4%** `[62.0, 70.7]` | 7.3% `[5.3, 10.1]` | — | 0.0401 |
| **HELDOUT** (10 Unseen & Synthetic, 300 trials) | 5% | **99.7%** `[98.1, 99.9]` | 17.7% `[13.8, 22.4]` | **88.3%** `[84.2, 91.5]` | 0.0055 |
| **HELDOUT** (10 Unseen & Synthetic, 300 trials) | 20% | **86.3%** `[82.0, 89.8]` | 10.3% `[7.4, 14.3]` | **67.0%** `[61.5, 72.1]` | 0.0283 |
| **COMP** (5 Out-of-Family Compositions, 150 trials) | 5% | **76.0%** `[68.6, 82.1]` | 0.0% `[0.0, 2.5]` | *(approx., Comp=10.2)* | 0.0387 |

---

## Repository Structure

```text
dim-sr-public/
├── feynman_ode_bench/
│   ├── __init__.py
│   ├── benchmark_problems.py       # 15 AI Feynman dev equations + 5 ODE systems & RK4 integrator
│   └── dimensional_sr.py           # Frozen DimensionalSymbolicEngine (SI algebra, Huber GN, BIC) & SINDy
├── scripts/
│   ├── run_local_repro.py          # Zero-cloud local CPU reproduction (1-seed or N-seed SI ablation)
│   ├── modal_frozen_ablation_and_novel.py  # Fast Modal CPU 1-seed ablation + 10 novel/synthetic laws
│   └── modal_paper1_stat30_protocol.py     # Parallel 30-seed Modal CPU statistical protocol (0%–20% noise)
├── docs/
│   ├── MANUSCRIPT.md               # Full technical manuscript draft
│   └── ONE_PAGER.md                # 1-page exploratory grant & compute credits proposal
├── requirements.txt
└── LICENSE
```

---

## Quick Reproduction

### 1. Local CPU Reproduction (No GPU / No Cloud Required)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy scipy

# Fast 1-seed verification (~20 seconds on CPU)
python3 scripts/run_local_repro.py --seeds 1

# Multi-seed reproduction (e.g., 5 or 30 seeds)
python3 scripts/run_local_repro.py --seeds 30
```

### 2. Parallel 30-Seed Reproduction on Modal CPU (~80 seconds wall-clock)
```bash
pip install modal
modal run scripts/modal_paper1_stat30_protocol.py --n-seeds 30
```

---

## Planned Next Steps (Stage 1 Validation)
- Head-to-head external SR comparisons (`PySR`, `Operon`, unit-guided `Φ-SO`).
- Non-Gaussian noise corruption tests (outliers, heteroscedastic noise, missing values).
- External validation on `SRBench` and `LLM-SRBench`.

## License
MIT License — see [`LICENSE`](LICENSE).
