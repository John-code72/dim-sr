# Dim-SR — Independent Research Grant Application (Science & Foundations Version)

> **Funding Ask:** **$1,000–$2,000 USD** exploratory research grant (full or partial) to complete independent external validation, state-of-the-art symbolic regression comparisons (`PySR`, `Operon`, `Φ-SO`), and open peer-reviewed publication of **Dim-SR**.

---

## 1. Scientific Hypothesis & Research Problem
Recovering interpretable governing equations $y = f(x_1, \dots, x_d)$ from noisy, anonymized experimental data remains a central open problem in scientific machine learning:
* Black-box neural networks fail to extrapolate out-of-distribution (OOD).
* Unconstrained symbolic regression (SR) suffers from combinatorial explosion and noise overfitting.
* Standalone LLMs struggle on newly invented noisy laws where textbook memorization is impossible.

**Core Research Hypothesis:** *Enforcing exact SI dimensional homogeneity and Buckingham $\Pi$ dimensionless grouping at candidate generation time acts as a strong inductive bias that substantially improves noisy OOD law discovery—even at 10–20% noise and with anonymized variables—while expression complexity provides a clear diagnostic boundary between numerical approximation and true symbolic recovery.*

## 2. Methodological Overview (`Dim-SR`)
**Dim-SR** addresses a complementary problem in scientific machine learning: discovering interpretable mathematical relationships from noisy experimental data through physically informed symbolic search.
1. **SI Dimensional Algebra:** Each variable carries a 6D SI unit vector $\mathbf{d}_i \in \mathbb{R}^6$; candidate monomials are partitioned upfront into target-dimension terms ($\mathbf{d}_z = \mathbf{d}_y$) and dimensionless Buckingham groups ($\mathbf{d}_\pi = \mathbf{0}$).
2. **Noise-Robust Optimization & Selection:** Dimensionless coefficients are fitted via iteratively reweighted **Huber Gauss-Newton** and selected via complexity-penalized normalized **BIC**.
3. **Three-Level Evaluation Taxonomy:** Distinguishes *Dimensional Validity*, *High-Accuracy OOD Fit* ($R^2_{\text{OOD}} > 0.99$, NRMSE), and *Symbolic Structural Match* (`SymMatch`).

## 3. Preliminary Experimental Results (Internal Frozen-Code, 30-Seed Protocol)
Across **30 independent random seeds**, **30 equations**, and **7 Gaussian noise levels (`0%`–`20%`)**, toggling only `use_units=True` vs. `False` inside frozen `dimensional_sr.py`:

| Suite (30 Independent Seeds, Frozen Code) | Noise | With SI (`Dim-SR`) $R^2_{\text{OOD}} > 0.99$ | Without SI $R^2_{\text{OOD}} > 0.99$ | `SymMatch` (With SI) |
| :--- | :---: | :---: | :---: | :---: |
| **DEV** (15 AI Feynman eqs, 450 trials) | 5% | **79.3%** `[75.4, 82.8]` | 8.9% `[6.6, 11.9]` | — |
| **HELDOUT** (10 Unseen & Synthetic, 300 trials) | 5% | **99.7%** `[98.1, 99.9]` | 17.7% `[13.8, 22.4]` | **88.3%** `[84.2, 91.5]` |
| **HELDOUT** (High Noise, 300 trials) | 20% | **86.3%** `[82.0, 89.8]` | 10.3% `[7.4, 14.3]` | **67.0%** `[61.5, 72.1]` |
| **COMP** (5 Out-of-Family Ops, 150 trials) | 5% | **76.0%** `[68.6, 82.1]` | 0.0% `[0.0, 2.5]` | *(approx., Comp=10.2)* |

*Note:* Direct comparisons against external SOTA SR engines (`PySR`, `Operon`, `Φ-SO`) and external suites (`SRBench`, `LLM-SRBench`) are **planned deliverables** of this grant and have not yet been executed.

## 4. Six-Month Scientific Deliverables & Open-Science Commitment
* **Months 1–2:** Frozen harness & 30-seed head-to-head benchmarking vs. `PySR`, `Operon`, and unit-guided `Φ-SO`.
* **Months 3–4:** Non-Gaussian corruption tests (outliers, heteroscedastic noise, missing values) + planned evaluation on external reference suites (`SRBench`, `LLM-SRBench`).
* **Months 5–6:** Public MIT-licensed GitHub repository with exact reproduction scripts, arXiv preprint, and journal submission to *Machine Learning: Science and Technology*.

## 5. Lean Budget ($2,000 USD — Partial Grants Starting at $1,000 USD Welcomed)
* **Cloud & GPU Compute ($800)** | **External Methodological & Reproducibility Audit ($350)** | **Extended Noise & ODE Benchmarks ($300)** | **Publication & Documentation ($200)** | **Technical Reserve ($200)** | **Storage & Archiving ($150)**.

---
*Contact: [Your Name] | [Email] | Public Code Repository: [GitHub URL]*
