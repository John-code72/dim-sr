# Dim-SR — Independent Research Grant Application (Science & Foundations Version)

> **Funding Ask:** **$1,000–$2,000 USD** exploratory research grant (full or partial) to **validate Dim-SR against external baselines (`PySR`, `Operon`, `Φ-SO`), with an independent code and reproducibility audit**, leading to open peer-reviewed publication.

---

## 1. Scientific Hypothesis & Research Problem
Recovering interpretable governing equations $y = f(x_1, \dots, x_d)$ from noisy, anonymized experimental data remains a central open problem in scientific machine learning:
* Black-box neural networks fail to extrapolate out-of-distribution (OOD).
* Unconstrained symbolic regression (SR) suffers from combinatorial explosion and noise overfitting.

**Core Research Hypothesis:** *Enforcing exact SI dimensional homogeneity and Buckingham $\Pi$ dimensionless grouping at candidate generation time acts as a strong inductive bias that substantially improves noisy OOD law discovery—even at 10–20% noise and with anonymized variables—while expression complexity provides a clear diagnostic boundary between numerical approximation and true symbolic recovery.*

## 2. Methodological Overview (`Dim-SR`)
**Dim-SR** addresses a complementary problem in scientific machine learning: discovering interpretable mathematical relationships from noisy experimental data through physically informed symbolic search.
1. **SI Dimensional Algebra:** Each variable carries a 6D SI unit vector $\mathbf{d}_i \in \mathbb{R}^6$; candidate monomials are partitioned upfront into target-dimension terms ($\mathbf{d}_z = \mathbf{d}_y$) and dimensionless Buckingham groups ($\mathbf{d}_\pi = \mathbf{0}$).
2. **Noise-Robust Optimization & Selection:** Dimensionless coefficients are fitted via iteratively reweighted **Huber Gauss-Newton** and selected via complexity-penalized normalized **BIC**.
3. **Three-Level Evaluation Taxonomy:** Distinguishes *Dimensional Validity*, *High-Accuracy OOD Fit* ($R^2_{\text{OOD}} > 0.99$, NRMSE), and *Symbolic Structural Match* (`SymMatch`).

## 3. Preliminary Experimental Results (Internal Frozen-Code Protocol, 30 Seeds)
In preliminary internal evaluations across **30 equations** and **7 Gaussian noise levels (`0%`–`20%`)**, toggling only `use_units=True` vs. `False` inside frozen `dimensional_sr.py` yielded:

| Preliminary Metric (Internal Protocol, 30 Seeds) | Noise | With SI (`Dim-SR`) $R^2_{\text{OOD}} > 0.99$ | Without SI $R^2_{\text{OOD}} > 0.99$ | `SymMatch` (With SI) |
| :--- | :---: | :---: | :---: | :---: |
| **DEV** (15 AI Feynman eqs × 30 seeds) | 5% | **79.3%** | 8.9% | — |
| **HELDOUT** (10 Unseen & Synthetic × 30 seeds) | 5% | **99.7%** | 17.7% | **88.3%** |
| **HELDOUT** (High Noise, 10 eqs × 30 seeds) | 20% | **86.3%** | 10.3% | **67.0%** |
| **COMP** (5 Out-of-Family Ops × 30 seeds) | 5% | **76.0%** | 0.0% | *(approx., Comp=10.2)* |

*Note:* Per-equation confidence intervals, audit of the unconstrained baseline, and matched-budget comparisons against external SR engines (`PySR`, `Operon`, `Φ-SO`) and external suites (`SRBench`, `LLM-SRBench`) are **planned deliverables** of this grant.

## 4. Six-Month Deliverables & Go / No-Go Criterion
* **Months 1–2:** Frozen harness & matched-budget benchmarking vs. `PySR`, `Operon`, and unit-guided **`Φ-SO`** (with per-equation confidence intervals).
* **Months 3–4:** Non-Gaussian corruption tests (outliers, heteroscedastic noise, missing values) + planned evaluation on external reference suites (`SRBench`, `LLM-SRBench`).
* **Months 5–6:** Independent code/reproducibility audit, public MIT-licensed GitHub repository, arXiv preprint, and submission to *Machine Learning: Science and Technology*.

> **Success Criterion:** *Dim-SR must be compared with `Φ-SO` and `PySR` on held-out laws under identical time budgets. If it shows no advantage, we will report this openly and will not proceed to Stage 2.*

## 5. Lean Budget ($2,000 USD — Partial Grants Starting at $1,000 USD Welcomed)
* **CPU/GPU Cloud Compute ($800 — ~120 CPU-node-h + ~150–200 GPU-h)** | **Independent Code & Methodological Audit ($350)** | **Extended Noise & ODE Benchmarks ($300)** | **Publication & Documentation ($200)** | **Technical Reserve ($200)** | **Storage & Archiving ($150)**.

## 6. About the Researcher
**Mauricette John Stevens** (Haiti) studied Psychoeducation at the **Université d'État d'Haïti (Campus Henry Christophe de Limonade)**. Not formally trained in mathematics or AI, he approaches this project from an interest in psychology, human learning, and cause-and-effect—prototyping `Dim-SR` with AI-assisted tools and explicitly budgeting for an independent methodological and code audit to uphold scientific rigor.

---
*Contact: Mauricette John Stevens | stevensmauricette5@gmail.com | Public Code Repository: https://github.com/John-code72/dim-sr*
