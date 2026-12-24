# Dim-SR — Independent Research Grant Application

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
* **Months 1–2:** **The independent auditor first writes the 10 held-out laws after code freeze and before any benchmark run; the success criterion is evaluated on these laws only.** Frozen harness and matched-budget benchmarking on **10 held-out laws × 5 seeds × 3 noise levels (`0%`, `5%`, `20%`) × 4 engines (`Dim-SR`, `PySR`, `Operon`, `Φ-SO`) = 600 runs on identical CPU nodes, 15 min each (~150 node-hours)**.
* **Months 3–4:** Non-Gaussian corruption tests (outliers, heteroscedastic noise, missing values) + planned evaluation on external reference suites (`SRBench`, `LLM-SRBench`).
* **Months 5–6:** Independent code/reproducibility audit, public MIT-licensed GitHub repository, arXiv preprint, and submission to *Machine Learning: Science and Technology*.

> **Success Criterion:** *Dim-SR must be compared with `Φ-SO` and `PySR` on held-out laws under identical time budgets. Advantage is defined a priori as a higher `SymMatch` rate on held-out laws, with a 95% per-equation bootstrap confidence interval of the difference strictly above zero. Advantage requires this against both `Φ-SO` and `PySR`. `SymMatch` is assessed by the same predefined procedure for all engines. If it shows no advantage, we will report this openly and will not proceed to any follow-on prototyping.*

## 5. Lean Budget ($2,000 USD — Partial Grants Starting at $1,000 USD Welcomed)
* **CPU/GPU Cloud Compute ($800 — ~150 CPU-node-hours for the 600-run comparison, plus additional compute for external suites)** | **Independent Code, Methodological Audit & Auditor-Authored Blind Test Laws ($350)** | **Extended Noise & ODE Benchmarks ($300)** | **Publication & Documentation ($200)** | **Technical Reserve ($200)** | **Storage & Archiving ($150)**.
* *Partial funding scope:* **With $1,000, we will deliver the 600-run comparison and the independent audit with its blind test laws.** (*$1,000 scenario: compute $450, audit and blind test laws $350, storage $100, reserve $100.*)

## 6. About the Researcher
Mauricette John Stevens is an independent researcher based in Haiti who studied Psychoeducation at the **Université d'État d'Haïti (Campus Henry Christophe de Limonade)**. Drawing on an interest in human learning and causal reasoning, he built the `Dim-SR` prototype with AI-assisted tools. As he has no formal training in mathematics or AI, this proposal budgets for an independent methodological and code audit.

---
*Contact: Mauricette John Stevens | stevensmauricette5@gmail.com | Public Code Repository: https://github.com/John-code72/dim-sr*
