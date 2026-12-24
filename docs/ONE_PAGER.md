# Dim-SR — Exploratory Research Grant & Compute Credits One-Pager

> **Funding Ask:** We are seeking **$2,000 USD** (full or partial exploratory grant starting at `$1,000 USD`, or equivalent cloud compute credits) to **validate Dim-SR against external baselines (`PySR`, `Operon`, `Φ-SO`), with an independent code and reproducibility audit**.

---

## 1. The Problem
Extracting interpretable, governing mathematical laws from noisy sensor or experimental measurements remains a major bottleneck in scientific machine learning:
* **Black-box neural networks** interpolate well in-distribution but fail catastrophically when extrapolating out-of-distribution (OOD).
* **Unconstrained symbolic regression (SR)** suffers from combinatorial explosion and overfits measurement noise, producing bloated, non-physical expressions.

## 2. Our Solution: Dim-SR
**Dim-SR** addresses a complementary problem in scientific machine learning: **discovering interpretable mathematical relationships from noisy experimental data through physically informed symbolic search.**
* **Core Mechanism:** Dim-SR enforces exact SI dimensional homogeneity and Buckingham $\Pi$ dimensionless grouping at candidate generation time—pruning physically invalid expressions before nonlinear Huber Gauss-Newton fitting and BIC model selection.
* **Stage of Maturity:** Research prototype (Stage 1: external benchmarking & reproducibility validation).
* **Long-Term Perspectives (Stage 2 — Post-Validation):** Sensor data modeling, physical simulation, industrial digital twins, robotics/autonomous systems modeling, and scientific/engineering R&D.

## 3. Preliminary Experimental Results (Internal Frozen-Code Protocol, 30 Seeds)
In preliminary internal evaluations on frozen `dimensional_sr.py` across **30 equations** and **7 Gaussian noise levels (`0%`–`20%`)**, toggling only `use_units=True` vs. `False` produced:

| Preliminary Metric (Internal Frozen-Code Protocol, 30 Seeds) | With SI Constraints (`Dim-SR`) | Without SI Constraints |
| :--- | :---: | :---: |
| **Held-Out Unseen & Synthetic Laws (`5%` noise, 10 eqs × 30 seeds)** — $R^2_{\text{OOD}} > 0.99$ | **99.7%** | 17.7% |
| **Held-Out Structural Symbolic Match (`5%` noise, 10 eqs × 30 seeds)** | **88.3%** | 10.0% |
| **Held-Out High-Noise Robustness (`20%` noise, 10 eqs × 30 seeds)** — $R^2_{\text{OOD}} > 0.99$ | **86.3%** | 10.3% |
| **Development Suite (`15` AI Feynman eqs, `5%` noise, 15 eqs × 30 seeds)** — $R^2_{\text{OOD}} > 0.99$ | **79.3%** | 8.9% |

*Methodological note:* These are preliminary internal results; per-equation confidence intervals, verification of the unconstrained baseline, and head-to-head benchmarks against external state-of-the-art SR baselines (`PySR`, `Operon`, and unit-guided `Φ-SO`) have **not yet been completed** and form the core objective of this funded phase.

---

## 4. Six-Month Validation Roadmap (Stage 1 — Research)

| Period | Core Activity | Concrete Deliverable |
| :--- | :--- | :--- |
| **Month 1** | Freeze core engine; **the independent auditor first writes the 10 held-out laws after code freeze and before any benchmark run (the success criterion is evaluated on these laws only)**; integrate `PySR` / `Operon` / `Φ-SO` harnesses | Frozen harness + 10 auditor-authored blind laws |
| **Month 2** | Matched-budget benchmarking on 10 held-out laws × 5 seeds × 3 noise levels (`0%`, `5%`, `20%`) × 4 engines (`Dim-SR`, `PySR`, `Operon`, **`Φ-SO`**) = **600 runs on identical CPU nodes, 15 min each (~150 node-hours)** | Comparative benchmark report (per-equation CIs) |
| **Month 3** | Non-Gaussian noise robustness (outliers, heteroscedastic, missing data) | Multi-noise robustness benchmark |
| **Month 4** | Planned evaluation on external reference suites (`SRBench` / `LLM-SRBench`) | External benchmark report |
| **Month 5** | Code cleanup, unit tests, and independent code/reproducibility audit | Public reproducible GitHub repository |
| **Month 6** | Manuscript finalization & peer-reviewed submission | arXiv preprint & journal submission (*MLST*) |

> **Success Criterion (Go / No-Go Decision Rule):** *Dim-SR must be compared with `Φ-SO` and `PySR` on held-out laws under identical time budgets. Advantage is defined a priori as a higher `SymMatch` rate on held-out laws, with a 95% per-equation bootstrap confidence interval of the difference strictly above zero. Advantage requires this against both `Φ-SO` and `PySR`. `SymMatch` is assessed by the same predefined procedure for all engines. If it shows no advantage, we will report this openly and will not proceed to any follow-on prototyping.*

---

## 5. Budget Allocation ($2,000 USD — Partial Grants & Compute Credits Welcomed)

| Budget Category | Allocation (USD) | Purpose |
| :--- | :---: | :--- |
| **CPU/GPU Cloud Compute** | **$800** | ~150 CPU-node-hours for the 600-run comparison (`Dim-SR`, `PySR`, `Operon`, `Φ-SO`), plus additional compute for external suites |
| **Experiments & Benchmarks** | **$300** | Extended non-Gaussian noise sweeps, ODE suites, and synthetic law suites |
| **Independent Code & Methodological Audit** | **$350** | Honorarium for an independent collaborator to author the 10 blind test laws post-freeze and audit code/reproducibility |
| **Infrastructure & Storage** | **$150** | Cloud volumes (~80 GB), experiment tracking, and permanent artifact archiving |
| **Documentation & Publication** | **$200** | Reproducible notebooks, vector figures, and publication preparation |
| **Technical Reserve** | **$200** | Contingency for additional compute or reviewer-requested ablations |
| **Total Requested** | **$2,000** | **With $1,000, we will deliver the 600-run comparison and the independent audit with its blind test laws.** |

*$1,000 scenario: compute $450, audit and blind test laws $350, storage $100, reserve $100.*

---

## 6. About the Researcher & Two-Stage Path
* **Researcher Background:** Mauricette John Stevens is an independent researcher based in Haiti who studied Psychoeducation at the **Université d'État d'Haïti (Campus Henry Christophe de Limonade)**. Drawing on an interest in human learning and causal reasoning, he built the `Dim-SR` prototype with AI-assisted tools. As he has no formal training in mathematics or AI, this proposal budgets for an independent methodological and code audit.
* **Stage 1 — Scientific Validation (Current Ask, Months 1–6):** Establish public reproducibility, matched-budget comparisons against `Φ-SO`/`PySR`/`Operon`, and honest failure boundaries.
* **Stage 2 — Industrial Prototyping (Conditional on Stage 1):** Only if Stage 1 demonstrates a clear advantage, test on real experimental sensor streams with robotics or engineering partners.

---
*Contact: Mauricette John Stevens | stevensmauricette5@gmail.com | Public Code Repository: https://github.com/John-code72/dim-sr*
