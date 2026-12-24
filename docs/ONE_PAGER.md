# Dim-SR — Exploratory Research Grant & Compute Credits One-Pager

> **Funding Ask:** We are seeking **$2,000 USD** (full or partial exploratory grant, or equivalent cloud/GPU compute credits) to independently validate **Dim-SR**, a research-stage scientific law discovery engine that leverages SI dimensional constraints to improve out-of-distribution (OOD) generalization from noisy experimental data.

---

## 1. The Problem
Extracting interpretable, governing mathematical laws from noisy sensor or experimental measurements remains a major bottleneck in scientific machine learning:
* **Black-box neural networks** interpolate well in-distribution but fail catastrophically when extrapolating out-of-distribution (OOD).
* **Unconstrained symbolic regression (SR)** suffers from combinatorial explosion and overfits measurement noise.
* **Standalone Large Language Models (LLMs)** rely heavily on canonical textbook priors and struggle when confronted with novel, non-canonical laws in noisy numerical tables without external tools.

## 2. Our Solution: Dim-SR
**Dim-SR** addresses a complementary problem in scientific machine learning: **discovering interpretable mathematical relationships from noisy experimental data through physically informed symbolic search.**
* **Core Mechanism:** Dim-SR enforces exact SI dimensional homogeneity and Buckingham $\Pi$ dimensionless grouping at candidate generation time—pruning physically invalid expressions before nonlinear Huber Gauss-Newton fitting and BIC model selection.
* **Stage of Maturity:** Research prototype (Stage 1: external benchmarking & reproducibility validation).
* **Long-Term Perspectives (Stage 2 — Post-Validation):** Sensor data modeling, physical simulation, industrial digital twins, robotics/autonomous systems modeling, and scientific/engineering R&D.

## 3. Preliminary Experimental Results (Frozen-Code, 30-Seed Evaluation)
On an internal frozen-code 30-seed protocol across **30 equations** and **7 Gaussian noise levels (`0%`–`20%`)**, toggling only SI unit constraints (`use_units=True` vs. `False`) yields:

| Metric (Internal Frozen-Code Protocol, 30 Independent Seeds) | With SI Constraints (`Dim-SR`) | Without SI Constraints |
| :--- | :---: | :---: |
| **Held-Out Unseen & Synthetic Laws (`5%` noise, 300 trials)** — $R^2_{\text{OOD}} > 0.99$ | **99.7%** `[98.1, 99.9]` | 17.7% `[13.8, 22.4]` |
| **Held-Out Structural Symbolic Match (`5%` noise, 300 trials)** | **88.3%** `[84.2, 91.5]` | 10.0% `[7.1, 13.9]` |
| **Held-Out High-Noise Robustness (`20%` noise, 300 trials)** — $R^2_{\text{OOD}} > 0.99$ | **86.3%** `[82.0, 89.8]` | 10.3% `[7.4, 14.3]` |
| **Development Suite (`15` AI Feynman eqs, `5%` noise, 450 trials)** — $R^2_{\text{OOD}} > 0.99$ | **79.3%** `[75.4, 82.8]` | 8.9% `[6.6, 11.9]` |
| **Synthetic Laws (`INV01–INV05`, `5%` noise, 1-seed reference)** | **5 / 5 (100%)** | *Standalone `Qwen2.5-7B`: 0 / 5 (0%)* |

*Methodological notes:*
1. The `0/5` vs. `5/5` comparison against `Qwen2.5-7B-Instruct` applies strictly to a standalone LLM without external tools on five synthetic noisy tables under our experimental setup; it is not a claim of general superiority over LLMs.
2. Direct comparative benchmarking against external state-of-the-art SR baselines (`PySR`, `Operon`, unit-guided `Φ-SO`) and external reference suites (`SRBench`, `LLM-SRBench`) has **not yet been completed** and constitutes the core objective of this funded phase.

---

## 4. Six-Month Validation Roadmap (Stage 1 — Research)

| Period | Core Activity | Concrete Deliverable |
| :--- | :--- | :--- |
| **Month 1** | Freeze core engine & integrate `PySR` / `Operon` harnesses | Reproducible experimental harness |
| **Month 2** | Head-to-head benchmarking vs. external SOTA SR baselines | Comparative benchmark report |
| **Month 3** | Non-Gaussian noise robustness (outliers, heteroscedastic, missing data) | Multi-noise robustness benchmark |
| **Month 4** | Planned evaluation on external reference suites (`SRBench` / `LLM-SRBench`) | External benchmark report |
| **Month 5** | Code cleanup, unit tests, and open-science documentation | Public reproducible GitHub repository |
| **Month 6** | Manuscript finalization & peer-reviewed submission | arXiv preprint & journal submission (*MLST*) |

---

## 5. Budget Allocation ($2,000 USD — Partial Grants & Compute Credits Welcomed)

| Budget Category | Allocation (USD) | Purpose |
| :--- | :---: | :--- |
| **GPU & Cloud Compute** | **$800** | Multi-seed `PySR` / `Operon` / `Φ-SO` & external benchmark runs |
| **Experiments & Benchmarks** | **$300** | Extended noise sweeps, ODE suites, and synthetic law suites |
| **External Methodological Review** | **$350** | Honorarium for an independent collaborator to audit code, methodology, and script reproducibility |
| **Infrastructure & Storage** | **$150** | Cloud volumes, experiment tracking, and permanent artifact archiving |
| **Documentation & Publication** | **$200** | Reproducible notebooks, vector figures, and publication preparation |
| **Technical Reserve** | **$200** | Contingency for additional compute or reviewer-requested ablations |
| **Total Requested** | **$2,000** | **Full/partial cash grants ($1,000–$2,000) or GPU credits accepted** |

---

## 6. Two-Stage Path to Impact
* **Stage 1 — Scientific Validation (Current Ask, Months 1–6):** Establish public reproducibility, head-to-head external SR comparisons, and clear failure boundaries under realistic noise.
* **Stage 2 — Industrial Prototyping (Post-Validation):** Evaluate the validated engine on real experimental sensor streams in partnership with robotics, engineering, or industrial R&D teams.

---
*Contact: [Your Name] | [Email] | Public Code Repository: [GitHub URL]*
