# Dimensional Constraints for Robust Symbolic Law Discovery Under Measurement Noise and Out-of-Distribution Generalization

**Manuscrit R&D — Article 1 (Cible : *Machine Learning: Science and Technology*)**

---

## Abstract

Discovering governing scientific laws that extrapolate out-of-distribution (OOD) from noisy, anonymized measurements remains a core challenge in scientific machine learning. While dimensional analysis and the Buckingham $\Pi$ theorem have previously been incorporated into symbolic regression, controlled ablations isolating the impact of SI unit constraints across high noise regimes and out-of-family functional compositions remain limited.

In this work, we conduct a **30-seed controlled ablation** of SI dimensional homogeneity (`use_units=True` vs. `use_units=False`) inside a frozen symbolic discovery engine (`Dim-SR`: SI basis enumeration + typed functional families + Huber Gauss-Newton optimization + BIC selection) across **30 equations** and **7 Gaussian noise levels** ($\sigma \in \{0\%, 1\%, 2\%, 5\%, 10\%, 15\%, 20\%\}$):
1. **Development suite (15 AI Feynman equations, 450 runs/noise)**: enforcing SI units raises high-accuracy OOD fit ($R^2_{\text{OOD}} > 0.99$) at **5% noise** from **`8.9%` (`[6.6, 11.9]`, 40/450)** to **`79.3%` (`[75.4, 82.8]`, 357/450)**, and maintains **`66.4%` (`[62.0, 70.7]`)** even at **20% noise** (vs. `7.3%` without SI units).
2. **Held-out unseen & invented laws (10 equations: 5 unseen physics + 5 synthetic laws, 300 runs/noise, frozen code)**: at **5% noise**, SI constraints achieve **`99.7%` (`[98.1, 99.9]`)** high-accuracy OOD fit and **`88.3%` (`[84.2, 91.5]`)** symbolic structural match (vs. `17.7%` OOD fit and `10.0%` structural match without SI units). On the 5 invented laws at 5% noise, `Qwen2.5-7B-Instruct` scores **`0/5`**, illustrating the gap between LLM memorization on canonical laws and genuine noisy discovery.
3. **Hard out-of-family compositions (5 equations: $\log$, $\tanh$, damped $\sin$, logistic, power-exponential, 150 runs/noise)**: even when the ground-truth operator is absent from the built-in library, SI constraints yield **`76.0%` (`[68.6, 82.1]`)** high-accuracy OOD approximations at 5% noise (vs. **`0.0%` `[0.0, 2.5]`** without SI units), while a sharp rise in expression complexity (`19.8` vs. `5.9`) diagnoses approximation rather than symbolic recovery.

---

## 1. Introduction & Positioning

Symbolic regression (SR) seeks interpretable mathematical laws $y = f(x_1, \dots, x_d)$ from data. Prior work has established that physical unit constraints drastically prune the combinatorial search space, notably **BuckiNet / dimensional SINDy** (Bakarji et al., 2022) and **$\Phi$-SO** (Tenachi et al., 2023), alongside physics-inspired SR frameworks such as **AI Feynman** (Udrescu & Tegmark, 2020) and standardized benchmarks (**SRBench**, La Cava et al., 2021; **LLM-SRBench**, Shojaee et al., 2025).

Rather than claiming dimensional analysis itself as a novel principle, this paper focuses on a concrete empirical hypothesis:
> *Enforcing SI dimensional homogeneity acts as a strong inductive bias that substantially improves noisy OOD law discovery—even when variable names are anonymized and noise reaches 10–20%—while revealing clear diagnostic boundaries between numerical approximation and true symbolic recovery.*

*(Note: our separate line of work on tool-augmented LLM reasoning with `Qwen2.5-7B-Instruct` is intentionally decoupled into a companion study summarized briefly in Section 6.)*

---

## 2. Mathematical Formalization (`Dim-SR`)

### 2.1 SI Dimensional Algebra & Buckingham $\Pi$ Groups
Each anonymized input variable $x_i$ ($i \in \{1, \dots, d\}$) and target $y$ is assigned a 6-dimensional SI base-unit vector:
$$\mathbf{d}_i = [d_{\text{m}}, d_{\text{kg}}, d_{\text{s}}, d_{\text{A}}, d_{\text{K}}, d_{\text{mol}}] \in \mathbb{R}^6$$
*(The seventh SI base unit, luminous intensity $\text{cd}$, is omitted here as none of the mechanical, electromagnetic, thermodynamic, chemical, or biological benchmark equations involve photometry; extending to $\mathbb{R}^7$ is immediate.)*

For any power-product monomial $z = \prod_{i=1}^{d} x_i^{a_i}$, the resulting dimensional vector is linear in the exponents:
$$\mathbf{d}_z = \sum_{i=1}^{d} a_i \mathbf{d}_i$$

`Dim-SR` enforces dimensional homogeneity **at candidate generation time** (before optimization) by partitioning enumerated monomials into two disjoint bases:
1. **Target-dimension basis ($\mathcal{B}_Y$)**: all monomials satisfying $\mathbf{d}_z = \mathbf{d}_y$. Any additive combination $z = \sum_k c_k b_k$ with $b_k \in \mathcal{B}_Y$ automatically satisfies additive homogeneity ($\mathbf{d}_{b_1} = \mathbf{d}_{b_2} = \mathbf{d}_y$).
2. **Dimensionless Buckingham basis ($\mathcal{B}_\Pi$)**: all non-trivial monomials satisfying $\mathbf{d}_\pi = \mathbf{0}$. Nonlinear transcendental and rational operators ($\exp(\alpha \pi)$, $\cos(\alpha \pi)$, $(1 + \alpha \pi)^{-1}$, $\sqrt{1 + \alpha \pi}$) are applied **exclusively** to $\pi \in \mathcal{B}_\Pi$, multiplied by a target-dimension scale $b \in \mathcal{B}_Y$.

When `use_units=False` (our controlled ablation), all vectors are ignored and all enumerated monomials enter both bases under the exact same optimization, complexity penalty, and BIC selection rules.

### 2.2 Dimensionless vs. Dimensioned Constants
`Dim-SR` distinguishes two categories of constants:
* **Dimensionless numerical coefficients** ($\alpha, \beta, c_k \in \mathbb{R}$): freely fitted via iteratively reweighted **Huber Gauss-Newton** optimization (robust to Gaussian noise and outliers) and penalized by the normalized Bayesian Information Criterion (BIC) with structural complexity penalty.
* **Dimensioned physical constants** (e.g., $G$, $c$, $g$, $R$): treated as typed input columns with their exact SI unit vectors when present in the measurement table. Unknown dimensioned constants not supplied as inputs cannot be inferred from SI algebra alone and represent an explicit boundary of the current formulation.

### 2.3 Three-Level Evaluation Taxonomy
Following rigorous identifiability principles, we distinguish three evaluation levels:
1. **Dimensionally Valid**: $\mathbf{d}_{\hat{y}} = \mathbf{d}_y$ holds recursively across the syntax tree.
2. **Numerically Accurate (High-Accuracy OOD Fit)**: $R^2_{\text{OOD}} > 0.99$ and low $\text{NRMSE} = \text{RMSE} / \text{std}(y_{\text{OOD}})$ on disjoint extrapolated OOD boxes.
3. **Symbolically Correct (`SymMatch`)**: $R^2_{\text{OOD}} > 0.99$ **and** the discovered expression matches the ground-truth functional structure and monomials.

---

## 3. Experimental Protocol (Frozen Code, 30 Independent Seeds)

All experiments in Sections 3–4 run on **frozen** `feynman_ode_bench/dimensional_sr.py` (`scripts/modal_paper1_stat30_protocol.py`) with **30 independent random seeds** (`seeds 0..29`), $N_{\text{train}} = 320$ noisy samples in bounded ID boxes, and $N_{\text{OOD}} = 200$ clean samples in strictly disjoint extrapolated boxes across 7 noise levels $\sigma \in \{0\%, 1\%, 2\%, 5\%, 10\%, 15\%, 20\%\}$. Proportions are reported with **95% Wilson confidence intervals**.

Three equation suites are evaluated:
* **Suite 1 — Development Set (`DEV`, 15 AI Feynman equations, 450 runs/noise)**: used during iterative design of the exponent alphabet and functional families.
* **Suite 2 — Held-Out Unseen & Invented Laws (`HELDOUT`, 10 equations, 300 runs/noise)**: 5 unseen physics equations (`U01–U05`: inverse-square intensity, Stokes drag, spring+kinetic energy, RC discharge, escape velocity) + 5 newly invented synthetic laws (`INV01–INV05`) with arbitrary non-canonical constants.
* **Suite 3 — Hard Out-of-Family Compositions (`COMP`, 5 equations, 150 runs/noise)**: $\log(1 + \alpha\pi)$, $\tanh(\alpha\pi)$, $\exp(-\alpha\pi)\sin(\beta\pi)$, logistic $(1 + e^{-\alpha(\pi-1)})^{-1}$, and $\pi^{1/2}e^{-\alpha\pi}$ — operators **absent** from `Dim-SR`'s built-in library.

---

## 4. Results

### 4.1 Controlled SI-Unit Ablation Across Noise Levels (30 Seeds, Frozen Code)

**Suite 1 — Development Set (15 equations $\times$ 30 seeds = 450 trials/noise):**

| Noise $\sigma$ | Configuration | $R^2_{\text{OOD}} > 0.99$ [95% Wilson CI] | Median $R^2_{\text{OOD}}$ | Median NRMSE | Mean Complexity |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **0%** | `Dim-SR` (No SI) | 13.6% [10.7, 17.0] (61/450) | 0.5502 | 0.6727 | 4.7 |
| | **`Dim-SR` (With SI)** | **93.1% [90.4, 95.1] (419/450)** | **1.0000** | **0.0000** | 6.2 |
| **1%** | `Dim-SR` (No SI) | 13.3% [10.5, 16.8] (60/450) | 0.3604 | 0.8052 | 4.4 |
| | **`Dim-SR` (With SI)** | **86.7% [83.2, 89.5] (390/450)** | **1.0000** | **0.0013** | 6.7 |
| **2%** | `Dim-SR` (No SI) | 13.3% [10.5, 16.8] (60/450) | 0.3315 | 0.8200 | 4.2 |
| | **`Dim-SR` (With SI)** | **83.8% [80.1, 86.9] (377/450)** | **1.0000** | **0.0030** | 6.5 |
| **5%** | `Dim-SR` (No SI) | 8.9% [6.6, 11.9] (40/450) | -0.0089 | 1.0095 | 4.2 |
| | **`Dim-SR` (With SI)** | **79.3% [75.4, 82.8] (357/450)** | **1.0000** | **0.0067** | 6.0 |
| **10%** | `Dim-SR` (No SI) | 8.4% [6.2, 11.4] (38/450) | -0.0135 | 1.0119 | 4.2 |
| | **`Dim-SR` (With SI)** | **75.1% [70.9, 78.9] (338/450)** | **0.9998** | **0.0149** | 6.1 |
| **15%** | `Dim-SR` (No SI) | 6.9% [4.9, 9.6] (31/450) | -0.1421 | 1.0781 | 4.2 |
| | **`Dim-SR` (With SI)** | **71.8% [67.4, 75.7] (323/450)** | **0.9993** | **0.0272** | 6.1 |
| **20%** | `Dim-SR` (No SI) | 7.3% [5.3, 10.1] (33/450) | -0.0412 | 1.0239 | 4.3 |
| | **`Dim-SR` (With SI)** | **66.4% [62.0, 70.7] (299/450)** | **0.9984** | **0.0401** | 6.4 |

---

### 4.2 Held-Out Unseen & Invented Laws (`HELDOUT`, 10 equations $\times$ 30 seeds = 300 trials/noise)

| Noise $\sigma$ | Configuration | $R^2_{\text{OOD}} > 0.99$ [95% CI] | `SymMatch` [95% CI] | Median NRMSE | Mean Complexity |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **0%** | `Dim-SR` (No SI) | 20.0% [15.9, 24.9] | 20.0% [15.9, 24.9] | 1.9165 | 5.5 |
| | **`Dim-SR` (With SI)** | **100.0% [98.7, 100.0]** | **90.0% [86.1, 92.9]** | **0.0000** | 7.2 |
| **2%** | `Dim-SR` (No SI) | 25.7% [21.1, 30.9] | 17.7% [13.8, 22.4] | 1.5956 | 5.1 |
| | **`Dim-SR` (With SI)** | **100.0% [98.7, 100.0]** | **90.0% [86.1, 92.9]** | **0.0019** | 6.2 |
| **5%** | `Dim-SR` (No SI) | 17.7% [13.8, 22.4] | 10.0% [7.1, 13.9] | 1.8059 | 4.3 |
| | **`Dim-SR` (With SI)** | **99.7% [98.1, 99.9]** | **88.3% [84.2, 91.5]** | **0.0055** | 5.9 |
| **10%** | `Dim-SR` (No SI) | 12.3% [9.1, 16.5] | 10.0% [7.1, 13.9] | 2.0157 | 4.2 |
| | **`Dim-SR` (With SI)** | **96.7% [94.0, 98.2]** | **81.0% [76.2, 85.0]** | **0.0105** | 5.5 |
| **15%** | `Dim-SR` (No SI) | 11.0% [7.9, 15.0] | 10.0% [7.1, 13.9] | 2.2962 | 4.2 |
| | **`Dim-SR` (With SI)** | **88.7% [84.6, 91.8]** | **70.3% [64.9, 75.2]** | **0.0207** | 5.4 |
| **20%** | `Dim-SR` (No SI) | 10.3% [7.4, 14.3] | 10.0% [7.1, 13.9] | 2.3567 | 4.3 |
| | **`Dim-SR` (With SI)** | **86.3% [82.0, 89.8]** | **67.0% [61.5, 72.1]** | **0.0283** | 5.4 |

*(The 10% gap between `100.0%` OOD fit and `90.0%` `SymMatch` at 0% noise comes specifically from `INV05`, whose mixed sum is not in the built-in family library and is accurately approximated rather than symbolically recovered.)*

---

### 4.3 Hard Out-of-Family Compositions (`COMP01–COMP05`, 150 trials/noise)

| Noise $\sigma$ | Configuration | $R^2_{\text{OOD}} > 0.99$ [95% CI] | Median $R^2_{\text{OOD}}$ | Median NRMSE | Mean Complexity |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **0%** | `Dim-SR` (No SI) | 0.0% [0.0, 2.5] (0/150) | -1.9744 | 1.7567 | 4.5 |
| | **`Dim-SR` (With SI)** | **88.7% [82.6, 92.8] (133/150)** | **0.9999** | **0.0125** | **19.8** |
| **5%** | `Dim-SR` (No SI) | 0.0% [0.0, 2.5] (0/150) | -2.0187 | 1.7503 | 4.5 |
| | **`Dim-SR` (With SI)** | **76.0% [68.6, 82.1] (114/150)** | **0.9985** | **0.0387** | **10.2** |

**Key Diagnostic Finding**: When the ground-truth operator ($\log, \tanh, \text{logistic}$) is absent from the library, SI constraints still enable strong OOD numerical generalization (`76.0%` vs. `0.0%` at 5% noise), while the **jump in mean expression complexity (`5.9` $\rightarrow$ `19.8` at 0% noise)** clearly signals approximation rather than exact symbolic identification.

---

## 5. Zero-Memorization Comparison vs. Standalone LLM (`INV01–INV05`)

To test whether LLMs rely on memorizing canonical textbook laws when given SI units, we evaluate `Qwen/Qwen2.5-7B-Instruct` on the exact same 5% noisy tables and SI unit vectors for the **5 invented laws (`INV01–INV05`)** (`scripts/modal_paper_final_experiments.py`):

| Invented Law (5% Noise) | `Dim-SR` With SI ($R^2_{\text{OOD}}$) | `Qwen2.5-7B-Instruct` ($R^2_{\text{OOD}}$) | LLM Proposed Expression |
| :--- | :---: | :---: | :--- |
| `INV01_linear_combo` | **1.0000** | $-1.5 \times 10^{52}$ | `np.exp(x0 + x1 + x2 + x3)` |
| `INV02_scaled_exp` | **0.9999** | $-5.5188$ | `np.sqrt(x0 / (x1 * x2))` |
| `INV03_weighted_rational` | **1.0000** | $-1.2 \times 10^{22}$ | `x0 * np.exp(x1 + x2)` |
| `INV04_weighted_quadrature` | **1.0000** | $-15.7357$ | `np.sqrt(x0 + x1)` |
| `INV05_mixed_hard` | **0.9965** | $-3.9 \times 10^{31}$ | `np.exp(x0 + x1 + x2) - 1` |
| **Total ($R^2_{\text{OOD}} > 0.99$)** | **5 / 5 (100%)** | **0 / 5 (0%)** | — |

---

## 6. Companion Research Axis: Tool-Augmented Scientific Reasoning

In a separate 50-problem A/B evaluation (`scripts/modal_paper_final_experiments.py`, `max_new_tokens=512` with zero truncation bias), coupling `Qwen2.5-7B-Instruct` with `v1` symbolic discovery and numerical ODE/calculation tools raises overall accuracy from **`26/50` (`52.0%`)** to **`40/50` (`80.0%`)** (`+28.0 pts`), driven primarily by noisy symbolic discovery (`0/10` $\rightarrow$ `9/10`) and quantitative chemistry/electricity/biology (`6/10` $\rightarrow$ `10/10`). A full 4-condition ablation (`LLM` vs. `+calc` vs. `+discover` vs. `+ode`) is planned for a dedicated companion paper.

---

## 7. Limitations & Remaining Work Before Submission

1. **External SR Baselines**: Direct head-to-head comparison against `PySR`, `Operon`, and unit-guided `Φ-SO` on the same 30-seed protocol and on `LLM-SRBench` is required before journal submission.
2. **Non-Gaussian Noise**: Current sweeps evaluate additive Gaussian noise ($\sigma \in [0\%, 20\%]$); heteroscedastic noise, outliers, and missing values remain to be tested.
3. **Unknown Dimensioned Constants**: Constants with physical dimensions must currently be supplied as typed input variables.
4. **Independent ODE & JEPA Re-Evaluation**: The 5 development ODEs and the previously audited `Blind-JEPA` normalization bug are intentionally excluded from Paper 1's claims until re-evaluated on an independent 10+ ODE suite.

---

## 8. References

1. **Bakarji, J., Callaham, J., Brunton, S. L., & Kutz, J. N. (2022).** Dimensionally consistent learning with Buckingham Pi. *Nature Computational Science*, 2(12), 834–844.
2. **Tenachi, W., Ibata, R., & Diakogiannis, F. I. (2023).** Deep symbolic regression for physics guided by units constraints: toward the automated discovery of physical laws. *The Astrophysical Journal*, 959(2), 99.
3. **Udrescu, S.-M., & Tegmark, M. (2020).** AI Feynman: A physics-inspired method for symbolic regression. *Science Advances*, 6(16), eaay2631.
4. **La Cava, W., Orzechowski, P., Burlacu, B., de França, F. O., Virgolin, M., Jin, Y., Kommenda, M., & Moore, J. H. (2021).** Contemporary symbolic regression methods and their relative performance (*SRBench*). *NeurIPS Datasets and Benchmarks*.
5. **Shojaee, P., Meidani, K., Gupta, S., Farimani, A. B., & Reddy, C. K. (2025).** LLM-SRBench: A new benchmark for scientific equation discovery with large language models. *Proceedings of ICML 2025 (PMLR 267)*.
6. **Brunton, S. L., Proctor, J. L., & Kutz, J. N. (2016).** Discovering governing equations from data by sparse identification of nonlinear dynamical systems (SINDy). *PNAS*, 113(15), 3932–3937.
