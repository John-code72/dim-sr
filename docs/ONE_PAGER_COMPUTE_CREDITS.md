# Dim-SR — Cloud & GPU Compute Credits Application (Lambda / fal / Nebius / AWS)

> **Compute Request:** **$1,500–$3,000 USD in GPU/Cloud Compute Credits** (equivalent to ~200–350 GPU-hours on `L4`/`A10G`/`A100` + parallel CPU workers) to run large-scale multi-seed symbolic regression, neural-symbolic, and LLM-SRBench comparative benchmarks for **Dim-SR**.

---

## 1. Project Overview
**Dim-SR** is an open-source research engine for discovering interpretable scientific laws from noisy, anonymized experimental data by enforcing SI dimensional homogeneity and Buckingham $\Pi$ constraints before optimization.

In internal frozen-code ablations (30 independent seeds, 30 equations, 7 noise levels `0%–20%`), enabling SI constraints raised high-accuracy OOD fit ($R^2_{\text{OOD}} > 0.99$) at 5% noise from **17.7% to 99.7%** on held-out unseen/synthetic laws (**88.3%** structural symbolic match) and from **0.0% to 76.0%** on out-of-family functional compositions. We now need dedicated GPU/CPU compute to benchmark `Dim-SR` rigorously against external state-of-the-art SR and neural-symbolic baselines for peer-reviewed publication (*Machine Learning: Science and Technology*).

---

## 2. Technical Workload & Experiment Matrix

| Experiment Block | Models & Software Stack | Scale (# Runs) | Target Hardware | Est. Compute |
| :--- | :--- | :--- | :--- | :---: |
| **1. External SOTA SR Baselines** | `Dim-SR`, `PySR` (Julia), `Operon` (C++), `Φ-SO` (PyTorch RL) | 30 equations × 30 seeds × 4 noise levels (`0, 5, 10, 20%`) = **3,600 runs/method** | Multi-core CPU (`16–32 vCPU`) + 1× `A10G`/`L4` (for `Φ-SO` RL) | ~120 CPU-node-h + ~90 GPU-h |
| **2. Non-Gaussian Noise Stress Suite** | `Dim-SR`, `PySR`, `Φ-SO` under outliers, heteroscedastic noise, missing data (10–30%) | 25 equations × 30 seeds × 4 corruption types = **3,000 runs** | Multi-core CPU + 1× `A10G`/`L4` | ~50 GPU-h |
| **3. External Reference Suites (`SRBench` / `LLM-SRBench`)** | `Dim-SR`, `Qwen/Qwen2.5-7B-Instruct`, `mistralai/Mistral-7B-Instruct-v0.3` (bf16/vLLM) | 100+ external equations × 4-condition tool ablation (`LLM`, `+calc`, `+discover`, `+ode`) | 1× `A10G` (24 GB) or `A100` (40 GB) | ~60 GPU-h |
| **4. Independent ODE & JEPA Re-Evaluation** | `SINDy-SavGol`, `NeuralODE`, `Blind-JEPA` (7.5M params, fixed normalization) | 15 ODEs × 10 seeds × 4 noise levels = **600 runs** | 1× `T4`/`L4`/`A10G` | ~30 GPU-h |
| **Total Estimated Workload** | **PyTorch, SciPy, Julia/PySR, Operon, Transformers/vLLM** | **~7,200+ benchmark trials** | **Single-GPU (`L4`/`A10G`/`A100`) + CPU workers** | **~230 GPU-h + ~120 CPU-h** |

---

## 3. Storage, Infrastructure & Reproducibility Requirements
* **Object / Volume Storage:** **~80 GB** total (model weights cache ~30 GB for `Qwen2.5-7B`/`Mistral-7B`, raw synthetic/SRBench datasets ~10 GB, full 30-seed JSON result logs & checkpoints ~40 GB).
* **Containerized Execution:** Reproducible Python 3.11 + PyTorch + Julia (`PySR`) environments; no multi-node distributed training required (embarrassingly parallel single-GPU / CPU-worker sweeps).
* **Cost Efficiency:** All workloads run cleanly on mid-tier GPUs (`L4` / `A10G`) with `bfloat16` inference and batched evaluation, keeping total credit burn strictly within `$1,500–$3,000 USD`.

---

## 4. Expected Outputs & Open-Science Deliverables (6 Months)
1. **Public MIT-Licensed GitHub Repository:** Frozen `Dim-SR` engine, exact Docker/script harnesses for `PySR`, `Operon`, and `Φ-SO`, and full raw 30-seed benchmark logs.
2. **Open Comparative Benchmark Report:** Full statistical tables (`R²_OOD`, `NRMSE`, `MAE`, `SymMatch`, complexity Pareto fronts, 95% Wilson CIs) across Gaussian and non-Gaussian noise.
3. **Preprint & Peer-Reviewed Submission:** Public arXiv preprint acknowledging compute grant support, followed by submission to *Machine Learning: Science and Technology*.

---
*Applicant: Mauricette John Stevens (Haiti — Psychoeducation, Université d'État d'Haïti, Campus Henry Christophe de Limonade; independent explorer building Dim-SR with AI-assisted tooling & independent audit) | stevensmauricette5@gmail.com | Public Code Repository: https://github.com/John-code72/dim-sr*
