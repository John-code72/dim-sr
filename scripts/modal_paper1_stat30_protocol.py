"""Publication-Grade Statistical Protocol for Paper 1 (Frozen dimensional_sr.py):
- 30 independent random seeds (parallelized on Modal CPU, <$0.05)
- 7 noise levels: 0%, 1%, 2%, 5%, 10%, 15%, 20%
- Exact controlled SI ablation (use_units=True vs use_units=False)
- 30 equations total:
    * 15 AI Feynman Development Equations (F01..F15)
    * 10 Held-Out Unseen Physics & Invented Laws (U01..U05, INV01..INV05)
    * 5 Hard Out-of-Family Compositions (COMP01..COMP05: log, tanh, damped sin, logistic, power-exp)
- Full metrics: OOD R^2, NRMSE, MAE, Complexity, Symbolic Structural Match, and 95% Wilson CI.
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = ROOT / "feynman_ode_bench"

app = modal.App("paper1-stat30-si-ablation")
vol = modal.Volume.from_name("causal-physics-checkpoints", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy", "scipy")
    .add_local_dir(str(PKG_DIR), remote_path="/root/feynman_ode_bench")
)


def _build_heldout_and_comp_problems():
    import numpy as np
    from feynman_ode_bench.benchmark_problems import FeynmanProblem

    U_M = (1, 0, 0, 0, 0, 0)
    U_KG = (0, 1, 0, 0, 0, 0)
    U_S = (0, 0, 1, 0, 0, 0)
    U_V = (1, 0, -1, 0, 0, 0)
    U_F = (1, 1, -2, 0, 0, 0)
    U_E = (2, 1, -2, 0, 0, 0)
    U_P = (2, 1, -3, 0, 0, 0)
    U_I = (0, 1, -3, 0, 0, 0)
    U_ETA = (-1, 1, -1, 0, 0, 0)
    U_K_SPR = (0, 1, -2, 0, 0, 0)
    U_VOLT = (2, 1, -3, -1, 0, 0)
    U_OHM = (2, 1, -3, -2, 0, 0)
    U_FARAD = (-2, -1, 4, 2, 0, 0)
    U_G = (3, -1, -2, 0, 0, 0)

    heldout = [
        # 5 Unseen Physics
        (FeynmanProblem("U01_inv_sq", "P/(4*pi*r^2)", ["x0", "x1"], [U_P, U_M], U_I,
                        [(10, 100), (1, 4)], [(100, 220), (4, 8)], lambda X: X[:, 0] / (4 * np.pi * X[:, 1] ** 2)), ["x0/x1^2"]),
        (FeynmanProblem("U02_stokes", "6*pi*eta*r*v", ["x0", "x1", "x2"], [U_ETA, U_M, U_V], U_F,
                        [(0.5, 2), (0.2, 1), (1, 5)], [(2, 4), (1, 2), (5, 10)], lambda X: 6 * np.pi * X[:, 0] * X[:, 1] * X[:, 2]), ["x0*x1*x2"]),
        (FeynmanProblem("U03_spring_ke", "0.5*k*x^2+0.5*m*v^2", ["x0", "x1", "x2", "x3"], [U_K_SPR, U_M, U_KG, U_V], U_E,
                        [(2, 10), (0.5, 2), (1, 5), (1, 4)], [(10, 20), (2, 4), (5, 10), (4, 8)],
                        lambda X: 0.5 * X[:, 0] * X[:, 1] ** 2 + 0.5 * X[:, 2] * X[:, 3] ** 2), ["x0*x1^2", "x2*x3^2"]),
        (FeynmanProblem("U04_rc_disch", "V0*exp(-t/(RC))", ["x0", "x1", "x2", "x3"], [U_VOLT, U_S, U_OHM, U_FARAD], U_VOLT,
                        [(5, 15), (0.2, 2), (1, 4), (0.5, 2)], [(15, 30), (2, 4), (4, 8), (2, 4)],
                        lambda X: X[:, 0] * np.exp(-X[:, 1] / (X[:, 2] * X[:, 3]))), ["exp", "x1/(x2*x3)"]),
        (FeynmanProblem("U05_escape_v", "sqrt(2GM/r)", ["x0", "x1", "x2"], [U_G, U_KG, U_M], U_V,
                        [(1, 5), (2, 10), (1, 4)], [(5, 10), (10, 20), (4, 8)],
                        lambda X: np.sqrt(2 * X[:, 0] * X[:, 1] / X[:, 2])), ["0.5"]),
        # 5 Invented Synthetic Laws
        (FeynmanProblem("INV01_lin", "3.17*x0*x1/x2+0.84*x3", ["x0", "x1", "x2", "x3"], [U_F, U_M, U_S, U_P], U_P,
                        [(2, 8), (1, 4), (1, 3), (5, 20)], [(8, 16), (4, 8), (3, 6), (20, 40)],
                        lambda X: 3.17 * X[:, 0] * X[:, 1] / X[:, 2] + 0.84 * X[:, 3]), ["x0*x1/x2", "x3"]),
        (FeynmanProblem("INV02_exp", "1.63*x0*exp(-2.41*x1/x2)", ["x0", "x1", "x2"], [U_E, U_M, U_M], U_E,
                        [(5, 20), (0.5, 2), (1.5, 4)], [(20, 45), (2, 4), (4, 8)],
                        lambda X: 1.63 * X[:, 0] * np.exp(-2.41 * X[:, 1] / X[:, 2])), ["exp", "x1/x2"]),
        (FeynmanProblem("INV03_rat", "4.25*x0*x1/(x2+1.85*x1)", ["x0", "x1", "x2"], [U_F, U_M, U_M], U_F,
                        [(2, 10), (1, 5), (1, 6)], [(10, 25), (5, 12), (6, 15)],
                        lambda X: 4.25 * X[:, 0] * X[:, 1] / (X[:, 2] + 1.85 * X[:, 1])), ["/", "x1/x2"]),
        (FeynmanProblem("INV04_quad", "0.73*sqrt(x0^2+(2.15*x1)^2)", ["x0", "x1"], [U_V, U_V], U_V,
                        [(1, 8), (1, 6)], [(8, 18), (6, 14)],
                        lambda X: 0.73 * np.sqrt(X[:, 0] ** 2 + (2.15 * X[:, 1]) ** 2)), ["sqrt", "x0^2", "x1^2"]),
        (FeynmanProblem("INV05_mix", "2.91*x0/(1+0.64*x1/x2)+0.55*x0*x1/x2", ["x0", "x1", "x2"], [U_P, U_S, U_S], U_P,
                        [(3, 12), (0.5, 3), (1, 4)], [(12, 28), (3, 7), (4, 9)],
                        lambda X: 2.91 * X[:, 0] / (1 + 0.64 * X[:, 1] / X[:, 2]) + 0.55 * X[:, 0] * X[:, 1] / X[:, 2]), ["IMPOSSIBLE_EXACT"]),
    ]

    # 5 Hard Out-of-Family Compositions (NOT in Dim-SR's built-in family library!)
    out_of_family = [
        FeynmanProblem("COMP01_log", "2.4*x0*log(1+1.5*x1/x2)", ["x0", "x1", "x2"], [U_E, U_M, U_M], U_E,
                       [(4, 15), (0.5, 4), (1, 4)], [(15, 35), (4, 9), (4, 9)],
                       lambda X: 2.4 * X[:, 0] * np.log1p(1.5 * X[:, 1] / X[:, 2])),
        FeynmanProblem("COMP02_tanh", "3.1*x0*tanh(1.2*x1/x2)", ["x0", "x1", "x2"], [U_F, U_S, U_S], U_F,
                       [(2, 10), (0.3, 3), (1, 4)], [(10, 25), (3, 7), (4, 8)],
                       lambda X: 3.1 * X[:, 0] * np.tanh(1.2 * X[:, 1] / X[:, 2])),
        FeynmanProblem("COMP03_damped_sin", "1.8*x0*exp(-0.5*x1/x2)*sin(2.0*x1/x2)", ["x0", "x1", "x2"], [U_V, U_S, U_S], U_V,
                       [(2, 8), (0.2, 2.5), (1, 3)], [(8, 18), (2.5, 5.5), (3, 6)],
                       lambda X: 1.8 * X[:, 0] * np.exp(-0.5 * X[:, 1] / X[:, 2]) * np.sin(2.0 * X[:, 1] / X[:, 2])),
        FeynmanProblem("COMP04_logistic", "5.0*x0/(1+exp(-1.5*(x1/x2-1.0)))", ["x0", "x1", "x2"], [U_P, U_M, U_M], U_P,
                       [(2, 10), (0.2, 3), (1, 3)], [(10, 22), (3, 6), (3, 6)],
                       lambda X: 5.0 * X[:, 0] / (1.0 + np.exp(-1.5 * (X[:, 1] / X[:, 2] - 1.0)))),
        FeynmanProblem("COMP05_pow_exp", "2.0*x0*(x1/x2)^0.5*exp(-0.8*x1/x2)", ["x0", "x1", "x2"], [U_E, U_S, U_S], U_E,
                       [(3, 12), (0.5, 3), (1, 4)], [(12, 28), (3, 7), (4, 8)],
                       lambda X: 2.0 * X[:, 0] * np.sqrt(X[:, 1] / X[:, 2]) * np.exp(-0.8 * X[:, 1] / X[:, 2])),
    ]
    return heldout, out_of_family


@app.function(image=image, cpu=2.0, timeout=600)
def eval_one_seed(seed: int) -> dict:
    import numpy as np

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")

    from feynman_ode_bench.benchmark_problems import get_feynman_problems
    from feynman_ode_bench.dimensional_sr import DimensionalSymbolicEngine

    dev_probs = get_feynman_problems()
    heldout_pairs, comp_probs = _build_heldout_and_comp_problems()
    noises = [0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20]

    def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
        if not np.all(np.isfinite(y_pred)):
            return -10.0, 10.0, 1e6
        err = y_true - y_pred
        rmse = float(np.sqrt(np.mean(err ** 2)))
        mae = float(np.mean(np.abs(err)))
        std = float(np.std(y_true)) + 1e-12
        r2 = 1.0 - (rmse ** 2) / (std ** 2)
        return r2, rmse / std, mae

    out = {"seed": seed, "dev": {}, "heldout": {}, "comp": {}}
    rng = np.random.default_rng(10000 + seed * 97)

    # 1) 15 Dev Equations across all 7 noise levels (SI vs No-SI)
    for n_lvl in noises:
        nk = f"{int(n_lvl * 100)}%"
        rows_si, rows_no = [], []
        for p in dev_probs:
            X_tr = np.column_stack([rng.uniform(lo, hi, 320) for lo, hi in p.id_ranges])
            X_ood = np.column_stack([rng.uniform(lo, hi, 200) for lo, hi in p.ood_ranges])
            y_tr_c, y_ood_c = p.fn(X_tr), p.fn(X_ood)
            y_tr = y_tr_c + (rng.normal(0.0, n_lvl * float(np.std(y_tr_c)), len(y_tr_c)) if n_lvl > 0 else 0.0)

            m_si = DimensionalSymbolicEngine(use_units=True).fit(X_tr, y_tr, p.var_names, p.var_units, p.out_unit)
            r2_s, nrmse_s, mae_s = metrics(y_ood_c, m_si.predict(X_ood))
            rows_si.append((r2_s, nrmse_s, mae_s, m_si.best_law.complexity if m_si.best_law else 0))

            m_no = DimensionalSymbolicEngine(use_units=False).fit(X_tr, y_tr, p.var_names, p.var_units, p.out_unit)
            r2_n, nrmse_n, mae_n = metrics(y_ood_c, m_no.predict(X_ood))
            rows_no.append((r2_n, nrmse_n, mae_n, m_no.best_law.complexity if m_no.best_law else 0))
        out["dev"][nk] = {"si": rows_si, "no": rows_no}

    # 2) 10 Held-Out Unseen + Invented Laws across all 7 noise levels (SI vs No-SI + structural match)
    for n_lvl in noises:
        nk = f"{int(n_lvl * 100)}%"
        rows_si, rows_no = [], []
        for p, sym_tokens in heldout_pairs:
            X_tr = np.column_stack([rng.uniform(lo, hi, 320) for lo, hi in p.id_ranges])
            X_ood = np.column_stack([rng.uniform(lo, hi, 200) for lo, hi in p.ood_ranges])
            y_tr_c, y_ood_c = p.fn(X_tr), p.fn(X_ood)
            y_tr = y_tr_c + (rng.normal(0.0, n_lvl * float(np.std(y_tr_c)), len(y_tr_c)) if n_lvl > 0 else 0.0)

            m_si = DimensionalSymbolicEngine(use_units=True).fit(X_tr, y_tr, p.var_names, p.var_units, p.out_unit)
            r2_s, nrmse_s, mae_s = metrics(y_ood_c, m_si.predict(X_ood))
            expr_s = m_si.best_law.expr if m_si.best_law else ""
            sym_ok = int(r2_s > 0.99 and all(tok in expr_s for tok in sym_tokens))
            rows_si.append((r2_s, nrmse_s, mae_s, m_si.best_law.complexity if m_si.best_law else 0, sym_ok))

            m_no = DimensionalSymbolicEngine(use_units=False).fit(X_tr, y_tr, p.var_names, p.var_units, p.out_unit)
            r2_n, nrmse_n, mae_n = metrics(y_ood_c, m_no.predict(X_ood))
            expr_n = m_no.best_law.expr if m_no.best_law else ""
            sym_ok_n = int(r2_n > 0.99 and all(tok in expr_n for tok in sym_tokens))
            rows_no.append((r2_n, nrmse_n, mae_n, m_no.best_law.complexity if m_no.best_law else 0, sym_ok_n))
        out["heldout"][nk] = {"si": rows_si, "no": rows_no}

    # 3) 5 Hard Out-of-Family Compositions at 0% and 5% noise
    for n_lvl in [0.0, 0.05]:
        nk = f"{int(n_lvl * 100)}%"
        rows_si, rows_no = [], []
        for p in comp_probs:
            X_tr = np.column_stack([rng.uniform(lo, hi, 320) for lo, hi in p.id_ranges])
            X_ood = np.column_stack([rng.uniform(lo, hi, 200) for lo, hi in p.ood_ranges])
            y_tr_c, y_ood_c = p.fn(X_tr), p.fn(X_ood)
            y_tr = y_tr_c + (rng.normal(0.0, n_lvl * float(np.std(y_tr_c)), len(y_tr_c)) if n_lvl > 0 else 0.0)

            m_si = DimensionalSymbolicEngine(use_units=True).fit(X_tr, y_tr, p.var_names, p.var_units, p.out_unit)
            r2_s, nrmse_s, mae_s = metrics(y_ood_c, m_si.predict(X_ood))
            rows_si.append((r2_s, nrmse_s, mae_s, m_si.best_law.complexity if m_si.best_law else 0))

            m_no = DimensionalSymbolicEngine(use_units=False).fit(X_tr, y_tr, p.var_names, p.var_units, p.out_unit)
            r2_n, nrmse_n, mae_n = metrics(y_ood_c, m_no.predict(X_ood))
            rows_no.append((r2_n, nrmse_n, mae_n, m_no.best_law.complexity if m_no.best_law else 0))
        out["comp"][nk] = {"si": rows_si, "no": rows_no}

    return out


@app.local_entrypoint()
def main(n_seeds: int = 30) -> None:
    import math
    import time

    t0 = time.perf_counter()
    print(f"Lancement de {n_seeds} répétitions indépendantes en parallèle sur Modal CPU...")
    all_runs = list(eval_one_seed.map(range(n_seeds)))

    def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
        p = k / max(1, n)
        denom = 1.0 + z * z / n
        center = (p + z * z / (2.0 * n)) / denom
        half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
        return 100.0 * p, 100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half)

    def summarize(suite_key: str, noises: list[str], has_sym: bool = False):
        print(f"\n================ {suite_key.upper()} ({n_seeds} SEEDS INDÉPENDANTS) ================")
        for nk in noises:
            for tag, label in [("si", "AVEC SI"), ("no", "SANS SI")]:
                r2s, nrmses, comps, syms = [], [], [], []
                for run in all_runs:
                    for row in run[suite_key][nk][tag]:
                        r2s.append(row[0])
                        nrmses.append(row[1])
                        comps.append(row[3])
                        if has_sym:
                            syms.append(row[4])
                n_tot = len(r2s)
                k99 = sum(v > 0.99 for v in r2s)
                p99, lo99, hi99 = wilson_ci(k99, n_tot)
                med_r2 = sorted(r2s)[n_tot // 2]
                med_nrmse = sorted(nrmses)[n_tot // 2]
                mean_comp = sum(comps) / max(1, n_tot)
                sym_str = ""
                if has_sym:
                    ks = sum(syms)
                    ps, los, his = wilson_ci(ks, n_tot)
                    sym_str = f" | SymMatch={ps:5.1f}% [{los:4.1f},{his:4.1f}]"
                print(f"  Noise {nk:3s} | {label:7s} | R2>0.99={p99:5.1f}% [{lo99:4.1f},{hi99:4.1f}] ({k99:3d}/{n_tot}) "
                      f"| MedR2={med_r2:7.4f} | MedNRMSE={med_nrmse:6.4f} | Comp={mean_comp:4.1f}{sym_str}")

    summarize("dev", ["0%", "1%", "2%", "5%", "10%", "15%", "20%"], has_sym=False)
    summarize("heldout", ["0%", "1%", "2%", "5%", "10%", "15%", "20%"], has_sym=True)
    summarize("comp", ["0%", "5%"], has_sym=False)
    print(f"\nTerminé en {time.perf_counter() - t0:.1f} s.")
