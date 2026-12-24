"""Frozen-code SI-Unit Ablation (15 dev equations) + Held-Out Unseen & Invented Laws (10 equations).

Does NOT modify dimensional_sr.py (frozen code: families, exponents, thresholds unchanged).
Runs on Modal CPU (~$0.001).
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = ROOT / "feynman_ode_bench"

app = modal.App("frozen-si-ablation-novel-laws")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy", "scipy")
    .add_local_dir(str(PKG_DIR), remote_path="/root/feynman_ode_bench")
)


@app.function(image=image, cpu=2.0, timeout=600)
def run_ablation_and_novel() -> dict:
    import time
    import numpy as np

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")

    from feynman_ode_bench.benchmark_problems import FeynmanProblem, get_feynman_problems
    from feynman_ode_bench.dimensional_sr import DimensionalSymbolicEngine

    t0 = time.perf_counter()
    ZERO_U = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def calc_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        if not np.all(np.isfinite(y_pred)):
            return -10.0
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2)) + 1e-12
        return 1.0 - ss_res / ss_tot

    def eval_suite(probs: list[FeynmanProblem], noises: list[float], seed_base: int) -> dict:
        out = {}
        for noise in noises:
            n_key = f"{int(noise * 100)}%"
            rng = np.random.default_rng(seed_base + int(noise * 1000))
            r2_si, r2_nosi = [], []
            per_eq = []
            for p in probs:
                d = len(p.var_names)
                X_tr = np.column_stack([rng.uniform(lo, hi, 320) for lo, hi in p.id_ranges])
                X_ood = np.column_stack([rng.uniform(lo, hi, 200) for lo, hi in p.ood_ranges])
                y_tr_clean = p.fn(X_tr)
                y_ood_clean = p.fn(X_ood)
                scale = float(np.std(y_tr_clean))
                y_tr = y_tr_clean + (rng.normal(0.0, noise * scale, len(y_tr_clean)) if noise > 0 else 0.0)

                # Frozen Dim-SR WITH SI units
                m_si = DimensionalSymbolicEngine(use_units=True).fit(X_tr, y_tr, p.var_names, p.var_units, p.out_unit)
                s_si = calc_r2(y_ood_clean, m_si.predict(X_ood))
                r2_si.append(s_si)

                # EXACT SAME frozen Dim-SR WITHOUT SI units (use_units=False ablation)
                m_no = DimensionalSymbolicEngine(use_units=False).fit(X_tr, y_tr, p.var_names, p.var_units, p.out_unit)
                s_no = calc_r2(y_ood_clean, m_no.predict(X_ood))
                r2_nosi.append(s_no)

                per_eq.append({
                    "pid": p.pid,
                    "r2_si": round(s_si, 4),
                    "r2_no_si": round(s_no, 4),
                    "expr_si": m_si.best_law.expr if m_si.best_law else "NONE",
                    "expr_no_si": m_no.best_law.expr if m_no.best_law else "NONE",
                })

            def agg(vals: list[float]) -> dict:
                arr = np.asarray(vals, dtype=np.float64)
                return {
                    "median_r2": round(float(np.median(arr)), 4),
                    "clipped_mean_r2": round(float(np.mean(np.maximum(-1.0, arr))), 4),
                    "gt_095": int(np.sum(arr > 0.95)),
                    "gt_099": int(np.sum(arr > 0.99)),
                    "n": len(vals),
                }

            out[n_key] = {"with_si": agg(r2_si), "without_si": agg(r2_nosi), "per_eq": per_eq}
        return out

    # ---------------- 1) Exact SI-Unit Ablation on 15 Dev Equations ----------------
    dev_probs = get_feynman_problems()
    dev_res = eval_suite(dev_probs, [0.0, 0.02, 0.05], seed_base=1000)

    # ---------------- 2) 10 Held-Out Unseen & Invented Laws (NEVER seen during dev) ----------------
    # Units: [m, kg, s, A, K, mol]
    U_M = (1, 0, 0, 0, 0, 0)
    U_KG = (0, 1, 0, 0, 0, 0)
    U_S = (0, 0, 1, 0, 0, 0)
    U_V = (1, 0, -1, 0, 0, 0)
    U_F = (1, 1, -2, 0, 0, 0)
    U_E = (2, 1, -2, 0, 0, 0)
    U_P = (2, 1, -3, 0, 0, 0)          # Power (W)
    U_I = (0, 1, -3, 0, 0, 0)          # Intensity (W/m^2)
    U_ETA = (-1, 1, -1, 0, 0, 0)       # Dynamic viscosity (Pa*s)
    U_K_SPR = (0, 1, -2, 0, 0, 0)      # Spring constant (N/m)
    U_VOLT = (2, 1, -3, -1, 0, 0)      # Volt
    U_OHM = (2, 1, -3, -2, 0, 0)       # Ohm
    U_FARAD = (-2, -1, 4, 2, 0, 0)     # Farad
    U_G = (3, -1, -2, 0, 0, 0)         # Gravitational constant

    novel_probs = [
        # 5 Unseen Physics Laws (not in F01..F15)
        FeynmanProblem(
            "U01_inverse_square_intensity",
            "I = P / (4*pi*r^2)",
            ["x0", "x1"],
            [U_P, U_M],
            U_I,
            [(10.0, 100.0), (1.0, 4.0)],
            [(100.0, 220.0), (4.0, 8.0)],
            lambda X: X[:, 0] / (4.0 * np.pi * X[:, 1] ** 2),
        ),
        FeynmanProblem(
            "U02_stokes_drag",
            "F = 6*pi*eta*r*v",
            ["x0", "x1", "x2"],
            [U_ETA, U_M, U_V],
            U_F,
            [(0.5, 2.0), (0.2, 1.0), (1.0, 5.0)],
            [(2.0, 4.0), (1.0, 2.0), (5.0, 10.0)],
            lambda X: 6.0 * np.pi * X[:, 0] * X[:, 1] * X[:, 2],
        ),
        FeynmanProblem(
            "U03_spring_kinetic_energy",
            "E = 0.5*k*x^2 + 0.5*m*v^2",
            ["x0", "x1", "x2", "x3"],
            [U_K_SPR, U_M, U_KG, U_V],
            U_E,
            [(2.0, 10.0), (0.5, 2.0), (1.0, 5.0), (1.0, 4.0)],
            [(10.0, 20.0), (2.0, 4.0), (5.0, 10.0), (4.0, 8.0)],
            lambda X: 0.5 * X[:, 0] * (X[:, 1] ** 2) + 0.5 * X[:, 2] * (X[:, 3] ** 2),
        ),
        FeynmanProblem(
            "U04_rc_discharge",
            "V = V0 * exp(-t / (R*C))",
            ["x0", "x1", "x2", "x3"],
            [U_VOLT, U_S, U_OHM, U_FARAD],
            U_VOLT,
            [(5.0, 15.0), (0.2, 2.0), (1.0, 4.0), (0.5, 2.0)],
            [(15.0, 30.0), (2.0, 4.0), (4.0, 8.0), (2.0, 4.0)],
            lambda X: X[:, 0] * np.exp(-X[:, 1] / (X[:, 2] * X[:, 3])),
        ),
        FeynmanProblem(
            "U05_escape_velocity",
            "v = sqrt(2*G*M / r)",
            ["x0", "x1", "x2"],
            [U_G, U_KG, U_M],
            U_V,
            [(1.0, 5.0), (2.0, 10.0), (1.0, 4.0)],
            [(5.0, 10.0), (10.0, 20.0), (4.0, 8.0)],
            lambda X: np.sqrt(2.0 * X[:, 0] * X[:, 1] / X[:, 2]),
        ),
        # 5 Invented Synthetic Laws (guaranteed zero LLM memorization!)
        FeynmanProblem(
            "INV01_linear_combo",
            "y = 3.17*(x0*x1/x2) + 0.84*x3",
            ["x0", "x1", "x2", "x3"],
            [U_F, U_M, U_S, U_P],
            U_P,
            [(2.0, 8.0), (1.0, 4.0), (1.0, 3.0), (5.0, 20.0)],
            [(8.0, 16.0), (4.0, 8.0), (3.0, 6.0), (20.0, 40.0)],
            lambda X: 3.17 * (X[:, 0] * X[:, 1] / X[:, 2]) + 0.84 * X[:, 3],
        ),
        FeynmanProblem(
            "INV02_scaled_exp",
            "y = 1.63*x0*exp(-2.41*x1/x2)",
            ["x0", "x1", "x2"],
            [U_E, U_M, U_M],
            U_E,
            [(5.0, 20.0), (0.5, 2.0), (1.5, 4.0)],
            [(20.0, 45.0), (2.0, 4.0), (4.0, 8.0)],
            lambda X: 1.63 * X[:, 0] * np.exp(-2.41 * X[:, 1] / X[:, 2]),
        ),
        FeynmanProblem(
            "INV03_weighted_rational",
            "y = 4.25*x0*x1 / (x2 + 1.85*x1)",
            ["x0", "x1", "x2"],
            [U_F, U_M, U_M],
            U_F,
            [(2.0, 10.0), (1.0, 5.0), (1.0, 6.0)],
            [(10.0, 25.0), (5.0, 12.0), (6.0, 15.0)],
            lambda X: 4.25 * X[:, 0] * X[:, 1] / (X[:, 2] + 1.85 * X[:, 1]),
        ),
        FeynmanProblem(
            "INV04_weighted_quadrature",
            "y = 0.73*sqrt(x0^2 + (2.15*x1)^2)",
            ["x0", "x1"],
            [U_V, U_V],
            U_V,
            [(1.0, 8.0), (1.0, 6.0)],
            [(8.0, 18.0), (6.0, 14.0)],
            lambda X: 0.73 * np.sqrt(X[:, 0] ** 2 + (2.15 * X[:, 1]) ** 2),
        ),
        FeynmanProblem(
            "INV05_mixed_hard",
            "y = 2.91*x0/(1 + 0.64*x1/x2) + 0.55*x0*(x1/x2)",
            ["x0", "x1", "x2"],
            [U_P, U_S, U_S],
            U_P,
            [(3.0, 12.0), (0.5, 3.0), (1.0, 4.0)],
            [(12.0, 28.0), (3.0, 7.0), (4.0, 9.0)],
            lambda X: 2.91 * X[:, 0] / (1.0 + 0.64 * X[:, 1] / X[:, 2]) + 0.55 * X[:, 0] * (X[:, 1] / X[:, 2]),
        ),
    ]
    novel_res = eval_suite(novel_probs, [0.0, 0.05], seed_base=9000)

    print(f"\n=== 1. ABLATION EXACTE DES UNITÉS SI (CODE GELÉ, 15 ÉQUATIONS DEV) ({time.perf_counter()-t0:.1f}s) ===")
    for nk, d in dev_res.items():
        w, wo = d["with_si"], d["without_si"]
        print(f"  Noise {nk:3s} | AVEC SI : med={w['median_r2']:.4f}, >0.95={w['gt_095']}/15, >0.99={w['gt_099']}/15"
              f" || SANS SI : med={wo['median_r2']:.4f}, >0.95={wo['gt_095']}/15, >0.99={wo['gt_099']}/15")

    print(f"\n=== 2. TEST SUR 10 ÉQUATIONS JAMAIS UTILISÉES (5 PHYSIQUE + 5 INVENTÉES, CODE GELÉ) ===")
    for nk, d in novel_res.items():
        w, wo = d["with_si"], d["without_si"]
        print(f"  Noise {nk:3s} | AVEC SI : med={w['median_r2']:.4f}, >0.95={w['gt_095']}/10, >0.99={w['gt_099']}/10"
              f" || SANS SI : med={wo['median_r2']:.4f}, >0.95={wo['gt_095']}/10, >0.99={wo['gt_099']}/10")
        for row in d["per_eq"]:
            print(f"    {row['pid']:28s} | SI={row['r2_si']:7.4f} ({row['expr_si'][:42]}) | NoSI={row['r2_no_si']:7.4f}")

    return {"dev_ablation": dev_res, "novel_laws": novel_res, "elapsed_s": round(time.perf_counter() - t0, 1)}


@app.local_entrypoint()
def main() -> None:
    run_ablation_and_novel.remote()
