#!/usr/bin/env python3
"""Local CPU reproduction of the frozen-code Dim-SR SI-unit ablation (no cloud required)."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from feynman_ode_bench.benchmark_problems import FeynmanProblem, get_feynman_problems
from feynman_ode_bench.dimensional_sr import DimensionalSymbolicEngine


def build_heldout() -> list[FeynmanProblem]:
    U_M, U_KG, U_S = (1, 0, 0, 0, 0, 0), (0, 1, 0, 0, 0, 0), (0, 0, 1, 0, 0, 0)
    U_V, U_F, U_E = (1, 0, -1, 0, 0, 0), (1, 1, -2, 0, 0, 0), (2, 1, -2, 0, 0, 0)
    U_P, U_I, U_ETA = (2, 1, -3, 0, 0, 0), (0, 1, -3, 0, 0, 0), (-1, 1, -1, 0, 0, 0)
    U_K_SPR, U_VOLT, U_OHM = (0, 1, -2, 0, 0, 0), (2, 1, -3, -1, 0, 0), (2, 1, -3, -2, 0, 0)
    U_FARAD, U_G = (-2, -1, 4, 2, 0, 0), (3, -1, -2, 0, 0, 0)

    return [
        FeynmanProblem("U01_inv_sq", "P/(4*pi*r^2)", ["x0", "x1"], [U_P, U_M], U_I,
                       [(10, 100), (1, 4)], [(100, 220), (4, 8)], lambda X: X[:, 0] / (4 * np.pi * X[:, 1] ** 2)),
        FeynmanProblem("U02_stokes", "6*pi*eta*r*v", ["x0", "x1", "x2"], [U_ETA, U_M, U_V], U_F,
                       [(0.5, 2), (0.2, 1), (1, 5)], [(2, 4), (1, 2), (5, 10)], lambda X: 6 * np.pi * X[:, 0] * X[:, 1] * X[:, 2]),
        FeynmanProblem("U03_spring_ke", "0.5*k*x^2+0.5*m*v^2", ["x0", "x1", "x2", "x3"], [U_K_SPR, U_M, U_KG, U_V], U_E,
                       [(2, 10), (0.5, 2), (1, 5), (1, 4)], [(10, 20), (2, 4), (5, 10), (4, 8)],
                       lambda X: 0.5 * X[:, 0] * X[:, 1] ** 2 + 0.5 * X[:, 2] * X[:, 3] ** 2),
        FeynmanProblem("U04_rc_disch", "V0*exp(-t/(RC))", ["x0", "x1", "x2", "x3"], [U_VOLT, U_S, U_OHM, U_FARAD], U_VOLT,
                       [(5, 15), (0.2, 2), (1, 4), (0.5, 2)], [(15, 30), (2, 4), (4, 8), (2, 4)],
                       lambda X: X[:, 0] * np.exp(-X[:, 1] / (X[:, 2] * X[:, 3]))),
        FeynmanProblem("U05_escape_v", "sqrt(2GM/r)", ["x0", "x1", "x2"], [U_G, U_KG, U_M], U_V,
                       [(1, 5), (2, 10), (1, 4)], [(5, 10), (10, 20), (4, 8)],
                       lambda X: np.sqrt(2 * X[:, 0] * X[:, 1] / X[:, 2])),
        FeynmanProblem("INV01_lin", "3.17*x0*x1/x2+0.84*x3", ["x0", "x1", "x2", "x3"], [U_F, U_M, U_S, U_P], U_P,
                       [(2, 8), (1, 4), (1, 3), (5, 20)], [(8, 16), (4, 8), (3, 6), (20, 40)],
                       lambda X: 3.17 * X[:, 0] * X[:, 1] / X[:, 2] + 0.84 * X[:, 3]),
        FeynmanProblem("INV02_exp", "1.63*x0*exp(-2.41*x1/x2)", ["x0", "x1", "x2"], [U_E, U_M, U_M], U_E,
                       [(5, 20), (0.5, 2), (1.5, 4)], [(20, 45), (2, 4), (4, 8)],
                       lambda X: 1.63 * X[:, 0] * np.exp(-2.41 * X[:, 1] / X[:, 2])),
        FeynmanProblem("INV03_rat", "4.25*x0*x1/(x2+1.85*x1)", ["x0", "x1", "x2"], [U_F, U_M, U_M], U_F,
                       [(2, 10), (1, 5), (1, 6)], [(10, 25), (5, 12), (6, 15)],
                       lambda X: 4.25 * X[:, 0] * X[:, 1] / (X[:, 2] + 1.85 * X[:, 1])),
        FeynmanProblem("INV04_quad", "0.73*sqrt(x0^2+(2.15*x1)^2)", ["x0", "x1"], [U_V, U_V], U_V,
                       [(1, 8), (1, 6)], [(8, 18), (6, 14)],
                       lambda X: 0.73 * np.sqrt(X[:, 0] ** 2 + (2.15 * X[:, 1]) ** 2)),
        FeynmanProblem("INV05_mix", "2.91*x0/(1+0.64*x1/x2)+0.55*x0*x1/x2", ["x0", "x1", "x2"], [U_P, U_S, U_S], U_P,
                       [(3, 12), (0.5, 3), (1, 4)], [(12, 28), (3, 7), (4, 9)],
                       lambda X: 2.91 * X[:, 0] / (1 + 0.64 * X[:, 1] / X[:, 2]) + 0.55 * X[:, 0] * X[:, 1] / X[:, 2]),
    ]


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    p = k / max(1, n)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return 100.0 * p, 100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half)


def calc_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if not np.all(np.isfinite(y_pred)):
        return -10.0
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / (np.sum((y_true - np.mean(y_true)) ** 2) + 1e-12))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=1, help="Number of independent random seeds")
    parser.add_argument("--noise", type=float, default=0.05, help="Gaussian noise level (default: 0.05)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    suites = {"DEV (15 AI Feynman)": get_feynman_problems(), "HELDOUT (10 Unseen/Synthetic)": build_heldout()}
    for name, probs in suites.items():
        r2_si, r2_no = [], []
        for s in range(args.seeds):
            rng = np.random.default_rng(10000 + s * 97)
            for p in probs:
                X_tr = np.column_stack([rng.uniform(lo, hi, 320) for lo, hi in p.id_ranges])
                X_ood = np.column_stack([rng.uniform(lo, hi, 200) for lo, hi in p.ood_ranges])
                y_tr_c, y_ood_c = p.fn(X_tr), p.fn(X_ood)
                y_tr = y_tr_c + (rng.normal(0.0, args.noise * float(np.std(y_tr_c)), len(y_tr_c)) if args.noise > 0 else 0.0)
                m_si = DimensionalSymbolicEngine(use_units=True).fit(X_tr, y_tr, p.var_names, p.var_units, p.out_unit)
                m_no = DimensionalSymbolicEngine(use_units=False).fit(X_tr, y_tr, p.var_names, p.var_units, p.out_unit)
                r2_si.append(calc_r2(y_ood_c, m_si.predict(X_ood)))
                r2_no.append(calc_r2(y_ood_c, m_no.predict(X_ood)))
        k_si, k_no, n = sum(v > 0.99 for v in r2_si), sum(v > 0.99 for v in r2_no), len(r2_si)
        psi, losi, hisi = wilson_ci(k_si, n)
        pno, lono, hino = wilson_ci(k_no, n)
        print(f"{name} | noise={int(args.noise*100)}% | seeds={args.seeds}")
        print(f"  With SI    : R2>0.99 = {psi:5.1f}% [{losi:4.1f}, {hisi:4.1f}] ({k_si}/{n}) | median R2 = {np.median(r2_si):.4f}")
        print(f"  Without SI : R2>0.99 = {pno:5.1f}% [{lono:4.1f}, {hino:4.1f}] ({k_no}/{n}) | median R2 = {np.median(r2_no):.4f}")
    print(f"Done in {time.perf_counter() - t0:.1f} s.")


if __name__ == "__main__":
    main()
