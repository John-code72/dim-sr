"""Blind Dimensional Symbolic Discovery & SINDy-ODE Engine (zero hardcoded formulas)."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .benchmark_problems import UnitVec, integrate_ode_rk4


def _unit_comb(units: list[UnitVec], exps: tuple[float, ...]) -> tuple[float, ...]:
    out = [0.0] * 6
    for u, e in zip(units, exps):
        if e != 0.0:
            for k in range(6):
                out[k] += u[k] * e
    return tuple(round(v, 6) for v in out)


def _format_monomial(var_names: list[str], exps: tuple[float, ...]) -> str:
    num_parts, den_parts = [], []
    for name, e in zip(var_names, exps):
        if abs(e) < 1e-9:
            continue
        ae = abs(e)
        if abs(ae - 1.0) < 1e-9:
            s = name
        elif abs(ae - round(ae)) < 1e-9:
            s = f"{name}^{int(round(ae))}"
        else:
            s = f"{name}^{ae:g}"
        if e > 0:
            num_parts.append(s)
        else:
            den_parts.append(s)
    num = "*".join(num_parts) if num_parts else "1"
    if not den_parts:
        return num
    den = "*".join(den_parts) if len(den_parts) == 1 else f"({'*'.join(den_parts)})"
    return f"({num}/{den})"


@dataclass
class CandidateLaw:
    expr: str
    complexity: int
    val_mse: float
    bic: float
    predict_fn: Callable[[np.ndarray], np.ndarray]


def enumerate_dimensional_bases(
    var_names: list[str],
    var_units: list[UnitVec],
    out_unit: UnitVec,
) -> tuple[list[tuple[str, tuple[float, ...], int]], list[tuple[str, tuple[float, ...], int]]]:
    """Enumerate dimensionally-valid target monomials (Basis_Y) and dimensionless groups (Basis_Pi)."""
    d = len(var_names)
    target_u = tuple(float(v) for v in out_unit)
    zero_u = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    basis_y: list[tuple[str, tuple[float, ...], int]] = []
    basis_pi: list[tuple[str, tuple[float, ...], int]] = []
    seen_exps: set[tuple[float, ...]] = set()

    # Pass 1: Integer exponents up to L1 <= 5 (covers multi-variable laws like G*m1*m2/r^2 and v0^2/(mu*g))
    int_alphabet = (-2.0, -1.0, 0.0, 1.0, 2.0)
    for exps in itertools.product(int_alphabet, repeat=d):
        l1 = sum(abs(e) for e in exps)
        if l1 == 0.0 or l1 > 5.0:
            continue
        seen_exps.add(exps)
        comp = sum(1 + (1 if abs(e) > 1.5 else 0) for e in exps if abs(e) > 1e-9)
        u = _unit_comb(var_units, exps)
        if all(abs(u[k] - target_u[k]) < 1e-5 for k in range(6)):
            basis_y.append((_format_monomial(var_names, exps), exps, comp))
        elif all(abs(u[k] - zero_u[k]) < 1e-5 for k in range(6)):
            first_nz = next(e for e in exps if abs(e) > 1e-9)
            if first_nz > 0:
                basis_pi.append((_format_monomial(var_names, exps), exps, comp))

    # Pass 2: Half-integer exponents for d <= 3 up to L1 <= 3.0 (covers Kepler r^1.5/(G*M)^0.5 and sqrt(I1*I2))
    if d <= 3:
        half_alphabet = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)
        for exps in itertools.product(half_alphabet, repeat=d):
            if exps in seen_exps:
                continue
            l1 = sum(abs(e) for e in exps)
            if l1 == 0.0 or l1 > 3.0:
                continue
            comp = sum((1 if abs(e - round(e)) < 1e-9 else 2) for e in exps if abs(e) > 1e-9)
            u = _unit_comb(var_units, exps)
            if all(abs(u[k] - target_u[k]) < 1e-5 for k in range(6)):
                basis_y.append((_format_monomial(var_names, exps), exps, comp))
            elif all(abs(u[k] - zero_u[k]) < 1e-5 for k in range(6)):
                first_nz = next(e for e in exps if abs(e) > 1e-9)
                if first_nz > 0:
                    basis_pi.append((_format_monomial(var_names, exps), exps, comp))

    basis_y.sort(key=lambda t: t[2])
    basis_pi.sort(key=lambda t: t[2])
    return basis_y[:36], basis_pi[:20]


def _eval_exps(X: np.ndarray, exps: tuple[float, ...]) -> np.ndarray:
    res = np.ones(len(X), dtype=np.float64)
    for j, e in enumerate(exps):
        if abs(e) < 1e-9:
            continue
        col = X[:, j].astype(np.float64)
        if abs(e - round(e)) > 1e-9:
            col = np.maximum(col, 1e-12)
        elif e < 0:
            col = np.where(np.abs(col) < 1e-8, 1e-8, col)
        res = res * (col ** e)
    return np.nan_to_num(res, nan=0.0, posinf=1e12, neginf=-1e12)


def _stlsq_sparse_fit(
    Phi: np.ndarray,
    y: np.ndarray,
    rel_tol: float = 0.04,
    ridge: float = 1e-6,
) -> np.ndarray:
    """Sequential Thresholded Least-Squares (SINDy) on column-normalized features."""
    norms = np.linalg.norm(Phi, axis=0)
    valid = norms > 1e-12
    Phi_n = np.zeros_like(Phi)
    Phi_n[:, valid] = Phi[:, valid] / norms[valid]

    d = Phi.shape[1]
    w_n = np.linalg.solve(Phi_n.T @ Phi_n + ridge * np.eye(d), Phi_n.T @ y)
    y_norm = max(float(np.linalg.norm(y)), 1e-12)

    for _ in range(5):
        # Prune terms contributing less than rel_tol of target energy
        active = valid & (np.abs(w_n) >= rel_tol * y_norm)
        if not np.any(active):
            best = int(np.argmax(np.abs(w_n)))
            active[best] = True
        w_n = np.zeros(d, dtype=np.float64)
        sub = Phi_n[:, active]
        w_sub = np.linalg.solve(sub.T @ sub + ridge * np.eye(sub.shape[1]), sub.T @ y)
        w_n[active] = w_sub

    w = np.zeros(d, dtype=np.float64)
    w[valid] = w_n[valid] / norms[valid]
    return w


def _nonlinear_gn_fit(
    fn_val_jac: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    p0: np.ndarray,
    y: np.ndarray,
    steps: int = 25,
) -> np.ndarray:
    """Damped Gauss-Newton / Levenberg-Marquardt optimizer with Huber weighting for noise robustness."""
    p = p0.astype(np.float64).copy()
    lam = 1e-3
    best_p = p.copy()
    f0, _ = fn_val_jac(p)
    if not np.all(np.isfinite(f0)):
        return p
    best_loss = float(np.mean((f0 - y) ** 2))

    y_scale = max(float(np.std(y)), 1e-6)
    delta_huber = 1.5 * y_scale

    for _ in range(steps):
        pred, jac = fn_val_jac(p)
        if not (np.all(np.isfinite(pred)) and np.all(np.isfinite(jac))):
            break
        res = pred - y
        abs_r = np.abs(res)
        # Huber IRLS weights reduce outlier/noise sensitivity
        weights = np.where(abs_r <= delta_huber, 1.0, delta_huber / np.maximum(abs_r, 1e-12))
        w_jac = jac * weights[:, None]
        w_res = res * weights

        H = w_jac.T @ jac + lam * np.eye(len(p))
        g = w_jac.T @ res
        try:
            dp = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            break
        p_new = p + dp
        pred_new, _ = fn_val_jac(p_new)
        if np.all(np.isfinite(pred_new)):
            loss_new = float(np.mean((pred_new - y) ** 2))
            if loss_new < best_loss:
                best_loss = loss_new
                best_p = p_new.copy()
                p = p_new
                lam = max(1e-7, lam * 0.5)
                if np.linalg.norm(dp) < 1e-7:
                    break
            else:
                lam *= 5.0
        else:
            lam *= 5.0
    return best_p


def _compute_bic(y_val: np.ndarray, y_pred: np.ndarray, n_params: int, complexity: int) -> tuple[float, float]:
    mse = float(np.mean((y_val - y_pred) ** 2))
    var_y = max(float(np.var(y_val)), 1e-12)
    n = len(y_val)
    # Normalized BIC with structural parsimony penalty
    rel_mse = max(mse / var_y, 1e-12)
    bic = n * np.log(rel_mse) + (2.0 * n_params + 0.75 * complexity) * np.log(max(n, 4))
    return mse, float(bic)


class DimensionalSymbolicEngine:
    """Blind symbolic discovery engine with optional SI unit constraints and JEPA guidance."""

    def __init__(self, use_units: bool = True, jepa_prior: dict[str, float] | None = None) -> None:
        self.use_units = use_units
        self.jepa_prior = jepa_prior or {}
        self.best_law: CandidateLaw | None = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        var_names: list[str],
        var_units: list[UnitVec],
        out_unit: UnitVec,
        y_denoised: np.ndarray | None = None,
    ) -> "DimensionalSymbolicEngine":
        n = len(X)
        rng = np.random.default_rng(0)
        perm = rng.permutation(n)
        n_tr = int(0.8 * n)
        tr_idx, val_idx = perm[:n_tr], perm[n_tr:]

        X_tr, y_tr_raw = X[tr_idx], y[tr_idx]
        # If JEPA provided denoised targets on training set, use them for parameter estimation,
        # while still validating BIC against held-out validation data
        y_tr = y_denoised[tr_idx] if y_denoised is not None else y_tr_raw
        X_val, y_val = X[val_idx], y[val_idx]

        if self.use_units:
            basis_y, basis_pi = enumerate_dimensional_bases(var_names, var_units, out_unit)
        else:
            # Unconstrained baseline: ignore SI units (treat all units as zero)
            zero_units = [(0, 0, 0, 0, 0, 0)] * len(var_names)
            basis_y, _ = enumerate_dimensional_bases(var_names, zero_units, (0, 0, 0, 0, 0, 0))
            basis_pi = basis_y[:10]

        candidates: list[CandidateLaw] = []
        prior_bonus = self.jepa_prior  # e.g. {"rational": -4.0, "exp": -4.0, "trig": -4.0, "sqrt_quad": -4.0}

        # 1. Family A: Sparse Linear Combination over Basis_Y (+ trig modulations B_i * cos(pi_j))
        lin_terms: list[tuple[str, Callable[[np.ndarray], np.ndarray], int]] = []
        for b_str, b_exp, b_comp in basis_y:
            lin_terms.append((b_str, lambda Z, e=b_exp: _eval_exps(Z, e), b_comp))
            for pi_str, pi_exp, pi_comp in basis_pi[:4]:
                pi_tr = _eval_exps(X_tr, pi_exp)
                if np.max(np.abs(pi_tr)) <= 12.0:
                    lin_terms.append(
                        (
                            f"{b_str}*cos({pi_str})",
                            lambda Z, be=b_exp, pe=pi_exp: _eval_exps(Z, be) * np.cos(_eval_exps(Z, pe)),
                            b_comp + pi_comp + 2,
                        )
                    )

        if lin_terms:
            Phi_tr = np.column_stack([fn(X_tr) for _, fn, _ in lin_terms])
            Phi_val = np.column_stack([fn(X_val) for _, fn, _ in lin_terms])
            for tol in (0.02, 0.06, 0.12):
                w = _stlsq_sparse_fit(Phi_tr, y_tr, rel_tol=tol)
                active_idx = [k for k, wk in enumerate(w) if abs(wk) > 1e-9]
                if not active_idx or len(active_idx) > 5:
                    continue
                # Refine active coefficients with Huber Gauss-Newton on y_tr
                sub_fns = [lin_terms[k][1] for k in active_idx]
                sub_Phi_tr = Phi_tr[:, active_idx]

                def _lin_vj(p: np.ndarray, M: np.ndarray = sub_Phi_tr) -> tuple[np.ndarray, np.ndarray]:
                    return M @ p, M

                w_ref = _nonlinear_gn_fit(_lin_vj, w[active_idx], y_tr, steps=15)
                pred_val = Phi_val[:, active_idx] @ w_ref
                comp = sum(lin_terms[k][2] for k in active_idx)
                mse, bic = _compute_bic(y_val, pred_val, len(active_idx), comp)
                if any("cos(" in lin_terms[k][0] for k in active_idx):
                    bic += prior_bonus.get("trig", 0.0)
                expr = " + ".join(f"{wk:.4g}*{lin_terms[k][0]}" for wk, k in zip(w_ref, active_idx))

                def _pred_lin(Z: np.ndarray, fns=sub_fns, weights=w_ref) -> np.ndarray:
                    return np.column_stack([f(Z) for f in fns]) @ weights

                candidates.append(CandidateLaw(expr, comp, mse, bic, _pred_lin))

        # 2. Family B: Quadrature Norm y = sqrt(c1 * B1^2 + c2 * B2^2)
        if np.all(y_tr >= 0) and len(basis_y) >= 2:
            top_b = basis_y[:8]
            Sq_tr = np.column_stack([_eval_exps(X_tr, e) ** 2 for _, e, _ in top_b])
            w_sq = _stlsq_sparse_fit(Sq_tr, y_tr ** 2, rel_tol=0.05)
            act = [k for k, wk in enumerate(w_sq) if wk > 1e-8]
            if 1 <= len(act) <= 3:
                M_tr = Sq_tr[:, act]

                def _quad_vj(p: np.ndarray, M: np.ndarray = M_tr) -> tuple[np.ndarray, np.ndarray]:
                    p_pos = np.maximum(p, 1e-12)
                    u = np.maximum(M @ p_pos, 1e-12)
                    f = np.sqrt(u)
                    jac = M / (2.0 * f[:, None])
                    return f, jac

                p_opt = np.maximum(_nonlinear_gn_fit(_quad_vj, w_sq[act], y_tr), 0.0)
                M_val = np.column_stack([_eval_exps(X_val, top_b[k][1]) ** 2 for k in act])
                pred_val = np.sqrt(np.maximum(0.0, M_val @ p_opt))
                comp = 2 + sum(top_b[k][2] for k in act)
                mse, bic = _compute_bic(y_val, pred_val, len(act), comp)
                bic += prior_bonus.get("sqrt_quad", 0.0)
                inner = " + ".join(f"{pk:.4g}*{top_b[k][0]}^2" for pk, k in zip(p_opt, act))
                exps_sel = [top_b[k][1] for k in act]

                def _pred_quad(Z: np.ndarray, es=exps_sel, weights=p_opt) -> np.ndarray:
                    M = np.column_stack([_eval_exps(Z, e) ** 2 for e in es])
                    return np.sqrt(np.maximum(0.0, M @ weights))

                candidates.append(CandidateLaw(f"sqrt({inner})", comp, mse, bic, _pred_quad))

        # 3. Family C: Rational Saturation / Doppler y = (c1 * B_i) / (1 + c2 * pi_j)
        for b_str, b_exp, b_comp in basis_y[:6]:
            b_tr = _eval_exps(X_tr, b_exp)
            b_val = _eval_exps(X_val, b_exp)
            for pi_str, pi_exp, pi_comp in basis_pi[:8]:
                pi_tr = _eval_exps(X_tr, pi_exp)
                pi_val = _eval_exps(X_val, pi_exp)
                # Quick algebraic initialization from y * (1 + c2*pi) = c1*B -> c1*B - c2*(y*pi) = y
                A_init = np.column_stack([b_tr, -y_tr * pi_tr])
                if not np.all(np.isfinite(A_init)):
                    continue
                try:
                    p_init = np.linalg.lstsq(A_init, y_tr, rcond=None)[0]
                except np.linalg.LinAlgError:
                    continue

                def _rat_vj(p: np.ndarray, bt=b_tr, pt=pi_tr) -> tuple[np.ndarray, np.ndarray]:
                    c1, c2 = p[0], p[1]
                    denom = 1.0 + c2 * pt
                    if np.any(np.abs(denom) < 1e-4):
                        return np.full_like(bt, np.nan), np.full((len(bt), 2), np.nan)
                    f = (c1 * bt) / denom
                    j1 = bt / denom
                    j2 = -(c1 * bt * pt) / (denom ** 2)
                    return f, np.column_stack([j1, j2])

                p_opt = _nonlinear_gn_fit(_rat_vj, p_init, y_tr)
                denom_v = 1.0 + p_opt[1] * pi_val
                if np.all(np.abs(denom_v) > 1e-3):
                    pred_val = (p_opt[0] * b_val) / denom_v
                    comp = b_comp + pi_comp + 2
                    mse, bic = _compute_bic(y_val, pred_val, 2, comp)
                    bic += prior_bonus.get("rational", 0.0)
                    c1, c2 = float(p_opt[0]), float(p_opt[1])

                    def _pred_rat(Z: np.ndarray, be=b_exp, pe=pi_exp, k1=c1, k2=c2) -> np.ndarray:
                        bz = _eval_exps(Z, be)
                        pz = _eval_exps(Z, pe)
                        d = np.where(np.abs(1.0 + k2 * pz) < 1e-4, 1e-4, 1.0 + k2 * pz)
                        return (k1 * bz) / d

                    candidates.append(CandidateLaw(f"({c1:.4g}*{b_str}) / (1 + {c2:.4g}*{pi_str})", comp, mse, bic, _pred_rat))

        # 4. Family D: Radical Relativistic Factor y = (c1 * B_i) / sqrt(1 + c2 * pi_j)
        for b_str, b_exp, b_comp in basis_y[:5]:
            b_tr = _eval_exps(X_tr, b_exp)
            b_val = _eval_exps(X_val, b_exp)
            for pi_str, pi_exp, pi_comp in basis_pi[:8]:
                pi_tr = _eval_exps(X_tr, pi_exp)
                pi_val = _eval_exps(X_val, pi_exp)
                # Init via (B / y)^2 = (1/c1^2) + (c2/c1^2)*pi
                ratio_sq = (b_tr / np.where(np.abs(y_tr) < 1e-8, 1e-8, y_tr)) ** 2
                q_init = np.linalg.lstsq(np.column_stack([np.ones_like(pi_tr), pi_tr]), ratio_sq, rcond=None)[0]
                if q_init[0] <= 1e-8:
                    continue
                c1_0 = float(np.sign(np.mean(y_tr * b_tr)) / np.sqrt(q_init[0]))
                c2_0 = float(q_init[1] / q_init[0])

                def _rad_vj(p: np.ndarray, bt=b_tr, pt=pi_tr) -> tuple[np.ndarray, np.ndarray]:
                    c1, c2 = p[0], p[1]
                    inside = 1.0 + c2 * pt
                    if np.any(inside <= 1e-4):
                        return np.full_like(bt, np.nan), np.full((len(bt), 2), np.nan)
                    sq = np.sqrt(inside)
                    f = (c1 * bt) / sq
                    j1 = bt / sq
                    j2 = -0.5 * (c1 * bt * pt) / (inside * sq)
                    return f, np.column_stack([j1, j2])

                p_opt = _nonlinear_gn_fit(_rad_vj, np.array([c1_0, c2_0]), y_tr)
                in_val = 1.0 + p_opt[1] * pi_val
                if np.all(in_val > 1e-3):
                    pred_val = (p_opt[0] * b_val) / np.sqrt(in_val)
                    comp = b_comp + pi_comp + 3
                    mse, bic = _compute_bic(y_val, pred_val, 2, comp)
                    bic += prior_bonus.get("sqrt_rat", 0.0)
                    c1, c2 = float(p_opt[0]), float(p_opt[1])

                    def _pred_rad(Z: np.ndarray, be=b_exp, pe=pi_exp, k1=c1, k2=c2) -> np.ndarray:
                        bz = _eval_exps(Z, be)
                        pz = _eval_exps(Z, pe)
                        ins = np.maximum(1e-4, 1.0 + k2 * pz)
                        return (k1 * bz) / np.sqrt(ins)

                    candidates.append(CandidateLaw(f"({c1:.4g}*{b_str}) / sqrt(1 + {c2:.4g}*{pi_str})", comp, mse, bic, _pred_rad))

        # 5. Family E: Exponential Factor y = c1 * B_i * exp(c2 * pi_j)
        if np.all(y_tr > 0):
            for b_str, b_exp, b_comp in basis_y[:5]:
                b_tr = _eval_exps(X_tr, b_exp)
                b_val = _eval_exps(X_val, b_exp)
                if np.any(b_tr <= 0):
                    continue
                for pi_str, pi_exp, pi_comp in basis_pi[:8]:
                    pi_tr = _eval_exps(X_tr, pi_exp)
                    pi_val = _eval_exps(X_val, pi_exp)
                    if np.max(np.abs(pi_tr)) > 25.0:
                        continue
                    lr = np.log(np.maximum(y_tr / b_tr, 1e-12))
                    q = np.linalg.lstsq(np.column_stack([np.ones_like(pi_tr), pi_tr]), lr, rcond=None)[0]
                    p_init = np.array([np.exp(np.clip(q[0], -20, 20)), np.clip(q[1], -10, 10)])

                    def _exp_vj(p: np.ndarray, bt=b_tr, pt=pi_tr) -> tuple[np.ndarray, np.ndarray]:
                        c1, c2 = p[0], p[1]
                        arg = np.clip(c2 * pt, -30.0, 30.0)
                        ex = np.exp(arg)
                        f = c1 * bt * ex
                        return f, np.column_stack([bt * ex, f * pt])

                    p_opt = _nonlinear_gn_fit(_exp_vj, p_init, y_tr)
                    pred_val = p_opt[0] * b_val * np.exp(np.clip(p_opt[1] * pi_val, -30.0, 30.0))
                    comp = b_comp + pi_comp + 2
                    mse, bic = _compute_bic(y_val, pred_val, 2, comp)
                    bic += prior_bonus.get("exp", 0.0)
                    c1, c2 = float(p_opt[0]), float(p_opt[1])

                    def _pred_exp(Z: np.ndarray, be=b_exp, pe=pi_exp, k1=c1, k2=c2) -> np.ndarray:
                        return k1 * _eval_exps(Z, be) * np.exp(np.clip(k2 * _eval_exps(Z, pe), -30.0, 30.0))

                    candidates.append(CandidateLaw(f"{c1:.4g}*{b_str}*exp({c2:.4g}*{pi_str})", comp, mse, bic, _pred_exp))

        if not candidates:
            mean_v = float(np.mean(y_tr))
            self.best_law = CandidateLaw(f"{mean_v:.4g}", 1, float(np.var(y_val)), 1e9, lambda Z: np.full(len(Z), mean_v))
        else:
            candidates.sort(key=lambda c: c.bic)
            self.best_law = candidates[0]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.best_law is not None
        return self.best_law.predict_fn(X)

    def describe(self) -> str:
        return self.best_law.expr if self.best_law is not None else "unfitted"


class SINDyODEDiscovery:
    """Blind ODE discovery dy/dt = f(y) from noisy trajectories + RK4 trajectory BIC selection."""

    def __init__(self) -> None:
        self.expr: str = "0"
        self.rhs_fn: Callable[[np.ndarray], np.ndarray] = lambda y: np.zeros_like(y)

    def fit(self, ts: np.ndarray, Y_trajs: np.ndarray, Y_denoised: np.ndarray | None = None) -> "SINDyODEDiscovery":
        """Fit ODE on trajectories Y_trajs (shape [N_traj, T]). Uses Y_denoised for derivative estimation if given."""
        Y_src = Y_denoised if Y_denoised is not None else Y_trajs
        dt = float(ts[1] - ts[0])

        # Central differences on interior points
        dY = (Y_src[:, 2:] - Y_src[:, :-2]) / (2.0 * dt)
        y_mid = Y_src[:, 1:-1].ravel()
        dy_flat = dY.ravel()

        n_tr = max(2, int(0.8 * len(Y_trajs)))
        Y_val = Y_trajs[n_tr:]
        y0_val = Y_src[n_tr:, 0]

        candidates: list[tuple[float, str, Callable[[np.ndarray], np.ndarray]]] = []

        # Candidate family 1: Sparse Polynomial ODE dy/dt = c0 + c1*y + c2*y^2
        Phi = np.column_stack([np.ones_like(y_mid), y_mid, y_mid ** 2])
        names = ["1", "y", "y^2"]
        for tol in (0.03, 0.08, 0.16):
            w = _stlsq_sparse_fit(Phi, dy_flat, rel_tol=tol)
            act = [k for k, wk in enumerate(w) if abs(wk) > 1e-8]
            if not act:
                continue
            w_c = w.copy()

            def _poly_rhs(y_arr: np.ndarray, wc=w_c) -> np.ndarray:
                return wc[0] + wc[1] * y_arr + wc[2] * (y_arr ** 2)

            sim_val = integrate_ode_rk4(_poly_rhs, y0_val, ts)
            _, bic = _compute_bic(Y_val.ravel(), sim_val.ravel(), len(act), sum(k + 1 for k in act))
            expr = " + ".join(f"{w_c[k]:.4g}*{names[k]}" for k in act)
            candidates.append((bic, expr, _poly_rhs))

        # Candidate family 2: Saturable Rational / Michaelis ODE dy/dt = (c1 * y) / (1 + c2 * y)
        A_rat = np.column_stack([y_mid, -dy_flat * y_mid])
        p_init = np.linalg.lstsq(A_rat, dy_flat, rcond=None)[0]
        p_init[1] = max(0.01, float(p_init[1]))

        def _rat_ode_vj(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            c1, c2 = p[0], max(1e-4, p[1])
            den = 1.0 + c2 * np.maximum(0.0, y_mid)
            f = (c1 * y_mid) / den
            return f, np.column_stack([y_mid / den, -(c1 * y_mid * np.maximum(0.0, y_mid)) / (den ** 2)])

        p_opt = _nonlinear_gn_fit(_rat_ode_vj, p_init, dy_flat)
        c1_r, c2_r = float(p_opt[0]), max(1e-4, float(p_opt[1]))

        def _rat_rhs(y_arr: np.ndarray, k1=c1_r, k2=c2_r) -> np.ndarray:
            return (k1 * y_arr) / (1.0 + k2 * np.maximum(0.0, y_arr))

        sim_val_r = integrate_ode_rk4(_rat_rhs, y0_val, ts)
        _, bic_r = _compute_bic(Y_val.ravel(), sim_val_r.ravel(), 2, 4)
        candidates.append((bic_r, f"({c1_r:.4g}*y) / (1 + {c2_r:.4g}*y)", _rat_rhs))

        candidates.sort(key=lambda t: t[0])
        _, self.expr, self.rhs_fn = candidates[0]
        return self

    def rollout(self, y0: np.ndarray, ts: np.ndarray) -> np.ndarray:
        return integrate_ode_rk4(self.rhs_fn, y0, ts)
