"""20-problem blind benchmark: 15 AI Feynman equations (with SI units) + 5 ODEBench dynamical systems."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

# 6-dim SI unit vector: [m, kg, s, A, K, mol]
UnitVec = tuple[int, int, int, int, int, int]


@dataclass(frozen=True)
class FeynmanProblem:
    pid: str
    title: str
    var_names: list[str]
    var_units: list[UnitVec]
    out_unit: UnitVec
    id_ranges: list[tuple[float, float]]
    ood_ranges: list[tuple[float, float]]
    fn: Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class ODEProblem:
    pid: str
    title: str
    id_y0_range: tuple[float, float]
    ood_y0_range: tuple[float, float]
    t_train_max: float
    t_ood_max: float
    dt: float
    rhs: Callable[[np.ndarray], np.ndarray]


def get_feynman_problems() -> list[FeynmanProblem]:
    return [
        FeynmanProblem(
            pid="F01_kinetic_energy",
            title="Kinetic Energy: E = 0.5 * m * v^2",
            var_names=["m", "v"],
            var_units=[(0, 1, 0, 0, 0, 0), (1, 0, -1, 0, 0, 0)],
            out_unit=(2, 1, -2, 0, 0, 0),
            id_ranges=[(1.0, 10.0), (1.0, 15.0)],
            ood_ranges=[(12.0, 25.0), (16.0, 35.0)],
            fn=lambda X: 0.5 * X[:, 0] * (X[:, 1] ** 2),
        ),
        FeynmanProblem(
            pid="F02_gravity_newton",
            title="Newton Gravitation: F = G * m1 * m2 / r^2",
            var_names=["G", "m1", "m2", "r"],
            var_units=[(3, -1, -2, 0, 0, 0), (0, 1, 0, 0, 0, 0), (0, 1, 0, 0, 0, 0), (1, 0, 0, 0, 0, 0)],
            out_unit=(1, 1, -2, 0, 0, 0),
            id_ranges=[(1.0, 3.0), (2.0, 10.0), (2.0, 10.0), (1.0, 6.0)],
            ood_ranges=[(1.0, 3.0), (12.0, 25.0), (12.0, 25.0), (7.0, 15.0)],
            fn=lambda X: X[:, 0] * X[:, 1] * X[:, 2] / (X[:, 3] ** 2),
        ),
        FeynmanProblem(
            pid="F03_mechanical_energy",
            title="Total Mechanical Energy: E = 0.5 * m * v^2 + m * g * h",
            var_names=["m", "v", "g", "h"],
            var_units=[(0, 1, 0, 0, 0, 0), (1, 0, -1, 0, 0, 0), (1, 0, -2, 0, 0, 0), (1, 0, 0, 0, 0, 0)],
            out_unit=(2, 1, -2, 0, 0, 0),
            id_ranges=[(1.0, 8.0), (2.0, 12.0), (5.0, 12.0), (1.0, 15.0)],
            ood_ranges=[(10.0, 20.0), (14.0, 28.0), (5.0, 12.0), (18.0, 35.0)],
            fn=lambda X: 0.5 * X[:, 0] * (X[:, 1] ** 2) + X[:, 0] * X[:, 2] * X[:, 3],
        ),
        FeynmanProblem(
            pid="F04_lorentz_dilation",
            title="Lorentz Time Dilation: t = t0 / sqrt(1 - v^2 / c^2)",
            var_names=["t0", "v", "c"],
            var_units=[(0, 0, 1, 0, 0, 0), (1, 0, -1, 0, 0, 0), (1, 0, -1, 0, 0, 0)],
            out_unit=(0, 0, 1, 0, 0, 0),
            id_ranges=[(1.0, 10.0), (0.5, 5.5), (10.0, 15.0)],
            ood_ranges=[(12.0, 25.0), (6.5, 8.5), (10.0, 15.0)],
            fn=lambda X: X[:, 0] / np.sqrt(1.0 - (X[:, 1] / X[:, 2]) ** 2),
        ),
        FeynmanProblem(
            pid="F05_relativistic_energy",
            title="Relativistic Energy: E = sqrt((p*c)^2 + (m*c^2)^2)",
            var_names=["p", "m", "c"],
            var_units=[(1, 1, -1, 0, 0, 0), (0, 1, 0, 0, 0, 0), (1, 0, -1, 0, 0, 0)],
            out_unit=(2, 1, -2, 0, 0, 0),
            id_ranges=[(1.0, 10.0), (0.5, 5.0), (2.0, 6.0)],
            ood_ranges=[(12.0, 25.0), (6.0, 12.0), (2.0, 6.0)],
            fn=lambda X: np.sqrt((X[:, 0] * X[:, 2]) ** 2 + (X[:, 1] * (X[:, 2] ** 2)) ** 2),
        ),
        FeynmanProblem(
            pid="F06_ideal_gas",
            title="Ideal Gas Law: P = n * R * T / V",
            var_names=["n", "R", "T", "V"],
            var_units=[(0, 0, 0, 0, 0, 1), (2, 1, -2, 0, -1, -1), (0, 0, 0, 0, 1, 0), (3, 0, 0, 0, 0, 0)],
            out_unit=(-1, 1, -2, 0, 0, 0),
            id_ranges=[(0.5, 5.0), (7.5, 9.0), (200.0, 450.0), (0.5, 4.0)],
            ood_ranges=[(6.0, 12.0), (7.5, 9.0), (480.0, 800.0), (0.5, 4.0)],
            fn=lambda X: X[:, 0] * X[:, 1] * X[:, 2] / X[:, 3],
        ),
        FeynmanProblem(
            pid="F07_boltzmann_factor",
            title="Boltzmann Density: n = n0 * exp(-E_pot / E_th)",
            var_names=["n0", "E_pot", "E_th"],
            var_units=[(-3, 0, 0, 0, 0, 0), (2, 1, -2, 0, 0, 0), (2, 1, -2, 0, 0, 0)],
            out_unit=(-3, 0, 0, 0, 0, 0),
            id_ranges=[(2.0, 20.0), (0.5, 6.0), (3.0, 10.0)],
            ood_ranges=[(25.0, 60.0), (7.0, 14.0), (4.0, 10.0)],
            fn=lambda X: X[:, 0] * np.exp(-X[:, 1] / X[:, 2]),
        ),
        FeynmanProblem(
            pid="F08_acoustic_doppler",
            title="Acoustic Doppler Shift: f = f0 / (1 - v_s / c_s)",
            var_names=["f0", "v_s", "c_s"],
            var_units=[(0, 0, -1, 0, 0, 0), (1, 0, -1, 0, 0, 0), (1, 0, -1, 0, 0, 0)],
            out_unit=(0, 0, -1, 0, 0, 0),
            id_ranges=[(100.0, 500.0), (5.0, 120.0), (300.0, 360.0)],
            ood_ranges=[(550.0, 900.0), (140.0, 230.0), (300.0, 360.0)],
            fn=lambda X: X[:, 0] / (1.0 - X[:, 1] / X[:, 2]),
        ),
        FeynmanProblem(
            pid="F09_parallel_resistors",
            title="Parallel Resistors: R_eq = (R1 * R2) / (R1 + R2)",
            var_names=["R1", "R2"],
            var_units=[(2, 1, -3, -2, 0, 0), (2, 1, -3, -2, 0, 0)],
            out_unit=(2, 1, -3, -2, 0, 0),
            id_ranges=[(2.0, 30.0), (2.0, 30.0)],
            ood_ranges=[(40.0, 120.0), (40.0, 120.0)],
            fn=lambda X: (X[:, 0] * X[:, 1]) / (X[:, 0] + X[:, 1]),
        ),
        FeynmanProblem(
            pid="F10_michaelis_menten",
            title="Michaelis-Menten Kinetics: v = Vmax * S / (Km + S)",
            var_names=["Vmax", "S", "Km"],
            var_units=[(0, 0, -1, 0, 0, 1), (-3, 0, 0, 0, 0, 1), (-3, 0, 0, 0, 0, 1)],
            out_unit=(0, 0, -1, 0, 0, 1),
            id_ranges=[(5.0, 25.0), (0.5, 15.0), (2.0, 12.0)],
            ood_ranges=[(30.0, 60.0), (20.0, 60.0), (2.0, 12.0)],
            fn=lambda X: (X[:, 0] * X[:, 1]) / (X[:, 2] + X[:, 1]),
        ),
        FeynmanProblem(
            pid="F11_braking_with_latency",
            title="Braking Stopping Distance: d = v0 * tau + v0^2 / (2 * mu * g)",
            var_names=["v0", "tau", "mu", "g"],
            var_units=[(1, 0, -1, 0, 0, 0), (0, 0, 1, 0, 0, 0), (0, 0, 0, 0, 0, 0), (1, 0, -2, 0, 0, 0)],
            out_unit=(1, 0, 0, 0, 0, 0),
            id_ranges=[(5.0, 25.0), (0.2, 0.8), (0.35, 0.90), (8.0, 11.0)],
            ood_ranges=[(28.0, 45.0), (0.2, 0.8), (0.15, 0.35), (8.0, 11.0)],
            fn=lambda X: X[:, 0] * X[:, 1] + (X[:, 0] ** 2) / (2.0 * X[:, 2] * X[:, 3]),
        ),
        FeynmanProblem(
            pid="F12_bernoulli_pressure",
            title="Bernoulli Total Pressure: P = P0 + 0.5 * rho * v^2 + rho * g * h",
            var_names=["P0", "rho", "v", "g", "h"],
            var_units=[(-1, 1, -2, 0, 0, 0), (-3, 1, 0, 0, 0, 0), (1, 0, -1, 0, 0, 0), (1, 0, -2, 0, 0, 0), (1, 0, 0, 0, 0, 0)],
            out_unit=(-1, 1, -2, 0, 0, 0),
            id_ranges=[(80.0, 120.0), (1.0, 5.0), (2.0, 10.0), (8.0, 11.0), (1.0, 10.0)],
            ood_ranges=[(130.0, 200.0), (5.0, 10.0), (12.0, 22.0), (8.0, 11.0), (12.0, 25.0)],
            fn=lambda X: X[:, 0] + 0.5 * X[:, 1] * (X[:, 2] ** 2) + X[:, 1] * X[:, 3] * X[:, 4],
        ),
        FeynmanProblem(
            pid="F13_kepler_period",
            title="Kepler Orbital Period: T = 2 * pi * sqrt(r^3 / (G * M))",
            var_names=["r", "G", "M"],
            var_units=[(1, 0, 0, 0, 0, 0), (3, -1, -2, 0, 0, 0), (0, 1, 0, 0, 0, 0)],
            out_unit=(0, 0, 1, 0, 0, 0),
            id_ranges=[(2.0, 10.0), (1.0, 3.0), (5.0, 25.0)],
            ood_ranges=[(12.0, 25.0), (1.0, 3.0), (30.0, 60.0)],
            fn=lambda X: 2.0 * np.pi * np.sqrt((X[:, 0] ** 3) / (X[:, 1] * X[:, 2])),
        ),
        FeynmanProblem(
            pid="F14_rl_impedance",
            title="AC RL Circuit Impedance: Z = sqrt(R^2 + (omega * L)^2)",
            var_names=["R", "omega", "L"],
            var_units=[(2, 1, -3, -2, 0, 0), (0, 0, -1, 0, 0, 0), (2, 1, -2, -2, 0, 0)],
            out_unit=(2, 1, -3, -2, 0, 0),
            id_ranges=[(2.0, 25.0), (5.0, 30.0), (0.2, 2.0)],
            ood_ranges=[(30.0, 70.0), (35.0, 80.0), (1.0, 3.0)],
            fn=lambda X: np.sqrt(X[:, 0] ** 2 + (X[:, 1] * X[:, 2]) ** 2),
        ),
        FeynmanProblem(
            pid="F15_wave_interference",
            title="Coherent Wave Interference: I = I1 + I2 + 2 * sqrt(I1 * I2) * cos(theta)",
            var_names=["I1", "I2", "theta"],
            var_units=[(0, 1, -3, 0, 0, 0), (0, 1, -3, 0, 0, 0), (0, 0, 0, 0, 0, 0)],
            out_unit=(0, 1, -3, 0, 0, 0),
            id_ranges=[(1.0, 12.0), (1.0, 12.0), (0.0, 3.14)],
            ood_ranges=[(15.0, 35.0), (15.0, 35.0), (0.0, 3.14)],
            fn=lambda X: X[:, 0] + X[:, 1] + 2.0 * np.sqrt(X[:, 0] * X[:, 1]) * np.cos(X[:, 2]),
        ),
    ]


def get_ode_problems() -> list[ODEProblem]:
    return [
        ODEProblem(
            pid="ODE1_chemical_decay",
            title="1st-Order Chemical Decay: dy/dt = -0.45 * y",
            id_y0_range=(1.0, 6.0),
            ood_y0_range=(8.0, 16.0),
            t_train_max=4.0,
            t_ood_max=8.0,
            dt=0.08,
            rhs=lambda y: -0.45 * y,
        ),
        ODEProblem(
            pid="ODE2_homeostasis_relaxation",
            title="Organ Homeostasis / Newton Cooling: dy/dt = 1.8 - 0.36 * y",
            id_y0_range=(0.5, 9.0),
            ood_y0_range=(12.0, 22.0),
            t_train_max=5.0,
            t_ood_max=10.0,
            dt=0.10,
            rhs=lambda y: 1.8 - 0.36 * y,
        ),
        ODEProblem(
            pid="ODE3_logistic_tissue",
            title="Logistic Tissue Growth: dy/dt = 0.8 * y - 0.08 * y^2",
            id_y0_range=(0.5, 7.0),
            ood_y0_range=(0.15, 0.45),
            t_train_max=5.0,
            t_ood_max=10.0,
            dt=0.10,
            rhs=lambda y: 0.8 * y - 0.08 * (y ** 2),
        ),
        ODEProblem(
            pid="ODE4_quadratic_drag",
            title="Quadratic Drag Deceleration: dv/dt = -0.5 - 0.06 * v^2",
            id_y0_range=(2.0, 10.0),
            ood_y0_range=(12.0, 22.0),
            t_train_max=2.4,
            t_ood_max=4.0,
            dt=0.05,
            rhs=lambda y: np.where(y > 0.0, -0.5 - 0.06 * (y ** 2), 0.0),
        ),
        ODEProblem(
            pid="ODE5_michaelis_clearance",
            title="Saturable Enzymatic Clearance: dy/dt = -1.5 * y / (1.0 + y)",
            id_y0_range=(0.5, 6.0),
            ood_y0_range=(8.0, 15.0),
            t_train_max=4.0,
            t_ood_max=8.0,
            dt=0.08,
            rhs=lambda y: -1.5 * y / (1.0 + np.maximum(0.0, y)),
        ),
    ]


def integrate_ode_rk4(rhs: Callable[[np.ndarray], np.ndarray], y0: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """Integrate batch of 1D ODEs y0 (shape [B]) over time grid ts (shape [T]) via RK4."""
    ys = np.zeros((len(y0), len(ts)), dtype=np.float64)
    ys[:, 0] = y0
    y = y0.astype(np.float64).copy()
    for k in range(len(ts) - 1):
        h = float(ts[k + 1] - ts[k])
        k1 = rhs(y)
        k2 = rhs(y + 0.5 * h * k1)
        k3 = rhs(y + 0.5 * h * k2)
        k4 = rhs(y + h * k3)
        y = np.maximum(0.0, y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4))
        ys[:, k + 1] = y
    return ys
