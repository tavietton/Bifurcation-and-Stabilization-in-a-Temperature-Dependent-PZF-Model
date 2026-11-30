"""Main numerical experiments for the revised PZF manuscript.

This script regenerates the parameter sweeps, seven representative cases,
the 1000-run LHS sensitivity design, and the local +/-5% uncertainty screen.
All simulations use the ODE and analytic Jacobian in model.py.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.stats import qmc

from model import BASE, NAMES, params, simulate

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

# Common parameter set used for the b1/alpha sweeps and case (g).
G = dict(s0=4.1, L=20.0, gamma=5.0, b1=0.9, Toptg2=24.0)


def peaks_from_sampled(y: np.ndarray) -> list[list[float]]:
    """Strict-left/non-strict-right local maxima of the sampled trajectory."""
    ans = []
    for j in range(3):
        v = y[:, j]
        mask = (v[1:-1] > v[:-2]) & (v[1:-1] >= v[2:])
        ans.append(v[1:-1][mask].tolist())
    return ans


def summarize_sweep(kind: str, i: int, value: float, y: np.ndarray, lle: float | None):
    return dict(
        kind=kind,
        i=int(i),
        value=float(value),
        min=y.min(axis=0).tolist(),
        max=y.max(axis=0).tolist(),
        mean=y.mean(axis=0).tolist(),
        lle=None if lle is None or not np.isfinite(lle) else float(lle),
        peaks=peaks_from_sampled(y),
    )


def main() -> None:
    results: list[dict] = []

    settings = {
        "model": "autonomous PZF system printed in the revised manuscript",
        "reference_environment": {
            "python": "3.13.5",
            "numpy": "2.3.5",
            "scipy": "1.17.0",
            "numba": "0.65.1",
            "matplotlib": "3.10.8",
        },
        "baseline": BASE,
        "initial_state": [10.0, 2.0, 5.0],
        "integrator": "explicit classical RK4, fixed step",
        "tangent_integrator": "same RK4 step applied to state + analytic variational equation",
        "lle_initial_tangent": "(1,1,1)/sqrt(3)",
        "lle_renormalization_interval": 1.0,
        "main_b1_alpha": {
            "parameter_set": G,
            "dt": 0.05,
            "transient": 3000.0,
            "duration": 5000.0,
            "sample_dt": 0.5,
            "b1_grid": {"start": 0.6, "stop": 1.2, "points": 121, "spacing": 0.005},
            "alpha_grid": {"start": 1.0, "stop": 2.2, "points": 121, "spacing": 0.01},
        },
        "thermal_and_rate_envelopes": {
            "dt": 0.05,
            "transient": 3000.0,
            "duration": 2000.0,
            "sample_dt": 0.5,
            "T_grid": {"start": 18.0, "stop": 40.0, "points": 111, "spacing": 0.2},
            "s_grid": {"start": 0.3, "stop": 0.6, "points": 101, "spacing": 0.003},
            "S_grid": {"start": 0.1, "stop": 0.7, "points": 101, "spacing": 0.006},
            "d_grid": {"start": 0.2, "stop": 0.4, "points": 101, "spacing": 0.002},
            "m2_grid": {"start": 0.01, "stop": 0.09, "points": 101, "spacing": 0.0008},
        },
        "lhs": {
            "seed": 20261010,
            "n": 1000,
            "distribution": "independent uniform 75%-125% of all 26 Table-1 inputs",
            "dt": 0.1,
            "transient": 2000.0,
            "duration": 1000.0,
            "sample_dt": 0.5,
            "outcome": "trapezoidal mean F over [2000,3000]",
        },
        "sobol": {
            "design_seed": 20261012,
            "bootstrap_seed": 20261013,
            "base_n": 256,
            "dimension": 26,
            "evaluations": 7168,
            "bootstrap_replicates": 500,
            "estimator": "Jansen first- and total-order estimators",
            "outcome": "same finite-window mean F as the LHS analysis",
        },
        "local_uncertainty": {
            "seed": 20261011,
            "n": 64,
            "distribution": "independent uniform +/-5% around case (g) for 13 listed inputs",
            "varied": ["s0", "L", "beta", "gamma", "m10", "dTmax", "b2", "b3", "b4", "m20", "A", "phi", "delta"],
            "dt": 0.05,
            "transient": 3000.0,
            "duration": 5000.0,
            "sample_dt": 0.5,
        },
    }
    (OUT / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")

    # 1) b1 and alpha sweeps: extrema and finite-time LLE from the same trajectory.
    for kind, grid in [
        ("b1", np.linspace(0.6, 1.2, 121)),
        ("alpha", np.linspace(1.0, 2.2, 121)),
    ]:
        for i, value in enumerate(grid):
            changes = dict(G)
            changes[kind] = float(value)
            y, lle, _ = simulate(
                params(changes), transient=3000.0, duration=5000.0,
                dt=0.05, sample_dt=0.5, lle=True,
            )
            results.append(summarize_sweep(kind, i, value, y, lle))

    # 2) Fixed-temperature and one-rate envelope sweeps.
    sweep_specs = [
        ("T", np.linspace(18.0, 40.0, 111)),
        ("s", np.linspace(0.3, 0.6, 101)),
        ("S", np.linspace(0.1, 0.7, 101)),
        ("d", np.linspace(0.2, 0.4, 101)),
        ("m2", np.linspace(0.01, 0.09, 101)),
    ]
    for kind, grid in sweep_specs:
        for i, value in enumerate(grid):
            if kind == "T":
                p = params({"T": float(value)})
            else:
                p = params(overrides={kind: float(value)})
            y, _, _ = simulate(p, transient=3000.0, duration=2000.0, dt=0.05, sample_dt=0.5)
            results.append(summarize_sweep(kind, i, value, y, None))

    # 3) Seven captioned time-series / phase-portrait cases.
    caption_cases = [
        dict(s0=4.5, L=20, Toptg2=24, b4=0.555),
        {},
        dict(s0=4.5, L=20, gamma=5, b1=1.9, Toptg2=24, b4=0.555),
        dict(s0=3.6),
        dict(s0=4.5, L=20.0, gamma=5.0, m10=0.1, Toptg2=24.0, b4=1.1, b1=0.9),
        dict(s0=4.5, L=20.0, gamma=5.0, m10=0.1, Toptg2=24.0, b4=1.1, b1=1.1),
        dict(G),
    ]
    for i, changes in enumerate(caption_cases):
        y, lle, _ = simulate(
            params(changes), transient=3000.0, duration=5000.0,
            dt=0.05, sample_dt=0.1, lle=True,
        )
        np.savez_compressed(
            OUT / f"case_{i}.npz", y=y, dt=0.1, transient=3000.0,
            lle=float(lle), parameters=json.dumps(changes),
        )
        results.append(dict(
            kind="case", i=i, params=changes, lle=float(lle),
            min=y.min(axis=0).tolist(), max=y.max(axis=0).tolist(),
        ))
        if i < 2:
            yt, _, _ = simulate(params(changes), transient=0.0, duration=1500.0, dt=0.05, sample_dt=0.5)
            np.savez_compressed(OUT / f"case_{i}_transient.npz", y=yt, dt=0.5)

    # 4) Global LHS sensitivity design.
    baseline = np.array([BASE[n] for n in NAMES], dtype=float)
    lhs_u = qmc.LatinHypercube(d=len(NAMES), seed=20261010).random(1000)
    lhs = (0.75 + 0.5 * lhs_u) * baseline
    np.savez_compressed(OUT / "lhs_inputs.npz", samples=lhs, names=np.array(NAMES))
    for i, row in enumerate(lhs):
        y, _, _ = simulate(
            params(dict(zip(NAMES, row))), transient=2000.0, duration=1000.0,
            dt=0.1, sample_dt=0.5,
        )
        f = y[:, 2]
        results.append(dict(
            kind="sensitivity", i=i,
            mean=float(np.trapezoid(f, dx=0.5) / 1000.0),
            minimum=float(f.min()), maximum=float(f.max()),
        ))

    # 5) Local uncertainty screen around case (g).
    robust_names = ["s0", "L", "beta", "gamma", "m10", "dTmax", "b2", "b3", "b4", "m20", "A", "phi", "delta"]
    center = BASE.copy(); center.update(G)
    center_vec = np.array([center[n] for n in robust_names], dtype=float)
    robust_u = qmc.LatinHypercube(d=len(robust_names), seed=20261011).random(64)
    robust_x = (0.95 + 0.10 * robust_u) * center_vec
    for i, row in enumerate(robust_x):
        changes = dict(G)
        changes.update(dict(zip(robust_names, row)))
        y, lle, _ = simulate(
            params(changes), transient=3000.0, duration=5000.0,
            dt=0.05, sample_dt=0.5, lle=True,
        )
        results.append(dict(
            kind="robustness", i=i, params=changes, lle=float(lle), mean=y.mean(axis=0).tolist(),
        ))

    (OUT / "all_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {len(results)} result records to {OUT/'all_results.json'}")


if __name__ == "__main__":
    main()
