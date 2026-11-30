"""Jansen first- and total-order variance sensitivity estimates.

The design follows the manuscript: a scrambled 52-dimensional Sobol sequence
(seed 20261012) supplies paired A/B matrices of 256 rows. Twenty-six A_B^i
mixed matrices give 7168 model evaluations. Paired-row bootstrap intervals use
500 resamples with seed 20261013.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.stats import qmc

from model import BASE, NAMES, params, simulate

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)
N = 256
D = len(NAMES)


def evaluate_rows(rows: np.ndarray) -> list[float]:
    vals = []
    for row in rows:
        y, _, _ = simulate(
            params(dict(zip(NAMES, row))), transient=2000.0, duration=1000.0,
            dt=0.1, sample_dt=0.5,
        )
        vals.append(float(np.trapezoid(y[:, 2], dx=0.5) / 1000.0))
    return vals


def main() -> None:
    base = np.array([BASE[n] for n in NAMES], dtype=float)
    # One 2D-dimensional low-discrepancy design; split its columns into A and B.
    u = qmc.Sobol(d=2 * D, scramble=True, seed=20261012).random_base2(8)
    A = (0.75 + 0.5 * u[:, :D]) * base
    B = (0.75 + 0.5 * u[:, D:]) * base
    designs = [A, B]
    for j in range(D):
        mixed = A.copy(); mixed[:, j] = B[:, j]; designs.append(mixed)
    all_rows = np.vstack(designs)

    # Four workers reproduce the documented workflow while keeping the output order fixed.
    chunks = np.array_split(all_rows, 8)
    values: list[float] = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for block in ex.map(evaluate_rows, chunks):
            values.extend(block)
    values = np.asarray(values, dtype=float)
    YA = values[:N]
    YB = values[N:2*N]
    YAB = values[2*N:].reshape(D, N)

    variance = float(np.var(np.r_[YA, YB], ddof=1))
    total = np.mean((YA[None, :] - YAB) ** 2, axis=1) / (2.0 * variance)
    first = 1.0 - np.mean((YB[None, :] - YAB) ** 2, axis=1) / (2.0 * variance)

    rng = np.random.default_rng(20261013)
    boot = np.empty((500, D), dtype=float)
    for b in range(500):
        idx = rng.integers(0, N, size=N)
        ya, yb, yab = YA[idx], YB[idx], YAB[:, idx]
        vb = np.var(np.r_[ya, yb], ddof=1)
        boot[b] = np.mean((ya[None, :] - yab) ** 2, axis=1) / (2.0 * vb)
    lower = np.percentile(boot, 2.5, axis=0)
    upper = np.percentile(boot, 97.5, axis=0)

    rows = [
        dict(parameter=NAMES[j], first=float(first[j]), total=float(total[j]),
             lower=float(lower[j]), upper=float(upper[j]))
        for j in range(D)
    ]
    (OUT / "sobol_indices.json").write_text(json.dumps(rows, indent=2) + "\n")
    np.savez_compressed(
        OUT / "sobol_inputs_outputs.npz", names=np.array(NAMES), A=A, B=B,
        YA=YA, YB=YB, YAB=YAB, bootstrap_total=boot,
        seed_design=20261012, seed_bootstrap=20261013,
    )
    print("Top total-order indices:")
    for r in sorted(rows, key=lambda z: z["total"], reverse=True)[:8]:
        print(r)


if __name__ == "__main__":
    main()
