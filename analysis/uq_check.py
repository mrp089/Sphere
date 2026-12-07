"""Check of the exact 3D posterior of the UQ study by direct 3D runs.

analysis/uq.py evaluates the 3D posterior of (c, k) on a grid: c exactly, by
P(V; c, k) = c P(V; 1, k), and k by interpolating P(V; 1, k) in n between the
runs at k = 2^(n/6), n integer. Here that posterior is checked once, for the
example ventricle (uq.EXAMPLE) and its data at n = -3 and 3 (design full,
first realization): M draws (n_i, c_i) from the grid posterior, a 3D run at
each k_i = 2^(n_i/6) (at c = 1; c_i enters by the scaling), and at every draw
the ratio of the posterior densities of the direct run and of the grid,
r_i = L_3D(n_i, c_i) / L_grid(n_i, c_i) (the prior cancels). If the grid is
exact, r_i is the same at every draw: normalized, the r_i are importance
weights for the direct posterior with the grid posterior as proposal (one step
of sequential Monte Carlo), and their effective sample size is M.

    python analysis/uq_check.py draw      # after the grid runs: results/uq/check_draws.csv
    python analysis/uq_check.py weigh     # after the direct runs: results/uq/check.csv

The direct runs are the specs uqchk_* of hpc/make_specs.py, made from
check_draws.csv: each goes to 1.25 times the pressure that the grid gives at
the largest data volume (at least the 30 mmHg of the grid runs), in 80 steps,
or 120 above 30 mmHg, as the grid runs."""
import argparse
import csv
import os
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis"))
import uq  # noqa: E402
from inference_tier2 import MMHG, SIGMA_P, SIGMA_V  # noqa: E402

M = 24                       # draws per data set
N_TRUE = (-3, 3)
DESIGN, REP = "full", 0
DRAWS = os.path.join(ROOT, "results", "uq", "check_draws.csv")
OUT = os.path.join(ROOT, "results", "uq", "check.csv")


def check_name(nt, i, base=uq.EXAMPLE):
    return base.replace("t2_lv_", "uqchk_lv_") + f"_t{'p' if nt > 0 else 'm'}{abs(nt)}_{i:02d}"


def setting(base=uq.EXAMPLE):
    """Grid surface of the 3D runs and the data sets, as analysis/uq.py has them."""
    runs = uq.grid_runs(base)
    missing = [n for n in (0,) + tuple(range(-6, 7)) if n not in runs]
    if missing:
        raise SystemExit(f"{base}: grid runs missing at n = {missing}")
    surf = uq.Surface(sorted(runs), [runs[n][1:] for n in sorted(runs)])
    data = {nt: uq.synthetic_data(f"{base}/n{nt}", runs[nt][1], runs[nt][2], DESIGN, REP) for nt in N_TRUE}
    return runs, surf, data


def loglik(P1, D1, c, V, P):
    """Log-likelihood of the data (V, P) for model pressures c P1 and slopes c D1
    at the data volumes (the effective variance of analysis/uq.py)."""
    var = SIGMA_P ** 2 + (c * D1 * SIGMA_V) ** 2
    return float(-0.5 * np.sum((P - c * P1) ** 2 / var + np.log(2.0 * np.pi * var)))


def log_prior(n, logc):
    (mc, sc), (mk, sk) = uq.PRIORS["c"], uq.PRIORS["k"]
    return -0.5 * ((logc - np.log(mc)) / sc) ** 2 - 0.5 * ((n * uq.LOG2_6 - np.log(mk)) / sk) ** 2


def draw(seed=20261207):
    runs, surf, data = setting()
    rng = np.random.default_rng(seed)
    dn, dc = np.diff(uq.N_GRID[:2])[0], np.diff(uq.LOGC[:2])[0]
    rows = []
    for nt in N_TRUE:
        V, P = data[nt]
        P1, D1 = surf.at(V, uq.N_GRID)
        w, _, _ = uq.grid_posterior(P1, D1, V, P)
        cells = rng.choice(w.size, size=M, p=w.ravel())
        for i, cell in enumerate(cells):
            jn, jc = np.unravel_index(cell, w.shape)
            n = float(uq.N_GRID[jn] + rng.uniform(-0.5, 0.5) * dn)
            logc = float(uq.LOGC[jc] + rng.uniform(-0.5, 0.5) * dc)
            p_top = float(surf.at(np.array([V.max()]), np.array([n]))[0][0, 0])
            assert np.isfinite(p_top), (nt, n)
            p_max = max(30.0, 1.25 * p_top / MMHG)
            rows.append(dict(name=check_name(nt, i), n_true=nt, i=i, n=round(n, 6), logc=round(logc, 6),
                             P_max_mmHg=round(p_max, 3), n_steps=80 if p_max <= 30.0 + 1e-9 else 120))
    os.makedirs(os.path.dirname(DRAWS), exist_ok=True)
    with open(DRAWS, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"{len(rows)} draws written to {DRAWS}; n from {min(r['n'] for r in rows):.2f} to "
          f"{max(r['n'] for r in rows):.2f}, P_max up to {max(r['P_max_mmHg'] for r in rows):.0f} mmHg")


def weigh():
    runs, surf, data = setting()
    draws = list(csv.DictReader(open(DRAWS)))
    rows = []
    for r in draws:
        nt, n, logc = int(r["n_true"]), float(r["n"]), float(r["logc"])
        d = os.path.join(ROOT, "results", "3d", r["name"])
        if not os.path.exists(os.path.join(d, "pv.csv")):
            print("missing run", r["name"])
            continue
        meta, V3, P3 = uq.read_curve(d)
        if not meta.get("converged"):
            print("not converged", r["name"])
            continue
        V, P = data[nt]
        assert V.max() <= V3[-1], (r["name"], "run does not reach the data")
        g = PchipInterpolator(V3, P3, extrapolate=False)
        P1d, D1d = g(V), g.derivative()(V)
        P1g, D1g = surf.at(V, np.array([n]))
        c = np.exp(logc)
        ll_d, ll_g = loglik(P1d, D1d, c, V, P), loglik(P1g[0], D1g[0], c, V, P)
        rows.append(dict(name=r["name"], n_true=nt, n=n, logc=logc, k=float(uq.k_of(n)), c=float(c),
                         loglik_3d=ll_d, loglik_grid=ll_g, log_ratio=ll_d - ll_g,
                         dP_max_mmHg=float(np.max(np.abs(P1d - P1g[0]))) / MMHG))
    if not rows:
        raise SystemExit("no direct runs")
    with open(OUT, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    for nt in N_TRUE:
        sel = [x for x in rows if x["n_true"] == nt]
        lr = np.array([x["log_ratio"] for x in sel])
        w = np.exp(lr - lr.max())
        w /= w.sum()
        ess = 1.0 / np.sum(w ** 2)
        print(f"n_true {nt:+d}: {len(sel)} runs, effective sample size {ess:.2f}, log ratio spread "
              f"{lr.max() - lr.min():.4f}, largest pressure difference grid - direct "
              f"{max(x['dP_max_mmHg'] for x in sel):.4f} mmHg")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=("draw", "weigh"))
    a = ap.parse_args()
    draw() if a.step == "draw" else weigh()
