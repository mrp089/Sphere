"""Rebuild results/tier4/inference.csv from the compact transfer table.

    python analysis/tier4_unpack.py results/tier4/inference_compact.txt

The tier-4 posteriors were computed on Bouchet (analysis/inference_tier4.py,
one task per curve, model, parameter set and design) and moved here as a
compact text table with one line per task:

    curve index, model index, parameter set (0 c, 1 ck, 2 ab), design (f/l),
    number of points, log evidence (0.1), RMSE of the fit at the posterior
    medians [mmHg] (3 digits), tempering steps, failed predictive draws,
    [low design only: RMSE on all points, predicted volume at the highest
    pressure, 2.5 %, 50 %, 97.5 % [mL, 0.01]],
    then for each parameter its 2.5 %, 50 % and 97.5 % quantiles (4 digits).

Curve and model indices refer to analysis/inference_tier4.curves() and
MODELS. The wall time and the number of model evaluations were not moved.
"""
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

PSETS = {0: ("c", ("c",)), 1: ("ck", ("c", "k")), 2: ("ab", ("A", "beta"))}
MMHG = 133.322387415
FIELDS = ["curve", "group", "model", "pset", "design", "n_points", "param", "q025", "median", "q975",
          "covers", "logZ", "rmse_mmHg", "rmse_all_mmHg", "n_steps", "n_evals", "seconds", "P_top_mmHg",
          "V_top_mL", "V_top_pred_q025_mL", "V_top_pred_median_mL", "V_top_pred_q975_mL", "pred_fail"]


def unpack(lines):
    from analysis import inference_tier4 as T
    cvs = T.curves()
    rows = []
    for line in lines:
        f = line.strip().split(",")
        if not line.strip():
            continue
        cv = cvs[int(f[0])]
        model = T.MODELS[int(f[1])]
        pset, names = PSETS[int(f[2])]
        design = {"f": "full", "l": "low"}[f[3]]
        i_top = int(np.argmax(cv["P"]))
        base = dict(curve=cv["name"], group=cv["group"], model=model, pset=pset, design=design,
                    n_points=int(f[4]), logZ=float(f[5]), rmse_mmHg=float(f[6]), n_steps=int(f[7]),
                    pred_fail=int(f[8]), n_evals="", seconds="", P_top_mmHg=cv["P"][i_top] / MMHG,
                    V_top_mL=1e6 * cv["V"][i_top])
        k = 9
        if design == "low":
            base.update(rmse_all_mmHg=float(f[9]), V_top_pred_q025_mL=float(f[10]),
                        V_top_pred_median_mL=float(f[11]), V_top_pred_q975_mL=float(f[12]))
            k = 13
        else:
            base.update(rmse_all_mmHg=float(f[6]), V_top_pred_q025_mL="", V_top_pred_median_mL="",
                        V_top_pred_q975_mL="")
        q = [float(x) for x in f[k:]]
        assert len(q) == 3 * len(names), line
        for j, nm in enumerate(names):
            lo, med, hi = q[3 * j: 3 * j + 3]
            truth = (cv["truth"] or {}).get(nm)
            rows.append(dict(base, param=nm, q025=lo, median=med, q975=hi,
                             covers="" if truth is None else str(lo <= truth <= hi)))
    return rows


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "tier4", "inference_compact.txt")
    with open(src) as f:
        rows = unpack(f.readlines())
    out = os.path.join(os.path.dirname(src), "inference.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "rows ->", out)


if __name__ == "__main__":
    main()
