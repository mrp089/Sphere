"""Tier 2: Bayesian calibration of the reduced-order models to synthetic
pressure-volume data from the 3D ventricles.

    python analysis/inference_tier2.py [--shard i/n] [--n-jobs 32] [--reps 3]

Data: the 3D volume at 5, 10, ..., 30 mmHg (design "full") or at 5, 10 and
15 mmHg (design "low"), with Gaussian noise sigma_P = 0.5 mmHg and
sigma_V = 1 mL, in `reps` realizations. Every mechanistic model gets the
unloaded and wall volume of the 3D geometry and the wall law of the 3D model
scaled by c (stiffnesses) and, in the two-parameter variant, k (exponents);
the truth is c = k = 1. The exponential EDPVR is calibrated in (A, beta).
Posteriors by waste-free SMC (rom/inference.py), one task per case, model,
parameter set, design and realization, in parallel over tasks.

Writes results/tier2/inference[_shard].csv: one row per task and parameter
with the posterior quantiles, coverage, log evidence, cost, and the
posterior predictive volume at 30 mmHg against the 3D value.
"""
import argparse
import csv
import glob
import json
import os
import sys
import time
import zlib

import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MMHG = 133.322387415
SIGMA_P = 0.5 * MMHG
SIGMA_V = 1e-6
DESIGNS = {"full": [5.0, 10.0, 15.0, 20.0, 25.0, 30.0], "low": [5.0, 10.0, 15.0]}
PARAMS = {"c": ("c",), "ck": ("c", "k")}
PRIORS = {"c": (1.0, 1.0), "k": (1.0, 0.5), "A": (100.0, 1.5), "beta": (4e4, 1.0)}
MODELS = ("edpvr", "thin_sphere", "one_fiber", "circadapt", "thick_sphere", "thin_cylinder",
          "thick_cylinder")


def read_case(d):
    with open(os.path.join(d, "meta.json")) as f:
        meta = json.load(f)
    with open(os.path.join(d, "pv.csv")) as f:
        rows = list(csv.DictReader(f))
    c = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    keep = np.concatenate([[True], np.diff(c["V"]) > 0])
    return meta, c["V"][keep], c["P"][keep]


def tasks(case_dirs, reps, models=MODELS):
    out = []
    for d in case_dirs:
        for model in models:
            for pset in (["ab"] if model == "edpvr" else list(PARAMS)):
                for design in DESIGNS:
                    for r in range(reps):
                        out.append(dict(case_dir=d, model=model, pset=pset, design=design, rep=r))
    return out


def run_task(t, N=100, len_chain=10):
    from rom import inference as I
    meta, V3, P3 = read_case(t["case_dir"])
    s = meta["spec"]
    V0, Vw = meta["V0"], meta["Vw"]
    levels = np.array([p for p in DESIGNS[t["design"]] if p * MMHG <= P3.max() * (1 + 1e-9)])
    v_of_p = PchipInterpolator(P3, V3)
    seed = zlib.crc32(f"{s['name']}/{t['design']}/{t['rep']}".encode())
    rng = np.random.default_rng(seed)
    V = v_of_p(levels * MMHG) + rng.normal(0.0, SIGMA_V, levels.size)
    P = levels * MMHG + rng.normal(0.0, SIGMA_P, levels.size)
    V30 = float(v_of_p(min(30.0 * MMHG, P3.max())))
    # the likelihood needs the curve over the data's volumes only
    V_fit = V0 + 1.05 * (V.max() - V0)
    if t["model"] == "edpvr":
        names = ("A", "beta")
        fw_args = dict(model="edpvr", V0=V0, Vw=Vw, material=s["material"], params=names, n=121)
    else:
        names = PARAMS[t["pset"]]
        fw_args = dict(model=t["model"], V0=V0, Vw=Vw, material=s["material"], params=names, n=61,
                       alpha=tuple(s.get("alpha", (60.0, -60.0))))
    fw = I.ROMForward(V_max=V_fit, **fw_args)
    prior = I.lognormal_prior({k: PRIORS[k] for k in names})
    sm = I.make_static_model(fw, prior, V, P, SIGMA_P, SIGMA_V, n_jobs=1)
    t0 = time.time()
    res = I.run_smc(sm, N=N, len_chain=len_chain, seed=seed % (2**31))
    elapsed = time.time() - t0
    truth = None if t["model"] == "edpvr" else {k: 1.0 for k in names}
    summ = I.summarize(res, names, truth)
    # posterior predictive volume at 30 mmHg from 200 resampled particles, on
    # curves extended until they reach that pressure
    P_pred = min(30.0 * MMHG, P3.max())
    fw_pred = I.ROMForward(V_max=V0 + 1.1 * (V30 - V0), **fw_args)
    idx = rng.choice(len(res["W"]), size=200, p=res["W"])
    preds = np.array([fw_pred.volume_at({k: float(res["theta"][k][i]) for k in names}, P_pred)
                      for i in idx])
    rows = []
    for k in names:
        rows.append(dict(case=s["name"], aspect=s.get("aspect"), x=s.get("x"), wall=s.get("wall"),
                         base=s.get("base"), model=t["model"], pset=t["pset"], design=t["design"],
                         rep=t["rep"], param=k, q025=summ[k]["q025"], median=summ[k]["median"],
                         q975=summ[k]["q975"], covers=summ[k].get("covers", ""),
                         logZ=res["logLt"], n_evals=res["n_evals"], n_steps=res["n_steps"],
                         seconds=elapsed, V30_3D_mL=1e6 * V30,
                         V30_pred_q025_mL=1e6 * np.nanquantile(preds, 0.025),
                         V30_pred_median_mL=1e6 * np.nanmedian(preds),
                         V30_pred_q975_mL=1e6 * np.nanquantile(preds, 0.975),
                         pred_fail=int(np.isnan(preds).sum())))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--pattern", default="t2_lv_*")
    ap.add_argument("--models", default=",".join(MODELS))
    # particles' waste-free SMC: N chains of length len_chain, N * len_chain particles
    ap.add_argument("--N", type=int, default=100)
    ap.add_argument("--len-chain", type=int, default=10)
    ap.add_argument("--res3d", default=os.path.join(ROOT, "results", "3d"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "tier2"))
    ap.add_argument("--count", action="store_true", help="print the number of tasks and exit")
    ap.add_argument("--task", type=int, help="run this one task, write <out>/task_NNNN.csv")
    a = ap.parse_args()
    dirs = sorted(d for d in glob.glob(os.path.join(a.res3d, a.pattern))
                  if os.path.exists(os.path.join(d, "pv.csv")))
    all_tasks = tasks(dirs, a.reps, a.models.split(","))
    if a.count:
        print(len(all_tasks))
        return
    if a.task is not None:
        rows = run_task(all_tasks[a.task], a.N, a.len_chain)
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, f"task_{a.task:04d}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        return
    i, n = (int(v) for v in a.shard.split("/"))
    todo = all_tasks[i::n]
    print(f"{len(todo)} tasks in shard {a.shard}", flush=True)
    from joblib import Parallel, delayed
    results = Parallel(n_jobs=a.n_jobs, verbose=5)(
        delayed(run_task)(t, a.N, a.len_chain) for t in todo)
    rows = [r for rr in results for r in rr]
    os.makedirs(a.out, exist_ok=True)
    name = "inference.csv" if n == 1 else f"inference_{i}of{n}.csv"
    with open(os.path.join(a.out, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "rows ->", name)


if __name__ == "__main__":
    main()
