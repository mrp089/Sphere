"""Cost of the reduced-order models on one core: wall time of one
pressure-volume curve, of one evaluation of the likelihood, and of one
posterior, with the settings of the tier-2 calibration.

    python analysis/cost_rom.py --res3d results/3d [--case t2_lv_a2_x2_A_sliding] [--n 200] \
        [--out results/cost/rom_<cpu>.csv]

For each model the curve and the likelihood at the truth (c = 1; EDPVR at
its prior median) are timed n times on the full-design data of one
ventricle, and one posterior (full design, first noise realization, c alone,
EDPVR in A and beta) is sampled as in analysis/inference_tier2.py. Writes
one row per model with the host, its processor and the median times; the
paper quotes results/cost/rom_9655.csv, timed on one core of an AMD EPYC
9655 node of Bouchet (job pinned with the Slurm constraint cpumodel:9655).
"""
import argparse
import csv
import os
import platform
import socket
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def main():
    from analysis import inference_tier2 as T
    from rom import inference as I
    ap = argparse.ArgumentParser()
    ap.add_argument("--res3d", default=os.path.join(ROOT, "results", "3d"))
    ap.add_argument("--case", default="t2_lv_a2_x2_A_sliding")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "cost", "rom.csv"))
    a = ap.parse_args()
    d = os.path.join(a.res3d, a.case)
    meta, V3, P3 = T.read_case(d)
    s = meta["spec"]
    V0, Vw = meta["V0"], meta["Vw"]
    from scipy.interpolate import PchipInterpolator
    levels = np.array(T.DESIGNS["full"])
    V = PchipInterpolator(P3, V3)(levels * T.MMHG)
    P = levels * T.MMHG
    V_fit = V0 + 1.05 * (V.max() - V0)
    rows = []
    for model in T.MODELS:
        if model == "edpvr":
            names = ("A", "beta")
            fw = I.ROMForward(model="edpvr", V0=V0, Vw=Vw, material=s["material"], params=names, n=121,
                              V_max=V_fit)
            theta = {k: float(np.log(T.PRIORS[k][0])) for k in names}
        else:
            names = ("c",)
            fw = I.ROMForward(model=model, V0=V0, Vw=Vw, material=s["material"], params=names, n=61,
                              V_max=V_fit, alpha=tuple(s.get("alpha", (60.0, -60.0))))
            theta = {"c": 0.0}
        fw.curve(theta)   # warm up
        tc, tl = [], []
        for _ in range(a.n):
            t0 = time.perf_counter()
            fw.curve(theta)
            tc.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            ll = I.loglik(fw, theta, V, P, T.SIGMA_P, T.SIGMA_V)
            tl.append(time.perf_counter() - t0)
        assert np.isfinite(ll) and ll > I.LOGLIK_FAIL, (model, ll)
        task = dict(case_dir=d, model=model, pset="ab" if model == "edpvr" else "c", design="full", rep=0)
        r = T.run_task(task)[0]
        rows.append(dict(model=model, case=a.case, host=socket.gethostname(), cpu=cpu_model(),
                         n_timed=a.n, ms_curve=1e3 * float(np.median(tc)), ms_loglik=1e3 * float(np.median(tl)),
                         posterior_s=r["seconds"], posterior_evals=r["n_evals"],
                         ms_per_eval=1e3 * r["seconds"] / r["n_evals"]))
        print(f"{model:15s} curve {rows[-1]['ms_curve']:8.3f} ms  loglik {rows[-1]['ms_loglik']:8.3f} ms  "
              f"posterior {r['seconds']:7.1f} s / {r['n_evals']} evals", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
