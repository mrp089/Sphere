"""Tier 4: Bayesian calibration of the reduced-order models to measured
pressure-volume curves.

    python analysis/inference_tier4.py [--shard i/n] [--n-jobs 32]

Data:
- published passive curves of whole ventricles (data/published: Glantz and
  Kernoff 1975, Klotz et al. 2006, Nikolic et al. 1988, Spotnitz et al.
  1966, McCulloch et al. 1989, May-Newman et al. 1994), filling branch
  (P >= 0, V >= V0) only, with the per-point uncertainties of the
  extraction; V0 and Vw from the papers (data/published/geometry.csv);
- the silicone phantoms of Kolawole et al. (2023) (data/kolawole23), LV
  chamber volume without the ports, Vw of the LV including the septum,
  sigma_P = 0.5 mmHg and sigma_V = 0.2 mL; the wall is neo-Hookean with the
  tensile C1 (W = C1 (I1 - 3), a = 2 C1, b = 0), the truth for c.
Wall law of the published hearts: isotropic Holzapfel-Ogden with a = 1 kPa
and b = 5 scaled by c and k, priors ln c ~ N(0, 1.5^2), ln k ~ N(0, 0.75^2).
Designs: all points ("full") and points up to 10 mmHg ("low"), with the
predicted volume at the highest measured pressure.
"""
import argparse
import csv
import os
import sys
import time
import zlib

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MMHG = 133.322387415
MODELS = ("edpvr", "thin_sphere", "one_fiber", "circadapt", "thick_sphere", "thin_cylinder",
          "thick_cylinder")
BASE_HEART = {"a": 1000.0, "b": 5.0}
PRIORS = {"c": (1.0, 1.5), "k": (1.0, 0.75), "A": (100.0, 1.5), "beta": (4e4, 1.5)}
PHANTOM_PRIOR_C = (1.0, 1.0)


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(l for l in f if not l.startswith("#")))


def curves():
    """All calibration curves: dict(name, V [m3], P [Pa], sV, sP, V0, Vw,
    material, params, truth)."""
    out = []
    geo = {(r["dataset"], r["curve"]): r for r in read_csv(os.path.join(ROOT, "data", "published", "geometry.csv"))}
    pts = read_csv(os.path.join(ROOT, "data", "published", "pv_points.csv"))
    for key, g in geo.items():
        sel = [r for r in pts if (r["dataset"], r["curve"]) == key and r["branch"] != "suction"]
        V0 = float(g["V0_mL"]) * 1e-6
        V = np.array([float(r["V_mL"]) for r in sel]) * 1e-6
        P = np.array([float(r["P_mmHg"]) for r in sel]) * MMHG
        keep = (P >= 0.0) & (V >= V0)
        if keep.sum() < 4:
            continue
        sV = np.array([float(r["sigma_V_mL"] or 0.0) for r in sel])[keep] * 1e-6
        sP = np.array([float(r["sigma_P_mmHg"] or 0.5) for r in sel])[keep] * MMHG
        out.append(dict(name=f"{key[0]}/{key[1]}", group="published", V=V[keep], P=P[keep], sV=sV, sP=sP,
                        V0=V0, Vw=float(g["Vw_mL"]) * 1e-6, material=BASE_HEART, truth=None))
    kgeo = read_csv(os.path.join(ROOT, "data", "kolawole23", "geometry.csv"))
    c1 = {"TR13122v2_20184": 40.9e3, "TR13122v2_25184": 53.0e3, "TR13122v2_30184": 84.2e3,
          "TR13121v3_20184": 35.6e3}  # tensile neo-Hookean C1, Table 3 of Kolawole et al.
    for g in kgeo:
        pv = read_csv(os.path.join(ROOT, "data", "kolawole23", g["pv_file"] + ".csv"))
        V = (np.array([float(r["lv_volume_mL"]) for r in pv]) - float(g["Vport_LV_mL"])) * 1e-6
        P = np.array([float(r["lv_pressure_mmHg"]) for r in pv]) * MMHG
        out.append(dict(name=f"kolawole23/{g['phantom']}", group="phantom", V=V[1:], P=P[1:],
                        sV=np.full(len(V) - 1, 0.2e-6), sP=np.full(len(V) - 1, 0.5 * MMHG),
                        V0=float(g["V0_LV_chamber_mL"]) * 1e-6, Vw=float(g["Vw_LV_mL"]) * 1e-6,
                        material={"a": 2.0 * c1[g["pv_file"]], "b": 0.0}, truth={"c": 1.0}))
    return out


def designs(cv):
    """'full' (all points), and 'low' (P <= 10 mmHg) where it leaves out
    points and keeps at least three."""
    n_low = int(np.sum(cv["P"] <= 10.0 * MMHG))
    return ("full", "low") if 3 <= n_low < len(cv["P"]) else ("full",)


def tasks(models):
    out = []
    for i, cv in enumerate(curves()):
        for m in models:
            psets = [("A", "beta")] if m == "edpvr" else ([("c",)] if cv["group"] == "phantom" else [("c",), ("c", "k")])
            for ps in psets:
                for design in designs(cv):
                    out.append(dict(curve=i, model=m, params=ps, design=design))
    return out


def predict_volume(fw_args, theta, V0, V_top, P_top):
    """Volume at P_top on the curve of theta, extending the curve until it
    reaches P_top (nan if it does not by V0 + 3 (V_top - V0) or the solver
    fails)."""
    from rom import inference as I
    for f in (1.15, 1.6, 2.2, 3.0):
        try:
            Vc, Pc = I.ROMForward(*fw_args, V_max=V0 + f * (V_top - V0)).curve(theta)
        except Exception:
            return np.nan
        if np.nanmax(Pc) >= P_top:
            keep = np.concatenate([[True], np.diff(Pc) > 0])
            return float(np.interp(P_top, Pc[keep], Vc[keep]))
    return np.nan


def run_task(t, N=100, len_chain=10):
    from rom import inference as I
    cv = curves()[t["curve"]]
    V, P, sV, sP = cv["V"], cv["P"], cv["sV"], cv["sP"]
    if t["design"] == "low":
        keep = P <= 10.0 * MMHG
        V, P, sV, sP = V[keep], P[keep], sV[keep], sP[keep]
    names = t["params"]
    i_top = int(np.argmax(cv["P"]))
    V_top, P_top = cv["V"][i_top], cv["P"][i_top]
    # the likelihood needs the curve over the design's volumes only
    n_curve = 121 if t["model"] == "edpvr" else 61
    fw_args = (t["model"], cv["V0"], cv["Vw"], cv["material"], names, n_curve)
    fw = I.ROMForward(*fw_args, V_max=cv["V0"] + 1.05 * (V.max() - cv["V0"]))
    pri = {k: (PHANTOM_PRIOR_C if (k == "c" and cv["group"] == "phantom") else PRIORS[k]) for k in names}
    sm = I.make_static_model(fw, I.lognormal_prior(pri), V, P, sP, sV, n_jobs=1)
    seed = zlib.crc32(f"{cv['name']}/{t['model']}/{names}/{t['design']}".encode()) % (2**31)
    t0 = time.time()
    res = I.run_smc(sm, N=N, len_chain=len_chain, seed=seed)
    elapsed = time.time() - t0
    summ = I.summarize(res, names, cv["truth"])
    # fit error at the marginal posterior medians, on the design's points and on all points
    th_med = {k: float(np.log(summ[k]["median"])) for k in names}
    try:
        rmse = float(np.sqrt(np.mean((fw.pressure(th_med, V)[0] - P) ** 2))) / MMHG
        fw_all = I.ROMForward(*fw_args, V_max=cv["V0"] + 1.05 * (V_top - cv["V0"]))
        rmse_all = float(np.sqrt(np.mean((fw_all.pressure(th_med, cv["V"])[0] - cv["P"]) ** 2))) / MMHG
    except Exception:
        rmse = rmse_all = np.nan
    # posterior predictive volume at the highest measured pressure
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(res["W"]), size=200, p=res["W"])
    preds = np.array([predict_volume(fw_args, {k: float(res["theta"][k][i]) for k in names},
                                     cv["V0"], V_top, P_top) for i in idx])
    rows = []
    for k in names:
        rows.append(dict(curve=cv["name"], group=cv["group"], model=t["model"], pset="".join(names) if names != ("A", "beta") else "ab",
                         design=t["design"], n_points=len(V), param=k, q025=summ[k]["q025"],
                         median=summ[k]["median"], q975=summ[k]["q975"], covers=summ[k].get("covers", ""),
                         logZ=res["logLt"], rmse_mmHg=rmse, rmse_all_mmHg=rmse_all,
                         n_steps=res["n_steps"], n_evals=res["n_evals"], seconds=elapsed,
                         P_top_mmHg=P_top / MMHG, V_top_mL=1e6 * V_top,
                         V_top_pred_q025_mL=1e6 * np.nanquantile(preds, 0.025),
                         V_top_pred_median_mL=1e6 * np.nanmedian(preds),
                         V_top_pred_q975_mL=1e6 * np.nanquantile(preds, 0.975),
                         pred_fail=int(np.isnan(preds).sum())))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--N", type=int, default=100)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "tier4"))
    a = ap.parse_args()
    i, n = (int(v) for v in a.shard.split("/"))
    todo = tasks(a.models.split(","))[i::n]
    print(f"{len(todo)} tasks in shard {a.shard}", flush=True)
    from joblib import Parallel, delayed
    results = Parallel(n_jobs=a.n_jobs, verbose=5)(delayed(run_task)(t, a.N) for t in todo)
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
