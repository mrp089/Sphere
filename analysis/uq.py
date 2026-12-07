"""UQ study: one 3D simulation corrects a reduced model, which then gives cheap
posteriors of the wall law.

The 3D model and the reduced models share the wall law scaled by c (all
stiffnesses) and k (all exponents). The 3D model is exactly incompressible
and quasi-static, so its pressure scales exactly with c: P(V; c, k) =
c P(V; 1, k), and the reduced models do the same. One 3D run per exponent
factor on the grid k = 2^(n/6) (hpc/make_specs.py, UQ_N_LV) therefore gives
the exact 3D posterior of (c, k) on a fine grid, with P interpolated in n
between the runs.

Each reduced model is corrected with the single 3D run at the reference
(c, k) = (1, 1), the training run of tier 2, in one of three ways:

    c   a stiffness scale s_c (linear least squares in pressure)
    vw  an effective wall volume
    ck  scales of both parameters, s_c and s_k

and then calibrated, like the uncorrected model, to noisy data from the 3D
runs at the test exponents k = 2^(-3/6) and 2^(3/6) (n = -3, 3; c = 1), with
the noise and the priors of tier 2 (analysis/inference_tier2.py). All
posteriors are evaluated on the same grid in (log c, n). The imaged hearts of
tier 3 have runs at n = 2, ..., 5 (UQ_N_HEART) besides their tier-3 run and
the test exponent n = 3 only; their reduced models take the cavity volume of
the left ventricle and the volume of its wall with the septum, as in tier 3,
and their 3D posterior is cut at n = 0, which the edge density reports.

    python analysis/uq.py [--cases 't2_lv_*_fixed,t3_*'] [--reps 3]

Writes results/uq/corrections.csv (the fitted corrections), results/uq/
posteriors.csv (one row per case, test truth, design, realization, model,
correction and parameter: posterior quantiles, coverage, and the Hellinger
distance to the 3D posterior) and results/uq/grids_<case>.npz (the marginal
posteriors of k and c of the first realization, and for the example ventricle
of the figure the joint posteriors).
"""
import argparse
import csv
import glob
import json
import os
import sys
import zlib

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize_scalar

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis"))

from inference_tier2 import DESIGNS, MMHG, PRIORS, SIGMA_P, SIGMA_V  # noqa: E402

MODELS = ("thin_sphere", "one_fiber", "circadapt", "thick_sphere", "thin_cylinder", "thick_cylinder")
CORRECTIONS = ("none", "c", "vw", "ck")
N_TRUE = (-3, 3)                      # test exponents k = 2^(n/6), c = 1
N_TRUE_HEART = (3,)                   # imaged hearts
EXAMPLE = "t2_lv_a2_x2_A_fixed"       # the ventricle whose joint posteriors the figure shows
N_GRID = np.round(np.arange(-6.0, 6.0 + 1e-9, 0.05), 2)   # posterior grid in n
LOGC = np.linspace(np.log(0.1), np.log(10.0), 921)         # and in log c (0.005 apart)
N_ROM = np.arange(-7.0, 7.0 + 1e-9, 0.25)                  # reduced-model curves, then interpolated in n
LOG2_6 = np.log(2.0) / 6.0


def k_of(n):
    return 2.0 ** (np.asarray(n, float) / 6.0)


def read_curve(case_dir):
    """3D run: meta and the monotone (V, P) points of its curve."""
    with open(os.path.join(case_dir, "meta.json")) as f:
        meta = json.load(f)
    with open(os.path.join(case_dir, "pv.csv")) as f:
        rows = list(csv.DictReader(f))
    V = np.array([float(r["V"]) for r in rows])
    P = np.array([float(r["P"]) for r in rows])
    keep = np.concatenate([[True], (np.diff(V) > 0) & (np.diff(P) > 0)])
    return meta, V[keep], P[keep]


class Surface:
    """Pressure P(V; c = 1, n) and its slope from curves on a grid of n: monotone
    cubic in V along each curve, and in n (of log P and log dP/dV) across the
    curves that reach V. Beyond the largest n whose curve reaches V (stiffer
    walls stop at lower volumes), the surface is undefined (nan)."""

    def __init__(self, ns, curves):
        order = np.argsort(ns)
        self.ns = np.asarray(ns, float)[order]
        self.f = []
        for i in order:
            V, P = curves[i]
            g = PchipInterpolator(V, P, extrapolate=False)
            self.f.append((V[0], V[-1], g, g.derivative()))

    def at(self, V, n_fine):
        """P and dP/dV at volumes V (m^3) for each n in n_fine: arrays of shape
        (len(n_fine), len(V)), nan where undefined."""
        V = np.atleast_1d(V)
        P = np.full((len(n_fine), len(V)), np.nan)
        D = np.full_like(P, np.nan)
        for j, v in enumerate(V):
            lp, ld, nn = [], [], []
            for n, (lo, hi, g, dg) in zip(self.ns, self.f):
                if lo <= v <= hi:
                    p, d = float(g(v)), float(dg(v))
                    if p > 0.0 and d > 0.0:
                        lp.append(np.log(p))
                        ld.append(np.log(d))
                        nn.append(n)
            if len(nn) < 2:
                continue
            nn = np.array(nn)
            # the grid curves that reach v; one that stops short of it (a run that
            # ends at the largest data pressure, as the truths do) is bridged by
            # its neighbours, beyond the last curve that reaches v P is undefined
            inside = (n_fine >= nn[0]) & (n_fine <= nn[-1])
            P[inside, j] = np.exp(PchipInterpolator(nn, lp)(n_fine[inside]))
            D[inside, j] = np.exp(PchipInterpolator(nn, ld)(n_fine[inside]))
        return P, D


def rom_surface(model, V0, Vw, material, V_max, alpha, s_k=1.0, ns=N_ROM):
    """Surface of a reduced model from its curves at k = s_k 2^(n/6) up to V_max;
    curves that fail (far beyond the data, stiff walls at extreme pressures) are
    left out."""
    from rom import models as M
    from rom.inference import scaled_material
    keep_n, curves = [], []
    for n in ns:
        try:
            V, P = M.pv_curve(model, V0, Vw, scaled_material(material, 1.0, s_k * k_of(n)), V_max, n=81,
                              strict=True, alpha=alpha)
        except Exception:
            continue
        ok = np.concatenate([[True], (np.diff(V) > 0) & (np.diff(P) > 0)])
        if ok.sum() > 5 and np.all(np.isfinite(P)):
            keep_n.append(n)
            curves.append((V[ok], P[ok]))
    return Surface(keep_n, curves)


def fit_corrections(model, V0, Vw, material, alpha, V3, P3):
    """Corrections of one reduced model by the training run (V3, P3), at
    c = k = 1: least squares in pressure over the run's points."""
    from rom import models as M
    from rom.inference import scaled_material
    sel = P3 > 0.0
    V3, P3 = V3[sel], P3[sel]
    V_max = V3[-1] * 1.001

    def curve(vw=Vw, s_k=1.0):
        V, P = M.pv_curve(model, V0, vw, scaled_material(material, 1.0, s_k), V_max, n=121, strict=True,
                          alpha=alpha)
        ok = np.concatenate([[True], np.diff(V) > 0])
        return PchipInterpolator(V[ok], P[ok], extrapolate=True)(V3)

    def scale(p):
        return float(np.dot(P3, p) / np.dot(p, p))

    def sse(p, s=1.0):
        return float(np.sum((P3 - s * p) ** 2))

    p1 = curve()
    s_c = scale(p1)
    out = dict(rmse_none=np.sqrt(sse(p1) / len(P3)), s_c=s_c, rmse_c=np.sqrt(sse(p1, s_c) / len(P3)))

    def f_vw(lv):
        try:
            return sse(curve(vw=Vw * np.exp(lv)))
        except Exception:
            return np.inf
    r = minimize_scalar(f_vw, bounds=(np.log(0.05), np.log(20.0)), method="bounded", options={"xatol": 1e-5})
    out.update(vw_factor=float(np.exp(r.x)), rmse_vw=np.sqrt(r.fun / len(P3)))

    def f_ck(lk):
        try:
            p = curve(s_k=np.exp(lk))
        except Exception:
            return np.inf
        return sse(p, scale(p))
    r = minimize_scalar(f_ck, bounds=(np.log(0.2), np.log(5.0)), method="bounded", options={"xatol": 1e-5})
    s_k = float(np.exp(r.x))
    out.update(s_k=s_k, s_c_ck=scale(curve(s_k=s_k)), rmse_ck=np.sqrt(r.fun / len(P3)))
    return out


def synthetic_data(case, V3, P3, design, rep):
    """Noisy data from a 3D curve, as in tier 2 (same noise, seeded by name)."""
    levels = np.array([p for p in DESIGNS[design] if p * MMHG <= P3.max() * (1 + 1e-9)])
    seed = zlib.crc32(f"uq/{case}/{design}/{rep}".encode())
    rng = np.random.default_rng(seed)
    v_of_p = PchipInterpolator(P3, V3)
    V = v_of_p(levels * MMHG) + rng.normal(0.0, SIGMA_V, levels.size)
    P = levels * MMHG + rng.normal(0.0, SIGMA_P, levels.size)
    return V, P


def log_prior():
    """Lognormal priors of tier 2 on the grid of (log c, n): normal in log c
    and in log k = n log(2) / 6."""
    (mc, sc), (mk, sk) = PRIORS["c"], PRIORS["k"]
    lc = -0.5 * ((LOGC - np.log(mc)) / sc) ** 2
    lk = -0.5 * ((N_GRID * LOG2_6 - np.log(mk)) / sk) ** 2
    return lk[:, None] + lc[None, :]


def grid_posterior(P1, D1, V, P, scale_c=1.0):
    """Posterior weights on (n, log c) for model pressures P1, slopes D1 at
    c = 1 (shape (n, data)); the model's pressure at (n, c) is scale_c c P1.
    Gaussian likelihood in pressure with the effective variance of tier 2.
    Returns (weights, log posterior, defined mask)."""
    c = scale_c * np.exp(LOGC)[None, :, None]
    Pm = c * P1[:, None, :]
    var = SIGMA_P ** 2 + (c * D1[:, None, :] * SIGMA_V) ** 2
    ll = -0.5 * np.sum((P[None, None, :] - Pm) ** 2 / var + np.log(2.0 * np.pi * var), axis=2)
    defined = np.all(np.isfinite(P1), axis=1)
    lp = np.where(defined[:, None], ll + log_prior(), -np.inf)
    w = np.exp(lp - np.max(lp))
    return w / w.sum(), lp, defined


def boundary_mass(lp, defined):
    """Largest posterior density on the edge of the defined region (and of the
    grid) relative to the mode: how much the truncation can hide."""
    top = np.max(lp)
    edge = [lp[0, :].max(), lp[-1, :].max(), lp[:, 0].max(), lp[:, -1].max()]
    d = np.flatnonzero(defined)
    if d.size:
        edge += [lp[d[0], :].max(), lp[d[-1], :].max()]
    return float(np.exp(max(edge) - top))


def summarize(w, n_true):
    """Quantiles of c and k, and whether the 95 % intervals cover the truth."""
    out = {}
    for name, axis, vals, truth in (("c", 0, np.exp(LOGC), 1.0), ("k", 1, k_of(N_GRID), float(k_of(n_true)))):
        marg = w.sum(axis=axis)
        cdf = np.cumsum(marg)
        q = [float(np.interp(p, cdf, vals)) for p in (0.025, 0.5, 0.975)]
        out[name] = dict(q025=q[0], median=q[1], q975=q[2], covers=bool(q[0] <= truth <= q[2]), truth=truth)
    return out


def hellinger(w1, w2):
    return float(np.sqrt(max(0.0, 1.0 - np.sum(np.sqrt(w1 * w2)))))


def uq_name(base):
    return base.replace("t2_lv_", "uq_lv_") if base.startswith("t2_lv_") else base.replace("t3_", "uq_t3_")


def grid_runs(base):
    """3D runs of the k grid of one tier-2 or tier-3 case: {n: (meta, V, P)},
    the training run (n = 0) from its tier."""
    runs = {}
    d0 = os.path.join(ROOT, "results", "3d", base)
    if os.path.exists(os.path.join(d0, "pv.csv")):
        runs[0] = read_curve(d0)
    for d in glob.glob(os.path.join(ROOT, "results", "3d", uq_name(base) + "_k[mp]*")):
        tag = d.rsplit("_", 1)[1]
        n = int(tag[2:]) * (1 if tag[1] == "p" else -1)
        meta = json.load(open(os.path.join(d, "meta.json")))
        if meta.get("converged", meta.get("complete")):
            runs[n] = read_curve(d)
    return runs


def run_case(base, reps, designs=("full",), models=MODELS):
    runs = grid_runs(base)
    heart = base.startswith("t3_")
    n_true = N_TRUE_HEART if heart else N_TRUE
    if 0 not in runs or not all(n in runs for n in n_true):
        print(f"{base}: grid incomplete ({sorted(runs)}), skipped", flush=True)
        return [], [], None
    meta, V3, P3 = runs[0]
    s = meta["spec"]
    V0, Vw, mat, alpha = meta["V0"], meta["Vw"], s["material"], tuple(s.get("alpha", (60.0, -60.0)))
    if heart:
        # as in tier 3: the capped cavity of the left ventricle, its wall with the septum
        V0, Vw = meta["V0_mesh"], meta["biv"]["Vw_lv"]
    surf3d = Surface(sorted(runs), [runs[n][1:] for n in sorted(runs)])
    # data first: every surface is needed only at the data volumes
    data = {(nt, d, r): synthetic_data(f"{base}/n{nt}", runs[nt][1], runs[nt][2], d, r)
            for nt in n_true for d in designs for r in range(reps)}
    V_max = max(V.max() for V, _ in data.values()) * 1.02
    corr_rows, rows, grids = [], [], {}
    fits, surfs = {}, {}
    for m in models:
        f = fit_corrections(m, V0, Vw, mat, alpha, V3, P3)
        fits[m] = f
        corr_rows.append(dict(case=base, model=m, **{k: float(v) for k, v in f.items()}))
        surfs[(m, "none")] = rom_surface(m, V0, Vw, mat, V_max, alpha)
        surfs[(m, "vw")] = rom_surface(m, V0, Vw * f["vw_factor"], mat, V_max, alpha)
        surfs[(m, "ck")] = rom_surface(m, V0, Vw, mat, V_max, alpha, s_k=f["s_k"])
        print(f"{base} {m}: s_c {f['s_c']:.3f}, Vw x {f['vw_factor']:.3f}, (s_c, s_k) ({f['s_c_ck']:.3f}, "
              f"{f['s_k']:.3f}); rmse [mmHg] none {f['rmse_none']/MMHG:.2f} c {f['rmse_c']/MMHG:.2f} "
              f"vw {f['rmse_vw']/MMHG:.2f} ck {f['rmse_ck']/MMHG:.2f}", flush=True)
    for (nt, d, r), (V, P) in data.items():
        P1, D1 = surf3d.at(V, N_GRID)
        w3, lp3, df3 = grid_posterior(P1, D1, V, P)
        post = {("3D", "none"): (w3, boundary_mass(lp3, df3))}
        for m in models:
            for corr in CORRECTIONS:
                Pm, Dm = surfs[(m, "none" if corr in ("none", "c") else corr)].at(V, N_GRID)
                sc = {"none": 1.0, "c": fits[m]["s_c"], "vw": 1.0, "ck": fits[m]["s_c_ck"]}[corr]
                w, lp, df = grid_posterior(Pm, Dm, V, P, scale_c=sc)
                post[(m, corr)] = (w, boundary_mass(lp, df))
        s3 = summarize(w3, nt)
        for (m, corr), (w, edge) in post.items():
            sm = summarize(w, nt)
            hd = hellinger(w, w3)
            for p, axis in (("c", 0), ("k", 1)):
                rows.append(dict(case=base, group="heart" if heart else "lv", aspect=s.get("aspect"),
                                 x=s.get("x"), wall=s.get("wall"),
                                 n_true=nt, design=d, rep=r, model=m, correction=corr, param=p,
                                 truth=sm[p]["truth"], q025=sm[p]["q025"], median=sm[p]["median"],
                                 q975=sm[p]["q975"], covers=sm[p]["covers"], median_3d=s3[p]["median"],
                                 q025_3d=s3[p]["q025"], q975_3d=s3[p]["q975"],
                                 hellinger_marg=hellinger(w.sum(axis=axis), w3.sum(axis=axis)),
                                 hellinger_3d=hd, edge_density=edge))
        if r == 0:
            # marginals of every posterior; the joint only for the example of the figure
            for (m, corr), (w, _) in post.items():
                grids[f"{nt}/{d}/{m}/{corr}/k"] = w.sum(axis=1).astype(np.float32)
                grids[f"{nt}/{d}/{m}/{corr}/c"] = w.sum(axis=0).astype(np.float32)
                if base == EXAMPLE and corr in ("none", "ck"):
                    # weights below 1e-12 of the mode are set to zero (they compress to nothing)
                    grids[f"{nt}/{d}/{m}/{corr}"] = np.where(w > 1e-12 * w.max(), w, 0.0).astype(np.float32)
    grids["n_grid"], grids["logc"] = N_GRID, LOGC
    return corr_rows, rows, grids


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="t2_lv_*_fixed,t3_*")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--designs", default="full")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "uq"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    bases = sorted({os.path.basename(d) for pat in a.cases.split(",")
                    for d in glob.glob(os.path.join(ROOT, "results", "3d", pat)) if os.path.isdir(d)})
    corr_rows, rows = [], []
    for b in bases:
        c, r, g = run_case(b, a.reps, tuple(a.designs.split(",")))
        corr_rows += c
        rows += r
        if g is not None:
            np.savez_compressed(os.path.join(a.out, f"grids_{b}.npz"), **g)
    if rows:
        write_csv(os.path.join(a.out, "corrections.csv"), corr_rows)
        write_csv(os.path.join(a.out, "posteriors.csv"), rows)
        print(len(rows), "rows")


if __name__ == "__main__":
    main()
