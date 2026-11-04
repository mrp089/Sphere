#!/usr/bin/env python3
"""
Re-analysis of the 3D-0D comparison cohort (data/cohort/, November 3, 2026) with the
closures of the roadmap.  Pure numpy; matplotlib for the figures only.

The data: 25 truncated prolate spheroids (endocardial radius R = 2.64 cm; height H and wall
thickness T on a 5 x 5 grid), isotropic HO wall with a = 1.472 kPa, b = 33.39 (the CSV files
give a in dyn/cm^2), haversine pressure to 50 mmHg (1 s loading, 1 s unloading, dt = 0.01 s).
phase1_fits*.csv hold the current 0D model fitted to each 3D curve under four scenarios
(gamma and n free; a and b free with gamma, n at the 3D values; gamma only; n only), and
phase1_fits_pv*.csv hold the 3D pressure-volume curves with the fitted 0D curve of each scenario.

What is computed here (loading branch, least squares in mmHg unless stated):
  * geometry: V0 and Vw of the two-spheroid geometry, gamma_eff, the identity n_3D = 1 + Vw/(3 V0);
  * a check that eq. (current) with the fitted (gamma, n) reproduces the P_0D column;
  * the thick-wall-only prediction of (gamma, n) for each geometry (as cohort_prediction.py);
  * the zero-fit error of the exact thick sphere (closure 1) with V0, Vw, a, b from 3D;
  * one-coefficient repairs: Vw (closure 1), kappa at nominal Vw (closure 3), a kinematic
    exponent n on the thick sphere, an effective exponent b; two-coefficient repairs: (a, b)
    with the geometry fixed (the identifiability metric of the validation design) and the
    current model's (gamma, n) on the loading branch;
  * the local exponent d ln P / d ln V of the 3D curves and of the sphere;
  * a two-degree-of-freedom membrane spheroid (uniform rounding) as a check of closure 4.

Usage:  python3 scripts/cohort_reanalysis.py [--tables DIR] [--figures DIR]
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from thick_sphere_0d import P_thick_sphere, P_thin, P_kappa, lm_fit   # noqa: E402

MMHG = 0.133322                                   # kPa per mmHg
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "cohort")
R_COH = 2.64                                      # cm, endocardial equatorial radius (fixed in the sweep)
DYN = 1e-4                                        # kPa per dyn/cm^2
PROBE = [2.0, 5.0, 10.0, 20.0, 50.0]              # mmHg, where ratios and exponents are tabulated
WINDOWS = [5, 10, 20, 50]                         # mmHg, upper limits of the fitting windows for (a, b)
CORNERS = ["H7_T0.36", "H7_T0.7", "H9.2_T0.36", "H9.2_T0.7"]


# ----------------------------------------------------------------------------- data
def read_csv(name):
    with open(os.path.join(DATA, name)) as fh:
        return list(csv.DictReader(fh))


def load_cohort():
    """One dict per case with the geometry, the four fitted scenarios and the 3D loading curve."""
    scen = {k: read_csv(f) for k, f in [("gn", "phase1_fits.csv"), ("ab", "phase1_fits_D.csv"),
                                        ("g", "phase1_fits_gamma_only.csv"), ("n", "phase1_fits_n_only.csv")]}
    pv = {k: {} for k in scen}
    for k, f in [("gn", "phase1_fits_pv.csv"), ("ab", "phase1_fits_pv_D.csv"),
                 ("g", "phase1_fits_pv_gamma_only.csv"), ("n", "phase1_fits_pv_n_only.csv")]:
        for r in read_csv(f):
            pv[k].setdefault(r["case"], []).append(r)
    cases = []
    for i, row in enumerate(scen["gn"]):
        c = row["case"]
        H, T = float(row["H_cm"]), float(row["T_cm"])
        rows = pv["gn"][c]
        V = np.array([float(r["V_mL"]) for r in rows])
        P = np.array([float(r["P_3D_mmHg"]) for r in rows])
        P0 = np.array([float(r["P_0D_mmHg"]) for r in rows])
        load = np.array([r["branch"] == "loading" for r in rows])
        d = dict(case=c, H=H, T=T, HR=H / R_COH, TR=T / R_COH, V0=float(rows[0]["V0_mL"]),
                 a=float(row["a_3D"]) * DYN, b=float(row["b_3D"]), n3d=float(row["n_3D"]),
                 V=V, P=P, P0=P0, load=load)
        for k in scen:
            s = scen[k][i]
            assert s["case"] == c
            d[k] = dict(gamma=float(s["gamma_0D"]), n=float(s["n_0D"]), a=float(s["a_0D"]) * DYN,
                        b=float(s["b_0D"]), rmse=float(s["rmse_mmHg"]))
            rk = pv[k][c]                                   # the supplied 0D curve of this scenario
            assert len(rk) == len(rows) and abs(float(rk[-1]["V_mL"]) - V[-1]) < 1e-6
            d[k]["P0"] = np.array([float(r["P_0D_mmHg"]) for r in rk])
        cases.append(d)
    return cases


def volumes(R, H, T):
    """Two-spheroid geometry: cavity = half prolate spheroid (R, H) cut at the equator,
    epicardium = spheroid with semi-axes R + T, H + T."""
    V0 = 2 / 3 * np.pi * R**2 * H
    Vw = 2 / 3 * np.pi * ((R + T) ** 2 * (H + T) - R**2 * H)
    return V0, Vw


# ----------------------------------------------------------------------------- fitting
def rmse(x):
    return float(np.sqrt(np.mean(np.asarray(x) ** 2)))


def golden(f, lo, hi, iters=60):
    gr = (np.sqrt(5) - 1) / 2
    c1, c2 = hi - gr * (hi - lo), lo + gr * (hi - lo)
    f1, f2 = f(c1), f(c2)
    for _ in range(iters):
        if f1 < f2:
            hi, c2, f2 = c2, c1, f1
            c1 = hi - gr * (hi - lo)
            f1 = f(c1)
        else:
            lo, c1, f1 = c1, c2, f2
            c2 = lo + gr * (hi - lo)
            f2 = f(c2)
    x = 0.5 * (lo + hi)
    return x, f(x)


def fit1(cost, grid):
    """One-coefficient least squares: coarse grid, then golden-section refinement in the bracket
    around the best grid point (robust to the flat, multimodal landscapes of the geometric fits)."""
    vals = np.array([cost(x) for x in grid])
    k = int(np.argmin(vals))
    lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    x, v = golden(cost, lo, hi)
    return x, v


def lm(resfun, z0, iters=300):
    """Levenberg-Marquardt on unconstrained z (finite-difference Jacobian, ridge-regularized)."""
    z = np.array(z0, float)
    mu = 1e-3
    r = resfun(z)
    c = 0.5 * r @ r
    for _ in range(iters):
        J = np.empty((r.size, z.size))
        for k in range(z.size):
            dz = np.zeros_like(z)
            dz[k] = 1e-6
            J[:, k] = (resfun(z + dz) - r) / 1e-6
        H, g = J.T @ J, J.T @ r
        while True:
            step = np.linalg.solve(H + mu * (np.diag(np.diag(H)) + 1e-12 * np.eye(z.size)), -g)
            rn = resfun(z + step)
            cn = 0.5 * rn @ rn
            if cn < c:
                z, r, c = z + step, rn, cn
                mu = max(mu / 3, 1e-12)
                break
            mu *= 5
            if mu > 1e12:
                return z, c
        if np.linalg.norm(step) < 1e-10:
            break
    return z, c


def P_thick_n(V, V0, Vw, a, b, n):
    """Exact thick sphere with a kinematic exponent: the sphere's volume is V_s = V0 (V/V0)^(1/n)."""
    return P_thick_sphere(V0 * (np.asarray(V) / V0) ** (1 / n), V0, Vw, a, b)


def local_exponent(V, P, Vq, h=3):
    """d ln P / d ln V of a sampled curve at the volumes Vq (central differences over +/- h samples)."""
    out = []
    for v in Vq:
        i = int(np.argmin(np.abs(V - v)))
        j0, j1 = max(i - h, 1), min(i + h, len(V) - 1)
        out.append(np.log(P[j1] / P[j0]) / np.log(V[j1] / V[j0]))
    return np.array(out)


def predict_thick_only(V0, Vw, a, b, Pmax=50.0 * MMHG, npts=60):
    """(gamma, n) the current model returns when fitted to the exact thick sphere of the same
    volumes inflated to Pmax with the same material (cohort_prediction.py, per geometry)."""
    lo, hi = V0 * 1.0001, V0 * 4.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if P_thick_sphere(np.array([mid]), V0, Vw, a, b)[0] < Pmax:
            lo = mid
        else:
            hi = mid
    V = np.linspace(V0, lo, npts)
    P = P_thick_sphere(V, V0, Vw, a, b)
    (g, n), _ = lm_fit(lambda x: (P_thin(V, V0, x[0], x[1], a, b) - P) / P.max(), [0.1, 1.0])
    return g, n, lo / V0


# ----------------------------------------------------------------------------- closure 4 check
_X64, _W64 = np.polynomial.legendre.leggauss(64)
_PHI, _WPHI = 0.25 * np.pi * (_X64 + 1), 0.25 * np.pi * _W64      # phi in [0, pi/2]


def membrane_spheroid(R, H, T, a, b, Vratios, tprof=None):
    """Two-degree-of-freedom membrane half spheroid: reference thickness T (times the profile
    tprof(phi), uniform by default) on the cavity surface, deformed shape a spheroid with
    semi-axes lc R and ll H (circumferential stretch lc, meridional stretch from the mapping),
    energy minimized over the shape at fixed volume, P = dE/dV.  Returns P [kPa], lc, ll for
    each V/V0 and the membrane wall volume."""
    s, c = np.sin(_PHI), np.cos(_PHI)
    g = np.sqrt(R**2 * c**2 + H**2 * s**2)
    t = T * (np.ones_like(s) if tprof is None else tprof(_PHI))
    dA = 2 * np.pi * R * s * g
    Vw = float(np.sum(_WPHI * dA * t))
    V0 = 2 / 3 * np.pi * R**2 * H

    def energy(lc, ll):
        lm_ = np.sqrt(lc**2 * R**2 * c**2 + ll**2 * H**2 * s**2) / g
        lr = 1 / (lm_ * lc)
        W = a / (2 * b) * (np.exp(b * (lm_**2 + lc**2 + lr**2 - 3)) - 1)
        return float(np.sum(_WPHI * dA * t * W))

    def emin(V):
        f = lambda lc: energy(lc, V / (2 / 3 * np.pi * lc**2 * R**2 * H))
        lc, e = golden(f, 0.95, 1.6, 80)
        return e, lc, V / (2 / 3 * np.pi * lc**2 * R**2 * H)

    out = []
    for vr in Vratios:
        V, dV = vr * V0, 1e-4 * V0
        _, lc, ll = emin(V)
        out.append(((emin(V + dV)[0] - emin(V - dV)[0]) / (2 * dV), lc, ll))
    return np.array(out), V0, Vw


# ----------------------------------------------------------------------------- analysis
def analyze(d):
    a, b, V0 = d["a"], d["b"], d["V0"]
    V0g, Vw = volumes(R_COH, d["H"], d["T"])
    d["V0g"], d["Vw"] = V0g, Vw
    d["geff"] = (1 + Vw / V0) ** (1 / 3) - 1
    d["n3d_id"] = 1 + Vw / (3 * V0g)                                # the CSV's n_3D, to its 4 decimals
    # the current model with the fitted (gamma, n) must reproduce the P_0D column
    d["check_thin"] = float(np.max(np.abs(P_thin(d["V"], V0, d["gn"]["gamma"], d["gn"]["n"], a, b) / MMHG - d["P0"])))
    # hysteresis of the 3D data: volume difference between the branches at equal pressure
    Vl, Pl = d["V"][d["load"]], d["P"][d["load"]]
    Vu, Pu = d["V"][~d["load"]][::-1], d["P"][~d["load"]][::-1]
    Pq = np.linspace(1.0, 49.0, 97)
    d["hyst"] = float(np.max(np.abs(np.interp(Pq, Pl, Vl) - np.interp(Pq, Pu, Vu))) / V0)
    d["vmax"] = Vl[-1] / V0
    # thick-wall-only prediction for this geometry
    d["g_pred"], d["n_pred"], d["vmax_pred"] = predict_thick_only(V0, Vw, a, b)
    # zero fit of closure 1
    Ps = P_thick_sphere(Vl, V0, Vw, a, b) / MMHG
    d["zero_rmse"] = rmse(Ps - Pl)
    d["zero_e0"] = float(np.linalg.norm(Ps - Pl) / np.linalg.norm(Pl))
    d["zero_max"] = float(np.max(np.abs(Ps - Pl)))
    idx = [int(np.argmin(np.abs(Pl - p))) for p in PROBE]
    d["ratio"] = Ps[idx] / Pl[idx]                              # P_sphere / P_3D at PROBE
    d["expo3d"] = local_exponent(Vl, Pl, Vl[idx])
    d["expo_sph"] = local_exponent(Vl, Ps, Vl[idx])
    # one-coefficient repairs
    cost = lambda f: rmse(f / MMHG - Pl)
    d["vw_fit"], d["vw_rmse"] = fit1(lambda x: cost(P_thick_sphere(Vl, V0, x * Vw, a, b)), np.logspace(-1.5, 1.0, 51))
    d["vw_fit"] *= Vw
    # kappa: the misfit has two shallow minima (near the sphere and above the cylinder) with the
    # cylinder itself a maximum, so the landscape is stored and the upper branch is reported
    d["kappa_grid"] = np.linspace(1 / 3, 0.8, 29)
    d["kappa_cost"] = np.array([cost(P_kappa(Vl, V0, Vw, a, b, x)) for x in d["kappa_grid"]])
    d["kappa_fit"], d["kappa_rmse"] = fit1(lambda x: cost(P_kappa(Vl, V0, Vw, a, b, x)), np.linspace(0.5, 1.0, 26))
    d["kappa_lo"], d["kappa_lo_rmse"] = fit1(lambda x: cost(P_kappa(Vl, V0, Vw, a, b, x)), np.linspace(1 / 3, 0.5, 35))
    d["kappa_half_rmse"] = cost(P_kappa(Vl, V0, Vw, a, b, 0.5))
    d["nthick_fit"], d["nthick_rmse"] = fit1(lambda x: cost(P_thick_n(Vl, V0, Vw, a, b, x)), np.linspace(0.7, 2.0, 53))
    d["b_fit"], d["b_rmse"] = fit1(lambda x: cost(P_thick_sphere(Vl, V0, Vw, a, x)), np.linspace(10, 45, 71))
    # two-coefficient repairs
    z, _ = lm(lambda z: (P_thick_sphere(Vl, V0, Vw, np.exp(z[0]), np.exp(z[1])) / MMHG - Pl) / 50, [np.log(2.0), np.log(25.0)])
    d["a_fit"], d["b2_fit"] = float(np.exp(z[0])), float(np.exp(z[1]))
    d["ab_rmse"] = cost(P_thick_sphere(Vl, V0, Vw, d["a_fit"], d["b2_fit"]))
    z, _ = lm(lambda z: (P_thin(Vl, V0, np.exp(z[0]), np.exp(z[1]), a, b) / MMHG - Pl) / 50, [np.log(0.25), np.log(1.3)])
    d["gl_fit"], d["nl_fit"] = float(np.exp(z[0])), float(np.exp(z[1]))
    d["gn_rmse_load"] = cost(P_thin(Vl, V0, d["gl_fit"], d["nl_fit"], a, b))
    # is the effective material a convention error?  A consistent error would give the same
    # (a, b) whatever the pressure window; a structural mismatch gives a pair that drifts.
    d["win"] = {}
    for pmax in WINDOWS:
        m = Pl <= pmax
        z, _ = lm(lambda z: (P_thick_sphere(Vl[m], V0, Vw, np.exp(z[0]), np.exp(z[1])) / MMHG - Pl[m]) / pmax,
                  [np.log(2.0), np.log(25.0)])
        ae, be = float(np.exp(z[0])), float(np.exp(z[1]))
        d["win"][pmax] = (ae / a, be / b, rmse(P_thick_sphere(Vl[m], V0, Vw, ae, be) / MMHG - Pl[m]))
    m = (Pl >= 0.3) & (Pl <= 1.5)
    d["ab_low"] = float(np.mean(P_thick_sphere(Vl[m], V0, Vw, d["a_fit"], d["b2_fit"]) / MMHG / Pl[m]))
    d["zero_low"] = float(np.mean(P_thick_sphere(Vl[m], V0, Vw, a, b) / MMHG / Pl[m]))
    # why a factor of 2 in a_hat: in the sphere's own exponential coordinate g = ln(P_sphere/P_NH)/b
    # (P_NH = the same sphere with b -> 0) the sphere is the line b g through the origin and the fitted
    # sphere is close to the line ln(a_hat/a) + b_hat g.  Where the fitted sphere crosses the 3D curve
    # (V_c, near the top of the window), a_hat Phi_bhat = P_3D = a Phi_b / Pi_c, so exactly
    #     ln(a_hat/a) = ln[Phi_b(V_c)/Phi_bhat(V_c)] - ln Pi_c  ~  (b - b_hat) g_c - ln Pi_c.
    m = Pl >= 0.3
    V, P = Vl[m], Pl[m]
    PNH = P_thick_sphere(V, V0, Vw, a, 0.0) / MMHG
    Psph = P_thick_sphere(V, V0, Vw, a, b) / MMHG
    Pfit = P_thick_sphere(V, V0, Vw, d["a_fit"], d["b2_fit"]) / MMHG
    d["ridge_g"], d["ridge_y3d"], d["ridge_yfit"] = np.log(Psph / PNH) / b, np.log(P / PNH), np.log(Pfit / PNH)
    d["ridge_P"] = P
    diff = Pfit - P
    cross = np.where(np.sign(diff[:-1]) != np.sign(diff[1:]))[0]
    ic = int(cross[-1]) if len(cross) else len(P) - 1
    d["ridge_Pc"], d["ridge_gc"] = float(P[ic]), float(d["ridge_g"][ic])
    d["ridge_t1"] = float(np.log(Psph[ic] * MMHG / P_thick_sphere(V[ic:ic + 1], V0, Vw, a, d["b2_fit"])[0]))   # ln Phi_b - ln Phi_bhat
    d["ridge_t2"] = float(-np.log(Psph[ic] / P[ic]))                                                       # -ln Pi_c
    return d


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def linfit2(x1, x2, y):
    """y = c0 + c1 x1 + c2 x2 by least squares; returns coefficients and the residual rms."""
    A = np.c_[np.ones_like(x1), x1, x2]
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    return c, rmse(A @ c - y)


def run(tables_dir=None, figures_dir=None):
    cases = [analyze(d) for d in load_cohort()]
    col = lambda k: np.array([d[k] for d in cases])
    sc = lambda s, k: np.array([d[s][k] for d in cases])
    HR, TR, geff = col("HR"), col("TR"), col("geff")
    g_obs, n_obs, r_obs = sc("gn", "gamma"), sc("gn", "n"), sc("gn", "rmse")
    g_pred, n_pred = col("g_pred"), col("n_pred")
    ratio = np.vstack(col("ratio"))
    a3, b3 = cases[0]["a"], cases[0]["b"]
    assert all(abs(d["a"] - a3) < 1e-12 and d["b"] == b3 for d in cases)

    print(f"cohort: {len(cases)} cases, R = {R_COH} cm, H = {sorted(set(col('H').tolist()))} cm, T = {sorted(set(col('T').tolist()))} cm")
    print(f"material a = {a3:.3f} kPa (CSV: dyn/cm^2), b = {b3}; V0 (3D) vs two-spheroid: max rel. diff "
          f"{np.max(np.abs(col('V0') / col('V0g') - 1)) * 100:.2f} %")
    print(f"n_3D = 1 + Vw/(3 V0): max |diff| = {np.max(np.abs(col('n3d') - col('n3d_id'))):.1e}; "
          f"gamma_eff = {geff.min():.3f}-{geff.max():.3f}, gamma_eff/(T/R) = {(geff/TR).min():.2f}-{(geff/TR).max():.2f}")
    chk_all = max(float(np.max(np.abs(P_thin(d["V"], d["V0"], d[k]["gamma"], d[k]["n"], d[k]["a"], d[k]["b"]) / MMHG - d[k]["P0"])))
                  for d in cases for k in ("gn", "ab", "g", "n"))
    print(f"all four supplied 0D curves reproduce eq. (current) with their supplied parameters to {chk_all:.3f} mmHg")
    gn_ab = max(float(np.max(np.abs(d["gn"]["P0"] - d["ab"]["P0"]))) for d in cases)
    print(f"supplied (gamma, n)-free and (a, b)-free curves differ by at most {gn_ab:.3f} mmHg")
    print(f"current model with the fitted (gamma, n) reproduces P_0D to {np.max(col('check_thin')):.3f} mmHg; "
          f"3D hysteresis (branch volume difference at equal P) up to {100*np.max(col('hyst')):.2f} % of V0")
    print(f"V/V0 at 50 mmHg: 3D {col('vmax').min():.3f}-{col('vmax').max():.3f}, thick sphere {col('vmax_pred').min():.3f}-{col('vmax_pred').max():.3f}")
    print("\nobserved map (gamma, n free; RMSE over both branches from the CSV):")
    cg, rg = linfit2(TR, HR, g_obs)
    cn, rn = linfit2(TR, HR, n_obs)
    print(f"  gamma_0D = {cg[0]:.3f} + {cg[1]:.3f} T/R + {cg[2]:.4f} H/R   (rms {rg:.4f}; Spearman vs T/R {spearman(TR, g_obs):.2f}, vs H/R {spearman(HR, g_obs):.2f})")
    print(f"  n_0D     = {cn[0]:.3f} + {cn[1]:.3f} T/R + {cn[2]:.4f} H/R   (rms {rn:.4f}; Spearman vs T/R {spearman(TR, n_obs):.2f}, vs H/R {spearman(HR, n_obs):.2f})")
    print(f"  gamma_0D/gamma_eff = {(g_obs/geff).min():.2f}-{(g_obs/geff).max():.2f}, RMSE {r_obs.min():.2f}-{r_obs.max():.2f} mmHg")
    cgp, _ = linfit2(TR, HR, g_pred)
    print(f"thick-wall-only prediction: gamma = {g_pred.min():.3f}-{g_pred.max():.3f} (= {cgp[0]:.3f} + {cgp[1]:.3f} T/R + {cgp[2]:.4f} H/R), "
          f"n = {n_pred.min():.2f}-{n_pred.max():.2f}; observed/predicted gamma {(g_obs/g_pred).min():.1f}-{(g_obs/g_pred).max():.1f}")
    for k, lab in [("ab", "(a, b) free, gamma, n at 3D values"), ("g", "gamma only (n = n_3D)"), ("n", "n only (gamma = T/R)")]:
        print(f"  scenario {lab}: RMSE {sc(k,'rmse').min():.2f}-{sc(k,'rmse').max():.2f} mmHg; "
              f"gamma {sc(k,'gamma').min():.3f}-{sc(k,'gamma').max():.3f}, n {sc(k,'n').min():.3f}-{sc(k,'n').max():.3f}, "
              f"a {sc(k,'a').min():.2f}-{sc(k,'a').max():.2f} kPa, b {sc(k,'b').min():.1f}-{sc(k,'b').max():.1f}")
    print("\nzero fit of closure 1 (V0, Vw, a, b from 3D), loading branch:")
    print(f"  RMSE {col('zero_rmse').min():.1f}-{col('zero_rmse').max():.1f} mmHg, e0 {col('zero_e0').min():.2f}-{col('zero_e0').max():.2f}, "
          f"P_sphere/P_3D at {PROBE} mmHg: " + ", ".join(f"{ratio[:, j].min():.2f}-{ratio[:, j].max():.2f}" for j in range(len(PROBE))))
    ex3, exs = np.vstack(col("expo3d")), np.vstack(col("expo_sph"))
    print("  local exponent d ln P/d ln V at the probes: 3D " + ", ".join(f"{ex3[:, j].min():.0f}-{ex3[:, j].max():.0f}" for j in range(len(PROBE)))
          + "; sphere " + ", ".join(f"{exs[:, j].min():.0f}-{exs[:, j].max():.0f}" for j in range(len(PROBE))))
    print("one-coefficient repairs (RMSE, mmHg):")
    print(f"  Vw free:        Vw/Vw_nom {(col('vw_fit')/col('Vw')).min():.2f}-{(col('vw_fit')/col('Vw')).max():.2f}, RMSE {col('vw_rmse').min():.2f}-{col('vw_rmse').max():.2f}")
    print(f"  kappa (nom Vw), branch >= 1/2: kappa {col('kappa_fit').min():.3f}-{col('kappa_fit').max():.3f}, RMSE {col('kappa_rmse').min():.2f}-{col('kappa_rmse').max():.2f}; "
          f"branch <= 1/2: kappa {col('kappa_lo').min():.3f}-{col('kappa_lo').max():.3f}, RMSE {col('kappa_lo_rmse').min():.2f}-{col('kappa_lo_rmse').max():.2f}; "
          f"at kappa = 1/2: RMSE {col('kappa_half_rmse').min():.2f}-{col('kappa_half_rmse').max():.2f}")
    print(f"  n on thick:     n {col('nthick_fit').min():.3f}-{col('nthick_fit').max():.3f}, RMSE {col('nthick_rmse').min():.2f}-{col('nthick_rmse').max():.2f}")
    print(f"  b effective:    b {col('b_fit').min():.1f}-{col('b_fit').max():.1f}, RMSE {col('b_rmse').min():.2f}-{col('b_rmse').max():.2f}")
    print("two-coefficient repairs:")
    print(f"  (a, b), geometry fixed: a/a {(col('a_fit')/a3).min():.2f}-{(col('a_fit')/a3).max():.2f}, b/b {(col('b2_fit')/b3).min():.2f}-{(col('b2_fit')/b3).max():.2f}, "
          f"RMSE {col('ab_rmse').min():.2f}-{col('ab_rmse').max():.2f}")
    print(f"  (gamma, n) thin, loading branch: gamma {col('gl_fit').min():.3f}-{col('gl_fit').max():.3f}, n {col('nl_fit').min():.2f}-{col('nl_fit').max():.2f}, "
          f"RMSE {col('gn_rmse_load').min():.2f}-{col('gn_rmse_load').max():.2f}")
    # one effective (a, b) for the whole cohort (closure 1 at the nominal geometries): stability across geometry
    def joint_res(z):
        return np.concatenate([(P_thick_sphere(d["V"][d["load"]], d["V0"], d["Vw"], np.exp(z[0]), np.exp(z[1])) / MMHG
                                - d["P"][d["load"]]) / 50 for d in cases])
    z, _ = lm(joint_res, [np.log(2.0), np.log(25.0)])
    a_joint, b_joint = float(np.exp(z[0])), float(np.exp(z[1]))
    joint_rmse = np.array([rmse(P_thick_sphere(d["V"][d["load"]], d["V0"], d["Vw"], a_joint, b_joint) / MMHG - d["P"][d["load"]]) for d in cases])
    print(f"  one (a, b) for all 25 cases, closure 1: a/a {a_joint/a3:.2f}, b/b {b_joint/b3:.2f}, RMSE per case {joint_rmse.min():.2f}-{joint_rmse.max():.2f}")
    win = {p: np.array([d["win"][p] for d in cases]) for p in WINDOWS}
    for p in WINDOWS:
        print(f"  (a, b) of closure 1 fitted on P <= {p:2d} mmHg: a/a {win[p][:,0].min():.2f}-{win[p][:,0].max():.2f}, "
              f"b/b {win[p][:,1].min():.2f}-{win[p][:,1].max():.2f}, RMSE {win[p][:,2].min():.2f}-{win[p][:,2].max():.2f}")
    print(f"  pressure ratio at 0.3-1.5 mmHg: zero fit {col('zero_low').min():.2f}-{col('zero_low').max():.2f}, "
          f"(a, b) pair of the 0-50 window {col('ab_low').min():.2f}-{col('ab_low').max():.2f}")
    t1, t2, gc_ = col("ridge_t1"), col("ridge_t2"), col("ridge_gc")
    print(f"  why a_hat/a ~ 2: at the crossing (P_c = {col('ridge_Pc').min():.1f}-{col('ridge_Pc').max():.1f} mmHg, g_c = {gc_.min():.3f}-{gc_.max():.3f}) "
          f"ln(a_hat/a) = {t1.min():.2f}-{t1.max():.2f} [exponent deficit] + ({t2.min():.2f}-{t2.max():.2f}) [-ln Pi_c] = {(t1+t2).min():.2f}-{(t1+t2).max():.2f}; "
          f"check vs ln(a_hat/a) = {np.log(col('a_fit')/a3).min():.2f}-{np.log(col('a_fit')/a3).max():.2f}, max |diff| {np.max(np.abs(t1+t2-np.log(col('a_fit')/a3))):.1e}")
    cnn, rnn = linfit2(TR, HR, sc("n", "n"))
    print(f"  n-only scenario: n = {cnn[0]:.3f} + {cnn[1]:.3f} T/R + {cnn[2]:.4f} H/R (rms {rnn:.4f})")
    # closure 4 check: uniform-rounding membrane spheroid vs the membrane sphere of equal volumes
    memb = {}
    for d in cases:
        if d["case"] in CORNERS:
            Vl, Pl = d["V"][d["load"]], d["P"][d["load"]]
            idx = [int(np.argmin(np.abs(Pl - p))) for p in PROBE]
            vr = Vl[idx] / d["V0"]
            res, V0m, Vwm = membrane_spheroid(R_COH, d["H"], d["T"], a3, b3, vr)
            Rs = (3 * V0m / (4 * np.pi)) ** (1 / 3)
            Psph = P_thin(vr * V0m, V0m, Vwm / (4 * np.pi * Rs**3), 1.0, a3, b3)
            memb[d["case"]] = dict(ratio=res[:, 0] / Psph, lc=res[:, 1], ll=res[:, 2], Vw=Vwm, r3d=res[:, 0] / MMHG / Pl[idx])
    print("membrane spheroid (uniform rounding) / membrane sphere, same V0 and Vw, at the probes:")
    for c in CORNERS:
        print(f"  {c:11s}: " + ", ".join(f"{x:.2f}" for x in memb[c]["ratio"]) + f"   (lc {memb[c]['lc'][-1]:.3f}, ll {memb[c]['ll'][-1]:.3f} at 50 mmHg)")
    out = dict(cases=cases, memb=memb, cg=cg, cn=cn, rg=rg, rn=rn, cgp=cgp, a3=a3, b3=b3, chk_all=chk_all, gn_ab=gn_ab,
               a_joint=a_joint, b_joint=b_joint, joint_rmse=joint_rmse, cnn=cnn, rnn=rnn, win=win)
    if tables_dir:
        write_tables(tables_dir, out)
    if figures_dir:
        write_figures(figures_dir, out)
    return out


# ----------------------------------------------------------------------------- tables
def write_tables(outdir, o):
    os.makedirs(outdir, exist_ok=True)
    cases = o["cases"]
    col = lambda k: np.array([d[k] for d in cases])
    sc = lambda s, k: np.array([d[s][k] for d in cases])
    a3, b3 = o["a3"], o["b3"]
    HR, TR, geff = col("HR"), col("TR"), col("geff")
    g_obs, n_obs, r_obs = sc("gn", "gamma"), sc("gn", "n"), sc("gn", "rmse")
    ratio = np.vstack(col("ratio"))
    ex3, exs = np.vstack(col("expo3d")), np.vstack(col("expo_sph"))
    hdr = "% generated by scripts/cohort_reanalysis.py -- do not edit\n"

    # --- observed map vs the thick-wall-only prediction, per case
    with open(os.path.join(outdir, "cohort_observed.tex"), "w") as f:
        f.write(hdr)
        f.write("\\begin{tabular}{l rr rr rr rrr rr}\n\\toprule\n")
        f.write(" & & & \\multicolumn{2}{c}{descriptors} & \\multicolumn{2}{c}{thick-wall only} & \\multicolumn{3}{c}{$\\gamma, n$ free} & \\multicolumn{2}{c}{$a, b$ free} \\\\\n")
        f.write("\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-10}\\cmidrule(lr){11-12}\n")
        f.write("case & $H/R$ & $T/R$ & $\\gamma_{\\mathrm{eff}}$ & $n_{3\\mathrm{D}}$ & $\\gamma$ & $n$ & $\\gamma_{0\\mathrm{D}}$ & $n_{0\\mathrm{D}}$ & RMSE & $\\hat a/a$ & $\\hat b/b$ \\\\\n\\midrule\n")
        for d in cases:
            f.write(f"{d['case'].replace('_', ' ')} & {d['HR']:.2f} & {d['TR']:.3f} & {d['geff']:.3f} & {d['n3d']:.3f} & "
                    f"{d['g_pred']:.3f} & {d['n_pred']:.2f} & {d['gn']['gamma']:.3f} & {d['gn']['n']:.2f} & {d['gn']['rmse']:.2f} & "
                    f"{d['ab']['a']/a3:.2f} & {d['ab']['b']/b3:.2f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    # --- closure refits, per case
    with open(os.path.join(outdir, "cohort_refits.tex"), "w") as f:
        f.write(hdr)
        f.write("\\begin{tabular}{l rrr rr rr rr rr rrr}\n\\toprule\n")
        f.write(" & \\multicolumn{3}{c}{zero fit, closure 1} & \\multicolumn{2}{c}{$\\Vw$ free} & \\multicolumn{2}{c}{$\\kappa \\ge 1/2$} & \\multicolumn{2}{c}{$n$ on sphere} & \\multicolumn{2}{c}{$b$ eff.} & \\multicolumn{3}{c}{$(a, b)$ eff.} \\\\\n")
        f.write("\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\\cmidrule(lr){11-12}\\cmidrule(lr){13-15}\n")
        f.write("case & RMSE & $\\Pi_{5}$ & $\\Pi_{50}$ & $\\Vw/\\Vw^{\\mathrm{nom}}$ & RMSE & $\\kappa$ & RMSE & $n$ & RMSE & $\\hat b/b$ & RMSE & $\\hat a/a$ & $\\hat b/b$ & RMSE \\\\\n\\midrule\n")
        for d in cases:
            f.write(f"{d['case'].replace('_', ' ')} & {d['zero_rmse']:.1f} & {d['ratio'][1]:.2f} & {d['ratio'][4]:.2f} & "
                    f"{d['vw_fit']/d['Vw']:.2f} & {d['vw_rmse']:.2f} & {d['kappa_fit']:.3f} & {d['kappa_rmse']:.2f} & "
                    f"{d['nthick_fit']:.3f} & {d['nthick_rmse']:.2f} & {d['b_fit']/b3:.2f} & {d['b_rmse']:.2f} & "
                    f"{d['a_fit']/a3:.2f} & {d['b2_fit']/b3:.2f} & {d['ab_rmse']:.2f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    # --- summary of all fits (ranges over the cohort)
    rng = lambda x, fmt: f"{fmt.format(np.min(x))}--{fmt.format(np.max(x))}"
    rows = [
        ("current model, $\\gamma$ and $n$ free (CSV, both branches)", "$\\gamma, n$", f"$\\gamma$ {rng(g_obs, '{:.3f}')}, $n$ {rng(n_obs, '{:.2f}')}", rng(r_obs, "{:.2f}")),
        ("current model, $a$ and $b$ free, $\\gamma = T/R$, $n = n_{3\\mathrm{D}}$ (CSV)", "$a, b$", f"$\\hat a/a$ {rng(sc('ab','a')/a3, '{:.2f}')}, $\\hat b/b$ {rng(sc('ab','b')/b3, '{:.2f}')}", rng(sc("ab", "rmse"), "{:.2f}")),
        ("current model, $\\gamma$ only, $n = n_{3\\mathrm{D}}$ (CSV)", "$\\gamma$", f"$\\gamma$ {rng(sc('g','gamma'), '{:.3f}')}", rng(sc("g", "rmse"), "{:.2f}")),
        ("current model, $n$ only, $\\gamma = T/R$ (CSV)", "$n$", f"$n$ {rng(sc('n','n'), '{:.2f}')}", rng(sc("n", "rmse"), "{:.2f}")),
        ("current model, $\\gamma$ and $n$ free (loading branch)", "$\\gamma, n$", f"$\\gamma$ {rng(col('gl_fit'), '{:.3f}')}, $n$ {rng(col('nl_fit'), '{:.2f}')}", rng(col("gn_rmse_load"), "{:.2f}")),
        ("closure 1, zero fit ($V_0$, $\\Vw$, $a$, $b$ from 3D)", "none", f"$\\Pi_{{50}}$ {rng(ratio[:,4], '{:.2f}')}", rng(col("zero_rmse"), "{:.1f}")),
        ("closure 1, $\\Vw$ free", "$\\Vw$", f"$\\Vw/\\Vw^{{\\mathrm{{nom}}}}$ {rng(col('vw_fit')/col('Vw'), '{:.2f}')}", rng(col("vw_rmse"), "{:.2f}")),
        ("closure 3, $\\kappa \\ge 1/2$ branch, nominal $\\Vw$", "$\\kappa$", f"$\\kappa$ {rng(col('kappa_fit'), '{:.2f}')}", rng(col("kappa_rmse"), "{:.2f}")),
        ("closure 1 with kinematic exponent, nominal $\\Vw$", "$n$", f"$n$ {rng(col('nthick_fit'), '{:.2f}')}", rng(col("nthick_rmse"), "{:.2f}")),
        ("closure 1, $b$ free, nominal geometry", "$b$", f"$\\hat b/b$ {rng(col('b_fit')/b3, '{:.2f}')}", rng(col("b_rmse"), "{:.2f}")),
        ("closure 1, $a$ and $b$ free, nominal geometry", "$a, b$", f"$\\hat a/a$ {rng(col('a_fit')/a3, '{:.2f}')}, $\\hat b/b$ {rng(col('b2_fit')/b3, '{:.2f}')}", rng(col("ab_rmse"), "{:.2f}")),
        ("closure 1, one $(a, b)$ for all 25 cases", "$a, b$", f"$\\hat a/a$ {o['a_joint']/a3:.2f}, $\\hat b/b$ {o['b_joint']/b3:.2f}", rng(o["joint_rmse"], "{:.2f}")),
    ]
    with open(os.path.join(outdir, "cohort_summary.tex"), "w") as f:
        f.write(hdr)
        f.write("\\begin{tabular}{l l l r}\n\\toprule\nmodel and scenario & free & fitted values over the cohort & RMSE [mmHg] \\\\\n\\midrule\n")
        for r in rows:
            f.write(" & ".join(r) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    # --- local exponents at the probes (ranges over the cohort)
    with open(os.path.join(outdir, "cohort_exponent.tex"), "w") as f:
        f.write(hdr)
        f.write("\\begin{tabular}{l " + "r" * len(PROBE) + "}\n\\toprule\n$P_{3\\mathrm{D}}$ [mmHg] & " + " & ".join(f"{p:g}" for p in PROBE) + " \\\\\n\\midrule\n")
        f.write("$V/V_0$ (3D) & " + " & ".join(rng(np.vstack([d['V'][d['load']][[int(np.argmin(np.abs(d['P'][d['load']] - p))) for p in PROBE]] / d['V0'] for d in cases])[:, j], "{:.2f}") for j in range(len(PROBE))) + " \\\\\n")
        f.write("$\\Pi = P_{\\mathrm{sphere}}/P_{3\\mathrm{D}}$ & " + " & ".join(rng(ratio[:, j], "{:.2f}") for j in range(len(PROBE))) + " \\\\\n")
        f.write("$\\dd\\ln P/\\dd\\ln V$, 3D & " + " & ".join(rng(ex3[:, j], "{:.0f}") for j in range(len(PROBE))) + " \\\\\n")
        f.write("$\\dd\\ln P/\\dd\\ln V$, exact sphere & " + " & ".join(rng(exs[:, j], "{:.0f}") for j in range(len(PROBE))) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    # --- window dependence of the effective material
    with open(os.path.join(outdir, "cohort_windows.tex"), "w") as f:
        f.write(hdr)
        f.write("\\begin{tabular}{l rrr}\n\\toprule\nfitting window [mmHg] & $\\hat a/a$ & $\\hat b/b$ & RMSE [mmHg] \\\\\n\\midrule\n")
        for p in WINDOWS:
            wv = o["win"][p]
            f.write(f"0--{p} & {rng(wv[:, 0], '{:.2f}')} & {rng(wv[:, 1], '{:.2f}')} & {rng(wv[:, 2], '{:.2f}')} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    # --- numbers
    m = o["memb"]
    memb_ratio = np.array([m[c]["ratio"] for c in CORNERS])
    with open(os.path.join(outdir, "cohort_reanalysis_numbers.tex"), "w") as f:
        f.write(hdr)
        w = lambda name, val: f.write(f"\\newcommand{{\\{name}}}{{{val}}}\n")
        w("numCRa", f"{a3:.3f}")
        w("numCRb", f"{b3:g}")
        w("numCRncases", f"{len(cases)}")
        w("numCRVzeroDiff", f"{np.max(np.abs(col('V0')/col('V0g')-1))*100:.2f}")
        w("numCRnIdent", f"{np.max(np.abs(col('n3d')-col('n3d_id'))):.0e}".replace("e-0", "\\times 10^{-").replace("e-", "\\times 10^{-") + "}")
        w("numCRGeffMin", f"{geff.min():.3f}"); w("numCRGeffMax", f"{geff.max():.3f}")
        w("numCRGeffRatioMin", f"{(geff/TR).min():.2f}"); w("numCRGeffRatioMax", f"{(geff/TR).max():.2f}")
        w("numCRVwRatioMin", f"{(col('Vw')/col('V0')).min():.2f}"); w("numCRVwRatioMax", f"{(col('Vw')/col('V0')).max():.2f}")
        w("numCRcheckThin", f"{np.max(col('check_thin')):.2f}")
        w("numCRcheckAll", f"{o['chk_all']:.2f}")
        w("numCRgnabDiff", f"{o['gn_ab']:.2f}")
        w("numCRhyst", f"{100*np.max(col('hyst')):.1f}")
        w("numCRvmaxMin", f"{col('vmax').min():.2f}"); w("numCRvmaxMax", f"{col('vmax').max():.2f}")
        w("numCRvmaxPredMin", f"{col('vmax_pred').min():.2f}"); w("numCRvmaxPredMax", f"{col('vmax_pred').max():.2f}")
        w("numCRgObsMin", f"{g_obs.min():.3f}"); w("numCRgObsMax", f"{g_obs.max():.3f}")
        w("numCRnObsMin", f"{n_obs.min():.2f}"); w("numCRnObsMax", f"{n_obs.max():.2f}")
        w("numCRrObsMin", f"{r_obs.min():.2f}"); w("numCRrObsMax", f"{r_obs.max():.2f}")
        w("numCRgPredMin", f"{col('g_pred').min():.3f}"); w("numCRgPredMax", f"{col('g_pred').max():.3f}")
        w("numCRnPredMin", f"{col('n_pred').min():.2f}"); w("numCRnPredMax", f"{col('n_pred').max():.2f}")
        w("numCRgObsOverPredMin", f"{(g_obs/col('g_pred')).min():.1f}"); w("numCRgObsOverPredMax", f"{(g_obs/col('g_pred')).max():.1f}")
        w("numCRgObsOverEffMin", f"{(g_obs/geff).min():.1f}"); w("numCRgObsOverEffMax", f"{(g_obs/geff).max():.1f}")
        cg, cn, cgp = o["cg"], o["cn"], o["cgp"]
        w("numCRgFitSlope", f"{cg[1]:.2f}"); w("numCRgFitRms", f"{o['rg']:.3f}")
        w("numCRnFitRms", f"{o['rn']:.3f}")
        w("numCRgPredSlope", f"{cgp[1]:.2f}")
        sgn = lambda x, fmt: ("+ " if x >= 0 else "- ") + fmt.format(abs(x))
        w("numCRgFitEq", f"{cg[0]:.3f} {sgn(cg[1], '{:.2f}')}\\,T/R {sgn(cg[2], '{:.3f}')}\\,H/R")
        w("numCRnFitEq", f"{cn[0]:.2f} {sgn(cn[1], '{:.2f}')}\\,T/R {sgn(cn[2], '{:.3f}')}\\,H/R")
        w("numCRgPredEq", f"{cgp[0]:.3f} {sgn(cgp[1], '{:.2f}')}\\,T/R {sgn(cgp[2], '{:.3f}')}\\,H/R")
        w("numCRrhoGT", f"{spearman(TR, g_obs):.2f}"); w("numCRrhoGH", f"{spearman(HR, g_obs):.2f}")
        w("numCRrhoNT", f"{spearman(TR, n_obs):.2f}"); w("numCRrhoNH", f"{spearman(HR, n_obs):.2f}")
        for k, tag in [("ab", "AB"), ("g", "G"), ("n", "N")]:
            w(f"numCR{tag}rmseMin", f"{sc(k,'rmse').min():.2f}"); w(f"numCR{tag}rmseMax", f"{sc(k,'rmse').max():.2f}")
        w("numCRABaMin", f"{(sc('ab','a')/a3).min():.2f}"); w("numCRABaMax", f"{(sc('ab','a')/a3).max():.2f}")
        w("numCRABbMin", f"{(sc('ab','b')/b3).min():.2f}"); w("numCRABbMax", f"{(sc('ab','b')/b3).max():.2f}")
        w("numCRGgMin", f"{sc('g','gamma').min():.3f}"); w("numCRGgMax", f"{sc('g','gamma').max():.3f}")
        w("numCRNnMin", f"{sc('n','n').min():.2f}"); w("numCRNnMax", f"{sc('n','n').max():.2f}")
        w("numCRzeroRmseMin", f"{col('zero_rmse').min():.1f}"); w("numCRzeroRmseMax", f"{col('zero_rmse').max():.1f}")
        w("numCRzeroEMin", f"{col('zero_e0').min():.2f}"); w("numCRzeroEMax", f"{col('zero_e0').max():.2f}")
        for j, name in enumerate(["Two", "Five", "Ten", "Twenty", "Fifty"]):           # macro names take no digits
            w(f"numCRratio{name}Min", f"{ratio[:, j].min():.2f}"); w(f"numCRratio{name}Max", f"{ratio[:, j].max():.2f}")
        w("numCRratioThickFiftyMin", f"{ratio[np.isclose(TR, TR.max()), 4].min():.2f}"); w("numCRratioThickFiftyMax", f"{ratio[np.isclose(TR, TR.max()), 4].max():.2f}")
        w("numCRratioThinFiftyMin", f"{ratio[np.isclose(TR, TR.min()), 4].min():.2f}"); w("numCRratioThinFiftyMax", f"{ratio[np.isclose(TR, TR.min()), 4].max():.2f}")
        w("numCRexpoThreeDMin", f"{ex3[:, 1:].min():.0f}"); w("numCRexpoThreeDMax", f"{ex3[:, 1:].max():.0f}")
        w("numCRexpoSphLow", f"{exs[:, 1].min():.0f}"); w("numCRexpoSphHigh", f"{exs[:, 4].max():.0f}")
        w("numCRvwMin", f"{(col('vw_fit')/col('Vw')).min():.2f}"); w("numCRvwMax", f"{(col('vw_fit')/col('Vw')).max():.2f}")
        w("numCRvwRmseMin", f"{col('vw_rmse').min():.1f}"); w("numCRvwRmseMax", f"{col('vw_rmse').max():.1f}")
        w("numCRkappaMin", f"{col('kappa_fit').min():.2f}"); w("numCRkappaMax", f"{col('kappa_fit').max():.2f}")
        w("numCRkappaRmseMin", f"{col('kappa_rmse').min():.1f}"); w("numCRkappaRmseMax", f"{col('kappa_rmse').max():.1f}")
        w("numCRkappaHalfRmseMin", f"{col('kappa_half_rmse').min():.1f}"); w("numCRkappaHalfRmseMax", f"{col('kappa_half_rmse').max():.1f}")
        w("numCRkappaLoMin", f"{col('kappa_lo').min():.2f}"); w("numCRkappaLoMax", f"{col('kappa_lo').max():.2f}")
        w("numCRkappaLoRmseMin", f"{col('kappa_lo_rmse').min():.1f}"); w("numCRkappaLoRmseMax", f"{col('kappa_lo_rmse').max():.1f}")
        w("numCRnthickMin", f"{col('nthick_fit').min():.2f}"); w("numCRnthickMax", f"{col('nthick_fit').max():.2f}")
        w("numCRnthickRmseMin", f"{col('nthick_rmse').min():.1f}"); w("numCRnthickRmseMax", f"{col('nthick_rmse').max():.1f}")
        w("numCRbMin", f"{(col('b_fit')/b3).min():.2f}"); w("numCRbMax", f"{(col('b_fit')/b3).max():.2f}")
        w("numCRbRmseMin", f"{col('b_rmse').min():.1f}"); w("numCRbRmseMax", f"{col('b_rmse').max():.1f}")
        w("numCRaEffMin", f"{(col('a_fit')/a3).min():.2f}"); w("numCRaEffMax", f"{(col('a_fit')/a3).max():.2f}")
        w("numCRbEffMin", f"{(col('b2_fit')/b3).min():.2f}"); w("numCRbEffMax", f"{(col('b2_fit')/b3).max():.2f}")
        w("numCRabRmseMin", f"{col('ab_rmse').min():.2f}"); w("numCRabRmseMax", f"{col('ab_rmse').max():.2f}")
        w("numCRglMin", f"{col('gl_fit').min():.3f}"); w("numCRglMax", f"{col('gl_fit').max():.3f}")
        w("numCRnlMin", f"{col('nl_fit').min():.2f}"); w("numCRnlMax", f"{col('nl_fit').max():.2f}")
        w("numCRgnRmseLoadMin", f"{col('gn_rmse_load').min():.2f}"); w("numCRgnRmseLoadMax", f"{col('gn_rmse_load').max():.2f}")
        w("numCRjointA", f"{o['a_joint']/a3:.2f}"); w("numCRjointB", f"{o['b_joint']/b3:.2f}")
        w("numCRjointRmseMin", f"{o['joint_rmse'].min():.2f}"); w("numCRjointRmseMax", f"{o['joint_rmse'].max():.2f}")
        cnn = o["cnn"]
        w("numCRnOnlyEq", f"{cnn[0]:.2f} {sgn(cnn[1], '{:.2f}')}\\,T/R {sgn(cnn[2], '{:.3f}')}\\,H/R"); w("numCRnOnlyRms", f"{o['rnn']:.3f}")
        for p, name in zip(WINDOWS, ["Five", "Ten", "Twenty", "Fifty"]):
            wv = o["win"][p]
            w(f"numCRwin{name}aMin", f"{wv[:, 0].min():.2f}"); w(f"numCRwin{name}aMax", f"{wv[:, 0].max():.2f}")
            w(f"numCRwin{name}bMin", f"{wv[:, 1].min():.2f}"); w(f"numCRwin{name}bMax", f"{wv[:, 1].max():.2f}")
            w(f"numCRwin{name}rMin", f"{wv[:, 2].min():.2f}"); w(f"numCRwin{name}rMax", f"{wv[:, 2].max():.2f}")
        thin = np.isclose(TR, TR.min())
        w("numCRwinFiveaThinMin", f"{o['win'][5][thin, 0].min():.2f}"); w("numCRwinFiveaThinMax", f"{o['win'][5][thin, 0].max():.2f}")
        w("numCRabLowMin", f"{col('ab_low').min():.2f}"); w("numCRabLowMax", f"{col('ab_low').max():.2f}")
        w("numCRzeroLowMin", f"{col('zero_low').min():.2f}"); w("numCRzeroLowMax", f"{col('zero_low').max():.2f}")
        w("numCRzeroLowThinMin", f"{col('zero_low')[thin].min():.2f}"); w("numCRzeroLowThinMax", f"{col('zero_low')[thin].max():.2f}")
        thick = np.isclose(TR, TR.max())
        w("numCRzeroLowThickMin", f"{col('zero_low')[thick].min():.2f}"); w("numCRzeroLowThickMax", f"{col('zero_low')[thick].max():.2f}")
        t1, t2 = col("ridge_t1"), col("ridge_t2")
        w("numCRridgePcMin", f"{col('ridge_Pc').min():.0f}"); w("numCRridgePcMax", f"{col('ridge_Pc').max():.0f}")
        w("numCRridgeGcMin", f"{col('ridge_gc').min():.2f}"); w("numCRridgeGcMax", f"{col('ridge_gc').max():.2f}")
        w("numCRridgeTOneMin", f"{t1.min():.2f}"); w("numCRridgeTOneMax", f"{t1.max():.2f}")
        w("numCRridgeTTwoMin", f"{t2.min():.2f}"); w("numCRridgeTTwoMax", f"{t2.max():.2f}")
        w("numCRridgeSumMin", f"{(t1+t2).min():.2f}"); w("numCRridgeSumMax", f"{(t1+t2).max():.2f}")
        thin, thick = np.isclose(TR, TR.min()), np.isclose(TR, TR.max())
        w("numCRridgeThinTOne", f"${t1[thin].min():.2f}$--${t1[thin].max():.2f}$"); w("numCRridgeThinTTwo", f"${t2[thin].min():.2f}$ to ${t2[thin].max():.2f}$")
        w("numCRridgeThickTOne", f"${t1[thick].min():.2f}$--${t1[thick].max():.2f}$"); w("numCRridgeThickTTwo", f"${t2[thick].min():.2f}$ to ${t2[thick].max():.2f}$")
        w("numCRaEffThinMin", f"{(col('a_fit')/a3)[thin].min():.2f}"); w("numCRaEffThinMax", f"{(col('a_fit')/a3)[thin].max():.2f}")
        w("numCRaEffThickMin", f"{(col('a_fit')/a3)[thick].min():.2f}"); w("numCRaEffThickMax", f"{(col('a_fit')/a3)[thick].max():.2f}")
        w("numCRbEffThinMin", f"{(col('b2_fit')/b3)[thin].min():.2f}"); w("numCRbEffThinMax", f"{(col('b2_fit')/b3)[thin].max():.2f}")
        w("numCRmembMin", f"{memb_ratio.min():.2f}"); w("numCRmembMax", f"{memb_ratio.max():.2f}")
        w("numCRmembLowMin", f"{memb_ratio[:, 0].min():.2f}"); w("numCRmembLowMax", f"{memb_ratio[:, 0].max():.2f}")
        w("numCRmembHighMin", f"{memb_ratio[:, -1].min():.2f}"); w("numCRmembHighMax", f"{memb_ratio[:, -1].max():.2f}")
        w("numCRmembLcMax", f"{max(m[c]['lc'][-1] for c in CORNERS):.2f}"); w("numCRmembLlMax", f"{max(m[c]['ll'][-1] for c in CORNERS):.2f}")
    print(f"wrote tables to {outdir}/")


# ----------------------------------------------------------------------------- figures
def write_figures(outdir, o):
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from thick_sphere_0d import _style, INK, INK2, MUTED, AXIS, BLUE, ORANGE, AQUA, RAMP5
    _style(plt)
    os.makedirs(outdir, exist_ok=True)
    cases = o["cases"]
    col = lambda k: np.array([d[k] for d in cases])
    sc = lambda s, k: np.array([d[s][k] for d in cases])
    HR, TR, geff = col("HR"), col("TR"), col("geff")
    Hs, Ts = sorted(set(col("H"))), sorted(set(col("T")))
    shade_H = {h: RAMP5[i] for i, h in enumerate(Hs)}         # ordered by aspect ratio
    shade_T = {t: RAMP5[i] for i, t in enumerate(Ts)}         # ordered by thickness
    a3, b3 = o["a3"], o["b3"]
    g_obs, n_obs = sc("gn", "gamma"), sc("gn", "n")
    by_case = {d["case"]: d for d in cases}

    # --- 1. observed map vs the thick-wall-only prediction ---------------------------
    fig, ax = plt.subplots(1, 3, figsize=(6.5, 2.3), constrained_layout=True)
    lim = 0.36
    ax[0].plot([0, lim], [0, lim], color=AXIS, lw=0.9, zorder=1)
    ax[0].annotate("1:1", (0.305, 0.283), color=MUTED, fontsize=7.5)
    for h in Hs:
        m = np.isclose(col("H"), h)
        ax[0].plot(TR[m], g_obs[m], "o", color=shade_H[h], ms=3.6, mec="none", zorder=3)
    ax[0].plot(TR, geff, "_", color=INK2, ms=6, mew=1.0, zorder=2, label=r"$\gamma_{\mathrm{eff}}$")
    ax[0].plot(TR, col("g_pred"), "s", color=ORANGE, ms=3.2, mec="none", zorder=3, label="thick wall only")
    ax[0].plot([], [], "o", color=RAMP5[2], ms=3.6, mec="none", label="observed")
    ax[0].legend(loc="upper left", fontsize=6.4, handletextpad=0.4, borderaxespad=0.2, labelspacing=0.3)
    ax[0].set(xlabel=r"$\gamma_{3\mathrm{D}} = T/R$", ylabel=r"$\gamma_{0\mathrm{D}}$", xlim=(0, lim), ylim=(0, lim),
              title="(a) thickness map")
    ax[0].set_aspect("equal")
    for t in Ts:
        m = np.isclose(col("T"), t)
        ax[1].plot(HR[m], n_obs[m], "o-", color=shade_T[t], ms=3.6, mec="none", lw=0.8)
        ax[1].plot(HR[m], col("n_pred")[m], "s--", color=shade_T[t], ms=3.0, mec="none", lw=0.7, alpha=0.8)
    ax[1].plot([], [], "o-", color=RAMP5[2], ms=3.6, mec="none", lw=0.8, label=r"observed, $T/R$ light$\to$dark")
    ax[1].plot([], [], "s--", color=RAMP5[2], ms=3.0, mec="none", lw=0.7, label="thick wall only")
    ax[1].axhline(1.0, color=AXIS, lw=0.9, zorder=1)
    ax[1].legend(loc="center left", fontsize=6.6, handletextpad=0.4)
    ax[1].set(xlabel=r"$H/R$", ylabel=r"$n_{0\mathrm{D}}$", ylim=(0.95, 1.45), title="(b) exponent")
    for k, lab, c, mk in [("gn", r"$\gamma, n$ free", BLUE, "o"), ("ab", r"$a, b$ free", ORANGE, "s"),
                          ("n", r"$n$ only", AQUA, "^"), ("g", r"$\gamma$ only", INK2, "v")]:
        ax[2].plot(TR, sc(k, "rmse"), mk, color=c, ms=3.4, mec="none", alpha=0.85, label=lab)
    ax[2].legend(loc="upper right", fontsize=6.6, handletextpad=0.4)
    ax[2].set(xlabel=r"$T/R$", ylabel="RMSE [mmHg]", ylim=(0, 4.2), title="(c) misfit of the current model")
    fig.savefig(os.path.join(outdir, "fig_cohort_observed.pdf"))
    plt.close(fig)

    # --- 2. zero fit of closure 1 ---------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(6.5, 2.3), constrained_layout=True)
    cols = [RAMP5[0], RAMP5[4], ORANGE, AQUA]
    for c, cc in zip(CORNERS, cols):
        d = by_case[c]
        Vl, Pl = d["V"][d["load"]], d["P"][d["load"]]
        Ps = P_thick_sphere(Vl, d["V0"], d["Vw"], a3, b3) / MMHG
        ax[0].plot(Vl / d["V0"], Pl, color=cc, lw=1.4, label=rf"$H/R = {d['HR']:.2f}$, $T/R = {d['TR']:.2f}$")
        ax[0].plot(Vl / d["V0"], Ps, color=cc, ls=(0, (3, 2)), lw=1.1)
    ax[0].plot([], [], color=INK2, lw=1.4, label="3D")
    ax[0].plot([], [], color=INK2, ls=(0, (3, 2)), lw=1.1, label="exact sphere, zero fit")
    ax[0].legend(loc="upper left", fontsize=6.2, handlelength=1.6)
    ax[0].set(xlabel=r"$V/V_0$", ylabel=r"$P$ [mmHg]", xlim=(1.0, 1.5), ylim=(0, 130), title="(a) pressure–volume")
    probe_P = np.linspace(1.0, 50.0, 60)
    for d in cases:
        Vl, Pl = d["V"][d["load"]], d["P"][d["load"]]
        Vq = np.interp(probe_P, Pl, Vl)
        rr = P_thick_sphere(Vq, d["V0"], d["Vw"], a3, b3) / MMHG / probe_P
        ls = "-" if np.isclose(d["T"], Ts[0]) else "--" if np.isclose(d["T"], Ts[-1]) else None
        if ls:
            ax[1].plot(probe_P, rr, color=shade_H[d["H"]], ls=ls, lw=1.0)
    ax[1].axhline(1.0, color=AXIS, lw=0.9, zorder=1)
    ax[1].plot([], [], color=RAMP5[2], ls="-", lw=1.0, label=rf"$T/R = {Ts[0]/R_COH:.2f}$, $H/R$ light$\to$dark")
    ax[1].plot([], [], color=RAMP5[2], ls="--", lw=1.0, label=rf"$T/R = {Ts[-1]/R_COH:.2f}$")
    ax[1].legend(loc="upper left", fontsize=6.6)
    ax[1].set(xlabel=r"$P_{3\mathrm{D}}$ [mmHg]", ylabel=r"$P_{\mathrm{sphere}}/P_{3\mathrm{D}}$ at equal $V$", ylim=(0.5, 2.7),
              title="(b) zero-fit ratio")
    for c, cc in zip(CORNERS, cols):
        d = by_case[c]
        Vl, Pl = d["V"][d["load"]], d["P"][d["load"]]
        Pq = np.linspace(1.0, 49.0, 40)
        Vq = np.interp(Pq, Pl, Vl)
        ax[2].plot(Pq, local_exponent(Vl, Pl, Vq), color=cc, lw=1.4)
        ax[2].plot(Pq, local_exponent(Vl, P_thick_sphere(Vl, d["V0"], d["Vw"], a3, b3) / MMHG, Vq), color=cc, ls=(0, (3, 2)), lw=1.1)
    ax[2].plot([], [], color=INK2, lw=1.4, label="3D")
    ax[2].plot([], [], color=INK2, ls=(0, (3, 2)), lw=1.1, label="exact sphere")
    ax[2].legend(loc="upper left", fontsize=6.6)
    ax[2].set(xlabel=r"$P_{3\mathrm{D}}$ [mmHg]", ylabel=r"$\dd\ln P/\dd\ln V$".replace(r"\dd", r"\mathrm{d}"), ylim=(10, 32),
              title="(c) local exponent")
    fig.savefig(os.path.join(outdir, "fig_cohort_zerofit.pdf"))
    plt.close(fig)

    # --- 3. closure refits -------------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(6.5, 2.3), constrained_layout=True)
    for t in Ts:
        m = np.isclose(col("T"), t)
        ax[0].plot(HR[m], (col("vw_fit") / col("Vw"))[m], "o-", color=shade_T[t], ms=3.6, mec="none", lw=0.8)
        ax[2].plot(HR[m], (col("a_fit") / a3)[m], "o-", color=shade_T[t], ms=3.6, mec="none", lw=0.8)
        ax[2].plot(HR[m], (col("b2_fit") / b3)[m], "s--", color=shade_T[t], ms=3.2, mec="none", lw=0.8)
    ax[0].axhline(1.0, color=AXIS, lw=0.9, zorder=1)
    ax[0].plot([], [], "o-", color=RAMP5[2], ms=3.6, mec="none", lw=0.8, label=r"$T/R$ light$\to$dark")
    ax[0].legend(loc="upper right", fontsize=6.6)
    ax[0].set(xlabel=r"$H/R$", ylabel=r"$V_w^{\mathrm{fit}}/V_w^{\mathrm{nom}}$", ylim=(0, 1.2),
              title="(a) closure 1, wall volume")
    for c, cc in zip(CORNERS, cols):
        d = by_case[c]
        ax[1].plot(d["kappa_grid"], d["kappa_cost"], color=cc, lw=1.2, label=rf"$H/R = {d['HR']:.2f}$, $T/R = {d['TR']:.2f}$")
    ax[1].axvline(1 / 3, color=AXIS, lw=0.9, zorder=1)
    ax[1].axvline(1 / 2, color=AXIS, lw=0.9, zorder=1)
    ax[1].annotate("sphere", (1 / 3 + 0.008, 0.97), xycoords=("data", "axes fraction"), color=MUTED, fontsize=7, va="top")
    ax[1].annotate("cylinder", (1 / 2 + 0.008, 0.97), xycoords=("data", "axes fraction"), color=MUTED, fontsize=7, va="top")
    ax[1].legend(loc="upper right", fontsize=6.2, handlelength=1.6)
    ax[1].set(xlabel=r"$\kappa$ (nominal $V_w$)", ylabel="RMSE [mmHg]", xlim=(0.3, 0.8), ylim=(0, 40), title="(b) closure 3")
    ax[2].axhline(1.0, color=AXIS, lw=0.9, zorder=1)
    ax[2].plot([], [], "o-", color=RAMP5[2], ms=3.6, mec="none", lw=0.8, label=r"$\hat a/a$")
    ax[2].plot([], [], "s--", color=RAMP5[2], ms=3.2, mec="none", lw=0.8, label=r"$\hat b/b$")
    ax[2].legend(loc="center right", fontsize=6.6)
    ax[2].set(xlabel=r"$H/R$", ylabel="identified / true", ylim=(0.5, 2.6), title="(c) closure 1, material")
    fig.savefig(os.path.join(outdir, "fig_cohort_refits.pdf"))
    plt.close(fig)

    # --- 4. why the effective a is twice the true one: the chord of a concave curve --------------
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.4), constrained_layout=True)
    for c, cc in zip(["H9.2_T0.36", "H7_T0.7"], [ORANGE, RAMP5[4]]):
        d = by_case[c]
        g, y3, yf = d["ridge_g"], d["ridge_y3d"], d["ridge_yfit"]
        ax[0].plot(g, y3, color=cc, lw=1.5, label=rf"3D, $H/R = {d['HR']:.2f}$, $T/R = {d['TR']:.2f}$")
        ax[0].plot(g, yf, color=cc, ls=(0, (3, 2)), lw=1.1)
        ax[0].plot(d["ridge_gc"], y3[int(np.argmin(np.abs(d["ridge_P"] - d["ridge_Pc"])))], "o", color=cc, ms=4, mec="white", mew=0.7)
    gg = np.array([0, 0.145])
    ax[0].plot(gg, b3 * gg, color=INK2, lw=0.9, label=r"zero-fit sphere, slope $b$")
    ax[0].plot([], [], color=INK2, ls=(0, (3, 2)), lw=1.1, label=r"fitted sphere $(\hat a, \hat b)$")
    for c, cc in zip(["H9.2_T0.36", "H7_T0.7"], [ORANGE, RAMP5[4]]):
        d = by_case[c]
        ax[0].annotate("", xy=(0, np.log(d["a_fit"] / a3)), xytext=(0.012, np.log(d["a_fit"] / a3)),
                       arrowprops=dict(arrowstyle="-|>", color=cc, lw=0.9, shrinkA=0, shrinkB=0))
    ax[0].annotate(r"$\ln(\hat a/a)$", (0.018, 0.76), color=INK2, fontsize=7, va="center")
    ax[0].legend(loc="lower right", fontsize=6.2, handlelength=1.6)
    ax[0].set(xlabel=r"$g = \ln(P_{\mathrm{sphere}}/P_{\mathrm{NH}})/b$ (sphere's exponential coordinate)",
              ylabel=r"$\ln(P/P_{\mathrm{NH}})$", xlim=(0, 0.145), ylim=(0, 5.2), title="(a) the chord of a concave curve")
    ax[0].xaxis.label.set_fontsize(7.5)
    t1, t2 = col("ridge_t1"), col("ridge_t2")
    for t in Ts:
        m = np.isclose(col("T"), t)
        ax[1].plot(HR[m], t1[m], "o-", color=shade_T[t], ms=3.4, mec="none", lw=0.8)
        ax[1].plot(HR[m], t2[m], "v-", color=shade_T[t], ms=3.4, mec="none", lw=0.8)
        ax[1].plot(HR[m], (t1 + t2)[m], "s-", color=shade_T[t], ms=3.4, mec="none", lw=0.8)
    ax[1].axhline(np.log(2), color=AXIS, lw=0.9, zorder=1)
    ax[1].annotate(r"$\ln 2$", (0.02, np.log(2) + 0.03), xycoords=("axes fraction", "data"), color=MUTED, fontsize=7, va="bottom")
    ax[1].axhline(0, color=AXIS, lw=0.9, zorder=1)
    ax[1].plot([], [], "o-", color=RAMP5[2], ms=3.4, mec="none", lw=0.8, label=r"$\ln[\Phi_b/\Phi_{\hat b}](V_c) \approx (b-\hat b)\,g_c$")
    ax[1].plot([], [], "v-", color=RAMP5[2], ms=3.4, mec="none", lw=0.8, label=r"$-\ln \Pi_c$")
    ax[1].plot([], [], "s-", color=RAMP5[2], ms=3.4, mec="none", lw=0.8, label=r"sum $= \ln(\hat a/a)$")
    ax[1].legend(loc="upper center", fontsize=6.2, handlelength=1.6, ncol=1)
    ax[1].set(xlabel=r"$H/R$", ylabel="contribution", ylim=(-1.0, 2.9), title=r"(b) decomposition, $T/R$ light$\to$dark")
    fig.savefig(os.path.join(outdir, "fig_cohort_ridge.pdf"))
    plt.close(fig)

    # --- appendix: all 25 pressure-volume curves with every fitted curve, and the residuals ----------
    YELLOW = "#eda100"                                    # fourth categorical slot of the palette
    # the supplied fits of the current model, read from data/cohort/phase1_fits_pv*.csv
    # ((gamma, n) free drawn wide underneath: it coincides with (a, b) free in every case)
    current = [("gn", r"$\gamma, n$ free", BLUE, "-", 2.4), ("ab", r"$a, b$ free", ORANGE, (0, (3, 2)), 1.1),
               ("n", r"$n$ only", AQUA, "-", 1.1), ("g", r"$\gamma$ only", INK2, (0, (1, 1.5)), 1.2)]

    def closure_curves(d, Vl):
        V0, Vw, a, b = d["V0"], d["Vw"], a3, b3
        return [("zero fit", P_thick_sphere(Vl, V0, Vw, a, b) / MMHG, INK2, (0, (1, 1.5)), 1.2),
                (r"$V_w$ free", P_thick_sphere(Vl, V0, d["vw_fit"], a, b) / MMHG, BLUE, "-", 1.1),
                (r"$n$ on sphere", P_thick_n(Vl, V0, Vw, a, b, d["nthick_fit"]) / MMHG, AQUA, "-", 1.1),
                (r"$\kappa \geq 1/2$", P_kappa(Vl, V0, Vw, a, b, d["kappa_fit"]) / MMHG, ORANGE, "-", 1.1),
                (r"$\kappa \leq 1/2$", P_kappa(Vl, V0, Vw, a, b, d["kappa_lo"]) / MMHG, ORANGE, (0, (5, 1.5, 1, 1.5)), 1.1),
                (r"$b$ eff.", P_thick_sphere(Vl, V0, Vw, a, d["b_fit"]) / MMHG, YELLOW, "-", 1.1),
                (r"$(a, b)$ eff.", P_thick_sphere(Vl, V0, Vw, d["a_fit"], d["b2_fit"]) / MMHG, RAMP5[4], (0, (3, 2)), 1.1),
                (r"$(\gamma, n)$, loading", P_thin(Vl, V0, d["gl_fit"], d["nl_fit"], a, b) / MMHG, RAMP5[0], (0, (3, 2)), 1.1)]

    def grid(fname, kind, residual, ylim):
        fig, axs = plt.subplots(len(Hs), len(Ts), figsize=(6.5, 7.7), sharex=True, sharey=True, constrained_layout=True)
        for i, h in enumerate(Hs):
            for j, t in enumerate(Ts):
                ax = axs[i, j]
                d = by_case[f"H{h:g}_T{t:g}"]
                Vl, Pl = d["V"][d["load"]], d["P"][d["load"]]
                x = Pl if residual else Vl / d["V0"]
                if kind == "current":
                    curves = [(lab, d[k]["P0"][d["load"]], c, ls, lw) for k, lab, c, ls, lw in current]
                else:
                    curves = closure_curves(d, Vl)
                if residual:
                    ax.axhline(0, color=INK, lw=1.0, zorder=1)                 # the 3D curve
                else:
                    ax.plot(x, Pl, color=INK, lw=1.6, label="3D", zorder=5)
                for lab, Pf, c, ls, lw in curves:
                    if residual and lab == "zero fit":
                        continue
                    ax.plot(x, Pf - Pl if residual else Pf, color=c, ls=ls, lw=lw, label=lab, zorder=6 if lw < 2 else 4)
                ax.tick_params(labelsize=6)
                if residual:
                    ax.set(xlim=(0, 50), ylim=ylim)
                    ax.set_xticks([0, 20, 40])
                else:
                    ax.set(xlim=(1.1, 1.47), ylim=ylim)
                    ax.set_xticks([1.1, 1.2, 1.3, 1.4])
                if i == 0:
                    ax.set_title(rf"$T = {t:g}$ cm, $T/R = {t / R_COH:.2f}$", fontsize=6.5, pad=3, loc="center")
                if j == len(Ts) - 1:
                    ax.annotate(rf"$H = {h:g}$ cm, $H/R = {h / R_COH:.2f}$", (1.06, 0.5), xycoords="axes fraction",
                                rotation=270, va="center", ha="left", fontsize=6.5, color=INK2, annotation_clip=False)
                if i == len(Hs) - 1:
                    ax.set_xlabel(r"$P_{3\mathrm{D}}$ [mmHg]" if residual else r"$V/V_0$", fontsize=7)
                if j == 0:
                    ax.set_ylabel(r"$P_{\mathrm{fit}} - P_{3\mathrm{D}}$ [mmHg]" if residual else r"$P$ [mmHg]", fontsize=7)
        handles, labels = axs[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncol=min(len(labels), 4 if residual else 5), fontsize=6.5,
                   handlelength=2.2, columnspacing=1.2, frameon=False)
        fig.savefig(os.path.join(outdir, fname))
        plt.close(fig)

    grid("fig_cohort_pv_current.pdf", "current", False, (0, 60))
    grid("fig_cohort_pv_closures.pdf", "closures", False, (0, 60))
    grid("fig_cohort_res_current.pdf", "current", True, (-6.5, 6.5))
    grid("fig_cohort_res_closures.pdf", "closures", True, (-9, 9))
    print(f"wrote figures to {outdir}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", metavar="DIR")
    ap.add_argument("--figures", metavar="DIR")
    args = ap.parse_args()
    run(args.tables, args.figures)
