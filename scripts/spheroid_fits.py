#!/usr/bin/env python3
"""
Closure 4 (scripts/spheroid_0d.py) with one free coefficient against the silicone phantoms of
Kolawole et al. (2023) and the 25-case 3D cohort.  Pure numpy; matplotlib for the figures only.

Physics bases:   thick sphere (closure 1), spheroid with spheroidal layers (K = 0, one shape
                 parameter kappa), spheroid with a free meridian (K = 2, the model of record).
One coefficient: c   stiffness factor, P = c P_model(V)
                 n   kinematic exponent, energy consistent: V_eff = V0 (V/V0)^(1/n), P = P_model(V_eff) V_eff/(n V)
Phantoms (data/kolawole23/, neo-Hookean wall: a = 2 C1, b = 0; V0, Vw and the chamber length H
measured; C1 references: the tensile tests and the paper's inverse FE):
  zero fit       C1 with c = n = 1 (whole-septum and half-septum wall volume)
  coefficient    with the tensile C1, per phantom and one value shared by all four
  transfer       coefficient calibrated on phantom j (C1 known there), C1 of phantom i estimated with
                 it, all 12 ordered pairs; for comparison the thick sphere with the wall-volume
                 coefficient and the current model (gamma, n), as kolawole_fit.py
Cohort (data/cohort/, HO wall with the 3D a and b; V0 from 3D, Vw of the two-spheroid geometry, H):
  zero fit, coefficient per case (loading branch, least squares in mmHg), a linear map of c on T/R
  and H/R with its leave-one-out prediction, one c for all 25, the current model refitted on the
  loading branch.
Phantoms, closure 4 with what the free-base spheroid leaves out (no coefficient fitted):
  rounding       the measured non-circular cross-sections round out under pressure: every section and
                 Fourier mode n of its endocardial radius is a ring of the measured wall thickness that
                 regains its share of the isoperimetric deficit against its bending stiffness
                 (lv_perimeter_profile.csv, written by kolawole_perimeter.py)
  ports          the silicone LV port tubes as thick-walled cylinders in plane strain, in parallel
  shape reserve  delta, a stiffening mode in series with the spheroid (spheroid_0d.shape_reserve), fitted
                 with and without the two above, against c and n
The thick-walled cylinder of Genet et al. (2023) (cylinder_0d.py, closed ends) and the plane-strain cylinder of
closure 3 next to the sphere and closure 4: zero fits, the rounding and the ports on the phantoms, the factor c
with its map and leave-one-out prediction and the exponent n on the cohort; and the inner radius, outer radius and
length of the cylinder fitted to each cohort case with the passive law of the 3D runs (the three are not
identifiable together, so the inner radius is fixed from the reference volume).
Each model curve is tabulated once per geometry on a uniform grid in x = ln(V/V0) and interpolated
in ln(P/x) (n only rescales x); the interpolation is checked against direct evaluation.

Usage:  python3 scripts/spheroid_fits.py [--tables DIR] [--figures DIR]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spheroid_0d import ThickSpheroid, shape_reserve                           # noqa: E402
from cylinder_0d import ThickCylinder, long_limit                              # noqa: E402
from thick_sphere_0d import P_thick_sphere, P_thin, P_kappa                    # noqa: E402
import cohort_reanalysis as cr                                                 # noqa: E402
import kolawole_fit as kf                                                      # noqa: E402

MMHG = cr.MMHG
N_GRID = np.linspace(0.8, 1.5, 36)               # coarse grid of n before the golden-section refinement
BASES = ["sph", "k0", "k2"]
VARIANTS = [("sph", "c"), ("sph", "n"), ("k0", "c"), ("k0", "n"), ("k2", "n"), ("k2", "c")]
LABEL = {"sph": "thick sphere", "k0": "spheroid, $K = 0$", "k2": "spheroid, $K = 2$"}
PLAIN = {"sph": "sphere", "k0": "K=0", "k2": "K=2", "ps": "plane-strain cylinder", "cyl": "cylinder"}
CLAMP_CASES = ["H9.2_T0.36", "H7_T0.7"]          # thin and long, thick and short
CLAMP_K = [4, 8, 12]


# ----------------------------------------------------------------------------- tabulated models
class Curve:
    """P(V) tabulated on x = ln(V/V0) in [x1, xmax], interpolated in ln(P/x); n maps x -> x/n."""

    def __init__(self, Pfun, V0, xmax, m=240):
        self.V0 = V0
        self.x = np.linspace(0.0, xmax, m + 1)[1:]
        self.f = np.log(Pfun(V0 * np.exp(self.x)) / self.x)

    def __call__(self, V, n=1.0):
        x = np.log(np.asarray(V, float) / self.V0)
        xe = x / n
        assert np.all(xe <= self.x[-1] * (1 + 1e-12)), "volume beyond the table"
        P = np.where(xe > 0, xe * np.exp(np.interp(xe, self.x, self.f)), 0.0)
        return P * np.exp(xe - x) / n                                      # P(V_eff) V_eff / (n V)


def curves(V0, Vw, H, a, b, Vmax):
    xmax = np.log(Vmax / V0) / N_GRID[0]
    out = {"sph": Curve(lambda V: P_thick_sphere(V, V0, Vw, a, max(b, 1e-12), npts=24), V0, xmax)}
    for K in [0, 2]:
        sp = ThickSpheroid(V0, Vw, H, a, b, K=K)
        out[f"k{K}"] = Curve(lambda V, sp=sp: sp.P_raw(V)[0], V0, xmax)
    return out


def direct(base, V0, Vw, H, a, b, V):
    if base == "sph":
        return P_thick_sphere(V, V0, Vw, a, max(b, 1e-12), npts=24)
    return ThickSpheroid(V0, Vw, H, a, b, K=int(base[1])).P_raw(V)[0]


def ls_scale(f, P):
    """Least-squares factor c minimizing |c f - P| and the RMSE."""
    c = float(f @ P / (f @ f))
    return c, cr.rmse(c * f - P)


def fit_n(cost):
    return cr.fit1(cost, N_GRID)


def sci(x):
    """x as a x 10^-k for LaTeX math mode."""
    return f"{x:.0e}".replace("e-0", "\\times 10^{-").replace("e-", "\\times 10^{-").replace("e+00", "") + ("}" if "e-" in f"{x:.0e}" else "")


def rng(a, fmt="{:.2f}"):
    """Range 'min--max' for LaTeX, usable in text and in math mode."""
    a = np.asarray(a)
    return "\\ensuremath{" + fmt.format(a.min()) + "\\text{--}" + fmt.format(a.max()) + "}"


# ----------------------------------------------------------------------------- phantoms
def phantoms():
    hearts = kf.load_hearts()
    out = {"hearts": hearts}
    rows = {}
    print("phantoms: spheroid geometry from the measured V0, Vw and chamber length H (neo-Hookean, C1 = 1 kPa)")
    for h in hearts:
        V, P = h.V[h.loaded], h.P[h.loaded]
        r = dict(name=h.name)
        for key, Vw in [("w", h.Vwn), ("h", h.Vwh)]:
            cv = curves(h.V0, Vw, h.H / 10, 2.0, 0.0, h.V.max() * 1.001)
            sp = ThickSpheroid(h.V0, Vw, h.H / 10, 2.0, 0.0)
            r["geo_" + key] = (sp.R, sp.T, sp.H)
            for base in BASES:
                f = cv[base](V) / MMHG
                r[(base, key, "zero")], r[(base, key, "zero_rmse")] = ls_scale(f, P)
                r[(base, key, "zero")] /= h.C1                     # C1_est / C1_tensile = c with the tensile C1
                r[(base, key, "curve")] = cv[base]
        for base in BASES:                                         # n with the tensile C1 (whole septum)
            cv = r[(base, "w", "curve")]
            r[(base, "n")], r[(base, "n_rmse")] = fit_n(lambda n: cr.rmse(h.C1 * cv(V, n) / MMHG - P))
        r["interp_err"] = float(np.max(np.abs(direct("k2", h.V0, h.Vwn, h.H / 10, 2.0, 0.0, V) / r[("k2", "w", "curve")](V) - 1)))
        _, th = ThickSpheroid(h.V0, h.Vwn, h.H / 10, 2.0, 0.0).P_raw(V)
        r["theta"] = th
        rows[h.name] = r
        R_, T_, H_ = r["geo_w"]
        print(f"  {h.name}: R {R_:.2f} cm, H {H_:.2f} cm, T {T_:.2f} cm (half septum {r['geo_h'][1]:.2f}), H/R {H_ / R_:.2f}, T/R {T_ / R_:.2f}; "
              f"kappa {th[:, 0].min():.3f}-{th[:, 0].max():.3f}; interpolation check {r['interp_err']:.1e}")
        print("     zero fit C1/C1_tensile: " + ", ".join(f"{PLAIN[b]} {r[(b, 'w', 'zero')]:.2f} (half septum {r[(b, 'h', 'zero')]:.2f})" for b in BASES)
              + f"; inverse FE {h.C1fe / h.C1:.2f}")
        print("     n (tensile C1): " + ", ".join(f"{PLAIN[b]} {r[(b, 'n')]:.3f} (RMSE {r[(b, 'n_rmse')]:.2f})" for b in BASES)
              + f";  c = zero fit, RMSE " + ", ".join(f"{PLAIN[b]} {r[(b, 'w', 'zero_rmse')]:.2f}" for b in BASES))
    out["rows"] = rows

    # one coefficient shared by all four (residuals normalized by each phantom's peak pressure, as kolawole_fit.py)
    shared = {}
    for base in BASES:
        f = [rows[h.name][(base, "w", "curve")](h.V[h.loaded]) / MMHG * h.C1 / h.P.max() for h in hearts]
        y = [h.P[h.loaded] / h.P.max() for h in hearts]
        c = float(sum(fi @ yi for fi, yi in zip(f, y)) / sum(fi @ fi for fi in f))
        shared[(base, "c")] = (c, [cr.rmse(h.C1 * c * rows[h.name][(base, "w", "curve")](h.V[h.loaded]) / MMHG - h.P[h.loaded]) for h in hearts])

        def cost(n, base=base):
            return cr.rmse(np.concatenate([(h.C1 * rows[h.name][(base, "w", "curve")](h.V[h.loaded], n) / MMHG - h.P[h.loaded]) / h.P.max()
                                           for h in hearts]))
        n, _ = fit_n(cost)
        shared[(base, "n")] = (n, [cr.rmse(h.C1 * rows[h.name][(base, "w", "curve")](h.V[h.loaded], n) / MMHG - h.P[h.loaded]) for h in hearts])
    out["shared"] = shared
    for (base, p), (v, e) in shared.items():
        print(f"  shared {p} ({PLAIN[base]}): {v:.3f}, RMSE " + " / ".join(f"{x:.2f}" for x in e))

    # transfer: coefficient calibrated on phantom j (tensile C1 there), C1 of phantom i estimated with it
    tr = {}
    for base, p in VARIANTS:
        tr[(base, p)] = {}
        for h in hearts:
            V, P = h.V[h.loaded], h.P[h.loaded]
            cv = rows[h.name][(base, "w", "curve")]
            vals = []
            for hp in hearts:
                if hp is h:
                    continue
                if p == "c":
                    C1 = ls_scale(cv(V) / MMHG, P)[0] / rows[hp.name][(base, "w", "zero")]
                else:
                    C1 = ls_scale(cv(V, rows[hp.name][(base, "n")]) / MMHG, P)[0]
                vals.append((hp.name, C1 / h.C1, hp.geom == h.geom))
            tr[(base, p)][h.name] = vals
    S1 = {h.name: {v: kf.fit_geometry(v, [h], [h.C1]) for v in ["thick", "thin2"]} for h in hearts}
    for v in ["thick", "thin2"]:
        tr[v] = {h.name: [(hp.name, kf.fit_C1(v, h, S1[hp.name][v][0])[0] / h.C1, hp.geom == h.geom) for hp in hearts if hp is not h]
                 for h in hearts}
    out["S1"], out["transfer"] = S1, tr
    for key in tr:
        allv = np.array([x[1] for h in hearts for x in tr[key][h.name]])
        print(f"  transfer {str(key):14s}: C1/C1_tensile {allv.min():.2f}-{allv.max():.2f} (12 ordered pairs)")
    return out


# ----------------------------------------------------------------------------- cohort
def cohort():
    cases = cr.load_cohort()
    out = {"cases": cases}
    for d in cases:
        V0 = d["V0"]
        _, Vw = cr.volumes(cr.R_COH, d["H"], d["T"])
        d["Vw"] = Vw
        Vl, Pl = d["V"][d["load"]], d["P"][d["load"]]
        a, b = d["a"], d["b"]
        d["cv"] = cv = curves(V0, Vw, d["H"], a, b, Vl.max() * 1.001)
        cost = lambda f: cr.rmse(f / MMHG - Pl)
        idx = [int(np.argmin(np.abs(Pl - p))) for p in cr.PROBE]
        d["idx"] = idx
        d["expo3d"] = cr.local_exponent(Vl, Pl, Vl[idx])
        for base in BASES:
            f = cv[base](Vl) / MMHG
            d[(base, "zero")] = cr.rmse(f - Pl)
            d[(base, "zratio")] = f[idx] / Pl[idx]
            d[(base, "zexpo")] = cr.local_exponent(Vl, np.maximum(f, 1e-12), Vl[idx])
            d[(base, "c")], d[(base, "c", "rmse")] = ls_scale(f, Pl)
            d[(base, "n")], d[(base, "n", "rmse")] = fit_n(lambda n: cost(cv[base](Vl, n)))
            for p in ["c", "n"]:
                g = d[(base, "c")] * f if p == "c" else cv[base](Vl, d[(base, "n")]) / MMHG
                d[(base, p, "ratio")] = g[idx] / Pl[idx]
                d[(base, p, "expo")] = cr.local_exponent(Vl, np.maximum(g, 1e-12), Vl[idx])
        Pd = direct("k2", V0, Vw, d["H"], a, b, Vl[1:])
        d["interp_err"] = float(np.max(np.abs(Pd - cv["k2"](Vl[1:]))) / MMHG)
        _, d["theta"] = ThickSpheroid(V0, Vw, d["H"], a, b).P_raw(Vl[idx])
        z, _ = cr.lm(lambda z: (P_thin(Vl, V0, np.exp(z[0]), np.exp(z[1]), a, b) / MMHG - Pl) / 50, [np.log(0.25), np.log(1.3)])
        d["gn_rmse"] = cost(P_thin(Vl, V0, np.exp(z[0]), np.exp(z[1]), a, b))
    col = lambda k: np.array([d[k] for d in cases])
    TR, HR = col("TR"), col("HR")
    for base, p in VARIANTS:                                      # maps of the coefficient on T/R and H/R
        y = col((base, p))
        out[("map", base, p)] = cr.linfit2(TR, HR, y)
    c = col(("k2", "c"))
    for i, d in enumerate(cases):                                 # leave-one-out prediction of c from the map
        m = np.arange(len(cases)) != i
        cm, _ = cr.linfit2(TR[m], HR[m], c[m])
        d["c_loo"] = cm[0] + cm[1] * d["TR"] + cm[2] * d["HR"]
        Vl, Pl = d["V"][d["load"]], d["P"][d["load"]]
        d["loo_rmse"] = cr.rmse(d["c_loo"] * d["cv"]["k2"](Vl) / MMHG - Pl)
    xbl = np.sqrt(cr.R_COH * col("T")) / col("H")                 # shell boundary-layer width over chamber length
    A = np.c_[np.ones_like(xbl), xbl]
    kbl, *_ = np.linalg.lstsq(A, c, rcond=None)
    res = c - A @ kbl
    out["bl"] = (kbl, cr.rmse(res), 1 - np.sum(res**2) / np.sum((c - c.mean()) ** 2), xbl.min(), xbl.max())
    f_all = [d["cv"]["k2"](d["V"][d["load"]]) / MMHG for d in cases]
    p_all = [d["P"][d["load"]] for d in cases]
    out["c_joint"] = float(sum(f @ p for f, p in zip(f_all, p_all)) / sum(f @ f for f in f_all))
    for d, f, p in zip(cases, f_all, p_all):
        d["joint_rmse"] = cr.rmse(out["c_joint"] * f - p)
    print("\ncohort (loading branch, RMSE in mmHg):")
    for base in BASES:
        print(f"  {PLAIN[base]:6s}: zero fit {rng(col((base, 'zero')))}; c {rng(col((base, 'c')), '{:.3f}')} RMSE {rng(col((base, 'c', 'rmse')))}; "
              f"n {rng(col((base, 'n')), '{:.3f}')} RMSE {rng(col((base, 'n', 'rmse')))}")
    cm, rm = out[("map", "k2", "c")]
    print(f"  K=2 c map: c = {cm[0]:.3f} + {cm[1]:.3f} T/R + {cm[2]:.4f} H/R (rms {rm:.4f}); Spearman c vs T/R {cr.spearman(TR, c):.2f}, "
          f"vs H/R {cr.spearman(HR, c):.2f}; leave-one-out: |c error| <= {np.abs(col('c_loo') - c).max():.3f}, RMSE {rng(col('loo_rmse'))}")
    kbl, rbl, r2, x0, x1 = out["bl"]
    print(f"  K=2 c against the boundary-layer ratio sqrt(R T)/H ({x0:.3f}-{x1:.3f}): c = {kbl[0]:.3f} + {kbl[1]:.3f} sqrt(RT)/H, rms {rbl:.4f}, R^2 {r2:.3f}")
    print(f"  K=2, one c = {out['c_joint']:.3f} for all 25: RMSE {rng(col('joint_rmse'))}")
    print(f"  current model (gamma, n), loading branch: RMSE {rng(col('gn_rmse'))}")
    for base, p in [("k2", "zero"), ("k2", "c"), ("k0", "c"), ("sph", "n")]:
        rz = np.vstack(col((base, "zratio") if p == "zero" else (base, p, "ratio")))
        print(f"  P/P_3D at {cr.PROBE} mmHg, {PLAIN[base]} {p}: " + ", ".join(f"{rz[:, j].min():.2f}-{rz[:, j].max():.2f}" for j in range(5)))
    e3, e0, e2 = np.vstack(col("expo3d")), np.vstack(col(("k0", "zexpo"))), np.vstack(col(("k2", "zexpo")))
    print("  local exponent at the probes: 3D " + ", ".join(f"{e3[:, j].min():.1f}-{e3[:, j].max():.1f}" for j in range(5))
          + "; K=0 " + ", ".join(f"{e0[:, j].min():.1f}-{e0[:, j].max():.1f}" for j in range(5))
          + "; K=2 " + ", ".join(f"{e2[:, j].min():.1f}-{e2[:, j].max():.1f}" for j in range(5)))
    th = np.array([d["theta"] for d in cases])
    print(f"  K=2 theta at 2 / 50 mmHg: kappa {th[:, 0, 0].min():.3f}-{th[:, 0, 0].max():.3f} / {th[:, -1, 0].min():.3f}-{th[:, -1, 0].max():.3f}; "
          f"interpolation check {col('interp_err').max():.1e} mmHg")
    # a clamped base ring in the same layered kinematics (polynomials of degree <= K in cos phi), two corner cases
    out["clamped"] = {}
    for name in CLAMP_CASES:
        d = next(dd for dd in cases if dd["case"] == name)
        Vl, Pl = d["V"][d["load"]], d["P"][d["load"]]
        idx = d["idx"]
        rows = {"free, $K = 2$": d["cv"]["k2"](Vl[idx]) / MMHG}
        for K in CLAMP_K:
            rows[f"clamped, $K = {K}$"] = ThickSpheroid(d["V0"], d["Vw"], d["H"], d["a"], d["b"], K=K, base="clamped").P_raw(Vl[idx])[0] / MMHG
        out["clamped"][name] = {k: v / Pl[idx] for k, v in rows.items()}
        print(f"  {name}: P_0D/P_3D at {cr.PROBE} mmHg: " + "; ".join(f"{k.replace('$', '')}: " + ", ".join(f"{x:.2f}" for x in v)
                                                              for k, v in out["clamped"][name].items()))
    return out


# ----------------------------------------------------------------------------- shape reserve
KX = [0.5, 1.0, 2.0]                     # initial compliance of the shape mode relative to the spheroid
D_GRID = np.linspace(0.0, 0.06, 61)       # reserve delta = D/V0, grid before the golden-section refinement
C_GRID = np.linspace(0.5, 1.5, 41)
F_GRID = np.exp(np.linspace(np.log(0.6), np.log(2.0), 49))     # C1/C1_tensile for the identifiability profile
NMODE = np.array([2, 3, 4, 5, 6, 7])             # Fourier modes of the cross-sections (7 stands for 7 and above)
DY = 0.6                                         # spacing of the cross-sections in lv_perimeter_profile.csv [mm]
DY_FINE = 0.15                                   # spacing in lv_perimeter_profile_fine.csv [mm], which contains the 0.6 mm grid
CONV_K = [1, 2, 4, 8, 16, 32, 64, 128]           # section spacings of the convergence study, in units of DY_FINE
TKEYS = ["t", "t3", "th"]                        # wall thickness: mean, <t^3>^(1/3), <t^-3>^(-1/3)


def port_compliance(hearts):
    """Lumen compliance of the LV port tubes [mL per kPa for C1 = 1 kPa]: each tube a thick-walled incompressible
    neo-Hookean cylinder in plane strain at small strain, dV/dP = V_lumen / (2 C1 (1 - r_i^2/r_o^2)); the tube
    length follows from the lumen volume and radius (ports.csv), the outer radius from the LV port wall volume
    (geometry.csv) split in proportion to the lengths.  An upper estimate: the cap and the roof hold the ends."""
    ports = {}
    for r in kf.read_rows("ports.csv"):
        if r["ventricle"] == "LV":
            ports.setdefault(r["phantom"], []).append((float(r["lumen_radius_mm"]) / 10, float(r["lumen_volume_mL"]), float(r["y_neck_mm"])))
    G = {r["phantom"]: r for r in kf.read_rows("geometry.csv")}
    out = {}
    for h in hearts:
        P = ports[h.name]
        L = [v / (np.pi * ri**2) for ri, v, _ in P]
        Wtot = float(G[h.name]["V_LVports_mL"])
        C, ro = 0.0, []
        for (ri, v, _), Li in zip(P, L):
            ro2 = Wtot * Li / sum(L) / (np.pi * Li) + ri**2
            C += v / (2 * (1 - ri**2 / ro2))
            ro.append(10 * np.sqrt(ro2))
        out[h.name] = dict(C=C, neck=min(y for _, _, y in P), rmax=10 * max(ri for ri, _, _ in P), ro=ro,
                           lumen=float(G[h.name]["Vport_LV_mL"]), wall=Wtot)
    return out


PROFILE_COLS = ["y_mm", "A_endo_mm2", "A_circ_mm2", "P_endo_mm", "t_mean_mm", "t_cube_mm", "t_harm_mm",
                "D2_share", "D3_share", "D4_share", "D5_share", "D6_share", "D7plus_share"]


def body_profile(fn, hearts, ports):
    """Rows of a perimeter profile (PROFILE_COLS) for the cross-sections of the chamber body: below the lowest LV
    port neck less one port-lumen radius."""
    prof = {}
    for r in kf.read_rows(fn):
        prof.setdefault(r["phantom"], []).append([float(r[k]) for k in PROFILE_COLS])
    out = {}
    for h in hearts:
        a = np.array(prof[h.name])
        out[h.name] = a[a[:, 0] < ports[h.name]["neck"] - ports[h.name]["rmax"]]
    return out


def sections(a, dy):
    """Cross-sections for rounding_volume from body_profile rows a, spaced dy [mm] apart."""
    return dict(dA=a[:, 2] - a[:, 1], Ri=a[:, 3] / (2 * np.pi), t=a[:, 4], t3=a[:, 5], th=a[:, 6], sh=a[:, 7:13], dy=dy)


def geometric_reserve(hearts, ports):
    """Isoperimetric reserve of the unloaded chamber body: the integral of P^2/(4 pi) - A over the endocardial
    cross-sections below the lowest LV port neck less one port-lumen radius (lv_perimeter_profile.csv), i.e.
    the volume the chamber body gains if every cross-section becomes a circle of the same perimeter."""
    out = {}
    for name, a in body_profile("lv_perimeter_profile.csv", hearts, ports).items():
        sec = sections(a, DY)
        w = sec["dA"] / sec["dA"].sum()
        out[name] = dict(D=float(sec["dA"].sum() * DY / 1000), Vbody=float(np.sum(a[:, 1]) * DY / 1000), n=len(a),
                         ratio=float(np.median(a[:, 1] / a[:, 2])), sec=sec, modes=w @ sec["sh"],
                         t=float(np.median(sec["t"])), tR=float(np.median(sec["t"] / (sec["Ri"] + sec["t"] / 2))))
    return out


def rounding_volume(sec, x, tkey="t"):
    """Volume [mL] the non-circular cross-sections regain at the chamber pressure x (in units of C1).  Section s,
    Fourier mode n: a ring of thickness t_s and mid-wall radius R_s + t_s/2 whose out-of-roundness falls as
    a_n = a_n0 / (1 + x/p_n), p_n = (2/3)(n^2 - 1)(t/R_m)^3 (bending stiffness of an incompressible ring in plane
    strain, n^2 - 1 times the pressure stiffening), and which regains its share D_n of the isoperimetric deficit
    as D_n [1 - (1 + x/p_n)^-2], since the deficit is quadratic in the amplitude."""
    t = sec[tkey]
    pn = (2.0 / 3.0) * (NMODE[None, :] ** 2 - 1) * (t / (sec["Ri"] + t / 2))[:, None] ** 3
    Dn = sec["dA"][:, None] * sec["sh"]
    x = np.atleast_1d(x)[:, None, None]
    return sec["dy"] * 1e-3 * np.sum(Dn[None] * (1.0 - (1.0 + x / pn[None]) ** -2), axis=(1, 2))


def corrected(cv, Vq, V0, p, val, k0, Cp=0.0, kx=1.0, m=600, sec=None, tkey="t"):
    """Pressure at the measured volumes Vq of closure 4 with one correction, the port tubes in parallel and,
    with sec, the rounding of the cross-sections in series.  The spheroid volume W is the parameter: x = P_sph(W)
    (with the factor c or the exponent n applied), the shape mode holds v = x / (kx k0 + x/D) (shape_reserve
    solved for v), the rounding rounding_volume(x), the ports Cp x, and V = W + v + rounding + Cp x is monotonic
    in W, so P(Vq) follows by interpolation."""
    W = V0 + (np.max(Vq) - V0) * np.linspace(0.0, 1.0, m)
    if p == "c":
        x = val * cv(W)
    elif p == "n":
        x = cv(W, val)
    else:
        x = cv(W)
    v = x / (kx * k0 + x / (val * V0)) if (p == "d" and val > 0) else 0.0 * x
    if sec is not None:
        v = v + rounding_volume(sec, x, tkey)
    return np.interp(Vq, W + v + Cp * x, x)


def reserve_study(ph):
    """Closure 4 (K = 2) with the stiffness factor c, the exponent n or the shape reserve delta on the phantoms,
    with the port tubes rigid (as in the rest of the section) and compliant (port_compliance)."""
    hearts = ph["hearts"]
    ports = port_compliance(hearts)
    geo = geometric_reserve(hearts, ports)
    grids = {"c": C_GRID, "n": N_GRID, "d": D_GRID}
    cv = {h.name: ph["rows"][h.name][("k2", "w", "curve")] for h in hearts}
    k0 = {h.name: float(cv[h.name](np.array([h.V0 * 1.0001]))[0] / (h.V0 * 1e-4)) for h in hearts}
    Cp = lambda pm, h: ports[h.name]["C"] if pm == "ports" else 0.0
    unit = lambda h, p, val, pm, kx=1.0: corrected(cv[h.name], h.V[h.loaded], h.V0, p, val, k0[h.name], Cp(pm, h), kx)
    out = dict(ports=ports, geo=geo, k0=k0, fit={}, shared={}, transfer={}, profile={}, kx={})
    for pm in ["rigid", "ports"]:
        for p in ["c", "n", "d"]:
            for h in hearts:
                P = h.P[h.loaded]
                out["fit"][(pm, p, h.name)] = cr.fit1(lambda val: cr.rmse(h.C1 * unit(h, p, val, pm) / MMHG - P), grids[p])
            val, _ = cr.fit1(lambda val: cr.rmse(np.concatenate([(h.C1 * unit(h, p, val, pm) / MMHG - h.P[h.loaded]) / h.P.max()
                                                               for h in hearts])), grids[p])
            out["shared"][(pm, p)] = (val, [cr.rmse(h.C1 * unit(h, p, val, pm) / MMHG - h.P[h.loaded]) for h in hearts])
            out["transfer"][(pm, p)] = {h.name: [(hp.name, ls_scale(unit(h, p, out["fit"][(pm, p, hp.name)][0], pm) / MMHG, h.P[h.loaded])[0] / h.C1,
                                                  hp.geom == h.geom) for hp in hearts if hp is not h] for h in hearts}
        for kx in KX:
            out["kx"][(pm, kx)] = {h.name: cr.fit1(lambda val: cr.rmse(h.C1 * unit(h, "d", val, pm, kx) / MMHG - h.P[h.loaded]), D_GRID)[0]
                                   for h in hearts}
        for h in hearts:                       # C1 free: misfit profile over C1 with the reserve re-fitted at every C1
            P = h.P[h.loaded]
            misfit = lambda f: cr.fit1(lambda val: cr.rmse(f * h.C1 * unit(h, "d", val, pm) / MMHG - P), D_GRID)[1]
            prof = np.array([misfit(f) for f in F_GRID])
            ok = np.flatnonzero(prof <= 1.1 * prof.min())          # coarse 10 % interval, refined on a fine grid
            fine = np.exp(np.linspace(np.log(F_GRID[max(ok.min() - 1, 0)]), np.log(F_GRID[min(ok.max() + 1, len(F_GRID) - 1)]), 81))
            pf = np.array([misfit(f) for f in fine])
            i = int(np.argmin(pf))
            ok = fine[pf <= 1.1 * pf[i]]
            out["profile"][(pm, h.name)] = (prof, fine[i], ok.min(), ok.max())
    print("\nshape reserve on the phantoms (closure 4, K = 2, tensile C1):")
    for h in hearts:
        po, g = ports[h.name], geo[h.name]
        print(f"  {h.name}: ports {po['lumen']:.2f} mL lumen, wall {po['wall']:.1f} mL, r_o {', '.join(f'{r:.1f}' for r in po['ro'])} mm, "
              f"compliance {po['C']:.2f} mL/kPa x (1 kPa/C1) = {100 * po['C'] * k0[h.name]:.1f} % of the chamber's; "
              f"isoperimetric reserve of the body {g['D']:.2f} mL ({100 * g['D'] / h.V0:.2f} % V0, body {g['Vbody']:.1f} mL)")
        for pm in ["rigid", "ports"]:
            f = {p: out["fit"][(pm, p, h.name)] for p in "cnd"}
            print(f"     {pm:5s}: c {f['c'][0]:.3f} ({f['c'][1]:.2f})  n {f['n'][0]:.3f} ({f['n'][1]:.2f})  delta {f['d'][0]:.4f} ({f['d'][1]:.2f}) "
                  f"= {f['d'][0] * h.V0:.2f} mL = {f['d'][0] * h.V0 / g['D']:.2f} of the isoperimetric reserve; "
                  f"C1 free: best {out['profile'][(pm, h.name)][1]:.2f}, 10 % interval {out['profile'][(pm, h.name)][2]:.2f}-{out['profile'][(pm, h.name)][3]:.2f}")
    for pm in ["rigid", "ports"]:
        for p in "cnd":
            v, e = out["shared"][(pm, p)]
            t = np.array([x[1] for h in hearts for x in out["transfer"][(pm, p)][h.name]])
            print(f"  {pm:5s} {p}: shared {v:.4f}, RMSE {rng(e)}; transfer C1/C1_tensile {t.min():.3f}-{t.max():.3f}")
        for kx in KX:
            d = np.array([out["kx"][(pm, kx)][h.name] for h in hearts if h.geom == "g1"])
            print(f"  {pm:5s} kx = {kx}: delta " + ", ".join(f"{out['kx'][(pm, kx)][h.name]:.4f}" for h in hearts)
                  + f"; g1 spread {100 * (d.max() - d.min()) / d.mean():.1f} %")
    return out


def rounding_study(ph, res):
    """Closure 4 on the phantoms with the rounding of the measured cross-sections and the port tubes, nothing
    fitted (the zero fit of C1 for comparison with the tensile value), and the shape reserve fitted on top."""
    out = {}
    print("\nrounding of the non-circular cross-sections (closure 4, K = 2; per unit C1, nothing fitted unless stated):")
    for h in ph["hearts"]:
        cv, k0 = ph["rows"][h.name][("k2", "w", "curve")], res["k0"][h.name]
        g, Cp = res["geo"][h.name], res["ports"][h.name]["C"]
        sec = g["sec"]
        V, P = h.V[h.loaded], h.P[h.loaded]
        model = lambda cp, tk="t": corrected(cv, V, h.V0, "c", 1.0, k0, cp, sec=sec, tkey=tk) / MMHG
        r = dict(est={(tk, pm): ls_scale(model(Cp if pm == "ports" else 0.0, tk), P)[0] / h.C1 for tk in TKEYS for pm in ["rigid", "ports"]})
        r["est_ports_only"] = ls_scale(corrected(cv, V, h.V0, "c", 1.0, k0, Cp) / MMHG, P)[0] / h.C1
        r["rmse0"] = cr.rmse(h.C1 * cv(V) / MMHG - P)
        r["rmse"] = {pm: cr.rmse(h.C1 * model(Cp if pm == "ports" else 0.0) - P) for pm in ["rigid", "ports"]}
        r["ratio"] = h.C1 * model(Cp) / P
        r["d_top"] = cr.fit1(lambda d: cr.rmse(h.C1 * corrected(cv, V, h.V0, "d", d, k0, Cp, sec=sec) / MMHG - P), D_GRID)
        xs = np.exp(np.linspace(np.log(1e-5), np.log(50.0), 4000))
        r["P_half"] = float(xs[np.argmin(np.abs(rounding_volume(sec, xs) - g["D"] / 2))]) * h.C1 / MMHG
        r["filled"] = float(rounding_volume(sec, P.max() * MMHG / h.C1)[0] / g["D"])
        r["factor0"] = 1.0 / (1.0 + k0 * float(rounding_volume(sec, 1e-7)[0]) / 1e-7)
        W = h.V0 + (V.max() - h.V0) * np.linspace(0.0, 1.0, 2000)       # volume the model lacks at the first measured pressure
        x = cv(W)
        Vm = np.interp(P * MMHG / h.C1, x, W + rounding_volume(sec, x) + Cp * x)
        r["toe_dV"] = float(V[0] - Vm[0])
        r["resid_dV"] = float(np.sqrt(np.mean((V[1:] - Vm[1:]) ** 2)))
        sl = np.diff(P) / np.diff(V)                                     # slopes between neighbouring points beyond the first
        r["slope_jump"] = float(np.max(np.maximum(sl[1:] / sl[:-1], sl[:-1] / sl[1:])))
        out[h.name] = r
        e = r["est"]
        print(f"  {h.name}: deficit {g['D']:.2f} mL, modes 2/3/4/5/6/7+ " + "/".join(f"{100 * q:.0f}" for q in g["modes"])
              + f" %, wall {g['t']:.1f} mm, t/R_m {g['tR']:.2f}; half regained at {r['P_half']:.0f} mmHg, {100 * r['filled']:.0f} % at P_max; "
              f"stiffness factor at V0 {r['factor0']:.2f}")
        print(f"     C1/C1_tensile: closure 4 {ph['rows'][h.name][('k2', 'w', 'zero')]:.3f}, + rounding {e[('t', 'rigid')]:.3f} "
              f"({e[('t3', 'rigid')]:.3f}-{e[('th', 'rigid')]:.3f}), + rounding + ports {e[('t', 'ports')]:.3f} ({e[('t3', 'ports')]:.3f}-{e[('th', 'ports')]:.3f}), "
              f"ports only {r['est_ports_only']:.3f}, inverse FE {h.C1fe / h.C1:.3f}")
        print(f"     RMSE at the tensile C1: closure 4 {r['rmse0']:.2f}, + rounding {r['rmse']['rigid']:.2f}, + rounding + ports {r['rmse']['ports']:.2f} "
              f"(closure 4 with fitted c {res['fit'][('rigid', 'c', h.name)][1]:.2f}); model/data " + ", ".join(f"{q:.2f}" for q in r["ratio"])
              + f"; reserve on top {100 * r['d_top'][0]:.2f} % (RMSE {r['d_top'][1]:.2f})")
    return out


def rounding_convergence(ph, res):
    """Convergence of closure 4 with the rounding and the port tubes in the discretization of the rounding: the
    spacing of the cross-sections (every subset of the 0.15 mm profile with k times its spacing, for every offset)
    and the Fourier modes kept (the deficit of the modes left out does not round)."""
    hearts = ph["hearts"]
    body = body_profile("lv_perimeter_profile_fine.csv", hearts, res["ports"])
    out = dict(k={}, n={}, modes={}, check=0.0)
    print("\nconvergence of the rounding (closure 4 + rounding + ports, tensile C1): deficit [mL], C1/C1_tensile, RMSE [mmHg]")
    for h in hearts:
        cv, k0, Cp = ph["rows"][h.name][("k2", "w", "curve")], res["k0"][h.name], res["ports"][h.name]["C"]
        V, P = h.V[h.loaded], h.P[h.loaded]
        a = body[h.name]

        def metrics(sec):
            g = corrected(cv, V, h.V0, "c", 1.0, k0, Cp, sec=sec) / MMHG
            return [sec["dy"] * 1e-3 * sec["dA"].sum(), ls_scale(g, P)[0] / h.C1, cr.rmse(h.C1 * g - P)]

        for k in CONV_K:
            out["k"][(h.name, k)] = np.array([metrics(sections(a[o::k], DY_FINE * k)) for o in range(k)])
            out["n"][(h.name, k)] = [len(a[o::k]) for o in range(k)]
        prod = np.array(metrics(res["geo"][h.name]["sec"]))          # the 0.6 mm grid: offset 3 of k = 4
        fine_m = corrected(cv, V, h.V0, "c", 1.0, k0, Cp, m=2400, sec=res["geo"][h.name]["sec"]) / MMHG
        out["interp"] = max(out.get("interp", 0.0), abs(ls_scale(fine_m, P)[0] / h.C1 - prod[1]))
        out["check"] = max(out["check"], float(np.max(np.abs(prod - out["k"][(h.name, 4)][3]))))
        full = sections(a, DY_FINE)
        for N in range(2, 8):                                         # modes 2..N kept; N = 7 keeps all (7+ lumped)
            sh = full["sh"].copy()
            sh[:, N - 1:] = 0.0
            out["modes"][(h.name, N)] = np.array(metrics(dict(full, sh=sh)))
        r = out["k"]
        print(f"  {h.name}: " + "; ".join(f"dy {DY_FINE * k:.2f} mm ({max(out['n'][(h.name, k)])}): D {r[(h.name, k)][:, 0].min():.3f}-{r[(h.name, k)][:, 0].max():.3f}, "
                                         f"C1 {r[(h.name, k)][:, 1].min():.4f}-{r[(h.name, k)][:, 1].max():.4f}" for k in CONV_K[:4])
              + "; modes 2..N, C1: " + ", ".join(f"{N}: {out['modes'][(h.name, N)][1]:.4f}" for N in range(2, 8)))
    ref = {h.name: out["k"][(h.name, 1)][0] for h in hearts}
    out["dev"] = {}
    for k in CONV_K:
        dv = np.array([np.abs(out["k"][(h.name, k)] - ref[h.name]) / np.array([ref[h.name][0], ref[h.name][1], 1.0]) for h in hearts])
        out["dev"][k] = (100 * dv[:, :, 0].max(), 100 * dv[:, :, 1].max(), dv[:, :, 2].max())
        print(f"  dy {DY_FINE * k:5.2f} mm: sections {min(min(out['n'][(h.name, k)]) for h in hearts)}-{max(max(out['n'][(h.name, k)]) for h in hearts)}, "
              f"max change over offsets: deficit {out['dev'][k][0]:.2f} %, C1 {out['dev'][k][1]:.2f} %, RMSE {out['dev'][k][2]:.3f} mmHg")
    dy = np.array([DY_FINE * k for k in CONV_K[1:]])
    out["order"] = float(np.polyfit(np.log(dy), np.log([out["dev"][k][1] for k in CONV_K[1:]]), 1)[0])
    print(f"  0.6 mm grid of Section 9 = offset 3 of dy 0.6 mm in the fine profile to {out['check']:.1e}; order of the C1 change "
          f"{out['order']:.2f}; 2400 instead of 600 points in corrected(): C1 changes by {out['interp']:.1e}")
    return out


# ----------------------------------------------------------------------------- the cylinder of Genet et al.
CYL = ["sph", "k2", "ps", "cyl"]
CYL_LABEL = {"sph": "thick sphere (closure 1)", "k2": "closure 4 ($K = 2$)", "ps": "cylinder, plane strain (closure 3, $\\kappa = 1/2$)",
             "cyl": "cylinder, closed ends \\citep{genet23}"}


def cyl_curves(V0, Vw, a, b, Vmax):
    """The closed cylinder of cylinder_0d.py and the plane-strain cylinder of closure 3, tabulated as in curves()."""
    xmax = np.log(Vmax / V0) / N_GRID[0]
    cyl = ThickCylinder(V0, Vw, a, b)
    return {"cyl": Curve(lambda V: cyl.P_raw(V)[0], V0, xmax),
            "ps": Curve(lambda V: P_kappa(V, V0, Vw, a, b, 0.5, npts=24), V0, xmax)}, cyl


def cylinder_study(ph, co, res):
    """The closed thick-walled cylinder of Genet et al. (2023) and the plane-strain cylinder of closure 3 next to the
    sphere and closure 4. Phantoms: zero fit of C1 (whole and half septum), with the rounding of the cross-sections
    and the port tubes, RMSE at the tensile C1, transfer of the zero-fit factor. Cohort: zero fit, the factor c with
    its map on T/R and H/R and the leave-one-out prediction, the exponent n."""
    hearts, cases = ph["hearts"], co["cases"]
    out = dict(ph={}, co={})
    print("\nthick-walled cylinder (genet23, closed ends) and plane-strain cylinder (closure 3, kappa = 1/2) against the sphere and closure 4:")
    for h in hearts:
        V, P = h.V[h.loaded], h.P[h.loaded]
        r = ph["rows"][h.name]
        cc, cyl = cyl_curves(h.V0, h.Vwn, 2.0, 0.0, h.V.max() * 1.001)
        cv = {"sph": r[("sph", "w", "curve")], "k2": r[("k2", "w", "curve")], **cc}
        half = cyl_curves(h.V0, h.Vwh, 2.0, 0.0, h.V.max() * 1.001)[0]
        sec, Cp = res["geo"][h.name]["sec"], res["ports"][h.name]["C"]
        o = {}
        for base in CYL:
            c = cv[base]
            k0 = float(c(np.array([h.V0 * 1.0001]))[0] / (h.V0 * 1e-4))
            g = corrected(c, V, h.V0, "c", 1.0, k0, Cp, sec=sec) / MMHG
            o[base] = dict(zero=ls_scale(c(V) / MMHG, P)[0] / h.C1, zero_rmse=ls_scale(c(V) / MMHG, P)[1],
                           rnd=ls_scale(corrected(c, V, h.V0, "c", 1.0, k0, 0.0, sec=sec) / MMHG, P)[0] / h.C1,
                           rp=ls_scale(g, P)[0] / h.C1, rmse0=cr.rmse(h.C1 * c(V) / MMHG - P), rmse=cr.rmse(h.C1 * g - P), ratio=h.C1 * g / P,
                           k0=k0)
        for base in ["ps", "cyl"]:
            o[base]["half"] = ls_scale(half[base](V) / MMHG, P)[0] / h.C1
        Vt = V[-1:]
        o["lam"] = float(cyl.P_raw(Vt)[1][0])
        o["closed"] = float(cyl.P_raw(Vt)[0][0] / cyl.P_raw(Vt, lam=1.0)[0][0])
        m = V > h.V0 * 1.0001
        o["interp"] = float(np.max(np.abs(cyl.P_raw(V[m])[0] / cv["cyl"](V[m]) - 1)))
        out["ph"][h.name] = o
        print(f"  {h.name}: zero-fit C1/C1_tensile " + ", ".join(f"{PLAIN.get(b, b)} {o[b]['zero']:.3f}" for b in CYL)
              + f" (cylinder, half septum {o['cyl']['half']:.3f}); + rounding + ports " + ", ".join(f"{PLAIN.get(b, b)} {o[b]['rp']:.3f}" for b in CYL)
              + f"; RMSE at the tensile C1 " + ", ".join(f"{PLAIN.get(b, b)} {o[b]['rmse0']:.2f}/{o[b]['rmse']:.2f}" for b in CYL)
              + f"; cylinder at P_max: lam {o['lam']:.4f}, P/P_plane strain {o['closed']:.4f}; interpolation {o['interp']:.0e}")
    for base in CYL:
        out[("tr", base)] = [out["ph"][h.name][base]["zero"] / out["ph"][hp.name][base]["zero"] for h in hearts for hp in hearts if hp is not h]
    for d in cases:
        Vl, Pl = d["V"][d["load"]], d["P"][d["load"]]
        idx = d["idx"]
        cc, cyl = cyl_curves(d["V0"], d["Vw"], d["a"], d["b"], Vl.max() * 1.001)
        cv = {"sph": d["cv"]["sph"], "k2": d["cv"]["k2"], **cc}
        o = {}
        for base in CYL:
            c = cv[base]
            f = c(Vl) / MMHG
            cb, e = ls_scale(f, Pl)
            n, en = fit_n(lambda n: cr.rmse(c(Vl, n) / MMHG - Pl))
            o[base] = dict(zero=cr.rmse(f - Pl), zratio=f[idx] / Pl[idx], zexpo=cr.local_exponent(Vl, np.maximum(f, 1e-12), Vl[idx]),
                           c=cb, c_rmse=e, cratio=cb * f[idx] / Pl[idx], cres=cb * f - Pl, n=n, n_rmse=en, f=f)
        o["lam"] = cyl.P_raw(Vl[idx])[1]
        o["closed"] = float(cyl.P_raw(Vl[idx][-1:])[0][0] / cyl.P_raw(Vl[idx][-1:], lam=1.0)[0][0])
        o["interp"] = float(np.max(np.abs(cyl.P_raw(Vl[1:])[0] - cv["cyl"](Vl[1:]))) / MMHG)
        out["co"][d["case"]] = o
    TR, HR = np.array([d["TR"] for d in cases]), np.array([d["HR"] for d in cases])
    for base in CYL:
        c = np.array([out["co"][d["case"]][base]["c"] for d in cases])
        out[("map", base)] = cr.linfit2(TR, HR, c)
        loo = []
        for i, d in enumerate(cases):
            m = np.arange(len(cases)) != i
            cm, _ = cr.linfit2(TR[m], HR[m], c[m])
            ci = cm[0] + cm[1] * d["TR"] + cm[2] * d["HR"]
            loo.append((ci, cr.rmse(ci * out["co"][d["case"]][base]["f"] - d["P"][d["load"]])))
        out[("loo", base)] = np.array(loo)
    col = lambda base, k: np.array([out["co"][d["case"]][base][k] for d in cases])
    for base in CYL:
        z, ex, cz = np.vstack(col(base, "zratio")), np.vstack(col(base, "zexpo")), np.vstack(col(base, "cratio"))
        (cm, rm), loo = out[("map", base)], out[("loo", base)]
        print(f"  cohort, {PLAIN.get(base, base)}: zero fit {rng(col(base, 'zero'), '{:.1f}')}, P/P_3D at 2/50 mmHg {rng(z[:, 0])}/{rng(z[:, -1])}, "
              f"exponent at 50 mmHg {rng(ex[:, -1], '{:.1f}')}; c {rng(col(base, 'c'))} RMSE {rng(col(base, 'c_rmse'))} (median {np.median(col(base, 'c_rmse')):.2f}), "
              f"cP/P_3D at {cr.PROBE} " + ", ".join(rng(cz[:, j]) for j in range(len(cr.PROBE)))
              + f"; n {rng(col(base, 'n'), '{:.3f}')} RMSE {rng(col(base, 'n_rmse'))} (median {np.median(col(base, 'n_rmse')):.2f}); "
              f"map c = {cm[0]:.3f} + {cm[1]:.3f} T/R + {cm[2]:.4f} H/R (rms {rm:.4f}), leave-one-out RMSE {rng(loo[:, 1])} (median {np.median(loo[:, 1]):.2f})")
    lam = np.vstack([out["co"][d["case"]]["lam"] for d in cases])
    print(f"  cohort, cylinder: lam at 2/50 mmHg {rng(lam[:, 0], '{:.4f}')}/{rng(lam[:, -1], '{:.4f}')}; closed / plane strain at 50 mmHg "
          f"{rng([out['co'][d['case']]['closed'] for d in cases], '{:.3f}')}; interpolation {max(out['co'][d['case']]['interp'] for d in cases):.0e} mmHg")
    print("  transfer of the zero-fit factor among the phantoms: " + ", ".join(f"{PLAIN.get(b, b)} {rng(out[('tr', b)])}" for b in CYL))
    return out


PHI_FIT = np.r_[np.linspace(0.02, 0.98, 49), 0.985, 0.99, 0.995, 0.998, 1.0]   # wall fractions of the misfit profile
X_FIT = np.linspace(-0.10, 0.04, 29)            # ln(V0_fit/V0_3D), grid before the golden-section refinement
X_FINE = np.linspace(-0.10, 0.04, 1401)         # ln(V0_fit/V0_3D) for the 10 % range of L (step 1e-4)
X_WALL = np.linspace(-0.20, 0.04, 25)           # ln(V0_fit/V0_3D) with the wall volume of the 3D runs
V_TAB = np.linspace(0.80, 1.80, 601)            # V/V0 at which the cylinder is tabulated for the profile


def _best(cost, grid, iters=30):
    """Grid, then golden section in the bracket of the best grid point; the grid point itself if it is better (a
    minimum on the bound)."""
    vals = np.array([cost(x) for x in grid])
    k = int(np.argmin(vals))
    x, v = cr.golden(cost, grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)], iters)
    return (x, v) if v < vals[k] else (float(grid[k]), float(vals[k]))


def cylinder_geometry_fits(co):
    """Inner radius Ri, outer radius Re and length L of the closed cylinder fitted to each cohort case, with the passive
    law of the 3D runs (their a and b), least squares in mmHg on the loading branch. The pressure-volume relation
    depends on the three only through the cavity volume V0 = pi Ri^2 L and the wall fraction
    phi = 1 - (Ri/Re)^2 = Vw/(V0 + Vw): (s Ri, s Re, L/s^2) gives the same curve for every s, so the three are not
    identifiable together. Ri is therefore fixed from the reference volume, Ri = (V0_3D/(pi H))^(1/2), the inner
    radius of the cylinder with the cavity volume and the height of the 3D run, and Re and L are fitted: for each phi
    of PHI_FIT the best V0 (the cylinder tabulated once per phi in V/V0), golden section in phi, and the ranges of Re
    and L over all (phi, V0) whose misfit is within 10 % of the minimum (Re from the profile in phi, its ends
    interpolated linearly; L from X_FINE at every phi of PHI_FIT), with L = V0/(pi Ri^2) and Re = Ri (1 - phi)^(-1/2).
    For comparison, the wall held at the volume of the 3D wall with V0 the one free parameter (L = V0/(pi Ri^2),
    Re = (Ri^2 + Vw/(pi L))^(1/2)), and how much an unbounded wall stiffens the cylinder with the 3D cavity at the
    50 mmHg volume."""
    cases = co["cases"]
    tabs = {}

    def table(phi, a, b):
        key = (float(phi), a, b)
        if key not in tabs:
            tabs[key] = ThickCylinder(1.0, a=a, b=b, phi=phi).P(V_TAB) / MMHG
        return tabs[key]

    out = {}
    for d in cases:
        Vl, Pl, V0, Vw, a, b = d["V"][d["load"]], d["P"][d["load"]], d["V0"], d["Vw"], d["a"], d["b"]
        idx = d["idx"]
        r = dict(R=cr.R_COH, Re3d=cr.R_COH + d["T"], H=d["H"], Ri=np.sqrt(V0 / (np.pi * d["H"])), phi3d=Vw / (V0 + Vw))
        misfit = lambda phi, xx: cr.rmse(np.interp(Vl / (V0 * np.exp(xx)), V_TAB, table(phi, a, b)) - Pl)
        best_x = lambda phi: _best(lambda xx: misfit(phi, xx), X_FIT)
        prof = np.array([best_x(phi) for phi in PHI_FIT])                # (ln V0/V0_3D, misfit) along the profile in phi
        phi, _ = _best(lambda q: best_x(q)[1], PHI_FIT, iters=20)
        x, _ = best_x(phi)
        cyl = ThickCylinder(V0 * np.exp(x), a=a, b=b, phi=phi)
        f = cyl.P(Vl) / MMHG
        r.update(phi=phi, v0=float(np.exp(x)), rmse=cr.rmse(f - Pl), f=f, ratio=f[idx] / Pl[idx],
                 vw=(phi / (1 - phi) * np.exp(x) * V0 / Vw) if phi < 1 else np.inf)
        r["interp"] = abs(r["rmse"] - misfit(phi, x))
        thr, e = 1.1 * r["rmse"], prof[:, 1]
        ok = np.flatnonzero(e <= thr)                                    # one interval: the profile has one minimum
        assert np.all(np.diff(ok) == 1), "misfit profile in phi with more than one minimum"
        cross = lambda i, j: float(PHI_FIT[i] + (thr - e[i]) / (e[j] - e[i]) * (PHI_FIT[j] - PHI_FIT[i]))
        r["phi_lo"] = cross(ok[0] - 1, ok[0]) if ok[0] > 0 else float(PHI_FIT[0])
        r["phi_hi"] = cross(ok[-1], ok[-1] + 1) if ok[-1] < len(PHI_FIT) - 1 else 1.0
        rad = lambda q: r["Ri"] / np.sqrt(1 - q) if q < 1 else np.inf
        r["Re"], r["Re_lo"], r["Re_hi"] = rad(phi), rad(r["phi_lo"]), rad(r["phi_hi"])
        r["L"] = r["v0"] * d["H"]                                         # V0 = pi Ri^2 L with Ri = (V0_3D/(pi H))^(1/2)
        Vx = (Vl[None, :] / (V0 * np.exp(X_FINE)[:, None])).ravel()
        inside = np.zeros(len(X_FINE), bool)
        for q in PHI_FIT:
            res_q = np.interp(Vx, V_TAB, table(q, a, b)).reshape(len(X_FINE), -1) - Pl
            inside |= np.sqrt(np.mean(res_q ** 2, axis=1)) <= thr
        assert inside.any() and not inside[0] and not inside[-1], "10 % range of L at the end of X_FINE"
        r["L_lo"], r["L_hi"] = (float(np.exp(X_FINE[inside].min())) * d["H"], float(np.exp(X_FINE[inside].max())) * d["H"])
        # for comparison: the wall volume of the 3D run, V0 free
        cost = lambda xx: cr.rmse(ThickCylinder(V0 * np.exp(xx), Vw, a, b).P(Vl) / MMHG - Pl)
        xw, ew = _best(cost, X_WALL, iters=40)
        Lw = float(np.exp(xw)) * d["H"]
        r["wall"] = dict(v0=float(np.exp(xw)), rmse=ew, L=Lw, Re=float(np.sqrt(r["Ri"] ** 2 + Vw / (np.pi * Lw))))
        V50 = Vl[idx[-1:]]
        P3d = ThickCylinder(V0, Vw, a, b).P(V50)[0]
        r["gain50"] = float(ThickCylinder(V0, a=a, b=b, phi=1.0).P(V50)[0] / P3d)       # unbounded wall, 3D cavity
        r["need50"] = float(Pl[idx[-1]] * MMHG / P3d)
        out[d["case"]] = r
    col = lambda k: np.array([out[d["case"]][k] for d in cases])
    wcol = lambda k: np.array([out[d["case"]]["wall"][k] for d in cases])
    rz = np.vstack(col("ratio"))
    print("\nclosed cylinder with the passive law of the 3D runs, Ri, Re and L per case (Ri fixed from the reference volume):")
    print(f"  Ri {rng(col('Ri'), '{:.3f}')} cm (3D R {cr.R_COH:.2f}); Re {rng(col('Re'), '{:.2f}')} cm (3D R + T {rng(col('Re3d'), '{:.2f}')}), "
          f"within 10 % from {rng(col('Re_lo'), '{:.2f}')} up to {rng(col('Re_hi'), '{:.2f}')}; L {rng(col('L'), '{:.2f}')} cm (3D H "
          f"{rng(col('H'), '{:.2f}')}), L/H {rng(col('v0'), '{:.3f}')}, within 10 % {rng(col('L_lo') / col('H'), '{:.3f}')} to "
          f"{rng(col('L_hi') / col('H'), '{:.3f}')}; RMSE {rng(col('rmse'))} (median {np.median(col('rmse')):.2f}); P/P_3D at {cr.PROBE} mmHg "
          + ", ".join(rng(rz[:, j]) for j in range(len(cr.PROBE))) + f"; Vw/Vw_3D {rng(col('vw'), '{:.0f}')}; interpolation {col('interp').max():.0e} mmHg")
    print(f"  wall volume of the 3D run, V0 free: V0/V0_3D = L/H {rng(wcol('v0'), '{:.3f}')}, Re {rng(wcol('Re'), '{:.2f}')} cm, "
          f"RMSE {rng(wcol('rmse'))} (median {np.median(wcol('rmse')):.2f})")
    print(f"  3D cavity volume, unbounded wall over the 3D wall at the 50 mmHg volume: {rng(col('gain50'))}; 3D over the cylinder there {rng(col('need50'))}")
    return out


def cohort_reserve(co):
    """The shape reserve on the cohort (it can only soften; the fixed-base 3D runs are stiffer)."""
    res = []
    for d in co["cases"]:
        Vl, Pl = d["V"][d["load"]], d["P"][d["load"]]
        cv = d["cv"]["k2"]
        k0 = float(cv(np.array([d["V0"] * 1.0001]))[0] / (d["V0"] * 1e-4))
        res.append(cr.fit1(lambda val: cr.rmse(corrected(cv, Vl, d["V0"], "d", val, k0) / MMHG - Pl), np.linspace(0.0, 0.05, 26)))
    res = np.array(res)
    print(f"\ncohort, shape reserve (delta >= 0): delta {res[:, 0].min():.4f}-{res[:, 0].max():.4f}, RMSE {res[:, 1].min():.2f}-{res[:, 1].max():.2f}")
    return res


# ----------------------------------------------------------------------------- main
def run(tables_dir=None, figures_dir=None):
    out = {"ph": phantoms(), "co": cohort()}
    out["res"] = reserve_study(out["ph"])
    out["rnd"] = rounding_study(out["ph"], out["res"])
    out["conv"] = rounding_convergence(out["ph"], out["res"])
    out["co_res"] = cohort_reserve(out["co"])
    out["cyl"] = cylinder_study(out["ph"], out["co"], out["res"])
    out["cylfit"] = cylinder_geometry_fits(out["co"])
    if tables_dir:
        write_tables(tables_dir, out)
    if figures_dir:
        write_figures(figures_dir, out)
    return out


def summary(out):
    """Rows of the variant table: cohort coefficient, cohort RMSE (range, median), phantom coefficient, transfer."""
    ph, co = out["ph"], out["co"]
    cases, hearts = co["cases"], ph["hearts"]
    col = lambda k: np.array([d[k] for d in cases])
    rows = []
    for base, p in VARIANTS:
        coef = col((base, p))
        e = col((base, p, "rmse"))
        pc = [ph["rows"][h.name][(base, "w", "zero")] if p == "c" else ph["rows"][h.name][(base, "n")] for h in hearts]
        tr = [x[1] for h in hearts for x in ph["transfer"][(base, p)][h.name]]
        rows.append((LABEL[base], f"${p}$", rng(coef, "{:.2f}" if p == "c" else "{:.3f}"), rng(e), f"{np.median(e):.2f}",
                     rng(pc, "{:.2f}" if p == "c" else "{:.3f}"), rng(tr)))
    e = col("loo_rmse")
    rows.append((LABEL["k2"], "$c$ from the map", rng(col("c_loo")), rng(e), f"{np.median(e):.2f}", "", ""))
    res, cres = out["res"], out["co_res"]
    pd = [100 * res["fit"][("rigid", "d", h.name)][0] for h in hearts]
    tr = [x[1] for h in hearts for x in res["transfer"][("rigid", "d")][h.name]]
    rows.append((LABEL["k2"], r"shape reserve $\delta$ [\%]", rng(100 * cres[:, 0]), rng(cres[:, 1]), f"{np.median(cres[:, 1]):.2f}",
                 rng(pd), rng(tr)))
    e = col("gn_rmse")
    tr = [x[1] for h in hearts for x in ph["transfer"]["thin2"][h.name]]
    rows.append(("current model", r"$\gamma, n$ (two)", "", rng(e), f"{np.median(e):.2f}", "", rng(tr)))
    return rows


def write_tables(d, out):
    os.makedirs(d, exist_ok=True)
    ph, co = out["ph"], out["co"]
    cases, hearts = co["cases"], ph["hearts"]
    col = lambda k: np.array([dd[k] for dd in cases])
    with open(os.path.join(d, "spheroid_variants.tex"), "w") as f:
        f.write("% generated by scripts/spheroid_fits.py -- do not edit\n")
        f.write("\\begin{tabular}{llccccc}\n\\toprule\n")
        f.write(" & & \\multicolumn{3}{c}{cohort (25 cases)} & \\multicolumn{2}{c}{phantoms (4)} \\\\\n")
        f.write("\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}\n")
        f.write("physics & coefficient & value & RMSE [mmHg] & median & value & $C_1/C_1^{\\mathrm{tensile}}$, transfer \\\\\n\\midrule\n")
        for r in summary(out):
            f.write(" & ".join(r) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    with open(os.path.join(d, "spheroid_phantoms.tex"), "w") as f:
        f.write("% generated by scripts/spheroid_fits.py -- do not edit\n")
        f.write("\\begin{tabular}{lcccccccc}\n\\toprule\n")
        f.write(" & & & \\multicolumn{4}{c}{zero fit, $C_1/C_1^{\\mathrm{tensile}}$ ($=c$)} & & \\\\\n\\cmidrule(lr){4-7}\n")
        f.write("phantom & $H/R$ & $T/R$ & sphere & $K = 0$ & $K = 2$ & $K = 2$, half septum & RMSE [mmHg] & inverse FE \\\\\n\\midrule\n")
        for h in hearts:
            r = ph["rows"][h.name]
            R_, T_, H_ = r["geo_w"]
            f.write(f"{h.name.replace(',', ', ')} & {H_ / R_:.2f} & {T_ / R_:.2f} & {r[('sph', 'w', 'zero')]:.2f} & {r[('k0', 'w', 'zero')]:.2f} & "
                    f"{r[('k2', 'w', 'zero')]:.2f} & {r[('k2', 'h', 'zero')]:.2f} & {r[('k2', 'w', 'zero_rmse')]:.2f} & {h.C1fe / h.C1:.2f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    with open(os.path.join(d, "spheroid_clamped.tex"), "w") as f:
        f.write("% generated by scripts/spheroid_fits.py -- do not edit\n")
        f.write("\\begin{tabular}{ll" + "c" * len(cr.PROBE) + "}\n\\toprule\n")
        f.write(" & & \\multicolumn{%d}{c}{$P_{0\\mathrm D}/P_{3\\mathrm D}$ at $P_{3\\mathrm D}$ [mmHg]} \\\\\n" % len(cr.PROBE))
        f.write("\\cmidrule(lr){3-%d}\n" % (2 + len(cr.PROBE)))
        f.write("case & layered field & " + " & ".join(f"{p:g}" for p in cr.PROBE) + " \\\\\n\\midrule\n")
        for i, name in enumerate(CLAMP_CASES):
            for j, (k, v) in enumerate(co["clamped"][name].items()):
                f.write((name.replace("_", "\\_") if j == 0 else "") + " & " + k + " & " + " & ".join(f"{x:.2f}" for x in v) + " \\\\\n")
            if i < len(CLAMP_CASES) - 1:
                f.write("\\midrule\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    # numbers
    rws = ph["rows"]
    pz = lambda base, key="w": [rws[h.name][(base, key, "zero")] for h in hearts]
    trv = lambda key: [x[1] for h in hearts for x in ph["transfer"][key][h.name]]
    cm, rm = co[("map", "k2", "c")]
    nm, rnm = co[("map", "k2", "n")]
    rz2, rc2 = np.vstack(col(("k2", "zratio"))), np.vstack(col(("k2", "c", "ratio")))
    e3, e0, e2 = np.vstack(col("expo3d")), np.vstack(col(("k0", "zexpo"))), np.vstack(col(("k2", "zexpo")))
    th = np.array([dd["theta"] for dd in cases])
    nums = {
        "PhZeroSph": rng(pz("sph")), "PhZeroKz": rng(pz("k0")), "PhZeroKtwo": rng(pz("k2")), "PhZeroKtwoHalf": rng(pz("k2", "h")),
        "PhRmseKtwo": rng([rws[h.name][("k2", "w", "zero_rmse")] for h in hearts]),
        "PhNKtwo": rng([rws[h.name][("k2", "n")] for h in hearts], "{:.3f}"),
        "PhSharedC": f"{ph['shared'][('k2', 'c')][0]:.2f}", "PhSharedCRmse": rng(ph["shared"][("k2", "c")][1]),
        "PhSharedN": f"{ph['shared'][('k2', 'n')][0]:.3f}", "PhSharedNRmse": rng(ph["shared"][("k2", "n")][1]),
        "PhTrC": rng(trv(("k2", "c"))), "PhTrN": rng(trv(("k2", "n"))), "PhTrCw": rng(trv("thick")), "PhTrThin": rng(trv("thin2")),
        "PhTrSphC": rng(trv(("sph", "c"))), "PhFe": rng([h.C1fe / h.C1 for h in hearts]),
        "PhKappa": rng(np.concatenate([rws[h.name]["theta"][:, 0] for h in hearts]), "{:.3f}"),
        "CoZeroSph": rng(col(("sph", "zero")), "{:.1f}"), "CoZeroKz": rng(col(("k0", "zero")), "{:.1f}"),
        "CoZeroKtwo": rng(col(("k2", "zero")), "{:.1f}"),
        "CoC": rng(col(("k2", "c"))), "CoCRmse": rng(col(("k2", "c", "rmse"))), "CoCRmseMed": f"{np.median(col(('k2', 'c', 'rmse'))):.2f}",
        "CoN": rng(col(("k2", "n")), "{:.3f}"), "CoNRmse": rng(col(("k2", "n", "rmse"))),
        "CoKzC": rng(col(("k0", "c"))), "CoKzCRmse": rng(col(("k0", "c", "rmse"))),
        "CoKzN": rng(col(("k0", "n")), "{:.3f}"), "CoKzNRmse": rng(col(("k0", "n", "rmse"))),
        "CoSphN": rng(col(("sph", "n")), "{:.3f}"), "CoSphNRmse": rng(col(("sph", "n", "rmse"))),
        "CoSphC": rng(col(("sph", "c"))), "CoSphCRmse": rng(col(("sph", "c", "rmse"))),
        "CoMapZero": f"{cm[0]:.2f}", "CoMapTR": f"{cm[1]:.2f}", "CoMapHR": f"{-cm[2]:.3f}", "CoMapRms": f"{rm:.3f}",
        "CoNMapZero": f"{nm[0]:.3f}", "CoNMapTR": f"{nm[1]:.3f}", "CoNMapHR": f"{nm[2]:.4f}", "CoNMapRms": f"{rnm:.4f}",
        "CoLooErr": f"{np.abs(col('c_loo') - col(('k2', 'c'))).max():.3f}", "CoLooRmse": rng(col("loo_rmse")),
        "CoLooRmseMed": f"{np.median(col('loo_rmse')):.2f}",
        "CoBlIcpt": f"{co['bl'][0][0]:.2f}", "CoBlSlope": f"{co['bl'][0][1]:.1f}", "CoBlRms": f"{co['bl'][1]:.3f}",
        "CoBlRsq": f"{co['bl'][2]:.2f}", "CoBlRange": rng([co['bl'][3], co['bl'][4]]),
        "CoMapRsq": f"{1 - rm**2 * len(cases) / np.sum((col(('k2', 'c')) - col(('k2', 'c')).mean()) ** 2):.2f}",
        "CoNRmseMed": f"{np.median(col(('k2', 'n', 'rmse'))):.2f}", "CoKzCRmseMed": f"{np.median(col(('k0', 'c', 'rmse'))):.2f}",
        "CoGnMed": f"{np.median(col('gn_rmse')):.2f}",
        "CoJointC": f"{co['c_joint']:.2f}", "CoJointRmse": rng(col("joint_rmse")), "CoGn": rng(col("gn_rmse")),
        "CoRatioLow": rng(rz2[:, 0]), "CoRatioTop": rng(rz2[:, -1]),
        "CoRatioCLow": rng(rc2[:, 0]), "CoRatioCMid": rng(rc2[:, cr.PROBE.index(10.0)]), "CoRatioCTop": rng(rc2[:, -1]),
        "CoExpoThreeD": rng(e3[:, -1], "{:.1f}"), "CoExpoKz": rng(e0[:, -1], "{:.1f}"), "CoExpoKtwo": rng(e2[:, -1], "{:.1f}"),
        "CoExpoThreeDLow": rng(e3[:, 0], "{:.1f}"), "CoExpoKtwoLow": rng(e2[:, 0], "{:.1f}"),
        "CoKappaLow": rng(th[:, 0, 0], "{:.3f}"), "CoKappaTop": rng(th[:, -1, 0], "{:.3f}"),
        "CoInterp": sci(col('interp_err').max()),
    }
    cth, ctk = co["clamped"][CLAMP_CASES[0]], co["clamped"][CLAMP_CASES[1]]
    kmax = f"clamped, $K = {CLAMP_K[-1]}$"
    nums.update({"ClThinLow": f"{cth[kmax][0]:.2f}", "ClThinTop": f"{cth[kmax][-1]:.2f}", "ClThickLow": f"{ctk[kmax][0]:.2f}",
                 "ClThickTop": f"{ctk[kmax][-1]:.2f}", "ClKmax": f"{CLAMP_K[-1]}",
                 "ClLastStep": f"{100 * max(abs(cth[kmax][-1] / cth[f'clamped, $K = {CLAMP_K[-2]}$'][-1] - 1), abs(ctk[kmax][-1] / ctk[f'clamped, $K = {CLAMP_K[-2]}$'][-1] - 1)):.1f}"})
    with open(os.path.join(d, "spheroid_fits_numbers.tex"), "w") as f:
        f.write("% generated by scripts/spheroid_fits.py -- do not edit\n")
        for k, v in nums.items():
            f.write(f"\\newcommand{{\\numSpf{k}}}{{{v}}}\n")
    write_reserve_tables(d, out)
    write_cylinder_tables(d, out)
    print(f"wrote {d}/spheroid_variants.tex, spheroid_phantoms.tex, spheroid_clamped.tex, spheroid_fits_numbers.tex")


def write_reserve_tables(d, out):
    ph, res = out["ph"], out["res"]
    hearts = ph["hearts"]
    po, geo, k0 = res["ports"], res["geo"], res["k0"]
    rnd = out["rnd"]
    with open(os.path.join(d, "spheroid_reserve_geom.tex"), "w") as f:
        f.write("% generated by scripts/spheroid_fits.py -- do not edit\n")
        f.write("\\begin{tabular}{lcccccccccc}\n\\toprule\n")
        f.write(" & \\multicolumn{2}{c}{LV port tubes} & \\multicolumn{8}{c}{chamber body below the port necks} \\\\\n")
        f.write("\\cmidrule(lr){2-3}\\cmidrule(lr){4-11}\n")
        f.write("phantom & lumen & compliance & median & \\multicolumn{2}{c}{deficit} & \\multicolumn{2}{c}{share of mode} & wall & & half regained \\\\\n")
        f.write(" & [mL] & [\\% of chamber] & $A/A_\\circ$ & [mL] & [\\% of $V_0$] & $n = 2$ & $n = 3$ & $\\bar t$ [mm] & $\\bar t/R_m$ & at [mmHg] \\\\\n\\midrule\n")
        for h in hearts:
            p, g = po[h.name], geo[h.name]
            f.write(f"{h.name.replace(',', ', ')} & {p['lumen']:.2f} & {100 * p['C'] * k0[h.name]:.1f} & {g['ratio']:.3f} & {g['D']:.2f} & "
                    f"{100 * g['D'] / h.V0:.2f} & {100 * g['modes'][0]:.0f}\\,\\% & {100 * g['modes'][1]:.0f}\\,\\% & {g['t']:.1f} & {g['tR']:.2f} & "
                    f"{rnd[h.name]['P_half']:.0f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    with open(os.path.join(d, "spheroid_rounding.tex"), "w") as f:
        f.write("% generated by scripts/spheroid_fits.py -- do not edit\n")
        f.write("\\begin{tabular}{lcccccccc}\n\\toprule\n")
        f.write(" & \\multicolumn{4}{c}{zero-fit $C_1/C_1^{\\mathrm{tensile}}$} & \\multicolumn{3}{c}{RMSE at the tensile $C_1$ [mmHg]} & reserve \\\\\n")
        f.write("\\cmidrule(lr){2-5}\\cmidrule(lr){6-8}\n")
        f.write("phantom & closure 4 & + rounding & + rounding, ports & inverse FE & closure 4 & + rounding, ports & fitted $c$ & on top \\\\\n\\midrule\n")
        for h in hearts:
            r, e = rnd[h.name], rnd[h.name]["est"]
            f.write(f"{h.name.replace(',', ', ')} & {ph['rows'][h.name][('k2', 'w', 'zero')]:.2f} & "
                    f"{e[('t', 'rigid')]:.2f} ({e[('t3', 'rigid')]:.2f}--{e[('th', 'rigid')]:.2f}) & "
                    f"{e[('t', 'ports')]:.2f} ({e[('t3', 'ports')]:.2f}--{e[('th', 'ports')]:.2f}) & {h.C1fe / h.C1:.2f} & "
                    f"{r['rmse0']:.2f} & {r['rmse']['ports']:.2f} & {res['fit'][('rigid', 'c', h.name)][1]:.2f} & "
                    f"{100 * r['d_top'][0]:.2f}\\,\\% ({r['d_top'][1]:.2f}) \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    with open(os.path.join(d, "spheroid_reserve.tex"), "w") as f:
        f.write("% generated by scripts/spheroid_fits.py -- do not edit\n")
        f.write("\\begin{tabular}{llcccccccc}\n\\toprule\n")
        f.write(" & & \\multicolumn{2}{c}{factor $c$} & \\multicolumn{2}{c}{exponent $n$} & \\multicolumn{4}{c}{shape reserve $\\delta$} \\\\\n")
        f.write("\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-10}\n")
        f.write("phantom & ports & value & RMSE & value & RMSE & [\\% of $V_0$] & RMSE & / deficit & $C_1$ free \\\\\n\\midrule\n")
        for h in hearts:
            for j, pm in enumerate(["rigid", "ports"]):
                c, n, dl = (res["fit"][(pm, p, h.name)] for p in "cnd")
                pr = res["profile"][(pm, h.name)]
                f.write((h.name.replace(",", ", ") if j == 0 else "") + f" & {'rigid' if pm == 'rigid' else 'compliant'} & {c[0]:.3f} & {c[1]:.2f} & "
                        f"{n[0]:.3f} & {n[1]:.2f} & {100 * dl[0]:.2f} & {dl[1]:.2f} & {dl[0] * h.V0 / geo[h.name]['D']:.2f} & "
                        f"{pr[1]:.2f} ({pr[2]:.2f}--{pr[3]:.2f}) \\\\\n")
        f.write("\\midrule\n")
        for pm in ["rigid", "ports"]:
            cells = []
            for p in "cnd":
                v, e = res["shared"][(pm, p)]
                cells.append((f"{100 * v:.2f}" if p == "d" else f"{v:.3f}") + " & " + rng(e))
            f.write(f"shared & {'rigid' if pm == 'rigid' else 'compliant'} & " + " & ".join(cells) + " & & \\\\\n")
        for pm in ["rigid", "ports"]:
            t = [rng([x[1] for h in hearts for x in res["transfer"][(pm, p)][h.name]]) for p in "cnd"]
            f.write(f"transfer & {'rigid' if pm == 'rigid' else 'compliant'} & \\multicolumn{{2}}{{c}}{{{t[0]}}} & \\multicolumn{{2}}{{c}}{{{t[1]}}} & "
                    f"\\multicolumn{{2}}{{c}}{{{t[2]}}} & & \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    # numbers
    fitv = lambda pm, p: [res["fit"][(pm, p, h.name)][0] for h in hearts]
    fite = lambda pm, p: [res["fit"][(pm, p, h.name)][1] for h in hearts]
    frac = lambda pm: [res["fit"][(pm, "d", h.name)][0] * h.V0 / geo[h.name]["D"] for h in hearts]
    g1 = [h for h in hearts if h.geom == "g1"]
    kxs = lambda pm, kx: np.array([res["kx"][(pm, kx)][h.name] for h in g1])
    spread = lambda a: f"{100 * (a.max() - a.min()) / a.mean():.0f}"
    tr = lambda pm, p: [x[1] for h in hearts for x in res["transfer"][(pm, p)][h.name]]
    best = lambda pm: [res["profile"][(pm, h.name)][1] for h in hearts]
    nums = {
        "PortC": rng([100 * po[h.name]["C"] * k0[h.name] for h in hearts], "{:.0f}"),
        "PortWall": rng([po[h.name]["wall"] for h in hearts], "{:.0f}"), "PortLumen": rng([po[h.name]["lumen"] for h in hearts], "{:.1f}"),
        "GeoD": rng([geo[h.name]["D"] for h in hearts]), "GeoDpct": rng([100 * geo[h.name]["D"] / h.V0 for h in hearts], "{:.1f}"),
        "GeoRatio": rng([geo[h.name]["ratio"] for h in hearts], "{:.3f}"), "GeoBody": rng([100 * geo[h.name]["Vbody"] / h.V0 for h in hearts], "{:.0f}"),
        "DRigid": rng(100 * np.array(fitv("rigid", "d"))), "DRigidG": rng(100 * np.array([res["fit"][("rigid", "d", h.name)][0] for h in g1])),
        "DRigidTwo": f"{100 * res['fit'][('rigid', 'd', 'Mg2,s1')][0]:.2f}",
        "DRigidmL": rng([res["fit"][("rigid", "d", h.name)][0] * h.V0 for h in hearts]),
        "DPorts": rng(100 * np.array(fitv("ports", "d"))), "DPortsmL": rng([res["fit"][("ports", "d", h.name)][0] * h.V0 for h in hearts]),
        "DRigidRmse": rng(fite("rigid", "d")), "CRigidRmse": rng(fite("rigid", "c")),
        "DPortsRmse": rng(fite("ports", "d")), "CPortsRmse": rng(fite("ports", "c")),
        "CPorts": rng(fitv("ports", "c")), "NPorts": rng(fitv("ports", "n"), "{:.3f}"),
        "FracRigid": rng(frac("rigid")), "FracPorts": rng(frac("ports")),
        "DSharedRigid": f"{100 * res['shared'][('rigid', 'd')][0]:.2f}", "DSharedRigidRmse": rng(res["shared"][("rigid", "d")][1]),
        "CSharedRigidRmse": rng(res["shared"][("rigid", "c")][1]),
        "DSharedPorts": f"{100 * res['shared'][('ports', 'd')][0]:.2f}", "DSharedPortsRmse": rng(res["shared"][("ports", "d")][1]),
        "CSharedPorts": f"{res['shared'][('ports', 'c')][0]:.2f}", "CSharedPortsRmse": rng(res["shared"][("ports", "c")][1]),
        "TrDRigid": rng(tr("rigid", "d")), "TrCRigid": rng(tr("rigid", "c")), "TrDPorts": rng(tr("ports", "d")), "TrCPorts": rng(tr("ports", "c")),
        "KxHalfSpread": spread(kxs("rigid", 0.5)), "KxOneSpread": spread(kxs("rigid", 1.0)), "KxTwoSpread": spread(kxs("rigid", 2.0)),
        "KxHalfSpreadPorts": spread(kxs("ports", 0.5)), "KxOneSpreadPorts": spread(kxs("ports", 1.0)), "KxTwoSpreadPorts": spread(kxs("ports", 2.0)),
        "KxHalf": rng(100 * np.array([res["kx"][("rigid", 0.5)][h.name] for h in hearts])),
        "KxTwo": rng(100 * np.array([res["kx"][("rigid", 2.0)][h.name] for h in hearts])),
        "BestRigid": rng(best("rigid")), "BestPorts": rng(best("ports")),
        "CoRes": rng(100 * out["co_res"][:, 0]), "CoResRmse": rng(out["co_res"][:, 1], "{:.1f}"),
    }
    first, rest, second, dv = {"c": [], "d": []}, [], {"d": [], "dv": []}, []
    for h in hearts:                                   # model / data at the measured points, rigid ports
        cv, V, P = ph["rows"][h.name][("k2", "w", "curve")], h.V[h.loaded], h.P[h.loaded]
        dv.append(100 * (V[0] - h.V0) / h.V0)
        for p in "cd":
            r = h.C1 * corrected(cv, V, h.V0, p, res["fit"][("rigid", p, h.name)][0], k0[h.name]) / MMHG / P
            first[p].append(r[0])
            if p == "c":
                rest.extend(r[(V - h.V0) / h.V0 > 0.015])
            elif h.geom == "g1":                       # second point of mould g1, where the reserve is still filling
                second["d"].append(r[1])
                second["dv"].append(100 * (V[1] - h.V0) / h.V0)
    two = next(h for h in hearts if h.name == "Mg2,s1")
    nums.update({"FirstPct": rng(dv, "{:.1f}"), "DSecond": rng(second["d"]), "DSecondPct": rng(second["dv"], "{:.1f}"),
                 "CFirst": rng(first["c"], "{:.1f}"), "DFirst": rng(first["d"]), "CRest": rng(rest),
                 "MgTwoC": f"{res['fit'][('rigid', 'c', two.name)][1]:.2f}", "MgTwoD": f"{res['fit'][('rigid', 'd', two.name)][1]:.2f}",
                 "MgTwoBest": f"{res['profile'][('rigid', two.name)][1]:.2f}", "MgTwoFE": f"{two.C1fe / two.C1:.2f}"})
    est = lambda tk, pm: [rnd[h.name]["est"][(tk, pm)] for h in hearts]
    nums.update({
        "RndModeTwo": rng([100 * geo[h.name]["modes"][0] for h in hearts], "{:.0f}"),
        "RndModeThree": rng([100 * geo[h.name]["modes"][1] for h in hearts], "{:.0f}"),
        "RndModeHigh": rng([100 * geo[h.name]["modes"][2:].sum() for h in hearts], "{:.0f}"),
        "RndT": rng([geo[h.name]["t"] for h in hearts], "{:.1f}"), "RndTR": rng([geo[h.name]["tR"] for h in hearts]),
        "RndPHalf": rng([rnd[h.name]["P_half"] for h in hearts], "{:.0f}"),
        "RndFilled": rng([100 * rnd[h.name]["filled"] for h in hearts], "{:.0f}"),
        "RndFactor": rng([rnd[h.name]["factor0"] for h in hearts]),
        "RndC": rng(est("t", "rigid")), "RndCB": rng(est("t3", "rigid") + est("th", "rigid")),
        "RndCPorts": rng(est("t", "ports")), "RndCPortsB": rng(est("t3", "ports") + est("th", "ports")),
        "RndCPortsOnly": rng([rnd[h.name]["est_ports_only"] for h in hearts]),
        "RndFE": rng([h.C1fe / h.C1 for h in hearts]),
        "RndRmseZero": rng([rnd[h.name]["rmse0"] for h in hearts], "{:.1f}"),
        "RndRmse": rng([rnd[h.name]["rmse"]["ports"] for h in hearts]),
        "RndRmseRigid": rng([rnd[h.name]["rmse"]["rigid"] for h in hearts]),
        "RndFirst": rng([rnd[h.name]["ratio"][0] for h in hearts], "{:.1f}"),
        "RndCTop": rng([1.0 / x for x in est("t", "ports")]),
        "RndToeV": rng([rnd[h.name]["toe_dV"] for h in hearts]),
        "RndToePct": rng([100 * rnd[h.name]["toe_dV"] / h.V0 for h in hearts]),
        "RndResidV": rng([rnd[h.name]["resid_dV"] for h in hearts]),
        "RndSlopeJump": f"{max(rnd[h.name]['slope_jump'] for h in g1):.1f}",
        "RndDTopGOne": f"{100 * max(rnd[h.name]['d_top'][0] for h in g1):.2f}",
        "RndDTopTwo": f"{100 * rnd[two.name]['d_top'][0]:.2f}",
        "RndMgTwoRmse": f"{rnd[two.name]['rmse']['ports']:.2f}", "RndMgTwoRmseD": f"{rnd[two.name]['d_top'][1]:.2f}",
    })
    conv = out["conv"]
    nsec = lambda k: (min(min(conv["n"][(h.name, k)]) for h in hearts), max(max(conv["n"][(h.name, k)]) for h in hearts))
    c1rng = lambda arr: f"{arr.min():.2f}--{arr.max():.2f}"
    with open(os.path.join(d, "spheroid_rounding_conv.tex"), "w") as f:
        f.write("% generated by scripts/spheroid_fits.py -- do not edit\n")
        f.write("\\begin{tabular}{llcccc}\n\\toprule\n")
        f.write(" & sections & zero-fit & \\multicolumn{3}{c}{largest change from the finest} \\\\\n\\cmidrule(lr){4-6}\n")
        f.write("discretization & per phantom & $C_1/C_1^{\\mathrm{tensile}}$ & deficit [\\%] & $C_1$ [\\%] & RMSE [mmHg] \\\\\n\\midrule\n")
        for k in CONV_K:
            lo, hi = nsec(k)
            vals = np.concatenate([conv["k"][(h.name, k)][:, 1] for h in hearts])
            dv = conv["dev"][k]
            tag = " (\\cref{sec:rounding})" if abs(DY_FINE * k - DY) < 1e-9 else ""
            cells = "-- & -- & --" if k == 1 else f"{dv[0]:.2f} & {dv[1]:.2f} & {dv[2]:.3f}"
            f.write(f"spacing {DY_FINE * k:.2f}\\,mm{tag} & {lo}--{hi} & {c1rng(vals)} & {cells} \\\\\n")
        f.write("\\midrule\n")
        allm = {h.name: conv["modes"][(h.name, 7)] for h in hearts}
        for N in range(2, 8):
            vals = np.array([conv["modes"][(h.name, N)][1] for h in hearts])
            dc = max(100 * abs(conv["modes"][(h.name, N)][1] - allm[h.name][1]) / allm[h.name][1] for h in hearts)
            de = max(abs(conv["modes"][(h.name, N)][2] - allm[h.name][2]) for h in hearts)
            lab = "all modes (7 and above as 7)" if N == 7 else ("mode 2" if N == 2 else f"modes 2--{N}")
            cells = "-- & --" if N == 7 else f"{dc:.2f} & {de:.3f}"
            f.write(f"{lab} & & {c1rng(vals)} & & {cells} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    one = max(k for k in CONV_K if conv["dev"][k][1] < 1.0)
    nums.update({
        "ConvNFine": "\\ensuremath{{{}\\text{{--}}{}}}".format(*nsec(1)), "ConvNProd": rng([geo[h.name]["n"] for h in hearts], "{:d}"),
        "ConvDProd": f"{conv['dev'][4][0]:.1f}", "ConvCProd": f"{conv['dev'][4][1]:.2f}", "ConvRmseProd": f"{conv['dev'][4][2]:.2f}",
        "ConvOnePct": f"{DY_FINE * one:.1f}", "ConvOnePctN": "\\ensuremath{{{}\\text{{--}}{}}}".format(*nsec(one)),
        "ConvCoarse": f"{conv['dev'][CONV_K[-1]][1]:.0f}", "ConvCoarseDy": f"{DY_FINE * CONV_K[-1]:.1f}",
        "ConvOrder": f"{conv['order']:.1f}", "ConvInterp": "10^{" + f"{int(np.ceil(np.log10(max(conv['interp'], 1e-16))))}" + "}",
        "ModeTwo": rng([conv["modes"][(h.name, 2)][1] for h in hearts]), "ModeTwoThree": rng([conv["modes"][(h.name, 3)][1] for h in hearts]),
        "ModeLump": f"{max(100 * abs(conv['modes'][(h.name, 6)][1] - conv['modes'][(h.name, 7)][1]) / conv['modes'][(h.name, 7)][1] for h in hearts):.1f}",
    })
    with open(os.path.join(d, "spheroid_reserve_numbers.tex"), "w") as f:
        f.write("% generated by scripts/spheroid_fits.py -- do not edit\n")
        for k, v in nums.items():
            f.write(f"\\newcommand{{\\numRes{k}}}{{{v}}}\n")
    print(f"wrote {d}/spheroid_reserve_geom.tex, spheroid_rounding.tex, spheroid_rounding_conv.tex, spheroid_reserve.tex, "
          f"spheroid_reserve_numbers.tex")


def write_cylinder_tables(d, out):
    ph, co, cy = out["ph"], out["co"], out["cyl"]
    hearts, cases = ph["hearts"], co["cases"]
    pv = lambda base, k: [cy["ph"][h.name][base][k] for h in hearts]
    cv = lambda base, k: np.array([cy["co"][dd["case"]][base][k] for dd in cases])
    half = {"sph": [ph["rows"][h.name][("sph", "h", "zero")] for h in hearts], "k2": [ph["rows"][h.name][("k2", "h", "zero")] for h in hearts],
            "ps": pv("ps", "half"), "cyl": pv("cyl", "half")}
    med = lambda a: f"{rng(a)} ({np.median(a):.2f})"
    j10 = cr.PROBE.index(10.0)
    e3 = np.vstack([dd["expo3d"] for dd in cases])
    rows = [("\\multicolumn{5}{l}{\\emph{phantoms (4), neo-Hookean, measured $V_0$ and $\\Vw$}} \\\\", None),
            ("zero-fit $C_1/C_1^{\\mathrm{tensile}}$", lambda b: rng(pv(b, "zero"))),
            ("\\quad half-septum wall", lambda b: rng(half[b])),
            ("\\quad with the rounding and the ports", lambda b: rng(pv(b, "rp"))),
            ("RMSE at the tensile $C_1$ [mmHg]", lambda b: rng(pv(b, "rmse0"), "{:.1f}")),
            ("\\quad with the rounding and the ports", lambda b: rng(pv(b, "rmse"))),
            ("zero-fit factor transferred, $C_1/C_1^{\\mathrm{tensile}}$", lambda b: rng(cy[("tr", b)])),
            ("\\midrule", None),
            ("\\multicolumn{5}{l}{\\emph{cohort (25), $b = 33.39$, fixed base in 3D}} \\\\", None),
            ("zero fit, RMSE [mmHg]", lambda b: rng(cv(b, "zero"), "{:.1f}")),
            ("\\quad $P_{0\\mathrm D}/P_{3\\mathrm D}$ at 2\\,mmHg", lambda b: rng(np.vstack(cv(b, "zratio"))[:, 0])),
            ("\\quad $P_{0\\mathrm D}/P_{3\\mathrm D}$ at 50\\,mmHg", lambda b: rng(np.vstack(cv(b, "zratio"))[:, -1])),
            (f"\\quad local exponent at 50\\,mmHg (3D: {rng(e3[:, -1], '{:.1f}')})", lambda b: rng(np.vstack(cv(b, "zexpo"))[:, -1], "{:.1f}")),
            ("stiffness factor $c$", lambda b: rng(cv(b, "c"))),
            ("\\quad RMSE [mmHg] (median)", lambda b: med(cv(b, "c_rmse"))),
            ("\\quad $cP_{0\\mathrm D}/P_{3\\mathrm D}$ at 10\\,mmHg", lambda b: rng(np.vstack(cv(b, "cratio"))[:, j10])),
            ("\\quad map in $T/R$ and $H/R$: slope in $H/R$", lambda b: f"${cy[('map', b)][0][2]:.2f}$"),
            ("\\quad $c$ from the map, RMSE [mmHg] (median)", lambda b: med(cy[("loo", b)][:, 1])),
            ("exponent $n$, RMSE [mmHg] (median)", lambda b: med(cv(b, "n_rmse")))]
    with open(os.path.join(d, "spheroid_cylinder.tex"), "w") as f:
        f.write("% generated by scripts/spheroid_fits.py -- do not edit\n")
        f.write("\\begin{tabular}{lcccc}\n\\toprule\n")
        f.write(" & thick sphere & closure 4 & \\multicolumn{2}{c}{thick cylinder} \\\\\n\\cmidrule(lr){4-5}\n")
        f.write(" & (closure 1) & ($K = 2$) & plane strain ($\\kappa = 1/2$) & closed ends \\\\\n\\midrule\n")
        for lab, fn in rows:
            f.write((lab if fn is None else lab + " & " + " & ".join(fn(b) for b in CYL) + " \\\\") + "\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    lam_ph = [cy["ph"][h.name]["lam"] for h in hearts]
    lam_co = np.vstack([cy["co"][dd["case"]]["lam"] for dd in cases])
    clo_ph = [100 * (1 - cy["ph"][h.name]["closed"]) for h in hearts]
    clo_co = [100 * (1 - cy["co"][dd["case"]]["closed"]) for dd in cases]
    (cm, rm), (km, krm) = cy[("map", "cyl")], cy[("map", "k2")]
    cz = np.vstack(cv("cyl", "cratio"))
    nums = {
        "PhZero": rng(pv("cyl", "zero")), "PhZeroHalf": rng(half["cyl"]), "PhRp": rng(pv("cyl", "rp")), "PhRpKtwo": rng(pv("k2", "rp")),
        "PhRmseZero": rng(pv("cyl", "rmse0"), "{:.1f}"), "PhRmse": rng(pv("cyl", "rmse")), "PhRmseKtwo": rng(pv("k2", "rmse")),
        "PhTr": rng(cy[("tr", "cyl")]), "PhLam": rng(lam_ph, "{:.4f}"), "PhClosed": f"{np.ceil(10 * max(clo_ph)) / 10:.1f}",
        "PhRatioZero": rng(np.array(pv("cyl", "zero")) / np.array(pv("k2", "zero")), "{:.3f}"),
        "CoZero": rng(cv("cyl", "zero"), "{:.1f}"), "CoRatioLow": rng(np.vstack(cv("cyl", "zratio"))[:, 0]),
        "CoRatioTop": rng(np.vstack(cv("cyl", "zratio"))[:, -1]), "CoExpo": rng(np.vstack(cv("cyl", "zexpo"))[:, -1], "{:.1f}"),
        "CoExpoPs": rng(np.vstack(cv("ps", "zexpo"))[:, -1], "{:.1f}"),
        "CoC": rng(cv("cyl", "c")), "CoCRmse": rng(cv("cyl", "c_rmse")), "CoCRmseMed": f"{np.median(cv('cyl', 'c_rmse')):.2f}",
        "CoCPsRmseMed": f"{np.median(cv('ps', 'c_rmse')):.2f}", "CoCRatio": rng(cv("cyl", "c") / cv("k2", "c")),
        "CoRatioCLow": rng(cz[:, 0]), "CoRatioCMid": rng(cz[:, j10]), "CoRatioCTop": rng(cz[:, -1]),
        "CoMapZero": f"{cm[0]:.2f}", "CoMapTR": f"{cm[1]:.2f}", "CoMapHR": f"{-cm[2]:.2f}", "CoMapRms": f"{rm:.3f}",
        "CoMapHRKtwo": f"{-km[2]:.2f}", "CoMapRmsKtwo": f"{krm:.3f}",
        "CoLooRmse": rng(cy[("loo", "cyl")][:, 1]), "CoLooRmseMed": f"{np.median(cy[('loo', 'cyl')][:, 1]):.2f}",
        "CoNRmseMed": f"{np.median(cv('cyl', 'n_rmse')):.2f}",
        "CoLamLow": rng(lam_co[:, 0], "{:.3f}"), "CoLamTop": rng(lam_co[:, -1], "{:.3f}"), "CoClosed": rng(clo_co, "{:.1f}"),
        "CoInterp": sci(max(cy['co'][dd['case']]['interp'] for dd in cases)),
        "PhInterp": sci(max(cy['ph'][h.name]['interp'] for h in hearts)),
        "CoKtwoOverCylLow": rng(np.vstack(cv("k2", "zratio"))[:, 0] / np.vstack(cv("cyl", "zratio"))[:, 0]),
        "CoKtwoOverCylTop": rng(np.vstack(cv("k2", "zratio"))[:, -1] / np.vstack(cv("cyl", "zratio"))[:, -1]),
        "CoHR": rng([dd["H"] / np.sqrt(3 * dd["V0"] / (2 * np.pi * dd["H"])) for dd in cases]),
        "PhHR": rng([ph["rows"][h.name]["geo_w"][2] / ph["rows"][h.name]["geo_w"][0] for h in hearts]),
        "CoVwMed": f"{np.median([dd['Vw'] / dd['V0'] for dd in cases]):.2f}",
        "CoVfifty": rng([dd["V"][dd["load"]][dd["idx"][-1]] / dd["V0"] for dd in cases]),
    }
    cf = out["cylfit"]
    g = lambda k: np.array([cf[dd["case"]][k] for dd in cases])
    gw = lambda k: np.array([cf[dd["case"]]["wall"][k] for dd in cases])
    gr = np.vstack(g("ratio"))
    j2, j10, j50 = cr.PROBE.index(2.0), cr.PROBE.index(10.0), cr.PROBE.index(50.0)
    inf = lambda x: "\\infty" if not np.isfinite(x) else f"{x:.1f}"
    with open(os.path.join(d, "spheroid_cylinder_fits.tex"), "w") as f:
        f.write("% generated by scripts/spheroid_fits.py -- do not edit\n")
        f.write("\\begin{tabular}{lccccccccccc}\n\\toprule\n")
        f.write(" & \\multicolumn{2}{c}{3D [cm]} & \\multicolumn{6}{c}{$R_i$ from $V_0$, $R_e$ and $L$ fitted} & \\multicolumn{3}{c}{wall volume of the 3D run} \\\\\n")
        f.write("\\cmidrule(lr){2-3}\\cmidrule(lr){4-9}\\cmidrule(lr){10-12}\n")
        f.write("case & $R + T$ & $H$ & $R_i$ & $R_e$ & within 10\\,\\% & $L$ & within 10\\,\\% & RMSE & $R_e$ & $L$ & RMSE \\\\\n\\midrule\n")
        for dd in cases:
            r = cf[dd["case"]]
            name = dd["case"].replace("_", "\\_")
            f.write(f"{name} & {r['Re3d']:.3f} & {r['H']:.2f} & {r['Ri']:.3f} & {r['Re']:.2f} & ${r['Re_lo']:.1f}$--${inf(r['Re_hi'])}$ & "
                    f"{r['L']:.2f} & {r['L_lo']:.2f}--{r['L_hi']:.2f} & {r['rmse']:.2f} & {r['wall']['Re']:.2f} & {r['wall']['L']:.2f} & "
                    f"{r['wall']['rmse']:.2f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    nums.update({
        "GRi": f"{g('Ri').mean():.2f}", "GR": f"{cr.R_COH:.2f}", "GRiRatio": f"{g('Ri').mean() / cr.R_COH:.3f}",
        "GRe": rng(g("Re"), "{:.1f}"), "GReThreeD": rng(g("Re3d")), "GReRatio": rng(g("Re") / g("Re3d"), "{:.1f}"),
        "GReLo": rng(g("Re_lo"), "{:.1f}"), "GReInf": f"{int(np.sum(~np.isfinite(g('Re_hi'))))}",
        "GH": rng(g("H")), "GLH": rng(g("v0"), "{:.3f}"), "GLPct": rng(100 * (1 - g("v0")), "{:.1f}"),
        "GLRange": f"{100 * max(cf[dd['case']]['L_hi'] / dd['H'] - cf[dd['case']]['L_lo'] / dd['H'] for dd in cases):.1f}",
        "GVw": rng(g("vw"), "{:.0f}"), "GRmse": rng(g("rmse")), "GRmseMed": f"{np.median(g('rmse')):.2f}",
        "GRatioLow": rng(gr[:, j2]), "GRatioMid": rng(gr[:, j10]), "GRatioTop": rng(gr[:, j50]),
        "GWallVoPct": rng(100 * (1 - gw("v0")), "{:.1f}"), "GWallRmse": rng(gw("rmse")), "GWallRe": rng(gw("Re")),
        "GWallRmseMed": f"{np.median(gw('rmse')):.2f}",
        "GInterp": sci(g("interp").max()), "GGain": rng(g("gain50")), "GNeed": rng(g("need50")),
    })
    with open(os.path.join(d, "spheroid_cylinder_numbers.tex"), "w") as f:
        f.write("% generated by scripts/spheroid_fits.py -- do not edit\n")
        for k, v in nums.items():
            f.write(f"\\newcommand{{\\numCyf{k}}}{{{v}}}\n")
    print(f"wrote {d}/spheroid_cylinder.tex, spheroid_cylinder_fits.tex, spheroid_cylinder_numbers.tex")


def write_figures(d, out):
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from thick_sphere_0d import _style, INK, INK2, MUTED, AXIS, BLUE, ORANGE, AQUA, RAMP5
    YELLOW = "#eda100"
    _style(plt)
    os.makedirs(d, exist_ok=True)
    ph, co = out["ph"], out["co"]
    cases, hearts = co["cases"], ph["hearts"]
    col = lambda k: np.array([dd[k] for dd in cases])
    Ts, Hs = sorted(set(col("T").tolist())), sorted(set(col("H").tolist()))
    tcol = {t: RAMP5[i] for i, t in enumerate(Ts)}

    # cohort ------------------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.55), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.35, 1.0, 1.0]))
    cats = [(("sph", "n", "rmse"), "sphere\n$+n$"), (("k0", "c", "rmse"), "$K{=}0$\n$+c$"), (("k0", "n", "rmse"), "$K{=}0$\n$+n$"),
            (("k2", "n", "rmse"), "$K{=}2$\n$+n$"), (("k2", "c", "rmse"), "$K{=}2$\n$+c$"), ("loo_rmse", "$K{=}2$\nmap $c$"),
            ("gn_rmse", "current\n$\\gamma, n$")]
    for i, (k, lab) in enumerate(cats):
        e = col(k)
        jit = np.array([(Hs.index(dd["H"]) - 2) * 0.07 for dd in cases])
        ax[0].scatter(i + jit, e, s=7, c=[tcol[dd["T"]] for dd in cases], lw=0, zorder=3)
        ax[0].plot([i - 0.3, i + 0.3], [np.median(e)] * 2, color=INK, lw=1.2, zorder=4)
    ax[0].set_xticks(range(len(cats)))
    ax[0].set_xticklabels([c[1] for c in cats], fontsize=6.6)
    ax[0].set(ylabel="RMSE [mmHg]", ylim=(0, None), title="(a) one coefficient per case (25 cases)")
    ax[0].axvline(5.5, color=AXIS, lw=0.8)
    ax[0].annotate("darker: thicker wall", (0.02, 0.97), xycoords="axes fraction", fontsize=6.6, color=MUTED, va="top")
    cm, _ = co[("map", "k2", "c")]
    for j, Hv in enumerate(Hs):
        m = col("H") == Hv
        TRv, cv = col("TR")[m], col(("k2", "c"))[m]
        o = np.argsort(TRv)
        ax[1].plot(TRv[o], cv[o], "o", color=RAMP5[j], ms=3.2, mec="none")
        ax[1].plot(TRv[o], cm[0] + cm[1] * TRv[o] + cm[2] * Hv / cr.R_COH, color=RAMP5[j], lw=0.9, label=f"$H/R = {Hv / cr.R_COH:.2f}$")
    ax[1].legend(loc="upper left", fontsize=6.3, handlelength=1.4)
    ax[1].set(xlabel="$T/R$", ylabel="stiffness factor $c$", title="(b) $c$ of the $K = 2$ spheroid")
    for dd in cases:
        Vl, Pl = dd["V"][dd["load"]], dd["P"][dd["load"]]
        m = Pl > 1.0
        g = dd[("k2", "c")] * dd["cv"]["k2"](Vl[m]) / MMHG
        ax[2].plot(Pl[m], g / Pl[m], color=tcol[dd["T"]], lw=0.8, alpha=0.9)
    ax[2].axhline(1.0, color=AXIS, lw=0.9, zorder=1)
    ax[2].set(xlabel="$P_{3D}$ [mmHg]", ylabel=r"$c\,P_{K=2}\,/\,P_{3D}$", ylim=(0.7, 1.3), title="(c) what $c$ leaves")
    fig.savefig(os.path.join(d, "fig_spheroid_cohort.pdf"))
    plt.close(fig)

    # phantoms ----------------------------------------------------------------------------------
    hcol = {h.name: c for h, c in zip(hearts, [BLUE, ORANGE, AQUA, YELLOW])}
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.0, 1.25]))
    cs = ph["shared"][("k2", "c")][0]
    for h in hearts:
        r = ph["rows"][h.name]
        Vq = np.linspace(h.V0, h.V.max(), 80)
        cvk = r[("k2", "w", "curve")]
        ax[0].plot(h.V[h.loaded] / h.V0, h.P[h.loaded], "o", color=hcol[h.name], ms=3.5, mec="none", label=h.name)
        ax[0].plot(Vq / h.V0, h.C1 * cvk(Vq) / MMHG, "--", color=hcol[h.name], lw=0.9)
        ax[0].plot(Vq / h.V0, cs * h.C1 * cvk(Vq) / MMHG, color=hcol[h.name], lw=1.2)
    ax[0].legend(loc="upper left", fontsize=6.6)
    ax[0].set(xlabel="$V/V_0$", ylabel="$P$ [mmHg]", title=f"(a) $K = 2$ spheroid, tensile $C_1$: $c = 1$ (dashed), $c = {cs:.2f}$")
    ax[0].title.set_fontsize(7.6)
    rowsp = [("inverse FE (paper)", None, "fe"), ("sphere, zero fit", ("sph", "w"), "zero"), ("$K = 2$, zero fit", ("k2", "w"), "zero"),
             ("$K = 2$, zero fit, half septum", ("k2", "h"), "zero"), ("sphere $+c_w$, transferred", "thick", "tr"),
             ("current $(\\gamma, n)$, transferred", "thin2", "tr"), ("$K = 2$ $+n$, transferred", ("k2", "n"), "tr"),
             ("$K = 2$ $+c$, transferred", ("k2", "c"), "tr")]
    for i, (lab, key, kind) in enumerate(rowsp):
        y = len(rowsp) - 1 - i
        for j, h in enumerate(hearts):
            yy = y + (j - 1.5) * 0.12
            if kind == "fe":
                ax[1].plot(h.C1fe / h.C1, yy, "o", color=hcol[h.name], ms=3.6, mec="none")
            elif kind == "zero":
                ax[1].plot(ph["rows"][h.name][(key[0], key[1], "zero")], yy, "o", color=hcol[h.name], ms=3.6, mec="none")
            else:
                v = np.array([x[1] for x in ph["transfer"][key][h.name]])
                ax[1].plot([v.min(), v.max()], [yy, yy], color=hcol[h.name], lw=1.0)
                ax[1].plot(v.mean(), yy, "o", color=hcol[h.name], ms=3.6, mec="none")
    ax[1].axvline(1.0, color=AXIS, lw=0.9, zorder=1)
    ax[1].set_yticks(range(len(rowsp)))
    ax[1].set_yticklabels([r[0] for r in rowsp][::-1], fontsize=6.8)
    ax[1].set(xlabel=r"$C_1$ estimate / tensile $C_1$", title="(b) stiffness estimate (transfer: mean and range over 3 partners)")
    ax[1].title.set_fontsize(7.6)
    ax[1].grid(axis="y", visible=False)
    fig.savefig(os.path.join(d, "fig_spheroid_phantoms.pdf"))
    plt.close(fig)

    # appendix: all 25 cohort curves ------------------------------------------------------------
    fig, axs = plt.subplots(5, 5, figsize=(7.0, 7.6), sharex=False, sharey=True, constrained_layout=True)
    for dd in cases:
        i, j = Hs.index(dd["H"]), Ts.index(dd["T"])
        a = axs[i, j]
        Vl, Pl = dd["V"][dd["load"]], dd["P"][dd["load"]]
        Vq = np.linspace(dd["V0"], Vl.max(), 120)
        a.plot(Vl / dd["V0"], Pl, color=INK, lw=1.6, label="3D (loading)")
        a.plot(Vq / dd["V0"], dd["cv"]["k0"](Vq) / MMHG, color=AQUA, lw=0.9, ls=":", label="$K = 0$, zero fit")
        a.plot(Vq / dd["V0"], dd["cv"]["k2"](Vq) / MMHG, color=BLUE, lw=0.9, ls="--", label="$K = 2$, zero fit")
        a.plot(Vq / dd["V0"], dd[("k2", "c")] * dd["cv"]["k2"](Vq) / MMHG, color=ORANGE, lw=1.1, label="$K = 2$ $+c$")
        a.set_ylim(0, 60)
        a.annotate(f"$c = {dd[('k2', 'c')]:.2f}$\n{dd[('k2', 'c', 'rmse')]:.1f} mmHg", (0.04, 0.95), xycoords="axes fraction",
                   fontsize=6.0, va="top", color=INK2)
        if i == 0:
            a.set_title(f"$T = {dd['T']:g}$ cm", fontsize=7.2)
        if j == 0:
            a.set_ylabel(f"$H = {dd['H']:g}$ cm\n$P$ [mmHg]", fontsize=7.2)
        if i == 4:
            a.set_xlabel("$V/V_0$", fontsize=7.2)
        a.tick_params(labelsize=6.2)
    axs[0, 0].legend(loc="center left", fontsize=5.6, bbox_to_anchor=(0.0, 0.45), handlelength=1.6)
    fig.savefig(os.path.join(d, "fig_spheroid_pv_cohort.pdf"))
    plt.close(fig)
    print(f"wrote {d}/fig_spheroid_cohort.pdf, fig_spheroid_phantoms.pdf, fig_spheroid_pv_cohort.pdf")

    # rounding of the cross-sections and the port tubes on the phantoms ------------------------------
    res, rnd = out["res"], out["rnd"]
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.5), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.15, 1.0, 0.9]))
    for h in hearts:
        cv, k0 = ph["rows"][h.name][("k2", "w", "curve")], res["k0"][h.name]
        sec, Cp = res["geo"][h.name]["sec"], res["ports"][h.name]["C"]
        Vq = h.V0 + (h.V.max() - h.V0) * np.linspace(0.0, 1.0, 120)
        ax[0].plot((h.V[h.loaded] - h.V0) / h.V0 * 100, h.P[h.loaded], "o", color=hcol[h.name], ms=3.5, mec="none", label=h.name)
        ax[0].plot((Vq - h.V0) / h.V0 * 100, h.C1 * corrected(cv, Vq, h.V0, "c", 1.0, k0, Cp, sec=sec) / MMHG, color=hcol[h.name], lw=1.2)
        ax[0].plot((Vq - h.V0) / h.V0 * 100, h.C1 * cv(Vq) / MMHG, "--", color=hcol[h.name], lw=0.9)
        V, P = h.V[h.loaded], h.P[h.loaded]
        x = (V - h.V0) / h.V0 * 100
        c = res["fit"][("rigid", "c", h.name)][0]
        ax[1].plot(x, h.C1 * corrected(cv, V, h.V0, "c", c, k0) / MMHG / P, "o", mfc="none", mec=hcol[h.name], ms=4.0)
        ax[1].plot(x, rnd[h.name]["ratio"], "o", color=hcol[h.name], ms=3.5, mec="none")
    ax[0].legend(loc="upper left", fontsize=6.6)
    ax[0].set(xlabel=r"$\Delta V/V_0$ [%]", ylabel="$P$ [mmHg]", title="(a) tensile $C_1$: closure 4 (dashed),\n+ rounding and ports (solid)")
    ax[1].axhline(1.0, color=AXIS, lw=0.9, zorder=1)
    ax[1].set_xscale("log")
    ax[1].set_xticks([0.3, 1, 3, 10])
    ax[1].set_xticklabels(["0.3", "1", "3", "10"])
    ax[1].set(xlabel=r"$\Delta V/V_0$ [%]", ylabel=r"$P_{0\mathrm{D}}/P_{\mathrm{measured}}$", ylim=(0.5, 2.6),
              title="(b) model / data: fitted $c$ (open),\nrounding and ports (filled)")
    steps = [("closure 4", lambda h: ph["rows"][h.name][("k2", "w", "zero")], None),
             ("+ rounding", lambda h: rnd[h.name]["est"][("t", "rigid")], "rigid"),
             ("+ ports", lambda h: rnd[h.name]["est"][("t", "ports")], "ports"),
             ("inverse FE", lambda h: h.C1fe / h.C1, None)]
    for k, h in enumerate(hearts):
        xs = np.arange(len(steps)) + (k - 1.5) * 0.12
        ys = [f(h) for _, f, _ in steps]
        ax[2].plot(xs[:3], ys[:3], "-", color=hcol[h.name], lw=0.8)
        for j, (_, f, pm) in enumerate(steps):
            if pm is None:
                ax[2].plot(xs[j], ys[j], "o" if j == 0 else "x", color=hcol[h.name], ms=4.0, mfc=(hcol[h.name] if j == 0 else "none"))
            else:
                lo, hi = sorted([rnd[h.name]["est"][("t3", pm)], rnd[h.name]["est"][("th", pm)]])
                ax[2].errorbar(xs[j], ys[j], yerr=[[ys[j] - lo], [hi - ys[j]]], fmt="o", color=hcol[h.name], ms=4.0, capsize=1.5, lw=0.8)
    ax[2].axhline(1.0, color=AXIS, lw=0.9, zorder=1)
    ax[2].set_xticks(range(len(steps)))
    ax[2].set_xticklabels([n for n, _, _ in steps], fontsize=6.4, rotation=20)
    ax[2].set(ylabel=r"zero-fit $C_1/C_1^{\mathrm{tensile}}$", ylim=(0.75, 1.12), title="(c) stiffness recovered")
    fig.savefig(os.path.join(d, "fig_spheroid_reserve.pdf"))
    plt.close(fig)
    print(f"wrote {d}/fig_spheroid_reserve.pdf")

    # the cylinder of Genet et al. ------------------------------------------------------------------
    cy = out["cyl"]
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.55), constrained_layout=True)
    HRs = np.exp(np.linspace(np.log(1.0), np.log(40.0), 25))
    hr_ph = [ph["rows"][h.name]["geo_w"][2] / ph["rows"][h.name]["geo_w"][0] for h in hearts]
    hr_co = [dd["H"] / np.sqrt(3 * dd["V0"] / (2 * np.pi * dd["H"])) for dd in cases]
    vw_co = np.median([dd["Vw"] / dd["V0"] for dd in cases])
    for (lo, hi), lab, y in [((min(hr_co), max(hr_co)), "cohort", 1.97), ((min(hr_ph), max(hr_ph)), "phantoms", 1.88)]:
        ax[0].axvspan(lo, hi, color=AXIS, alpha=0.35 if lab == "cohort" else 0.2, lw=0)
        ax[0].annotate(lab, (np.sqrt(lo * hi), y), ha="center", fontsize=6.2, color=MUTED, va="top")
    for (a_, b_, vw, v, lab), c in zip([(2.0, 0.0, 1.7, 1.001, r"linear wall, $V \to V_0$"),
                                       (2.0, 33.39, vw_co, 1.4, r"$b = 33.39$, $V = 1.4\,V_0$")], [BLUE, ORANGE]):
        r = long_limit(HRs, vw, a_, b_, v)
        ax[0].plot(HRs, r[:, 0], color=c, lw=1.2, label=lab)
        ax[0].plot(HRs, r[:, 1], color=c, lw=0.9, ls="--")
    ax[0].axhline(1.0, color=AXIS, lw=0.9, zorder=1)
    ax[0].set_xscale("log")
    ax[0].set_xticks([1, 2, 5, 10, 20, 40])
    ax[0].set_xticklabels(["1", "2", "5", "10", "20", "40"])
    ax[0].legend(loc="center right", fontsize=6.0, handlelength=1.4, bbox_to_anchor=(1.0, 0.5))
    ax[0].set(xlabel="aspect ratio $H/R$ of closure 4", ylabel=r"$P_{K=2}\,/\,P_{\mathrm{cylinder}}$", ylim=(0.9, 2.0),
              title="(a) closure 4 over the cylinder:\nclosed ends (solid), plane strain (dashed)")
    ax[0].title.set_fontsize(7.6)
    Hs_ = sorted(set(col("H").tolist()))
    for base, mk, ls_ in [("k2", "o", "--"), ("cyl", "o", "-")]:
        cm, _ = cy[("map", base)]
        c_ = np.array([cy["co"][dd["case"]][base]["c"] for dd in cases])
        for j, Hv in enumerate(Hs_):
            m = col("H") == Hv
            TRv = col("TR")[m]
            o = np.argsort(TRv)
            ax[1].plot(TRv[o], c_[m][o], mk, color=RAMP5[j], ms=3.2, mfc=(RAMP5[j] if base == "cyl" else "none"), mec=RAMP5[j], mew=0.7)
            ax[1].plot(TRv[o], cm[0] + cm[1] * TRv[o] + cm[2] * Hv / cr.R_COH, color=RAMP5[j], lw=0.9, ls=ls_,
                       label=(f"$H/R = {Hv / cr.R_COH:.2f}$" if base == "cyl" else None))
    ax[1].legend(loc="upper left", fontsize=5.8, handlelength=1.4, ncol=2, columnspacing=0.8)
    ax[1].set(xlabel="$T/R$", ylabel="stiffness factor $c$", ylim=(1.0, 3.0), title="(b) $c$ on the cohort: cylinder (filled),\nclosure 4 (open, dashed)")
    ax[1].title.set_fontsize(7.6)
    Pg = np.linspace(1.0, 50.0, 99)
    band = []
    for dd in cases:
        Vl, Pl = dd["V"][dd["load"]], dd["P"][dd["load"]]
        m = Pl > 1.0
        o = cy["co"][dd["case"]]
        ax[2].plot(Pl[m], o["cyl"]["c"] * o["cyl"]["f"][m] / Pl[m], color=tcol[dd["T"]], lw=0.8, alpha=0.9)
        band.append(np.interp(Pg, Pl[m], o["k2"]["c"] * o["k2"]["f"][m] / Pl[m]))
    band = np.array(band)
    ax[2].fill_between(Pg, band.min(axis=0), band.max(axis=0), color=AXIS, alpha=0.45, lw=0, zorder=0, label="closure 4 with $c$")
    ax[2].axhline(1.0, color=AXIS, lw=0.9, zorder=1)
    ax[2].legend(loc="lower right", fontsize=6.0)
    ax[2].set(xlabel="$P_{3D}$ [mmHg]", ylabel=r"$c\,P_{0\mathrm{D}}\,/\,P_{3D}$", ylim=(0.7, 1.3),
              title="(c) what $c$ leaves: cylinder\n(lines, darker: thicker wall)")
    ax[2].title.set_fontsize(7.6)
    fig.savefig(os.path.join(d, "fig_spheroid_cylinder.pdf"))
    plt.close(fig)
    print(f"wrote {d}/fig_spheroid_cylinder.pdf")

    # inner radius, outer radius and length of the cylinder per cohort case ------------------------------
    cf = out["cylfit"]
    g = lambda k: np.array([cf[dd["case"]][k] for dd in cases])
    gw = lambda k: np.array([cf[dd["case"]]["wall"][k] for dd in cases])
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.55), constrained_layout=True)
    colors = [tcol[dd["T"]] for dd in cases]
    panels = [("R", "Ri", None, None, (1.9, 2.9), (1.9, 2.9), r"3D inner radius $R$ [cm]", r"cylinder $R_i$ [cm]",
               "(a) inner radius, fixed from $V_0$"),
              ("Re3d", "Re", "Re_lo", "Re_hi", (2.9, 3.45), (0.0, 14.0), r"3D outer radius $R + T$ [cm]", r"fitted $R_e$ [cm]",
               "(b) outer radius, fitted"),
              ("H", "L", "L_lo", "L_hi", (6.6, 9.6), (6.6, 9.6), r"3D height $H$ [cm]", r"fitted $L$ [cm]",
               "(c) length, fitted")]
    for a_, (kx, ky, klo, khi, xl, yl, xlab, ylab, title) in zip(ax, panels):
        lo, hi = max(xl[0], yl[0]), min(xl[1], yl[1])
        a_.plot([lo, hi], [lo, hi], color=AXIS, lw=0.9, ls="--", zorder=1)
        x, y = g(kx), g(ky)
        if klo:
            top = np.where(np.isfinite(g(khi)), g(khi), yl[1])
            for xi, yi, l_, h_, c_, unb in zip(x, y, g(klo), top, colors, ~np.isfinite(g(khi))):
                a_.plot([xi, xi], [l_, h_], color=c_, lw=0.7, alpha=0.6, zorder=2)
                if unb:
                    a_.plot(xi, yl[1] - 0.012 * (yl[1] - yl[0]), "^", color=c_, ms=2.6, alpha=0.6, zorder=2, mew=0)
        a_.scatter(x, y, s=10, c=colors, lw=0, zorder=3)
        a_.set(xlim=xl, ylim=yl, xlabel=xlab, ylabel=ylab, title=title)
        a_.title.set_fontsize(7.6)
    ax[0].annotate("all 25 cases", (cf[cases[0]["case"]]["R"], cf[cases[0]["case"]]["Ri"]), xytext=(-8, 10), textcoords="offset points",
                   ha="right", fontsize=6.4, color=MUTED, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    ax[0].annotate(r"$R_i = (V_{0,3\mathrm{D}}/\pi H)^{1/2}$", (0.04, 0.95), xycoords="axes fraction", fontsize=6.6, color=MUTED, va="top")
    for a_, (px, off) in zip([ax[0], ax[2]], [(2.80, 0.03), (9.35, 0.09)]):                 # above the line, away from the dots
        a_.text(px, px + off, "fitted = 3D", rotation=45, transform_rotates_text=True, rotation_mode="anchor", ha="right", va="bottom",
                fontsize=6.2, color=MUTED)
    ax[1].scatter(g("Re3d"), gw("Re"), s=10, facecolors="none", edgecolors=colors, lw=0.7, zorder=3)
    ax[1].text(3.44, 3.62, "fitted = 3D", ha="right", va="bottom", fontsize=6.2, color=MUTED)
    ax[1].text(3.44, 1.75, "open: 3D wall volume, $L$ fitted", ha="right", va="top", fontsize=6.2, color=MUTED)
    fig.savefig(os.path.join(d, "fig_cylinder_fits.pdf"))
    plt.close(fig)
    print(f"wrote {d}/fig_cylinder_fits.pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", metavar="DIR")
    ap.add_argument("--figures", metavar="DIR")
    args = ap.parse_args()
    run(args.tables, args.figures)
