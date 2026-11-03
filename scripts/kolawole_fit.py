#!/usr/bin/env python3
"""
Fits of the 0D closures to the LV pressure-volume traces of the four silicone heart phantoms
of Kolawole et al. (2023), Ann Biomed Eng ("kolawole23"), with a neo-Hookean wall
W = C1 (I1 - 3)  (a = 2 C1, b -> 0 in the HO notation of the roadmap).

Data (data/kolawole23/):
  <pv_file>.csv   LV volume and pressure at the imaged inflation phases (first row = unloaded state).
  geometry.csv    per phantom, from the MRI segmentation and the paper's FEBio model
                  (scripts/kolawole_geometry.py): port-lumen volume, LV wall volume, shape descriptors,
                  the C1 of the paper's inverse FE.
  loading.csv     per imaged phase: LV chamber volume = PV-file volume minus the rigid port lumens.
  Mg1,s1 = TR13122v2_20184   Mg1,s2 = TR13122v2_25184   Mg1,s3 = TR13122v2_30184  (mould g1)
  Mg2,s1 = TR13121v3_20184  (mould g2)
Inputs of the 0D models: V = LV chamber volume (V0 = its unloaded value), Vw = LV wall volume
(free wall + whole septum; the half-septum assignment is the lower bound). C1 references: the
tensile tests of Table 3 of the paper (ground truth) and the paper's inverse FE (the 3D answer).

Model variants (all quasi-static, P(V0) = 0):
   thin1   thin sphere, gamma,            n = 1         P = 4 C1 gamma (1 - lam^-6)/lam,  lam = (V/V0)^(1/(3n))
   thin2   thin sphere, gamma and n                     (the current 0D model)
   thick   exact thick sphere, Vw                       P = C1[(4/lam_epi + lam_epi^-4) - (4/lam_endo + lam_endo^-4)]
   thick0  exact thick sphere, Vw measured              no free geometric parameter ("zero fit")
   homog   homogenized stress, Vw                       P = (2/3) sigma(lam_bar) ln(1 + Vw/V), lam_bar at nu = Vw/3
   kappa   anisotropic layer kinematics, kappa in [1/3, 1/2], Vw measured
   kappah  anisotropic layer kinematics with kappa = 1/2 (cylinder-like, the softest member), Vw fitted
Bounds: n in [0.5, 3] (as in the identifiability study of the current model), kappa in [1/3, 1/2].
Geometric parameters are fitted as dimensionless coefficients relative to the measured geometry,
c_gamma = gamma/gamma_eff and c_w = Vw/Vw_measured (kappa and n as they are), so that a coefficient
calibrated on one phantom can be carried to another with that phantom's own measured volumes.

Stiffness scenarios:
   S1  C1 known (tensile): fit the coefficients of each variant per phantom, and one set shared by
       the three g1 phantoms and by all four.
   S2  C1 unknown, geometry unknown: profile of the misfit over C1 (identifiability).
   S3  C1 unknown, geometry known: (a) measured wall volume, no calibration ("zero fit");
       (b) coefficients calibrated on another phantom (C1 known there), every ordered pair, within
       and across the two moulds.
Also: the free membrane spheroid of each phantom's aspect ratio against the membrane sphere of
the same volumes (how much of the zero-fit bias uniform rounding explains).

Usage:  python3 scripts/kolawole_fit.py [--tables DIR] [--figures DIR]
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MMHG = 0.133322                                   # kPa per mmHg
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "kolawole23")

# wall volumes of the first version of the fits (0.62 x the total mesh volume of Table 2 of the
# paper), kept only to state how far off they were
OLD_VW = {"g1": 0.62 * 253.8, "g2": 0.62 * 291.9}

HEARTS = [  # name, PV file, mould, C1 [kPa] from the tensile tests (Table 3 of the paper), sd
    ("Mg1,s1", "TR13122v2_20184", "g1", 40.9, 4.3),
    ("Mg1,s2", "TR13122v2_25184", "g1", 53.0, 2.1),
    ("Mg1,s3", "TR13122v2_30184", "g1", 84.2, 2.1),
    ("Mg2,s1", "TR13121v3_20184", "g2", 35.6, 1.0),
]


# ----------------------------------------------------------------------------- models [kPa]
def P_thin(V, V0, C1, gamma, n=1.0):
    lam = (V / V0) ** (1 / (3 * n))
    return 4 * C1 * gamma * (1 - lam**-6) / lam


def P_thick(V, V0, C1, Vw):
    li = (V / V0) ** (1 / 3)
    lo = ((V + Vw) / (V0 + Vw)) ** (1 / 3)
    return C1 * ((4 / lo + lo**-4) - (4 / li + li**-4))


def P_homog(V, V0, C1, Vw):
    lb = ((V + Vw / 3) / (V0 + Vw / 3)) ** (1 / 3)
    return (2 / 3) * 2 * C1 * (lb**2 - lb**-4) * np.log(1 + Vw / V)


def P_kappa(V, V0, C1, Vw, kappa, npts=16):
    V = np.atleast_1d(V).astype(float)
    x, w = np.polynomial.legendre.leggauss(npts)
    nu, wn = 0.5 * Vw * (x + 1), 0.5 * Vw * w
    r = (V[:, None] + nu) / (V0 + nu)
    lc, ll = r**kappa, r ** (1 - 2 * kappa)
    lr = 1 / (lc * ll)
    sc, sl = 2 * C1 * (lc**2 - lr**2), 2 * C1 * (ll**2 - lr**2)
    return np.sum(wn * (kappa * sc + (1 - 2 * kappa) * sl) / (V[:, None] + nu), axis=1)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# variant: key -> (label, coefficient names, model(V, V0, C1, physical parameters, heart))
VARIANTS = {
    "thin1":  (r"thin $\gamma$ ($n=1$)",      ["gamma"],      lambda V, V0, C1, p, h: P_thin(V, V0, C1, p["gamma"])),
    "thin2":  (r"thin $\gamma, n$",            ["gamma", "n"], lambda V, V0, C1, p, h: P_thin(V, V0, C1, p["gamma"], p["n"])),
    "thick":  (r"thick $\Vw$",                 ["Vw"],         lambda V, V0, C1, p, h: P_thick(V, V0, C1, p["Vw"])),
    "thick0": (r"thick, $\Vw$ measured",       [],             lambda V, V0, C1, p, h: P_thick(V, V0, C1, h.Vwn)),
    "homog":  (r"homog.\ $\Vw$",               ["Vw"],         lambda V, V0, C1, p, h: P_homog(V, V0, C1, p["Vw"])),
    "kappa":  (r"$\kappa$ ($\Vw$ measured)",   ["kappa"],      lambda V, V0, C1, p, h: P_kappa(V, V0, C1, h.Vwn, p["kappa"])),
    "kappah": (r"$\kappa=\tfrac12$, $\Vw$",     ["Vw"],         lambda V, V0, C1, p, h: P_kappa(V, V0, C1, p["Vw"], 0.5)),
}
ORDER = ["thin1", "thin2", "thick", "thick0", "homog", "kappa", "kappah"]
CAL = ["thin1", "thin2", "thick", "homog", "kappa", "kappah"]            # variants with a coefficient to calibrate
SHORT = {"thin1": "thin ($n{=}1$)", "thin2": "thin ($\\gamma, n$)", "thick": "thick $\\Vw$", "thick0": "thick, meas.\\ $\\Vw$",
         "homog": "homog.\\ $\\Vw$", "kappa": "$\\kappa$ (meas.\\ $\\Vw$)", "kappah": "$\\kappa{=}\\tfrac12$, $\\Vw$"}
# unbounded z -> coefficient, and the start value of z
TRANSFORM = {"gamma": (np.exp, np.log(0.4)), "n": (lambda z: 0.5 + 2.5 * sigmoid(z), np.log(0.25)),
             "Vw": (np.exp, np.log(0.6)), "kappa": (lambda z: 1 / 3 + sigmoid(z) / 6, 0.0)}


def unpack(names, z):
    return {k: TRANSFORM[k][0](np.clip(zz, -40, 40)) for k, zz in zip(names, z)}


def physical(c, h):
    """Coefficients (gamma/gamma_eff, Vw/Vw_measured, kappa, n) -> model parameters on heart h."""
    p = dict(c)
    if "gamma" in c:
        p["gamma"] = c["gamma"] * h.geff
    if "Vw" in c:
        p["Vw"] = c["Vw"] * h.Vwn
    return p


# ----------------------------------------------------------------------------- data
def read_rows(name):
    with open(os.path.join(DATA, name)) as fh:
        return list(csv.DictReader(fh))


class Heart:
    def __init__(self, name, fname, geom, C1, C1sd, g, load):
        d = np.loadtxt(os.path.join(DATA, fname + ".csv"), delimiter=",", skiprows=1)
        self.name, self.fname, self.geom, self.C1, self.C1sd = name, fname, geom, C1, C1sd
        self.V = np.array([float(r["V_LV_chamber_mL"]) for r in load])      # mL, deformable chamber
        self.P = d[:, 1]                                                     # mmHg
        assert len(load) == len(d) and np.allclose([float(r["P_LV_pv_mmHg"]) for r in load], self.P)
        self.Vport = float(np.mean(d[:, 0] - self.V))                       # rigid port lumens
        assert np.allclose(d[:, 0] - self.V, self.Vport, atol=2e-3)
        self.V0 = self.V[0]
        self.Vpv0 = d[0, 0]
        self.Vwn = float(g["Vw_LV_mL"])                                      # measured LV wall (free wall + septum)
        self.Vwh = float(g["Vw_LV_halfsept_mL"])                             # half-septum assignment (lower bound)
        self.Vfw, self.Vsept = float(g["V_LVFW_mL"]), float(g["V_septum_mL"])
        self.geff = (1 + self.Vwn / self.V0) ** (1 / 3) - 1
        assert abs(self.geff - float(g["gamma_eff"])) < 2e-3
        self.C1fe = float(g["C1_invFE_kPa"])
        self.H, self.Req, self.Rsph = float(g["H_endo_mm"]), float(g["R_eq_mm"]), float(g["R_spheroid_mm"])
        self.Tfw, self.Tsept, self.Prv = float(g["T_fw_mm"]), float(g["T_sept_mm"]), float(g["P_RV_max_mmHg"])
        self.loaded = self.P > 0                                             # points used for the misfit

    def rmse(self, Pmodel_kPa):
        return np.sqrt(np.mean((Pmodel_kPa[self.loaded] / MMHG - self.P[self.loaded]) ** 2))


def load_hearts():
    G = {r["phantom"]: r for r in read_rows("geometry.csv")}
    L = {}
    for r in read_rows("loading.csv"):
        L.setdefault(r["phantom"], []).append(r)
    return [Heart(*h, G[h[0]], L[h[0]]) for h in HEARTS]


# ----------------------------------------------------------------------------- fitting
def lm(resfun, z0, iters=300):
    """Levenberg-Marquardt on unbounded parameters z with a finite-difference Jacobian."""
    z = np.array(z0, float)
    if z.size == 0:
        return z
    mu = 1e-2
    r = resfun(z)
    c = 0.5 * r @ r
    for _ in range(iters):
        J = np.empty((r.size, z.size))
        for k in range(z.size):
            dz = np.zeros_like(z)
            dz[k] = 1e-6
            J[:, k] = (resfun(z + dz) - r) / 1e-6
        H, g = J.T @ J, J.T @ r
        improved = False
        for _ in range(40):
            step = np.linalg.solve(H + mu * (np.diag(np.diag(H)) + 1e-12 * np.eye(z.size)), -g)
            r_new = resfun(z + step)
            c_new = 0.5 * r_new @ r_new
            if c_new < c:
                z, r, c, improved = z + step, r_new, c_new, True
                mu = max(mu / 3, 1e-12)
                break
            mu *= 4
        if not improved or np.linalg.norm(step) < 1e-10:
            break
    return z


def fit_geometry(variant, hearts, C1s):
    """Fit the coefficients of a variant to one or several hearts (one shared set) with given C1
    per heart. Returns (coefficients, list of RMSE [mmHg])."""
    label, names, model = VARIANTS[variant]
    z0 = [TRANSFORM[k][1] for k in names]

    def res(z):
        c = unpack(names, z)
        return np.concatenate([(model(h.V, h.V0, C1, physical(c, h), h) / MMHG - h.P)[h.loaded] / h.P.max()
                               for h, C1 in zip(hearts, C1s)])

    z = lm(res, z0)
    c = unpack(names, z)
    return c, [h.rmse(model(h.V, h.V0, C1, physical(c, h), h)) for h, C1 in zip(hearts, C1s)]


def fit_C1(variant, heart, c, Vw=None):
    """Linear least-squares estimate of C1 with the coefficients fixed (every model is linear in C1).
    Vw overrides the measured wall volume of the zero fit."""
    label, names, model = VARIANTS[variant]
    if variant == "thick0" and Vw is not None:
        f = P_thick(heart.V, heart.V0, 1.0, Vw)
    else:
        f = model(heart.V, heart.V0, 1.0, physical(c, heart), heart)
    f = f[heart.loaded] / MMHG
    P = heart.P[heart.loaded]
    C1 = float(f @ P / (f @ f))
    return C1, float(np.sqrt(np.mean((C1 * f - P) ** 2)))


# ----------------------------------------------------------------------------- study
def run(tables_dir=None, figures_dir=None):
    hearts = load_hearts()
    g1 = [h for h in hearts if h.geom == "g1"]
    out = {"hearts": hearts}
    print("measured geometry: " + "; ".join(f"{h.name}: V0 {h.V0:.1f} mL (ports {h.Vport:.2f}), Vw {h.Vwn:.0f} "
                                             f"(half septum {h.Vwh:.0f}), gamma_eff {h.geff:.3f}, C1 tensile {h.C1} / inverse FE {h.C1fe}"
                                             for h in hearts))

    # S1: C1 known, coefficients per heart -----------------------------------------------
    print("\nS1  C1 known: fitted coefficients and RMSE [mmHg] per phantom")
    S1 = {}
    for h in hearts:
        S1[h.name] = {}
        for v in ORDER:
            c, (e,) = fit_geometry(v, [h], [h.C1])
            S1[h.name][v] = (c, e)
        print(f"  {h.name}: " + "  ".join(
            f"{v}: " + ",".join(f"{k}={val:.3g}" for k, val in S1[h.name][v][0].items()) + f" ({S1[h.name][v][1]:.2f})"
            for v in ORDER))
    out["S1"] = S1

    # S1 shared coefficients: the g1 mould, and all four phantoms --------------------------------
    S1s = {}
    for key, group in [("g1", g1), ("all", hearts)]:
        print(f"\nS1  C1 known, one coefficient set shared by {key}")
        S1s[key] = {}
        for v in ORDER:
            c, errs = fit_geometry(v, group, [h.C1 for h in group])
            S1s[key][v] = (c, errs)
            print(f"  {v}: " + ",".join(f"{k}={val:.3g}" for k, val in c.items()) + "  RMSE " + " / ".join(f"{e:.2f}" for e in errs))
    out["S1s"] = S1s

    # S2: C1 and geometry unknown: profile of the misfit over C1 --------------------------
    print("\nS2  C1 unknown: profile RMSE(C1)/RMSE_min; interval of C1/C1_true with RMSE <= 1.1 RMSE_min")
    fac = np.logspace(np.log10(0.25), np.log10(4.0), 57)
    S2 = {}
    for h in hearts:
        S2[h.name] = {}
        for v in ["thick", "homog", "kappa"]:
            prof = np.array([fit_geometry(v, [h], [f * h.C1])[1][0] for f in fac])
            i = np.argmin(prof)
            ok = fac[prof <= 1.1 * prof[i]]
            S2[h.name][v] = (fac, prof, fac[i], ok.min(), ok.max())
            print(f"  {h.name} {v}: C1_fit/C1_true = {fac[i]:.2f}, 10 % interval [{ok.min():.2f}, {ok.max():.2f}]")
    # the floor of any sphere-based estimate: Vw -> infinity, dP/dV|V0 = 8 C1 / (3 V0)
    out["floor"] = {h.name: fit_C1("thick0", h, {}, Vw=1e7)[0] / h.C1 for h in hearts}
    print("  floor (Vw -> inf): " + ", ".join(f"{k} {v:.2f}" for k, v in out["floor"].items()))
    out["S2"] = S2

    # S3: C1 unknown, geometry known ------------------------------------------------------
    print("\nS3(a)  zero fit: C1 from the thick sphere with the measured wall volume (and the half-septum wall)")
    S3a = {}
    for h in hearts:
        C1e, e = fit_C1("thick0", h, {})
        C1h, eh = fit_C1("thick0", h, {}, Vw=h.Vwh)
        S3a[h.name] = dict(full=C1e / h.C1, half=C1h / h.C1, full_fe=C1e / h.C1fe, half_fe=C1h / h.C1fe, rmse=e, fe=h.C1fe / h.C1)
        print(f"  {h.name}: {C1e:.1f} kPa  C1/C1_tensile {C1e/h.C1:.2f}  C1/C1_invFE {C1e/h.C1fe:.2f};  half septum "
              f"{C1h/h.C1:.2f} / {C1h/h.C1fe:.2f};  inverse FE / tensile {h.C1fe/h.C1:.2f}")
    out["S3a"] = S3a

    print("\nS3(b) C1 with the coefficients calibrated on another phantom (C1 known there), C1_est/C1_tensile")
    S3b = {}
    for h in hearts:
        S3b[h.name] = {}
        for v in CAL:
            vals = []
            for hp in hearts:
                if hp is h:
                    continue
                C1e, e = fit_C1(v, h, S1[hp.name][v][0])
                vals.append((hp.name, C1e / h.C1, e, hp.geom == h.geom))
            S3b[h.name][v] = vals
            print(f"  {h.name} {v}: " + "  ".join(f"from {n}: {r:.2f}" for n, r, _, _ in vals))
    out["S3b"] = S3b

    # how much of the zero-fit bias uniform rounding explains -----------------------------------
    from cohort_reanalysis import membrane_spheroid
    from thick_sphere_0d import P_thin as P_thin_ho
    print("\nfree membrane spheroid / membrane sphere of the same volumes (neo-Hookean), at the measured strains")
    sph = {}
    for h in hearts:
        vr = h.V[h.loaded] / h.V0
        res, V0m, Vwm = membrane_spheroid(h.Rsph / 10, h.H / 10, h.Tfw / 10, 2 * h.C1, 1e-6, vr)
        Rs = (3 * V0m / (4 * np.pi)) ** (1 / 3)
        ratio = res[:, 0] / P_thin_ho(vr * V0m, V0m, Vwm / (4 * np.pi * Rs**3), 1.0, 2 * h.C1, 1e-6)
        sph[h.name] = (h.H / h.Rsph, ratio.min(), ratio.max(), np.mean(ratio))
        print(f"  {h.name}: H/R_spheroid = {h.H/h.Rsph:.2f}, ratio {ratio.min():.3f}-{ratio.max():.3f}; zero-fit bias left "
              f"after rounding: {S3a[h.name]['full']/np.mean(ratio):.2f} (measured Vw), {S3a[h.name]['half']/np.mean(ratio):.2f} (half septum)")
    out["sph"] = sph

    if tables_dir:
        write_tables(out, tables_dir)
    if figures_dir:
        write_figures(out, figures_dir)
    return out


# ----------------------------------------------------------------------------- LaTeX
def fmt_coef(v, c, h=None):
    """Fitted coefficients; with a heart, also the physical value."""
    if v == "thin1":
        return rf"${c['gamma'] * h.geff:.3f}$ ({c['gamma']:.2f})" if h else rf"$c_\gamma={c['gamma']:.2f}$"
    if v == "thin2":
        return (rf"${c['gamma'] * h.geff:.3f}$ ({c['gamma']:.2f}), ${c['n']:.2f}$" if h
                else rf"$c_\gamma={c['gamma']:.2f}$, $n={c['n']:.2f}$")
    if v in ("thick", "homog", "kappah"):
        return rf"${c['Vw'] * h.Vwn:.0f}$ ({c['Vw']:.2f})" if h else rf"$c_w={c['Vw']:.2f}$"
    if v == "kappa":
        return rf"${c['kappa']:.3f}$"
    return "--"


def write_tables(out, d):
    os.makedirs(d, exist_ok=True)
    hearts, S1, S1s, S2, S3a, S3b, sph = out["hearts"], out["S1"], out["S1s"], out["S2"], out["S3a"], out["S3b"], out["sph"]

    def w(name, text):
        with open(os.path.join(d, name), "w") as f:
            f.write("% generated by scripts/kolawole_fit.py -- do not edit\n" + text)

    # Table: the data
    body = "".join(f"{h.name} & \\texttt{{{h.fname.replace('_', chr(92) + '_')}}} & ${h.C1:.1f} \\pm {h.C1sd:.1f}$ & {h.C1fe:.1f} & "
                   f"{h.V0:.1f} & {h.Vport:.1f} & {h.V.max() - h.V0:.1f} & {h.P.max():.1f} & {int(h.loaded.sum())} \\\\\n"
                   for h in hearts)
    w("kolawole_fit_data.tex",
      "\\begin{tabular}{llcccccccc}\n\\toprule\n & & \\multicolumn{2}{c}{$C_1$ [kPa]} & & & & & \\\\\n"
      "\\cmidrule(lr){3-4}\nphantom & file & tensile & inverse FE & $V_0$ [mL] & ports [mL] & $\\Delta V_{\\max}$ [mL] & "
      "$P_{\\max}$ [mmHg] & points \\\\\n\\midrule\n" + body + "\\bottomrule\n\\end{tabular}\n")

    # Table: the measured geometry
    body = "".join(f"{h.name} & {h.Vwn:.1f} & {h.Vwh:.1f} & {h.Vfw:.1f} & {h.Vsept:.1f} & {h.geff:.3f} & {h.H:.1f} & "
                   f"{h.Req:.1f} & {h.H / h.Req:.2f} & {h.Tfw:.1f} & {h.Tsept:.1f} & {h.Prv:.1f} \\\\\n" for h in hearts)
    w("kolawole_fit_geometry.tex",
      "\\begin{tabular}{lccccccccccc}\n\\toprule\n & \\multicolumn{4}{c}{wall volume [mL]} & & & & & "
      "\\multicolumn{2}{c}{thickness [mm]} & \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){10-11}\n"
      "phantom & $\\Vw$ & half sept. & free wall & septum & $\\gamma_{\\mathrm{eff}}$ & $H$ [mm] & $R_{\\mathrm{eq}}$ [mm] & "
      "$H/R_{\\mathrm{eq}}$ & free wall & septum & $P_{\\mathrm{RV}}$ [mmHg] \\\\\n\\midrule\n" + body + "\\bottomrule\n\\end{tabular}\n")

    # Table: S1 RMSE per heart and variant, plus the shared-coefficient rows
    head = "phantom & " + " & ".join(SHORT[v] for v in ORDER) + " \\\\\n"
    body = ""
    for h in hearts:
        body += f"{h.name} & " + " & ".join(f"{S1[h.name][v][1]:.2f}" for v in ORDER) + " \\\\\n"
    body += "\\midrule\n"
    for i, h in enumerate([h for h in hearts if h.geom == "g1"]):
        body += f"{h.name} (shared g1) & " + " & ".join(f"{S1s['g1'][v][1][i]:.2f}" for v in ORDER) + " \\\\\n"
    body += "\\midrule\n"
    for i, h in enumerate(hearts):
        body += f"{h.name} (shared all) & " + " & ".join(f"{S1s['all'][v][1][i]:.2f}" for v in ORDER) + " \\\\\n"
    w("kolawole_fit_rmse.tex", "\\begin{tabular}{l" + "c" * len(ORDER) + "}\n\\toprule\n" + head + "\\midrule\n" + body +
      "\\bottomrule\n\\end{tabular}\n")

    # Table: S1 fitted parameters (physical value, coefficient in parentheses)
    pv = [v for v in ORDER if v != "thick0"]
    head = "phantom & " + " & ".join(SHORT[v] for v in pv) + " \\\\\n"
    body = ""
    for h in hearts:
        body += f"{h.name} & " + " & ".join(fmt_coef(v, S1[h.name][v][0], h) for v in pv) + " \\\\\n"
    body += "\\midrule\nshared g1 & " + " & ".join(fmt_coef(v, S1s["g1"][v][0]) for v in pv) + " \\\\\n"
    body += "shared all & " + " & ".join(fmt_coef(v, S1s["all"][v][0]) for v in pv) + " \\\\\n"
    w("kolawole_fit_params.tex", "\\begin{tabular}{l" + "c" * len(pv) + "}\n\\toprule\n" + head + "\\midrule\n" + body +
      "\\bottomrule\n\\end{tabular}\n")

    # Table: S2, C1 and geometry free
    head = "phantom & " + " & ".join(SHORT[v] for v in ["thick", "homog", "kappa"]) + " & floor \\\\\n"
    body = "".join(f"{h.name} & " + " & ".join(f"{S2[h.name][v][2]:.2f} [{S2[h.name][v][3]:.2f}, {S2[h.name][v][4]:.2f}]"
                                                 for v in ["thick", "homog", "kappa"]) + f" & {out['floor'][h.name]:.2f} \\\\\n"
                   for h in hearts)
    w("kolawole_fit_c1_free.tex", "\\begin{tabular}{lcccc}\n\\toprule\n" + head + "\\midrule\n" + body + "\\bottomrule\n\\end{tabular}\n")

    # Table: S3, C1 free with the geometry known
    head = ("phantom & meas.\\ $\\Vw$ & half sept. & inverse FE & " + " & ".join(SHORT[v] for v in CAL) + " \\\\\n")
    body = ""
    for h in hearts:
        row = f"{h.name} & {S3a[h.name]['full']:.2f} & {S3a[h.name]['half']:.2f} & {S3a[h.name]['fe']:.2f}"
        for v in CAL:
            r = [x[1] for x in S3b[h.name][v]]
            row += f" & {min(r):.2f}" if f"{min(r):.2f}" == f"{max(r):.2f}" else f" & {min(r):.2f}--{max(r):.2f}"
        body += row + " \\\\\n"
    w("kolawole_fit_c1_known.tex", "\\begin{tabular}{l" + "c" * (3 + len(CAL)) + "}\n\\toprule\n"
      " & \\multicolumn{2}{c}{zero fit} & & \\multicolumn{" + str(len(CAL)) + "}{c}{calibrated on another phantom} \\\\\n"
      "\\cmidrule(lr){2-3}\\cmidrule(lr){5-" + str(4 + len(CAL)) + "}\n" + head + "\\midrule\n" + body +
      "\\bottomrule\n\\end{tabular}\n")

    # numbers for the text
    lo = lambda xs, f="{:.2f}": f.format(min(xs))
    hi = lambda xs, f="{:.2f}": f.format(max(xs))
    rm = lambda v: np.mean([S1[h.name][v][1] for h in hearts])
    g1 = [h for h in hearts if h.geom == "g1"]
    cal1 = ["thin1", "thick", "homog", "kappah"]
    r_cal = [x[1] for h in hearts for v in cal1 for x in S3b[h.name][v]]
    r_cal_same = [x[1] for h in hearts for v in cal1 for x in S3b[h.name][v] if x[3]]
    r_cal_cross = [x[1] for h in hearts for v in cal1 for x in S3b[h.name][v] if not x[3]]
    r_thin2 = [x[1] for h in hearts for x in S3b[h.name]["thin2"]]
    r_knom = [x[1] for h in hearts for x in S3b[h.name]["kappa"]]
    cw = lambda v: [S1[h.name][v][0]["Vw"] for h in hearts]
    nums = {
        "KolVzeroMin": lo([h.V0 for h in hearts], "{:.0f}"), "KolVzeroMax": hi([h.V0 for h in hearts], "{:.0f}"),
        "KolPortMin": lo([h.Vport for h in hearts], "{:.1f}"), "KolPortMax": hi([h.Vport for h in hearts], "{:.1f}"),
        "KolVwOneMin": lo([h.Vwn for h in g1], "{:.0f}"), "KolVwOneMax": hi([h.Vwn for h in g1], "{:.0f}"),
        "KolVwTwo": f"{hearts[3].Vwn:.0f}",
        "KolVwHalfOneMin": lo([h.Vwh for h in g1], "{:.0f}"), "KolVwHalfOneMax": hi([h.Vwh for h in g1], "{:.0f}"),
        "KolVwHalfTwo": f"{hearts[3].Vwh:.0f}",
        "KolSeptMin": lo([h.Vsept / h.Vwn * 100 for h in hearts], "{:.0f}"), "KolSeptMax": hi([h.Vsept / h.Vwn * 100 for h in hearts], "{:.0f}"),
        "KolGeffMin": lo([h.geff for h in hearts]), "KolGeffMax": hi([h.geff for h in hearts]),
        "KolHRMin": lo([h.H / h.Req for h in hearts], "{:.1f}"), "KolHRMax": hi([h.H / h.Req for h in hearts], "{:.1f}"),
        "KolTRMin": lo([h.Tfw / h.Req for h in hearts]), "KolTRMax": hi([h.Tfw / h.Req for h in hearts]),
        "KolPrvMin": lo([h.Prv / h.P.max() * 100 for h in hearts], "{:.0f}"), "KolPrvMax": hi([h.Prv / h.P.max() * 100 for h in hearts], "{:.0f}"),
        "KolFeMin": lo([h.C1fe / h.C1 for h in hearts]), "KolFeMax": hi([h.C1fe / h.C1 for h in hearts]),
        "KolLamMax": f"{max((h.V.max() / h.V0) ** (1 / 3) for h in hearts):.3f}",
        "KolRmseFreeMin": lo([S1[h.name][v][1] for h in hearts for v in CAL if v != "kappa"], "{:.1f}"),
        "KolRmseFreeMax": hi([S1[h.name][v][1] for h in hearts for v in CAL if v != "kappa"], "{:.1f}"),
        "KolThinTwoCgMin": lo([S1[h.name]["thin2"][0]["gamma"] for h in hearts if S1[h.name]["thin2"][0]["n"] > 2.9]),
        "KolThinTwoCgMax": hi([S1[h.name]["thin2"][0]["gamma"] for h in hearts if S1[h.name]["thin2"][0]["n"] > 2.9]),
        "KolRmseThin": f"{rm('thin2'):.1f}", "KolRmseThick": f"{rm('thick'):.1f}", "KolRmseZero": f"{rm('thick0'):.1f}",
        "KolRmseKappa": f"{rm('kappa'):.1f}", "KolRmseHomog": f"{rm('homog'):.1f}", "KolRmseKappaHalf": f"{rm('kappah'):.1f}",
        "KolZeroErrMin": lo([np.max(np.abs(P_thick(h.V, h.V0, h.C1, h.Vwn)[h.loaded] / MMHG - h.P[h.loaded])) for h in hearts], "{:.0f}"),
        "KolZeroErrMax": hi([np.max(np.abs(P_thick(h.V, h.V0, h.C1, h.Vwn)[h.loaded] / MMHG - h.P[h.loaded])) for h in hearts], "{:.0f}"),
        "KolGammaThinMin": lo([S1[h.name]["thin1"][0]["gamma"] * h.geff for h in hearts], "{:.3f}"),
        "KolGammaThinMax": hi([S1[h.name]["thin1"][0]["gamma"] * h.geff for h in hearts], "{:.3f}"),
        "KolCgThinMin": lo([S1[h.name]["thin1"][0]["gamma"] for h in hearts]), "KolCgThinMax": hi([S1[h.name]["thin1"][0]["gamma"] for h in hearts]),
        "KolVwMin": lo([S1[h.name]["thick"][0]["Vw"] * h.Vwn for h in g1], "{:.0f}"), "KolVwMax": hi([S1[h.name]["thick"][0]["Vw"] * h.Vwn for h in g1], "{:.0f}"),
        "KolVwFitTwo": f"{S1['Mg2,s1']['thick'][0]['Vw'] * hearts[3].Vwn:.0f}",
        "KolVwRatioMin": lo(cw("thick")), "KolVwRatioMax": hi(cw("thick")),
        "KolVwRatioHalfMin": lo([S1[h.name]["thick"][0]["Vw"] * h.Vwn / h.Vwh for h in hearts]),
        "KolVwRatioHalfMax": hi([S1[h.name]["thick"][0]["Vw"] * h.Vwn / h.Vwh for h in hearts]),
        "KolKappaMin": lo([S1[h.name]["kappa"][0]["kappa"] for h in hearts], "{:.3f}"),
        "KolKappaMax": hi([S1[h.name]["kappa"][0]["kappa"] for h in hearts], "{:.3f}"),
        "KolVwHalfMin": lo([S1[h.name]["kappah"][0]["Vw"] * h.Vwn for h in hearts], "{:.0f}"),
        "KolVwHalfMax": hi([S1[h.name]["kappah"][0]["Vw"] * h.Vwn for h in hearts], "{:.0f}"),
        "KolCwHalfMin": lo(cw("kappah")), "KolCwHalfMax": hi(cw("kappah")),
        "KolCwHalfSeptMin": lo([S1[h.name]["kappah"][0]["Vw"] * h.Vwn / h.Vwh for h in hearts]),
        "KolCwHalfSeptMax": hi([S1[h.name]["kappah"][0]["Vw"] * h.Vwn / h.Vwh for h in hearts]),
        "KolNMin": lo([S1[h.name]["thin2"][0]["n"] for h in hearts]), "KolNMax": hi([S1[h.name]["thin2"][0]["n"] for h in hearts]),
        "KolSharedAllMax": f"{max(max(S1s['all'][v][1]) for v in ['thin1', 'thick', 'homog', 'kappah']):.2f}",
        "KolSharedCw": f"{S1s['all']['thick'][0]['Vw']:.2f}", "KolSharedCwHalf": f"{S1s['all']['kappah'][0]['Vw']:.2f}",
        "KolSharedCg": f"{S1s['all']['thin1'][0]['gamma']:.2f}",
        "KolZeroMin": lo([S3a[h.name]["full"] for h in hearts]), "KolZeroMax": hi([S3a[h.name]["full"] for h in hearts]),
        "KolStiffMin": f"{1 / max(S3a[h.name]['full'] for h in hearts):.1f}", "KolStiffMax": f"{1 / min(S3a[h.name]['full'] for h in hearts):.1f}",
        "KolStiffHalfMin": f"{1 / max(S3a[h.name]['half'] for h in hearts):.1f}", "KolStiffHalfMax": f"{1 / min(S3a[h.name]['half'] for h in hearts):.1f}",
        "KolSoftMin": f"{100 * (1 - max(S3a[h.name]['full'] for h in hearts)):.0f}", "KolSoftMax": f"{100 * (1 - min(S3a[h.name]['full'] for h in hearts)):.0f}",
        "KolOldHighMin": f"{100 * min(OLD_VW[h.geom] / h.Vwn - 1 for h in hearts):.0f}", "KolOldHighMax": f"{100 * max(OLD_VW[h.geom] / h.Vwn - 1 for h in hearts):.0f}",
        "KolOldVwOne": f"{OLD_VW['g1']:.0f}", "KolOldVwTwo": f"{OLD_VW['g2']:.0f}",
        "KolZeroFeMin": lo([S3a[h.name]["full_fe"] for h in hearts]), "KolZeroFeMax": hi([S3a[h.name]["full_fe"] for h in hearts]),
        "KolZeroHalfMin": lo([S3a[h.name]["half"] for h in hearts]), "KolZeroHalfMax": hi([S3a[h.name]["half"] for h in hearts]),
        "KolFloorMin": lo(list(out["floor"].values())), "KolFloorMax": hi(list(out["floor"].values())),
        "KolCalMin": lo(r_cal), "KolCalMax": hi(r_cal),
        "KolCalPct": f"{100 * max(1 - min(r_cal), max(r_cal) - 1):.0f}",
        "KolCalSameMin": lo(r_cal_same), "KolCalSameMax": hi(r_cal_same),
        "KolCalCrossMin": lo(r_cal_cross), "KolCalCrossMax": hi(r_cal_cross),
        "KolCalThinMin": lo(r_thin2), "KolCalThinMax": hi(r_thin2),
        "KolCalKnomMin": lo(r_knom), "KolCalKnomMax": hi(r_knom),
        "KolSphHRMin": lo([s[0] for s in sph.values()], "{:.1f}"), "KolSphHRMax": hi([s[0] for s in sph.values()], "{:.1f}"),
        "KolSphMin": lo([s[1] for s in sph.values()]), "KolSphMax": hi([s[2] for s in sph.values()]),
        "KolSphLeftMin": lo([S3a[k]["full"] / s[3] for k, s in sph.items()]), "KolSphLeftMax": hi([S3a[k]["full"] / s[3] for k, s in sph.items()]),
        "KolSphLeftHalfMin": lo([S3a[k]["half"] / s[3] for k, s in sph.items()]), "KolSphLeftHalfMax": hi([S3a[k]["half"] / s[3] for k, s in sph.items()]),
    }
    w("kolawole_fit_numbers.tex", "".join(f"\\newcommand{{\\num{k}}}{{{v}}}\n" for k, v in nums.items()))
    print(f"\nwrote tables to {d}/")


# ----------------------------------------------------------------------------- figures
def write_figures(out, d):
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")   # reproducible PDF metadata
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    from thick_sphere_0d import _style, BLUE, ORANGE, AQUA, INK, INK2, MUTED, AXIS, GRID, RAMP4
    YELLOW = "#eda100"
    _style(plt)
    os.makedirs(d, exist_ok=True)
    hearts, S1, S2, S3a, S3b = out["hearts"], out["S1"], out["S2"], out["S3a"], out["S3b"]
    cols = {"thin2": BLUE, "thick": ORANGE, "kappa": AQUA, "homog": YELLOW}
    labels = {"thin2": r"thin $(\gamma, n)$, current model", "thick": r"thick sphere, $V_w$ fitted",
              "kappa": r"$\kappa$ family, $V_w$ measured", "homog": r"homogenized, $V_w$ fitted"}

    # --- fits with C1 known ------------------------------------------------------------
    fig, axs = plt.subplots(2, 2, figsize=(6.5, 4.6), constrained_layout=True)
    for ax, h in zip(axs.ravel(), hearts):
        dv = np.linspace(h.V0, h.V.max() * 1.01, 80)
        for v in ["thin2", "thick", "kappa", "homog"]:
            c, e = S1[h.name][v]
            ax.plot(dv - h.V0, VARIANTS[v][2](dv, h.V0, h.C1, physical(c, h), h) / MMHG, color=cols[v], label=labels[v])
        Pf, Ph = P_thick(dv, h.V0, h.C1, h.Vwn) / MMHG, P_thick(dv, h.V0, h.C1, h.Vwh) / MMHG
        ax.fill_between(dv - h.V0, Ph, Pf, color=GRID, lw=0, zorder=0, label=r"zero fit, $V_w$ half septum to measured")
        ax.plot(dv - h.V0, Pf, color=MUTED, ls=(0, (3, 2)), lw=1.1, label=r"zero fit, measured $V_w$")
        ax.plot(h.V - h.V0, h.P, "o", color=INK, ms=4, zorder=4, label="measured")
        ax.set_title(rf"{h.name}: $C_1 = {h.C1:.1f}$ kPa, $V_0 = {h.V0:.0f}$ mL, $V_w = {h.Vwn:.0f}$ mL")
        ax.set(xlabel=r"injected volume $V - V_0$ [mL]", ylabel="LV pressure [mmHg]")
    handles, labels_ = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="outside lower center", ncol=4, fontsize=6.6, columnspacing=1.2)
    fig.savefig(os.path.join(d, "fig_kolawole_fits.pdf"))
    plt.close(fig)

    # --- C1 recovery ---------------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.6), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.45]})
    h3 = [h for h in hearts if h.name == "Mg1,s3"][0]
    for v in ["thick", "homog", "kappa"]:
        fac, prof, *_ = S2[h3.name][v]
        ax[0].plot(fac, prof / prof.min(), color=cols[v], label=labels[v].split(",")[0])
    ax[0].axhline(1.1, color=AXIS, lw=0.9)
    ax[0].annotate("+10 %", (0.27, 1.11), color=MUTED, fontsize=7.5, va="bottom")
    ax[0].axvline(1.0, color=AXIS, lw=0.9)
    ax[0].set_xscale("log")
    ax[0].set(xlabel=r"$C_1 / C_1^{\mathrm{true}}$", ylabel=r"RMSE / RMSE$_{\min}$", ylim=(0.95, 2.0),
              title=f"(a) misfit profile, {h3.name}, geometry free")
    ax[0].set_xticks([0.25, 0.5, 1, 2, 4])
    ax[0].set_xticklabels(["0.25", "0.5", "1", "2", "4"])
    ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0].legend(loc="upper right")

    # (b) estimated / true C1 with the geometry known
    names = [h.name for h in hearts]
    x = np.arange(len(hearts))
    for i, h in enumerate(hearts):
        ax[1].add_patch(plt.Rectangle((x[i] - 0.45, 1 - h.C1sd / h.C1), 0.9, 2 * h.C1sd / h.C1, color=GRID, lw=0, zorder=0))
    ax[1].axhline(1.0, color=AXIS, lw=0.9, zorder=1)
    ax[1].plot(x - 0.38, [S3a[n]["full"] for n in names], "D", color=MUTED, mec="white", mew=0.8, ms=4.5, zorder=3,
               label=r"zero fit, measured $V_w$")
    ax[1].plot(x - 0.38, [S3a[n]["half"] for n in names], "D", color="white", mec=MUTED, mew=1.0, ms=4.5, zorder=3,
               label=r"zero fit, half septum")
    ax[1].plot(x + 0.40, [S3a[n]["fe"] for n in names], "*", color=INK, ms=7, zorder=3, label="inverse FE (paper)")
    offs = {"thin1": -0.24, "thin2": -0.12, "thick": 0.0, "homog": 0.12, "kappa": 0.24}
    mk = {"thin1": "v", "thin2": "o", "thick": "s", "homog": "^", "kappa": "p"}
    cal_cols = {"thin1": BLUE, "thin2": BLUE, "thick": ORANGE, "homog": YELLOW, "kappa": AQUA}
    cal_lab = {"thin1": r"thin, $n = 1$", "thin2": r"thin $(\gamma, n)$", "thick": "thick sphere", "homog": "homogenized",
               "kappa": r"$\kappa$ family"}
    for v in ["thin1", "thin2", "thick", "homog", "kappa"]:
        first = True
        for i, h in enumerate(hearts):
            vals = S3b[h.name][v]
            r = [rr for _, rr, _, _ in vals]
            xi = x[i] + offs[v]
            ax[1].plot([xi, xi], [min(r), max(r)], color=cal_cols[v], lw=1.0, zorder=2)
            for _, rr, _, same in vals:
                ax[1].plot([xi], [rr], mk[v], color=cal_cols[v] if same else "white", mec=cal_cols[v] if not same else "white",
                           mew=0.9 if not same else 0.6, ms=4.3, zorder=3, label=cal_lab[v] if first else None)
                first = False
    ax[1].plot([], [], "s", color="white", mec=INK2, mew=0.9, ms=4.3, label="open: other mould")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(names)
    ax[1].set(ylabel=r"$C_1^{\mathrm{est}} / C_1^{\mathrm{true}}$", ylim=(0.5, 1.6), title="(b) stiffness recovered with known geometry")
    ax[1].set_yticks([0.6, 0.8, 1.0, 1.2])
    ax[1].legend(loc="upper center", fontsize=6.2, ncol=3, columnspacing=0.8, handletextpad=0.3)
    fig.savefig(os.path.join(d, "fig_kolawole_c1.pdf"))
    plt.close(fig)

    # --- measured geometry ---------------------------------------------------------------------
    prof = {}
    for r in read_rows("lv_area_profile.csv"):
        prof.setdefault(r["phantom"], []).append((float(r["s_mm"]), float(r["R_equiv_mm"])))
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.5), constrained_layout=True)
    for h, c in zip(hearts, RAMP4[:3] + [ORANGE]):
        s, R = np.array(prof[h.name]).T
        ax[0].plot(s, R, color=c, lw=1.4, label=h.name)
        ss = np.linspace(0, h.H, 200)
        ax[0].plot(ss, h.Rsph * np.sqrt(np.clip(1 - (1 - ss / h.H) ** 2, 0, None)), color=c, ls=(0, (3, 2)), lw=0.9)
    ax[0].plot([], [], color=INK2, ls=(0, (3, 2)), lw=0.9, label=r"half spheroid, same $V_0$, $H$")
    ax[0].legend(loc="lower right", fontsize=6.4)
    ax[0].set(xlabel="height above the endocardial apex [mm]", ylabel=r"$\sqrt{A/\pi}$ [mm]", xlim=(0, 90), ylim=(0, 30),
              title="(a) LV chamber cross-section")
    xb = np.arange(len(hearts))
    ax[1].bar(xb, [h.Vfw for h in hearts], 0.6, color=RAMP4[2], label="LV free wall")
    ax[1].bar(xb, [h.Vsept for h in hearts], 0.6, bottom=[h.Vfw for h in hearts], color=RAMP4[0], label="septum")
    ax[1].plot(xb, [h.Vwh for h in hearts], "_", color=INK, ms=16, mew=1.4, label="half-septum assignment")
    ax[1].plot(xb - 0.12, [S1[h.name]["thick"][0]["Vw"] * h.Vwn for h in hearts], "s", color=ORANGE, mec="white", mew=0.7,
               ms=5, label=r"fitted: thick sphere")
    ax[1].plot(xb + 0.12, [S1[h.name]["kappah"][0]["Vw"] * h.Vwn for h in hearts], "o", color=AQUA, mec="white", mew=0.7,
               ms=5, label=r"fitted: $\kappa = 1/2$")
    ax[1].set_xticks(xb)
    ax[1].set_xticklabels([h.name for h in hearts])
    ax[1].set(ylabel=r"LV wall volume [mL]", ylim=(0, 200), title=r"(b) measured and fitted $V_w$ ($C_1$ known)")
    ax[1].legend(loc="upper left", fontsize=6.2, ncol=2, columnspacing=0.8)
    fig.savefig(os.path.join(d, "fig_kolawole_geometry.pdf"))
    plt.close(fig)
    print(f"wrote figures to {d}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", metavar="DIR")
    ap.add_argument("--figures", metavar="DIR")
    args = ap.parse_args()
    run(args.tables, args.figures)
