#!/usr/bin/env python3
"""
Fits of the 0D closures to the LV pressure-volume traces of the four silicone heart phantoms
of Kolawole et al. (2023), Ann Biomed Eng ("kolawole23"), with a neo-Hookean wall
W = C1 (I1 - 3)  (a = 2 C1, b -> 0 in the HO notation of the roadmap).

Data:  data/kolawole23/*.csv  (LV volume and pressure at the imaged inflation phases; first
       row = unloaded state, which fixes V0).  Ground-truth C1 from Table 3 of the paper.
       Mg1,s1 = TR13122v2_20184   Mg1,s2 = TR13122v2_25184   Mg1,s3 = TR13122v2_30184  (geometry g1)
       Mg2,s1 = TR13121v3_20184  (geometry g2)

Model variants (all quasi-static, P(V0) = 0):
   thin1   thin sphere, gamma,            n = 1         P = 4 C1 gamma (1 - lam^-6)/lam,  lam = (V/V0)^(1/(3n))
   thin2   thin sphere, gamma and n                     (the current 0D model)
   thick   exact thick sphere, Vw                       P = C1[(4/lam_epi + lam_epi^-4) - (4/lam_endo + lam_endo^-4)]
   thick0  exact thick sphere, Vw = nominal LV wall     no free geometric parameter ("zero-fit")
   homog   homogenized stress, Vw                       P = (2/3) sigma(lam_bar) ln(1 + Vw/V), lam_bar at nu = Vw/3
   kappa   anisotropic layer kinematics, kappa in [1/3, 1/2], Vw nominal
   kappah  anisotropic layer kinematics with kappa = 1/2 (cylinder-like, the softest member), Vw fitted
Bounds: n in [0.5, 3] (as in the identifiability study of the current model), kappa in [1/3, 1/2].

Stiffness scenarios:
   S1  C1 known (ground truth): fit the geometric parameters of each variant per phantom,
       and one shared geometry for the three g1 phantoms.
   S2  C1 unknown, geometry unknown: profile of the misfit over C1 (identifiability).
   S3  C1 unknown, geometry known: (i) nominal wall volume, no calibration ("zero-fit"), all phantoms;
       (ii) geometry calibrated on a partner phantom of the same mould (C1 known there), g1 only.

Usage:  python3 scripts/kolawole_fit.py [--tables DIR] [--figures DIR]
"""
import argparse
import os

import numpy as np

MMHG = 0.133322                                   # kPa per mmHg
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "kolawole23")

# Provisional LV wall volumes: total myocardial mesh volume of the paper (Table 2: elements x
# average element volume, 134,309 x 1.89 mm^3 and 150,475 x 1.94 mm^3) times an assumed LV share.
# Replace by the segmented LV wall volume when available.
MESH_VOLUME = {"g1": 253.8, "g2": 291.9}          # mL
LV_WALL_SHARE = 0.62
VW_NOMINAL = {g: LV_WALL_SHARE * v for g, v in MESH_VOLUME.items()}

HEARTS = [  # name, file, geometry, C1 [kPa], sd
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


# variant: key -> (label, parameter names, model(V, V0, C1, geom, Vw_nominal))
VARIANTS = {
    "thin1":  (r"thin $\gamma$ ($n=1$)",      ["gamma"],      lambda V, V0, C1, p, vwn: P_thin(V, V0, C1, p["gamma"])),
    "thin2":  (r"thin $\gamma, n$",            ["gamma", "n"], lambda V, V0, C1, p, vwn: P_thin(V, V0, C1, p["gamma"], p["n"])),
    "thick":  (r"thick $\Vw$",                 ["Vw"],         lambda V, V0, C1, p, vwn: P_thick(V, V0, C1, p["Vw"])),
    "thick0": (r"thick, $\Vw$ nominal",        [],             lambda V, V0, C1, p, vwn: P_thick(V, V0, C1, vwn)),
    "homog":  (r"homog.\ $\Vw$",               ["Vw"],         lambda V, V0, C1, p, vwn: P_homog(V, V0, C1, p["Vw"])),
    "kappa":  (r"$\kappa$ ($\Vw$ nominal)",    ["kappa"],      lambda V, V0, C1, p, vwn: P_kappa(V, V0, C1, vwn, p["kappa"])),
    "kappah": (r"$\kappa=\tfrac12$, $\Vw$",     ["Vw"],         lambda V, V0, C1, p, vwn: P_kappa(V, V0, C1, p["Vw"], 0.5)),
}
ORDER = ["thin1", "thin2", "thick", "thick0", "homog", "kappa", "kappah"]
SHORT = {"thin1": "thin ($n{=}1$)", "thin2": "thin ($\\gamma, n$)", "thick": "thick $\\Vw$", "thick0": "thick, nom.\\ $\\Vw$",
         "homog": "homog.\\ $\\Vw$", "kappa": "$\\kappa$ (nom.\\ $\\Vw$)", "kappah": "$\\kappa{=}\\tfrac12$, $\\Vw$"}
# unbounded z -> physical parameter, and the start value of z
TRANSFORM = {"gamma": (np.exp, np.log(0.2)), "n": (lambda z: 0.5 + 2.5 * sigmoid(z), np.log(0.25)),
             "Vw": (np.exp, np.log(80.0)), "kappa": (lambda z: 1 / 3 + sigmoid(z) / 6, 0.0)}


def unpack(names, z):
    return {k: TRANSFORM[k][0](np.clip(zz, -40, 40)) for k, zz in zip(names, z)}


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


class Heart:
    def __init__(self, name, fname, geom, C1, C1sd):
        d = np.loadtxt(os.path.join(DATA, fname + ".csv"), delimiter=",", skiprows=1)
        self.name, self.geom, self.C1, self.C1sd = name, geom, C1, C1sd
        self.V, self.P = d[:, 0], d[:, 1]          # mL, mmHg
        self.V0 = self.V[0]
        self.Vwn = VW_NOMINAL[geom]
        self.loaded = self.P > 0                   # points used for the misfit

    def rmse(self, Pmodel_kPa):
        return np.sqrt(np.mean((Pmodel_kPa[self.loaded] / MMHG - self.P[self.loaded]) ** 2))


def fit_geometry(variant, hearts, C1s):
    """Fit the geometric parameters of a variant to one or several hearts (shared geometry)
    with given C1 per heart. Returns (params dict, list of RMSE [mmHg])."""
    label, names, model = VARIANTS[variant]
    z0 = [TRANSFORM[k][1] for k in names]

    def res(z):
        p = unpack(names, z)
        return np.concatenate([(model(h.V, h.V0, C1, p, h.Vwn) / MMHG - h.P)[h.loaded] / h.P.max()
                               for h, C1 in zip(hearts, C1s)])

    z = lm(res, z0)
    p = unpack(names, z)
    return p, [h.rmse(model(h.V, h.V0, C1, p, h.Vwn)) for h, C1 in zip(hearts, C1s)]


def fit_C1_given_geometry(variant, heart, p):
    """Linear least-squares estimate of C1 with the geometry fixed (the model is linear in C1)."""
    label, names, model = VARIANTS[variant]
    f = model(heart.V, heart.V0, 1.0, p, heart.Vwn)[heart.loaded] / MMHG
    P = heart.P[heart.loaded]
    C1 = float(f @ P / (f @ f))
    return C1, heart.rmse(model(heart.V, heart.V0, C1, p, heart.Vwn))


# ----------------------------------------------------------------------------- study
def run(tables_dir=None, figures_dir=None):
    hearts = [Heart(*h) for h in HEARTS]
    g1 = [h for h in hearts if h.geom == "g1"]
    out = {"hearts": hearts}

    # S1: C1 known, geometry fitted per heart ------------------------------------------
    print("S1  C1 known: fitted geometry and RMSE [mmHg] per phantom")
    S1 = {}
    for h in hearts:
        S1[h.name] = {}
        for v in ORDER:
            p, (e,) = fit_geometry(v, [h], [h.C1])
            S1[h.name][v] = (p, e)
        print(f"  {h.name}: " + "  ".join(
            f"{v}: " + ",".join(f"{k}={val:.3g}" for k, val in S1[h.name][v][0].items()) + f" ({S1[h.name][v][1]:.2f})"
            for v in ORDER))
    out["S1"] = S1

    # S1 shared geometry for g1 ---------------------------------------------------------
    print("\nS1  C1 known, one geometry shared by the three g1 phantoms")
    S1s = {}
    for v in ORDER:
        p, errs = fit_geometry(v, g1, [h.C1 for h in g1])
        S1s[v] = (p, errs)
        print(f"  {v}: " + ",".join(f"{k}={val:.3g}" for k, val in p.items()) + "  RMSE " + " / ".join(f"{e:.2f}" for e in errs))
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
    out["S2"] = S2

    # S3: C1 unknown, geometry known ------------------------------------------------------
    print("\nS3(i)  C1 from the zero-fit thick sphere (nominal Vw), C1_est/C1_true")
    S3a = {}
    for h in hearts:
        C1e, e = fit_C1_given_geometry("thick0", h, {})
        S3a[h.name] = (C1e / h.C1, e)
        print(f"  {h.name}: {C1e:.1f} kPa  ratio {C1e/h.C1:.2f}  RMSE {e:.2f}")
    out["S3a"] = S3a

    print("\nS3(ii) C1 of each g1 phantom with the geometry calibrated on a partner (C1 known there), C1_est/C1_true")
    S3b = {}
    for h in g1:
        S3b[h.name] = {}
        for v in ["thin1", "thin2", "thick", "homog", "kappa", "kappah"]:
            vals = []
            for hp in g1:
                if hp is h:
                    continue
                p, _ = fit_geometry(v, [hp], [hp.C1])
                C1e, e = fit_C1_given_geometry(v, h, p)
                vals.append((hp.name, C1e / h.C1, e))
            S3b[h.name][v] = vals
            print(f"  {h.name} {v}: " + "  ".join(f"from {n}: {r:.2f}" for n, r, _ in vals))
    out["S3b"] = S3b

    if tables_dir:
        write_tables(out, tables_dir)
    if figures_dir:
        write_figures(out, figures_dir)
    return out


# ----------------------------------------------------------------------------- LaTeX
def fmt_params(v, p):
    if v == "thin1":
        return rf"$\gamma={p['gamma']:.3f}$"
    if v == "thin2":
        return rf"$\gamma={p['gamma']:.3f}$, $n={p['n']:.2f}$"
    if v in ("thick", "homog", "kappah"):
        return rf"$\Vw={p['Vw']:.0f}$"
    if v == "kappa":
        return rf"$\kappa={p['kappa']:.3f}$"
    return "--"


def write_tables(out, d):
    os.makedirs(d, exist_ok=True)
    hearts, S1, S1s, S2, S3a, S3b = out["hearts"], out["S1"], out["S1s"], out["S2"], out["S3a"], out["S3b"]

    def w(name, text):
        with open(os.path.join(d, name), "w") as f:
            f.write("% generated by scripts/kolawole_fit.py -- do not edit\n" + text)

    # Table: the data
    body = "".join(f"{h.name} & \\texttt{{{HEARTS[i][1].replace('_', chr(92) + '_')}}} & ${h.C1:.1f} \\pm {h.C1sd:.1f}$ & "
                   f"{h.V0:.1f} & {h.V.max() - h.V0:.1f} & {h.P.max():.1f} & {int(h.loaded.sum())} & {h.Vwn:.0f} \\\\\n"
                   for i, h in enumerate(hearts))
    w("kolawole_fit_data.tex",
      "\\begin{tabular}{lllccccc}\n\\toprule\nphantom & file & $C_1$ [kPa] & $V_0$ [mL] & $\\Delta V_{\\max}$ [mL] & "
      "$P_{\\max}$ [mmHg] & points & nominal $\\Vw$ [mL] \\\\\n\\midrule\n" + body + "\\bottomrule\n\\end{tabular}\n")

    # Table: S1 RMSE per heart and variant, plus the shared-geometry rows
    head = "phantom & " + " & ".join(SHORT[v] for v in ORDER) + " \\\\\n"
    body = ""
    for h in hearts:
        body += f"{h.name} & " + " & ".join(f"{S1[h.name][v][1]:.2f}" for v in ORDER) + " \\\\\n"
    body += "\\midrule\n"
    for i, h in enumerate([h for h in hearts if h.geom == "g1"]):
        body += f"{h.name} (shared) & " + " & ".join(f"{S1s[v][1][i]:.2f}" for v in ORDER) + " \\\\\n"
    w("kolawole_fit_rmse.tex", "\\begin{tabular}{l" + "c" * len(ORDER) + "}\n\\toprule\n" + head + "\\midrule\n" + body +
      "\\bottomrule\n\\end{tabular}\n")

    # Table: S1 fitted parameters
    pv = [v for v in ORDER if v != "thick0"]
    head = "phantom & " + " & ".join(SHORT[v] for v in pv) + " \\\\\n"
    body = ""
    for h in hearts:
        body += f"{h.name} & " + " & ".join(fmt_params(v, S1[h.name][v][0]) for v in pv) + " \\\\\n"
    body += "\\midrule\nshared g1 & " + " & ".join(fmt_params(v, S1s[v][0]) for v in pv) + " \\\\\n"
    w("kolawole_fit_params.tex", "\\begin{tabular}{l" + "c" * len(pv) + "}\n\\toprule\n" + head + "\\midrule\n" + body +
      "\\bottomrule\n\\end{tabular}\n")

    # Table: S2, C1 and geometry free
    head = "phantom & " + " & ".join(SHORT[v] for v in ["thick", "homog", "kappa"]) + " \\\\\n"
    body = "".join(f"{h.name} & " + " & ".join(f"{S2[h.name][v][2]:.2f} [{S2[h.name][v][3]:.2f}, {S2[h.name][v][4]:.2f}]"
                                                 for v in ["thick", "homog", "kappa"]) + " \\\\\n" for h in hearts)
    w("kolawole_fit_c1_free.tex", "\\begin{tabular}{lccc}\n\\toprule\n" + head + "\\midrule\n" + body + "\\bottomrule\n\\end{tabular}\n")

    # Table: S3, C1 free with the geometry known
    cal = ["thin1", "thin2", "thick", "homog", "kappa", "kappah"]
    head = ("phantom & nominal $\\Vw$ & " + " & ".join(SHORT[v] for v in cal) + " \\\\\n")
    body = ""
    for h in hearts:
        row = f"{h.name} & {S3a[h.name][0]:.2f}"
        if h.geom == "g1":
            row += " & " + " & ".join(" / ".join(f"{r:.2f}" for _, r, _ in S3b[h.name][v]) for v in cal)
        else:
            row += " & --" * len(cal)
        body += row + " \\\\\n"
    w("kolawole_fit_c1_known.tex", "\\begin{tabular}{l" + "c" * (1 + len(cal)) + "}\n\\toprule\n" + head + "\\midrule\n" + body +
      "\\bottomrule\n\\end{tabular}\n")

    # numbers for the text
    g1 = [h for h in hearts if h.geom == "g1"]
    rm = lambda v: np.mean([S1[h.name][v][1] for h in hearts])
    ratios_cal = [r for h in g1 for v in ["thin1", "thick", "homog", "kappah"] for _, r, _ in S3b[h.name][v]]
    ratios_thin = [r for h in g1 for v in ["thin2"] for _, r, _ in S3b[h.name][v]]
    ratios_knom = [r for h in g1 for _, r, _ in S3b[h.name]["kappa"]]
    nums = (
        f"\\newcommand{{\\numKolVwNomOne}}{{{VW_NOMINAL['g1']:.0f}}}\n"
        f"\\newcommand{{\\numKolVwNomTwo}}{{{VW_NOMINAL['g2']:.0f}}}\n"
        f"\\newcommand{{\\numKolShare}}{{{LV_WALL_SHARE:.2f}}}\n"
        f"\\newcommand{{\\numKolRmseThin}}{{{rm('thin2'):.1f}}}\n"
        f"\\newcommand{{\\numKolRmseThick}}{{{rm('thick'):.1f}}}\n"
        f"\\newcommand{{\\numKolRmseZero}}{{{rm('thick0'):.1f}}}\n"
        f"\\newcommand{{\\numKolRmseKappa}}{{{rm('kappa'):.1f}}}\n"
        f"\\newcommand{{\\numKolRmseHomog}}{{{rm('homog'):.1f}}}\n"
        f"\\newcommand{{\\numKolVwShared}}{{{S1s['thick'][0]['Vw']:.0f}}}\n"
        f"\\newcommand{{\\numKolVwHalfMin}}{{{min(S1[h.name]['kappah'][0]['Vw'] for h in hearts):.0f}}}\n"
        f"\\newcommand{{\\numKolVwHalfMax}}{{{max(S1[h.name]['kappah'][0]['Vw'] for h in hearts):.0f}}}\n"
        f"\\newcommand{{\\numKolVwRatioMin}}{{{min(S1[h.name]['thick'][0]['Vw']/h.Vwn for h in hearts):.2f}}}\n"
        f"\\newcommand{{\\numKolVwRatioMax}}{{{max(S1[h.name]['thick'][0]['Vw']/h.Vwn for h in hearts):.2f}}}\n"
        f"\\newcommand{{\\numKolGammaThinMin}}{{{min(S1[h.name]['thin1'][0]['gamma'] for h in hearts):.3f}}}\n"
        f"\\newcommand{{\\numKolGammaThinMax}}{{{max(S1[h.name]['thin1'][0]['gamma'] for h in hearts):.3f}}}\n"
        f"\\newcommand{{\\numKolGammaNomOne}}{{{(1+VW_NOMINAL['g1']/np.mean([h.V0 for h in g1]))**(1/3)-1:.2f}}}\n"
        f"\\newcommand{{\\numKolRmseKappaHalf}}{{{rm('kappah'):.1f}}}\n"
        f"\\newcommand{{\\numKolVwMin}}{{{min(S1[h.name]['thick'][0]['Vw'] for h in g1):.0f}}}\n"
        f"\\newcommand{{\\numKolVwMax}}{{{max(S1[h.name]['thick'][0]['Vw'] for h in g1):.0f}}}\n"
        f"\\newcommand{{\\numKolKappaMin}}{{{min(S1[h.name]['kappa'][0]['kappa'] for h in hearts):.3f}}}\n"
        f"\\newcommand{{\\numKolKappaMax}}{{{max(S1[h.name]['kappa'][0]['kappa'] for h in hearts):.3f}}}\n"
        f"\\newcommand{{\\numKolZeroMin}}{{{min(S3a[h.name][0] for h in hearts):.2f}}}\n"
        f"\\newcommand{{\\numKolZeroMax}}{{{max(S3a[h.name][0] for h in hearts):.2f}}}\n"
        f"\\newcommand{{\\numKolCalMin}}{{{min(ratios_cal):.2f}}}\n"
        f"\\newcommand{{\\numKolCalMax}}{{{max(ratios_cal):.2f}}}\n"
        f"\\newcommand{{\\numKolCalThinMin}}{{{min(ratios_thin):.2f}}}\n"
        f"\\newcommand{{\\numKolCalThinMax}}{{{max(ratios_thin):.2f}}}\n"
        f"\\newcommand{{\\numKolCalKnomMin}}{{{min(ratios_knom):.2f}}}\n"
        f"\\newcommand{{\\numKolCalKnomMax}}{{{max(ratios_knom):.2f}}}\n"
    )
    w("kolawole_fit_numbers.tex", nums)
    print(f"\nwrote tables to {d}/")


# ----------------------------------------------------------------------------- figures
def write_figures(out, d):
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")   # reproducible PDF metadata
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    from thick_sphere_0d import _style, BLUE, ORANGE, AQUA, INK, INK2, MUTED, AXIS, GRID
    YELLOW = "#eda100"
    _style(plt)
    os.makedirs(d, exist_ok=True)
    hearts, S1, S2, S3a, S3b = out["hearts"], out["S1"], out["S2"], out["S3a"], out["S3b"]
    cols = {"thin2": BLUE, "thick": ORANGE, "kappa": AQUA, "homog": YELLOW}
    labels = {"thin2": r"thin $(\gamma, n)$, current model", "thick": r"thick sphere, $V_w$ fitted",
              "kappa": r"$\kappa$ family, $V_w$ nominal", "homog": r"homogenized, $V_w$ fitted"}

    # --- fits with C1 known ------------------------------------------------------------
    fig, axs = plt.subplots(2, 2, figsize=(6.5, 4.6), constrained_layout=True)
    for ax, h in zip(axs.ravel(), hearts):
        dv = np.linspace(h.V0, h.V.max() * 1.01, 80)
        for v in ["thin2", "thick", "kappa", "homog"]:
            p, e = S1[h.name][v]
            ax.plot(dv - h.V0, VARIANTS[v][2](dv, h.V0, h.C1, p, h.Vwn) / MMHG, color=cols[v], label=labels[v])
        p, e = S1[h.name]["thick0"]
        ax.plot(dv - h.V0, VARIANTS["thick0"][2](dv, h.V0, h.C1, {}, h.Vwn) / MMHG, color=MUTED, ls=(0, (3, 2)), lw=1.1,
                label=rf"thick sphere, nominal $V_w$ (zero-fit)")
        ax.plot(h.V - h.V0, h.P, "o", color=INK, ms=4, zorder=4, label="measured")
        ax.set_title(rf"{h.name}: $C_1 = {h.C1:.1f}$ kPa, $V_0 = {h.V0:.0f}$ mL")
        ax.set(xlabel=r"injected volume $V - V_0$ [mL]", ylabel="LV pressure [mmHg]")
    axs[0, 0].legend(loc="upper left", fontsize=6.5)
    fig.savefig(os.path.join(d, "fig_kolawole_fits.pdf"))
    plt.close(fig)

    # --- C1 recovery ---------------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.5), constrained_layout=True)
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

    # (b) estimated / true C1 with geometry known
    names = [h.name for h in hearts]
    x = np.arange(len(hearts))
    for h in hearts:
        ax[1].add_patch(plt.Rectangle((x[names.index(h.name)] - 0.45, 1 - h.C1sd / h.C1), 0.9, 2 * h.C1sd / h.C1,
                                      color=GRID, lw=0, zorder=0))
    ax[1].axhline(1.0, color=AXIS, lw=0.9, zorder=1)
    ax[1].plot(x, [S3a[n][0] for n in names], "D", color=MUTED, mec="white", mew=0.8, zorder=3, label=r"nominal $V_w$, no calibration")
    offs = {"thin1": -0.30, "thin2": -0.15, "thick": 0.0, "homog": 0.15, "kappa": 0.30}
    mk = {"thin1": "v", "thin2": "o", "thick": "s", "homog": "^", "kappa": "p"}
    cal_cols = {"thin1": BLUE, "thin2": BLUE, "thick": ORANGE, "homog": YELLOW, "kappa": AQUA}
    cal_lab = {"thin1": r"thin, $n = 1$", "thin2": r"thin $(\gamma, n)$", "thick": "thick sphere", "homog": "homogenized", "kappa": r"$\kappa$ family"}
    for v in ["thin1", "thin2", "thick", "homog", "kappa"]:
        first = True
        for h in hearts:
            if h.geom != "g1":
                continue
            r = [rr for _, rr, _ in S3b[h.name][v]]
            xi = x[names.index(h.name)] + offs[v]
            ax[1].plot([xi, xi], [min(r), max(r)], color=cal_cols[v], lw=1.0, zorder=2)
            ax[1].plot([xi] * len(r), r, mk[v], color=cal_cols[v], mec="white", mew=0.6, ms=4.5, zorder=3,
                       label=cal_lab[v] if first else None)
            first = False
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(names)
    ax[1].set(ylabel=r"$C_1^{\mathrm{est}} / C_1^{\mathrm{true}}$", ylim=(0.5, 1.55), title="(b) stiffness recovered with known geometry")
    ax[1].set_yticks([0.6, 0.8, 1.0, 1.2])
    ax[1].legend(loc="upper center", fontsize=6.5, ncol=3)
    fig.savefig(os.path.join(d, "fig_kolawole_c1.pdf"))
    plt.close(fig)
    print(f"wrote figures to {d}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", metavar="DIR")
    ap.add_argument("--figures", metavar="DIR")
    args = ap.parse_args()
    run(args.tables, args.figures)
