#!/usr/bin/env python3
"""
Thick-walled 0D closures for the passive left ventricle (isotropic HO term) and
the synthetic check used in roadmap/roadmap.tex.  Pure numpy, no scipy.

Material:  W = a/(2b) [exp(b (I1 - 3)) - 1]

(1) Exact thick-walled incompressible sphere (Ogden's spherical-shell quadrature)
        P(V) = 2a int_{lam_epi}^{lam_endo} exp(b(2 lam^2 + lam^-4 - 3)) (lam^3 + 1)/lam^5 dlam
        lam_endo = (V/V0)^(1/3),  lam_epi = ((V + Vw)/(V0 + Vw))^(1/3)
    Geometry enters only through V0 (unloaded cavity volume) and Vw (wall volume).
    The thin-wall limit (Vw -> 0) is the Caruel 2014 / Ninno 2026 quasi-static equation
        P = (2 a gamma / lam) exp(b(2 lam^2 + lam^-4 - 3)) (1 - lam^-6),  gamma = t0/r0, n = 1.

(2) Kappa family (anisotropic layer kinematics): the layer at reference enclosed
    volume V0 + nu, nu in [0, Vw], has current enclosed volume V + nu and stretches
        lam_c = r^kappa,  lam_l = r^(1 - 2 kappa),  r = (V + nu)/(V0 + nu),
    with the pressure from the work balance
        P = int_0^Vw [kappa (s_c - s_r) + (1 - 2 kappa)(s_l - s_r)] / (V + nu) dnu.
    kappa = 1/3 is the exact sphere, kappa = 1/2 the exact plane-strain thick cylinder.

(3) Current 0D model (thin wall, exponent n):  lam = (V/V0)^(1/(3n)).

Usage:
    python3 scripts/thick_sphere_0d.py                 # print the checks
    python3 scripts/thick_sphere_0d.py --tables DIR    # also write LaTeX tables + numbers.tex
    python3 scripts/thick_sphere_0d.py --figures DIR   # also write the figures (needs matplotlib)
"""
import argparse
import os
import sys

import numpy as np

A_HO, B_HO = 0.059, 8.023   # kPa, dimensionless; isotropic term of Holzapfel & Ogden (2009)


# ----------------------------------------------------------------------------- closures
def _gl(n):
    return np.polynomial.legendre.leggauss(n)


def P_thick_sphere(V, V0, Vw, a, b, npts=16):
    """Exact thick-walled sphere, Gauss-Legendre with npts points on [lam_epi, lam_endo]."""
    V = np.atleast_1d(V).astype(float)
    lam_i = (V / V0) ** (1 / 3)
    lam_o = ((V + Vw) / (V0 + Vw)) ** (1 / 3)
    x, w = _gl(npts)
    mid, half = 0.5 * (lam_i + lam_o), 0.5 * (lam_i - lam_o)
    lam = mid[:, None] + half[:, None] * x
    f = np.exp(b * (2 * lam**2 + lam**-4 - 3)) * (lam**3 + 1) / lam**5
    return 2 * a * half * np.sum(w * f, axis=1)


def P_kappa(V, V0, Vw, a, b, kappa, npts=16):
    """Kappa family; Gauss-Legendre over the wall-volume coordinate nu."""
    V = np.atleast_1d(V).astype(float)
    x, w = _gl(npts)
    nu = 0.5 * Vw * (x + 1)
    wn = 0.5 * Vw * w
    r = (V[:, None] + nu) / (V0 + nu)
    lc, ll = r**kappa, r ** (1 - 2 * kappa)
    lr = 1 / (lc * ll)
    W1 = 0.5 * a * np.exp(b * (lc**2 + ll**2 + lr**2 - 3))      # dW/dI1
    sc_r = 2 * W1 * (lc**2 - lr**2)                             # sigma_c - sigma_r (Cauchy)
    sl_r = 2 * W1 * (ll**2 - lr**2)
    return np.sum(wn * (kappa * sc_r + (1 - 2 * kappa) * sl_r) / (V[:, None] + nu), axis=1)


def P_thin(V, V0, gamma, n, a, b):
    """Current 0D model: thin-walled sphere with shape/thickness exponent n."""
    lam = (np.atleast_1d(V) / V0) ** (1 / (3 * n))
    return 2 * a * gamma / lam * np.exp(b * (2 * lam**2 + lam**-4 - 3)) * (1 - lam**-6)


def load_share(V, V0, Vw, a, b, s):
    """Fraction of P carried by the inner fraction s of the wall volume."""
    lam_i = (V / V0) ** (1 / 3)
    lam_s = ((V + s * Vw) / (V0 + s * Vw)) ** (1 / 3)
    lam_o = ((V + Vw) / (V0 + Vw)) ** (1 / 3)
    x, w = _gl(64)

    def integ(lo, hi):
        lam = 0.5 * (hi + lo) + 0.5 * (hi - lo) * x
        return 0.5 * (hi - lo) * np.sum(w * np.exp(b * (2 * lam**2 + lam**-4 - 3)) * (lam**3 + 1) / lam**5)

    return integ(lam_s, lam_i) / integ(lam_o, lam_i)


# ----------------------------------------------------------------------------- fitting
def lm_fit(resfun, x0, iters=200, tol=1e-12):
    """Levenberg-Marquardt with a finite-difference Jacobian; parameters are kept
    positive through x = exp(z)."""
    z = np.log(np.asarray(x0, float))
    mu = 1e-3

    def cost(zz):
        r = resfun(np.exp(zz))
        return r, 0.5 * r @ r

    r, c = cost(z)
    for _ in range(iters):
        J = np.empty((r.size, z.size))
        for k in range(z.size):
            dz = np.zeros_like(z)
            dz[k] = 1e-6
            J[:, k] = (resfun(np.exp(z + dz)) - r) / 1e-6
        H, g = J.T @ J, J.T @ r
        while True:
            step = np.linalg.solve(H + mu * np.diag(np.diag(H)), -g)
            r_new, c_new = cost(z + step)
            if c_new < c:
                z, r, c = z + step, r_new, c_new
                mu = max(mu / 3, 1e-12)
                break
            mu *= 5
            if mu > 1e12:
                return np.exp(z), c
        if np.linalg.norm(step) < tol:
            break
    return np.exp(z), c


def fit_thin(V, V0, P, a, b, gamma_fixed=None):
    """Fit (gamma, n), or n alone, of the thin model to a pressure curve P(V)."""
    if gamma_fixed is None:
        x, _ = lm_fit(lambda x: (P_thin(V, V0, x[0], x[1], a, b) - P) / P.max(), [0.3, 1.0])
        g, n = x
    else:
        x, _ = lm_fit(lambda x: (P_thin(V, V0, gamma_fixed, x[0], a, b) - P) / P.max(), [1.0])
        g, n = gamma_fixed, x[0]
    rel = np.linalg.norm(P_thin(V, V0, g, n, a, b) - P) / np.linalg.norm(P)
    return g, n, rel


# ----------------------------------------------------------------------------- verification
def verify_ode(a, b, V0=1.0, Vw=1.74, V=2.0, nsteps=4000):
    """Independent check of the quadrature closures: integrate the radial equilibrium ODE in
    the current configuration (RK4 in r, from the stress-free outer surface inward) for the
    thick sphere and for the plane-strain thick cylinder, and compare with P_thick_sphere and
    with P_kappa at kappa = 1/2. Returns the two relative differences."""
    W1 = lambda I1: 0.5 * a * np.exp(b * (I1 - 3))

    def integrate(r_o, r_i, rhs):
        h = (r_i - r_o) / nsteps          # negative: inward
        s, r = 0.0, r_o
        for _ in range(nsteps):
            k1 = rhs(r, s)
            k2 = rhs(r + h / 2, s + h / 2 * k1)
            k3 = rhs(r + h / 2, s + h / 2 * k2)
            k4 = rhs(r + h, s + h * k3)
            s += h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            r += h
        return -s                         # sigma_rr(r_i) = -P

    # sphere: r^3 - R^3 = c,  lam = r/R
    Ri, Ro = (3 * V0 / (4 * np.pi)) ** (1 / 3), (3 * (V0 + Vw) / (4 * np.pi)) ** (1 / 3)
    ri, ro = (3 * V / (4 * np.pi)) ** (1 / 3), (3 * (V + Vw) / (4 * np.pi)) ** (1 / 3)
    c = ri**3 - Ri**3

    def rhs_sphere(r, s):
        lam = r / (r**3 - c) ** (1 / 3)
        return 2 * 2 * W1(2 * lam**2 + lam**-4) * (lam**2 - lam**-4) / r   # d sigma_rr/dr = 2 (s_tt - s_rr)/r

    P_ode = integrate(ro, ri, rhs_sphere)
    d_sphere = abs(P_ode / P_thick_sphere(np.array([V]), V0, Vw, a, b, 64)[0] - 1)

    # plane-strain cylinder per unit length: volumes pi R^2;  r^2 - R^2 = c,  lam_t = r/R, lam_r = R/r
    Ri, Ro = np.sqrt(V0 / np.pi), np.sqrt((V0 + Vw) / np.pi)
    ri, ro = np.sqrt(V / np.pi), np.sqrt((V + Vw) / np.pi)
    c = ri**2 - Ri**2

    def rhs_cyl(r, s):
        lt = r / np.sqrt(r**2 - c)
        lr = 1 / lt
        return 2 * W1(lt**2 + 1 + lr**2) * (lt**2 - lr**2) / r              # d sigma_rr/dr = (s_tt - s_rr)/r

    P_ode = integrate(ro, ri, rhs_cyl)
    d_cyl = abs(P_ode / P_kappa(np.array([V]), V0, Vw, a, b, 0.5, 64)[0] - 1)
    return d_sphere, d_cyl


def spheroid_gamma_eff(r, c, t):
    """Effective thickness ratio of a truncated prolate spheroid as a thick sphere sees it.
    Assumption: cavity = half prolate spheroid (equatorial radius r, polar semi-axis c) cut at
    the equatorial plane; epicardium = spheroid with semi-axes r + t and c + t."""
    V0 = (2 / 3) * np.pi * r**2 * c
    Vw = (2 / 3) * np.pi * ((r + t) ** 2 * (c + t) - r**2 * c)
    return (1 + Vw / V0) ** (1 / 3) - 1


# ----------------------------------------------------------------------------- study
def run(tables_dir=None, figures_dir=None):
    a, b, V0 = A_HO, B_HO, 1.0
    V = np.linspace(1.0, 2.2, 60)          # the synthetic "experiment"
    Vq = V[1:]                             # P(V0) = 0: skip for relative errors
    out = {}

    # consistency checks
    Vw = (1.4**3 - 1) * V0
    ref = P_thick_sphere(Vq, V0, Vw, a, b, 64)
    out["kappa_check"] = np.max(np.abs(P_kappa(Vq, V0, Vw, a, b, 1 / 3, 64) / ref - 1))
    out["gl3"] = np.max(np.abs(P_thick_sphere(Vq, V0, Vw, a, b, 3) / ref - 1))
    out["gl5"] = np.max(np.abs(P_thick_sphere(Vq, V0, Vw, a, b, 5) / ref - 1))
    print(f"kappa=1/3 vs exact sphere : max rel diff {out['kappa_check']:.1e}")
    print(f"3-/5-point Gauss vs 64    : max rel diff {out['gl3']:.1e} / {out['gl5']:.1e}")
    out["ode_sphere"], out["ode_cyl"] = verify_ode(a, b)
    print(f"radial-ODE check (V = 2 V0, Vw/V0 = 1.74): sphere {out['ode_sphere']:.1e}, plane-strain cylinder vs kappa=1/2 {out['ode_cyl']:.1e}")
    # descriptor map for the truncated-spheroid cohort (radius 0.94-4.34 cm, height ~8.1 cm, t 0.4-0.6 cm)
    ar = np.linspace(1.75, 9.1, 50)
    out["desc"] = {tr: spheroid_gamma_eff(1.0, ar, tr) / tr for tr in [0.1, 0.2, 0.3, 0.5]}
    out["desc_ar"] = ar
    out["desc_range"] = (min(v.min() for v in out["desc"].values()), max(v.max() for v in out["desc"].values()))
    print(f"gamma_eff/(t/r) over the cohort shape range: {out['desc_range'][0]:.2f} - {out['desc_range'][1]:.2f}")

    # validity of the thin-wall approximation: relative error grows like b*gamma
    out["thin_err"] = {}
    for g in [1e-3, 1e-2, 5e-2]:
        vw = ((1 + g) ** 3 - 1) * V0
        out["thin_err"][g] = np.max(np.abs(P_thin(Vq, V0, g, 1.0, a, b) / P_thick_sphere(Vq, V0, vw, a, b) - 1))
        print(f"thin-wall rel error, gamma={g:g}: {100*out['thin_err'][g]:.1f} %")

    # main table: fit (gamma, n) of the thin model to the exact thick sphere
    print("\n gamma_3D  Vw/V0  P(2V0)  | gamma_0D   n_0D   relL2 | n only:  n    relL2")
    rows = []
    for g in [0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60]:
        vw = ((1 + g) ** 3 - 1) * V0
        P = P_thick_sphere(V, V0, vw, a, b)
        gf, nf, r1 = fit_thin(V, V0, P, a, b)
        _, n2, r2 = fit_thin(V, V0, P, a, b, gamma_fixed=g)
        P2 = float(np.interp(2.0, V, P))
        rows.append((g, vw, P2, gf, nf, r1, n2, r2))
        print(f"   {g:4.2f}    {vw:4.2f}   {P2:5.3f}  |  {gf:5.3f}    {nf:5.3f}  {100*r1:4.1f}% |        {n2:5.3f}  {100*r2:4.1f}%")
    rows = np.array(rows)
    out["rows"] = rows
    out["gamma_fit"] = np.polyfit(rows[:, 0], rows[:, 3], 1)
    out["n_fit"] = np.polyfit(rows[:, 0], rows[:, 4], 1)
    print("gamma_0D ~ %.3f gamma_3D + %.3f" % tuple(out["gamma_fit"]))
    print("n_0D     ~ %.3f gamma_3D + %.3f" % tuple(out["n_fit"]))

    # material dependence of the fitted map
    print("\nmaterial dependence (gamma_3D = 0.4):")
    out["bdep"] = []
    vw = (1.4**3 - 1) * V0
    for bb in [4.0, 8.023, 12.0]:
        P = P_thick_sphere(V, V0, vw, a, bb)
        gf, nf, r1 = fit_thin(V, V0, P, a, bb)
        out["bdep"].append((bb, gf, nf, r1))
        print(f"   b = {bb:6.3f}: gamma_0D = {gf:.3f}, n_0D = {nf:.3f}, relL2 = {100*r1:.1f}%")

    # transmural load share
    print("\nload share at V = 2 V0, gamma = 0.4:")
    out["share"] = [(s, load_share(2.0, V0, vw, a, b, s)) for s in [0.1, 0.2, 0.3, 0.5]]
    for s, f in out["share"]:
        print(f"   inner {int(100*s):2d} % of the wall volume carries {100*f:.0f} % of P")

    # kappa sensitivity
    print("\nkappa sensitivity (gamma = 0.4, V = 2 V0):")
    out["kappa"] = [(k, P_kappa(np.array([2.0]), V0, vw, a, b, k)[0]) for k in [1 / 3, 0.38, 0.42, 0.46, 0.50]]
    for k, p in out["kappa"]:
        print(f"   kappa = {k:.3f}: P = {p:.3f} kPa")

    if tables_dir:
        write_tables(out, tables_dir)
    if figures_dir:
        write_figures(out, figures_dir)
    return out


# ----------------------------------------------------------------------------- LaTeX
def sci(x):
    """LaTeX math form of a small number, e.g. 6 x 10^-12."""
    e = int(np.floor(np.log10(x)))
    return rf"{x / 10**e:.0f}\times 10^{{{e}}}"


def write_tables(out, d):
    os.makedirs(d, exist_ok=True)

    def w(name, text):
        with open(os.path.join(d, name), "w") as f:
            f.write("% generated by scripts/thick_sphere_0d.py -- do not edit\n" + text)

    body = "".join(
        f"{g:.2f} & {vw:.2f} & {P2:.2f} & {gf:.3f} & {nf:.3f} & {100*r1:.1f} & {n2:.3f} & {100*r2:.1f} \\\\\n"
        for g, vw, P2, gf, nf, r1, n2, r2 in out["rows"]
    )
    w("thick_vs_thin.tex",
      "\\begin{tabular}{cccccccc}\n\\toprule\n"
      "$\\gamma_{3\\mathrm{D}}$ & $V_w/V_0$ & $P(2V_0)$ [kPa] & $\\gamma_{0\\mathrm{D}}$ & $n_{0\\mathrm{D}}$ & "
      "err.\\ [\\%] & $n$ ($\\gamma$ fixed) & err.\\ [\\%] \\\\\n\\midrule\n" + body + "\\bottomrule\n\\end{tabular}\n")

    body = "".join(f"{bb:g} & {gf:.3f} & {nf:.3f} & {100*r1:.1f} \\\\\n" for bb, gf, nf, r1 in out["bdep"])
    w("material_dependence.tex",
      "\\begin{tabular}{cccc}\n\\toprule\n$b$ & $\\gamma_{0\\mathrm{D}}$ & $n_{0\\mathrm{D}}$ & err.\\ [\\%] \\\\\n"
      "\\midrule\n" + body + "\\bottomrule\n\\end{tabular}\n")

    body = "".join(f"{k:.3f} & {p:.3f} \\\\\n" for k, p in out["kappa"])
    w("kappa_sensitivity.tex",
      "\\begin{tabular}{cc}\n\\toprule\n$\\kappa$ & $P(2V_0)$ [kPa] \\\\\n\\midrule\n" + body +
      "\\bottomrule\n\\end{tabular}\n")

    body = "".join(f"{100*s:.0f} & {100*f:.0f} \\\\\n" for s, f in out["share"])
    w("load_share.tex",
      "\\begin{tabular}{cc}\n\\toprule\ninner wall volume [\\%] & share of $P$ [\\%] \\\\\n\\midrule\n" + body +
      "\\bottomrule\n\\end{tabular}\n")

    te = out["thin_err"]
    nums = (
        f"\\newcommand{{\\numGammaSlope}}{{{out['gamma_fit'][0]:.2f}}}\n"
        f"\\newcommand{{\\numGammaIcpt}}{{{out['gamma_fit'][1]:.3f}}}\n"
        f"\\newcommand{{\\numNmin}}{{{out['rows'][:,4].min():.2f}}}\n"
        f"\\newcommand{{\\numNmax}}{{{out['rows'][:,4].max():.2f}}}\n"
        f"\\newcommand{{\\numFitErrMax}}{{{100*out['rows'][:,5].max():.1f}}}\n"
        f"\\newcommand{{\\numThinErrA}}{{{100*te[1e-3]:.1f}}}\n"
        f"\\newcommand{{\\numThinErrB}}{{{100*te[1e-2]:.0f}}}\n"
        f"\\newcommand{{\\numThinErrC}}{{{100*te[5e-2]:.0f}}}\n"
        f"\\newcommand{{\\numGLthree}}{{{100*out['gl3']:.1f}}}\n"
        f"\\newcommand{{\\numGLfive}}{{{100*out['gl5']:.3f}}}\n"
        f"\\newcommand{{\\numShareTwenty}}{{{100*out['share'][1][1]:.0f}}}\n"
        f"\\newcommand{{\\numKappaDrop}}{{{100*(1-out['kappa'][1][1]/out['kappa'][0][1]):.0f}}}\n"
        f"\\newcommand{{\\numOdeSphere}}{{{sci(out['ode_sphere'])}}}\n"
        f"\\newcommand{{\\numOdeCyl}}{{{sci(out['ode_cyl'])}}}\n"
        f"\\newcommand{{\\numDescMin}}{{{out['desc_range'][0]:.2f}}}\n"
        f"\\newcommand{{\\numDescMax}}{{{out['desc_range'][1]:.2f}}}\n"
        f"\\newcommand{{\\numAHO}}{{{A_HO:g}}}\n"
        f"\\newcommand{{\\numBHO}}{{{B_HO:g}}}\n"
    )
    w("numbers.tex", nums)
    print(f"\nwrote LaTeX tables to {d}/")


# ----------------------------------------------------------------------------- figures
# Colors: validated reference palette (light surface). Categorical slots in fixed
# order (blue, orange, aqua); ordered series use the single-hue blue ramp.
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
RAMP3 = ["#6da7ec", "#2a78d6", "#104281"]
RAMP4 = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
RAMP5 = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]


def _style(plt):
    plt.rcParams.update({
        "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "legend.fontsize": 7.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "lines.linewidth": 1.4, "lines.markersize": 4.5, "legend.frameon": False,
        "text.color": INK, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def _ref(ax, y=None, x=None, label=None, where=(0.02, 0.0)):
    """Hairline reference (identity, n = 1, ...) in muted ink, with an optional label."""
    if y is not None:
        ax.axhline(y, color=AXIS, lw=0.9, zorder=1)
    if x is not None:
        ax.axvline(x, color=AXIS, lw=0.9, zorder=1)
    if label:
        ax.annotate(label, where, xycoords="axes fraction", color=MUTED, fontsize=7.5, va="bottom")


def write_figures(out, d):
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")   # reproducible PDF metadata
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    os.makedirs(d, exist_ok=True)
    a, b, V0 = A_HO, B_HO, 1.0
    V = np.linspace(1.0, 2.2, 120)
    rows = out["rows"]

    # --- 1. thick vs thin: PV curves + the two parameter maps -------------------------
    fig, ax = plt.subplots(1, 3, figsize=(6.5, 2.25), constrained_layout=True)
    pick, nudge = [0.10, 0.30, 0.60], [0, -4, 5]      # label offsets [pt]: the 0.3 and 0.6 curves end together
    for g, c, dy in zip(pick, RAMP3, nudge):
        row = rows[np.isclose(rows[:, 0], g)][0]
        vw = ((1 + g) ** 3 - 1) * V0
        Pe = P_thick_sphere(V, V0, vw, a, b)
        ax[0].plot(V, Pe, color=c)
        ax[0].plot(V, P_thin(V, V0, row[3], row[4], a, b), color=c, ls=(0, (3, 2)), lw=1.1)
        ax[0].annotate(rf"$\gamma_{{3\mathrm{{D}}}}={g:.1f}$", (V[-1], Pe[-1]), xytext=(3, dy),
                       textcoords="offset points", color=INK2, fontsize=7.5, va="center")
    ax[0].plot([], [], color=INK2, label="exact thick sphere")
    ax[0].plot([], [], color=INK2, ls=(0, (3, 2)), lw=1.1, label=r"thin fit $(\gamma, n)$")
    ax[0].legend(loc="center left", bbox_to_anchor=(0.0, 0.6))
    ax[0].set(xlabel=r"$V/V_0$", ylabel=r"$P$ [kPa]", xlim=(1, 2.45), title="(a) pressure–volume curves")
    ax[0].set_xticks([1.0, 1.4, 1.8, 2.2])

    gmax = 0.65
    ax[1].plot([0, gmax], [0, gmax], color=AXIS, lw=0.9, zorder=1)
    ax[1].annotate("1:1", (0.56, 0.58), color=MUTED, fontsize=7.5)
    sl, ic = out["gamma_fit"]
    ax[1].plot([0, gmax], [ic, ic + sl * gmax], color=BLUE, lw=1.1, zorder=2)
    ax[1].plot(rows[:, 0], rows[:, 3], "o", color=BLUE, mec="white", mew=0.8, zorder=3)
    ax[1].annotate(rf"$\gamma_{{0\mathrm{{D}}}} \approx {sl:.2f}\,\gamma_{{3\mathrm{{D}}}} + {ic:.2f}$",
                   (0.32, 0.26), color=INK2, fontsize=7.5)
    ax[1].set(xlabel=r"$\gamma_{3\mathrm{D}}$ (true)", ylabel=r"$\gamma_{0\mathrm{D}}$ (fitted)",
              xlim=(0, gmax), ylim=(0, gmax), title="(b) thickness map")
    ax[1].set_aspect("equal")

    _ref(ax[2], y=1.0)
    ax[2].annotate(r"$n = 1$ (sphere)", (0.02, 1.005), color=MUTED, fontsize=7.5, va="bottom")
    ax[2].plot(rows[:, 0], rows[:, 4], "o-", color=BLUE, mec="white", mew=0.8, label=r"$\gamma$ and $n$ free")
    ax[2].plot(rows[:, 0], rows[:, 6], "s-", color=ORANGE, mec="white", mew=0.8, label=r"$n$ only, $\gamma$ true")
    ax[2].legend(loc="upper left")
    ax[2].set(xlabel=r"$\gamma_{3\mathrm{D}}$ (true)", ylabel=r"$n_{0\mathrm{D}}$ (fitted)",
              xlim=(0, gmax), ylim=(0.95, 1.4), title="(c) exponent")
    fig.savefig(os.path.join(d, "fig_thick_vs_thin.pdf"))
    plt.close(fig)

    # --- 2. validity of the thin-wall model: relative error vs gamma ------------------
    fig, ax = plt.subplots(figsize=(3.3, 2.3), constrained_layout=True)
    gam = np.logspace(-3, np.log10(0.6), 40)
    Vq = V[V > 1.04]
    for bb, c in zip([4.0, B_HO, 12.0], RAMP3):
        err = []
        for g in gam:
            vw = ((1 + g) ** 3 - 1) * V0
            err.append(np.max(np.abs(P_thin(Vq, V0, g, 1.0, a, bb) / P_thick_sphere(Vq, V0, vw, a, bb) - 1)))
        ax.loglog(gam, np.array(err) * 100, color=c, label=rf"$b = {bb:g}$")
    ax.loglog([1e-3, 1e-1], [0.3, 30], color=AXIS, lw=0.9)
    ax.annotate(r"$\propto \gamma$", (1.1e-1, 30), color=MUTED, fontsize=7.5, va="center")
    ax.axvspan(0.3, 0.5, color=GRID, alpha=0.6, lw=0)
    ax.annotate("LV range", (0.39, 0.4), color=MUTED, fontsize=7, ha="center")
    ax.legend(loc="upper left")
    ax.set(xlabel=r"$\gamma = t_0/R_0$", ylabel="relative error of thin-wall model [%]",
           xlim=(1e-3, 0.7), ylim=(0.3, 300))
    fig.savefig(os.path.join(d, "fig_thin_wall_error.pdf"))
    plt.close(fig)

    # --- 3. material dependence of the fitted map ------------------------------------
    g_true = 0.4
    vw = ((1 + g_true) ** 3 - 1) * V0
    bs = np.linspace(2, 14, 13)
    fits = np.array([fit_thin(V, V0, P_thick_sphere(V, V0, vw, a, bb), a, bb)[:2] for bb in bs])
    tab = np.array([(bb, gf, nf) for bb, gf, nf, _ in out["bdep"]])
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.2), constrained_layout=True)
    _ref(ax[0], y=g_true)
    ax[0].annotate(r"true $\gamma_{3\mathrm{D}} = 0.4$", (2.2, g_true + 0.008), color=MUTED, fontsize=7.5, va="bottom")
    ax[0].plot(bs, fits[:, 0], color=BLUE)
    ax[0].plot(tab[:, 0], tab[:, 1], "o", color=BLUE, mec="white", mew=0.8, zorder=3)
    ax[0].set(xlabel=r"$b$", ylabel=r"$\gamma_{0\mathrm{D}}$ (fitted)", xlim=(2, 14), ylim=(0, 0.45),
              title=r"(a) fitted thickness ratio")
    _ref(ax[1], y=1.0)
    ax[1].annotate(r"$n = 1$ (sphere)", (2.2, 1.003), color=MUTED, fontsize=7.5, va="bottom")
    ax[1].plot(bs, fits[:, 1], color=BLUE)
    ax[1].plot(tab[:, 0], tab[:, 2], "o", color=BLUE, mec="white", mew=0.8, zorder=3)
    ax[1].set(xlabel=r"$b$", ylabel=r"$n_{0\mathrm{D}}$ (fitted)", xlim=(2, 14), ylim=(0.95, 1.4),
              title="(b) fitted exponent")
    fig.savefig(os.path.join(d, "fig_material_dependence.pdf"))
    plt.close(fig)

    # --- 4. transmural load share ----------------------------------------------------
    ss = np.linspace(0, 1, 101)
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.3), constrained_layout=True)
    for k in range(2):
        ax[k].plot([0, 100], [0, 100], color=AXIS, lw=0.9, zorder=1)
        ax[k].annotate("uniform load", (62, 55), color=MUTED, fontsize=7.5, rotation=38, ha="center", va="center")
        ax[k].set(xlabel="inner fraction of wall volume [%]", ylabel="share of $P$ carried [%]",
                  xlim=(0, 100), ylim=(0, 100))
    for bb, c in zip([4.0, B_HO, 12.0], RAMP3):
        ax[0].plot(ss * 100, [load_share(2.0, V0, vw, a, bb, s) * 100 for s in ss], color=c, label=rf"$b = {bb:g}$")
    ax[0].plot([s * 100 for s, _ in out["share"]], [f * 100 for _, f in out["share"]], "o", color=RAMP3[1],
               mec="white", mew=0.8, zorder=3)
    ax[0].legend(loc="lower right")
    ax[0].set_title(r"(a) $V = 2V_0$, $\gamma = 0.4$")
    for vr, c in zip([1.2, 1.5, 2.0, 2.5], RAMP4):
        ax[1].plot(ss * 100, [load_share(vr, V0, vw, a, b, s) * 100 for s in ss], color=c, label=rf"$V/V_0 = {vr}$")
    ax[1].legend(loc="lower right")
    ax[1].set_title(rf"(b) $b = {B_HO:g}$, $\gamma = 0.4$")
    fig.savefig(os.path.join(d, "fig_load_share.pdf"))
    plt.close(fig)

    # --- 5. kappa family -------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.3), constrained_layout=True)
    kap_tab = [k for k, _ in out["kappa"]]
    for k, c in zip(kap_tab, RAMP5):
        lab = r"$\kappa = 1/3$ (sphere)" if abs(k - 1 / 3) < 1e-6 else (r"$\kappa = 1/2$ (cylinder)" if k == 0.5 else rf"$\kappa = {k:.2f}$")
        ax[0].plot(V, P_kappa(V, V0, vw, a, b, k), color=c, label=lab)
    ax[0].legend(loc="upper left")
    ax[0].set(xlabel=r"$V/V_0$", ylabel=r"$P$ [kPa]", xlim=(1, 2.2), title=r"(a) $\gamma = 0.4$")
    kk = np.linspace(1 / 3, 0.5, 60)
    ratio = P_kappa(np.array([2.0]), V0, vw, a, b, 1 / 3)[0]
    ax[1].plot(kk, [P_kappa(np.array([2.0]), V0, vw, a, b, k)[0] / ratio for k in kk], color=BLUE)
    ax[1].plot(kap_tab, [p / ratio for _, p in out["kappa"]], "o", color=BLUE, mec="white", mew=0.8, zorder=3)
    r = 2.0
    kstar = np.log(2 * r**4 / (r**2 + 1)) / (6 * np.log(r))
    _ref(ax[1], x=kstar)
    ax[1].annotate(r"$\kappa^\ast$ (min. $I_1$)", (kstar + 0.004, 0.95), color=MUTED, fontsize=7.5, va="top")
    ax[1].set(xlabel=r"$\kappa$", ylabel=r"$P(2V_0)\,/\,P_{\mathrm{sphere}}(2V_0)$", xlim=(1 / 3, 0.5), ylim=(0.4, 1.02),
              title=r"(b) relative stiffness at $V = 2V_0$")
    ax[1].set_xticks([1 / 3, 0.38, 0.42, 0.46, 0.5])
    ax[1].set_xticklabels(["1/3", "0.38", "0.42", "0.46", "1/2"])
    fig.savefig(os.path.join(d, "fig_kappa.pdf"))
    plt.close(fig)

    # --- 6. descriptor map: gamma_eff / (t/r) for truncated spheroids ------------------
    fig, ax = plt.subplots(figsize=(3.3, 2.3), constrained_layout=True)
    for (tr, vals), c in zip(out["desc"].items(), RAMP4):
        ax.plot(out["desc_ar"], vals, color=c, label=rf"$t/r = {tr}$")
    ax.axhline(1.0, color=AXIS, lw=0.9)
    ax.annotate("sphere", (1.8, 1.005), color=MUTED, fontsize=7.5, va="bottom")
    ax.legend(loc="lower left")
    ax.set(xlabel=r"aspect ratio $c/r$", ylabel=r"$\gamma_{\mathrm{eff}}\,/\,(t/r)$", xlim=(1.75, 9.1), ylim=(0.6, 1.05))
    fig.savefig(os.path.join(d, "fig_gamma_eff.pdf"))
    plt.close(fig)
    print(f"wrote figures to {d}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", metavar="DIR", help="write LaTeX tables and numbers.tex into DIR")
    ap.add_argument("--figures", metavar="DIR", help="write the figures (PDF) into DIR; needs matplotlib")
    args = ap.parse_args()
    run(args.tables, args.figures)
