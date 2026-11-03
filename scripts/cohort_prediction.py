#!/usr/bin/env python3
"""
What thick-wall physics alone predicts for the synthetic 3D cohort of the 3D-0D comparison
(Correlations0D3D_1103): the (gamma, n) values the current thin-walled model would return if
every 3D ventricle behaved like the exact thick-walled sphere built from its own volumes.

Cohort definition (from the slides):
    endocardial radius R = 2.64 +/- 0.34 cm, height H = 8.11 +/- 1.08 cm, thickness T = 0.53 +/- 0.17 cm
    material: mean isotropic HO term of Nikou et al. 2016, a = 1.472 kPa, b = 33.39
    loading: haversine pressure to P_max = 50 mmHg (quasi-static: only the P-V relation matters)
Geometry assumption (to be replaced by the mesh volumes): cavity = half prolate spheroid with
equatorial radius R and polar semi-axis H cut at the equator, epicardium = spheroid with
semi-axes R + T and H + T, so V0 = 2/3 pi R^2 H and Vw = 2/3 pi [(R+T)^2 (H+T) - R^2 H].

For each geometry the exact thick sphere (closure 1) is inflated to P_max, the thin (gamma, n)
model is fitted to that curve with the same a, b, and the result is compared with the 3D
descriptors gamma_3D = T/R and gamma_eff = (1 + Vw/V0)^(1/3) - 1.

Usage:  python3 scripts/cohort_prediction.py [--tables DIR] [--figures DIR]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from thick_sphere_0d import P_thick_sphere, P_thin, lm_fit   # noqa: E402

MMHG = 0.133322
A_COH, B_COH = 1.472, 33.39            # kPa, -  (Nikou 2016 mean isotropic HO term, as used in the cohort)
PMAX = 50.0 * MMHG                     # kPa
R0, dR = 2.64, 0.34                    # cm
H0, dH = 8.11, 1.08
T0, dT = 0.53, 0.17


def volumes(R, H, T):
    V0 = 2 / 3 * np.pi * R**2 * H
    Vw = 2 / 3 * np.pi * ((R + T) ** 2 * (H + T) - R**2 * H)
    return V0, Vw


def inflate(V0, Vw, a, b, Pmax, npts=60):
    """Exact thick sphere up to Pmax: returns V (array) and P [kPa]."""
    lo, hi = V0 * 1.0001, V0 * 4.0
    for _ in range(80):                                   # bisection on V for P(V) = Pmax
        mid = 0.5 * (lo + hi)
        if P_thick_sphere(np.array([mid]), V0, Vw, a, b)[0] < Pmax:
            lo = mid
        else:
            hi = mid
    V = np.linspace(V0, lo, npts)
    return V, P_thick_sphere(V, V0, Vw, a, b)


def fit_thin(V, P, V0, a, b):
    (g, n), _ = lm_fit(lambda x: (P_thin(V, V0, x[0], x[1], a, b) - P) / P.max(), [0.1, 1.0])
    rel = np.linalg.norm(P_thin(V, V0, g, n, a, b) - P) / np.linalg.norm(P)
    return g, n, rel


def run(tables_dir=None, figures_dir=None, nsample=120, seed=3):
    rng = np.random.default_rng(seed)
    # uniform box over the stated +/- ranges (the slides' LHS bounds are read as mean +/- half-range)
    R = rng.uniform(R0 - dR, R0 + dR, nsample)
    H = rng.uniform(H0 - dH, H0 + dH, nsample)
    T = rng.uniform(T0 - dT, T0 + dT, nsample)
    rows = []
    for Ri, Hi, Ti in zip(R, H, T):
        V0, Vw = volumes(Ri, Hi, Ti)
        V, P = inflate(V0, Vw, A_COH, B_COH, PMAX)
        g, n, rel = fit_thin(V, P, V0, A_COH, B_COH)
        g3, geff = Ti / Ri, (1 + Vw / V0) ** (1 / 3) - 1
        rows.append((Ri, Hi, Ti, V0, Vw, g3, geff, V[-1] / V0, g, n, rel))
    rows = np.array(rows)
    g3, geff, vmax, g0, n0, rel = rows[:, 5], rows[:, 6], rows[:, 7], rows[:, 8], rows[:, 9], rows[:, 10]
    fit_g3 = np.polyfit(g3, g0, 1)
    fit_geff = np.polyfit(geff, g0, 1)
    fit_n = np.polyfit(g3, n0, 1)
    rho = lambda x, y: np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1]   # Spearman
    print(f"cohort box: R [{R0-dR:.2f}, {R0+dR:.2f}] cm, H [{H0-dH:.2f}, {H0+dH:.2f}] cm, T [{T0-dT:.2f}, {T0+dT:.2f}] cm")
    print(f"descriptors: gamma_3D = T/R in [{g3.min():.3f}, {g3.max():.3f}], gamma_eff in [{geff.min():.3f}, {geff.max():.3f}], "
          f"gamma_eff/gamma_3D in [{(geff/g3).min():.2f}, {(geff/g3).max():.2f}]")
    print(f"V0 in [{rows[:,3].min():.0f}, {rows[:,3].max():.0f}] mL, Vw/V0 in [{(rows[:,4]/rows[:,3]).min():.2f}, {(rows[:,4]/rows[:,3]).max():.2f}]")
    print(f"V/V0 at 50 mmHg: [{vmax.min():.3f}, {vmax.max():.3f}]  (endocardial stretch up to {vmax.max()**(1/3):.3f})")
    print(f"thin (gamma, n) fitted to the exact thick sphere, same a, b: gamma_0D in [{g0.min():.3f}, {g0.max():.3f}], "
          f"n in [{n0.min():.2f}, {n0.max():.2f}], PV misfit {100*rel.max():.1f} % max")
    print(f"predicted map: gamma_0D = {fit_g3[0]:.2f} gamma_3D + {fit_g3[1]:.3f}  (Spearman {rho(g3, g0):.2f});  "
          f"gamma_0D = {fit_geff[0]:.2f} gamma_eff + {fit_geff[1]:.3f} (Spearman {rho(geff, g0):.2f});  "
          f"n = {fit_n[0]:.2f} gamma_3D + {fit_n[1]:.2f} (Spearman {rho(g3, n0):.2f})")
    # thin-wall error at the cohort's material
    V0, Vw = volumes(R0, H0, T0)
    V, P = inflate(V0, Vw, A_COH, B_COH, PMAX)
    gm = (1 + Vw / V0) ** (1 / 3) - 1
    err_thin = np.max(np.abs(P_thin(V[1:], V0, gm, 1.0, A_COH, B_COH) / P[1:] - 1))
    print(f"thin-wall model with the true gamma_eff = {gm:.3f} and n = 1 at the cohort centre: relative error up to {100*err_thin:.0f} %")
    out = dict(rows=rows, fit_g3=fit_g3, fit_geff=fit_geff, fit_n=fit_n, rho=(rho(g3, g0), rho(geff, g0), rho(g3, n0)),
               err_thin=err_thin, gm=gm)

    if tables_dir:
        os.makedirs(tables_dir, exist_ok=True)
        with open(os.path.join(tables_dir, "cohort_numbers.tex"), "w") as f:
            f.write("% generated by scripts/cohort_prediction.py -- do not edit\n")
            f.write(f"\\newcommand{{\\numCohA}}{{{A_COH:g}}}\n\\newcommand{{\\numCohB}}{{{B_COH:g}}}\n")
            f.write(f"\\newcommand{{\\numCohGthreeMin}}{{{g3.min():.2f}}}\n\\newcommand{{\\numCohGthreeMax}}{{{g3.max():.2f}}}\n")
            f.write(f"\\newcommand{{\\numCohGeffMin}}{{{geff.min():.2f}}}\n\\newcommand{{\\numCohGeffMax}}{{{geff.max():.2f}}}\n")
            f.write(f"\\newcommand{{\\numCohRatioMin}}{{{(geff/g3).min():.2f}}}\n\\newcommand{{\\numCohRatioMax}}{{{(geff/g3).max():.2f}}}\n")
            f.write(f"\\newcommand{{\\numCohVmaxMin}}{{{vmax.min():.2f}}}\n\\newcommand{{\\numCohVmaxMax}}{{{vmax.max():.2f}}}\n")
            f.write(f"\\newcommand{{\\numCohGzeroMin}}{{{g0.min():.3f}}}\n\\newcommand{{\\numCohGzeroMax}}{{{g0.max():.3f}}}\n")
            f.write(f"\\newcommand{{\\numCohNMin}}{{{n0.min():.2f}}}\n\\newcommand{{\\numCohNMax}}{{{n0.max():.2f}}}\n")
            f.write(f"\\newcommand{{\\numCohSlope}}{{{fit_g3[0]:.2f}}}\n\\newcommand{{\\numCohIcpt}}{{{fit_g3[1]:.3f}}}\n")
            f.write(f"\\newcommand{{\\numCohSlopeEff}}{{{fit_geff[0]:.2f}}}\n\\newcommand{{\\numCohIcptEff}}{{{fit_geff[1]:.3f}}}\n")
            f.write(f"\\newcommand{{\\numCohRhoG}}{{{rho(g3, g0):.2f}}}\n\\newcommand{{\\numCohRhoGeff}}{{{rho(geff, g0):.2f}}}\n\\newcommand{{\\numCohRhoN}}{{{rho(g3, n0):.2f}}}\n")
            f.write(f"\\newcommand{{\\numCohMisfit}}{{{100*rel.max():.1f}}}\n\\newcommand{{\\numCohThinErr}}{{{100*err_thin:.0f}}}\n")
            f.write(f"\\newcommand{{\\numCohVwRatioMin}}{{{(rows[:,4]/rows[:,3]).min():.2f}}}\n\\newcommand{{\\numCohVwRatioMax}}{{{(rows[:,4]/rows[:,3]).max():.2f}}}\n")
        print(f"wrote {tables_dir}/cohort_numbers.tex")

    if figures_dir:
        os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from thick_sphere_0d import _style, BLUE, ORANGE, INK2, MUTED, AXIS
        _style(plt)
        os.makedirs(figures_dir, exist_ok=True)
        fig, ax = plt.subplots(1, 3, figsize=(6.5, 2.3), constrained_layout=True)
        lim = 0.36
        ax[0].plot([0, lim], [0, lim], color=AXIS, lw=0.9)
        ax[0].annotate("1:1", (0.30, 0.315), color=MUTED, fontsize=7.5)
        ax[0].plot(g3, g0, "o", color=BLUE, ms=3, mec="none", alpha=0.8, label=r"vs $\gamma_{3\mathrm{D}} = T/R$")
        ax[0].plot(geff, g0, "s", color=ORANGE, ms=3, mec="none", alpha=0.8, label=r"vs $\gamma_{\mathrm{eff}}$")
        xx = np.array([0, lim])
        ax[0].plot(xx, np.polyval(fit_g3, xx), color=BLUE, lw=1.0)
        ax[0].plot(xx, np.polyval(fit_geff, xx), color=ORANGE, lw=1.0)
        ax[0].legend(loc="upper left", fontsize=6.8)
        ax[0].set(xlabel=r"3D descriptor", ylabel=r"predicted $\gamma_{0\mathrm{D}}$", xlim=(0, lim), ylim=(0, lim),
                  title="(a) thickness map, thick-wall only")
        ax[0].set_aspect("equal")
        ax[1].plot(g3, n0, "o", color=BLUE, ms=3, mec="none", alpha=0.8)
        ax[1].plot(xx, np.polyval(fit_n, xx), color=BLUE, lw=1.0)
        ax[1].axhline(1.0, color=AXIS, lw=0.9)
        ax[1].annotate(r"$n = 1$", (0.02, 1.005), color=MUTED, fontsize=7.5, va="bottom")
        ax[1].set(xlabel=r"$\gamma_{3\mathrm{D}} = T/R$", ylabel=r"predicted $n_{0\mathrm{D}}$", xlim=(0, lim),
                  title="(b) exponent, thick-wall only")
        ax[2].plot(rows[:, 1] / rows[:, 0], geff / g3, "o", color=BLUE, ms=3, mec="none", alpha=0.8)
        ax[2].set(xlabel=r"aspect ratio $H/R$", ylabel=r"$\gamma_{\mathrm{eff}}\,/\,(T/R)$", title="(c) descriptor ratio")
        fig.savefig(os.path.join(figures_dir, "fig_cohort_prediction.pdf"))
        plt.close(fig)
        print(f"wrote {figures_dir}/fig_cohort_prediction.pdf")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", metavar="DIR")
    ap.add_argument("--figures", metavar="DIR")
    args = ap.parse_args()
    run(args.tables, args.figures)
