"""Every figure of the manuscript from the raw simulation data in results/.

    python plots/make_figures.py            # all figures -> manuscript/figures/
    python plots/make_figures.py tier1      # one group

Each figure has its own function fig_<name>(); the functions read only files
under results/ and write manuscript/figures/<name>.pdf, so the manuscript can
be rebuilt from the published raw data alone. Sizes: one column 89 mm
(3.5 in), full width 183 mm (7.2 in); text 9/8/7 pt (titles and labels,
legends and annotations, ticks).
"""
import argparse
import csv
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "manuscript", "figures")
MMHG = 133.322387415
COL, FULL = 3.5, 7.2

# one colour and line style per model across all figures: spheres warm,
# cylinders blue, the phenomenological model grey; dashed membranes (T0),
# dash-dot one-point rules (T1), solid integrated walls (T2)
MODEL_STYLE = {
    "3D": dict(color="black", ls="-", lw=1.6, label="3D finite elements"),
    "thin_sphere": dict(color="#E69F00", ls="--", lw=1.2, label="thin sphere"),
    "one_fiber": dict(color="#CC79A7", ls="-.", lw=1.2, label="one-fiber"),
    "circadapt": dict(color="#882255", ls="-.", lw=1.2, label="CircAdapt sphere"),
    "thick_sphere": dict(color="#D55E00", ls="-", lw=1.2, label="thick sphere"),
    "thin_cylinder": dict(color="#56B4E9", ls="--", lw=1.2, label="thin cylinder"),
    "thick_cylinder": dict(color="#0072B2", ls="-", lw=1.2, label="thick cylinder"),
    "klotz": dict(color="#999999", ls=":", lw=1.2, label="single-beat EDPVR"),
    "edpvr": dict(color="#999999", ls=":", lw=1.2, label="exponential EDPVR"),
}
ROM_ORDER = ["thin_sphere", "one_fiber", "circadapt", "thick_sphere", "thin_cylinder",
             "thick_cylinder"]


def style():
    """Typography and frames of all figures (plain matplotlib)."""
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titlelocation": "left", "axes.titleweight": "normal",
        "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.linewidth": 0.8, "lines.solid_capstyle": "round",
    })


def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10, fontweight="bold",
            va="bottom", ha="left")


def read_pv(case_dir):
    with open(os.path.join(case_dir, "pv.csv")) as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(case_dir, "meta.json")) as f:
        meta = json.load(f)
    return meta, {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def save(fig, name):
    os.makedirs(FIGURES, exist_ok=True)
    path = os.path.join(FIGURES, name + ".pdf")
    fig.savefig(path)
    return path


# --- tier 1 -----------------------------------------------------------------

def fig_land_p2():
    """Land et al. (2015) problem 2: 3D pressure-volume curve (finest mesh)
    and the uncalibrated reduced-order models on the same geometry and wall;
    right: cavity volume at 10 kPa relative to 3D."""
    cases = sorted(glob.glob(os.path.join(RESULTS, "3d", "t1_land_p2_h*")))
    if not cases:
        return None
    finest = min(cases, key=lambda d: read_pv(d)[0]["spec"]["h"])
    meta, c = read_pv(finest)
    V0 = meta["V0"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL - 0.35, 3.0), gridspec_kw=dict(width_ratios=[1.35, 1]))
    for m in ROM_ORDER:
        p = os.path.join(RESULTS, "tier1", f"land_p2_rom_{m}.csv")
        V, P = np.loadtxt(p, delimiter=",", skiprows=1, unpack=True)
        keep = P <= 1.02 * meta["spec"]["P_max"]
        s = MODEL_STYLE[m]
        a.plot(V[keep] / V0, P[keep] / 1e3, color=s["color"], ls=s["ls"], lw=s["lw"], label=s["label"])
    s = MODEL_STYLE["3D"]
    a.plot(c["V"] / V0, c["P"] / 1e3, color=s["color"], ls="-", lw=s["lw"], marker="o", ms=2.5,
           label=s["label"], zorder=5)
    a.set_xlabel("cavity volume / unloaded volume")
    a.set_ylabel("cavity pressure (kPa)")
    a.set_title("Thin walls too stiff, thick walls too soft")
    a.margins(x=0.02, y=0.04)
    panel_letter(a, "a", dx=-0.12)
    # volume at 10 kPa relative to the converged 3D value
    with open(os.path.join(RESULTS, "tier1", "land_p2.csv")) as f:
        rows = list(csv.DictReader(f))
    v3 = [float(r["V_10kPa_mL"]) for r in rows if r["model"] == "3D" and r["case"] == os.path.basename(finest)][0]
    err = {r["model"]: 100.0 * (float(r["V_10kPa_mL"]) / v3 - 1.0) for r in rows if r["model"] != "3D"}
    y = np.arange(len(ROM_ORDER))[::-1]
    for yi, m in zip(y, ROM_ORDER):
        s = MODEL_STYLE[m]
        b.plot([0, err[m]], [yi, yi], color="0.75", lw=1.0, zorder=1)
        b.plot(err[m], yi, "o", color=s["color"], ms=5, zorder=2)
        b.text(err[m] + (3.0 if err[m] >= 0 else -3.0), yi, f"{err[m]:+.0f}%".replace("-", "\u2212"),
               va="center", ha="left" if err[m] >= 0 else "right", fontsize=8)
    b.axvline(0.0, color="black", lw=0.8)
    b.set_yticks(y)
    b.set_yticklabels([MODEL_STYLE[m]["label"] for m in ROM_ORDER])
    b.set_xlabel("volume error at 10 kPa (%)")
    b.set_title("Every reduced model misses by 10 to 31%")
    lim = max(abs(v) for v in err.values()) * 1.35
    b.set_xlim(-lim, lim)
    b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)
    panel_letter(b, "b", dx=-0.5)
    handles, labels = a.get_legend_handles_labels()
    order = [labels.index(MODEL_STYLE["3D"]["label"])] + [i for i, l in enumerate(labels)
                                                         if l != MODEL_STYLE["3D"]["label"]]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center",
               ncol=4, handlelength=2.4, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    return fig, save(fig, "land_p2")


def fig_sphere_verification():
    """Tier 1: 3D sphere octants against the exact thick sphere. a, P-V for
    three wall ratios; b, pressure error along the inflation for four mesh
    sizes and two step counts at Vw/V0 = 2; c, error at 30 mmHg against the
    mesh size."""
    path = os.path.join(RESULTS, "tier1", "sphere_errors.csv")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("x", "h_mm", "n_steps", "P_mmHg", "V_over_V0", "err_P", "wall_drift"):
            r[k] = float(r[k])
    import sys
    sys.path.insert(0, ROOT)
    from rom.exact import thick_sphere_pressure
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(FULL - 0.3, 2.5),
                                  gridspec_kw=dict(width_ratios=[1.1, 1.1, 0.9]))
    # a: P-V of the three wall ratios (3D at h = 2 mm, 80 steps; exact line)
    greys = {1.0: "#9ecae1", 2.0: "#4292c6", 4.0: "#08306b"}
    for x in sorted({r["x"] for r in rows}):
        sel = [r for r in rows if r["x"] == x and r["h_mm"] == 2.0 and r["n_steps"] == 80]
        if not sel:
            continue
        mat = {"a": float(sel[0]["a"]), "b": float(sel[0]["b"])}
        v = np.linspace(1.0, max(r["V_over_V0"] for r in sel) * 1.01, 200)
        pe = [thick_sphere_pressure(vi, 1.0, x, mat) / MMHG for vi in v]
        a.plot(v, pe, color=greys.get(x, "0.4"), lw=1.2, zorder=1)
        a.plot([r["V_over_V0"] for r in sel[1::4]], [r["P_mmHg"] for r in sel[1::4]], "o", ms=3,
               mfc="white", mec=greys.get(x, "0.4"), mew=1.0, zorder=2)
        a.text(v[-1] + 0.03, pe[-1], f"$V_w/V_0 = {x:g}$", va="center", fontsize=8,
               color=greys.get(x, "0.4"))
    a.plot([], [], "-", color="0.4", lw=1.2, label="exact thick sphere")
    a.plot([], [], "o", ms=3, mfc="white", mec="0.4", label="3D finite elements")
    a.legend(loc="upper left")
    a.set_xlabel("cavity volume / unloaded volume")
    a.set_ylabel("cavity pressure (mmHg)")
    a.set_title("3D on the exact curves")
    a.set_xlim(right=a.get_xlim()[1] + 0.5)
    panel_letter(a, "a", dx=-0.22)
    # b: error along the inflation at Vw/V0 = 2
    hs = sorted({r["h_mm"] for r in rows if r["x"] == 2.0}, reverse=True)
    blues = plt.cm.Blues(np.linspace(0.45, 0.95, len(hs)))
    for h, col in zip(hs, blues):
        for n, ls in ((80, "-"), (160, "--")):
            sel = [r for r in rows if r["x"] == 2.0 and r["h_mm"] == h and r["n_steps"] == n]
            if sel:
                b.plot([r["P_mmHg"] for r in sel], [100 * r["err_P"] for r in sel], ls, color=col,
                       lw=1.2, label=f"{h:g} mm" + ("" if n == 80 else ", 160 steps"))
    b.axhline(0.0, color="black", lw=0.6)
    b.set_xlabel("cavity pressure (mmHg)")
    b.set_ylabel("pressure error (%)")
    b.set_title("Error shrinks with the mesh")
    b.legend(loc="lower left", ncol=1)
    panel_letter(b, "b", dx=-0.25)
    # c: convergence at the highest pressure
    top = []
    for h in hs:
        sel = [r for r in rows if r["x"] == 2.0 and r["h_mm"] == h and r["n_steps"] == 80]
        if sel:
            top.append((h, abs(sel[-1]["err_P"])))
    if top:
        hh, ee = np.array(top).T
        c.loglog(hh, 100 * ee, "o-", color="#08306b", ms=4, lw=1.2)
        ref = 100 * ee[-1] * (hh / hh[-1]) ** 2
        c.loglog(hh, ref, ":", color="0.5", lw=1.0)
        c.text(hh[0], ref[0] * 1.1, "$h^2$", fontsize=8, color="0.4", ha="right", va="bottom")
    from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
    if top:
        c.xaxis.set_major_locator(FixedLocator(hh))
        c.xaxis.set_minor_locator(NullLocator())
        c.xaxis.set_major_formatter(ScalarFormatter())
        c.yaxis.set_major_formatter(ScalarFormatter())
    c.set_xlabel("mesh size (mm)")
    c.set_ylabel("|error| at 30 mmHg (%)")
    c.set_title("Convergence at 30 mmHg")
    panel_letter(c, "c", dx=-0.3)
    fig.tight_layout()
    return fig, save(fig, "sphere_verification")


# --- tier 2 -----------------------------------------------------------------

def read_forward():
    path = os.path.join(RESULTS, "tier2", "forward.csv")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("aspect", "x", "P_mmHg", "V3D_mL", "Vrom_mL", "err_V", "err_dV", "err_P", "V0_mL"):
            r[k] = float(r[k]) if r[k] not in ("", "nan") else np.nan
    return rows


def fig_lv_forward(example="t2_lv_a2_x2_A_sliding", level=20.0):
    """Tier 2, uncalibrated predictions. a, 3D and reduced-order P-V curves
    of one ventricle; b, volume error at 20 mmHg of every model over all
    ventricles (colour: wall ratio; filled: sliding base, open: fixed)."""
    rows = read_forward()
    if not rows:
        return None
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL - 0.35, 3.0), gridspec_kw=dict(width_ratios=[1.2, 1]))
    d = os.path.join(RESULTS, "3d", example)
    if os.path.exists(os.path.join(d, "pv.csv")):
        meta, c = read_pv(d)
        V0 = meta["V0"]
        import sys
        sys.path.insert(0, ROOT)
        from rom import models as M
        s3 = meta["spec"]
        for m in ROM_ORDER:
            V, P = M.pv_curve(m, V0, meta["Vw"], s3["material"], 1.6 * c["V"].max(), n=121,
                              alpha=tuple(s3.get("alpha", (60.0, -60.0))))
            keep = P <= 31.0 * MMHG
            st = MODEL_STYLE[m]
            a.plot(V[keep] / V0, P[keep] / MMHG, color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
        st = MODEL_STYLE["3D"]
        a.plot(c["V"] / V0, c["P"] / MMHG, color=st["color"], lw=st["lw"], marker="o", ms=2.5,
               markevery=4, label=st["label"], zorder=5)
        a.set_title(f"Aspect {s3['aspect']:g}, $V_w/V_0 = {s3['x']:g}$, wall {s3['wall']}, {s3['base']} base")
    a.set_xlabel("cavity volume / unloaded volume")
    a.set_ylabel("cavity pressure (mmHg)")
    a.margins(x=0.02, y=0.04)
    panel_letter(a, "a", dx=-0.12)
    # b: error at the level, all cases
    models = ROM_ORDER + ["klotz"]
    y = np.arange(len(models))[::-1]
    xs = sorted({r["x"] for r in rows})
    cols = dict(zip(xs, plt.cm.Greys(np.linspace(0.4, 0.9, len(xs)))))
    rng = np.random.default_rng(0)
    for yi, m in zip(y, models):
        sel = [r for r in rows if r["model"] == m and r["P_mmHg"] == level and np.isfinite(r["err_V"])]
        for r in sel:
            jit = rng.uniform(-0.25, 0.25)
            filled = r["base"] == "sliding"
            b.plot(100 * r["err_V"], yi + jit, "o", ms=3.2, mec=cols[r["x"]], mew=0.8,
                   mfc=cols[r["x"]] if filled else "white", zorder=2)
        if sel:
            med = np.median([100 * r["err_V"] for r in sel])
            b.plot([med, med], [yi - 0.35, yi + 0.35], color=MODEL_STYLE[m]["color"], lw=2.2, zorder=3)
    b.axvline(0.0, color="black", lw=0.8)
    b.set_yticks(y)
    b.set_yticklabels([MODEL_STYLE[m]["label"] for m in models])
    b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)
    b.set_xlabel(f"volume error at {level:g} mmHg (%)")
    b.set_title(f"All {len({r['case'] for r in rows})} ventricles")
    for x in xs:
        b.plot([], [], "o", ms=3.2, color=cols[x], label=f"$V_w/V_0 = {x:g}$")
    b.plot([], [], "o", ms=3.2, mfc="white", mec="0.4", label="fixed base")
    b.legend(loc="lower right", fontsize=7, handletextpad=0.2)
    panel_letter(b, "b", dx=-0.45)
    handles, labels = a.get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=4, handlelength=2.4, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    return fig, save(fig, "lv_forward")


FIGURES_BY_GROUP = {
    "tier1": [fig_sphere_verification, fig_land_p2],   # verification against 3D
    "tier2": [fig_lv_forward],  # idealized left ventricles
    "tier3": [],              # patient-specific ventricles
    "tier4": [],              # experiments
}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("groups", nargs="*", default=list(FIGURES_BY_GROUP))
    a = p.parse_args(argv)
    style()
    for g in a.groups:
        for fig in FIGURES_BY_GROUP[g]:
            out = fig()
            if out:
                print("wrote", out[1])
                plt.close(out[0])


if __name__ == "__main__":
    main()
