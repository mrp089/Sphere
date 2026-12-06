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


FIGURES_BY_GROUP = {
    "tier1": [fig_land_p2],   # verification against 3D finite elements
    "tier2": [],              # idealized left ventricles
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
