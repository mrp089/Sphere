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
    "triseg": dict(color="#009E73", ls="-", lw=1.3, label="TriSeg"),
    "triseg_open": dict(color="#009E73", ls=":", lw=1.2, label="TriSeg, openings only"),
    "triseg_nodead": dict(color="#009E73", ls="--", lw=1.2, label="TriSeg, no dead area"),
}
TRISEG = ["triseg", "triseg_open", "triseg_nodead"]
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
    fig.savefig(path, metadata={"CreationDate": None})   # same data, same bytes
    return path


# --- geometries (methods) ----------------------------------------------------

# imaged hearts by source: legend label and colour (panel a and the gallery)
HEART_SOURCE = {
    "strocchi": ("Strocchi et al., heart failure", "#D55E00"),
    "rodero": ("Rodero et al., healthy", "#0072B2"),
    "ukb": ("UK Biobank", "#009E73"),
    "eva": ("Pfaller et al.", "#CC79A7"),
}


def heart_source(h):
    return "ukb" if h.startswith("ukb") else h.split("_")[0]


def heart_label(h):
    """Short gallery label: source and case number, or for UK Biobank sex
    and age (body mass index in the caption)."""
    if h.startswith("ukb"):
        _, sex, _, age, _, _ = h.split("_")
        return f"UKB {sex[0].upper()}{age}"
    if h == "eva":
        return "Pfaller"
    src, case = h.split("_")
    return f"{src.capitalize()} {case}"


def read_meta(case):
    with open(os.path.join(RESULTS, "3d", case, "meta.json")) as f:
        return json.load(f)


def compound_path(loops):
    """One path of closed loops, each oriented by its nesting depth (outer
    counter-clockwise, holes clockwise), so that the wall between the loops
    is filled under any fill rule."""
    from matplotlib.path import Path
    verts, codes = [], []
    paths = [Path(lp) for lp in loops]
    for i, lp in enumerate(loops):
        depth = sum(1 for j, p in enumerate(paths) if j != i and p.contains_point(lp[0]))
        area = 0.5 * np.sum(lp[:, 0] * np.roll(lp[:, 1], -1) - np.roll(lp[:, 0], -1) * lp[:, 1])
        if (area > 0) != (depth % 2 == 0):
            lp = lp[::-1]
        verts += [lp, lp[:1]]
        codes += [Path.MOVETO] + [Path.LINETO] * (len(lp) - 1) + [Path.CLOSEPOLY]
    return Path(np.vstack(verts), codes)


def draw_section(ax, loops, faces, dx=0.0, dy=0.0, fill="0.86", lw=0.6):
    """Cut wall: filled between its outlines; the outlines dark, segments
    on the cut base (face 3) light. faces[i][k] labels the segment from
    vertex k to k + 1 of loop i."""
    from matplotlib.collections import LineCollection
    from matplotlib.patches import PathPatch
    loops = [np.asarray(lp, float) + (dx, dy) for lp in loops]
    ax.add_patch(PathPatch(compound_path(loops), facecolor=fill, edgecolor="none", lw=0))
    for lp, fc in zip(loops, faces):
        seg = np.stack([lp, np.roll(lp, -1, axis=0)], axis=1)
        base = np.asarray(fc) == 3
        for sel, col in ((~base, "0.15"), (base, "0.6")):
            if sel.any():
                ax.add_collection(LineCollection(seg[sel], colors=col, lw=lw, capstyle="round"))


def ellipsoid_la(sp, n=90):
    """Long-axis section of a truncated ellipsoidal ventricle in mm, the
    base plane at t = 0: one loop with face labels (0 epi, 1 endo, 3 base)."""
    zb = sp["z_b"]

    def side(rs, rl, sign, down):
        ph = np.linspace(0.0, np.arccos(-zb / rl), n)
        ph = ph[::-1] if down else ph
        return np.c_[sign * rs * np.sin(ph), -rl * np.cos(ph) - zb]

    epi = np.vstack([side(sp["rs_o"], sp["rl_o"], 1, True), side(sp["rs_o"], sp["rl_o"], -1, False)[1:]])
    endo = np.vstack([side(sp["rs_i"], sp["rl_i"], -1, True), side(sp["rs_i"], sp["rl_i"], 1, False)[1:]])
    face = np.r_[np.zeros(len(epi) - 1), 3, np.ones(len(endo) - 1), 3].astype(int)
    return [1e3 * np.vstack([epi, endo])], [face]


def biv_sections(sp, res=0.1):
    """Long- and short-axis sections of the idealized biventricular heart in
    mm, from the implicit surfaces of its construction (fem.meshes.
    biv_idealized): (s, t) = (towards the right ventricle, along the axis)
    with the base at t = 0, and (s, t) in the short-axis plane at 45 % of the
    apex-base distance from the base."""
    import contourpy
    zb, c = 1e3 * sp["z_b"], 1e3 * np.asarray(sp["rv_center"])
    ai, ao = 1e3 * np.asarray(sp["rv_axes"]), 1e3 * (np.asarray(sp["rv_axes"]) + sp["t_rv"])
    rso, rlo, rsi, rli = (1e3 * sp[k] for k in ("rs_o", "rl_o", "rs_i", "rl_i"))

    def wall(x, y, z):
        lvo = (x / rso) ** 2 + (y / rso) ** 2 + (z / rlo) ** 2 - 1.0
        lvi = (x / rsi) ** 2 + (y / rsi) ** 2 + (z / rli) ** 2 - 1.0
        rvo = ((x - c[0]) / ao[0]) ** 2 + ((y - c[1]) / ao[1]) ** 2 + ((z - c[2]) / ao[2]) ** 2 - 1.0
        rvi = ((x - c[0]) / ai[0]) ** 2 + ((y - c[1]) / ai[1]) ** 2 + ((z - c[2]) / ai[2]) ** 2 - 1.0
        return np.maximum.reduce([np.minimum(lvo, rvo), -lvi, -np.maximum(rvi, -lvo), (z - zb) / 10.0])

    out = []
    x = np.arange(-rso - 2, c[0] + ao[0] + 2, res)
    z = np.arange(-rlo - 2, zb + 2, res)
    X, Z = np.meshgrid(x, z)
    loops = contourpy.contour_generator(X, Z, wall(X, 0.0 * X, Z)).lines(0.0)
    faces = [np.where((np.abs(lp[:, 1] - zb) < 1e-3) & (np.abs(np.roll(lp[:, 1], -1) - zb) < 1e-3), 3, 0)
             for lp in loops]
    out.append(([lp - (0.0, zb) for lp in loops], faces))
    z0 = zb - 0.45 * (zb + rlo)
    y = np.arange(-ao[1] - 2, ao[1] + 2, res)
    X, Y = np.meshgrid(x, y)
    loops = contourpy.contour_generator(X, Y, wall(X, Y, z0 + 0.0 * X)).lines(0.0)
    out.append((loops, [np.zeros(len(lp), int) for lp in loops]))
    return out


def heart_sections(z, heart, sec):
    keys = sorted((k for k in z.files if k.startswith(f"{heart}/{sec}/") and k.endswith("_st")),
                  key=lambda k: int(k.split("/")[2].split("_")[0]))
    return [z[k] / 10.0 for k in keys], [z[k.replace("_st", "_face")] for k in keys]


def fig_geometry():
    """The geometries of tiers 2 to 4. a, the cavity shape (aspect, for the
    imaged hearts and the phantoms that of the tier-2 spheroid with their
    cavity length and volume) against the wall ratio Vw/V0: the nine
    idealized ventricles, the left ventricle of the idealized biventricular
    heart, the imaged hearts, the silicone phantoms and the published hearts
    with a reported wall mass (aspect unknown); b, long-axis sections of the
    nine idealized ventricles and both sections of the biventricular heart;
    c, long- and short-axis sections of the imaged hearts, all to the same
    scale."""
    import sys
    sys.path.insert(0, os.path.join(ROOT, "analysis"))
    from tier3 import equivalent_aspect
    path = os.path.join(RESULTS, "tier3", "sections.npz")
    lv = sorted(glob.glob(os.path.join(RESULTS, "3d", "t2_lv_*_A_fixed")))
    if not os.path.exists(path) or len(lv) != 9:
        return None
    sec = np.load(path)
    with open(os.path.join(RESULTS, "tier3", "geometry.json")) as f:
        geo = json.load(f)
    with open(os.path.join(RESULTS, "tier3", "lv_length.json")) as f:
        length = json.load(f)
    hearts = sorted({k.split("/")[0] for k in sec.files})
    asp = {h: equivalent_aspect(1e-3 * length[h]["L_lv_mm"], geo[h]["V_lv0"]) for h in hearts}
    xw = {h: geo[h]["Vw_lv"] / geo[h]["V_lv0"] for h in hearts}
    specs = {(m["spec"]["aspect"], m["spec"]["x"]): m for m in (read_meta(os.path.basename(d)) for d in lv)}
    biv = read_meta("t2_biv_both_A")["spec"]
    with open(os.path.join(ROOT, "data", "kolawole23", "geometry.csv")) as f:
        ph = list(csv.DictReader(f))
    ph_a = [equivalent_aspect(1e-3 * float(r["H_endo_mm"]), 1e-6 * float(r["V0_LV_chamber_mL"])) for r in ph]
    ph_x = [float(r["Vw_LV_mL"]) / float(r["V0_LV_chamber_mL"]) for r in ph]
    with open(os.path.join(ROOT, "data", "published", "geometry.csv")) as f:
        pub = [r for r in csv.DictReader(f)
               if "assum" not in r["Vw_source"].lower() and not r["Vw_source"].startswith("not reported")]
    pub_x = [float(r["Vw_mL"]) / float(r["V0_mL"]) for r in pub]

    s = 0.169 / 25.4                       # inches of print per mm of heart
    W = FULL
    gal_cols, cell_w, cell_h = 4, 268.0, 148.0
    gal_rows = -(-len(hearts) // gal_cols)
    gal_h = gal_rows * cell_h * s
    top_h = 2.3
    H = top_h + gal_h + 0.4
    fig = plt.figure(figsize=(W, H))

    def axes_in(l, b, w, h):
        return fig.add_axes([l / W, b / H, w / W, h / H])

    # a: design space
    a = axes_in(0.5, H - top_h + 0.4, 1.72, top_h - 0.72)
    a.add_patch(plt.Rectangle((1.0, 1.5), 2.0, 1.0, facecolor="0.93", edgecolor="0.6", lw=0.6, zorder=0))
    A, X = zip(*specs)
    a.plot(X, A, "s", ms=4.0, color="black", zorder=3, label="idealized LVs")
    a.plot([biv["x"]], [biv["aspect"]], "D", ms=8.0, mfc="none", mec="black", mew=0.8, zorder=3,
           label="idealized BiV (LV)")
    for src, (lab, col) in HEART_SOURCE.items():
        hs = [h for h in hearts if heart_source(h) == src]
        a.plot([xw[h] for h in hs], [asp[h] for h in hs], "o", ms=4.0, mfc=col, mec="white", mew=0.4,
               zorder=4, label=lab)
    a.plot(ph_x, ph_a, "^", ms=4.5, color="0.35", zorder=4, label="silicone phantoms")
    tr = matplotlib.transforms.blended_transform_factory(a.transData, a.transAxes)
    for xv in pub_x:
        a.plot([xv, xv], [0.0, 0.05], color="0.35", lw=0.8, transform=tr, zorder=2, solid_capstyle="butt")
    a.plot([], [], "|", ms=6, mew=0.8, color="0.35", label="published hearts,\naspect unknown")
    a.set_xscale("log")
    a.set_xlim(0.45, 10.0)
    a.set_ylim(1.3, 3.55)
    a.set_xticks([0.5, 1, 2, 4, 8])
    a.set_xticklabels(["0.5", "1", "2", "4", "8"])
    a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a.set_xlabel(r"wall ratio $V_w/V_0$")
    a.set_ylabel("aspect")
    out = [h for h in hearts if not (min(X) <= xw[h] <= max(X) and min(A) <= asp[h] <= max(A))]
    a.set_title(f"{len(out)} of {len(hearts)} imaged hearts outside tier 2")
    a.legend(loc="upper left", bbox_to_anchor=(1.01, 1.03), handlelength=1.0, borderaxespad=0.2, fontsize=7,
             labelspacing=0.4, handletextpad=0.5)
    panel_letter(a, "a", dx=-0.3)

    # b: the nine idealized ventricles and the biventricular heart, to scale
    cw, ch, bivw, head = 82.0, 86.0, 160.0, 34.0
    ext = (0.0, 3 * cw + bivw, -3 * ch - 4.0, head)
    bw, bh = (ext[1] - ext[0]) * s, (ext[3] - ext[2]) * s
    b = axes_in(W - bw - 0.05, H - top_h + 0.06, bw, bh)
    depth = {}
    for (aspect, x), m in specs.items():
        i, j = [2.5, 2.0, 1.5].index(aspect), [1.0, 2.0, 3.0].index(x)
        loops, faces = ellipsoid_la(m["spec"])
        draw_section(b, loops, faces, dx=(j + 0.5) * cw, dy=-i * ch - 6.0)
        depth[aspect] = min(depth.get(aspect, 0.0), loops[0][:, 1].min())
    for j, x in enumerate([1, 2, 3]):
        b.text((j + 0.5) * cw, 4.0, f"{x}", ha="center", va="bottom", fontsize=7)
    b.text(1.5 * cw, 18.0, r"$V_w/V_0$", ha="center", va="bottom", fontsize=7)
    for i, aspect in enumerate([2.5, 2.0, 1.5]):
        b.text(-5.0, -i * ch - 6.0 + 0.5 * depth[aspect], f"{aspect:g}", ha="right", va="center", fontsize=7)
    b.text(-24.0, -1.0 * ch - 6.0 + 0.5 * depth[2.0], "aspect", ha="right", va="center", fontsize=7,
           rotation=90)
    (la, fa), (sa, fs) = biv_sections(biv)
    x0 = 3 * cw + 0.5 * bivw - 8.0
    draw_section(b, la, fa, dx=x0, dy=-6.0)
    draw_section(b, sa, fs, dx=x0, dy=-6.0 - 64.0 - 62.0)
    b.text(x0 + 4.0, 4.0, "BiV", ha="center", va="bottom", fontsize=7)
    b.plot([x0 - 21.0, x0 + 29.0], [ext[2] + 6.0] * 2, color="black", lw=1.2, solid_capstyle="butt")
    b.text(x0 + 4.0, ext[2] + 10.0, "50 mm", ha="center", va="bottom", fontsize=7)
    b.set_xlim(ext[0], ext[1])
    b.set_ylim(ext[2], ext[3])
    b.set_aspect("equal")
    b.axis("off")
    V0 = np.mean([1e6 * m["V0"] for m in specs.values()])
    b.set_title(f"Tier 2: {V0:.0f}-mL cavities", pad=2)
    panel_letter(b, "b", dx=-0.16, dy=1.0)

    # c: the imaged hearts, long axis left and short axis right
    gw, gh = gal_cols * cell_w, gal_rows * cell_h
    c = axes_in((W - gw * s) / 2, 0.08, gw * s, gh * s)
    for k, h in enumerate(hearts):
        r, q = divmod(k, gal_cols)
        x0, y0 = q * cell_w, gh - r * cell_h
        la, fa = heart_sections(sec, h, "la")
        sa, fs = heart_sections(sec, h, "sa")
        top = max(lp[:, 1].max() for lp in la)
        draw_section(c, la, fa, dx=x0 + 66.0, dy=y0 - 22.0 - top)
        draw_section(c, sa, fs, dx=x0 + 66.0 + 128.0, dy=y0 - 22.0 - top - 48.0)
        c.text(x0 + 66.0, y0, heart_label(h), ha="center", va="top", fontsize=7,
               color=HEART_SOURCE[heart_source(h)][1])
    if len(hearts) % gal_cols:
        x0, y0 = (gal_cols - 1) * cell_w, gh - (gal_rows - 1) * cell_h
        c.plot([x0 + 60.0, x0 + 110.0], [y0 - 110.0] * 2, color="black", lw=1.2, solid_capstyle="butt")
        c.text(x0 + 85.0, y0 - 105.0, "50 mm", ha="center", va="bottom", fontsize=7)
        for yy, col, lab in ((y0 - 45.0, "0.15", "wall surface"), (y0 - 68.0, "0.6", "cut base")):
            c.plot([x0 + 60.0, x0 + 85.0], [yy] * 2, color=col, lw=0.8)
            c.text(x0 + 93.0, yy, lab, ha="left", va="center", fontsize=7)
    c.set_xlim(0.0, gw)
    c.set_ylim(0.0, gh)
    c.set_aspect("equal")
    c.axis("off")
    c.set_title(f"Tier 3: {len(hearts)} imaged hearts, long and short axis", pad=6)
    panel_letter(c, "c", dx=-0.02, dy=1.0)
    return fig, save(fig, "geometry")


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
    a.set_title("Thin models too stiff, all others too soft")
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
    lo, hi = min(abs(v) for v in err.values()), max(abs(v) for v in err.values())
    b.set_title(f"Every reduced model misses by {lo:.0f} to {hi:.0f}%")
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
        a.plot([], [], "-", color=greys.get(x, "0.4"), lw=1.2, label=f"exact, $V_w/V_0 = {x:g}$")
    a.plot([], [], "o", ms=3, mfc="white", mec="0.4", label="3D finite elements")
    a.legend(loc="upper left", handlelength=1.6)
    a.set_xlabel("cavity volume / unloaded volume")
    a.set_ylabel("cavity pressure (mmHg)")
    a.set_title("3D on the exact curves")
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
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator, ScalarFormatter
    if top:
        c.xaxis.set_major_locator(FixedLocator(hh))
        c.xaxis.set_minor_locator(NullLocator())
        c.xaxis.set_major_formatter(ScalarFormatter())
        lo, hi = np.log10(100 * ee.min()), np.log10(100 * ee.max())
        c.yaxis.set_major_locator(FixedLocator([v for v in (0.1, 0.3, 1.0, 3.0, 10.0) if lo - 0.3 <= np.log10(v) <= hi + 0.3]))
        c.yaxis.set_minor_locator(NullLocator())
        c.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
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


def fig_lv_forward(example=None, level=30.0, wall="A"):
    """Tier 2, uncalibrated predictions. a, 3D and reduced-order P-V curves
    of one ventricle; b, error of the filling volume at 30 mmHg of every
    model over all ventricles, fixed (open, upper) and sliding base (filled,
    lower), grey level by wall ratio, bars at the medians. The single-beat
    EDPVR is anchored at the 3D volume at 20 mmHg."""
    rows = read_forward()
    if not rows:
        return None
    rows = [r for r in rows if r["wall"] == wall]
    if not rows:
        return None
    example = example or f"t2_lv_a2_x2_{wall}_sliding"
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 3.3), gridspec_kw=dict(width_ratios=[1.15, 1]))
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
    # b: error of the filling volume at the level, all cases, by base
    models = ROM_ORDER + ["klotz"]
    y = np.arange(len(models))[::-1].astype(float)
    xs = sorted({r["x"] for r in rows})
    cols = dict(zip(xs, plt.cm.Greys(np.linspace(0.4, 0.9, len(xs)))))
    rng = np.random.default_rng(0)
    for yi, m in zip(y, models):
        for base, dy in (("fixed", 0.18), ("sliding", -0.18)):
            sel = [r for r in rows if r["model"] == m and r["base"] == base and r["P_mmHg"] == level
                   and np.isfinite(r["err_dV"])]
            for r in sel:
                b.plot(100 * r["err_dV"], yi + dy + rng.uniform(-0.09, 0.09), "o", ms=3.0, mec=cols[r["x"]],
                       mew=0.8, mfc=cols[r["x"]] if base == "sliding" else "white", zorder=2)
            if sel:
                med = np.median([100 * r["err_dV"] for r in sel])
                b.plot([med, med], [yi + dy - 0.13, yi + dy + 0.13], color=MODEL_STYLE[m]["color"], lw=2.2, zorder=3)
    b.axvline(0.0, color="black", lw=0.8)
    b.set_yticks(y)
    b.set_yticklabels([MODEL_STYLE[m]["label"] for m in models])
    b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)
    b.set_ylim(-0.6, len(models) - 0.4)
    b.set_xlabel(f"error of the filling volume at {level:g} mmHg (%)")
    n_cases = len({r["case"] for r in rows if r["P_mmHg"] == level and np.isfinite(r["err_dV"])})
    b.set_title(f"All {n_cases} ventricles, wall {wall}")
    panel_letter(b, "b", dx=-0.45)
    handles, labels = a.get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower left", ncol=4, handlelength=2.2, bbox_to_anchor=(0.0, 0.0),
                   columnspacing=1.0)
    hb = [b.plot([], [], "o", ms=3.0, color=cols[x])[0] for x in xs]
    hb.append(b.plot([], [], "o", ms=3.0, mfc="white", mec="0.4")[0])
    hb.append(b.plot([], [], "o", ms=3.0, color="0.4")[0])
    fig.legend(hb, [f"$V_w/V_0 = {x:g}$" for x in xs] + ["fixed base", "sliding base"], loc="lower right",
               ncol=2, handletextpad=0.2, columnspacing=0.8, bbox_to_anchor=(1.0, 0.0))
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    return fig, save(fig, "lv_forward" + ("" if wall == "A" else "_" + wall))


T2_NUM = ("aspect", "x", "rep", "q025", "median", "q975", "logZ", "n_evals", "n_steps", "seconds",
          "V30_3D_mL", "V30_pred_q025_mL", "V30_pred_median_mL", "V30_pred_q975_mL", "pred_fail")


def read_tier2_inference():
    path = os.path.join(RESULTS, "tier2", "inference.csv")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = list(csv.DictReader(f))
    V0 = {}
    for r in rows:
        for k in T2_NUM:
            r[k] = float(r[k]) if r.get(k) not in (None, "", "nan") else np.nan
        if r["case"] not in V0:
            with open(os.path.join(RESULTS, "3d", r["case"], "meta.json")) as f:
                V0[r["case"]] = 1e6 * json.load(f)["V0"]
        r["V0_mL"] = V0[r["case"]]
    return rows


def fig_lv_inference(wall="A"):
    """Tier 2, calibration to synthetic 3D data. a, calibrated stiffness
    factor c (posterior median; truth 1) from the full (open) and low
    (filled) designs, with the coverage of the truth by the 95 % interval;
    b, error of the posterior predictive filling volume at 30 mmHg from the
    low design, with its coverage; c, log evidence of the one-parameter fits
    below the best model of each ventricle and noise realization."""
    rows = read_tier2_inference()
    if not rows:
        return None
    rows = [r for r in rows if r["wall"] == wall]
    if not rows:
        return None
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(FULL, 3.0), sharey=True,
                                  gridspec_kw=dict(width_ratios=[1.0, 1.0, 1.1]))
    ypos = model_rows(a, T4_MODELS)
    rng = np.random.default_rng(2)
    # a: c from the one-parameter fits
    for m in ROM_ORDER:
        col = MODEL_STYLE[m]["color"]
        for design, dy, filled in (("full", 0.2, False), ("low", -0.2, True)):
            sel = [r for r in rows if r["model"] == m and r["pset"] == "c" and r["design"] == design
                   and r["param"] == "c"]
            strip(a, ypos[m] + dy, [r["median"] for r in sel], col, filled, rng, half=0.12)
        sel = [r for r in rows if r["model"] == m and r["pset"] == "c" and r["design"] == "full"
               and r["param"] == "c"]
        if sel:
            n_in = sum(1 for r in sel if str(r["covers"]) == "True")
            count_column(a, ypos[m], f"{n_in}/{len(sel)}", col, "covered" if m == ROM_ORDER[0] else None,
                         max(ypos.values()))
    a.axvline(1.0, color="black", lw=0.8)
    a.set_xscale("log")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    a.xaxis.set_major_locator(FixedLocator([0.125, 0.25, 0.5, 1.0, 2.0, 4.0]))
    a.xaxis.set_minor_locator(NullLocator())
    a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}" if v >= 1 else f"1/{round(1 / v)}"))
    cs = [r["median"] for r in rows if r["pset"] == "c" and r["param"] == "c"]
    a.set_xlim(min(0.09, 0.8 * min(cs)), max(4.0, 1.25 * max(cs)))   # no point outside the axes
    a.set_xlabel("calibrated stiffness factor $c$")
    a.set_title("Calibrated stiffness", pad=12)
    a.plot([], [], "o", ms=2.6, mec="0.3", mfc="white", label="data 5 to 30 mmHg")
    a.plot([], [], "o", ms=2.6, color="0.3", label="data 5 to 15 mmHg")
    panel_letter(a, "a", dx=-0.62)
    # b: extrapolated V30 from the low design
    for m in T4_MODELS:
        col = MODEL_STYLE[m]["color"]
        ps = "ab" if m == "edpvr" else "c"
        sel = {}
        for r in rows:
            if r["model"] == m and r["pset"] == ps and r["design"] == "low":
                sel.setdefault((r["case"], r["rep"]), r)
        sel = list(sel.values())
        err = [100 * ((r["V30_pred_median_mL"] - r["V0_mL"]) / (r["V30_3D_mL"] - r["V0_mL"]) - 1.0)
               for r in sel]
        strip(b, ypos[m], err, col, True, rng)
        inside = [r["V30_pred_q025_mL"] <= r["V30_3D_mL"] <= r["V30_pred_q975_mL"] for r in sel]
        if inside:
            count_column(b, ypos[m], f"{sum(inside)}/{len(inside)}", col,
                         "covered" if m == T4_MODELS[0] else None, max(ypos.values()))
    b.axvline(0.0, color="black", lw=0.8)
    b.set_xlabel("error of predicted filling volume (%)")
    b.set_title("$V_{30}$ from data to 15 mmHg", pad=12)
    panel_letter(b, "b", dx=-0.08)
    # c: evidence of the one-parameter fits (EDPVR: two parameters)
    full = {}
    for r in rows:
        if r["design"] == "full" and r["pset"] in ("c", "ab"):
            full.setdefault((r["case"], r["rep"], r["model"]), r)
    best = {}
    for (case, rep, m), r in full.items():
        best[(case, rep)] = max(best.get((case, rep), -np.inf), r["logZ"])
    for m in T4_MODELS:
        col = MODEL_STYLE[m]["color"]
        d = [best[(k[0], k[1])] - r["logZ"] for k, r in full.items() if k[2] == m]
        strip(c, ypos[m], d, col, True, rng)
        n_best = sum(1 for k, r in full.items() if k[2] == m and r["logZ"] == best[(k[0], k[1])])
        count_column(c, ypos[m], f"{n_best}", col, "best" if m == T4_MODELS[0] else None,
                     max(ypos.values()))
    c.set_xscale("symlog", linthresh=1.0)
    c.set_xlim(left=0.0)
    c.set_xlabel(r"$\ln Z$ below the best model")
    c.set_title("Model evidence", pad=12)
    panel_letter(c, "c", dx=-0.08)
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.3, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=3.0)
    return fig, save(fig, "lv_inference" + ("" if wall == "A" else "_" + wall))


# --- tier 4 -----------------------------------------------------------------

T4_NUM = ("n_points", "q025", "median", "q975", "logZ", "rmse_mmHg", "rmse_all_mmHg", "n_steps",
          "n_evals", "seconds", "P_top_mmHg", "V_top_mL", "V_top_pred_q025_mL",
          "V_top_pred_median_mL", "V_top_pred_q975_mL", "pred_fail")
T4_MODELS = ["edpvr"] + ROM_ORDER


def read_tier4():
    path = os.path.join(RESULTS, "tier4", "inference.csv")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in T4_NUM:
            r[k] = float(r[k]) if r.get(k) not in (None, "", "nan") else np.nan
    return rows


def tier4_curves():
    """The calibration data of tier 4 (data/), as analysis/inference_tier4.py
    reads them."""
    import sys
    sys.path.insert(0, ROOT)
    from analysis import inference_tier4 as T
    return {c["name"]: c for c in T.curves()}


def model_rows(ax, models, label_models=True):
    """Model names as row labels from top to bottom; returns the row positions."""
    y = np.arange(len(models))[::-1].astype(float)
    ax.set_yticks(y)
    ax.set_yticklabels([MODEL_STYLE[m]["label"] if m in MODEL_STYLE else m for m in models]
                       if label_models else [])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(y.min() - 0.6, y.max() + 0.6)
    return dict(zip(models, y))


def fig_phantoms(example="kolawole23/Mg1,s1"):
    """Tier 4, silicone phantoms with a known stiffness. a, measured LV
    pressure-volume points of one phantom and the reduced models with the
    tensile C1 (no fitting); b, calibrated stiffness factor c (posterior
    median and 95 % credible interval) of every model and phantom, and the
    inverse finite element C1 of Kolawole et al. relative to the tensile C1."""
    rows = read_tier4()
    if not rows:
        return None
    import sys
    sys.path.insert(0, ROOT)
    from rom import models as M
    cvs = tier4_curves()
    phantoms = sorted(n for n, c in cvs.items() if c["group"] == "phantom")
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 3.4), gridspec_kw=dict(width_ratios=[1.1, 1]))
    cv = cvs[example]
    V0, Vtop = cv["V0"], cv["V"].max()
    for m in ROM_ORDER:
        V, P = M.pv_curve(m, V0, cv["Vw"], cv["material"], V0 + 1.8 * (Vtop - V0), n=91)
        keep = P <= 1.08 * cv["P"].max()
        st = MODEL_STYLE[m]
        a.plot(1e6 * (V[keep] - V0), P[keep] / MMHG, color=st["color"], ls=st["ls"], lw=st["lw"],
               label=st["label"])
    a.errorbar(np.r_[0.0, 1e6 * (cv["V"] - V0)], np.r_[0.0, cv["P"] / MMHG],
               xerr=np.r_[0.0, 1e6 * cv["sV"]], yerr=np.r_[0.0, cv["sP"] / MMHG], fmt="o", ms=3.5,
               color="black", mfc="black", lw=0.8, capsize=0, label="measured", zorder=5)
    a.set_xlabel("LV volume change (mL)")
    a.set_ylabel("LV pressure (mmHg)")
    a.set_title(f"Phantom {example.split('/')[1]}, tensile $C_1$, no fitting")
    a.margins(x=0.03, y=0.04)
    panel_letter(a, "a", dx=-0.13)
    # b: calibrated c relative to the tensile C1
    models = ["3D"] + ROM_ORDER
    ypos = model_rows(b, models)
    b.set_yticklabels(["3D (inverse FE)"] + [MODEL_STYLE[m]["label"] for m in ROM_ORDER])
    marks = dict(zip(phantoms, ["o", "s", "D", "^"]))
    offs = dict(zip(phantoms, np.linspace(-0.27, 0.27, len(phantoms))))
    geo = {}
    with open(os.path.join(ROOT, "data", "kolawole23", "geometry.csv")) as f:
        for g in csv.DictReader(f):
            geo["kolawole23/" + g["phantom"]] = g
    for ph in phantoms:
        c1_tensile = cvs[ph]["material"]["a"] / 2.0e3
        b.plot(float(geo[ph]["C1_invFE_kPa"]) / c1_tensile, ypos["3D"] + offs[ph], marks[ph], ms=3.5,
               color="black", mfc="white", mew=0.9)
    for m in ROM_ORDER:
        for ph in phantoms:
            r = [x for x in rows if x["curve"] == ph and x["model"] == m and x["pset"] == "c"
                 and x["design"] == "full" and x["param"] == "c"]
            if not r:
                continue
            r = r[0]
            yy = ypos[m] + offs[ph]
            b.plot([r["q025"], r["q975"]], [yy, yy], color=MODEL_STYLE[m]["color"], lw=1.2)
            b.plot(r["median"], yy, marks[ph], ms=3.5, color=MODEL_STYLE[m]["color"], mfc="white", mew=0.9)
    b.axvline(1.0, color="black", lw=0.8)
    b.set_xscale("log")
    from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
    b.xaxis.set_major_locator(FixedLocator([0.3, 0.5, 0.7, 1.0, 1.5]))
    b.xaxis.set_minor_locator(NullLocator())
    b.xaxis.set_major_formatter(ScalarFormatter())
    b.set_xlabel("stiffness / tensile $C_1$")
    b.set_title("Calibrated stiffness")
    hs = [b.plot([], [], marks[ph], ms=3.5, color="0.3", mfc="white", mew=0.9, label="phantom " + ph.split("/")[1])[0]
          for ph in phantoms]
    hm, lm = a.get_legend_handles_labels()
    fig.legend(hm, lm, loc="lower center", ncol=len(hm), bbox_to_anchor=(0.5, 0.075), handlelength=2.2,
               handletextpad=0.4, columnspacing=1.1)
    fig.legend(hs, [h.get_label() for h in hs], loc="lower center", ncol=len(hs), bbox_to_anchor=(0.5, 0.0),
               handletextpad=0.2, columnspacing=1.4)
    panel_letter(b, "b", dx=-0.42)
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    return fig, save(fig, "phantoms")


def best_fit_rows(rows, design="full"):
    """One row per (curve, model, pset) of the published curves (the first
    parameter's row carries the task's columns)."""
    out = {}
    for r in rows:
        if r["group"] != "published" or r["design"] != design:
            continue
        out.setdefault((r["curve"], r["model"], r["pset"]), r)
    return out


def count_column(ax, y, text, color, header=None, top=None):
    """A column of counts right of the axes, with an optional header above
    the top row."""
    tr = ax.get_yaxis_transform()
    ax.text(1.03, y, text, transform=tr, fontsize=7, va="center", ha="left", color=color, clip_on=False)
    if header is not None:
        ax.text(1.03, top + 0.75, header, transform=tr, fontsize=7, va="bottom", ha="left", color="0.3",
                clip_on=False)


def strip(ax, y, values, color, filled=True, rng=None, ms=2.6, half=0.16):
    rng = rng or np.random.default_rng(0)
    v = np.asarray([x for x in values if np.isfinite(x)])
    if not v.size:
        return
    ax.plot(v, y + rng.uniform(-half, half, v.size), "o", ms=ms, mec=color, mew=0.6,
            mfc=color if filled else "white", alpha=0.75, zorder=2)
    med = np.median(v)
    ax.plot([med, med], [y - half - 0.08, y + half + 0.08], color="black", lw=1.6, zorder=3)


def fig_published():
    """Tier 4, published passive curves of whole ventricles. a, fit error of
    the posterior median for one stiffness factor (open) and stiffness and
    exponent factors (filled); b, log evidence relative to the best model of
    each curve; c, error of the volume at the highest measured pressure
    predicted from the points up to 10 mmHg, relative to the filling volume."""
    rows = read_tier4()
    if not rows:
        return None
    full, low = best_fit_rows(rows, "full"), best_fit_rows(rows, "low")
    curves = sorted({k[0] for k in full})
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(FULL, 3.0), sharey=True,
                                  gridspec_kw=dict(width_ratios=[1.0, 1.0, 1.1]))
    ypos = model_rows(a, T4_MODELS)
    rng = np.random.default_rng(1)
    # a: RMSE
    for m in T4_MODELS:
        col = MODEL_STYLE[m]["color"]
        if m == "edpvr":
            strip(a, ypos[m], [full[k]["rmse_mmHg"] for k in full if k[1] == m], col, True, rng)
            continue
        strip(a, ypos[m] + 0.2, [full[k]["rmse_mmHg"] for k in full if k[1] == m and k[2] == "c"],
              col, False, rng, half=0.12)
        strip(a, ypos[m] - 0.2, [full[k]["rmse_mmHg"] for k in full if k[1] == m and k[2] == "ck"],
              col, True, rng, half=0.12)
    a.set_xscale("log")
    from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
    from matplotlib.ticker import FuncFormatter
    a.xaxis.set_major_locator(FixedLocator([0.1, 1.0, 10.0]))
    a.xaxis.set_minor_locator(NullLocator())
    a.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    a.set_xlabel("RMSE of the fit (mmHg)")
    a.set_title(f"Fit error, {len(curves)} curves", pad=12)
    a.plot([], [], "o", ms=2.6, mec="0.3", mfc="white", label="stiffness factor $c$ calibrated")
    a.plot([], [], "o", ms=2.6, color="0.3", label="$c$ and exponent factor $k$ calibrated")
    panel_letter(a, "a", dx=-0.62)
    # b: log evidence relative to the best fit of each curve
    best = {cu: max(full[k]["logZ"] for k in full if k[0] == cu) for cu in curves}
    for m in T4_MODELS:
        col = MODEL_STYLE[m]["color"]
        ps = "ab" if m == "edpvr" else "ck"
        d = [full[k]["logZ"] - best[k[0]] for k in full if k[1] == m and k[2] == ps]
        strip(b, ypos[m], [-x for x in d], col, True, rng)
        n_best = sum(1 for k in full if k[1] == m and k[2] == ps and full[k]["logZ"] == best[k[0]])
        count_column(b, ypos[m], f"{n_best}", col, "best" if m == T4_MODELS[0] else None,
                     max(ypos.values()))
    b.set_xscale("symlog", linthresh=1.0)
    b.set_xlim(left=0.0)
    b.set_xlabel("ln $Z$ below the best model")
    b.set_title("Model evidence", pad=12)
    panel_letter(b, "b", dx=-0.08)
    # c: extrapolation from the low design
    V0 = {cu: v["V0"] * 1e6 for cu, v in tier4_curves().items()}
    for m in T4_MODELS:
        col = MODEL_STYLE[m]["color"]
        ps = "ab" if m == "edpvr" else "ck"
        sel = [low[k] for k in low if k[1] == m and k[2] == ps]
        err = [100 * (r["V_top_pred_median_mL"] - r["V_top_mL"]) / (r["V_top_mL"] - V0[r["curve"]]) for r in sel]
        strip(c, ypos[m], err, col, True, rng)
        inside = [r["V_top_pred_q025_mL"] <= r["V_top_mL"] <= r["V_top_pred_q975_mL"] for r in sel]
        if inside:
            count_column(c, ypos[m], f"{sum(inside)}/{len(inside)}", col,
                         "covered" if m == T4_MODELS[0] else None, max(ypos.values()))
    c.axvline(0.0, color="black", lw=0.8)
    c.set_xlabel("error (% of filling volume)")
    c.set_title("$V(P_{max})$ from data to 10 mmHg", pad=12)
    panel_letter(c, "c", dx=-0.08)
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.35, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=4.5)
    return fig, save(fig, "published")


def read_tier3():
    out = {}
    for name in ("forward", "triseg_curves"):
        path = os.path.join(RESULTS, "tier3", name + ".csv")
        if not os.path.exists(path):
            return None
        with open(path) as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            for k, v in r.items():
                try:
                    r[k] = float(v)
                except (TypeError, ValueError):
                    pass
        out[name] = rows
    return out


def fig_biv(wall="A"):
    """Idealized biventricular heart (tier 2). a, both cavities loaded
    (P_RV = P_LV / 3): LV and RV pressure-volume curves of the 3D model and
    of TriSeg with three closures of the cut base; b, LV loaded alone: the
    RV volume pushed out by the septum against the LV pressure; c, error of
    the LV filling volume at 30 mmHg of every model in the four cases (both
    walls and loads)."""
    t3 = read_tier3()
    if not t3:
        return None
    cur = [r for r in t3["triseg_curves"] if r["heart"] == "idealized"]
    fwd = [r for r in t3["forward"] if r["heart"] == "idealized"]
    if not cur:
        return None
    fig = plt.figure(figsize=(FULL, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.55, wspace=0.3)
    a, b, c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])

    def triseg_curve(m, load):
        return [r for r in cur if r["model"] == m and r["load"] == load and r["wall"] == wall]

    # a: both loaded
    meta, d = read_pv(os.path.join(RESULTS, "3d", f"t2_biv_both_{wall}"))
    V0, V0r = 1e6 * meta["V0_mesh"], 1e6 * meta["V0_rv_mesh"]
    a.plot(1e6 * d["V"], d["P"] / MMHG, color="black", lw=1.6, label="3D finite elements")
    a.plot(1e6 * d["V_rv"], d["P_rv"] / MMHG, color="black", lw=1.6)
    for m in TRISEG:
        rr, st = triseg_curve(m, "both"), MODEL_STYLE[m]
        a.plot([V0] + [r["V_lv_mL"] for r in rr], [0.0] + [r["P_lv_mmHg"] for r in rr], color=st["color"],
               ls=st["ls"], lw=st["lw"], label=st["label"])
        a.plot([V0r] + [r["V_rv_mL"] for r in rr], [0.0] + [r["P_rv_mmHg"] for r in rr], color=st["color"],
               ls=st["ls"], lw=st["lw"])
    a.text(1e6 * d["V"][-1], d["P"][-1] / MMHG, "LV  ", ha="right", va="top", fontsize=8)
    a.text(1e6 * d["V_rv"][-1], d["P_rv"][-1] / MMHG, " RV", ha="left", va="center", fontsize=8)
    a.set_xlabel("cavity volume (mL)")
    a.set_ylabel("cavity pressure (mmHg)")
    a.set_title(f"Both loaded ($P_{{RV}} = P_{{LV}}/3$), wall {wall}")
    a.margins(x=0.03, y=0.03)
    panel_letter(a, "a", dx=-0.16)
    # b: LV loaded alone, RV volume against the LV pressure
    meta, d = read_pv(os.path.join(RESULTS, "3d", f"t2_biv_lv_{wall}"))
    V0r = 1e6 * meta["V0_rv_mesh"]
    b.plot(1e6 * d["V_rv"], d["P"] / MMHG, color="black", lw=1.6)
    for m in TRISEG:
        rr, st = triseg_curve(m, "lv"), MODEL_STYLE[m]
        b.plot([V0r] + [r["V_rv_mL"] for r in rr], [0.0] + [r["P_lv_mmHg"] for r in rr], color=st["color"],
               ls=st["ls"], lw=st["lw"])
    b.set_xlabel("RV volume (mL)")
    b.set_ylabel("LV pressure (mmHg)")
    b.set_title(f"LV loaded, RV at zero pressure, wall {wall}")
    b.margins(x=0.03, y=0.03)
    panel_letter(b, "b", dx=-0.16)
    # c: LV filling error at 30 mmHg in the four cases
    models = TRISEG + ROM_ORDER + ["klotz"]
    y = np.arange(len(models))[::-1].astype(float)
    marker = {("both", "A"): "o", ("lv", "A"): "s", ("both", "B"): "^", ("lv", "B"): "D"}
    for yi, m in zip(y, models):
        sel = [r for r in fwd if r["model"] == m and r["cavity"] == "lv" and r["P_mmHg"] == 30.0]
        for r in sel:
            k = list(marker).index((r["load"], r["wall"]))
            col = MODEL_STYLE[m]["color"]
            c.plot(100 * r["err_dV"], yi + 0.13 * (k - 1.5), marker[(r["load"], r["wall"])], ms=3.4, color=col,
                   mfc="white" if r["load"] == "lv" else col, mew=0.9)
    c.axvline(0.0, color="black", lw=0.8)
    c.set_yticks(y)
    c.set_yticklabels([MODEL_STYLE[m]["label"] for m in models])
    c.tick_params(axis="y", length=0)
    c.spines["left"].set_visible(False)
    c.set_ylim(-0.6, len(models) - 0.4)
    c.set_xlabel("error of the LV filling volume at 30 mmHg (%)")
    c.set_title("All four cases (walls A and B, both loaded and LV loaded)")
    panel_letter(c, "c", dx=-0.2)
    handles, labels = a.get_legend_handles_labels()
    hm = [c.plot([], [], marker[k], ms=3.4, color="0.3", mfc="white" if k[0] == "lv" else "0.3")[0]
          for k in marker]
    lm = [f"{'both' if k[0] == 'both' else 'LV'} loaded, wall {k[1]}" for k in marker]
    fig.legend(handles + hm, labels + lm, loc="lower center", ncol=4, handlelength=2.2, columnspacing=1.2,
               bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.2, right=0.98, top=0.95, bottom=0.17)
    return fig, save(fig, "biv")


def read_patients(path=None):
    path = path or os.path.join(RESULTS, "tier3", "patients.csv")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("aspect_eq", "x", "P_max_mmHg", "err_dV", "err_dV_t2map"):
            r[k] = float(r[k]) if r[k] not in ("", "nan") else np.nan
    return rows


def fig_patients(path=None, name="patients"):
    """Tier 3, imaged hearts with both cavities loaded (P_RV = P_LV / 3) and a
    fixed base. a, error of the LV filling volume at 30 mmHg of every model in
    every heart, wall A above and wall B below each row, against the range of
    the nine idealized ventricles of tier 2 with a fixed base (grey bars); b,
    the same errors of the six LV models against the error that the tier-2
    map predicts at the equivalent aspect and wall ratio of each heart; c, RV
    filling error of TriSeg with the three closures of the cut base."""
    rows = read_patients(path)
    if not rows:
        return None
    t3 = read_tier3() or {}
    t2 = [r for r in (read_forward() or []) if r["base"] == "fixed" and r["P_mmHg"] == 30.0]
    hearts = sorted({r["heart"] for r in rows})
    fig = plt.figure(figsize=(FULL, 3.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1.0, 0.8], wspace=0.75)
    a, b, c = (fig.add_subplot(gs[0, i]) for i in range(3))
    off = {"A": 0.17, "B": -0.17}
    # a: LV filling error per model and heart
    models = ["triseg"] + ROM_ORDER + ["klotz"]
    y = np.arange(len(models))[::-1].astype(float)
    rng = np.random.default_rng(3)
    for yi, m in zip(y, models):
        col = MODEL_STYLE[m]["color"]
        for wall, dy in off.items():
            band = [100 * r["err_dV"] for r in t2 if r["model"] == m and r["wall"] == wall]
            if band:
                a.plot([min(band), max(band)], [yi + dy] * 2, color="0.85", lw=5.0, solid_capstyle="butt",
                       zorder=1)
            v = [100 * r["err_dV"] for r in rows if r["model"] == m and r["wall"] == wall and np.isfinite(r["err_dV"])]
            if v:
                a.plot(v, yi + dy + rng.uniform(-0.07, 0.07, len(v)), "o", ms=3.0, mec=col, mew=0.8,
                       mfc="white" if wall == "A" else col, zorder=3)
                a.plot([np.median(v)] * 2, [yi + dy - 0.12, yi + dy + 0.12], color=col, lw=2.0, zorder=4)
    a.axvline(0.0, color="black", lw=0.8)
    a.set_yticks(y)
    a.set_yticklabels([MODEL_STYLE[m]["label"] for m in models])
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    a.set_ylim(-0.6, len(models) - 0.4)
    a.set_xlabel("error of the LV filling volume at 30 mmHg (%)")
    n = {w: len({r["heart"] for r in rows if r["wall"] == w and np.isfinite(r["err_dV"])}) for w in off}
    a.set_title(f"{len(hearts)} imaged hearts")
    panel_letter(a, "a", dx=-0.62)
    # b: against the tier-2 map
    lim = []
    for m in ROM_ORDER:
        st = MODEL_STYLE[m]
        for wall in off:
            sel = [r for r in rows if r["model"] == m and r["wall"] == wall and np.isfinite(r["err_dV"])]
            xs, ys = [100 * r["err_dV_t2map"] for r in sel], [100 * r["err_dV"] for r in sel]
            b.plot(xs, ys, "o", ms=3.0, mec=st["color"], mew=0.8, mfc="white" if wall == "A" else st["color"],
                   zorder=3)
            lim += xs + ys
    if lim:
        lo, hi = min(lim), max(lim)
        pad = 0.05 * (hi - lo)
        b.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="black", lw=0.8, zorder=1)
        b.set_xlim(lo - pad, hi + pad)
        b.set_ylim(lo - pad, hi + pad)
    b.set_box_aspect(1.0)
    b.set_xlabel("tier-2 map (%)")
    b.set_ylabel("3D (%)")
    b.set_title("LV models")
    panel_letter(b, "b", dx=-0.3)
    # c: RV filling of TriSeg
    fwd = [r for r in t3.get("forward", []) if r["heart"] in hearts and r["cavity"] == "rv" and r["load"] == "both"
           and r["P_mmHg"] == 30.0]
    yc = np.arange(len(TRISEG))[::-1].astype(float)
    for yi, m in zip(yc, TRISEG):
        col = MODEL_STYLE[m]["color"]
        for wall, dy in off.items():
            v = [100 * r["err_dV"] for r in fwd if r["model"] == m and r["wall"] == wall and np.isfinite(r["err_dV"])]
            if v:
                c.plot(v, yi + dy + rng.uniform(-0.07, 0.07, len(v)), "o", ms=3.0, mec=col, mew=0.8,
                       mfc="white" if wall == "A" else col, zorder=3)
                c.plot([np.median(v)] * 2, [yi + dy - 0.12, yi + dy + 0.12], color=col, lw=2.0, zorder=4)
    c.axvline(0.0, color="black", lw=0.8)
    c.set_yticks(yc)
    c.set_yticklabels([{"triseg": "dead area", "triseg_open": "openings",
                        "triseg_nodead": "none"}[m] for m in TRISEG])
    c.tick_params(axis="y", length=0)
    c.spines["left"].set_visible(False)
    c.set_ylim(-0.6, len(TRISEG) - 0.4)
    c.set_xlabel("error of the RV filling (%)")
    c.set_title("TriSeg, RV")
    c.text(-0.05, 1.0, "closure", transform=c.transAxes, ha="right", va="bottom", fontsize=7, color="0.3")
    panel_letter(c, "c", dx=-0.75)
    h = [a.plot([], [], "o", ms=3.0, mfc="white", mec="0.3")[0], a.plot([], [], "o", ms=3.0, color="0.3")[0],
         a.plot([], [], color="0.85", lw=5.0)[0]]
    fig.legend(h, [f"wall A ({n['A']} hearts)", f"wall B ({n['B']} hearts)",
                   "tier 2, fixed base (range)"], loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.13, right=0.98, top=0.9, bottom=0.25)
    return fig, save(fig, name)


# --- UQ study ------------------------------------------------------------------

CORR_LABEL = {"none": "uncorrected", "c": "stiffness scale $s_c$", "vw": "effective wall volume",
              "ck": "scales $s_c$, $s_k$"}


def read_uq(folder=None):
    folder = folder or os.path.join(RESULTS, "uq")
    path = os.path.join(folder, "posteriors.csv")
    if not os.path.exists(path):
        return None, folder
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("truth", "q025", "median", "q975", "median_3d", "q025_3d", "q975_3d", "hellinger_marg",
                  "hellinger_3d", "edge_density"):
            r[k] = float(r[k])
        r["covers"] = r["covers"] == "True"
        r["n_true"], r["rep"] = int(r["n_true"]), int(r["rep"])
    return rows, folder


def fig_uq(folder=None, example="t2_lv_a2_x2_A_fixed", n_true=3, name="uq"):
    """UQ study. a, b: posteriors of the exponent factor k of one idealized
    ventricle from noisy data of its 3D model at k = 2^(n_true/6), c = 1:
    3D (grey) against the reduced models uncorrected (a) and corrected by the
    3D run at k = 1 with the scales s_c and s_k (b); c: 95 % credible regions
    of (c, k) of the corrected models and 3D; d: posterior median of k over
    the truth for all ventricles, test exponents and noise realizations, by
    model and correction; e: Hellinger distance of the posterior of k to that
    of the 3D model."""
    rows, folder = read_uq(folder)
    if not rows:
        return None
    gpath = os.path.join(folder, f"grids_{example}.npz")
    if not os.path.exists(gpath):
        return None
    g = np.load(gpath)
    ng, logc = g["n_grid"], g["logc"]
    kk, cc = 2.0 ** (ng / 6.0), np.exp(logc)
    fig = plt.figure(figsize=(FULL, 5.4))
    # two rows of their own: the top row has no labels left of panel a, the bottom row needs
    # room for the model names of panel d
    top = fig.add_gridspec(1, 3, left=0.05, right=0.98, top=0.86, bottom=0.615, wspace=0.42)
    bottom = fig.add_gridspec(1, 3, left=0.14, right=0.98, top=0.452, bottom=0.17, wspace=0.42)
    a, b, c = (fig.add_subplot(top[0, i]) for i in range(3))
    d, e = fig.add_subplot(bottom[0, :2]), fig.add_subplot(bottom[0, 2])
    key3 = f"{n_true}/full/3D/none"
    w3 = g[key3]
    k_true = 2.0 ** (n_true / 6.0)

    def marg_k(w):
        m = w.sum(axis=1)
        return m / np.trapezoid(m, np.log(kk))

    for ax, corr, title in ((a, "none", "Uncorrected"), (b, "ck", "Corrected by one 3D run")):
        ax.fill_between(kk, marg_k(w3), color="0.85", lw=0, zorder=1)
        ax.plot(kk, marg_k(w3), color="black", lw=1.4, zorder=3, label="3D finite elements")
        for m in ROM_ORDER:
            key = f"{n_true}/full/{m}/{corr}"
            if key in g.files:
                st = MODEL_STYLE[m]
                ax.plot(kk, marg_k(g[key]), color=st["color"], ls=st["ls"], lw=st["lw"], zorder=2,
                        label=st["label"])
        ax.axvline(k_true, color="0.3", lw=0.8, ls=":", zorder=0)
        ax.set_xscale("log")
        ax.set_xlim(0.45, 2.3)
        ax.set_xticks([0.5, 0.71, 1, 1.41, 2])
        ax.set_xticklabels(["0.5", "0.71", "1", "1.41", "2"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("exponent factor $k$")
        ax.set_title(title)
    a.text(k_true, a.get_ylim()[1], " truth", ha="left", va="top", fontsize=7, color="0.3")
    panel_letter(a, "a", dx=-0.08)
    panel_letter(b, "b", dx=-0.08)
    # c: 95 % credible regions in (c, k)

    def level95(w):
        v = np.sort(w.ravel())[::-1]
        return v[np.searchsorted(np.cumsum(v), 0.95)]

    c.contour(cc, kk, w3, levels=[level95(w3)], colors="black", linewidths=1.4)
    for m in ROM_ORDER:
        key = f"{n_true}/full/{m}/ck"
        if key in g.files:
            c.contour(cc, kk, g[key], levels=[level95(g[key])], colors=[MODEL_STYLE[m]["color"]],
                      linewidths=1.0, linestyles=["-"])
    c.plot([1.0], [k_true], "+", color="0.2", ms=7, mew=1.2)
    # zoom to the union of the plotted regions, with room around it
    inside = w3 >= level95(w3)
    for m in ROM_ORDER:
        key = f"{n_true}/full/{m}/ck"
        if key in g.files:
            inside |= g[key] >= level95(g[key])
    ik, ic = np.nonzero(inside)
    lo_c, hi_c = np.log(cc[ic.min()]), np.log(cc[ic.max()])
    lo_k, hi_k = np.log(kk[ik.min()]), np.log(kk[ik.max()])
    pc, pk = 0.25 * (hi_c - lo_c), 0.25 * (hi_k - lo_k)
    c.set_xscale("log")
    c.set_yscale("log")
    c.set_xlim(np.exp(lo_c - pc), np.exp(hi_c + pc))
    c.set_ylim(np.exp(lo_k - pk), np.exp(hi_k + pk))
    for axis in (c.xaxis, c.yaxis):
        axis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1.0, 1.5, 2.0, 3.0, 5.0, 7.0)))
        axis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        axis.set_minor_locator(matplotlib.ticker.NullLocator())
    c.set_xlabel("stiffness factor $c$")
    c.set_ylabel("exponent factor $k$")
    c.set_title("95% regions, corrected")
    panel_letter(c, "c", dx=-0.32)
    # d: median of k over the truth, by model and correction (all ventricles, truths and realizations)
    corrs = ("none", "c", "vw", "ck")
    marker = {"none": "o", "c": "s", "vw": "^", "ck": "D"}
    sel = [r for r in rows if r["param"] == "k" and r["design"] == "full"]
    models = ["3D"] + list(ROM_ORDER)
    y = np.arange(len(models))[::-1].astype(float)
    rng = np.random.default_rng(1)
    for yi, m in zip(y, models):
        for j, corr in enumerate(corrs if m != "3D" else ("none",)):
            v = [100.0 * (r["median"] / r["truth"] - 1.0) for r in sel if r["model"] == m and r["correction"] == corr]
            if not v:
                continue
            dy = 0.0 if m == "3D" else 0.18 * (j - 1.5)
            col = "black" if m == "3D" else MODEL_STYLE[m]["color"]
            d.plot(v, yi + dy + rng.uniform(-0.03, 0.03, len(v)), marker[corr], ms=2.4, color=col,
                   mfc=col if corr == "ck" else "white", mew=0.6, alpha=0.8, zorder=3)
    d.axvline(0.0, color="black", lw=0.8)
    d.set_yticks(y)
    d.set_yticklabels(["3D finite elements"] + [MODEL_STYLE[m]["label"] for m in ROM_ORDER])
    d.tick_params(axis="y", length=0)
    d.spines["left"].set_visible(False)
    d.set_xlabel("posterior median of $k$ / truth $-$ 1 (%)")
    d.set_title(f"All ventricles, {len({r['n_true'] for r in sel})} test exponents")
    hs = [d.plot([], [], marker[k], ms=3, color="0.3", mfc="0.3" if k == "ck" else "white")[0] for k in corrs]
    d.legend(hs, [CORR_LABEL[k] for k in corrs], loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4,
             handletextpad=0.3, columnspacing=1.2)
    panel_letter(d, "d", dx=-0.27)
    # e: Hellinger distance of the posterior of k to the 3D posterior
    for yi, m in zip(y[1:], ROM_ORDER):
        for j, corr in enumerate(corrs):
            v = [r["hellinger_marg"] for r in sel if r["model"] == m and r["correction"] == corr]
            if v:
                col = MODEL_STYLE[m]["color"]
                e.plot([np.median(v)], [yi + 0.18 * (j - 1.5)], marker[corr], ms=3.2, color=col,
                       mfc=col if corr == "ck" else "white", mew=0.7, zorder=3)
                e.plot([min(v), max(v)], [yi + 0.18 * (j - 1.5)] * 2, color=col, lw=0.6, alpha=0.6, zorder=2)
    e.set_xlim(0.0, 1.04)   # the markers at H = 1 whole
    e.set_yticks(y[1:])
    e.set_yticklabels([])
    e.set_ylim(d.get_ylim())
    e.tick_params(axis="y", length=0)
    e.spines["left"].set_visible(False)
    e.set_xlabel("Hellinger distance to 3D")
    e.set_title("Posterior of $k$ vs. 3D")
    panel_letter(e, "e", dx=-0.1)
    handles, labels = b.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=7, bbox_to_anchor=(0.5, 1.0), handlelength=2.0,
               columnspacing=1.0)
    return fig, save(fig, name)


# --- cohort of published hearts (a report of its own; not in the paper) -------------

COHORT = os.path.join(RESULTS, "cohort3")
COHORT_GROUP = {
    "strocchi": ("Strocchi et al. 2020, heart failure (CT)", "#D55E00"),
    "rodero_ct": ("Rodero et al. 2021, healthy (CT)", "#0072B2"),
    "rodero_ssm": ("Rodero et al. 2021, shape model (mean, $\\pm$2 SD)", "#56B4E9"),
    "ukb": ("Ugurlu et al. 2025, UK Biobank group means", "#009E73"),
    "pfaller": ("Pfaller et al. 2019", "#CC79A7"),
}
COHORT_TOP = {"both": 30.0, "lv": 30.0, "rv": 10.0}
# the pericardial and basal condition of the 3D runs in the cohort's figures
# (hpc/make_specs.py BC_MODELS; "fixed": the rings at the valves fixed)
COHORT_BC = "pf19"


def save_cohort(fig, name):
    """The cohort's figures go to results/cohort3/figures (PDF, and PNG for the report)."""
    d = os.path.join(COHORT, "figures")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, name + ".pdf")
    fig.savefig(path, metadata={"CreationDate": None})
    fig.savefig(path[:-4] + ".png", dpi=200, metadata={"Software": None})
    return path


def read_cohort(name):
    path = os.path.join(COHORT, name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if v in ("True", "False"):
                r[k] = v == "True"
            else:
                try:
                    r[k] = float(v) if v not in ("",) else np.nan
                except ValueError:
                    pass
    return rows


def cohort_legend(fig, groups, extra=(), y=0.0, ncol=3):
    h = [plt.Line2D([], [], ls="", marker="o", ms=4, color=COHORT_GROUP[g][1]) for g in groups if g in COHORT_GROUP]
    lab = [COHORT_GROUP[g][0] for g in groups if g in COHORT_GROUP]
    for handle, label in extra:
        h.append(handle)
        lab.append(label)
    fig.legend(h, lab, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, y), fontsize=7)


def fig_cohort_geometry():
    """The published hearts in the space of the descriptors. a, equivalent
    aspect of the left ventricle against its wall ratio Vw/V0, with the nine
    idealized ventricles of tier 2 (crosses) and the region of their map; b,
    RV-to-LV cavity volume against the septal curvature of the TriSeg
    reference (relative to the LV free wall: 1 circular, 0 flat)."""
    hearts = read_cohort("hearts.csv")
    if not hearts:
        return None
    groups = [g for g in COHORT_GROUP if any(h["group"] == g for h in hearts)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 3.3))
    a.add_patch(plt.Rectangle((1.5, 1.0), 1.0, 2.0, fill=False, ec="0.6", lw=0.8, ls="--", zorder=1))
    A, X = np.meshgrid((1.5, 2.0, 2.5), (1.0, 2.0, 3.0))
    a.plot(A.ravel(), X.ravel(), "x", color="0.4", ms=5, mew=1.0, zorder=2)
    for g in groups:
        sel = [h for h in hearts if h["group"] == g]
        col = COHORT_GROUP[g][1]
        a.plot([h["aspect_eq"] for h in sel], [h["x_lv"] for h in sel], "o", ms=3.2, color=col, alpha=0.8,
               mec="white", mew=0.3, zorder=3)
        b.plot([h["kappa_sw"] for h in sel], [h["rv_lv"] for h in sel], "o", ms=3.2, color=col, alpha=0.8,
               mec="white", mew=0.3, zorder=3)
    a.set_xlabel("equivalent aspect of the LV cavity")
    a.set_ylabel("LV wall ratio $V_w/V_0$")
    a.set_title(f"{len(hearts)} hearts")
    b.set_xlabel("septal curvature / LV free-wall curvature")
    b.set_ylabel("RV / LV cavity volume")
    b.axvline(0.0, color="0.7", lw=0.8)
    panel_letter(a, "a")
    panel_letter(b, "b")
    cohort_legend(fig, groups, [(plt.Line2D([], [], ls="", marker="x", color="0.4"), "tier 2 (idealized)")])
    fig.subplots_adjust(left=0.09, right=0.98, top=0.9, bottom=0.3, wspace=0.3)
    return fig, save_cohort(fig, "cohort_geometry")


def cohort_strip(ax, rows, models, metric="err_dV", scale=100.0, bands=None):
    """One row per model, wall A above and B below, points coloured by source,
    the median as a bar; bands: {(model, wall): (lo, hi)} drawn grey behind."""
    y = np.arange(len(models))[::-1].astype(float)
    rng = np.random.default_rng(5)
    for yi, m in zip(y, models):
        for wall, dy in (("A", 0.18), ("B", -0.18)):
            if bands and (m, wall) in bands:
                lo, hi = bands[(m, wall)]
                ax.plot([scale * lo, scale * hi], [yi + dy] * 2, color="0.86", lw=6.0, solid_capstyle="butt",
                        zorder=1)
            sel = [r for r in rows if r["model"] == m and r["wall"] == wall and np.isfinite(r[metric])]
            if not sel:
                continue
            v = np.array([scale * r[metric] for r in sel])
            cols = [COHORT_GROUP.get(r.get("group"), ("", "0.5"))[1] for r in sel]
            ax.scatter(v, yi + dy + rng.uniform(-0.09, 0.09, len(v)), s=5, c=cols, alpha=0.7, lw=0,
                       marker="o" if wall == "A" else "s", zorder=3)
            ax.plot([np.median(v)] * 2, [yi + dy - 0.14, yi + dy + 0.14], color="black", lw=1.6, zorder=4)
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([MODEL_STYLE[m]["label"] for m in models])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, len(models) - 0.4)


def cohort_rows(load, cavity, level=None, bc=None):
    fwd = read_cohort("forward.csv")
    hearts = read_cohort("hearts.csv") or []
    if not fwd:
        return None
    grp = {h["heart"]: h["group"] for h in hearts}
    level = COHORT_TOP[load] if level is None else level
    bc = COHORT_BC if bc is None else bc
    out = [r for r in fwd if r["load"] == load and r["cavity"] == cavity and r["P_mmHg"] == level
           and r.get("bc", "fixed") == bc]
    for r in out:
        r["group"] = grp.get(r["heart"])
    return out


def fig_cohort_errors():
    """Both cavities loaded (P_RV = P_LV / 3), base fixed: a, error of the LV
    filling volume at 30 mmHg of every model in every published heart (wall A:
    circles, above; wall B: squares, below; black bars: medians), against the
    range of the nine idealized ventricles of tier 2 (grey); b, error of the RV
    filling of TriSeg with the three closures of the cut base."""
    lv = cohort_rows("both", "lv")
    if not lv:
        return None
    rv = cohort_rows("both", "rv")
    t2 = [r for r in (read_forward() or []) if r["base"] == "fixed" and r["P_mmHg"] == 30.0]
    bands = {}
    for r in t2:
        k = (r["model"], r["wall"])
        lo, hi = bands.get(k, (np.inf, -np.inf))
        bands[k] = (min(lo, r["err_dV"]), max(hi, r["err_dV"]))
    fig = plt.figure(figsize=(FULL, 3.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1.0], wspace=0.55)
    a, b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    cohort_strip(a, lv, ["triseg"] + ROM_ORDER + ["klotz"], bands=bands)
    a.set_xlabel("error of the LV filling volume at 30 mmHg (%)")
    n = len({r["heart"] for r in lv})
    a.set_title(f"LV, {n} hearts")
    panel_letter(a, "a", dx=-0.45)
    cohort_strip(b, rv, TRISEG)
    b.set_yticklabels([{"triseg": "dead area", "triseg_open": "openings", "triseg_nodead": "none"}[m]
                       for m in TRISEG])
    b.set_xlabel("error of the RV filling at 10 mmHg (%)")
    b.set_title("TriSeg, RV (closure of the base)")
    panel_letter(b, "b", dx=-0.42)
    groups = [g for g in COHORT_GROUP if any(r["group"] == g for r in lv)]
    cohort_legend(fig, groups, [(plt.Line2D([], [], ls="", marker="o", color="0.4", ms=3), "wall A"),
                                (plt.Line2D([], [], ls="", marker="s", color="0.4", ms=3), "wall B"),
                                (plt.Line2D([], [], color="0.86", lw=6), "tier 2, range")], ncol=4)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.9, bottom=0.3)
    return fig, save_cohort(fig, "cohort_errors")


def fig_cohort_map():
    """Does the tier-2 map predict the published hearts? Error of the LV
    filling volume at 30 mmHg (both cavities loaded) of each LV model against
    the error that the map of the nine idealized ventricles predicts at the
    heart's equivalent aspect and wall ratio (bilinear, extended linearly);
    filled: inside the map, open: outside; circles wall A, squares wall B."""
    rows = [r for r in (read_cohort("map.csv") or []) if r.get("bc", "fixed") == COHORT_BC]
    if not rows:
        return None
    fig, axs = plt.subplots(2, 3, figsize=(FULL, 4.9))
    for ax, m in zip(axs.ravel(), ROM_ORDER):
        sel = [r for r in rows if r["model"] == m and np.isfinite(r["err_dV"])]
        lim = []
        for r in sel:
            col = COHORT_GROUP.get(r["group"], ("", "0.5"))[1]
            ax.plot(100 * r["err_dV_t2map"], 100 * r["err_dV"], "o" if r["wall"] == "A" else "s", ms=3.0,
                    mec=col, mfc=col if r["inside_map"] else "white", mew=0.7, alpha=0.8)
            lim += [100 * r["err_dV_t2map"], 100 * r["err_dV"]]
        if lim:
            lo, hi = min(lim), max(lim)
            pad = 0.05 * (hi - lo + 1e-9)
            ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="black", lw=0.8, zorder=1)
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(lo - pad, hi + pad)
            e = np.array([r["err_dV"] - r["err_dV_t2map"] for r in sel])
            ax.text(0.04, 0.96, f"rms {100 * np.sqrt(np.mean(e ** 2)):.1f} %", transform=ax.transAxes,
                    va="top", fontsize=7)
        ax.set_box_aspect(1.0)
        ax.set_title(MODEL_STYLE[m]["label"])
    for ax in axs[1]:
        ax.set_xlabel("tier-2 map (%)")
    for ax in axs[:, 0]:
        ax.set_ylabel("3D (%)")
    groups = [g for g in COHORT_GROUP if any(r["group"] == g for r in rows)]
    cohort_legend(fig, groups, [(plt.Line2D([], [], ls="", marker="o", mfc="white", mec="0.4", ms=3),
                                 "outside the map")])
    fig.subplots_adjust(left=0.09, right=0.98, top=0.94, bottom=0.17, hspace=0.45, wspace=0.35)
    return fig, save_cohort(fig, "cohort_map")


def fig_cohort_rv():
    """The right ventricle loaded alone (to 10 mmHg, P_LV = 0): a, error of
    the RV filling of the single-chamber models (RV cavity and free wall) and
    of TriSeg; b, change of the LV volume, 3D against TriSeg (no dead area)."""
    rv = cohort_rows("rv", "rv")
    if not rv:
        return None
    lv = cohort_rows("rv", "lv")
    fig = plt.figure(figsize=(FULL, 3.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1.0], wspace=0.5)
    a, b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    cohort_strip(a, rv, TRISEG + ROM_ORDER)
    a.set_xlabel("error of the RV filling at 10 mmHg (%)")
    a.set_title(f"RV alone, {len({r['heart'] for r in rv})} hearts")
    panel_letter(a, "a", dx=-0.45)
    lim = []
    for r in lv:
        if r["model"] != "triseg_nodead" or not np.isfinite(r["Vrom_mL"]):
            continue
        col = COHORT_GROUP.get(r["group"], ("", "0.5"))[1]
        d3, dr = r["V3D_mL"] - r["V0_mL"], r["Vrom_mL"] - r["V0_mL"]
        b.plot(d3, dr, "o" if r["wall"] == "A" else "s", ms=3.0, color=col, alpha=0.8)
        lim += [d3, dr]
    if lim:
        lo, hi = min(lim + [0.0]), max(lim + [0.0])
        b.plot([lo, hi], [lo, hi], color="black", lw=0.8)
    b.set_box_aspect(1.0)
    b.set_xlabel("3D: LV volume change (mL)")
    b.set_ylabel("TriSeg (mL)")
    b.set_title("LV, septal shift")
    panel_letter(b, "b", dx=-0.35)
    groups = [g for g in COHORT_GROUP if any(r["group"] == g for r in rv)]
    cohort_legend(fig, groups, ncol=3)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.9, bottom=0.27)
    return fig, save_cohort(fig, "cohort_rv")


COHORT_BC_LABEL = {"pf19": "Pfaller 2019", "st20": "Strocchi 2020", "fe23": "Fedele 2023",
                   "re22": "Regazzoni 2022", "br24": "Brown 2024", "contact": "contact",
                   "fixed": "fixed rings"}


def fig_cohort_bc():
    """Both cavities loaded (P_RV = P_LV / 3): the 3D filling volume at 30
    mmHg (a, LV) and 10 mmHg (b, RV) under each pericardial and basal condition,
    relative to the median over the conditions of the same heart and wall;
    circles wall A, squares wall B, the median of the hearts as a bar."""
    rows = read_cohort("bc3d.csv")
    hearts = read_cohort("hearts.csv") or []
    if not rows:
        return None
    grp = {h["heart"]: h["group"] for h in hearts}
    bcs = [b for b in COHORT_BC_LABEL if any(r["bc"] == b for r in rows)]
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 0.42 * len(bcs) + 1.3), sharey=True)
    rng = np.random.default_rng(5)
    y = np.arange(len(bcs))[::-1].astype(float)
    for ax, cav, letter in zip(axs, ("lv", "rv"), "ab"):
        for yi, b in zip(y, bcs):
            for wall, dy in (("A", 0.18), ("B", -0.18)):
                sel = [r for r in rows if r["bc"] == b and r["wall"] == wall and r["cavity"] == cav
                       and r["load"] == "both" and np.isfinite(r["rel_to_median"])]
                if not sel:
                    continue
                v = np.array([100 * r["rel_to_median"] for r in sel])
                cols = [COHORT_GROUP.get(grp.get(r["heart"]), ("", "0.5"))[1] for r in sel]
                ax.scatter(v, yi + dy + rng.uniform(-0.09, 0.09, len(v)), s=5, c=cols, alpha=0.7, lw=0,
                           marker="o" if wall == "A" else "s", zorder=3)
                ax.plot([np.median(v)] * 2, [yi + dy - 0.14, yi + dy + 0.14], color="black", lw=1.6, zorder=4)
        ax.axvline(0.0, color="black", lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels([COHORT_BC_LABEL[b] for b in bcs])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel(f"3D {cav.upper()} volume at {30 if cav == 'lv' else 10} mmHg,\nchange from the median (%)")
        panel_letter(ax, letter, dx=-0.08 if letter == "b" else -0.45)
    groups = [g for g in COHORT_GROUP if any(grp.get(r["heart"]) == g for r in rows)]
    cohort_legend(fig, groups, ncol=3)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.95, bottom=0.3)
    return fig, save_cohort(fig, "cohort_bc")


def fig_cohort_descriptors(models=("thick_sphere", "thick_cylinder", "triseg"), wall="A"):
    """Error of the LV filling volume at 30 mmHg (both cavities loaded, wall
    A) of three models against the four descriptors of each heart."""
    rows = cohort_rows("both", "lv")
    hearts = read_cohort("hearts.csv")
    if not rows or not hearts:
        return None
    H = {h["heart"]: h for h in hearts}
    desc = [("aspect_eq", "equivalent aspect"), ("x_lv", "LV wall ratio"), ("rv_lv", "RV / LV volume"),
            ("kappa_sw", "septal curvature (rel.)")]
    fig, axs = plt.subplots(len(models), len(desc), figsize=(FULL, 1.8 * len(models) + 0.8), sharey="row")
    for i, m in enumerate(models):
        sel = [r for r in rows if r["model"] == m and r["wall"] == wall and np.isfinite(r["err_dV"])
               and r["heart"] in H]
        for j, (k, label) in enumerate(desc):
            ax = axs[i, j]
            for r in sel:
                ax.plot(H[r["heart"]][k], 100 * r["err_dV"], "o", ms=2.6, alpha=0.8,
                        color=COHORT_GROUP.get(H[r["heart"]]["group"], ("", "0.5"))[1])
            if i == len(models) - 1:
                ax.set_xlabel(label)
            if j == 0:
                ax.set_ylabel(f"{MODEL_STYLE[m]['label']}\nerror (%)")
    groups = [g for g in COHORT_GROUP if any(h["group"] == g for h in hearts)]
    cohort_legend(fig, groups)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.97, bottom=0.2, hspace=0.35, wspace=0.12)
    return fig, save_cohort(fig, "cohort_descriptors")


FIGURES_BY_GROUP = {
    "methods": [fig_geometry],   # the geometries of tiers 2 to 4
    "tier1":[fig_sphere_verification, fig_land_p2],   # verification against 3D
    "tier2": [fig_lv_forward, fig_lv_inference, fig_biv,  # idealized left ventricles and BiV heart
              lambda: fig_lv_forward(wall="B"), lambda: fig_lv_inference(wall="B")],
    "tier3": [fig_patients],  # patient-specific ventricles
    "tier4": [fig_phantoms, fig_published],  # experiments
    "uq": [fig_uq],  # one 3D run corrects the reduced models for cheap posteriors
    # the cohort of published hearts: a report of its own, figures in results/cohort3/figures
    "cohort3": [fig_cohort_geometry, fig_cohort_bc, fig_cohort_errors, fig_cohort_map, fig_cohort_rv,
                fig_cohort_descriptors],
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
