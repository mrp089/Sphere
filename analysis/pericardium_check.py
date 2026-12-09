"""Pictures and a table of the check of the cohort's boundary conditions on
one heart of each group (hpc/make_specs.py CHECK_HEARTS, COHORT_MODEL with
COHORT_CLOSURE): per heart, the pressure-volume curves of both ventricles under
the three loads and both walls, the long-axis section before and after
loading, the stiffness of the pericardial springs and the displacement on the
epicardium, and one table row per run.

    python analysis/pericardium_check.py <results_*.tar.gz or runs folder> ... --out <folder>

The figure functions draw on the current matplotlib style (the caller sets
it); main() sets a plain one when run alone.
"""
import argparse
import csv
import glob
import json
import os
import sys
import tarfile
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "hpc"))
import make_specs as M  # noqa: E402

MMHG = M.MMHG
WALL_COLOR = {"A": "#1f6fb4", "B": "#e3741b"}     # blue and orange: apart in deuteranopia
LOAD_STYLE = {"both": "-", "lv": "--", "rv": ":"}
LOAD_NAME = {"both": "both ventricles", "lv": "LV only", "rv": "RV only"}
GROUP_NAME = {"pfaller": "Pfaller et al. 2019", "strocchi": "Strocchi et al. 2020, CT",
              "rodero_ct": "Rodero et al. 2021, CT", "rodero_ssm": "Rodero et al. 2021, shape-model mean",
              "ukb": "UK Biobank group mean"}
FACE_COLOR = {"epi": "0.25", "lv_endo": "0.25", "rv_endo": "0.25", "base": "0.25"}


def load_runs(paths):
    """Runs of the check from result archives or folders: name -> dict(spec,
    meta, pv (column arrays), surf (arrays of surf.npz or None))."""
    runs, tmp = {}, None
    for p in paths:
        if os.path.isfile(p) and p.endswith((".tar.gz", ".tgz", ".tar.xz")):
            tmp = tmp or tempfile.mkdtemp()
            with tarfile.open(p) as t:
                t.extractall(tmp)
            p = tmp
        for m in glob.glob(os.path.join(p, "**", "meta.json"), recursive=True):
            d = os.path.dirname(m)
            meta = json.load(open(m))
            name = meta["spec"]["name"]
            if not name.startswith("c3_"):
                continue
            rows = list(csv.DictReader(open(os.path.join(d, "pv.csv"))))
            pv = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
            s = os.path.join(d, "surf.npz")
            runs[name] = dict(spec=meta["spec"], meta=meta, pv=pv,
                              surf=dict(np.load(s)) if os.path.exists(s) else None)
    return runs


def last_good(run):
    """Last converged step (the first row of pv.csv is the unloaded state)."""
    n = run["meta"].get("newton", {})
    return int(min(n.get("last_good", len(run["pv"]["step"]) - 1), len(run["pv"]["step"]) - 1))


def frame(surf):
    """Heart frame from the reference surfaces: origin at the apex (the
    epicardial node farthest from the centroid of the base), e_z towards that
    centroid, e_x from the LV towards the RV cavity (centroids of the
    endocardia) normal to e_z, e_y = e_z x e_x. Returns (origin, R) with the
    rows of R the axes."""
    X = surf["points"].astype(float)
    cb = X[np.unique(surf["tri_base"])].mean(axis=0)
    epi = np.unique(surf["tri_epi"])
    apex = X[epi[np.argmax(np.linalg.norm(X[epi] - cb, axis=1))]]
    ez = (cb - apex) / np.linalg.norm(cb - apex)
    d = X[np.unique(surf["tri_rv_endo"])].mean(axis=0) - X[np.unique(surf["tri_lv_endo"])].mean(axis=0)
    ex = d - (d @ ez) * ez
    ex /= np.linalg.norm(ex)
    return apex, np.array([ex, np.cross(ez, ex), ez])


def section(x, tri, axis=1, at=0.0):
    """Segments where the plane x[:, axis] = at cuts the triangles (x in the
    heart frame); returns (n, 2, 3) end points."""
    p = x[tri]
    s = p[:, :, axis] - at
    neg = s < 0
    cut = neg.any(axis=1) & ~neg.all(axis=1)
    p, s, neg = p[cut], s[cut], neg[cut]
    seg = np.zeros((len(p), 2, 3))
    cnt = np.zeros(len(p), int)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        e = np.nonzero(neg[:, a] != neg[:, b])[0]
        w = s[e, a] / (s[e, a] - s[e, b])
        seg[e, np.minimum(cnt[e], 1)] = p[e, a] + w[:, None] * (p[e, b] - p[e, a])
        cnt[e] += 1
    return seg[cnt == 2]


def heart_label(heart):
    g = json.load(open(os.path.join(HERE, "..", "data", "cohort3", "hearts.json")))["groups"].get(heart, "")
    return f"{heart} ({GROUP_NAME.get(g, g)})"


def fig_pv(runs, hearts, path):
    """Pressure-volume curves: a row per heart, the LV and the RV."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(len(hearts), 2, figsize=(7.2, 1.75 * len(hearts) + 0.6), squeeze=False)
    for i, h in enumerate(hearts):
        for j, (pk, vk, side) in enumerate((("P", "V", "LV"), ("P_rv", "V_rv", "RV"))):
            ax = axes[i, j]
            for wall in ("A", "B"):
                for load in M.COHORT_LOADS:
                    r = runs.get(f"c3_{h}_{wall}_{load}_{M.COHORT_MODEL}")
                    if r is None:
                        continue
                    n = last_good(r)
                    V, P = r["pv"][vk][: n + 1] * 1e6, r["pv"][pk][: n + 1] / MMHG
                    ax.plot(V, P, LOAD_STYLE[load], color=WALL_COLOR[wall], lw=1.2)
                    if not r["meta"].get("converged"):
                        ax.plot(V[-1], P[-1], "x", color=WALL_COLOR[wall], ms=5, mew=1.2)
            ax.margins(0.04)
            ax.set_xlabel(f"{side} volume (mL)" if i == len(hearts) - 1 else "")
            ax.set_ylabel(f"{side} pressure (mmHg)")
        axes[i, 0].set_title(heart_label(h), loc="left")
    handles = [Line2D([], [], color=WALL_COLOR[w], lw=1.5, label=f"wall {w}") for w in ("A", "B")]
    handles += [Line2D([], [], color="0.3", ls=LOAD_STYLE[l], lw=1.2, label=LOAD_NAME[l]) for l in M.COHORT_LOADS]
    handles += [Line2D([], [], color="0.3", ls="", marker="x", label="not converged: last converged step")]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.0),
               handlelength=2.2, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path)
    return fig


def fig_sections(runs, hearts, path):
    """Long-axis section through the apex, the base centroid and both cavities:
    reference (grey) and loaded at the last converged step (walls A, B), every
    panel at the same scale, the base motion (fem.post.base_motion) in a band
    below the apex."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    loads = list(M.COHORT_LOADS)
    small = plt.rcParams["legend.fontsize"]
    rows = []                       # per heart: [(panel groups, notes)], bounds
    for h in hearts:
        ref = next((r for r in (runs.get(f"c3_{h}_{w}_{l}_{M.COHORT_MODEL}") for w in "AB" for l in loads)
                    if r is not None and r["surf"] is not None), None)
        if ref is None:
            rows.append(None)
            continue
        o, R = frame(ref["surf"])
        faces = [k[4:] for k in ref["surf"] if k.startswith("tri_")]
        X0 = (ref["surf"]["points"] - o) @ R.T * 1e3
        lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
        panels = []
        for load in loads:
            lines = [("0.6", "-", 0.8, [section(X0, ref["surf"]["tri_" + f])[:, :, [0, 2]] for f in faces])]
            notes = []
            for wall, ls in (("A", "-"), ("B", "--")):
                r = runs.get(f"c3_{h}_{wall}_{load}_{M.COHORT_MODEL}")
                if r is None or r["surf"] is None:
                    continue
                X = (r["surf"]["points"] + r["surf"]["disp"][-1] - o) @ R.T * 1e3
                lines.append((WALL_COLOR[wall], ls, 1.0, [section(X, r["surf"]["tri_" + f])[:, :, [0, 2]] for f in faces]))
                bm = r["meta"].get("base_motion", {})
                if "base_dz" in bm:
                    stop = "" if r["meta"].get("converged") else ", stopped"
                    notes.append((wall, f"{wall}: base {1e3 * bm['base_dz']:+.1f} mm, L/L0 {bm['L_ratio']:.2f}{stop}"))
            for _, _, _, segs in lines:
                for seg in segs:
                    if len(seg):
                        lo = np.minimum(lo, seg.reshape(-1, 2).min(axis=0))
                        hi = np.maximum(hi, seg.reshape(-1, 2).max(axis=0))
            panels.append((lines, notes))
        rows.append((panels, lo, hi))
    W = max(hi[0] - lo[0] for _, lo, hi in filter(None, rows))
    H = max(hi[1] - lo[1] for _, lo, hi in filter(None, rows))
    band = 0.32 * H
    fig, axes = plt.subplots(len(hearts), len(loads), figsize=(7.2, 2.3 * len(hearts) + 0.5), squeeze=False)
    for i, (h, row) in enumerate(zip(hearts, rows)):
        for j, load in enumerate(loads):
            ax = axes[i, j]
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(f"loaded: {LOAD_NAME[load]}", loc="left")
            if j == 0:
                ax.set_ylabel(heart_label(h).replace(" (", "\n("))
            if row is None:
                continue
            panels, lo, hi = row
            lines, notes = panels[j]
            for color, ls, lw, segs in lines:
                for seg in segs:
                    if len(seg):
                        ax.add_collection(LineCollection(seg, colors=color, lw=lw, linestyles=ls))
            xc = 0.5 * (lo[0] + hi[0])
            x0, x1 = xc - 0.52 * W, xc + 0.52 * W
            ax.set_xlim(x0, x1)
            ax.set_ylim(lo[1] - band, lo[1] + 1.02 * H)
            ax.set_aspect("equal", adjustable="box")
            for k, (wall, txt) in enumerate(notes):
                ax.text(x0, lo[1] - (0.42 + 0.33 * k) * band, txt, color=WALL_COLOR[wall], fontsize=small,
                        va="center", ha="left")
            if i == 0 and j == 0:                          # one 20 mm bar: every panel has this scale
                yb = lo[1] - 0.12 * band
                ax.plot([x1 - 20, x1], [yb, yb], color="k", lw=1.5, solid_capstyle="butt")
                ax.text(x1 - 22, yb, "20 mm", ha="right", va="center", fontsize=small)
    handles = [Line2D([], [], color="0.6", lw=1, label="unloaded")]
    handles += [Line2D([], [], color=WALL_COLOR[w], ls=ls, lw=1, label=f"loaded, wall {w}") for w, ls in (("A", "-"), ("B", "--"))]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(path)
    return fig


def _view(ax, X, tri, values, cmap, norm, side):
    """Orthographic view of a surface from -e_x (side -1, the LV free wall) or
    +e_x (side +1, the RV free wall), far triangles first."""
    from matplotlib.collections import PolyCollection
    depth = side * X[tri, 0].mean(axis=1)              # larger: farther from the eye
    order = np.argsort(-depth)
    uv = np.stack([-side * X[:, 1], X[:, 2]], axis=1)  # e_y to the right seen from -e_x
    pc = PolyCollection(uv[tri[order]], array=values[order], cmap=cmap, norm=norm, edgecolors="face", linewidths=0.2)
    ax.add_collection(pc)
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.margins(0.03)
    ax.set_axis_off()
    return pc


def fig_surfaces(runs, hearts, path, load="both", wall="A"):
    """Stiffness of the pericardial springs on the unloaded epicardium and the
    displacement on the loaded one, seen on the LV and on the RV side."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize
    fig, axes = plt.subplots(len(hearts), 4, figsize=(7.2, 1.9 * len(hearts) + 0.9), squeeze=False)
    knorm = LogNorm(1e3, 1e7)
    umax = 0.0
    data = []
    for h in hearts:
        r = runs.get(f"c3_{h}_{wall}_{load}_{M.COHORT_MODEL}")
        data.append(r if r is not None and r["surf"] is not None else None)
        if data[-1] is not None:
            umax = max(umax, 1e3 * np.linalg.norm(r["surf"]["disp"][-1], axis=1).max())
    unorm = Normalize(0.0, umax or 1.0)
    pk = pu = None
    for i, (h, r) in enumerate(zip(hearts, data)):
        if r is None:
            for ax in axes[i]:
                ax.set_axis_off()
            continue
        s = r["surf"]
        o, R = frame(s)
        tri = s["tri_epi"]
        k = s.get("k_epi")
        kf = np.nanmean(k[tri], axis=1) if k is not None else np.full(len(tri), np.nan)
        X0 = (s["points"] - o) @ R.T * 1e3
        X1 = (s["points"] + s["disp"][-1] - o) @ R.T * 1e3
        uf = 1e3 * np.linalg.norm(s["disp"][-1], axis=1)[tri].mean(axis=1)
        if np.isfinite(kf).any():
            pk = _view(axes[i, 0], X0, tri, kf, "viridis", knorm, -1)
            _view(axes[i, 1], X0, tri, kf, "viridis", knorm, +1)
        else:
            for ax in axes[i, :2]:
                ax.set_axis_off()
            axes[i, 0].text(0.5, 0.5, "uniform springs", transform=axes[i, 0].transAxes, ha="center", va="center")
        pu = _view(axes[i, 2], X1, tri, uf, "magma", unorm, -1)
        _view(axes[i, 3], X1, tri, uf, "magma", unorm, +1)
        axes[i, 0].text(0.0, 1.02, heart_label(h), transform=axes[i, 0].transAxes, ha="left", va="bottom")
    for j, t in enumerate(("springs, LV side", "springs, RV side", "displacement, LV side", "displacement, RV side")):
        axes[0, j].text(0.5, 1.22, t, transform=axes[0, j].transAxes, ha="center", va="bottom")
    fig.tight_layout(rect=(0, 0.07, 1, 0.98))
    if pk is not None:
        cax = fig.add_axes([0.08, 0.035, 0.36, 0.012])
        fig.colorbar(pk, cax=cax, orientation="horizontal").set_label("spring stiffness along the normal (Pa/m)")
    if pu is not None:
        cax = fig.add_axes([0.56, 0.035, 0.36, 0.012])
        fig.colorbar(pu, cax=cax, orientation="horizontal").set_label(
            f"displacement (mm), wall {wall}, {LOAD_NAME[load]}")
    fig.savefig(path)
    return fig


def table(runs, path):
    """One row per run: convergence, pressures and volumes reached, base motion."""
    cols = ["run", "heart", "wall", "load", "converged", "last_good", "steps", "P_lv_mmHg", "P_rv_mmHg",
            "V_lv0_mL", "V_lv_mL", "V_rv0_mL", "V_rv_mL", "base_dz_mm", "base_dperp_mm", "apex_dz_mm",
            "L_ratio", "base_tilt_deg", "base_spin_deg", "axis_tilt_deg", "newton_max", "linear_its_mean",
            "t_solve_min", "n_cells"]
    rows = []
    for name in sorted(runs):
        r = runs[name]
        s, m, pv = r["spec"], r["meta"], r["pv"]
        n = last_good(r)
        b = m.get("base_motion", {})
        nw = m.get("newton", {})
        f = lambda x, k=1.0: round(float(x) * k, 4) if x is not None and np.isfinite(x) else None
        rows.append(dict(run=name, heart=s["heart"], wall=s["wall"], load=s["load"], converged=m.get("converged"),
                         last_good=n, steps=len(pv["step"]) - 1, P_lv_mmHg=f(pv["P"][n], 1 / MMHG),
                         P_rv_mmHg=f(pv["P_rv"][n], 1 / MMHG), V_lv0_mL=f(pv["V"][0], 1e6), V_lv_mL=f(pv["V"][n], 1e6),
                         V_rv0_mL=f(pv["V_rv"][0], 1e6), V_rv_mL=f(pv["V_rv"][n], 1e6),
                         base_dz_mm=f(b.get("base_dz"), 1e3), base_dperp_mm=f(b.get("base_dperp"), 1e3),
                         apex_dz_mm=f(b.get("apex_dz"), 1e3), L_ratio=f(b.get("L_ratio")),
                         base_tilt_deg=f(b.get("base_tilt_deg")), base_spin_deg=f(b.get("base_spin_deg")),
                         axis_tilt_deg=f(b.get("axis_tilt_deg")), newton_max=nw.get("max_iterations"),
                         linear_its_mean=f(nw.get("linear_its_mean")), t_solve_min=f(m.get("t_solve"), 1 / 60),
                         n_cells=m.get("n_cells")))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "savefig.dpi": 300, "savefig.bbox": "tight",
                         "axes.spines.top": False, "axes.spines.right": False})
    runs = load_runs(a.paths)
    hearts = [h for h in M.CHECK_HEARTS if any(r["spec"]["heart"] == h for r in runs.values())]
    os.makedirs(a.out, exist_ok=True)
    rows = table(runs, os.path.join(a.out, "pericardium_check.csv"))
    fig_pv(runs, hearts, os.path.join(a.out, "pericardium_check_pv.png"))
    fig_sections(runs, hearts, os.path.join(a.out, "pericardium_check_sections.png"))
    fig_surfaces(runs, hearts, os.path.join(a.out, "pericardium_check_surfaces.png"))
    print(f"{len(rows)} runs, {sum(bool(r['converged']) for r in rows)} converged; hearts {hearts}")


if __name__ == "__main__":
    main()
