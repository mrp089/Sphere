#!/usr/bin/env python3
"""
Perimeter, shape and wall thickness of the unloaded LV chamber cross-sections of the kolawole23
phantoms, for the rounding of the non-circular cross-sections in closure 4 (roadmap, Section 9).
numpy only.

The LV endocardial surface (surface LVendo of the paper's FEBio model, corner nodes of the tri6 faces;
the midside nodes lie on the straight edges) is cut by planes normal to the FE-frame y axis (the long
axis, normal of the apical anchor plate) at the y values of lv_area_profile.csv.  For each cut the
script records the perimeter of the intersection curve and its enclosed area (shoelace over the cut
segments, oriented by the face normals; it reproduces A_chamber_mm2 of lv_area_profile.csv below the
port necks).  The isoperimetric deficit P^2/(4 pi) - A is the area a cross-section would gain by
becoming a circle of the same perimeter; integrated over the chamber below the lowest LV port neck it
is the volume the unloaded chamber could gain by rounding without stretching its endocardium.

The wall thickness of a cross-section is measured in its plane: from the midpoint of every segment of
the LV endocardial cut to the nearest point of the cut through the rest of the boundary of the
silicone (the faces of the tet10 mesh that belong to one element only, less LVendo: the epicardium at
the free wall, the RV endocardium at the septum).  Three averages over the LV perimeter (weighted by
segment length) are written: the mean thickness, the cube root of the mean cube (the bending stiffness
of the cross-section if it bends evenly) and the harmonic counterpart (if the thin parts do the bending).

The deficit is split into the Fourier modes n of the radius about the area centroid, r(theta) = R +
sum_n (a_n cos n theta + b_n sin n theta): to second order the deficit is (pi/2) sum_n (n^2 - 1)(a_n^2 +
b_n^2), and a ring rounds mode n against a bending stiffness proportional to n^2 - 1, so the split sets
how stiff the rounding is.  The shares of modes 2 to 6 and of the rest are written, together with the
ratio of the second-order deficit to the exact one (a check of the expansion).

Input: the raw data of the authors (not in git), one folder per phantom with FEBio_models/model.feb,
at the repository root (as for scripts/kolawole_geometry.py; --raw DIR if moved), and geometry.csv and
ports.csv of data/kolawole23/.
Output: data/kolawole23/lv_perimeter_profile.csv (at the 0.6 mm grid of lv_area_profile.csv) and
data/kolawole23/lv_perimeter_profile_fine.csv (the same columns at 0.15 mm, three cuts between neighbours of
the 0.6 mm grid, which it contains exactly; for the convergence study of the rounding in spheroid_fits.py)
    phantom, y_mm, s_mm (= y - y_apex_endo), P_endo_mm, A_endo_mm2, A_circ_mm2 (= P^2/(4 pi)),
    below_neck (1 if the cut lies below the lowest LV port neck, where the cross-section is the chamber),
    t_mean_mm, t_cube_mm (= <t^3>^(1/3)), t_harm_mm (= <t^-3>^(-1/3)): in-plane LV wall thickness,
    D2_share ... D6_share, D7plus_share: share of the deficit in Fourier mode n of the radius,
    D_fourier_ratio: second-order deficit from the modes over P^2/(4 pi) - A

Usage:  python3 scripts/kolawole_perimeter.py [--raw DIR]
"""
import argparse
import csv
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DATA = os.path.join(REPO, "data", "kolawole23")
DY_FINE = 0.15                   # spacing of the fine profile for the convergence study [mm]
FOLDERS = {"Mg1,s1": "TR13122v2_20%184", "Mg1,s2": "TR13122v2_25%184", "Mg1,s3": "TR13122v2_30%184",
           "Mg2,s1": "TR13121v3_20%184"}


def read_feb(fn):
    """Nodes, named surfaces (tri6) and the corner nodes of the tet10 elements of a FEBio model."""
    txt = open(fn, encoding="latin-1").read()
    nodes = re.search(r"<Nodes[^>]*>(.*?)</Nodes>", txt, re.S).group(1)
    X = np.array([s.split(",") for s in re.findall(r'<node id="\d+">([^<]+)</node>', nodes)], float)
    S = {n: np.array([s.split(",") for s in re.findall(r'<tri6 id="\d+">([^<]+)</tri6>', b)], int) - 1
         for n, b in re.findall(r'<Surface name="([^"]+)">(.*?)</Surface>', txt, re.S)}
    E = np.array([s.split(",")[:4] for b in re.findall(r'<Elements type="tet10"[^>]*>(.*?)</Elements>', txt, re.S)
                  for s in re.findall(r'<elem id="\d+">([^<]+)</elem>', b)], int) - 1
    return X, S, E


def boundary_faces(E, exclude):
    """Corner triangles of the tet faces that belong to one element only, less the faces in exclude."""
    F = np.concatenate([E[:, [0, 1, 2]], E[:, [0, 1, 3]], E[:, [0, 2, 3]], E[:, [1, 2, 3]]])
    _, idx, cnt = np.unique(np.sort(F, axis=1), axis=0, return_index=True, return_counts=True)
    F = F[idx[cnt == 1]]
    n = int(max(F.max(), exclude.max())) + 1
    key = lambda f: (np.sort(f, axis=1).astype(np.int64) * np.array([n * n, n, 1], dtype=np.int64)).sum(1)
    return F[~np.isin(key(F), key(exclude))]


def cut(T, y):
    """Perimeter, enclosed area and segments of the cut of the triangles T (n, 3, 3) by the plane at height y."""
    d = T[:, :, 1] - y
    hit = (d.min(1) < 0) & (d.max(1) > 0)
    T, d = T[hit], d[hit]
    nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    seg = []
    for k in range(len(T)):
        p = [T[k, i] + d[k, i] / (d[k, i] - d[k, j]) * (T[k, j] - T[k, i]) for i, j in ((0, 1), (1, 2), (2, 0)) if d[k, i] * d[k, j] < 0]
        if len(p) == 2:
            if np.dot(np.cross(nrm[k], (0.0, 1.0, 0.0)), p[1] - p[0]) < 0:      # consistent orientation of the curve
                p = p[::-1]
            seg.append(p)
    if not seg:
        return 0.0, 0.0, np.zeros((0, 2, 3))
    s = np.array(seg)
    P = float(np.linalg.norm(s[:, 1] - s[:, 0], axis=1).sum())
    A = 0.5 * float(np.sum(s[:, 0, 0] * s[:, 1, 2] - s[:, 1, 0] * s[:, 0, 2]))
    return P, abs(A), s


def cut_segments(T, y):
    """Unoriented segments of the cut of the triangles T (n, 3, 3) by the plane at height y (vectorized)."""
    d = T[:, :, 1] - y
    hit = (d.min(1) < 0) & (d.max(1) > 0)
    T, d = T[hit], d[hit]
    pts, ok = [], []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        m = d[:, i] * d[:, j] < 0
        f = np.where(m, d[:, i] / np.where(m, d[:, i] - d[:, j], 1.0), 0.0)
        pts.append(T[:, i] + f[:, None] * (T[:, j] - T[:, i]))
        ok.append(m)
    pts, ok = np.stack(pts, 1), np.stack(ok, 1)
    two = ok.sum(1) == 2
    order = np.argsort(~ok[two], axis=1, kind="stable")[:, :2]
    return np.take_along_axis(pts[two], order[:, :, None], axis=1)


def thickness(s_lv, s_out):
    """In-plane distance from the midpoints of the LV segments to the nearest outer segment, and the segment lengths."""
    m = 0.5 * (s_lv[:, 0] + s_lv[:, 1])[:, [0, 2]]
    a, b = s_out[:, 0][:, [0, 2]], s_out[:, 1][:, [0, 2]]
    ab = b - a
    u = np.clip(((m[:, None, :] - a[None]) * ab[None]).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-30)[None], 0.0, 1.0)
    t = np.sqrt(((m[:, None, :] - a[None] - u[..., None] * ab[None]) ** 2).sum(-1)).min(1)
    return np.maximum(t, 1e-3), np.linalg.norm(s_lv[:, 1] - s_lv[:, 0], axis=1)


def modes(s, nmax=48, m=1024):
    """Shares of the isoperimetric deficit in the Fourier modes 2..6 and 7+ of r(theta) about the area
    centroid of the oriented segments s, and the second-order deficit (pi/2) sum (n^2 - 1)|c_n|^2."""
    x0, z0, x1, z1 = s[:, 0, 0], s[:, 0, 2], s[:, 1, 0], s[:, 1, 2]
    cr = x0 * z1 - x1 * z0
    A = 0.5 * cr.sum()
    cx, cz = ((x0 + x1) * cr).sum() / (6 * A), ((z0 + z1) * cr).sum() / (6 * A)
    p = 0.5 * (s[:, 0] + s[:, 1])[:, [0, 2]] - (cx, cz)
    th, r = np.arctan2(p[:, 1], p[:, 0]), np.hypot(p[:, 0], p[:, 1])
    o = np.argsort(th)
    rr = np.interp(np.linspace(-np.pi, np.pi, m, endpoint=False), th[o], r[o], period=2 * np.pi)
    c = np.abs(np.fft.rfft(rr))[: nmax + 1] * 2 / m
    n = np.arange(nmax + 1)
    w = (n**2 - 1) * c**2
    w[:2] = 0.0
    sh = w / w.sum()
    return [*sh[2:7], sh[7:].sum()], 0.5 * np.pi * w.sum()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=REPO, help="folder that holds the raw phantom folders (default: repository root)")
    args = ap.parse_args()
    G = {r["phantom"]: r for r in csv.DictReader(open(os.path.join(DATA, "geometry.csv")))}
    neck = {}
    for r in csv.DictReader(open(os.path.join(DATA, "ports.csv"))):
        if r["ventricle"] == "LV":
            neck[r["phantom"]] = min(neck.get(r["phantom"], np.inf), float(r["y_neck_mm"]))
    prof = {}
    for r in csv.DictReader(open(os.path.join(DATA, "lv_area_profile.csv"))):
        prof.setdefault(r["phantom"], []).append((float(r["y_mm"]), float(r["A_chamber_mm2"])))
    rows, fine = [], []
    for name, folder in FOLDERS.items():
        X, S, E = read_feb(os.path.join(args.raw, folder, "FEBio_models", "model.feb"))
        T = X[S["LVendo"][:, :3]]
        To = X[boundary_faces(E, S["LVendo"][:, :3])]
        y_apex, y_roof = float(G[name]["y_apex_endo_mm"]), float(G[name]["y_roof_endo_mm"])
        A_prof = dict(prof[name])
        ym = [y for y, _ in prof[name] if y_apex + 1e-6 < y < y_roof]          # the grid of lv_area_profile.csv
        grid = [(ym[0] - DY_FINE * j, False) for j in (3, 2, 1) if ym[0] - DY_FINE * j > y_apex + 1e-6]
        for a, b in zip(ym[:-1], ym[1:]):                                       # the fine grid contains it exactly
            grid += [(a, True)] + [(a + (b - a) * j / 4, False) for j in (1, 2, 3)]
        grid += [(ym[-1], True)] + [(ym[-1] + DY_FINE * j, False) for j in (1, 2, 3) if ym[-1] + DY_FINE * j < y_roof]
        dev, Vb, Vgain, tb, s2, rat = [], 0.0, 0.0, [], [], []
        for y, on_main in grid:
            P, A, s = cut(T, y)
            t, w = thickness(s, cut_segments(To, y))
            sh, d2 = modes(s)
            tm, t3, th = (float(np.sum(w * t) / w.sum()), float(np.sum(w * t**3) / w.sum()) ** (1 / 3),
                          float(np.sum(w * t**-3.0) / w.sum()) ** (-1 / 3))
            below = y < neck[name]
            row = [name, f"{y:.2f}", f"{y - y_apex:.2f}", f"{P:.3f}", f"{A:.2f}", f"{P * P / (4 * np.pi):.2f}", int(below),
                   f"{tm:.3f}", f"{t3:.3f}", f"{th:.3f}", *[f"{q:.4f}" for q in sh], f"{d2 / (P * P / (4 * np.pi) - A):.3f}"]
            fine.append(row)
            if not on_main:
                continue
            rows.append(row)
            if below:
                dev.append(abs(A - A_prof[y]))
                Vb += A * 0.6 / 1000
                Vgain += (P * P / (4 * np.pi) - A) * 0.6 / 1000
                tb.append(tm)
                s2.append(sh[0])
                rat.append(d2 / (P * P / (4 * np.pi) - A))
        print(f"{name}: chamber below the port neck {Vb:.2f} mL, isoperimetric reserve {Vgain:.2f} mL; "
              f"|A_cut - A_chamber| median {np.median(dev):.2f} mm^2, max {np.max(dev):.1f} mm^2; "
              f"{len(To)} outer boundary faces, mean wall thickness below the neck {np.min(tb):.1f}-{np.max(tb):.1f} mm (median {np.median(tb):.1f}); "
              f"mode-2 share of the deficit median {np.median(s2):.2f}, second-order / exact deficit median {np.median(rat):.2f} ({np.min(rat):.2f}-{np.max(rat):.2f}); "
              f"{len(grid)} cuts on the fine grid")
    head = ["phantom", "y_mm", "s_mm", "P_endo_mm", "A_endo_mm2", "A_circ_mm2", "below_neck", "t_mean_mm", "t_cube_mm", "t_harm_mm",
            "D2_share", "D3_share", "D4_share", "D5_share", "D6_share", "D7plus_share", "D_fourier_ratio"]
    for fn, rr in [("lv_perimeter_profile.csv", rows), ("lv_perimeter_profile_fine.csv", fine)]:
        with open(os.path.join(DATA, fn), "w", newline="") as f:
            w = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
            w.writerow(head)
            w.writerows(rr)
        print(f"wrote {os.path.join(DATA, fn)} ({len(rr)} rows)")


if __name__ == "__main__":
    main()
