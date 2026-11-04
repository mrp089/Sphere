#!/usr/bin/env python3
"""
Perimeter of the unloaded LV chamber cross-sections of the kolawole23 phantoms, for the shape
reserve of closure 4 (roadmap, Section 8).  numpy only.

The LV endocardial surface (surface LVendo of the paper's FEBio model, corner nodes of the tri6 faces;
the midside nodes lie on the straight edges) is cut by planes normal to the FE-frame y axis (the long
axis, normal of the apical anchor plate) at the y values of lv_area_profile.csv.  For each cut the
script records the perimeter of the intersection curve and its enclosed area (shoelace over the cut
segments, oriented by the face normals; it reproduces A_chamber_mm2 of lv_area_profile.csv below the
port necks).  The isoperimetric deficit P^2/(4 pi) - A is the area a cross-section would gain by
becoming a circle of the same perimeter; integrated over the chamber below the lowest LV port neck it
is the volume the unloaded chamber could gain by rounding without stretching its endocardium.

Input: the raw data of the authors (not in git), one folder per phantom with FEBio_models/model.feb,
at the repository root (as for scripts/kolawole_geometry.py; --raw DIR if moved), and geometry.csv and
ports.csv of data/kolawole23/.
Output: data/kolawole23/lv_perimeter_profile.csv
    phantom, y_mm, s_mm (= y - y_apex_endo), P_endo_mm, A_endo_mm2, A_circ_mm2 (= P^2/(4 pi)),
    below_neck (1 if the cut lies below the lowest LV port neck, where the cross-section is the chamber)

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
FOLDERS = {"Mg1,s1": "TR13122v2_20%184", "Mg1,s2": "TR13122v2_25%184", "Mg1,s3": "TR13122v2_30%184",
           "Mg2,s1": "TR13121v3_20%184"}


def read_feb_surfaces(fn):
    txt = open(fn, encoding="latin-1").read()
    nodes = re.search(r"<Nodes[^>]*>(.*?)</Nodes>", txt, re.S).group(1)
    X = np.array([s.split(",") for s in re.findall(r'<node id="\d+">([^<]+)</node>', nodes)], float)
    S = {n: np.array([s.split(",") for s in re.findall(r'<tri6 id="\d+">([^<]+)</tri6>', b)], int) - 1
         for n, b in re.findall(r'<Surface name="([^"]+)">(.*?)</Surface>', txt, re.S)}
    return X, S


def cut(T, y):
    """Perimeter and enclosed area of the cut of the triangles T (n, 3, 3) by the plane at height y."""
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
        return 0.0, 0.0
    s = np.array(seg)
    P = float(np.linalg.norm(s[:, 1] - s[:, 0], axis=1).sum())
    A = 0.5 * float(np.sum(s[:, 0, 0] * s[:, 1, 2] - s[:, 1, 0] * s[:, 0, 2]))
    return P, abs(A)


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
    rows = []
    for name, folder in FOLDERS.items():
        X, S = read_feb_surfaces(os.path.join(args.raw, folder, "FEBio_models", "model.feb"))
        T = X[S["LVendo"][:, :3]]
        y_apex, y_roof = float(G[name]["y_apex_endo_mm"]), float(G[name]["y_roof_endo_mm"])
        dev, Vb, Vgain = [], 0.0, 0.0
        for y, A_prof in prof[name]:
            if y <= y_apex + 1e-6 or y >= y_roof:
                continue
            P, A = cut(T, y)
            below = y < neck[name]
            rows.append([name, f"{y:.2f}", f"{y - y_apex:.2f}", f"{P:.3f}", f"{A:.2f}", f"{P * P / (4 * np.pi):.2f}", int(below)])
            if below:
                dev.append(abs(A - A_prof))
                Vb += A * 0.6 / 1000
                Vgain += (P * P / (4 * np.pi) - A) * 0.6 / 1000
        print(f"{name}: chamber below the port neck {Vb:.2f} mL, isoperimetric reserve {Vgain:.2f} mL; "
              f"|A_cut - A_chamber| median {np.median(dev):.2f} mm^2, max {np.max(dev):.1f} mm^2")
    fn = os.path.join(DATA, "lv_perimeter_profile.csv")
    with open(fn, "w", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        w.writerow(["phantom", "y_mm", "s_mm", "P_endo_mm", "A_endo_mm2", "A_circ_mm2", "below_neck"])
        w.writerows(rows)
    print(f"wrote {fn} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
