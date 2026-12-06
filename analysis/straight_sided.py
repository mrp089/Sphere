"""Cavity volume of straight-sided meshes of the tier-2 ellipsoids.

The patient meshes of tier 3 are straight-sided quadratic tetrahedra at
3 mm: their boundary is the flat-faceted surface through the nodes of the
remeshed surface. This script meshes the nine truncated ellipsoids of tier 2
with linear geometry at the same size and compares the enclosed cavity
volume with the exact volume of the truncated ellipsoid:

    python analysis/straight_sided.py

writes results/summary/straight_sided.csv (aspect, wall ratio, straight-sided
and exact cavity volume, relative difference).
"""
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "fem"))
sys.path.insert(0, os.path.join(ROOT, "hpc"))
import meshes as Me  # noqa: E402
from make_specs import lv_geometry  # noqa: E402

H = 3e-3          # mesh size of the tier-3 meshes
OUT = os.path.join(ROOT, "results", "summary", "straight_sided.csv")


def cavity_volume(points, tri, z_b):
    """Volume enclosed by the endocardial triangles and the base plane z = z_b
    (the lid adds nothing: its points have zero height above the plane)."""
    p = points - np.array([0.0, 0.0, z_b])
    a, b, c = p[tri[:, 0]], p[tri[:, 1]], p[tri[:, 2]]
    return abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0


def main():
    rows = []
    for aspect in (1.5, 2.0, 2.5):
        for x in (1.0, 2.0, 3.0):
            g = lv_geometry(50e-6, x, aspect, 0.3)
            m = Me.lv_ellipsoid(g["rs_i"], g["rl_i"], g["rs_o"], g["rl_o"], g["z_b"], H, order=1)
            tri = m["faces"]["endo"][0][:, :3]
            V = cavity_volume(m["points"], tri, g["z_b"])
            Vex = Me.ellipsoid_volume(g["rs_i"], g["rl_i"], g["z_b"])
            rows.append(dict(aspect=aspect, x=x, h_mm=1e3 * H, V_straight_mL=1e6 * V, V_exact_mL=1e6 * Vex,
                             rel_diff=V / Vex - 1.0))
            print(f"aspect {aspect} x {x}: {1e6 * V:.3f} mL against {1e6 * Vex:.3f} mL, "
                  f"{100 * (V / Vex - 1):+.3f} %")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
