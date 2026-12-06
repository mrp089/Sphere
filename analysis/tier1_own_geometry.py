"""Reduced models on the geometry they assume (tier 1).

On a spherical shell the thick sphere is exact; on an infinitely long closed
cylinder the thick cylinder is. This script inflates each spherical model on
the sphere and the thin cylinder on the cylinder to 30 mmHg with wall A and
compares the filling volume with the exact one: the thick sphere by
quadrature of the exact solution (rom.exact, independent of the blocks) and,
for the cylinders, the thick cylinder block. The difference is the error of
the wall representation alone, without shape or base:

    python analysis/tier1_own_geometry.py

writes results/tier1/own_geometry.csv (family, model, wall ratio, reference
and model volume at 30 mmHg, error of the filling volume).
"""
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rom import exact as E  # noqa: E402
from rom import models as M  # noqa: E402

MMHG = 133.322387415
WALL_A = dict(a=1000.0, b=4.0)
V0 = 50e-6                     # the curves scale with V0; any value gives the same errors
P = 30.0 * MMHG
XS = (1.0, 2.0, 3.0)                # the wall ratios of tier 2
OUT = os.path.join(ROOT, "results", "tier1", "own_geometry.csv")


def volume_at(model, Vw, P):
    V, p = M.pv_curve(model, V0, Vw, WALL_A, 3.2 * V0, n=161, strict=True)
    o = np.argsort(V)
    V, p = V[o], p[o]
    if p[-1] < P:
        raise RuntimeError(f"{model} at Vw/V0 = {Vw / V0}: {p[-1] / MMHG:.1f} mmHg at the largest volume")
    return float(np.interp(P, p, V))


def main():
    rows = []
    for x in XS:
        Vw = x * V0
        ref = E.thick_sphere_volume(P, V0, Vw, WALL_A)
        for m in ("thin_sphere", "one_fiber", "circadapt", "thick_sphere"):
            V = volume_at(m, Vw, P)
            rows.append(dict(family="sphere", model=m, x=x, V_ref_mL=1e6 * ref, V_mL=1e6 * V,
                             err_dV=(V - ref) / (ref - V0)))
        ref = volume_at("thick_cylinder", Vw, P)
        for m in ("thin_cylinder", "thick_cylinder"):
            V = volume_at(m, Vw, P)
            rows.append(dict(family="cylinder", model=m, x=x, V_ref_mL=1e6 * ref, V_mL=1e6 * V,
                             err_dV=(V - ref) / (ref - V0)))
    for r in rows:
        print(f"{r['family']:8s} {r['model']:15s} x {r['x']:.0f}: {100 * r['err_dV']:+6.1f} %")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
