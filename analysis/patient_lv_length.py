"""Length of the left ventricular cavity of each prepared patient mesh, for
the equivalent aspect of tier 3.

    python analysis/patient_lv_length.py MESHES [--out results/tier3/lv_length.json]

MESHES is the folder of the prepared meshes that the tier-3 runs use
(t3meshes, fem.patient.save; they stay on Bouchet). The long axis runs from
the apex, the epicardial node farthest from the centroid of the base, to that
centroid (fem.patient.long_axis). The cavity length L_lv is the depth of the
deepest LV endocardial node below the centroid of the LV endocardial rim (its
nodes on the cut base), along the long axis; rim_spread is the extent of the
rim along the axis, a measure of how far the base departs from a plane.
L_epi repeats long_axis_length of results/tier3/geometry.json as a check.
"""
import argparse
import glob
import json
import os

import numpy as np


def lengths(path):
    z = np.load(path, allow_pickle=False)
    P = z["points"]
    base = np.unique(z["face_base"][:, :3])
    cb = P[base].mean(axis=0)
    epi = np.unique(z["face_epi"][:, :3])
    apex = P[epi[np.argmax(np.linalg.norm(P[epi] - cb, axis=1))]]
    ax = (cb - apex) / np.linalg.norm(cb - apex)
    lve = np.unique(z["face_lv_endo"][:, :3])
    rim = np.intersect1d(lve, base)
    c_lv = P[rim].mean(axis=0)
    depth = (c_lv - P[lve]) @ ax
    return dict(L_epi_mm=1e3 * float((cb - apex) @ ax), L_lv_mm=1e3 * float(depth.max()), n_rim=int(len(rim)),
                rim_spread_mm=1e3 * float(np.ptp((P[rim] - c_lv) @ ax)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("meshes")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                  "results", "tier3", "lv_length.json"))
    a = ap.parse_args()
    res = {os.path.basename(p)[:-4]: lengths(p) for p in sorted(glob.glob(os.path.join(a.meshes, "*.npz")))}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {a.out} ({len(res)} hearts)")


if __name__ == "__main__":
    main()
