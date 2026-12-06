"""Tier 2: forward predictions of the reduced-order models for the idealized
left ventricles against the 3D ground truth.

    python analysis/tier2.py

For every 3D run results/3d/t2_lv_*/ the reduced-order models get the
unloaded cavity and wall volume of the 3D geometry and the same wall law
(no calibration); the single-beat EDPVR of Klotz et al. (2006) gets the 3D
volume at 20 mmHg. Writes results/tier2/forward.csv: one row per case,
model and pressure level with the volumes and the errors

    err_V  = V_rom / V_3D - 1              (volume at equal pressure)
    err_dV = (V_rom - V_3D) / (V_3D - V0)  (relative to the filling volume)
    err_P  = P_rom / P_3D - 1              (pressure at equal volume)
"""
import csv
import glob
import json
import os
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rom import models as M  # noqa: E402

RES3D = os.path.join(ROOT, "results", "3d")
OUT = os.path.join(ROOT, "results", "tier2")
LEVELS = np.array([5.0, 10.0, 15.0, 20.0, 25.0, 30.0])  # mmHg
MECHANISTIC = [m for m in M.MODELS if m != "edpvr"]


def read_case(d):
    with open(os.path.join(d, "meta.json")) as f:
        meta = json.load(f)
    with open(os.path.join(d, "pv.csv")) as f:
        rows = list(csv.DictReader(f))
    return meta, {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def klotz_curve(V0_unused, V_m, P_m, V):
    """Single-beat EDPVR (Klotz et al. 2006) through (V_m, P_m) [mL, mmHg]:
    V0 = V_m (0.6 - 0.006 P_m), V30 = V0 + (V_m - V0)/(P_m/An)^(1/Bn),
    P = alpha V^beta with beta from (V30, 30 mmHg) and (V_m, P_m)."""
    An, Bn = 27.78, 2.76
    V0k = V_m * (0.6 - 0.006 * P_m)
    V30 = V0k + (V_m - V0k) / (P_m / An) ** (1.0 / Bn)
    beta = np.log(P_m / 30.0) / np.log(V_m / V30)
    alpha = 30.0 / V30**beta
    return alpha * np.asarray(V) ** beta


def monotone(V, P):
    keep = np.concatenate([[True], np.diff(V) > 0])
    return V[keep], P[keep]


def case_rows(d):
    meta, c = read_case(d)
    s = meta["spec"]
    V0, Vw = meta["V0"], meta["Vw"]
    V3, P3 = monotone(c["V"], c["P"])
    v_of_p = PchipInterpolator(P3, V3)
    p_of_v = PchipInterpolator(V3, P3)
    levels = LEVELS[LEVELS * M.MMHG <= P3.max() * (1 + 1e-9)]
    V3_lv = v_of_p(levels * M.MMHG)
    base = dict(case=s["name"], aspect=s.get("aspect"), x=s.get("x"), wall=s.get("wall"),
                base=s.get("base"), V0_mL=1e6 * V0, Vw_mL=1e6 * Vw)
    rows = []
    for m in MECHANISTIC:
        V_max = 1.15 * V3.max()
        for _ in range(6):  # a softer model needs a larger volume to reach the top level
            Vr, Pr = monotone(*M.pv_curve(m, V0, Vw, s["material"], V_max, n=121,
                                          alpha=tuple(s.get("alpha", (60.0, -60.0)))))
            if Pr.max() >= levels.max() * M.MMHG:
                break
            V_max = V0 + 1.5 * (V_max - V0)
        vr = np.interp(levels * M.MMHG, Pr, Vr, right=np.nan)
        vr = np.where(np.isnan(vr), vr, PchipInterpolator(Pr, Vr)(np.minimum(levels * M.MMHG, Pr.max())))
        pr = np.interp(V3_lv, Vr, Pr, right=np.nan)
        for lv, v3, v, p in zip(levels, V3_lv, vr, pr):
            rows.append(dict(base, model=m, P_mmHg=lv, V3D_mL=1e6 * v3, Vrom_mL=1e6 * v,
                             err_V=v / v3 - 1.0, err_dV=(v - v3) / (v3 - V0),
                             err_P=p / (lv * M.MMHG) - 1.0))
    # single-beat EDPVR through the 3D point at 20 mmHg
    V20 = 1e6 * float(v_of_p(20.0 * M.MMHG))
    Vg = np.linspace(0.5 * V20, 1.6 * V20, 2001)
    Pk = klotz_curve(None, V20, 20.0, Vg)
    for lv, v3 in zip(levels, V3_lv):
        v = float(np.interp(lv, Pk, Vg))
        p = float(klotz_curve(None, V20, 20.0, 1e6 * v3))
        rows.append(dict(base, model="klotz", P_mmHg=lv, V3D_mL=1e6 * v3, Vrom_mL=v,
                         err_V=v / (1e6 * v3) - 1.0, err_dV=(v - 1e6 * v3) / (1e6 * (v3 - V0)),
                         err_P=p / lv - 1.0))
    return rows


def main():
    rows = []
    for d in sorted(glob.glob(os.path.join(RES3D, "t2_lv_*"))):
        if os.path.exists(os.path.join(d, "pv.csv")):
            rows += case_rows(d)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "forward.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "rows")


if __name__ == "__main__":
    main()
