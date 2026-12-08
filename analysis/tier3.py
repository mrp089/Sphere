"""Tier 3, and the idealized biventricular hearts of tier 2: forward
predictions of the reduced models for biventricular hearts against the 3D
ground truth.

    python analysis/tier3.py

For every 3D run results/3d/t3_*/ and results/3d/t2_biv_*/:
- the left-ventricular models get the unloaded LV cavity volume and the LV
  wall volume (free wall and septum) and predict the LV volume at the LV
  pressure; the RV pressure does not enter them;
- TriSeg gets both unloaded cavity volumes and the wall volumes of the LV
  free wall, the septum and the RV free wall, with the measured midwall areas
  closing the reference (rom/triseg.py), and predicts both volumes at both
  pressures; as in CircAdapt, whose free walls carry the valve orifices as
  non-contractile area (AmDead; Arts et al. 2012), each free-wall cap also
  spans the part of the base that closes its cavity's midwall surface
  (model triseg; fem.meshes.base_dead_areas); model triseg_nodead closes
  the caps with the myocardium alone and model triseg_open with the cavity
  openings alone (sensitivity);
- the geometry of each heart comes from results/tier3/geometry.json
  (analysis/biv_geometry.py: one septum definition for the idealized and the
  patient hearts), the cavity volumes from the 3D mesh of the run;
- the single-beat EDPVR of Klotz et al. (2006) gets the 3D LV volume at
  20 mmHg.
All models use the wall law of the 3D case without calibration. Writes
results/tier3/forward.csv: one row per case, cavity, model and pressure
level (LV pressure 5 to 30 mmHg, the RV pressure in the ratio of the case)
with the volumes and the errors

    err_V  = V_rom / V_3D - 1                (volume at equal pressures)
    err_dV = (V_rom - V_3D) / (V_3D - V0)    (relative to the 3D filling)
    dV_mL  = V_rom - V_3D                    (for the RV of LV-only loading,
                                              whose filling is small)
results/tier3/triseg_reference.csv with the TriSeg reference composites of
every heart (misfit of the measured midwall areas, wall thickness, dead
areas), results/tier3/triseg_curves.csv with the TriSeg volumes at every
1 mmHg of LV pressure (the RV pressure in the ratio of the case), and
results/tier3/patients.csv with, for every imaged heart and wall, the
equivalent aspect (the truncated spheroid of tier 2 with the cavity length of
results/tier3/lv_length.json and the cavity volume), the wall ratio, and per
model the error at 30 mmHg against 3D and the error of the tier-2 map at
that aspect and wall ratio (fixed base, same wall).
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
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from rom import models as M  # noqa: E402
from rom import triseg  # noqa: E402
from tier2 import klotz_curve, monotone, LEVELS, MECHANISTIC  # noqa: E402

RES3D = os.path.join(ROOT, "results", "3d")
OUT = os.path.join(ROOT, "results", "tier3")


def read_case(d):
    with open(os.path.join(d, "meta.json")) as f:
        meta = json.load(f)
    with open(os.path.join(d, "pv.csv")) as f:
        rows = list(csv.DictReader(f))
    return meta, {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def lv_rows(base, s, V0, Vw, P3, V3, levels):
    """LV models and the EDPVR at the LV pressure levels."""
    v_of_p = PchipInterpolator(P3, V3)
    V3_lv = v_of_p(levels * M.MMHG)
    rows = []
    for m in MECHANISTIC:
        V_max = 1.15 * V3.max()
        for _ in range(6):
            Vr, Pr = monotone(*M.pv_curve(m, V0, Vw, s["material"], V_max, n=121,
                                          alpha=tuple(s.get("alpha", (60.0, -60.0)))))
            if Pr.max() >= levels.max() * M.MMHG:
                break
            V_max = V0 + 1.5 * (V_max - V0)
        vr = np.interp(levels * M.MMHG, Pr, Vr, right=np.nan)
        vr = np.where(np.isnan(vr), vr, PchipInterpolator(Pr, Vr)(np.minimum(levels * M.MMHG, Pr.max())))
        for lv, v3, v in zip(levels, V3_lv, vr):
            rows.append(dict(base, cavity="lv", model=m, P_mmHg=lv, V3D_mL=1e6 * v3, Vrom_mL=1e6 * v,
                             err_V=v / v3 - 1.0, err_dV=(v - v3) / (v3 - V0), dV_mL=1e6 * (v - v3)))
    if P3.max() >= 20.0 * M.MMHG * (1 - 1e-9):
        V20 = 1e6 * float(v_of_p(20.0 * M.MMHG))
        Vg = np.linspace(0.5 * V20, 1.6 * V20, 2001)
        Pk = klotz_curve(None, V20, 20.0, Vg)
        for lv, v3 in zip(levels, V3_lv):
            v = 1e-6 * float(np.interp(lv, Pk, Vg))
            rows.append(dict(base, cavity="lv", model="klotz", P_mmHg=lv, V3D_mL=1e6 * v3, Vrom_mL=1e6 * v,
                             err_V=v / v3 - 1.0, err_dV=(v - v3) / (v3 - V0), dV_mL=1e6 * (v - v3)))
    return rows


GEOMETRY = os.path.join(OUT, "geometry.json")


def heart_geometry(heart, b):
    """Measures of a heart from results/tier3/geometry.json, else the
    measures stored with the run (without dead areas)."""
    if os.path.exists(GEOMETRY):
        with open(GEOMETRY) as f:
            geo = json.load(f)
        if heart in geo:
            return geo[heart]
    print(f"{heart}: not in {GEOMETRY}, measures of the run")
    return b


def triseg_reference(b, dead=(0.0, 0.0)):
    """TriSeg composite of the measured geometry (areas closure)."""
    return triseg.reference(b["V_lv0"], b["V_rv0"], b["Vw_lw"], b["Vw_sw"], b["Vw_rw"],
                            areas=(b["A_lw"], b["A_sw"], b["A_rw"]), dead=dead)


def case_rows(d, partial=False):
    """partial: TriSeg volumes up to the pressure where it has no solution
    (rom.triseg.volumes_at), instead of none."""
    meta, c = read_case(d)
    s = meta["spec"]
    b = heart_geometry(s.get("heart", "idealized"), meta["biv"])
    ratio = s["P_rv_max"] / s["P_lv_max"]
    V0, V0r = meta["V0_mesh"], meta["V0_rv_mesh"]
    # monotone in the LV pressure (both pressures grow together)
    keep = np.concatenate([[True], np.diff(c["P"]) > 0])
    P3, V3, V3r = c["P"][keep], c["V"][keep], c["V_rv"][keep]
    levels = LEVELS[LEVELS * M.MMHG <= P3.max() * (1 + 1e-9)]
    base = dict(case=s["name"], heart=s.get("heart", "idealized"), wall=s.get("wall"), load=s.get("load"),
                tier=s.get("tier"), V0_mL=1e6 * V0, V0_rv_mL=1e6 * V0r, Vw_lv_mL=1e6 * b["Vw_lv"],
                Vw_rw_mL=1e6 * b["Vw_rw"])
    rows = lv_rows(base, s, V0, b["Vw_lv"], P3, V3, levels)
    # TriSeg: the measured cavity volumes of the 3D mesh, the wall volumes and areas of the measures
    geo = dict(b, V_lv0=V0, V_rv0=V0r)
    Pl, Pr = levels * M.MMHG, ratio * levels * M.MMHG
    V3_lv = PchipInterpolator(P3, V3)(Pl)
    V3_rv = PchipInterpolator(P3, V3r)(Pl)
    variants = [("triseg_nodead", (0.0, 0.0))]
    if "A_dead_lv" in b:
        # sensitivity: the cavity openings alone, without the inner half of the cut wall
        variants += [("triseg", (b["A_dead_lv"], b["A_dead_rv"])),
                     ("triseg_open", (b["A_open_lv"], b["A_open_rv"]))]
    else:
        print(f"{s['name']}: no dead areas, TriSeg without them only")
    refs = []
    curves = []
    fine = np.arange(1.0, P3.max() / M.MMHG * (1 + 1e-9) + 1e-9, 1.0)   # 1 mmHg steps, the levels among them
    for model, dead in variants:
        ref = triseg_reference(geo, dead)
        try:
            Vf = triseg.volumes_at(ref, s["material"], fine * M.MMHG, ratio * fine * M.MMHG, partial=partial)
        except RuntimeError as e:
            print(f"{s['name']}: {model} failed ({e})")
            Vf = np.full((len(fine), 2), np.nan)
        for p, v in zip(fine, Vf):
            curves.append(dict(case=s["name"], heart=base["heart"], wall=base["wall"], load=base["load"],
                               model=model, P_lv_mmHg=p, P_rv_mmHg=ratio * p, V_lv_mL=1e6 * v[0],
                               V_rv_mL=1e6 * v[1]))
        V = np.array([Vf[int(np.argmin(np.abs(fine - lv)))] for lv in levels])
        for k, lv in enumerate(levels):
            for cav, v3, v, v0 in (("lv", V3_lv[k], V[k, 0], V0), ("rv", V3_rv[k], V[k, 1], V0r)):
                rows.append(dict(base, cavity=cav, model=model, P_mmHg=lv, V3D_mL=1e6 * v3,
                                 Vrom_mL=1e6 * v, err_V=v / v3 - 1.0, err_dV=(v - v3) / (v3 - v0),
                                 dV_mL=1e6 * (v - v3)))
        refs.append(dict(case=s["name"], heart=base["heart"], model=model,
                         **{f"misfit_{n}": ref["area_misfit"][i] for i, n in enumerate(("lw", "sw", "rw"))},
                         **{f"h_{n}_mm": 1e3 * ref["h"][i] for i, n in enumerate(("lw", "sw", "rw"))},
                         A_dead_lw_cm2=1e4 * dead[0], A_dead_rw_cm2=1e4 * dead[1]))
    return rows, refs, curves


ASPECT_LEVEL = 0.3          # tier 2: the base plane 0.3 long semi-axes above the equator of the cavity


def equivalent_aspect(L_lv, V0):
    """Aspect a/b of the truncated prolate spheroid of tier 2 (base 0.3 a above
    the equator, cavity length 1.3 a) with the cavity length L_lv and volume V0."""
    a = L_lv / (1.0 + ASPECT_LEVEL)
    b = np.sqrt(V0 / (np.pi * a * (1.0 + ASPECT_LEVEL - (1.0 + ASPECT_LEVEL ** 3) / 3.0)))
    return a / b


def tier2_map(wall, model):
    """Error of the LV filling volume at 30 mmHg of one model over the nine
    idealized ventricles of tier 2 with a fixed base, as a function of
    (aspect, wall ratio): bilinear, extended linearly beyond the grid."""
    from scipy.interpolate import RegularGridInterpolator
    with open(os.path.join(ROOT, "results", "tier2", "forward.csv")) as f:
        t2 = [r for r in csv.DictReader(f) if r["wall"] == wall and r["base"] == "fixed" and r["model"] == model
              and float(r["P_mmHg"]) == 30.0]
    A, X = (1.5, 2.0, 2.5), (1.0, 2.0, 3.0)
    e = {(float(r["aspect"]), float(r["x"])): float(r["err_dV"]) for r in t2}
    grid = np.array([[e[(a, x)] for x in X] for a in A])
    return RegularGridInterpolator((A, X), grid, method="linear", bounds_error=False, fill_value=None)


def patients_table(rows):
    """results/tier3/patients.csv: per imaged heart and wall, its equivalent
    aspect and wall ratio, the highest LV pressure of the 3D run, and per LV
    model the error of the LV filling volume at 30 mmHg against 3D (both
    cavities loaded) and the error that the tier-2 map predicts there."""
    with open(GEOMETRY) as f:
        geo = json.load(f)
    with open(os.path.join(OUT, "lv_length.json")) as f:
        length = json.load(f)
    out = []
    pmax = {}
    for r in rows:
        if r["heart"] != "idealized" and r["cavity"] == "lv":
            k = (r["heart"], r["wall"])
            pmax[k] = max(pmax.get(k, 0.0), r["P_mmHg"])
    maps = {}
    for (heart, wall), p in sorted(pmax.items()):
        g = geo[heart]
        asp = equivalent_aspect(1e-3 * length[heart]["L_lv_mm"], g["V_lv0"])
        x = g["Vw_lv"] / g["V_lv0"]
        for m in list(MECHANISTIC) + ["klotz", "triseg", "triseg_nodead", "triseg_open"]:
            e = [r["err_dV"] for r in rows if r["heart"] == heart and r["wall"] == wall and r["model"] == m
                 and r["cavity"] == "lv" and r["load"] == "both" and r["P_mmHg"] == 30.0]
            if m in MECHANISTIC:
                maps.setdefault((wall, m), tier2_map(wall, m))
                pred = float(maps[(wall, m)]([[asp, x]])[0])
            else:
                pred = np.nan
            out.append(dict(heart=heart, wall=wall, aspect_eq=asp, x=x, P_max_mmHg=p, model=m,
                            err_dV=e[0] if e else np.nan, err_dV_t2map=pred))
    return out


def main():
    rows, refs, curves = [], [], []
    for d in sorted(glob.glob(os.path.join(RES3D, "t3_*")) + glob.glob(os.path.join(RES3D, "t2_biv_*"))):
        if os.path.exists(os.path.join(d, "pv.csv")):
            r, ref, cu = case_rows(d)
            rows += r
            refs += ref
            curves += cu
    if not rows:
        print("no biventricular 3D results")
        return
    os.makedirs(OUT, exist_ok=True)
    pat = patients_table(rows)
    for name, data in (("forward.csv", rows), ("triseg_reference.csv", refs), ("triseg_curves.csv", curves),
                       ("patients.csv", pat)):
        if not data:
            continue
        with open(os.path.join(OUT, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    print(len(rows), "rows,", len(refs), "cases,", len({(r["heart"], r["wall"]) for r in pat}), "patient runs")


if __name__ == "__main__":
    main()
