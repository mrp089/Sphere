"""Cohort of published hearts: forward predictions of the reduced models
against 3D for every heart, wall and load, and the geometric descriptors that
may explain their errors.

    python analysis/cohort3.py

For every 3D run results/3d/c3_<heart>_<wall>_<load>_<bc>/ (hpc/make_specs.py, the
protocol of tier 3 with walls A and B, three loads and the pericardial and basal
conditions of BC_MODELS; bc "fixed" for runs with the rings of the valves fixed):
- loads both and lv: the rows of analysis/tier3.py (case_rows): the LV models
  with the LV cavity and the LV wall (free wall and septum), TriSeg with both
  cavities and the EDPVR of Klotz et al. (2006);
- load rv (the RV alone, P_lv = 0, P_rv to 10 mmHg): TriSeg, and the
  single-chamber models with the RV cavity and the RV free wall (the septum
  stays with the LV, as in the LV models).
TriSeg volumes run up to the pressure where its composite has no solution
(rom.triseg.volumes_at, partial), NaN beyond.
The measures of each heart come from results/cohort3/geometry.json
(analysis/cohort3_geometry.py), the cavity volumes from the 3D mesh of the run.
Writes in results/cohort3/:
  forward.csv  one row per run, cavity, model and pressure level, as tier 3
               (P_mmHg: the LV pressure, for load rv the RV pressure)
  curves.csv   TriSeg volumes at every 1 mmHg (as results/tier3/triseg_curves.csv)
  hearts.csv   per heart: group, cavity and wall volumes, wall ratios, equivalent
               aspect, RV-to-LV volume ratio, the septal curvature of the TriSeg
               reference relative to that of the LV free wall, LV length, mesh size
  runs.csv     per run (heart, wall, load, bc): the highest pressure it reached,
               whether it converged and reached the load's top level
  bc3d.csv     per heart, wall, load and cavity: the 3D volume at the load's top
               level under each condition, and its change from the median over
               the conditions (the effect of the boundary condition on the 3D model)
  summary.csv  per model, load, wall, cavity, bc and group (all: every heart): the
               number of runs at the load's top level, the median and quartiles
               and the extremes of err_dV there (dV_mL for a cavity that is not loaded)
  map.csv      per heart, wall and bc (load both, LV at 30 mmHg): the error of each
               LV model against 3D and the error that the tier-2 map predicts at the
               heart's equivalent aspect and wall ratio, and whether the heart lies
               inside the map
  fits.csv     per model, wall, load and bc (LV at the top level; RV for load rv):
               least-squares fit of err_dV on the descriptors (standardized), R^2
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
import tier3 as T3  # noqa: E402
from tier2 import monotone, MECHANISTIC  # noqa: E402

RES3D = os.path.join(ROOT, "results", "3d")
OUT = os.path.join(ROOT, "results", "cohort3")
GEOMETRY = os.path.join(OUT, "geometry.json")
T3.GEOMETRY = GEOMETRY          # tier3.case_rows takes the measures of each heart from here
RV_LEVELS = np.array([2.0, 4.0, 6.0, 8.0, 10.0])   # mmHg
TOP = {"both": 30.0, "lv": 30.0, "rv": 10.0}
DESCRIPTORS = ("aspect_eq", "x_lv", "rv_lv", "kappa_sw")


def chamber_rows(base, s, cavity, V0, Vw, P3, V3, levels):
    """The single-chamber models with the cavity volume V0 and wall volume Vw
    at the pressure levels [mmHg] of that cavity (as tier3.lv_rows, without the EDPVR)."""
    V3_l = PchipInterpolator(P3, V3)(levels * M.MMHG)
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
        for lv, v3, v in zip(levels, V3_l, vr):
            rows.append(dict(base, cavity=cavity, model=m, P_mmHg=lv, V3D_mL=1e6 * v3, Vrom_mL=1e6 * v,
                             err_V=v / v3 - 1.0, err_dV=(v - v3) / (v3 - V0), dV_mL=1e6 * (v - v3)))
    return rows


def rv_case_rows(d):
    """Rows of a run with the RV loaded alone."""
    meta, c = T3.read_case(d)
    s = meta["spec"]
    b = T3.heart_geometry(s["heart"], meta["biv"])
    V0, V0r = meta["V0_mesh"], meta["V0_rv_mesh"]
    keep = np.concatenate([[True], np.diff(c["P_rv"]) > 0])
    Pr3, V3, V3r = c["P_rv"][keep], c["V"][keep], c["V_rv"][keep]
    levels = RV_LEVELS[RV_LEVELS * M.MMHG <= Pr3.max() * (1 + 1e-9)]
    base = dict(case=s["name"], heart=s["heart"], wall=s["wall"], load=s["load"], tier=s.get("tier"),
                V0_mL=1e6 * V0, V0_rv_mL=1e6 * V0r, Vw_lv_mL=1e6 * b["Vw_lv"], Vw_rw_mL=1e6 * b["Vw_rw"])
    rows = chamber_rows(base, s, "rv", V0r, b["Vw_rw"], Pr3, V3r, levels)
    geo = dict(b, V_lv0=V0, V_rv0=V0r)
    fine = np.arange(1.0, Pr3.max() / M.MMHG * (1 + 1e-9) + 1e-9, 1.0)
    V3f_lv, V3f_rv = (PchipInterpolator(Pr3, v)(levels * M.MMHG) for v in (V3, V3r))
    variants = [("triseg_nodead", (0.0, 0.0))]
    if "A_dead_lv" in b:
        variants += [("triseg", (b["A_dead_lv"], b["A_dead_rv"])), ("triseg_open", (b["A_open_lv"], b["A_open_rv"]))]
    curves = []
    for model, dead in variants:
        ref = T3.triseg_reference(geo, dead)
        try:
            Vf = triseg.volumes_at(ref, s["material"], 0.0 * fine, fine * M.MMHG, partial=True)
        except RuntimeError as e:
            print(f"{s['name']}: {model} failed ({e})")
            Vf = np.full((len(fine), 2), np.nan)
        for p, v in zip(fine, Vf):
            curves.append(dict(case=s["name"], heart=s["heart"], wall=s["wall"], load=s["load"], model=model,
                               P_lv_mmHg=0.0, P_rv_mmHg=p, V_lv_mL=1e6 * v[0], V_rv_mL=1e6 * v[1]))
        V = np.array([Vf[int(np.argmin(np.abs(fine - lv)))] for lv in levels])
        for k, lv in enumerate(levels):
            for cav, v3, v, v0 in (("lv", V3f_lv[k], V[k, 0], V0), ("rv", V3f_rv[k], V[k, 1], V0r)):
                rows.append(dict(base, cavity=cav, model=model, P_mmHg=lv, V3D_mL=1e6 * v3, Vrom_mL=1e6 * v,
                                 err_V=v / v3 - 1.0, err_dV=(v - v3) / (v3 - v0), dV_mL=1e6 * (v - v3)))
    return rows, curves


def descriptors(name, g):
    """Geometric descriptors of a heart from its measures."""
    asp = T3.equivalent_aspect(1e-3 * g["L_lv_mm"], g["V_lv0"]) if "L_lv_mm" in g else np.nan
    try:
        ref = triseg.reference(g["V_lv0"], g["V_rv0"], g["Vw_lw"], g["Vw_sw"], g["Vw_rw"],
                               areas=(g["A_lw"], g["A_sw"], g["A_rw"]), dead=(g["A_dead_lv"], g["A_dead_rv"]))
        C = [2.0 * x / (x * x + ref["y_m"] ** 2) for x in ref["x"]]
        kappa = -C[1] / C[0]
    except (RuntimeError, KeyError) as e:
        print(f"{name}: no TriSeg reference ({e})")
        kappa = np.nan
    return dict(heart=name, group=g.get("group"), V_lv0_mL=1e6 * g["V_lv0"], V_rv0_mL=1e6 * g["V_rv0"],
                Vw_lw_mL=1e6 * g["Vw_lw"], Vw_sw_mL=1e6 * g["Vw_sw"], Vw_rw_mL=1e6 * g["Vw_rw"],
                x_lv=g["Vw_lv"] / g["V_lv0"], x_rv=g["Vw_rw"] / g["V_rv0"], rv_lv=g["V_rv0"] / g["V_lv0"],
                aspect_eq=asp, kappa_sw=kappa, L_lv_mm=g.get("L_lv_mm", np.nan),
                rim_spread_mm=g.get("rim_spread_mm", np.nan), n_cells=g.get("n_cells"))


def quartiles(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return dict(n=0, median=np.nan, q25=np.nan, q75=np.nan, min=np.nan, max=np.nan)
    return dict(n=len(v), median=float(np.median(v)), q25=float(np.percentile(v, 25)),
                q75=float(np.percentile(v, 75)), min=float(v.min()), max=float(v.max()))


def summary(rows, groups):
    """At each load's top level: per model, load, wall, cavity and group."""
    out = []
    keys = sorted({(r["model"], r["load"], r["wall"], r["cavity"], r["bc"]) for r in rows})
    for model, load, wall, cav, bc in keys:
        sel = [r for r in rows if r["model"] == model and r["load"] == load and r["wall"] == wall
               and r["cavity"] == cav and r["bc"] == bc and r["P_mmHg"] == TOP[load]]
        # a cavity that is not loaded fills little: its volume change, not the relative error
        loaded = not ((load == "lv" and cav == "rv") or (load == "rv" and cav == "lv"))
        metric = "err_dV" if loaded else "dV_mL"
        for grp in ["all"] + sorted({groups.get(r["heart"]) or "?" for r in sel}):
            v = [r[metric] for r in sel if grp == "all" or (groups.get(r["heart"]) or "?") == grp]
            out.append(dict(model=model, load=load, wall=wall, cavity=cav, bc=bc, group=grp, metric=metric,
                            P_mmHg=TOP[load], **quartiles(v)))
    return out


def tier2_map_rows(rows, hearts):
    """The tier-2 map at each heart (load both, LV, 30 mmHg)."""
    out, maps = [], {}
    bcs = sorted({r["bc"] for r in rows})
    for h in hearts:
        for wall in ("A", "B"):
            for bc in bcs:
                for m in MECHANISTIC:
                    e = [r["err_dV"] for r in rows if r["heart"] == h["heart"] and r["wall"] == wall
                         and r["model"] == m and r["bc"] == bc and r["cavity"] == "lv" and r["load"] == "both"
                         and r["P_mmHg"] == 30.0]
                    if not e:
                        continue
                    maps.setdefault((wall, m), T3.tier2_map(wall, m))
                    pred = float(maps[(wall, m)]([[h["aspect_eq"], h["x_lv"]]])[0])
                    inside = bool(1.5 <= h["aspect_eq"] <= 2.5 and 1.0 <= h["x_lv"] <= 3.0)
                    out.append(dict(heart=h["heart"], group=h["group"], wall=wall, bc=bc, model=m,
                                    aspect_eq=h["aspect_eq"], x_lv=h["x_lv"], inside_map=inside, err_dV=e[0],
                                    err_dV_t2map=pred))
    return out


def bc3d_rows(rows):
    """The 3D volume at each load's top level per heart, wall, load, cavity and
    condition, and its change from the median over the conditions."""
    v3 = {}
    for r in rows:
        if r["P_mmHg"] == TOP[r["load"]]:
            v3[(r["heart"], r["wall"], r["load"], r["cavity"], r["bc"])] = r["V3D_mL"]
    out = []
    for key in sorted({k[:4] for k in v3}):
        vals = {k[4]: v for k, v in v3.items() if k[:4] == key}
        med = float(np.median(list(vals.values())))
        for bc, v in sorted(vals.items()):
            out.append(dict(heart=key[0], wall=key[1], load=key[2], cavity=key[3], bc=bc, P_mmHg=TOP[key[2]],
                            V3D_mL=v, V3D_median_mL=med, rel_to_median=v / med - 1.0, n_bc=len(vals)))
    return out


def fits(rows, hearts):
    """err_dV at the top level against the standardized descriptors, by least squares."""
    H = {h["heart"]: h for h in hearts}
    out = []
    for load, cav in (("both", "lv"), ("lv", "lv"), ("rv", "rv"), ("both", "rv")):
        for wall, m, bc in sorted({(r["wall"], r["model"], r["bc"]) for r in rows}):
            if True:
                sel = [r for r in rows if r["load"] == load and r["cavity"] == cav and r["wall"] == wall
                       and r["model"] == m and r["bc"] == bc and r["P_mmHg"] == TOP[load] and r["heart"] in H
                       and np.isfinite(r["err_dV"]) and all(np.isfinite(H[r["heart"]][k]) for k in DESCRIPTORS)]
                if len(sel) < len(DESCRIPTORS) + 3:
                    continue
                X = np.array([[H[r["heart"]][k] for k in DESCRIPTORS] for r in sel])
                mu, sd = X.mean(0), X.std(0)
                sd[sd == 0] = 1.0
                A = np.column_stack([np.ones(len(sel)), (X - mu) / sd])
                y = np.array([r["err_dV"] for r in sel])
                coef, *_ = np.linalg.lstsq(A, y, rcond=None)
                res = y - A @ coef
                r2 = 1.0 - float(res @ res) / float(((y - y.mean()) ** 2).sum()) if len(y) > 1 else np.nan
                out.append(dict(load=load, cavity=cav, wall=wall, model=m, bc=bc, n=len(sel), R2=r2,
                                rms_residual=float(np.sqrt(np.mean(res ** 2))), intercept=coef[0],
                                **{f"coef_{k}": c for k, c in zip(DESCRIPTORS, coef[1:])}))
    return out


def reached(d):
    """Highest LV and RV pressure [mmHg] of a run and whether it converged."""
    meta, c = T3.read_case(d)
    return meta["spec"], float(c["P"].max()) / M.MMHG, float(c["P_rv"].max()) / M.MMHG, bool(meta.get("converged"))


def write(name, data):
    if not data:
        return
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def main():
    if not os.path.exists(GEOMETRY):
        print(f"no {GEOMETRY}: run analysis/cohort3_geometry.py on the prepared meshes first")
        return
    geo = json.load(open(GEOMETRY))
    hearts = [descriptors(n, g) for n, g in sorted(geo.items())]
    groups = {h["heart"]: h["group"] for h in hearts}
    rows, curves, runs = [], [], []
    for d in sorted(glob.glob(os.path.join(RES3D, "c3_*"))):
        if not os.path.exists(os.path.join(d, "pv.csv")):
            continue
        s, p_lv, p_rv, conv = reached(d)
        bc = s.get("bc_model", "fixed")
        p = p_lv if s["load"] != "rv" else p_rv
        runs.append(dict(case=s["name"], heart=s["heart"], wall=s["wall"], load=s["load"], bc=bc,
                         P_reached_mmHg=p, converged=conv, full=bool(conv and p >= TOP[s["load"]] * (1 - 1e-6))))
        if s["load"] == "rv":
            r, cu = rv_case_rows(d)
        else:
            r, _, cu = T3.case_rows(d, partial=True)
        for x in r + cu:
            x["bc"] = bc
        rows += r
        curves += cu
    os.makedirs(OUT, exist_ok=True)
    write("hearts.csv", hearts)
    write("runs.csv", runs)
    write("forward.csv", rows)
    write("curves.csv", curves)
    write("bc3d.csv", bc3d_rows(rows))
    write("summary.csv", summary(rows, groups))
    write("map.csv", tier2_map_rows(rows, hearts))
    write("fits.csv", fits(rows, hearts))
    n_full = sum(r["full"] for r in runs)
    print(f"{len(hearts)} hearts, {len(runs)} runs, {n_full} at full pressure, {len(rows)} rows")


if __name__ == "__main__":
    main()
