"""Tier 1: verification of the 3D pipeline and of the reduced-order blocks.

    python analysis/tier1.py

Reads the 3D runs in results/3d/t1_* (pv.csv, meta.json) and writes
- results/tier1/sphere_errors.csv: every load step of the sphere octants
  against the exact thick sphere (rom/exact.py);
- results/tier1/land_p2.csv: the Land et al. (2015) problem 2 runs (apex
  positions, cavity volume at 10 kPa) and the reduced-order models on the
  same geometry and wall.
"""
import csv
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rom import models as M  # noqa: E402
from rom.exact import thick_sphere_pressure, thick_sphere_volume  # noqa: E402

RES3D = os.path.join(ROOT, "results", "3d")
OUT = os.path.join(ROOT, "results", "tier1")


def read_case(d):
    with open(os.path.join(d, "meta.json")) as f:
        meta = json.load(f)
    with open(os.path.join(d, "pv.csv")) as f:
        rows = list(csv.DictReader(f))
    cols = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    return meta, cols


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sphere_errors():
    rows = []
    for d in sorted(glob.glob(os.path.join(RES3D, "t1_sphere_*"))):
        meta, c = read_case(d)
        s = meta["spec"]
        V0 = 4.0 / 3.0 * np.pi * s["Ri"] ** 3
        Vw = 4.0 / 3.0 * np.pi * (s["Re"] ** 3 - s["Ri"] ** 3)
        for k in range(1, len(c["P"])):
            P, V = c["P"][k], c["V"][k]
            P_ex = thick_sphere_pressure(V, V0, Vw, s["material"])
            V_ex = thick_sphere_volume(P, V0, Vw, s["material"])
            rows.append(dict(case=s["name"], x=s.get("x", Vw / V0), a=s["material"]["a"],
                             b=s["material"]["b"], h_mm=1e3 * s["h"],
                             n_steps=s["n_steps"], n_cells=meta["n_cells"], P_mmHg=P / M.MMHG,
                             V_over_V0=V / V0, err_P=(P - P_ex) / P_ex,
                             err_dV=(V - V_ex) / (V_ex - V0),
                             wall_drift=c["V_wall"][k] / c["V_wall"][0] - 1.0))
    write_csv(os.path.join(OUT, "sphere_errors.csv"), rows)
    return rows


def land_p2():
    rows = []
    cases = sorted(glob.glob(os.path.join(RES3D, "t1_land_p2_*")))
    for d in cases:
        meta, c = read_case(d)
        s = meta["spec"]
        rows.append(dict(model="3D", case=s["name"], h_mm=1e3 * s["h"], n_cells=meta["n_cells"],
                         V0_mL=1e6 * meta["V0"], Vw_mL=1e6 * meta["Vw"], V_10kPa_mL=1e6 * c["V"][-1],
                         apex_endo_z_mm=1e3 * c["apex_endo_z"][-1], apex_epi_z_mm=1e3 * c["apex_epi_z"][-1]))
    if cases:
        os.makedirs(OUT, exist_ok=True)
        meta, _ = read_case(cases[-1])
        mat = meta["spec"]["material"]
        V0, Vw = meta["V0"], meta["Vw"]
        P_top = meta["spec"]["P_max"]
        for m in M.MODELS[1:]:
            V_max = 6.0 * V0
            for _ in range(6):  # extend until the model reaches the top pressure
                V, P = M.pv_curve(m, V0, Vw, mat, V_max, n=161)
                if P.max() >= P_top:
                    break
                V_max = V0 + 1.5 * (V_max - V0)
            rows.append(dict(model=m, case="rom", h_mm="", n_cells="", V0_mL=1e6 * V0, Vw_mL=1e6 * Vw,
                             V_10kPa_mL=1e6 * float(np.interp(P_top, P, V, right=np.nan)),
                             apex_endo_z_mm="", apex_epi_z_mm=""))
            # the whole curve for the figure
            np.savetxt(os.path.join(OUT, f"land_p2_rom_{m}.csv"), np.c_[V, P], delimiter=",",
                       header="V,P", comments="", fmt="%.7g")
        write_csv(os.path.join(OUT, "land_p2.csv"), rows)
    return rows


if __name__ == "__main__":
    r = sphere_errors()
    print(len(r), "sphere steps")
    r = land_p2()
    for row in r:
        print(row["model"], row["case"], "%.3f mL" % row["V_10kPa_mL"])
