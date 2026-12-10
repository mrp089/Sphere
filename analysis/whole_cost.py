"""Cost test of the whole four-chamber runs (tier cost of hpc/make_specs.py):
strocchi_10 with wall B, each load at 3 mm and the LV load at 2 mm. Table of
mesh size, ranks, solver time, Newton and linear iterations and the volume
of every chamber at the top pressure; the pressure-volume data of the loaded
chambers, with the cut ventricles of tier 3 (t3_strocchi_10_B: both
ventricles loaded, the base fixed at the valve rings) for comparison.

    python analysis/whole_cost.py RUNS_DIR OUT_DIR [T3_RUN_DIR]

RUNS_DIR holds the runs as hpc/cohort_job.sh leaves them (<run>/<run>/pv.csv
and meta.json, at any depth). Writes OUT_DIR/whole_cost.csv.
"""
import glob
import json
import os
import sys

import numpy as np

MMHG = 133.322387415
CHAMBERS = ("LV", "RV", "LA", "RA")


def load_runs(d):
    """{run name: (meta, pv structured array)} of every run with both files."""
    out = {}
    for m in glob.glob(os.path.join(d, "**", "meta.json"), recursive=True):
        pv = os.path.join(os.path.dirname(m), "pv.csv")
        if not os.path.exists(pv):
            continue
        meta = json.load(open(m))
        out[meta["spec"]["name"]] = (meta, np.genfromtxt(pv, delimiter=",", names=True))
    return out


def unknowns(meta):
    """Displacement and pressure unknowns of a Taylor-Hood (P2-P1) run: three
    per node and one per corner node (corner nodes estimated as the P2 nodes
    less the edges, about 1/7 of the P2 nodes for these meshes, when unknown)."""
    n2 = meta["n_nodes"]
    n1 = meta.get("n_nodes_p1") or round(n2 / 7.0)
    return 3 * n2 + n1


def table(runs):
    rows = []
    for name, (m, pv) in sorted(runs.items()):
        s, nr = m["spec"], m.get("newton", {})
        steps = max(nr.get("steps", 0), 1)
        row = dict(run=name, load=s.get("load"), h_mm=s.get("h_mm"), elements=m["n_cells"], nodes_p2=m["n_nodes"],
                   unknowns=unknowns(m), ranks=m["np"], t_solve_h=round(m["t_solve"] / 3600.0, 3),
                   core_hours=round(m["t_solve"] * m["np"] / 3600.0, 1), steps=nr.get("steps"),
                   complete=m.get("complete"), converged=m.get("converged"), last_good=nr.get("last_good"),
                   newton_per_step=round(nr.get("newton_iterations", 0) / steps, 2), newton_max=nr.get("max_iterations"),
                   linear_mean=nr.get("linear_its_mean"), linear_max=nr.get("linear_its_max"),
                   linear_diverged=nr.get("linear_diverged"))
        last = pv[-1]
        row["P_top_mmHg"] = round(float(last["P"]) / MMHG, 2)
        for ch in CHAMBERS:
            if f"V_{ch}" in pv.dtype.names:
                v0, v1 = float(pv[f"V_{ch}"][0]), float(last[f"V_{ch}"])
                row[f"V0_{ch}_mL"], row[f"dV_{ch}_mL"] = round(v0 * 1e6, 2), round((v1 - v0) * 1e6, 2)
        if "V_rv" in pv.dtype.names:   # tier 3: V is the LV, V_rv the RV
            row.update(V0_LV_mL=round(float(pv["V"][0]) * 1e6, 2), dV_LV_mL=round(float(last["V"] - pv["V"][0]) * 1e6, 2),
                       V0_RV_mL=round(float(pv["V_rv"][0]) * 1e6, 2),
                       dV_RV_mL=round(float(last["V_rv"] - pv["V_rv"][0]) * 1e6, 2))
        rows.append(row)
    return rows


def curves(runs):
    """{(run, chamber): (V [mL], P [mmHg])} of the loaded chambers (tier 3: both ventricles)."""
    out = {}
    for name, (m, pv) in runs.items():
        s = m["spec"]
        if s.get("kind") == "whole_heart":
            for ch in s["pressures"]:
                out[(name, ch)] = (pv[f"V_{ch}"] * 1e6, pv[f"P_{ch}"] / MMHG)
        elif "V_rv" in pv.dtype.names:
            out[(name, "LV")] = (pv["V"] * 1e6, pv["P"] / MMHG)
            out[(name, "RV")] = (pv["V_rv"] * 1e6, pv["P_rv"] / MMHG)
    return out


def main():
    import pandas as pd
    runs = load_runs(sys.argv[1])
    out = sys.argv[2]
    if len(sys.argv) > 3:
        runs.update(load_runs(sys.argv[3]))
    os.makedirs(out, exist_ok=True)
    df = pd.DataFrame(table(runs))
    df.to_csv(os.path.join(out, "whole_cost.csv"), index=False)
    print(df.to_string())


if __name__ == "__main__":
    main()
