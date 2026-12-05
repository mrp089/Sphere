"""Run one 3D passive inflation case: mesh, svMultiPhysics input, solve, P-V.

    python hpc/run_case.py spec.json --svmp /path/to/svmultiphysics --np 16

spec.json holds one case:

    {"name": "sphere_x2_h2.0", "kind": "sphere_octant", "Ri": 0.025,
     "Re": 0.0361, "h": 0.002, "material": {"a": 2000.0, "b": 4.0},
     "P_max": 4000.0, "n_steps": 80, "T": 20.0}

    {"name": "lv_...", "kind": "lv_ellipsoid", "rs_i": ..., "rl_i": ...,
     "rs_o": ..., "rl_o": ..., "z_b": ..., "h": ..., "base": "fixed",
     "alpha": [60, -60], "material": {...}, "P_max": ..., "n_steps": 80}

The case runs in <out>/<name>/. Written there: pv.csv (step, t, P, V,
V_wall and, for the ventricle, the apex positions), meta.json (spec, mesh
size, unloaded volumes, solver time) and the final result_*.vtu; the other
steps' result files are deleted unless --keep-all.
"""
import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "fem"))

from cases import sphere_fibers, write_case, write_lv_case  # noqa: E402
from meshes import lv_ellipsoid, lv_volumes, sphere_octant  # noqa: E402
from post import cavity_volumes, result_files  # noqa: E402
from svmp_io import read_vtu_arrays  # noqa: E402


def build(spec, case_dir):
    """Mesh and svMultiPhysics input; returns (mesh, info for post-processing)."""
    kw = dict(n_steps=spec.get("n_steps", 80), T=spec.get("T", 20.0),
              newton_tol=spec.get("newton_tol", 1e-7))
    if spec["kind"] == "sphere_octant":
        mesh = sphere_octant(spec["Ri"], spec["Re"], spec["h"], order=spec.get("order", 2))
        dirichlet = {"x0": "(1, 0, 0)", "y0": "(0, 1, 0)", "z0": "(0, 0, 1)"}
        write_case(case_dir, mesh, spec["material"], sphere_fibers(mesh), dirichlet,
                   spec["P_max"], **kw)
        V0 = 4.0 / 3.0 * np.pi * spec["Ri"] ** 3
        Vw = 4.0 / 3.0 * np.pi * (spec["Re"] ** 3 - spec["Ri"] ** 3)
        info = dict(factor=8.0, origin=(0.0, 0.0, 0.0), V0=V0, Vw=Vw)
    elif spec["kind"] == "lv_ellipsoid":
        g = {k: spec[k] for k in ("rs_i", "rl_i", "rs_o", "rl_o", "z_b")}
        mesh = lv_ellipsoid(**g, h=spec["h"], order=spec.get("order", 2))
        write_lv_case(case_dir, mesh, spec["material"], spec["P_max"],
                      base=spec.get("base", "fixed"), alpha=tuple(spec.get("alpha", (60.0, -60.0))),
                      k_base=spec.get("k_base", 1e3), **kw)
        V0, Vw = lv_volumes(g)
        info = dict(factor=1.0, origin=(0.0, 0.0, g["z_b"]), V0=V0, Vw=Vw,
                    apex_endo=(0.0, 0.0, -g["rl_i"]), apex_epi=(0.0, 0.0, -g["rl_o"]))
    else:
        raise ValueError(spec["kind"])
    return mesh, info


def apex_positions(case_dir, info):
    """Deformed positions of the nodes at the endo- and epicardial apex."""
    files = result_files(case_dir)
    X = read_vtu_arrays(files[0], ())["points"]
    ids = [int(np.argmin(np.linalg.norm(X - np.array(info[k]), axis=1)))
           for k in ("apex_endo", "apex_epi")]
    out = []
    for f in files:
        d = read_vtu_arrays(f, ("Displacement",))
        x = d["points"] + d["Displacement"]
        out.append(np.concatenate([x[ids[0]], x[ids[1]]]))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--svmp", required=True)
    ap.add_argument("--np", type=int, default=8)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--keep-all", action="store_true")
    a = ap.parse_args()
    with open(a.spec) as f:
        spec = json.load(f)
    case_dir = os.path.join(a.out, spec["name"])
    if os.path.isdir(case_dir):
        shutil.rmtree(case_dir)
    t0 = time.time()
    mesh, info = build(spec, case_dir)
    t_mesh = time.time() - t0
    with open(os.path.join(case_dir, "run.log"), "w") as log:
        t1 = time.time()
        mpi = ["mpirun", "--oversubscribe"] + (["--allow-run-as-root"] if os.geteuid() == 0 else [])
        r = subprocess.run(mpi + ["-np", str(a.np), a.svmp, "solver.xml"],
                           cwd=case_dir, stdout=log, stderr=subprocess.STDOUT)
        t_solve = time.time() - t1
    n_steps, T = spec.get("n_steps", 80), spec.get("T", 20.0)
    files = result_files(case_dir)
    meta = dict(spec=spec, n_nodes=int(len(mesh["points"])), n_cells=int(len(mesh["cells"])),
                V0=info["V0"], Vw=info["Vw"], t_mesh=t_mesh, t_solve=t_solve, np=a.np,
                returncode=r.returncode, n_results=len(files), complete=len(files) == n_steps)
    rows = []
    if files:
        v0, V = cavity_volumes(case_dir, "mesh-surfaces/endo.vtu", info["factor"], info["origin"])
        e0, E = cavity_volumes(case_dir, "mesh-surfaces/epi.vtu", info["factor"], info["origin"])
        meta.update(V0_mesh=v0, Vw_mesh=e0 - v0)
        apex = apex_positions(case_dir, info) if "apex_endo" in info else None
        for k in range(len(V)):
            t = (k + 1) * T / n_steps
            row = dict(step=k + 1, t=t, P=spec["P_max"] * t / T, V=V[k], V_wall=E[k] - V[k])
            if apex is not None:
                row.update(apex_endo_z=apex[k, 2], apex_epi_z=apex[k, 5])
            rows.append(row)
        rows.insert(0, dict(step=0, t=0.0, P=0.0, V=v0, V_wall=e0 - v0,
                            **({"apex_endo_z": info["apex_endo"][2], "apex_epi_z": info["apex_epi"][2]}
                               if apex is not None else {})))
        with open(os.path.join(case_dir, "pv.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        if not a.keep_all:
            for p in files[:-1]:
                os.remove(p)
    with open(os.path.join(case_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({k: meta[k] for k in ("n_cells", "t_solve", "returncode", "complete")}))
    return 0 if meta["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
