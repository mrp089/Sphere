"""Run one 3D passive inflation case: mesh, svMultiPhysics input, solve, P-V.

    python hpc/run_case.py spec.json --svmp /path/to/svmultiphysics --np 16

spec.json holds one case:

    {"name": "sphere_x2_h2.0", "kind": "sphere_octant", "Ri": 0.025,
     "Re": 0.0361, "h": 0.002, "material": {"a": 2000.0, "b": 4.0},
     "P_max": 4000.0, "n_steps": 80, "T": 20.0}

    {"name": "lv_...", "kind": "lv_ellipsoid", "rs_i": ..., "rl_i": ...,
     "rs_o": ..., "rl_o": ..., "z_b": ..., "h": ..., "base": "fixed",
     "alpha": [60, -60], "material": {...}, "P_max": ..., "n_steps": 80}

    {"name": "t3_...", "kind": "biv_patient", "mesh": "heart.npz",
     "material": {...}, "P_lv_max": ..., "P_rv_max": ..., "n_steps": 80}

    {"name": "c4_...", "kind": "whole_heart", "mesh": "<heart>_whole_3mm.npz",
     "materials": {tissue: {...}}, "pressures": {chamber: P_max}, "epi": {...},
     "k_springs": ..., "n_steps": 80}

A patient mesh (hpc/prepare_patient.py) is looked up in --data, by default
$PATIENT_DATA.

The case runs in <out>/<name>/. Written there: pv.csv (step, t, P, V,
V_wall and, for the ventricle, the apex positions), meta.json (spec, mesh
size, unloaded volumes, solver time) and the final result_*.vtu; the other
steps' result files are deleted unless --keep-all.
"""
import argparse
import csv
import glob
import json
import re
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "fem"))

from cases import sphere_fibers, write_biv_case, write_case, write_lv_case  # noqa: E402
from meshes import (biv_geometry, biv_idealized, biv_measures, lv_ellipsoid, lv_volumes,  # noqa: E402
                    sphere_octant)
from patient import biv_measures_patient, load as load_patient  # noqa: E402
from post import (applied_values, base_motion, capped_volumes, cavity_volumes, result_files,  # noqa: E402
                  surface_snapshot, whole_state_report)
from svmp_io import read_vtu_arrays  # noqa: E402


def build(spec, case_dir, data=None):
    """Mesh and svMultiPhysics input; returns (mesh, info for post-processing)."""
    kw = dict(n_steps=spec.get("n_steps", 80), T=spec.get("T", 20.0),
              newton_tol=spec.get("newton_tol", 1e-7))
    if spec.get("stop_step"):   # the run ends at that step of the n_steps ramp (whole hearts)
        kw["stop_step"] = int(spec["stop_step"])
    if "ls" in spec:   # linear solver settings other than the default of fem/cases.py
        from cases import DEFAULT_LS
        kw["ls"] = dict(DEFAULT_LS, **spec["ls"])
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
    elif spec["kind"] == "biv_idealized":
        lv = {k: spec[k] for k in ("rs_i", "rl_i", "rs_o", "rl_o", "z_b")}
        g = biv_geometry(lv, spec["rv_center"], spec["rv_axes"], spec["t_rv"])
        mesh = biv_idealized(g, spec["h"], order=spec.get("order", 2))
        write_biv_case(case_dir, mesh, spec["material"], spec["P_lv_max"], spec["P_rv_max"],
                       base=spec.get("base", "fixed"), alpha=tuple(spec.get("alpha", (60.0, -60.0))),
                       k_base=spec.get("k_base", 1e3), ramp=spec.get("ramp", "linear"), bc=spec.get("bc"), **kw)
        b = biv_measures_patient(mesh)
        info = dict(factor=1.0, origin=(0.0, 0.0, g["z_b"]), V0=b["V_lv0"], Vw=b["Vw_lv"], biv=b,
                    biv_ellipsoidal=biv_measures(mesh), endo="lv_endo", P_max=spec["P_lv_max"])
    elif spec["kind"] == "biv_patient":
        mesh = load_patient(os.path.join(data or os.environ.get("PATIENT_DATA", "."), spec["mesh"]))
        write_biv_case(case_dir, mesh, spec["material"], spec["P_lv_max"], spec["P_rv_max"],
                       base=spec.get("base", "fixed"), fibers=mesh, ramp=spec.get("ramp", "linear"),
                       bc=spec.get("bc"), **kw)
        b = mesh["measures"]
        info = dict(factor=1.0, origin=None, V0=b["V_lv0"], Vw=b["Vw_lv"], biv=b, endo="lv_endo",
                    P_max=spec["P_lv_max"], capped=True)
    elif spec["kind"] == "phantom":
        # silicone phantom of Kolawole et al. (2023) from its FEBio model in the
        # data archive (--data or $PHANTOM_DATA: kolawole23.zip); the pressures
        # of the model's final load state times pressure_factor, so that the
        # curve passes the measured volumes; the shear modulus of the model
        # unless the spec gives one (the pressure scales with it exactly)
        import zipfile
        from cases import write_phantom_case
        from febio import phantom_mesh, read_feb
        # --data names the archive only when it is one: the cohort jobs pass the folder
        # of the patient meshes there for every run
        archive = data if data and data.endswith(".zip") else os.environ.get("PHANTOM_DATA", "kolawole23.zip")
        with zipfile.ZipFile(archive) as z:
            feb = read_feb(z.read(f"{spec['folder']}/FEBio_models/model.feb").decode("utf-8", "replace"))
        mesh = phantom_mesh(feb)
        G = spec["material"].get("G") or feb["material"]["G"]
        f = spec.get("pressure_factor", 1.5)
        P = {face: f * p * float(np.max(feb["curves"][lc][1])) for face, (p, lc) in feb["loads"].items()}
        dirichlet = {face: "(%d, %d, %d)" % tuple(int(d in dofs) for d in "xyz") for face, dofs in feb["fixed"].items()}
        write_phantom_case(case_dir, mesh, {"type": "neoHookean", "G": G}, P["LVpressure"], P["RVpressure"],
                           dirichlet, **kw)
        info = dict(phantom=True, V0=None, Vw=None, G=G, P_lv_max=P["LVpressure"],
                    P_rv_max=P["RVpressure"], fixed=dirichlet, kappa_feb=feb["material"]["k"])
    elif spec["kind"] == "whole_heart":
        # a whole four-chamber heart (hpc/mesh_whole.py at h_mm, linear tetrahedra with
        # tags), one domain per tissue (fem/whole.py)
        from cases import write_whole_case
        import whole
        m = np.load(os.path.join(data or os.environ.get("PATIENT_DATA", "."), spec["mesh"]))
        mesh = whole.whole_heart(dict(points=m["points"], tets=m["tets"], tags=m["tags"]),
                                 order=spec.get("order", 2), springs=tuple(spec.get("springs", ("right_pv", "svc"))),
                                 alpha=tuple(spec.get("alpha", (60.0, -60.0))), log=print)
        write_whole_case(case_dir, mesh, spec["materials"], spec["pressures"], epi=spec.get("epi"),
                         k_springs=spec.get("k_springs", 1e7), ramp=spec.get("ramp", "linear"), **kw)
        info = dict(whole=True, V0=mesh["cavities"]["LV"], Vw=None, cavities=mesh["cavities"],
                    classes={str(t): {k: v for k, v in c.items() if k in ("tissue", "name", "lining")}
                             for t, c in mesh["classes"].items()},
                    domains={whole.TISSUES[d - 1]: int(n) for d, n in zip(*np.unique(mesh["domain"], return_counts=True))})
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


def newton_report(log_path, tol, min_iter=2):
    """Newton convergence of every load step from the solver log. Each Newton
    line of svMultiPhysics gives the residual relative to the step's first
    (first number) and relative to the run's first (second number;
    Integrator.cpp, output.cpp). A step is accepted when either is below tol
    after at least min_iter iterations, and also when it runs out of
    iterations: those steps are the unconverged ones. residual_growth counts
    Newton iterations whose residual exceeds the step's first a thousandfold
    (the run's first residual is no reference: with the smooth ramp of the
    imaged hearts it belongs to a nearly unloaded first step)."""
    import math
    import re
    # svMultiPhysics writes "!" in place of a bracket around a growing residual
    # or an unconverged linear solve
    num = r"[^\s\[\]!]+"
    pat = re.compile(rf"^\s*ST\s+(\d+)-(\d+)(s?)\s+\S+\s+[\[!]\s*-?\d+\s+({num})\s+({num})\s+{num}\s*[\]!]"
                     r"(?:\s*([\[!])\s*(-?\d+)\s+(-?\d+))?")
    # PETSc with -ksp_converged_reason: "Linear solve converged due to CONVERGED_RTOL iterations 34",
    # "Linear solve did not converge due to DIVERGED_ITS iterations 500"
    ksp = re.compile(r"Linear solve (converged|did not converge) due to (\S+) iterations (\d+)")
    last, ls_warn, ls_its, reasons, growth, failed, last_lin_bad = {}, 0, [], {}, 0, {}, {}
    try:
        with open(log_path, errors="replace") as f:
            for line in f:
                ls_warn += "linear system solution has not converged" in line
                k = ksp.search(line)
                if k:
                    reasons[k.group(2)] = reasons.get(k.group(2), 0) + 1
                    continue
                m = pat.match(line)
                if m:
                    st = int(m.group(1))
                    last[st] = (int(m.group(2)), float(m.group(4)), float(m.group(5)))
                    # a Newton residual far above the step's first one: the solve blew up
                    grew = not (float(m.group(4)) < 1e3)
                    growth += grew
                    if m.group(7) is not None:
                        ls_its.append(abs(int(m.group(7))))
                    # the step failed if any iteration blew up or met a linear solve without
                    # iterations (non-finite system), or if its last linear solve failed
                    lin_bad = m.group(6) == "!"
                    nan_ls = lin_bad and int(m.group(7)) == 0
                    failed[st] = failed.get(st, False) or grew or nan_ls
                    last_lin_bad[st] = lin_bad
    except OSError:
        pass
    bad = [k for k, (it, r1, r0) in sorted(last.items())
           if not (it >= min_iter and min(r1, r0) <= tol * (1.0 + 1e-9))]
    nonfinite = sum(1 for it, r1, r0 in last.values() if not (math.isfinite(r1) and math.isfinite(r0)))
    # last_good: the last step before the first that is unconverged, failed or not finite (svMultiPhysics
    # goes on after a non-finite solve and prints residuals that pass the tolerance). A last linear
    # solve that stopped at its iteration limit still improved an iterate whose Newton residual had
    # met the tolerance: that step counts as good (the whole hearts' solves rarely reach their
    # tolerance); one without iterations (non-finite system) does not.
    worse = sorted(set(bad) | {k for k in last if failed.get(k)
                               or not all(math.isfinite(x) for x in last[k][1:])})
    return dict(steps=len(last), unconverged=len(bad), first_unconverged=bad[0] if bad else None,
                last_good=(worse[0] - 1) if worse else len(last),
                last_linear_unconverged=int(sum(1 for v in last_lin_bad.values() if v)),
                max_iterations=max((it for it, _, _ in last.values()), default=0),
                newton_iterations=int(sum(it for it, _, _ in last.values())),
                linear_solves=len(ls_its), linear_its_mean=float(sum(ls_its) / len(ls_its)) if ls_its else None,
                linear_its_max=max(ls_its, default=None), ksp_reasons=reasons,
                linear_diverged=int(sum(v for r, v in reasons.items() if r.startswith("DIVERGED"))),
                linear_nan=int(reasons.get("DIVERGED_NANORINF", 0)), residual_growth=int(growth),
                linear_warnings=int(ls_warn), nonfinite=nonfinite)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--svmp", required=True)
    ap.add_argument("--np", type=int, default=8)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--keep-all", action="store_true")
    ap.add_argument("--solve-timeout", type=float, default=None,
                    help="stop the solver after this many seconds and keep the steps done")
    ap.add_argument("--data", default=None, help="folder of the patient meshes (default $PATIENT_DATA)")
    a = ap.parse_args()
    with open(a.spec) as f:
        spec = json.load(f)
    case_dir = os.path.join(a.out, spec["name"])
    if os.path.isdir(case_dir):
        shutil.rmtree(case_dir)
    t0 = time.time()
    mesh, info = build(spec, case_dir, a.data)
    t_mesh = time.time() - t0
    with open(os.path.join(case_dir, "run.log"), "w") as log:
        t1 = time.time()
        mpi = ["mpirun", "--oversubscribe"] + (["--allow-run-as-root"] if os.geteuid() == 0 else [])
        proc = subprocess.Popen(mpi + ["-np", str(a.np), a.svmp, "solver.xml"], cwd=case_dir,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        timed_out = False
        try:
            proc.wait(timeout=a.solve_timeout)
        except subprocess.TimeoutExpired:
            import signal
            timed_out = True
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            # ranks that a launcher daemon started in another session: by
            # their working directory
            time.sleep(5)
            here = os.path.realpath(case_dir)
            for pid in os.listdir("/proc"):
                try:
                    if pid.isdigit() and os.path.realpath(f"/proc/{pid}/cwd") == here:
                        os.kill(int(pid), signal.SIGKILL)
                except OSError:
                    pass
        r = proc
        t_solve = time.time() - t1
    n_steps, T = spec.get("n_steps", 80), spec.get("T", 20.0)
    files = result_files(case_dir)
    meta = dict(spec=spec, n_nodes=int(len(mesh["points"])), n_cells=int(len(mesh["cells"])),
                V0=info["V0"], Vw=info["Vw"], t_mesh=t_mesh, t_solve=t_solve, np=a.np,
                returncode=r.returncode, n_results=len(files),
                complete=len(files) == (spec.get("stop_step") or n_steps),
                timed_out=timed_out)
    tol = float(re.search(r"<Tolerance>\s*(\S+)\s*</Tolerance>",
                          open(os.path.join(case_dir, "solver.xml")).read()).group(1))
    meta["newton"] = newton_report(os.path.join(case_dir, "run.log"), tol)
    nr = meta["newton"]
    meta["converged"] = bool(meta["complete"] and nr["unconverged"] == 0 and nr["nonfinite"] == 0
                             and nr["linear_nan"] == 0 and nr["residual_growth"] == 0)
    for k in ("biv", "biv_ellipsoidal"):
        if k in info:
            meta[k] = info[k]
    rows = []
    if files and info.get("phantom"):
        # cavities enclosed by the capped surfaces LVendo and RVendo, as in FEBio
        lv0, VL = (np.abs(v) for v in capped_volumes(case_dir, ["mesh-surfaces/LVendo.vtu"]))
        rv0, VR = (np.abs(v) for v in capped_volumes(case_dir, ["mesh-surfaces/RVendo.vtu"]))
        meta.update(V0=float(lv0), V0_mesh=float(lv0), V0_rv_mesh=float(rv0), G=info["G"],
                    P_lv_max=info["P_lv_max"], P_rv_max=info["P_rv_max"], fixed=info["fixed"],
                    kappa_feb=info["kappa_feb"])
        rows.append(dict(step=0, t=0.0, P=0.0, V=lv0, P_rv=0.0, V_rv=rv0))
        for k in range(len(VL)):
            t = (k + 1) * T / n_steps
            rows.append(dict(step=k + 1, t=t, P=info["P_lv_max"] * t / T, V=VL[k],
                             P_rv=info["P_rv_max"] * t / T, V_rv=VR[k]))
        with open(os.path.join(case_dir, "pv.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        if not a.keep_all:
            for p in files[:-1]:
                os.remove(p)
    elif files and info.get("whole"):
        # the four closed cavities (cavity surfaces face into the cavity: minus the flux)
        tk = np.cumsum(np.full(len(files), T / n_steps))
        lin = spec.get("ramp", "linear") == "linear"
        cols = {}
        for ch in ("LV", "RV", "LA", "RA"):
            v0, V = (-v for v in capped_volumes(case_dir, [f"mesh-surfaces/cav_{ch}.vtu"]))
            dat = os.path.join(case_dir, f"cav_{ch}_pressure.dat")
            P = applied_values(dat, tk, lin) if os.path.exists(dat) else np.zeros(len(V))
            cols[ch] = (v0, V, P)
            meta[f"V0_{ch}_mesh"] = float(v0)
        first = next(iter(spec["pressures"]))   # P and V: the (first) loaded chamber
        meta.update(V0_mesh=meta[f"V0_{first}_mesh"], cavities=info["cavities"], classes=info["classes"],
                    domains=info["domains"], ramp=spec.get("ramp", "linear"), loaded=first)
        row0 = dict(step=0, t=0.0, P=0.0, V=cols[first][0])
        for ch, (v0, V, P) in cols.items():
            row0.update({f"P_{ch}": 0.0, f"V_{ch}": float(v0)})
        rows.append(row0)
        for k in range(len(files)):
            r = dict(step=k + 1, t=float(tk[k]), P=float(cols[first][2][k]), V=float(cols[first][1][k]))
            for ch, (v0, V, P) in cols.items():
                r.update({f"P_{ch}": float(P[k]), f"V_{ch}": float(V[k])})
            rows.append(r)
        with open(os.path.join(case_dir, "pv.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        last = min(len(files), nr["last_good"])
        bad = last + 1 if last < len(files) else None
        if last >= 1:
            # how the tissues deform at the last good step and where the first failed one went
            try:
                import whole
                meta["state"] = whole_state_report(files, mesh["cells"], mesh["domain"], whole.TISSUES, last, bad)
            except Exception as e:   # the report must not cost the run its results
                meta["state_error"] = str(e)[:200]
            try:
                steps = sorted({max(1, last * q // 4) for q in (1, 2, 3, 4)})
                if bad is not None and "nonfinite_nodes" not in meta.get("state", {}).get("bad", {"nonfinite_nodes": 0}):
                    steps.append(bad)   # the failed step's state, for a picture of where it went
                np.savez_compressed(os.path.join(case_dir, "surf.npz"), failed_step=np.int32(bad or 0), **surface_snapshot(
                    case_dir, files, steps, faces=("outer", "cav_LV", "cav_RV", "cav_LA", "cav_RA", "epi", "springs")))
            except Exception as e:
                meta["snapshot_error"] = str(e)[:200]
        if not a.keep_all:
            for p in files[:-1]:
                os.remove(p)
    elif files and "biv" in info:
        moving_base = (spec.get("bc") or {}).get("base", {}).get("kind", "fixed") != "fixed"
        if info.get("capped") or moving_base:
            # cavities closed by fans over their rims; the wall is enclosed by all faces
            # (also on idealized hearts whose base moves: a fixed origin is no longer on the cap)
            lv0, VL = (-v for v in capped_volumes(case_dir, ["mesh-surfaces/lv_endo.vtu"]))
            rv0, VR = (-v for v in capped_volumes(case_dir, ["mesh-surfaces/rv_endo.vtu"]))
            w0, W = capped_volumes(case_dir, [f"mesh-surfaces/{n}.vtu" for n in ("lv_endo", "rv_endo", "epi", "base")])
        else:
            lv0, VL = cavity_volumes(case_dir, "mesh-surfaces/lv_endo.vtu", 1.0, info["origin"])
            rv0, VR = cavity_volumes(case_dir, "mesh-surfaces/rv_endo.vtu", 1.0, info["origin"])
            e0, E = cavity_volumes(case_dir, "mesh-surfaces/epi.vtu", 1.0, info["origin"])
            w0, W = e0 - lv0 - rv0, E - VL - VR
        meta.update(V0_mesh=lv0, V0_rv_mesh=rv0, Vw_mesh=w0)
        rows.append(dict(step=0, t=0.0, P=0.0, V=lv0, P_rv=0.0, V_rv=rv0, V_wall=w0))
        # the pressures that svMultiPhysics applied at each step (linear or smooth ramp)
        tk = np.cumsum(np.full(len(VL), T / n_steps))
        lin = spec.get("ramp", "linear") == "linear"
        PL = applied_values(os.path.join(case_dir, "lv_endo_pressure.dat"), tk, lin)
        PR = applied_values(os.path.join(case_dir, "rv_endo_pressure.dat"), tk, lin)
        meta["ramp"] = spec.get("ramp", "linear")
        for k in range(len(VL)):
            rows.append(dict(step=k + 1, t=float(tk[k]), P=float(PL[k]), V=VL[k],
                             P_rv=float(PR[k]), V_rv=VR[k], V_wall=W[k]))
        with open(os.path.join(case_dir, "pv.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        if moving_base:
            # motion of the base at the last step before the first unconverged one
            last = min(len(files), nr["last_good"])
            if last >= 1:
                try:
                    meta["base_motion"] = dict(step=last, **(base_motion(case_dir, files[last - 1]) or {}))
                except Exception as e:   # the metrics must not cost the run its report
                    meta["base_motion"] = dict(step=last, error=str(e)[:200])
                # surfaces at a quarter, half, three quarters and all of the converged
                # load, for pictures of the deformed heart (surf.npz, under 1 MB)
                try:
                    steps = sorted({max(1, last * q // 4) for q in (1, 2, 3, 4)})
                    np.savez_compressed(os.path.join(case_dir, "surf.npz"),
                                        **surface_snapshot(case_dir, files, steps))
                except Exception as e:
                    meta["snapshot_error"] = str(e)[:200]
        if not a.keep_all:
            for p in files[:-1]:
                os.remove(p)
    elif files:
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
    # a run whose volumes are not all finite and positive has not converged, whatever its log says
    pv_ok = bool(rows and np.all(np.isfinite([r["V"] for r in rows])) and min(r["V"] for r in rows) > 0)
    meta["pv_finite"] = pv_ok
    meta["converged"] = bool(meta["converged"] and pv_ok)
    with open(os.path.join(case_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({k: meta[k] for k in ("n_cells", "t_solve", "returncode", "complete")}))
    return 0 if meta["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
