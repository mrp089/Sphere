#!/usr/bin/env python
"""Whole-heart meshing test: every heart of the cohort remeshed by MMG3D at
uniform sizes with no cut (all four chambers, valve planes and vessel stubs,
where the source labels them), and, for comparison, the cut-out ventricles
remeshed by MMG3D as well. The cohort preparation of 2026-12-08 cut the
ventricles out and meshed them with gmsh patches and tetgen, which failed on
17 of 161 hearts.

    python hpc/mesh_whole.py RAW OUT [--h 3e-3 2e-3] [--cut-h 3e-3] [--jobs 12]
                             [--only GLOB ...] [--eva PATH] [--examples NAME ...]
                             [--optim none|optim|nosurf] [--old-clean]

RAW is the folder of the raw archives (hpc/prepare_cohort.py). Each heart
runs in a subprocess of its own (MMG can abort the process) and writes
OUT/<heart>.json and .log; the examples (--examples all: every heart) also OUT/<heart>_whole_<h mm>.npz
(linear mesh: points [m], tets, tags, tri, tri_ref). OUT/summary.json lists
them all. In each try, a heart's mesh is cleaned (patient.clean_whole, which
keeps the cavities closed unless --old-clean), then remeshed
(patient.remesh_whole, with a second MMG pass that optimizes the mesh, by
default with its surfaces kept); a try fails if MMG fails or the cavities
change, and is followed by one with looser settings; the record says which
try worked and holds the cavities (chamber, volume) of the source, the
cleaned and the remeshed mesh.
"""
import argparse
import concurrent.futures as cf
import fnmatch
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "fem"))
import numpy as np                         # noqa: E402
import prepare_cohort as pc                # noqa: E402

# settings tried in order until MMG succeeds: tag smoothing strength, hausd / h
TRIES = ((1, 0.1), (1, 0.3), (2, 0.3), (3, 0.5))


def source_of(group):
    """Tags of the ventricles and how to read a heart of this group; eva (group
    pfaller) has both ventricles under tag 1."""
    return pc.SOURCES.get(group, dict(lv=[1], rv=[1] if group == "pfaller" else [2], tag_name=None, scale=None))


def whole(m, h, log, optim=None, gentle=True):
    """Clean and remesh a heart at size h, trying TRIES in turn; a try fails if
    MMG fails or if the remeshed mesh does not have the cavities (chambers and
    volumes, patient.cavities_match) that the cleaned mesh has."""
    import patient
    tries = []
    for strength, hf in TRIES:
        t0 = time.time()
        try:
            cl, dropped, retagged = patient.clean_whole(m, strength=strength, log=log, gentle=gentle)
            new = patient.remesh_whole(cl, h, hausd=hf * h, log=log, optim=optim)
            cav = patient.cavity_table(new["points"], new["tets"], new["tags"])
            info = cl.get("clean", {})
            if gentle:
                ok, txt = patient.cavities_match(info["cavities"], cav)
                log(f"cavities: {txt}")
                if not ok:
                    raise RuntimeError(f"cavities changed: {txt}")
            met = patient.whole_metrics(m, new, h)
            tries.append(dict(strength=strength, hausd_h=hf, ok=True, t=time.time() - t0))
            met.update(ok=True, tries=tries, dropped=int(dropped), retagged=int(retagged), t_mmg=new["t"],
                       optim=optim, quality_first=new.get("quality_first"),
                       clean={k: v for k, v in info.items() if not k.startswith("cavities")},
                       cavities=dict(src=info.get("cavities_src"), clean=info.get("cavities"), new=cav))
            return met, new
        except Exception as e:   # MMG raises RuntimeError; anything else is recorded too
            tries.append(dict(strength=strength, hausd_h=hf, ok=False, t=time.time() - t0,
                              error=f"{type(e).__name__}: {e}"))
            log(f"h {h * 1e3:g} mm, strength {strength}, hausd {hf} h: {type(e).__name__}: {e}")
    return dict(ok=False, tries=tries, h_mm=h * 1e3), None


def cut(m, src, h, log):
    import patient
    t0 = time.time()
    try:
        s = patient.ventricle_surface(m, tuple(src["lv"]), tuple(src["rv"]), log=log)
        new = patient.remesh(s, m, h, order=1, lv_tags=tuple(src["lv"]), log=log, method="mmg")
        x = new["points"][new["cells"][:, :4]]
        v = np.einsum("ij,ij->i", x[:, 1] - x[:, 0], np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 0])) / 6.0
        return dict(ok=True, h_mm=h * 1e3, n_tets=int(len(new["cells"])), inverted=int((v <= 0).sum()),
                    faces={k: int(len(c)) for k, (c, _) in new["faces"].items()}, t=time.time() - t0)
    except Exception as e:
        return dict(ok=False, h_mm=h * 1e3, error=f"{type(e).__name__}: {e}", t=time.time() - t0)


def view_plane(m, src):
    """A long-axis plane through both ventricles (a four-chamber view where
    the heart has four): it holds the LV's long axis (the principal axis of
    its elements, weighted by volume) and the direction from the LV to the RV
    centroid, and passes through the midpoint of the two centroids. With the
    ventricles under one tag (eva) or no RV tag, it holds the two largest
    principal axes of the LV tag's elements and passes through their centroid.
    (The principal axis of the whole mesh is no long axis where the heart is
    wider than long, as the UK Biobank ventricles cut at the base are.)"""
    P, T, g = m["points"], np.asarray(m["tets"])[:, :4], np.asarray(m["tags"])
    x = P[T]
    c = x.mean(axis=1)
    vol = np.abs(np.einsum("ij,ij->i", x[:, 1] - x[:, 0], np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]))) / 6.0
    lv, rv = np.isin(g, src["lv"]), np.isin(g, src["rv"])
    if not lv.any():
        lv = np.ones(len(g), bool)
    o_lv = np.average(c[lv], axis=0, weights=vol[lv])
    w, U = np.linalg.eigh(np.cov((c[lv] - o_lv).T, aweights=vol[lv]))
    axis = U[:, -1]
    if rv.any() and not set(src["lv"]) & set(src["rv"]):
        o_rv = np.average(c[rv], axis=0, weights=vol[rv])
        d = o_rv - o_lv
        d -= (d @ axis) * axis
        n, o = np.cross(axis, d), 0.5 * (o_lv + o_rv)
    else:
        n, o = U[:, 0], o_lv
    return o, n / np.linalg.norm(n)


def section(points, tets, tags, origin, normal):
    """The cut of a tetrahedral mesh by a plane (VTK): polygon corners [m]
    flattened to rows (offsets), and each polygon's tag."""
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPlane, vtkUnstructuredGrid, VTK_TETRA
    from vtkmodules.vtkFiltersCore import vtkCutter
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
    T = np.asarray(tets)[:, :4]
    ug = vtkUnstructuredGrid()
    pts = vtkPoints()
    pts.SetData(numpy_to_vtk(np.ascontiguousarray(points, dtype=float), deep=1))
    ug.SetPoints(pts)
    ca = vtkCellArray()
    ca.SetData(numpy_to_vtkIdTypeArray(np.arange(0, 4 * len(T) + 1, 4, dtype=np.int64), deep=1),
               numpy_to_vtkIdTypeArray(T.astype(np.int64).ravel(), deep=1))
    ug.SetCells(VTK_TETRA, ca)
    a = numpy_to_vtk(np.asarray(tags).astype(np.int32), deep=1)
    a.SetName("tag")
    ug.GetCellData().AddArray(a)
    pl = vtkPlane()
    pl.SetOrigin(*map(float, origin))
    pl.SetNormal(*map(float, normal))
    cu = vtkCutter()
    cu.SetCutFunction(pl)
    cu.SetInputData(ug)
    cu.GenerateTrianglesOff()
    cu.Update()
    pd = cu.GetOutput()
    if pd.GetNumberOfCells() == 0:
        return dict(xyz=np.zeros((0, 3)), offsets=np.zeros(1, np.int64), tag=np.zeros(0, np.int32))
    X = vtk_to_numpy(pd.GetPoints().GetData())
    polys = pd.GetPolys()
    off = vtk_to_numpy(polys.GetOffsetsArray()).astype(np.int64)
    con = vtk_to_numpy(polys.GetConnectivityArray()).astype(np.int64)
    return dict(xyz=X[con].astype(np.float32), offsets=off, tag=vtk_to_numpy(pd.GetCellData().GetArray("tag")).astype(np.int32))


def one(task, out, hs, cut_h, examples, tmproot, optim=None, gentle=True):
    import patient
    name, group = task["name"], task["group"]
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:7.1f} s] {msg}", flush=True)
    rec = dict(name=name, group=group)
    if "all" in examples:
        examples = set(examples) | {name}
    tmp = None
    try:
        if "archive" in task:
            tmp = tempfile.mkdtemp(prefix=name + "_", dir=tmproot)
            pc.unpack(task["archive"], tmp, pc.SOURCES[group]["skip"])
            path, cands = pc.find_mesh(tmp, pc.SOURCES[group]["patterns"])
            rec["mesh_in_archive"] = os.path.relpath(path, tmp)
        else:
            path = task["mesh"]
        src = source_of(group)
        m = patient.read_mesh(path, tag_name=src["tag_name"], scale=src["scale"])
        stats, adj = patient.tag_adjacency(m)
        pts = m["points"]
        rec["source"] = dict(n_tets=int(len(m["tets"])), n_points=int(len(pts)), scale=m["scale"],
                             extent_mm=np.round(np.ptp(pts, axis=0) * 1e3, 1).tolist(),
                             cell_arrays=sorted(m["cell"]), point_arrays=sorted(m["point"]),
                             tags=stats, faces_between_tags=adj)
        log(f"read {len(m['tets'])} elements, tags {sorted(stats)}")
        sections = {}
        if name in examples:
            o, n = view_plane(m, src)
            sections = dict(origin=o, normal=n)
            for k, v in section(m["points"], m["tets"], m["tags"], o, n).items():
                sections[f"source_{k}"] = v
        rec["whole"] = {}
        for h in hs:
            met, new = whole(m, h, log, optim=optim, gentle=gentle)
            rec["whole"][f"{h * 1e3:g}"] = met
            if new is not None and name in examples:
                np.savez_compressed(os.path.join(out, f"{name}_whole_{h * 1e3:g}mm.npz"), points=new["points"],
                                    tets=new["tets"], tags=new["tags"], tri=new["tri"], tri_ref=new["tri_ref"],
                                    quality=new["quality"])
                for k, v in section(new["points"], new["tets"], new["tags"], sections["origin"],
                                    sections["normal"]).items():
                    sections[f"h{h * 1e3:g}_{k}"] = v
        if sections:
            np.savez_compressed(os.path.join(out, f"{name}_sections.npz"), **sections)
            log(f"whole h {h * 1e3:g} mm: " + (f"{met['n_tets']} elements, quality min {met['quality']['min']:.3f}"
                                              if met["ok"] else "failed"))
        if cut_h and group in pc.SOURCES:
            rec["cut_mmg"] = cut(m, src, cut_h, log)
            log(f"cut + MMG h {cut_h * 1e3:g} mm: " + ("ok" if rec["cut_mmg"]["ok"] else rec["cut_mmg"]["error"]))
        rec["ok"] = True
    except Exception as e:
        rec.update(ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:])
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    rec["t_total"] = time.time() - t0
    with open(os.path.join(out, name + ".json"), "w") as f:
        json.dump(rec, f, indent=1, default=float)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", nargs="?")
    ap.add_argument("out")
    ap.add_argument("--h", type=float, nargs="+", default=[3e-3, 2e-3])
    ap.add_argument("--cut-h", type=float, default=3e-3, help="0: no cut-out comparison")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--only", nargs="+", default=["*"], help="globs on the hearts' names")
    ap.add_argument("--optim", choices=("none", "optim", "nosurf"), default="nosurf",
                    help="second MMG pass that optimizes the mesh at its sizes (nosurf: surfaces kept)")
    ap.add_argument("--old-clean", action="store_true", help="drop elements at non-manifold nodes (opens cavities)")
    ap.add_argument("--eva", default=None, help="eva's mesh (tier 3), a heart with no archive")
    ap.add_argument("--examples", nargs="*", default=[])
    ap.add_argument("--timeout", type=float, default=5400.0, help="per heart [s]")
    ap.add_argument("--tmp", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--one", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.one:
        rec = one(json.loads(a.one), a.out, a.h, a.cut_h, set(a.examples), a.tmp,
                  optim=None if a.optim == "none" else a.optim, gentle=not a.old_clean)
        sys.exit(0 if rec["ok"] else 1)
    match = lambda n: any(fnmatch.fnmatch(n, g) for g in a.only)    # noqa: E731
    todo = [t for t in pc.tasks(a.raw) if match(t["name"])] if a.raw else []
    if a.eva and os.path.exists(a.eva) and match("eva"):
        todo.append(dict(name="eva", group="pfaller", mesh=a.eva))
    print(f"{len(todo)} hearts, {a.jobs} at a time, h {a.h}, cut-out comparison at {a.cut_h}", flush=True)

    def run(task):
        cmd = [sys.executable, os.path.abspath(__file__), "--one", json.dumps(task), a.out, "--h", *map(repr, a.h),
               "--cut-h", repr(a.cut_h), "--tmp", a.tmp, "--optim", a.optim, *(["--old-clean"] if a.old_clean else []),
               "--examples", *a.examples]
        if os.path.exists("/usr/bin/time"):
            cmd = ["/usr/bin/time", "-f", "# %e s, %M kB max"] + cmd
        t0 = time.time()
        with open(os.path.join(a.out, task["name"] + ".log"), "w") as f:
            try:
                r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=a.timeout)
                code = r.returncode
            except subprocess.TimeoutExpired:
                code = "timeout"
        p = os.path.join(a.out, task["name"] + ".json")
        rec = json.load(open(p)) if os.path.exists(p) else dict(name=task["name"], group=task["group"], ok=False)
        if code not in (0, 1):
            rec.update(ok=False, error=f"process ended: {code}")
        rec["t_process"] = time.time() - t0
        return rec

    t0 = time.time()
    out = []
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        for rec in ex.map(run, todo):
            w = rec.get("whole", {})
            print(f"{time.time() - t0:7.0f} s {rec['name']}: " + ("; ".join(
                f"{k} mm " + (f"{v['n_tets']} el, q {v['quality']['min']:.2f}, try {len(v['tries'])}" if v.get("ok")
                              else "FAILED") for k, v in w.items()) or rec.get("error", "?"))
                  + (f"; cut {'ok' if rec['cut_mmg']['ok'] else 'FAILED'}" if "cut_mmg" in rec else ""), flush=True)
            out.append(rec)
    out.sort(key=lambda r: r["name"])
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    for h in a.h:
        k = f"{h * 1e3:g}"
        ok = [r["name"] for r in out if r.get("whole", {}).get(k, {}).get("ok")]
        print(f"whole heart at {k} mm: {len(ok)} of {len(out)} meshed; failed: "
              f"{[r['name'] for r in out if r['name'] not in ok]}")
    if a.cut_h:
        ok = [r["name"] for r in out if r.get("cut_mmg", {}).get("ok")]
        print(f"cut-out ventricles + MMG at {a.cut_h * 1e3:g} mm: {len(ok)} of "
              f"{sum('cut_mmg' in r for r in out)}; failed: {[r['name'] for r in out if 'cut_mmg' in r and r['name'] not in ok]}")
    print(f"{(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
