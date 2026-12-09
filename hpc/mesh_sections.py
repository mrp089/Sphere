#!/usr/bin/env python
"""Long-axis sections of example hearts for the meshing report: each heart's
source mesh is read as hpc/mesh_whole.py reads it and cut by its view plane
(mesh_whole.view_plane), and so is each remeshed mesh <name>_whole_<h mm>.npz
found in --whole.

    python hpc/mesh_sections.py RAW OUT --names NAME ... [--eva PATH] [--whole DIR]

writes OUT/<name>_sections.npz (origin, normal [m], source_xyz, source_offsets,
source_tag and h<h mm>_xyz, ... for each remeshed mesh), as mesh_whole.py does
for its examples.
"""
import argparse
import glob
import os
import re
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "fem"))
import numpy as np                                  # noqa: E402
import prepare_cohort as pc                         # noqa: E402
from mesh_whole import section, source_of, view_plane   # noqa: E402


def source_mesh(task, tmp):
    import patient
    group = task["group"]
    if "archive" in task:
        pc.unpack(task["archive"], tmp, pc.SOURCES[group]["skip"])
        path, _ = pc.find_mesh(tmp, pc.SOURCES[group]["patterns"])
    else:
        path = task["mesh"]
    src = source_of(group)
    return patient.read_mesh(path, tag_name=src["tag_name"], scale=src["scale"]), src


def cut_whole(name, origin, normal, whole_dir):
    out = {}
    for p in sorted(glob.glob(os.path.join(whole_dir, f"{name}_whole_*mm.npz"))):
        h = re.search(r"_whole_(.+)mm\.npz$", p).group(1)
        z = np.load(p)
        for k, v in section(z["points"], z["tets"], z["tags"], origin, normal).items():
            out[f"h{h}_{k}"] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("out")
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--eva", default=None, help="eva's mesh, a heart with no archive")
    ap.add_argument("--whole", default=None, help="folder of <name>_whole_<h mm>.npz to cut by the same plane")
    ap.add_argument("--tmp", default=os.environ.get("TMPDIR", "/tmp"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tasks = {t["name"]: t for t in pc.tasks(a.raw)}
    if a.eva:
        tasks["eva"] = dict(name="eva", group="pfaller", mesh=a.eva)
    for name in a.names:
        tmp = tempfile.mkdtemp(prefix=name + "_", dir=a.tmp)
        try:
            m, src = source_mesh(tasks[name], tmp)
            o, n = view_plane(m, src)
            sec = dict(origin=o, normal=n)
            sec.update({f"source_{k}": v for k, v in section(m["points"], m["tets"], m["tags"], o, n).items()})
            if a.whole:
                sec.update(cut_whole(name, o, n, a.whole))
            np.savez_compressed(os.path.join(a.out, f"{name}_sections.npz"), **sec)
            print(name, "normal", np.round(n, 3), "polygons",
                  {k[:-len("_offsets")]: len(v) - 1 for k, v in sec.items() if k.endswith("_offsets")}, flush=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
