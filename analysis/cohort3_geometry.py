"""Geometry of the published hearts of the cohort study:
results/cohort3/geometry.json {heart: measures}.

    python analysis/cohort3_geometry.py MESHES [--out results/cohort3/geometry.json]

MESHES is the folder of prepared meshes (hpc/prepare_cohort.py; the archive
cohort3meshes.tar.gz of its job, which stays on Bouchet). Per heart: the
measures that hpc/prepare_patient.py stored with the mesh
(fem.patient.biv_measures_patient: cavity volumes closed over their rims, wall
volumes and midwall areas of the LV free wall, septum and RV free wall, the
non-contractile areas that close the cut base; SI units), the LV cavity length
and rim spread of analysis/patient_lv_length.py, the source group and the mesh
size. A heart whose stored measures lack the dead areas takes its measures from
results/tier3/geometry.json (eva). For the hearts of tier 3 the measures are
compared with results/tier3/geometry.json.
"""
import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from patient_lv_length import lengths  # noqa: E402

T3 = os.path.join(ROOT, "results", "tier3", "geometry.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("meshes")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "cohort3", "geometry.json"))
    a = ap.parse_args()
    t3 = json.load(open(T3)) if os.path.exists(T3) else {}
    summary = os.path.join(a.meshes, "summary.json")
    groups = {r["name"]: r.get("group") for r in json.load(open(summary))} if os.path.exists(summary) else {}
    out = {}
    for p in sorted(glob.glob(os.path.join(a.meshes, "*.npz"))):
        name = os.path.basename(p)[:-4]
        info = json.load(open(p[:-4] + ".json"))
        m = dict(info["measures"])
        if "A_dead_lv" not in m:
            if name not in t3:
                raise RuntimeError(f"{name}: no dead areas, and not in {T3}")
            m = dict(t3[name])
        m.update(lengths(p), group=groups.get(name, info.get("group")), n_cells=info.get("n_cells"),
                 source=info.get("source"))
        out[name] = m
    for name in sorted(set(out) & set(t3)):
        keys = [k for k in t3[name] if isinstance(t3[name][k], float) and k in out[name] and t3[name][k] != 0.0]
        d = max(abs(out[name][k] / t3[name][k] - 1.0) for k in keys)
        print(f"{name}: measures against tier 3, largest relative difference {d:.2e} ({len(keys)} measures)")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print(f"wrote {a.out} ({len(out)} hearts)")


if __name__ == "__main__":
    main()
