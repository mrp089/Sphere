"""Prepare a patient-specific biventricular mesh for the 3D cases.

    python hpc/prepare_patient.py <mesh> <name> --out data/patients [--h 0.003]
        [--lv-tags 1] [--rv-tags 2] [--tag-name tags] [--scale 0.001]

<mesh> is a legacy VTK, VTK XML or EnSight file, or a CARP prefix, with
element tags (fem/patient.py read_mesh). The ventricles (tags --lv-tags and
--rv-tags) are cut out at their interface with the other tags (the base; only
with --base-tags if given), remeshed at size --h with gmsh (the boundary cut
into disk-shaped patches, each reparametrized) as straight-sided quadratic
tetrahedra and given rule-based fibers (helix +60 to -60 degrees).
For ventricles under one tag (eva: --lv-tags 1 --rv-tags 1), the LV and RV
split by distance and --lv-neighbor-tag (the aorta) finds the left
endocardium. Writes <out>/<name>.npz (mesh,
faces, regions, fibers, measures; fem/patient.py load) and <out>/<name>.json
(measures, mesh sizes and what was found on the way).
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "fem"))
import patient  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh")
    ap.add_argument("name")
    ap.add_argument("--out", default="data/patients")
    ap.add_argument("--h", type=float, default=3e-3)
    ap.add_argument("--lv-tags", type=int, nargs="+", default=[1])
    ap.add_argument("--rv-tags", type=int, nargs="+", default=[2])
    ap.add_argument("--tag-name", default=None)
    ap.add_argument("--scale", type=float, default=None, help="to m; default from the extent")
    ap.add_argument("--angle", type=float, default=40.0, help="feature angle of the surface classification")
    ap.add_argument("--inspect", action="store_true", help="only print the tags, their volumes and adjacency")
    ap.add_argument("--coarsen", type=float, default=0.5,
                    help="decimate the boundary to edges of about this times h before gmsh (0: off)")
    ap.add_argument("--verbose", action="store_true", help="gmsh messages")
    ap.add_argument("--method", default="patches", choices=("patches", "mmg", "reparam", "discrete"),
                    help="gmsh remeshes the boundary cut into disk-shaped patches (default); MMG3D adapts "
                         "the cut-out elements (needs mmgpy); gmsh reparametrizes its own classification "
                         "of the boundary, or keeps the decimated one")
    ap.add_argument("--hausd", type=float, default=None, help="MMG Hausdorff distance [m]; default h/10")
    ap.add_argument("--base-tags", type=int, nargs="+", default=None,
                    help="only faces shared with these tags are base; faces shared with others are free")
    ap.add_argument("--lv-neighbor-tag", type=int, default=None,
                    help="the left endocardium meets the base faces shared with this tag (the aorta)")
    a = ap.parse_args()

    def log(msg):
        print(f"[{time.time() - t0:7.1f} s] {msg}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    m = patient.read_mesh(a.mesh, tag_name=a.tag_name, scale=a.scale)
    t_read = time.time() - t0
    if a.inspect:
        stats, adj = patient.tag_adjacency(m)
        print(json.dumps(dict(name=a.name, scale=m["scale"], n_tets=int(len(m["tets"])), n_points=int(len(m["points"])),
                              cell_arrays=sorted(m["cell"]), point_arrays=sorted(m["point"]), tags=stats,
                              faces_between_tags=adj)))
        return
    log(f"read {len(m['tets'])} tetrahedra, tags {sorted(set(m['tags'].tolist()))}")
    s = patient.ventricle_surface(m, tuple(a.lv_tags), tuple(a.rv_tags), log=log, base_tags=a.base_tags,
                                  lv_neighbor_tag=a.lv_neighbor_tag)
    log(f"boundary {len(s['tri'])} triangles {dict(zip(*[x.tolist() for x in __import__('numpy').unique(s['label'], return_counts=True)]))}, "
        f"component areas [cm2] {[round(x * 1e4, 1) for x in s['component_areas']]}, LV share {[round(x, 2) for x in s['component_lv_share']]}, "
        f"edges {patient.edge_multiplicity(s['tri'])}, dropped {s['n_dropped']} elements, {s['n_void']} void triangles")
    new = patient.remesh(s, m, a.h, angle=a.angle, lv_tags=tuple(a.lv_tags), coarsen=a.coarsen, log=log,
                         verbose=a.verbose, method=a.method, hausd=a.hausd)
    fib = patient.rule_fibers(new)
    new.update(fiber=fib["fiber"], sheet=fib["sheet"])
    new["measures"] = patient.biv_measures_patient(new)
    log("fibers and measures done")
    patient.save(os.path.join(a.out, a.name + ".npz"), new)
    info = dict(name=a.name, source=os.path.basename(a.mesh), h=a.h, lv_tags=a.lv_tags, rv_tags=a.rv_tags,
                base_tags=a.base_tags, lv_neighbor_tag=a.lv_neighbor_tag, method=a.method, hausd=a.hausd,
                scale=m["scale"], n_tets_in=int(len(m["tets"])), tags_in=sorted(set(m["tags"].tolist())),
                cell_arrays_in=sorted(m["cell"]), point_arrays_in=sorted(m["point"]),
                n_tri=int(len(s["tri"])), labels={k: int((s["label"] == k).sum()) for k in set(s["label"])},
                component_areas_cm2=[round(x * 1e4, 3) for x in s["component_areas"]],
                component_lv_share=[round(x, 3) for x in s["component_lv_share"]],
                n_nodes=int(len(new["points"])), n_cells=int(len(new["cells"])),
                faces={k: int(len(c)) for k, (c, _) in new["faces"].items()},
                measures=new["measures"], t_read=t_read, t_total=time.time() - t0)
    with open(os.path.join(a.out, a.name + ".json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps({k: info[k] for k in ("name", "n_cells", "faces", "component_areas_cm2")}))
    print(json.dumps({k: round(v * (1e6 if k.startswith("V") else 1e4 if k.startswith("A") else 1e3), 2)
                      for k, v in new["measures"].items()}))


if __name__ == "__main__":
    main()
