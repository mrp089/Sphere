"""Reduced-model geometry of every biventricular 3D case:
results/tier3/geometry.json {name: measures}, with the measures of
fem.patient.biv_measures_patient (cavity volumes closed over their rims,
wall volumes and midwall areas of the LV free wall, septum and RV free wall
with the septum of the patient meshes, and the non-contractile areas that
close the cut base, fem.meshes.base_dead_areas), in SI units.

    python analysis/biv_geometry.py [--patients measures.json]

- idealized: the idealized BiV of tier 2, meshed again from the spec of its
  runs (gmsh gives the run's mesh: the stored cavity and wall volumes are
  checked to 1e-6) and measured with the patient septum, as the methods
  state (the stored measures of these runs used the ellipsoidal septum);
- the patient hearts: measured on Bouchet on the prepared meshes that the
  tier-3 runs use (t3meshes), by the same function; --patients merges that
  file.
"""
import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "fem"))
import meshes as Me  # noqa: E402
import patient as Pa  # noqa: E402

RES3D = os.path.join(ROOT, "results", "3d")
OUT = os.path.join(ROOT, "results", "tier3", "geometry.json")


def idealized():
    out = None
    for d in sorted(glob.glob(os.path.join(RES3D, "t2_biv_*"))):
        meta = json.load(open(os.path.join(d, "meta.json")))
        s = meta["spec"]
        if out is None:
            g = Me.biv_geometry({k: s[k] for k in ("rs_i", "rl_i", "rs_o", "rl_o", "z_b")},
                                s["rv_center"], s["rv_axes"], s["t_rv"])
            mesh = Me.biv_idealized(g, s["h"], order=2)
            out = Pa.biv_measures_patient(mesh)
            out["n_cells"] = int(len(mesh["cells"]))
            key = {k: s[k] for k in ("rs_i", "rl_i", "rs_o", "rl_o", "z_b", "rv_center", "rv_axes", "t_rv", "h")}
        if {k: s[k] for k in key} != key:
            raise RuntimeError(f"{s['name']}: another idealized geometry")
        for mine, stored in (("V_lv0", meta["V0_mesh"]), ("V_rv0", meta["V0_rv_mesh"]),
                             ("Vw_lv", meta["biv"]["Vw_lv"]), ("Vw_rv", meta["biv"]["Vw_rv"])):
            if abs(out[mine] / stored - 1.0) > 1e-6:
                raise RuntimeError(f"{s['name']}: regenerated mesh differs in {mine}")
        if meta["n_cells"] != out["n_cells"]:
            raise RuntimeError(f"{s['name']}: regenerated mesh has {out['n_cells']} cells, run {meta['n_cells']}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", help="JSON {heart: measures} measured on the tier-3 meshes")
    a = ap.parse_args()
    geo = json.load(open(OUT)) if os.path.exists(OUT) else {}
    if a.patients:
        pat = json.load(open(a.patients))
        for name, m in pat.items():
            if "A_dead_lv" not in m:
                raise RuntimeError(f"{name}: no dead areas in the patient measures")
            geo[name] = m
    geo["idealized"] = idealized()
    with open(OUT, "w") as f:
        json.dump(geo, f, indent=1, sort_keys=True)
    for name, m in sorted(geo.items()):
        print(f"{name:26s} V_lv0 {1e6 * m['V_lv0']:6.1f} V_rv0 {1e6 * m['V_rv0']:6.1f} mL  "
              f"Vw lw/sw/rw {1e6 * m['Vw_lw']:5.1f}/{1e6 * m['Vw_sw']:5.1f}/{1e6 * m['Vw_rw']:5.1f} mL  "
              f"A lw/sw/rw {1e4 * m['A_lw']:5.1f}/{1e4 * m['A_sw']:5.1f}/{1e4 * m['A_rw']:5.1f}  "
              f"dead lv/rv {1e4 * m['A_dead_lv']:4.1f}/{1e4 * m['A_dead_rv']:4.1f} cm2")


if __name__ == "__main__":
    main()
