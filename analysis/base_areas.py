"""Non-contractile (dead) midwall areas of the free walls for the TriSeg
closure of CircAdapt, for biventricular 3D cases whose stored measures
predate them (fem.meshes.base_dead_areas; newer runs carry them in
meta.json):

    python analysis/base_areas.py

The idealized hearts of tier 2 are meshed again from their spec, which gives
the run's mesh (its stored measures are checked to 1e-6); writes
results/tier3/base_areas.json {case: {A_open_lv, A_open_rv, A_base_lw,
A_base_sw, A_base_rw, A_dead_lv, A_dead_rv}} in m^2.
"""
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "fem"))
import meshes as Me  # noqa: E402

RES3D = os.path.join(ROOT, "results", "3d")
OUT = os.path.join(ROOT, "results", "tier3", "base_areas.json")
KEYS = ("A_open_lv", "A_open_rv", "A_base_lw", "A_base_sw", "A_base_rw", "A_dead_lv", "A_dead_rv")


def idealized(spec, stored):
    g = Me.biv_geometry({k: spec[k] for k in ("rs_i", "rl_i", "rs_o", "rl_o", "z_b")},
                        spec["rv_center"], spec["rv_axes"], spec["t_rv"])
    b = Me.biv_measures(Me.biv_idealized(g, spec["h"], order=2))
    for k in ("V_lv0", "V_rv0", "Vw_lw", "Vw_sw", "Vw_rw", "A_lw", "A_sw", "A_rw"):
        if abs(b[k] / stored[k] - 1.0) > 1e-6:
            raise RuntimeError(f"{spec['name']}: regenerated mesh differs in {k}")
    return {k: b[k] for k in KEYS}


def main():
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    cache = {}
    for d in sorted(glob.glob(os.path.join(RES3D, "t2_biv_*"))):
        meta = json.load(open(os.path.join(d, "meta.json")))
        s = meta["spec"]
        key = json.dumps({k: s[k] for k in ("rs_i", "rl_i", "rs_o", "rl_o", "z_b", "rv_center",
                                             "rv_axes", "t_rv", "h")}, sort_keys=True)
        if key not in cache:
            cache[key] = idealized(s, meta["biv"])
        out[s["name"]] = cache[key]
        print(s["name"], {k: round(1e4 * v, 3) for k, v in cache[key].items()}, "cm2")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
