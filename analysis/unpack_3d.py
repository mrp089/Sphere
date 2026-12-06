"""Rebuild results/3d/<case>/pv.csv and meta.json from a compact transfer file.

    python analysis/unpack_3d.py results/3d/transfer_wallA.json

The 3D cases run on Bouchet (hpc/run_case.py). Their pressure-volume curves
were moved here as one JSON object per case: the columns of pv.csv other
than step, t and P ("c"), the number of rows ("n", the unloaded state
included), the meta.json entries other than the spec ("m"), and the column
values as zlib-compressed, base64-encoded little-endian float32 ("d").
Step, time and pressure follow from the spec (hpc/make_specs.py) exactly as
run_case.py computes them; the volumes carry float32 precision (relative
6e-8).
"""
import base64
import csv
import json
import os
import sys
import zlib

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "hpc"))


def main(path, out=os.path.join(ROOT, "results", "3d")):
    from make_specs import specs
    spec = {s["name"]: s for s in specs()}
    data = json.load(open(path))
    for name, c in sorted(data.items()):
        s = spec[name]
        arr = np.frombuffer(zlib.decompress(base64.b64decode(c["d"])), dtype="<f4").reshape(c["n"], len(c["c"]))
        n_steps, T = s.get("n_steps", 80), s.get("T", 20.0)
        P_max = s.get("P_lv_max", s["P_max"])
        rows = []
        for k in range(c["n"]):
            t = 0.0 if k == 0 else k * T / n_steps
            P = 0.0 if k == 0 else P_max * t / T
            row = dict(step=k, t=t, P=P)
            row.update({col: float(v) for col, v in zip(c["c"], arr[k])})
            rows.append(row)
        if abs(rows[1]["P"] - c["P"][0]) > 1e-9 * P_max or abs(rows[-1]["P"] - c["P"][1]) > 1e-9 * P_max:
            raise ValueError(f"{name}: pressures {rows[1]['P']}, {rows[-1]['P']} differ from the transferred {c['P']}")
        d = os.path.join(out, name)
        os.makedirs(d, exist_ok=True)
        cols = ["step", "t", "P"] + c["c"]
        with open(os.path.join(d, "pv.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        meta = dict(spec=s, **c["m"])
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        print(f"{name}: {c['n']} rows, V0 {1e6 * rows[0]['V']:.3f} mL, V(30 mmHg) {1e6 * rows[-1]['V']:.3f} mL")


if __name__ == "__main__":
    main(sys.argv[1])
