"""Tests of the pericardial models and base closures on two hearts of tier 3.

    python analysis/bc_tests.py

For every 3D run results/3d/bc_<heart>_A_both_<model>_<closure>/ (hpc/make_specs.py:
EPI_MODELS x BC_TEST_CLOSURES, and re22 with its published closure pub22), one row
of results/bc/tests.csv:
  heart, model, closure     as in the run's name
  converged                 the run reached the top of its ramp with every step
                            converged (hpc/run_case.py)
  P_lv_reached, P_rv_reached  the pressures of the last converged step [mmHg]
  V0_lv, V0_rv              the unloaded cavity volumes [mL]
  V_lv, V_rv                the cavity volumes at the top of the ramp (30 and
                            10 mmHg), empty if the run did not get there [mL]
  base_dz, base_dperp, apex_dz [mm], L_ratio, base_tilt_deg, base_spin_deg,
  axis_tilt_deg             the motion of the base at the last converged step
                            (fem/post.base_motion)
  newton_per_step, ksp_mean Newton iterations per step, Krylov iterations per solve
and results/bc/spread.csv: per heart, cavity and closure, the 3D volume at the top
of the ramp under each pericardial model relative to the median over the models.
"""
import csv
import glob
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES3D = os.path.join(ROOT, "results", "3d")
OUT = os.path.join(ROOT, "results", "bc")
MMHG = 133.322387415
NAME = re.compile(r"^bc_(?P<heart>.+)_A_both_(?P<model>[a-z0-9]+)_(?P<closure>[a-z0-9]+)$")


def read_pv(case_dir):
    with open(os.path.join(case_dir, "pv.csv")) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def last_converged_step(meta, n):
    """Index of the last good step of n (hpc/run_case.py newton_report: before the
    first unconverged, failed or non-finite one)."""
    nr = meta.get("newton", {})
    if nr.get("last_good") is not None:
        return int(nr["last_good"])
    first = nr.get("first_unconverged")
    return n if first is None else max(0, int(first) - 1)


def run_row(case_dir):
    m = NAME.match(os.path.basename(case_dir))
    meta = json.load(open(os.path.join(case_dir, "meta.json")))
    pv = read_pv(case_dir)
    n = len(pv["P"]) - 1
    k = min(last_converged_step(meta, n), n)
    if not np.all(np.isfinite(pv["V"][:k + 1])):
        k = int(np.argmax(~np.isfinite(pv["V"]))) - 1
    row = dict(m.groupdict(), converged=bool(meta.get("converged")),
               P_lv_reached=pv["P"][k] / MMHG, P_rv_reached=pv["P_rv"][k] / MMHG,
               V0_lv=1e6 * pv["V"][0], V0_rv=1e6 * pv["V_rv"][0],
               V_lv=1e6 * pv["V"][-1] if meta.get("converged") else None,
               V_rv=1e6 * pv["V_rv"][-1] if meta.get("converged") else None)
    bm = meta.get("base_motion") or {}
    for key, scale in (("base_dz", 1e3), ("base_dperp", 1e3), ("apex_dz", 1e3), ("L_ratio", 1.0),
                       ("base_tilt_deg", 1.0), ("base_spin_deg", 1.0), ("axis_tilt_deg", 1.0)):
        row[key] = bm[key] * scale if bm.get(key) is not None else None
    nr = meta.get("newton", {})
    steps = max(1, nr.get("steps") or 1)
    row["newton_per_step"] = nr.get("newton_iterations", 0) / steps
    row["ksp_mean"] = nr.get("linear_its_mean")
    return row


def main(res3d=RES3D, out=OUT):
    rows = [run_row(d) for d in sorted(glob.glob(os.path.join(res3d, "bc_*")))
            if NAME.match(os.path.basename(d)) and os.path.exists(os.path.join(d, "meta.json"))]
    if not rows:
        print("no bc_* runs in", res3d)
        return 1
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "tests.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    spread = []
    for heart in sorted({r["heart"] for r in rows}):
        for closure in sorted({r["closure"] for r in rows}):
            sel = [r for r in rows if r["heart"] == heart and r["closure"] == closure and r["converged"]]
            for cav in ("lv", "rv"):
                vals = [r[f"V_{cav}"] for r in sel]
                if len(vals) < 2:
                    continue
                med = float(np.median(vals))
                for r in sel:
                    spread.append(dict(heart=heart, closure=closure, cavity=cav, model=r["model"],
                                       V=r[f"V_{cav}"], dV_rel=r[f"V_{cav}"] / med - 1.0))
    if spread:
        with open(os.path.join(out, "spread.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(spread[0]))
            w.writeheader()
            for r in spread:
                w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    n_ok = sum(r["converged"] for r in rows)
    print(f"{len(rows)} runs, {n_ok} converged; wrote {out}/tests.csv" + (" and spread.csv" if spread else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
