#!/usr/bin/env python3
"""
Static inflation of the ChamberCylinder block of svZeroDSolver, the thick-walled cylinder of Genet et al. (2023),
with an isotropic wall, for the checks of scripts/cylinder_0d.py.

The block (branch claude/thick-walled-cylinder-model-9fa5df of github.com/mrp089/svZeroDSolver) discretizes the
radial fields of the cylinder with linear finite elements through the wall and a mixed u/p formulation. This
script ramps the cavity pressure to a constant value, holds it until the volume settles, and stores the cavity
volume, the axial and the twist strain for 6, 12 and 24 elements, together with the reduced model of the
branch's own verification kit (static_reference: exact incompressibility, generalized coordinates r_i, lambda
and beta, Gauss-Legendre in R). Cases:
  nh        neo-Hookean wall with the tensile C1 of phantom Mg1,s1 and its V0 and whole-septum Vw,
            aspect L/(2 Ri) = 1.5, P = 1, 4 and 10 kPa
  nh_long   the same at L/(2 Ri) = 3 and P = 4 kPa (the pressure-volume relation does not depend on L)
  genet     the isotropic part of the passive law of Genet et al. (C1 = 7 Pa, C3 = 700 Pa, C4 = 2) on their
            baseline geometry (65 mL cavity, 130 mL wall, L/(2 Ri) = 1.5), P = 0.5, 1 and 2 kPa
  ho        the passive law of the 3D cohort, the isotropic Holzapfel-Ogden term with the cohort's a and b
            (parameters a_iso, b_iso of the block), on the V0 and Vw of cohort case H8.1_T0.53 at P = 2, 10 and
            50 mmHg, and of the corner cases H9.2_T0.36 and H7_T0.7 at 50 mmHg (12 and 24 elements); the reduced
            model of the verification kit has no such term, so these rows are block only
The fibre term is switched off (C5 = 0), so the helix angles do not enter.

Needs the Python module of svZeroDSolver built from that branch with data/cylinder/svzerod_chamber_cylinder_ho.patch
applied (it adds a_iso and b_iso) and its scripts/ChamberCylinder/ (numpy, scipy, pandas). Not part of make: its
output data/cylinder/chamber_cylinder_block.csv is committed.

Usage:  PYTHONPATH=<svZeroDSolver>/build/python python3 scripts/cylinder_block_check.py --svzerod <svZeroDSolver>
"""
import argparse
import csv
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data", "cylinder", "chamber_cylinder_block.csv")
NES = [6, 12, 24]


def geometry(V0_mL, Vw_mL, aspect):
    """Ri, Re, L [m] of the cylinder with cavity V0, wall Vw and L = 2 aspect Ri."""
    V0, Vw = V0_mL * 1e-6, Vw_mL * 1e-6
    Ri = (V0 / (2 * math.pi * aspect)) ** (1 / 3)
    L = 2 * aspect * Ri
    return dict(Ri=Ri, Re=math.sqrt(Ri**2 + Vw / (math.pi * L)), length=L, alpha_endo=60.0, alpha_epi=-60.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--svzerod", required=True, help="svZeroDSolver checkout of the branch, with the Python module built")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    sys.path.insert(0, os.path.join(args.svzerod, "scripts", "ChamberCylinder"))
    sys.path.insert(0, HERE)
    import ChamberCylinder_verification as CV                                      # noqa: E402
    import kolawole_fit as kf                                                       # noqa: E402
    import cohort_reanalysis as cr                                                  # noqa: E402

    h = next(x for x in kf.load_hearts() if x.name == "Mg1,s1")
    nh = dict(C1=h.C1 * 1e3, C2=0.0, C3=0.0, C4=0.0, C5=0.0, C6=0.0)
    genet = dict(C1=7.0, C2=0.0, C3=700.0, C4=2.0, C5=0.0, C6=0.0)
    co = {d["case"]: d for d in cr.load_cohort()}
    ho = lambda d: dict(C1=0.0, C2=0.0, C3=0.0, C4=0.0, C5=0.0, C6=0.0, a_iso=d["a"] * 1e3, b_iso=d["b"])
    wall = lambda d: cr.volumes(cr.R_COH, d["H"], d["T"])[1]
    mm = cr.MMHG * 1e3                                                              # Pa per mmHg
    cases = [("nh", nh, h.V0, h.Vwn, 1.5, [1e3, 4e3, 1e4], NES, ""),
             ("nh_long", nh, h.V0, h.Vwn, 3.0, [4e3], [12], ""),
             ("genet", genet, 65.0, 130.0, 1.5, [500.0, 1000.0, 2000.0], NES, "")]
    for name, Ps, nes in [("H8.1_T0.53", [2 * mm, 10 * mm, 50 * mm], NES), ("H9.2_T0.36", [50 * mm], NES[1:]), ("H7_T0.7", [50 * mm], NES[1:])]:
        d = co[name]
        cases.append(("ho", ho(d), d["V0"], wall(d), 1.5, Ps, nes, name))
    rows = []
    for name, mat, V0, Vw, aspect, Ps, nes, coh in cases:
        geom = geometry(V0, Vw, aspect)
        Vref = math.pi * geom["Ri"] ** 2 * geom["length"]
        common = dict(case=name if not coh else f"{name}_{coh}", cohort_case=coh, C1_kPa=mat["C1"] / 1e3, C3_kPa=mat["C3"] / 1e3, C4=mat["C4"],
                      a_kPa=mat.get("a_iso", 0.0) / 1e3, b=mat.get("b_iso", 0.0), V0_mL=V0, Vw_mL=Vw, aspect=aspect)
        for P in Ps:
            t = time.time()
            if "a_iso" not in mat:
                ref = CV.static_reference(P, mat, geom)
                rows.append(dict(common, P_kPa=P / 1e3, source="reduced", ne=0, V_over_V0=ref["V"] / Vref, axial_stretch=ref["q"][1],
                                 twist_per_length_1_per_m=ref["q"][2], settle=0.0))
            for ne in nes:
                blk = CV.static_block(P, mat, geom, ne, Thold=10.0, dt=1e-2)
                rows.append(dict(common, P_kPa=P / 1e3, source="block", ne=ne, V_over_V0=blk["V"] / Vref, axial_stretch=1.0 + blk["eps"],
                                 twist_per_length_1_per_m=blk["beta"], settle=blk["settle"]))
            print(f"{common['case']}, P = {P:g} Pa ({time.time() - t:.0f} s): "
                  + ", ".join(f"{r['source']} {r['ne']}: {r['V_over_V0']:.7f}" for r in rows if r["case"] == common["case"] and r["P_kPa"] == P / 1e3), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        f.write("# generated by scripts/cylinder_block_check.py from the ChamberCylinder block of svZeroDSolver -- do not edit\n")
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
