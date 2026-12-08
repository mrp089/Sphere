"""Every number the manuscript quotes from the results, computed from
results/ and written as LaTeX:

    python analysis/paper_numbers.py [--check] [--draft]

writes manuscript/numbers.tex, which defines \\R{key} for each key below
(the text uses \\R{t1.err.h4} and so on; an unknown key prints ??key in
bold), and results/summary/numbers.csv with the unrounded values. Keys
whose data are not there yet (runs still pending) are left out, so their
\\R prints ??. A wall of tier 2 counts only once all 18 of its ventricles
are in; --draft takes such a wall from the ventricles that are in and
typesets its numbers in red, for drafting the text while runs are pending.
--check lists the keys the manuscript uses that are not defined.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np
from decimal import ROUND_HALF_UP, Decimal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "results")
MECH = ("thin_sphere", "thin_cylinder", "thick_sphere", "one_fiber", "thick_cylinder", "circadapt")

VALUES = {}   # key -> (text, unrounded value)
DRAFT = False          # --draft: also the walls whose runs are not all in, their numbers in red
PROVISIONAL = set()    # key prefixes of those walls


def put(key, value, text):
    if re.search(r"[^A-Za-z0-9.\-]", key):
        raise ValueError(key)
    if not np.isfinite(float(value)):   # a nan in the text means a failed or missing computation
        raise ValueError(f"{key} = {value}")
    if any(key.startswith(p) for p in PROVISIONAL):
        text = r"\textcolor{red}{" + text + "}"
    VALUES[key] = (text, value)


def rnd(x, nd):
    """x rounded half away from zero to nd decimals, as text."""
    q = Decimal(1).scaleb(-nd)
    d = Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP)
    return str(abs(d) if d == 0 else d)      # no "-0" for a small negative number


def num(key, x, nd=1):
    """Number with nd decimals (a negative one as a math minus)."""
    s = rnd(x, nd)
    put(key, x, r"\ensuremath{" + s + "}" if s.startswith("-") else s)


def pct(key, x, nd=0, sign=False):
    """Fraction x as a percentage; sign: always with + or a minus."""
    v = 100.0 * x
    s = rnd(v, nd)
    if sign and not s.startswith("-") and float(s) != 0.0:
        s = "+" + s
    put(key, v, r"\ensuremath{" + s + "}" if s[0] in "+-" else s)


MMHG_PN = 133.322387415

WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")


def count(key, n):
    """A count, spelled out below ten as in the text."""
    n = int(round(n))
    put(key, n, WORDS[n] if 0 <= n < 10 else f"{n}")


def read_csv(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


# --- tier 1 -------------------------------------------------------------------

def tier1():
    rows = read_csv(os.path.join(RES, "tier1", "sphere_errors.csv"))
    by = {}
    for r in rows:
        by.setdefault(r["case"], []).append(r)
    last = {c: v[-1] for c, v in by.items()}
    for key, case in (("h4", "t1_sphere_x2_h4.0"), ("h28", "t1_sphere_x2_h2.8"), ("h2", "t1_sphere_x2_h2.0"),
                      ("h14", "t1_sphere_x2_h1.4"), ("h2n160", "t1_sphere_x2_h2.0_n160")):
        pct(f"t1.err.{key}", -last[case]["err_P"], 2)       # pressure too low by
    pct("t1.errmax.h2", max(abs(r["err_P"]) for r in by["t1_sphere_x2_h2.0"]), 2)
    pct("t1.errmax.x1", max(abs(r["err_P"]) for r in by["t1_sphere_x1_h2.0"]), 2)
    d80 = max(abs(r["wall_drift"]) for r in by["t1_sphere_x2_h2.0"])
    d160 = max(abs(r["wall_drift"]) for r in by["t1_sphere_x2_h2.0_n160"])
    pct("t1.drift.n80", d80, 2)
    pct("t1.drift.n160", d160, 2)
    num("t1.drift.ratio", d80 / d160, 1)
    pct("t1.drift.x1", max(abs(r["wall_drift"]) for r in by["t1_sphere_x1_h2.0"]), 2)
    V0 = 1e6 * json.load(open(os.path.join(RES, "3d", "t1_sphere_x2_h2.0", "meta.json")))["V0"]
    v2, v4 = (last[c]["V_over_V0"] * V0 for c in ("t1_sphere_x2_h2.0", "t1_sphere_x4_h2.0"))
    num("t1.V0", V0, 1)
    num("t1.V30.x2", v2, 1)
    num("t1.V30.x4", v4, 1)
    pct("t1.fill.x2x4", 1.0 - (v4 - V0) / (v2 - V0), 1)
    # Land et al. problem 2
    land = read_csv(os.path.join(RES, "tier1", "land_p2.csv"))
    d3 = {r["case"]: r for r in land if r["model"] == "3D"}
    ref = d3["t1_land_p2_h1.0"]
    num("t1.land.V10", ref["V_10kPa_mL"], 2)
    pct("t1.land.h14", abs(d3["t1_land_p2_h1.4"]["V_10kPa_mL"] / ref["V_10kPa_mL"] - 1.0), 2)
    num("t1.land.apexendo", ref["apex_endo_z_mm"], 2)
    num("t1.land.apexepi", ref["apex_epi_z_mm"], 2)
    # the finest solutions of the codes of Land et al., read from their Fig. 6 (data/land15)
    codes = [r for r in read_csv(os.path.join(ROOT, "data", "land15", "fig6_apex.csv")) if r["in_range"] == 1]
    count("t1.land.ref.n", len(codes))
    for side, key in (("endo", "z_endo_mm"), ("epi", "z_epi_mm")):
        v = [r[key] for r in codes]
        num(f"t1.land.ref.{side}.med", float(np.median(v)), 2)
        num(f"t1.land.ref.{side}.lo", min(v), 1)
        num(f"t1.land.ref.{side}.hi", max(v), 1)
        assert min(v) <= ref[f"apex_{side}_z_mm"] <= max(v), side
        num(f"t1.land.ref.{side}.dev", abs(ref[f"apex_{side}_z_mm"] - float(np.median(v))), 2)
    for r in land:
        if r["model"] in MECH:
            pct(f"t1.land.err.{r['model'].replace('_', '')}", r["V_10kPa_mL"] / ref["V_10kPa_mL"] - 1.0, 0, True)
    # the reduced models on the geometry they assume (sphere, closed cylinder), wall A at 30 mmHg
    own = read_csv(os.path.join(RES, "tier1", "own_geometry.csv"))
    if own:
        for r in own:
            if r["x"] in (1.0, 2.0, 3.0) and r["model"] in ("thin_sphere", "one_fiber", "circadapt", "thin_cylinder"):
                pct(f"t1.own.{r['model'].replace('_', '')}.x{int(r['x'])}", r["err_dV"], 0, True)
        pct("t1.own.thicksphere.maxabs", max(abs(r["err_dV"]) for r in own if r["model"] == "thick_sphere"), 3)
        sel = [r for r in own if r["x"] in (1.0, 2.0, 3.0)
               and r["model"] in ("thin_sphere", "one_fiber", "circadapt", "thin_cylinder")]
        pct("t1.own.maxabs", max(abs(r["err_dV"]) for r in sel), 0)
        # the wall error grows with the wall ratio for every model that has one (abstract, text)
        for m in ("thin_sphere", "one_fiber", "circadapt", "thin_cylinder"):
            e = [abs(r["err_dV"]) for r in sorted(sel, key=lambda r: r["x"]) if r["model"] == m]
            assert e == sorted(e), m


# --- small-strain stiffness (review, Table of small-strain stiffnesses) ----------

def smallstrain():
    """Chamber stiffness dP/dV at V0 of a neo-Hookean wall in units of mu/V0
    (closed forms of the appendix), at x = Vw/V0 = 2, and the comparisons the
    review draws from them."""
    from scipy.optimize import brentq
    x = 2.0
    g, gc = (1 + x) ** (1 / 3) - 1, (1 + x) ** 0.5 - 1
    z = x / (2 + x)                      # z = Vw / (2 Vm) at V0, Vm = V0 + Vw/2
    k = {"thinsphere": 4 * g, "onefiber": 12 * x / (3 + x) ** 2,
         "circadapt": 8 * z * (1 - z) * (1 + z ** 2 / 3 + z ** 4 / 5) * (1 / 3 + z ** 2 / 6 + 0.076 * z ** 4),
         "thicksphere": 4 / 3 * x / (1 + x), "thincylinder": 2 * gc, "thickcylinder": x / (1 + x),
         "uniform": 4 / 3 * np.log(1 + x) ** 2 / x}
    for m, v in k.items():
        num(f"ss.x2.{m}", v, 2)
    ratio = lambda xx: 9 * (1 + xx) / (3 + xx) ** 2   # noqa: E731  one-fiber over thick sphere
    pct("ss.onefiber.max", ratio(1.0) - 1.0, 1)
    assert abs(ratio(1.0) - max(ratio(xx) for xx in np.linspace(0.01, 10, 2000))) < 1e-4
    # largest x up to which the one-fiber model stays within the maximum deviation below the thick sphere
    xl = brentq(lambda xx: ratio(xx) - (2.0 - ratio(1.0)), 1.0, 20.0)
    num("ss.onefiber.xlim", xl, 1)
    pct("ss.circadapt.soft", 1.0 - k["circadapt"] / k["thicksphere"], 0)
    pct("ss.uniform.soft", 1.0 - k["uniform"] / k["thicksphere"], 1)
    pct("ss.poly.stiff", k["circadapt"] / k["uniform"] - 1.0, 1)
    assert 1.95 < k["thinsphere"] / k["thicksphere"] < 2.05   # "twice as stiff" in the review


# --- materials (methods) -------------------------------------------------------

def materials():
    from rom import exact as E
    walls = {"A": dict(a=1000.0, b=4.0), "B": dict(a=500.0, b=4.0, a4f=1000.0, b4f=4.0)}
    for w, mat in walls.items():
        num(f"mat.P24.{w}", E.thick_sphere_pressure(2.4 * 50e-6, 50e-6, 100e-6, mat) / 133.322387415, 0)


# --- tier 2 -------------------------------------------------------------------

FWD = {}   # wall -> {(aspect, wall ratio, base, model): error of the filling volume at 30 mmHg}


def tier2_forward():
    rows = read_csv(os.path.join(RES, "tier2", "forward.csv"))
    for wall in ("A", "B"):
        w = [r for r in rows if r["wall"] == wall]
        done = sorted({r["case"] for r in w if r["model"] == "thin_sphere" and r["P_mmHg"] == 30.0
                       and np.isfinite(r["err_dV"])})
        if len(done) < 18:
            if not (DRAFT and done):
                print(f"tier 2 wall {wall}: {len(done)} of 18 cases at 30 mmHg; its numbers are left out")
                continue
            print(f"DRAFT: tier 2 wall {wall} from {len(done)} of 18 cases (numbers in red)")
            PROVISIONAL.add(f"t2.{wall}.")
            w = [r for r in w if r["case"] in done]
        count(f"t2.{wall}.ncases", len(done))
        at = lambda m, base=None, P=30.0: [r for r in w if r["model"] == m and r["P_mmHg"] == P  # noqa: E731
                                           and (base is None or r["base"] == base)]
        for base in ("fixed", "sliding"):
            for m in MECH:
                pct(f"t2.{wall}.{base}.med.{m.replace('_', '')}", np.median([r["err_dV"] for r in at(m, base)]), 0, True)
        mx = max(abs(r["err_dV"]) for m in MECH for r in at(m))
        pct(f"t2.{wall}.maxabs", mx, 0)
        # how much the thick models' errors change with the wall ratio (same aspect and base)
        spread = 0.0
        for m in ("thick_cylinder", "thick_sphere"):
            for base in ("fixed", "sliding"):
                for a in (1.5, 2.0, 2.5):
                    v = [r["err_dV"] for r in at(m, base) if r["aspect"] == a]
                    spread = max(spread, max(v) - min(v))
        pct(f"t2.{wall}.thick.xspread", spread, 1)
        for a in (1.5, 2.0, 2.5):
            for m in ("thick_cylinder", "thick_sphere"):
                pct(f"t2.{wall}.fixed.{m.replace('_', '')}.a{str(a).replace('.', '')}",
                    np.median([r["err_dV"] for r in at(m, "fixed") if r["aspect"] == a]), 0, True)
        for m in MECH:
            v = [r["err_dV"] for r in at(m, "fixed")]
            pct(f"t2.{wall}.fixed.min.{m.replace('_', '')}", min(v), 0, True)
            pct(f"t2.{wall}.fixed.max.{m.replace('_', '')}", max(v), 0, True)
        for P in (10.0, 30.0):
            pct(f"t2.{wall}.klotz.max{int(P)}", max(abs(r["err_dV"]) for r in at("klotz", None, P)), 1)
        pct(f"t2.{wall}.klotz.max1030",
            max(abs(r["err_dV"]) for P in (10.0, 15.0, 20.0, 25.0, 30.0) for r in at("klotz", None, P)), 1)
        # discussion: the best model's worst case, the spread of the medians, the shift by the base
        worst = {m: max(abs(r["err_dV"]) for r in at(m)) for m in MECH}
        pct(f"t2.{wall}.minmaxabs", min(worst.values()), 0)
        if wall == "A":
            assert min(worst, key=worst.get) == "thick_sphere"     # named in the discussion
        for base in ("fixed", "sliding"):
            meds = {m: np.median([r["err_dV"] for r in at(m, base)]) for m in MECH}
            pct(f"t2.{wall}.{base}.med.lo", min(meds.values()), 0, True)
            pct(f"t2.{wall}.{base}.med.hi", max(meds.values()), 0, True)
            num(f"t2.{wall}.{base}.thickgap", 100.0 * (meds["thick_cylinder"] - meds["thick_sphere"]), 0)
        shifts, lows = [], []
        for m in MECH:
            fx = {(r["aspect"], r["x"]): r["err_dV"] for r in at(m, "fixed")}
            sl = {(r["aspect"], r["x"]): r["err_dV"] for r in at(m, "sliding")}
            d = [fx[k] - sl[k] for k in fx if k in sl]
            shifts.append(np.median(d))
            lows.append(min(d))
        assert min(lows) > 0.0      # a sliding base lowers every model's error in every geometry
        num(f"t2.{wall}.slide.lo", 100.0 * min(shifts), 0)
        num(f"t2.{wall}.slide.hi", 100.0 * max(shifts), 0)
        num(f"t2.{wall}.slide.min", 100.0 * min(lows), 0)
        # the order of the models of one shape is that of their own geometry (tier 1) in every ventricle
        cases = sorted({r["case"] for r in at("thin_sphere")})
        e = {(r["case"], r["model"]): r["err_dV"] for r in w if r["P_mmHg"] == 30.0}
        n_sph = sum(e[(c, "thin_sphere")] < e[(c, "thick_sphere")] < e[(c, "one_fiber")] < e[(c, "circadapt")]
                    for c in cases)
        n_cyl = sum(e[(c, "thin_cylinder")] < e[(c, "thick_cylinder")] for c in cases)
        count(f"t2.{wall}.order.sphere", n_sph)
        count(f"t2.{wall}.order.cylinder", n_cyl)
        # signs: cases in which a model is too compliant
        npos = {}
        for m in MECH:
            for base in ("fixed", "sliding"):
                npos[(m, base)] = sum(r["err_dV"] > 0 for r in at(m, base))
                count(f"t2.{wall}.{base}.npos.{m.replace('_', '')}", npos[(m, base)])
        if wall == "A":
            # the discussion says so in words
            assert npos[("thick_sphere", "fixed")] == npos[("thick_cylinder", "fixed")] == 9
            assert npos[("thick_sphere", "sliding")] == 0 and npos[("thick_cylinder", "sliding")] == 9
            assert n_sph == n_cyl == len(cases)
        # the two thin models in every ventricle, and each thick model's change with the wall ratio
        pct(f"t2.{wall}.thingap.max", max(abs(e[(c, "thin_cylinder")] - e[(c, "thin_sphere")]) for c in cases), 1)
        for m in ("thick_cylinder", "thick_sphere"):
            sp = [max(v) - min(v) for base in ("fixed", "sliding") for a in (1.5, 2.0, 2.5)
                  for v in [[r["err_dV"] for r in at(m, base) if r["aspect"] == a]] if len(v) > 1]
            pct(f"t2.{wall}.{m.replace('_', '')}.xspread", max(sp), 1)
        FWD[wall] = {(r["aspect"], r["x"], r["base"], r["model"]): r["err_dV"] for r in w
                     if r["P_mmHg"] == 30.0 and r["model"] in MECH}
        if wall == "B":
            # results and discussion, in words: the thick sphere is again the best by its worst case,
            # with an error above 10 %; the thin cylinder is as stiff as the thin sphere (unlike wall A);
            # the error of the thick cylinder grows with the wall ratio in every shape and base
            assert min(worst, key=worst.get) == "thick_sphere" and min(worst.values()) > 0.10
            assert VALUES["t2.B.thingap.max"][1] < 3.0 < 10.0 < VALUES["t2.A.thingap.max"][1]
            for base in ("fixed", "sliding"):
                for a in (1.5, 2.0, 2.5):
                    v = sorted((r["x"], r["err_dV"]) for r in at("thick_cylinder", base) if r["aspect"] == a)
                    assert all(v[i][1] < v[i + 1][1] for i in range(len(v) - 1)), (base, a)
            assert VALUES["t2.B.thickcylinder.xspread"][1] == VALUES["t2.B.thick.xspread"][1]
    # with the fibers, the spherical models change little and the cylinders much (same ventricle)
    if "A" in FWD and "B" in FWD:
        if any(p.startswith("t2.B.") for p in PROVISIONAL):
            PROVISIONAL.add("t2.AB.")
        common = set(FWD["A"]) & set(FWD["B"])
        d = {m: max(abs(FWD["B"][k] - FWD["A"][k]) for k in common if k[3] == m) for m in MECH}
        pct("t2.AB.sphere.dmax", max(d[m] for m in ("thin_sphere", "one_fiber", "circadapt", "thick_sphere")), 0)
        pct("t2.AB.thincylinder.dmax", d["thin_cylinder"], 0)
        pct("t2.AB.thickcylinder.dmax", d["thick_cylinder"], 0)
        assert max(d[m] for m in ("thin_sphere", "one_fiber", "circadapt", "thick_sphere")) \
            < min(d["thin_cylinder"], d["thick_cylinder"])
        # the abstract: with either wall, no model fills all ventricles within 10 %
        mm = min(VALUES["t2.A.minmaxabs"][1], VALUES["t2.B.minmaxabs"][1])
        assert mm > 10.0
        pct("t2.AB.minmaxabs", mm / 100.0, 0)
        pct("t2.AB.klotz.max1030", max(VALUES["t2.A.klotz.max1030"][1], VALUES["t2.B.klotz.max1030"][1]) / 100.0, 1)


# --- tier 2: calibration ----------------------------------------------------------

def tier2_inference():
    """Calibration of the reduced models to noisy 3D data (results/tier2/
    inference.csv; one row per task and parameter). Volume errors are errors
    of the filling volume V - V0, as in the forward comparisons."""
    rows = read_csv(os.path.join(RES, "tier2", "inference.csv"))
    if not rows:
        return
    fwd = read_csv(os.path.join(RES, "tier2", "forward.csv")) or []
    models = ("edpvr",) + MECH
    covers = lambda r: str(r["covers"]) in ("True", "1", "1.0")  # noqa: E731
    v0 = {}

    def V0(case):
        if case not in v0:
            v0[case] = 1e6 * json.load(open(os.path.join(RES, "3d", case, "meta.json")))["V0"]
        return v0[case]

    def fill_err(r):
        return (r["V30_pred_median_mL"] - V0(r["case"])) / (r["V30_3D_mL"] - V0(r["case"])) - 1.0

    def inside(r):
        return r["V30_pred_q025_mL"] <= r["V30_3D_mL"] <= r["V30_pred_q975_mL"]

    DONE = {}
    for wall in ("A", "B"):
        w = [r for r in rows if r["wall"] == wall]
        cases = sorted({r["case"] for r in w})
        tasks = {}
        for r in w:
            tasks.setdefault((r["case"], r["model"], r["pset"], r["design"], int(r["rep"])), r)
        n_expected = len(cases) * (len(MECH) * 2 * 2 * 3 + 2 * 3)
        if not cases or len(tasks) != n_expected:
            print(f"tier 2 calibration wall {wall}: {len(tasks)} of {n_expected} tasks; left out")
            continue
        if len(cases) < 18:
            if not DRAFT:
                print(f"tier 2 calibration wall {wall}: {len(cases)} of 18 cases; left out")
                continue
            print(f"DRAFT: tier 2 calibration wall {wall} from {len(cases)} of 18 cases (numbers in red)")
            PROVISIONAL.add(f"t2inf.{wall}.")
        count(f"t2inf.{wall}.ncases", len(cases))
        count(f"t2inf.{wall}.ntasks", len(tasks))
        reps = sorted({k[4] for k in tasks})
        count(f"t2inf.{wall}.nreps", len(reps))
        cov_frac, width = [], {"full": [], "low": []}
        for m in MECH:
            tag = m.replace("_", "")
            for design in ("full", "low"):
                sel = [r for r in w if r["model"] == m and r["pset"] == "c" and r["design"] == design
                       and r["param"] == "c"]
                num(f"t2inf.{wall}.c.{tag}.{design}.med", float(np.median([r["median"] for r in sel])), 2)
                n_in = sum(1 for r in sel if covers(r))
                count(f"t2inf.{wall}.c.{tag}.{design}.cov", n_in)
                count(f"t2inf.{wall}.c.{design}.n", len(sel))
                # width of the 95 % interval relative to the posterior median
                width[design].append(float(np.median([(r["q975"] - r["q025"]) / r["median"] for r in sel])))
                if design == "full":
                    cov_frac.append(n_in / len(sel))
                    for base in ("fixed", "sliding"):
                        v = [r["median"] for r in sel if r["base"] == base]
                        num(f"t2inf.{wall}.c.{tag}.{base}.med", float(np.median(v)), 2)
            ck = [r for r in w if r["model"] == m and r["pset"] == "ck" and r["design"] == "full"]
            for k in ("c", "k"):
                v = [r for r in ck if r["param"] == k]
                num(f"t2inf.{wall}.ck.{tag}.{k}.med", float(np.median([r["median"] for r in v])), 2)
                count(f"t2inf.{wall}.ck.{tag}.{k}.cov", sum(1 for r in v if covers(r)))
                width.setdefault(f"ck.{k}", []).append(
                    float(np.median([(r["q975"] - r["q025"]) / r["median"] for r in v])))
            both = {}
            for r in ck:
                both.setdefault((r["case"], int(r["rep"])), []).append(covers(r))
            count(f"t2inf.{wall}.ck.{tag}.both", sum(1 for v in both.values() if len(v) == 2 and all(v)))
        pct(f"t2inf.{wall}.c.cov.max", max(cov_frac), 0)
        for key, v in width.items():
            pct(f"t2inf.{wall}.width.{key}.lo", min(v), 0)
            pct(f"t2inf.{wall}.width.{key}.hi", max(v), 0)
        # the calibrated stiffness against the error of the uncalibrated model:
        # ln c (full design, median of the realizations) = s ln(1 + e), with e the
        # error of the filling volume at 30 mmHg in the forward comparison
        e = {(r["case"], r["model"]): r["err_dV"] for r in fwd
             if r["wall"] == wall and r["P_mmHg"] == 30.0 and r["model"] in MECH}
        xs, ys, slopes = [], [], []
        for m in MECH:
            xm, ym = [], []
            for case in cases:
                v = [r["median"] for r in w if r["case"] == case and r["model"] == m and r["pset"] == "c"
                     and r["design"] == "full" and r["param"] == "c"]
                if (case, m) in e and v:
                    xm.append(np.log1p(e[(case, m)]))
                    ym.append(np.log(np.median(v)))
            if len(xm) > 2:
                slopes.append(np.polyfit(xm, ym, 1)[0])
            xs += xm
            ys += ym
        if len(xs) == len(cases) * len(MECH):
            num(f"t2inf.{wall}.amp.slope", float(np.polyfit(xs, ys, 1)[0]), 1)
            num(f"t2inf.{wall}.amp.r", float(np.corrcoef(xs, ys)[0, 1]), 2)
            num(f"t2inf.{wall}.amp.lo", min(slopes), 1)
            num(f"t2inf.{wall}.amp.hi", max(slopes), 1)
            count(f"t2inf.{wall}.amp.n", len(xs))
        # volume at 30 mmHg predicted from the data up to 15 mmHg (one-parameter fits; EDPVR: A, beta)
        for m in models:
            tag = m.replace("_", "")
            ps = "ab" if m == "edpvr" else "c"
            t = [r for k, r in tasks.items() if k[1] == m and k[2] == ps and k[3] == "low"]
            err = [fill_err(r) for r in t]
            pct(f"t2inf.{wall}.V30.{tag}.med", float(np.median(err)), 1, True)
            pct(f"t2inf.{wall}.V30.{tag}.maxabs", max(abs(x) for x in err), 1)
            count(f"t2inf.{wall}.V30.{tag}.cov", sum(1 for r in t if inside(r)))
            count(f"t2inf.{wall}.V30.n", len(t))
        # tasks in which the calibrated prediction errs less than the uncalibrated model
        better = {}
        for m in MECH:
            t = [r for k, r in tasks.items() if k[1] == m and k[2] == "c" and k[3] == "low"]
            n = sum(1 for r in t if (r["case"], m) in e and abs(fill_err(r)) < abs(e[(r["case"], m)]))
            better[m] = n
            count(f"t2inf.{wall}.V30better.{m.replace('_', '')}", n)
        # the same from the two-parameter fits (c, k): ranges over the mechanistic models
        med, mx, cv = [], [], []
        for m in MECH:
            t = [r for k, r in tasks.items() if k[1] == m and k[2] == "ck" and k[3] == "low"]
            err = [fill_err(r) for r in t]
            med.append(float(np.median(err)))
            mx.append(max(abs(x) for x in err))
            cv.append(sum(1 for r in t if inside(r)))
        pct(f"t2inf.{wall}.V30ck.med.lo", min(med), 1, True)
        pct(f"t2inf.{wall}.V30ck.med.hi", max(med), 1, True)
        pct(f"t2inf.{wall}.V30ck.maxabs", max(mx), 1)
        count(f"t2inf.{wall}.V30ck.cov.lo", min(cv))
        count(f"t2inf.{wall}.V30ck.cov.hi", max(cv))
        # evidence of the full-design fits (one parameter; EDPVR two)
        full = {k: r for k, r in tasks.items() if k[3] == "full" and k[2] in ("c", "ab")}
        best, second = {}, {}
        for k, r in full.items():
            best.setdefault((k[0], k[4]), []).append((r["logZ"], k[1]))
        for key in best:
            z = sorted(best[key], reverse=True)
            second[key] = z[0][0] - z[1][0]
            best[key] = z[0]
        for m in models:
            count(f"t2inf.{wall}.best.{m.replace('_', '')}", sum(1 for v in best.values() if v[1] == m))
            for base in ("fixed", "sliding"):
                count(f"t2inf.{wall}.best.{m.replace('_', '')}.{base}",
                      sum(1 for (case, _), v in best.items() if v[1] == m and case.endswith("_" + base)))
        count(f"t2inf.{wall}.best.n", len(best))
        if len(e) == len(cases) * len(MECH):
            fbest = {case: min(MECH, key=lambda m: abs(e[(case, m)])) for case in cases}
            count(f"t2inf.{wall}.best.agree", sum(1 for (case, _), v in best.items() if v[1] == fbest[case]))
        count(f"t2inf.{wall}.best.nbase", len(best) // 2)
        num(f"t2inf.{wall}.best.margin", float(np.median(list(second.values()))), 1)
        # Bayes factor of the exponent factor k: ln Z(c, k) - ln Z(c), full design
        for m in MECH:
            dz = [tasks[(k[0], m, "ck", "full", k[4])]["logZ"] - r["logZ"] for k, r in full.items() if k[1] == m]
            num(f"t2inf.{wall}.dz.{m.replace('_', '')}", float(np.median(dz)), 1)
        if wall == "A":
            # claims in words in the results (wall A)
            assert all(better[m] == len(cases) * len(reps) for m in
                       ("thin_sphere", "thin_cylinder", "thick_sphere", "thick_cylinder"))
            assert better["one_fiber"] < len(cases) * len(reps) and better["circadapt"] < len(cases) * len(reps)
            vc = {m: VALUES[f"t2inf.A.V30.{m.replace('_', '')}.cov"][1] for m in MECH}
            assert min(vc, key=vc.get) == "circadapt" and max(vc, key=vc.get) == "thick_sphere"
            cc = {m: VALUES[f"t2inf.A.c.{m.replace('_', '')}.full.cov"][1] for m in MECH}
            assert cc["one_fiber"] == cc["circadapt"] == max(cc.values()) and cc["thin_cylinder"] == 1
            assert cc["thin_sphere"] == cc["thick_sphere"] == cc["thick_cylinder"] == 0
            dz = {m: VALUES[f"t2inf.A.dz.{m.replace('_', '')}"][1] for m in MECH}
            assert dz["thick_sphere"] <= dz["thin_cylinder"] <= dz["thick_cylinder"] < dz["thin_sphere"] \
                < dz["one_fiber"] < dz["circadapt"]
            assert VALUES["t2inf.A.best.edpvr"][1] == 0
            assert VALUES["t2inf.A.best.thincylinder.sliding"][1] == 0
            sl = dict(zip(MECH, slopes))
            assert min(sl, key=sl.get) == "circadapt" and max(sl, key=sl.get) == "thin_sphere"
            # the one-point models trade the error of the stiffness for one of the exponent (results)
            for m in ("one_fiber", "circadapt"):
                t = m.replace("_", "")
                c1, c2, k2 = (VALUES[f"t2inf.A.{key}"][1] for key in
                              (f"c.{t}.full.med", f"ck.{t}.c.med", f"ck.{t}.k.med"))
                assert abs(np.log(c2)) < abs(np.log(c1)) and np.log(k2) > 0.25, m
            # extremes of the calibrated stiffness over models and bases (discussion)
            cb = {(m, b): VALUES[f"t2inf.A.c.{m.replace('_', '')}.{b}.med"][1] for m in MECH
                  for b in ("fixed", "sliding")}
            assert min(cb, key=cb.get) == ("thin_sphere", "sliding")
            assert max(cb, key=cb.get) == ("circadapt", "fixed")
            # the low design moves c of the thin and thick spheres by less than a tenth, and lowers
            # that of the one-point models by more
            lf = {m: VALUES[f"t2inf.A.c.{m.replace('_', '')}.low.med"][1]
                  / VALUES[f"t2inf.A.c.{m.replace('_', '')}.full.med"][1] for m in MECH}
            assert all(abs(lf[m] - 1.0) < 0.1 for m in ("thin_sphere", "thick_sphere"))
            assert all(lf[m] < 0.9 for m in ("one_fiber", "circadapt"))
            # smallest and largest median error of the extrapolated filling (discussion)
            va = {m: abs(VALUES[f"t2inf.A.V30.{m.replace('_', '')}.med"][1]) for m in MECH}
            assert min(va, key=va.get) == "thick_sphere" and max(va, key=va.get) == "circadapt"
            # discussion: one-parameter predictive intervals miss the 3D volume in most tasks; the thick
            # sphere's evidence does not favor k; cheapest and dearest mechanistic curve
            assert max(vc.values()) < len(cases) * len(reps) / 2
            assert dz["thick_sphere"] < 0.0
            for m in MECH:   # the calibrated stiffness lies on the side of one that the forward error predicts
                med = {b: VALUES[f"t2inf.A.c.{m.replace('_', '')}.{b}.med"][1] for b in ("fixed", "sliding")}
                fw = {b: np.median([e[(cs, m)] for cs in cases if cs.endswith("_" + b)]) for b in med}
                assert all(np.sign(np.log(med[b])) == np.sign(fw[b]) for b in med), m
        if wall == "B":
            # claims in words in the results (wall B): of the credible intervals of c from the full
            # design, only some of the thick cylinder contain the truth; the thick sphere has the
            # highest evidence most often; the evidence flags the thin cylinder with wall B and not A
            cb = {m: VALUES[f"t2inf.B.c.{m.replace('_', '')}.full.cov"][1] for m in MECH}
            assert cb["thick_cylinder"] >= 1 and all(cb[m] == 0 for m in MECH if m != "thick_cylinder")
            nb = {m: VALUES[f"t2inf.B.best.{m.replace('_', '')}"][1] for m in models}
            assert max(nb, key=nb.get) == "thick_sphere"
            assert VALUES["t2inf.B.dz.thincylinder"][1] > 5.0 > 2.0 > VALUES["t2inf.A.dz.thincylinder"][1]
        # cost: wall time per model evaluation and per posterior (one process per task)
        for m in models:
            t = [r for k, r in tasks.items() if k[1] == m]
            ms = float(np.median([1e3 * r["seconds"] / r["n_evals"] for r in t]))
            num(f"t2inf.{wall}.ms.{m.replace('_', '')}", ms, 2 if ms < 1 else 1)
            sec = float(np.median([r["seconds"] for r in t]))
            num(f"t2inf.{wall}.sec.{m.replace('_', '')}", sec, 1 if sec < 10 else 0)
            put(f"t2inf.{wall}.evals.{m.replace('_', '')}", float(np.median([r["n_evals"] for r in t])),
                f"{int(round(float(np.median([r['n_evals'] for r in t])))):,}".replace(",", r"\,"))
        ev = [r["n_evals"] for r in tasks.values()]
        put(f"t2inf.{wall}.evals.lo", min(ev), f"{int(min(ev)):,}".replace(",", r"\,"))
        put(f"t2inf.{wall}.evals.hi", max(ev), f"{int(max(ev)):,}".replace(",", r"\,"))
        count(f"t2inf.{wall}.predfail", sum(int(r["pred_fail"]) for r in tasks.values()))
        if wall == "A":
            msd = {m: VALUES[f"t2inf.A.ms.{m.replace('_', '')}"][1] for m in MECH}
            assert min(msd, key=msd.get) == "circadapt" and max(msd, key=msd.get) == "thick_cylinder"
            assert VALUES["t2inf.A.predfail"][1] == 0
        DONE[wall] = list(tasks.values())
    # over all calibrations of tier 2 (both walls): evaluations per posterior; none failed to predict
    if set(DONE) == {"A", "B"}:
        if any(p.startswith("t2inf.") for p in PROVISIONAL):
            PROVISIONAL.add("t2inf.AB.")
        ev = [r["n_evals"] for t in DONE.values() for r in t]
        put("t2inf.AB.evals.lo", min(ev), f"{int(min(ev)):,}".replace(",", r"\,"))
        put("t2inf.AB.evals.hi", max(ev), f"{int(max(ev)):,}".replace(",", r"\,"))
        count("t2inf.AB.ntasks", sum(len(t) for t in DONE.values()))
        assert sum(int(r["pred_fail"]) for t in DONE.values() for r in t) == 0
        # the abstract and the conclusions, over both walls
        v = lambda key: [VALUES[key.format(w)][1] for w in ("A", "B")]  # noqa: E731
        num("t2inf.AB.amp.lo", min(v("t2inf.{}.amp.slope")), 1)
        num("t2inf.AB.amp.hi", max(v("t2inf.{}.amp.slope")), 1)
        pct("t2inf.AB.c.cov.max", max(v("t2inf.{}.c.cov.max")) / 100.0, 0)
        count("t2inf.AB.V30ck.cov.lo", min(v("t2inf.{}.V30ck.cov.lo")))
        count("t2inf.AB.V30ck.cov.hi", max(v("t2inf.{}.V30ck.cov.hi")))
        assert DRAFT or len(set(v("t2inf.{}.V30.n"))) == 1      # the same number of tasks with both walls
        count("t2inf.AB.best.agree", sum(v("t2inf.{}.best.agree")))
        count("t2inf.AB.best.n", sum(v("t2inf.{}.best.n")))


# --- tier 3: biventricular hearts ---------------------------------------------

def tier3():
    rows = read_csv(os.path.join(RES, "tier3", "forward.csv"))
    refs = read_csv(os.path.join(RES, "tier3", "triseg_reference.csv"))
    geo = json.load(open(os.path.join(RES, "tier3", "geometry.json")))
    if not rows:
        return
    g = geo["idealized"]
    num("t3.biv.dead.lv", 1e4 * g["A_dead_lv"], 1)
    num("t3.biv.dead.rv", 1e4 * g["A_dead_rv"], 1)
    num("t3.biv.open.lv", 1e4 * g["A_open_lv"], 1)
    num("t3.biv.open.rv", 1e4 * g["A_open_rv"], 1)
    for k in ("lw", "sw", "rw"):
        num(f"t3.biv.A.{k}", 1e4 * g[f"A_{k}"], 1)
        num(f"t3.biv.Vw.{k}", 1e6 * g[f"Vw_{k}"], 1)
    spec = json.load(open(os.path.join(RES, "3d", "t2_biv_both_A", "meta.json")))["spec"]
    num("t3.biv.hdesign.lv", 1e3 * (spec["rs_o"] - spec["rs_i"]), 1)
    num("t3.biv.hdesign.rv", 1e3 * spec["t_rv"], 1)
    r0 = {r["model"]: r for r in refs if r["case"] == "t2_biv_both_A"}
    for model, tag in (("triseg", "dead"), ("triseg_nodead", "nodead"), ("triseg_open", "open")):
        for k in ("lw", "sw", "rw"):
            pct(f"t3.biv.misfit.{tag}.{k}", r0[model][f"misfit_{k}"], 1 if tag == "dead" else 0, True)
            num(f"t3.biv.h.{tag}.{k}", r0[model][f"h_{k}_mm"], 1)
    biv = [r for r in rows if r["heart"] == "idealized" and r["P_mmHg"] == 30.0]
    sel = lambda model, cav, load: [r for r in biv if r["model"] == model and r["cavity"] == cav  # noqa: E731
                                    and r["load"] == load]
    for model, tag in (("triseg", "dead"), ("triseg_nodead", "nodead"), ("triseg_open", "open")):
        lv = [r["err_dV"] for r in sel(model, "lv", "both") + sel(model, "lv", "lv")]
        rv = [r["err_dV"] for r in sel(model, "rv", "both")]
        shift = [1.0 + r["err_dV"] for r in sel(model, "rv", "lv")]   # RV volume change, TriSeg / 3D
        pct(f"t3.biv.lv.{tag}.min", min(lv), 0 if tag != "dead" else 1, True)
        pct(f"t3.biv.lv.{tag}.max", max(lv), 0 if tag != "dead" else 1, True)
        pct(f"t3.biv.rv.{tag}.min", min(rv), 0, True)
        pct(f"t3.biv.rv.{tag}.max", max(rv), 0, True)
        num(f"t3.biv.shift.{tag}.min", min(shift), 1)
        num(f"t3.biv.shift.{tag}.max", max(shift), 1)
    for m in MECH:
        v = [r["err_dV"] for r in biv if r["model"] == m and r["cavity"] == "lv"]
        pct(f"t3.biv.lvmodel.{m.replace('_', '')}.min", min(v), 0, True)
        pct(f"t3.biv.lvmodel.{m.replace('_', '')}.max", max(v), 0, True)
    v = [r["err_dV"] for r in biv if r["model"] == "klotz" and r["cavity"] == "lv"]
    pct("t3.biv.klotz.maxabs", max(abs(x) for x in v), 1)
    # unsigned ranges for the text
    mis = [abs(r0["triseg"][f"misfit_{k}"]) for k in ("lw", "sw", "rw")]
    pct("t3.biv.misfit.dead.maxabs", max(mis), 1)
    mis = [r0["triseg_nodead"][f"misfit_{k}"] for k in ("lw", "sw", "rw")]
    assert min(mis) > 0.0
    pct("t3.biv.misfit.nodead.lo", min(mis), 0)
    pct("t3.biv.misfit.nodead.hi", max(mis), 0)
    # 3D: the isolated tier-2 ventricle of the same shape (aspect 2, Vw/V0 = 2, fixed base) against the
    # left cavity of the biventricular heart, loaded alone and with the right pressure
    t2 = read_csv(os.path.join(RES, "tier2", "forward.csv"))
    meta = {c: json.load(open(os.path.join(RES, "3d", c, "meta.json")))
            for c in ("t2_biv_both_A", "t2_biv_both_B", "t2_biv_lv_A", "t2_biv_lv_B")}
    v3 = {(r["load"], r["wall"], r["cavity"]): r["V3D_mL"] for r in biv if r["model"] == "triseg"}
    rvwall, rvload, shift, d_iso, d_load, d_both = [], [], [], [], [], []
    for wall in ("A", "B"):
        iso = [r for r in t2 if r["aspect"] == 2.0 and r["x"] == 2.0 and r["base"] == "fixed" and r["wall"] == wall
               and r["P_mmHg"] == 30.0]
        dv_iso = iso[0]["V3D_mL"] - iso[0]["V0_mL"]
        dv_lv = v3[("lv", wall, "lv")] - 1e6 * meta[f"t2_biv_lv_{wall}"]["V0_mesh"]
        dv_both = v3[("both", wall, "lv")] - 1e6 * meta[f"t2_biv_both_{wall}"]["V0_mesh"]
        rvwall.append(1.0 - dv_lv / dv_iso)
        rvload.append(1.0 - dv_both / dv_lv)
        shift.append(1e6 * meta[f"t2_biv_lv_{wall}"]["V0_rv_mesh"] - v3[("lv", wall, "rv")])
        for m in MECH:
            e_iso = [r["err_dV"] for r in iso if r["model"] == m][0]
            e = {ld: [r["err_dV"] for r in biv if r["model"] == m and r["cavity"] == "lv" and r["load"] == ld
                      and r["wall"] == wall][0] for ld in ("lv", "both")}
            d_iso.append(abs(e["lv"] - e_iso))
            d_load.append(abs(e["both"] - e["lv"]))
            d_both.append(abs(e["both"] - e_iso))
    assert min(rvwall) > 0.0 and min(rvload) > 0.0 and min(shift) > 0.0
    pct("t3.biv.3d.rvwall.max", max(rvwall), 1)
    pct("t3.biv.3d.rvload.min", min(rvload), 1)
    pct("t3.biv.3d.rvload.max", max(rvload), 1)
    num("t3.biv.3d.shift.min", min(shift), 1)
    num("t3.biv.3d.shift.max", max(shift), 1)
    num("t3.biv.lvmodel.diso", 100.0 * max(d_iso), 1)      # percentage points
    num("t3.biv.lvmodel.dload", 100.0 * max(d_load), 1)
    num("t3.biv.lvmodel.dboth", 100.0 * max(d_both), 1)
    pats = sorted({r["heart"] for r in rows if r["heart"] != "idealized"})
    count("t3.npatients.run", len(pats))
    count("t3.npatients", len([k for k in geo if k != "idealized"]))
    cells = [geo[k]["n_cells"] for k in geo if k != "idealized"]
    put("t3.cells.min", min(cells), f"{round(min(cells), -3):,}".replace(",", r"\,"))
    put("t3.cells.max", max(cells), f"{round(max(cells), -3):,}".replace(",", r"\,"))
    tier3_patients(geo)


def tier3_patients(geo, path=None):
    """The imaged hearts: their equivalent aspect and wall ratio (from the
    meshes) and, once their 3D runs are in, the errors at 30 mmHg against 3D
    and against the tier-2 map (results/tier3/patients.csv)."""
    import sys as _s
    _s.path.insert(0, os.path.join(ROOT, "analysis"))
    from tier3 import equivalent_aspect
    length = json.load(open(os.path.join(RES, "tier3", "lv_length.json")))
    hearts = sorted(k for k in geo if k != "idealized")
    asp = {h: equivalent_aspect(1e-3 * length[h]["L_lv_mm"], geo[h]["V_lv0"]) for h in hearts}
    xw = {h: geo[h]["Vw_lv"] / geo[h]["V_lv0"] for h in hearts}
    num("t3.aspect.min", min(asp.values()), 1)
    num("t3.aspect.max", max(asp.values()), 1)
    num("t3.x.min", min(xw.values()), 2)
    num("t3.x.max", max(xw.values()), 2)
    num("t3.rim.min", min(length[h]["rim_spread_mm"] for h in hearts), 0)
    num("t3.rim.max", max(length[h]["rim_spread_mm"] for h in hearts), 0)
    # where the tier-2 map extrapolates: walls thinner than x = 1, shapes longer than aspect 2.5
    # (and none shorter than 1.5 or thicker than 3, which the text does not mention)
    assert min(asp.values()) > 1.5 and max(xw.values()) < 3.0
    count("t3.x.below", sum(1 for h in hearts if xw[h] < 1.0))
    count("t3.aspect.above", sum(1 for h in hearts if asp[h] > 2.5))
    rows = read_csv(path or os.path.join(RES, "tier3", "patients.csv"))
    if not rows:
        print("tier 3: no patient runs yet; their numbers are left out")
        return
    fwd = read_csv(os.path.join(RES, "tier3", "forward.csv"))
    for wall in ("A", "B"):
        w = [r for r in rows if r["wall"] == wall]
        done = sorted({r["heart"] for r in w if r["P_max_mmHg"] >= 30.0 - 1e-9})
        count(f"t3.pat.{wall}.n", len(done))
        if not done:
            continue
        e = {(r["heart"], r["model"]): r["err_dV"] for r in w if r["heart"] in done}
        p = {(r["heart"], r["model"]): r["err_dV_t2map"] for r in w if r["heart"] in done}
        for m in MECH + ("klotz", "triseg", "triseg_nodead", "triseg_open"):
            v = [e[(h, m)] for h in done if np.isfinite(e.get((h, m), np.nan))]
            if not v:
                continue
            tag = m.replace("_", "")
            pct(f"t3.pat.{wall}.med.{tag}", float(np.median(v)), 0, True)
            pct(f"t3.pat.{wall}.min.{tag}", min(v), 0, True)
            pct(f"t3.pat.{wall}.max.{tag}", max(v), 0, True)
            if m in MECH:   # the tier-2 map against 3D, in percentage points
                d = [e[(h, m)] - p[(h, m)] for h in done]
                num(f"t3.pat.{wall}.map.{tag}.med", 100.0 * float(np.median(d)), 0)
                num(f"t3.pat.{wall}.map.{tag}.maxabs", 100.0 * max(abs(x) for x in d), 0)
        d = [e[(h, m)] - p[(h, m)] for h in done for m in MECH]
        num(f"t3.pat.{wall}.map.maxabs", 100.0 * max(abs(x) for x in d), 0)
        pct(f"t3.pat.{wall}.klotz.maxabs", max(abs(e[(h, "klotz")]) for h in done), 1)
        # the order of the models of one shape and the best model by its error, heart by heart
        count(f"t3.pat.{wall}.order.sphere", sum(e[(h, "thin_sphere")] < e[(h, "thick_sphere")] < e[(h, "one_fiber")]
                                                  < e[(h, "circadapt")] for h in done))
        count(f"t3.pat.{wall}.order.cylinder", sum(e[(h, "thin_cylinder")] < e[(h, "thick_cylinder")] for h in done))
        best = [min(MECH, key=lambda m: abs(e[(h, m)])) for h in done]
        for m in MECH:
            count(f"t3.pat.{wall}.best.{m.replace('_', '')}", best.count(m))
        # TriSeg: the RV filling with the three closures
        for m in ("triseg", "triseg_nodead", "triseg_open"):
            v = [r["err_dV"] for r in fwd if r["heart"] in done and r["wall"] == wall and r["model"] == m
                 and r["cavity"] == "rv" and r["load"] == "both" and r["P_mmHg"] == 30.0]
            if v:
                pct(f"t3.pat.{wall}.rv.{m.replace('_', '')}.min", min(v), 0, True)
                pct(f"t3.pat.{wall}.rv.{m.replace('_', '')}.max", max(v), 0, True)


# --- meshes (methods) -----------------------------------------------------------

def meshes():
    hs, nc = [], []
    for d in sorted(glob.glob(os.path.join(RES, "3d", "t2_lv_*"))):
        p = os.path.join(d, "meta.json")
        if os.path.exists(p):
            m = json.load(open(p))
            hs.append(m["spec"]["h"])
            nc.append(m["n_cells"])
    if hs:
        num("t2.h.min", 1e3 * min(hs), 1)
        num("t2.h.max", 1e3 * max(hs), 1)
        put("t2.cells.min", min(nc), f"{round(min(nc), -3):,}".replace(",", r"\,"))
        put("t2.cells.max", max(nc), f"{round(max(nc), -3):,}".replace(",", r"\,"))
    st = read_csv(os.path.join(RES, "summary", "straight_sided.csv"))
    if st:
        loss = [-r["rel_diff"] for r in st]
        assert min(loss) > 0.0
        pct("lim.straight.min", min(loss), 2)
        pct("lim.straight.max", max(loss), 2)
        num("lim.straight.h", st[0]["h_mm"], 0)
    # preparation of the patient meshes (methods)
    pm = read_csv(os.path.join(RES, "tier3", "meshes.csv"))
    if pm:
        four = [r for r in pm if r["name"].startswith(("strocchi", "rodero"))]
        rest = [r for r in pm if r not in four]
        assert all(r["n_dropped"] > 0 for r in four) and all(r["n_dropped"] == 0 for r in rest)
        count("t3.mesh.drop.min", min(r["n_dropped"] for r in four))
        count("t3.mesh.drop.max", max(r["n_dropped"] for r in four))
        num("t3.mesh.tets.min", min(r["n_tets_in"] for r in four) / 1e6, 1)
        num("t3.mesh.tets.max", max(r["n_tets_in"] for r in four) / 1e6, 1)
        void = [r for r in pm if r["n_void"] > 0]
        assert len(void) == 1 and void[0]["name"] == "rodero_18", void
        count("t3.mesh.void", void[0]["n_void"])
    p = os.path.join(RES, "3d", "t2_biv_both_A", "meta.json")
    if os.path.exists(p):
        m = json.load(open(p))
        num("t2.biv.h", 1e3 * m["spec"]["h"], 1)
        put("t2.biv.cells", m["n_cells"], f"{round(m['n_cells'], -3):,}".replace(",", r"\,"))
        num("t2.biv.V0rv", 1e6 * m["V0_rv_mesh"], 0)
        num("t2.biv.V0lv", 1e6 * m["V0_mesh"], 0)


# --- cost ---------------------------------------------------------------------

def cost():
    """Wall time of the 3D inflations (svMultiPhysics; complete runs only): tiers
    1 and 2 with the GMRES of svMultiPhysics, the imaged hearts and the UQ runs
    of the idealized ventricles with PETSc (ten runs of six processes sharing a
    node of 64 cores)."""
    for key, pat in (("t2lv", "t2_lv_*"), ("biv", "t2_biv_*")):
        metas = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(RES, "3d", pat, "meta.json")))]
        done = [m for m in metas if m.get("complete") and "t_solve" in m]
        if not done:
            continue
        nps = {m["np"] for m in done}
        assert len(nps) == 1, (key, nps)
        n = nps.pop()
        t = [m["t_solve"] / 3600.0 for m in done]
        num(f"cost.3d.{key}.med", float(np.median(t)), 1)
        num(f"cost.3d.{key}.min", min(t), 1)
        num(f"cost.3d.{key}.max", max(t), 1)
        put(f"cost.3d.{key}.np", n, str(n))
        count(f"cost.3d.{key}.n", len(done))
        if key == "t2lv":
            # the cost text: the three thin-walled sliding-base ventricles with wall B took longest
            order = sorted(done, key=lambda m: m["t_solve"])
            slow, rest = order[-3:], order[:-3]
            assert all(m["spec"]["name"].endswith("_x1_B_sliding") for m in slow), [m["spec"]["name"] for m in slow]
            num("cost.3d.t2lv.slow.min", min(m["t_solve"] for m in slow) / 3600.0, 1)
            num("cost.3d.t2lv.rest.max", max(m["t_solve"] for m in rest) / 3600.0, 1)
    # PETSc, in minutes: the imaged hearts (tier 3) and the idealized ventricles of the UQ
    # grid loaded in 80 steps to 30 mmHg (the runs with more steps and higher pressures left out)
    for key, pat in (("t3", "t3_*"), ("uqlv", "uq_lv_*")):
        metas = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(RES, "3d", pat, "meta.json")))]
        done = [m for m in metas if m.get("converged") and "t_solve" in m
                and m["spec"].get("ls", {}).get("algebra") == "petsc" and m["spec"].get("n_steps", 80) == 80]
        if not done:
            continue
        nps = {m["np"] for m in done}
        assert len(nps) == 1, (key, nps)
        t = [m["t_solve"] / 60.0 for m in done]
        num(f"cost.3d.{key}.minutes.med", float(np.median(t)), 0)
        num(f"cost.3d.{key}.minutes.min", min(t), 0)
        num(f"cost.3d.{key}.minutes.max", max(t), 0)
        put(f"cost.3d.{key}.np", nps.pop(), str(next(iter({m["np"] for m in done}))))
        count(f"cost.3d.{key}.n", len(done))
    # reduced models timed on one core of one processor (analysis/cost_rom.py, results/cost)
    rom = read_csv(os.path.join(RES, "cost", "rom_9655.csv"))
    ms = []
    if rom:
        cpus = {r["cpu"] for r in rom}
        assert len(cpus) == 1, cpus
        cpu = cpus.pop()
        assert cpu.startswith("AMD EPYC 9655"), cpu
        count("cost.rom.ntimed", rom[0]["n_timed"])
        for r in rom:
            tag = r["model"].replace("_", "")
            ms_c = r["ms_curve"]
            num(f"cost.rom.{tag}.curve", ms_c, 3 if ms_c < 0.1 else (2 if ms_c < 1 else 1))
            num(f"cost.rom.{tag}.loglik", r["ms_loglik"], 2 if r["ms_loglik"] < 1 else 1)
            sec = r["posterior_s"]
            num(f"cost.rom.{tag}.post", sec, 1 if sec < 10 else 0)
            put(f"cost.rom.{tag}.evals", r["posterior_evals"], f"{int(r['posterior_evals']):,}".replace(",", r"\,"))
            if r["model"] in MECH:
                ms.append(ms_c)
        cm = {r["model"]: r["ms_curve"] for r in rom if r["model"] in MECH}
        assert min(cm, key=cm.get) == "circadapt" and max(cm, key=cm.get) == "thick_cylinder"
        # the same runs on the faster AMD EPYC 9575F: time saved per curve, range over the mechanistic models
        other = read_csv(os.path.join(RES, "cost", "rom_9575f.csv"))
        if other:
            assert all(r["cpu"].startswith("AMD EPYC 9575F") for r in other)
            save = [1.0 - r["ms_curve"] / cm[r["model"]] for r in other if r["model"] in MECH]
            assert len(save) == len(MECH) and min(save) > 0.0
            pct("cost.rom.9575f.lo", min(save), 0)
            pct("cost.rom.9575f.hi", max(save), 0)
    # wall time of a 3D inflation (median, idealized ventricles) over that of one reduced-model curve
    # (one core; slowest and fastest mechanistic model)
    # with GMRES (tier 2) and with PETSc (the idealized ventricles of the UQ grid)
    for pre, key, scale in (("cost.speedup", "cost.3d.t2lv.med", 3600.0),
                            ("cost.speedup.petsc", "cost.3d.uqlv.minutes.med", 60.0)):
        if not (ms and key in VALUES):
            continue
        t3d = scale * VALUES[key][1]
        for tag, x in (("lo", t3d / (1e-3 * max(ms))), ("hi", t3d / (1e-3 * min(ms)))):
            e10 = int(np.floor(np.log10(x)))
            mant = rnd(x / 10 ** e10, 0)
            if mant == "10":
                mant, e10 = "1", e10 + 1
            txt = (r"10^{" + str(e10) + "}") if mant == "1" else (mant + r"\times10^{" + str(e10) + "}")
            put(f"{pre}.{tag}", x, r"\ensuremath{" + txt + "}")


# --- linear solvers of the 3D model -----------------------------------------------

def read_pv(case):
    """(meta, V, P) of a 3D run in results/3d, or None."""
    d = os.path.join(RES, "3d", case)
    if not (os.path.exists(os.path.join(d, "pv.csv")) and os.path.exists(os.path.join(d, "meta.json"))):
        return None
    rows = read_csv(os.path.join(d, "pv.csv"))
    return (json.load(open(os.path.join(d, "meta.json"))), np.array([r["V"] for r in rows]),
            np.array([r["P"] for r in rows]))


def solvers():
    """PETSc (field split, BoomerAMG, outer tolerance 1e-4) against the GMRES of
    svMultiPhysics (tolerance 1e-10) on two idealized ventricles, the outer
    tolerance 1e-6 against 1e-4, the exact scaling P(V; c) = c P(V; 1), and the
    Newton convergence of every run with a report (results/3d/*/meta.json)."""
    dvs, ratios = [], []
    for tag, base in (("a2x2", "t2_lv_a2_x2_A_fixed"), ("x1B", "t2_lv_a2.5_x1_B_fixed")):
        ref = read_pv(base)
        pets = {r: read_pv(f"ptest_{base[3:]}_{r}") for r in ("pfs4", "pfs6")}
        if ref is None or pets["pfs4"] is None:
            continue
        m0, V0, P0 = ref
        for r, run in pets.items():
            if run is None:
                continue
            m, V, P = run
            assert m["converged"] and np.allclose(P, P0, rtol=1e-9), (base, r)
            # volume difference at the same pressures, relative to the filling of the reference
            dv = np.max(np.abs(V[1:] - V0[1:]) / (V0[1:] - V0[0]))
            pct(f"fem.petsc.dV.{tag}.{r}", dv, 2)
            if r == "pfs4":
                dvs.append(dv)
                # core time of the reference GMRES over that of PETSc
                ratios.append(m0["t_solve"] * m0["np"] / (m["t_solve"] * m["np"]))
                num(f"fem.petsc.minutes.{tag}", m["t_solve"] / 60.0, 0)
                num(f"fem.fsils.hours.{tag}", m0["t_solve"] / 3600.0, 1)
        if pets["pfs6"] is not None:
            d46 = np.max(np.abs(pets["pfs4"][1][1:] - pets["pfs6"][1][1:]) / (pets["pfs6"][1][1:] - V0[0]))
            pct(f"fem.petsc.dV46.{tag}", d46, 3)
    if dvs:
        pct("fem.petsc.dV.max", max(dvs), 2)
        num("fem.petsc.speedup.min", min(ratios), 0)
        num("fem.petsc.speedup.max", max(ratios), 0)
    # P(V; 2) = 2 P(V; 1): both runs ramp to the same pressure in the same steps, so step 2j of
    # the run with doubled stiffness carries twice the pressure of step j of the reference run and
    # should reach the same volume (no interpolation); relative to the filling
    # the reference is the run of the same UQ job at the unchanged wall law (k0)
    c2, ref = read_pv("uq_lv_a2_x2_A_fixed_c2"), read_pv("uq_lv_a2_x2_A_fixed_k0")
    if c2 is not None and ref is not None and c2[0]["converged"] and ref[0]["converged"]:
        _, V2, P2 = c2
        _, V1, P1 = ref
        j = np.arange(1, (len(P2) - 1) // 2 + 1)
        assert np.allclose(P2[2 * j], 2.0 * P1[j], rtol=1e-9)
        pct("fem.c2.err", np.max(np.abs(V2[2 * j] - V1[j]) / (V1[j] - V1[0])), 2)
    # the k grid of the UQ study takes its curve at n = 0 from tier 2 (GMRES) and
    # the others from PETSc runs: the PETSc run at n = 0 against the tier-2 run
    t2 = read_pv("t2_lv_a2_x2_A_fixed")
    if ref is not None and t2 is not None and ref[0]["converged"]:
        _, V1, P1 = ref
        _, Vt, Pt = t2
        assert np.allclose(P1, Pt, rtol=1e-9)
        pct("uq.k0.dV", np.max(np.abs(V1[1:] - Vt[1:]) / (Vt[1:] - Vt[0])), 3)
    # Newton: every run with a report, by solver
    for key, pat in (("petsc", "*"),):
        metas = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(RES, "3d", pat, "meta.json")))]
        rep = [m for m in metas if "newton" in m and m["spec"].get("ls", {}).get("algebra") == "petsc"]
        if not rep:
            continue
        count(f"fem.{key}.nruns", len(rep))
        bad = [m["spec"]["name"] for m in rep if not m["converged"]]
        # the methods say that every load step of every PETSc run reached the Newton tolerance
        assert not bad, f"PETSc runs that did not converge: {bad}"
        count(f"fem.{key}.unconverged", len(bad))
        num(f"fem.{key}.newton.max", max(m["newton"]["max_iterations"] for m in rep), 0)
        its = [m["newton"]["linear_its_mean"] for m in rep if m["newton"].get("linear_its_mean")]
        if its:
            num(f"fem.{key}.lsits.med", float(np.median(its)), 0)


# --- UQ study: one 3D run corrects the reduced models ----------------------------

UQ_MODELS = ("thin_sphere", "one_fiber", "circadapt", "thick_sphere", "thin_cylinder", "thick_cylinder")
UQ_CORR = ("none", "c", "vw", "ck")


def uq():
    """Posteriors of (c, k) from the reduced models, uncorrected and corrected by
    one 3D run, against the exact 3D posterior (analysis/uq.py: medians over the
    ventricles or hearts, test exponents and noise realizations), the check of
    the 3D posterior by direct runs (analysis/uq_check.py) and the phantoms
    (analysis/uq_phantoms.py)."""
    rows = read_csv(os.path.join(RES, "uq", "posteriors.csv"))
    for grp in ("lv", "heart"):
        sel = [r for r in rows or [] if r["group"] == grp]
        if not sel:
            continue

        def post(m, corr, par):
            return [r for r in sel if r["model"] == m and r["correction"] == corr and r["param"] == par]
        ref = post("3D", "none", "k")
        count(f"uq.{grp}.n", len(ref))
        for par in ("c", "k"):
            count(f"uq.{grp}.cov3d.{par}", sum(r["covers"] == "True" for r in post("3D", "none", par)))
        pct(f"uq.{grp}.kerr.3d", float(np.median([abs(r["median"] / r["truth"] - 1.0) for r in ref])), 0)
        for corr in UQ_CORR:
            H, cov, dev = {}, {}, {}
            for m in UQ_MODELS:
                rk = post(m, corr, "k")
                if not rk:
                    continue
                tag = m.replace("_", "")
                # the joint distance (the same on the rows of c and k), the coverage of k, and the
                # posterior median of k relative to that of the 3D posterior
                H[m] = float(np.median([r["hellinger_3d"] for r in rk]))
                cov[m] = sum(r["covers"] == "True" for r in rk)
                dev[m] = float(np.median([abs(r["median"] / r["median_3d"] - 1.0) for r in rk]))
                num(f"uq.{grp}.H.{tag}.{corr}", H[m], 2)
                count(f"uq.{grp}.covk.{tag}.{corr}", cov[m])
                pct(f"uq.{grp}.kdev.{tag}.{corr}", dev[m], 0)
            if H:
                num(f"uq.{grp}.H.{corr}.lo", min(H.values()), 2)
                num(f"uq.{grp}.H.{corr}.hi", max(H.values()), 2)
                count(f"uq.{grp}.covk.{corr}.lo", min(cov.values()))
                count(f"uq.{grp}.covk.{corr}.hi", max(cov.values()))
                pct(f"uq.{grp}.kdev.{corr}.lo", min(dev.values()), 0)
                pct(f"uq.{grp}.kdev.{corr}.hi", max(dev.values()), 0)
    # the fit of each correction to the training run: root-mean-square misfit in pressure,
    # median over the ventricles, lowest and highest over the models
    fits = read_csv(os.path.join(RES, "uq", "corrections.csv"))
    if fits:
        lv = [r for r in fits if str(r["case"]).startswith("t2_lv_")]
        for corr in UQ_CORR:
            med = [float(np.median([r[f"rmse_{corr}"] for r in lv if r["model"] == m])) / MMHG_PN
                   for m in UQ_MODELS if any(r["model"] == m for r in lv)]
            if med:
                num(f"uq.fit.rmse.{corr}.lo", min(med), 1)
                num(f"uq.fit.rmse.{corr}.hi", max(med), 1)
    # check of the 3D posterior by direct 3D runs at draws from it
    chk = read_csv(os.path.join(RES, "uq", "check.csv"))
    if chk:
        spreads = []
        for nt, tag in ((-3, "m3"), (3, "p3")):
            lr = np.array([r["log_ratio"] for r in chk if int(r["n_true"]) == nt])
            if lr.size == 0:
                continue
            w = np.exp(lr - lr.max())
            w /= w.sum()
            num(f"uq.check.ess.{tag}", 1.0 / np.sum(w ** 2), 1)
            count(f"uq.check.M.{tag}", lr.size)
            spreads.append(lr.max() - lr.min())
        num("uq.check.spread.max", max(spreads), 2)
        num("uq.check.dP.max", max(r["dP_max_mmHg"] for r in chk), 2)
    # phantoms: the 3D posterior of the modulus relative to the tensile one, and the distance
    # of the reduced models' posteriors to it
    ph = read_csv(os.path.join(RES, "uq", "phantoms.csv"))
    if ph:
        r3 = [r for r in ph if r["model"] == "3D"]
        num("uq.ph.3d.c.lo", min(r["median"] for r in r3), 2)
        num("uq.ph.3d.c.hi", max(r["median"] for r in r3), 2)
        count("uq.ph.3d.cover", sum(r["covers_tensile"] == "True" for r in r3))
        count("uq.ph.n", len(r3))
        for corr in ("none", "c", "vw"):
            med = [float(np.median([r["hellinger_3d"] for r in ph if r["model"] == m and r["correction"] == corr]))
                   for m in UQ_MODELS if any(r["model"] == m and r["correction"] == corr for r in ph)]
            if med:
                num(f"uq.ph.H.{corr}.lo", min(med), 2)
                num(f"uq.ph.H.{corr}.hi", max(med), 2)
            # the posterior medians of the modulus relative to the tensile one, over models and phantoms
            cm = [r["median"] for r in ph if r["model"] in UQ_MODELS and r["correction"] == corr]
            if cm:
                num(f"uq.ph.c.{corr}.lo", min(cm), 2)
                num(f"uq.ph.c.{corr}.hi", max(cm), 2)


# --- tier 4: experiments ------------------------------------------------------

def tier4():
    ph = read_csv(os.path.join(RES, "summary", "tier4_phantoms.csv"))
    inf = read_csv(os.path.join(RES, "summary", "tier4_inference.csv"))
    rat = read_csv(os.path.join(RES, "summary", "tier4_stiffness_ratios.csv"))
    rows = read_csv(os.path.join(RES, "tier4", "inference.csv"))
    if not (ph and inf and rat and rows):
        return
    count("t4.ph.n", len(ph))
    num("t4.ph.Ptop.min", min(r["P_top_mmHg"] for r in ph), 0)
    num("t4.ph.Ptop.max", max(r["P_top_mmHg"] for r in ph), 0)
    for m in MECH:
        v = [r[f"{m}_filling_ratio"] for r in ph]
        pct(f"t4.ph.fill.{m.replace('_', '')}.min", min(v), 0)
        pct(f"t4.ph.fill.{m.replace('_', '')}.max", max(v), 0)
    inv = [r["invFE_over_tensile"] for r in ph]
    num("t4.ph.invfe.min", min(inv), 2)
    num("t4.ph.invfe.max", max(inv), 2)
    pct("t4.ph.invfe.dev", max(abs(x - 1.0) for x in inv), 0)
    by = {r["model"]: r for r in inf}
    for m in MECH:
        num(f"t4.ph.c.{m.replace('_', '')}.min", by[m]["phantom_c_min"], 2)
        num(f"t4.ph.c.{m.replace('_', '')}.max", by[m]["phantom_c_max"], 2)
    # "the thin sphere puts it at about a third of the material's" (results, tier 4)
    assert 0.3 <= by["thin_sphere"]["phantom_c_min"] and by["thin_sphere"]["phantom_c_max"] <= 0.4
    count("t4.ph.ncovered", sum(by[m]["phantom_covered"] for m in MECH))
    count("t4.ph.nfits", sum(by[m]["n_phantoms"] for m in MECH))
    # half-widths of the 95 % credible intervals of c, relative to the median
    hw = []
    for r in rows:
        if r["group"] == "phantom" and r["param"] == "c" and r["model"] in MECH and r["design"] == "full":
            hw += [(r["q975"] - r["median"]) / r["median"], (r["median"] - r["q025"]) / r["median"]]
    pct("t4.ph.ci.min", min(hw), 1)
    pct("t4.ph.ci.max", max(hw), 1)
    # published curves
    count("t4.pub.n", by["all"]["n_curves"])
    num("t4.pub.rmse.c.min", min(by[m]["rmse_c_median"] for m in MECH), 1)
    num("t4.pub.rmse.c.max", max(by[m]["rmse_c_median"] for m in MECH), 1)
    num("t4.pub.rmse.ck.min", min(by[m]["rmse_ck_median"] for m in MECH), 2)
    num("t4.pub.rmse.ck.max", max(by[m]["rmse_ck_median"] for m in MECH), 2)
    num("t4.pub.rmse.ab", by["edpvr"]["rmse_ab_median"], 2)
    # evidence: one-parameter fits against two-parameter fits on each curve
    tasks = {}
    for r in rows:
        if r["group"] == "published" and r["design"] == "full":
            tasks[(r["curve"], r["model"], r["pset"])] = r
    curves = sorted({k[0] for k in tasks})
    one_best, gaps, best2 = 0, [], {}
    for cu in curves:
        z1 = max(r["logZ"] for k, r in tasks.items() if k[0] == cu and k[2] == "c")
        two = {k[1]: r["logZ"] for k, r in tasks.items() if k[0] == cu and k[2] in ("ck", "ab")}
        z2 = max(two.values())
        if z1 > z2:
            one_best += 1
            gaps.append(z1 - z2)
        else:
            for m, z in two.items():
                if z == z2:
                    best2[m] = best2.get(m, 0) + 1
    count("t4.pub.onebest", one_best)
    count("t4.pub.twobest", len(curves) - one_best)
    num("t4.pub.onebest.gap", np.median(gaps), 1)
    for m in ("edpvr",) + MECH:
        count(f"t4.pub.best.{m.replace('_', '')}", best2.get(m, 0))
    npts = [r["n_points"] for k, r in tasks.items() if k[1] == "edpvr"]
    count("t4.pub.npts.med", np.median(npts))
    count("t4.pub.npts.min", min(npts))
    count("t4.pub.npts.max", max(npts))
    # prediction from the low design
    count("t4.low.n", by["edpvr"]["n_low"])
    pct("t4.low.edpvr.err", by["edpvr"]["low_err_median"] / 100.0, 0)
    count("t4.low.edpvr.cov", round(by["edpvr"]["low_coverage"] * by["edpvr"]["n_low"]))
    errs = [by[m]["low_err_median"] for m in MECH]
    num("t4.low.mech.err.min", min(errs), 1)
    num("t4.low.mech.err.max", max(errs), 1)
    covs = {round(by[m]["low_coverage"] * by[m]["n_low"]) for m in MECH}
    if len(covs) == 1:
        count("t4.low.mech.cov", covs.pop())
    for m in MECH:
        v = by[m]["low_abs_err_median"]
        num(f"t4.low.abs.{m.replace('_', '')}", v, 1 if v < 10 else 0)
    # stiffness relative to the thick sphere's on the same curve
    for r in rat:
        m = r["model"].replace("_", "")
        if r["group"] == "published" and r["pset"] == "ck":
            for q in ("median", "q10", "q90"):
                num(f"t4.ratio.{r['param']}.{m}.{q}", r[f"ratio_{q}"], 2)
        elif r["group"] == "published" and r["pset"] == "c":
            for q in ("q10", "q90"):
                num(f"t4.ratio.conly.{m}.{q}", r[f"ratio_{q}"], 2)
        elif r["group"] == "phantom":
            num(f"t4.ratio.ph.{m}", r["ratio_median"], 2)
    # discussion: all phantom calibrations; the variation of the ratios over the curves
    pct("t4.ph.c.all.min", min(by[m]["phantom_c_min"] for m in MECH), 0)
    pct("t4.ph.c.all.max", max(by[m]["phantom_c_max"] for m in MECH), 0)
    pub = {(r["model"], r["param"], r["pset"]): r for r in rat if r["group"] == "published"}
    ph = {r["model"]: r for r in rat if r["group"] == "phantom"}
    others = [m for m in MECH if m != "thick_sphere"]
    dev = max(max(abs(pub[(m, "c", "ck")]["ratio_q10"] / pub[(m, "c", "ck")]["ratio_median"] - 1.0),
                  abs(pub[(m, "c", "ck")]["ratio_q90"] / pub[(m, "c", "ck")]["ratio_median"] - 1.0)) for m in others)
    pct("t4.ratio.dev.max", dev, 1)
    spread = [pub[(m, "c", "c")]["ratio_q90"] / pub[(m, "c", "c")]["ratio_q10"] for m in others]
    num("t4.ratio.conly.spread.min", min(spread), 1)
    num("t4.ratio.conly.spread.max", max(spread), 1)
    inside = {m for m in others
              if pub[(m, "c", "ck")]["ratio_q10"] <= ph[m]["ratio_median"] <= pub[(m, "c", "ck")]["ratio_q90"]}
    above = {m for m in others if ph[m]["ratio_median"] > pub[(m, "c", "ck")]["ratio_q90"]}
    # the text names the models: stop if the data say otherwise
    assert inside == {"one_fiber", "circadapt", "thick_cylinder"} and above == {"thin_sphere", "thin_cylinder"}, \
        (inside, above)
    count("t4.ratio.ph.inside", len(inside))


# --- output -------------------------------------------------------------------

def write():
    lines = ["% Written by analysis/paper_numbers.py from results/; do not edit."
             + (" DRAFT: numbers in red are provisional." if PROVISIONAL else ""),
             r"\makeatletter",
             r"\providecommand{\R}[1]{\ifcsname R@#1\endcsname\csname R@#1\endcsname"
             r"\else\textbf{??#1}\fi}"]
    for k in sorted(VALUES):
        lines.append(r"\expandafter\def\csname R@" + k + r"\endcsname{" + VALUES[k][0] + "}")
    lines.append(r"\makeatother")
    with open(os.path.join(ROOT, "manuscript", "numbers.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    os.makedirs(os.path.join(RES, "summary"), exist_ok=True)
    with open(os.path.join(RES, "summary", "numbers.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "text", "value"])
        for k in sorted(VALUES):
            w.writerow([k, VALUES[k][0], VALUES[k][1]])
    print(f"wrote manuscript/numbers.tex ({len(VALUES)} numbers)"
          + (f"; DRAFT, provisional: {', '.join(sorted(PROVISIONAL))}" if PROVISIONAL else ""))


def check():
    used = set()
    for p in glob.glob(os.path.join(ROOT, "manuscript", "**", "*.tex"), recursive=True):
        used |= set(re.findall(r"\\R\{([^}]*)\}", open(p).read()))
    missing = sorted(used - set(VALUES))
    print(f"{len(used)} keys used, {len(missing)} undefined" + (": " + ", ".join(missing) if missing else ""))
    return missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--draft", action="store_true")
    a = ap.parse_args()
    global DRAFT
    DRAFT = a.draft
    materials()
    smallstrain()
    tier1()
    tier2_forward()
    tier2_inference()
    meshes()
    cost()
    solvers()
    tier3()
    tier4()
    uq()
    write()
    if a.check:
        check()


if __name__ == "__main__":
    main()
