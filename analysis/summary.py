"""Summary tables of the inverse problems, for the text and the tables of the
manuscript.

    python analysis/summary.py

Reads results/tier2/inference.csv and results/tier4/inference.csv (where
present) and writes results/summary/<name>.csv and
manuscript/tables/<name>.tex. Every number that the text quotes from the
inverse problems is in one of these tables.
"""
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
MODELS = ("edpvr", "thin_sphere", "one_fiber", "circadapt", "thick_sphere", "thin_cylinder",
          "thick_cylinder")
LABELS = {"edpvr": "Exponential EDPVR", "thin_sphere": "Thin sphere", "one_fiber": "One-fiber",
          "circadapt": "CircAdapt sphere", "thick_sphere": "Thick sphere",
          "thin_cylinder": "Thin cylinder", "thick_cylinder": "Thick cylinder"}


def read(path):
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


def per_task(rows, keys):
    """First row of each task (rows of one task differ only in the parameter)."""
    out = {}
    for r in rows:
        out.setdefault(tuple(r[k] for k in keys), r)
    return list(out.values())


def q(v, p):
    v = np.asarray([x for x in v if np.isfinite(x)], dtype=float)
    return float(np.quantile(v, p)) if v.size else np.nan


def covered(r):
    return str(r.get("covers")) in ("True", "1.0", "1")


_V0 = {}


def unloaded(case):
    """Unloaded cavity volume of a 3D case in mL."""
    if case not in _V0:
        import json
        with open(os.path.join(ROOT, "results", "3d", case, "meta.json")) as f:
            _V0[case] = 1e6 * json.load(f)["V0"]
    return _V0[case]


def tier2(rows):
    """One row per wall and model: calibrated c (median and interquartile range
    over ventricles and noise realizations) and its coverage for each design,
    the predicted V30 from the low design, the evidence ranking and the cost."""
    out = []
    for wall in sorted({r["wall"] for r in rows}):
        w = [r for r in rows if r["wall"] == wall]
        out += [dict(wall=wall, n_cases=len({r["case"] for r in w}), **o) for o in tier2_wall(w)]
    return out


def tier2_wall(rows):
    tasks = per_task(rows, ("case", "model", "pset", "design", "rep"))
    best = {}
    for r in tasks:
        if r["design"] == "full" and r["pset"] in ("c", "ab"):
            key = (r["case"], r["rep"])
            best[key] = max(best.get(key, -np.inf), r["logZ"])
    out = []
    for m in MODELS:
        o = {"model": m}
        for design in ("full", "low"):
            ps = "ab" if m == "edpvr" else "c"
            cr = [r for r in rows if r["model"] == m and r["pset"] == ps and r["design"] == design
                  and r["param"] == "c"]
            o[f"c_{design}_median"] = q([r["median"] for r in cr], 0.5)
            o[f"c_{design}_q25"] = q([r["median"] for r in cr], 0.25)
            o[f"c_{design}_q75"] = q([r["median"] for r in cr], 0.75)
            o[f"c_{design}_coverage"] = (np.mean([covered(r) for r in cr]) if cr else np.nan)
            tr = [r for r in tasks if r["model"] == m and r["pset"] == ps and r["design"] == design]
            # error of the filling volume V30 - V0, as in the forward comparisons
            err = [100 * ((r["V30_pred_median_mL"] - unloaded(r["case"]))
                          / (r["V30_3D_mL"] - unloaded(r["case"])) - 1) for r in tr]
            o[f"V30_{design}_err_median"] = q(err, 0.5)
            o[f"V30_{design}_abs_err_max"] = q(np.abs(err), 1.0)
            o[f"V30_{design}_coverage"] = (np.mean([r["V30_pred_q025_mL"] <= r["V30_3D_mL"] <= r["V30_pred_q975_mL"]
                                                    for r in tr]) if tr else np.nan)
        ck = [r for r in rows if r["model"] == m and r["pset"] == "ck" and r["design"] == "full"]
        for k in ("c", "k"):
            sel = [r for r in ck if r["param"] == k]
            o[f"{k}_ck_full_median"] = q([r["median"] for r in sel], 0.5)
            o[f"{k}_ck_full_coverage"] = np.mean([covered(r) for r in sel]) if sel else np.nan
        fr = [r for r in tasks if r["model"] == m and r["design"] == "full" and r["pset"] in ("c", "ab")]
        o["n_best_evidence"] = sum(1 for r in fr if r["logZ"] == best[(r["case"], r["rep"])])
        o["n_full"] = len(fr)
        o["evals_median"] = q([r["n_evals"] for r in tasks if r["model"] == m], 0.5)
        o["seconds_median"] = q([r["seconds"] for r in tasks if r["model"] == m], 0.5)
        out.append(o)
    return out


def tier4(rows):
    """One row per model: phantoms (c relative to the tensile C1) and
    published curves (fit error, evidence, prediction from the low design)."""
    import json
    tasks = per_task(rows, ("curve", "model", "pset", "design"))
    pub = [r for r in tasks if r["group"] == "published"]
    best = {}
    for r in pub:
        if r["design"] == "full":
            best[r["curve"]] = max(best.get(r["curve"], -np.inf), r["logZ"])
    from analysis import inference_tier4 as T
    V0 = {c["name"]: 1e6 * c["V0"] for c in T.curves()}
    out = []
    for m in MODELS:
        o = {"model": m}
        ph = [r for r in rows if r["group"] == "phantom" and r["model"] == m and r["param"] == "c"]
        o["phantom_c_min"] = q([r["median"] for r in ph], 0.0)
        o["phantom_c_max"] = q([r["median"] for r in ph], 1.0)
        o["phantom_covered"] = sum(covered(r) for r in ph)
        o["n_phantoms"] = len(ph)
        for ps in (("ab",) if m == "edpvr" else ("c", "ck")):
            sel = [r for r in pub if r["model"] == m and r["pset"] == ps and r["design"] == "full"]
            o[f"rmse_{ps}_median"] = q([r["rmse_mmHg"] for r in sel], 0.5)
            o[f"rmse_{ps}_q90"] = q([r["rmse_mmHg"] for r in sel], 0.9)
            o[f"n_best_{ps}"] = sum(1 for r in sel if r["logZ"] == best[r["curve"]])
        ps = "ab" if m == "edpvr" else "ck"
        lo = [r for r in pub if r["model"] == m and r["pset"] == ps and r["design"] == "low"]
        err = [100 * (r["V_top_pred_median_mL"] - r["V_top_mL"]) / (r["V_top_mL"] - V0[r["curve"]]) for r in lo]
        o["low_err_median"] = q(err, 0.5)
        o["low_abs_err_median"] = q(np.abs(err), 0.5)
        o["low_coverage"] = (np.mean([r["V_top_pred_q025_mL"] <= r["V_top_mL"] <= r["V_top_pred_q975_mL"]
                                      for r in lo]) if lo else np.nan)
        o["n_low"] = len(lo)
        out.append(o)
    o = {"model": "all", "n_curves": len(best)}
    out.append(o)
    return out


def tier4_ratios(rows):
    """Stiffness calibrated with each model relative to the thick sphere's on
    the same curve (full design): median and 10-90 % range over curves, for
    the published curves with c alone and with c and k (both ratios), and for
    the phantoms."""
    med = {}
    for r in rows:
        if r["design"] == "full" and r["logZ"] > -1e11:
            med[(r["curve"], r["model"], r["pset"], r["param"])] = r["median"]
    group = {r["curve"]: r["group"] for r in rows}
    out = []
    for m in MODELS[1:]:
        for g, ps, params in (("published", "c", ("c",)), ("published", "ck", ("c", "k")), ("phantom", "c", ("c",))):
            curves = sorted({k[0] for k in med if group[k[0]] == g})
            for par in params:
                v = [med[(cu, m, ps, par)] / med[(cu, "thick_sphere", ps, par)] for cu in curves
                     if (cu, m, ps, par) in med and (cu, "thick_sphere", ps, par) in med]
                out.append(dict(group=g, model=m, pset=ps, param=par, n=len(v), ratio_median=q(v, 0.5),
                                ratio_q10=q(v, 0.1), ratio_q90=q(v, 0.9)))
    return out


def tier4_phantoms():
    """Phantoms: filling volume at the highest measured pressure predicted by
    each model with the tensile C1 (c = 1), relative to the measured one, and
    the inverse finite element C1 of Kolawole et al. relative to the tensile
    C1."""
    from analysis import inference_tier4 as T
    geo = {}
    with open(os.path.join(ROOT, "data", "kolawole23", "geometry.csv")) as f:
        for g in csv.DictReader(f):
            geo["kolawole23/" + g["phantom"]] = g
    out = []
    for cv in T.curves():
        if cv["group"] != "phantom":
            continue
        i = int(np.argmax(cv["P"]))
        V_top, P_top = cv["V"][i], cv["P"][i]
        o = {"phantom": cv["name"], "P_top_mmHg": P_top / 133.322387415, "dV_measured_mL": 1e6 * (V_top - cv["V0"]),
             "C1_tensile_kPa": cv["material"]["a"] / 2e3,
             "invFE_over_tensile": float(geo[cv["name"]]["C1_invFE_kPa"]) / (cv["material"]["a"] / 2e3)}
        for m in MODELS[1:]:
            V = T.predict_volume((m, cv["V0"], cv["Vw"], cv["material"], ("c",), 61), {"c": 0.0},
                                 cv["V0"], V_top, P_top)
            # predict_volume returns nan when the solver fails (or is missing): stop instead of
            # writing a table of nan
            assert np.isfinite(V), (cv["name"], m)
            o[f"{m}_filling_ratio"] = (V - cv["V0"]) / (V_top - cv["V0"])
        out.append(o)
    return out


def write(name, rows):
    os.makedirs(os.path.join(ROOT, "results", "summary"), exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(ROOT, "results", "summary", name + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("wrote results/summary/" + name + ".csv")


def fmt(x, nd=2):
    return "--" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def tex_tier2(rows):
    lines = [r"\begin{tabular}{@{}l r r r r r r@{}}", r"\toprule",
             r"& \multicolumn{2}{c}{$c$, data to 30\,mmHg} & \multicolumn{2}{c}{$c$, data to 15\,mmHg} "
             r"& \multicolumn{2}{c}{$V_{30} - V_0$ from data to 15\,mmHg} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
             r"Model & median & covered & median & covered & error (\%) & covered \\", r"\midrule"]
    for o in rows:
        m = o["model"]
        cf = "--" if m == "edpvr" else fmt(o["c_full_median"])
        cl = "--" if m == "edpvr" else fmt(o["c_low_median"])
        cvf = "--" if m == "edpvr" else f"{100 * o['c_full_coverage']:.0f}\\,\\%"
        cvl = "--" if m == "edpvr" else f"{100 * o['c_low_coverage']:.0f}\\,\\%"
        lines.append(f"{LABELS[m]} & {cf} & {cvf} & {cl} & {cvl} & {fmt(o['V30_low_err_median'], 1)} & "
                     f"{100 * o['V30_low_coverage']:.0f}\\,\\% \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def main():
    os.makedirs(os.path.join(ROOT, "manuscript", "tables"), exist_ok=True)
    r2 = read(os.path.join(ROOT, "results", "tier2", "inference.csv"))
    if r2:
        s2 = tier2(r2)
        write("tier2_inference", s2)
        for wall in sorted({o["wall"] for o in s2}):
            name = "tier2_inference" + ("" if wall == "A" else "_" + wall) + ".tex"
            with open(os.path.join(ROOT, "manuscript", "tables", name), "w") as f:
                f.write(tex_tier2([o for o in s2 if o["wall"] == wall]) + "\n")
    r4 = read(os.path.join(ROOT, "results", "tier4", "inference.csv"))
    if r4:
        write("tier4_inference", tier4(r4))
        write("tier4_stiffness_ratios", tier4_ratios(r4))
        write("tier4_phantoms", tier4_phantoms())


if __name__ == "__main__":
    main()
