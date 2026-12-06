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


def tier2(rows):
    """One row per model: calibrated c (median and interquartile range over
    ventricles and noise realizations) and its coverage for each design, the
    predicted V30 from the low design, the evidence ranking and the cost."""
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
            err = [100 * (r["V30_pred_median_mL"] / r["V30_3D_mL"] - 1) for r in tr]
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
             r"& \multicolumn{2}{c}{$V_{30}$ from data to 15\,mmHg} \\",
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
        with open(os.path.join(ROOT, "manuscript", "tables", "tier2_inference.tex"), "w") as f:
            f.write(tex_tier2(s2) + "\n")
    r4 = read(os.path.join(ROOT, "results", "tier4", "inference.csv"))
    if r4:
        write("tier4_inference", tier4(r4))


if __name__ == "__main__":
    main()
