"""UQ study on measured data: the silicone phantoms of Kolawole et al. (2023).

The 3D model of each phantom (its FEBio geometry and boundary conditions, an
exactly incompressible neo-Hookean wall; tier-4 runs t4_phantom_*) scales its
pressure exactly with the shear modulus, P(V; c) = c P(V; 1) with c the
modulus over the tensile one, so that one run gives the exact 3D posterior of
c from the measured pressure-volume points. Each reduced model is corrected by
the same run at the tensile modulus (c = 1), by a stiffness scale s_c or an
effective wall volume (the neo-Hookean wall has no exponent to scale), and
calibrated to the same measurements. Noise, priors and the reduced models'
geometry are those of tier 4 (analysis/inference_tier4.py).

    python analysis/uq_phantoms.py

Writes results/uq/phantoms.csv (posterior quantiles of c per phantom, model
and correction, with the Hellinger distance to the 3D posterior) and
results/uq/phantoms_grids.npz (the posteriors on the grid in log c).
"""
import csv
import json
import os
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize_scalar

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis"))

from inference_tier4 import PHANTOM_PRIOR_C  # noqa: E402

MMHG = 133.322387415
SIGMA_P, SIGMA_V = 0.5 * MMHG, 0.2e-6          # as in tier 4
MODELS = ("thin_sphere", "one_fiber", "circadapt", "thick_sphere", "thin_cylinder", "thick_cylinder")
CORRECTIONS = ("none", "c", "vw")
LOGC = np.linspace(np.log(0.05), np.log(20.0), 2401)
# tensile neo-Hookean C1 [Pa], Table 3 of Kolawole et al. (as in inference_tier4.py)
C1_TENSILE = {"TR13122v2_20184": 40.9e3, "TR13122v2_25184": 53.0e3, "TR13122v2_30184": 84.2e3,
              "TR13121v3_20184": 35.6e3}


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(l for l in f if not l.startswith("#")))


def grid_posterior(P1, D1, P, scale=1.0):
    """Posterior on LOGC for model pressures P1 and slopes D1 at c = 1 at the
    data volumes; the model's pressure at c is scale c P1."""
    c = scale * np.exp(LOGC)[:, None]
    var = SIGMA_P ** 2 + (c * D1[None, :] * SIGMA_V) ** 2
    ll = -0.5 * np.sum((P[None, :] - c * P1[None, :]) ** 2 / var + np.log(2.0 * np.pi * var), axis=1)
    m, s = PHANTOM_PRIOR_C
    lp = ll - 0.5 * ((LOGC - np.log(m)) / s) ** 2
    w = np.exp(lp - lp.max())
    return w / w.sum()


def quantiles(w):
    cdf = np.cumsum(w)
    return [float(np.exp(np.interp(p, cdf, LOGC))) for p in (0.025, 0.5, 0.975)]


def hellinger(w1, w2):
    return float(np.sqrt(max(0.0, 1.0 - np.sum(np.sqrt(w1 * w2)))))


def main():
    from rom import models as M
    out_rows, grids = [], {"logc": LOGC}
    for g in read_csv(os.path.join(ROOT, "data", "kolawole23", "geometry.csv")):
        label = g["phantom"].replace(",", "_")
        d = os.path.join(ROOT, "results", "3d", f"t4_phantom_{label}")
        if not os.path.exists(os.path.join(d, "pv.csv")):
            print(f"{label}: no 3D run")
            continue
        meta = json.load(open(os.path.join(d, "meta.json")))
        if not meta.get("converged"):
            print(f"{label}: 3D run not converged, skipped")
            continue
        run = read_csv(os.path.join(d, "pv.csv"))
        V3 = np.array([float(r["V"]) for r in run])
        P3 = np.array([float(r["P"]) for r in run])
        G_t = 2.0 * C1_TENSILE[g["pv_file"]]
        P3 = P3 * G_t / meta["G"]                     # the 3D curve at the tensile modulus (c = 1)
        f3 = PchipInterpolator(V3, P3, extrapolate=False)
        pv = read_csv(os.path.join(ROOT, "data", "kolawole23", g["pv_file"] + ".csv"))
        Vd = np.array([float(r["lv_volume_mL"]) for r in pv])[1:] * 1e-6     # incl. the port lumens
        Pd = np.array([float(r["lv_pressure_mmHg"]) for r in pv])[1:] * MMHG
        if Vd.max() > V3.max():
            print(f"{label}: the 3D curve ends below the largest measured volume")
            continue
        w3 = grid_posterior(f3(Vd), f3.derivative()(Vd), Pd)
        post = {("3D", "none"): w3}
        # reduced models on the deformable chamber (ports removed), as in tier 4
        Vport = float(g["Vport_LV_mL"]) * 1e-6
        V0, Vw = float(g["V0_LV_chamber_mL"]) * 1e-6, float(g["Vw_LV_mL"]) * 1e-6
        mat = {"a": G_t, "b": 0.0}
        Vc = Vd - Vport
        train = P3 <= 1.2 * Pd.max()                  # training: the 3D run at c = 1 over the measured range
        Vt, Pt = V3[train][1:] - Vport, P3[train][1:]
        V_max = max(Vc.max(), Vt.max()) * 1.02

        def rom(m, vw):
            V, P = M.pv_curve(m, V0, vw, mat, V_max, n=161, strict=True)
            ok = np.concatenate([[True], np.diff(V) > 0])
            return PchipInterpolator(V[ok], P[ok], extrapolate=False)

        for m in MODELS:
            f = rom(m, Vw)
            pt = f(Vt)
            s_c = float(np.dot(Pt, pt) / np.dot(pt, pt))
            def sse_vw(lv):
                try:
                    r_ = float(np.sum((Pt - rom(m, Vw * np.exp(lv))(Vt)) ** 2))
                except Exception:
                    return np.inf
                return r_ if np.isfinite(r_) else np.inf
            r = minimize_scalar(sse_vw, bounds=(np.log(0.05), np.log(20.0)), method="bounded",
                                options={"xatol": 1e-5})
            fv = rom(m, Vw * np.exp(r.x))
            post[(m, "none")] = grid_posterior(f(Vc), f.derivative()(Vc), Pd)
            post[(m, "c")] = grid_posterior(f(Vc), f.derivative()(Vc), Pd, scale=s_c)
            post[(m, "vw")] = grid_posterior(fv(Vc), fv.derivative()(Vc), Pd)
            print(f"{label} {m}: s_c {s_c:.3f}, Vw x {np.exp(r.x):.3f}", flush=True)
        for (m, corr), w in post.items():
            q = quantiles(w)
            out_rows.append(dict(phantom=g["phantom"], model=m, correction=corr, q025=q[0], median=q[1], q975=q[2],
                                 covers_tensile=bool(q[0] <= 1.0 <= q[2]), hellinger_3d=hellinger(w, w3),
                                 G_tensile_kPa=G_t / 1e3, n_points=len(Pd)))
            grids[f"{label}/{m}/{corr}"] = w.astype(np.float32)
    if out_rows:
        os.makedirs(os.path.join(ROOT, "results", "uq"), exist_ok=True)
        with open(os.path.join(ROOT, "results", "uq", "phantoms.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(out_rows[0]))
            wr.writeheader()
            wr.writerows(out_rows)
        np.savez_compressed(os.path.join(ROOT, "results", "uq", "phantoms_grids.npz"), **grids)
        print(len(out_rows), "rows")


if __name__ == "__main__":
    main()
