#!/usr/bin/env python3
"""
Thin and thick spheres and cylinders on the four silicone heart phantoms of Kolawole et al. (2023) ("kolawole23"):
identical inverse problems with the neo-Hookean wall of the paper, W = C1 (I1 - 3). Two of the four models are the
chamber blocks of svZeroDSolver, run in the loop; the other two complete the 2 x 2 of wall theory and shape with
their closed forms.

Models (all parametrized by the unloaded cavity volume V0 and the wall volume Vw, plus C1):
  thin_sphere     ChamberSphere block, the thin-walled sphere of Caruel et al.: radius0 = (3 V0 / (4 pi))^(1/3),
                  thick0 = radius0 gamma_s, gamma_s = (1 + Vw/V0)^(1/3) - 1 (the thickness of the thick sphere with
                  the same V0 and Vw, gamma_eff of the roadmap); rho = 1000 kg/m^3, eta = 0.
                  Closed form P = 4 C1 gamma_s (lam^-1 - lam^-7), lam = (V/V0)^(1/3).
  thick_sphere    the exact thick-walled incompressible sphere (closed form, kolawole_fit.P_thick):
                  P = C1 [(4/lam_e + lam_e^-4) - (4/lam_i + lam_i^-4)], lam_i = (V/V0)^(1/3), lam_e = ((V+Vw)/(V0+Vw))^(1/3).
  thin_cylinder   thin-walled closed cylinder (closed form): a membrane at the cavity radius Ri with the thickness of the
                  thick cylinder with the same V0 and Vw, gamma_c = H0/Ri = (1 + Vw/V0)^(1/2) - 1, rigid end caps and a
                  free length, as in the thick cylinder. With v = V/V0 = lam_t^2 lam_z, the energy
                  U = 2 V0 gamma_c C1 (v/lam_z + lam_z^2 + 1/(v lam_z) - 3) is minimal at lam_z^3 = (v + 1/v)/2 (the axial
                  membrane stress is half the hoop stress), and P = dU/dV = 2 C1 gamma_c (1 - v^-2)/lam_z.
  thick_cylinder  ChamberCylinder block, the closed thick-walled cylinder of Genet et al. (2023): length = H (measured
                  endocardial long axis), Ri = (V0 / (pi L))^(1/2), Re = ((V0 + Vw) / (pi L))^(1/2), 16 linear elements
                  through the wall, mixed u/p (density 1000 kg/m^3, gamma = 0; helix angles 0, which do not enter with an
                  isotropic wall); with an isotropic wall P(V) depends on V0 and Vw only (L drops out), so L is not fitted.
                  Closed form: the reduced closed tube of scripts/cylinder_0d.py (ThickCylinder, a = 2 C1).
The blocks come from svZeroDSolver pull request 267 (github.com/SimVascular/svZeroDSolver/pull/267, commit 070e3b5),
which adds ChamberCylinder and the material laws that ChamberSphere and ChamberCylinder share. Both get the same
material object, {"type": "mooney_rivlin", "W1": C1, "W2": 0}, an active stress law with sigma_max = 0 (passive), and
the same circuit: FLOW boundary condition -> vessel (R = C = 0) -> open valve -> chamber -> valve -> vessel -> FLOW
boundary condition with Q = 0 (closed outlet). The inflow is the time derivative of a smooth volume path: cosine
ramp from the block's unloaded volume down to below the smallest measured volume (5 s), then cosine ramp up to above
the largest (10 s), 301 time points, generalized-alpha; the pressure at the measured volumes is interpolated on the
inflation branch. The runs are quasi-static: each block agrees with its closed form to the tolerances of check().
Measured (data/kolawole23/geometry.csv): V0 = unloaded LV chamber volume (PV-file volume minus the rigid port
lumens), Vw = LV free wall + whole septum (the half-septum assignment is the lower bound), H = H_endo.

Inverse problems, the same for all four models: residuals r_i = P_model(V_i) - P_i [mmHg] at every imaged phase
i (unloaded phase included), V_i = measured LV chamber volume, P_i = measured LV pressure; scipy least_squares
(trust-region reflective, forward differences with relative step 1e-3, tolerances 1e-10) on the logarithms of the
parameters relative to their measured values, started from the measured values.
  G  material known: C1 = tensile C1 (Table 3 of the paper); unknowns V0 and Vw. Also the wall alone (V0 measured).
  M  geometry known: V0 and Vw measured; unknown C1 (all four models are linear in C1, which check() confirms for the blocks).
Reported: fitted parameters, RMSE over all phases, and from the Jacobian at the optimum the relative standard
errors (residual variance with n - p degrees of freedom) and the correlation of the two geometric parameters.
Also the forward run (measured geometry and tensile C1) and, for identifiability, the profile of the misfit of G over
Vw with V0 re-fitted at every Vw, for each phantom and model. check_closed() checks the closed forms: the thin
cylinder against the thick one in the thin-wall limit, its pressure against the derivative of its energy, and the
effect of plane strain (no axial extension) on both cylinders.

Usage:
  PYTHONPATH=<svZeroDSolver build>/python python3 scripts/kolawole_blocks.py --run --profile   -> data/kolawole23/blocks_*.csv
  python3 scripts/kolawole_blocks.py --tables roadmap/tables --figures roadmap/figures  (numpy + matplotlib, from the CSVs)
The --run and --profile steps need the Python module svzerod built from the branch of pull request 267 and scipy; they
take about 15 min (the profiles of the cylinder block most of it). Their outputs data/kolawole23/blocks_fits.csv,
blocks_curves.csv, blocks_profile.csv and blocks_checks.csv are committed.
"""
import argparse
import csv
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kolawole_fit as kf                                                           # noqa: E402

DATA = os.path.join(HERE, "..", "data", "kolawole23")
FITS_CSV = os.path.join(DATA, "blocks_fits.csv")
CURVES_CSV = os.path.join(DATA, "blocks_curves.csv")
PROF_CSV = os.path.join(DATA, "blocks_profile.csv")
CHECKS_CSV = os.path.join(DATA, "blocks_checks.csv")
PA_MMHG = 133.322387415                                                             # Pa per mmHg
MODELS = ["thin_sphere", "thick_sphere", "thin_cylinder", "thick_cylinder"]
BLOCKS = {"thin_sphere": "ChamberSphere", "thick_cylinder": "ChamberCylinder"}     # models run as svZeroDSolver blocks
IMPL = {"thin_sphere": "ChamberSphere block", "thick_sphere": "closed form",
        "thin_cylinder": "closed form", "thick_cylinder": "ChamberCylinder block"}
LABEL = {"thin_sphere": "thin sphere", "thick_sphere": "thick sphere", "thin_cylinder": "thin cylinder",
         "thick_cylinder": "thick cylinder"}
NE = 16                                                                             # cylinder elements through the wall
NPTS = 301                                                                          # time points of a run
T_DOWN, T_UP = 5.0, 10.0                                                            # durations of the two ramps [s]
MARGIN = 0.25                                                                       # mL beyond the measured volumes
PROF_N = 41                                                                         # points of the misfit profile over Vw
PROF_SPAN = (0.6, 1.67)                                                             # profile range relative to the fitted Vw


# ----------------------------------------------------------------------------- geometry and closed forms
def wall_ratio(model, V0, Vw):
    """Thickness over inner radius of the sphere or cylinder with cavity V0 and wall Vw."""
    return (1 + Vw / V0) ** (1 / 3) - 1 if "sphere" in model else (1 + Vw / V0) ** 0.5 - 1


def radii(model, V0, Vw, H):
    """Inner and outer radius [mm] (and length [mm] for the cylinders) for volumes in mL and H in mm."""
    if "sphere" in model:
        Ri = (3 * V0 * 1e3 / (4 * math.pi)) ** (1 / 3)
        return Ri, Ri * (1 + wall_ratio(model, V0, Vw)), float("nan")
    Ri = math.sqrt(V0 * 1e3 / (math.pi * H))
    return Ri, Ri * (1 + wall_ratio(model, V0, Vw)), H


def block_geometry(model, V0, Vw, H):
    """Block parameters [m] from cavity and wall volume [mL] and the chamber length H [mm]."""
    Ri, Re, L = radii(model, V0, Vw, H)
    if model == "thin_sphere":
        return dict(radius0=Ri * 1e-3, thick0=(Re - Ri) * 1e-3)
    return dict(Ri=Ri * 1e-3, Re=Re * 1e-3, length=L * 1e-3)


def closed_form(model, V, V0, Vw, C1, plane_strain=False):
    """Quasi-static pressure [mmHg] at the volumes V [mL] for C1 [kPa]. plane_strain fixes the length of the cylinders."""
    V = np.asarray(V, float)
    v = V / V0
    if model == "thin_sphere":
        lam = v ** (1 / 3)
        return 4 * C1 * wall_ratio(model, V0, Vw) * (1 / lam - lam**-7) * 1e3 / PA_MMHG
    if model == "thick_sphere":
        return kf.P_thick(V, V0, C1, Vw) * 1e3 / PA_MMHG
    if model == "thin_cylinder":
        lz = 1.0 if plane_strain else ((v + 1 / v) / 2) ** (1 / 3)
        return 2 * C1 * wall_ratio(model, V0, Vw) * (1 - v**-2) / lz * 1e3 / PA_MMHG
    from cylinder_0d import ThickCylinder
    cyl = ThickCylinder(V0, Vw, a=2 * C1)
    return (cyl.P_raw(V, lam=1.0)[0] if plane_strain else cyl.P(V)) * 1e3 / PA_MMHG


# ----------------------------------------------------------------------------- one block run
def volume_path(V0, Vlo, Vhi, n=2001):
    """Smooth volume path V0 -> Vlo (T_DOWN) -> Vhi (T_UP) and its rate, in mL and mL/s."""
    t = np.linspace(0, T_DOWN + T_UP, n)
    s1, s2 = np.minimum(t, T_DOWN) / T_DOWN, np.clip(t - T_DOWN, 0, T_UP) / T_UP
    down, up = t <= T_DOWN, t > T_DOWN
    V = np.where(down, V0 + (Vlo - V0) * 0.5 * (1 - np.cos(np.pi * s1)), Vlo + (Vhi - Vlo) * 0.5 * (1 - np.cos(np.pi * s2)))
    Q = np.where(down, (Vlo - V0) * 0.5 * np.pi / T_DOWN * np.sin(np.pi * s1), 0.0) \
        + np.where(up, (Vhi - Vlo) * 0.5 * np.pi / T_UP * np.sin(np.pi * s2), 0.0)
    return t, V, Q


def config(model, V0, Vw, C1, H, Vlo, Vhi, ne=NE, npts=NPTS):
    """svZeroDSolver configuration of the passive inflation of one block (SI units)."""
    geom = block_geometry(model, V0, Vw, H)
    if model == "thin_sphere":
        ch = {"type": "ChamberSphere", "name": "ventricle",
              "values": {"rho": 1000.0, "thick0": geom["thick0"], "radius0": geom["radius0"], "eta": 0.0}}
        Vref = 4 / 3 * math.pi * geom["radius0"] ** 3
    else:
        ch = {"type": "ChamberCylinder", "name": "ventricle",
              "values": {"Ri": geom["Ri"], "Re": geom["Re"], "length": geom["length"], "alpha_endo": 0.0, "alpha_epi": 0.0,
                         "gamma": 0.0, "num_elements": ne, "density": 1000.0}}
        Vref = math.pi * geom["Ri"] ** 2 * geom["length"]
    ch["activation_function"] = {"type": "half_cosine", "t_active": 0.1, "t_twitch": 0.2}
    ch["material"] = {"type": "mooney_rivlin", "W1": C1 * 1e3, "W2": 0.0}
    ch["active_stress"] = {"type": "strain_independent", "alpha_max": 5.0, "alpha_min": -30.0, "sigma_max": 0.0}
    t, _, Q = volume_path(V0, Vlo, Vhi)
    T = float(t[-1])
    valve = lambda name, up, down: {"type": "ValveTanh", "name": name, "params": {
        "Rmax": 1e10, "Rmin": 1e3, "Steepness": 1e-3, "upstream_block": up, "downstream_block": down}}
    vessel = lambda i, name, bc: {"vessel_id": i, "vessel_name": name, "vessel_length": 1.0, "zero_d_element_type": "BloodVessel",
                                  "zero_d_element_values": {"R_poiseuille": 0.0, "C": 0.0}, "boundary_conditions": bc}
    return {
        "simulation_parameters": {"number_of_cardiac_cycles": 1, "number_of_time_pts_per_cardiac_cycle": npts, "cardiac_period": T,
                                  "steady_initial": False, "output_variable_based": True, "output_all_cycles": True,
                                  "absolute_tolerance": 1e-10, "maximum_nonlinear_iterations": 30},
        "boundary_conditions": [{"bc_name": "IN", "bc_type": "FLOW", "bc_values": {"Q": list(Q * 1e-6), "t": list(t)}},
                                {"bc_name": "OUT", "bc_type": "FLOW", "bc_values": {"Q": [0.0, 0.0], "t": [0.0, T]}}],
        "vessels": [vessel(0, "inflow", {"inlet": "IN"}), vessel(1, "outflow", {"outlet": "OUT"})],
        "chambers": [ch],
        "valves": [valve("inlet_valve", "inflow", "ventricle"), valve("outlet_valve", "ventricle", "outflow")],
        "junctions": [],
        "initial_condition": {"volume:ventricle": Vref},
    }


def run_block(svzerod, model, V0, Vw, C1, H, Vdata, ne=NE, npts=NPTS):
    """Inflation branch (V [mL], P [mmHg]) of a block run that covers Vdata, and P at Vdata."""
    Vlo, Vhi = min(V0, float(np.min(Vdata))) - MARGIN, float(np.max(Vdata)) + MARGIN
    r = svzerod.simulate(config(model, V0, Vw, C1, H, Vlo, Vhi, ne, npts))
    t = r[r.name == "volume:ventricle"].time.values
    V = r[r.name == "volume:ventricle"].y.values * 1e6
    P = r[r.name == "pressure:inlet_valve:ventricle"].y.values / PA_MMHG
    up = t > T_DOWN
    Vb, Pb = V[up], P[up]
    assert np.all(np.diff(Vb) > 0) and Vb[0] <= np.min(Vdata) and Vb[-1] >= np.max(Vdata)
    return Vb, Pb, np.interp(Vdata, Vb, Pb)


def branch(svzerod, model, V0, Vw, C1, H, Vdata):
    """Inflation branch (V [mL], P [mmHg]) over the volumes of a run, and P at Vdata, for any of the four models."""
    if model in BLOCKS:
        return run_block(svzerod, model, V0, Vw, C1, H, Vdata)
    Vb = np.linspace(min(V0, float(np.min(Vdata))) - MARGIN, float(np.max(Vdata)) + MARGIN, 300)
    return Vb, closed_form(model, Vb, V0, Vw, C1), closed_form(model, Vdata, V0, Vw, C1)


def pressure(svzerod, model, V0, Vw, C1, H, Vdata):
    """Pressure [mmHg] of a model at the measured volumes: a block run or the closed form."""
    if model in BLOCKS:
        return run_block(svzerod, model, V0, Vw, C1, H, Vdata)[2]
    return closed_form(model, Vdata, V0, Vw, C1)


# ----------------------------------------------------------------------------- inverse problems
class Problem:
    """Residuals of one model on one phantom; x = log of the free parameters over their measured values."""

    def __init__(self, svzerod, model, h, free):
        self.sv, self.model, self.h, self.free = svzerod, model, h, free
        self.ref = dict(V0=h.V0, Vw=h.Vwn, C1=h.C1)
        self.cache, self.nfev = {}, 0

    def params(self, x):
        p = dict(self.ref)
        for k, xi in zip(self.free, x):
            p[k] = self.ref[k] * math.exp(xi)
        return p

    def residuals(self, x):
        key = tuple(np.round(np.asarray(x, float), 14))
        if key not in self.cache:
            p = self.params(x)
            self.nfev += 1
            self.cache[key] = pressure(self.sv, self.model, p["V0"], p["Vw"], p["C1"], self.h.H, self.h.V) - self.h.P
        return self.cache[key]

    def solve(self, x0=None):
        from scipy.optimize import least_squares
        x0 = np.zeros(len(self.free)) if x0 is None else np.asarray(x0, float)
        res = least_squares(self.residuals, x0, method="trf", diff_step=1e-3, ftol=1e-10, xtol=1e-10, gtol=1e-10,
                            bounds=(np.full(x0.size, math.log(1e-3)), np.full(x0.size, math.log(1e3))), max_nfev=200)
        r = self.residuals(res.x)
        n, k = r.size, res.x.size
        J = res.jac
        s2 = float(r @ r) / max(n - k, 1)
        cov = s2 * np.linalg.inv(J.T @ J)
        se = np.sqrt(np.diag(cov))
        corr = cov[0, 1] / (se[0] * se[1]) if k == 2 else float("nan")
        return dict(x=res.x, p=self.params(res.x), rmse=float(np.sqrt(np.mean(r**2))), res=r, se=se, corr=corr,
                    cond=float(np.linalg.cond(J)), nfev=self.nfev, status=res.status)


FIT_NAMES = {"G": ["V0", "Vw"], "Gw": ["Vw"], "M": ["C1"]}


def run(svzerod, out_fits=FITS_CSV, out_curves=CURVES_CSV):
    hearts = kf.load_hearts()
    rows, curves = [], []
    for h in hearts:
        for model in MODELS:
            t0 = time.time()
            # forward run: measured geometry, tensile C1
            Pd = pressure(svzerod, model, h.V0, h.Vwn, h.C1, h.H, h.V)
            fwd = dict(p=dict(V0=h.V0, Vw=h.Vwn, C1=h.C1), rmse=float(np.sqrt(np.mean((Pd - h.P) ** 2))), res=Pd - h.P,
                       se=[], corr=float("nan"), cond=float("nan"), nfev=1, status=0)
            fits = {"forward": fwd}
            for fit, free in FIT_NAMES.items():
                fits[fit] = Problem(svzerod, model, h, free).solve()
            # a second start for G (wall halved, cavity +5 %) to check that the optimum does not depend on the start
            g2 = Problem(svzerod, model, h, FIT_NAMES["G"]).solve(x0=[math.log(1.05), math.log(0.5)])
            for fit, d in fits.items():
                p = d["p"]
                Ri, Re, L = radii(model, p["V0"], p["Vw"], h.H)
                se = dict(zip(FIT_NAMES.get(fit, []), d["se"]))
                rows.append(dict(
                    phantom=h.name, pv_file=h.fname, model=model, implementation=IMPL[model], fit=fit,
                    free=" ".join(FIT_NAMES.get(fit, [])),
                    V0_mL=p["V0"], Vw_mL=p["Vw"], C1_kPa=p["C1"],
                    V0_ratio=p["V0"] / h.V0, Vw_ratio=p["Vw"] / h.Vwn, Vw_halfsept_ratio=p["Vw"] / h.Vwh, C1_ratio=p["C1"] / h.C1,
                    C1_invFE_ratio=p["C1"] / h.C1fe,
                    V0_relse=se.get("V0", float("nan")), Vw_relse=se.get("Vw", float("nan")), C1_relse=se.get("C1", float("nan")),
                    corr_V0_Vw=d["corr"], cond_J=d["cond"], rmse_mmHg=d["rmse"], max_abs_res_mmHg=float(np.max(np.abs(d["res"]))),
                    nfev=d["nfev"], status=d["status"],
                    wall_ratio=wall_ratio(model, p["V0"], p["Vw"]), R_inner_mm=Ri, R_outer_mm=Re, length_mm=L,
                    G_restart_V0_ratio=g2["p"]["V0"] / h.V0 if fit == "G" else float("nan"),
                    G_restart_Vw_ratio=g2["p"]["Vw"] / h.Vwn if fit == "G" else float("nan"),
                    G_restart_rmse_mmHg=g2["rmse"] if fit == "G" else float("nan"),
                    residuals_mmHg=" ".join(f"{v:.6f}" for v in d["res"])))
                Vb, Pb, _ = branch(svzerod, model, p["V0"], p["Vw"], p["C1"], h.H, h.V)
                idx = np.unique(np.linspace(0, Vb.size - 1, 120).astype(int))
                curves += [dict(phantom=h.name, model=model, fit=fit, V_mL=v, P_mmHg=q) for v, q in zip(Vb[idx], Pb[idx])]
            print(f"{h.name} {model} ({time.time() - t0:.0f} s): " + "; ".join(
                f"{f} V0 {r['V0_ratio']:.3f} Vw {r['Vw_ratio']:.3f} C1 {r['C1_ratio']:.3f} rmse {r['rmse_mmHg']:.2f}"
                for f, r in ((r["fit"], r) for r in rows if r["phantom"] == h.name and r["model"] == model))
                + f"; G restart V0 {g2['p']['V0'] / h.V0:.4f} Vw {g2['p']['Vw'] / h.Vwn:.4f}", flush=True)
    write_csv(out_fits, rows, "fits of the four models")
    write_csv(out_curves, curves, "pressure-volume curves of the fitted models")
    crosscheck()


def add_checks(new_rows, drop):
    """Replace the checks whose names contain drop by new_rows in the checks file."""
    rows = [r for r in read_csv(CHECKS_CSV) if drop not in str(r["check"])] if os.path.exists(CHECKS_CSV) else []
    write_csv(CHECKS_CSV, rows + new_rows, "checks of the block runs and the closed forms")


def crosscheck():
    """The fits of the blocks repeated with their closed forms instead of the block runs; the largest relative
    differences of the fitted parameters are added to the checks."""
    from scipy.optimize import least_squares
    fits = {(r["phantom"], r["model"], r["fit"]): r for r in read_csv(FITS_CSV)}
    dev = {b: 0.0 for b in BLOCKS}
    for h in kf.load_hearts():
        for b in BLOCKS:
            f = closed_form(b, h.V, h.V0, h.Vwn, 1.0)
            dev[b] = max(dev[b], abs(float(f @ h.P / (f @ f)) / h.C1 / fits[(h.name, b, "M")]["C1_ratio"] - 1))
            res = lambda x: closed_form(b, h.V, h.V0 * math.exp(x[0]), h.Vwn * math.exp(x[1]), h.C1) - h.P
            x = least_squares(res, [0.0, 0.0], method="trf", xtol=1e-12, ftol=1e-12, gtol=1e-12).x
            g = fits[(h.name, b, "G")]
            dev[b] = max(dev[b], abs(math.exp(x[0]) / g["V0_ratio"] - 1), abs(math.exp(x[1]) / g["Vw_ratio"] - 1))
    add_checks([dict(check=f"{b}: max relative difference of the fitted parameters, closed-form fits against block fits",
                     value=dev[b]) for b in BLOCKS], "closed-form fits")
    for b in BLOCKS:
        print(f"  {b}: closed-form fits against block fits, max relative difference {dev[b]:.2g}")


def check_closed():
    """Checks of the closed forms of the two models without a block."""
    from cylinder_0d import ThickCylinder
    out = []
    v = np.linspace(1.001, 1.15, 50)
    # thin cylinder = thick cylinder in the thin-wall limit (first order in the wall ratio)
    for w in [1e-2, 1e-4]:
        thick = ThickCylinder(1.0, w, a=2.0).P(v) * 1e3 / PA_MMHG
        thin = closed_form("thin_cylinder", v, 1.0, w, 1.0)
        out.append((f"thin_cylinder: max |P_thin / P_thick - 1| at Vw/V0 = {w:g} (wall ratio {wall_ratio('thin_cylinder', 1.0, w):.1e})",
                    float(np.max(np.abs(thin / thick - 1)))))
    # thin cylinder: pressure = derivative of its energy (axial stretch re-minimized), Vw/V0 = 1.7
    g = wall_ratio("thin_cylinder", 1.0, 1.7)
    U = lambda vv: 2 * g * min((vv / lz + lz**2 + 1 / (vv * lz) - 3) for lz in np.linspace(0.9, 1.1, 200001)) * 1e3 / PA_MMHG
    dv = 1e-4
    vs = np.array([1.05, 1.15])
    fd = np.array([(U(x + dv) - U(x - dv)) / (2 * dv) for x in vs])
    out.append(("thin_cylinder: max relative difference of P and dU/dV (central difference, axial stretch on a grid)",
                float(np.max(np.abs(closed_form("thin_cylinder", vs, 1.0, 1.7, 1.0) / fd - 1)))))
    # plane strain against closed ends: largest relative change of the M fit (C1) over the phantoms
    for m in ["thin_cylinder", "thick_cylinder"]:
        d = 0.0
        for h in kf.load_hearts():
            c = [closed_form(m, h.V, h.V0, h.Vwn, 1.0, plane_strain=ps) for ps in (False, True)]
            c1 = [float(f @ h.P / (f @ f)) for f in c]
            d = max(d, abs(c1[1] / c1[0] - 1))
        out.append((f"{m}: max relative change of C1 of fit M with plane strain instead of closed ends", d))
    add_checks([dict(check=k, value=val) for k, val in out], "thin_cylinder:")
    for k, val in out:
        print(f"  {k}: {val:.3g}")


def profile(svzerod, out=PROF_CSV):
    """Misfit profile of fit G over the wall volume: at each Vw (log grid around the fitted value), V0 is re-fitted
    with the same solver (warm start from the neighbouring point)."""
    from scipy.optimize import least_squares
    fits = {(r["phantom"], r["model"]): r for r in read_csv(FITS_CSV) if r["fit"] == "G"}
    rows = []
    for h in kf.load_hearts():
        for model in MODELS:
            t0 = time.time()
            g = fits[(h.name, model)]
            ratios = g["Vw_ratio"] * np.geomspace(*PROF_SPAN, PROF_N)
            i0 = int(np.argmin(np.abs(np.log(ratios / g["Vw_ratio"]))))
            out_r = {}
            for order in (range(i0, PROF_N), range(i0, -1, -1)):          # outward from the optimum, both sides
                x0 = math.log(g["V0_ratio"])
                for i in order:
                    Vw = ratios[i] * h.Vwn
                    res = lambda x: pressure(svzerod, model, h.V0 * math.exp(x[0]), Vw, h.C1, h.H, h.V) - h.P
                    sol = least_squares(res, [x0], method="trf", diff_step=1e-3, ftol=1e-10, xtol=1e-10, gtol=1e-10)
                    x0 = float(sol.x[0])
                    r = res(sol.x)
                    out_r[i] = dict(phantom=h.name, model=model, Vw_ratio=ratios[i], Vw_over_fit=ratios[i] / g["Vw_ratio"],
                                    V0_ratio=math.exp(x0), rmse_mmHg=float(np.sqrt(np.mean(r**2))))
            rows += [out_r[i] for i in range(PROF_N)]
            print(f"profile {h.name} {model}: {time.time() - t0:.0f} s", flush=True)
    write_csv(out, rows, "misfit profile of fit G (C1 tensile) over Vw, V0 re-fitted at every Vw")


def write_csv(fn, rows, what):
    os.makedirs(os.path.dirname(os.path.abspath(fn)), exist_ok=True)
    with open(fn, "w", newline="") as f:
        f.write(f"# {what}; generated by scripts/kolawole_blocks.py (svZeroDSolver PR 267) -- do not edit\n")
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"wrote {fn}")


# ----------------------------------------------------------------------------- checks of the block runs
def check(svzerod):
    """Quasi-static accuracy of the block runs against the closed forms, convergence in time points and elements,
    and linearity in C1. Returns a list of (description, value)."""
    h = [x for x in kf.load_hearts() if x.name == "Mg1,s1"][0]
    out = []
    Vq = np.linspace(h.V0 - 0.2, h.V.max() + 0.2, 40)
    for model in BLOCKS:
        Vb, Pb, _ = run_block(svzerod, model, h.V0, h.Vwn, h.C1, h.H, h.V)
        err = np.interp(Vq, Vb, Pb) - closed_form(model, Vq, h.V0, h.Vwn, h.C1)
        out.append((f"{model}: max |P_block - P_closed form| [mmHg], {NPTS} points" + (f", {NE} elements" if model == "thick_cylinder" else ""),
                    float(np.max(np.abs(err)))))
        for npts in [151, 601]:
            Vb2, Pb2, _ = run_block(svzerod, model, h.V0, h.Vwn, h.C1, h.H, h.V, npts=npts)
            out.append((f"{model}: max |P({npts} points) - P({NPTS})| [mmHg]", float(np.max(np.abs(np.interp(Vq, Vb2, Pb2) - np.interp(Vq, Vb, Pb))))))
        if model == "thick_cylinder":
            for ne in [8, 32]:
                Vb2, Pb2, _ = run_block(svzerod, model, h.V0, h.Vwn, h.C1, h.H, h.V, ne=ne)
                out.append((f"thick_cylinder: max |P({ne} elements) - P({NE})| [mmHg]", float(np.max(np.abs(np.interp(Vq, Vb2, Pb2) - np.interp(Vq, Vb, Pb))))))
            Vb2, Pb2, _ = run_block(svzerod, model, h.V0, h.Vwn, h.C1, 2 * h.H, h.V)
            out.append(("thick_cylinder: max |P(L = 2H) - P(L = H)| [mmHg]", float(np.max(np.abs(np.interp(Vq, Vb2, Pb2) - np.interp(Vq, Vb, Pb))))))
        Pd1 = run_block(svzerod, model, h.V0, h.Vwn, 1.0, h.H, h.V)[2]
        Pd2 = run_block(svzerod, model, h.V0, h.Vwn, 2.5, h.H, h.V)[2]
        out.append((f"{model}: max |P(C1 = 2.5) - 2.5 P(C1 = 1)| [mmHg]", float(np.max(np.abs(Pd2 - 2.5 * Pd1)))))
    for k, v in out:
        print(f"  {k}: {v:.3g}")
    return out


# ----------------------------------------------------------------------------- tables and figures from the CSVs
def read_csv(fn):
    with open(fn) as f:
        lines = [ln for ln in f if not ln.startswith("#")]
    rows = list(csv.DictReader(lines))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


def load_results():
    """Phantoms, fits keyed by (phantom, model, fit), checks, profile rows and curves from the CSVs. Adds the RMSE
    over the loaded phases (as in the rest of the roadmap) and the residual at the unloaded phase."""
    hearts = kf.load_hearts()
    H = {h.name: h for h in hearts}
    F = {}
    for r in read_csv(FITS_CSV):
        h = H[r["phantom"]]
        r["res"] = np.array([float(x) for x in str(r["residuals_mmHg"]).split()])
        r["rmse_loaded"] = float(np.sqrt(np.mean(r["res"][h.loaded] ** 2)))
        r["res_unloaded"] = float(r["res"][0])
        F[(r["phantom"], r["model"], r["fit"])] = r
    checks = {r["check"]: r["value"] for r in read_csv(CHECKS_CSV)}
    prof = read_csv(PROF_CSV) if os.path.exists(PROF_CSV) else []
    curves = read_csv(CURVES_CSV)
    return hearts, F, checks, prof, curves


def k_small(model, x):
    """Small-strain chamber stiffness dP/dV at V0 in units of C1/V0 (neo-Hookean wall, a = 2 C1), x = Vw/V0."""
    return {"thin_sphere": 8 * ((1 + x) ** (1 / 3) - 1), "thick_sphere": 8 / 3 * x / (1 + x),
            "thin_cylinder": 4 * ((1 + x) ** 0.5 - 1), "thick_cylinder": 2 * x / (1 + x)}[model]


def prof_curve(prof, phantom, model, key="Vw_ratio"):
    """(Vw ratios, RMSE over all phases) of the misfit profile of one phantom and model."""
    rows = sorted((r for r in prof if r["phantom"] == phantom and r["model"] == model), key=lambda r: r[key])
    return np.array([r[key] for r in rows]), np.array([r["rmse_mmHg"] for r in rows])


def band(x, prof, level, log=False):
    """Interval of x over which the profile stays below level (linear interpolation of the crossings; the grid
    end if the profile does not cross)."""
    u = np.log(x) if log else np.asarray(x, float)
    i = int(np.argmin(prof))
    lo, hi = u[0], u[-1]
    for j in range(i, 0, -1):
        if prof[j - 1] > level:
            lo = u[j - 1] + (level - prof[j - 1]) * (u[j] - u[j - 1]) / (prof[j] - prof[j - 1])
            break
    for j in range(i, u.size - 1):
        if prof[j + 1] > level:
            hi = u[j] + (level - prof[j]) * (u[j + 1] - u[j]) / (prof[j + 1] - prof[j])
            break
    return (np.exp(lo), np.exp(hi)) if log else (lo, hi)


def rng(vals, fmt="{:.2f}"):
    """Range of the values as a macro body that works in text and in math, like the other numbers files."""
    lo, hi = fmt.format(min(vals)), fmt.format(max(vals))
    return lo if lo == hi else f"\\ensuremath{{{lo}\\text{{--}}{hi}}}"


def sci(x):
    m, e = f"{x:.1e}".split("e")
    return f"\\ensuremath{{{m} \\times 10^{{{int(e)}}}}}"


# macro suffixes of the models (the blocks keep the names of the first version of the section)
SUF = {"thin_sphere": "Sph", "thick_sphere": "ThickSph", "thin_cylinder": "ThinCyl", "thick_cylinder": "Cyl"}


def write_tables(d):
    hearts, F, checks, prof, _ = load_results()
    os.makedirs(d, exist_ok=True)
    names = [h.name for h in hearts]
    hdr = "% generated by scripts/kolawole_blocks.py from data/kolawole23/blocks_*.csv -- do not edit\n"

    # Table: the two blocks per phantom
    lab = {"thin_sphere": "sphere", "thick_cylinder": "cylinder"}
    body = ""
    for h in hearts:
        for k, b in enumerate(BLOCKS):
            fw, G, Gw, M = (F[(h.name, b, f)] for f in ["forward", "G", "Gw", "M"])
            body += (f"{h.name if k == 0 else ''} & {lab[b]} & {fw['rmse_loaded']:.1f} & "
                     f"{G['V0_ratio']:.3f} & ${G['Vw_ratio']:.2f} \\pm {G['Vw_ratio'] * G['Vw_relse']:.2f}$ & {G['Vw_halfsept_ratio']:.2f} & "
                     f"{G['corr_V0_Vw']:.2f} & {G['rmse_loaded']:.2f} & {Gw['Vw_ratio']:.2f} & "
                     f"${M['C1_ratio']:.3f} \\pm {M['C1_ratio'] * M['C1_relse']:.3f}$ & {M['C1_invFE_ratio']:.2f} & {M['rmse_loaded']:.2f} \\\\\n")
        if h is not hearts[-1]:
            body += "\\addlinespace[2pt]\n"
    table = ("\\begin{tabular}{llcccccccccc}\n\\toprule\n"
             " & & forward & \\multicolumn{6}{c}{G: $C_1$ known, geometry fitted} & \\multicolumn{3}{c}{M: geometry known, $C_1$ fitted} \\\\\n"
             "\\cmidrule(lr){4-9}\\cmidrule(lr){10-12}\n"
             " & & & \\multicolumn{5}{c}{$V_0$ and $\\Vw$ free} & $\\Vw$ free & & & \\\\\n"
             "\\cmidrule(lr){4-8}\\cmidrule(lr){9-9}\n"
             "phantom & block & RMSE & $V_0/V_0^{\\mathrm{m}}$ & $\\Vw/\\Vw^{\\mathrm{m}}$ & half sept. & $\\rho$ & RMSE & "
             "$\\Vw/\\Vw^{\\mathrm{m}}$ & $C_1/C_1^{\\mathrm{t}}$ & $C_1/C_1^{\\mathrm{FE}}$ & RMSE \\\\\n\\midrule\n"
             + body + "\\bottomrule\n\\end{tabular}\n")
    with open(os.path.join(d, "blocks_fits.tex"), "w") as f:
        f.write(hdr + table)

    # Table: the four models, ranges over the phantoms
    def col(model, fit, key):
        return [F[(n, model, fit)][key] for n in names]

    def prof_width(model):
        w = []
        for n in names:
            x, e = prof_curve(prof, n, model)
            lo, hi = band(x, e, 1.1 * np.min(e), log=True)
            w.append(100 * 0.5 * (hi - lo) / F[(n, model, "G")]["Vw_ratio"])
        return w

    impl = {"thin_sphere": "\\texttt{ChamberSphere}", "thick_sphere": "\\cref{eq:nh}",
            "thin_cylinder": "\\cref{eq:thincyl}", "thick_cylinder": "\\texttt{ChamberCylinder}"}
    body = ""
    for m in MODELS:
        body += (f"{LABEL[m]} & {impl[m]} & {rng(col(m, 'forward', 'rmse_loaded'), '{:.1f}')} & "
                 f"{rng(col(m, 'G', 'V0_ratio'), '{:.3f}')} & {rng(col(m, 'G', 'Vw_ratio'))} & {rng(col(m, 'G', 'Vw_halfsept_ratio'))} & "
                 f"{rng([100 * x for x in col(m, 'G', 'Vw_relse')], '{:.0f}')} & "
                 f"{rng(prof_width(m), '{:.0f}') if prof else '--'} & {rng(col(m, 'G', 'rmse_loaded'), '{:.1f}')} & "
                 f"{rng(col(m, 'M', 'C1_ratio'))} & {rng(col(m, 'M', 'C1_invFE_ratio'))} & {rng(col(m, 'M', 'rmse_loaded'), '{:.1f}')} \\\\\n")
    table = ("\\begin{tabular}{llcccccccccc}\n\\toprule\n"
             " & & forward & \\multicolumn{6}{c}{G: $C_1$ known, $V_0$ and $\\Vw$ fitted} & \\multicolumn{3}{c}{M: geometry known, $C_1$ fitted} \\\\\n"
             "\\cmidrule(lr){4-9}\\cmidrule(lr){10-12}\n"
             "model & & RMSE & $V_0/V_0^{\\mathrm{m}}$ & $\\Vw/\\Vw^{\\mathrm{m}}$ & half sept. & se [\\%] & 10\\,\\% [\\%] & RMSE & "
             "$C_1/C_1^{\\mathrm{t}}$ & $C_1/C_1^{\\mathrm{FE}}$ & RMSE \\\\\n\\midrule\n"
             + body + "\\bottomrule\n\\end{tabular}\n")
    with open(os.path.join(d, "blocks_four_models.tex"), "w") as f:
        f.write(hdr + table)

    # numbers for the text
    def chk(pattern):
        return max(v for k, v in checks.items() if all(p in k for p in pattern))

    nums = {
        "ChkSph": sci(chk(["thin_sphere: max |P_block - P_closed form|"])),
        "ChkCyl": sci(chk(["thick_cylinder: max |P_block - P_closed form|"])),
        "ChkTime": sci(max(chk(["thin_sphere", "601 points"]), chk(["thick_cylinder", "601 points"]))),
        "ChkTimeCoarse": sci(max(chk(["thin_sphere", "151 points"]), chk(["thick_cylinder", "151 points"]))),
        "ChkElem": sci(chk(["32 elements"])),
        "ChkElemCoarse": sci(chk(["8 elements"])),
        "ChkLin": sci(max(chk(["thin_sphere", "C1 = 2.5"]), chk(["thick_cylinder", "C1 = 2.5"]))),
        "ChkL": sci(chk(["L = 2H"])),
        "NE": str(NE), "NPTS": str(NPTS),
        "ChkFitSph": sci(chk(["thin_sphere: max relative difference of the fitted parameters"])),
        "ChkFitCyl": sci(chk(["thick_cylinder: max relative difference of the fitted parameters"])),
        "ChkThinLimit": sci(chk(["thin_cylinder: max |P_thin / P_thick - 1| at Vw/V0 = 0.0001"])),
        "ChkThinLimitTwo": sci(chk(["thin_cylinder: max |P_thin / P_thick - 1| at Vw/V0 = 0.01"])),
        "ChkThinEnergy": sci(chk(["thin_cylinder: max relative difference of P and dU/dV"])),
        "PsThinCyl": f"{100 * chk(['thin_cylinder: max relative change of C1 of fit M with plane strain']):.2f}",
        "PsCyl": f"{100 * chk(['thick_cylinder: max relative change of C1 of fit M with plane strain']):.2f}",
    }
    for m in MODELS:
        B = SUF[m]
        nums[f"Fwd{B}"] = rng(col(m, "forward", "rmse_loaded"), "{:.1f}")
        nums[f"GVw{B}"] = rng(col(m, "G", "Vw_ratio"))
        nums[f"GVwHalf{B}"] = rng(col(m, "G", "Vw_halfsept_ratio"))
        nums[f"GVwSe{B}"] = rng([100 * x for x in col(m, "G", "Vw_relse")], "{:.0f}")
        nums[f"GRmse{B}"] = rng(col(m, "G", "rmse_loaded"), "{:.1f}")
        nums[f"GVzero{B}"] = rng(col(m, "G", "V0_ratio"), "{:.3f}")
        nums[f"GwVw{B}"] = rng(col(m, "Gw", "Vw_ratio"))
        nums[f"GwRmse{B}"] = rng(col(m, "Gw", "rmse_loaded"), "{:.1f}")
        nums[f"MC{B}"] = rng(col(m, "M", "C1_ratio"))
        nums[f"MSe{B}"] = rng([100 * x for x in col(m, "M", "C1_relse")], "{:.1f}")
        nums[f"MFe{B}"] = rng(col(m, "M", "C1_invFE_ratio"))
        nums[f"MRmse{B}"] = rng(col(m, "M", "rmse_loaded"), "{:.1f}")
        nums[f"MStiff{B}"] = rng([1 / x for x in col(m, "M", "C1_ratio")], "{:.2f}")
        g_fit = [wall_ratio(m, F[(n, m, "Gw")]["V0_mL"], F[(n, m, "Gw")]["Vw_mL"]) for n in names]
        g_meas = [wall_ratio(m, h.V0, h.Vwn) for h in hearts]
        nums[f"GwCg{B}"] = rng([a / c for a, c in zip(g_fit, g_meas)], "{:.3f}")
        nums[f"Gamma{B}"] = rng(g_meas, "{:.2f}")
    allm = [m for m in MODELS]
    nums["GVzero"] = rng(col("thin_sphere", "G", "V0_ratio") + col("thick_cylinder", "G", "V0_ratio"), "{:.3f}")
    nums["GVzeroAll"] = rng(sum((col(m, "G", "V0_ratio") for m in allm), []), "{:.3f}")
    nums["GVzeroSe"] = rng([100 * x for x in col("thin_sphere", "G", "V0_relse") + col("thick_cylinder", "G", "V0_relse")], "{:.1f}")
    nums["GVzeroSeAll"] = rng([100 * x for m in allm for x in col(m, "G", "V0_relse")], "{:.1f}")
    nums["GCorr"] = rng(col("thin_sphere", "G", "corr_V0_Vw") + col("thick_cylinder", "G", "corr_V0_Vw"), "{:.2f}")
    nums["GCorrAll"] = rng(sum((col(m, "G", "corr_V0_Vw") for m in allm), []), "{:.2f}")
    nums["GPzero"] = f"{max(abs(x) for x in col('thin_sphere', 'G', 'res_unloaded') + col('thick_cylinder', 'G', 'res_unloaded')):.1f}"
    nums["GRestart"] = sci(max(max(abs(F[(n, m, 'G')]['G_restart_Vw_ratio'] / F[(n, m, 'G')]['Vw_ratio'] - 1),
                                   abs(F[(n, m, 'G')]['G_restart_V0_ratio'] / F[(n, m, 'G')]['V0_ratio'] - 1))
                               for n in names for m in allm))
    ratio = lambda a, b, fit, key: [F[(n, a, fit)][key] / F[(n, b, fit)][key] for n in names]
    nums["MRatio"] = rng(ratio("thick_cylinder", "thin_sphere", "M", "C1_ratio"))
    nums["GRatio"] = rng(ratio("thick_cylinder", "thin_sphere", "G", "Vw_ratio"))
    nums["MWallSph"] = rng(ratio("thick_sphere", "thin_sphere", "M", "C1_ratio"))
    nums["MWallCyl"] = rng(ratio("thick_cylinder", "thin_cylinder", "M", "C1_ratio"))
    nums["MShapeThin"] = rng(ratio("thin_cylinder", "thin_sphere", "M", "C1_ratio"))
    nums["MShapeThick"] = rng(ratio("thick_cylinder", "thick_sphere", "M", "C1_ratio"))
    # fit M: stiffness relative to the thick sphere, fitted and from the small-strain stiffness at each phantom's Vw/V0
    for m, B in [("thin_sphere", "ThinSph"), ("thin_cylinder", "ThinCyl"), ("thick_cylinder", "ThickCyl")]:
        nums[f"MRel{B}"] = rng(ratio(m, "thick_sphere", "M", "C1_ratio"))
        nums[f"SmallRel{B}"] = rng([k_small("thick_sphere", h.Vwn / h.V0) / k_small(m, h.Vwn / h.V0) for h in hearts])
    nums["SmallRelDevMax"] = f"{100 * max(abs(F[(h.name, m, 'M')]['C1_ratio'] / F[(h.name, 'thick_sphere', 'M')]['C1_ratio'] * k_small(m, h.Vwn / h.V0) / k_small('thick_sphere', h.Vwn / h.V0) - 1) for h in hearts for m in MODELS):.0f}"
    nums["Xmeas"] = rng([h.Vwn / h.V0 for h in hearts])
    # fit M: the stiffness bias of each model calibrated on one phantom and carried to each of the others (12 pairs)
    tr = []
    for m in MODELS:
        q = {n: F[(n, m, "M")]["C1_ratio"] for n in names}
        t = [q[k] / q[j] for j in names for k in names if j != k]
        nums[f"Transfer{SUF[m]}"] = rng(t)
        tr += t
    nums["TransferAll"] = rng(tr)
    nums["TransferPct"] = f"{100 * max(abs(x - 1) for x in tr):.0f}"
    nums["GRmseDiffMax"] = f"{max(abs(F[(n, 'thin_sphere', 'G')]['rmse_loaded'] - F[(n, 'thick_cylinder', 'G')]['rmse_loaded']) for n in names):.2f}"
    nums["MRmseDiffMax"] = f"{max(abs(F[(n, 'thin_sphere', 'M')]['rmse_loaded'] - F[(n, 'thick_cylinder', 'M')]['rmse_loaded']) for n in names):.2f}"
    rm = lambda fit: [F[(n, m, fit)]["rmse_loaded"] for n in names for m in allm]
    nums["MRmseSpreadAll"] = f"{max(max(F[(n, m, 'M')]['rmse_loaded'] for m in allm) - min(F[(n, m, 'M')]['rmse_loaded'] for m in allm) for n in names):.2f}"
    nums["GRmseSpreadAll"] = f"{max(max(F[(n, m, 'G')]['rmse_loaded'] for m in allm) - min(F[(n, m, 'G')]['rmse_loaded'] for m in allm) for n in names):.2f}"
    nums["MRmseAll"] = rng(rm("M"), "{:.1f}")
    nums["GRmseAll"] = rng(rm("G"), "{:.1f}")
    nums["MSeAll"] = rng([100 * F[(n, m, "M")]["C1_relse"] for n in names for m in allm], "{:.1f}")
    if prof:
        for m in MODELS:
            B = SUF[m]
            lo_, hi_ = [], []
            for n in names:
                x, e = prof_curve(prof, n, m)
                lo, hi = band(x, e, 1.1 * np.min(e), log=True)
                lo_.append(lo)
                hi_.append(hi)
            nums[f"ProfLo{B}"] = rng(lo_)
            nums[f"ProfHi{B}"] = rng(hi_)
            nums[f"ProfWidth{B}"] = rng(prof_width(m), "{:.0f}")
        # the thick cylinder at the measured and at the half-septum wall, V0 re-fitted
        at1, ath = [], []
        for h in hearts:
            x, e = prof_curve(prof, h.name, "thick_cylinder")
            at1.append(np.interp(0.0, np.log(x), e) / np.min(e))
            ath.append(np.interp(np.log(h.Vwh / h.Vwn), np.log(x), e) / np.min(e))
        nums["ProfCylMeas"] = rng(at1)
        nums["ProfCylHalf"] = rng(ath)
    with open(os.path.join(d, "blocks_numbers.tex"), "w") as f:
        f.write(hdr + "".join(f"\\newcommand{{\\numBlk{k}}}{{{v}}}\n" for k, v in nums.items()))
    for k, v in nums.items():
        print(f"  numBlk{k} = {v}")


def write_figures(d):
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from thick_sphere_0d import _style, BLUE, ORANGE, INK, MUTED, AXIS, GRID
    _style(plt)
    os.makedirs(d, exist_ok=True)
    hearts, F, checks, prof, curves = load_results()
    # hue = shape, fill and dash = wall theory
    col = {"thin_sphere": BLUE, "thick_sphere": BLUE, "thin_cylinder": ORANGE, "thick_cylinder": ORANGE}
    mk = {"thin_sphere": "o", "thick_sphere": "o", "thin_cylinder": "s", "thick_cylinder": "s"}
    filled = {"thin_sphere": False, "thick_sphere": True, "thin_cylinder": False, "thick_cylinder": True}
    dash = {m: ((0, (3.2, 1.6)) if not filled[m] else "-") for m in MODELS}
    name = {"thin_sphere": "thin sphere (ChamberSphere)", "thick_sphere": "thick sphere",
            "thin_cylinder": "thin cylinder", "thick_cylinder": "thick cylinder (ChamberCylinder)"}

    def curve(ph, m, fit):
        c = [r for r in curves if r["phantom"] == ph and r["model"] == m and r["fit"] == fit]
        return np.array([r["V_mL"] for r in c]), np.array([r["P_mmHg"] for r in c])

    # --- pressure-volume curves of the four models -----------------------------------------------------------
    fig, axs = plt.subplots(2, 4, figsize=(6.5, 4.0), constrained_layout=True, sharex="col")
    for j, h in enumerate(hearts):
        for i, fit in enumerate(["G", "M"]):
            ax = axs[i, j]
            top = 1.3 * h.P.max()
            for m in MODELS:
                if fit == "M":
                    V, P = curve(h.name, m, "forward")
                    ax.plot(V - h.V0, P, color=col[m], lw=0.8, ls=dash[m], alpha=0.45)
                V, P = curve(h.name, m, fit)
                ax.plot(V - h.V0, P, color=col[m], lw=1.3, ls=dash[m])
            ax.plot(h.V - h.V0, h.P, "o", color=INK, ms=3.6, zorder=5)
            ax.set_ylim(-0.06 * top, top)
            ax.set_xlim((h.V - h.V0).min() - 0.3, (h.V - h.V0).max() + 0.3)
            if i == 0:
                ax.set_title(rf"{h.name}, $C_1^{{\rm t}} = {h.C1:.1f}$ kPa", fontsize=7.6)
            if i == 1:
                ax.set_xlabel(r"$V - V_0^{\rm m}$ [mL]")
            if j == 0:
                ax.set_ylabel(("G: $C_1$ known\n" if fit == "G" else "M: geometry known\n") + "LV pressure [mmHg]")
    handles = [Line2D([], [], color=col[m], ls=dash[m], lw=1.3, label=name[m]) for m in MODELS] + \
              [Line2D([], [], color=MUTED, lw=0.8, alpha=0.45, label=r"forward: measured $V_0$, $V_w$, tensile $C_1$"),
               Line2D([], [], color=INK, marker="o", ls="", ms=3.6, label="measured")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=6.6, columnspacing=1.3, handlelength=2.4)
    fig.savefig(os.path.join(d, "fig_blocks_fits.pdf"))
    plt.close(fig)

    # --- recovered parameters and identifiability, four models -------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(6.5, 2.75), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1, 1.05]})
    x = np.arange(len(hearts))
    off = dict(zip(MODELS, [-0.27, -0.09, 0.09, 0.27]))
    for k, h in enumerate(hearts):
        ax[0].fill_between([k - 0.4, k + 0.4], h.Vwh / h.Vwn, 1.0, color=GRID, lw=0, zorder=0)
        ax[1].fill_between([k - 0.4, k + 0.4], 1 - h.C1sd / h.C1, 1 + h.C1sd / h.C1, color=GRID, lw=0, zorder=0)
        ax[1].plot(k, h.C1fe / h.C1, marker="*", color=MUTED, ms=6.5, ls="", zorder=3)
    for m in MODELS:
        G = [F[(h.name, m, "G")] for h in hearts]
        M = [F[(h.name, m, "M")] for h in hearts]
        style = dict(fmt=mk[m], color=col[m], mfc=col[m] if filled[m] else "white", mec=col[m], mew=1.0, ms=4.2, lw=1.0,
                     capsize=0, zorder=4)
        ax[0].errorbar(x + off[m], [g["Vw_ratio"] for g in G], yerr=[g["Vw_ratio"] * g["Vw_relse"] for g in G], **style)
        ax[1].errorbar(x + off[m], [q["C1_ratio"] for q in M], yerr=[q["C1_ratio"] * q["C1_relse"] for q in M], **style)
    for a_, t_ in [(ax[0], r"(a) G: wall fitted, $V_w/V_w^{\rm m}$"), (ax[1], r"(b) M: stiffness fitted, $C_1/C_1^{\rm t}$")]:
        a_.axhline(1.0, color=AXIS, lw=0.9, zorder=1)
        a_.set_xticks(x, [h.name for h in hearts], fontsize=6.6)
        a_.set_xlim(-0.5, len(hearts) - 0.5)
        a_.set_ylim(0, 1.12)
        a_.set_title(t_, fontsize=7.6)
        a_.grid(axis="x", visible=False)
    # (c) identifiability: misfit profile of fit G over the wall around each optimum, V0 re-fitted at every Vw
    a2 = ax[2]
    if prof:
        a2.axhline(1.1, color=AXIS, lw=0.9, zorder=1)
        a2.annotate("+10 %", (0.615, 1.12), fontsize=6.3, color=MUTED, va="bottom")
        for h in hearts:
            for m in MODELS:
                xx, e = prof_curve(prof, h.name, m, key="Vw_over_fit")
                a2.plot(xx, e / np.min(e), color=col[m], ls=dash[m], lw=1.0)
        a2.set_xscale("log")
        a2.set_xlim(0.6, 1.67)
        a2.set_ylim(0.9, 2.5)
        a2.set_xticks([0.6, 0.8, 1.0, 1.25, 1.6], ["0.6", "0.8", "1", "1.25", "1.6"])
        a2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a2.set_xlabel(r"$V_w/V_w^{\ast}$ (fitted wall $V_w^{\ast}$)")
        a2.set_ylabel(r"RMSE / min", labelpad=1)
        a2.set_title(r"(c) G: misfit profile around the optimum", fontsize=7.6)
    handles = [Line2D([], [], color=col[m], ls=dash[m], lw=1.0, marker=mk[m], mfc=col[m] if filled[m] else "white",
                      mec=col[m], ms=4.2, label=name[m]) for m in MODELS] + \
              [Patch(color=GRID, label="(a) half to whole septum, (b) tensile $\\pm$ sd"),
               Line2D([], [], marker="*", color=MUTED, ls="", ms=6.5, label="inverse FE (paper)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=6.5, columnspacing=1.2, handlelength=2.2)
    fig.savefig(os.path.join(d, "fig_blocks_recovery.pdf"))
    plt.close(fig)
    print(f"wrote {d}/fig_blocks_fits.pdf, fig_blocks_recovery.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="store_true", help="run the fits with svzerod (PR 267 build on PYTHONPATH)")
    ap.add_argument("--check", action="store_true", help="only the checks of the block runs and of the closed forms")
    ap.add_argument("--profile", action="store_true", help="misfit profile of fit G over Vw, with svzerod (after --run)")
    ap.add_argument("--crosscheck", action="store_true", help="only the closed-form fits against the block fits (scipy)")
    ap.add_argument("--tables", default=None)
    ap.add_argument("--figures", default=None)
    args = ap.parse_args()
    if args.run or args.check or args.profile:
        import svzerod
        if args.run or args.check:
            write_csv(CHECKS_CSV, [dict(check=k, value=v) for k, v in check(svzerod)], "checks of the block runs and the closed forms")
            check_closed()
        if args.run:
            run(svzerod)
        if args.profile:
            profile(svzerod)
    if args.crosscheck:
        crosscheck()
    if args.tables:
        write_tables(args.tables)
    if args.figures:
        write_figures(args.figures)


if __name__ == "__main__":
    main()
