#!/usr/bin/env python3
"""
The four reduced-order models of scripts/kolawole_blocks.py (thin and thick sphere, thin and thick cylinder) on
published passive P-V data of whole ventricles, with the inverse problems of the phantoms adapted to hearts whose
stiffness is unknown. The wall is the isotropic exponential law of the roadmap (the isotropic Holzapfel-Ogden term),
    W = a/(2b) [exp(b (I1 - 3)) - 1],   W1 = dW/dI1 = (a/2) exp(b (I1 - 3)),   a in kPa,
which is neo-Hookean with C1 = a/2 for b -> 0. This follows the plan "Published P-V data: analysis plan for paper 1".

Models (V0 = unloaded cavity volume, Vw = wall volume, v = V/V0; every model depends on V0 and Vw only):
  thin_sphere     P = 4 gamma_s W1(I1) (lam^-1 - lam^-7), lam = v^(1/3), I1 = 2 lam^2 + lam^-4,
                  gamma_s = (1 + Vw/V0)^(1/3) - 1. This is P = gamma S/lam of the ChamberSphere block for any W(I1).
  thick_sphere    the exact incompressible thick-walled sphere,
                  P = int_{lam_e}^{lam_i} 4 W1(2 l^2 + l^-4) (l^3 + 1)/l^5 dl, lam_i = v^(1/3),
                  lam_e = ((V + Vw)/(V0 + Vw))^(1/3); Gauss-Legendre with NQ points.
  thin_cylinder   closed thin-walled cylinder (membrane at the cavity radius, free length),
                  P = 2 gamma_c W1(I1) (1 - v^-2)/lam_z, lam_z^3 = (v + 1/v)/2, I1 = v/lam_z + lam_z^2 + 1/(v lam_z),
                  gamma_c = (1 + Vw/V0)^(1/2) - 1. lam_z minimizes I1 at fixed v and so holds for any W(I1).
  thick_cylinder  closed thick-walled cylinder of scripts/cylinder_0d.py (ThickCylinder: energy-minimizing axial
                  stretch), the reduced form of the ChamberCylinder block for an isotropic wall.
The chamber blocks of svZeroDSolver pull request 267 do not have the Holzapfel-Ogden term (their `exponential` law is
C0 exp(C1 (I1 - 3)^2)), so the fits use the closed forms. --check runs the closed forms against the ChamberSphere and
ChamberCylinder blocks with a law that both have, W = W1 (I1 - 3) + C0 exp(C1 (I1 - 3)^2), on a path that first
compresses the chamber below V0 and then inflates it. It also checks the b -> 0 limit against the neo-Hookean closed
forms of kolawole_blocks.py, the thin-wall limits and the quadrature.

Inverse problems (same solver as the phantoms: scipy least_squares, trust-region reflective, tolerances 1e-10, on the
logarithms of the parameters). Residuals are the pressure misfits at the measured volumes, divided by the effective
standard deviation s_i = sqrt(sigma_P^2 + (dP/dV)^2 sigma_V^2), so that volume errors on the steep part of a curve do
not dominate. Because P is linear in a at fixed b and geometry, every fit starts from a scan over b with the best a
for each b. Fits:
  M     a and b free; V0 and Vw from the paper (for the thin models the identified quantity is a gamma, not a).
  MV0   a, b and V0 free (the papers define V0 differently).
  MVw   a, b and Vw free (thick models only; the thin models see Vw only through a gamma).
The effective sigmas are held fixed within each solve and updated between solves (iteratively reweighted least
squares, Orear 1982); with the slope inside the objective the fit could lower chi^2 by steepening the curve. Free V0
stays within x1/2..x2 of the paper's value; free Vw within the range of the geometry table.
Reported: parameters, weighted chi^2, unweighted RMSE [mmHg], relative standard errors and correlations from the
Jacobian (residual variance chi^2/(n - p), as for the phantoms, and with the sigmas taken as known), and the singular
values of the Jacobian with the least identifiable direction. Profiles: each free parameter on a log grid with the
others re-fitted; the 10 % misfit band of the phantoms and the interval of Delta chi^2 = 3.84.

Inputs (one long table per kind, built by scripts/published_data.py; see data/published/README.md):
  data/published/pv_points.csv   dataset, curve, V_mL, P_mmHg, sigma_V_mL, sigma_P_mmHg, kind, source, branch
  data/published/geometry.csv    dataset, curve, V0_mL, Vw_mL, Vw_lo_mL, Vw_hi_mL, volume_ref, V0_source, Vw_source
Empty sigmas default to sigma_P = 0.5 mmHg and sigma_V = 0. volume_ref = relative: the paper gives the volumes as
changes from V0, so a fitted V0 moves the data with it (V = V0 + dV).
Positive control (--control): one curve per set; each model's own fit M, sampled at the measured volumes with the
stated noise (scaled by sqrt(max(1, chi2/dof)) of that fit), refitted 30 times in all three problems.

Usage:
  PYTHONPATH=<svZeroDSolver build>/python python3 scripts/published_fit.py --check   -> data/published/checks.csv
  python3 scripts/published_fit.py --control          positive control (parametric bootstrap) -> data/published/control.csv
  python3 scripts/published_fit.py --run [--pmax P]   fits of the published curves -> data/published/fits[_pmaxP].csv
  python3 scripts/published_fit.py --profile          profiles of the fits -> data/published/profiles.csv
  python3 scripts/published_fit.py --tables roadmap/tables --figures roadmap/figures   (numpy + matplotlib)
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
from cylinder_0d import ThickCylinder                                               # noqa: E402


class FastThickCylinder(ThickCylinder):
    """ThickCylinder with the axial stretch found by the Illinois method on dU/dlam (increasing in lam), bracketed
    between plane strain and the thin closed cylinder, instead of 64 bisections on [0.5, 2]; the same root to 1e-11
    (checked in --check)."""

    def lam_opt(self, V, lo=0.5, hi=2.0, tol=1e-11, maxit=100):
        v = np.atleast_1d(np.asarray(V, float))
        if self.phi >= 1:
            return np.ones(v.shape)

        def F(L):
            s, LL, I1 = self._state(v, L)
            return np.sum(self.wS * self.W1(I1) * (2 * LL - s / (LL * self.S) - self.S / (LL**3 * s)), axis=1)

        # narrow bracket between plane strain (1) and the thin closed cylinder, widened where it fails to bracket
        r = v / self.V0
        lt = np.cbrt((r + 1 / r) / 2)
        a, b = np.full(v.shape, 0.98), lt + 0.02
        fa, fb = F(a), F(b)
        bad = ~((fa < 0) & (fb > 0))
        if np.any(bad):
            a, b = np.where(bad, lo, a), np.where(bad, hi, b)
            fa, fb = F(a), F(b)
        side = np.zeros(v.shape, int)
        c_old = np.full(v.shape, np.inf)
        c = 0.5 * (a + b)
        for _ in range(maxit):
            c = np.where(fb != fa, (a * fb - b * fa) / (fb - fa), 0.5 * (a + b))
            c = np.where((c > a) & (c < b), c, 0.5 * (a + b))
            fc = F(c)
            left = fc < 0                                                    # root in (c, b)
            a, fa_new = np.where(left, c, a), np.where(left, fc, fa)
            b, fb_new = np.where(left, b, c), np.where(left, fb, fc)
            fb_new = np.where(left & (side == 1), 0.5 * fb_new, fb_new)      # same end twice: Illinois halving
            fa_new = np.where(~left & (side == -1), 0.5 * fa_new, fa_new)
            side = np.where(left, 1, -1)
            fa, fb = fa_new, fb_new
            if np.all((np.abs(c - c_old) < tol) | (b - a < tol)):
                break
            c_old = c
        return c


DATA = os.path.join(HERE, "..", "data", "published")
PA_MMHG = 133.322387415                                                             # Pa per mmHg
KPA = 1e3 / PA_MMHG                                                                 # mmHg per kPa
MODELS = ["thin_sphere", "thick_sphere", "thin_cylinder", "thick_cylinder"]
LABEL = {"thin_sphere": "thin sphere", "thick_sphere": "thick sphere", "thin_cylinder": "thin cylinder",
         "thick_cylinder": "thick cylinder"}
NQ = 48                                                                             # Gauss points of the thick sphere
SIGMA_P = 0.5                                                                       # default sigma_P [mmHg]
FITS = {"M": ["a", "b"], "MV0": ["a", "b", "V0"], "MVw": ["a", "b", "Vw"]}
BOUNDS = {"a": (1e-7, 1e3), "b": (1e-4, 200.0)}                                     # kPa, -
V0_SPAN, VW_SPAN = 2.0, 2.0                       # free V0 within x1/2..x2 of the paper; free Vw within its range or x1/2..x2
B_SCAN = np.geomspace(1e-3, 100.0, 26)
EXP_CAP = 600.0


# ----------------------------------------------------------------------------- material laws and models
def ho_W1(a, b):
    """dW/dI1 of the isotropic Holzapfel-Ogden term (neo-Hookean with C1 = a/2 for b = 0)."""
    if b == 0:
        return lambda I1: 0.5 * a + 0.0 * I1
    return lambda I1: 0.5 * a * np.exp(np.minimum(b * (I1 - 3.0), EXP_CAP))


def mre_W1(W1, C0, C1):
    """dW/dI1 of W = W1 (I1 - 3) + C0 exp(C1 (I1 - 3)^2), the mooney_rivlin_exponential law of svZeroDSolver (W2 = 0)."""
    return lambda I1: W1 + 2.0 * C0 * C1 * (I1 - 3.0) * np.exp(C1 * (I1 - 3.0) ** 2)


def wall_ratio(model, V0, Vw):
    """Thickness over inner radius of the sphere or cylinder with cavity V0 and wall Vw."""
    return (1 + Vw / V0) ** (1 / 3) - 1 if "sphere" in model else (1 + Vw / V0) ** 0.5 - 1


def pressure(model, V, V0, Vw, W1, nq=NQ):
    """Quasi-static pressure [mmHg] at the volumes V [mL] for a wall with dW/dI1 = W1(I1) [kPa]."""
    V = np.atleast_1d(np.asarray(V, float))
    v = V / V0
    if model == "thin_sphere":
        lam = np.cbrt(v)
        return 4 * wall_ratio(model, V0, Vw) * W1(2 * lam**2 + lam**-4) * (1 / lam - lam**-7) * KPA
    if model == "thick_sphere":
        li, le = np.cbrt(v), np.cbrt((V + Vw) / (V0 + Vw))
        x, w = np.polynomial.legendre.leggauss(nq)
        mid, half = 0.5 * (li + le), 0.5 * (li - le)
        lam = mid[:, None] + half[:, None] * x
        f = 4 * W1(2 * lam**2 + lam**-4) * (lam**3 + 1) / lam**5
        return half * np.sum(w * f, axis=1) * KPA
    if model == "thin_cylinder":
        lz = np.cbrt((v + 1 / v) / 2)
        I1 = v / lz + lz**2 + 1 / (v * lz)
        return 2 * wall_ratio(model, V0, Vw) * W1(I1) * (1 - v**-2) / lz * KPA
    if model == "thick_cylinder":
        cyl = FastThickCylinder(V0, Vw, law=(lambda I1: np.full_like(I1, np.nan), W1))
        return cyl.P(V) * KPA
    raise ValueError(model)


def P_ho(model, V, a, b, V0, Vw):
    return pressure(model, V, V0, Vw, ho_W1(a, b))


def dPdV(model, V, a, b, V0, Vw):
    return P_slope(model, V, a, b, V0, Vw)[1]


def P_slope(model, V, a, b, V0, Vw):
    """Pressure and its volume derivative (central differences) in one evaluation."""
    V = np.atleast_1d(np.asarray(V, float))
    h = 1e-5 * V0
    P3 = P_ho(model, np.concatenate([V, V + h, V - h]), a, b, V0, Vw)
    n = V.size
    return P3[:n], (P3[n:2 * n] - P3[2 * n:]) / (2 * h)


def volume_at(model, P_target, a, b, V0, Vw, vlo=0.2, vhi=6.0, n=4001):
    """Volumes [mL] at the pressures P_target [mmHg] (monotonic curve, dense table)."""
    Vg = V0 * np.geomspace(vlo, vhi, n)
    Pg = P_ho(model, Vg, a, b, V0, Vw)
    keep = np.concatenate([[True], np.diff(Pg) > 0]) & np.isfinite(Pg)
    return np.interp(P_target, Pg[keep], Vg[keep], left=np.nan, right=np.nan)


# ----------------------------------------------------------------------------- one curve, one model, one fit
class Fit:
    """Weighted inverse problem of one model on one curve; x = log of the free parameters."""

    def __init__(self, model, V, P, sV, sP, V0, Vw, free, V0_range=None, Vw_range=None, rel=False):
        self.model, self.free, self.rel = model, list(free), bool(rel)
        self.V, self.P = np.asarray(V, float), np.asarray(P, float)
        self.dV = self.V - float(V0)                     # volumes relative to the paper's V0 (rel: they move with V0)
        self.sV, self.sP = np.broadcast_to(np.asarray(sV, float), self.V.shape), np.broadcast_to(np.asarray(sP, float), self.V.shape)
        self.ref = dict(a=1.0, b=1.0, V0=float(V0), Vw=float(Vw))
        self.lo = dict(BOUNDS, V0=V0_range or (V0 / V0_SPAN, V0 * V0_SPAN), Vw=Vw_range or (Vw / VW_SPAN, Vw * VW_SPAN))
        self.s_fixed = None                                                  # effective sigmas held fixed (IRLS)
        self.nfev = 0

    def params(self, x, fixed=None):
        p = dict(self.ref, **(fixed or {}))
        for k, xi in zip(self.free, x):
            p[k] = math.exp(xi)
        return p

    def vols(self, p):
        """Data volumes for the parameters p: as measured, or V0 + dV for volumes given relative to V0."""
        return p["V0"] + self.dV if self.rel else self.V

    def sigma(self, p):
        if not np.any(self.sV > 0):
            return self.sP.copy()
        return np.sqrt(self.sP**2 + (dPdV(self.model, self.vols(p), p["a"], p["b"], p["V0"], p["Vw"]) * self.sV) ** 2)

    def model_P(self, p, V=None):
        return P_ho(self.model, self.vols(p) if V is None else V, p["a"], p["b"], p["V0"], p["Vw"])

    def residuals_p(self, p):
        """Weighted residuals; the effective sigmas are those of the current IRLS step (self.s_fixed), or of p."""
        self.nfev += 1
        s = self.s_fixed if self.s_fixed is not None else self.sigma(p)
        return (self.model_P(p) - self.P) / s

    def best_a(self, b, V0, Vw):
        """Weighted linear least squares for a at fixed b, V0, Vw (P is linear in a; weights at sigma_V = 0)."""
        F = P_ho(self.model, V0 + self.dV if self.rel else self.V, 1.0, b, V0, Vw)
        w = 1 / self.sP**2
        den = float(np.sum(w * F * F))
        return float(np.sum(w * F * self.P) / den) if den > 0 else float("nan")

    def start(self, fixed):
        """Scan over b with the best a; V0 and Vw at the paper's values (or the fixed ones)."""
        p0 = dict(self.ref, **fixed)
        best = None
        for b in B_SCAN:
            if "b" not in self.free:
                b = p0["b"]
            a = self.best_a(b, p0["V0"], p0["Vw"]) if "a" in self.free else p0["a"]
            if not (a > 0 and np.isfinite(a)):
                continue
            p = dict(p0, a=a, b=b)
            r = self.residuals_p(p)
            c = float(r @ r)
            if np.isfinite(c) and (best is None or c < best[0]):
                best = (c, p)
            if "b" not in self.free:
                break
        return best[1] if best is not None else dict(p0, a=1.0, b=1.0)

    def solve(self, fixed=None, p0=None, irls=12, sigma=None):
        """Least squares over the free parameters (log); `fixed` overrides parameters held fixed (profiles).
        Effective variance by iteratively reweighted least squares: the sigmas s_i = sqrt(sigma_P^2 + (dP/dV)^2
        sigma_V^2) are evaluated at the current estimate and held fixed in each solve (Orear), so that the fit cannot
        lower chi^2 by steepening the curve."""
        from scipy.optimize import least_squares
        fixed = fixed or {}
        self.s_fixed = None
        p0 = p0 or self.start(fixed)
        lb = np.array([math.log(self.lo[k][0]) for k in self.free])
        ub = np.array([math.log(self.lo[k][1]) for k in self.free])
        fun = lambda x: self.residuals_p(self.params(x, fixed))
        x = np.array([math.log(min(max(p0[k], self.lo[k][0] * 1.0001), self.lo[k][1] * 0.9999)) for k in self.free])
        p = dict(p0, **fixed)
        for it in range(irls if np.any(self.sV > 0) and sigma is None else 1):
            self.s_fixed = self.sigma(p) if sigma is None else sigma
            res = least_squares(fun, x, method="trf", diff_step=1e-6, ftol=1e-12, xtol=1e-12, gtol=1e-12,
                                bounds=(lb, ub), max_nfev=400)
            step = float(np.max(np.abs(res.x - x))) if x.size else 0.0
            x, p = res.x, self.params(res.x, fixed)
            if step < 1e-9:
                break
        self.irls_iters = it + 1
        r = fun(x)
        out = dict(p=p, chi2=float(r @ r), rmse=float(np.sqrt(np.mean((self.model_P(p) - self.P) ** 2))),
                   n=int(r.size), k=len(self.free), status=int(res.status), x=x, irls=self.irls_iters,
                   at_bound=[k for k, xi, l, u in zip(self.free, x, lb, ub) if xi - l < 1e-6 or u - xi < 1e-6])
        J = res.jac
        if J.size and np.all(np.isfinite(J)):
            JtJ = J.T @ J
            try:
                cov1 = np.linalg.inv(JtJ)
            except np.linalg.LinAlgError:
                cov1 = np.full(JtJ.shape, np.nan)
            s2 = out["chi2"] / max(r.size - len(self.free), 1)
            se1 = np.sqrt(np.abs(np.diag(cov1)))
            out["relse_known"] = dict(zip(self.free, se1))                    # sigmas taken as known
            out["relse"] = dict(zip(self.free, se1 * math.sqrt(s2)))         # residual variance chi2/(n - p)
            out["corr"] = cov1 / np.outer(se1, se1)
            U, S, Vt = np.linalg.svd(J, full_matrices=False)
            out["sv"], out["weak"] = S, dict(zip(self.free, Vt[-1] * np.sign(Vt[-1][np.argmax(np.abs(Vt[-1]))])))
            out["cond"] = float(S[0] / S[-1]) if S[-1] > 0 else float("inf")
        return out


def profile(fit, best, name, span=(0.25, 4.0), npts=41):
    """Profile of chi^2 and RMSE over one free parameter, the others re-fitted (warm start from the neighbour)."""
    others = [k for k in fit.free if k != name]
    sub = Fit(fit.model, fit.V, fit.P, fit.sV, fit.sP, fit.ref["V0"], fit.ref["Vw"], others, rel=fit.rel)
    sub.lo = fit.lo
    lo, hi = fit.lo[name]
    if name in ("V0", "Vw"):
        vals = np.geomspace(lo, hi, npts)
        vals = np.sort(np.append(vals, best["p"][name]))
    elif name == "b":                                  # absolute grid: b may sit at its lower bound
        vals = np.sort(np.append(np.geomspace(B_PROF[0], B_PROF[1], npts + 10), best["p"]["b"]))
    else:
        vals = best["p"][name] * np.geomspace(*span, npts)
        vals = vals[(vals >= lo) & (vals <= hi)]
    i0 = int(np.argmin(np.abs(np.log(vals / best["p"][name]))))
    s_best = fit.sigma(best["p"])                      # effective sigmas of the optimum, fixed along the profile
    sub.s_fixed = s_best
    rows = {}
    for order in (range(i0, len(vals)), range(i0, -1, -1)):
        p_prev = dict(best["p"])
        for i in order:
            fixed = {name: float(vals[i])}
            if not others:
                p = dict(best["p"], **fixed)
                sub.s_fixed = s_best
                r = sub.residuals_p(p)
                s = dict(p=p, chi2=float(r @ r), rmse=float(np.sqrt(np.mean((sub.model_P(p) - sub.P) ** 2))))
            else:
                s = sub.solve(fixed=fixed, p0=dict(p_prev, **fixed), sigma=s_best)
            p_prev = s["p"]
            rows[i] = dict(param=name, value=float(vals[i]), over_fit=float(vals[i] / best["p"][name]), chi2=s["chi2"],
                           rmse_mmHg=s["rmse"], **{f"{k}_prof": s["p"][k] for k in others})
    return [rows[i] for i in range(len(vals))]


def interval(rows, best, level, key="chi2", rel=False):
    """Range of the profiled parameter where the misfit stays below best + level (or best x (1 + level))."""
    x = np.array([r["value"] for r in rows])
    y = np.array([r[key] for r in rows])
    thr = best * (1 + level) if rel else best + level
    i0 = int(np.argmin(y))
    out = []
    for direction in (-1, 1):
        i = i0
        while 0 <= i + direction < len(x) and y[i + direction] <= thr:
            i += direction
        j = i + direction
        if 0 <= j < len(x):                                                  # log-linear interpolation to the crossing
            t = (thr - y[i]) / (y[j] - y[i])
            out.append(float(math.exp(math.log(x[i]) + t * (math.log(x[j]) - math.log(x[i])))))
        else:
            out.append(float("nan"))                                         # not bounded inside the grid
    return out


# ----------------------------------------------------------------------------- checks of the closed forms
def run_block_law(svzerod, model, V0, Vw, material, Vlo, Vhi, H=60.0):
    """Inflation branch of the ChamberSphere (thin_sphere) or ChamberCylinder (thick_cylinder) block with a given
    svZeroDSolver material, after compression to Vlo; the circuit and path of kolawole_blocks.py."""
    import kolawole_blocks as kb
    cfg = kb.config(model, V0, Vw, 1.0, H, Vlo, Vhi)
    cfg["chambers"][0]["material"] = material
    r = svzerod.simulate(cfg)
    t = r[r.name == "volume:ventricle"].time.values
    V = r[r.name == "volume:ventricle"].y.values * 1e6
    P = r[r.name == "pressure:inlet_valve:ventricle"].y.values / PA_MMHG
    up = t > kb.T_DOWN
    return V[up], P[up]


def check(svzerod=None):
    import kolawole_blocks as kb
    rows = []
    V0, Vw = 30.0, 90.0
    Vg = V0 * np.linspace(0.6, 2.5, 39)
    # 1. b -> 0: neo-Hookean closed forms of the phantom study with C1 = a/2
    for m in MODELS:
        Pn = kb.closed_form(m, Vg, V0, Vw, 0.5)
        Ph = P_ho(m, Vg, 1.0, 1e-9, V0, Vw)
        rows.append(dict(check="b->0 limit vs neo-Hookean closed form (C1 = a/2)", model=m,
                         value=float(np.max(np.abs(Ph - Pn)) / np.max(np.abs(Pn))), unit="max rel. difference"))
    # 2. thin-wall limit of the thick models
    for thin, thick in (("thin_sphere", "thick_sphere"), ("thin_cylinder", "thick_cylinder")):
        for ratio in (1e-2, 1e-3):
            Pt, Pk = P_ho(thin, Vg, 1.0, 5.0, V0, ratio * V0), P_ho(thick, Vg, 1.0, 5.0, V0, ratio * V0)
            rows.append(dict(check=f"thin-wall limit, Vw/V0 = {ratio:g}", model=f"{thin} vs {thick}",
                             value=float(np.max(np.abs(Pk - Pt)) / np.max(np.abs(Pk))), unit="max rel. difference"))
    # 3. quadrature of the thick sphere at large stretch and stiff exponent
    Vq = V0 * np.array([0.5, 2.0, 3.0])
    P48 = pressure("thick_sphere", Vq, V0, Vw, ho_W1(1.0, 20.0), nq=NQ)
    P192 = pressure("thick_sphere", Vq, V0, Vw, ho_W1(1.0, 20.0), nq=192)
    rows.append(dict(check="thick sphere quadrature, 48 vs 192 points, b = 20, v = 0.5..3", model="thick_sphere",
                     value=float(np.max(np.abs(P48 - P192) / np.abs(P192))), unit="max rel. difference"))
    # 4. thick cylinder: energy derivative = pressure for the exponential law
    cyl = ThickCylinder(V0, Vw, 1.0, 5.0)
    Ve = V0 * np.array([0.7, 1.5, 2.2])
    lam = cyl.lam_opt(Ve)
    h = 1e-6 * V0
    dU = (cyl.energy(Ve + h, lam) - cyl.energy(Ve - h, lam)) / (2 * h) * V0
    rows.append(dict(check="thick cylinder, P vs dU/dV, b = 5", model="thick_cylinder",
                     value=float(np.max(np.abs(cyl.P(Ve) - dU) / np.abs(cyl.P(Ve)))), unit="max rel. difference"))
    # 5. fast axial-stretch solver against the bisection of cylinder_0d.py
    Vf = V0 * np.linspace(0.5, 3.0, 26)
    for b in (0.0, 5.0, 20.0):
        law = (lambda I1: np.full_like(I1, np.nan), ho_W1(1.0, b))
        ref, fast = ThickCylinder(V0, Vw, law=law), FastThickCylinder(V0, Vw, law=law)
        rows.append(dict(check=f"thick cylinder, Illinois vs bisection axial stretch, b = {b:g}, v = 0.5..3",
                         model="thick_cylinder", value=float(np.max(np.abs(fast.lam_opt(Vf) - ref.lam_opt(Vf)))),
                         unit="max abs. difference in lam_z"))
    # 6. blocks of PR 267 with the shared law W1 (I1 - 3) + C0 exp(C1 (I1 - 3)^2), compression and inflation
    if svzerod is not None:
        law = dict(W1=1.0, C0=0.3, C1=2.0)                                             # kPa, kPa, -
        material = {"type": "mooney_rivlin_exponential", "W1": law["W1"] * 1e3, "W2": 0.0, "C0": law["C0"] * 1e3,
                    "C1": law["C1"], "C2": 0.0, "C3": 0.0}
        for m in ("thin_sphere", "thick_cylinder"):
            t0 = time.time()
            Vb, Pb = run_block_law(svzerod, m, V0, Vw, material, 0.6 * V0, 2.2 * V0)
            sel = (Vb > 0.62 * V0) & (Vb < 2.18 * V0)
            Pc = pressure(m, Vb[sel], V0, Vw, mre_W1(**law))
            d = float(np.max(np.abs(Pb[sel] - Pc)))
            rows.append(dict(check="block vs closed form, W1 (I1-3) + C0 exp(C1 (I1-3)^2), v = 0.62..2.18", model=m,
                             value=d, unit="max abs. difference [mmHg]",
                             note=f"P range {Pc.min():.1f}..{Pc.max():.1f} mmHg ({d / np.max(np.abs(Pc)):.1e} of max |P|), "
                                  f"{time.time() - t0:.0f} s"))
    return rows


# ----------------------------------------------------------------------------- data
def read_csv(fn):
    with open(fn, newline="") as f:
        rows = [r for r in csv.DictReader(f) if not any((v or "").startswith("#") for v in list(r.values())[:1])]
    return rows


def fnum(s, default=float("nan")):
    try:
        return float(s)
    except (TypeError, ValueError):
        return default


class Curve:
    def __init__(self, dataset, curve, V, P, sV, sP, geom):
        self.dataset, self.curve = dataset, curve
        o = np.argsort(V)
        self.V, self.P, self.sV, self.sP = V[o], P[o], sV[o], sP[o]
        self.V0, self.Vw = fnum(geom.get("V0_mL")), fnum(geom.get("Vw_mL"))
        self.Vw_lo, self.Vw_hi = fnum(geom.get("Vw_lo_mL")), fnum(geom.get("Vw_hi_mL"))
        self.rel = (geom.get("volume_ref") or "absolute").strip() == "relative"
        self.geom = geom

    @property
    def name(self):
        return f"{self.dataset}/{self.curve}"

    @property
    def Vw_range(self):
        ok = np.isfinite(self.Vw_lo) and np.isfinite(self.Vw_hi) and self.Vw_hi > self.Vw_lo
        return (self.Vw_lo, self.Vw_hi) if ok else None


def load_curves(data=None):
    data = data or DATA
    pts = read_csv(os.path.join(data, "pv_points.csv"))
    geo = {(g["dataset"], g["curve"]): g for g in read_csv(os.path.join(data, "geometry.csv"))}
    keys = []
    for r in pts:
        k = (r["dataset"], r["curve"])
        if k not in keys:
            keys.append(k)
    curves = []
    for k in keys:
        rr = [r for r in pts if (r["dataset"], r["curve"]) == k]
        g = geo.get(k) or geo.get((k[0], "*"))
        if g is None:
            print(f"no geometry for {k}, skipped", file=sys.stderr)
            continue
        V = np.array([fnum(r["V_mL"]) for r in rr])
        P = np.array([fnum(r["P_mmHg"]) for r in rr])
        sV = np.array([fnum(r.get("sigma_V_mL"), 0.0) for r in rr])
        sP = np.array([fnum(r.get("sigma_P_mmHg"), SIGMA_P) for r in rr])
        sV, sP = np.where(np.isfinite(sV), sV, 0.0), np.where(np.isfinite(sP) & (sP > 0), sP, SIGMA_P)
        curves.append(Curve(k[0], k[1], V, P, sV, sP, g))
    return curves


def write_csv(fn, rows):
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(fn, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.9g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"wrote {fn} ({len(rows)} rows)")


def fit_row(c, model, fitname, s, extra=None):
    p = s["p"]
    g = wall_ratio(model, p["V0"], p["Vw"])
    row = dict(dataset=c.dataset, curve=c.curve, model=model, fit=fitname, free=" ".join(FITS[fitname]), n=s["n"],
               a_kPa=p["a"], b=p["b"], a_gamma_kPa=p["a"] * g, V0_mL=p["V0"], Vw_mL=p["Vw"],
               V0_ratio=p["V0"] / c.V0, Vw_ratio=p["Vw"] / c.Vw, wall_ratio=g,
               chi2=s["chi2"], chi2_dof=s["chi2"] / max(s["n"] - s["k"], 1), rmse_mmHg=s["rmse"],
               status=s["status"], at_bound=" ".join(s["at_bound"]), cond_J=s.get("cond", float("nan")))
    for k in FITS[fitname]:
        row[f"{k}_relse"] = s.get("relse", {}).get(k, float("nan"))
        row[f"{k}_relse_known"] = s.get("relse_known", {}).get(k, float("nan"))
    fr = FITS[fitname]
    if "corr" in s:
        for i in range(len(fr)):
            for j in range(i + 1, len(fr)):
                row[f"corr_{fr[i]}_{fr[j]}"] = float(s["corr"][i, j])
        row["weak_direction"] = " ".join(f"{v:+.3f} log {k}" for k, v in s["weak"].items())
        row["sv_min_over_max"] = float(s["sv"][-1] / s["sv"][0])
    row.update(extra or {})
    return row


def variants(c, model):
    """Fits that apply to a curve and a model: MVw only for the thick models and only where Vw is uncertain."""
    out = ["M", "MV0"]
    uncertain = np.isfinite(c.Vw_lo) and np.isfinite(c.Vw_hi) and c.Vw_hi > c.Vw_lo
    if "thick" in model and uncertain:
        out.append("MVw")
    return out


def run(pmax=None, out=None, data=None):
    rows = []
    for c in load_curves(data):
        sel = np.ones(c.V.size, bool) if pmax is None else (c.P <= pmax)
        if pmax is not None and (c.name.startswith("klotz06/fig1_") or np.sum(sel) < 6):
            continue                                                         # too few points below pmax
        for model in MODELS:
            for fitname in variants(c, model):
                f = Fit(model, c.V[sel], c.P[sel], c.sV[sel], c.sP[sel], c.V0, c.Vw, FITS[fitname], Vw_range=c.Vw_range,
                        rel=c.rel)
                s = f.solve()
                rows.append(fit_row(c, model, fitname, s, dict(pmax_mmHg=pmax if pmax is not None else float(c.P.max()))))
                print(f"{c.name:28s} {model:15s} {fitname:4s} a={s['p']['a']:.4g} b={s['p']['b']:.4g} "
                      f"V0={s['p']['V0']:.4g} Vw={s['p']['Vw']:.4g} rmse={s['rmse']:.3f}", flush=True)
    write_csv(out or os.path.join(data or DATA, "fits.csv" if pmax is None else f"fits_pmax{pmax:g}.csv"), rows)
    return rows


PROFILED = {"M": ["a", "b"], "MV0": ["V0"], "MVw": ["Vw"]}   # parameters profiled in each fit
B_PROF = (0.01, 50.0)                                            # grid of the b profile
PROF_N = 21


def run_profiles(out=None, data=None, skip=("klotz06/fig1_",)):
    """Profiles of the parameters in PROFILED for every curve (except the Klotz Fig 1 hearts) and model."""
    rows = []
    for c in load_curves(data):
        if any(c.name.startswith(k) for k in skip):
            continue
        for model in MODELS:
            t0 = time.time()
            for fitname in variants(c, model):
                f = Fit(model, c.V, c.P, c.sV, c.sP, c.V0, c.Vw, FITS[fitname], Vw_range=c.Vw_range, rel=c.rel)
                best = f.solve()
                for name in PROFILED[fitname]:
                    for r in profile(f, best, name, npts=PROF_N):
                        rows.append(dict(dataset=c.dataset, curve=c.curve, model=model, fit=fitname,
                                         chi2_best=best["chi2"], rmse_best=best["rmse"], **r))
            print(f"profiles {c.name} {model}: {time.time() - t0:.0f} s", flush=True)
    write_csv(out or os.path.join(data or DATA, "profiles.csv"), rows)


# ----------------------------------------------------------------------------- positive control
# Parametric bootstrap on one representative curve per set: each model generates the curve from its own fit M at the
# measured volumes, noise with the curve's sigmas (scaled by sqrt(max(1, chi2/dof)) of that fit) is added, and the
# three fits are repeated. Recovery tells what each set can identify with its own sampling, range and noise.
CONTROL_CURVES = ["glantz75/dog4", "klotz06/fig4C", "klotz06/fig1_29", "nikolic88/dog08", "spotnitz66/mean",
                  "mcculloch89/mean", "maynewman94/unperfused"]
N_MC = 30


def control(out=None, n_mc=N_MC, seed=1, data=None):
    rng = np.random.default_rng(seed)
    F = {(r["dataset"], r["curve"], r["model"], r["fit"]): r for r in read_csv(os.path.join(data or DATA, "fits.csv"))}
    curves = {c.name: c for c in load_curves(data)}
    rows = []
    for name in CONTROL_CURVES:
        c = curves[name]
        for model in MODELS:
            t0 = time.time()
            fm = F[(c.dataset, c.curve, model, "M")]
            t = dict(a=fnum(fm["a_kPa"]), b=fnum(fm["b"]), V0=c.V0, Vw=c.Vw)
            scale = math.sqrt(max(1.0, fnum(fm["chi2_dof"])))
            P = P_ho(model, c.V, t["a"], t["b"], t["V0"], t["Vw"])
            for fitname in variants(c, model):
                free = FITS[fitname]
                kw = dict(Vw_range=c.Vw_range, rel=c.rel)
                s0 = Fit(model, c.V, P, c.sV, c.sP, c.V0, c.Vw, free, **kw).solve()
                exact = max(abs(s0["p"][k] / t[k] - 1) for k in free)
                est, ses, cover, nb = {k: [] for k in free}, {k: [] for k in free}, {k: [] for k in free}, {k: 0 for k in free}
                for _ in range(n_mc):
                    Pn = P + rng.normal(0, 1, P.size) * c.sP * scale
                    Vn = c.V + rng.normal(0, 1, P.size) * c.sV * scale
                    s = Fit(model, Vn, Pn, c.sV * scale, c.sP * scale, c.V0, c.Vw, free, **kw).solve()
                    for k in free:
                        e = math.log(s["p"][k] / t[k])
                        est[k].append(e)
                        se = s.get("relse_known", {}).get(k, float("nan"))
                        ses[k].append(se)
                        cover[k].append(int(abs(e) <= 1.96 * se))
                        nb[k] += int(k in s["at_bound"])
                row = dict(curve=name, dataset=c.dataset, model=model, fit=fitname, n=int(c.V.size), P_lo=float(c.P.min()),
                           P_hi=float(c.P.max()), a_true_kPa=t["a"], b_true=t["b"], V0_mL=c.V0, Vw_mL=c.Vw, noise_scale=scale,
                           noise_free_max_rel_err=exact, noise_free_chi2=s0["chi2"], n_mc=n_mc)
                for k in free:
                    e = np.array(est[k])
                    row[f"{k}_bias"] = float(math.exp(np.median(e)) - 1)
                    row[f"{k}_spread"] = float(np.std(e))                     # sd of the log estimate ~ relative error
                    row[f"{k}_se_reported"] = float(np.nanmedian(ses[k]))
                    row[f"{k}_coverage95"] = float(np.mean(cover[k]))
                    row[f"{k}_at_bound"] = nb[k] / n_mc
                rows.append(row)
            print(f"control {name:24s} {model:15s} {time.time() - t0:5.1f} s", flush=True)
    write_csv(out or os.path.join(data or DATA, "control.csv"), rows)
    return rows



# ----------------------------------------------------------------------------- Klotz curve: defaults and conversion
# The normalized EDPVR of Klotz et al. (2006), EDP = A_n V_n^B_n with V_n = (V - V0)/(V30 - V0), A_n = 28.2 mmHg,
# B_n = 2.79, at the canonical point V_m = 120 mL, P_m = 10 mmHg (V0 = 64.8, V30 = 144.8 mL), as in klotz_check.py.
# Each model is fitted (a, b, unweighted least squares in mmHg on 60 points) for a range of wall-volume ratios: the
# fits at Vw/V0 = 2 are default parameter sets for a human LV, and the ratios between the models at each Vw/V0 are
# the factors that convert parameters fitted with one model into another.
KLOTZ = dict(AN=28.2, BN=2.79, VM=120.0, PM=10.0)
CONV_X = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]


def klotz_curve(n=60):
    V0 = KLOTZ["VM"] * (0.6 - 0.006 * KLOTZ["PM"])
    V30 = V0 + (KLOTZ["VM"] - V0) / (KLOTZ["PM"] / KLOTZ["AN"]) ** (1 / KLOTZ["BN"])
    V = np.linspace(1.01 * V0, V30, n)
    return V0, V30, V, KLOTZ["AN"] * ((V - V0) / (V30 - V0)) ** KLOTZ["BN"]


def small_strain(model, x):
    """Chamber stiffness dP/dV at V0 in units of C1/V0 = a/(2 V0), for Vw/V0 = x (neo-Hookean limit of every model)."""
    return {"thin_sphere": 8 * ((1 + x) ** (1 / 3) - 1), "thick_sphere": 8 / 3 * x / (1 + x),
            "thin_cylinder": 4 * ((1 + x) ** 0.5 - 1), "thick_cylinder": 2 * x / (1 + x)}[model]


def conversion(out=None):
    from thick_sphere_0d import A_HO, B_HO
    V0, V30, V, P = klotz_curve()
    rows = []
    for x in CONV_X:
        fits = {}
        for m in MODELS:
            s = Fit(m, V, P, 0.0, 1.0, V0, x * V0, ["a", "b"]).solve()
            fits[m] = s
        for m in MODELS:
            s, r = fits[m], fits["thick_sphere"]
            row = dict(Vw_over_V0=x, model=m, a_kPa=s["p"]["a"], b=s["p"]["b"], rmse_mmHg=s["rmse"],
                       a_ratio=s["p"]["a"] / r["p"]["a"], b_ratio=s["p"]["b"] / r["p"]["b"],
                       k_small=small_strain(m, x), a_ratio_small=small_strain("thick_sphere", x) / small_strain(m, x),
                       a_relse=s["relse"]["a"], b_relse=s["relse"]["b"])
            if x == 2.0:
                Pl = P_ho(m, np.array([KLOTZ["VM"], V30]), A_HO, B_HO, V0, x * V0)
                row.update(P_Vm_tissue_mmHg=float(Pl[0]), P_V30_tissue_mmHg=float(Pl[1]), a_tissue_kPa=A_HO, b_tissue=B_HO)
            rows.append(row)
        print(f"Vw/V0 = {x:3.1f}: " + "  ".join(f"{m}: a={fits[m]['p']['a']:.3f} b={fits[m]['p']['b']:.2f} rmse={fits[m]['rmse']:.2f}"
                                             for m in MODELS), flush=True)
    write_csv(out or os.path.join(DATA, "conversion.csv"), rows)
    return rows


# ----------------------------------------------------------------------------- tables and figures
GROUPS = [  # (key, label, dataset, curve filter)
    ("glantz", "Glantz \\& Kernoff 1975, Fig 4", "glantz75", lambda c: True),
    ("klotz4", "Klotz et al.\\ 2006, Fig 4", "klotz06", lambda c: c.startswith("fig4")),
    ("klotz1", "Klotz et al.\\ 2006, Fig 1", "klotz06", lambda c: c.startswith("fig1_")),
    ("nikolic", "Nikoli\\'c et al.\\ 1988, Fig 5", "nikolic88", lambda c: True),
    ("spotnitz", "Spotnitz et al.\\ 1966, Table 1", "spotnitz66", lambda c: True),
    ("mcculloch", "McCulloch et al.\\ 1989, Fig 2", "mcculloch89", lambda c: True),
    ("maynewman", "May-Newman et al.\\ 1994, Fig 3", "maynewman94", lambda c: True),
]
GLABEL = {"glantz": "Glantz 1975", "klotz4": "Klotz 2006, Fig 4", "klotz1": "Klotz 2006, Fig 1", "nikolic": "Nikoli\u0107 1988",
          "spotnitz": "Spotnitz 1966", "mcculloch": "McCulloch 1989", "maynewman": "May-Newman 1994"}
SUF = {"thin_sphere": "ThinSph", "thick_sphere": "ThickSph", "thin_cylinder": "ThinCyl", "thick_cylinder": "ThickCyl"}


def load_results(data=None):
    data = data or DATA
    num = lambda r: {k: (fnum(v) if k not in ("dataset", "curve", "model", "fit", "free", "at_bound", "weak_direction", "param",
                                               "archetype", "note", "noise_free_weak", "V0_range", "Vw_range", "kind", "source",
                                               "branch", "check", "unit")
                         else v) for k, v in r.items()}
    F = {(r["dataset"], r["curve"], r["model"], r["fit"]): num(r) for r in read_csv(os.path.join(data, "fits.csv"))}
    PM = {}
    for p in (10, 20, 30):
        fn = os.path.join(data, f"fits_pmax{p}.csv")
        if os.path.exists(fn):
            PM[p] = {(r["dataset"], r["curve"], r["model"], r["fit"]): num(r) for r in read_csv(fn)}
    prof = [num(r) for r in read_csv(os.path.join(data, "profiles.csv"))] if os.path.exists(os.path.join(data, "profiles.csv")) else []
    ctrl = [num(r) for r in read_csv(os.path.join(data, "control.csv"))] if os.path.exists(os.path.join(data, "control.csv")) else []
    chk = read_csv(os.path.join(data, "checks.csv")) if os.path.exists(os.path.join(data, "checks.csv")) else []
    curves = load_curves(data)
    conv = [num(r) for r in read_csv(os.path.join(data, "conversion.csv"))] if os.path.exists(os.path.join(data, "conversion.csv")) else []
    return F, PM, prof, ctrl, chk, curves, conv


def group_curves(curves, key):
    g = next(x for x in GROUPS if x[0] == key)
    return [c for c in curves if c.dataset == g[2] and g[3](c.curve)]


def s2_of(F, ds, curve, model, fit):
    r = F[(ds, curve, model, fit)]
    return max(1.0, r["chi2_dof"])                     # profile scale: never below the stated sigmas


def prof_rows(prof, ds, curve, model, fit, param):
    rr = sorted([r for r in prof if r["dataset"] == ds and r["curve"] == curve and r["model"] == model and r["fit"] == fit
                 and r["param"] == param], key=lambda r: r["value"])
    return np.array([r["value"] for r in rr]), np.array([r["chi2"] for r in rr])


def prof_interval(x, y, thr):
    """Range of x where the profile stays below thr (log-linear interpolation; nan if open inside the grid)."""
    i0 = int(np.argmin(y))
    out = []
    for d in (-1, 1):
        i = i0
        while 0 <= i + d < len(x) and y[i + d] <= thr:
            i += d
        j = i + d
        if 0 <= j < len(x):
            t = (thr - y[i]) / (y[j] - y[i])
            out.append(float(math.exp(math.log(x[i]) + t * (math.log(x[j]) - math.log(x[i])))))
        else:
            out.append(float("nan"))
    return out


def rngf(vals, fmt="{:.2f}"):
    v = [x for x in vals if np.isfinite(x)]
    if not v:
        return "--"
    lo, hi = min(v), max(v)
    return fmt.format(lo) if fmt.format(lo) == fmt.format(hi) else f"\\ensuremath{{{fmt.format(lo)}\\text{{--}}{fmt.format(hi)}}}"


def medrng(vals, fmt="{:.2g}"):
    v = [x for x in vals if np.isfinite(x)]
    if len(v) == 1:
        return fmt.format(v[0])
    if len(v) > 8:
        q = np.percentile(v, [25, 50, 75])
        return f"{fmt.format(q[1])} ({fmt.format(q[0])}--{fmt.format(q[2])})"
    return rngf(v, fmt)


def sig(x, n=2):
    """Round to n significant digits for the text."""
    if not np.isfinite(x) or x == 0:
        return f"{x}"
    d = n - 1 - int(math.floor(math.log10(abs(x))))
    return f"{round(x, max(d, 0)):.{max(d, 0)}f}"


def write_tables(d, data=None):
    F, PM, prof, ctrl, chk, curves, conv = load_results(data)
    os.makedirs(d, exist_ok=True)
    hdr = "% generated by scripts/published_fit.py from data/published/*.csv -- do not edit\n"
    num = {}

    # --- data
    body = ""
    for key, lab, ds, flt in GROUPS:
        cs = group_curves(curves, key)
        npts = sum(c.V.size for c in cs)
        P = np.concatenate([c.P for c in cs])
        v = np.concatenate([c.V / c.V0 for c in cs])
        wr = [c.Vw / c.V0 for c in cs]
        src0 = {"glantz": "fit parameter", "klotz4": "measured", "klotz1": "measured", "nikolic": "0.285\\,mL/g LV",
                "spotnitz": "measured", "mcculloch": "cast", "maynewman": "table $+$ 6\\,mL"}[key]
        wtxt = {"klotz4": "2 (1--3)", "klotz1": "2 (1--3)", "mcculloch": "2.5 (2.5--3.4)", "maynewman": rngf(wr, "{:.1f}") + " ($\\pm 17\\,\\%$)"}
        sv = {"glantz": "0.17", "klotz4": "0.64--0.96", "klotz1": "0", "nikolic": "0.14", "spotnitz": "SE", "mcculloch": "SD/$\\sqrt{6}$",
              "maynewman": "SD/$\\sqrt{8}$"}[key]
        body += (f"{lab} & {len(cs)} ({npts}) & \\ensuremath{{{P.min():.0f}\\text{{ to }}{P.max():.0f}}} & "
                 f"{rngf([v.min(), v.max()], '{:.2f}')} & {src0} & {wtxt.get(key, rngf(wr, '{:.1f}'))} & {sv} \\\\\n")
    table = ("\\begin{tabular}{lcccccc}\n\\toprule\n"
             "data set & curves (points) & $P$ [mmHg] & $V/V_0$ & $V_0$ & $\\Vw/V_0$ & $\\sigma_V$ [mL] \\\\\n\\midrule\n"
             + body + "\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(d, "published_data.tex"), "w").write(hdr + table)
    num["NCurves"] = str(len(curves))
    num["NPoints"] = str(sum(c.V.size for c in curves))
    num["NKlotzOne"] = str(len(group_curves(curves, "klotz1")))

    # --- positive control (parametric bootstrap on one curve per set)
    body = ""
    clab = {"glantz75/dog4": "Glantz, dog 4", "klotz06/fig4C": "Klotz, Fig 4C", "klotz06/fig1_29": "Klotz, Fig 1 heart 29",
            "nikolic88/dog08": "Nikoli\\'c, dog 8", "spotnitz66/mean": "Spotnitz, mean", "mcculloch89/mean": "McCulloch, mean",
            "maynewman94/unperfused": "May-Newman, unperf."}
    for name in CONTROL_CURVES:
        rr = [r for r in ctrl if r["curve"] == name]
        if not rr:
            continue
        M_ = [r for r in rr if r["fit"] == "M"]
        V0_ = [r for r in rr if r["fit"] == "MV0"]
        Vw_ = [r for r in rr if r["fit"] == "MVw"]
        body += (f"{clab[name]} & {int(M_[0]['n'])} & "
                 f"{rngf([100 * r['a_spread'] for r in M_], '{:.0f}')} & {rngf([100 * r['b_spread'] for r in M_], '{:.0f}')} & "
                 f"{rngf([100 * r['b_coverage95'] for r in M_], '{:.0f}')} & "
                 f"{rngf([100 * r['b_spread'] for r in V0_], '{:.0f}')} & {rngf([100 * r['V0_spread'] for r in V0_], '{:.0f}')} & "
                 f"{rngf([100 * r['V0_at_bound'] for r in V0_], '{:.0f}')} & "
                 + (f"{rngf([100 * r['Vw_spread'] for r in Vw_], '{:.0f}')} & {rngf([100 * r['Vw_at_bound'] for r in Vw_], '{:.0f}')}"
                    if Vw_ else "-- & --") + " \\\\\n")
    table = ("\\begin{tabular}{lccccccccc}\n\\toprule\n"
             " & & \\multicolumn{3}{c}{M} & \\multicolumn{3}{c}{MV0} & \\multicolumn{2}{c}{MVw (thick)} \\\\\n"
             "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-10}\n"
             "curve & $N$ & $a$ & $b$ & cov. & $b$ & $V_0$ & bound & $\\Vw$ & bound \\\\\n\\midrule\n"
             + body + "\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(d, "published_control.tex"), "w").write(hdr + table)
    Mc = [r for r in ctrl if r["fit"] == "M"]
    num["CtrlNMC"] = str(int(Mc[0]["n_mc"]))
    num["CtrlExactMax"] = f"{max(r['noise_free_max_rel_err'] for r in ctrl):.0e}"
    bs = [r["b_spread"] for r in Mc if r["curve"] != "nikolic88/dog08"]
    num["CtrlBSpreadMin"], num["CtrlBSpreadMax"] = f"{100 * min(bs):.0f}", f"{100 * max(bs):.0f}"
    num["CtrlNikBSpread"] = rngf([100 * r["b_spread"] for r in Mc if r["curve"] == "nikolic88/dog08"], "{:.0f}")
    num["CtrlASpreadMin"], num["CtrlASpreadMax"] = f"{100 * min(r['a_spread'] for r in Mc):.0f}", f"{100 * max(r['a_spread'] for r in Mc):.0f}"
    cov = [r[f"{k}_coverage95"] for r in Mc for k in ("a", "b")]
    num["CtrlCovMin"], num["CtrlCovMed"] = f"{100 * min(cov):.0f}", f"{100 * np.median(cov):.0f}"
    V0c = [r for r in ctrl if r["fit"] == "MV0"]
    grp = {"abs": ("glantz75/dog4", "klotz06/fig4C", "klotz06/fig1_29", "spotnitz66/mean"), "nik": ("nikolic88/dog08",),
           "rel": ("mcculloch89/mean", "maynewman94/unperfused")}
    for k, names in grp.items():
        rr = [r for r in V0c if r["curve"] in names]
        num[f"CtrlVzeroSpread{k.capitalize()}"] = rngf([100 * r["V0_spread"] for r in rr], "{:.0f}")
        num[f"CtrlVzeroBound{k.capitalize()}"] = rngf([100 * r["V0_at_bound"] for r in rr], "{:.0f}")
        num[f"CtrlVzeroBSpread{k.capitalize()}"] = rngf([100 * r["b_spread"] for r in rr], "{:.0f}")
    Vwc = [r for r in ctrl if r["fit"] == "MVw"]
    if Vwc:
        num["CtrlVwSpread"] = rngf([100 * r["Vw_spread"] for r in Vwc], "{:.0f}")
        num["CtrlVwBound"] = rngf([100 * r["Vw_at_bound"] for r in Vwc], "{:.0f}")

    # --- fits (M), per group and model
    body = ""
    for key, lab, ds, flt in GROUPS:
        cs = group_curves(curves, key)
        row = f"{GLABEL[key]}"
        bs = {m: [F[(ds, c.curve, m, "M")]["b"] for c in cs] for m in MODELS}
        rm = {m: [F[(ds, c.curve, m, "M")]["rmse_mmHg"] for c in cs] for m in MODELS}
        for m in MODELS:
            vals = [x if x > 1e-3 else float("nan") for x in bs[m]]
            nb = sum(1 for x in bs[m] if x <= 1e-3)
            row += f" & {medrng(vals, '{:.2g}')}" + (f"$^{{{nb}}}$" if nb else "")
        for m in MODELS:
            row += f" & {medrng(rm[m], '{:.2f}')}"
        body += row + " \\\\\n"
    table = ("\\begin{tabular}{lcccccccc}\n\\toprule\n"
             " & \\multicolumn{4}{c}{exponent $b$} & \\multicolumn{4}{c}{RMSE [mmHg]} \\\\\n"
             "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n"
             "data set & thin sph. & thick sph. & thin cyl. & thick cyl. & thin sph. & thick sph. & thin cyl. & thick cyl. \\\\\n\\midrule\n"
             + body + "\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(d, "published_fits.tex"), "w").write(hdr + table)

    allc = [(c.dataset, c.curve) for c in curves]
    main_ = [k for k in allc if not k[1].startswith("fig1_")]
    k1 = [k for k in allc if k[1].startswith("fig1_")]
    for lab_, cs in (("", main_), ("KlotzOne", k1)):
        for m in ("thin_sphere", "thin_cylinder", "thick_cylinder"):
            rb = [F[k + (m, "M")]["b"] / F[k + ("thick_sphere", "M")]["b"] for k in cs
                  if F[k + (m, "M")]["b"] > 1e-3 and F[k + ("thick_sphere", "M")]["b"] > 1e-3]
            ra = [F[k + (m, "M")]["a_kPa"] / F[k + ("thick_sphere", "M")]["a_kPa"] for k in cs]
            num[f"BRatio{SUF[m]}{lab_}"] = f"{np.median(rb):.2f}"
            num[f"ARatio{SUF[m]}{lab_}"] = f"{np.median(ra):.2f}"
            if lab_ == "KlotzOne":
                num[f"BRatio{SUF[m]}KlotzOneRange"] = f"\\ensuremath{{{min(rb):.2f}\\text{{--}}{max(rb):.2f}}}"
        spread = [max(F[k + (m, "M")]["rmse_mmHg"] for m in MODELS) - min(F[k + (m, "M")]["rmse_mmHg"] for m in MODELS) for k in cs]
        num[f"RmseSpreadMed{lab_}"], num[f"RmseSpreadMax{lab_}"] = f"{np.median(spread):.2f}", f"{max(spread):.2f}"
        best = {m: sum(1 for k in cs if min(MODELS, key=lambda mm: F[k + (mm, "M")]["chi2"]) == m) for m in MODELS}
        if lab_ == "":
            num["BestThickCylNik"] = str(sum(1 for k in cs if k[0] == "nikolic88"
                                             and min(MODELS, key=lambda mm: F[k + (mm, "M")]["chi2"]) == "thick_cylinder"))
        for m in MODELS:
            num[f"Best{SUF[m]}{lab_}"] = str(best[m])
    for m in MODELS:
        b1 = [F[k + (m, "M")]["b"] for k in k1]
        num[f"KlotzOneB{SUF[m]}"] = f"{np.median(b1):.1f}"
        num[f"KlotzOneBlo{SUF[m]}"], num[f"KlotzOneBhi{SUF[m]}"] = f"{np.percentile(b1, 25):.1f}", f"{np.percentile(b1, 75):.1f}"
        V0s = np.array([F[k + (m, "M")]["V0_mL"] for k in k1])
        num[f"KlotzOneCorr{SUF[m]}"] = f"{np.corrcoef(np.log(b1), np.log(V0s))[0, 1]:.2f}"
        rm = [F[k + (m, "M")]["rmse_mmHg"] for k in k1]
        num[f"KlotzOneRmse{SUF[m]}"] = f"{np.median(rm):.2f}"
        num[f"NikBound{SUF[m]}"] = str(sum(1 for k in main_ if k[0] == "nikolic88" and F[k + (m, "M")]["b"] <= 1e-3))
    num["KlotzOneRmseMax"] = f"{max(F[k + (m, 'M')]['rmse_mmHg'] for k in k1 for m in MODELS):.2f}"
    # chi2/dof extremes of the M fits
    for key, ds, cv in (("GlantzFive", "glantz75", "dog5"), ("KlotzD", "klotz06", "fig4D")):
        num[f"Chi{key}"] = rngf([F[(ds, cv, m, "M")]["chi2_dof"] for m in MODELS], "{:.0f}")

    # --- identifiability
    body = ""
    for key, lab, ds, flt in GROUPS:
        if key == "klotz1":
            continue
        cs = group_curves(curves, key)
        hw, v0lo, v0b, vwr, vwb, dr = [], [], [], [], 0, []
        for c in cs:
            for m in MODELS:
                x, y = prof_rows(prof, ds, c.curve, m, "M", "b")
                if x.size:
                    lo, hi = prof_interval(x, y, y.min() + 3.84 * s2_of(F, ds, c.curve, m, "M"))
                    bb = F[(ds, c.curve, m, "M")]["b"]
                    hw.append(100 * 0.5 * (hi - lo) / bb if np.isfinite(lo) and np.isfinite(hi) and bb > 1e-3 else float("inf"))
                r = F[(ds, c.curve, m, "MV0")]
                v0lo.append(r["V0_ratio"])
                v0b.append("V0" in str(r["at_bound"]))
                if (ds, c.curve, m, "MVw") in F:
                    rw = F[(ds, c.curve, m, "MVw")]
                    vwr.append(rw["Vw_ratio"])
                    vwb += int("Vw" in str(rw["at_bound"]))
                    dr.append(F[(ds, c.curve, m, "M")]["rmse_mmHg"] - rw["rmse_mmHg"])
        fin = [h for h in hw if np.isfinite(h)]
        btxt = (rngf(fin, "{:.2g}") if fin else "--") + (f" ({len(hw) - len(fin)} open)" if len(fin) < len(hw) else "")
        body += (f"{GLABEL[key]} & {btxt} & {rngf(v0lo, '{:.2f}')} & {sum(v0b)}/{len(v0b)} & "
                 + (f"{rngf(vwr, '{:.2f}')} & {vwb}/{len(vwr)} & {rngf(dr, '{:.2f}')}" if vwr else "-- & -- & --") + " \\\\\n")
    table = ("\\begin{tabular}{lcccccc}\n\\toprule\n"
             " & M & \\multicolumn{2}{c}{MV0: $V_0$ free} & \\multicolumn{3}{c}{MVw: $\\Vw$ free (thick models)} \\\\\n"
             "\\cmidrule(lr){2-2}\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}\n"
             "data set & $b$: 95\\,\\% [$\\pm$\\%] & $V_0/V_0^{\\mathrm p}$ & at bound & $\\Vw/\\Vw^{\\mathrm p}$ & at bound & $\\Delta$RMSE \\\\\n\\midrule\n"
             + body + "\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(d, "published_ident.tex"), "w").write(hdr + table)

    # b profile widths where the curves reach 20 mmHg
    hw20 = []
    for c in curves:
        if c.name.startswith("klotz06/fig1_") or c.dataset == "nikolic88":
            continue
        for m in MODELS:
            x, y = prof_rows(prof, c.dataset, c.curve, m, "M", "b")
            lo, hi = prof_interval(x, y, y.min() + 3.84 * s2_of(F, c.dataset, c.curve, m, "M"))
            hw20.append(100 * 0.5 * (hi - lo) / F[(c.dataset, c.curve, m, "M")]["b"])
    num["BProfWidthMin"], num["BProfWidthMax"] = sig(min(hw20), 1), f"{max(hw20):.0f}"
    # MVw: changes
    dR, dB = [], []
    for k, r in F.items():
        if k[3] == "MVw":
            m0 = F[k[:3] + ("M",)]
            dR.append(m0["rmse_mmHg"] - r["rmse_mmHg"])
            dB.append(abs(r["b"] / m0["b"] - 1))
    num["VwDeltaRmseMax"], num["VwDeltaBMax"] = f"{max(dR):.2f}", f"{100 * max(dB):.0f}"
    nvw = sum(1 for k, r in F.items() if k[3] == "MVw")
    num["VwBound"] = str(sum(1 for k, r in F.items() if k[3] == 'MVw' and 'Vw' in str(r['at_bound'])))
    num["VwN"] = str(nvw)
    # MV0: bounds outside the curves with a measured unloaded point
    nv0 = [(k, r) for k, r in F.items() if k[3] == "MV0" and not k[1].startswith("fig1_")]
    num["VzeroBound"] = str(sum(1 for k, r in nv0 if 'V0' in str(r['at_bound'])))
    num["VzeroN"] = str(len(nv0))
    num["VzeroSpotnitz"] = rngf([F[("spotnitz66", "mean", m, "MV0")]["V0_ratio"] for m in MODELS], "{:.3f}")
    num["VzeroKlotzC"] = rngf([F[("klotz06", "fig4C", m, "MV0")]["V0_ratio"] for m in MODELS], "{:.2f}")
    nik = [(k, r) for k, r in nv0 if k[0] == "nikolic88"]
    num["VzeroNikBound"] = f"{sum(1 for k, r in nik if 'V0' in str(r['at_bound']))}"
    num["VzeroNikN"] = str(len(nik))
    num["VzeroNikEight"] = rngf([F[("nikolic88", "dog08", m, "MV0")]["V0_ratio"] for m in MODELS], "{:.2f}")
    mn = [(k, r) for k, r in nv0 if k[0] == "maynewman94"]
    num["VzeroMayNewmanBound"] = str(sum(1 for k, r in mn if 'V0' in str(r['at_bound'])))
    num["VzeroMayNewmanN"] = str(len(mn))
    num["NMain"] = str(len(main_))
    for key, ds, cvs in (("Glantz", "glantz75", ("dog2", "dog4", "dog5")), ("KlotzABC", "klotz06", ("fig4A", "fig4B", "fig4C")),
                         ("Spotnitz", "spotnitz66", ("mean",)), ("McCulloch", "mcculloch89", ("mean",)),
                         ("MayNewman", "maynewman94", ("unperfused", "perfused"))):
        num[f"BThickSph{key}"] = rngf([F[(ds, c, "thick_sphere", "M")]["b"] for c in cvs], "{:.1f}")
        num[f"AThickSph{key}"] = rngf([F[(ds, c, "thick_sphere", "M")]["a_kPa"] for c in cvs], "{:.2f}")
    num["VmaxMayNewman"] = rngf([c.V.max() / c.V0 for c in curves if c.dataset in ("spotnitz66", "maynewman94")], "{:.1f}")
    num["VzeroGlantz"] = rngf([F[("glantz75", c, m, "MV0")]["V0_ratio"] for c in ("dog2", "dog4", "dog5") for m in MODELS], "{:.2f}")
    # pressure range (Glantz, thick sphere)
    for dog in ("dog2", "dog4", "dog5"):
        bb = [PM[p][("glantz75", dog, "thick_sphere", "M")]["b"] for p in (10, 20, 30) if p in PM]
        bb.append(F[("glantz75", dog, "thick_sphere", "M")]["b"])
        w = {"2": "Two", "4": "Four", "5": "Five"}[dog[-1]]
        num[f"PrangeGlantz{w}Ten"], num[f"PrangeGlantz{w}Full"] = f"{bb[0]:.1f}", f"{bb[-1]:.1f}"
        num[f"PrangeGlantz{w}Se"] = f"{100 * F[('glantz75', dog, 'thick_sphere', 'M')]['b_relse']:.0f}"
    # checks
    for r in chk:
        if r["check"].startswith("b->0"):
            num["ChkBzero"] = f"{max(float(x['value']) for x in chk if x['check'].startswith('b->0')):.0e}"
        if r["check"].startswith("block") and r["model"] == "thin_sphere":
            num["ChkBlockSph"] = sig(float(r["value"]), 1)
            num["ChkBlockSphRel"] = r["note"].split("(")[1].split(" of")[0]
            lo_, hi_ = r["note"].split(" mmHg")[0].replace("P range ", "").split("..")
            num["ChkBlockRangeSph"] = f"\\ensuremath{{{lo_}\\text{{ to }}{hi_}}}"
        if r["check"].startswith("block") and r["model"] == "thick_cylinder":
            num["ChkBlockCyl"] = sig(float(r["value"]), 1)
            num["ChkBlockCylRel"] = r["note"].split("(")[1].split(" of")[0]
            lo_, hi_ = r["note"].split(" mmHg")[0].replace("P range ", "").split("..")
            num["ChkBlockRangeCyl"] = f"\\ensuremath{{{lo_}\\text{{ to }}{hi_}}}"
    num["ChkIllinois"] = f"{max(float(x['value']) for x in chk if 'Illinois' in x['check']):.0e}"
    num["ChkQuad"] = f"{max(float(x['value']) for x in chk if 'quadrature' in x['check']):.0e}"
    num["ChkEnergy"] = f"{max(float(x['value']) for x in chk if 'dU/dV' in x['check']):.0e}"
    thin = [x for x in chk if 'thin-wall limit' in x['check'] and '0.001' in x['check']]
    num["ChkThinWall"] = rngf([float(x['value']) for x in thin], "{:.1e}").replace("e-03", "")

    # --- Klotz curve: default parameter sets and conversion factors
    if conv:
        cv = {(r["Vw_over_V0"], r["model"]): r for r in conv}
        body = ""
        for m, lab in zip(MODELS, ["thin sphere", "thick sphere", "thin cylinder", "thick cylinder"]):
            r2, r1, r3 = cv[(2.0, m)], cv[(1.0, m)], cv[(3.0, m)]
            body += (f"{lab} & {r2['a_kPa']:.3f} & {r2['b']:.2f} & {r2['rmse_mmHg']:.2f} & "
                     f"{rngf([r1['b'], r3['b']], '{:.2f}')} & {r2['a_ratio']:.2f} & {r2['b_ratio']:.2f} & "
                     f"{r2['a_ratio_small']:.2f} & {r2['P_Vm_tissue_mmHg']:.1f} & {r2['P_V30_tissue_mmHg']:.1f} \\\\\n")
        table = ("\\begin{tabular}{lccccccccc}\n\\toprule\n"
                 " & \\multicolumn{3}{c}{$\\Vw/V_0 = 2$} & & \\multicolumn{3}{c}{relative to the thick sphere} & \\multicolumn{2}{c}{tissue term} \\\\\n"
                 "\\cmidrule(lr){2-4}\\cmidrule(lr){6-8}\\cmidrule(lr){9-10}\n"
                 "model & $a$ [kPa] & $b$ & RMSE & $b$, $\\Vw/V_0 = 1$--3 & $a$ & $b$ & $a$, small strain & $P(V_m)$ & $P(V_{30})$ \\\\\n\\midrule\n"
                 + body + "\\bottomrule\n\\end{tabular}\n")
        open(os.path.join(d, "published_klotz.tex"), "w").write(hdr + table)
        for m in MODELS:
            r2 = cv[(2.0, m)]
            num[f"KlotzA{SUF[m]}"], num[f"KlotzB{SUF[m]}"] = f"{r2['a_kPa']:.2f}", f"{r2['b']:.2f}"
            num[f"KlotzRmse{SUF[m]}"] = f"{r2['rmse_mmHg']:.2f}"
            num[f"KlotzPm{SUF[m]}"], num[f"KlotzPthirty{SUF[m]}"] = f"{r2['P_Vm_tissue_mmHg']:.1f}", f"{r2['P_V30_tissue_mmHg']:.1f}"
            if m != "thick_sphere":
                num[f"ConvB{SUF[m]}"], num[f"ConvA{SUF[m]}"] = f"{r2['b_ratio']:.2f}", f"{r2['a_ratio']:.2f}"
                num[f"ConvASmall{SUF[m]}"] = f"{r2['a_ratio_small']:.2f}"
        bt = [cv[(x, "thick_sphere")]["b"] for x in CONV_X]
        num["KlotzBThickSphLo"], num["KlotzBThickSphHi"] = f"{min(bt):.1f}", f"{max(bt):.1f}"
        num["KlotzXLo"], num["KlotzXHi"] = f"{min(CONV_X):g}", f"{max(CONV_X):g}"
        num["KlotzRmseMax"] = f"{max(r['rmse_mmHg'] for r in conv):.2f}"
        num["KlotzVzero"], num["KlotzVthirty"] = f"{klotz_curve()[0]:.1f}", f"{klotz_curve()[1]:.1f}"
        # empirical ratios of the published fits against the conversion at each curve's Vw/V0
        X = np.array(CONV_X)
        # all curves; the curves outside Klotz Fig 1 ("Main"); b where it is identified outside Nikolic ("BId"),
        # a for Nikolic, whose b is not identified ("Nik"), and a for the two sets that reach large volumes ("Big")
        dev = {"a": [], "b": [], "MainA": [], "MainB": [], "BId": [], "Nik": []}
        big, bigk = [], []
        indiv = {"a": [], "b": []}      # every curve whose b is determined, without the thin models beyond 3.5 V0
        for c in curves:
            r0 = F[(c.dataset, c.curve, "thick_sphere", "M")]
            x = r0["Vw_mL"] / r0["V0_mL"]
            main = not (c.dataset == "klotz06" and c.curve.startswith("fig1_"))
            for m in ("thin_sphere", "thin_cylinder", "thick_cylinder"):
                r = F[(c.dataset, c.curve, m, "M")]
                ca = np.interp(x, X, [cv[(xx, m)]["a_ratio"] for xx in CONV_X])
                cb = np.interp(x, X, [cv[(xx, m)]["b_ratio"] for xx in CONV_X])
                da = r["a_kPa"] / r0["a_kPa"] / ca - 1
                dev["a"].append(da)
                if r["b"] > 1e-3 and r0["b"] > 1e-3:
                    db = r["b"] / r0["b"] / cb - 1
                    dev["b"].append(db)
                    if main:
                        dev["MainB"].append(db)
                    if main and c.dataset != "nikolic88":
                        dev["BId"].append(db)
                if main:
                    dev["MainA"].append(da)
                if c.dataset == "nikolic88":
                    dev["Nik"].append(da)
                if c.dataset in ("spotnitz66", "maynewman94"):
                    big.append(da)
                    if m == "thick_cylinder":
                        bigk.append(abs(da))
                if c.dataset != "nikolic88":
                    if not (m.startswith("thin") and c.V.max() / c.V0 > 3.5):
                        indiv["a"].append(da)
                    if r["b"] > 1e-3 and r0["b"] > 1e-3:
                        indiv["b"].append(r["b"] / r0["b"] / cb - 1)
        pc = lambda v: f"{round(100 * v) + 0:.0f}"                             # no "-0"
        for k in ("a", "b", "MainA", "MainB"):
            q = np.percentile(dev[k], [25, 50, 75])
            K = k.upper() if len(k) == 1 else k
            num[f"ConvDev{K}Lo"], num[f"ConvDev{K}Med"], num[f"ConvDev{K}Hi"] = pc(q[0]), pc(q[1]), pc(q[2])
        for k in ("BId", "Nik"):
            num[f"ConvDev{k}Lo"], num[f"ConvDev{k}Hi"] = pc(min(dev[k])), pc(max(dev[k]))
        num["ConvDevBigLo"], num["ConvDevBigHi"] = pc(min(big)), pc(max(big))
        num["ConvDevBigThickCyl"] = pc(max(bigk))
        for k in ("a", "b"):
            num[f"ConvDevIndiv{k.upper()}Lo"], num[f"ConvDevIndiv{k.upper()}Hi"] = pc(min(indiv[k])), pc(max(indiv[k]))

    def tex(v):
        v = str(v)
        if "e-" in v or "e+" in v:
            m_, e_ = v.split("e")
            return f"\\ensuremath{{{m_} \\times 10^{{{int(e_)}}}}}"
        return v
    with open(os.path.join(d, "published_numbers.tex"), "w") as f:
        f.write(hdr)
        for k, v in num.items():
            f.write(f"\\newcommand{{\\numPub{k}}}{{{tex(v)}}}\n")
    print(f"wrote {d}/published_data.tex, published_control.tex, published_fits.tex, published_ident.tex, published_klotz.tex, published_numbers.tex")


def write_figures(d, data=None):
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    from matplotlib.lines import Line2D
    from thick_sphere_0d import _style, BLUE, ORANGE, INK, INK2, MUTED, AXIS, GRID
    _style(plt)
    os.makedirs(d, exist_ok=True)
    F, PM, prof, ctrl, chk, curves, conv = load_results(data)
    col = {"thin_sphere": BLUE, "thick_sphere": BLUE, "thin_cylinder": ORANGE, "thick_cylinder": ORANGE}
    mk = {"thin_sphere": "o", "thick_sphere": "o", "thin_cylinder": "s", "thick_cylinder": "s"}
    filled = {"thin_sphere": False, "thick_sphere": True, "thin_cylinder": False, "thick_cylinder": True}
    dash = {m: ((0, (3.2, 1.6)) if not filled[m] else "-") for m in MODELS}
    byname = {c.name: c for c in curves}

    # --- fits to one curve per set -----------------------------------------------------------------------------
    panels = [("glantz75/dog4", "(a) Glantz 1975, dog 4"), ("klotz06/fig4C", "(b) Klotz 2006, heart C"),
              ("nikolic88/dog08", "(c) Nikoli\u0107 1988, dog 8"), ("spotnitz66/mean", "(d) Spotnitz 1966, mean of 27"),
              ("mcculloch89/mean", "(e) McCulloch 1989, mean of 6"),
              ("maynewman94/unperfused", "(f) May-Newman 1994, mean of 8")]
    fig, axs = plt.subplots(2, 3, figsize=(6.5, 4.3), constrained_layout=True)
    for ax, (nm, title) in zip(axs.flat, panels):
        cs = [byname[nm]] + ([byname["maynewman94/perfused"]] if nm.startswith("maynewman") else [])
        txt = []
        for c in cs:
            Vlo = min(c.V.min(), c.V0) if c.P.min() >= 0 else c.V.min()
            Vg = np.linspace(Vlo, c.V.max() * 1.02, 200)
            for m in ("thick_cylinder", "thick_sphere", "thin_cylinder", "thin_sphere"):
                r = F[(c.dataset, c.curve, m, "M")]
                ax.plot(Vg, P_ho(m, Vg, r["a_kPa"], r["b"], r["V0_mL"], r["Vw_mL"]), color=col[m], ls=dash[m], lw=1.1, zorder=3)
            perf = c.curve == "perfused"
            mean_curve = c.curve in ("mean", "unperfused", "perfused")
            if mean_curve:
                ax.errorbar(c.V, c.P, xerr=c.sV * (math.sqrt(8) if c.dataset == "maynewman94" else math.sqrt(6) if c.dataset == "mcculloch89" else 1.0),
                            fmt="o", ms=3.4, color=INK, mfc="white" if perf else INK, lw=0.7, capsize=0, zorder=5)
            else:
                ax.plot(c.V, c.P, "o", ms=2.6, color=INK, zorder=5, alpha=0.85)
        for c in cs[:1]:
            txt = [f"{lab}: {F[(c.dataset, c.curve, m, 'M')]['b']:.2g}" for m, lab in
                   zip(MODELS, ["thin sph.", "thick sph.", "thin cyl.", "thick cyl."])]
        corner = (0.97, 0.04, "bottom", "right") if nm.startswith("nikolic") else (0.04, 0.96, "top", "left")
        ax.text(corner[0], corner[1], "$b$\n" + "\n".join(txt), transform=ax.transAxes, va=corner[2], ha=corner[3],
                fontsize=6.3, color=INK2, linespacing=1.2)
        ax.set_title(title, fontsize=7.6)
        ax.set_xlabel("$V$ [mL]")
        if ax in axs[:, 0]:
            ax.set_ylabel("LV pressure [mmHg]")
        top = max(c.P.max() for c in cs)
        bot = min(0.0, min(c.P.min() for c in cs))
        ax.set_ylim(bot - 0.06 * (top - bot), top + 0.12 * (top - bot))
    axs[1, 2].text(0.97, 0.05, "filled: unperfused\nopen: perfused at 110 mmHg", transform=axs[1, 2].transAxes, ha="right",
                   va="bottom", fontsize=6.2, color=INK2)
    axs[1, 0].text(0.97, 0.05, "bars: SE of the mean", transform=axs[1, 0].transAxes, ha="right", va="bottom", fontsize=6.2,
                   color=INK2)
    axs[1, 1].text(0.97, 0.05, "bars: SD", transform=axs[1, 1].transAxes, ha="right", va="bottom", fontsize=6.2, color=INK2)
    names_ = {"thin_sphere": "thin sphere", "thick_sphere": "thick sphere", "thin_cylinder": "thin cylinder",
              "thick_cylinder": "thick cylinder"}
    handles = [Line2D([], [], color=col[m], ls=dash[m], lw=1.1, label=names_[m]) for m in MODELS] + \
              [Line2D([], [], color=INK, marker="o", ls="", ms=3.4, label="published data")]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, fontsize=6.8, columnspacing=1.2, handlelength=2.4)
    fig.savefig(os.path.join(d, "fig_published_fits.pdf"))
    plt.close(fig)

    # --- parameters --------------------------------------------------------------------------------------------
    fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.55), constrained_layout=True, gridspec_kw={"width_ratios": [1.15, 1.15, 1]})
    order = ["glantz", "klotz4", "klotz1", "nikolic", "spotnitz", "mcculloch", "maynewman"]
    short = {"glantz": "Glantz", "klotz4": "Klotz 4", "klotz1": "Klotz 1", "nikolic": "Nikolić", "spotnitz": "Spotnitz",
             "mcculloch": "McCulloch", "maynewman": "May-Newman"}
    off = dict(zip(MODELS, [-0.27, -0.09, 0.09, 0.27]))
    sty = lambda m, ms=3.4: dict(marker=mk[m], color=col[m], mfc=col[m] if filled[m] else "white", ms=ms, ls="")
    ax = axs[0]
    for i_, key in enumerate(order):
        cs = group_curves(curves, key)
        for m in MODELS:
            b = np.array([F[(c.dataset, c.curve, m, "M")]["b"] for c in cs])
            if key == "klotz1":
                q = np.percentile(b, [25, 50, 75])
                ax.plot([i_ + off[m]] * 2, [q[0], q[2]], color=col[m], lw=1.0)
                ax.plot(i_ + off[m], q[1], **sty(m, 4.0))
            else:
                ax.plot(np.full(b.size, i_ + off[m]), np.where(b > 1e-3, b, 0.35), alpha=0.9, **sty(m))
    ax.axhline(0.35, color=AXIS, lw=0.6, ls=":")
    ax.text(3.0, 0.39, "at bound", fontsize=5.8, color=MUTED, ha="center", va="bottom")
    ax.set_yscale("log")
    ax.set_ylim(0.3, 12)
    ax.set_yticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks(range(len(order)), [short[k] for k in order], fontsize=6.2, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_ylabel("exponent $b$")
    ax.set_title("(a) exponent per curve (fit M)", fontsize=7.6)
    ax.grid(axis="x", visible=False)
    ax = axs[1]
    for i_, key in enumerate(order):
        cs = group_curves(curves, key)
        for m in ("thin_sphere", "thin_cylinder", "thick_cylinder"):
            rb = [F[(c.dataset, c.curve, m, "M")]["b"] / F[(c.dataset, c.curve, "thick_sphere", "M")]["b"] for c in cs
                  if F[(c.dataset, c.curve, m, "M")]["b"] > 1e-3 and F[(c.dataset, c.curve, "thick_sphere", "M")]["b"] > 1e-3]
            if not rb:
                continue
            if key == "klotz1":
                q = np.percentile(rb, [25, 50, 75])
                ax.plot([i_ + off[m]] * 2, [q[0], q[2]], color=col[m], lw=1.0)
                ax.plot(i_ + off[m], q[1], **sty(m, 4.0))
            else:
                ax.plot(np.full(len(rb), i_ + off[m]), rb, alpha=0.9, **sty(m))
    ax.axhline(1.0, color=BLUE, lw=0.9)
    ax.set_yscale("log")
    ax.set_ylim(0.35, 2.0)
    ax.set_yticks([0.4, 0.6, 0.8, 1.0, 1.25, 1.6], ["0.4", "0.6", "0.8", "1", "1.25", "1.6"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks(range(len(order)), [short[k] for k in order], fontsize=6.2, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_ylabel("$b$ / $b$ of the thick sphere")
    ax.set_title("(b) exponent relative to the thick sphere", fontsize=7.6)
    ax.grid(axis="x", visible=False)
    ax = axs[2]
    for nm, lab_ in (("glantz75/dog2", "Glantz 2"), ("glantz75/dog4", "Glantz 4"), ("glantz75/dog5", "Glantz 5"),
                     ("klotz06/fig4A", "Klotz A"), ("klotz06/fig4C", "Klotz C"), ("mcculloch89/mean", "McCulloch")):
        ds, cv = nm.split("/")
        for m in ("thin_sphere", "thick_sphere"):
            pts = [(p, PM[p][(ds, cv, m, "M")]["b"]) for p in (10, 20, 30) if p in PM and (ds, cv, m, "M") in PM[p]]
            pts.append((40.0 if ds == "glantz75" else 30.0, F[(ds, cv, m, "M")]["b"]))
            pts = sorted(dict(pts).items())
            x_, y_ = zip(*pts)
            ax.plot(x_, y_, color=col[m], ls=dash[m], lw=0.9, marker=mk[m], ms=3.0, mfc=col[m] if filled[m] else "white")
            if m == "thick_sphere":
                ax.annotate(lab_, (x_[-1], y_[-1]), xytext=(3, 0), textcoords="offset points", fontsize=5.8, color=INK2,
                            va="center")
    ax.set_xlim(7, 52)
    ax.set_xticks([10, 20, 30, 40])
    ax.set_xlabel("highest pressure fitted [mmHg]")
    ax.set_ylabel("exponent $b$")
    ax.set_title("(c) pressure range (fit M)", fontsize=7.6)
    handles = [Line2D([], [], color=col[m], ls=dash[m], lw=0.9, marker=mk[m], mfc=col[m] if filled[m] else "white", ms=4.0,
                      label=names_[m]) for m in MODELS]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=6.6, columnspacing=1.2, handlelength=2.2)
    fig.savefig(os.path.join(d, "fig_published_params.pdf"))
    plt.close(fig)

    # --- identifiability: 95 % profile intervals -----------------------------------------------------------------
    rows_ = [c for c in curves if not c.name.startswith("klotz06/fig1_")]
    ylab = {"glantz75": "Glantz", "klotz06": "Klotz", "nikolic88": "Nikolić", "spotnitz66": "Spotnitz",
            "mcculloch89": "McCulloch", "maynewman94": "May-Newman"}

    def rowlabel(c):
        cv = c.curve.replace("dog0", "dog ").replace("dog", "dog ").replace("  ", " ").replace("fig4", "heart ")
        return f"{ylab[c.dataset]}, {cv}"
    fig, axs = plt.subplots(1, 3, figsize=(6.5, 3.6), constrained_layout=True, sharey=True)
    yy = {c.name: -k for k, c in enumerate(rows_)}
    yoff = dict(zip(MODELS, [0.27, 0.09, -0.09, -0.27]))
    spec = [("M", "b", "(a) $b$, fit M: 95 % interval / fitted $b$", (0.25, 4.0)),
            ("MV0", "V0", "(b) $V_0$, fit MV0: $V_0/V_0^{\\mathrm{p}}$", (0.45, 2.2)),
            ("MVw", "Vw", "(c) $V_w$, fit MVw: $V_w/V_w^{\\mathrm{p}}$", (0.45, 1.7))]
    for ax, (fit, par, title, lim) in zip(axs, spec):
        for c in rows_:
            for m in MODELS:
                if (c.dataset, c.curve, m, fit) not in F:
                    continue
                r = F[(c.dataset, c.curve, m, fit)]
                x, y = prof_rows(prof, c.dataset, c.curve, m, fit, par)
                if not x.size:
                    continue
                lo, hi = prof_interval(x, y, y.min() + 3.84 * s2_of(F, c.dataset, c.curve, m, fit))
                ref = {"b": r["b"], "V0": c.V0, "Vw": c.Vw}[par]
                best = {"b": 1.0, "V0": r["V0_mL"] / c.V0, "Vw": r["Vw_mL"] / c.Vw}[par]
                if par == "b" and r["b"] <= 1e-3:
                    ref, best = 1.0, float("nan")
                y0 = yy[c.name] + yoff[m]
                L = lo / ref if np.isfinite(lo) else lim[0]
                H = hi / ref if np.isfinite(hi) else lim[1]
                if par == "b" and r["b"] <= 1e-3:
                    L, H = lim[0], lim[1]
                ax.plot([max(L, lim[0]), min(H, lim[1])], [y0, y0], color=col[m], lw=1.1, solid_capstyle="butt")
                if not np.isfinite(lo) or L < lim[0]:
                    ax.plot(lim[0], y0, marker="<", color=col[m], ms=2.6)
                if not np.isfinite(hi) or H > lim[1]:
                    ax.plot(lim[1], y0, marker=">", color=col[m], ms=2.6)
                if np.isfinite(best):
                    ax.plot(best, y0, marker=mk[m], color=col[m], mfc=col[m] if filled[m] else "white", ms=2.8, ls="")
        ax.axvline(1.0, color=AXIS, lw=0.8)
        ax.set_xscale("log")
        ax.set_xlim(*lim)
        ticks = [t for t in (0.25, 0.5, 0.7, 1.0, 1.4, 2.0, 4.0) if lim[0] <= t <= lim[1]]
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(title, fontsize=7.4)
        ax.grid(axis="y", visible=False)
        for k in range(1, len(rows_)):
            if rows_[k].dataset != rows_[k - 1].dataset:
                ax.axhline(-k + 0.5, color=GRID, lw=0.6)
    axs[0].set_yticks([yy[c.name] for c in rows_], [rowlabel(c) for c in rows_], fontsize=6.0)
    axs[0].set_ylim(-len(rows_) + 0.5, 0.5)
    handles = [Line2D([], [], color=col[m], lw=1.1, marker=mk[m], mfc=col[m] if filled[m] else "white", ms=3.4, label=names_[m])
               for m in MODELS]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=6.6, columnspacing=1.2, handlelength=2.2)
    fig.savefig(os.path.join(d, "fig_published_ident.pdf"))
    plt.close(fig)
    # --- conversion between the models ----------------------------------------------------------------------
    if conv:
        cv = {(r["Vw_over_V0"], r["model"]): r for r in conv}
        X = np.array(CONV_X)
        fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.7), constrained_layout=True)
        xs = np.geomspace(0.4, 10, 200)
        for ax, key in zip(axs, ("b_ratio", "a_ratio")):
            ax.axhline(1.0, color=BLUE, lw=1.1)
            for m in ("thin_sphere", "thin_cylinder", "thick_cylinder"):
                ax.plot(X, [cv[(x, m)][key] for x in X], color=col[m], ls=dash[m], lw=1.2, zorder=3)
                if key == "a_ratio":
                    ax.plot(xs, [small_strain("thick_sphere", x) / small_strain(m, x) for x in xs], color=col[m], ls=":",
                            lw=0.9, zorder=2)
                pts, k1 = [], []
                for c in curves:
                    r0, r = F[(c.dataset, c.curve, "thick_sphere", "M")], F[(c.dataset, c.curve, m, "M")]
                    if key == "b_ratio" and (r["b"] <= 1e-3 or r0["b"] <= 1e-3):
                        continue
                    val = r["b"] / r0["b"] if key == "b_ratio" else r["a_kPa"] / r0["a_kPa"]
                    (k1 if c.name.startswith("klotz06/fig1_") else pts).append((r0["Vw_mL"] / r0["V0_mL"], val))
                if pts:
                    x_, y_ = zip(*pts)
                    ax.plot(x_, y_, marker=mk[m], color=col[m], mfc=col[m] if filled[m] else "white", ms=3.4, ls="",
                            alpha=0.85, zorder=4)
                if k1:
                    q = np.percentile([v for _, v in k1], [25, 50, 75])
                    xk = 2.0 * {"thin_sphere": 0.94, "thin_cylinder": 1.0, "thick_cylinder": 1.06}[m]
                    ax.plot([xk, xk], [q[0], q[2]], color=col[m], lw=1.0, zorder=4)
                    ax.plot(xk, q[1], marker=mk[m], color=col[m], mfc=col[m] if filled[m] else "white", ms=4.2, ls="",
                            zorder=5)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(0.4, 10)
            ax.set_xticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_xlabel("wall volume ratio $V_w/V_0$")
        axs[0].set_ylim(0.5, 1.6)
        axs[0].set_yticks([0.6, 0.8, 1.0, 1.25, 1.5], ["0.6", "0.8", "1", "1.25", "1.5"])
        axs[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axs[0].set_ylabel("$b$ / $b$ of the thick sphere")
        axs[0].set_title("(a) exponent", fontsize=7.6)
        axs[1].set_ylim(0.15, 2.0)
        axs[1].set_yticks([0.2, 0.3, 0.5, 0.7, 1.0, 1.4, 2.0], ["0.2", "0.3", "0.5", "0.7", "1", "1.4", "2"])
        axs[1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axs[1].set_ylabel("$a$ / $a$ of the thick sphere")
        axs[1].set_title("(b) stiffness scale", fontsize=7.6)
        handles = [Line2D([], [], color=col[m], ls=dash[m], lw=1.2, marker=mk[m], mfc=col[m] if filled[m] else "white",
                          ms=3.6, label=names_[m]) for m in MODELS] + \
                  [Line2D([], [], color=INK2, ls=":", lw=0.9, label="small-strain stiffness ratio")]
        fig.legend(handles=handles, loc="outside lower center", ncol=5, fontsize=6.4, columnspacing=1.0, handlelength=2.2)
        fig.savefig(os.path.join(d, "fig_published_convert.pdf"))
        plt.close(fig)
    print(f"wrote {d}/fig_published_fits.pdf, fig_published_params.pdf, fig_published_ident.pdf, fig_published_convert.pdf")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--pmax", type=float, default=None)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--nmc", type=int, default=30)
    ap.add_argument("--data", default=None, help="folder with pv_points.csv and geometry.csv (default data/published)")
    ap.add_argument("--convert", action="store_true", help="four models on the Klotz curve over Vw/V0 -> conversion.csv")
    ap.add_argument("--tables", metavar="DIR")
    ap.add_argument("--figures", metavar="DIR")
    args = ap.parse_args()
    if args.check:
        try:
            import svzerod
        except ImportError:
            svzerod = None
            print("svzerod not importable: block checks skipped", file=sys.stderr)
        rows = check(svzerod)
        for r in rows:
            print(f"{r['check']:75s} {r['model']:32s} {r['value']:.3e} {r.get('note', '')}")
        write_csv(os.path.join(DATA, "checks.csv"), rows)
    if args.control:
        control(n_mc=args.nmc, data=args.data)
    if args.run:
        run(args.pmax, data=args.data)
    if args.profile:
        run_profiles(data=args.data)
    if args.convert:
        conversion()
    if args.tables:
        write_tables(args.tables, data=args.data)
    if args.figures:
        write_figures(args.figures, data=args.data)


if __name__ == "__main__":
    main()
