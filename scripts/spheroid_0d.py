#!/usr/bin/env python3
"""
Closure 4: thick-walled prolate spheroid (layered Rayleigh-Ritz, free base) with one correction
coefficient c.  Pure numpy; matplotlib for the figure only.

Geometry (lengths in cm, volumes in mL): the cavity is a half prolate spheroid with equatorial
radius R and polar semi-axis H, cut at its equator (the base plane z = 0, apex at z = -H); the
epicardium is the half spheroid with semi-axes R + T and H + T. The wall is the family of layers
s in [0, 1] with semi-axes r_s = R + sT, c_s = H + sT; layer s encloses V0 + nu_s. From the measured
V0, Vw and chamber length H: R = sqrt(3 V0 / (2 pi H)), T from Vw = 2/3 pi [(R+T)^2 (H+T) - R^2 H].

Kinematics: the point of layer s at the meridional angle phi (phi = 0 at the apex, pi/2 at the base),
(r_s sin phi, -c_s cos phi), moves to (alpha_s(phi) r_s sin phi, -beta_s c_s cos phi) with
    ln alpha_s(phi) = ln q_s [kappa + sum_k eps_k cos^(2k) phi],   q_s = (V + nu_s) / (V0 + nu_s),
    beta_s = q_s / <alpha_s^2>,   <f> = int f sin^3 phi dphi / int sin^3 phi dphi,
so that every layer keeps the wall volume between it and the cavity (incompressible wall). kappa is
the share of the volume change taken by the circumferential stretch of the base ring (with K = 0 of the
whole layer: 1/3 sphere, 1/2 plane-strain cylinder); the eps_k let that stretch vary along the meridian
(K = 0: every layer stays a spheroid).
Stretches: lam_theta = alpha, lam_m = |d x'/d phi| / |d x/d phi|, lam_n = 1/(lam_theta lam_m) (local
incompressibility; shear between layers neglected).  The base plane is a symmetry plane: the base
ring is free to move radially (no clamp), the shape functions are even in cos phi.  base="clamped" fixes the
base ring instead (ln alpha_s = ln q_s sum_k eps_k g_k(phi), no kappa, g_k polynomials of degree <= K in cos phi
that vanish at the base); this layered field cannot bend at a clamped edge and is kept only for the comparison
in scripts/spheroid_fits.py.
Energy:  U(V, theta) = int_wall W(I1) dV_ref,  W = a/(2b) [exp(b (I1 - 3)) - 1]  (neo-Hookean for b = 0),
         theta = (kappa, eps_1 ... eps_K),  theta*(V) = argmin U  (damped Newton, finite differences),
         P(V) = c dU/dV at fixed theta*  (envelope theorem).
Corrections (one at a time): the shape reserve delta, a shape mode in series with the spheroid that can take
up the volume D = delta V0 (rounding of non-circular cross-sections, septal shift) and locks as it is used up
(see shape_reserve; energy consistent, P(V0) = 0, small-strain stiffness k0/2 for kx = 1, the spheroid curve
shifted by D at high pressure); or a stiffness factor c (c and a enter only as the product c a).
Limits: H = R gives kappa* = 1/3, eps* = 0 and the exact thick sphere (closure 1); T -> 0 the membrane
spheroid; K = 2 is converged in the meridional basis (K = 3 changes P by < 0.5 %).

Usage:  python3 scripts/spheroid_0d.py [--tables DIR] [--figures DIR]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_XS, _WS = np.polynomial.legendre.leggauss(8)
_XP, _WP = np.polynomial.legendre.leggauss(64)
_S, _WSS = 0.5 * (_XS + 1), 0.5 * _WS                 # layers s in [0, 1]
_PHI, _WPH = 0.25 * np.pi * (_XP + 1), 0.25 * np.pi * _WP


def wall_thickness(R, H, Vw):
    """T of the two-spheroid geometry with wall volume Vw (bisection)."""
    lo, hi = 0.0, 50.0 * max(R, H)
    for _ in range(100):
        m = 0.5 * (lo + hi)
        if 2 / 3 * np.pi * ((R + m) ** 2 * (H + m) - R**2 * H) < Vw:
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi)


class ThickSpheroid:
    """Free-base thick-walled half prolate spheroid; P in kPa for V in mL when a is in kPa."""

    def __init__(self, V0, Vw, H, a, b, c=1.0, K=2, base="free", delta=0.0, kx=1.0):
        self.V0, self.Vw, self.H, self.a, self.b = float(V0), float(Vw), float(H), float(a), float(b)
        self.c, self.K, self.base = float(c), int(K), base
        self.delta, self.kx = float(delta), float(kx)                                # shape reserve D = delta V0
        self.p = self.K if base == "clamped" else 1 + self.K                       # number of shape parameters
        self.R = np.sqrt(3 * self.V0 / (2 * np.pi * self.H))
        self.T = wall_thickness(self.R, self.H, self.Vw)
        s, ph = _S[:, None], _PHI[None, :]
        r, cz = self.R + s * self.T, self.H + s * self.T
        self.dxr, self.dzr = r * np.cos(ph), cz * np.sin(ph)               # d/dphi of the reference meridian
        self.rsin = r * np.sin(ph)
        self.ref = np.sqrt(self.dxr**2 + self.dzr**2)
        jac = self.T * (cz * np.sin(ph) ** 2 + r * np.cos(ph) ** 2)
        self.dV = 2 * np.pi * r * np.sin(ph) * jac * _WSS[:, None] * _WPH[None, :]   # reference volume weights
        self.nu = 2 / 3 * np.pi * r[:, 0] ** 2 * cz[:, 0] - self.V0                   # wall volume inside layer s
        k = np.arange(1, self.K + 1)[:, None]
        if base == "clamped":     # polynomials in u = cos phi of degree <= K that vanish at the base ring (u = 0),
            u = np.cos(_PHI)      # as u T_{k-1}(2u - 1) (shifted Chebyshev) for a well-conditioned Newton iteration
            g, dg = [], []
            for kk in range(1, self.K + 1):
                ck = np.zeros(kk)
                ck[-1] = 1.0
                T = np.polynomial.chebyshev.chebval(2 * u - 1, ck)
                dT = 2 * np.polynomial.chebyshev.chebval(2 * u - 1, np.polynomial.chebyshev.chebder(ck))
                g.append(u * T)
                dg.append(-(T + u * dT) * np.sin(_PHI))
            self.g, self.dg = np.array(g).reshape(self.K, -1), np.array(dg).reshape(self.K, -1)
        else:                     # even in cos phi: the base plane is a symmetry plane
            self.g = np.cos(_PHI)[None, :] ** (2 * k)                                 # shape functions (K, nphi)
            self.dg = -2 * k * np.cos(_PHI)[None, :] ** (2 * k - 1) * np.sin(_PHI)[None, :]
        w = np.sin(_PHI) ** 3 * _WPH
        self.wv = w / w.sum()                                                         # enclosed-volume mean

    @classmethod
    def from_RHT(cls, R, H, T, a, b, c=1.0, K=2, base="free", delta=0.0, kx=1.0):
        V0 = 2 / 3 * np.pi * R**2 * H
        return cls(V0, 2 / 3 * np.pi * ((R + T) ** 2 * (H + T) - R**2 * H), H, a, b, c, K, base, delta, kx)

    def W(self, I1):
        if self.b < 1e-9:
            return 0.5 * self.a * (I1 - 3)
        return self.a / (2 * self.b) * np.expm1(self.b * (I1 - 3))

    def stretches(self, V, theta):
        """lam_theta, lam_m, lam_n on the (layer, phi) grid for each V; theta has shape (len(V), 1 + K)."""
        V, theta = np.atleast_1d(V).astype(float), np.atleast_2d(theta)
        q = (V[:, None] + self.nu[None, :]) / (self.V0 + self.nu[None, :])          # (m, ns)
        L = np.log(q)[:, :, None]
        eps = theta if self.base == "clamped" else theta[:, 1:]
        kap = np.zeros((V.size, 1, 1)) if self.base == "clamped" else theta[:, :1, None]
        G = eps @ self.g if self.K else np.zeros((V.size, _PHI.size))
        dG = eps @ self.dg if self.K else np.zeros((V.size, _PHI.size))
        al = np.exp(L * (kap + G[:, None, :]))                                      # (m, ns, nphi)
        be = q[:, :, None] / np.sum(self.wv * al**2, axis=2, keepdims=True)
        lm = np.sqrt((al * (self.dxr + self.rsin * L * dG[:, None, :])) ** 2 + (be * self.dzr) ** 2) / self.ref
        return al, lm, 1 / (al * lm)

    def energy(self, V, theta):
        lt, lm, ln = self.stretches(V, theta)
        return np.sum(self.W(lt**2 + lm**2 + ln**2) * self.dV, axis=(1, 2))

    def theta_opt(self, V, iters=60, h=1e-4):
        """Energy minimum over theta for every V at once: damped Newton with central differences."""
        V = np.atleast_1d(V).astype(float)
        m, p = V.size, self.p
        I = np.eye(p)
        th = np.zeros((m, p))
        th[:, 0] = 0.5 if self.base == "clamped" else 0.45
        E = self.energy(V, th)
        mu = np.full(m, 1e-4)
        for _ in range(iters):
            Ep = np.stack([self.energy(V, th + h * I[i]) for i in range(p)], axis=1)
            Em = np.stack([self.energy(V, th - h * I[i]) for i in range(p)], axis=1)
            g = (Ep - Em) / (2 * h)
            Hs = np.zeros((m, p, p))
            for i in range(p):
                Hs[:, i, i] = (Ep[:, i] - 2 * E + Em[:, i]) / h**2
                for j in range(i + 1, p):
                    Hs[:, i, j] = Hs[:, j, i] = (self.energy(V, th + h * (I[i] + I[j])) - self.energy(V, th + h * (I[i] - I[j]))
                                                 - self.energy(V, th - h * (I[i] - I[j])) + self.energy(V, th - h * (I[i] + I[j]))) / (4 * h * h)
            D = np.abs(np.einsum("mii->mi", Hs))
            D = D + 1e-12 * D.max(axis=1, keepdims=True) + 1e-300
            done = np.zeros(m, bool)
            step = np.zeros((m, p))
            for _ in range(30):                                 # Levenberg damping, accept on energy decrease
                st = -np.linalg.solve(Hs + (mu[:, None] * D)[:, :, None] * I[None], g[:, :, None])[:, :, 0]
                En = self.energy(V, th + st)
                acc = (En <= E) & ~done
                th[acc] += st[acc]
                E[acc] = En[acc]
                step[acc] = st[acc]
                mu[acc] = np.maximum(mu[acc] / 4, 1e-8)
                done |= acc
                mu[~done] *= 8
                if done.all():
                    break
            if np.max(np.abs(step)) < 1e-9:
                break
        return th

    def P_raw(self, V):
        """Pressure of the uncorrected (c = 1) model and the optimal theta."""
        V = np.atleast_1d(V).astype(float)
        Vs = np.maximum(V, self.V0 * (1 + 1e-7))               # theta is undetermined at V0 itself
        th = self.theta_opt(Vs)
        dv = 1e-6 * self.V0
        P = (self.energy(Vs + dv, th) - self.energy(Vs - dv, th)) / (2 * dv)
        return np.where(V > self.V0 * (1 + 2e-7), P, 0.0), th

    def k0(self):
        """Small-strain chamber stiffness dP/dV at V0 of the uncorrected model."""
        h = 1e-4
        return float(self.P_raw(np.array([self.V0 * (1 + h)]))[0][0] / (self.V0 * h))

    def P(self, V):
        """Pressure with the corrections: shape reserve delta (series shape mode, see shape_reserve) and factor c."""
        V = np.atleast_1d(V).astype(float)
        if self.delta <= 0:
            P, th = self.P_raw(V)
            return self.c * P, th
        # the bisection runs on a table of the uncorrected curve (x = ln(V/V0), interpolated in ln(P/x));
        # the pressure is then evaluated directly at the spheroid volume V - v
        xmax = np.log(max(V.max(), self.V0 * 1.001) / self.V0) * 1.01
        x = np.linspace(0.0, xmax, 241)[1:]
        f = np.log(self.P_raw(self.V0 * np.exp(x))[0] / x)
        table = lambda W: np.where(W > self.V0, np.log(np.maximum(W, self.V0) / self.V0)
                                   * np.exp(np.interp(np.log(np.maximum(W, self.V0) / self.V0), x, f)), 0.0)
        _, v = shape_reserve(table, V, self.V0, self.delta * self.V0, self.k0(), self.kx)
        P, th = self.P_raw(V - v)
        return self.c * np.where(V > self.V0 * (1 + 2e-7), P, 0.0), th


def shape_reserve(Pfun, V, V0, D, k0, kx=1.0, iters=60):
    """Shape reserve: the cavity volume change V - V0 is split into a change V - v of the spheroid and a shape
    mode v in [0, D) (rounding of the cross-sections, septal shift) with the energy U_x(v) = -kx k0 D^2
    [ln(1 - v/D) + v/D], i.e. U_x'(v) = kx k0 v / (1 - v/D): as compliant as kx times the spheroid at the start
    (k0 = its stiffness at V0), locked as v -> D.  Minimizing U_sph(V - v) + U_x(v) over v gives
        P = Pfun(V - v) = kx k0 v / (1 - v/D),
    and P = dU/dV (envelope theorem).  Vectorized bisection (the left side falls, the right side rises in v).
    Returns P and v."""
    V = np.atleast_1d(V).astype(float)
    dV = V - V0
    if D <= 0:
        return Pfun(V), np.zeros_like(V)
    lo, hi = np.zeros_like(V), np.clip(dV, 0.0, D * (1 - 1e-12))
    for _ in range(iters):
        m = 0.5 * (lo + hi)
        up = Pfun(V - m) > kx * k0 * m / (1 - m / D)
        lo, hi = np.where(up, m, lo), np.where(up, hi, m)
    v = 0.5 * (lo + hi)
    return np.where(dV > 0, Pfun(V - v), 0.0), v


# ----------------------------------------------------------------------------- checks
def kappa_golden(sp, V, lo=0.2, hi=0.6, iters=80):
    """Independent minimizer for K = 0: vectorized golden-section search over kappa."""
    g = (np.sqrt(5) - 1) / 2
    lo, hi = np.full(V.shape, lo), np.full(V.shape, hi)
    f = lambda k: sp.energy(V, k[:, None])
    c1, c2 = hi - g * (hi - lo), lo + g * (hi - lo)
    f1, f2 = f(c1), f(c2)
    for _ in range(iters):
        left = f1 < f2
        hi, lo = np.where(left, c2, hi), np.where(left, lo, c1)
        c1n, c2n = hi - g * (hi - lo), lo + g * (hi - lo)
        c1, c2 = np.where(left, c1n, c2), np.where(left, c1, c2n)
        f1n, f2n = f(c1), f(c2)
        f1, f2 = np.where(left, f1n, f2), np.where(left, f1, f2n)
    return 0.5 * (lo + hi)


def checks():
    from thick_sphere_0d import P_thick_sphere
    from cohort_reanalysis import membrane_spheroid
    out = {}
    # 1. hemisphere = exact thick sphere, cohort material and neo-Hookean wall, K = 0 and K = 2
    errs, terr = [], []
    for a, b in [(1.472, 33.39), (81.8, 0.0)]:
        for K in [0, 2]:
            sp = ThickSpheroid.from_RHT(2.64, 2.64, 0.53, a, b, K=K)
            V = sp.V0 * np.array([1.05, 1.2, 1.4])
            P, th = sp.P_raw(V)
            Pe = P_thick_sphere(V, sp.V0, sp.Vw, a, max(b, 1e-9), npts=32)
            errs.append(np.max(np.abs(P / Pe - 1)))
            terr.append(np.max(np.abs(th - np.r_[1 / 3, np.zeros(K)])))
    out["sphere_err"], out["sphere_theta"] = max(errs), max(terr)
    print(f"hemisphere (H = R), K = 0 and 2: max |P/P_exact - 1| = {out['sphere_err']:.1e}, max |theta - (1/3, 0, 0)| = {out['sphere_theta']:.1e}")
    # 2. Newton minimizer against an independent golden-section search (K = 0, cohort-like geometry)
    H3 = 3 ** (2 / 3) * (3 * 100 / (2 * np.pi)) ** (1 / 3)              # H/R = 3 at V0 = 100 mL
    sp = ThickSpheroid(100.0, 50.0, H3, 1.472, 33.39, K=0)
    V = 100.0 * np.array([1.05, 1.2, 1.4])
    kg = kappa_golden(sp, V)
    dv = 1e-6 * sp.V0
    Pg = (sp.energy(V + dv, kg[:, None]) - sp.energy(V - dv, kg[:, None])) / (2 * dv)
    out["newton_err"] = float(np.max(np.abs(sp.P_raw(V)[0] / Pg - 1)))
    print(f"Newton vs golden-section minimizer (K = 0): max |dP/P| = {out['newton_err']:.1e}")
    # 3. thin-wall limit (K = 0) = membrane spheroid of cohort_reanalysis.py (a separate implementation that
    #    minimizes over the shape directly) with the thickness profile of the two-spheroid wall,
    #    t/T = (H sin^2 phi + R cos^2 phi) / sqrt(R^2 cos^2 phi + H^2 sin^2 phi)
    R, H = 2.0, 6.0
    tprof = lambda ph: (H * np.sin(ph) ** 2 + R * np.cos(ph) ** 2) / np.sqrt((R * np.cos(ph)) ** 2 + (H * np.sin(ph)) ** 2)
    vr = np.array([1.1, 1.3])
    out["membrane_err"] = {}
    for T in [1e-2, 1e-3, 1e-4]:
        sp = ThickSpheroid.from_RHT(R, H, T, 1.472, 33.39, K=0)
        P, _ = sp.P_raw(vr * sp.V0)
        res, V0m, Vwm = membrane_spheroid(R, H, T, 1.472, 33.39, vr, tprof=tprof)
        out["membrane_err"][T] = float(np.max(np.abs(P / res[:, 0] - 1)))
    print("thin-wall limit (K = 0), H/R = 3: max |P/P_membrane - 1| = "
          + ", ".join(f"{e:.1e} (T/R = {T / R:g})" for T, e in out["membrane_err"].items()) + "  (first order in T/R)")
    # 4. convergence in the meridional basis: H/R = 3, Vw/V0 = 0.5, cohort material and neo-Hookean
    vr = np.array([1.05, 1.2, 1.4])
    conv = {}
    for a, b in [(1.472, 33.39), (81.8, 0.0)]:
        P = {K: ThickSpheroid(100.0, 50.0, H3, a, b, K=K).P_raw(100.0 * vr)[0] for K in [0, 1, 2, 3, 4]}
        conv[b] = {K: P[K] / P[4] for K in P}
    out["conv"], out["conv_vr"] = conv, vr
    print("meridional basis, P_K / P_4 at V/V0 = " + ", ".join(f"{v:g}" for v in vr) + " (H/R = 3, Vw/V0 = 0.5):")
    for b in conv:
        print(f"  b = {b:5.2f}: " + "; ".join(f"K={K}: " + ", ".join(f"{x:.3f}" for x in conv[b][K]) for K in conv[b]))
    # 5. small-strain stiffness relative to the sphere of the same V0 and Vw (linear wall), K = 0 and K = 2
    HR = np.array([1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0, 20.0])
    fac = {}
    for K in [0, 2]:
        for key, vw in [("thin", 1e-3), ("0.5", 0.5), ("1.7", 1.7)]:
            f = []
            for hr in HR:
                sp = ThickSpheroid(100.0, vw * 100.0, (3 * 100 / (2 * np.pi)) ** (1 / 3) * hr ** (2 / 3), 2.0, 0.0, K=K)
                f.append(sp.P_raw(np.array([100.1]))[0][0] / P_thick_sphere(np.array([100.1]), 100.0, vw * 100.0, 2.0, 1e-9)[0])
            fac[(K, key)] = np.array(f)
    out["HR"], out["fac"] = HR, fac
    print("small-strain stiffness / sphere, H/R = " + ", ".join(f"{h:g}" for h in HR))
    for key in fac:
        print(f"  K = {key[0]}, Vw/V0 = {key[1]:4s}: " + ", ".join(f"{x:.3f}" for x in fac[key]))
    # 6. stiffness of the spheroid shape (K = 0) relative to the free meridian (K = 2) along an inflation, and
    #    the deformed endocardial meridian, H/R = 3, Vw/V0 = 0.5
    ratio = {}
    vr = np.linspace(1.002, 1.6, 45)
    for b in [0.0, 8.0, 33.39]:
        a = 81.8 if b == 0 else 1.472
        P0 = ThickSpheroid(100.0, 50.0, H3, a, b, K=0).P_raw(100.0 * vr)[0]
        P2 = ThickSpheroid(100.0, 50.0, H3, a, b, K=2).P_raw(100.0 * vr)[0]
        ratio[b] = P0 / P2
    out["ratio_vr"], out["ratio"] = vr, ratio
    print("P(K = 0) / P(K = 2) at V/V0 = 1.2, 1.4, 1.6: " + "; ".join(
        f"b = {b:g}: " + ", ".join(f"{np.interp(v, vr, ratio[b]):.2f}" for v in [1.2, 1.4, 1.6]) for b in ratio))
    shapes = {}
    for K in [0, 2]:
        sp = ThickSpheroid(100.0, 50.0, H3, 1.472, 33.39, K=K)
        th = sp.P_raw(np.array([140.0]))[1]
        lt, lm, ln = sp.stretches(np.array([140.0]), th)
        shapes[K] = (-np.cos(_PHI), lt[0, 0], lm[0, 0], th[0])            # inner Gauss layer, z/H of the reference
    out["shapes"] = shapes
    print(f"theta at V = 1.4 V0, b = 33.39: K = 0 {np.round(shapes[0][3], 3)}, K = 2 {np.round(shapes[2][3], 3)}; inner-layer "
          f"lam_theta apex/base K = 0 {shapes[0][1][0]:.3f}/{shapes[0][1][-1]:.3f}, K = 2 {shapes[2][1][0]:.3f}/{shapes[2][1][-1]:.3f}")
    # 7. shape reserve: energy consistency (P = dU/dV with U = U_sph(V - v) + U_x(v)), stiffness k0/2 at V0, and the
    #    spheroid curve shifted by D at high pressure; neo-Hookean (phantom-like) and exponential (cohort-like) walls
    rr = {}
    for key, (a, b, V0, Vw, H, dl, vr) in {"nh": (2.0, 0.0, 68.5, 118.0, 7.92, 0.02, [1.002, 1.01, 1.05, 1.12]),
                                            "exp": (1.472, 33.39, 100.0, 50.0, 6.6, 0.03, [1.002, 1.05, 1.2, 1.35])}.items():
        sp0, spd = ThickSpheroid(V0, Vw, H, a, b), ThickSpheroid(V0, Vw, H, a, b, delta=dl)
        V = V0 * np.array(vr)
        P = spd.P(V)[0]
        k0, D = spd.k0(), dl * V0
        x = np.linspace(0.0, np.log(vr[-1] * 1.02), 400)[1:]
        tab = lambda W, x=x, Pg=sp0.P_raw(V0 * np.exp(x))[0]: np.interp(W, np.r_[V0, V0 * np.exp(x)], np.r_[0.0, Pg])

        def U(Vv, tab=tab, k0=k0, D=D, sp0=sp0, V0=V0):
            _, v = shape_reserve(tab, Vv, V0, D, k0)
            return sp0.energy(Vv - v, sp0.theta_opt(Vv - v)) - k0 * D**2 * (np.log(1 - v / D) + v / D)
        h = 1e-4 * V0
        rr[key] = dict(energy=float(np.max(np.abs((U(V + h) - U(V - h)) / (2 * h) / P - 1))), small=float(P[0] / sp0.P_raw(V[:1])[0][0]),
                       shift=float(P[-1] / sp0.P_raw(V[-1:] - D)[0][0]), zero=float(np.max(np.abs(ThickSpheroid(V0, Vw, H, a, b, delta=0.0).P(V)[0] / sp0.P_raw(V)[0] - 1))))
        print(f"shape reserve ({key}, delta = {dl}): |dU/dV / P - 1| <= {rr[key]['energy']:.1e}; P/P_sph at {vr[0]} V0 = {rr[key]['small']:.3f} "
              f"(1/2 at V0); P(V)/P_sph(V - D) at {vr[-1]} V0 = {rr[key]['shift']:.3f}; delta = 0 reproduces closure 4 to {rr[key]['zero']:.0e}")
    out["reserve"] = rr
    return out


def write_tables(d, out):
    os.makedirs(d, exist_ok=True)
    HR, fac = out["HR"], out["fac"]
    with open(os.path.join(d, "spheroid_model.tex"), "w") as f:
        f.write("% generated by scripts/spheroid_0d.py -- do not edit\n")
        f.write("\\begin{tabular}{ll" + "c" * len(HR) + "}\n\\toprule\n & $H/R$ & " + " & ".join(f"{h:g}" for h in HR) + " \\\\\n\\midrule\n")
        for K, lab in [(0, "spheroid layers ($K = 0$)"), (2, "free meridian ($K = 2$)")]:
            for i, (key, vl) in enumerate([("thin", "thin wall"), ("0.5", "$\\Vw/V_0 = 0.5$"), ("1.7", "$\\Vw/V_0 = 1.7$")]):
                f.write((lab if i == 0 else "") + " & " + vl + " & " + " & ".join(f"{x:.3f}" for x in fac[(K, key)]) + " \\\\\n")
            if K == 0:
                f.write("\\midrule\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    conv, vr = out["conv"], out["conv_vr"]
    with open(os.path.join(d, "spheroid_basis.tex"), "w") as f:
        f.write("% generated by scripts/spheroid_0d.py -- do not edit\n")
        f.write("\\begin{tabular}{l" + "c" * (2 * len(vr)) + "}\n\\toprule\n")
        f.write(" & \\multicolumn{%d}{c}{$b = 33.39$} & \\multicolumn{%d}{c}{neo-Hookean ($b = 0$)} \\\\\n" % (len(vr), len(vr)))
        f.write("\\cmidrule(lr){2-%d}\\cmidrule(lr){%d-%d}\n" % (1 + len(vr), 2 + len(vr), 1 + 2 * len(vr)))
        f.write("$V/V_0$ & " + " & ".join(f"{v:g}" for v in vr) + " & " + " & ".join(f"{v:g}" for v in vr) + " \\\\\n\\midrule\n")
        for K in [0, 1, 2, 3]:
            f.write(f"$K = {K}$ & " + " & ".join(f"{x:.3f}" for x in conv[33.39][K]) + " & " + " & ".join(f"{x:.3f}" for x in conv[0.0][K]) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    sci = lambda x: f"{x:.0e}".replace("e-0", "\\times 10^{-").replace("e-", "\\times 10^{-") + "}"
    bound = lambda x: f"10^{{{int(np.ceil(np.log10(x)))}}}"          # round-off level checks: decade above
    r = out["ratio"]
    with open(os.path.join(d, "spheroid_model_numbers.tex"), "w") as f:
        f.write("% generated by scripts/spheroid_0d.py -- do not edit\n")
        for name, val in [("SphereErr", bound(max(out["sphere_err"], 1e-15))), ("SphereTheta", bound(max(out["sphere_theta"], 1e-15))),
                          ("NewtonErr", bound(max(out["newton_err"], 1e-15))), ("MembErr", sci(out["membrane_err"][1e-4])),
                          ("FacTwoKz", f"{fac[(0, 'thin')][2]:.2f}"), ("FacFourKz", f"{fac[(0, 'thin')][4]:.2f}"),
                          ("FacInfKz", f"{fac[(0, 'thin')][-1]:.2f}"), ("FacTwo", f"{fac[(2, 'thin')][2]:.2f}"),
                          ("FacFour", f"{fac[(2, 'thin')][4]:.2f}"), ("FacInf", f"{fac[(2, 'thin')][-1]:.2f}"),
                          ("FacThickFour", f"{fac[(2, '1.7')][4]:.2f}"),
                          ("KzOverKtwoNH", f"{np.interp(1.4, out['ratio_vr'], r[0.0]):.2f}"),
                          ("KzOverKtwoEight", f"{np.interp(1.4, out['ratio_vr'], r[8.0]):.2f}"),
                          ("KzOverKtwoCoh", f"{np.interp(1.4, out['ratio_vr'], r[33.39]):.2f}"),
                          ("KzOverKtwoCohSix", f"{np.interp(1.6, out['ratio_vr'], r[33.39]):.2f}"),
                          ("ConvKoneCoh", f"{100 * abs(out['conv'][33.39][1] - 1).max():.1f}"),
                          ("ConvKtwoCoh", f"{100 * abs(1 - out['conv'][33.39][2]).max():.1f}"),
                          ("ConvKthreeCoh", f"{100 * abs(1 - out['conv'][33.39][3]).max():.2f}"),
                          ("ResEnergy", bound(max(r["energy"] for r in out["reserve"].values()))),
                          ("ResSmallNH", f"{out['reserve']['nh']['small']:.3f}"), ("ResShiftExp", f"{out['reserve']['exp']['shift']:.3f}")]:
            f.write(f"\\newcommand{{\\numSphd{name}}}{{{val}}}\n")
    print(f"wrote {d}/spheroid_model.tex, spheroid_basis.tex, spheroid_model_numbers.tex")


def write_figures(d, out):
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from thick_sphere_0d import _style, MUTED, AXIS, RAMP3, BLUE, ORANGE
    _style(plt)
    os.makedirs(d, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.4), constrained_layout=True)
    for (key, lab), c in zip([("thin", "thin wall"), ("0.5", r"$V_w/V_0 = 0.5$"), ("1.7", r"$V_w/V_0 = 1.7$")], RAMP3):
        ax[0].plot(out["HR"], out["fac"][(2, key)], "o-", color=c, ms=3.2, mec="none", label=lab)
        ax[0].plot(out["HR"], out["fac"][(0, key)], "--", color=c, lw=1.0)
    ax[0].axhline(0.75, color=AXIS, lw=0.9, zorder=1)
    ax[0].annotate(r"cylinder, $\kappa = 1/2$", (1.6, 0.742), color=MUTED, fontsize=7, va="top")
    ax[0].set_xscale("log")
    ax[0].set_xticks([1, 2, 5, 10, 20])
    ax[0].set_xticklabels(["1", "2", "5", "10", "20"])
    ax[0].legend(loc="upper right", fontsize=6.6, title=r"solid $K = 2$, dashed $K = 0$", title_fontsize=6.6)
    ax[0].set(xlabel=r"aspect ratio $H/R$", ylabel="stiffness / sphere", ylim=(0.6, 1.02), title="(a) small strain, linear wall")
    for (b, r), c in zip(out["ratio"].items(), RAMP3):
        ax[1].plot(out["ratio_vr"], r, color=c, label=("neo-Hookean" if b == 0 else rf"$b = {b:g}$"))
    ax[1].axhline(1.0, color=AXIS, lw=0.9, zorder=1)
    ax[1].legend(loc="upper left", fontsize=6.8)
    ax[1].set(xlabel=r"$V/V_0$", ylabel=r"$P_{K=0}\,/\,P_{K=2}$", title=r"(b) cost of keeping a spheroid shape")
    for K, c in [(0, BLUE), (2, ORANGE)]:
        z, lt, lm, _ = out["shapes"][K]
        ax[2].plot(z, lt, color=c, label=rf"$K = {K}$, $\lambda_\theta$")
        ax[2].plot(z, lm, color=c, ls="--", lw=1.1, label=rf"$K = {K}$, $\lambda_m$")
    ax[2].legend(loc="upper left", fontsize=6.4, ncol=2, columnspacing=0.8, handlelength=1.6)
    ax[2].set(xlabel=r"axial position $z/H$ (apex $-1$, base 0)", ylabel="stretch, inner layer", ylim=(1.0, 1.32),
              title=r"(c) stretches at $V = 1.4\,V_0$, $b = 33.39$")
    fig.savefig(os.path.join(d, "fig_spheroid_model.pdf"))
    plt.close(fig)
    print(f"wrote {d}/fig_spheroid_model.pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", metavar="DIR")
    ap.add_argument("--figures", metavar="DIR")
    args = ap.parse_args()
    o = checks()
    if args.tables:
        write_tables(args.tables, o)
    if args.figures:
        write_figures(args.figures, o)
