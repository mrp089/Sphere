"""Exact static pressure of the thick-walled sphere, independent of the
svZeroDSolver blocks, for the verification of the 3D models (tier 1).

The wall is incompressible with the Holzapfel-Ogden energy of svMultiPhysics
(or the Guccione energy); on the spherical motion r^3 = R^3 + r_i^3 - R_i^3
the stretch lambda = r/R gives C = diag(lambda^-4, lambda^2, lambda^2), any
in-plane fiber has I4 = lambda^2, sheets run radially, and

    P = int_{lambda_e}^{lambda_i} W'(lambda) / (lambda^3 - 1) d lambda,

with W'(lambda) by complex-step differentiation (exact to round-off).
"""
import numpy as np
from scipy.integrate import quad


def ho_energy(lam, a=0.0, b=0.0, a4f=0.0, b4f=0.0, a4s=0.0, b4s=0.0, afs=0.0, bfs=0.0, k=0.0,
              type=None):
    """Holzapfel-Ogden energy per reference volume on the spherical motion."""
    I1 = 2.0 * lam**2 + lam**-4
    W = a / (2.0 * b) * np.exp(b * (I1 - 3.0)) if b > 0.0 else 0.5 * a * (I1 - 3.0)
    for ai, bi, I4 in ((a4f, b4f, lam**2), (a4s, b4s, lam**-4)):
        if ai != 0.0:
            chi = 1.0 / (1.0 + np.exp(-k * (I4 - 1.0)))
            W = W + ai / (2.0 * bi) * chi * (np.exp(bi * (I4 - 1.0) ** 2) - 1.0)
    return W  # I8 = 0 on this motion


def guccione_energy(lam, c, bf, bt, bfs, type=None):
    """Guccione energy on the spherical motion with an in-plane fiber."""
    e_t = 0.5 * (lam**2 - 1.0)
    e_r = 0.5 * (lam**-4 - 1.0)
    return 0.5 * c * (np.exp(bf * e_t**2 + bt * (e_r**2 + e_t**2)) - 1.0)


def energy(lam, material):
    if str(material.get("type", "")).lower() == "guccione":
        return guccione_energy(lam, **material)
    return ho_energy(lam, **material)


def dW(lam, material, h=1e-30):
    """dW/dlambda by complex step."""
    return np.imag(energy(lam + 1j * h, material)) / h


def thick_sphere_pressure(V, V0, Vw, material):
    """Exact cavity pressure [Pa] at cavity volume V [m^3] of the sphere with
    unloaded cavity volume V0 and wall volume Vw."""
    lam_i = (V / V0) ** (1.0 / 3.0)
    lam_e = (1.0 + (V - V0) / (V0 + Vw)) ** (1.0 / 3.0)
    if abs(lam_i - 1.0) < 1e-14:
        return 0.0
    f = lambda lam: dW(lam, material) / (lam**3 - 1.0)
    return quad(f, lam_e, lam_i, epsabs=0.0, epsrel=1e-12, limit=200)[0]


def thick_sphere_volume(P, V0, Vw, material, V_hi=None):
    """Inverse: cavity volume at pressure P (P > 0)."""
    from scipy.optimize import brentq
    hi = V_hi or V0
    while thick_sphere_pressure(hi, V0, Vw, material) < P:
        hi *= 1.5
    return brentq(lambda v: thick_sphere_pressure(v, V0, Vw, material) - P, V0, hi, xtol=1e-16, rtol=1e-13)
