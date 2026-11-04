#!/usr/bin/env python3
"""
The thick-walled cylinder of Genet et al. (2023) with an isotropic wall, the passive part of the ChamberCylinder
block of svZeroDSolver, in the form used by scripts/spheroid_fits.py.  Pure numpy.

Genet et al. model the left ventricle as a closed thick-walled cylinder with reference radii Ri, Re and length L,
the kinematics r = R + rho(R), theta = Theta + beta Z + phi(R), z = (1 + eps) Z + eta(R), a transversely isotropic
incompressible wall, W = C1 (I1 - 3) + C2 (I2 - 3) + C3 [exp(C4 (I1 - 3)^2) - 1] + C5 [exp(C6 (I4 - 1)^2) - 1], and
the cavity volume V = pi r_i^2 (1 + eps) L, with the pressure on the end caps in the axial balance.  With an
isotropic wall (C5 = 0) the twist beta and the shears phi, eta vanish by symmetry, and incompressibility leaves the
inflation and extension of a closed tube, with the volume V and the axial stretch lam = 1 + eps as unknowns:
    r^2 = r_i^2 + (R^2 - Ri^2) / lam,     lam_theta = r/R,   lam_z = lam,   lam_r = R/(lam r),
    U(V, lam) = 2 pi L int_Ri^Re W(I1) R dR,     I1 = r^2/R^2 + lam^2 + R^2/(lam^2 r^2),
    lam*(V) = argmin_lam U(V, lam)   (closed ends: the axial load of the caps is part of P dV),
    P(V) = dU/dV at lam*  (envelope theorem)  = (2/lam) int_Ri^Re W1 [1/R^2 - R^2/(lam^2 r^4)] R dR.
Every cylindrical layer keeps its enclosed volume, as in closures 1, 3 and 4.  In units of Ri, with
V0 = pi Ri^2 L, the problem depends on the wall fraction phi = Vw/(V0 + Vw) = 1 - (Ri/Re)^2 and the material only:
the length and the aspect ratio do not enter the pressure-volume relation.  The integrals are taken over
t = (Ri/R)^2 in [1 - phi, 1] (Gauss-Legendre), U/V0 = int W dt/t^2, which keeps them accurate for thick walls and
admits the unbounded wall phi = 1.  With lam = 1 it is the plane-strain cylinder of closure 3
(kappa = 1/2, thick_sphere_0d.P_kappa).  For an incompressible linear wall the closed ends give lam = 1 to first
order (the axial stress of the caps is the mean of the hoop and the radial stress), so the cylinder differs from
closure 3 at kappa = 1/2 only at finite strain.
Material: W = a/(2b) [exp(b (I1 - 3)) - 1] as in the other closures and in the 3D cohort (neo-Hookean, C1 = a/2, for
b = 0), or any isotropic W(I1) with its derivative W1, such as the isotropic part of the law of Genet et al.; the
ChamberCylinder block has the same exponential term with the parameters a_iso, b_iso (patch in data/cylinder/).

Checks (printed; with --tables written to roadmap/tables/cylinder_numbers.tex):
  plane strain  lam fixed at 1 against thick_sphere_0d.P_kappa at kappa = 1/2, neo-Hookean and b = 33.39
  energy        P against the central difference of U(V, lam*(V)) (lam re-minimized)
  small strain  dP/dV at V0 against 3/4 of the exact thick sphere (closure 3 at kappa = 1/2)
  long limit    closure 4 (scripts/spheroid_0d.py) at H/R = 40 against the closed and the plane-strain cylinder
  axial stretch lam - 1 = O((V/V0 - 1)^2) for the neo-Hookean wall
  block         data/cylinder/chamber_cylinder_block.csv (scripts/cylinder_block_check.py): the ChamberCylinder block
                with 6, 12 and 24 elements through the wall and the reduced model of its verification kit, for a
                neo-Hookean wall, the isotropic law of Genet et al. and the passive law of the 3D cohort
Usage:  python3 scripts/cylinder_0d.py [--tables DIR]
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from thick_sphere_0d import P_kappa, P_thick_sphere                            # noqa: E402
from spheroid_0d import ThickSpheroid                                          # noqa: E402

LONG_HR = 40                     # aspect ratio of the long-limit check of closure 4
BLOCK_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "cylinder", "chamber_cylinder_block.csv")


class ThickCylinder:
    """Closed thick-walled cylinder with an isotropic incompressible wall; P in kPa for V in mL when a is in kPa.
    The wall is given by its volume Vw or by the wall fraction phi = Vw/(V0 + Vw) in (0, 1] (phi = 1: no outer
    surface, which cannot extend axially, lam = 1). law = (W, W1) replaces the exponential law by any W(I1) and its
    derivative. nq Gauss points in t, by default 48 (192 for phi > 0.99, where the far field needs them)."""

    def __init__(self, V0, Vw=None, a=2.0, b=0.0, c=1.0, law=None, nq=None, phi=None):
        self.V0, self.a, self.b, self.c = float(V0), float(a), float(b), float(c)
        self.phi = float(Vw / (V0 + Vw)) if phi is None else float(phi)
        self.Vw = self.V0 * self.phi / (1 - self.phi) if self.phi < 1 else np.inf
        if law is None and self.b > 0:
            law = (lambda I1: self.a / (2 * self.b) * np.expm1(self.b * (I1 - 3)), lambda I1: 0.5 * self.a * np.exp(self.b * (I1 - 3)))
        elif law is None:
            law = (lambda I1: 0.5 * self.a * (I1 - 3), lambda I1: 0.5 * self.a + 0.0 * I1)
        self.W, self.W1 = law
        x, w = np.polynomial.legendre.leggauss(nq or (48 if self.phi <= 0.99 else 192))
        t = 1 - 0.5 * self.phi * (1 - x)                              # t = (Ri/R)^2 in [1 - phi, 1]
        self.S = 1 / t                                                # (R/Ri)^2
        self.wS = 0.5 * self.phi * w / t**2                           # weights of int f d(R^2/Ri^2)

    def _state(self, V, lam):
        v = np.atleast_1d(np.asarray(V, float)) / self.V0
        lam = np.broadcast_to(np.asarray(lam, float), v.shape)[:, None]
        s = (v[:, None] + self.S - 1) / lam                           # r^2 in units of Ri^2
        return s, lam, s / self.S + lam**2 + self.S / (lam**2 * s)

    def energy(self, V, lam):
        """Strain energy per unit unloaded cavity volume, U/V0 [kPa]."""
        _, _, I1 = self._state(V, lam)
        return np.sum(self.wS * self.W(I1), axis=1)

    def lam_opt(self, V, lo=0.5, hi=2.0, iters=64):
        """Axial stretch of minimal energy at the volumes V (bisection on dU/dlam, which increases with lam)."""
        v = np.atleast_1d(np.asarray(V, float))
        if self.phi >= 1:
            return np.ones(v.shape)
        lo, hi = np.full(v.shape, lo), np.full(v.shape, hi)
        for _ in range(iters):
            m = 0.5 * (lo + hi)
            s, L, I1 = self._state(v, m)
            f = np.sum(self.wS * self.W1(I1) * (2 * L - s / (L * self.S) - self.S / (L**3 * s)), axis=1)
            lo, hi = np.where(f < 0, m, lo), np.where(f < 0, hi, m)
        return 0.5 * (lo + hi)

    def P_raw(self, V, lam=None):
        """(P / c, lam) at the volumes V; lam = None minimizes the energy (closed ends), lam = 1 is plane strain."""
        lam = self.lam_opt(V) if lam is None else np.broadcast_to(np.asarray(lam, float), np.atleast_1d(V).shape)
        s, L, I1 = self._state(V, lam)
        return np.sum(self.wS * self.W1(I1) * (1 / self.S - self.S / (L**2 * s**2)), axis=1) / L[:, 0], np.asarray(lam, float)

    def P(self, V):
        return self.c * self.P_raw(V)[0]


def long_limit(HR, Vw, a, b, v, V0=1.0):
    """Pressure of closure 4 (K = 2, free base) with the aspect ratios HR over that of the closed cylinder and of the
    plane-strain cylinder with the same V0, Vw and material, at V = v V0."""
    cyl = ThickCylinder(V0, Vw, a, b)
    Vq = np.array([v * V0])
    Pc, Pps = cyl.P_raw(Vq)[0][0], cyl.P_raw(Vq, lam=1.0)[0][0]
    out = []
    for hr in np.atleast_1d(HR):
        R = (3 * V0 / (2 * np.pi * hr)) ** (1 / 3)                  # half spheroid with V0 = 2/3 pi R^2 H, H = hr R
        Ps = ThickSpheroid(V0, Vw, hr * R, a, b, K=2).P_raw(Vq)[0][0]
        out.append((Ps / Pc, Ps / Pps))
    return np.array(out)


def block_law(C1, C3, C4, a=0.0, b=0.0):
    """Isotropic passive law of the ChamberCylinder block: the isotropic part of the law of Genet et al. (2023),
    C1 (I1 - 3) + C3 [exp(C4 (I1 - 3)^2) - 1], plus the isotropic Holzapfel-Ogden term a/(2b) [exp(b (I1 - 3)) - 1]."""
    ho = (lambda I1: a / (2 * b) * np.expm1(b * (I1 - 3))) if b > 0 else (lambda I1: 0.5 * a * (I1 - 3))
    return (lambda I1: C1 * (I1 - 3) + C3 * np.expm1(C4 * (I1 - 3) ** 2) + ho(I1),
            lambda I1: C1 + 2 * C3 * C4 * (I1 - 3) * np.exp(C4 * (I1 - 3) ** 2) + 0.5 * a * np.exp(b * (I1 - 3)))


def volume_at(cyl, P, vmax=4.0, iters=80):
    """V/V0 of the cylinder at the pressures P [kPa] (bisection; P increases with V)."""
    P = np.atleast_1d(np.asarray(P, float))
    lo, hi = np.ones_like(P), np.full_like(P, vmax)
    for _ in range(iters):
        m = 0.5 * (lo + hi)
        f = cyl.P(m * cyl.V0) < P
        lo, hi = np.where(f, m, lo), np.where(f, hi, m)
    return 0.5 * (lo + hi)


def read_block(fn=BLOCK_CSV):
    with open(fn) as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def block_check(fn=BLOCK_CSV):
    """The ChamberCylinder block and the reduced model of its verification kit (where it applies: it has no
    Holzapfel-Ogden term) against this implementation."""
    rows = read_block(fn)
    out = dict(cases={})
    for r in rows:
        key = (r["case"], float(r["P_kPa"]))
        out["cases"].setdefault(key, dict(meta=r, src={}))["src"][(r["source"], int(r["ne"]))] = (float(r["V_over_V0"]), float(r["axial_stretch"]),
                                                                                                    float(r["twist_per_length_1_per_m"]))
    red, blk, rich, twist, lam_err, order = [], [], [], [], [], []
    for (case, P), c in out["cases"].items():
        m = c["meta"]
        law = block_law(float(m["C1_kPa"]), float(m["C3_kPa"]), float(m["C4"]), float(m.get("a_kPa") or 0), float(m.get("b") or 0))
        cyl = ThickCylinder(float(m["V0_mL"]), float(m["Vw_mL"]), law=law)
        v = float(volume_at(cyl, P)[0])
        lam = float(cyl.P_raw(v * cyl.V0)[1][0])
        c["ours"] = (v, lam)
        if ("reduced", 0) in c["src"]:
            Vr, lr, _ = c["src"][("reduced", 0)]
            red.append(abs(Vr - v) / v)
            lam_err.append(abs(lr - lam))
        nes = sorted(ne for s, ne in c["src"] if s == "block")
        twist.append(max(abs(c["src"][("block", ne)][2]) for ne in nes))
        e = [abs(c["src"][("block", ne)][0] - v) / v for ne in nes]
        blk.append(e[-1])
        c["err"] = dict(zip(nes, e))
        if len(nes) >= 3:
            V1, V2 = c["src"][("block", nes[-2])][0], c["src"][("block", nes[-1])][0]
            rich.append(abs(V2 + (V2 - V1) / 3 - v) / v)                # Richardson, second order
            order.append(np.log2(e[-2] / e[-1]))
    long_ = [c for (case, _), c in out["cases"].items() if case == "nh_long"][0]
    short = out["cases"][("nh", float(long_["meta"]["P_kPa"]))]
    out.update(reduced=max(red), block=max(blk), rich=max(rich), twist=max(twist), lam=max(lam_err), order=(min(order), max(order)),
               aspect=abs(long_["src"][("block", 12)][0] - short["src"][("block", 12)][0]))
    gen = [c for (case, _), c in out["cases"].items() if case == "genet"]
    out["genet_lam"] = max(c["ours"][1] for c in gen)
    out["genet_v"] = max(c["ours"][0] for c in gen)
    out["nh_lam"] = max(c["ours"][1] for (case, _), c in out["cases"].items() if case == "nh")
    ho = {k: c for k, c in out["cases"].items() if k[0].startswith("ho")}
    if ho:
        out["ho"] = dict(fine=max(max(c["err"].values()) if len(c["err"]) == 1 else c["err"][max(c["err"])] for c in ho.values()),
                         rich=max(abs(c["src"][("block", 24)][0] + (c["src"][("block", 24)][0] - c["src"][("block", 12)][0]) / 3 - c["ours"][0]) / c["ours"][0]
                                  for c in ho.values() if ("block", 12) in c["src"] and ("block", 24) in c["src"]),
                         v=max(c["ours"][0] for c in ho.values()), lam=max(c["ours"][1] for c in ho.values()),
                         P=max(k[1] for k in ho) / 0.133322, cases=sorted(set(c["meta"]["cohort_case"] for c in ho.values())))
    return out


def checks():
    out = {}
    V0, Vw = 1.0, 1.7
    v = np.linspace(1.0, 1.6, 31)[1:]
    for key, (a, b) in {"nh": (2.0, 0.0), "exp": (0.25, 33.39)}.items():
        cyl = ThickCylinder(V0, Vw, a, b)
        vv = v if b == 0 else np.linspace(1.0, 1.3, 31)[1:]
        Pps = cyl.P_raw(vv * V0, lam=1.0)[0]
        out[("plane", key)] = float(np.max(np.abs(Pps / P_kappa(vv * V0, V0, Vw, a, b, 0.5, npts=64) - 1)))
        P, lam = cyl.P_raw(vv * V0)
        h = 1e-5
        U = lambda x: cyl.energy(x, cyl.lam_opt(x))
        out[("energy", key)] = float(np.max(np.abs((U(vv * V0 + h) - U(vv * V0 - h)) / (2 * h) / P - 1)))
        out[("closed", key)] = (float(lam.max()), float(np.max(np.abs(P / Pps - 1))))
    for Vwr in [0.5, 1.7, 4.0]:                          # small strain: 3/4 of the thick sphere for any wall
        cyl, dv = ThickCylinder(1.0, Vwr), 1e-5
        out[("small", Vwr)] = float(cyl.P(1.0 + dv)[0] / P_thick_sphere(np.array([1.0 + dv]), 1.0, Vwr, 2.0, 1e-12, npts=24)[0])
    for key, (a, b, vv) in {"nh": (2.0, 0.0, [1.05, 1.2, 1.4]), "exp": (0.25, 33.39, [1.05, 1.15, 1.3])}.items():
        r = np.array([long_limit([LONG_HR], Vwr, a, b, x)[0] for Vwr in [0.5, 1.7] for x in vv])
        out[("long", key)] = (float(np.max(np.abs(r[:, 0] - 1))), float(np.max(np.abs(r[:, 1] - 1))))
    cyl = ThickCylinder(V0, Vw)
    e = np.array([1e-3, 2e-3, 4e-3])
    lam = cyl.lam_opt(V0 * (1 + e)) - 1
    out["lam_order"] = float(np.polyfit(np.log(e), np.log(lam), 1)[0])
    out["lam_coef"] = float(lam[0] / e[0] ** 2)
    print("thick-walled cylinder with closed ends (genet23, isotropic wall):")
    print(f"  lam = 1 against closure 3 at kappa = 1/2: neo-Hookean {out[('plane', 'nh')]:.1e}, b = 33.39 {out[('plane', 'exp')]:.1e}")
    print(f"  P against dU/dV: neo-Hookean {out[('energy', 'nh')]:.1e}, b = 33.39 {out[('energy', 'exp')]:.1e}")
    print("  small-strain stiffness over the thick sphere: " + ", ".join(f"Vw/V0 = {k[1]:g}: {out[k]:.5f}" for k in out if k[0] == "small"))
    print(f"  axial stretch: lam - 1 ~ (V/V0 - 1)^{out['lam_order']:.3f} (coefficient {out['lam_coef']:.3f}, Vw/V0 = {Vw}); "
          f"up to {out[('closed', 'nh')][0]:.4f} at V = 1.6 V0 neo-Hookean, closed / plane strain - 1 up to {out[('closed', 'nh')][1]:.1e}; "
          f"b = 33.39 to 1.3 V0: lam up to {out[('closed', 'exp')][0]:.4f}, {out[('closed', 'exp')][1]:.1e}")
    print(f"  closure 4 at H/R = {LONG_HR} (Vw/V0 = 0.5 and 1.7) over the closed cylinder: neo-Hookean to 1.4 V0 {out[('long', 'nh')][0]:.1e}, "
          f"b = 33.39 to 1.3 V0 {out[('long', 'exp')][0]:.1e}; over the plane-strain cylinder {out[('long', 'nh')][1]:.1e}, {out[('long', 'exp')][1]:.1e}")
    if os.path.exists(BLOCK_CSV):
        bc = block_check()
        out["block"] = bc
        for (case, P), c in bc["cases"].items():
            red = f"{c['src'][('reduced', 0)][0]:.7f}" if ("reduced", 0) in c["src"] else "(no HO term)"
            print(f"  {case:7s} P = {P:5.2f} kPa: V/V0 here {c['ours'][0]:.7f} (lam {c['ours'][1]:.6f}), reduced model {red}, block "
                  + ", ".join(f"{ne}: {c['src'][('block', ne)][0]:.7f}" for ne in sorted(c["err"])))
        print(f"  block check: reduced model {bc['reduced']:.1e}, axial stretch {bc['lam']:.1e}; block at 24 elements {bc['block']:.1e}, "
              f"Richardson from 12 and 24 {bc['rich']:.1e}, order {bc['order'][0]:.2f}-{bc['order'][1]:.2f}; twist {bc['twist']:.0e} 1/m; "
              f"aspect 1.5 vs 3: {bc['aspect']:.0e}")
        if "ho" in bc:
            h = bc["ho"]
            print(f"  passive law of the 3D cohort (cases {', '.join(h['cases'])}, up to {h['P']:.0f} mmHg, V/V0 {h['v']:.3f}, lam {h['lam']:.4f}): "
                  f"block at 24 elements within {h['fine']:.1e}, Richardson within {h['rich']:.1e}")
    return out


def write_tables(d, out):
    os.makedirs(d, exist_ok=True)
    bound = lambda x: f"10^{{{int(np.ceil(np.log10(max(x, 1e-16))))}}}"
    nums = {"PlaneNH": bound(max(out[("plane", "nh")], 1e-12)), "PlaneExp": bound(max(out[("plane", "exp")], 1e-12)),   # round-off
            "Energy": bound(max(out[("energy", "nh")], out[("energy", "exp")])),
            "Small": f"{np.mean([out[k] for k in out if k[0] == 'small']):.3f}",
            "SmallDev": bound(max(abs(out[k] - 0.75) for k in out if k[0] == "small")),
            "LamOrder": f"{out['lam_order']:.2f}", "LamCoef": f"{out['lam_coef']:.2f}",
            "LongHR": f"{LONG_HR}", "Long": f"{100 * max(out[('long', 'nh')][0], out[('long', 'exp')][0]):.1f}",
            "LongPlane": f"{100 * max(out[('long', 'nh')][1], out[('long', 'exp')][1]):.1f}",
            "ClosedNH": f"{100 * out[('closed', 'nh')][1]:.1f}", "ClosedNHlam": f"{out[('closed', 'nh')][0]:.3f}",
            "ClosedExp": f"{100 * out[('closed', 'exp')][1]:.1f}", "ClosedExplam": f"{out[('closed', 'exp')][0]:.3f}"}
    bc = out.get("block")
    if bc:
        nums.update({"BlkReduced": bound(bc["reduced"]), "BlkFine": bound(bc["block"]), "BlkRich": bound(bc["rich"]),
                     "BlkOrder": f"{np.mean(bc['order']):.1f}", "BlkTwist": bound(bc["twist"]), "BlkAspect": bound(max(bc["aspect"], 1e-10)),
                     "BlkGenetLam": f"{bc['genet_lam']:.3f}", "BlkGenetV": f"{bc['genet_v']:.2f}", "BlkNhLam": f"{bc['nh_lam']:.4f}"})
        nh = [c for (case, _), c in bc["cases"].items() if case == "nh"]
        top = max(nh, key=lambda c: c["ours"][0])
        nums.update({"BlkNhV": f"{top['ours'][0]:.6f}", "BlkNhVsix": f"{top['src'][('block', 6)][0]:.6f}",
                     "BlkNhVtwelve": f"{top['src'][('block', 12)][0]:.6f}", "BlkNhVtwentyfour": f"{top['src'][('block', 24)][0]:.6f}",
                     "BlkNhP": f"{float(top['meta']['P_kPa']) / 0.133322:.0f}"})
        if "ho" in bc:
            h = bc["ho"]
            nums.update({"BlkHoFine": bound(h["fine"]), "BlkHoRich": bound(h["rich"]), "BlkHoV": f"{h['v']:.3f}", "BlkHoLam": f"{h['lam']:.3f}",
                         "BlkHoP": f"{h['P']:.0f}", "BlkHoCases": ", ".join(c.replace("_", "\\_") for c in h["cases"])})
    with open(os.path.join(d, "cylinder_numbers.tex"), "w") as f:
        f.write("% generated by scripts/cylinder_0d.py -- do not edit\n")
        for k, v in nums.items():
            f.write(f"\\newcommand{{\\numCyl{k}}}{{{v}}}\n")
    print(f"wrote {d}/cylinder_numbers.tex")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", metavar="DIR")
    args = ap.parse_args()
    o = checks()
    if args.tables:
        write_tables(args.tables, o)
