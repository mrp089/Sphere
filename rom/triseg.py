"""TriSeg (Lumens et al. 2009) from the geometry of a biventricular heart.

The stress-free reference composite is fixed by the unloaded cavity volumes
of both ventricles, the wall volumes of the left free wall (LW), septum (SW)
and right free wall (RW), and a closure for the two remaining degrees of
freedom of the four cap parameters (x_LW, x_SW, x_RW, y_m):
- areas: the measured midwall areas of the three walls, matched in the least
  squares sense together with the two volumes (which are matched exactly up
  to the solver tolerance by a large weight);
- equal thickness: the three walls have one thickness h, A_m,i = V_w,i / h
  (five equations for five unknowns); not every geometry admits it.
The free walls may carry non-contractile midwall areas (dead, as the AmDead
of CircAdapt, its valve orifices; for a heart cut at the base the parts of
the base that close each cavity's midwall surface): a free-wall cap then
spans the myocardium plus its dead area, the measured area and the wall
thickness belong to the myocardium alone, and the dead area does not
stretch. The reference midwall areas A_m,ref of the myocardium follow from
zero natural fiber strain (Eq. 15). The static pressures at given cavity
volumes come from the ChamberTriSeg block of svZeroDSolver.
"""
import numpy as np
from scipy.optimize import least_squares

from .models import material_block


def cap_volume(x, y):
    return np.pi / 6.0 * x * (x * x + 3.0 * y * y)


def am_ref(x, y, Vw, dead=0.0):
    """Reference midwall area of the myocardium that makes the cap stress
    free (Eq. 15); dead: the cap's non-contractile area."""
    q = x * x + y * y
    At, Cm = np.pi * q - dead, 2.0 * x / q
    z = 1.5 * Cm * Vw / At
    return At * np.exp(-2.0 * (z**2 / 12.0 + 0.019 * z**4))


def reference(V_lv0, V_rv0, Vw_lw, Vw_sw, Vw_rw, areas=None, dead=(0.0, 0.0)):
    """Stress-free composite: dict with x (LW, SW, RW), y_m, h, Vm_SW,
    Am_ref (LW, SW, RW), Am_dead (LW, SW, RW) and the volumes. areas:
    measured midwall areas of the myocardium of (LW, SW, RW); None for the
    equal-thickness closure. dead: non-contractile areas of (LW, RW)."""
    Vw = np.array([Vw_lw, Vw_sw, Vw_rw])
    D = np.array([dead[0], 0.0, dead[1]], float)
    s = (3.0 * (V_lv0 + V_rv0 + Vw.sum()) / (4.0 * np.pi)) ** (1.0 / 3.0)  # length scale
    if areas is not None:
        A = np.asarray(areas, float) + D   # cap areas: myocardium and dead area

        def res_a(u):
            xl, xs, xr, y = u * s
            vm = [cap_volume(xl, y), cap_volume(xs, y), cap_volume(xr, y)]
            am = np.array([np.pi * (xx * xx + y * y) for xx in (xl, xs, xr)])
            return np.concatenate([
                1e3 * np.array([vm[1] - vm[0] - 0.5 * (Vw[0] + Vw[1]) - V_lv0,
                                vm[2] - vm[1] - 0.5 * (Vw[2] + Vw[1]) - V_rv0]) / s**3,
                (am - A) / s**2])

        y0 = np.sqrt(A[1] / np.pi)
        g0 = np.array([-np.sqrt(max(A[0] / np.pi - y0**2, 0.1 * y0**2)), 0.1 * y0,
                       np.sqrt(max(A[2] / np.pi - y0**2, 0.1 * y0**2)), y0]) / s
        r = least_squares(res_a, g0, bounds=([-10, -10, 0, 1e-3], [0, 10, 10, 10]),
                          xtol=1e-15, ftol=1e-15, gtol=1e-15)
        xl, xs, xr, y = r.x * s
        x = (xl, xs, xr)
        am = np.array([np.pi * (xx * xx + y * y) for xx in x])
        if np.any(am - D <= 0.0):
            raise RuntimeError("TriSeg reference: a dead area exceeds its cap")
        return dict(x=x, y_m=y, h=tuple(Vw / (am - D)), Vm_SW=cap_volume(xs, y),
                    V_lv0=V_lv0, V_rv0=V_rv0, Vw=tuple(Vw), Am_dead=tuple(D),
                    area_misfit=tuple((am - D) / (A - D) - 1.0),
                    Am_ref=tuple(am_ref(xx, y, w, d) for xx, w, d in zip(x, Vw, D)))

    def eqs(u):
        xl, xs, xr, y, h = u * s
        vm = [cap_volume(xl, y), cap_volume(xs, y), cap_volume(xr, y)]
        am = [np.pi * (xx * xx + y * y) for xx in (xl, xs, xr)]
        return [(vm[1] - vm[0] - 0.5 * (Vw[0] + Vw[1]) - V_lv0) / s**3,
                (vm[2] - vm[1] - 0.5 * (Vw[2] + Vw[1]) - V_rv0) / s**3,
                ((am[0] - D[0]) * h - Vw[0]) / s**3, ((am[1] - D[1]) * h - Vw[1]) / s**3,
                ((am[2] - D[2]) * h - Vw[2]) / s**3]

    # start: wall thickness of a sphere with the total volumes, a flat septum
    # whose area sets y_m, free-wall caps with their areas
    Vc = V_lv0 + V_rv0
    h0 = s - (3.0 * Vc / (4.0 * np.pi)) ** (1.0 / 3.0)
    y0 = np.sqrt(Vw[1] / h0 / np.pi)
    xl0 = -np.sqrt(max((Vw[0] / h0 + D[0]) / np.pi - y0**2, 0.1 * y0**2))
    xr0 = np.sqrt(max((Vw[2] / h0 + D[2]) / np.pi - y0**2, 0.1 * y0**2))
    guess = np.array([xl0, 0.1 * y0, xr0, y0, h0]) / s
    lo = np.array([-10.0, -10.0, 0.0, 1e-3, 1e-4])
    hi = np.array([0.0, 10.0, 10.0, 10.0, 1.0])
    res = least_squares(eqs, guess, bounds=(lo, hi), xtol=1e-15, ftol=1e-15, gtol=1e-15)
    u = res.x
    if np.max(np.abs(eqs(u))) > 1e-10:
        raise RuntimeError(f"TriSeg reference: residual {np.max(np.abs(eqs(u))):.2e}")
    xl, xs, xr, y, h = u * s
    x = (xl, xs, xr)
    return dict(x=x, y_m=y, h=h, Vm_SW=cap_volume(xs, y), V_lv0=V_lv0, V_rv0=V_rv0, Vw=tuple(Vw),
                Am_dead=tuple(D), Am_ref=tuple(am_ref(xx, y, w, d) for xx, w, d in zip(x, Vw, D)))


def chamber(ref, material, name="tri"):
    """ChamberTriSeg block of the reference composite."""
    values = {"Vw_LW": ref["Vw"][0], "Vw_SW": ref["Vw"][1], "Vw_RW": ref["Vw"][2],
              "Am_ref_LW": ref["Am_ref"][0], "Am_ref_SW": ref["Am_ref"][1],
              "Am_ref_RW": ref["Am_ref"][2]}
    D = ref.get("Am_dead", (0.0, 0.0, 0.0))
    if D[0] > 0.0 or D[2] > 0.0:
        values.update(Am_dead_LW=D[0], Am_dead_RW=D[2])
    return {"type": "ChamberTriSeg", "name": name, "material": material_block(material),
            "values": values}


def static_circuit(ref, material, dV_lv, dV_rv, n=61, T=1.0, strict=False):
    """Quasi-static inflation of both cavities by constant inflows, outlets
    closed; the left ventricle is the first inlet and outlet."""
    valve = {"R_forward": 1.0, "R_reverse": 1.001}
    ch = chamber(ref, material)

    def vessel(i, nm, bc):
        return {"vessel_id": i, "vessel_name": nm, "vessel_length": 1.0, "boundary_conditions": bc,
                "zero_d_element_type": "BloodVessel",
                "zero_d_element_values": {"R_poiseuille": 0.0, "C": 0.0}}

    def flow(nm, q):
        return {"bc_name": nm, "bc_type": "FLOW", "bc_values": {"Q": [q, q], "t": [0.0, T]}}

    valves = [{"type": "ValveDiode", "name": "vin" + s,
               "params": {**valve, "upstream_block": "up" + s, "downstream_block": ch["name"]}}
              for s in "LR"]
    valves += [{"type": "ValveDiode", "name": "vout" + s,
                "params": {**valve, "upstream_block": ch["name"], "downstream_block": "down" + s}}
               for s in "LR"]
    return {
        "simulation_parameters": {
            "number_of_cardiac_cycles": 1, "number_of_time_pts_per_cardiac_cycle": n,
            "cardiac_period": T, "output_variable_based": True, "output_all_cycles": True,
            "steady_initial": False, "absolute_tolerance": 1e-8,
            "max_iter_error_to_warning": not strict, "maximum_nonlinear_iterations": 50,
            "rho_infty": 0.0},
        "boundary_conditions": [flow("INL", dV_lv / T), flow("INR", dV_rv / T),
                                flow("OUTL", 0.0), flow("OUTR", 0.0)],
        "vessels": [vessel(0, "upL", {"inlet": "INL"}), vessel(1, "upR", {"inlet": "INR"}),
                    vessel(2, "downL", {"outlet": "OUTL"}), vessel(3, "downR", {"outlet": "OUTR"})],
        "chambers": [ch], "valves": valves, "junctions": [],
        "initial_condition": {f"volume_lv:{ch['name']}": ref["V_lv0"],
                              f"volume_rv:{ch['name']}": ref["V_rv0"],
                              f"vm_sw:{ch['name']}": ref["Vm_SW"], f"y_m:{ch['name']}": ref["y_m"]},
    }


def pv_curves(ref, material, dV_lv, dV_rv, n=61, strict=False):
    """(V_lv, P_lv, V_rv, P_rv) along the joint inflation."""
    import svzerod
    cfg = static_circuit(ref, material, dV_lv, dV_rv, n=n, strict=strict)
    solver = svzerod.Solver(cfg)
    solver.run()
    g = lambda k: np.array(solver.get_single_result(k))
    return g("volume_lv:tri"), g("pressure:vinL:tri"), g("volume_rv:tri"), g("pressure:vinR:tri")


def pressures_at(ref, material, V_lv, V_rv, n=21):
    """Cavity pressures of the composite at the volumes (V_lv, V_rv), from a
    volume-driven static run of the ChamberTriSeg block along the straight
    path from the reference."""
    Vl, Pl, Vr, Pr = pv_curves(ref, material, V_lv - ref["V_lv0"], V_rv - ref["V_rv0"], n=n,
                               strict=True)
    return np.array([Pl[-1], Pr[-1]])


def volumes_at(ref, material, P_lv, P_rv, n=21, rtol=1e-9, partial=False):
    """Cavity volumes (V_lv, V_rv) at the pressure pairs (P_lv[k], P_rv[k]),
    in order, by Newton iterations with a finite-difference Jacobian on the
    volume-driven block, each pressure pair starting from the solution of
    the previous one (continuation from the reference at zero pressure).
    partial: where a pair has no solution (RuntimeError), NaN for it and the
    pairs after it, instead of raising."""
    if partial:
        P_lv, P_rv = np.atleast_1d(P_lv).astype(float), np.atleast_1d(P_rv).astype(float)
        out = np.full((len(P_lv), 2), np.nan)
        try:
            return volumes_at(ref, material, P_lv, P_rv, n, rtol)
        except RuntimeError:
            pass
        lo, hi = 0, len(P_lv) - 1        # the first lo pairs solve, the first hi + 1 do not
        while hi - lo > 0:
            mid = (lo + hi + 1) // 2
            try:
                out[:mid] = volumes_at(ref, material, P_lv[:mid], P_rv[:mid], n, rtol)
                lo = mid
            except RuntimeError:
                hi = mid - 1
        if lo:
            out[:lo] = volumes_at(ref, material, P_lv[:lo], P_rv[:lo], n, rtol)
        return out
    P_lv, P_rv = np.atleast_1d(P_lv).astype(float), np.atleast_1d(P_rv).astype(float)
    V = np.array([ref["V_lv0"], ref["V_rv0"]])
    dV = 1e-4 * (ref["V_lv0"] + ref["V_rv0"])
    out = []
    for target in np.stack([P_lv, P_rv], 1):
        scale = max(np.abs(target).max(), 100.0)
        for _ in range(30):
            F = pressures_at(ref, material, V[0], V[1], n) - target
            if np.abs(F).max() < rtol * scale + 1e-6:
                break
            J = np.empty((2, 2))
            for j in range(2):
                Vp = V.copy()
                Vp[j] += dV
                J[:, j] = (pressures_at(ref, material, Vp[0], Vp[1], n) - target - F) / dV
            step = -np.linalg.solve(J, F)
            # damp steps that would shrink a cavity below a fifth of its
            # reference, and any step beyond a third of the reference volume:
            # the stress-free composite has a mechanism (four unknowns, three
            # cap areas), so the Jacobian is nearly singular at zero pressure
            V0 = np.array([ref["V_lv0"], ref["V_rv0"]])
            fac = min([1.0] + [0.8 * V0[i] / abs(step[i]) for i in range(2) if step[i] < 0.0]
                      + [V0[i] / 3.0 / abs(step[i]) for i in range(2) if step[i] != 0.0])
            V = V + fac * step
        else:
            raise RuntimeError(f"TriSeg volumes_at: no convergence at {target}")
        out.append(V.copy())
    return np.array(out)
