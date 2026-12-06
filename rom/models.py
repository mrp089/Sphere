"""Reduced-order chamber models of svZeroDSolver and their static P-V curves.

Every model is a chamber block of svZeroDSolver (branch
claude/chamber-rom-blocks of github.com/mrp089/svZeroDSolver). This module
builds the block for a geometry given by two volumes and a wall material, and
evaluates its static pressure-volume curve by quasi-static inflation: a
constant inflow fills the chamber, whose outlet is closed, while the wall has
no inertia, viscosity or active stress; with the L-stable generalized-alpha
integrator (rho_infty = 0) every step is a point of the static curve.

Units: SI (m^3, Pa) inside; helpers convert from mL and mmHg.
"""
import copy

import numpy as np

MMHG = 133.322387415  # Pa
ML = 1e-6             # m^3

MODELS = ("edpvr", "thin_sphere", "one_fiber", "circadapt", "thick_sphere",
          "thin_cylinder", "thick_cylinder")

LABELS = {
    "edpvr": "exponential EDPVR",
    "thin_sphere": "thin sphere",
    "one_fiber": "one-fiber",
    "circadapt": "CircAdapt sphere",
    "thick_sphere": "thick sphere",
    "thin_cylinder": "thin cylinder",
    "thick_cylinder": "thick cylinder",
}

BLOCKS = {
    "edpvr": "ChamberElastanceInductorExponential",
    "thin_sphere": "ChamberSphere",
    "one_fiber": "ChamberSphereOneFiber",
    "circadapt": "ChamberSphereCircAdapt",
    "thick_sphere": "ChamberSphereThick",
    "thin_cylinder": "ChamberCylinderThin",
    "thick_cylinder": "ChamberCylinder",
}

# passive chambers: no activation, no active stress
_ACTIVATION = {"type": "double_tanh", "tsys": 0.17, "tdias": 0.484, "steepness": 0.005}
_ACTIVE = {"type": "strain_independent", "alpha_max": 30.0, "alpha_min": -30.0,
           "sigma_max": 0.0}


def sphere_radii(V0, Vw):
    """Reference cavity and outer radius of the sphere with volumes V0, Vw."""
    Ri = (3.0 * V0 / (4.0 * np.pi)) ** (1.0 / 3.0)
    Re = (3.0 * (V0 + Vw) / (4.0 * np.pi)) ** (1.0 / 3.0)
    return Ri, Re


def cylinder_radii(V0, Vw, aspect=1.0):
    """Cavity radius, outer radius and length of the cylinder with volumes V0,
    Vw and length L = 2 aspect Ri (the P-V curve does not depend on it)."""
    Ri = (V0 / (2.0 * np.pi * aspect)) ** (1.0 / 3.0)
    L = 2.0 * aspect * Ri
    Re = Ri * np.sqrt(1.0 + Vw / V0)
    return Ri, Re, L


def circadapt_am_ref(V0, Vw):
    """Reference midwall area A_m,ref of the CircAdapt wall that makes a
    closed sphere stress free at cavity volume V0 (Lumens et al. 2009,
    Eq. 15 with zero myofiber strain)."""
    Vm = V0 + 0.5 * Vw
    r = (3.0 * Vm / (4.0 * np.pi)) ** (1.0 / 3.0)
    z = Vw / (2.0 * Vm)
    return 4.0 * np.pi * r * r * np.exp(-2.0 * (z**2 / 12.0 + 0.019 * z**4))


def material_block(material):
    """svZeroDSolver material object of a Holzapfel-Ogden wall.

    Exponents of terms that are off are set to 1 (they multiply a zero
    stiffness), so that no 0/0 arises in any implementation. A material with
    type "Guccione" (keys c, bf, bt, bfs) gives the Guccione law."""
    if material.get("type", "").lower() == "guccione":
        return {"type": "guccione", **{k: float(material[k]) for k in ("c", "bf", "bt", "bfs")}}
    m = {"type": "holzapfel_ogden"}
    for k in ("a", "b", "a4f", "b4f", "a4s", "b4s", "afs", "bfs", "k"):
        m[k] = float(material.get(k, 0.0))
    for a, b in (("a4f", "b4f"), ("a4s", "b4s"), ("afs", "bfs")):
        if m[a] == 0.0 and m[b] == 0.0:
            m[b] = 1.0
    return m


def chamber(model, V0, Vw, material, alpha=(60.0, -60.0), n_elem=None, name="lv",
            edpvr=None):
    """svZeroDSolver chamber block of a model.

    model: one of MODELS; V0, Vw: unloaded cavity and wall volume [m^3];
    material: Holzapfel-Ogden constants (a, b, a4f, b4f, ...) [Pa];
    alpha: helix angles at endo- and epicardium [deg] (cylinders);
    edpvr: (A [Pa], beta [1/m^3]) of the exponential EDPVR.
    """
    if model == "edpvr":
        A, beta = edpvr
        return {"type": BLOCKS[model], "name": name,
                "values": {"Emax": 0.0, "Impedance": 0.0, "Kxp": float(A), "Kxv": float(beta),
                           "Vaso": float(V0)},
                "activation_function": {"type": "wrapping_cosine", "Tsa": 1e-9, "tpwave": 1e9}}
    mat = material_block(material)
    if model == "circadapt":
        # passive wall law: material only
        return {"type": BLOCKS[model], "name": name, "material": mat,
                "values": {"Vw": float(Vw), "Am_ref": float(circadapt_am_ref(V0, Vw))}}
    if model in ("thin_sphere", "one_fiber", "thick_sphere"):
        Ri, Re = sphere_radii(V0, Vw)
        if model == "thin_sphere":
            values = {"rho": 0.0, "thick0": Re - Ri, "radius0": Ri, "eta": 0.0}
        else:
            values = {"Ri": Ri, "Re": Re, "gamma": 0.0, "density": 0.0,
                      "num_elements": n_elem or 16}
    else:
        Ri, Re, L = cylinder_radii(V0, Vw)
        if model == "thin_cylinder":
            values = {"Ri": Ri, "thick0": Re - Ri, "length": L, "alpha_endo": alpha[0],
                      "alpha_epi": alpha[1], "gamma": 0.0, "density": 0.0,
                      "num_elements": n_elem or 4}
        else:
            # ChamberCylinder needs a positive density; the inflation is slow
            values = {"Ri": Ri, "Re": Re, "length": L, "alpha_endo": alpha[0],
                      "alpha_epi": alpha[1], "gamma": 0.0, "density": 1e-3,
                      "num_elements": n_elem or 16}
    return {"type": BLOCKS[model], "name": name, "values": values,
            "activation_function": copy.deepcopy(_ACTIVATION), "material": mat,
            "active_stress": copy.deepcopy(_ACTIVE)}


def static_circuit(ch, dV, n=61, T=1.0, strict=False):
    """Quasi-static inflation by a constant inflow dV/T, outlet closed.

    The valves are nearly plain resistors (R_reverse ~ R_forward) so that the
    closed outlet leaves no node pressure undetermined. strict: an unconverged
    Newton iteration raises instead of warning."""
    valve = {"R_forward": 1.0, "R_reverse": 1.001}
    name = ch["name"]
    return {
        "simulation_parameters": {
            "number_of_cardiac_cycles": 1, "number_of_time_pts_per_cardiac_cycle": n,
            "cardiac_period": T, "output_variable_based": True, "output_all_cycles": True,
            "steady_initial": False, "absolute_tolerance": 1e-8,
            "max_iter_error_to_warning": not strict, "maximum_nonlinear_iterations": 50,
            "rho_infty": 0.0},
        "boundary_conditions": [
            {"bc_name": "IN", "bc_type": "FLOW", "bc_values": {"Q": [dV / T, dV / T], "t": [0.0, T]}},
            {"bc_name": "OUT", "bc_type": "FLOW", "bc_values": {"Q": [0.0, 0.0], "t": [0.0, T]}}],
        "vessels": [
            {"vessel_id": 0, "vessel_name": "up", "vessel_length": 1.0,
             "boundary_conditions": {"inlet": "IN"}, "zero_d_element_type": "BloodVessel",
             "zero_d_element_values": {"R_poiseuille": 0.0, "C": 0.0}},
            {"vessel_id": 1, "vessel_name": "down", "vessel_length": 1.0,
             "boundary_conditions": {"outlet": "OUT"}, "zero_d_element_type": "BloodVessel",
             "zero_d_element_values": {"R_poiseuille": 0.0, "C": 0.0}}],
        "chambers": [ch],
        "valves": [
            {"type": "ValveDiode", "name": "vin",
             "params": {**valve, "upstream_block": "up", "downstream_block": name}},
            {"type": "ValveDiode", "name": "vout",
             "params": {**valve, "upstream_block": name, "downstream_block": "down"}}],
        "junctions": [],
    }


def _run(config, names=None):
    """Run svZeroDSolver; return {variable: array} for the given variable
    names (all variables when None). Reading single variables avoids the
    full CSV result, whose repeated parsing fragments the heap in long
    sampling loops."""
    import svzerod
    if names is None:
        res = svzerod.simulate(config)
        return {k: g["y"].to_numpy() for k, g in res.groupby("name")}
    solver = svzerod.Solver(config)
    solver.run()
    return {n: np.array(solver.get_single_result(n)) for n in names}


def _volume_names(model, ch):
    n = ch["name"]
    return {"edpvr": ["Vc:" + n], "thin_sphere": ["radius:" + n], "one_fiber": ["radius:" + n],
            "thick_sphere": ["radius:" + n], "thin_cylinder": ["radius:" + n, "eps:" + n],
            "thick_cylinder": ["volume:" + n], "circadapt": ["volume:" + n]}[model]


def _volume(model, ch, out, V0):
    """Cavity volume from the block's geometry (algebraic in its unknowns)."""
    n = ch["name"]
    v = ch["values"]
    if model == "edpvr":
        return out["Vc:" + n]
    if model == "thin_sphere":
        return 4.0 / 3.0 * np.pi * (v["radius0"] + out["radius:" + n]) ** 3
    if model in ("one_fiber", "thick_sphere"):
        return 4.0 / 3.0 * np.pi * (v["Ri"] + out["radius:" + n]) ** 3
    if model == "thin_cylinder":
        return np.pi * (v["Ri"] + out["radius:" + n]) ** 2 * v["length"] * (1.0 + out["eps:" + n])
    if model in ("thick_cylinder", "circadapt"):
        return out["volume:" + n]
    raise ValueError(model)


def pv_curve(model, V0, Vw, material, V_max, n=61, alpha=(60.0, -60.0), edpvr=None,
             n_elem=None, strict=False):
    """Static P-V curve from V0 to V_max: arrays (V [m^3], P [Pa]).

    For V_max < V0 the chamber is deflated (suction branch)."""
    ch = chamber(model, V0, Vw, material, alpha=alpha, n_elem=n_elem, edpvr=edpvr)
    cfg = static_circuit(ch, V_max - V0, n=n, strict=strict)
    if model == "edpvr":
        # the elastance chamber starts from zero volume: give it V0
        cfg["initial_condition"] = {"Vc:" + ch["name"]: float(V0)}
    if model == "circadapt":
        cfg["initial_condition"] = {"volume:" + ch["name"]: float(V0)}
    out = _run(cfg, ["pressure:vin:" + ch["name"]] + _volume_names(model, ch))
    P = out["pressure:vin:" + ch["name"]]
    V = _volume(model, ch, out, V0)
    if model == "thick_cylinder":
        V = V.copy()
        V[0] = V0  # algebraic volume starts unset at t = 0
    return V, P


def pressure_at(model, V0, Vw, material, V, **kw):
    """Model pressure [Pa] at volumes V [m^3] (monotone interpolation of the
    static curve between V0 and the extreme volume, cubic in V)."""
    V = np.atleast_1d(np.asarray(V, float))
    lo, hi = V.min(), V.max()
    P = np.empty_like(V)
    from scipy.interpolate import PchipInterpolator
    for side in (hi, lo):
        mask = (V >= V0) if side == hi else (V < V0)
        if not mask.any():
            continue
        Vc, Pc = pv_curve(model, V0, Vw, material, side + 0.02 * (side - V0), **kw)
        order = np.argsort(Vc)
        Vc, Pc = Vc[order], Pc[order]
        keep = np.concatenate([[True], np.diff(Vc) > 0])
        P[mask] = PchipInterpolator(Vc[keep], Pc[keep])(V[mask])
    return P


def edpvr_pressure(V, V0, A, beta):
    """Exponential EDPVR P = A (exp(beta (V - V0)) - 1)."""
    return A * np.expm1(beta * (np.asarray(V) - V0))
