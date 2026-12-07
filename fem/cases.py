"""svMultiPhysics input files for passive inflation of the idealized chambers."""
import os
import numpy as np
from svmp_io import write_mesh, write_fibers

HO_SVMP = ("a", "b", "a4f", "b4f", "a4s", "b4s", "afs", "bfs", "k")


def solver_xml(case):
    """case: dict(faces, fiber_files, material{HO keys}, n_steps, dt, density,
    symmetry {face: direction}, base {face: direction}, newton_tol, ls)."""
    m = case["material"]
    nu = 0.5     # exactly incompressible: no volumetric penalty
    if m.get("type") == "neoHookean":
        # isochoric neo-Hookean W = G/2 (I1bar - 3), the incompressible
        # neo-Hookean solid of FEBio (silicone phantoms)
        mu = m["G"]
        model = '   <Constitutive_model type="nHK"> </Constitutive_model>\n'
    elif m.get("type", "HolzapfelOgden") == "Guccione":
        # W = C/2 (exp(Q) - 1): small-strain shear modulus C/2 for bf = bt = bfs = 1
        mu = 0.5 * m["c"]
        model = ('   <Constitutive_model type="Guccione">\n'
                 + "".join(f"      <{t}> {float(m[t]):.17g} </{t}>\n" for t in ("c", "bf", "bt", "bfs"))
                 + "   </Constitutive_model>\n")
    else:
        mu = m["a"]  # small-strain shear modulus of the isotropic HO term
        ho = {t: float(m.get(t, 0.0)) for t in HO_SVMP}
        # exponents of terms that are off multiply a zero stiffness: set them
        # to 1 so that no 0/0 arises in a_i / (2 b_i)
        for a_, b_ in (("a4f", "b4f"), ("a4s", "b4s"), ("afs", "bfs")):
            if ho[a_] == 0.0 and ho[b_] == 0.0:
                ho[b_] = 1.0
        model = ('   <Constitutive_model type="HolzapfelOgden">\n'
                 + "".join(f"      <{t}> {v:.17g} </{t}>\n" for t, v in ho.items())
                 + "   </Constitutive_model>\n")
    E = 2.0 * mu * (1.0 + nu)
    ls = case["ls"]
    ns_ls = "".join(f"      <{tag}> {ls[key]:.3g} </{tag}>\n" for key, tag in
                    (("ns_gm_max_iter", "NS_GM_max_iterations"), ("ns_cg_max_iter", "NS_CG_max_iterations"),
                     ("ns_gm_tol", "NS_GM_tolerance"), ("ns_cg_tol", "NS_CG_tolerance"),
                     ("abs_tol", "Absolute_tolerance")) if key in ls)
    # PETSc reads its solver and preconditioner from an options file next to solver.xml
    config = ("         <Configuration_file> petsc_options.txt </Configuration_file>\n"
              if ls.get("petsc_options") else "")
    faces = "".join(f'  <Add_face name="{n}">\n      <Face_file_path> mesh/{p} </Face_file_path>\n'
                    f"  </Add_face>\n" for n, p in case["faces"].items())
    faces += "".join(f"  <Fiber_direction_from_file_cells> mesh/{fp} </Fiber_direction_from_file_cells>\n"
                     for fp in case["fiber_files"])

    def dirichlet(name, direction):
        return (f'   <Add_BC name="{name}" >\n      <Type> Dir </Type>\n      <Value> 0.0 </Value>\n'
                f"      <Effective_direction> {direction} </Effective_direction>\n"
                "      <Impose_on_state_variable_integral> true </Impose_on_state_variable_integral>\n"
                "   </Add_BC>\n")

    def robin(name, k):
        return (f'   <Add_BC name="{name}" >\n      <Type> Robin </Type>\n'
                f"      <Stiffness> {k:.17g} </Stiffness>\n      <Damping> 0.0 </Damping>\n"
                "   </Add_BC>\n")

    bcs = "".join(dirichlet(n, d) for n, d in case["dirichlet"].items())
    bcs += "".join(robin(n, k) for n, k in case.get("robin", {}).items())
    endo = "".join(
        f'   <Add_BC name="{face}" >\n      <Type> Neu </Type>\n'
        "      <Time_dependence> Unsteady </Time_dependence>\n"
        f"      <Temporal_values_file_path> {dat} </Temporal_values_file_path>\n"
        f"      <Ramp_function> {'true' if case.get('ramp', 'linear') == 'linear' else 'false'} </Ramp_function>\n"
        "      <Follower_pressure_load> true </Follower_pressure_load>\n   </Add_BC>\n"
        for face, dat in case.get("pressures", {"endo": "endo_pressure.dat"}).items())
    ls = case["ls"]
    return f"""<?xml version="1.0" encoding="UTF-8" ?>
<svMultiPhysicsFile version="0.1">
<GeneralSimulationParameters>
  <Continue_previous_simulation> 0 </Continue_previous_simulation>
  <Number_of_spatial_dimensions> 3 </Number_of_spatial_dimensions>
  <Number_of_time_steps> {case['n_steps']} </Number_of_time_steps>
  <Time_step_size> {case['dt']:.17g} </Time_step_size>
  <Spectral_radius_of_infinite_time_step> {case.get("rho_inf", 0.05)} </Spectral_radius_of_infinite_time_step>
  <Searched_file_name_to_trigger_stop> STOP_SIM </Searched_file_name_to_trigger_stop>
  <Save_results_to_VTK_format> 1 </Save_results_to_VTK_format>
  <Name_prefix_of_saved_VTK_files> result </Name_prefix_of_saved_VTK_files>
  <Save_results_in_folder> results </Save_results_in_folder>
  <Increment_in_saving_VTK_files> 1 </Increment_in_saving_VTK_files>
  <Start_saving_after_time_step> 1 </Start_saving_after_time_step>
  <Increment_in_saving_restart_files> 1000 </Increment_in_saving_restart_files>
  <Convert_BIN_to_VTK_format> 0 </Convert_BIN_to_VTK_format>
  <Verbose> 1 </Verbose>
  <Warning> 1 </Warning>
  <Debug> 0 </Debug>
</GeneralSimulationParameters>

<Add_mesh name="msh" >
  <Mesh_file_path> mesh/mesh-complete.mesh.vtu </Mesh_file_path>
{faces}  <Mesh_scale_factor> 1.0 </Mesh_scale_factor>
</Add_mesh>

<Add_equation type="ustruct" >
   <Coupled> true </Coupled>
   <Min_iterations> 2 </Min_iterations>
   <Max_iterations> 25 </Max_iterations>
   <Tolerance> {case['newton_tol']:.3g} </Tolerance>
   <Use_taylor_hood_type_basis> {'true' if case.get('taylor_hood') else 'false'} </Use_taylor_hood_type_basis>
   <Density> {case['density']:.17g} </Density>
   <Elasticity_modulus> {E:.17g} </Elasticity_modulus>
   <Poisson_ratio> {nu} </Poisson_ratio>
{model}
   <Output type="Spatial" >
     <Displacement> true </Displacement>
     <Pressure> true </Pressure>
   </Output>

   <LS type="{ls['type']}" >
      <Linear_algebra type="{ls['algebra']}" >
         <Preconditioner> {ls['preconditioner']} </Preconditioner>
{config}      </Linear_algebra>
      <Tolerance> {ls['tol']:.3g} </Tolerance>
      <Max_iterations> {ls['max_iter']} </Max_iterations>
      <Krylov_space_dimension> {ls['krylov']} </Krylov_space_dimension>
{ns_ls}   </LS>

{endo}{bcs}</Add_equation>
</svMultiPhysicsFile>
"""


# GMRES with 300 Krylov vectors: with 100, the restarts stall on the sliding
# base (the first Newton step of a coarse ventricle needs 5e3 iterations
# with 300 vectors and does not converge in 1e5 with 100)
def write_solver(case_dir, case):
    """solver.xml and, for the PETSc linear algebra, petsc_options.txt."""
    with open(os.path.join(case_dir, "solver.xml"), "w") as f:
        f.write(solver_xml(case))
    if case["ls"].get("petsc_options"):
        # svMultiPhysics does not pass <Configuration_file> on to PETSc (ls.config
        # is never set), so PETSc reads the options from .petscrc in the working
        # directory, which PetscInitialize always reads
        for name in ("petsc_options.txt", ".petscrc"):
            with open(os.path.join(case_dir, name), "w") as f:
                f.write(case["ls"]["petsc_options"].strip() + "\n")


DEFAULT_LS = dict(type="GMRES", algebra="fsils", preconditioner="fsils", tol=1e-10,
                  max_iter=1000, krylov=300)


def pressure_curve(T, P, ramp="linear", n=2001, beyond=0.01):
    """Temporal values file (text) of svMultiPhysics for a pressure that rises
    from 0 at t = 0 to P at t = T.

    linear: two points, read with <Ramp_function> true.
    smooth: P r(t / Td) / r(T / Td) with r(s) = s - sin(2 pi s) / (2 pi), read as
    a Fourier series: svMultiPhysics represents data by their linear trend plus
    Fourier modes, and r is its trend plus one mode, so two coefficients
    reproduce it (up to the piecewise-linear sampling of n points). The data
    run to Td = (1 + beyond) T because svMultiPhysics wraps the time of a
    Fourier series periodically, which would apply the value at t = 0 at the
    final step if the data ended at T. The ramp starts like 6.6 P (t/T)^3, so
    the first load steps are tiny, rises twice as fast as the linear ramp at
    T / 2 and ends almost flat; fem.post.applied_values gives the pressures that
    svMultiPhysics applies."""
    if ramp == "linear":
        return f"2 1\n0.0 0.0\n{T:.17g} {P:.17g}\n"
    if ramp != "smooth":
        raise ValueError(ramp)

    def r(x):
        return x - np.sin(2.0 * np.pi * x) / (2.0 * np.pi)
    Td = (1.0 + beyond) * T
    x = np.linspace(0.0, 1.0, n)
    # svMultiPhysics takes the Fourier coefficients of the piecewise-linear
    # interpolant of the samples, which damps a sine sampled at spacing h by
    # (sin(pi h) / (pi h))^2: the samples carry the sine amplified by its inverse
    damp = np.sinc(1.0 / (n - 1)) ** 2
    v = P * (x - np.sin(2.0 * np.pi * x) / (2.0 * np.pi * damp)) / r(T / Td)
    v[0] = 0.0
    return f"{n} 2\n" + "".join(f"{Td * a:.17g} {b:.17g}\n" for a, b in zip(x, v))


def write_case(case_dir, mesh, material, fibers, dirichlet, P_max, n_steps=30, T=30.0,
               density=1.0, newton_tol=1e-9, ls=None, robin=None, extra_faces=None):
    """Taylor-Hood (P2-P1) for quadratic meshes, VMS-stabilized P1-P1 otherwise."""
    """Write mesh, fibers, pressure ramp and solver.xml; returns the case dict."""
    os.makedirs(case_dir, exist_ok=True)
    faces = write_mesh(mesh, os.path.join(case_dir, "mesh"))
    for alias, face in (extra_faces or {}).items():
        faces[alias] = faces[face]  # a second name for a face (e.g. two BCs)
    fiber_files = write_fibers(os.path.join(case_dir, "mesh"), mesh, fibers, "cells")
    with open(os.path.join(case_dir, "endo_pressure.dat"), "w") as f:
        f.write(f"2 1\n0.0 0.0\n{T:.17g} {P_max:.17g}\n")
    case = dict(faces=faces, fiber_files=fiber_files, material=material, n_steps=n_steps,
                dt=T / n_steps, density=density, dirichlet=dirichlet, newton_tol=newton_tol,
                ls=ls or DEFAULT_LS, taylor_hood=mesh["order"] == 2, robin=robin or {})
    write_solver(case_dir, case)
    return case


def element_centroids(mesh):
    return mesh["points"][mesh["cells"][:, :4]].mean(axis=1)


def sphere_fibers(mesh):
    """Fiber along e_phi (azimuthal), sheet along e_r, per element."""
    c = element_centroids(mesh)
    er = c / np.linalg.norm(c, axis=1)[:, None]
    ez = np.array([0.0, 0.0, 1.0])
    ephi = np.cross(ez, er)
    n = np.linalg.norm(ephi, axis=1)
    ephi[n < 1e-12] = [1.0, 0.0, 0.0]
    ephi /= np.linalg.norm(ephi, axis=1)[:, None]
    return {"fiber": ephi, "sheet": er}


def lv_coordinates(x, g):
    """Transmural coordinate t (0 endo, 1 epi) and the local basis of the
    ellipsoidal LV at points x: e_c circumferential (counterclockwise seen
    from the base), e_l longitudinal (apex to base) and the outward normal
    e_n = e_c x e_l, from the parametrization x = (rs sin u cos v,
    rs sin u sin v, rl cos u) with rs, rl linear in t (Land et al. 2015)."""
    rho = np.hypot(x[:, 0], x[:, 1])
    z = x[:, 2]

    def f(t):
        rs = g["rs_i"] + t * (g["rs_o"] - g["rs_i"])
        rl = g["rl_i"] + t * (g["rl_o"] - g["rl_i"])
        return (rho / rs) ** 2 + (z / rl) ** 2 - 1.0

    lo, hi = np.full(len(x), -0.5), np.full(len(x), 1.5)
    for _ in range(60):  # f decreases in t
        mid = 0.5 * (lo + hi)
        pos = f(mid) > 0.0
        lo[pos], hi[~pos] = mid[pos], mid[~pos]
    t = 0.5 * (lo + hi)
    rs = g["rs_i"] + t * (g["rs_o"] - g["rs_i"])
    rl = g["rl_i"] + t * (g["rl_o"] - g["rl_i"])
    u = np.arctan2(rho / rs, z / rl)
    v = np.arctan2(x[:, 1], x[:, 0])
    du = np.stack([rs * np.cos(u) * np.cos(v), rs * np.cos(u) * np.sin(v), -rl * np.sin(u)], 1)
    e_l = -du / np.linalg.norm(du, axis=1)[:, None]
    e_c = np.stack([-np.sin(v), np.cos(v), np.zeros_like(v)], 1)
    e_n = np.cross(e_c, e_l)
    return t, e_c, e_l, e_n


def lv_fibers(mesh, alpha_endo=60.0, alpha_epi=-60.0):
    """Helical fibers per element, f = cos(a) e_c + sin(a) e_l with the helix
    angle a linear in the transmural coordinate; sheets along the normal."""
    t, e_c, e_l, e_n = lv_coordinates(element_centroids(mesh), mesh["geometry"])
    a = np.radians(alpha_endo + np.clip(t, 0.0, 1.0) * (alpha_epi - alpha_endo))
    f = np.cos(a)[:, None] * e_c + np.sin(a)[:, None] * e_l
    return {"fiber": f, "sheet": e_n}


def write_lv_case(case_dir, mesh, material, P_max, base="fixed", alpha=(60.0, -60.0),
                  n_steps=80, T=20.0, k_base=1e3, **kw):
    """Passive inflation of an lv_ellipsoid mesh.

    base: "fixed" (all displacements zero, Land et al. 2015) or "sliding"
    (zero normal displacement; three one-element patches remove the rigid
    in-plane translations and the rotation about the axis, base_pins)."""
    fibers = lv_fibers(mesh, *alpha)
    if base == "fixed":
        return write_case(case_dir, mesh, material, fibers, {"base": "(1, 1, 1)"}, P_max,
                          n_steps=n_steps, T=T, **kw)
    if base == "sliding":
        pins = base_pins(mesh)
        dirichlet = {"base": "(0, 0, 1)"}
        dirichlet.update({name: d for name, (_, d) in pins.items()})
        for name, (face, _) in pins.items():
            mesh["faces"][name] = face
        return write_case(case_dir, mesh, material, fibers, dirichlet, P_max, n_steps=n_steps, T=T, **kw)
    raise ValueError(base)


def base_pins(mesh, axis_point=(0.0, 0.0), sector_deg=6.0):
    """Three one-element patches of the base that remove the in-plane rigid
    motions of a sliding base without restraining its expansion: on the +x
    and -x axes the y displacement is zero, on the +y axis the x
    displacement (the circumferential direction at each patch). Each patch
    is the base face nearest to the mid-radius of the base ring on that
    axis."""
    conn, parent = mesh["faces"]["base"]
    P = mesh["points"]
    c = P[conn[:, :3]].mean(axis=1)
    r = np.hypot(c[:, 0] - axis_point[0], c[:, 1] - axis_point[1])
    r_mid = 0.5 * (r.min() + r.max())
    out = {}
    for name, ang, d in (("pin_px", 0.0, "(0, 1, 0)"), ("pin_mx", np.pi, "(0, 1, 0)"),
                         ("pin_py", 0.5 * np.pi, "(1, 0, 0)")):
        # all base faces within a narrow sector about the axis
        th = np.arctan2(c[:, 1] - axis_point[1], c[:, 0] - axis_point[0])
        sel = np.abs(np.angle(np.exp(1j * (th - ang)))) < np.radians(sector_deg)
        if not sel.any():
            target = np.array([axis_point[0] + r_mid * np.cos(ang), axis_point[1] + r_mid * np.sin(ang)])
            sel = np.zeros(len(c), bool)
            sel[int(np.argmin(np.linalg.norm(c[:, :2] - target, axis=1)))] = True
        out[name] = ((conn[sel], parent[sel]), d)
    return out


def ellipsoid_coordinates(x, center, axes_i, axes_o):
    """Transmural coordinate t (0 on the inner, 1 on the outer ellipsoid,
    semi-axes linear in t) and the local basis at points x of a triaxial
    ellipsoidal wall x - c = (a sin u cos v, b sin u sin v, c cos u): e_c
    circumferential (counterclockwise about z), e_l longitudinal (apex to
    base), e_n = e_c x e_l outward."""
    x = np.asarray(x) - np.asarray(center)
    ai, ao = np.asarray(axes_i, float), np.asarray(axes_o, float)

    def level(t):
        ax = ai + t[:, None] * (ao - ai)
        return ((x / ax) ** 2).sum(axis=1) - 1.0

    lo, hi = np.full(len(x), -0.5), np.full(len(x), 1.5)
    for _ in range(60):  # the level decreases in t
        mid = 0.5 * (lo + hi)
        pos = level(mid) > 0.0
        lo[pos], hi[~pos] = mid[pos], mid[~pos]
    t = 0.5 * (lo + hi)
    ax = ai + t[:, None] * (ao - ai)
    xi = x / ax
    v = np.arctan2(xi[:, 1], xi[:, 0])
    u = np.arctan2(np.hypot(xi[:, 0], xi[:, 1]), xi[:, 2])
    du = np.stack([ax[:, 0] * np.cos(u) * np.cos(v), ax[:, 1] * np.cos(u) * np.sin(v),
                   -ax[:, 2] * np.sin(u)], 1)
    dv = np.stack([-ax[:, 0] * np.sin(v), ax[:, 1] * np.cos(v), np.zeros_like(v)], 1)
    e_l = -du / np.linalg.norm(du, axis=1)[:, None]
    e_c = dv / np.linalg.norm(dv, axis=1)[:, None]
    e_c -= np.einsum("ij,ij->i", e_c, e_l)[:, None] * e_l   # orthogonal for a triaxial wall
    e_c /= np.linalg.norm(e_c, axis=1)[:, None]
    e_n = np.cross(e_c, e_l)
    return t, e_c, e_l, e_n


def biv_fibers(mesh, alpha_endo=60.0, alpha_epi=-60.0):
    """Helical fibers of the idealized biventricular mesh: in the LV wall and
    septum (region 1) across the LV ellipsoids, in the RV free wall (region
    2) across the RV ellipsoids; helix angle linear in the transmural
    coordinate, sheets along the outward normal."""
    g = mesh["geometry"]
    c = element_centroids(mesh)
    f, n = np.zeros_like(c), np.zeros_like(c)
    for r, (center, ai, ao) in {1: ((0, 0, 0), (g["rs_i"], g["rs_i"], g["rl_i"]), (g["rs_o"], g["rs_o"], g["rl_o"])),
                                2: (g["rv_center"], g["rv_axes"], g["rv_axes_o"])}.items():
        sel = mesh["region"] == r
        t, e_c, e_l, e_n = ellipsoid_coordinates(c[sel], center, ai, ao)
        a = np.radians(alpha_endo + np.clip(t, 0.0, 1.0) * (alpha_epi - alpha_endo))
        f[sel] = np.cos(a)[:, None] * e_c + np.sin(a)[:, None] * e_l
        n[sel] = e_n
    return {"fiber": f, "sheet": n}


def write_phantom_case(case_dir, mesh, material, P_lv, P_rv, dirichlet, n_steps=80, T=20.0, density=1.0,
                       newton_tol=1e-7, ls=None):
    """Inflation of a silicone phantom (fem.febio): linear pressure ramps to
    P_lv on the face LVpressure and P_rv on RVpressure, the fixed faces of the
    FEBio model as Dirichlet conditions {face: "(x, y, z)"}; isotropic wall,
    no fibers."""
    os.makedirs(case_dir, exist_ok=True)
    faces = write_mesh(mesh, os.path.join(case_dir, "mesh"))
    pressures = {}
    for face, P in (("LVpressure", P_lv), ("RVpressure", P_rv)):
        dat = f"{face}.dat"
        with open(os.path.join(case_dir, dat), "w") as f:
            f.write(f"2 1\n0.0 0.0\n{T:.17g} {P:.17g}\n")
        pressures[face] = dat
    case = dict(faces=faces, fiber_files=[], material=material, n_steps=n_steps, dt=T / n_steps,
                density=density, dirichlet=dirichlet, newton_tol=newton_tol, ls=ls or DEFAULT_LS,
                taylor_hood=mesh["order"] == 2, robin={}, pressures=pressures)
    write_solver(case_dir, case)
    return case


def write_biv_case(case_dir, mesh, material, P_lv, P_rv, base="fixed", alpha=(60.0, -60.0),
                   n_steps=80, T=20.0, k_base=1e3, density=1.0, newton_tol=1e-7, ls=None, fibers=None,
                   ramp="linear"):
    """Passive inflation of a biventricular mesh with linear pressure ramps to
    P_lv on lv_endo and P_rv on rv_endo; base fixed or sliding (as in
    write_lv_case). fibers: {fiber, sheet} per element, by default those of
    the idealized geometry (biv_fibers)."""
    os.makedirs(case_dir, exist_ok=True)
    faces = write_mesh(mesh, os.path.join(case_dir, "mesh"))
    if fibers is None:
        fibers = biv_fibers(mesh, *alpha)
    fiber_files = write_fibers(os.path.join(case_dir, "mesh"), mesh,
                               {k: fibers[k] for k in ("fiber", "sheet")}, "cells")
    pressures = {}
    for face, P in (("lv_endo", P_lv), ("rv_endo", P_rv)):
        dat = f"{face}_pressure.dat"
        with open(os.path.join(case_dir, dat), "w") as f:
            f.write(pressure_curve(T, P, ramp))
        pressures[face] = dat
    robin = {}
    if base == "fixed":
        dirichlet = {"base": "(1, 1, 1)"}
    elif base == "sliding":
        dirichlet = {"base": "(0, 0, 1)"}
        faces["base_spring"] = faces["base"]
        robin = {"base_spring": k_base}
    else:
        raise ValueError(base)
    case = dict(faces=faces, fiber_files=fiber_files, material=material, n_steps=n_steps,
                dt=T / n_steps, density=density, dirichlet=dirichlet, newton_tol=newton_tol,
                ls=ls or DEFAULT_LS, taylor_hood=mesh["order"] == 2, robin=robin, pressures=pressures,
                ramp=ramp)
    write_solver(case_dir, case)
    return case
