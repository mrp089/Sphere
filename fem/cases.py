"""svMultiPhysics input files for passive inflation of the idealized chambers."""
import os
import numpy as np
from svmp_io import write_mesh, write_fibers

HO_SVMP = ("a", "b", "a4f", "b4f", "a4s", "b4s", "afs", "bfs", "k")


def material_xml(m, indent="   "):
    """The constitutive model of a material dict as svMultiPhysics reads it,
    and its small-strain shear modulus: (mu, xml). Types: neoHookean (G: the
    isochoric neo-Hookean W = G/2 (I1bar - 3), nHK), Guccione (c, bf, bt,
    bfs) or HolzapfelOgden (the default; keys HO_SVMP)."""
    if m.get("type") == "neoHookean":
        # isochoric neo-Hookean W = G/2 (I1bar - 3), the incompressible
        # neo-Hookean solid of FEBio (silicone phantoms)
        return m["G"], f'{indent}<Constitutive_model type="nHK"> </Constitutive_model>\n'
    if m.get("type", "HolzapfelOgden") == "Guccione":
        # W = C/2 (exp(Q) - 1): small-strain shear modulus C/2 for bf = bt = bfs = 1
        return 0.5 * m["c"], (f'{indent}<Constitutive_model type="Guccione">\n'
                              + "".join(f"{indent}   <{t}> {float(m[t]):.17g} </{t}>\n" for t in ("c", "bf", "bt", "bfs"))
                              + f"{indent}</Constitutive_model>\n")
    ho = {t: float(m.get(t, 0.0)) for t in HO_SVMP}
    # exponents of terms that are off multiply a zero stiffness: set them
    # to 1 so that no 0/0 arises in a_i / (2 b_i)
    for a_, b_ in (("a4f", "b4f"), ("a4s", "b4s"), ("afs", "bfs")):
        if ho[a_] == 0.0 and ho[b_] == 0.0:
            ho[b_] = 1.0
    # small-strain shear modulus of the isotropic HO term
    return m["a"], (f'{indent}<Constitutive_model type="HolzapfelOgden">\n'
                    + "".join(f"{indent}   <{t}> {v:.17g} </{t}>\n" for t, v in ho.items())
                    + f"{indent}</Constitutive_model>\n")


def solver_xml(case):
    """case: dict(faces, fiber_files, material{HO keys}, n_steps, dt, density,
    symmetry {face: direction}, base {face: direction}, newton_tol, ls); with
    domains {id: material} and domain_file (a VTU with the cell array
    DOMAIN_ID), one material per domain in place of material."""
    m = case.get("material") or {}
    nu = 0.5     # exactly incompressible: no volumetric penalty
    mu, model = material_xml(m) if m else (1.0, "")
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
    if case.get("domain_file"):
        faces += f"  <Domain_file_path> mesh/{case['domain_file']} </Domain_file_path>\n"
    domains = ""
    for did, dm in sorted(case.get("domains", {}).items()):
        dmu, dmodel = material_xml(dm, indent="      ")
        domains += (f'   <Domain id="{int(did)}" >\n      <Density> {case["density"]:.17g} </Density>\n'
                    f"      <Elasticity_modulus> {2.0 * dmu * (1.0 + nu):.17g} </Elasticity_modulus>\n"
                    f"      <Poisson_ratio> {nu} </Poisson_ratio>\n{dmodel}   </Domain>\n")
    if domains:
        material = domains
    else:
        material = (f"   <Density> {case['density']:.17g} </Density>\n"
                    f"   <Elasticity_modulus> {E:.17g} </Elasticity_modulus>\n"
                    f"   <Poisson_ratio> {nu} </Poisson_ratio>\n{model}")

    def dirichlet(name, direction):
        return (f'   <Add_BC name="{name}" >\n      <Type> Dir </Type>\n      <Value> 0.0 </Value>\n'
                f"      <Effective_direction> {direction} </Effective_direction>\n"
                "      <Impose_on_state_variable_integral> true </Impose_on_state_variable_integral>\n"
                "   </Add_BC>\n")

    def robin(name, r):
        """r: stiffness [Pa/m] (all directions, no damping), or dict(k, c, normal,
        values): stiffness and damping [Pa s/m], along the normal only or in all
        directions, uniform or per node from the VTP file values (point arrays
        Stiffness and Damping in the face's node order)."""
        if not isinstance(r, dict):
            r = dict(k=r)
        normal = ("      <Apply_along_normal_direction> "
                  f"{'true' if r.get('normal') else 'false'} </Apply_along_normal_direction>\n")
        if r.get("values"):
            values = f"      <Spatial_values_file_path> {r['values']} </Spatial_values_file_path>\n"
        else:
            values = (f"      <Stiffness> {float(r['k']):.17g} </Stiffness>\n"
                      f"      <Damping> {float(r.get('c', 0.0)):.17g} </Damping>\n")
        return f'   <Add_BC name="{name}" >\n      <Type> Robin </Type>\n{values}{normal}   </Add_BC>\n'

    bcs = "".join(dirichlet(n, d) for n, d in case["dirichlet"].items())
    bcs += "".join(robin(n, k) for n, k in case.get("robin", {}).items())
    def pressure(face, dat, extra):
        return (f'   <Add_BC name="{face}" >\n      <Type> Neu </Type>\n'
                "      <Time_dependence> Unsteady </Time_dependence>\n"
                f"      <Temporal_values_file_path> {dat} </Temporal_values_file_path>\n"
                f"      <Ramp_function> {'true' if case.get('ramp', 'linear') == 'linear' else 'false'} </Ramp_function>\n"
                f"{extra}   </Add_BC>\n")

    endo = "".join(pressure(face, dat, "      <Follower_pressure_load> true </Follower_pressure_load>\n")
                   for face, dat in case.get("pressures", {"endo": "endo_pressure.dat"}).items())
    # energy-consistent base: the pressure of each cavity on the base, as a
    # traction that balances the pressure on its endocardium
    for name, e in case.get("energy_base", {}).items():
        extra = f"      <Energy_consistent_base_face> {e['endo']} </Energy_consistent_base_face>\n"
        if e.get("moment"):
            extra += "      <Energy_consistent_base_moment> true </Energy_consistent_base_moment>\n"
        if e.get("weights"):
            extra += (f"      <Energy_consistent_base_weights_file_path> {e['weights']} "
                      "</Energy_consistent_base_weights_file_path>\n")
        endo += pressure(name, case["pressures"][e["endo"]], extra)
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
{material}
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


def apex_base_coordinate(mesh, face="epi"):
    """Apico-basal coordinate xi of the nodes of a face (in the face's node
    order): 0 at the apex (the epicardial node farthest from the centroid of the
    base nodes), 1 at the height of that centroid, along the line through both;
    clipped to [0, 1]."""
    P = mesh["points"]
    cb = P[np.unique(mesh["faces"]["base"][0])].mean(axis=0)
    epi = np.unique(mesh["faces"]["epi"][0])
    apex = P[epi[np.argmax(np.linalg.norm(P[epi] - cb, axis=1))]]
    L = np.linalg.norm(cb - apex)
    nodes = np.unique(mesh["faces"][face][0])
    return np.clip((P[nodes] - apex) @ ((cb - apex) / L) / L, 0.0, 1.0)


def lv_rv_coordinate(mesh, face="epi"):
    """Left-to-right coordinate phi of the nodes of a face (in the face's node
    order): harmonic in the wall (linear tetrahedra on the corner nodes), 1 on
    the LV endocardium, -1 on the RV endocardium, zero normal derivative on the
    other faces; on the mid-edge nodes of the face the mean of their edge."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    tet = mesh["cells"][:, :4]
    used = np.unique(tet)
    loc = np.searchsorted(used, tet)
    X = mesh["points"][used]
    M = np.transpose(X[loc[:, 1:]] - X[loc[:, [0]]], (0, 2, 1))   # edge vectors as columns
    Minv = np.linalg.inv(M)
    G = np.concatenate([-Minv.sum(axis=1, keepdims=True), Minv], axis=1)   # gradients of the 4 shape functions
    vol = np.abs(np.linalg.det(M)) / 6.0
    Ke = vol[:, None, None] * np.einsum("eik,ejk->eij", G, G)
    n = len(used)
    K = coo_matrix((Ke.ravel(), (np.repeat(loc, 4, axis=1).ravel(), np.tile(loc, (1, 4)).ravel())),
                   shape=(n, n)).tocsr()
    phi = np.zeros(n)
    fixed = np.zeros(n, bool)
    for name, value in (("lv_endo", 1.0), ("rv_endo", -1.0)):
        on = np.isin(used, np.unique(mesh["faces"][name][0]))
        phi[on], fixed[on] = value, True
    free = ~fixed
    phi[free] = spsolve(K[free][:, free].tocsc(), -K[free][:, fixed] @ phi[fixed])
    conn = mesh["faces"][face][0]
    nodes = np.unique(conn)
    out = np.zeros(len(nodes))
    corner = np.unique(conn[:, :3])
    out[np.searchsorted(nodes, corner)] = phi[np.searchsorted(used, corner)]
    if conn.shape[1] == 6:   # mid-edge nodes of (0,1), (1,2), (2,0)
        c = np.searchsorted(nodes, conn)
        for m, (a, b) in zip((3, 4, 5), ((0, 1), (1, 2), (2, 0))):
            out[c[:, m]] = 0.5 * (out[c[:, a]] + out[c[:, b]])
    return np.clip(out, -1.0, 1.0)


def pericardium_scale(xi, m, phi=None):
    """Scale of the epicardial springs at the apico-basal coordinate xi.
    m: None or {"kind": "uniform"}: 1; {"kind": "apex_base", "xi_full", "xi_zero"}:
    1 up to xi_full, linear to 0 at xi_zero (Strocchi et al. 2020: full stiffness
    at the apex, none at the base); {"kind": "regions", "xi_eat", "ratio"}: 1 below
    xi_eat, ratio from there to the base (Fedele et al. 2023: pericardial fluid
    and epicardial adipose tissue); {"kind": "erf", "alpha", "z0", "ratio_rv",
    "ratio_min"}: s_lr s_ab (1 - ratio_min) + ratio_min with s_ab = (1 + erf(alpha
    (1 - xi - z0))) / 2 and s_lr = (phi + 1) / 2 (1 - ratio_rv) + ratio_rv, phi
    the left-to-right coordinate (lv_rv_coordinate; Brown et al. 2026, whose
    k_min / k_max is ratio_min)."""
    kind = (m or {}).get("kind", "uniform")
    if kind == "uniform":
        return np.ones_like(xi)
    if kind == "apex_base":
        x0, x1 = m["xi_full"], m["xi_zero"]
        return np.clip((x1 - xi) / (x1 - x0), 0.0, 1.0)
    if kind == "regions":
        return np.where(xi < m["xi_eat"], 1.0, m["ratio"])
    if kind == "erf":
        from scipy.special import erf
        s_ab = 0.5 * (1.0 + erf(m["alpha"] * (1.0 - xi - m["z0"])))
        s_lr = 0.5 * (phi + 1.0) * (1.0 - m["ratio_rv"]) + m["ratio_rv"]
        return s_lr * s_ab * (1.0 - m["ratio_min"]) + m["ratio_min"]
    raise ValueError(kind)


def write_robin_values(case_dir, mesh, face, name, stiffness, damping):
    """Per-node stiffness and damping of a Robin condition on a face, as
    svMultiPhysics reads them (VTP, point arrays Stiffness and Damping in the
    face's node order); returns the path relative to case_dir."""
    from svmp_io import write_vtp
    conn = mesh["faces"][face][0]
    used = np.unique(conn)
    tri = np.searchsorted(used, conn[:, :3])
    path = os.path.join("mesh", f"{name}_robin.vtp")
    write_vtp(os.path.join(case_dir, path), mesh["points"][used], tri,
              {"GlobalNodeID": (used + 1, "Int32"), "Stiffness": (np.asarray(stiffness, float), "Float64"),
               "Damping": (np.asarray(damping, float), "Float64")}, {})
    return path


def pericardium_bcs(case_dir, mesh, faces, epi):
    """Robin conditions on the epicardium: epi = dict(k_n, k_t=0, c_n=0, c_t=0,
    map=None) [Pa/m, Pa s/m]: springs and dashpots along the normal (k_n, c_n)
    and tangential to it (k_t, c_t), scaled per node by pericardium_scale. With
    k_t > 0 the condition is split into one in all directions (k_t, c_t) on the
    face epi and one along the normal (k_n - k_t, c_n - c_t) on a second name of
    the same face, epi_n (the generalized Robin condition of Regazzoni et al.
    2022). Returns the robin dict of the case."""
    m = epi.get("map")
    phi = lv_rv_coordinate(mesh) if (m or {}).get("kind") == "erf" else None
    s = pericardium_scale(apex_base_coordinate(mesh), m, phi)
    k_n, k_t = float(epi["k_n"]), float(epi.get("k_t", 0.0))
    c_n, c_t = float(epi.get("c_n", 0.0)), float(epi.get("c_t", 0.0))
    uniform = np.all(s == s[0])
    parts = [("epi", k_n, c_n, True)] if k_t == 0.0 else [("epi", k_t, c_t, False), ("epi_n", k_n - k_t, c_n - c_t, True)]
    robin = {}
    for name, k, c, normal in parts:
        faces[name] = faces["epi"]
        if uniform:
            robin[name] = dict(k=k * s[0], c=c * s[0], normal=normal)
        else:
            robin[name] = dict(values=write_robin_values(case_dir, mesh, "epi", name, k * s, c * s), normal=normal)
    return robin


def base_weights(mesh, endos, face="base"):
    """Weights of the energy-consistent base between the cavities, per node of
    the face in its node order: for one cavity 1; for two, w = xi on the first
    and 1 - xi on the second, with xi harmonic on the base (linear triangles on
    the corner nodes, mid-edge nodes the mean of their edge), 1 on the rim of
    the first endocardium (the nodes it shares with the base), 0 on the rim of
    the second, and zero normal derivative on the epicardial edge."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    conn = mesh["faces"][face][0]
    used = np.unique(conn)
    if len(endos) == 1:
        return {endos[0]: np.ones(len(used))}
    if len(endos) != 2:
        raise ValueError(endos)
    loc = np.searchsorted(used, conn)
    tri = loc[:, :3]
    X = mesh["points"][used]
    rows, cols, vals = [], [], []
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        u, v = X[tri[:, a]] - X[tri[:, c]], X[tri[:, b]] - X[tri[:, c]]
        cot = 0.5 * np.einsum("ij,ij->i", u, v) / np.linalg.norm(np.cross(u, v), axis=1)
        rows += [tri[:, a], tri[:, b], tri[:, a], tri[:, b]]
        cols += [tri[:, b], tri[:, a], tri[:, a], tri[:, b]]
        vals += [-cot, -cot, cot, cot]
    n = len(used)
    K = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    rim = [np.isin(used, np.unique(mesh["faces"][f][0])) for f in endos]
    corner = np.zeros(n, bool)
    corner[np.unique(tri)] = True
    fixed = corner & (rim[0] | rim[1])
    if not (np.any(corner & rim[0]) and np.any(corner & rim[1])):
        raise ValueError(f"base {face}: no rim of {endos}")
    xi = np.zeros(n)
    xi[rim[0]] = 1.0
    xi[rim[0] & rim[1]] = 0.5
    free = corner & ~fixed
    xi[free] = spsolve(K[free][:, free].tocsc(), -K[free][:, fixed] @ xi[fixed])
    if conn.shape[1] == 6:   # mid-edge nodes of (0,1), (1,2), (2,0)
        for m, (a, b) in zip((3, 4, 5), ((0, 1), (1, 2), (2, 0))):
            xi[loc[:, m]] = 0.5 * (xi[loc[:, a]] + xi[loc[:, b]])
    xi = np.clip(xi, 0.0, 1.0)
    return {endos[0]: xi, endos[1]: 1.0 - xi}


def energy_base_bcs(case_dir, mesh, faces, pressures, face="base", moment=False, weights="harmonic"):
    """Energy-consistent base (Regazzoni et al. 2022; for two ventricles,
    Piersanti et al. 2022): for each cavity a Neumann condition with its
    pressure on a second name of the base, base_<cavity>, whose traction
    p w |J F^-T N| v balances the pressure on its endocardium (svMultiPhysics
    Energy_consistent_base_face); weights w from base_weights, written as the
    point array Weight in the face's node order; weights="uniform": every
    cavity pulls on the whole base (as the fibrous skeleton that joins the
    valve rings would carry it). moment: the traction also balances the moment
    of the pressure on the endocardium (as a rigid cap would transmit it).
    Returns the energy_base dict of the case."""
    from svmp_io import write_vtp
    endos = [f for f in pressures if f in mesh["faces"]]
    if weights == "uniform":
        n = len(np.unique(mesh["faces"][face][0]))
        w = {e: np.ones(n) for e in endos}
    elif weights == "harmonic":
        w = base_weights(mesh, endos, face)
    else:
        raise ValueError(weights)
    conn = mesh["faces"][face][0]
    used = np.unique(conn)
    tri = np.searchsorted(used, conn[:, :3])
    out = {}
    for endo in endos:
        name = f"{face}_{endo.split('_')[0]}"
        faces[name] = faces[face]
        e = dict(endo=endo, moment=bool(moment))
        if np.any(w[endo] != 1.0):
            e["weights"] = os.path.join("mesh", f"{name}_weights.vtp")
            write_vtp(os.path.join(case_dir, e["weights"]), mesh["points"][used], tri,
                      {"GlobalNodeID": (used + 1, "Int32"), "Weight": (w[endo], "Float64")}, {})
        out[name] = e
    return out


def write_biv_case(case_dir, mesh, material, P_lv, P_rv, base="fixed", alpha=(60.0, -60.0),
                   n_steps=80, T=20.0, k_base=1e3, density=1.0, newton_tol=1e-7, ls=None, fibers=None,
                   ramp="linear", bc=None):
    """Passive inflation of a biventricular mesh with linear pressure ramps to
    P_lv on lv_endo and P_rv on rv_endo; base fixed or sliding (as in
    write_lv_case). fibers: {fiber, sheet} per element, by default those of
    the idealized geometry (biv_fibers). bc: in place of base, the pericardial
    and basal conditions dict(epi=dict(...) or None (pericardium_bcs),
    base=dict(kind="fixed" | "free" | "robin" | "energy", k, c)): the epicardium
    on springs, the base fixed, free, on springs in all directions or loaded by
    the energy-consistent traction of each cavity (energy_base_bcs), with k > 0
    also on springs in all directions."""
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
    robin, energy_base = {}, {}
    if bc is not None:
        dirichlet = {}
        if bc.get("epi"):
            robin.update(pericardium_bcs(case_dir, mesh, faces, bc["epi"]))
        kind = bc.get("base", {}).get("kind", "fixed")
        if kind == "fixed":
            dirichlet = {"base": "(1, 1, 1)"}
        elif kind == "robin":
            robin["base"] = dict(k=float(bc["base"]["k"]), c=float(bc["base"].get("c", 0.0)), normal=False)
        elif kind == "energy":
            energy_base = energy_base_bcs(case_dir, mesh, faces, pressures,
                                          moment=bc["base"].get("moment", False),
                                          weights=bc["base"].get("weights", "harmonic"))
            if bc["base"].get("k"):
                # springs in all directions on the base besides the traction of the
                # cavities: the atria and vessels that hold the base of a whole heart
                faces["base_springs"] = faces["base"]
                robin["base_springs"] = dict(k=float(bc["base"]["k"]), c=float(bc["base"].get("c", 0.0)),
                                             normal=False)
        elif kind != "free":
            raise ValueError(f"base condition {kind}")
    elif base == "fixed":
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
                ramp=ramp, energy_base=energy_base)
    write_solver(case_dir, case)
    return case


def write_whole_case(case_dir, wh, materials, pressures, n_steps=80, T=20.0, density=1.0, newton_tol=1e-7,
                     ls=None, ramp="linear", epi=None, k_springs=1e7, c_springs=0.0, stop_step=None):
    """Passive inflation of a whole four-chamber heart (whole.whole_heart: its
    points, cells, order, faces, domain, fibers and, for the pericardium,
    apex, axis and base_center): one svMultiPhysics domain per tissue with
    materials {tissue: material dict} (material_xml), pressure ramps to
    pressures {chamber: P_max [Pa]} on the whole surface of each loaded
    cavity (face cav_<chamber>, follower pressure; the other cavities stay
    unloaded), the pericardium on the ventricular epicardium (epi: dict(k_n,
    c_n, map) as in pericardium_bcs, map on the apico-basal coordinate
    whole.apex_base) and springs in all directions of stiffness k_springs
    [Pa/m] on the face springs (the rings that whole_heart names); no
    Dirichlet condition; stop_step ends the run at that step of the n_steps
    ramp. Returns the case dict."""
    from svmp_io import write_vtu, VTK_TET4, VTK_TET10
    import whole
    os.makedirs(case_dir, exist_ok=True)
    mdir = os.path.join(case_dir, "mesh")
    if not len(wh["faces"].get("springs", ((), ()))[0]):
        raise ValueError("no face springs: the heart would float")
    faces = write_mesh(dict(points=wh["points"], cells=wh["cells"], order=wh["order"], faces=wh["faces"]), mdir)
    dom = np.asarray(wh["domain"]).astype(int)
    write_vtu(os.path.join(mdir, "domains.vtu"), wh["points"], wh["cells"],
              VTK_TET10 if wh["order"] == 2 else VTK_TET4, {}, {"DOMAIN_ID": (dom, "Int32")})
    fiber_files = write_fibers(mdir, wh, {k: wh["fibers"][k] for k in ("fiber", "sheet")}, "cells")
    pres = {}
    for chamber, P in pressures.items():
        dat = f"cav_{chamber}_pressure.dat"
        with open(os.path.join(case_dir, dat), "w") as f:
            f.write(pressure_curve(T, P, ramp))
        pres[f"cav_{chamber}"] = dat
    robin = {}
    if epi:
        m = epi.get("map")
        phi = whole.lv_rv_coordinate(wh, "epi") if (m or {}).get("kind") == "erf" else None
        s = pericardium_scale(whole.apex_base(wh, "epi"), m, phi)
        k_n, c_n = float(epi["k_n"]), float(epi.get("c_n", 0.0))
        robin["epi"] = dict(values=write_robin_values(case_dir, wh, "epi", "epi", k_n * s, c_n * s), normal=True)
    robin["springs"] = dict(k=float(k_springs), c=float(c_springs), normal=False)
    tissues = {whole.TISSUES[d - 1] for d in np.unique(dom)}
    case = dict(faces=faces, fiber_files=fiber_files, material=None, domain_file="domains.vtu",
                domains={whole.DOMAIN[t]: materials[t] for t in sorted(tissues)}, n_steps=stop_step or n_steps,
                dt=T / n_steps,
                density=density, dirichlet={}, newton_tol=newton_tol, ls=ls or DEFAULT_LS,
                taylor_hood=wh["order"] == 2, robin=robin, pressures=pres, ramp=ramp)
    write_solver(case_dir, case)
    return case
