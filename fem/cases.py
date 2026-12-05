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
    if m.get("type", "HolzapfelOgden") == "Guccione":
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
    endo = ('   <Add_BC name="endo" >\n      <Type> Neu </Type>\n'
            "      <Time_dependence> Unsteady </Time_dependence>\n"
            "      <Temporal_values_file_path> endo_pressure.dat </Temporal_values_file_path>\n"
            "      <Ramp_function> true </Ramp_function>\n"
            "      <Follower_pressure_load> true </Follower_pressure_load>\n   </Add_BC>\n")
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
      </Linear_algebra>
      <Tolerance> {ls['tol']:.3g} </Tolerance>
      <Max_iterations> {ls['max_iter']} </Max_iterations>
      <Krylov_space_dimension> {ls['krylov']} </Krylov_space_dimension>
   </LS>

{endo}{bcs}</Add_equation>
</svMultiPhysicsFile>
"""


DEFAULT_LS = dict(type="GMRES", algebra="fsils", preconditioner="fsils", tol=1e-10,
                  max_iter=1000, krylov=100)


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
    with open(os.path.join(case_dir, "solver.xml"), "w") as f:
        f.write(solver_xml(case))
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
    (zero normal displacement, plus a weak in-plane spring k_base [Pa/m] on
    the base that removes the rigid in-plane translations and the rotation
    about the axis)."""
    fibers = lv_fibers(mesh, *alpha)
    if base == "fixed":
        return write_case(case_dir, mesh, material, fibers, {"base": "(1, 1, 1)"}, P_max,
                          n_steps=n_steps, T=T, **kw)
    if base == "sliding":
        return write_case(case_dir, mesh, material, fibers, {"base": "(0, 0, 1)"}, P_max,
                          n_steps=n_steps, T=T, robin={"base_spring": k_base},
                          extra_faces={"base_spring": "base"}, **kw)
    raise ValueError(base)
