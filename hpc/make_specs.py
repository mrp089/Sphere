"""Specifications of the 3D runs of tiers 1 and 2 (one JSON file per case).

    python hpc/make_specs.py <out_dir>

Tier 1: thick-walled sphere octants with the isotropic wall (exact solution
known) for mesh and time-step convergence and three wall thicknesses, and
the passive inflation benchmark of Land et al. (2015, problem 2).
Tier 2: truncated ellipsoidal left ventricles with V0 = 50 mL, three aspect
ratios, three wall-to-cavity volume ratios, walls A and B, fixed and sliding
base.
Tier 3: the imaged biventricular hearts, walls A and B, base fixed.
Tier c4: the whole four-chamber hearts, walls A and B, five loads (and the
cost test of one heart, cost_*).
UQ study (one 3D run calibrates a reduced model): the fixed-base ventricles
of tier 2 and the imaged hearts again with the wall law's exponents scaled by
k = 2^(n/6) (names ..._km<n> and ..._kp<n>), two runs with the
stiffnesses doubled (..._c2) that check P(V; c) = c P(V; 1), and two with
the wall law unchanged (..._k0) that check that the code reproduces tier 2;
once analysis/uq_check.py has drawn them (results/uq/check_draws.csv), the
runs uqchk_* that check the 3D posterior of the UQ study.
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "fem"))
from meshes import ellipsoid_volume  # noqa: E402

MMHG = 133.322387415
# Holzapfel-Ogden walls [Pa]: A isotropic, B with fibers (helix +60/-60 deg)
WALLS = {"A": {"a": 1000.0, "b": 4.0},
         "B": {"a": 500.0, "b": 4.0, "a4f": 1000.0, "b4f": 4.0}}
P_MAX = 30.0 * MMHG


def sphere(name, x, h, n_steps=80, Ri=0.025, wall="A"):
    return dict(name=name, tier=1, kind="sphere_octant", Ri=Ri, Re=Ri * (1.0 + x) ** (1.0 / 3.0),
                h=h, material=WALLS[wall], wall=wall, x=x, P_max=P_MAX, n_steps=n_steps, T=20.0)


def lv_geometry(V0, x, aspect, zeta):
    """Endocardial semi-axes from V0, aspect = rl/rs and the base height
    zeta = z_b/rl_i; uniform wall thickness t from Vw = x V0."""
    f = zeta - zeta**3 / 3.0 + 2.0 / 3.0
    rs = (V0 / (np.pi * aspect * f)) ** (1.0 / 3.0)
    rl, z_b = aspect * rs, zeta * aspect * rs
    t = brentq(lambda t: ellipsoid_volume(rs + t, rl + t, z_b) - (1.0 + x) * V0, 1e-5, 2.0 * rl)
    return dict(rs_i=rs, rl_i=rl, rs_o=rs + t, rl_o=rl + t, z_b=z_b, t=t)


def lv(name, V0, x, aspect, wall, base, zeta=0.3, h=None, n_steps=80):
    g = lv_geometry(V0, x, aspect, zeta)
    h = h or float(np.clip(g["t"] / 3.5, 1.5e-3, 3e-3))
    return dict(name=name, tier=2, kind="lv_ellipsoid", **{k: g[k] for k in ("rs_i", "rl_i", "rs_o", "rl_o", "z_b")},
                t_wall=g["t"], h=h, material=WALLS[wall], wall=wall, base=base, alpha=[60.0, -60.0],
                x=x, aspect=aspect, zeta=zeta, V0_target=V0, P_max=P_MAX, n_steps=n_steps, T=20.0)


def biv(name, wall, load, h=2.5e-3, n_steps=80, base="fixed"):
    """Idealized biventricular heart: the LV of aspect 2 and Vw/V0 = 2 (wall
    and septum) with a right ventricle wrapped around it (fem/meshes.py
    biv_idealized); load lv: P_lv to 30 mmHg with P_rv = 0, both: P_rv =
    P_lv / 3."""
    g = lv_geometry(50e-6, 2.0, 2.0, 0.3)
    P_rv = {"lv": 0.0, "both": P_MAX / 3.0}[load]
    return dict(name=name, tier=2, kind="biv_idealized", **{k: g[k] for k in ("rs_i", "rl_i", "rs_o", "rl_o", "z_b")},
                rv_center=[0.018, 0.0, 0.0], rv_axes=[0.0265, 0.038, 0.044], t_rv=0.004, h=h,
                material=WALLS[wall], wall=wall, base=base, alpha=[60.0, -60.0], load=load, x=2.0,
                aspect=2.0, zeta=0.3, P_lv_max=P_MAX, P_rv_max=P_rv, P_max=P_MAX, n_steps=n_steps, T=20.0)


# tier 3: ventricles of the patient-specific meshes prepared by
# hpc/prepare_patient.py (data/patients/<heart>.npz on the machine that runs
# the cases, passed as --data or $PATIENT_DATA)
PATIENTS = ("rodero_05", "rodero_12", "rodero_18", "strocchi_10", "strocchi_11", "strocchi_23",
            "ukb_female_age_58_bmi_50", "ukb_female_age_80_bmi_18", "ukb_male_age_54_bmi_40",
            "ukb_male_age_80_bmi_30", "eva")


def patient(name, heart, wall, n_steps=80):
    """Both cavities loaded (P_rv = P_lv / 3 up to 30 mmHg in the LV), base
    fixed where the ventricles met the rest of the heart (the rings at the
    valves). The pressures rise along the smooth ramp of fem.cases.pressure_curve:
    with the linear ramp, the first step (0.4 mmHg) already deforms the unstressed,
    soft wall so much (17 mm on the free wall of the right ventricle after one
    Newton iteration, eva) that Newton's method diverges; the smooth ramp starts
    with steps of hundredths of a pascal."""
    return dict(name=name, tier=3, kind="biv_patient", mesh=heart + ".npz", heart=heart,
                material=WALLS[wall], wall=wall, base="fixed", load="both", P_lv_max=P_MAX,
                P_rv_max=P_MAX / 3.0, P_max=P_MAX, n_steps=n_steps, T=20.0, ramp="smooth")


# cohort of published hearts (all public imaged hearts and a sample of the UK
# Biobank group means; hpc/prepare_cohort.py writes data/cohort3/hearts.json
# once the meshes are prepared): the protocol of tier 3 with three loads
COHORT_LOADS = {"both": (1.0, 1.0 / 3.0), "lv": (1.0, 0.0), "rv": (0.0, 1.0 / 3.0)}


# pericardial and basal boundary conditions (fem.cases.write_biv_case, bc = dict(epi,
# base)): the published pericardial models tested on the idealized heart, springs
# on the epicardium as published, adapted to the ventricles alone (the dashpots
# carry no force in quasi-static inflation and are left out) [Pa/m], and the
# closures of the cut base; the cohort runs COHORT_MODEL with COHORT_CLOSURE.
EPI_MODELS = {
    # Pfaller et al. 2019: springs along the normal, uniform over the epicardium
    "pf19": dict(k_n=2e5),
    # Strocchi et al. 2020: along the normal, 50 kPa/mm at the apex, none at the base
    "st20": dict(k_n=5e7, map=dict(kind="apex_base", xi_full=0.6, xi_zero=1.0)),
    # Fedele et al. 2023: along the normal, pericardial fluid 2e5, adipose tissue at the base 2e2
    "fe23": dict(k_n=2e5, map=dict(kind="regions", xi_eat=0.8, ratio=1e-3)),
    # Regazzoni et al. 2022, Piersanti et al. 2022: normal 2e5, tangential 2e4
    "re22": dict(k_n=2e5, k_t=2e4),
    # Brown et al. 2024 (svMultiPhysics): along the normal 1e8
    "br24": dict(k_n=1e8),
    # Brown et al. 2026 (truncated BiV): along the normal 1e3 to 1e7, falling from the apex (erf,
    # half at 30 % of the height) and from the LV to the RV (a tenth)
    "br26": dict(k_n=1e7, map=dict(kind="erf", alpha=5.0, z0=0.7, ratio_rv=0.1, ratio_min=1e-4)),
    # contact with the pericardial sac (Fritz et al. 2014), adipose tissue at the base free: stiff
    # springs along the normal (penalty 5e7)
    "contact": dict(k_n=5e7, map=dict(kind="regions", xi_eat=0.8, ratio=0.0)),
}
# closures of the base. ecb: the pressure of each cavity pulls on the base as the
# energy-consistent traction of Regazzoni et al. (2022), with the weights of Piersanti
# et al. (2022) that split the base between the ventricles, balancing the force and,
# our addition, the moment of the pressure on the endocardium (the split weights
# alone leave a moment that tilts the heart by some 35 degrees at full load), plus
# springs in all directions where vessels and atria held the base, those of Brown et
# al. (2026) on the valve plane. ecb6: their tenfold stiffer base; ecbu: every
# cavity pulls on the whole base. Without the traction nothing carries the pressure
# on the missing cap: the heart is pushed towards the apex and shortens as it fills,
# or the RV collapses under a stiff pericardium (sp5), unless the springs nearly
# hold the base (sp6, the stiffer base of Brown et al. 2026). pub22: Piersanti's
# closure as published (no moment, no springs).
BASE_SPRINGS = 1e5
BASE_CLOSURES = {
    "ecb": dict(kind="energy", moment=True, weights="harmonic", k=BASE_SPRINGS),
    "ecb6": dict(kind="energy", moment=True, weights="harmonic", k=1e6),
    "ecbu": dict(kind="energy", moment=True, weights="uniform", k=BASE_SPRINGS),
    "sp5": dict(kind="robin", k=1e5),
    "sp6": dict(kind="robin", k=1e6),
    "pub22": dict(kind="energy", moment=False, weights="harmonic"),
}
COHORT_CLOSURE = "ecb"
# the one pericardium of the cohort: Brown et al. (2026), made for truncated
# biventricular models in svMultiPhysics. On the idealized heart (h = 6 mm, 30/10
# mmHg, closure ecb) it holds the apex and lets the base and the RV free wall
# move (base up 8 mm, tilt 2.5 deg); the uniform soft springs of pf19 let the
# truncated heart turn (tilt 25 deg: in the whole heart of Pfaller et al. the
# vessels held it), st20 and contact pin the lower 60-80 % of the epicardium so
# that the RV hardly fills without atria to make room, fe23 needs a tenfold
# stiffer base and re22 resists sliding (tangential springs)
COHORT_MODEL = "br26"
BC_MODELS = {COHORT_MODEL: dict(epi=EPI_MODELS[COHORT_MODEL], base=BASE_CLOSURES[COHORT_CLOSURE])}
# check of the cohort's boundary conditions before the whole cohort: eva and
# one heart of each group (Strocchi CT, Rodero CT, Rodero shape-model mean, UK Biobank)
CHECK_HEARTS = ("eva", "strocchi_10", "rodero_12", "rodero_ssm_average", "ukb_male_age_60_bmi_26")


def cohort(name, heart, wall, load, bc="fixed", n_steps=80, closure=COHORT_CLOSURE):
    """A heart of the published cohort, the imaged geometry unstressed, smooth
    ramp: both cavities (P_rv = P_lv / 3 up to 30 mmHg in the LV), the LV alone
    (P_rv = 0) or the RV alone (to 10 mmHg, as in the loading of both); bc: the
    rings at the valves fixed (protocol of tier 3) or one of EPI_MODELS with the
    base closure of BASE_CLOSURES."""
    f_lv, f_rv = COHORT_LOADS[load]
    out = dict(patient(name, heart, wall, n_steps), tier="c3", load=load, P_lv_max=f_lv * P_MAX,
               P_rv_max=f_rv * P_MAX, P_max=max(f_lv, f_rv) * P_MAX)
    if bc != "fixed":
        out.update(bc_model=bc, bc_closure=closure, bc=dict(epi=EPI_MODELS[bc], base=BASE_CLOSURES[closure]))
    return out


# whole four-chamber hearts (tier c4): the Strocchi and Rodero hearts remeshed whole
# at 3 mm (hpc/mesh_whole.py, data/cohort4/hearts.json), one domain per tissue
# (fem/whole.py) with the materials and boundary conditions published with these
# meshes (Strocchi et al. 2020, PLoS ONE and J Biomech): the ventricles of wall A or
# B, the atria of wall A's isotropic law (as the atrial reduced models meet it), the
# other tissues incompressible neo-Hookean, W = c (I1 - 3) with c in kPa below
# (svMultiPhysics' nHK: shear modulus 2c); springs along the normal on the
# ventricular epicardium (st20) and springs in all directions of 10 kPa/mm on the
# rings of the right pulmonary veins and the superior vena cava. Loads: each
# ventricle and atrium alone and both ventricles (P_rv = P_lv / 3), the atria to
# 15 mmHg.
WHOLE_NEOHOOKEAN_KPA = {"aorta": 26.66, "pulmonary artery": 3.7, "rings": 7.45, "valve planes": 1000.0,
                        "vein planes": 1000.0}
WHOLE_LOADS = {"lv": {"LV": 1.0}, "rv": {"RV": 1.0 / 3.0}, "both": {"LV": 1.0, "RV": 1.0 / 3.0},
               "la": {"LA": 0.5}, "ra": {"RA": 0.5}}       # times P_MAX (30 mmHg)
WHOLE_SPRINGS = 1e7                                         # Pa/m: 10 kPa/mm


def whole_materials(wall):
    m = {"LV": WALLS[wall], "RV": WALLS[wall], "LA": WALLS["A"], "RA": WALLS["A"]}
    m.update({t: {"type": "neoHookean", "G": 2.0 * c * 1e3} for t, c in WHOLE_NEOHOOKEAN_KPA.items()})
    return m


def whole_heart(name, heart, wall, load, h_mm=3, n_steps=80):
    """A whole four-chamber heart (tier c4), smooth ramp to the load's pressures."""
    P = {ch: f * P_MAX for ch, f in WHOLE_LOADS[load].items()}
    return dict(name=name, tier="c4", kind="whole_heart", heart=heart, mesh=f"{heart}_whole_{h_mm:g}mm.npz",
                h_mm=h_mm, wall=wall, load=load, materials=whole_materials(wall), pressures=P, P_max=max(P.values()),
                epi=EPI_MODELS["st20"], k_springs=WHOLE_SPRINGS, springs=["right_pv", "svc"], alpha=[60.0, -60.0],
                n_steps=n_steps, T=20.0, ramp="smooth", ls=PETSC_VARIANTS["pfs4"])


# silicone phantoms of Kolawole et al. (2023): folder of each in the data archive
PHANTOMS = {"Mg1_s1": "TR13122v2_20%184", "Mg1_s2": "TR13122v2_25%184", "Mg1_s3": "TR13122v2_30%184",
            "Mg2_s1": "TR13121v3_20%184"}


def phantom(label, n_steps=80):
    """FEBio model of one phantom (geometry, incompressible neo-Hookean wall,
    fixed faces) inflated to 1.5 times the pressures of its final load state."""
    return dict(name=f"t4_phantom_{label}", tier=4, kind="phantom", folder=PHANTOMS[label],
                phantom=label.replace("_", ","), material={"type": "neoHookean"}, pressure_factor=1.5,
                n_steps=n_steps, T=20.0)


def scaled(material, c=1.0, k=1.0):
    """The wall law with all stiffnesses times c and all exponents times k
    (as rom/inference.py scales the reduced models)."""
    m = dict(material)
    for key in ("a", "a4f", "a4s", "afs"):
        if key in m:
            m[key] = m[key] * c
    for key in ("b", "b4f", "b4s", "bfs"):
        if key in m:
            m[key] = m[key] * k
    return m


# UQ study: exponent factors k = 2^(n/6) of the 3D reference runs
UQ_N_LV = (-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6)   # idealized: k from 0.5 to 2
UQ_N_HEART = (2, 3, 4, 5)                              # imaged hearts: k from 1.26 to 1.78


# linear solvers under test: GMRES with a looser tolerance, and the bi-partitioned
# (NS) solver of FSILS for the velocity-pressure system
LS_VARIANTS = {
    "g6": dict(tol=1e-6),
    "ns": dict(type="NS", tol=1e-6, max_iter=100, krylov=100, ns_gm_max_iter=20, ns_cg_max_iter=500,
               ns_gm_tol=1e-4, ns_cg_tol=1e-4),
}


# PETSc: FGMRES with a block preconditioner for the velocity-pressure system
# (Schur complement with the diagonal approximation selfp, Liu and Marsden
# 2019), BoomerAMG on the velocity block (their settings) and Jacobi on the
# Schur complement; the outer tolerance coarse, the Newton tolerance unchanged.
# The tolerances of the KSP must come from these options: svMultiPhysics
# (ac0769c, petsc_impl.cpp) hands PETSc the lsType defaults relTol = 0 and
# absTol = 1e-8, whatever <Tolerance> and <Absolute_tolerance> of the linear
# solver say (they set only FSILS.RI). With those, a solve ends at an absolute
# residual of 1e-8, so that Newton stalls just above its relative tolerance
# once the residual is that small, and without the absolute tolerance it runs
# to the iteration limit every time.
PETSC_FIELDSPLIT = """
-ksp_type fgmres
-ksp_gmres_restart 200
-ksp_rtol {rtol:.3g}
-ksp_atol 1e-50
-ksp_max_it {max_iter}
-ksp_converged_reason
-pc_type fieldsplit
-pc_fieldsplit_type schur
-pc_fieldsplit_schur_fact_type {fact}
-pc_fieldsplit_schur_precondition selfp
-fieldsplit_0_ksp_type preonly
-fieldsplit_0_pc_type hypre
-fieldsplit_0_pc_hypre_type boomeramg
-fieldsplit_0_pc_hypre_boomeramg_coarsen_type HMIS
-fieldsplit_0_pc_hypre_boomeramg_interp_type ext+i
-fieldsplit_0_pc_hypre_boomeramg_truncfactor 0.3
-fieldsplit_0_pc_hypre_boomeramg_strong_threshold 0.5
-fieldsplit_0_pc_hypre_boomeramg_P_max 5
-fieldsplit_0_pc_hypre_boomeramg_agg_nl 2
-fieldsplit_1_ksp_type preonly
-fieldsplit_1_pc_type jacobi
"""


# inner Krylov solves of the two blocks to a loose tolerance instead of one
# preconditioner application each (the outer FGMRES allows a varying preconditioner)
PETSC_INNER_GMRES = """
-fieldsplit_0_ksp_type gmres
-fieldsplit_0_ksp_rtol 1e-2
-fieldsplit_0_ksp_max_it 30
-fieldsplit_1_ksp_type gmres
-fieldsplit_1_ksp_rtol 1e-2
-fieldsplit_1_ksp_max_it 30
"""


def petsc_ls(rtol, fact="upper", max_iter=500, inner=False):
    opts = PETSC_FIELDSPLIT.format(fact=fact, rtol=rtol, max_iter=max_iter)
    if inner:
        opts = "\n".join(l for l in opts.splitlines() if not l.endswith("_ksp_type preonly")) + PETSC_INNER_GMRES
    return dict(type="GMRES", algebra="petsc", preconditioner="petsc-jacobi", tol=rtol, max_iter=max_iter,
                krylov=200, petsc_options=opts)


PETSC_VARIANTS = {"pfs4": petsc_ls(1e-4), "pfs6": petsc_ls(1e-6), "pff4": petsc_ls(1e-4, fact="full"),
                  "pfg4": petsc_ls(1e-4, inner=True)}

# direct solves: LU of the whole displacement-pressure system by MUMPS (analysis in
# parallel with ParMETIS, twice the default workspace for pivoting), so that every
# Newton step is exact. It tells a failing iterative solver from a failing model: the
# whole hearts' solves with pfs4 all stopped at their iteration limit.
PETSC_MUMPS = """
-ksp_type preonly
-ksp_converged_reason
-pc_type lu
-pc_factor_mat_solver_type mumps
-mat_mumps_icntl_14 200
-mat_mumps_icntl_28 2
-mat_mumps_icntl_29 2
"""
PETSC_DIRECT = dict(type="GMRES", algebra="petsc", preconditioner="petsc-jacobi", tol=1e-8, max_iter=10, krylov=10,
                    petsc_options=PETSC_MUMPS)


def uq_tag(n):
    return f"k{'p' if n > 0 else 'm'}{abs(n)}"


# The exact 3D posterior needs P(V; 1, k) at the data volumes of every k in
# its bulk. Data from the truths k = 2^(-3/6) and 2^(3/6) (at c = 1, to
# 30 mmHg) reach volumes that the runs one and two steps stiffer than the truth
# (n = -2, -1 and 4, 5) reach only beyond 30 mmHg (about 45 to 56 and 56 to
# 88 mmHg by the corrected thick sphere): those runs go further, with more
# steps. Every pressure of the spec is scaled alike (the right ventricle keeps
# a third of the left).
UQ_EXTEND = {-2: (70.0, 120), -1: (110.0, 120), 4: (70.0, 120), 5: (110.0, 120)}   # mmHg, load steps


def uq_variant(base, name, c=1.0, n=0):
    """A copy of the spec base with the wall law scaled by c and k = 2^(n/6)."""
    k = 2.0 ** (n / 6.0)
    out = dict(base, name=name, tier="uq", base_case=base["name"], c_factor=c, k_factor=k, k_n=n,
               material=scaled(base["material"], c, k))
    out["ls"] = PETSC_VARIANTS["pfs4"]   # every UQ run with the PETSc solver
    if n in UQ_EXTEND:
        p, steps = UQ_EXTEND[n]
        f = p * MMHG / base["P_max"]
        for key in ("P_max", "P_lv_max", "P_rv_max"):
            if key in base:
                out[key] = base[key] * f
        out["n_steps"] = steps
    return out


def specs():
    out = []
    # tier 1: mesh and time-step convergence at x = 2, and three thicknesses
    for h in (4e-3, 2.8e-3, 2e-3, 1.4e-3):
        out.append(sphere(f"t1_sphere_x2_h{h*1e3:.1f}", 2.0, h))
    out.append(sphere("t1_sphere_x2_h2.0_n160", 2.0, 2e-3, n_steps=160))
    for x in (1.0, 4.0):
        out.append(sphere(f"t1_sphere_x{x:g}_h2.0", x, 2e-3))
    # Land et al. (2015) problem 2: isotropic Guccione wall, base fixed, 10 kPa
    land = dict(tier=1, kind="lv_ellipsoid", rs_i=7e-3, rl_i=17e-3, rs_o=10e-3, rl_o=20e-3, z_b=5e-3,
                material={"type": "Guccione", "c": 10e3, "bf": 1.0, "bt": 1.0, "bfs": 1.0},
                base="fixed", P_max=10e3, n_steps=80, T=20.0)
    for h in (2e-3, 1.4e-3, 1e-3):
        out.append(dict(name=f"t1_land_p2_h{h*1e3:.1f}", h=h, **land))
    # tier 2: idealized left ventricles
    for aspect in (1.5, 2.0, 2.5):
        for x in (1.0, 2.0, 3.0):
            for wall in ("A", "B"):
                for base in ("fixed", "sliding"):
                    out.append(lv(f"t2_lv_a{aspect:g}_x{x:g}_{wall}_{base}", 50e-6, x, aspect, wall, base))
    # tier 2: idealized biventricular hearts (TriSeg and the septum)
    for load in ("lv", "both"):
        for wall in ("A", "B"):
            out.append(biv(f"t2_biv_{load}_{wall}", wall, load))
    # tier 3: patient-specific ventricles
    for heart in PATIENTS:
        for wall in ("A", "B"):
            # FSILS's GMRES stalls or diverges on the imaged hearts: PETSc
            out.append(dict(patient(f"t3_{heart}_{wall}", heart, wall), ls=PETSC_VARIANTS["pfs4"]))
    # cohort of published hearts, once prepared
    hearts = os.path.join(HERE, "..", "data", "cohort3", "hearts.json")
    if os.path.exists(hearts):
        for heart in json.load(open(hearts))["hearts"]:
            for wall in ("A", "B"):
                for load in COHORT_LOADS:
                    for bc in BC_MODELS:
                        out.append(dict(cohort(f"c3_{heart}_{wall}_{load}_{bc}", heart, wall, load, bc),
                                        ls=PETSC_VARIANTS["pfs4"]))
    # whole four-chamber hearts, once remeshed; the cost test (cost_*): strocchi_10 at 3 mm
    # with every load and at 2 mm with the LV loaded
    hearts4 = os.path.join(HERE, "..", "data", "cohort4", "hearts.json")
    if os.path.exists(hearts4):
        for heart in json.load(open(hearts4))["hearts"]:
            for wall in ("A", "B"):
                for load in WHOLE_LOADS:
                    out.append(whole_heart(f"c4_{heart}_{wall}_{load}", heart, wall, load))
    for load in WHOLE_LOADS:
        out.append(dict(whole_heart(f"cost_strocchi_10_B_{load}", "strocchi_10", "B", load), tier="cost"))
    out.append(dict(whole_heart("cost_strocchi_10_B_lv_h2", "strocchi_10", "B", "lv", h_mm=2), tier="cost"))
    # diagnosis of the cost test: its LV run at 2 mm failed at 3.9 mmHg with every linear
    # solve at its limit; the same load at 3 mm with direct solves, 40 steps of the ramp
    # (twice the 80-step increments) up to step 16 (9 mmHg)
    out.append(dict(whole_heart("dbg_strocchi_10_B_lv_mumps", "strocchi_10", "B", "lv", n_steps=40), tier="dbg",
                    stop_step=16, ls=PETSC_DIRECT))
    # with Strocchi's springs every ventricular load folded the septum and the base by 3 to
    # 4 mmHg (the springs hold the lower free walls); the five loads again with the cut
    # cohort's pericardium (br26) and direct solves, 40 steps of the ramp
    for load in WHOLE_LOADS:
        out.append(dict(whole_heart(f"cost_strocchi_10_B_{load}_br26", "strocchi_10", "B", load, n_steps=40),
                        tier="cost", epi=EPI_MODELS["br26"], ls=PETSC_DIRECT))
    # tier 4: the silicone phantoms in 3D (UQ study: the 3D posterior of their stiffness)
    for label in PHANTOMS:
        out.append(dict(phantom(label), ls=PETSC_VARIANTS["pfs4"]))
    # UQ study: the fixed-base ventricles and the hearts with scaled exponents, and the c check
    for b in [s for s in out if s["name"].startswith("t2_lv_") and s["base"] == "fixed"]:
        for n in UQ_N_LV:
            out.append(uq_variant(b, b["name"].replace("t2_lv_", "uq_lv_") + "_" + uq_tag(n), n=n))
        if b["name"] in ("t2_lv_a2_x2_A_fixed", "t2_lv_a2_x2_B_fixed"):
            # checks: P(V; c) = c P(V; 1), and the current code reproduces the run of tier 2
            out.append(uq_variant(b, b["name"].replace("t2_lv_", "uq_lv_") + "_c2", c=2.0))
            out.append(uq_variant(b, b["name"].replace("t2_lv_", "uq_lv_") + "_k0"))
    for b in [s for s in out if s["name"].startswith("t3_")]:
        for n in UQ_N_HEART:
            out.append(uq_variant(b, b["name"].replace("t3_", "uq_t3_") + "_" + uq_tag(n), n=n))
    # check of the exact 3D posterior by direct runs (analysis/uq_check.py): the
    # example ventricle at the exponents drawn from its grid posterior, once drawn
    draws = os.path.join(HERE, "..", "results", "uq", "check_draws.csv")
    if os.path.exists(draws):
        import csv
        b = next(s for s in out if s["name"] == "t2_lv_a2_x2_A_fixed")
        with open(draws) as f:
            for r in csv.DictReader(f):
                c = uq_variant(b, r["name"], n=float(r["n"]))
                c.update(tier="uqchk", P_max=float(r["P_max_mmHg"]) * MMHG, n_steps=int(r["n_steps"]))
                out.append(c)
    # linear solver tests (the default GMRES of fem/cases.py stalls on the imaged hearts)
    by_name = {s["name"]: s for s in out}
    for name in ("t3_ukb_female_age_80_bmi_18_A", "t3_rodero_18_A", "t3_eva_A", "t2_lv_a2_x2_A_fixed"):
        for tag, ls in LS_VARIANTS.items():
            out.append(dict(by_name[name], name="lsdiag_" + name.split("_", 1)[1] + "_" + tag, tier="lsdiag", ls=ls))
    # PETSc solver tests (needs svMultiPhysics built with PETSc)
    for name in ("t2_lv_a2_x2_A_fixed", "t2_lv_a2.5_x1_B_fixed", "t3_eva_A", "t2_biv_both_A"):
        for tag, ls in PETSC_VARIANTS.items():
            out.append(dict(by_name[name], name="ptest_" + name.split("_", 1)[1] + "_" + tag, tier="ptest", ls=ls))
    return out


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else "specs"
    os.makedirs(d, exist_ok=True)
    for s in specs():
        with open(os.path.join(d, s["name"] + ".json"), "w") as f:
            json.dump(s, f, indent=1)
    print(len(specs()), "specs in", d)
