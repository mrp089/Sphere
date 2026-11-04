Static inflation of the `ChamberCylinder` block of svZeroDSolver, the thick-walled cylinder of
Genet et al. (2023), Int J Numer Meth Biomed Engng e3711, with an isotropic wall (no fibre term), for
the checks of `scripts/cylinder_0d.py`. Written by `scripts/cylinder_block_check.py` from the build of
branch `claude/thick-walled-cylinder-model-9fa5df` of github.com/mrp089/svZeroDSolver (about 4 min);
do not edit by hand.

  chamber_cylinder_block.csv   one row per case, pressure and solver:
    case        nh: neo-Hookean wall with the tensile C1 of phantom Mg1,s1 and its V0 and whole-septum Vw;
                nh_long: the same with L/(2 Ri) = 3 instead of 1.5;
                genet: isotropic part of the passive law of Genet et al. on their baseline geometry
    C1_kPa, C3_kPa, C4         W = C1 (I1 - 3) + C3 [exp(C4 (I1 - 3)^2) - 1]
    V0_mL, Vw_mL, aspect       cavity and wall volume, L/(2 Ri)
    P_kPa                      cavity pressure (ramped over 5 s, held 10 s)
    source, ne                 block: the svZeroDSolver block with ne linear elements through the wall;
                               reduced: static_reference of scripts/ChamberCylinder/ChamberCylinder_verification.py
                               on that branch (exact incompressibility, Gauss-Legendre), ne = 0
    V_over_V0                  cavity volume over V0
    axial_stretch              1 + eps
    twist_per_length_1_per_m   beta
    settle                     relative volume change over the last 4 s of the hold (block)
