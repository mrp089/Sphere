LV pressure–volume traces of the four silicone heart phantoms of Kolawole et al. (2023),
Ann Biomed Eng: LV cavity volume (segmented from cine MRI) and LV pressure (catheter) at the
imaged inflation phases. First row = unloaded state. File name = geometry (porcine subject,
version) + Sylgard 184 mass fraction of the Sylgard 184:527 blend.

  TR13122v2_20184.csv  Mg1,s1   C1 = 40.9 +/- 4.3 kPa
  TR13122v2_25184.csv  Mg1,s2   C1 = 53.0 +/- 2.1 kPa
  TR13122v2_30184.csv  Mg1,s3   C1 = 84.2 +/- 2.1 kPa
  TR13121v3_20184.csv  Mg2,s1   C1 = 35.6 +/- 1.0 kPa   (different geometry)

Ground-truth neo-Hookean C1 (W = C1 (I1 - 3)) from uniaxial tests, Table 3 of the paper.

Quantities extracted from the MRI segmentations and FEBio models
----------------------------------------------------------------
All files below are written by `python3 scripts/kolawole_geometry.py` (about 1 min) from the raw data
of the authors (not in git, ~140 MB): one folder per phantom (TR13122v2_20%184/ etc., currently at
the repository root; --raw DIR if moved) with the unloaded 3D SPGR MRI, the MITK segmentation of the
silicone (label map + PLY surface), the paper's FEBio model (model.feb) and its optimization targets
(opt.feb). Do not edit them by hand.

  columns.csv          data dictionary: file, column, unit, source and description of every column
                       of the files below and of the PV files
  geometry.csv         one row per phantom: cavity and wall volumes by region, shape descriptors,
                       FE material and peak loads, consistency checks (columns check_*)
  loading.csv          one row per imaged phase: LV volume (total, chamber, change), LV pressure from
                       the PV file and from the FE load curves, RV pressure from the FE load curves
  ports.csv            one row per port tube: cap position, lumen radius and volume, neck height
  lv_area_profile.csv  unloaded LV chamber cross-section area along the long axis (0.6 mm spacing)
  registration.csv     rigid map x_MRI = R x_FE + t from the FE frame to the MRI frame, MRI grid

Perimeter profile, written by `python3 scripts/kolawole_perimeter.py` (numpy only, a few seconds) from
the same raw data (--raw DIR if moved); not listed in columns.csv, which kolawole_geometry.py writes:

  lv_perimeter_profile.csv  the LV endocardial surface (LVendo of model.feb) cut at the heights of
                       lv_area_profile.csv. Columns: phantom; y_mm (FE frame); s_mm = y - y_apex_endo;
                       P_endo_mm, perimeter of the cut; A_endo_mm2, enclosed area (equal to A_chamber_mm2
                       of lv_area_profile.csv below the port necks to 0.7-1.0 mm^2 median); A_circ_mm2 =
                       P^2/(4 pi), area of the circle with the same perimeter; below_neck = 1 below the
                       lowest LV port neck; t_mean_mm, t_cube_mm, t_harm_mm, the in-plane LV wall thickness
                       (distance from the endocardial cut to the rest of the boundary of the tet10 mesh:
                       epicardium or RV endocardium) averaged over the perimeter as <t>, <t^3>^(1/3) and
                       <t^-3>^(-1/3); D2_share ... D6_share, D7plus_share, the shares of the Fourier modes of
                       the radius about the centroid in the deficit A_circ - A_endo; D_fourier_ratio, the
                       second-order deficit from these modes over the exact one (about 1 in the chamber
                       body). The roadmap's rounding of the non-circular cross-sections uses these columns.
  lv_perimeter_profile_fine.csv  the same columns with cuts every 0.15 mm (three between neighbours of the
                       0.6 mm grid, whose rows it contains exactly), for the convergence study of the rounding.

Fits of thin and thick spheres and cylinders, written by `scripts/kolawole_blocks.py --run` and `--profile`
(svZeroDSolver pull request 267 and scipy; not part of make). Models: thin_sphere (ChamberSphere block), thick_sphere
(closure 1, closed form), thin_cylinder (membrane cylinder with closed ends, closed form), thick_cylinder
(ChamberCylinder block); all from the cavity volume V0 and the wall volume Vw:

  blocks_fits.csv      one row per phantom, model and fit: forward (measured V0, Vw, tensile C1), G (tensile C1; V0 and Vw
                       fitted), Gw (tensile C1, V0 measured; Vw fitted), M (V0 and Vw measured; C1 fitted). Fitted values
                       and their ratios to the measured, half-septum, tensile and inverse-FE values, relative standard
                       errors (*_relse, of the logarithm), correlation of V0 and Vw, RMSE over all phases, wall ratio
                       (thickness over inner radius), inner and outer radius (and length of the cylinders), the optimum
                       of a second start of G, and the residuals [mmHg] at every phase
  blocks_curves.csv    pressure-volume curves of the models at the parameters of each row of blocks_fits.csv
  blocks_profile.csv   RMSE over all phases of fit G over Vw/Vw_measured (41 points around the fitted value; Vw_over_fit),
                       with V0 re-fitted at every point (V0_ratio)
  blocks_checks.csv    the block runs against the closed forms, convergence in time points and elements, linearity in
                       C1, independence of the cylinder length, the fits of the blocks repeated with their closed forms,
                       the thin cylinder against the thick one in the thin-wall limit and against its energy, and the
                       effect of plane strain on the fitted C1 of both cylinders

Recommended 0D inputs: V0 = V0_LV_chamber_mL (V0 of the PV file minus the ~rigid port lumens; use
V_LV_chamber_mL of loading.csv for the loaded phases) and Vw = Vw_LV_mL (LV free wall + septum), with
Vw_LV_halfsept_mL as the lower bound of the septum assignment.

Frames: FE frame = model.feb coordinates in mm, y = normal of the apical anchor plate (long axis,
apex at low y). MRI frame = voxel index x voxel size in mm, origin at voxel (0, 0, 0).

Facts from the FE models: biventricular phantom; each cavity is closed by caps on two port tubes;
the apical anchor plate (8.6-10 mm thick, 72 mm wide) is fixed in x, y, z on its whole surface and
the port ends in y; incompressible neo-Hookean with k/G = 94-100 (nu = 0.495). The opt.feb volumes
equal the PV files and the enclosed volume of the FE surface LVendo; the FE mesh matches the
segmentation surface to 0.4-0.5 mm (median) and lies 0.6-0.7 mm outside the voxel label boundary, so
volumes from the label voxels give ~9 % less wall (check_Vw_LV_seg_mL). PV-file and FE pressures
agree within 0.07 mmHg (Mg1) and 0.39 mmHg (Mg2,s1, 1.6 % of P_max); the FE load curves contain small
negative readings (-0.05 to -0.18 mmHg) at the first phase.

Videos (gitignored), MRI on top and the segmentation split into LV free wall, septum, RV free wall,
apical plate and port tubes with the LV/RV cavities and port lumens below:
  "Claude outputs/videos/kolawole23_<pv_file>.mp4"     slices along the three image axes
  "Claude outputs/videos/kolawole23_<pv_file>_LV.mp4"  short axis and two long axes through the LV
                                                       chamber (LV principal axis; one long axis through
                                                       the RV), sweeping through the LV and back
Both show the unloaded phantom only: the MRI of the loaded phases was not supplied. Regenerate with
  python3 scripts/kolawole_geometry.py --videos "Claude outputs/videos"
