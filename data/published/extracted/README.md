# Passive pressure-volume data extracted from six papers

Extracted on 18 Nov 2026 from the PDFs in the "Heart ROMs" Zotero collection, for the passive ROM paper. There is one folder per paper. Each folder holds CSV files and one or more `overlay_*.png` images that draw the digitized points on the source figure, so every point can be checked by eye.

Volumes are in mL and pressures in mmHg unless a column name says otherwise. A column ending in `_as_printed` copies the paper even where the printed unit looks wrong.

## How the data were extracted

**Tables.** Copied from the PDF text layer (OCR for the scanned papers) and checked against the page image. Where a table prints a mean and SD, they were recomputed from the rows; mismatches are listed under the paper.

**Vector figures (Klotz 2006, Figs 1, 2A, 3, 5, 10).** Read from the PDF drawing commands with PyMuPDF. The pixel-to-data map was fitted to the tick marks. These values are exact to the drawing precision of the PDF.

**Scanned figures.** Axis lines and tick marks were located in the page image, and a linear pixel-to-data map was fitted to the ticks. May-Newman Fig 3 uses an affine map because the scan is rotated by about 0.2°. Markers were found with matched filters (filled dot: disk minus the surrounding ring; open circle: ring minus centre). False hits on text, panel labels, line ends and ticks were then removed by inspecting the overlays. Marker centres are good to about ±1–2 px.

| Figure | Source image | Calibration | 1 px equals |
|---|---|---|---|
| Glantz Fig 4 | scan, 2454 × 3237 px | 7 x ticks, 5 y ticks per panel | 0.084 mL, 0.085 mmHg |
| Klotz Fig 4 | embedded bitmap, 1496 × 955 px | ticks per panel | A, C: 0.48 mL; B, D: 0.32 mL; 0.11 mmHg |
| Nikolić Fig 5 | scan, 2483 × 3508 px | scale bars only (no axes) | 0.068 mL, 0.076 mmHg (scale ±2%) |
| Spotnitz Fig 4 | scan, 2213 × 3050 px | ticks | 0.0011 µm, 0.055 mmHg |
| Spotnitz Fig 17 | scan, 2223 × 3056 px | ticks | 0.18 g, 0.087 mL |
| McCulloch Fig 2 | scan, 2407 × 3303 px | ticks | 0.11 mL, 0.067 mmHg |
| May-Newman Fig 3 | scan, 4880 × 6536 px (600 dpi) | affine fit to ticks, max residual 0.09 mL / 0.04 mmHg | 0.065 mL, 0.035 mmHg |

---

## glantz1975

Glantz SA, Kernoff RS. Muscle stiffness determined from canine left ventricular pressure-volume curves. *Circ Res* 1975;37:787–794.

Nine excised dog LVs inflated with a balloon, fitted with a thick-sphere exponential model. Uniaxial tests on papillary muscles and trabeculae from the same hearts.

| File | Contents |
|---|---|
| `table1_per_dog_pv_fits_and_geometry.csv` | Table 1: per dog (n = 9) plus mean and SD. Glantz fit (α, β\*, x\*, r), Diamond et al. parameters (a, b, C, V0, pm, m), wall thickness h, LV weight, x\* at V0. The comparison rows for Diamond et al.'s own hearts are not included. |
| `table2_strip_tests.csv` | Table 2: 32 muscle specimens, α (dyn/mm²), β\*, x\* (mm), cross-sectional area. |
| `table3_beta_pv_vs_strips.csv` | Table 3: β\* from P-V curves vs from strips, per dog. |
| `fig4_three_pv_curves_points.csv` | Fig 4: every plotted point of three P-V curves. Dog 5 curve 2D (61 points), dog 4 curve 3D (45), dog 2 curve 2 (41). |
| `overlay_fig4.png` | Points on the source figure. |

Check: the median volume step is 0.76–0.84 mL, close to the 0.765 mL sampling interval in the paper.

Caveats:
- α is printed in "dynes/cm²" with values of 1.6–8.8. Elsewhere the text quotes α = 3.7 × 10³ dynes/cm² for a comparable fit, so a factor of 10³ appears to be missing from the printed unit. This is not confirmed.
- Fig 3 (all curves of one heart) was not digitized because the curves overlap.

## klotz2006

Klotz S, Hay I, Dickstein ML, Yi GH, Wang J, Maurer MS, Kass DA, Burkhoff D. Single-beat estimation of end-diastolic pressure-volume relationship: a novel method with potential for noninvasive application. *Am J Physiol Heart Circ Physiol* 2006;291:H403–H412. doi:10.1152/ajpheart.01240.2005

Explanted human hearts (normal, ischemic and dilated cardiomyopathy, some after LVAD support), plus in vivo human, dog and rat data. All EDPVRs share one normalized shape, EDP = An · EDVn^Bn with EDVn = (V − V0)/(V30 − V0).

| File | Contents |
|---|---|
| `fig1_volumes_at_pressures.csv` | Fig 1: V0, V10, V15, V20, V25 for 53 hearts. The four panels were linked through V0; where two hearts share a V0 they were paired by volume rank (see `note`). |
| `fig2a_example_edpvrs.csv` | Fig 2A: five example EDPVRs (Normal, ICM, DCM, ICM after LVAD, DCM after LVAD), from the polyline vertices. |
| `fig3_normalized_all_hearts.csv` | Fig 3: 367 normalized points from all ex vivo human hearts (hearts are not labeled in the figure). |
| `fig4_four_hearts_measured_points.csv` | Fig 4A–D: measured EDPVR points of four hearts, plus the V0 and V30 printed in each panel. `refine_score` is the marker-fit quality (0–1). |
| `fig5a_V0_measured_vs_predicted_exvivo_group2.csv` | Fig 5A: measured vs predicted V0, 41 markers. |
| `fig5b_V30_measured_vs_predicted.csv` | Fig 5B: measured vs predicted V30, 150 markers in four groups (ex vivo human 75, in vivo chronic dog 35, in vivo human 28, in vivo acute dog 12). Legend markers excluded. |
| `fig10_canine_group_average_Little.csv` | Fig 10: group-mean canine EDPVR that Klotz replotted from Little et al. (secondary data). |
| `table1_An_Bn_RMSE.csv` | Table 1, as printed. |
| `overlay_fig4.png` | Points on the source figure. |

Checks: the curve drawn in Fig 3 matches 27.78 · EDVn^2.76 within 0.02 mmHg. In Fig 1, volume increases with pressure for every heart.

Caveats:
- The Fig 1 caption does not say which hearts are shown. The text splits the ex vivo set into two random halves and reports the test on 40 hearts; Fig 5A has 41 markers.
- Fig 1: heart 1 plots at V0 = 0. The V10 marker of heart 30 is hidden under another marker. Heart 51 leaves the axis after V15.
- No per-heart wall volume or geometry is reported, so geometry cannot be separated from tissue stiffness in this data set.

## mcculloch1989

McCulloch AD, Smaill BH, Hunter PJ. Regional left ventricular epicardial deformation in the passive dog heart. *Circ Res* 1989;64:721–733.

Six isolated, potassium-arrested dog hearts, filled statically by LV balloon. Epicardial markers were tracked with biplane video. LV cavity volume at zero pressure was measured from silicone casts.

| File | Contents |
|---|---|
| `table1_per_heart_weights_volumes.csv` | Table 1: dog weight, fixed myocardial weight, LV cast volume, durations, marker regions, per heart. |
| `fig2_mean_pv_six_hearts.csv` | Fig 2: mean ± SD volume change from zero pressure at 1, 2, 5, 10, 15, 20, 25 and 30 mmHg (11 loading cycles, 6 hearts). `pressure_digitized_mmHg` is the pressure read at each SD bar. |
| `table4_regional_epicardial_kinematics.csv` | Table 4: principal epicardial extensions (major, minor, wall thinning), principal angle, epicardial rotation and translation angle at volume changes of 15–75% of cast volume. Mean ± SD at the anterior midventricle (n = 6); single hearts at five other sites. |
| `overlay_fig2.png` | Points on the source figure. |

Caveats:
- Fig 2 volumes are changes from the zero-pressure volume. The caption gives a mean zero-pressure cavity volume of 40 mL, which matches the mean cast volume in Table 1.
- The 1 mmHg bar sits on the axis line, so its pressure (read as 0.8) is the least certain.
- Fig 3 (two filling cycles of experiment 2-7) was not digitized: below 10 mmHg the two cycles overlap and the dots merge with the dashes of the fitted curve.

## maynewman1994

May-Newman K, Omens JH, Pavelec RS, McCulloch AD. Three-dimensional transmural mechanical interaction between the coronary vasculature and passive myocardium in the dog. *Circ Res* 1994;74:1166–1178.

Eight isolated, arrested dog hearts with an LV balloon, filled with and without coronary perfusion (Pp = 0 to about 110 mmHg).

| File | Contents |
|---|---|
| `table1_geometry_weights.csv` | Table 1: body weight, heart weight (estimated from body weight for dogs 6 and 7, flagged), wall thickness, bead-set thickness and position, per dog. |
| `table2_perfusion_unloaded_cavity_volumes.csv` | Table 2: perfusion pressure, coronary flow, and unloaded LV cavity volume unperfused and perfused, per dog. |
| `fig3_mean_pv_unperfused_vs_perfused110.csv` | Fig 3: mean ± SD volume change from zero pressure at 5, 10, 15 and 20 mmHg, unperfused and at Pp = 110 mmHg (n = 8). The SD bars are drawn one-sided (to the right for unperfused, to the left for perfused). |
| `overlay_fig3.png` | Points (red) and SD-bar ends (green, blue) on the source figure. |

Caveats:
- The text adds that the empty balloon and mitral plug took up 6 mL of the ventricle. The Table 2 cavity volumes (mean 12.7 mL unperfused) appear to exclude this, so the total cavity volume at zero pressure would be about 6 mL larger. This is an interpretation, not stated in the table.
- The printed mean ± SD of flow/heart weight (2.30 ± 0.96) does not match the eight listed values (2.42 ± 0.83). All other printed means match.
- The text gives a decrease of about 4 mL at 10 mmHg with perfusion at Pp = 80 and 110 mmHg; Fig 3 gives 3.1 mL. The text comparison may use the six hearts with data at all three perfusion pressures.
- Fig 2 (dog 6, loading and unloading with and without perfusion) was not digitized because the four branches overlap.

## nikolic1988

Nikolić S, Yellin EL, Tamura K, Vetter H, Tamura T, Meisner JS, Frater RWM. Passive properties of canine left ventricle: diastolic stiffness and restoring forces. *Circ Res* 1988;62:1210–1222.

Open-chest dogs with a remote-controlled mitral valve that separates filling from relaxation. Passive P-V points above and below the equilibrium volume V0 (filling and suction), fitted with P = −Sp ln[(Vm − V)/(Vm − V0)] for V > V0 and P = Sn ln[(V − Vd)/(V0 − Vd)] for V < V0.

| File | Contents |
|---|---|
| `table2_per_dog_geometry_and_fits.csv` | Table 2: dogs 4–11 plus mean, SD and pooled values. Body and LV weight, V0 relative to end-systolic volume, estimated absolute V0, Vm, Vd, Sp, Sn, dP/dV at V0. |
| `fig5_passive_pv_points_8_dogs.csv` | Fig 5: 437 passive P-V points. `V_minus_V0_mL` is read from the figure. `V_rel_ESV_mL` and `V_abs_est_mL` add the per-dog offsets from Table 2. `source = recovered` marks 20 points split out of merged marker clusters. |
| `overlay_fig5.png` | Detected points (red) and recovered points (green) on the source figure. |

Calibration: Fig 5 has no axes, only scale bars (5 mmHg, 10 mL), measured as 13.1 px/mmHg and 14.8 px/mL (±2%). The origin of each panel is its V0 arrow and baseline.

Check against the published fits: filling-branch RMS 0.24–1.13 mmHg per dog, with the digitized points on average 0.2–1.0 mmHg above the fitted curves; suction-branch RMS 0.7–2.5 mmHg.

Caveats:
- Absolute volumes are the paper's estimates from LV weight, not measurements.
- Panel labels and the "V0" text were picked up as points in a first pass and have been removed. Points inside dense clusters may still be slightly under-sampled.
- Fig 6 (pooled, normalized data) was skipped because it repeats the Fig 5 data.

## spotnitz1966

Spotnitz HM, Sonnenblick EH, Spiro D. Relation of ultrastructure to function in the intact heart: sarcomere structure relative to pressure volume curves of intact left ventricles of dog and cat. *Circ Res* 1966;18:49–66.

Twenty-seven excised dog LVs. P-V curves were measured through septal cannulas (0–15 mmHg) or a balloon (15–55 mmHg); each heart was then perfusion-fixed at a chosen point on its curve and sectioned to measure sarcomere length.

| File | Contents |
|---|---|
| `table1_mean_pv_27_dogs_sphere_model.csv` | Table 1: mean P-V of 27 dogs (SE where printed), with the paper's thick-sphere radii (inner, mid, outer) and wall thickness. Rows flagged `estimated` carry the paper's "estimated value" mark. |
| `table2_sarcomere_length_vs_pressure.csv` | Table 2: mean sarcomere length by pressure range. |
| `fig4_sarcomere_length_vs_pressure_middle_layer.csv` | Fig 4: 25 points, middle wall layer, dog. |
| `fig17_volume_vs_LV_weight.csv` | Fig 17: volume at 10 mmHg (27 points) and at 0 mmHg (26 points; one triangle is hidden) vs LV weight. |
| `overlay_fig4.png`, `overlay_fig17.png` | Points on the source figures. The green lines in `overlay_fig17.png` are least-squares fits of the digitized points. |

Check: the mean LV weight of the Fig 17 points (96.7 g) matches the Table 1 footnote (96.4 g).

Caveats:
- Table 1 prints the radii and wall thickness under "mm" with values such as 144; these are tenths of a millimetre and were converted to mm (14.4).
- Fig 4: two dots sit on the x-axis line and read as −0.4 and −0.1 mmHg; treat them as 0.
- Fig 17 does not label dogs, so V0 and V10 cannot be paired reliably where weights coincide.
- A least-squares fit of the plotted points gives V10 = 0.33 W + 15.2 (r = 0.57) and V0 = 0.005 W + 10.7 (r = 0.04), not the printed lines y = 0.49X + 2.1 and y = 0.067X + 5.0. The caption says only that "a statistical method" was used.
- The Fig 17 means (V0 11.1 mL, V10 47.0 mL) are below the Table 1 means (12.5 and 49.3 mL).
- Both mismatches come from the paper: the overlay shows the points on the plotted markers, and the printed lines match their labels in the same calibration.
