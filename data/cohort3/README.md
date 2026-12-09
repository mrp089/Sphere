# Cohort of published hearts

Every public imaged biventricular geometry we know of, run with the protocol of tier 3 (the
imaged geometry as the unstressed reference, smooth pressure ramp, walls A and B) under three
loads: both cavities (P_RV = P_LV / 3 up to 30 mmHg in the LV), the LV alone (to 30 mmHg) and the
RV alone (to 10 mmHg), and in place of fixed rings at the valves one pericardium, the springs
along the normal of Brown et al. 2026 (`hpc/make_specs.py` COHORT_MODEL `br26`: stiff at the apex,
falling towards the base, a tenth on the RV), with one closure of the cut base (COHORT_CLOSURE:
the energy-consistent traction of each cavity, force and moment balanced, plus springs on the
base). make_specs explains the choice among the published models (EPI_MODELS) tested on the
idealized heart. The raw archives (34 GB) are on Bouchet in the project folder
`/nfs/roberts/project/pi_mp2685/mp2685/cohort_raw`, read by the preparation job. The meshes are not in git; they are
downloaded and prepared on Bouchet, and only their measures and the results come back.

| group | source | hearts used | licence |
|---|---|---|---|
| `strocchi` | Strocchi et al. 2020, PLoS ONE, [10.1371/journal.pone.0235145](https://doi.org/10.1371/journal.pone.0235145); data [10.5281/zenodo.3890034](https://doi.org/10.5281/zenodo.3890034) | all 24 (heart failure, CT); the 1 mm EnSight meshes (the 350 um meshes are skipped) | CC BY 4.0 |
| `rodero_ct` | Rodero et al. 2021, PLoS Comput Biol, [10.1371/journal.pcbi.1008851](https://doi.org/10.1371/journal.pcbi.1008851); data [10.5281/zenodo.4590294](https://doi.org/10.5281/zenodo.4590294) | all 20 (healthy, CT) | CC BY 4.0 |
| `rodero_ssm` | the same paper; data [10.5281/zenodo.4593739](https://doi.org/10.5281/zenodo.4593739) | the mean shape and each of the nine modes at +2 and -2 SD (19); the record also has +-3 SD and mode 2 at +-1 SD | CC BY 4.0 |
| `ukb` | Ugurlu et al. 2025, PLoS ONE, [10.1371/journal.pone.0327158](https://doi.org/10.1371/journal.pone.0327158); data [10.5281/zenodo.15649643](https://doi.org/10.5281/zenodo.15649643) | 97 of the 1,423 group means (sex x age x BMI bins): per sex the mesh nearest to each point of the grid age 50, 55, ..., 80 years by BMI 18, 22, ..., 42 kg/m2, if within 0.7 of a grid step (distance in steps of 5 years and 4 kg/m2), and the four of tier 3 | CC0 |
| `pfaller` | eva, Pfaller et al. 2019 (the heart of tier 3) | 1 | as in tier 3 |

Mind the UK Biobank meshes: each is the mean of a group of people, smoother than any one
heart, and every right ventricle has a wall made by offsetting the endocardium by 3 mm, so the
RV wall volume there is not measured.

Pipeline:

1. download (a login2 cell; Zenodo is on its allowlist; the UK Biobank meshes are read out of
   the record's zip files by HTTP range requests) into `cohort_raw/` (now in the project folder),
   with `ukb_selection.json` listing every available group mean and the chosen ones;
2. `hpc/prepare_cohort.py RAW OUT` (a Slurm job): `hpc/prepare_patient.py` with the settings of
   tier 3 on every heart, eva copied from the meshes of tier 3; the hearts of tier 3 prepared
   again are compared with their tier-3 meshes; writes the meshes (`cohort3meshes.tar.gz`, input
   of the runs), `summary.json` and `hearts.json`; `hearts.json` goes to this folder, where
   `hpc/make_specs.py` reads it to add the runs `c3_<heart>_<wall>_<load>_br26`; the preparation
   of 2026-12-08 meshed 144 of the 161 hearts (tetgen failed on strocchi_07, 19, 21, 22, the
   shape-model modes 8 and 9 at +2 SD and 11 UK Biobank meshes; to be fixed);
3. `analysis/cohort3_geometry.py MESHES` on the prepared meshes: `results/cohort3/geometry.json`;
4. the check: the runs of one heart of each group and eva (make_specs CHECK_HEARTS) with
   `hpc/cohort_job.sh` (a Slurm job: svMultiPhysics built from `hpc/svmp/` unless given, the
   hearts taken from `cohort3meshes.tar.gz`), pictures and table by `analysis/pericardium_check.py`;
5. the runs of all hearts with `hpc/cohort_job.sh`, transferred like the paper's runs into
   `results/3d/c3_*`;
6. `analysis/cohort3.py`, then `python plots/make_figures.py cohort3`.
