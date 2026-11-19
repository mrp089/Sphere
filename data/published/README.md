# Published passive P-V data

These are inputs and outputs of `scripts/published_fit.py`. The script fits the four reduced-order models of the
phantom study to whole-ventricle passive P-V curves from the literature: thin sphere, thick sphere, thin cylinder and
thick cylinder, each with its geometry from V0 and the wall volume. The wall follows the isotropic exponential law
W = a/(2b)[exp(b(I1 - 3)) - 1]. The data sets and their roles follow the plan "Published P-V data: analysis plan for
paper 1":

- Glantz and Kernoff 1975
- Klotz et al. 2006
- Nikolić et al. 1988
- Spotnitz et al. 1966
- McCulloch et al. 1989
- May-Newman et al. 1994

## Provenance

`extracted/` holds the data as extracted from the papers on 18 Nov 2026: one folder per paper with CSV files and
overlays of every digitized point on its source figure. Its README describes the extraction and lists the caveats of
each paper. `scripts/published_data.py` builds the two long tables below from these files, and records each choice in
the `V0_source`, `Vw_source` and `note` columns.

## Inputs

The inputs are two long tables, one row per point and one row per curve. Lines whose first field starts with `#` are
skipped.

`pv_points.csv`

| column | meaning |
| --- | --- |
| `dataset` | short key, e.g. `glantz75`, `klotz06`, `nikolic88`, `spotnitz66`, `mcculloch89`, `maynewman94` |
| `curve` | heart or condition within the set, e.g. `dog3`, `mean`, `unperfused`, `perfused` |
| `V_mL` | cavity volume [mL] |
| `P_mmHg` | cavity pressure [mmHg] |
| `sigma_V_mL` | volume uncertainty [mL]: digitization resolution plus the paper's volume accuracy, or the printed SD for mean curves (empty: 0) |
| `sigma_P_mmHg` | pressure uncertainty [mmHg] (empty: 0.5) |
| `kind` | `digitized`, `reconstructed` (from published fit parameters), `normalized`, ... |
| `source` | figure or table of the paper |

`geometry.csv`

| column | meaning |
| --- | --- |
| `dataset`, `curve` | as above; `curve = *` applies to every curve of a set |
| `V0_mL` | unloaded cavity volume from the paper (or estimated) |
| `Vw_mL` | wall volume, LV weight / 1.053 g/mL unless stated otherwise |
| `Vw_lo_mL`, `Vw_hi_mL` | plausible range of Vw where it is uncertain; when present, the thick models also fit Vw within it (fit MVw) |
| `V0_source`, `Vw_source` | where the numbers come from |

## Outputs

| file | content |
| --- | --- |
| `checks.csv` | checks of the closed forms: the b -> 0 limit, the thin-wall limits, quadrature, the axial-stretch solver, and the PR 267 blocks with a shared law |
| `fits.csv` | fits M (a, b), MV0 (a, b, V0) and MVw (a, b, Vw; thick models only) per curve and model |
| `fits_pmax10.csv`, `fits_pmax20.csv`, `fits_pmax30.csv` | the same fits on the points with P <= 10, 20 and 30 mmHg (the pressure-range study; the Klotz Fig 1 hearts and curves with fewer than 6 points left are skipped) |
| `profiles.csv` | chi^2 and RMSE profiles of a and b (fit M), V0 (fit MV0) and Vw (fit MVw), with the other parameters re-fitted, for every curve except the Klotz Fig 1 hearts |
| `control.csv` | positive control: a parametric bootstrap on one curve per set (30 noisy copies of each model's own fit M) |
| `conversion.csv` | `--convert`: the four models fitted (M) to 60 points of the normalized Klotz EDPVR for the canonical point Vm = 120 mL, Pm = 10 mmHg (V0 = 64.8 mL, V30 = 144.8 mL), for Vw/V0 = 0.5, 1, 1.5, 2, 3, 4, 6 and 8: a [kPa], b, RMSE, the conversion factors a and b relative to the thick sphere at the same Vw/V0, the small-strain stiffness `k_small` (units C1/V0) and its ratio, the relative standard errors, and at Vw/V0 = 2 the pressure at Vm and V30 with the isotropic Holzapfel–Ogden term (a = 0.059 kPa, b = 8.023) inserted unchanged |

`volume_ref = relative` in `geometry.csv` marks curves whose volumes the paper gives as changes from V0
(Nikolić, McCulloch, May-Newman). The volumes in `pv_points.csv` are always cavity volumes, V0 plus the change. When
V0 is fitted, these data move with it.
