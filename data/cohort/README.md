# 3D–0D comparison cohort (November 3, 2026)

Passive inflation of 25 truncated prolate spheroids (3D finite elements) and the fits of the
current 0D model (roadmap eq. "current": thin sphere with thickness ratio γ and exponent n)
to each curve. Files as supplied; column `a_3D`/`a_0D` are in dyn/cm² (14720 = 1.472 kPa).

Geometry: endocardial equatorial radius R = 2.64 cm (fixed); height H ∈ {7, 7.55, 8.1, 8.65, 9.2} cm;
wall thickness T ∈ {0.36, 0.445, 0.53, 0.615, 0.7} cm; case names `H<H>_T<T>`. The unloaded cavity
volume `V0_mL` equals the half-spheroid value 2/3 π R² H to 0.1 %, and the reported `n_3D` equals
1 + Vw/(3 V0) with Vw = 2/3 π [(R+T)²(H+T) − R² H] (two-spheroid geometry) to 5e-5.
Material: isotropic Holzapfel–Ogden term, a = 1.472 kPa, b = 33.39 (Nikou et al. 2016, mean).
Loading: haversine pressure P(t) = 50 mmHg sin²(πt/2T) with T = 2 s (1 s loading, 1 s unloading),
output every 0.01 s.

- `phase1_fits.csv` – γ and n free (`gamma_0D`, `n_0D` with confidence bounds `*_lo`, `*_hi`);
  `rmse_mmHg` over both branches.
- `phase1_fits_D.csv` – a and b free, γ = T/R and n = n_3D fixed.
- `phase1_fits_gamma_only.csv` – γ free, n = n_3D fixed.
- `phase1_fits_n_only.csv` – n free, γ = T/R fixed.
- `phase1_fits_pv*.csv` – per case and time step: `branch` (loading/unloading), `V_mL`, `V0_mL`,
  `V_over_V0`, `P_3D_mmHg` (prescribed) and `P_0D_mmHg` (the fitted 0D model of the matching scenario).

`scripts/cohort_reanalysis.py` reads these files (only `phase1_fits_pv.csv` is needed for the 3D
curves; the other `_pv` files hold the 0D curves of the other scenarios).
