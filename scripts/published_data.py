#!/usr/bin/env python3
"""
Harmonize the passive P-V data extracted from six papers (data/published/extracted/, see its README.md) into the two
long tables read by scripts/published_fit.py: data/published/pv_points.csv (one row per point) and
data/published/geometry.csv (one row per curve). The choices follow the plan "Published P-V data: analysis plan for
paper 1"; every number that is an estimate or an assumption is flagged in the `V0_source` and `Vw_source` columns.

Wall volume Vw = LV weight / RHO_WALL (1.053 g/mL) unless stated. sigma_P = 0.5 mmHg (plan default) for digitized
points; sigma_V = 2 px of the digitization for digitized points, and the standard error of the mean for mean curves.
`volume_ref = relative` marks curves whose volumes the paper gives as changes from V0 (Nikolic, McCulloch,
May-Newman): when V0 is fitted, the data volumes move with it (V = V0 + dV).

  glantz75     Fig 4: the three digitized curves (dog 5 curve 2D, dog 4 curve 3D, dog 2 curve 2), absolute volumes.
               V0 = Diamond et al. V0 of Table 1 (a fit parameter, so no P = 0 point); Vw = Table 1 LV weight / 1.053.
               The six undigitized dogs are not reconstructed (open decision of the plan).
  klotz06      Fig 4: hearts A-D, the measured points plus V0 at 0 mmHg (V30 is derived and left out).
               Fig 1: hearts 2-53 at 0, 10, 15, 20, 25 mmHg (heart 1 plots at V0 = 0 and is dropped).
               Vw is not reported: Vw = 2 V0 assumed, fitted within 1-3 V0 (fit MVw).
  nikolic88    Fig 5: 437 points of 8 dogs, filling and suction, volumes relative to V0; V0 = 0.285 mL per g LV
               (the authors' estimate, Table 2), Vw = LV weight / 1.053.
  spotnitz66   Table 1: mean of 27 dogs at 0, 5, 10, 12, 15 and 20 mmHg (rows marked "estimated" are left out), SE as
               sigma_V (12 mmHg: interpolated); V0 = 12.5 mL, Vw = 96.4 g / 1.053.
  mcculloch89  Fig 2: mean +- SD of 6 hearts at 1, 2, 5, 10, 15, 20, 25, 30 mmHg (nominal pressures), volume change
               from V0; sigma_V = SD/sqrt(6); V0 = mean cast volume 40 mL; Vw = 100 mL (the authors' assumption),
               fitted within 100-138 mL (all myocardial weight as LV).
  maynewman94  Fig 3: mean +- SD of 8 hearts at 5, 10, 15, 20 mmHg, unperfused and perfused at 110 mmHg, volume change
               from V0; sigma_V = SD/sqrt(8); V0 = Table 2 mean + 6 mL of balloon and plug (12.7 + 6 and 9.8 + 6 mL);
               Vw = 0.6 x 216 g / 1.053 (LV share 0.6 of the whole-heart weight), fitted within shares 0.5-0.7.

Usage: python3 scripts/published_data.py   (reads data/published/extracted/, writes the two tables)
"""
import csv
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "published")
SRC = os.path.join(DATA, "extracted")
RHO_WALL = 1.053          # g/mL
SIGMA_P = 0.5             # mmHg
PX = {"glantz": 0.084, "klotzAC": 0.48, "klotzBD": 0.32, "nikolic": 0.068}   # mL per pixel (extraction README)


def rows(rel):
    with open(os.path.join(SRC, rel), newline="") as f:
        return list(csv.DictReader(f))


def main():
    pts, geo = [], []

    def point(ds, curve, V, P, sV, sP, kind, source, branch=""):
        pts.append(dict(dataset=ds, curve=curve, V_mL=f"{V:.4f}", P_mmHg=f"{P:.4f}", sigma_V_mL=f"{sV:.4f}",
                        sigma_P_mmHg=f"{sP:.3f}", kind=kind, source=source, branch=branch))

    def geom(ds, curve, V0, Vw, V0_src, Vw_src, ref="absolute", Vw_lo="", Vw_hi="", note=""):
        geo.append(dict(dataset=ds, curve=curve, V0_mL=f"{V0:.4f}", Vw_mL=f"{Vw:.4f}",
                        Vw_lo_mL=f"{Vw_lo:.4f}" if Vw_lo != "" else "", Vw_hi_mL=f"{Vw_hi:.4f}" if Vw_hi != "" else "",
                        volume_ref=ref, V0_source=V0_src, Vw_source=Vw_src, note=note))

    # --- Glantz and Kernoff 1975
    t1 = {r["dog"]: r for r in rows("glantz1975/table1_per_dog_pv_fits_and_geometry.csv")}
    for r in rows("glantz1975/fig4_three_pv_curves_points.csv"):
        dog = r["curve"].split("_")[0].replace("dog", "")
        point("glantz75", f"dog{dog}", float(r["volume_mL"]), float(r["pressure_mmHg"]), 2 * PX["glantz"], SIGMA_P,
              "digitized", f"Fig 4, {r['curve']}")
    for dog in ("5", "4", "2"):
        g = t1[dog]
        geom("glantz75", f"dog{dog}", float(g["V0_mL"]), float(g["LV_weight_g"]) / RHO_WALL,
             "Table 1 V0 (Diamond et al. fit parameter)", f"Table 1 LV weight {g['LV_weight_g']} g / {RHO_WALL}",
             note=f"wall thickness h = {g['h_wall_thickness_cm']} cm")

    # --- Klotz et al. 2006, Fig 4 (four hearts) and Fig 1 (53 hearts)
    f4 = rows("klotz2006/fig4_four_hearts_measured_points.csv")
    for h in "ABCD":
        sV = 2 * (PX["klotzAC"] if h in "AC" else PX["klotzBD"])
        V0 = next(float(r["volume_mL"]) for r in f4 if r["heart"] == h and r["kind"].startswith("V0"))
        point("klotz06", f"fig4{h}", V0, 0.0, 0.0, SIGMA_P, "annotation", "Fig 4, V0 printed in the panel")
        for r in f4:
            if r["heart"] == h and r["kind"].startswith("measured"):
                point("klotz06", f"fig4{h}", float(r["volume_mL"]), float(r["pressure_mmHg"]), sV, SIGMA_P, "digitized",
                      f"Fig 4{h}, {r['kind']}")
        geom("klotz06", f"fig4{h}", V0, 2 * V0, "Fig 4 annotation (measured V0)", "not reported: 2 V0 assumed",
             Vw_lo=V0, Vw_hi=3 * V0)
    for r in rows("klotz2006/fig1_volumes_at_pressures.csv"):
        V0 = float(r["V0"])
        if V0 <= 0:
            continue                                                          # heart 1 plots at V0 = 0
        c = f"fig1_{int(r['heart']):02d}"
        point("klotz06", c, V0, 0.0, 0.0, SIGMA_P, "vector", "Fig 1, V0")
        for p in (10, 15, 20, 25):
            if r[f"V{p}"]:
                point("klotz06", c, float(r[f"V{p}"]), float(p), 0.0, SIGMA_P, "vector", f"Fig 1, V{p}")
        geom("klotz06", c, V0, 2 * V0, "Fig 1 V0 (measured)", "not reported: 2 V0 assumed", Vw_lo=V0, Vw_hi=3 * V0,
             note=r["note"])

    # --- Nikolic et al. 1988
    t2 = {r["dog"]: r for r in rows("nikolic1988/table2_per_dog_geometry_and_fits.csv")}
    for r in rows("nikolic1988/fig5_passive_pv_points_8_dogs.csv"):
        dV = float(r["V_minus_V0_mL"])
        point("nikolic88", f"dog{int(r['dog']):02d}", float(r["V_abs_est_mL"]), float(r["pressure_mmHg"]),
              2 * PX["nikolic"], SIGMA_P, f"digitized ({r['source']})", "Fig 5", "filling" if dV >= 0 else "suction")
    for dog, g in t2.items():
        if not dog.isdigit():
            continue
        geom("nikolic88", f"dog{int(dog):02d}", float(g["V0_abs_est_mL"]), float(g["LVW_g"]) / RHO_WALL,
             "Table 2 estimate, 0.285 mL per g LV", f"Table 2 LV weight {g['LVW_g']} g / {RHO_WALL}", ref="relative")

    # --- Spotnitz et al. 1966, Table 1 (mean of 27 dogs)
    t = [r for r in rows("spotnitz1966/table1_mean_pv_27_dogs_sphere_model.csv") if r["pressure_flag"] != "estimated"]
    se = {float(r["pressure_mmHg"]): float(r["volume_se_mL"]) for r in t if r["volume_se_mL"]}
    for r in t:
        P = float(r["pressure_mmHg"])
        s = se.get(P, se[10.0] + (se[15.0] - se[10.0]) * (P - 10) / 5)          # 12 mmHg: no SE printed
        point("spotnitz66", "mean", float(r["volume_mL"]), P, s, SIGMA_P, "table (mean of 27)",
              "Table 1" + ("" if P in se else ", SE interpolated"))
    geom("spotnitz66", "mean", 12.5, 96.4 / RHO_WALL, "Table 1 (0 mmHg)", f"Table 1 footnote LV weight 96.4 g / {RHO_WALL}",
         note="the paper's sphere radii imply Vw = 96 mL (density 1.0)")

    # --- McCulloch et al. 1989, Fig 2 (mean of 6 hearts)
    for r in rows("mcculloch1989/fig2_mean_pv_six_hearts.csv"):
        point("mcculloch89", "mean", 40.0 + float(r["volume_change_mean_mL"]), float(r["pressure_mmHg"]),
              float(r["sd_mL"]) / math.sqrt(6), SIGMA_P, "digitized (mean of 6)", "Fig 2, nominal pressure, SD/sqrt(6)")
    geom("mcculloch89", "mean", 40.0, 100.0, "Table 1 mean cast volume (Fig 2 caption: 40 mL)",
         "100 mL, the authors' assumption; up to 145 g / 1.053 = 138 mL", ref="relative", Vw_lo=100.0, Vw_hi=145 / RHO_WALL)

    # --- May-Newman et al. 1994, Fig 3 (mean of 8 hearts)
    Vw, lo, hi = 0.6 * 216 / RHO_WALL, 0.5 * 216 / RHO_WALL, 0.7 * 216 / RHO_WALL
    for cond, V0 in (("unperfused", 12.7 + 6.0), ("perfused", 9.8 + 6.0)):
        for r in rows("maynewman1994/fig3_mean_pv_unperfused_vs_perfused110.csv"):
            if float(r["pressure_nominal_mmHg"]) == 0:
                continue
            point("maynewman94", cond, V0 + float(r[f"{cond}_volume_change_mean_mL"]), float(r["pressure_nominal_mmHg"]),
                  float(r[f"{cond}_sd_mL"]) / math.sqrt(8), SIGMA_P, "digitized (mean of 8)",
                  "Fig 3, nominal pressure, SD/sqrt(8)")
        geom("maynewman94", cond, V0, Vw, f"Table 2 mean {V0 - 6:.1f} mL + 6 mL balloon and plug (interpretation)",
             "LV share 0.6 of the 216 g heart / 1.053", ref="relative", Vw_lo=lo, Vw_hi=hi,
             note="perfused at 110 mmHg" if cond == "perfused" else "")

    for fn, rr in (("pv_points.csv", pts), ("geometry.csv", geo)):
        with open(os.path.join(DATA, fn), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0]))
            w.writeheader()
            w.writerows(rr)
        print(f"wrote {os.path.join(DATA, fn)} ({len(rr)} rows)")


if __name__ == "__main__":
    main()
