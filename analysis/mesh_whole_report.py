"""Tables and section data from the whole-heart meshing test (hpc/mesh_whole.py).

    python analysis/mesh_whole_report.py MESH_WHOLE_DIR OUT_DIR

writes OUT_DIR/mesh_whole_hearts.csv (one row per heart and size), mesh_whole_groups.csv
(per cohort group) and mesh_whole_regions.csv (per heart, size and region class). The
section figure is drawn from the *_sections.npz files by the caller, with the helpers here
(region_class, section_polygons).

Region classes follow the labels of the four-chamber sources (Strocchi et al. 2020 and
Rodero et al. 2021 share them; checked against which tags touch which in each heart):
1 LV, 2 RV, 3 LA, 4 RA myocardium; 5 aorta, 6 pulmonary artery; 14-17 the valve planes
(mitral 14 between LV and LA, tricuspid 15, aortic 16, pulmonary 17); 7-13 the thin rings
where the veins join the atria and 18-24 the vein stubs beyond them. UK Biobank: 1 LV, 0 RV.
"""
import json
import os
import sys

import numpy as np

CLASSES = ("LV", "RV", "LA", "RA", "arteries", "valve planes", "vein rings and stubs", "other")
FOUR_CHAMBER = {1: "LV", 2: "RV", 3: "LA", 4: "RA", 5: "arteries", 6: "arteries",
                **{t: "valve planes" for t in (14, 15, 16, 17)},
                **{t: "vein rings and stubs" for t in list(range(7, 14)) + list(range(18, 25))}}


def region_class(group, tag):
    tag = int(tag)
    if group == "ukb":
        return {1: "LV", 0: "RV"}.get(tag, "other")
    if group in ("strocchi", "rodero_ct", "rodero_ssm"):
        return FOUR_CHAMBER.get(tag, "other")
    return "LV" if tag == 1 else "other"


def check_labels(rec):
    """Whether the tags touch as the four-chamber labels say: each valve plane between its
    chamber and its atrium or artery, each ring between an atrium and a stub."""
    adj = rec.get("source", {}).get("faces_between_tags", {})
    pairs = {tuple(sorted(int(x) for x in k.split("-") if x)) for k, v in adj.items()
             if not k.endswith("--1") and v > 0}
    want = [(1, 14), (3, 14), (2, 15), (4, 15), (1, 16), (5, 16), (2, 17), (6, 17)]
    return all(p in pairs for p in want)


def uniform_count(volume_mL, h_mm):
    """Elements of a mesh of regular tetrahedra of edge h filling the volume."""
    return volume_mL * 1e3 / (h_mm ** 3 / (6 * np.sqrt(2)))


def rows(summary):
    hearts, regions = [], []
    for r in summary:
        src = r.get("source", {})
        vol = sum(t["volume_mL"] for t in src.get("tags", {}).values())
        base = dict(name=r["name"], group=r["group"], source_tets=src.get("n_tets"), volume_mL=round(vol, 1),
                    n_tags=len(src.get("tags", {})), labels_as_documented=check_labels(r) if r["group"] in
                    ("strocchi", "rodero_ct", "rodero_ssm") else None,
                    cut_mmg_ok=r.get("cut_mmg", {}).get("ok"), cut_mmg_tets=r.get("cut_mmg", {}).get("n_tets"),
                    cut_mmg_error=r.get("cut_mmg", {}).get("error"), error=r.get("error"))
        for h, w in r.get("whole", {}).items():
            row = dict(base, h_mm=float(h), ok=w.get("ok"), first_try=bool(w.get("ok") and len(w["tries"]) == 1),
                       tries=len(w.get("tries", [])))
            if w.get("ok"):
                q, e, s = w["quality"], w["edge_mm"], w["surface_mm"]
                row.update(tets=w["n_tets"], uniform_tets=round(uniform_count(vol, float(h))),
                           excess=round(w["n_tets"] / uniform_count(vol, float(h)), 2),
                           nodes_p2=w["n_nodes_p2"], q_min=q["min"], q_p01=q["p01"], q_mean=q["mean"],
                           q_below_0_1=q["below_0_1"], edge_p05=e["p05"], edge_median=e["median"], edge_p95=e["p95"],
                           volume_ratio=w["volume_ratio"], surface_p95=s["new_to_old_p95"],
                           surface_max=s["new_to_old_max"], inverted=w["inverted"], components=w["components"],
                           interfaces_lost=len(set(w["interface_pairs_src"]) - set(w["interface_pairs_new"])),
                           dropped=w.get("dropped"), retagged=w.get("retagged"), t_mmg=w.get("t_mmg"))
                acc = {}
                for t, tr in w["tags"].items():
                    c = region_class(r["group"], t)
                    regions.append(dict(name=r["name"], group=r["group"], h_mm=float(h), tag=int(t), region=c,
                                        tets=tr.get("n_new"), vol_src_mL=tr.get("vol_src_mL"),
                                        vol_new_mL=tr.get("vol_new_mL"), thickness_mm=tr.get("thickness_mm"),
                                        across=tr.get("across"), interior_node_share=tr.get("interior_node_share"),
                                        q_min=tr.get("quality_min"), components=tr.get("components")))
                    if tr.get("across") is not None:
                        acc.setdefault(c, []).append((tr["vol_new_mL"], tr["across"], tr.get("n_new", 0)))
                for c, v in acc.items():
                    w_ = np.array([x[0] for x in v])
                    row[f"across_{c}"] = float(np.average([x[1] for x in v], weights=w_)) if w_.sum() > 0 else None
                    row[f"tets_{c}"] = int(sum(x[2] for x in v))
            hearts.append(row)
        if not r.get("whole"):
            hearts.append(dict(base, ok=False))
    return hearts, regions


def groups(hearts):
    import pandas as pd
    df = pd.DataFrame(hearts)
    out = []
    for (g, h), d in df.dropna(subset=["h_mm"]).groupby(["group", "h_mm"]):
        ok = d[d.ok == True]   # noqa: E712
        rec = dict(group=g, h_mm=h, hearts=len(d), meshed=int(len(ok)), first_try=int(d.first_try.sum()),
                   cut_mmg_ok=int(d.cut_mmg_ok.fillna(False).sum()) if h == d.h_mm.min() else None)
        for k in ("tets", "excess", "q_min", "q_p01", "edge_p05", "edge_median", "volume_ratio", "surface_p95",
                  "across_LV", "across_RV", "across_LA", "across_RA", "across_valve planes",
                  "across_vein rings and stubs"):
            if k in ok and ok[k].notna().any():
                rec[k + "_median"] = float(ok[k].median())
                rec[k + "_min"] = float(ok[k].min())
                rec[k + "_max"] = float(ok[k].max())
        out.append(rec)
    return out


def section_polygons(z, key, origin, basis):
    """Polygons of one section in the plane's 2D coordinates [mm] and their tags."""
    xyz, off, tag = z[f"{key}_xyz"], z[f"{key}_offsets"], z[f"{key}_tag"]
    uv = (xyz - origin) @ basis.T * 1e3
    return [uv[off[i]:off[i + 1]] for i in range(len(off) - 1)], tag


def view_basis(z):
    """In-plane axes for one heart's sections: the long axis of the source section up,
    base up (the end with the atria, or the wider end), shared by all its sections."""
    n = z["normal"] / np.linalg.norm(z["normal"])
    a = np.cross(n, [1.0, 0.0, 0.0])
    if np.linalg.norm(a) < 0.1:
        a = np.cross(n, [0.0, 1.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    xyz = z["source_xyz"] - z["origin"]
    uv = np.stack([xyz @ a, xyz @ b], 1)
    w, U = np.linalg.eigh(np.cov(uv.T))
    up = U[:, -1]
    e_up = up[0] * a + up[1] * b
    e_side = np.cross(n, e_up)
    tag = np.repeat(z["source_tag"], np.diff(z["source_offsets"]))
    s = (z["source_xyz"] - z["origin"]) @ e_up
    atria = np.isin(tag, (3, 4))
    if atria.sum() > 10:
        flip = s[atria].mean() < s.mean()
    else:
        hi, lo = s > np.quantile(s, 0.8), s < np.quantile(s, 0.2)
        side = (z["source_xyz"] - z["origin"]) @ e_side
        flip = np.ptp(side[hi]) < np.ptp(side[lo])
    if flip:
        e_up, e_side = -e_up, -e_side
    return z["origin"], np.stack([e_side, e_up])


def main():
    import pandas as pd
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    summary = json.load(open(os.path.join(src, "summary.json")))
    hearts, regions = rows(summary)
    pd.DataFrame(hearts).to_csv(os.path.join(out, "mesh_whole_hearts.csv"), index=False)
    pd.DataFrame(regions).to_csv(os.path.join(out, "mesh_whole_regions.csv"), index=False)
    pd.DataFrame(groups(hearts)).to_csv(os.path.join(out, "mesh_whole_groups.csv"), index=False)
    print(pd.DataFrame(groups(hearts)).to_string())


if __name__ == "__main__":
    main()
