"""Tables and section data from the whole-heart meshing test (hpc/mesh_whole.py).

    python analysis/mesh_whole_report.py MESH_WHOLE_DIR OUT_DIR

writes OUT_DIR/mesh_whole_hearts.csv (one row per heart and size), mesh_whole_groups.csv
(per cohort group), mesh_whole_regions.csv (per heart, size and tag),
mesh_whole_region_groups.csv (per cohort group, size and region class) and, for a run
that recorded cavities, mesh_whole_cavities.csv (the closure table, cavity_rows). The
section figure is drawn from the *_sections.npz files by the caller, with the helpers here
(region_class, section_polygons).

Region classes. Four-chamber sources (Strocchi et al. 2020, Rodero et al. 2021): 1 LV, 2 RV,
3 LA, 4 RA myocardium and 5 aorta, 6 pulmonary artery in every heart; the other tags are
numbered differently by the two sources (Strocchi: valve planes 14-17, Rodero: 7-10; two
Strocchi hearts have one vein fewer), so they are classed by which tags they touch: each
valve plane is the tag with the largest contact with both of its pair (LV-LA mitral, RV-RA
tricuspid, LV-aorta aortic, RV-pulmonary artery pulmonary), every other tag a vein ring or
stub (some rings touch a ventricle too). UK Biobank: 1 LV, 0 RV, 4-7 valve planes (lids
that touch one ventricle each). eva (Pfaller et al. 2019; its preparation took tag 1 as
both ventricles, 2-4 as the base, 3 as the aorta): 1 ventricles, 2 atria, 3 aorta,
4 pulmonary artery, 5 epicardial fat.
"""
import json
import os
import sys

import numpy as np

CLASSES = ("LV", "RV", "ventricles", "LA", "RA", "atria", "arteries", "valve planes", "vein rings and stubs",
           "epicardial fat", "other")
FIXED = {1: "LV", 2: "RV", 3: "LA", 4: "RA", 5: "arteries", 6: "arteries"}
VALVES = {(1, 3): "mitral", (2, 4): "tricuspid", (1, 5): "aortic", (2, 6): "pulmonary"}
FOUR_CHAMBER_GROUPS = ("strocchi", "rodero_ct", "rodero_ssm")
EVA = {1: ("ventricles", "LV and RV"), 2: ("atria", "LA and RA"), 3: ("arteries", "aorta"),
       4: ("arteries", "pulmonary artery"), 5: ("epicardial fat", "epicardial fat")}


def touching(adj, min_faces=1):
    """{tag: {other tag: shared faces}} from tag_adjacency's 'a-b' counts (free faces left out)."""
    out = {}
    for k, v in adj.items():
        if k.endswith("--1") or v < min_faces:
            continue
        a, b = (int(x) for x in k.split("-"))
        out.setdefault(a, {})[b] = v
        out.setdefault(b, {})[a] = v
    return out


def classify_tags(group, adj):
    """{tag: (class, name)} of one heart, from which tags touch which."""
    nb = touching(adj)
    if group == "ukb":
        out = {1: ("LV", "LV"), 0: ("RV", "RV")}
        for t, n in nb.items():
            if t not in out:
                side = [u for u in n if u in (0, 1)]
                out[t] = ("valve planes", "valve plane of the " + "/".join(out[u][1] for u in sorted(side))) if side \
                    else ("other", "")
        return out
    if group == "pfaller":
        return dict(EVA)
    if group not in FOUR_CHAMBER_GROUPS:
        return {1: ("LV", "myocardium")}
    out = {t: (FIXED[t], {5: "aorta", 6: "pulmonary artery"}.get(t, FIXED[t])) for t in nb if t in FIXED}
    free = [t for t in nb if t not in FIXED]
    for (a, b), valve in VALVES.items():
        cand = [(min(nb[t].get(a, 0), nb[t].get(b, 0)), t) for t in free if t not in out]
        best = max(cand, default=(0, None))
        if best[0] > 0:
            out[best[1]] = ("valve planes", valve + " valve plane")
    for t in free:
        out.setdefault(t, ("vein rings and stubs", "vein"))
    return out


def region_class(group, tag, classes=None):
    if classes is not None:
        return classes.get(int(tag), ("other", ""))[0]
    return {"ukb": {1: "LV", 0: "RV"}}.get(group, {1: "LV"}).get(int(tag), "other")


def check_labels(rec):
    """Whether a four-chamber heart has the four valve planes, each between its pair."""
    cl = classify_tags(rec["group"], rec.get("source", {}).get("faces_between_tags", {}))
    return sorted(n for c, n in cl.values() if c == "valve planes") == sorted(v + " valve plane" for v in VALVES.values())


def uniform_count(volume_mL, h_mm):
    """Elements of a mesh of regular tetrahedra of edge h filling the volume."""
    return volume_mL * 1e3 / (h_mm ** 3 / (6 * np.sqrt(2)))


def rows(summary):
    hearts, regions = [], []
    for r in summary:
        src = r.get("source", {})
        vol = sum(t["volume_mL"] for t in src.get("tags", {}).values())
        base = dict(name=r["name"], group=r["group"], source_tets=src.get("n_tets"), volume_mL=round(vol, 1),
                    n_tags=len(src.get("tags", {})), four_valve_planes=check_labels(r) if r["group"] in
                    FOUR_CHAMBER_GROUPS else None,
                    cut_mmg_ok=r.get("cut_mmg", {}).get("ok"), cut_mmg_tets=r.get("cut_mmg", {}).get("n_tets"),
                    cut_mmg_error=r.get("cut_mmg", {}).get("error"), error=r.get("error"))
        classes = classify_tags(r["group"], src.get("faces_between_tags", {}))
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
                    c = region_class(r["group"], t, classes)
                    regions.append(dict(name=r["name"], group=r["group"], h_mm=float(h), tag=int(t), region=c,
                                        region_name=classes.get(int(t), ("", ""))[1], heart_tets=w["n_tets"],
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


def cavity_rows(summary):
    """The closure table: per heart and size, the volume (mL) of each
    chamber's cavity (the largest lined mostly by it) in the source, after
    cleaning (patient.clean_whole) and after remeshing, its largest relative
    change, the other cavities (pockets that structures enclose where they
    touch; small voids filled by the cleaning are not among them), what the
    cleaning did (cones over pinched walls, elements dropped, small voids
    filled, nodes left non-manifold) and the quality of the first MMG pass and
    of the optimized mesh."""
    out = []
    for r in summary:
        names = {0: "RV", 1: "LV"} if r["group"] == "ukb" else CHAMBERS
        for h, w in r.get("whole", {}).items():
            row = dict(name=r["name"], group=r["group"], h_mm=float(h), ok=w.get("ok"))
            cav = w.get("cavities") or {}
            if not w.get("ok") or not cav:
                out.append(row)
                continue

            def split(rows_):
                ch, rest = {}, []
                for x in sorted(rows_ or [], key=lambda x: -x["volume_mL"]):
                    n = names.get(x["chamber"])
                    if n is None or n in ch:
                        rest.append(x["volume_mL"])
                    else:
                        ch[n] = x["volume_mL"]
                return ch, rest
            (s, ps), (c, pc), (n, pn) = split(cav.get("src")), split(cav.get("clean")), split(cav.get("new"))
            row.update(chambers_src=len(s), chambers_new=len(n), closed=bool(set(s) == set(n) and len(s) > 0),
                       pockets_src=len(ps), pockets_new=len(pn), pocket_mL_new=round(sum(pn), 4))
            for ch in sorted(set(s) | set(n)):
                row[f"V_{ch}_src"], row[f"V_{ch}_new"] = s.get(ch), n.get(ch)
            rel = [abs(n[k] / s[k] - 1.0) for k in s if k in n]
            row["max_rel_change"] = max(rel) if rel else None
            cl = w.get("clean") or {}
            row.update(cones=cl.get("cones"), cone_elements=cl.get("cone_elements"), dropped=cl.get("dropped"),
                       islands=cl.get("islands"), voids_filled=cl.get("filled"), voids_left=cl.get("voids_left"),
                       nodes_left=cl.get("stuck"), rounds=cl.get("rounds"), optim=w.get("optim"),
                       q_min=w["quality"]["min"], q_below_0_1=w["quality"]["below_0_1"],
                       q_min_first=(w.get("quality_first") or {}).get("min"),
                       below_0_1_first=(w.get("quality_first") or {}).get("below_0_1"))
            out.append(row)
    return out


CHAMBERS = {1: "LV", 2: "RV", 3: "LA", 4: "RA"}


def groups(hearts):
    import pandas as pd
    df = pd.DataFrame(hearts)
    out = []
    for (g, h), d in df.dropna(subset=["h_mm"]).groupby(["group", "h_mm"]):
        ok = d[d.ok == True]   # noqa: E712
        rec = dict(group=g, h_mm=h, hearts=len(d), meshed=int(len(ok)), first_try=int(d.first_try.sum()),
                   cut_mmg_ok=int(d.cut_mmg_ok.fillna(False).sum()) if h == d.h_mm.min() else None)
        for k in ("tets", "excess", "q_min", "q_p01", "q_below_0_1", "edge_p05", "edge_median", "volume_ratio",
                  "surface_p95", "surface_max", "t_mmg",
                  "across_LV", "across_RV", "across_LA", "across_RA", "across_valve planes",
                  "across_vein rings and stubs"):
            if k in ok and ok[k].notna().any():
                rec[k + "_median"] = float(ok[k].median())
                rec[k + "_min"] = float(ok[k].min())
                rec[k + "_max"] = float(ok[k].max())
        out.append(rec)
    return out


def region_groups(regions):
    """Per cohort group, size and region class: the class's share of each heart's elements,
    its volume-weighted wall thickness 2V/A and elements across it, as medians over hearts."""
    import pandas as pd
    df = pd.DataFrame(regions)
    df = df[df.tets.notna() & (df.vol_new_mL > 0)]
    per = []
    for (g, h, n, c), d in df.groupby(["group", "h_mm", "name", "region"]):
        w = d.vol_new_mL
        per.append(dict(group=g, h_mm=h, name=n, region=c, tets=d.tets.sum(), share=d.tets.sum() / d.heart_tets.iloc[0],
                        vol_mL=w.sum(), thickness_mm=np.average(d.thickness_mm, weights=w),
                        across=np.average(d.across, weights=w), q_min=d.q_min.min()))
    per = pd.DataFrame(per)
    out = per.groupby(["group", "h_mm", "region"]).agg(
        hearts=("name", "nunique"), tets_median=("tets", "median"), share_median=("share", "median"),
        vol_mL_median=("vol_mL", "median"), thickness_mm_median=("thickness_mm", "median"),
        thickness_mm_min=("thickness_mm", "min"), across_median=("across", "median"), across_min=("across", "min"),
        q_min_min=("q_min", "min")).reset_index()
    return out


def section_polygons(z, key, origin, basis):
    """Polygons of one section in the plane's 2D coordinates [mm] and their tags."""
    xyz, off, tag = z[f"{key}_xyz"], z[f"{key}_offsets"], z[f"{key}_tag"]
    uv = (xyz - origin) @ basis.T * 1e3
    return [uv[off[i]:off[i + 1]] for i in range(len(off) - 1)], tag


def view_basis(z, lv_tags=(1,), base_tags=(3, 4), rv_tags=()):
    """In-plane axes for one heart's sections, shared by all its sections: up
    along the long axis (the principal direction of the source section's
    lv_tags points), the base on top (the side of base_tags: atria, vessels,
    valve planes or lids; else the wider end) and the RV (rv_tags) on the
    right, as in the paper's biventricular sections."""
    n = z["normal"] / np.linalg.norm(z["normal"])
    a = np.cross(n, [1.0, 0.0, 0.0])
    if np.linalg.norm(a) < 0.1:
        a = np.cross(n, [0.0, 1.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    xyz = z["source_xyz"] - z["origin"]
    tag = np.repeat(z["source_tag"], np.diff(z["source_offsets"]))
    lv = np.isin(tag, lv_tags)
    pick = xyz[lv] if lv.sum() > 10 else xyz
    uv = np.stack([pick @ a, pick @ b], 1)
    w, U = np.linalg.eigh(np.cov(uv.T))
    up = U[:, -1]
    e_up = up[0] * a + up[1] * b
    e_side = np.cross(n, e_up)
    s = xyz @ e_up
    base = np.isin(tag, base_tags)
    if base.sum() > 10:
        flip = s[base].mean() < s[lv if lv.sum() > 10 else slice(None)].mean()
    else:
        hi, lo = s > np.quantile(s, 0.8), s < np.quantile(s, 0.2)
        side = xyz @ e_side
        flip = np.ptp(side[hi]) < np.ptp(side[lo])
    if flip:
        e_up, e_side = -e_up, -e_side
    rv = np.isin(tag, rv_tags)
    if rv.sum() > 10 and lv.sum() > 10 and (xyz[rv] @ e_side).mean() < (xyz[lv] @ e_side).mean():
        e_side = -e_side                       # seen from the other side of the plane
    return z["origin"], np.stack([e_side, e_up])


def rv_tags(classes):
    """The RV's tags, from classify_tags (none where both ventricles are one tag)."""
    return tuple(t for t, (c, _) in classes.items() if c == "RV")


def base_tags(classes):
    """Tags at the base of a heart, from classify_tags: atria, vessels, valve planes and lids."""
    return tuple(t for t, (c, _) in classes.items() if c not in ("LV", "RV", "ventricles", "epicardial fat", "other"))


def main():
    import pandas as pd
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    summary = json.load(open(os.path.join(src, "summary.json")))
    hearts, regions = rows(summary)
    pd.DataFrame(hearts).to_csv(os.path.join(out, "mesh_whole_hearts.csv"), index=False)
    pd.DataFrame(regions).to_csv(os.path.join(out, "mesh_whole_regions.csv"), index=False)
    pd.DataFrame(groups(hearts)).to_csv(os.path.join(out, "mesh_whole_groups.csv"), index=False)
    region_groups(regions).to_csv(os.path.join(out, "mesh_whole_region_groups.csv"), index=False)
    cav = cavity_rows(summary)
    if any("closed" in r for r in cav):
        pd.DataFrame(cav).to_csv(os.path.join(out, "mesh_whole_cavities.csv"), index=False)
    print(pd.DataFrame(groups(hearts)).to_string())


if __name__ == "__main__":
    main()
