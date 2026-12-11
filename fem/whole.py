"""Whole four-chamber hearts for svMultiPhysics: the tissue of each tag of a
tagged mesh (the meshes of Strocchi et al. 2020 and Rodero et al. 2021,
remeshed whole by patient.remesh_whole), its closed cavities, the faces of the
boundary conditions, ventricular fibers and quadratic nodes.

Tags 1 to 6 are the LV, RV, LA and RA myocardium, the aorta and the pulmonary
artery in both cohorts. The other tags are told apart by what they touch and
line: a valve plane touches both of its pair (mitral LV-LA, tricuspid RV-RA,
aortic LV-aorta, pulmonary RV-pulmonary artery) more than any other tag does;
a vein plane closes an atrial cavity, so its boundary faces line one; a ring
lies around a cut vein and lines none. Of the rings, the two of the left
atrium nearest the right atrium are the right pulmonary veins, and of the two
of the right atrium the one nearer the aorta is the superior vena cava (the
labels of Strocchi et al. say which is which; this rule needs no label order).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import patient  # noqa: E402

FIXED = {1: "LV", 2: "RV", 3: "LA", 4: "RA", 5: "aorta", 6: "pulmonary artery"}
VALVES = {(1, 3): "mitral", (2, 4): "tricuspid", (1, 5): "aortic", (2, 6): "pulmonary"}
CHAMBERS = {1: "LV", 2: "RV", 3: "LA", 4: "RA"}
# svMultiPhysics domain of each tissue (Domain_file_path, cell array DOMAIN_ID)
TISSUES = ("LV", "RV", "LA", "RA", "aorta", "pulmonary artery", "rings", "valve planes", "vein planes")
DOMAIN = {t: i + 1 for i, t in enumerate(TISSUES)}
_PAIRS = ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))      # VTK TET10 edge order


def contacts(tets, tags):
    """Faces shared by each pair of tags: {a: {b: faces}} both ways."""
    tri, ref, _ = patient.region_faces(tets, tags)
    r = ref[ref > 0]
    pairs, n = np.unique(r, return_counts=True)
    out = {}
    for p, c in zip(pairs.tolist(), n.tolist()):
        a, b = p // 1000 - 1, p % 1000 - 1
        out.setdefault(a, {})[b] = c
        out.setdefault(b, {})[a] = c
    return out


def _areas(P, tri):
    return 0.5 * np.linalg.norm(np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]]), axis=1)


def classify(points, tets, tags, voids=None, lining_min=0.2):
    """The tissue of each tag (module docstring): {tag: dict(tissue, name,
    ...)}; a vein plane also has its ring, a ring its atrium, the lining
    share (area of its boundary on a cavity over its whole boundary) and,
    for the veins with springs, right_pv or svc True."""
    from scipy.spatial import cKDTree
    P = np.asarray(points, float)
    T = np.asarray(tets)[:, :4]
    tags = np.asarray(tags).astype(np.int64)
    v = patient.boundary_voids(P, T) if voids is None else voids
    nb = contacts(T, tags)
    present = [int(t) for t in np.unique(tags)]
    out = {t: dict(tissue=FIXED[t], name=FIXED[t]) for t in present if t in FIXED}
    free = [t for t in present if t not in FIXED]
    for (a, b), valve in VALVES.items():
        cand = [(min(nb.get(t, {}).get(a, 0), nb.get(t, {}).get(b, 0)), t) for t in free if t not in out]
        best = max(cand, default=(0, None))
        if best[0] > 0:
            out[best[1]] = dict(tissue="valve planes", name=f"{valve} valve plane", between=(a, b))
    A = _areas(P, v["tri"])
    own = tags[v["owner"]]
    rest = [t for t in free if t not in out]
    for t in rest:
        m = own == t
        share = float(A[m & (v["void"] > 0)].sum() / A[m].sum()) if m.any() else 0.0
        out[t] = dict(tissue="vein planes" if share >= lining_min else "rings", lining=share)
    rings = [t for t in rest if out[t]["tissue"] == "rings"]
    for t in rings:
        side = {a: nb.get(t, {}).get(a, 0) for a in (3, 4)}
        out[t]["atrium"] = max(side, key=side.get) if max(side.values()) > 0 else None
    for t in rest:
        if out[t]["tissue"] == "vein planes":
            c = {r: nb.get(t, {}).get(r, 0) for r in rings}
            out[t]["ring"] = max(c, key=c.get) if c and max(c.values()) > 0 else None
    cen = P[T].mean(axis=1)
    ring_c = {t: cen[tags == t].mean(axis=0) for t in rings}
    la = [t for t in rings if out[t]["atrium"] == 3]
    ra = [t for t in rings if out[t]["atrium"] == 4]
    if ra and (tags == 5).any():
        d = cKDTree(cen[tags == 5]).query(np.array([ring_c[t] for t in ra]))[0]
        for t, dd in zip(ra, d):
            out[t].update(dist_aorta_mm=float(dd * 1e3))
        svc = ra[int(np.argmin(d))]
        for t in ra:
            out[t].update(name="SVC ring" if t == svc else "IVC ring", svc=t == svc)
    if la and (tags == 4).any():
        d = cKDTree(cen[tags == 4]).query(np.array([ring_c[t] for t in la]))[0]
        right = [la[i] for i in np.argsort(d)[:2]] if len(la) >= 3 else [la[int(np.argmin(d))]]
        for t, dd in zip(la, d):
            out[t].update(dist_ra_mm=float(dd * 1e3), right_pv=t in right,
                          name="right pulmonary vein ring" if t in right else "left vein or appendage ring")
    for t in rest:
        if out[t]["tissue"] == "vein planes" and out[t].get("ring") is not None:
            out[t]["name"] = out[out[t]["ring"]].get("name", "ring").replace("ring", "plane")
    return out


def _tri6(T2, tri, owner):
    """Quadratic faces (VTK TRI6: corners, then mid-edge nodes of 01, 12, 20)
    of linear boundary triangles, from the TET10 elements that own them."""
    E = T2[owner]
    loc = np.stack([np.argmax(E[:, :4] == tri[:, [i]], axis=1) for i in range(3)], axis=1)
    lut = -np.ones((4, 4), np.int64)
    for k, (i, j) in enumerate(_PAIRS):
        lut[i, j] = lut[j, i] = 4 + k
    mids = [E[np.arange(len(tri)), lut[loc[:, i], loc[:, (i + 1) % 3]]] for i in range(3)]
    return np.column_stack([tri] + mids)


def whole_heart(mesh, order=2, springs=("right_pv", "svc"), lining_min=0.2, alpha=(60.0, -60.0), log=None):
    """A four-chamber heart ready for svMultiPhysics from a linear tagged mesh
    (points [m], tets, tags; the output of patient.remesh_whole): its tissues
    (classify) as domains (DOMAIN), its four closed cavities, the faces
    cav_LV, cav_RV, cav_LA, cav_RA (all of each cavity's surface, valve and
    vein planes included), epi (the outer surface of the ventricles, for the
    pericardium), springs (the outer surface of the rings named in springs)
    and outer (the whole outer surface, which carries no condition), rule-based fibers in the ventricles (+60 to -60 degrees, the
    LV long axis from its apex to the valve planes' centroid; elsewhere an
    arbitrary orthonormal pair, which the isotropic tissues do not use), and
    for order 2 straight-sided quadratic elements. Returns dict(points,
    cells, order, faces {name: (conn, parent)}, domain (E,), tags, fibers,
    classes, cavities {chamber: volume [m^3]}, pockets (volumes [m^3] of the
    other cavities, which carry no load), axis, base_center, apex)."""
    log = log or (lambda *a: None)
    P = np.asarray(mesh["points"], float)
    T = np.asarray(mesh["tets"])[:, :4].astype(np.int64)
    tags = np.asarray(mesh["tags"]).astype(np.int64)
    v = patient.boundary_voids(P, T)
    classes = classify(P, T, tags, v, lining_min=lining_min)
    own = tags[v["owner"]]
    tissue = np.array([DOMAIN[classes[int(t)]["tissue"]] for t in tags])
    # cavities: a chamber's is the largest lined mostly by it; the others are
    # pockets of the outside that structures enclose where they touch (no load)
    cav, pockets = {}, []
    A = _areas(P, v["tri"])
    for k in range(1, len(v["cavities"]) + 1):          # largest first
        sel = v["void"] == k
        vol = -float(v["volume"][v["cavities"][k - 1]])
        share = {c: A[sel & (own == c)].sum() for c in CHAMBERS}
        ch = CHAMBERS[max(share, key=share.get)] if max(share.values()) > 0 else None
        if ch is None or ch in cav:
            pockets.append(vol)
        else:
            cav[ch] = dict(sel=sel, volume=vol)
    missing = [c for c in CHAMBERS.values() if c not in cav]
    if missing:
        raise ValueError(f"no closed cavity of the {', '.join(missing)}")
    faces = {f"cav_{c}": (v["tri"][d["sel"]], v["owner"][d["sel"]]) for c, d in cav.items()}
    outer = v["void"] == 0
    vent = np.isin(own, (1, 2))
    faces["epi"] = (v["tri"][outer & vent], v["owner"][outer & vent])
    ring_tags = [t for t, c in classes.items() if c["tissue"] == "rings" and any(c.get(s) for s in springs)]
    sp = outer & np.isin(own, ring_tags)
    faces["springs"] = (v["tri"][sp], v["owner"][sp])
    faces["outer"] = (v["tri"][outer], v["owner"][outer])        # no condition: for pictures
    # LV long axis: apex = the LV epicardial node farthest from the centroid of the valve planes
    vp = [t for t, c in classes.items() if c["tissue"] == "valve planes" and c.get("between", (0, 0))[0] in (1, 2)
          and c["between"][1] in (3, 4)]
    cb = P[np.unique(T[np.isin(tags, vp)])].mean(axis=0)
    lv_epi = np.unique(v["tri"][outer & (own == 1)])
    apex = P[lv_epi[np.argmax(np.linalg.norm(P[lv_epi] - cb, axis=1))]]
    axis = (cb - apex) / np.linalg.norm(cb - apex)
    # rule-based fibers in the ventricles
    ve = np.flatnonzero(np.isin(tags, (1, 2)))
    sub = dict(points=P, cells=T[ve], region=np.where(tags[ve] == 1, 1, 2),
               faces={"lv_endo": (v["tri"][cav["LV"]["sel"] & (own == 1)], None),
                      "rv_endo": (v["tri"][cav["RV"]["sel"] & (own == 2)], None),
                      "epi": faces["epi"]})
    fib = patient.rule_fibers(sub, *alpha, axis=axis)
    fiber = np.tile([1.0, 0.0, 0.0], (len(T), 1))
    sheet = np.tile([0.0, 1.0, 0.0], (len(T), 1))
    fiber[ve], sheet[ve] = fib["fiber"], fib["sheet"]
    out = dict(points=P, cells=T, order=1, domain=tissue, tags=tags, classes=classes, axis=axis, base_center=cb,
               apex=apex, cavities={c: d["volume"] for c, d in cav.items()}, pockets=pockets,
               fibers=dict(fiber=fiber, sheet=sheet))
    if order == 2:
        X2, T2 = patient.straight_tet10(P, T)
        out.update(points=X2, cells=T2, order=2)
        faces = {n: (_tri6(T2, c, p), p) for n, (c, p) in faces.items()}
    out["faces"] = faces
    log(f"whole heart: {len(T)} elements, domains "
        f"{ {TISSUES[d - 1]: int(n) for d, n in zip(*np.unique(tissue, return_counts=True))} }, cavities "
        f"{ {c: round(x * 1e6, 2) for c, x in out['cavities'].items()} } mL, {len(pockets)} pockets "
        f"({sum(pockets) * 1e6:.3f} mL), faces "
        f"{ {n: len(c) for n, (c, _) in faces.items()} }, spring rings {ring_tags}")
    return out


def lv_rv_coordinate(wh, face="epi"):
    """Left-to-right coordinate phi of the nodes of a face (in the order of
    np.unique of its connectivity), as fem.cases.lv_rv_coordinate gives it for
    the cut hearts: harmonic in the ventricular wall (tissues LV and RV, linear
    tetrahedra on the corner nodes), 1 on the LV cavity, -1 on the RV cavity,
    zero normal derivative elsewhere; a mid-edge node of the face takes the
    mean of its edge. A small mass term keeps a piece of wall that touches no
    cavity at 0 (its equations would otherwise be singular); elsewhere it
    changes phi by about 1e-6."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import spsolve
    T = wh["cells"]
    tet = T[np.isin(wh["domain"], (DOMAIN["LV"], DOMAIN["RV"]))][:, :4]
    used = np.unique(tet)
    loc = np.searchsorted(used, tet)
    X = wh["points"][used]
    M = np.transpose(X[loc[:, 1:]] - X[loc[:, [0]]], (0, 2, 1))   # edge vectors as columns
    Minv = np.linalg.inv(M)
    G = np.concatenate([-Minv.sum(axis=1, keepdims=True), Minv], axis=1)   # gradients of the 4 shape functions
    vol = np.abs(np.linalg.det(M)) / 6.0
    Ke = vol[:, None, None] * np.einsum("eik,ejk->eij", G, G)
    n = len(used)
    K = coo_matrix((Ke.ravel(), (np.repeat(loc, 4, axis=1).ravel(), np.tile(loc, (1, 4)).ravel())),
                   shape=(n, n)).tocsr()
    size = np.linalg.norm(X.max(axis=0) - X.min(axis=0))
    K = K + diags(1e-6 * np.bincount(loc.ravel(), np.repeat(vol / 4.0, 4), minlength=n) / size**2)
    phi = np.zeros(n)
    fixed = np.zeros(n, bool)
    for name, value in (("cav_LV", 1.0), ("cav_RV", -1.0)):
        on = np.isin(used, np.unique(wh["faces"][name][0][:, :3]))
        phi[on], fixed[on] = value, True
    free = ~fixed
    phi[free] = spsolve(K[free][:, free].tocsc(), -K[free][:, fixed] @ phi[fixed])
    conn = wh["faces"][face][0]
    nodes = np.unique(conn)
    out = np.zeros(len(nodes))
    corner = np.unique(conn[:, :3])
    out[np.searchsorted(nodes, corner)] = phi[np.searchsorted(used, corner)]
    if conn.shape[1] == 6:   # mid-edge nodes of (0,1), (1,2), (2,0)
        c = np.searchsorted(nodes, conn)
        for m, (a, b) in zip((3, 4, 5), ((0, 1), (1, 2), (2, 0))):
            out[c[:, m]] = 0.5 * (out[c[:, a]] + out[c[:, b]])
    return np.clip(out, -1.0, 1.0)


def apex_base(wh, face="epi"):
    """Apico-basal coordinate of the nodes of a face (in the order of
    np.unique of its connectivity): 0 at the apex, 1 at the height of the
    valve planes' centroid, along the LV long axis; clipped to [0, 1]."""
    P = wh["points"]
    nodes = np.unique(wh["faces"][face][0])
    L = np.linalg.norm(wh["base_center"] - wh["apex"])
    return np.clip((P[nodes] - wh["apex"]) @ wh["axis"] / L, 0.0, 1.0)
