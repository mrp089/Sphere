#!/usr/bin/env python3
"""Geometry of the four kolawole23 silicone heart phantoms from their MRI segmentations and FEBio
meshes: LV wall volume and the other inputs of the 0D fits that the PV traces do not contain.

Raw data (one folder per phantom, as supplied by the authors; default location = repository root):
  <name>/Images/3D_SPGR_OVERSAMPLED_0008_cropped.nrrd   3D SPGR MRI of the unloaded phantom
  <name>/Images/myocardium.nrrd                          MITK label map, 1 = silicone wall
  <name>/Images/myocardium.ply                           surface of that label (image frame, mm)
  <name>/FEBio_models/model.feb                          tet10 mesh used in the paper's inverse FE
  <name>/FEBio_models/opt.feb                            segmented LV volumes at the imaged phases

Method
  1. The FE mesh is registered rigidly to the segmentation surface (trimmed ICP on 80 % of the
     points; median residual 0.4-0.5 mm). The rest of the mesh surface are CAD port extensions
     that the segmentation does not contain.
  2. The closed FE surfaces LVendo and RVendo (port openings capped; enclosed LVendo volume = V0 of
     the PV traces) give the cavities, voxelized on a 0.6 mm FE-frame grid and on the MRI grid. The
     lumen of each port tube is tracked slice by slice from its cap until it opens into the chamber.
  3. Tets are classified: CAD port extension (> 1.5 mm outside the segmentation), apical plate
     (below the top face of the clamped anchor), port tube (nearest cavity point on a port lumen),
     LV wall (closer to the LV cavity, or between the cavities: the directions to the nearest LV and
     RV cavity points enclose more than 90 deg), else RV free wall; septum = the part of the LV wall
     where that angle exceeds 120 deg. The segmented voxels get the class of the nearest tet; an
     independent LV/RV split on the MRI grid checks the assignment.
  4. Descriptors in the FE frame (y = normal of the anchor plate = long axis): chamber length H from
     the endocardial apex to the chamber roof, equivalent radius of the largest cross-section, median
     free-wall and septal thickness over the middle half of the free length, gamma_eff.

Usage:  python3 scripts/kolawole_geometry.py [--raw DIR] [--only NAME ...] [--videos DIR] [--no-tables]
Needs numpy, scipy, matplotlib, pynrrd; ffmpeg for the videos.
"""
import argparse, os, re, csv, itertools
import numpy as np
import nrrd
from scipy.spatial import cKDTree
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..")
DATA = os.path.join(REPO, "data", "kolawole23")
MMHG = 0.133322387  # kPa
# folder name -> (csv stem, label used in the roadmap)
PHANTOMS = {"TR13122v2_20%184": ("TR13122v2_20184", "Mg1,s1"), "TR13122v2_25%184": ("TR13122v2_25184", "Mg1,s2"),
            "TR13122v2_30%184": ("TR13122v2_30184", "Mg1,s3"), "TR13121v3_20%184": ("TR13121v3_20184", "Mg2,s1")}
FIXTURE_GAP = 1.5  # mm outside the segmentation -> fixture


# ----------------------------------------------------------------------------- readers
def read_feb(fn):
    txt = open(fn, encoding="latin-1").read()
    nodes = re.search(r"<Nodes[^>]*>(.*?)</Nodes>", txt, re.S).group(1)
    X = np.array([s.split(",") for s in re.findall(r'<node id="\d+">([^<]+)</node>', nodes)], float)
    el = re.search(r'<Elements type="tet10"[^>]*>(.*?)</Elements>', txt, re.S).group(1)
    E = np.array([s.split(",") for s in re.findall(r'<elem id="\d+">([^<]+)</elem>', el)], int) - 1
    S = {n: np.array([s.split(",") for s in re.findall(r'<tri6 id="\d+">([^<]+)</tri6>', b)], int) - 1
         for n, b in re.findall(r'<Surface name="([^"]+)">(.*?)</Surface>', txt, re.S)}
    mat = {k: float(re.search(rf"<{k}>([^<]+)</{k}>", txt).group(1)) for k in ("G", "k")}
    loads = {m[0]: (int(m[1]), float(m[2])) for m in
             re.findall(r'<surface_load name="[^"]*" type="pressure" surface="([^"]+)">\s*<pressure lc="(\d+)">([^<]+)</pressure>', txt)}
    lcs = {int(i): np.array([p.split(",") for p in re.findall(r"<point>([^<]+)</point>", b)], float)
           for i, b in re.findall(r'<load_controller id="(\d+)"[^>]*>(.*?)</load_controller>', txt, re.S)}
    fix = dict(re.findall(r'<bc name="[^"]*" type="fix" node_set="@surface:([^"]+)">\s*<dofs>([^<]+)</dofs>', txt))
    return dict(X=X, E=E, S=S, mat=mat, loads=loads, lcs=lcs, fix=fix)


def read_opt(fn):
    txt = open(fn, encoding="latin-1").read()
    return np.array([p.split(",") for p in re.findall(r"<pt>([^<]+)</pt>", txt)], float)


def read_ply(fn):
    """Binary little-endian PLY with float x, y, z vertices and triangle faces (VTK writer)."""
    with open(fn, "rb") as f:
        head = b""
        while not head.endswith(b"end_header\n"):
            head += f.readline()
        nv = int(re.search(rb"element vertex (\d+)", head).group(1))
        nf = int(re.search(rb"element face (\d+)", head).group(1))
        V = np.frombuffer(f.read(12 * nv), "<f4").reshape(nv, 3).astype(float)
        F = np.frombuffer(f.read(13 * nf), np.dtype([("n", "u1"), ("i", "<i4", 3)]))
    assert (F["n"] == 3).all()
    return V, F["i"].astype(int)


def read_images(d):
    img, hi = nrrd.read(os.path.join(d, "Images", "3D_SPGR_OVERSAMPLED_0008_cropped.nrrd"))
    seg, hs = nrrd.read(os.path.join(d, "Images", "myocardium.nrrd"))
    sp = np.abs(np.diag(np.array(hs["space directions"], float)))
    assert img.shape == seg.shape
    return img.astype(float), seg > 0, sp


# ----------------------------------------------------------------------------- geometry helpers
def boundary_faces(E):
    T = E[:, :4]
    F = np.vstack([T[:, [0, 2, 1]], T[:, [0, 1, 3]], T[:, [0, 3, 2]], T[:, [1, 2, 3]]])
    _, i, c = np.unique(np.sort(F, 1), axis=0, return_index=True, return_counts=True)
    return F[i[c == 1]]


def tet_volumes(X, E):
    a, b, c, d = (X[E[:, i]] for i in range(4))
    return np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) / 6     # straight-edged tet10 (midside nodes verified)


def enclosed_volume(X, F):
    a, b, c = (X[F[:, i]] for i in range(3))
    return abs(np.einsum("ij,ij->i", np.cross(a, b), c).sum() / 6)


def surface_samples(X, F, level=3):
    """Points on a triangulated surface: barycentric lattice with `level` subdivisions per edge."""
    a, b, c = (X[F[:, i]] for i in range(3))
    pts = [a]
    for i, j in itertools.product(range(level + 1), repeat=2):
        if 0 < i + j <= level:
            pts.append(a + (b - a) * i / level + (c - a) * j / level)
    return np.vstack(pts)


def kabsch(A, B):
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def register(src, tgt, keep=0.8, iters=100):
    """Rigid trimmed ICP of mesh surface points `src` onto segmentation surface points `tgt`;
    started from all proper PCA alignments, the best (smallest 80th-percentile residual) is kept."""
    tree = cKDTree(tgt)
    def pca(P):
        w, v = np.linalg.eigh(np.cov((P - P.mean(0)).T))
        return P.mean(0), v[:, ::-1]
    cs, vs = pca(src); ct, vt = pca(tgt)
    best = None
    for sg in itertools.product([1, -1], repeat=3):
        R = vt @ np.diag(sg) @ vs.T
        if np.linalg.det(R) < 0:
            continue
        t = ct - R @ cs
        for _ in range(iters):
            dist, j = tree.query(src @ R.T + t)
            m = dist <= np.quantile(dist, keep)
            Rn, tn = kabsch(src[m], tgt[j[m]])
            done = np.abs(Rn - R).max() < 1e-8 and np.abs(tn - t).max() < 1e-6
            R, t = Rn, tn
            if done:
                break
        dist = tree.query(src @ R.T + t)[0]
        score = np.quantile(dist, keep)
        if best is None or score < best[2]:
            best = (R, t, score, dist)
    return best


def voxelize(V, F, shape, sp, eps=(1.234e-4, 2.345e-4)):
    """Inside mask of a closed triangle surface (vertices V in mm, image frame with origin 0) on the
    voxel grid by ray parity along the third axis through the voxel centres."""
    P = V / sp
    T = P[F]
    I, J, Z = [], [], []
    for tri in T:
        lo = np.ceil(tri[:, :2].min(0) - np.array(eps)).astype(int)
        hi = np.floor(tri[:, :2].max(0) - np.array(eps)).astype(int)
        if (hi < lo).any():
            continue
        ii, jj = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij")
        q = np.stack([ii.ravel() + eps[0], jj.ravel() + eps[1]], 1)
        a, b, c = tri
        M = np.array([[b[0] - a[0], c[0] - a[0]], [b[1] - a[1], c[1] - a[1]]])
        if abs(np.linalg.det(M)) < 1e-14:
            continue
        uv = np.linalg.solve(M, (q - a[:2]).T).T
        inside = (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv.sum(1) <= 1)
        if inside.any():
            uv = uv[inside]
            I.append(ii.ravel()[inside]); J.append(jj.ravel()[inside])
            Z.append(a[2] + uv[:, 0] * (b[2] - a[2]) + uv[:, 1] * (c[2] - a[2]))
    I, J, Z = np.concatenate(I), np.concatenate(J), np.concatenate(Z)
    o = np.lexsort((Z, J, I))
    I, J, Z = I[o], J[o], Z[o]
    mask = np.zeros(shape, bool)
    k = np.arange(shape[2])
    starts = np.flatnonzero(np.r_[True, (np.diff(I) != 0) | (np.diff(J) != 0)])
    ends = np.r_[starts[1:], len(I)]
    bad = 0
    for s, e in zip(starts, ends):
        z = Z[s:e]
        if len(z) % 2:
            bad += 1
            continue
        for z0, z1 in zip(z[0::2], z[1::2]):
            mask[I[s], J[s], (k > z0) & (k < z1)] = True
    return mask, bad


def split_walls(p, cL, cR, cos_max=0.0):
    """LV wall (incl. septum) vs RV free wall for points p, given nearest points cL (LV cavity) and
    cR (RV cavity). Returns (is_lv, is_between); `between` = the directions to the two cavities
    enclose an angle with cosine < cos_max."""
    dL, dR = np.linalg.norm(cL - p, axis=1), np.linalg.norm(cR - p, axis=1)
    cos = np.einsum("ij,ij->i", cL - p, cR - p) / np.maximum(dL * dR, 1e-12)
    between = cos < cos_max
    return (dL <= dR) | (cos < 0), between


def nearest(points, samples):
    return samples[cKDTree(samples).query(points)[1]]


def face_keys(F):
    return {tuple(f) for f in np.sort(F[:, :3], 1)}


def in_faces(F, keys):
    return np.array([tuple(f) in keys for f in np.sort(F[:, :3], 1)])


# ----------------------------------------------------------------------------- analysis
CLASSES = {0: "port fixture", 1: "LV free wall", 2: "septum", 3: "RV free wall", 4: "apical plate",
           5: "LV port tube", 6: "RV port tube"}
GRID = 0.6           # mm, FE-frame grid for the cavity analysis


def port_lumen(cav, cap_pts, o, h, jump=1.8):
    """Lumen of the inflation port tube of a cavity mask on the FE-frame grid (axis 1 = y, ports
    point in +y). Starting at the port cap, the tube cross-section is tracked slice by slice towards
    the apex until it merges with the chamber (area jump > `jump` x running median)."""
    tube = np.zeros_like(cav)
    capi = np.round((cap_pts - o) / h).astype(int)
    foot = np.zeros(cav[:, 0, :].shape, bool)
    foot[capi[:, 0], capi[:, 2]] = True
    foot = ndimage.binary_dilation(foot, iterations=3)
    iy = capi[:, 1].max() + 2
    while iy > capi[:, 1].min() - 10 and not (cav[:, iy, :] & foot).any():
        iy -= 1
    areas = []
    while iy > 0:
        lab, n = ndimage.label(cav[:, iy, :])
        ids = np.unique(lab[foot & (lab > 0)])
        if len(ids) == 0:
            break
        comp = np.isin(lab, ids)
        a = comp.sum()
        if len(areas) > 3 and a > jump * np.median(areas):
            break
        areas.append(a)
        tube[:, iy, :] = comp
        foot = ndimage.binary_dilation(comp, iterations=1)
        iy -= 1
    r_tube = np.sqrt(np.median(areas) / np.pi) * h
    return tube, r_tube, o[1] + (iy + 1) * h


def face_components(F):
    """Connected components (sharing a vertex) of a set of triangles."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    nf = len(F)
    rows = np.repeat(np.arange(nf), 3)
    A = coo_matrix((np.ones(3 * nf), (rows, F[:, :3].ravel())))
    n, lab = connected_components(A @ A.T, directed=False)
    return [F[lab == k] for k in range(n)]


def port_lumens(cav, X, caps, o, h):
    """Union of the port lumens of all caps (one tube per capped opening)."""
    tube = np.zeros_like(cav)
    info = []
    for Fc in face_components(caps):
        pts = X[Fc[:, :3]].mean(1)
        tb, rt, yn = port_lumen(cav, pts, o, h)
        tube |= tb
        info.append(dict(r=rt, y_neck=yn, V=tb.sum() * h ** 3 / 1000, cap=pts.mean(0)))
    info.sort(key=lambda p: -p["y_neck"])
    return tube, info


def analyse(d):
    name = os.path.basename(d)
    feb = read_feb(os.path.join(d, "FEBio_models", "model.feb"))
    opt = read_opt(os.path.join(d, "FEBio_models", "opt.feb"))
    X, E, S = feb["X"], feb["E"], feb["S"]
    img, seg, sp = read_images(d)
    Vply, Fply = read_ply(os.path.join(d, "Images", "myocardium.ply"))
    vox = np.prod(sp) / 1000.0                                     # mL per MRI voxel
    r = dict(name=name, csv=PHANTOMS[name][0], label=PHANTOMS[name][1], voxel_mm=sp, shape=seg.shape)

    # -- 1. registration FE mesh -> MRI frame (x_img = R x_fe + t)
    BF = boundary_faces(E)
    src = X[np.unique(BF)]
    src = src[np.random.default_rng(0).choice(len(src), min(10000, len(src)), replace=False)]
    R, t, score, dist = register(src, Vply)
    r.update(R=R, t=t, reg_median_mm=np.median(dist), reg_p80_mm=score, reg_p95_mm=np.quantile(dist, 0.95))

    # -- 2. cavities on an FE-frame grid; port tube lumens
    lv_cap = ~in_faces(S["LVendo"], face_keys(S["LVpressure"]))
    rv_cap = ~in_faces(S["RVendo"], face_keys(S["RVpressure"]))
    r["V0_LV"] = enclosed_volume(X, S["LVendo"][:, :3]) / 1000
    r["V0_RV"] = enclosed_volume(X, S["RVendo"][:, :3]) / 1000
    r["V0_LV_opt"] = -opt[0, 1] / 1000
    h = GRID
    o = X.min(0) - 3 * h
    shp = tuple(np.ceil((X.max(0) - o) / h).astype(int) + 4)
    LVg, b1 = voxelize(X - o, S["LVendo"][:, :3], shp, np.full(3, h))
    RVg, b2 = voxelize(X - o, S["RVendo"][:, :3], shp, np.full(3, h))
    tubeL, r["ports_LV"] = port_lumens(LVg, X, S["LVendo"][lv_cap], o, h)
    tubeR, r["ports_RV"] = port_lumens(RVg, X, S["RVendo"][rv_cap], o, h)
    r["n_ports_LV"], r["n_ports_RV"] = len(r["ports_LV"]), len(r["ports_RV"])
    r["y_neck_LV"] = min(p["y_neck"] for p in r["ports_LV"])
    v3 = h ** 3 / 1000
    r.update(V0_LV_grid=LVg.sum() * v3, V_port_LV=tubeL.sum() * v3, V_port_RV=tubeR.sum() * v3, odd_rays=b1 + b2)
    r["V0_LV_chamber"] = r["V0_LV"] - r["V_port_LV"]
    r["V0_RV_chamber"] = r["V0_RV"] - r["V_port_RV"]

    # -- 3. classify the FE tets
    C = X[E[:, :4]].mean(1)
    vol = tet_volumes(X, E) / 1000
    dout = ndimage.distance_transform_edt(~seg, sampling=sp)
    outside = ndimage.map_coordinates(dout, ((C @ R.T + t) / sp).T, order=1, mode="nearest") > FIXTURE_GAP
    F = S["FixedApicalAnchor"][:, :3]
    a, b, c = X[F[:, 0]], X[F[:, 1]], X[F[:, 2]]
    nrm = np.cross(b - a, c - a)
    ar = np.linalg.norm(nrm, axis=1)
    up = nrm[:, 1] / ar > 0.9                                      # exposed top face of the plate
    yc = (a[:, 1] + b[:, 1] + c[:, 1])[up] / 3
    o_ = np.argsort(yc)
    r["y_plate_top"] = yc[o_][np.searchsorted(np.cumsum(ar[up][o_]), 0.5 * ar[up].sum())]
    r["y_plate_bottom"] = X[:, 1].min()
    r["T_plate"] = r["y_plate_top"] - r["y_plate_bottom"]
    plate = C[:, 1] < r["y_plate_top"]
    SL, SR = surface_samples(X, S["LVendo"]), surface_samples(X, S["RVendo"])
    cL, cR = nearest(C, SL), nearest(C, SR)
    lv, betw = split_walls(C, cL, cR)
    sep = split_walls(C, cL, cR, cos_max=-0.5)[1]
    def on_tube(P, tube):
        dil = ndimage.binary_dilation(tube, iterations=3)
        ijk = np.clip(np.round((P - o) / h).astype(int), 0, np.array(shp) - 1)
        return dil[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    tL, tR = on_tube(cL, tubeL), on_tube(cR, tubeR)
    cls = np.where(lv, np.where(sep, 2, 1), 3)
    cls = np.where(lv & tL, 5, cls)
    cls = np.where(~lv & tR, 6, cls)
    cls = np.where(plate, 4, cls)
    cls = np.where(outside & ~plate, 0, cls)
    r["V_mesh_total"] = vol.sum()
    for k, nm in CLASSES.items():
        r["V_" + nm.replace(" ", "_")] = vol[cls == k].sum()
    r["Vw_LV"] = vol[(cls == 1) | (cls == 2)].sum()                # LV wall for the 0D model
    dL, dR = np.linalg.norm(cL - C, axis=1), np.linalg.norm(cR - C, axis=1)
    r["Vw_LV_half"] = vol[((cls == 1) | (cls == 2) | (cls == 3)) & (dL <= dR)].sum()   # septum split at its mid-surface
    r["Vw_RV"] = vol[cls == 3].sum()

    # -- 4. descriptors in the FE frame (y = plate normal = long axis)
    chamber = LVg & ~tubeL
    ii = np.argwhere(chamber)
    Pc = o + ii * h
    r["y_apex_endo"] = Pc[:, 1].min()
    r["y_roof_endo"] = Pc[:, 1].max()
    r["H_endo"] = r["y_roof_endo"] - r["y_apex_endo"]
    r["H_free"] = r["y_roof_endo"] - r["y_plate_top"]
    r["V_LV_below_plate"] = (Pc[:, 1] < r["y_plate_top"]).sum() * v3
    w_, v_ = np.linalg.eigh(np.cov((Pc - Pc.mean(0)).T))
    r["LV_axis_tilt_deg"] = np.degrees(np.arccos(abs(v_[1, -1])))
    # LV-centred frame for the LV videos: e_L = chamber principal axis (towards the base),
    # e_1 = towards the RV chamber (LV-RV long-axis plane), e_2 = e_L x e_1
    cLV = Pc.mean(0)
    eL = v_[:, -1] * np.sign(v_[1, -1])
    cRV = (o + np.argwhere(RVg & ~tubeR) * h).mean(0)
    e1 = (cRV - cLV) - ((cRV - cLV) @ eL) * eL
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(eL, e1)
    q = Pc - cLV
    r["lv_frame"] = dict(c=cLV, eL=eL, e1=e1, e2=e2, v_apex=(q @ eL).min(), v_roof=(q @ eL).max(),
                         ext1=np.percentile(q @ e1, [5, 95]), ext2=np.percentile(q @ e2, [5, 95]))
    A = chamber.sum(axis=(0, 2)) * h * h
    r["A_y"], r["y_A"] = A, o[1] + np.arange(shp[1]) * h
    r["R_eq"] = np.sqrt(A.max() / np.pi)
    r["y_eq"] = r["y_A"][A.argmax()]
    r["R_sph"] = np.sqrt(3 * r["V0_LV_chamber"] * 1000 / (2 * np.pi * r["H_endo"]))   # V0 = 2/3 pi R^2 H
    # wall thickness at the chamber endocardium, middle half of the free length
    endo = S["LVendo"][~lv_cap]
    PE = surface_samples(X, endo, 2)
    PE = PE[~on_tube(PE, tubeL)]
    y0, y1 = r["y_plate_top"] + 0.25 * r["H_free"], r["y_plate_top"] + 0.75 * r["H_free"]
    PE = PE[(PE[:, 1] > y0) & (PE[:, 1] < y1)]
    epi = BF[~in_faces(BF, face_keys(S["LVendo"]) | face_keys(S["RVendo"]))]
    dE = cKDTree(surface_samples(X, epi, 2)).query(PE)[0]
    dS = cKDTree(surface_samples(X, S["RVendo"][~rv_cap], 2)).query(PE)[0]
    septal = dS < dE
    r.update(T_fw=np.median(dE[~septal]), T_fw_iqr=np.subtract(*np.percentile(dE[~septal], [75, 25])),
             T_sept=np.median(dS[septal]), T_sept_iqr=np.subtract(*np.percentile(dS[septal], [75, 25])),
             T_all=np.median(np.minimum(dE, dS)))
    r["gamma_eff"] = (1 + r["Vw_LV"] / r["V0_LV_chamber"]) ** (1 / 3) - 1
    a_, b_, c_ = (X[endo[:, k]] for k in range(3))
    keep = ~on_tube((a_ + b_ + c_) / 3, tubeL)
    r["A_endo"] = 0.5 * np.linalg.norm(np.cross(b_ - a_, c_ - a_), axis=1)[keep].sum() / 100     # cm^2
    r["T_mean"] = r["Vw_LV"] * 1000 / (r["A_endo"] * 100)                                        # mm

    # -- 5. segmentation check: wall voxels labelled by the nearest tet (FE frame)
    wv = np.argwhere(seg)
    Pw = (wv * sp - t) @ R                                         # MRI -> FE frame
    lab = np.zeros(seg.shape, np.uint8)
    lab[tuple(wv.T)] = cls[cKDTree(C).query(Pw)[1]] + 1             # 0 = background
    r["V_seg_total"] = seg.sum() * vox
    r["Vw_LV_seg"] = np.isin(lab, [2, 3]).sum() * vox
    r["Vw_RV_seg"] = (lab == 4).sum() * vox
    # independent LV/RV split on the MRI grid (cavities from the FE surfaces) as a check
    Xi = X @ R.T + t
    LVi, _ = voxelize(Xi, S["LVendo"][:, :3], seg.shape, sp)
    RVi, _ = voxelize(Xi, S["RVendo"][:, :3], seg.shape, sp)
    r["V0_LV_mri"] = LVi.sum() * vox
    wall = seg & ~LVi & ~RVi & np.isin(lab, [2, 3, 4])
    iL = ndimage.distance_transform_edt(~LVi, sampling=sp, return_indices=True)[1]
    iR = ndimage.distance_transform_edt(~RVi, sampling=sp, return_indices=True)[1]
    w = np.nonzero(wall)
    lv_i = split_walls(np.stack(w, 1) * sp, np.stack([iL[k][w] for k in range(3)], 1) * sp,
                       np.stack([iR[k][w] for k in range(3)], 1) * sp)[0]
    r["split_agreement"] = np.mean(lv_i == np.isin(lab[w], [2, 3]))
    # port lumens on the MRI grid (for the videos)
    ijk = np.clip(np.round(((np.argwhere(LVi | RVi) * sp - t) @ R - o) / h).astype(int), 0, np.array(shp) - 1)
    pv = np.zeros(seg.shape, bool)
    pv[tuple(np.argwhere(LVi | RVi).T)] = (tubeL | tubeR)[ijk[:, 0], ijk[:, 1], ijk[:, 2]]

    # -- 6. FE material and loads
    G, K = feb["mat"]["G"], feb["mat"]["k"]
    r.update(C1_FE=G / 2 * 1000, kappa_FE=K * 1000, nu_FE=(3 * K - 2 * G) / (2 * (3 * K + G)), fix=feb["fix"])
    lcL, PLV = feb["loads"]["LVpressure"]
    lcR, PRV = feb["loads"]["RVpressure"]
    tt = opt[:, 0]
    r["load"] = dict(t=tt, V_LV=-opt[:, 1] / 1000,
                     P_LV=np.interp(tt, *feb["lcs"][lcL].T) * PLV * 1000 / MMHG,
                     P_RV=np.interp(tt, *feb["lcs"][lcR].T) * PRV * 1000 / MMHG)
    r.update(P_LV_max=PLV * 1000 / MMHG, P_RV_max=PRV * 1000 / MMHG)
    # placement of the segmentation surface (PLY, = FE mesh) relative to the voxel label boundary
    sdf = ndimage.distance_transform_edt(~seg, sampling=sp) - ndimage.distance_transform_edt(seg, sampling=sp)
    r["ply_offset_mm"] = np.median(ndimage.map_coordinates(sdf, (Vply / sp).T, order=1))
    r["V_ply"] = enclosed_volume(Vply, Fply) / 1000
    r["vis"] = dict(img=img, seg=seg, lab=lab, LV=LVi, RV=RVi, port=pv, sp=sp)
    cosLR = np.einsum("ij,ij->i", cL - C, cR - C) / np.maximum(dL * dR, 1e-12)
    r["fe"] = dict(X=X, E=E, S=S, C=C, cls=cls, vol=vol, dL=dL, dR=dR, cos=cosLR)
    return r


# ----------------------------------------------------------------------------- videos
COLORS = {1: (0.6, 0.6, 0.6), 2: (0.85, 0.15, 0.15), 3: (1.0, 0.6, 0.0), 4: (0.15, 0.4, 1.0), 5: (0.6, 0.3, 0.8),
          6: (0.2, 0.75, 0.3), 7: (0.6, 0.65, 0.2)}                 # lab = class + 1


def overlay(lab, LV, RV, port, alpha=0.55):
    o = np.zeros(lab.shape + (4,))
    for k, c in COLORS.items():
        o[lab == k] = (*c, alpha)
    o[LV & ~port] = (1.0, 0.95, 0.3, 0.30)
    o[RV & ~port] = (0.3, 0.9, 1.0, 0.30)
    o[port] = (0.2, 0.75, 0.3, 0.30)
    return o


def make_video(r, fn, fps=12):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.patches import Patch
    v = r["vis"]
    img, sp = v["img"], v["sp"]
    lo, hi = np.percentile(img, [1, 99.7])
    ov = overlay(v["lab"], v["LV"], v["RV"], v["port"])
    n = img.shape
    nf = max(n)
    fig, ax = plt.subplots(2, 3, figsize=(15, 9.6), gridspec_kw=dict(hspace=0.12, wspace=0.08))
    fig.subplots_adjust(left=0.03, right=0.99, top=0.9, bottom=0.08)
    arts = []
    names = ["axis 0 (x)", "axis 1 (y)", "axis 2 (z, ~ short axis)"]
    for k in range(3):
        a0, a1 = [m for m in range(3) if m != k]
        ext = (0, n[a0] * sp[a0], 0, n[a1] * sp[a1])
        sl = lambda A, i, k=k: np.take(A, i, axis=k).swapaxes(0, 1)
        im0 = ax[0, k].imshow(sl(img, n[k] // 2), cmap="gray", vmin=lo, vmax=hi, origin="lower", extent=ext, interpolation="nearest")
        im1 = ax[1, k].imshow(sl(img, n[k] // 2), cmap="gray", vmin=lo, vmax=hi, origin="lower", extent=ext, interpolation="nearest")
        im2 = ax[1, k].imshow(sl(ov, n[k] // 2), origin="lower", extent=ext, interpolation="nearest")
        for a in ax[:, k]:
            a.set_xticks([]); a.set_yticks([])
            if a1 == 2:
                a.invert_yaxis()                                    # image z points from base to apex
        ax[1, k].set_xlabel(f"horizontal: image {'xyz'[a0]}, vertical: image {'xyz'[a1]}{' (base up)' if a1 == 2 else ''};  {ext[1]:.0f} x {ext[3]:.0f} mm")
        arts.append((k, sl, im0, im1, im2, ax[0, k]))
    leg = [Patch(color=COLORS[c + 1], label=CLASSES[c]) for c in (1, 2, 3, 4, 5, 6, 0)] + \
          [Patch(color=(1, .95, .3), alpha=.5, label="LV cavity"), Patch(color=(.3, .9, 1), alpha=.5, label="RV cavity"),
           Patch(color=(.2, .75, .3), alpha=.5, label="port lumen")]
    fig.legend(handles=leg, loc="lower center", ncol=10, fontsize=9, frameon=False)
    title = fig.suptitle("")
    wr = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "20"])
    with wr.saving(fig, fn, dpi=80):
        for f in range(nf):
            for k, sl, im0, im1, im2, a in arts:
                i = int(round(f / (nf - 1) * (n[k] - 1)))
                im0.set_data(sl(img, i)); im1.set_data(sl(img, i)); im2.set_data(sl(ov, i))
                a.set_title(f"{names[k]}  slice {i + 1}/{n[k]}", fontsize=10)
            title.set_text(f"kolawole23 {r['label']} ({r['name']}): unloaded 3D SPGR MRI (top), segmentation split by the FE analysis (bottom)")
            wr.grab_frame()
    plt.close(fig)


def make_lv_video(r, fn, fps=15, nf=180, du=0.5):
    """Three planes through the LV chamber of the unloaded phantom (short axis and two long axes),
    resampled from the MRI with the FE-to-MRI registration; the planes sweep through the LV and back.
    No deformation: the data contain only the unloaded MRI."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.patches import Patch
    v, F = r["vis"], r["lv_frame"]
    img, sp = v["img"], v["sp"]
    lo, hi = np.percentile(img, [1, 99.7])
    code = np.zeros(img.shape, np.uint8)                           # cavity code: 1 LV, 2 RV, 3 port lumen
    code[v["LV"]] = 1
    code[v["RV"]] = 2
    code[v["port"]] = 3
    R, t, c, eL, e1, e2 = r["R"], r["t"], F["c"], F["eL"], F["e1"], F["e2"]
    L = F["v_roof"] - F["v_apex"]
    va, vb = F["v_apex"] - 15, F["v_roof"] + 25                    # long-axis extent: plate to ports
    W = 62.0
    uu = np.arange(-W, W + du, du)
    vv = np.arange(va, vb + du, du)
    lut = np.zeros((8, 4))
    for k, col in COLORS.items():
        lut[k] = (*col, 0.55)
    clut = np.array([(0, 0, 0, 0), (1.0, 0.95, 0.3, 0.30), (0.3, 0.9, 1.0, 0.30), (0.2, 0.75, 0.3, 0.30)])

    def plane(origin, ea, eb, a, b):
        P = origin[None, None, :] + a[None, :, None] * ea[None, None, :] + b[:, None, None] * eb[None, None, :]
        ijk = ((P @ R.T + t) / sp).reshape(-1, 3).T
        g = ndimage.map_coordinates(img, ijk, order=1, cval=0).reshape(P.shape[:2])
        lb = ndimage.map_coordinates(v["lab"], ijk, order=0, cval=0).reshape(P.shape[:2])
        cd = ndimage.map_coordinates(code, ijk, order=0, cval=0).reshape(P.shape[:2])
        ov = clut[cd]
        m = lb > 0
        ov[m] = lut[lb[m]]
        return g, ov

    fig, ax = plt.subplots(2, 3, figsize=(15, 10.2), gridspec_kw=dict(hspace=0.1, wspace=0.06))
    fig.subplots_adjust(left=0.02, right=0.99, top=0.91, bottom=0.07)
    exts = [(-W, W, -W, W), (-W, W, va, vb), (-W, W, va, vb)]
    hlab = ["toward RV (e1) [mm]", "toward RV (e1) [mm]", "e2 = eL x e1 [mm]"]
    vlab = ["e2 [mm]", "along LV axis from chamber centroid [mm]", "along LV axis [mm]"]
    names = ["short axis", "long axis through LV and RV", "orthogonal long axis"]
    arts = []
    for k in range(3):
        sh = (len(uu), len(uu)) if k == 0 else (len(vv), len(uu))
        z = np.zeros(sh)
        im0 = ax[0, k].imshow(z, cmap="gray", vmin=lo, vmax=hi, origin="lower", extent=exts[k], interpolation="bilinear")
        im1 = ax[1, k].imshow(z, cmap="gray", vmin=lo, vmax=hi, origin="lower", extent=exts[k], interpolation="bilinear")
        im2 = ax[1, k].imshow(np.zeros(sh + (4,)), origin="lower", extent=exts[k], interpolation="nearest")
        lines = [[a.axhline(0, color="w", lw=0.7, ls="--", alpha=0.8), a.axvline(0, color="w", lw=0.7, ls="--", alpha=0.8)] for a in ax[:, k]]
        for a in ax[:, k]:
            a.set_xticks([]); a.set_yticks([])
        ax[1, k].set_xlabel(f"horizontal: {hlab[k]}, vertical: {vlab[k]}", fontsize=8)
        arts.append((im0, im1, im2, lines))
    leg = [Patch(color=COLORS[cl + 1], label=CLASSES[cl]) for cl in (1, 2, 3, 4, 5, 6, 0)] + \
          [Patch(color=(1, .95, .3), alpha=.5, label="LV cavity"), Patch(color=(.3, .9, 1), alpha=.5, label="RV cavity"),
           Patch(color=(.2, .75, .3), alpha=.5, label="port lumen")]
    fig.legend(handles=leg, loc="lower center", ncol=10, fontsize=9, frameon=False)
    fig.suptitle(f"kolawole23 {r['label']} ({r['name']}): unloaded LV, three planes through the chamber (MRI top, labels bottom)\n"
                 f"V0 = {r['V0_LV_chamber']:.1f} mL chamber (+{r['V_port_LV']:.1f} mL ports), Vw_LV = {r['Vw_LV']:.0f} mL, "
                 f"H = {r['H_endo']:.0f} mm; dashed = traces of the other two planes; no deformation (only the unloaded MRI exists)",
                 fontsize=11)
    wr = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "20"])
    with wr.saving(fig, fn, dpi=80):
        for f in range(nf):
            tau = 0.5 * (1 - np.cos(2 * np.pi * f / nf))               # 0 -> 1 -> 0
            sS = F["v_apex"] + (0.08 + 0.84 * tau) * L                 # short-axis height
            a2 = F["ext2"][0] + (0.15 + 0.7 * tau) * np.diff(F["ext2"])[0]   # offset of the LV-RV plane along e2
            b1 = F["ext1"][0] + (0.15 + 0.7 * tau) * np.diff(F["ext1"])[0]   # offset of the orthogonal plane along e1
            views = [plane(c + sS * eL, e1, e2, uu, uu), plane(c + a2 * e2, e1, eL, uu, vv), plane(c + b1 * e1, e2, eL, uu, vv)]
            traces = [(a2, b1), (sS, b1), (sS, a2)]                    # (horizontal line, vertical line) per panel
            for (g, ov), (im0, im1, im2, lines), (hy, vx) in zip(views, arts, traces):
                im0.set_data(g); im1.set_data(g); im2.set_data(ov)
                for hl, vl in lines:
                    hl.set_ydata([hy, hy]); vl.set_xdata([vx, vx])
            ax[0, 0].set_title(f"{names[0]}: {sS - F['v_apex']:.0f} mm above the apex ({(sS - F['v_apex']) / L * 100:.0f} % of H)", fontsize=10)
            ax[0, 1].set_title(f"{names[1]}: offset {a2:+.0f} mm", fontsize=10)
            ax[0, 2].set_title(f"{names[2]}: offset {b1:+.0f} mm", fontsize=10)
            wr.grab_frame()
    plt.close(fig)


# ----------------------------------------------------------------------------- output
# FE frame = coordinates of model.feb [mm]; y is the normal of the apical anchor plate (long axis,
# apex at low y). MRI frame = voxel index x voxel size [mm], origin at voxel (0, 0, 0).
SRC = {"fe": "FE mesh (model.feb geometry)", "feb": "FEBio input (model.feb material/BC/loads)",
       "opt": "FEBio optimization targets (opt.feb)", "pv": "PV file of this folder",
       "mri": "MRI label map (myocardium.nrrd)", "ply": "segmentation surface (myocardium.ply)",
       "reg": "FE-to-MRI registration", "id": "identifier"}
GEOM_COLS = [  # (result key, column, unit, format, source, description)
    ("label", "phantom", "-", "{}", "id", "phantom: mould and material (Mg1/Mg2 = geometry, s1/s2/s3 = Sylgard 184 fraction 20/25/30 %)"),
    ("csv", "pv_file", "-", "{}", "id", "stem of the PV trace in this folder (<pv_file>.csv)"),
    ("name", "raw_folder", "-", "{}", "id", "folder of the raw data supplied by the authors"),
    # LV cavity
    ("V0_LV", "V0_LV_mL", "mL", "{:.2f}", "fe", "unloaded LV cavity volume enclosed by the capped FE surface LVendo, incl. port lumens; equals the first row of the PV file and opt.feb"),
    ("V_port_LV", "Vport_LV_mL", "mL", "{:.2f}", "fe", "lumen of the two LV port tubes inside V0_LV (tracked from each cap until the tube opens into the chamber; see ports.csv)"),
    ("V0_LV_chamber", "V0_LV_chamber_mL", "mL", "{:.2f}", "fe", "V0_LV - Vport_LV: deformable LV chamber; recommended V0 of the 0D model (port tubes are effectively rigid)"),
    ("A_endo", "A_endo_LV_cm2", "cm2", "{:.1f}", "fe", "endocardial area of the LV chamber (LVendo without caps and port tubes)"),
    # wall volumes
    ("Vw_LV", "Vw_LV_mL", "mL", "{:.2f}", "fe", "LV wall = LV free wall + whole septum incl. RV insertion wedges; excludes apical plate, port tubes and CAD extensions; recommended Vw of the 0D model"),
    ("Vw_LV_half", "Vw_LV_halfsept_mL", "mL", "{:.2f}", "fe", "alternative LV wall with the septum split at its mid-surface (each wall point to the nearer cavity); lower bound of Vw"),
    ("V_LV_free_wall", "V_LVFW_mL", "mL", "{:.2f}", "fe", "LV free wall (part of Vw_LV outside the septum)"),
    ("V_septum", "V_septum_mL", "mL", "{:.2f}", "fe", "septum: wall points whose directions to the nearest LV and RV cavity points enclose > 120 deg"),
    ("V_RV_free_wall", "Vw_RV_mL", "mL", "{:.2f}", "fe", "RV free wall"),
    ("V_LV_port_tube", "V_LVports_mL", "mL", "{:.2f}", "fe", "silicone around the LV port lumens inside the segmentation (basal block around the ports)"),
    ("V_RV_port_tube", "V_RVports_mL", "mL", "{:.2f}", "fe", "silicone around the RV port lumens inside the segmentation"),
    ("V_apical_plate", "V_plate_mL", "mL", "{:.2f}", "fe", "apical anchor plate: mesh below the top face of the anchor (fixed in x, y, z on its whole surface)"),
    ("V_port_fixture", "V_fixture_mL", "mL", "{:.2f}", "fe", "CAD port extensions, > 1.5 mm outside the segmentation (port ends fixed in y)"),
    ("V_mesh_total", "V_mesh_mL", "mL", "{:.2f}", "fe", "total FE mesh volume (sum of all classes above; paper Table 2)"),
    # RV cavity
    ("V0_RV", "V0_RV_mL", "mL", "{:.2f}", "fe", "unloaded RV cavity volume enclosed by the capped FE surface RVendo, incl. port lumens"),
    ("V_port_RV", "Vport_RV_mL", "mL", "{:.2f}", "fe", "lumen of the two RV port tubes"),
    ("V0_RV_chamber", "V0_RV_chamber_mL", "mL", "{:.2f}", "fe", "V0_RV - Vport_RV"),
    # shape
    ("H_endo", "H_endo_mm", "mm", "{:.1f}", "fe", "LV chamber length along y from the endocardial apex to the chamber roof (port lumens excluded)"),
    ("H_free", "H_free_mm", "mm", "{:.1f}", "fe", "chamber roof to the top face of the apical plate"),
    ("R_eq", "R_eq_mm", "mm", "{:.1f}", "fe", "sqrt(A_max/pi) of the largest LV chamber cross-section normal to y (profile in lv_area_profile.csv)"),
    ("R_sph", "R_spheroid_mm", "mm", "{:.1f}", "fe", "equatorial radius of a half prolate spheroid with V0_LV_chamber and H_endo: sqrt(3 V0 / (2 pi H))"),
    ("T_fw", "T_fw_mm", "mm", "{:.1f}", "fe", "median LV free-wall thickness (endocardium to epicardium, nearest distance), middle half of H_free"),
    ("T_fw_iqr", "T_fw_iqr_mm", "mm", "{:.1f}", "fe", "interquartile range of the free-wall thickness"),
    ("T_sept", "T_sept_mm", "mm", "{:.1f}", "fe", "median septal thickness (LV to RV endocardium), same band"),
    ("T_sept_iqr", "T_sept_iqr_mm", "mm", "{:.1f}", "fe", "interquartile range of the septal thickness"),
    ("T_mean", "T_mean_mm", "mm", "{:.1f}", "fe", "Vw_LV / A_endo_LV: mean LV wall thickness"),
    ("gamma_eff", "gamma_eff", "-", "{:.3f}", "fe", "effective thin-wall ratio of the equivalent thick sphere: (1 + Vw_LV/V0_LV_chamber)^(1/3) - 1"),
    ("LV_axis_tilt_deg", "LV_axis_tilt_deg", "deg", "{:.1f}", "fe", "angle between the principal axis of the LV chamber and y"),
    ("y_apex_endo", "y_apex_endo_mm", "mm", "{:.2f}", "fe", "FE-frame y of the endocardial LV apex"),
    ("y_roof_endo", "y_roof_endo_mm", "mm", "{:.2f}", "fe", "FE-frame y of the LV chamber roof"),
    ("y_eq", "y_Amax_mm", "mm", "{:.2f}", "fe", "FE-frame y of the largest LV chamber cross-section"),
    ("y_plate_top", "y_plate_top_mm", "mm", "{:.2f}", "fe", "FE-frame y of the top face of the apical plate (area-weighted median of its upward faces)"),
    ("T_plate", "T_plate_mm", "mm", "{:.2f}", "fe", "thickness of the apical plate"),
    ("V_LV_below_plate", "V_LV_in_plate_mL", "mL", "{:.2f}", "fe", "part of the LV chamber below the plate top (apex recessed into the plate)"),
    # material and loads
    ("C1_FE", "C1_invFE_kPa", "kPa", "{:.2f}", "feb", "neo-Hookean C1 = G/2 of the paper's inverse FE (optimal value stored in model.feb)"),
    ("kappa_FE", "K_FE_kPa", "kPa", "{:.0f}", "feb", "bulk modulus k of the FE material (incomp neo-Hookean, penalty)"),
    ("nu_FE", "nu_FE", "-", "{:.4f}", "feb", "Poisson ratio implied by G and k"),
    ("P_LV_max", "P_LV_max_mmHg", "mmHg", "{:.2f}", "feb", "peak LV pressure applied in the FE model (surface LVpressure)"),
    ("P_RV_max", "P_RV_max_mmHg", "mmHg", "{:.2f}", "feb", "peak RV pressure applied in the FE model (surface RVpressure); the RV was co-inflated"),
    # checks
    ("V0_LV_opt", "check_V0_LV_opt_mL", "mL", "{:.3f}", "opt", "check: unloaded LV target volume in opt.feb (= V0_LV)"),
    ("V0_LV_grid", "check_V0_LV_grid_mL", "mL", "{:.2f}", "fe", "check: LVendo voxelized on the 0.6 mm FE-frame grid"),
    ("V0_LV_mri", "check_V0_LV_mri_mL", "mL", "{:.2f}", "reg", "check: LVendo voxelized on the MRI grid after registration"),
    ("V_ply", "check_V_ply_mL", "mL", "{:.2f}", "ply", "check: volume enclosed by the segmentation surface"),
    ("V_seg_total", "check_V_seg_mL", "mL", "{:.2f}", "mri", "check: voxel count x voxel volume of the segmentation label"),
    ("Vw_LV_seg", "check_Vw_LV_seg_mL", "mL", "{:.2f}", "mri", "check: Vw_LV from the label voxels (label boundary lies inside the FE surface, see surface_offset_mm)"),
    ("Vw_RV_seg", "check_Vw_RV_seg_mL", "mL", "{:.2f}", "mri", "check: Vw_RV from the label voxels"),
    ("ply_offset_mm", "check_surface_offset_mm", "mm", "{:.2f}", "ply", "check: median distance of the segmentation surface (and FE mesh) outside the voxel label boundary"),
    ("reg_median_mm", "check_reg_median_mm", "mm", "{:.2f}", "reg", "check: median FE-to-segmentation surface distance after registration"),
    ("reg_p80_mm", "check_reg_p80_mm", "mm", "{:.2f}", "reg", "check: 80th percentile of that distance (the trimmed-ICP inlier bound)"),
    ("split_agreement", "check_split_agreement", "-", "{:.3f}", "reg", "check: fraction of segmented wall voxels with the same LV/RV assignment from an independent split on the MRI grid"),
]
LOAD_COLS = [
    ("phantom", "-", "id", "phantom (as in geometry.csv)"),
    ("pv_file", "-", "id", "stem of the PV trace"),
    ("phase", "-", "id", "imaged inflation phase, 0 = unloaded (row of the PV file)"),
    ("t_FE", "-", "opt", "pseudo-time of the phase in the FE load curves and opt.feb"),
    ("V_LV_mL", "mL", "opt", "LV cavity volume incl. port lumens (opt.feb target = PV file)"),
    ("V_LV_chamber_mL", "mL", "opt", "V_LV_mL - Vport_LV_mL (port lumens assumed rigid)"),
    ("dV_LV_mL", "mL", "opt", "V_LV_mL - V0_LV_mL"),
    ("P_LV_pv_mmHg", "mmHg", "pv", "LV pressure in the PV file"),
    ("P_LV_FE_mmHg", "mmHg", "feb", "LV pressure applied in the paper's FE model at t_FE"),
    ("P_RV_FE_mmHg", "mmHg", "feb", "RV pressure applied in the paper's FE model at t_FE"),
]
PORT_COLS = [
    ("phantom", "-", "id", "phantom"),
    ("ventricle", "-", "id", "LV or RV"),
    ("port", "-", "id", "port number, 1 = higher neck"),
    ("cap_x_mm", "mm", "fe", "FE-frame x of the port cap centroid"),
    ("cap_y_mm", "mm", "fe", "FE-frame y of the port cap centroid"),
    ("cap_z_mm", "mm", "fe", "FE-frame z of the port cap centroid"),
    ("lumen_radius_mm", "mm", "fe", "equivalent radius of the tube lumen (median cross-section)"),
    ("lumen_volume_mL", "mL", "fe", "lumen volume from the cap to the neck"),
    ("y_neck_mm", "mm", "fe", "FE-frame y where the tube opens into the chamber"),
    ("neck_above_LV_apex_mm", "mm", "fe", "y_neck_mm - y_apex_endo_mm"),
]
PROFILE_COLS = [
    ("phantom", "-", "id", "phantom"),
    ("y_mm", "mm", "fe", "FE-frame y of the cross-section (0.6 mm spacing)"),
    ("s_mm", "mm", "fe", "distance above the endocardial LV apex"),
    ("A_chamber_mm2", "mm2", "fe", "area of the unloaded LV chamber cross-section normal to y (port lumens excluded)"),
    ("R_equiv_mm", "mm", "fe", "sqrt(A/pi)"),
]
REG_COLS = [("phantom", "-", "id", "phantom")] + \
    [(f"R{i}{j}", "-", "reg", f"rotation matrix entry ({i},{j}) of x_MRI = R x_FE + t") for i in (1, 2, 3) for j in (1, 2, 3)] + \
    [(f"t_{c}_mm", "mm", "reg", f"translation component {c} of x_MRI = R x_FE + t") for c in "xyz"] + \
    [(f"voxel_{c}_mm", "mm", "mri", f"MRI voxel size along image axis {c}") for c in "xyz"] + \
    [(f"n_{c}", "-", "mri", f"MRI matrix size along image axis {c}") for c in "xyz"]
PV_COLS = [("lv_volume_mL", "mL", "pv", "LV cavity volume segmented from MRI (incl. port lumens; = opt.feb)"),
           ("lv_pressure_mmHg", "mmHg", "pv", "LV catheter pressure at the imaged phase")]


def _write(fn, header, rows):
    with open(fn, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def write_tables(results, out=DATA):
    order = ["Mg1,s1", "Mg1,s2", "Mg1,s3", "Mg2,s1"]
    results = sorted(results, key=lambda r: order.index(r["label"]))
    _write(os.path.join(out, "geometry.csv"), [c[1] for c in GEOM_COLS],
           [[fmt.format(r[k]) for k, _, _, fmt, _, _ in GEOM_COLS] for r in results])
    rows = []
    for r in results:
        L = r["load"]
        pv = np.loadtxt(os.path.join(out, r["csv"] + ".csv"), delimiter=",", skiprows=1)
        assert np.allclose(pv[:, 0], L["V_LV"], atol=1e-3)
        for k in range(len(L["t"])):
            rows.append([r["label"], r["csv"], k, f"{L['t'][k]:.4f}", f"{L['V_LV'][k]:.3f}", f"{L['V_LV'][k] - r['V_port_LV']:.3f}",
                         f"{L['V_LV'][k] - L['V_LV'][0]:.3f}", f"{pv[k, 1]:.2f}", f"{L['P_LV'][k]:.2f}", f"{L['P_RV'][k]:.2f}"])
    _write(os.path.join(out, "loading.csv"), [c[0] for c in LOAD_COLS], rows)
    rows = []
    for r in results:
        for v in ("LV", "RV"):
            for k, p in enumerate(r["ports_" + v]):
                rows.append([r["label"], v, k + 1, *(f"{x:.2f}" for x in p["cap"]), f"{p['r']:.2f}", f"{p['V']:.3f}",
                             f"{p['y_neck']:.2f}", f"{p['y_neck'] - r['y_apex_endo']:.2f}"])
    _write(os.path.join(out, "ports.csv"), [c[0] for c in PORT_COLS], rows)
    rows = []
    for r in results:
        for y, A in zip(r["y_A"], r["A_y"]):
            if A > 0:
                rows.append([r["label"], f"{y:.2f}", f"{y - r['y_apex_endo']:.2f}", f"{A:.1f}", f"{np.sqrt(A / np.pi):.2f}"])
    _write(os.path.join(out, "lv_area_profile.csv"), [c[0] for c in PROFILE_COLS], rows)
    _write(os.path.join(out, "registration.csv"), [c[0] for c in REG_COLS],
           [[r["label"], *(f"{x:.8f}" for x in r["R"].ravel()), *(f"{x:.4f}" for x in r["t"]),
             *(f"{x:.6f}" for x in r["voxel_mm"]), *r["shape"]] for r in results])
    dic = [["geometry.csv", c, u, SRC[s], d] for _, c, u, _, s, d in GEOM_COLS]
    for fn, cols in (("loading.csv", LOAD_COLS), ("ports.csv", PORT_COLS), ("lv_area_profile.csv", PROFILE_COLS),
                     ("registration.csv", REG_COLS), ("<pv_file>.csv", PV_COLS)):
        dic += [[fn, c, u, SRC[s], d] for c, u, s, d in cols]
    _write(os.path.join(out, "columns.csv"), ["file", "column", "unit", "source", "description"], dic)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=REPO, help="folder containing the phantom folders")
    ap.add_argument("--only", nargs="*", help="phantom folder names (default: all)")
    ap.add_argument("--videos", help="write one MP4 per phantom into this folder")
    ap.add_argument("--no-tables", action="store_true")
    a = ap.parse_args()
    names = a.only or [n for n in PHANTOMS if os.path.isdir(os.path.join(a.raw, n))]
    res = []
    for n in names:
        r = analyse(os.path.join(a.raw, n))
        print(f"{r['label']}: V0 {r['V0_LV']:.1f} (chamber {r['V0_LV_chamber']:.1f}) mL, Vw_LV {r['Vw_LV']:.1f} mL, "
              f"H {r['H_endo']:.1f} mm, T_fw {r['T_fw']:.1f} mm, registration {r['reg_median_mm']:.2f} mm")
        if a.videos:
            os.makedirs(a.videos, exist_ok=True)
            make_video(r, os.path.join(a.videos, f"kolawole23_{r['csv']}.mp4"))
            make_lv_video(r, os.path.join(a.videos, f"kolawole23_{r['csv']}_LV.mp4"))
        res.append(r)
    if not a.no_tables and len(res) == len(PHANTOMS):
        write_tables(res)


if __name__ == "__main__":
    main()
