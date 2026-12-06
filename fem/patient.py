"""Ventricles of patient-specific four-chamber or biventricular meshes.

From a tetrahedral mesh with element tags (the four-chamber meshes of
Strocchi et al. 2020 and Rodero et al. 2021, the biventricular meshes of
Ugurlu et al. 2025, or any tagged mesh), the left and right ventricular
myocardium is cut out at its interface with the other tags, its boundary is
classified into the left and right endocardium, the epicardium and the base,
and the ventricles are remeshed with gmsh at a uniform size as straight-sided
quadratic tetrahedra for svMultiPhysics. Fibers follow the same rule as in
the idealized meshes (helix angle linear across the wall); the reduced-model
geometry (cavity and wall volumes, the septum and the midwall areas of
TriSeg) is measured on the new mesh.
"""
import os
import sys

import numpy as np
import scipy.spatial  # noqa: F401  before gmsh: a gmsh wheel loads an older libstdc++ than scipy needs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from meshes import boundary_faces  # noqa: E402
from post import capped_volume  # noqa: E402


# --- reading ------------------------------------------------------------------

def _units(points):
    """Scale to m from the extent of a heart (about 0.1 m): um, mm or m."""
    ext = np.ptp(points, axis=0).max()
    return 1e-6 if ext > 1e4 else 1e-3 if ext > 10.0 else 1.0


def read_mesh(path, tag_name=None, scale=None):
    """Tetrahedra (the corners of quadratic ones), element tags and any
    element fibers of a mesh file: legacy VTK (.vtk), VTK XML (.vtu), EnSight
    (.case) or a CARP prefix (.pts/.elem/.lon). Returns dict(points [m], tets (E,4), tags (E,),
    cell {name: (E,k) array of the other element arrays}, point {name: ...})."""
    if os.path.exists(path + ".elem"):
        return _read_carp(path, scale)
    from vtkmodules.util.numpy_support import vtk_to_numpy
    if path.endswith(".case"):
        from vtkmodules.vtkIOEnSight import vtkGenericEnSightReader
        from vtkmodules.vtkFiltersCore import vtkAppendFilter
        r = vtkGenericEnSightReader()
        r.SetCaseFileName(path)
        r.ReadAllVariablesOn()
        r.Update()
        out = r.GetOutput()
        app = vtkAppendFilter()
        app.MergePointsOn()
        it = out.NewIterator()
        it.InitTraversal()
        while not it.IsDoneWithTraversal():
            app.AddInputData(it.GetCurrentDataObject())
            it.GoToNextItem()
        app.Update()
        g = app.GetOutput()
    elif path.endswith(".vtu"):
        from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader
        r = vtkXMLUnstructuredGridReader()
        r.SetFileName(path)
        r.Update()
        g = r.GetOutput()
    else:
        from vtkmodules.vtkIOLegacy import vtkUnstructuredGridReader
        r = vtkUnstructuredGridReader()
        r.SetFileName(path)
        r.ReadAllScalarsOn()
        r.ReadAllVectorsOn()
        r.ReadAllFieldsOn()
        r.Update()
        g = r.GetOutput()
    pts = vtk_to_numpy(g.GetPoints().GetData()).astype(float)
    types = vtk_to_numpy(g.GetCellTypesArray())
    offs = vtk_to_numpy(g.GetCells().GetOffsetsArray())
    conn = vtk_to_numpy(g.GetCells().GetConnectivityArray())
    tet_ids = np.flatnonzero((types == 10) | (types == 24))   # linear or quadratic: corners first
    tets = np.stack([conn[offs[tet_ids] + k] for k in range(4)], 1)
    cell, point = {}, {}
    for data, store, sel in ((g.GetCellData(), cell, tet_ids), (g.GetPointData(), point, None)):
        for i in range(data.GetNumberOfArrays()):
            a = data.GetArray(i)
            if a is None:
                continue
            v = vtk_to_numpy(a)
            store[a.GetName() or f"array{i}"] = v[sel] if sel is not None else v
    tags = _pick_tags(cell, tag_name)
    s = _units(pts) if scale is None else scale
    return dict(points=pts * s, tets=tets.astype(np.int64), tags=tags, cell=cell, point=point, scale=s)


def _pick_tags(cell, tag_name):
    if tag_name is not None:
        return np.asarray(cell.pop(tag_name)).ravel().astype(int)
    for name in list(cell):
        v = np.asarray(cell[name])
        if v.ndim == 1 or v.shape[1] == 1:
            v = v.ravel()
            if np.all(np.abs(v - np.round(v)) < 1e-9) and 1 < len(np.unique(v)) < 100:
                cell.pop(name)
                return np.round(v).astype(int)
    raise ValueError(f"no element tag array among {list(cell)}")


def _read_carp(prefix, scale=None):
    with open(prefix + ".pts") as f:
        n = int(f.readline())
        pts = np.loadtxt(f, max_rows=n)
    tets, tags = [], []
    with open(prefix + ".elem") as f:
        ne = int(f.readline())
        for _ in range(ne):
            p = f.readline().split()
            if p[0] != "Tt":
                raise ValueError(f"element type {p[0]} in {prefix}.elem")
            tets.append([int(v) for v in p[1:5]])
            tags.append(int(p[5]))
    cell = {}
    if os.path.exists(prefix + ".lon"):
        with open(prefix + ".lon") as f:
            first = f.readline().split()
            lon = np.loadtxt(f) if len(first) == 1 else np.vstack([np.array(first, float), np.loadtxt(f)])
        cell["fiber"] = lon[:, :3]
        if lon.shape[1] >= 6:
            cell["sheet"] = lon[:, 3:6]
    s = _units(pts) if scale is None else scale
    return dict(points=pts * s, tets=np.array(tets, np.int64), tags=np.array(tags), cell=cell,
                point={}, scale=s)


# --- cutting out the ventricles ----------------------------------------------

def _keys(rows):
    """One int64 key per row of sorted node indices (rows of 2 or 3), so that
    np.unique runs on a 1D array (much less memory than axis=0)."""
    rows = np.asarray(rows, dtype=np.int64)
    n = int(rows.max()) + 1
    if n ** rows.shape[1] >= 2 ** 63:
        return np.ascontiguousarray(rows).view([("", rows.dtype)] * rows.shape[1]).ravel()
    k = rows[:, 0].copy()
    for j in range(1, rows.shape[1]):
        k *= n
        k += rows[:, j]
    return k


def _components(tri):
    """Connected components of a triangle set by shared edges."""
    e = np.concatenate([np.sort(tri[:, [i, (i + 1) % 3]], axis=1) for i in range(3)])
    owner = np.tile(np.arange(len(tri)), 3)
    _, inv = np.unique(_keys(e), return_inverse=True)
    inv = inv.ravel()
    order = np.argsort(inv, kind="stable")
    parent = np.arange(len(tri))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    same = inv[order][1:] == inv[order][:-1]
    for a, b in zip(owner[order][:-1][same], owner[order][1:][same]):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    roots = np.array([find(i) for i in range(len(tri))])
    return np.unique(roots, return_inverse=True)[1].ravel()


def tag_adjacency(mesh):
    """Per tag: element count, volume [mL] and centroid [mm]; and the number
    of faces shared by each pair of tags (tag, -1 for a free face)."""
    P, T, tag = mesh["points"], mesh["tets"], mesh["tags"]
    x = P[T]
    vol = np.abs(np.einsum("ij,ij->i", x[:, 1] - x[:, 0], np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]))) / 6.0
    cen = x.mean(axis=1)
    del x
    stats = {int(t): dict(n=int((tag == t).sum()), volume_mL=float(vol[tag == t].sum() * 1e6),
                          centroid_mm=np.round(cen[tag == t].mean(axis=0) * 1e3, 1).tolist())
             for t in np.unique(tag)}
    lf = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]])
    key = _keys(np.sort(np.concatenate([T[:, f] for f in lf]), axis=1))
    owner = np.tile(np.arange(len(T)), 4)
    order = np.argsort(key, kind="stable")
    key, owner = key[order], owner[order]
    first = np.r_[True, key[1:] != key[:-1]]
    idx = np.flatnonzero(first)
    nxt = np.r_[idx[1:], len(key)]
    t1 = tag[owner[idx]]
    t2 = np.where(nxt - idx == 2, tag[owner[np.minimum(idx + 1, len(key) - 1)]], -1)
    a, b = np.where(t2 == -1, t1, np.minimum(t1, t2)), np.where(t2 == -1, -1, np.maximum(t1, t2))
    pairs, counts = np.unique(np.stack([a, b], 1), axis=0, return_counts=True)
    adj = {f"{int(p)}-{int(q)}": int(c) for (p, q), c in zip(pairs, counts) if p != q}
    return stats, adj


def _boundary(tets, keep, with_other=False):
    """Faces of the kept elements with one kept owner: (faces (F,3), owner,
    opposite node, number of owners of the face in the whole mesh) and, with
    with_other, the other owner of each face (-1 for a free face)."""
    lf = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]])
    opp_local = np.array([3, 2, 0, 1])
    faces = np.concatenate([tets[:, f] for f in lf])
    opp = np.concatenate([tets[:, o] for o in opp_local])
    owner = np.tile(np.arange(len(tets)), 4)
    _, inv, cnt = np.unique(_keys(np.sort(faces, axis=1)), return_inverse=True, return_counts=True)
    inv = inv.ravel()
    nkeep = np.bincount(inv, weights=keep[owner].astype(float), minlength=cnt.size)
    sel = keep[owner] & (nkeep[inv] == 1)
    out = (faces[sel], owner[sel], opp[sel], cnt[inv][sel])
    if not with_other:
        return out
    # a face of a conforming mesh has at most two owners: the other is the sum less this one
    tot = np.bincount(inv, weights=owner.astype(float), minlength=cnt.size)
    other = np.where(cnt[inv] == 2, np.rint(tot[inv]).astype(np.int64) - owner, -1)
    return out + (other[sel],)


def _nonmanifold(tri):
    """Nodes on edges shared by more than two triangles and nodes where the
    triangles around a node form more than one fan."""
    e = np.concatenate([np.sort(tri[:, [i, (i + 1) % 3]], axis=1) for i in range(3)])
    t_of_e = np.tile(np.arange(len(tri)), 3)
    k = _keys(e)
    order = np.argsort(k, kind="stable")
    ks, es, ts = k[order], e[order], t_of_e[order]
    first = np.r_[True, ks[1:] != ks[:-1]]
    idx = np.flatnonzero(first)
    cnt = np.diff(np.r_[idx, len(ks)])
    bad_nodes = set(es[idx[cnt > 2]].ravel().tolist())
    # fans: union triangle incidences (node, triangle) across manifold edges
    inc_node = tri.ravel()
    inc_tri = np.repeat(np.arange(len(tri)), 3)
    key = inc_node.astype(np.int64) * len(tri) + inc_tri
    korder = np.argsort(key)
    kz = key[korder]
    parent = np.arange(len(key))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def pos(node, t):
        return korder[np.searchsorted(kz, node * len(tri) + t)]

    two = idx[cnt == 2]
    for j in two:
        a, b = es[j]
        t1, t2 = ts[j], ts[j + 1]
        for v in (a, b):
            r1, r2 = find(pos(v, t1)), find(pos(v, t2))
            if r1 != r2:
                parent[r1] = r2
    roots = np.array([find(i) for i in range(len(key))])
    fans = {}
    for v, r in zip(inc_node.tolist(), roots.tolist()):
        fans.setdefault(v, set()).add(r)
    bad_nodes |= {v for v, rs in fans.items() if len(rs) > 1}
    return np.array(sorted(bad_nodes), dtype=np.int64)


def clean_elements(tets, keep, max_iter=20, log=None):
    """Make the boundary of the kept elements a closed manifold: drop the
    elements at non-manifold edges and nodes until there are none, then keep
    the largest face-connected part (islands go; voids are left to the
    caller). Returns the new mask and the number of elements dropped."""
    keep = keep.copy()
    n0 = int(keep.sum())
    for it in range(max_iter):
        tri = _boundary(tets, keep)[0]
        bad = _nonmanifold(tri)
        if len(bad) == 0:
            break
        drop = keep & np.isin(tets, bad).any(axis=1)
        if log:
            log(f"clean {it}: {len(bad)} non-manifold nodes, dropping {int(drop.sum())} elements")
        keep &= ~drop
    # largest face-connected part
    idx = np.flatnonzero(keep)
    sub = tets[idx]
    lf = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]])
    k = _keys(np.sort(np.concatenate([sub[:, f] for f in lf]), axis=1))
    own = np.tile(np.arange(len(sub)), 4)
    order = np.argsort(k, kind="stable")
    ks, os_ = k[order], own[order]
    same = ks[1:] == ks[:-1]
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    a, b = os_[:-1][same], os_[1:][same]
    g = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(sub), len(sub)))
    ncomp, lab = connected_components(g, directed=False)
    if ncomp > 1:
        big = np.argmax(np.bincount(lab))
        keep[idx[lab != big]] = False
        if log:
            log(f"dropped {ncomp - 1} islands ({int((lab != big).sum())} elements)")
    return keep, n0 - int(keep.sum())


def ventricle_surface(mesh, lv_tags=(1,), rv_tags=(2,), base_mask=None, log=None, base_tags=None,
                      lv_neighbor_tag=None):
    """Boundary of the ventricular myocardium as triangles of the input mesh,
    oriented out of the myocardium, with labels: base (faces shared with an
    element of another tag, only of base_tags if given, or those flagged by
    base_mask(centroids) for a mesh of the ventricles alone), and among the
    free faces split into connected components the epicardium (largest), the
    left endocardium (the large component with the largest share of left
    ventricular elements, or the one meeting the base faces shared with
    lv_neighbor_tag, the aorta, say) and the right endocardium (the next
    largest of the others). Faces shared with tags outside base_tags (fat
    on the epicardium, say) count as free. If lv_tags and rv_tags overlap
    (both ventricles under one tag), the elements are split into LV and RV
    by distance (geometric_region) and lv_neighbor_tag is required. Also
    returns the kept elements (keep) and the region of every element
    (elem_region: 1 LV, 2 RV, 0 not kept)."""
    pts, tets, tags = mesh["points"], mesh["tets"], mesh["tags"]
    is_lv, is_rv = np.isin(tags, lv_tags), np.isin(tags, rv_tags)
    one_tag = bool(set(lv_tags) & set(rv_tags))
    if one_tag and lv_neighbor_tag is None:
        raise ValueError("lv_tags and rv_tags overlap: give lv_neighbor_tag to find the left endocardium")
    vent, n_dropped = clean_elements(tets, is_lv | is_rv, log=log)
    tri, par, opp, cnt, oth = _boundary(tets, vent, with_other=True)
    nbr_tag = np.where(oth >= 0, tags[np.maximum(oth, 0)], -1)
    base = cnt == 2
    if base_tags is not None:
        base &= np.isin(nbr_tag, base_tags)
    a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    flip = np.einsum("ij,ij->i", np.cross(b - a, c - a), pts[opp] - a) > 0.0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    # the outer surface is the largest connected part of the boundary; the
    # others bound cavities inside the wall, which the remeshing fills
    full = _components(tri)
    outer = full == np.argmax(np.bincount(full, weights=area))
    n_void = int((~outer).sum())
    tri, par, cnt, base, area, nbr_tag = tri[outer], par[outer], cnt[outer], base[outer], area[outer], nbr_tag[outer]
    a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    if base_mask is not None:
        base |= base_mask((a + b + c) / 3.0)
    label = np.where(base, "base", "epi").astype(object)
    free = np.flatnonzero(~base)
    comp = _components(tri[free])
    carea = np.bincount(comp, weights=area[free])
    order = np.argsort(carea)[::-1]
    region = np.where(is_lv[par], 1, 2)
    lv_frac = np.bincount(comp, weights=(region[free] == 1).astype(float)) / np.bincount(comp)
    big = [k for k in order[1:] if carea[k] > 1e-3 * carea[order[0]]]
    if len(big) < 2:
        raise ValueError(f"free boundary components (areas) {carea[order][:5]}: expected epi, LV and RV endocardium")
    if lv_neighbor_tag is not None:
        ring = np.unique(tri[base & (nbr_tag == lv_neighbor_tag)])
        if len(ring) == 0:
            raise ValueError(f"no base faces shared with tag {lv_neighbor_tag}")
        touch = {k: int(np.isin(tri[free][comp == k], ring).sum()) for k in big}
        lv = max(big, key=lambda k: touch[k])
    else:
        lv = max(big, key=lambda k: lv_frac[k])
    rv = max((k for k in big if k != lv), key=lambda k: carea[k])
    lab = label[free]
    lab[comp == lv] = "lv_endo"
    lab[comp == rv] = "rv_endo"
    label[free] = lab
    elem_region = np.zeros(len(tets), np.int8)
    if one_tag:
        elem_region[vent] = geometric_region(pts, tets[vent], tri, label)
        region = elem_region[par].astype(int)
        lv_frac = np.bincount(comp, weights=(region[free] == 1).astype(float)) / np.bincount(comp)
    else:
        elem_region[vent] = np.where(is_lv[vent], 1, 2)
    return dict(points=pts, tri=tri, label=label, parent=par, region=region, n_dropped=n_dropped, n_void=n_void,
                component_areas=carea[order][:6].tolist(),
                component_lv_share=lv_frac[order][:6].tolist(), keep=vent, elem_region=elem_region)


def geometric_region(points, tets, tri, label):
    """LV (1) or RV (2) for the elements of ventricles under one tag: RV for
    an element nearer to the right endocardium than to the left one and
    nearer to the epicardium than to the left endocardium (the RV free wall),
    LV for the rest (the LV free wall and the septum, as in the tagged
    meshes)."""
    from scipy.spatial import cKDTree
    c = points[tets[:, :4]].mean(axis=1)
    d = {n: cKDTree(points[tri[label == n]].mean(axis=1)).query(c)[0] for n in ("lv_endo", "rv_endo", "epi")}
    rv = (d["rv_endo"] < d["lv_endo"]) & (d["epi"] < d["lv_endo"])
    return np.where(rv, 2, 1).astype(np.int8)


# --- remeshing ----------------------------------------------------------------

def edge_multiplicity(tri):
    """How many edges of a triangle set are shared by 1, 2, 3, ... triangles
    (a closed manifold surface has only 2)."""
    e = np.concatenate([np.sort(tri[:, [i, (i + 1) % 3]], axis=1) for i in range(3)])
    _, cnt = np.unique(_keys(e), return_counts=True)
    m, c = np.unique(cnt, return_counts=True)
    return {int(a): int(b) for a, b in zip(m, c)}


def decimate(points, tri, target_edge):
    """Quadric decimation (VTK) of a closed triangle surface to a mean edge
    length of about target_edge, preserving the enclosed volume; returns
    (points, tri)."""
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
    from vtkmodules.vtkFiltersCore import vtkCleanPolyData, vtkQuadricDecimation, vtkTriangleFilter
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
    used = np.unique(tri)
    remap = -np.ones(len(points), np.int64)
    remap[used] = np.arange(len(used))
    P, T = points[used], remap[tri]
    e = np.linalg.norm(P[T[:, [1, 2, 0]]] - P[T], axis=2).mean()
    reduction = float(np.clip(1.0 - (e / target_edge) ** 2, 0.0, 0.97))
    if reduction <= 0.05:
        return P, T
    pd = vtkPolyData()
    vp = vtkPoints()
    vp.SetData(numpy_to_vtk(np.ascontiguousarray(P), deep=True))
    pd.SetPoints(vp)
    ca = vtkCellArray()
    ca.SetCells(len(T), numpy_to_vtkIdTypeArray(np.hstack([np.full((len(T), 1), 3), T]).ravel().astype(np.int64), deep=True))
    pd.SetPolys(ca)
    dec = vtkQuadricDecimation()
    dec.SetInputData(pd)
    dec.SetTargetReduction(reduction)
    dec.VolumePreservationOn()
    tf = vtkTriangleFilter()
    tf.SetInputConnection(dec.GetOutputPort())
    cl = vtkCleanPolyData()
    cl.SetInputConnection(tf.GetOutputPort())
    cl.Update()
    out = cl.GetOutput()
    Pd = vtk_to_numpy(out.GetPoints().GetData()).astype(float)
    Td = vtk_to_numpy(out.GetPolys().GetConnectivityArray()).reshape(-1, 3).astype(np.int64)
    return Pd, Td

def _write_stl(path, pts, tri):
    a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-300
    with open(path, "w") as f:
        f.write("solid v\n")
        for k in range(len(tri)):
            f.write(" facet normal %.9e %.9e %.9e\n  outer loop\n" % tuple(n[k]))
            for p in (a[k], b[k], c[k]):
                f.write("   vertex %.12e %.12e %.12e\n" % tuple(p))
            f.write("  endloop\n endfacet\n")
        f.write("endsolid v\n")


def smooth(points, tri, iterations=20, passband=0.1):
    """Windowed-sinc smoothing (VTK) of a closed triangle surface: evens out
    the triangles a decimation leaves, with little shrinkage."""
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
    from vtkmodules.vtkFiltersCore import vtkWindowedSincPolyDataFilter
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
    pd = vtkPolyData()
    vp = vtkPoints()
    vp.SetData(numpy_to_vtk(np.ascontiguousarray(points), deep=True))
    pd.SetPoints(vp)
    ca = vtkCellArray()
    ca.SetCells(len(tri), numpy_to_vtkIdTypeArray(np.hstack([np.full((len(tri), 1), 3), tri]).ravel().astype(np.int64), deep=True))
    pd.SetPolys(ca)
    f = vtkWindowedSincPolyDataFilter()
    f.SetInputData(pd)
    f.SetNumberOfIterations(iterations)
    f.SetPassBand(passband)
    f.FeatureEdgeSmoothingOff()
    f.BoundarySmoothingOff()
    f.NonManifoldSmoothingOn()
    f.NormalizeCoordinatesOn()
    f.Update()
    return vtk_to_numpy(f.GetOutput().GetPoints().GetData()).astype(float), tri


_FACE_CODE = {"lv_endo": 1, "rv_endo": 2, "epi": 3, "base": 4}


def straight_tet10(points, tet):
    """Straight-sided quadratic tetrahedra from linear ones: mid-edge nodes
    appended, VTK order (edges 01, 12, 02, 03, 13, 23)."""
    pairs = ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))
    e = np.sort(np.concatenate([tet[:, list(p)] for p in pairs]), axis=1)
    _, first, inv = np.unique(_keys(e), return_index=True, return_inverse=True)
    mid = 0.5 * (points[e[first, 0]] + points[e[first, 1]])
    return np.vstack([points, mid]), np.hstack([tet, len(points) + inv.ravel().reshape(6, -1).T])


def remesh_mmg(surface, mesh, h, order=2, hausd=None, hgrad=1.3, log=None, verbose=False):
    """Remesh the cut-out ventricles with MMG3D (mmgpy) at size h: the input
    elements are adapted, so the boundary stays a closed surface without
    self-intersections and needs no reparametrization. The boundary labels
    go in as triangle references (MMG keeps them and the curves between
    them); hausd (default h/10) bounds the distance of the new boundary from
    the old. Boundary faces outside the outer component (a cavity in the
    wall, if one survived the cleanup) get no label, which leaves them
    traction-free. Elements take the region (1 LV, 2 RV) of the nearest old
    element; order 2 adds straight-sided mid-edge nodes."""
    import time
    from scipy.spatial import cKDTree
    from mmgpy import MmgMesh3D
    log = log or (lambda *a: None)
    t0 = time.time()
    keep = surface["keep"]
    tets = mesh["tets"][keep][:, :4]
    used = np.unique(tets)
    rmp = -np.ones(len(mesh["points"]), np.int64)
    rmp[used] = np.arange(len(used))
    V = np.ascontiguousarray(mesh["points"][used], dtype=np.float64)
    K = rmp[tets]
    x = V[K]
    neg = np.einsum("ij,ij->i", x[:, 1] - x[:, 0], np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 0])) < 0.0
    K[neg] = K[neg][:, [0, 2, 1, 3]]
    bt = _boundary(K, np.ones(len(K), bool))[0]
    lk = _keys(np.sort(rmp[surface["tri"]], axis=1))
    o = np.argsort(lk)
    lk, lcode = lk[o], np.array([_FACE_CODE[n] for n in surface["label"]], np.int64)[o]
    bk = _keys(np.sort(bt, axis=1))
    j = np.clip(np.searchsorted(lk, bk), 0, len(lk) - 1)
    refs = np.where(lk[j] == bk, lcode[j], 5)   # 5: faces of cavities in the wall
    log(f"mmg input: {len(K)} elements ({int(neg.sum())} reoriented), {len(V)} nodes, {len(bt)} boundary triangles "
        f"{dict(zip(*[v.tolist() for v in np.unique(refs, return_counts=True)]))}")
    mm = MmgMesh3D()
    mm.set_mesh_size(vertices=len(V), tetrahedra=len(K), triangles=len(bt))
    mm.set_vertices(V)
    mm.set_tetrahedra(K.astype(np.int32), np.ones(len(K), np.int64))
    mm.set_triangles(bt.astype(np.int32), refs.astype(np.int64))
    hausd = 0.1 * h if hausd is None else hausd
    stats = mm.remesh(hsiz=float(h), hausd=float(hausd), hgrad=float(hgrad), verbose=3 if verbose else 0)
    if verbose:
        log(f"mmg statistics: {str(stats)[:600]}")
    X = np.asarray(mm.get_vertices(), dtype=float)
    T = np.asarray(mm.get_tetrahedra(), dtype=np.int64)
    Fm, fref = (np.asarray(v) for v in mm.get_triangles_with_refs())
    q = np.asarray(mm.get_element_qualities())
    log(f"mmg: {len(T)} elements, {len(X)} nodes, {len(Fm)} boundary triangles, quality min {q.min():.3f} "
        f"mean {q.mean():.3f} (fraction below 0.2: {(q < 0.2).mean():.4f}), {time.time() - t0:.1f} s")
    if order == 2:
        X, T = straight_tet10(X, T)
    conn, parent, _, area, cen = boundary_faces(X, T)
    fk = _keys(np.sort(Fm[:, :3].astype(np.int64), axis=1))
    o = np.argsort(fk)
    fk, fref = fk[o], fref[o].astype(np.int64)
    ck = _keys(np.sort(conn[:, :3], axis=1))
    j = np.clip(np.searchsorted(fk, ck), 0, len(fk) - 1)
    code = np.where(fk[j] == ck, fref[j], 0)
    if (code == 0).any():   # no reference from MMG: nearest old boundary triangle
        old = surface["points"][surface["tri"]].mean(axis=1)
        miss = code == 0
        code[miss] = np.array([_FACE_CODE[n] for n in surface["label"][cKDTree(old).query(cen[miss])[1]]])
        log(f"{int(miss.sum())} faces without a reference took the nearest old label")
    comp = _components(conn[:, :3])
    outer = comp == np.argmax(np.bincount(comp, weights=area))
    code[~outer] = 5
    names = {v: k for k, v in _FACE_CODE.items()}
    faces = {names[c]: (conn[code == c], parent[code == c]) for c in (1, 2, 3, 4)}
    old_idx = np.flatnonzero(keep)
    old_c = mesh["points"][mesh["tets"][old_idx][:, :4]].mean(axis=1)
    _, jj = cKDTree(old_c).query(X[T[:, :4]].mean(axis=1))
    region = surface["elem_region"][old_idx[jj]].astype(int)
    log(f"faces {dict((k, len(c)) for k, (c, _) in faces.items())}, {int((code == 5).sum())} unlabeled (cavities), "
        f"regions {dict(zip(*[v.tolist() for v in np.unique(region, return_counts=True)]))}, {time.time() - t0:.1f} s")
    return dict(points=X, cells=T, order=order, faces=faces, region=region)


def remesh(surface, mesh, h, order=2, angle=40.0, lv_tags=(1,), coarsen=0.5, log=None, verbose=False,
           method="mmg", hausd=None):
    """Remesh the ventricles inside their boundary, as straight-sided
    quadratic tetrahedra of size h for order 2. method "mmg" (default):
    MMG3D adapts the cut-out elements (remesh_mmg). The gmsh methods coarsen
    the boundary first by quadric decimation to edges of about coarsen * h;
    "reparam": gmsh reparametrizes it (classifySurfaces, createGeometry) and
    remeshes it at size h, which fails on most patient boundaries ("wrong
    topology of boundary mesh for parametrization"); "discrete": the
    decimated and smoothed triangulation is kept as the boundary mesh, which
    can intersect itself. With gmsh, faces of the new mesh take the label of
    the nearest old boundary triangle, elements the region (1 LV, 2 RV) of
    the nearest old ventricular element."""
    if method == "mmg":
        return remesh_mmg(surface, mesh, h, order=order, hausd=hausd, log=log, verbose=verbose)
    import tempfile
    import time
    import gmsh
    from scipy.spatial import cKDTree
    log = log or (lambda *a: None)
    t0 = time.time()
    pts, tri = surface["points"], surface["tri"]
    used = np.unique(tri)
    remap = -np.ones(len(pts), int)
    remap[used] = np.arange(len(used))
    P, T = pts[used], remap[tri]
    if coarsen:
        Pd, Td = decimate(pts, tri, coarsen * h)
        if method == "discrete":
            Pd, Td = smooth(Pd, Td)
        if edge_multiplicity(Td) == {2: 3 * len(Td) // 2}:
            P, T = Pd, Td
        else:
            log(f"decimated surface not a closed manifold {edge_multiplicity(Td)}: using the full boundary")
    log(f"surface for gmsh: {len(T)} triangles (from {len(tri)}), edges {edge_multiplicity(T)}, {time.time() - t0:.1f} s")
    with tempfile.TemporaryDirectory() as tmp:
        stl = os.path.join(tmp, "ventricles.stl")
        _write_stl(stl, P, T)
        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
            gmsh.option.setNumber("General.Verbosity", 4 if verbose else 1)
            gmsh.option.setNumber("General.NumThreads", 1)
            gmsh.merge(stl)
            if method == "reparam":
                gmsh.model.mesh.classifySurfaces(np.radians(angle), True, True, np.pi)
                gmsh.model.mesh.createGeometry()
            log(f"gmsh geometry: {len(gmsh.model.getEntities(2))} surfaces, {len(gmsh.model.getEntities(1))} curves, {time.time() - t0:.1f} s")
            loop = gmsh.model.geo.addSurfaceLoop([t for _, t in gmsh.model.getEntities(2)])
            gmsh.model.geo.addVolume([loop])
            gmsh.model.geo.synchronize()
            gmsh.option.setNumber("Mesh.MeshSizeMin", h)
            gmsh.option.setNumber("Mesh.MeshSizeMax", h)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
            gmsh.option.setNumber("Mesh.Algorithm3D", 1)
            gmsh.model.mesh.generate(2)
            log(f"gmsh surface mesh: {time.time() - t0:.1f} s")
            gmsh.model.mesh.generate(3)
            log(f"gmsh volume mesh: {time.time() - t0:.1f} s")
            gmsh.model.mesh.optimize("Netgen")
            if order == 2:
                gmsh.option.setNumber("Mesh.SecondOrderLinear", 1)  # straight sides (see meshes.biv_idealized)
                gmsh.model.mesh.setOrder(2)
            tags_n, coords, _ = gmsh.model.mesh.getNodes()
            X = np.zeros((int(tags_n.max()) + 1, 3))
            X[tags_n.astype(int)] = coords.reshape(-1, 3)
            et, _, en = gmsh.model.mesh.getElements(3)
            nn = 10 if order == 2 else 4
            tet = en[list(et).index(11 if order == 2 else 4)].reshape(-1, nn).astype(int)
        finally:
            gmsh.finalize()
    log(f"gmsh done: {len(tet)} elements, {time.time() - t0:.1f} s")
    if order == 2:
        tet = tet[:, [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]]
    usedn = np.unique(tet)
    rmp = -np.ones(len(X), int)
    rmp[usedn] = np.arange(len(usedn))
    X, tet = X[usedn], rmp[tet]
    conn, parent, _, area, cen = boundary_faces(X, tet)
    old = pts[tri].mean(axis=1)
    _, j = cKDTree(old).query(cen)
    label = surface["label"][j]
    faces = {n: (conn[label == n], parent[label == n]) for n in ("lv_endo", "rv_endo", "epi", "base")}
    vent = np.flatnonzero(np.isin(mesh["tags"], np.unique(mesh["tags"][surface["parent"]])))
    old_tc = mesh["points"][mesh["tets"][vent]].mean(axis=1)
    _, jj = cKDTree(old_tc).query(X[tet[:, :4]].mean(axis=1))
    region = np.where(np.isin(mesh["tags"][vent[jj]], lv_tags), 1, 2)
    return dict(points=X, cells=tet, order=order, faces=faces, region=region)


# --- fibers -------------------------------------------------------------------

def _nearest(points, tri, q):
    """Nearest point on a triangle set to the query points: by the nearest
    triangle centroid, then projected onto that triangle's plane and clipped
    to it approximately (good enough at mesh resolution)."""
    from scipy.spatial import cKDTree
    a, b, c = points[tri[:, 0]], points[tri[:, 1]], points[tri[:, 2]]
    cen = (a + b + c) / 3.0
    d, j = cKDTree(cen).query(q)
    n = np.cross(b[j] - a[j], c[j] - a[j])
    n /= np.linalg.norm(n, axis=1)[:, None]
    p = q - np.einsum("ij,ij->i", q - a[j], n)[:, None] * n
    r = np.linalg.norm(p - cen[j], axis=1)
    rmax = np.max(np.linalg.norm(np.stack([a[j], b[j], c[j]]) - cen[j], axis=2), axis=0)
    p = np.where((r > rmax)[:, None], cen[j], p)
    return p, np.linalg.norm(q - p, axis=1)


def long_axis(mesh):
    """Unit vector from the apex (the epicardial node farthest from the
    centroid of the base) to the centroid of the base."""
    P = mesh["points"]
    cb = P[np.unique(mesh["faces"]["base"][0][:, :3])].mean(axis=0)
    epi = np.unique(mesh["faces"]["epi"][0][:, :3])
    apex = P[epi[np.argmax(np.linalg.norm(P[epi] - cb, axis=1))]]
    return (cb - apex) / np.linalg.norm(cb - apex), apex, cb


def rule_fibers(mesh, alpha_endo=60.0, alpha_epi=-60.0):
    """Helical fibers per element by the rule of the idealized meshes: the
    transmural direction e_t from the nearest point of the inner surface
    (LV endocardium for the LV wall and septum, RV endocardium for the RV
    free wall) to the nearest point of the outer surface (epicardium, or the
    RV endocardium across the septum), the transmural coordinate t =
    d_in / (d_in + d_out), e_l the long axis made orthogonal to e_t, e_c =
    e_l x e_t; f = cos(a) e_c + sin(a) e_l with a linear in t, sheet e_t."""
    P = mesh["points"]
    F = {n: c[:, :3] for n, (c, _) in mesh["faces"].items()}
    x = P[mesh["cells"][:, :4]].mean(axis=1)
    ax, _, _ = long_axis(mesh)
    lv = mesh["region"] == 1
    p_lv, d_lv = _nearest(P, F["lv_endo"], x)
    p_rv, d_rv = _nearest(P, F["rv_endo"], x)
    p_ep, d_ep = _nearest(P, F["epi"], x)
    p_in = np.where(lv[:, None], p_lv, p_rv)
    d_in = np.where(lv, d_lv, d_rv)
    out_rv = lv & (d_rv < d_ep)
    p_out = np.where(out_rv[:, None], p_rv, p_ep)
    d_out = np.where(out_rv, d_rv, d_ep)
    t = d_in / np.maximum(d_in + d_out, 1e-300)
    e_t = p_out - p_in
    e_t /= np.linalg.norm(e_t, axis=1)[:, None] + 1e-300
    e_l = ax[None, :] - np.einsum("ij,j->i", e_t, ax)[:, None] * e_t
    nl = np.linalg.norm(e_l, axis=1)
    bad = nl < 1e-3
    if bad.any():  # e_t along the axis (apex): any direction normal to it
        alt = np.cross(e_t[bad], [1.0, 0.0, 0.0])
        alt[np.linalg.norm(alt, axis=1) < 1e-3] = np.cross(e_t[bad], [0.0, 1.0, 0.0])[np.linalg.norm(alt, axis=1) < 1e-3]
        e_l[bad] = alt
        nl[bad] = np.linalg.norm(alt, axis=1)
    e_l /= nl[:, None]
    e_c = np.cross(e_l, e_t)
    a = np.radians(alpha_endo + np.clip(t, 0.0, 1.0) * (alpha_epi - alpha_endo))
    f = np.cos(a)[:, None] * e_c + np.sin(a)[:, None] * e_l
    return {"fiber": f, "sheet": e_t, "t": t}


# --- reduced-model geometry ---------------------------------------------------

def biv_measures_patient(mesh):
    """Cavity volumes (each closed by fans over the loops where it meets the
    base), wall volumes of the LV free wall (LW), septum (SW) and RV free
    wall (RW), and midwall areas (mean of the endocardial and epicardial
    areas of each wall). The septal surface of the RV endocardium is its part
    on left ventricular elements; septal LV elements and LV endocardium are
    those nearer to that surface than to the epicardium of the LV free wall,
    which puts the junction of the three walls midway across the attachment
    of the RV free wall; the epicardium splits by the region of its
    elements."""
    P = mesh["points"]
    F = {n: c for n, (c, _) in mesh["faces"].items()}
    par = {n: p for n, (_, p) in mesh["faces"].items()}
    region = mesh["region"]
    V_lv0 = -capped_volume(P, F["lv_endo"])
    V_rv0 = -capped_volume(P, F["rv_endo"])
    x = P[mesh["cells"][:, :4]]
    ev = np.abs(np.einsum("ij,ij->i", x[:, 1] - x[:, 0], np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]))) / 6.0
    V_wall = capped_volume(P, np.vstack([F[n] for n in ("lv_endo", "rv_endo", "epi", "base")]))
    ev *= V_wall / ev.sum()   # straight-sided: equal up to round-off
    cen = x.mean(axis=1)

    def tri(name):
        c = F[name][:, :3]
        a, b, d = P[c[:, 0]], P[c[:, 1]], P[c[:, 2]]
        return 0.5 * np.linalg.norm(np.cross(b - a, d - a), axis=1), (a + b + d) / 3.0

    s_rve = region[par["rv_endo"]] == 1
    epi_lv = region[par["epi"]] == 1
    d_sep = lambda q: _nearest(P, F["rv_endo"][s_rve, :3], q)[1]
    d_epi = lambda q: _nearest(P, F["epi"][epi_lv, :3], q)[1]
    lv = region == 1
    sw = np.zeros(len(cen), bool)
    sw[lv] = d_sep(cen[lv]) < d_epi(cen[lv])
    a_lve, c_lve = tri("lv_endo")
    s_lve = d_sep(c_lve) < d_epi(c_lve)
    a_rve, _ = tri("rv_endo")
    a_epi, _ = tri("epi")
    ax, apex, cb = long_axis(mesh)
    return dict(V_lv0=float(V_lv0), V_rv0=float(V_rv0), V_wall=float(V_wall),
                Vw_lw=float(ev[lv & ~sw].sum()), Vw_sw=float(ev[sw].sum()), Vw_rw=float(ev[~lv].sum()),
                Vw_lv=float(ev[lv].sum()), Vw_rv=float(ev[~lv].sum()),
                A_lw=float(0.5 * (a_lve[~s_lve].sum() + a_epi[epi_lv].sum())),
                A_sw=float(0.5 * (a_lve[s_lve].sum() + a_rve[s_rve].sum())),
                A_rw=float(0.5 * (a_rve[~s_rve].sum() + a_epi[~epi_lv].sum())),
                A_lv_endo=float(a_lve.sum()), A_rv_endo=float(a_rve.sum()), A_epi=float(a_epi.sum()),
                A_base=float(tri("base")[0].sum()),
                long_axis_length=float(np.dot(cb - apex, ax)))


# --- pipeline -------------------------------------------------------------------

def prepare(src, h, lv_tags=(1,), rv_tags=(2,), tag_name=None, scale=None, base_mask=None,
            alpha=(60.0, -60.0), order=2, log=None, method="mmg", base_tags=None, lv_neighbor_tag=None,
            hausd=None):
    """Read, cut out, remesh and measure; returns (mesh dict with fibers,
    surface summary)."""
    m = read_mesh(src, tag_name=tag_name, scale=scale)
    s = ventricle_surface(m, lv_tags, rv_tags, base_mask=base_mask, log=log, base_tags=base_tags,
                          lv_neighbor_tag=lv_neighbor_tag)
    new = remesh(s, m, h, order=order, lv_tags=lv_tags, log=log, method=method, hausd=hausd)
    fib = rule_fibers(new, *alpha)
    new["fiber"], new["sheet"], new["t"] = fib["fiber"], fib["sheet"], fib["t"]
    new["measures"] = biv_measures_patient(new)
    summary = dict(n_tets_in=int(len(m["tets"])), tags_in=np.unique(m["tags"]).tolist(), scale=m["scale"],
                   n_tri=int(len(s["tri"])), labels={k: int((s["label"] == k).sum()) for k in np.unique(s["label"])},
                   component_areas=s["component_areas"], component_lv_share=s["component_lv_share"],
                   n_nodes=int(len(new["points"])), n_cells=int(len(new["cells"])))
    return new, summary


def save(path, mesh):
    import json
    arr = dict(points=mesh["points"], cells=mesh["cells"], order=mesh["order"], region=mesh["region"],
               fiber=mesh["fiber"], sheet=mesh["sheet"], measures=json.dumps(mesh["measures"]))
    for n, (c, p) in mesh["faces"].items():
        arr[f"face_{n}"], arr[f"parent_{n}"] = c, p
    np.savez_compressed(path, **arr)


def load(path):
    import json
    z = np.load(path, allow_pickle=False)
    faces = {k[5:]: (z[k], z["parent_" + k[5:]]) for k in z.files if k.startswith("face_")}
    return dict(points=z["points"], cells=z["cells"], order=int(z["order"]), region=z["region"],
                faces=faces, fiber=z["fiber"], sheet=z["sheet"], measures=json.loads(str(z["measures"])))
