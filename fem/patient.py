"""Ventricles of patient-specific four-chamber or biventricular meshes.

From a tetrahedral mesh with element tags (the four-chamber meshes of
Strocchi et al. 2020 and Rodero et al. 2021, the biventricular meshes of
Ugurlu et al. 2025, or any tagged mesh), the left and right ventricular
myocardium is cut out at its interface with the other tags, its boundary is
classified into the left and right endocardium, the epicardium and the base,
and the ventricles are remeshed with gmsh at a uniform size as straight-sided
quadratic tetrahedra for svMultiPhysics (the boundary cut into disk-shaped
patches that gmsh reparametrizes one by one). Fibers follow the same rule as in
the idealized meshes (helix angle linear across the wall); the reduced-model
geometry (cavity and wall volumes, the septum and the midwall areas of
TriSeg) is measured on the new mesh.
"""
import os
import sys

import numpy as np
import scipy.spatial  # noqa: F401  before gmsh: a gmsh wheel loads an older libstdc++ than scipy needs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from meshes import base_dead_areas, boundary_faces  # noqa: E402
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

def _keys(rows, n=None):
    """One int64 key per row of sorted node indices (rows of 2 or 3), so that
    np.unique runs on a 1D array (much less memory than axis=0). Keys of two
    calls compare only with the same n (default: the largest index + 1)."""
    rows = np.asarray(rows, dtype=np.int64)
    n = int(rows.max()) + 1 if n is None else int(n)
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


# --- disk-shaped surface patches for gmsh ---------------------------------------

def _face_pairs(tri):
    """Pairs of triangles that share an edge (each shared edge once)."""
    e = np.concatenate([np.sort(tri[:, [i, (i + 1) % 3]], axis=1) for i in range(3)])
    k = _keys(e)
    f = np.tile(np.arange(len(tri)), 3)
    o = np.argsort(k, kind="stable")
    k, f = k[o], f[o]
    same = k[1:] == k[:-1]
    return f[:-1][same], f[1:][same]


def _patch_defect(tri, faces):
    """'' if the triangles are a topological disk, else why not: 'closed'
    (no boundary), 'pinch' (a vertex with more than two boundary edges),
    'loops' (more than one boundary loop) or 'genus' (Euler characteristic
    not 1)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    t = tri[faces]
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    _, first, cnt = np.unique(_keys(e), return_index=True, return_counts=True)
    b = e[first[cnt == 1]]
    if len(b) == 0:
        return "closed"
    nodes, inv = np.unique(b.ravel(), return_inverse=True)
    inv = inv.ravel()
    if (np.bincount(inv) != 2).any():
        return "pinch"
    inv = inv.reshape(-1, 2)
    g = coo_matrix((np.ones(len(inv)), (inv[:, 0], inv[:, 1])), shape=(len(nodes), len(nodes)))
    if connected_components(g, directed=False)[0] != 1:
        return "loops"
    if len(np.unique(t)) - len(first) + len(t) != 1:
        return "genus"
    return ""


def _relabel_islands(tri, code, area, min_area, max_iter=10):
    """Give connected parts of a label smaller than min_area the label they
    share most edges with; returns the new labels and how many triangles
    changed."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    code = code.copy()
    a, b = _face_pairs(tri)
    n0 = 0
    for _ in range(max_iter):
        same = code[a] == code[b]
        g = coo_matrix((np.ones(same.sum()), (a[same], b[same])), shape=(len(tri), len(tri)))
        _, comp = connected_components(g, directed=False)
        carea = np.bincount(comp, weights=area)
        small = carea[comp] < min_area
        if not small.any():
            break
        cross = ~same & (small[a] | small[b])
        # for each small component, the most frequent label across its border
        ca = np.r_[comp[a[cross]], comp[b[cross]]]
        lb = np.r_[code[b[cross]], code[a[cross]]]
        keep = small[np.r_[a[cross], b[cross]]]
        ca, lb = ca[keep], lb[keep]
        if len(ca) == 0:
            break
        k, cnt = np.unique(ca * 8 + lb, return_counts=True)
        best = {}
        for kk, c in zip(k, cnt):
            cc, ll = divmod(int(kk), 8)
            if c > best.get(cc, (0, 0))[0]:
                best[cc] = (c, ll)
        changed = np.flatnonzero(small & np.isin(comp, list(best)))
        code[changed] = [best[c][1] for c in comp[changed]]
        n0 += len(changed)
    return code, n0


def _fix_pinches(tri, part, max_iter=30):
    """Where the triangles of one part meet at a vertex in separate fans
    (a pinch, which no parametrization accepts), give the smaller fans to
    the part they share most edges with. Returns the new parts and the number
    of triangles moved."""
    part = part.copy()
    nv = int(tri.max()) + 1
    # triangles around each vertex
    flat = tri.ravel()
    order = np.argsort(flat, kind="stable")
    start = np.r_[0, np.cumsum(np.bincount(flat, minlength=nv))]
    vt = order // 3
    a, b = _face_pairs(tri)
    moved = 0
    for _ in range(max_iter):
        cross = part[a] != part[b]
        # boundary edges of each part, counted at each of their vertices
        ea, eb = a[cross], b[cross]
        ev = np.array([np.intersect1d(tri[i], tri[j], assume_unique=False) for i, j in zip(ea, eb)]) \
            if len(ea) else np.zeros((0, 2), np.int64)
        if len(ev) == 0:
            break
        pk = np.r_[part[ea], part[ea], part[eb], part[eb]].astype(np.int64) * nv + np.r_[ev[:, 0], ev[:, 1], ev[:, 0], ev[:, 1]]
        k, cnt = np.unique(pk, return_counts=True)
        bad = k[cnt > 2]
        if len(bad) == 0:
            break
        for key in bad:
            p, v = divmod(int(key), nv)
            fs = vt[start[v]:start[v + 1]]
            fs = fs[part[fs] == p]
            if len(fs) < 2:
                continue
            # fans: triangles of p at v joined through edges that contain v
            lab = np.arange(len(fs))
            for i in range(len(fs)):
                for j in range(i + 1, len(fs)):
                    if len(np.intersect1d(tri[fs[i]], tri[fs[j]])) == 2:
                        li, lj = lab[i], lab[j]
                        lab[lab == lj] = li
            fans = [fs[lab == u] for u in np.unique(lab)]
            if len(fans) < 2:
                continue
            fans.sort(key=len)
            for fan in fans[:-1]:
                nb = np.r_[b[np.isin(a, fan)], a[np.isin(b, fan)]]
                nb = nb[part[nb] != p]
                if len(nb):
                    vals, c = np.unique(part[nb], return_counts=True)
                    part[fan] = vals[np.argmax(c)]
                    moved += len(fan)
    return part, moved


def disk_patches(points, tri, code, spacing, log=None, max_rounds=40):
    """Split a closed labeled triangulation into patches that are topological
    disks, which gmsh can each reparametrize: every connected part of a
    label is cut into geodesic Voronoi cells around farthest-point seeds
    about spacing apart, and cells that are not disks get more seeds until
    all are. Returns the patch of every triangle and the label of every
    patch."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra
    log = log or (lambda *a: None)
    nf = len(tri)
    cen = points[tri].mean(axis=1)
    a, b = _face_pairs(tri)
    same = code[a] == code[b]
    a, b = a[same], b[same]
    w = np.linalg.norm(cen[a] - cen[b], axis=1)
    G = coo_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), shape=(nf, nf)).tocsr()
    ncomp, comp = connected_components(G, directed=False)
    patch = np.empty(nf, np.int64)
    pcode, n = [], 0
    for c in range(ncomp):
        faces = np.flatnonzero(comp == c)
        sub = G[faces][:, faces]
        seeds = [int(np.argmax(np.linalg.norm(cen[faces] - cen[faces].mean(axis=0), axis=1)))]
        d = dijkstra(sub, indices=seeds[0])
        while d.max() > 0.5 * spacing:
            seeds.append(int(np.argmax(d)))
            d = np.minimum(d, dijkstra(sub, indices=seeds[-1]))
        for rnd in range(max_rounds):
            d, _, src = dijkstra(sub, indices=seeds, min_only=True, return_predecessors=True)
            lut = -np.ones(len(faces), np.int64)
            lut[seeds] = np.arange(len(seeds))
            cell = lut[src]
            bad = [k for k in range(len(seeds)) if _patch_defect(tri, faces[cell == k])]
            if not bad:
                break
            for k in bad:
                idx = np.flatnonzero(cell == k)
                seeds.append(int(idx[np.argmax(d[idx])]))
        else:
            raise RuntimeError(f"label part {c} ({len(faces)} triangles): no disk patches after {max_rounds} rounds")
        patch[faces] = n + cell
        pcode += [int(code[faces[0]])] * len(seeds)
        n += len(seeds)
    log(f"{n} disk patches from {ncomp} label parts")
    return patch, np.array(pcode)


def _finish_remesh(X, T, ftri, fcode, surface, mesh, order, log, t0):
    """From a new linear mesh (X, T) and its boundary triangles with face
    codes (_FACE_CODE; 5: a cavity in the wall): quadratic nodes for order 2,
    the labeled boundary faces (a face without a code takes that of the
    nearest old boundary triangle; faces outside the outer boundary
    component get none, which leaves them traction-free) and the region of
    each element (that of the nearest old kept element)."""
    import time
    from scipy.spatial import cKDTree
    if order == 2:
        X, T = straight_tet10(X, T)
    conn, parent, _, area, cen = boundary_faces(X, T)
    fk = _keys(np.sort(ftri, axis=1), len(X))
    o = np.argsort(fk)
    fk, fcode = fk[o], fcode[o]
    ck = _keys(np.sort(conn[:, :3], axis=1), len(X))
    j = np.clip(np.searchsorted(fk, ck), 0, len(fk) - 1)
    code = np.where(fk[j] == ck, fcode[j], 0)
    if (code == 0).any():
        old = surface["points"][surface["tri"]].mean(axis=1)
        miss = code == 0
        code[miss] = np.array([_FACE_CODE[n] for n in surface["label"][cKDTree(old).query(cen[miss])[1]]])
        log(f"{int(miss.sum())} faces without a code took the label of the nearest old face")
    comp = _components(conn[:, :3])
    outer = comp == np.argmax(np.bincount(comp, weights=area))
    code[~outer] = 5
    names = {v: k for k, v in _FACE_CODE.items()}
    faces = {names[c]: (conn[code == c], parent[code == c]) for c in (1, 2, 3, 4)}
    keep = surface["keep"]
    old_idx = np.flatnonzero(keep)
    old_c = mesh["points"][mesh["tets"][old_idx][:, :4]].mean(axis=1)
    _, jj = cKDTree(old_c).query(X[T[:, :4]].mean(axis=1))
    region = surface["elem_region"][old_idx[jj]].astype(int)
    log(f"faces {dict((k, len(c)) for k, (c, _) in faces.items())}, {int((code == 5).sum())} unlabeled (cavities), "
        f"regions {dict(zip(*[v.tolist() for v in np.unique(region, return_counts=True)]))}, {time.time() - t0:.1f} s")
    return dict(points=X, cells=T, order=order, faces=faces, region=region)


def remesh_patches(surface, mesh, h, order=2, spacing=None, log=None, verbose=False):
    """Remesh the ventricles with gmsh from disk-shaped patches of the old
    boundary (disk_patches; gmsh's own classification into patches fails on
    these surfaces): each patch is reparametrized and remeshed at size h,
    the volume is meshed inside, and faces take the label of their patch.
    Small islands of one label inside another are absorbed first, and
    pinched vertices of a label are resolved. Elements take the region
    (1 LV, 2 RV) of the nearest old element; order 2 gives straight-sided
    quadratic elements."""
    import time
    import gmsh
    from scipy.spatial import cKDTree
    log = log or (lambda *a: None)
    t0 = time.time()
    pts, tri = surface["points"], surface["tri"]
    used = np.unique(tri)
    rmp = -np.ones(len(pts), np.int64)
    rmp[used] = np.arange(len(used))
    P, T = pts[used], rmp[tri]
    code = np.array([_FACE_CODE[n] for n in surface["label"]])
    x = P[T]
    area = 0.5 * np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1)
    code, n_isl = _relabel_islands(T, code, area, (2.0 * h) ** 2)
    code, n_pin = _fix_pinches(T, code)
    log(f"labels: {n_isl} triangles of small islands and {n_pin} of pinched fans relabeled")
    patch, pcode = disk_patches(P, T, code, spacing or 12.0 * h, log=log)
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
        gmsh.option.setNumber("General.Verbosity", 4 if verbose else 1)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.model.add("ventricles")
        stags = [gmsh.model.addDiscreteEntity(2) for _ in range(len(pcode))]
        gmsh.model.mesh.addNodes(2, stags[0], np.arange(1, len(P) + 1), P.ravel())
        for p, s in enumerate(stags):
            gmsh.model.mesh.addElementsByType(s, 2, [], (T[patch == p] + 1).ravel())
        gmsh.model.mesh.reclassifyNodes()
        gmsh.model.mesh.createTopology()
        gmsh.model.mesh.createGeometry()
        surfs = [t for _, t in gmsh.model.getEntities(2)]
        log(f"gmsh geometry: {len(surfs)} surfaces, {len(gmsh.model.getEntities(1))} curves, {time.time() - t0:.1f} s")
        if sorted(surfs) != sorted(stags):
            raise RuntimeError(f"gmsh changed the surfaces: {len(surfs)} for {len(stags)} patches")
        scode = dict(zip(stags, pcode.tolist()))
        loop = gmsh.model.geo.addSurfaceLoop(surfs)
        gmsh.model.geo.addVolume([loop])
        gmsh.model.geo.synchronize()
        for k, v in (("Mesh.MeshSizeMin", h), ("Mesh.MeshSizeMax", h), ("Mesh.MeshSizeFromCurvature", 0),
                     ("Mesh.MeshSizeExtendFromBoundary", 0), ("Mesh.MeshSizeFromPoints", 0), ("Mesh.Algorithm3D", 1)):
            gmsh.option.setNumber(k, v)
        gmsh.model.mesh.generate(2)
        log(f"gmsh surface mesh: {time.time() - t0:.1f} s")
        gmsh.model.mesh.generate(3)
        log(f"gmsh volume mesh: {time.time() - t0:.1f} s")
        gmsh.model.mesh.optimize("Netgen")
        tags_n, coords, _ = gmsh.model.mesh.getNodes()
        X = np.zeros((int(tags_n.max()) + 1, 3))
        X[tags_n.astype(int)] = coords.reshape(-1, 3)
        et, _, en = gmsh.model.mesh.getElements(3)
        tet = np.asarray(en[list(et).index(4)], np.int64).reshape(-1, 4)
        ftri, fcode = [], []
        for s in surfs:
            et2, _, en2 = gmsh.model.mesh.getElements(2, s)
            ftri.append(np.asarray(en2[list(et2).index(2)], np.int64).reshape(-1, 3))
            fcode.append(np.full(len(ftri[-1]), scode[s]))
    finally:
        gmsh.finalize()
    ftri, fcode = np.vstack(ftri), np.concatenate(fcode)
    usedn = np.unique(tet)
    rm = -np.ones(len(X), np.int64)
    rm[usedn] = np.arange(len(usedn))
    X, tet, ftri = X[usedn], rm[tet], rm[ftri]
    log(f"gmsh: {len(tet)} elements, {len(X)} nodes, {time.time() - t0:.1f} s")
    return _finish_remesh(X, tet, ftri, fcode, surface, mesh, order, log, t0)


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
    lk = _keys(np.sort(rmp[surface["tri"]], axis=1), len(V))
    o = np.argsort(lk)
    lk, lcode = lk[o], np.array([_FACE_CODE[n] for n in surface["label"]], np.int64)[o]
    bk = _keys(np.sort(bt, axis=1), len(V))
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
    return _finish_remesh(X, T, Fm[:, :3].astype(np.int64), fref.astype(np.int64), surface, mesh, order, log, t0)


# --- the whole heart, no cut ------------------------------------------------------

def region_faces(tets, tags):
    """Faces of a tagged mesh: the outer boundary (faces of one element) and
    the interfaces between tags (faces of two elements of different tags).
    Returns (tri (F,3) node triples, ref (F,): 0 on the outer boundary,
    1000 (a + 1) + (b + 1) between tags a < b, the tag of the first element
    owning each face, area weights are left to the caller)."""
    tets = np.asarray(tets)[:, :4]
    tags = np.asarray(tags).astype(np.int64)
    lf = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]])
    F = np.concatenate([tets[:, f] for f in lf])
    owner = np.tile(np.arange(len(tets)), 4)
    key = _keys(np.sort(F, axis=1), int(tets.max()) + 1)
    o = np.argsort(key, kind="stable")
    key, owner, F = key[o], owner[o], F[o]
    idx = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    cnt = np.diff(np.r_[idx, len(key)])
    one = idx[cnt == 1]
    two = idx[cnt == 2]
    ta, tb = tags[owner[two]], tags[owner[two + 1]]
    d = ta != tb
    tri = np.concatenate([F[one], F[two[d]]])
    ref = np.concatenate([np.zeros(len(one), np.int64),
                          1000 * (np.minimum(ta[d], tb[d]) + 1) + np.maximum(ta[d], tb[d]) + 1])
    return tri, ref, np.concatenate([tags[owner[one]], ta[d]])


def _face_neighbors(tets):
    """The face neighbor of each element across each of its four faces (-1 on
    the boundary), shape (E, 4)."""
    lf = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]])
    E = len(tets)
    key = _keys(np.sort(np.concatenate([tets[:, f] for f in lf]), axis=1), int(tets.max()) + 1)
    slot = np.arange(4 * E)
    o = np.argsort(key, kind="stable")
    ks, so = key[o], slot[o]
    nb = -np.ones(4 * E, np.int64)
    same = np.flatnonzero(ks[1:] == ks[:-1])
    a, b = so[same], so[same + 1]
    nb[a], nb[b] = b % E, a % E
    return nb.reshape(4, E).T


# --- whole hearts: cavities, and a boundary made manifold without opening them --------

_KN = 2_000_000          # key base of edges and faces: node indices below it, (2e6)^3 < 2^63


def _fkeys(F):
    """One int64 key per face (rows of 3 node indices, any order)."""
    F = np.sort(np.asarray(F, dtype=np.int64), axis=1)
    return (F[:, 0] * _KN + F[:, 1]) * _KN + F[:, 2]


def outward_boundary(points, tets, keep=None):
    """Boundary faces of a tetrahedral mesh (of its kept elements), each
    oriented with its normal out of the solid, and the element owning each:
    (tri (F,3), owner (F,))."""
    P = np.asarray(points, dtype=float)
    T = np.asarray(tets)[:, :4]
    keep = np.ones(len(T), bool) if keep is None else np.asarray(keep, bool)
    tri, owner, opp, _ = _boundary(T, keep)
    tri = np.array(tri, dtype=np.int64)
    n = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]])
    flip = np.einsum("ij,ij->i", n, P[opp] - P[tri[:, 0]]) > 0.0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return tri, owner


def surface_parts(tri):
    """Parts of a triangulated surface: triangles joined across the edges
    that exactly two of them share (an edge of three or more triangles joins
    none, so sheets that touch along an edge or at a node stay apart).
    Returns (part (F,), number of parts)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    tri = np.asarray(tri, dtype=np.int64)
    if len(tri) == 0:
        return np.zeros(0, np.int64), 0
    e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    k = e[:, 0] * _KN + e[:, 1]
    t = np.tile(np.arange(len(tri)), 3)
    o = np.argsort(k, kind="stable")
    k, t = k[o], t[o]
    start = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    cnt = np.diff(np.r_[start, len(k)])
    two = start[cnt == 2]
    g = coo_matrix((np.ones(len(two)), (t[two], t[two + 1])), shape=(len(tri), len(tri)))
    n, part = connected_components(g, directed=False)
    return part.astype(np.int64), int(n)


def boundary_voids(points, tets, keep=None):
    """The boundary of a tetrahedral mesh in its parts (surface_parts), each
    with its volume by the divergence theorem with the normals out of the
    solid: positive for the outer surface (the part of largest volume) and
    for the surface of an island, negative for the surface of a cavity, a
    void that the solid encloses. Returns dict(tri (F,3) oriented out of the
    solid, owner (F,), part (F,), void (F,): 0 for the outside, k >= 1 for
    the k-th cavity part, volume (parts,) [m^3], area (parts,) [m^2], ntri
    (parts,), cavities: the part of each void k >= 1)."""
    P = np.asarray(points, dtype=float)
    tri, owner = outward_boundary(P, tets, keep)
    part, n = surface_parts(tri)
    c0 = P[np.unique(tri)].mean(axis=0) if len(tri) else np.zeros(3)
    a, b, c = P[tri[:, 0]] - c0, P[tri[:, 1]] - c0, P[tri[:, 2]] - c0
    cr = np.cross(b - a, c - a)
    vol = np.bincount(part, weights=np.einsum("ij,ij->i", a, cr) / 6.0, minlength=n)
    area = np.bincount(part, weights=0.5 * np.linalg.norm(cr, axis=1), minlength=n)
    cav = np.flatnonzero(vol < 0.0)
    cav = cav[np.argsort(vol[cav])]                 # largest cavity first
    vid = np.zeros(n, np.int64)
    vid[cav] = np.arange(1, len(cav) + 1)
    return dict(tri=tri, owner=owner, part=part, void=vid[part], volume=vol, area=area,
                ntri=np.bincount(part, minlength=n), cavities=cav)


def cavity_table(points, tets, tags, keep=None, chambers=(0, 1, 2, 3, 4), voids=None):
    """The closed cavities of a tagged mesh, largest first: volume [mL], area
    [cm^2], triangles, the share of the lining (by area) of each tag, and the
    chamber: the tag of chambers that lines most of it (None if none does;
    tag 0 is the RV of the UK Biobank meshes, whose septum is LV tissue)."""
    v = boundary_voids(points, tets, keep) if voids is None else voids
    P = np.asarray(points, dtype=float)
    tri, tags = v["tri"], np.asarray(tags)
    A = 0.5 * np.linalg.norm(np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]]), axis=1)
    rows = []
    for k, p in enumerate(v["cavities"], start=1):
        sel = v["void"] == k
        tg, a = tags[v["owner"][sel]], A[sel]
        share = {int(t): float(a[tg == t].sum() / a.sum()) for t in np.unique(tg)}
        ch = [t for t in chambers if t in share]
        rows.append(dict(void=k, volume_mL=float(-v["volume"][p] * 1e6), area_cm2=float(v["area"][p] * 1e4),
                         ntri=int(v["ntri"][p]), lining=share,
                         chamber=int(max(ch, key=lambda t: share[t])) if ch else None))
    return rows


def _node_fans(tri, nodes):
    """The fans of the triangles around each of the given nodes: lists of
    triangle indices joined across the manifold edges (of exactly two
    triangles) that hold the node."""
    tri = np.asarray(tri, dtype=np.int64)
    e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    uk, cnt = np.unique(e[:, 0] * _KN + e[:, 1], return_counts=True)
    nodes = set(int(v) for v in nodes)
    at = {v: [] for v in nodes}
    for t in np.flatnonzero(np.isin(tri, list(nodes)).any(axis=1)).tolist():
        for v in tri[t].tolist():
            if v in nodes:
                at[v].append(t)
    fans = {}
    for v, ts in at.items():
        parent = {t: t for t in ts}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        by_edge = {}
        for t in ts:
            for x in tri[t].tolist():
                if x != v:
                    by_edge.setdefault((min(v, x), max(v, x)), []).append(t)
        for (p, q), lst in by_edge.items():
            j = np.searchsorted(uk, p * _KN + q)
            if len(lst) == 2 and cnt[j] == 2:
                ra, rb = find(lst[0]), find(lst[1])
                if ra != rb:
                    parent[ra] = rb
        groups = {}
        for t in ts:
            groups.setdefault(find(t), []).append(t)
        fans[v] = list(groups.values())
    return fans


def _node_lobes(T, keep, nodes):
    """The lobes of the kept elements around each of the given nodes: groups
    of elements that hold the node, joined across faces that hold it (the
    solid around a node where two parts touch splits into lobes)."""
    nodes = set(int(v) for v in nodes)
    E = np.flatnonzero(keep & np.isin(T, list(nodes)).any(axis=1))
    star = {v: [] for v in nodes}
    for e in E.tolist():
        for v in T[e].tolist():
            if v in nodes:
                star[v].append(e)
    lobes = {}
    for v, es in star.items():
        parent = {e: e for e in es}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        by_face = {}
        for e in es:
            o = [x for x in T[e].tolist() if x != v]
            for f in ((o[0], o[1]), (o[0], o[2]), (o[1], o[2])):
                by_face.setdefault(tuple(sorted(f)), []).append(e)
        for lst in by_face.values():
            for e in lst[1:]:
                ra, rb = find(lst[0]), find(e)
                if ra != rb:
                    parent[ra] = rb
        groups = {}
        for e in es:
            groups.setdefault(find(e), []).append(e)
        lobes[v] = list(groups.values())
    return lobes


def _set_parts(T, elems):
    """Face-connected parts of a set of elements: lists of element ids."""
    elems = np.asarray(sorted(elems), dtype=np.int64)
    if len(elems) == 0:
        return []
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    lf = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]])
    k = _fkeys(np.concatenate([T[elems][:, f] for f in lf]))
    own = np.tile(np.arange(len(elems)), 4)
    o = np.argsort(k, kind="stable")
    k, own = k[o], own[o]
    s = np.flatnonzero(k[1:] == k[:-1])
    g = coo_matrix((np.ones(len(s)), (own[s], own[s + 1])), shape=(len(elems), len(elems)))
    n, lab = connected_components(g, directed=False)
    return [elems[lab == i].tolist() for i in range(n)]


def _cone_apex(P, tri, bnd_pts, eta=0.15, max_height=1.0):
    """The apex of a cone of new elements over a patch of boundary triangles
    oriented out of the solid (into the void that the cone fills): on the
    patch's mean normal through its centroid, as near to the patch as it can
    be while every element (triangle, apex) has a height of at least eta
    times the mean edge length above its triangle (within max_height times
    that length of the centroid, either way);
    None if no such point exists, or if a boundary node outside the patch
    (bnd_pts) lies within 0.4 edge lengths of the apex or inside a new
    element."""
    a, b, c = P[tri[:, 0]], P[tri[:, 1]], P[tri[:, 2]]
    cr = np.cross(b - a, c - a)
    A = np.maximum(0.5 * np.linalg.norm(cr, axis=1), 1e-30)
    n = cr / (2.0 * A)[:, None]
    ell = float(np.mean(np.linalg.norm(np.concatenate([b - a, c - b, a - c]), axis=1)))
    nb = (A[:, None] * n).sum(axis=0)
    if np.linalg.norm(nb) < 1e-12:
        return None
    nb /= np.linalg.norm(nb)
    cen = (A[:, None] * (a + b + c) / 3.0).sum(axis=0) / A.sum()
    h0, s = np.einsum("ij,ij->i", n, cen - a), n @ nb
    need = eta * ell
    lo, hi = -max_height * ell, max_height * ell
    for h, si in zip(h0.tolist(), s.tolist()):
        if si > 1e-9:
            lo = max(lo, (need - h) / si)
        elif si < -1e-9:
            hi = min(hi, (h - need) / -si)
        elif h < need:
            return None
    if lo > hi:
        return None
    p = cen + lo * nb
    if len(bnd_pts):
        d = np.linalg.norm(bnd_pts - p, axis=1)
        if d.min() < 0.4 * ell:
            return None
        near = bnd_pts[d < 2.0 * ell]
        for i in range(len(tri)):          # boundary nodes inside a new element
            M = np.column_stack([b[i] - a[i], c[i] - a[i], p - a[i]])
            lam = np.linalg.solve(M, (near - a[i]).T).T
            if len(near) and ((lam > 1e-9).all(axis=1) & (lam.sum(axis=1) < 1 - 1e-9)).any():
                return None
    return p


def _append(P, T, tag, cells, keep, new_pts, new_tets, src_elems):
    """Append nodes and elements; each new element takes the tag and the
    cell data of a source element."""
    src = np.asarray(src_elems, dtype=np.int64)
    if len(new_pts):
        P = np.vstack([P, np.asarray(new_pts, dtype=float)])
    T = np.vstack([T, np.asarray(new_tets, dtype=np.int64).reshape(-1, 4)])
    tag = np.concatenate([tag, tag[src]])
    cells = {k: np.concatenate([v, v[src]]) for k, v in cells.items()}
    keep = np.concatenate([keep, np.ones(len(src), bool)])
    return P, T, tag, cells, keep


def fill_small_voids(P, T, tag, cells, keep, below, log=None):
    """Fill the cavities smaller than below [m^3] (an element missing from
    the source, say): one element where four triangles bound the void,
    otherwise a cone from the void's nodes' mean, if every new element is
    positive. Returns (P, T, tag, cells, keep, filled, left)."""
    log = log or (lambda *a: None)
    v = boundary_voids(P, T, keep)
    filled, left = 0, 0
    new_pts, new_tets, srcs = [], [], []
    n0 = len(P)
    for k, p in enumerate(v["cavities"], start=1):
        if -v["volume"][p] >= below:
            continue
        sel = np.flatnonzero(v["void"] == k)
        f = v["tri"][sel]
        nodes = np.unique(f)
        own = v["owner"][sel]
        if len(f) == 4 and len(nodes) == 4:
            t = nodes.copy()
            x = P[t]
            if np.dot(x[1] - x[0], np.cross(x[2] - x[0], x[3] - x[0])) < 0:
                t[[1, 2]] = t[[2, 1]]
            new_tets.append(t)
            srcs.append(own[0])
            filled += 1
            continue
        apex = P[nodes].mean(axis=0)
        a, b, c = P[f[:, 0]], P[f[:, 1]], P[f[:, 2]]
        if (np.einsum("ij,ij->i", np.cross(b - a, c - a), apex - a) <= 0).any():
            left += 1
            continue
        j = n0 + len(new_pts)
        new_pts.append(apex)
        for row, o in zip(f, own):
            new_tets.append([row[0], row[1], row[2], j])
            srcs.append(o)
        filled += 1
    if new_tets:
        P, T, tag, cells, keep = _append(P, T, tag, cells, keep, new_pts, new_tets, srcs)
    if filled or left:
        log(f"small voids (under {below * 1e9:g} mm^3): {filled} filled, {left} left")
    return P, T, tag, cells, keep, filled, left


def make_manifold(P, T, tag, cells, keep, max_iter=20, log=None):
    """Make the boundary of the kept elements manifold without joining two
    voids (the outside and a cavity, or two cavities). At each node where
    the boundary is not manifold:
    - where its fans of boundary triangles face two or more voids (a pinch:
      a wall that touches the outside and a cavity at the node, one element
      thick), the fans that face a cavity (all but the largest where none
      faces the outside) are covered by a cone of new elements into the
      cavity (_cone_apex), which thickens the wall there by a fraction of an
      element (the patches of neighboring nodes cone together);
    - where they face one void (two parts of the solid that touch at the
      node, its lobes), the lobes are dropped but the one that touches the
      most voids (then the largest), as long as each dropped lobe touches
      one void and the dropped elements, taken together, join no two voids.
    Repeated until no such node is left or nothing changes. Returns (P, T,
    tag, cells, keep, stats)."""
    log = log or (lambda *a: None)
    st = dict(rounds=0, dropped=0, cones=0, cone_elements=0, stuck=[])
    for it in range(max_iter):
        v = boundary_voids(P, T, keep)
        tri, owner, void = v["tri"], v["owner"], v["void"]
        bad = _nonmanifold(tri)
        if len(bad) == 0:
            st["stuck"] = []
            break
        st["rounds"] = it + 1
        fans = _node_fans(tri, bad)
        lobes = _node_lobes(T, keep, bad)
        A = 0.5 * np.linalg.norm(np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]]), axis=1)
        star = np.flatnonzero(keep & np.isin(T, bad).any(axis=1))
        ev = {}
        sel = np.flatnonzero(np.isin(owner, star))
        for e, d in zip(owner[sel].tolist(), void[sel].tolist()):
            ev.setdefault(e, set()).add(d)
        drop, cap, stuck = set(), {}, []
        for node in bad.tolist():
            F = fans[node]
            fvoid = [int(void[f[0]]) for f in F]
            if len(set(fvoid)) >= 2:
                cav = [j for j, d in enumerate(fvoid) if d > 0]
                if 0 not in fvoid:
                    cav.remove(max(cav, key=lambda j: A[F[j]].sum()))
                for j in cav:
                    cap.setdefault(fvoid[j], set()).update(F[j])
                continue
            L = lobes[node]
            lv = [set().union(*(ev.get(e, set()) for e in lob)) for lob in L]
            if len(L) < 2:
                (drop.update(L[0]) if len(lv[0]) <= 1 else stuck.append(node))
                continue
            k = max(range(len(L)), key=lambda j: (len(lv[j]), len(L[j])))
            for j, lob in enumerate(L):
                if j != k:
                    (drop.update(lob) if len(lv[j]) <= 1 else stuck.append(node))
        # dropped elements, taken together, must not join two voids
        ok = []
        for grp in _set_parts(T, drop):
            vs = set().union(*(ev.get(e, set()) for e in grp))
            if len(vs) <= 1:
                ok.extend(grp)
            else:
                stuck.extend(sorted(set(T[grp].ravel().tolist()) & set(bad.tolist())))
        n_cap = 0
        if ok:
            keep[np.asarray(ok)] = False
            st["dropped"] += len(ok)
        elif cap:
            bnd = np.unique(tri)
            new_pts, new_tets, srcs = [], [], []
            for d, ts in cap.items():
                ts = np.asarray(sorted(ts))
                part, n = surface_parts(tri[ts])
                for i in range(n):
                    pt = ts[part == i]
                    pnodes = np.unique(tri[pt])
                    others = P[np.setdiff1d(bnd, pnodes)]
                    apex = _cone_apex(P, tri[pt], others)
                    if apex is None:
                        stuck.extend(sorted(set(pnodes.tolist()) & set(bad.tolist())))
                        continue
                    j = len(P) + len(new_pts)
                    new_pts.append(apex)
                    for row, o in zip(tri[pt], owner[pt]):
                        new_tets.append([row[0], row[1], row[2], j])
                        srcs.append(o)
                    n_cap += 1
            if new_tets:
                P, T, tag, cells, keep = _append(P, T, tag, cells, keep, new_pts, new_tets, srcs)
                st["cones"] += n_cap
                st["cone_elements"] += len(new_tets)
        st["stuck"] = sorted(set(stuck))
        log(f"manifold {it}: {len(bad)} non-manifold nodes, {len(ok)} elements dropped, {n_cap} cones, "
            f"{len(st['stuck'])} nodes left as they are")
        if not ok and not n_cap:
            break
    return P, T, tag, cells, keep, st


def _largest_part(T, keep):
    """Keep only the largest face-connected part of the kept elements."""
    parts = _set_parts(T, np.flatnonzero(keep))
    if len(parts) > 1:
        big = max(parts, key=len)
        keep = np.zeros(len(T), bool)
        keep[big] = True
    return keep, len(parts) - 1


def clean_whole(mesh, strength=1, max_iter=20, log=None, gentle=True, fill_below=1e-7, chambers=(0, 1, 2, 3, 4)):
    """Prepare a tagged whole-heart mesh for MMG: make its outer boundary a
    closed manifold, then smooth the tags where they interleave. With
    gentle (the default) the cavities stay closed: voids under fill_below
    [m^3] are filled (fill_small_voids), the boundary is made manifold
    without joining two voids (make_manifold: cones where a wall pinches to
    a node between the outside and a cavity, lobes dropped where parts of
    the solid touch), islands go; without, the elements at non-manifold
    edges and nodes are dropped (clean_elements), which can open a cavity
    whose wall is one element thick there. Tag smoothing: an element whose
    own tag is on fewer than strength + 1 of its face neighbors takes the tag
    that most of them have (if at least 2 + strength do; repeated until
    nothing changes), which removes single elements and thin chains of one
    tag inside another, the cause of interfaces that are not manifold.
    Returns (mesh with the kept and new elements and the new tags, dropped,
    retagged); with gentle, mesh["clean"] holds what was done and the
    cavities (cavity_table) before and after."""
    log = log or (lambda *a: None)
    P = np.asarray(mesh["points"], dtype=float)
    T = np.asarray(mesh["tets"])[:, :4].astype(np.int64)
    tag = np.asarray(mesh["tags"]).astype(np.int64).copy()
    cells = {n: np.asarray(v) for n, v in mesh.get("cell", {}).items()}
    info = {}
    if gentle:
        if len(P) >= _KN:
            raise ValueError(f"{len(P)} nodes: at most {_KN} for the face keys")
        keep = np.ones(len(T), bool)
        info["cavities_src"] = cavity_table(P, T, tag, keep, chambers)
        P, T, tag, cells, keep, nfill, nleft = fill_small_voids(P, T, tag, cells, keep, fill_below, log)
        P, T, tag, cells, keep, st = make_manifold(P, T, tag, cells, keep, max_iter=max_iter, log=log)
        keep, islands = _largest_part(T, keep)
        dropped = int((~keep).sum())          # by make_manifold and as islands
        info.update(filled=nfill, voids_left=nleft, islands=islands, **st)
        info["stuck_nodes"], info["stuck"] = st["stuck"][:20], len(st["stuck"])
        T, tag = T[keep], tag[keep]
        cells = {n: v[keep] for n, v in cells.items()}
        info["cavities"] = cavity_table(P, T, tag, None, chambers)
        if islands:
            log(f"clean: dropped {islands} islands")
    else:
        keep, dropped = clean_elements(T, np.ones(len(T), bool), max_iter=max_iter, log=log)
        T = T[keep]
        tag = tag[keep]
        cells = {n: v[keep] for n, v in cells.items()}
    nb = _face_neighbors(T)
    changed = 0
    for it in range(max_iter):
        nt = np.where(nb >= 0, tag[np.maximum(nb, 0)], -10 ** 9)
        own = (nt == tag[:, None]).sum(axis=1)
        cand = np.flatnonzero(own <= strength)
        if len(cand) == 0:
            break
        sub = nt[cand]
        best = np.empty(len(cand), np.int64)
        cnt = np.zeros(len(cand), np.int64)
        for j in range(4):   # the most frequent neighbor tag (ties: first seen)
            c = (sub == sub[:, [j]]).sum(axis=1)
            better = (c > cnt) & (sub[:, j] > -10 ** 9)
            best[better], cnt[better] = sub[better, j], c[better]
        flip = cnt >= 2 + strength
        flip &= best != tag[cand]
        if not flip.any():
            break
        tag[cand[flip]] = best[flip]
        changed += int(flip.sum())
    if dropped or changed:
        log(f"clean: dropped {dropped} elements at non-manifold boundary edges and nodes, retagged {changed}")
    out = dict(mesh, points=P, tets=T, tags=tag)
    if "cell" in mesh:
        out["cell"] = cells
    if gentle:
        info["retagged"] = changed
        out["clean"] = info
    return out, dropped, changed


def remesh_whole(mesh, h, hausd=None, hgrad=1.3, hmin=None, order=1, log=None, verbose=False, optim=None):
    """Remesh a whole heart with MMG3D (mmgpy) at the uniform size h [m], with
    no cut: every element keeps its tag (four chambers, valve planes, vessel
    stubs: whatever the source labels) as MMG's reference, and the outer
    boundary and the surfaces between tags go in as referenced triangles
    (region_faces), so MMG adapts the elements while it keeps each surface
    and the curves where surfaces meet. hausd (default h/10) bounds the
    distance of a new surface from the old one; hmin (default none) bounds
    how far it may refine to do so. optim "optim" or "nosurf" adds a second
    MMG pass that only optimizes the new mesh at its own sizes (MMG's -optim,
    with -nosurf leaving the surfaces as they are), for slivers; it is kept
    if it succeeds. Returns dict(points [m], tets (E,4), or (E,10)
    straight-sided for order 2, tags (E,), tri (F,3), tri_ref (F,) as in
    region_faces, quality (E,) MMG's measure, 1 for the regular tetrahedron,
    stats, quality_first (the first pass's quality summary when optim), t
    [s])."""
    import time
    from mmgpy import MmgMesh3D
    log = log or (lambda *a: None)
    t0 = time.time()
    s = 1e3                                    # MMG in mm: sizes and hausd
    T = np.asarray(mesh["tets"])[:, :4]
    tag = np.asarray(mesh["tags"]).astype(np.int64)
    used = np.unique(T)
    rmp = -np.ones(len(mesh["points"]), np.int64)
    rmp[used] = np.arange(len(used))
    V = np.ascontiguousarray(mesh["points"][used] * s, dtype=np.float64)
    K = rmp[T]
    x = V[K]
    neg = np.einsum("ij,ij->i", x[:, 1] - x[:, 0], np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 0])) < 0.0
    del x
    K[neg] = K[neg][:, [0, 2, 1, 3]]
    tri, ref, _ = region_faces(K, tag)
    log(f"mmg input: {len(K)} elements ({int(neg.sum())} reoriented), {len(V)} nodes, tags "
        f"{dict(zip(*[v.tolist() for v in np.unique(tag, return_counts=True)]))}, {int((ref == 0).sum())} outer and "
        f"{int((ref > 0).sum())} interface triangles")

    def load(V, K, kref, F, fref):
        mm = MmgMesh3D()
        mm.set_mesh_size(vertices=len(V), tetrahedra=len(K), triangles=len(F))
        mm.set_vertices(np.ascontiguousarray(V, dtype=np.float64))
        mm.set_tetrahedra(np.ascontiguousarray(K, dtype=np.int32), np.ascontiguousarray(kref, dtype=np.int32))
        mm.set_triangles(np.ascontiguousarray(F, dtype=np.int32), np.ascontiguousarray(fref, dtype=np.int32))
        return mm

    def read(mm):
        X = np.asarray(mm.get_vertices(), dtype=float)
        Tn, tref = (np.asarray(v) for v in mm.get_tetrahedra_with_refs())
        Fm, fref = (np.asarray(v) for v in mm.get_triangles_with_refs())
        q = np.asarray(mm.get_element_qualities(), dtype=float)
        return X, Tn[:, :4].astype(np.int64), tref.astype(np.int64), Fm[:, :3].astype(np.int64), fref.astype(np.int64), q

    def qsum(q):
        return dict(min=float(q.min()), p01=float(np.quantile(q, 0.01)), mean=float(q.mean()),
                    below_0_1=int((q < 0.1).sum()), below_0_01=int((q < 0.01).sum()))
    mm = load(V, K, tag + 1, tri, ref)                                      # MMG references > 0
    hd = float((0.1 * h if hausd is None else hausd) * s)
    opts = dict(hsiz=float(h * s), hausd=hd, hgrad=float(hgrad), verbose=3 if verbose else -1)
    if hmin is not None:
        opts["hmin"] = float(hmin * s)
    stats = mm.remesh(**opts)
    X, Tn, tref, Fm, fref, q = read(mm)
    log(f"mmg: {len(Tn)} elements, {len(X)} nodes, {len(Fm)} triangles, quality min {q.min():.3f} "
        f"mean {q.mean():.3f}, {int((q < 0.1).sum())} below 0.1, {time.time() - t0:.1f} s")
    first = None
    if optim:
        first = qsum(q)
        o2 = dict(optim=1, hausd=hd, hgrad=float(hgrad), verbose=3 if verbose else -1)
        if optim == "nosurf":
            o2["nosurf"] = 1
        try:
            m2 = load(X, Tn, tref, Fm, fref)
            stats2 = m2.remesh(**o2)
            X, Tn, tref, Fm, fref, q = read(m2)
            stats = dict(stats, optim=stats2)
            log(f"mmg {optim}: {len(Tn)} elements, quality min {q.min():.3f} mean {q.mean():.3f}, "
                f"{int((q < 0.1).sum())} below 0.1, {time.time() - t0:.1f} s")
        except RuntimeError as e:
            log(f"mmg {optim} pass failed, first pass kept: {e}")
    X = X / s
    out = dict(points=X, tets=Tn, tags=tref - 1, tri=Fm, tri_ref=fref, quality=q, stats=stats, order=1,
               quality_first=first)
    if order == 2:
        out["points"], out["tets"] = straight_tet10(X, Tn)
        out["order"] = 2
    out["t"] = time.time() - t0
    return out


def cavities_match(before, after, min_mL=1.0, rtol=0.05):
    """Whether remeshing kept the cavities (cavity_table rows) of at least
    min_mL: as many, paired by chamber and then by size, each pair of the
    same chamber with volumes within rtol. Returns (ok, text)."""
    key = lambda r: (str(r["chamber"]), -r["volume_mL"])   # noqa: E731
    b = sorted((r for r in before if r["volume_mL"] >= min_mL), key=key)
    a = sorted((r for r in after if r["volume_mL"] >= min_mL), key=key)
    fmt = lambda rows: ", ".join(f"{r['chamber']}: {r['volume_mL']:.2f}" for r in rows)   # noqa: E731
    txt = f"{len(b)} cavities before ({fmt(b)} mL), {len(a)} after ({fmt(a)} mL)"
    ok = len(a) == len(b) and all(x["chamber"] == y["chamber"] and abs(y["volume_mL"] / x["volume_mL"] - 1.0) <= rtol
                                  for x, y in zip(b, a))
    return ok, txt


def _tet_volumes(P, T):
    x = P[T[:, :4]]
    return np.einsum("ij,ij->i", x[:, 1] - x[:, 0], np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 0])) / 6.0


def _surface_samples(P, tri):
    """Corners, mid-edges and centroids of triangles: points on the surface
    about a third of an edge apart."""
    a, b, c = P[tri[:, 0]], P[tri[:, 1]], P[tri[:, 2]]
    return np.unique(np.concatenate([P[np.unique(tri)], (a + b) / 2, (b + c) / 2, (a + c) / 2, (a + b + c) / 3]),
                     axis=0)


def _components_of(T, mask):
    """Number of face-connected components of the elements in mask."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return 0
    sub = np.asarray(T)[idx][:, :4]
    lf = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]])
    key = _keys(np.sort(np.concatenate([sub[:, f] for f in lf]), axis=1), int(sub.max()) + 1)
    owner = np.tile(np.arange(len(sub)), 4)
    o = np.argsort(key, kind="stable")
    key, owner = key[o], owner[o]
    same = np.flatnonzero(key[1:] == key[:-1])
    g = sp.coo_matrix((np.ones(len(same)), (owner[same], owner[same + 1])), shape=(len(sub), len(sub)))
    return int(connected_components(g, directed=False)[0])


def whole_metrics(src, new, h):
    """How a whole-heart remesh (remesh_whole) compares with its source:
    element quality and edge lengths of the new mesh; per tag the elements,
    volumes, a wall thickness estimate (2 V / A, A the area of the tag's
    whole boundary, which for a thin wall counts both sides), elements across
    that thickness, the share of the tag's nodes inside its region (0 for a
    wall one element thick) and face-connected components; the distance
    between the old and new surfaces (outer boundary and interfaces) both
    ways; inverted elements. Lengths in mm, volumes in mL."""
    from scipy.spatial import cKDTree
    P0, T0, g0 = src["points"], np.asarray(src["tets"])[:, :4], np.asarray(src["tags"]).astype(np.int64)
    P1, T1, g1 = new["points"], np.asarray(new["tets"])[:, :4], np.asarray(new["tags"]).astype(np.int64)
    v0, v1 = np.abs(_tet_volumes(P0, T0)), _tet_volumes(P1, T1)
    q = np.asarray(new["quality"])
    pairs = ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))
    e = np.unique(_keys(np.sort(np.concatenate([T1[:, list(p)] for p in pairs]), axis=1), len(P1)))
    ea, eb = e // len(P1), e % len(P1)
    L = np.linalg.norm(P1[ea] - P1[eb], axis=1) * 1e3
    tri0, ref0, own0 = region_faces(T0, g0)
    tri1, ref1, own1 = region_faces(T1, g1)

    def areas(P, tri):
        return 0.5 * np.linalg.norm(np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]]), axis=1)
    a1 = areas(P1, tri1)
    bnd_nodes = {}
    for t in np.unique(g1):
        # the tag's boundary: its outer faces and every interface it shares
        a, b = ref1 // 1000 - 1, ref1 % 1000 - 1
        mine = ((ref1 == 0) & (own1 == t)) | ((ref1 > 0) & ((a == t) | (b == t)))
        bnd_nodes[int(t)] = (mine, np.unique(tri1[mine]))
    per_tag = {}
    hmean = float(np.median(L))
    for t in np.unique(np.concatenate([g0, g1])):
        m0, m1 = g0 == t, g1 == t
        rec = dict(n_src=int(m0.sum()), n_new=int(m1.sum()), vol_src_mL=float(v0[m0].sum() * 1e6),
                   vol_new_mL=float(v1[m1].sum() * 1e6))
        if m1.any():
            mine, bn = bnd_nodes[int(t)]
            nodes = np.unique(T1[m1])
            A = float(a1[mine].sum())
            thick = 2.0 * v1[m1].sum() / A * 1e3 if A > 0 else float("nan")
            rec.update(thickness_mm=thick, across=thick / hmean, interior_node_share=float(1.0 - np.isin(nodes, bn).mean()),
                       quality_min=float(q[m1].min()), quality_p01=float(np.quantile(q[m1], 0.01)),
                       components=_components_of(T1, m1))
        per_tag[int(t)] = rec
    s0, s1 = _surface_samples(P0, tri0), _surface_samples(P1, tri1)
    d10 = cKDTree(s0).query(P1[np.unique(tri1)])[0] * 1e3
    d01 = cKDTree(s1).query(P0[np.unique(tri0)])[0] * 1e3
    return dict(h_mm=h * 1e3, n_tets=int(len(T1)), n_nodes_p1=int(len(np.unique(T1))), n_edges=int(len(e)),
                n_nodes_p2=int(len(np.unique(T1)) + len(e)),
                quality=dict(min=float(q.min()), p01=float(np.quantile(q, 0.01)), p05=float(np.quantile(q, 0.05)),
                             mean=float(q.mean()), below_0_1=float((q < 0.1).mean()), below_0_2=float((q < 0.2).mean())),
                edge_mm=dict(p05=float(np.quantile(L, 0.05)), median=hmean, p95=float(np.quantile(L, 0.95)),
                             min=float(L.min()), max=float(L.max())),
                inverted=int((v1 <= 0).sum()), components=_components_of(T1, np.ones(len(T1), bool)),
                volume_ratio=float(v1.sum() / v0.sum()),
                surface_mm=dict(new_to_old_p95=float(np.quantile(d10, 0.95)), new_to_old_max=float(d10.max()),
                                old_to_new_p95=float(np.quantile(d01, 0.95)), old_to_new_max=float(d01.max())),
                interfaces_src=int((ref0 > 0).sum()), interfaces_new=int((ref1 > 0).sum()),
                interface_pairs_src=sorted({int(r) for r in np.unique(ref0[ref0 > 0])}),
                interface_pairs_new=sorted({int(r) for r in np.unique(ref1[ref1 > 0])}),
                tags=per_tag)


def remesh(surface, mesh, h, order=2, angle=40.0, lv_tags=(1,), coarsen=0.5, log=None, verbose=False,
           method="patches", hausd=None):
    """Remesh the ventricles inside their boundary, as straight-sided
    quadratic tetrahedra of size h for order 2. method "patches" (default):
    gmsh remeshes the boundary cut into disk-shaped patches
    (remesh_patches); "mmg": MMG3D adapts the cut-out elements (remesh_mmg,
    needs mmgpy). The other gmsh methods coarsen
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
    if method == "patches":
        return remesh_patches(surface, mesh, h, order=order, log=log, verbose=verbose)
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


def rule_fibers(mesh, alpha_endo=60.0, alpha_epi=-60.0, axis=None):
    """Helical fibers per element by the rule of the idealized meshes: the
    transmural direction e_t from the nearest point of the inner surface
    (LV endocardium for the LV wall and septum, RV endocardium for the RV
    free wall) to the nearest point of the outer surface (epicardium, or the
    RV endocardium across the septum), the transmural coordinate t =
    d_in / (d_in + d_out), e_l the long axis (long_axis, or axis if given)
    made orthogonal to e_t, e_c = e_l x e_t; f = cos(a) e_c + sin(a) e_l with
    a linear in t, sheet e_t."""
    P = mesh["points"]
    F = {n: c[:, :3] for n, (c, _) in mesh["faces"].items()}
    x = P[mesh["cells"][:, :4]].mean(axis=1)
    ax = long_axis(mesh)[0] if axis is None else np.asarray(axis, float) / np.linalg.norm(axis)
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
                long_axis_length=float(np.dot(cb - apex, ax)),
                **base_dead_areas(P, mesh["faces"], region, sw))


# --- pipeline -------------------------------------------------------------------

def prepare(src, h, lv_tags=(1,), rv_tags=(2,), tag_name=None, scale=None, base_mask=None,
            alpha=(60.0, -60.0), order=2, log=None, method="patches", base_tags=None, lv_neighbor_tag=None,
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
