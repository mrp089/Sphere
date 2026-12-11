"""Post-processing of the 3D results: cavity volume by the divergence theorem."""
import glob
import os
import numpy as np
from svmp_io import read_vtu_arrays

# 6-point quadrature on the reference triangle (degree 4)
_A, _B = 0.445948490915965, 0.091576213509771
_W1, _W2 = 0.223381589678011 / 2, 0.109951743655322 / 2
TRI_QP = np.array([[_A, _A], [1 - 2 * _A, _A], [_A, 1 - 2 * _A],
                   [_B, _B], [1 - 2 * _B, _B], [_B, 1 - 2 * _B]])
TRI_QW = np.array([_W1] * 3 + [_W2] * 3)


def _tri6(xi, eta):
    z = 1.0 - xi - eta
    N = np.array([z * (2 * z - 1), xi * (2 * xi - 1), eta * (2 * eta - 1),
                  4 * z * xi, 4 * xi * eta, 4 * eta * z])
    dxi = np.array([1 - 4 * z, 4 * xi - 1, 0, 4 * (z - xi), 4 * eta, -4 * eta])
    deta = np.array([1 - 4 * z, 0, 4 * eta - 1, -4 * xi, 4 * xi, 4 * (z - eta)])
    return N, dxi, deta


def surface_flux_volume(x, tri6):
    """(1/3) int x.n dA over a TRI6 surface (n by the node order)."""
    V = 0.0
    for (xi, eta), w in zip(TRI_QP, TRI_QW):
        N, dxi, deta = _tri6(xi, eta)
        X = np.einsum("a,fai->fi", N, x[tri6])
        t1 = np.einsum("a,fai->fi", dxi, x[tri6])
        t2 = np.einsum("a,fai->fi", deta, x[tri6])
        V += w * np.einsum("fi,fi->f", X, np.cross(t1, t2)).sum() / 3.0
    return V


def result_files(case_dir):
    files = glob.glob(os.path.join(case_dir, "results", "result_*.vtu"))
    return sorted(files, key=lambda p: int(os.path.basename(p).split("_")[1].split(".")[0]))


def read_face_conn(case_dir, face_path):
    """Face connectivity in global (0-based) node ids."""
    from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader, vtkXMLPolyDataReader
    from vtkmodules.util.numpy_support import vtk_to_numpy
    p = os.path.join(case_dir, "mesh", face_path)
    r = vtkXMLUnstructuredGridReader() if p.endswith(".vtu") else vtkXMLPolyDataReader()
    r.SetFileName(p)
    r.Update()
    g = r.GetOutput()
    gid = vtk_to_numpy(g.GetPointData().GetArray("GlobalNodeID")) - 1
    if p.endswith(".vtu"):
        conn = vtk_to_numpy(g.GetCells().GetConnectivityArray())
        n = 6 if g.GetCellType(0) == 22 else 3
    else:
        conn = vtk_to_numpy(g.GetPolys().GetConnectivityArray())
        n = 3
    return gid[conn.reshape(-1, n)]


def base_motion(case_dir, result):
    """Motion of the base of a biventricular run at one result file: the long
    axis a runs from the apex (the epicardial node farthest from the centroid of
    the base nodes) to that centroid. Returns base_dz, the mean displacement of
    the base nodes along a; base_dperp, the length of their mean displacement
    across a; apex_dz, that of the apex along a [m]; L_ratio, the apex-to-base
    distance along a deformed over undeformed; and of the rotation that best maps
    the base nodes onto their new positions (Kabsch), its components across a
    (base_tilt_deg, a tilt of the base) and along a (base_spin_deg, a turn about
    the long axis), in degrees, which include any uneven deformation of the base;
    axis_tilt_deg, the angle between the apex-to-base line before and after.
    None where not finite."""
    base = np.unique(read_face_conn(case_dir, "mesh-surfaces/base.vtu"))
    epi = np.unique(read_face_conn(case_dir, "mesh-surfaces/epi.vtu"))
    d = read_vtu_arrays(result, ("Displacement",))
    X, u = d["points"], d["Displacement"]
    if not np.all(np.isfinite(u[base])):
        return None
    cb = X[base].mean(axis=0)
    apex = epi[np.argmax(np.linalg.norm(X[epi] - cb, axis=1))]
    a = (cb - X[apex]) / np.linalg.norm(cb - X[apex])
    Y = X[base] + u[base]
    ub = u[base].mean(axis=0)
    P0, P1 = X[base] - cb, Y - Y.mean(axis=0)
    U, _, Vt = np.linalg.svd(P1.T @ P0)
    R = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    angle = np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    axis = w / np.linalg.norm(w) if np.linalg.norm(w) > 0 else a
    L0 = (cb - X[apex]) @ a
    L1 = (Y.mean(axis=0) - X[apex] - u[apex]) @ a
    return dict(base_dz=float(ub @ a), base_dperp=float(np.linalg.norm(ub - (ub @ a) * a)),
                apex_dz=float(u[apex] @ a), L_ratio=float(L1 / L0),
                base_tilt_deg=float(np.degrees(angle) * np.linalg.norm(np.cross(axis, a))),
                base_spin_deg=float(np.degrees(angle) * (axis @ a)),
                axis_tilt_deg=float(np.degrees(np.arccos(np.clip(
                    (Y.mean(axis=0) - X[apex] - u[apex]) @ a / np.linalg.norm(Y.mean(axis=0) - X[apex] - u[apex]),
                    -1.0, 1.0)))))


def surface_snapshot(case_dir, files, steps, faces=("epi", "lv_endo", "rv_endo", "base")):
    """Data for pictures of a deformed biventricular run: the corner triangles
    of the named faces (tri_<face>, indices into points), the reference
    position of their nodes (points), the displacement of those nodes at the
    given result steps (disp[i] at steps[i], 1-based), and the stiffness of
    every per-node Robin map written by the case (k_<name> from
    mesh/<name>_robin.vtp, NaN off that face), all float32."""
    from vtkmodules.vtkIOXML import vtkXMLPolyDataReader
    from vtkmodules.util.numpy_support import vtk_to_numpy
    tris = {f: read_face_conn(case_dir, f"mesh-surfaces/{f}.vtu")[:, :3] for f in faces
            if os.path.exists(os.path.join(case_dir, "mesh", "mesh-surfaces", f + ".vtu"))}
    nodes = np.unique(np.concatenate([t.ravel() for t in tris.values()]))
    local = np.full(int(nodes.max()) + 1, -1, np.int64)
    local[nodes] = np.arange(len(nodes))
    out = {"steps": np.asarray(steps, np.int32)}
    disp = []
    for s in steps:
        d = read_vtu_arrays(files[s - 1], ("Displacement",))
        out.setdefault("points", d["points"][nodes].astype(np.float32))
        disp.append(d["Displacement"][nodes])
    out["disp"] = np.asarray(disp, np.float32)
    for f, t in tris.items():
        out["tri_" + f] = local[t].astype(np.int32)
    for p in sorted(glob.glob(os.path.join(case_dir, "mesh", "*_robin.vtp"))):
        r = vtkXMLPolyDataReader()
        r.SetFileName(p)
        r.Update()
        pd = r.GetOutput().GetPointData()
        gid = vtk_to_numpy(pd.GetArray("GlobalNodeID")).astype(np.int64) - 1
        ks = vtk_to_numpy(pd.GetArray("Stiffness"))
        k = np.full(len(nodes), np.nan, np.float32)
        on = (gid < len(local)) & (local[np.minimum(gid, len(local) - 1)] >= 0)
        k[local[gid[on]]] = ks[on]
        out["k_" + os.path.basename(p)[:-len("_robin.vtp")]] = k
    return out


def corner_volume_ratio(X0, x, cells):
    """Deformed over reference volume of each element's corner tetrahedron (the
    first four nodes): the Jacobian determinant of its linear sub-element."""
    t = np.asarray(cells)[:, :4]

    def vol(P):
        a, b, c = (P[t[:, i]] - P[t[:, 0]] for i in (1, 2, 3))
        return np.einsum("ij,ij->i", a, np.cross(b, c))

    return vol(x) / vol(X0)


def whole_state_report(files, cells, domain, names, good, bad=None, top=0.01):
    """Where a whole-heart run deforms at load step good (1-based result step)
    and, given the first failed step bad, what that step changed. Per tissue
    (names[domain - 1]): the smallest and the 1st-percentile corner volume ratio
    J of its elements and how many have J below 0.2 or not above 0; the largest
    displacement [mm] with its tissue and reference position [mm]. For bad: the
    same at that step, the largest change of position between good and bad with
    its tissue and place, and the share of each tissue among the top fraction of
    the nodes that moved most (where the failing step went)."""
    cells = np.asarray(cells)
    domain = np.asarray(domain).astype(int)
    node_dom = np.zeros(int(cells.max()) + 1, int)
    node_dom[cells.ravel()] = np.repeat(domain, cells.shape[1])

    def tissue(i):
        return names[int(node_dom[i]) - 1]

    def state(step):
        d = read_vtu_arrays(files[step - 1], ("Displacement",))
        return d["points"], d["Displacement"]

    def at(X, u, step):
        rep = dict(step=int(step))
        if not np.all(np.isfinite(u)):
            rep["nonfinite_nodes"] = int(np.sum(~np.isfinite(u).all(axis=1)))
            return rep
        J = corner_volume_ratio(X, X + u, cells)
        per = {}
        for d in np.unique(domain):
            j = J[domain == d]
            per[names[d - 1]] = dict(J_min=float(j.min()), J_p01=float(np.percentile(j, 1)),
                                     n_J_below_0_2=int(np.sum(j < 0.2)), n_J_not_positive=int(np.sum(j <= 0)))
        m = np.linalg.norm(u, axis=1)
        i = int(np.argmax(m))
        rep.update(tissues=per, u_max_mm=float(m[i] * 1e3), u_max_tissue=tissue(i),
                   u_max_at_mm=[round(float(v) * 1e3, 1) for v in X[i]])
        return rep

    X, ug = state(good)
    out = dict(good=at(X, ug, good))
    if bad is not None and bad <= len(files):
        _, ub = state(bad)
        out["bad"] = at(X, ub, bad)
        if np.all(np.isfinite(ub)):
            dm = np.linalg.norm(ub - ug, axis=1)
            i = int(np.argmax(dm))
            k = max(1, int(top * len(dm)))
            idx = np.argsort(dm)[-k:]
            share = np.bincount(node_dom[idx], minlength=len(names) + 1)[1:] / k
            out["change"] = dict(du_max_mm=float(dm[i] * 1e3), du_max_tissue=tissue(i),
                                 du_max_at_mm=[round(float(v) * 1e3, 1) for v in X[i]],
                                 du_median_mm=float(np.median(dm) * 1e3),
                                 top_share={names[j]: round(float(s), 3) for j, s in enumerate(share) if s > 0},
                                 top_center_mm=[round(float(v) * 1e3, 1) for v in X[idx].mean(axis=0)])
    return out


def cavity_volumes(case_dir, endo_path, factor=1.0, origin=(0.0, 0.0, 0.0)):
    """Cavity volume of every result step (x factor for symmetry sectors).

    The flux integral runs over the endocardium only: the faces that close
    the cavity must contain the origin (symmetry planes through it, or a base
    plane that stays planar and contains it), where x.n = 0."""
    tri = read_face_conn(case_dir, endo_path)
    origin = np.asarray(origin, float)
    vols = []
    for f in result_files(case_dir):
        d = read_vtu_arrays(f, ("Displacement",))
        x = d["points"] + d["Displacement"] - origin
        if tri.shape[1] == 6:
            v = surface_flux_volume(x, tri)
        else:
            a, b, c = x[tri[:, 0]], x[tri[:, 1]], x[tri[:, 2]]
            v = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0
        vols.append(abs(v) * factor)
    X0 = read_vtu_arrays(result_files(case_dir)[0], ())["points"] - origin
    if tri.shape[1] == 6:
        v0 = abs(surface_flux_volume(X0, tri)) * factor
    else:
        a, b, c = X0[tri[:, 0]], X0[tri[:, 1]], X0[tri[:, 2]]
        v0 = abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0) * factor
    return v0, np.array(vols)


def _flux(x, tri):
    """(1/3) int x.n dA over a TRI3 or TRI6 surface (n by the node order)."""
    if tri.shape[1] == 6:
        return surface_flux_volume(x, tri)
    a, b, c = x[tri[:, 0]], x[tri[:, 1]], x[tri[:, 2]]
    return np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0


def boundary_loops(tri):
    """Boundary edges of an oriented TRI3/TRI6 surface, directed as in their
    triangle and grouped into loops: list of (E, 3) arrays (start corner, end
    corner, mid-edge node or -1)."""
    tri = np.asarray(tri)
    mid = (tri[:, 3:6] if tri.shape[1] == 6 else np.full((len(tri), 3), -1))
    e = np.concatenate([np.stack([tri[:, i], tri[:, (i + 1) % 3], mid[:, i]], 1) for i in range(3)])
    key = np.sort(e[:, :2], axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    b = e[cnt[inv.ravel()] == 1]
    if len(b) == 0:
        return []
    nodes, local = np.unique(b[:, :2], return_inverse=True)
    local = local.reshape(-1, 2)
    parent = np.arange(len(nodes))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in local:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
    root = np.array([find(i) for i in local[:, 0]])
    return [b[root == r] for r in np.unique(root)]


def loop_fan_area(x, tri, loops=None):
    """Area of the openings of an open surface, e.g. a cavity's openings in
    the base: for each boundary loop the norm of its vector area
    (1/2) sum (x_i - c) x (x_{i+1} - c), a mid-edge node splitting its edge,
    which is the area of the polygon for a plane loop of any shape (a
    crescent too, where unsigned fan areas would count the outside) and the
    projected area of a slightly warped one."""
    if loops is None:
        loops = boundary_loops(tri)
    A = 0.0
    for L in loops:
        c = x[np.unique(L[:, :2])].mean(axis=0)
        a, b, m = L[:, 0], L[:, 1], L[:, 2]
        segs = [(a[m < 0], b[m < 0]), (a[m >= 0], m[m >= 0]), (m[m >= 0], b[m >= 0])]
        va = np.zeros(3)
        for s, e in segs:
            if len(s):
                va += 0.5 * np.cross(x[s] - c, x[e] - c).sum(axis=0)
        A += np.linalg.norm(va)
    return float(A)


def capped_volume(x, tri, loops=None):
    """Volume enclosed by an oriented open surface and a fan over each of its
    boundary loops (from the loop centroid; a mid-edge node splits its edge):
    positive when the triangles face out of the enclosed region, so the
    cavity volume is minus this for an endocardium oriented out of the
    myocardium. Closed surfaces need no loops."""
    if loops is None:
        loops = boundary_loops(tri)
    o = np.mean([x[np.unique(L[:, :2])].mean(axis=0) for L in loops], axis=0) if loops else np.zeros(3)
    xs = x - o
    V = _flux(xs, tri)
    for L in loops:
        c = xs[np.unique(L[:, :2])].mean(axis=0)
        a, b, m = L[:, 0], L[:, 1], L[:, 2]
        lin = m < 0
        if lin.any():  # cap triangle (b, a, c)
            V += np.einsum("ij,ij->i", xs[b[lin]], np.cross(xs[a[lin]], c)).sum() / 6.0
        q = ~lin
        if q.any():    # (b, m, c) and (m, a, c)
            V += np.einsum("ij,ij->i", xs[b[q]], np.cross(xs[m[q]], c)).sum() / 6.0
            V += np.einsum("ij,ij->i", xs[m[q]], np.cross(xs[a[q]], c)).sum() / 6.0
    return V


def capped_volumes(case_dir, face_paths):
    """Volume enclosed by the union of the given faces (closed by fans over
    its boundary loops) at the reference configuration and every result
    step: (V0, V (steps,)). Signs as in capped_volume."""
    tri = np.vstack([read_face_conn(case_dir, p) for p in face_paths])
    loops = boundary_loops(tri)
    X0 = read_vtu_arrays(result_files(case_dir)[0], ())["points"]
    v0 = capped_volume(X0, tri, loops)
    vols = []
    for f in result_files(case_dir):
        d = read_vtu_arrays(f, ("Displacement",))
        vols.append(capped_volume(d["points"] + d["Displacement"], tri, loops))
    return v0, np.array(vols)


def applied_values(dat_path, times, ramp):
    """Values of a temporal values file at the given times, as svMultiPhysics
    evaluates them (FourierInterpolation, ac0769c): the linear trend between the
    first and last points plus, unless ramp, Fourier modes of the detrended
    piecewise-linear data, with the time clamped to the data (ramp) or wrapped
    periodically (no ramp)."""
    with open(dat_path) as f:
        n_pts, n_modes = (int(v) for v in f.readline().split())
        data = np.array([[float(v) for v in line.split()] for line in f if line.strip()])
    t, v = data[:n_pts, 0], data[:n_pts, 1]
    t0, T = t[0], t[-1] - t[0]
    v0, slope = v[0], (v[-1] - v[0]) / T
    ts = t - t0
    vs = v - (v0 + slope * ts)
    M = 1 if ramp else n_modes
    re, im = np.zeros(M), np.zeros(M)
    for n in range(M):
        if n == 0:
            re[0] = np.sum(0.5 * np.diff(ts) * (vs[1:] + vs[:-1])) / T
        else:
            ko, kn = 2.0 * np.pi * n * ts[:-1] / T, 2.0 * np.pi * n * ts[1:] / T
            sl = np.diff(vs) / np.diff(ts)
            re[n] = 0.5 * T * np.sum(sl * (np.cos(kn) - np.cos(ko))) / (np.pi ** 2 * n * n)
            im[n] = -0.5 * T * np.sum(sl * (np.sin(kn) - np.sin(ko))) / (np.pi ** 2 * n * n)
    tt = np.asarray(times, float) - t0
    tt = np.clip(tt, 0.0, T) if ramp else np.fmod(tt, T)
    out = v0 + slope * tt
    if not ramp:
        for n in range(M):
            K = 2.0 * np.pi * n / T * tt
            out = out + re[n] * np.cos(K) - im[n] * np.sin(K)
    return out
