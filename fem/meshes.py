"""Quadratic tetrahedral meshes of the idealized chambers with gmsh.

Every mesh is returned as a dict with points (N,3), cells (E,10) in VTK node
order, order = 2 and faces {name: (conn (F,6), parent element index (F,))}.
"""
import numpy as np


def _gmsh_to_mesh(gmsh, face_groups, order=2):
    """Collect TET10/TET4 cells and TRI6/TRI3 faces of the named physical groups."""
    tags, coords, _ = gmsh.model.mesh.getNodes()
    perm = np.argsort(tags)
    tags = tags[perm]
    pts = coords.reshape(-1, 3)[perm]
    index = {int(t): i for i, t in enumerate(tags)}
    # TET10 (gmsh type 11): gmsh and VTK share the corner order; the mid-edge
    # nodes are (0-1, 1-2, 2-0, 0-3, 2-3, 1-3) in gmsh and (0-1, 1-2, 0-2, 0-3,
    # 1-3, 2-3) in VTK
    etypes, _, enodes = gmsh.model.mesh.getElements(3)
    if order == 2:
        k = list(etypes).index(11)
        tet = np.vectorize(index.get)(enodes[k].reshape(-1, 10).astype(int))
        tet = tet[:, [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]]
    else:
        k = list(etypes).index(4)
        tet = np.vectorize(index.get)(enodes[k].reshape(-1, 4).astype(int))
    # face lookup: sorted corner triple -> (element, local face)
    lookup = {}
    for e, c in enumerate(tet[:, :4]):
        for f in ((0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3)):
            lookup[tuple(sorted(c[list(f)]))] = e
    faces = {}
    for name, ptag in face_groups.items():
        conn = []
        for ent in gmsh.model.getEntitiesForPhysicalGroup(2, ptag):
            ft, _, fn = gmsh.model.mesh.getElements(2, ent)
            nf = 6 if order == 2 else 3
            k = list(ft).index(9 if order == 2 else 2)  # TRI6: corners, then (0-1, 1-2, 2-0) as VTK
            conn.append(np.vectorize(index.get)(fn[k].reshape(-1, nf).astype(int)))
        conn = np.vstack(conn)
        parent = np.array([lookup[tuple(sorted(c[:3]))] for c in conn])
        faces[name] = (conn, parent)
    # drop nodes that belong to no element (e.g. geometry points)
    used = np.unique(tet)
    if len(used) < len(pts):
        remap = -np.ones(len(pts), int)
        remap[used] = np.arange(len(used))
        pts, tet = pts[used], remap[tet]
        faces = {n: (remap[c], p) for n, (c, p) in faces.items()}
    return dict(points=pts, cells=tet, order=order, faces=faces)


def sphere_octant(Ri, Re, h, order=2):
    """Octant of a spherical shell, x, y, z >= 0; faces endo, epi, x0, y0, z0."""
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("sphere")
    occ = gmsh.model.occ
    outer = occ.addSphere(0, 0, 0, Re)
    inner = occ.addSphere(0, 0, 0, Ri)
    shell, _ = occ.cut([(3, outer)], [(3, inner)])
    box = occ.addBox(0, 0, 0, 2 * Re, 2 * Re, 2 * Re)
    vol, _ = occ.intersect(shell, [(3, box)])
    occ.synchronize()
    # planar faces by their center; of the two spherical patches the
    # endocardium has the smaller area (the center of mass of a patch lies
    # inside its sphere, so a radius threshold fails for thin walls)
    groups = {"endo": [], "epi": [], "x0": [], "y0": [], "z0": []}
    curved = []
    for dim, tag in gmsh.model.getBoundary(vol, oriented=False):
        c = gmsh.model.occ.getCenterOfMass(dim, tag)
        if abs(c[0]) < 1e-9 * Re:
            groups["x0"].append(tag)
        elif abs(c[1]) < 1e-9 * Re:
            groups["y0"].append(tag)
        elif abs(c[2]) < 1e-9 * Re:
            groups["z0"].append(tag)
        else:
            curved.append((occ.getMass(dim, tag), tag))
    assert len(curved) == 2, curved
    curved.sort()
    groups["endo"].append(curved[0][1])
    groups["epi"].append(curved[1][1])
    ptags = {n: gmsh.model.addPhysicalGroup(2, t) for n, t in groups.items()}
    gmsh.model.addPhysicalGroup(3, [t for _, t in vol])
    gmsh.option.setNumber("Mesh.MeshSizeMin", h)
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.model.mesh.generate(3)
    if order == 2:
        gmsh.option.setNumber("Mesh.SecondOrderLinear", 0)  # curved mid-edge nodes
        gmsh.model.mesh.setOrder(2)
    mesh = _gmsh_to_mesh(gmsh, ptags, order)
    gmsh.finalize()
    return mesh


def lv_ellipsoid(rs_i, rl_i, rs_o, rl_o, z_b, h, order=2):
    """Truncated ellipsoidal left ventricle (the geometry family of Land et al.
    2015): endocardium x^2/rs_i^2 + y^2/rs_i^2 + z^2/rl_i^2 = 1, epicardium
    likewise with (rs_o, rl_o), cut by the base plane z = z_b. Faces endo,
    epi, base."""
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("lv")
    occ = gmsh.model.occ
    outer = occ.addSphere(0, 0, 0, 1.0)
    occ.dilate([(3, outer)], 0, 0, 0, rs_o, rs_o, rl_o)
    inner = occ.addSphere(0, 0, 0, 1.0)
    occ.dilate([(3, inner)], 0, 0, 0, rs_i, rs_i, rl_i)
    shell, _ = occ.cut([(3, outer)], [(3, inner)])
    L = 4.0 * max(rs_o, rl_o)
    box = occ.addBox(-L, -L, z_b, 2 * L, 2 * L, L)
    vol, _ = occ.cut(shell, [(3, box)])
    occ.synchronize()
    # the base is the plane; of the two ellipsoidal surfaces the epicardium
    # has the larger area (bounding boxes of B-spline surfaces are loose)
    groups = {"endo": [], "epi": [], "base": []}
    curved = []
    for dim, tag in gmsh.model.getBoundary(vol, oriented=False):
        if gmsh.model.getType(dim, tag) == "Plane":
            groups["base"].append(tag)
        else:
            curved.append((occ.getMass(dim, tag), tag))
    assert len(curved) == 2 and len(groups["base"]) == 1, (curved, groups)
    curved.sort()
    groups["endo"].append(curved[0][1])
    groups["epi"].append(curved[1][1])
    ptags = {n: gmsh.model.addPhysicalGroup(2, t) for n, t in groups.items()}
    gmsh.model.addPhysicalGroup(3, [t for _, t in vol])
    gmsh.option.setNumber("Mesh.MeshSizeMin", h)
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.model.mesh.generate(3)
    if order == 2:
        gmsh.option.setNumber("Mesh.SecondOrderLinear", 0)
        gmsh.model.mesh.setOrder(2)
    mesh = _gmsh_to_mesh(gmsh, ptags, order)
    gmsh.finalize()
    mesh["geometry"] = dict(rs_i=rs_i, rl_i=rl_i, rs_o=rs_o, rl_o=rl_o, z_b=z_b)
    return mesh


def ellipsoid_volume(rs, rl, z_b):
    """Volume of the ellipsoid x^2/rs^2 + y^2/rs^2 + z^2/rl^2 <= 1 below z_b."""
    return np.pi * rs**2 * (z_b - z_b**3 / (3.0 * rl**2) + 2.0 * rl / 3.0)


def lv_volumes(g):
    """Unloaded cavity and wall volume of an lv_ellipsoid geometry dict."""
    V0 = ellipsoid_volume(g["rs_i"], g["rl_i"], g["z_b"])
    return V0, ellipsoid_volume(g["rs_o"], g["rl_o"], g["z_b"]) - V0


# VTK TET10 mid-edge node of each corner pair, and the corner triples of the
# four faces (outward orientation is fixed per face below)
_TET10_EDGE = {(0, 1): 4, (1, 2): 5, (0, 2): 6, (0, 3): 7, (1, 3): 8, (2, 3): 9}
_TET_FACES = ((0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3))


def boundary_faces(points, tet):
    """Faces that belong to one element only, oriented outward: (conn (F,3|6)
    in VTK TRI3/TRI6 order, parent element (F,), outward unit normal (F,3),
    area (F,), centroid (F,3))."""
    order2 = tet.shape[1] == 10
    count = {}
    for e, c in enumerate(tet[:, :4]):
        for lf in _TET_FACES:
            key = tuple(sorted(c[list(lf)]))
            count[key] = None if key in count else (e, lf)
    conn, parent = [], []
    for key, val in count.items():
        if val is None:
            continue
        e, lf = val
        corners = list(lf)
        c = tet[e]
        a, b, d = (points[c[i]] for i in corners)
        opp = points[c[[i for i in range(4) if i not in lf][0]]]
        if np.dot(np.cross(b - a, d - a), opp - a) > 0.0:  # normal points inward: flip
            corners = [corners[0], corners[2], corners[1]]
        tri = [c[i] for i in corners]
        if order2:
            for i, j in ((0, 1), (1, 2), (2, 0)):
                li, lj = corners[i], corners[j]
                tri.append(c[_TET10_EDGE[(min(li, lj), max(li, lj))]])
        conn.append(tri)
        parent.append(e)
    conn, parent = np.array(conn), np.array(parent)
    a, b, d = (points[conn[:, i]] for i in range(3))
    nrm = np.cross(b - a, d - a)
    area = 0.5 * np.linalg.norm(nrm, axis=1)
    return conn, parent, nrm / (2.0 * area[:, None]), area, (a + b + d) / 3.0


def ellipsoid_level(x, center, axes):
    """(x - c)_i^2 / a_i^2 summed: 1 on the ellipsoid, < 1 inside."""
    return (((x - np.asarray(center)) / np.asarray(axes)) ** 2).sum(axis=-1)


def biv_geometry(lv, rv_center, rv_axes, t_rv):
    """Idealized biventricular geometry: the truncated ellipsoidal LV of
    hpc/make_specs.lv_geometry (dict lv) and a right ventricle whose cavity is
    the ellipsoid (rv_center, rv_axes) outside the LV epicardium, with a free
    wall of thickness t_rv (outer ellipsoid with axes + t_rv)."""
    g = dict(lv)
    g.update(rv_center=list(rv_center), rv_axes=list(rv_axes),
             rv_axes_o=[a + t_rv for a in rv_axes], t_rv=t_rv)
    return g


def biv_idealized(g, h, order=2):
    """Idealized biventricular mesh of the geometry dict of biv_geometry.

    Regions: 1 left ventricular wall including the septum (inside the LV
    epicardial ellipsoid), 2 right ventricular free wall. Faces lv_endo,
    rv_endo (free wall and the right side of the septum), epi, base (the
    plane z = z_b)."""
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("biv")
    occ = gmsh.model.occ

    def ell(center, axes):
        t = occ.addSphere(0, 0, 0, 1.0)
        occ.dilate([(3, t)], 0, 0, 0, *axes)
        occ.translate([(3, t)], *center)
        return (3, t)

    lvo = ell((0, 0, 0), (g["rs_o"], g["rs_o"], g["rl_o"]))
    lvi = ell((0, 0, 0), (g["rs_i"], g["rs_i"], g["rl_i"]))
    rvo = ell(g["rv_center"], g["rv_axes_o"])
    rvi = ell(g["rv_center"], g["rv_axes"])
    lvo_tool = occ.copy([lvo])
    rv_cav, _ = occ.cut([rvi], lvo_tool)                       # RV cavity = RVi outside LVo
    outer, _ = occ.fuse([lvo], [rvo])
    myo, _ = occ.cut(outer, [lvi] + rv_cav)
    L = 4.0 * max(g["rl_o"], *g["rv_axes_o"])
    box = occ.addBox(-L, -L, g["z_b"], 2 * L, 2 * L, L)
    myo, _ = occ.cut(myo, [(3, box)])
    # split the myocardium at the LV epicardial ellipsoid: LV wall and septum
    # inside, RV free wall outside
    lvo2 = ell((0, 0, 0), (g["rs_o"], g["rs_o"], g["rl_o"]))
    _, children = occ.fragment(myo, [lvo2])
    occ.synchronize()
    # pieces of the myocardium inside the tool are the LV wall, those outside
    # the RV free wall; pieces of the tool alone (LV cavity, cap above the
    # base) are dropped (centroids fail here: a shell's centroid lies in its
    # cavity)
    from_myo = {t for ch in children[:len(myo)] for _, t in ch}
    from_tool = {t for _, t in children[len(myo)]}
    regions = {1: sorted(from_myo & from_tool), 2: sorted(from_myo - from_tool)}
    drop = [(3, t) for t in sorted(from_tool - from_myo)]
    if drop:
        occ.remove(drop, recursive=True)
        occ.synchronize()
    for r, tags in regions.items():
        gmsh.model.addPhysicalGroup(3, tags, r)
    gmsh.option.setNumber("Mesh.MeshSizeMin", h)
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.model.mesh.generate(3)
    if order == 2:
        # straight-sided quadratic elements: with curved ones, svMultiPhysics
        # fails to map some follower-pressure quadrature points into their
        # parent element (nn::get_xi, five Newton iterations); the chord error
        # is h^2 / (8 R) < 0.05 mm here
        gmsh.option.setNumber("Mesh.SecondOrderLinear", 1)
        gmsh.model.mesh.setOrder(2)
    # nodes and elements with their region
    tags_n, coords, _ = gmsh.model.mesh.getNodes()
    perm = np.argsort(tags_n)
    tags_n, pts = tags_n[perm], coords.reshape(-1, 3)[perm]
    index = {int(t): i for i, t in enumerate(tags_n)}
    tets, region = [], []
    etype = 11 if order == 2 else 4
    for r, tags in regions.items():
        for tag in tags:
            et, _, en = gmsh.model.mesh.getElements(3, tag)
            k = list(et).index(etype)
            nn = 10 if order == 2 else 4
            t = np.vectorize(index.get)(en[k].reshape(-1, nn).astype(int))
            if order == 2:
                t = t[:, [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]]
            tets.append(t)
            region.append(np.full(len(t), r))
    gmsh.finalize()
    tet, region = np.vstack(tets), np.concatenate(region)
    used = np.unique(tet)
    remap = -np.ones(len(pts), int)
    remap[used] = np.arange(len(used))
    pts, tet = pts[used], remap[tet]
    # classify the boundary faces by their centroids
    conn, parent, nrm, area, cen = boundary_faces(pts, tet)
    tol = 0.02
    lv_i = ellipsoid_level(cen, (0, 0, 0), (g["rs_i"], g["rs_i"], g["rl_i"]))
    lv_o = ellipsoid_level(cen, (0, 0, 0), (g["rs_o"], g["rs_o"], g["rl_o"]))
    rv_i = ellipsoid_level(cen, g["rv_center"], g["rv_axes"])
    base = np.abs(cen[:, 2] - g["z_b"]) < 1e-3 * h + 1e-9
    label = np.full(len(conn), "", dtype=object)
    label[base] = "base"
    rest = ~base
    # endocardium of the LV: on the inner LV ellipsoid
    label[rest & (np.abs(np.sqrt(lv_i) - 1.0) < tol)] = "lv_endo"
    # right side of the septum: on the outer LV ellipsoid, inside the RV cavity ellipsoid
    on_lvo = rest & (label == "") & (np.abs(np.sqrt(lv_o) - 1.0) < tol)
    label[on_lvo & (rv_i < 1.0)] = "rv_endo"
    label[on_lvo & (rv_i >= 1.0)] = "epi"
    # the remaining faces lie on the RV ellipsoids: inner -> rv_endo, outer -> epi
    rem = rest & (label == "")
    label[rem & (np.abs(np.sqrt(rv_i) - 1.0) < tol)] = "rv_endo"
    label[rest & (label == "")] = "epi"
    faces = {n: (conn[label == n], parent[label == n]) for n in ("lv_endo", "rv_endo", "epi", "base")}
    return dict(points=pts, cells=tet, order=order, faces=faces, region=region, geometry=dict(g),
                face_area={n: float(area[label == n].sum()) for n in faces})


def base_dead_areas(points, faces, region, septal_elem):
    """Non-contractile midwall areas of the free walls of a biventricular
    heart cut at the base, in the sense of the AmDead of CircAdapt (there the
    valve orifices; Arts et al. 2012): the part of the base that closes each
    cavity's midwall surface, i.e. the cavity's openings (fans over the
    boundary loops of its endocardium) plus the inner half of the cut wall
    around them. The midwall halves the wall's cross-section as it halves
    the wall volume, so the LV gets half of the cut LV free wall and of the
    cut septum, the RV half of the cut RV free wall and the other half of
    the cut septum. faces: {name: (conn, parent)} with lv_endo, rv_endo and
    base; region: 1 LV wall with septum, 2 RV free wall; septal_elem: septal
    elements."""
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from post import loop_fan_area
    c, par = faces["base"]
    a, b, d = (points[c[:, i]] for i in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, d - a), axis=1)
    sw = septal_elem[par]
    lw = (region[par] == 1) & ~sw
    rw = region[par] == 2
    out = dict(A_open_lv=loop_fan_area(points, faces["lv_endo"][0]),
               A_open_rv=loop_fan_area(points, faces["rv_endo"][0]),
               A_base_lw=float(area[lw].sum()), A_base_sw=float(area[sw].sum()),
               A_base_rw=float(area[rw].sum()))
    out["A_dead_lv"] = out["A_open_lv"] + 0.5 * (out["A_base_lw"] + out["A_base_sw"])
    out["A_dead_rv"] = out["A_open_rv"] + 0.5 * (out["A_base_rw"] + out["A_base_sw"])
    return out


def biv_measures(mesh):
    """Reduced-model geometry of an idealized biventricular mesh: unloaded
    cavity volumes, wall volumes of the LV free wall (LW), septum (SW) and RV
    free wall (RW), and midwall areas of the three walls, each the mean of
    its endocardial and epicardial areas. The septum is the part of the LV
    wall whose projection on the LV epicardial ellipsoid lies in the RV
    cavity ellipsoid; its two surfaces are the septal part of the LV
    endocardium and the right side of the septum."""
    import sys
    sys.path.insert(0, __import__("os").path.dirname(__file__))
    from post import surface_flux_volume
    g = mesh["geometry"]
    P = mesh["points"]
    lv_i = np.array([g["rs_i"], g["rs_i"], g["rl_i"]])
    lv_o = np.array([g["rs_o"], g["rs_o"], g["rl_o"]])

    def septal(x, t):
        ax = lv_i + t[:, None] * (lv_o - lv_i)
        return ellipsoid_level(lv_o * (x / ax), g["rv_center"], g["rv_axes"]) < 1.0

    def lv_t(x):
        lo, hi = np.full(len(x), -0.5), np.full(len(x), 1.5)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            ax = lv_i + mid[:, None] * (lv_o - lv_i)
            pos = ((x / ax) ** 2).sum(1) > 1.0
            lo[pos], hi[~pos] = mid[pos], mid[~pos]
        return 0.5 * (lo + hi)

    origin = np.array([0.0, 0.0, g["z_b"]])
    flux = {n: surface_flux_volume(P - origin, c) for n, (c, _) in mesh["faces"].items()
            if n in ("lv_endo", "rv_endo", "epi")}
    V_lv0, V_rv0 = -flux["lv_endo"], -flux["rv_endo"]
    Vw_total = flux["epi"] - V_lv0 - V_rv0
    c4 = mesh["cells"][:, :4]
    x = P[c4]
    vol = np.abs(np.einsum("ij,ij->i", x[:, 1] - x[:, 0], np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]))) / 6.0
    cen = x.mean(axis=1)
    lv = mesh["region"] == 1
    sw = np.zeros(len(cen), bool)
    sw[lv] = septal(cen[lv], lv_t(cen[lv]))
    scale = Vw_total / vol.sum()
    Vw = dict(lw=scale * vol[lv & ~sw].sum(), sw=scale * vol[sw].sum(), rw=scale * vol[~lv].sum())

    def tri_area(name):
        c = mesh["faces"][name][0][:, :3]
        a, b, d = P[c[:, 0]], P[c[:, 1]], P[c[:, 2]]
        return 0.5 * np.linalg.norm(np.cross(b - a, d - a), axis=1), (a + b + d) / 3.0

    A_lve, c_lve = tri_area("lv_endo")
    s_lve = septal(c_lve, np.zeros(len(c_lve)))
    A_rve, c_rve = tri_area("rv_endo")
    on_lvo = np.abs(np.sqrt(ellipsoid_level(c_rve, (0, 0, 0), lv_o)) - 1.0) < 0.02
    A_epi, c_epi = tri_area("epi")
    epi_lv = np.abs(np.sqrt(ellipsoid_level(c_epi, (0, 0, 0), lv_o)) - 1.0) < 0.02
    areas = dict(lw=0.5 * (A_lve[~s_lve].sum() + A_epi[epi_lv].sum()),
                 sw=0.5 * (A_lve[s_lve].sum() + A_rve[on_lvo].sum()),
                 rw=0.5 * (A_rve[~on_lvo].sum() + A_epi[~epi_lv].sum()))
    return dict(V_lv0=V_lv0, V_rv0=V_rv0, Vw_lw=Vw["lw"], Vw_sw=Vw["sw"], Vw_rw=Vw["rw"],
                Vw_lv=Vw["lw"] + Vw["sw"], Vw_rv=Vw["rw"], A_lw=areas["lw"], A_sw=areas["sw"],
                A_rw=areas["rw"], A_lv_endo=float(A_lve.sum()), A_rv_endo=float(A_rve.sum()),
                A_epi=float(A_epi.sum()),
                **base_dead_areas(P, mesh["faces"], mesh["region"], sw))
