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
