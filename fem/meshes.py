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
    groups = {"endo": [], "epi": [], "x0": [], "y0": [], "z0": []}
    for dim, tag in gmsh.model.getBoundary(vol, oriented=False):
        c = gmsh.model.occ.getCenterOfMass(dim, tag)
        r = np.linalg.norm(c)
        if abs(c[0]) < 1e-9 * Re:
            groups["x0"].append(tag)
        elif abs(c[1]) < 1e-9 * Re:
            groups["y0"].append(tag)
        elif abs(c[2]) < 1e-9 * Re:
            groups["z0"].append(tag)
        elif r < 0.5 * (Ri + Re):
            groups["endo"].append(tag)
        else:
            groups["epi"].append(tag)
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
