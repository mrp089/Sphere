"""FEBio models of the silicone phantoms of Kolawole et al. (2023) for
svMultiPhysics.

read_feb parses the model.feb of a phantom (FEBio 3.0 format: quadratic
tetrahedra, triangle surfaces, an incompressible neo-Hookean material,
fixed node sets and surface pressures with load curves) into SI units (the
file uses mm, MPa and tonnes). phantom_mesh turns it into the mesh dict of
fem.svmp_io.write_mesh, with every named surface as a face and its parent
elements.
"""
import re

import numpy as np

# FEBio tet10 and tri6 orderings equal VTK's quadratic tetrahedron and
# triangle: corners, then the edges 01, 12, 20 (03, 13, 23)
TET10_FACES = ((0, 1, 2, 4, 5, 6), (0, 1, 3, 4, 8, 7), (1, 2, 3, 5, 9, 8), (0, 2, 3, 6, 9, 7))


def _block(txt, tag, name=None):
    """Body of the first <tag ...> element (with name="name" if given)."""
    attr = rf'[^>]*name="{re.escape(name)}"' if name else r"[^>]*"
    m = re.search(rf"<{tag}{attr}>(.*?)</{tag}>", txt, re.S)
    return m.group(1) if m else ""


def _rows(body, tag):
    """(id, values) of every <tag id="..">v1,v2,..</tag> in body."""
    ids, vals = [], []
    for m in re.finditer(rf'<{tag} id="(\d+)">([^<]*)</{tag}>', body):
        ids.append(int(m.group(1)))
        vals.append([float(v) for v in m.group(2).split(",")])
    return np.array(ids), np.array(vals)


def read_feb(text):
    """Parse a model.feb (text). Returns points [m], cells (E, 10) 0-based,
    surfaces {name: (F, 6|3) node indices}, material {type, G [Pa], k [Pa]},
    fixed {surface: dofs}, loads {surface: (pressure [Pa], curve id)} and
    curves {id: (t, f)}."""
    nid, xyz = _rows(_block(text, "Nodes"), "node")
    order = np.argsort(nid)
    nid, xyz = nid[order], xyz[order]
    index = {n: i for i, n in enumerate(nid)}
    m = re.search(r'<Elements type="(\w+)"[^>]*>(.*?)</Elements>', text, re.S)
    if m.group(1) != "tet10":
        raise ValueError(f"expected tet10 elements, found {m.group(1)}")
    _, conn = _rows(m.group(2), "elem")
    cells = np.vectorize(index.get)(conn.astype(int))
    surfaces = {}
    for sm in re.finditer(r'<Surface name="([^"]+)">(.*?)</Surface>', text, re.S):
        for kind in ("tri6", "tri3"):
            _, f = _rows(sm.group(2), kind)
            if len(f):
                surfaces[sm.group(1)] = np.vectorize(index.get)(f.astype(int))
                break
    mat = re.search(r'<material [^>]*type="([^"]+)">(.*?)</material>', text, re.S)
    props = {t: float(v) for t, v in re.findall(r"<(\w+)>\s*([-+0-9.eE]+)\s*</\1>", mat.group(2))}
    material = dict(type=mat.group(1), G=1e6 * props["G"], k=1e6 * props.get("k", np.inf))
    fixed = {}
    for b in re.finditer(r'<bc name="[^"]*" type="fix" node_set="@surface:([^"]+)">\s*<dofs>([^<]*)</dofs>', text):
        fixed[b.group(1)] = tuple(d.strip() for d in b.group(2).split(","))
    loads = {}
    for ld in re.finditer(r'<surface_load [^>]*type="pressure" surface="([^"]+)">\s*<pressure lc="(\d+)">'
                          r"\s*([-+0-9.eE]+)\s*</pressure>", text):
        loads[ld.group(1)] = (1e6 * float(ld.group(3)), int(ld.group(2)))
    curves = {}
    for lc in re.finditer(r'<load_controller id="(\d+)" type="loadcurve">(.*?)</load_controller>', text, re.S):
        pts = np.array([[float(v) for v in p.split(",")] for p in re.findall(r"<point>([^<]*)</point>", lc.group(2))])
        curves[int(lc.group(1))] = (pts[:, 0], pts[:, 1])
    return dict(points=1e-3 * xyz, cells=cells, surfaces=surfaces, material=material, fixed=fixed, loads=loads,
                curves=curves)


def phantom_mesh(feb):
    """Mesh dict of fem.svmp_io.write_mesh: every surface of the model as a
    face (quadratic triangles) with the element it bounds."""
    cells = feb["cells"]
    owner = {}
    for e, c in enumerate(cells):
        for f in TET10_FACES:
            owner[tuple(sorted(c[list(f[:3])]))] = e
    faces = {}
    for name, tri in feb["surfaces"].items():
        parent = np.array([owner[tuple(sorted(t[:3]))] for t in tri])
        faces[name] = (tri, parent)
    return dict(points=feb["points"], cells=cells, order=2, faces=faces)


def enclosed_volume(points, tri):
    """Volume enclosed by a triangulated surface (corner nodes), by the
    divergence theorem about its centroid; for a closed surface the result
    does not depend on that point. Signed by the orientation of the faces."""
    x = points[tri[:, :3]]
    x = x - points[np.unique(tri[:, :3])].mean(axis=0)
    return float(np.einsum("ij,ij->i", x[:, 0], np.cross(x[:, 1], x[:, 2])).sum() / 6.0)


def open_edges(tri):
    """Number of edges of the corner triangulation used by one face only."""
    e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    _, n = np.unique(e, axis=0, return_counts=True)
    return int((n == 1).sum())
