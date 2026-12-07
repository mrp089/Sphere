"""Long- and short-axis sections of the prepared patient meshes, for the
geometry figure (plots/make_figures.py).

    python analysis/patient_sections.py MESHES [--out results/tier3/sections.npz]

MESHES is the folder of the prepared meshes of the tier-3 runs (t3meshes,
fem.patient.save; they stay on Bouchet). The long axis runs from the apex,
the epicardial node farthest from the centroid of the base, to that centroid
(as in analysis/patient_lv_length.py). The long-axis plane contains this axis
and the centroid of the right endocardium; the short-axis plane is normal to
the axis at 45 % of the apex-base distance from the base. Every boundary face
of the myocardium (epicardium, both endocardia, cut base) is cut by the
plane; the segments, joined through the mesh edges they cross, form the
closed outlines of the cut wall. Outlines are thinned to 0.2 mm (Douglas-
Peucker) and stored in 0.1 mm units in the frame of the plane: for the long
axis (s, t) = (towards the right ventricle, from the apex to the base), the
origin at the centroid of the base; for the short axis (s, t) = (towards the
right ventricle, the third direction), the origin on the axis.

Writes an npz with, per heart and section, the arrays <heart>/<sec>/<i>_st
(int16, n x 2) and <heart>/<sec>/<i>_face (uint8: 0 epi, 1 lv_endo,
2 rv_endo, 3 base) of every outline i, and <heart>/L_epi_mm.
"""
import argparse
import glob
import os

import numpy as np

FACES = ("epi", "lv_endo", "rv_endo", "base")


def cut_segments(P, faces, n, d0):
    """Segments of the plane n.x = d0 through the corner triangles of every
    face, as pairs of mesh edges; the crossing point of each edge."""
    s = P @ n - d0
    s[np.abs(s) < 1e-12] = 1e-12             # no node on the plane
    segs, labels = [], []
    for lab, name in enumerate(FACES):
        T = faces[name][:, :3]
        st = s[T]
        hit = (st.min(axis=1) < 0) & (st.max(axis=1) > 0)
        for tri, sv in zip(T[hit], st[hit]):
            e = [tuple(sorted((tri[i], tri[j]))) for i, j in ((0, 1), (1, 2), (2, 0)) if sv[i] * sv[j] < 0]
            if len(e) == 2:
                segs.append(e)
                labels.append(lab)
    point = {}
    for e2 in segs:
        for (i, j) in e2:
            if (i, j) not in point:
                t = s[i] / (s[i] - s[j])
                point[(i, j)] = P[i] + t * (P[j] - P[i])
    return segs, labels, point


def loops(segs, labels):
    """Chain segments that share an edge into closed loops of edges, with the
    label of the segment that leaves each edge."""
    by_edge = {}
    for k, (a, b) in enumerate(segs):
        by_edge.setdefault(a, []).append(k)
        by_edge.setdefault(b, []).append(k)
    used = np.zeros(len(segs), bool)
    out = []
    for k0 in range(len(segs)):
        if used[k0]:
            continue
        used[k0] = True
        a, b = segs[k0]
        chain, labs = [a, b], [labels[k0]]
        while True:
            nxt = [k for k in by_edge.get(chain[-1], []) if not used[k]]
            if not nxt:
                break
            k = nxt[0]
            used[k] = True
            a, b = segs[k]
            chain.append(b if a == chain[-1] else a)
            labs.append(labels[k])
            if chain[-1] == chain[0]:
                break
        if len(chain) > 3:
            out.append((chain[:-1] if chain[-1] == chain[0] else chain, labs))
    return out


def thin(xy, lab, tol):
    """Douglas-Peucker on a closed outline; keeps the points where the face changes."""
    keep = np.zeros(len(xy), bool)
    keep[0] = True
    keep[np.r_[False, np.diff(lab) != 0]] = True

    def dp(i, j):
        if j <= i + 1:
            return
        a, b = xy[i], xy[j]
        ab = b - a
        L = np.hypot(*ab)
        seg = xy[i + 1:j] - a
        d = np.abs(ab[0] * seg[:, 1] - ab[1] * seg[:, 0]) / L if L > 0 else np.hypot(seg[:, 0], seg[:, 1])
        m = int(np.argmax(d))
        if d[m] > tol:
            keep[i + 1 + m] = True
            dp(i, i + 1 + m)
            dp(i + 1 + m, j)

    idx = np.flatnonzero(keep).tolist() + [len(xy) - 1]
    for i, j in zip(idx[:-1], idx[1:]):
        dp(i, j)
    keep[-1] = True
    return xy[keep], lab[keep]


def sections(path, tol=0.2e-3):
    z = np.load(path, allow_pickle=False)
    P = z["points"]
    faces = {name: z["face_" + name] for name in FACES}
    base = np.unique(faces["base"][:, :3])
    cb = P[base].mean(axis=0)
    epi = np.unique(faces["epi"][:, :3])
    apex = P[epi[np.argmax(np.linalg.norm(P[epi] - cb, axis=1))]]
    L = float(np.linalg.norm(cb - apex))
    ax = (cb - apex) / L
    c_rv = P[np.unique(faces["rv_endo"][:, :3])].mean(axis=0)
    eh = (c_rv - cb) - ((c_rv - cb) @ ax) * ax
    eh /= np.linalg.norm(eh)
    e3 = np.cross(ax, eh)
    out = {"L_epi_mm": np.array(1e3 * L)}
    planes = {"la": (e3, cb, eh, ax), "sa": (ax, cb - 0.45 * L * ax, eh, e3)}
    for sec, (n, x0, u, v) in planes.items():
        segs, labels, point = cut_segments(P, faces, n, float(n @ x0))
        for i, (chain, labs) in enumerate(loops(segs, labels)):
            X = np.array([point[e] for e in chain]) - x0
            xy, lab = thin(np.c_[X @ u, X @ v], np.array(labs[:len(chain)]), tol)
            out[f"{sec}/{i}_st"] = np.round(1e4 * xy).astype(np.int16)    # 0.1 mm
            out[f"{sec}/{i}_face"] = lab.astype(np.uint8)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("meshes")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                  "results", "tier3", "sections.npz"))
    a = ap.parse_args()
    res = {}
    for p in sorted(glob.glob(os.path.join(a.meshes, "*.npz"))):
        heart = os.path.basename(p)[:-4]
        for k, v in sections(p).items():
            res[f"{heart}/{k}"] = v
        n = sum(1 for k in res if k.startswith(heart + "/") and k.endswith("_st"))
        print(f"{heart}: {n} outlines")
    np.savez_compressed(a.out, **res)
    print(f"wrote {a.out} ({os.path.getsize(a.out)} bytes)")


if __name__ == "__main__":
    main()
