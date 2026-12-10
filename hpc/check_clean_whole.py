#!/usr/bin/env python
"""Check of patient.clean_whole on a block meshed with Kuhn tetrahedra (8 mm,
cubes of 1 mm) that holds what opens cavities in the cohort's whole hearts:
cavity A touches a column open to the outside at one node, cavity B touches
it along an edge two cubes long (walls pinched to nothing), one element is
missing deep in the block (a small void), and a cube outside the block
touches it along an edge only (a lobe). The old cleaning (gentle=False) drops
the elements around the pinches and opens both cavities; the gentle one must
keep both closed, leave no non-manifold node, fill the small void, drop the
lobe and add only positive elements; MMG (if mmgpy imports) must keep both
cavities at h = 1.5 mm. Prints the checks and exits 1 if one fails.

    python hpc/check_clean_whole.py
"""
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fem"))
import patient  # noqa: E402


def kuhn_block(solid):
    """Tetrahedra of the cubes where solid[i, j, k] (6 per cube, all along the
    same diagonal, so the mesh is conforming), node coordinates in m (1 mm cubes)."""
    n = np.array(solid.shape) + 1
    idx = np.arange(np.prod(n)).reshape(n)
    g = np.stack(np.meshgrid(*[np.arange(m) for m in n], indexing="ij"), -1).reshape(-1, 3) * 1e-3
    tets = []
    for i, j, k in zip(*np.nonzero(solid)):
        for perm in itertools.permutations(range(3)):
            c = np.array([i, j, k])
            path = [c.copy()]
            for ax in perm:
                c = c.copy()
                c[ax] += 1
                path.append(c)
            t = [idx[tuple(p)] for p in path]
            x = g[t]
            if np.dot(x[1] - x[0], np.cross(x[2] - x[0], x[3] - x[0])) < 0:
                t[1], t[2] = t[2], t[1]
            tets.append(t)
    return g, np.array(tets, dtype=np.int64)


def block():
    s = np.ones((10, 10, 8), bool)
    s[8:, :, :] = s[:, 8:, :] = False       # the block is 8 x 8 x 8 cubes ...
    s[8, 8, 3] = True                       # ... with one cube touching it along an edge
    s[2:4, 2:4, 2:4] = False                # cavity A
    s[2:4, 2:4, 5:7] = False                # cavity B
    s[4, 4, 4:8] = False                    # column to the top: touches A at a node, B along an edge
    P, T = kuhn_block(s)
    c = P[T].mean(axis=1)
    tags = np.where(c[:, 0] < 4e-3, 1, 3)
    deep = np.flatnonzero(np.all(np.abs(c - [6.5e-3, 1.5e-3, 1.5e-3]) < 0.5e-3, axis=1))
    T = np.delete(T, deep[0], axis=0)        # a small void: one element missing
    tags = np.delete(tags, deep[0])
    return dict(points=P, tets=T, tags=tags, cell={"fiber": np.tile([1.0, 0.0, 0.0], (len(T), 1))})


def main():
    m = block()
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'ok  ' if cond else 'FAIL'} {name}{': ' + detail if detail else ''}")

    src = patient.cavity_table(m["points"], m["tets"], m["tags"])
    vols = sorted(round(r["volume_mL"] * 1e3, 3) for r in src)     # mm^3
    check("source: two cavities of 8 mm^3 and the missing element", vols[-2:] == [8.0, 8.0] and len(vols) == 3,
          f"cavities {vols} mm^3")
    old, dropped, _ = patient.clean_whole(m, gentle=False)
    vo = patient.cavity_table(old["points"], old["tets"], old["tags"])
    check("old cleaning opens both cavities", sum(r["volume_mL"] > 1e-3 for r in vo) == 0,
          f"{dropped} dropped, cavities {[round(r['volume_mL'] * 1e3, 2) for r in vo]} mm^3")
    log = []
    new, dropped, _ = patient.clean_whole(m, log=log.append, fill_below=1e-9)   # the cavities here are 8 mm^3
    print("  " + "\n  ".join(log))
    info = new["clean"]
    vn = sorted(round(r["volume_mL"] * 1e3, 3) for r in info["cavities"])
    check("gentle: both cavities closed, small void filled", len(vn) == 2 and min(vn) > 7.0, f"cavities {vn} mm^3 (8 before cones)")
    tri, _ = patient.outward_boundary(new["points"], new["tets"])
    check("gentle: boundary manifold", len(patient._nonmanifold(tri)) == 0)
    vol = patient._tet_volumes(new["points"], new["tets"])
    check("gentle: every element positive", vol.min() > 0, f"min {vol.min() * 1e9:.4f} mm^3")
    check("gentle: the lobe dropped, cones added", info["cones"] >= 2 and dropped >= 6,
          f"{dropped} dropped, {info['cones']} cones of {info['cone_elements']} elements, {info['filled']} filled")
    check("gentle: cell data follows the elements", len(new["cell"]["fiber"]) == len(new["tets"]))
    try:
        import mmgpy  # noqa: F401
    except ImportError:
        print("mmgpy not here: MMG check skipped")
        return ok
    r = patient.remesh_whole(new, 1.5e-3)
    vr = sorted(round(x["volume_mL"] * 1e3, 2) for x in patient.cavity_table(r["points"], r["tets"], r["tags"]))
    check("MMG at 1.5 mm keeps both cavities", len(vr) == 2 and min(vr) > 6.5, f"cavities {vr} mm^3, "
          f"{len(r['tets'])} elements, quality min {r['quality'].min():.3f}")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
