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
