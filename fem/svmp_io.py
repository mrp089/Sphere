"""Write svMultiPhysics meshes (VTU/VTP with global IDs) and read results.

The writers follow scripts/ChamberCylinder/verification_3d/cylinder_3d.py of
the svZeroDSolver branch claude/chamber-cylinder-3d-verification: ASCII VTK
XML with 1-based GlobalNodeID / GlobalElementID; quadratic faces are written as
unstructured grids since VTK PolyData has no quadratic triangle.
"""
import os
import numpy as np

VTK_TET4, VTK_TET10, VTK_TRI3, VTK_TRI6 = 10, 24, 5, 22


def _array(name, data, vtype, ncomp=1):
    fmt = "%.17g" if vtype.startswith("Float") else "%d"
    rows = np.atleast_2d(np.asarray(data).reshape(len(data), -1))
    body = "\n".join(" ".join(fmt % v for v in r) for r in rows)
    nc = f' NumberOfComponents="{ncomp}"' if ncomp > 1 else ""
    return (f'<DataArray type="{vtype}" Name="{name}"{nc} format="ascii">\n'
            f"{body}\n</DataArray>\n")


def write_vtu(path, points, cells, vtk_type, point_data, cell_data):
    n = cells.shape[1]
    with open(path, "w") as f:
        f.write('<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="1.0" '
                'byte_order="LittleEndian" header_type="UInt64">\n<UnstructuredGrid>\n'
                f'<Piece NumberOfPoints="{len(points)}" NumberOfCells="{len(cells)}">\n')
        f.write("<PointData>\n" + "".join(_array(k, *v) for k, v in point_data.items())
                + "</PointData>\n")
        f.write("<CellData>\n" + "".join(_array(k, *v) for k, v in cell_data.items())
                + "</CellData>\n")
        f.write("<Points>\n" + _array("Points", points, "Float64", 3) + "</Points>\n")
        f.write("<Cells>\n" + _array("connectivity", cells.ravel(), "Int64")
                + _array("offsets", n * np.arange(1, len(cells) + 1), "Int64")
                + _array("types", np.full(len(cells), vtk_type), "UInt8") + "</Cells>\n")
        f.write("</Piece>\n</UnstructuredGrid>\n</VTKFile>\n")


def write_vtp(path, points, polys, point_data, cell_data):
    n = polys.shape[1]
    with open(path, "w") as f:
        f.write('<?xml version="1.0"?>\n<VTKFile type="PolyData" version="1.0" '
                'byte_order="LittleEndian" header_type="UInt64">\n<PolyData>\n'
                f'<Piece NumberOfPoints="{len(points)}" NumberOfVerts="0" NumberOfLines="0" '
                f'NumberOfStrips="0" NumberOfPolys="{len(polys)}">\n')
        f.write("<PointData>\n" + "".join(_array(k, *v) for k, v in point_data.items())
                + "</PointData>\n")
        f.write("<CellData>\n" + "".join(_array(k, *v) for k, v in cell_data.items())
                + "</CellData>\n")
        f.write("<Points>\n" + _array("Points", points, "Float64", 3) + "</Points>\n")
        f.write("<Polys>\n" + _array("connectivity", polys.ravel(), "Int64")
                + _array("offsets", n * np.arange(1, len(polys) + 1), "Int64") + "</Polys>\n")
        f.write("</Piece>\n</PolyData>\n</VTKFile>\n")


def write_mesh(mesh, folder):
    """mesh: dict(points (N,3), cells (E,4|10), order 1|2, faces {name: (conn, parent)}).

    Writes folder/mesh-complete.mesh.vtu and folder/mesh-surfaces/<name>.vt[pu].
    Returns the face file paths relative to folder.
    """
    os.makedirs(os.path.join(folder, "mesh-surfaces"), exist_ok=True)
    pts, cells = mesh["points"], mesh["cells"]
    quad = mesh["order"] == 2
    gid = np.arange(1, len(pts) + 1)
    cdata = {"GlobalElementID": (np.arange(1, len(cells) + 1), "Int32"),
             "ModelRegionID": (np.ones(len(cells), int), "Int32")}
    write_vtu(os.path.join(folder, "mesh-complete.mesh.vtu"), pts, cells,
              VTK_TET10 if quad else VTK_TET4, {"GlobalNodeID": (gid, "Int32")}, cdata)
    ext = "vtu" if quad else "vtp"
    paths = {}
    for fid, (name, (conn, parent)) in enumerate(sorted(mesh["faces"].items()), start=1):
        used = np.unique(conn)
        local = np.searchsorted(used, conn)
        path = os.path.join("mesh-surfaces", f"{name}.{ext}")
        pdata = {"GlobalNodeID": (used + 1, "Int32")}
        cdata = {"GlobalElementID": (parent + 1, "Int32"),
                 "ModelFaceID": (np.full(len(conn), fid), "Int32")}
        if quad:
            write_vtu(os.path.join(folder, path), pts[used], local, VTK_TRI6, pdata, cdata)
        else:
            write_vtp(os.path.join(folder, path), pts[used], local, pdata, cdata)
        paths[name] = path
    return paths


def write_fibers(folder, mesh, vectors, location="cells"):
    """Write one VTU per direction (fiber, sheet) as svMultiPhysics expects:
    vectors: dict name -> (E,3) or (N,3) array; returns relative paths."""
    paths = []
    vt = VTK_TET10 if mesh["order"] == 2 else VTK_TET4
    for name, v in vectors.items():
        path = os.path.join(folder, f"fibers_{name}.vtu")
        if location == "cells":
            write_vtu(path, mesh["points"], mesh["cells"], vt, {}, {"FIB_DIR": (v, "Float64", 3)})
        else:
            write_vtu(path, mesh["points"], mesh["cells"], vt, {"FIB_DIR": (v, "Float64", 3)}, {})
        paths.append(os.path.basename(path))
    return paths


def read_vtu_arrays(path, names=("Displacement",)):
    """Points and the requested point arrays of a VTU result file."""
    from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader
    from vtkmodules.util.numpy_support import vtk_to_numpy
    r = vtkXMLUnstructuredGridReader()
    r.SetFileName(path)
    r.Update()
    g = r.GetOutput()
    out = {"points": vtk_to_numpy(g.GetPoints().GetData()).astype(float)}
    pd = g.GetPointData()
    for n in names:
        a = pd.GetArray(n)
        if a is not None:
            out[n] = vtk_to_numpy(a).astype(float)
    return out
