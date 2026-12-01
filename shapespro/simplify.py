"""Fewer triangles for a large surface: quadric edge-collapse decimation (VTK) after the pre-check's weld.

    tri2, report = simplify(tri, keep=0.25)          # about a quarter of the triangles

What it is for: loading, the geometry check, the shape analysis and the 3-D view of a very fine
export (millions of triangles) get faster. The FEM mesh does not follow the file's triangles (the
study voxelizes the shape, or cuts its own mesh along it), so a simulation costs about the same;
its mesh is set in step 4 (density, "Fit to this PC").

Shared vertices are welded first exactly as the pre-check does (exact coordinates, then the automatic
tolerance), so the surface is one connected mesh: without that, every unwelded seam would open into
a hole. Vertices on the faces of the bounding box (the cut faces of a unit cell) are put back onto
those faces afterwards, so the cell size and tiling stay exact. Volume preservation keeps the solid
fraction (typically within 0.1 %).
"""
import time

import numpy as np

from . import precheck

MIN_TRIANGLES = 1000


def _polydata(v, f):
    import vtk
    from vtk.util import numpy_support as ns
    pts = vtk.vtkPoints()
    pts.SetData(ns.numpy_to_vtk(np.ascontiguousarray(v, float), deep=True))
    cells = vtk.vtkCellArray()
    off = np.arange(0, 3 * len(f) + 1, 3, dtype=np.int64)
    cells.SetData(ns.numpy_to_vtkIdTypeArray(off, deep=True),
                  ns.numpy_to_vtkIdTypeArray(np.ascontiguousarray(f, np.int64).ravel(), deep=True))
    pd = vtk.vtkPolyData()
    pd.SetPoints(pts)
    pd.SetPolys(cells)
    return pd


def _stats(tri):
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    vol = abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6
    area = float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2)
    return vol, area


def simplify(tri, keep=0.25, target=None, weld=None):
    """(triangles (m, 3, 3) in metres, report) with about keep x len(tri) triangles (or `target`)."""
    try:
        import vtk
        from vtk.util import numpy_support as ns
    except ImportError:
        raise ValueError("simplifying needs the VTK library (pip install vtk), which is not installed") from None
    t0 = time.time()
    tri = np.asarray(tri, float)
    tri = tri[np.isfinite(tri).all(axis=(1, 2))]
    n0 = len(tri)
    goal = int(target if target else round(keep * n0))
    goal = max(MIN_TRIANGLES, goal)
    if goal >= 0.95 * n0:
        raise ValueError(f"{n0:,} triangles is already at or below the target ({goal:,}); nothing to simplify")
    pts, vid = precheck._exact_vertices(tri.reshape(-1, 3))
    lo, hi = pts.min(0), pts.max(0)
    diag = float(np.linalg.norm(hi - lo))
    tol = 1e-6 * diag if weld is None else weld
    wpts, wmap = precheck._weld(pts, tol) if tol > 0 else (pts, np.arange(len(pts)))
    f = wmap[vid].reshape(-1, 3)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]          # collapsed by the weld
    _, first = np.unique(np.sort(f, axis=1), axis=0, return_index=True)                   # duplicates
    f = f[np.sort(first)]
    dec = vtk.vtkQuadricDecimation()
    dec.SetInputData(_polydata(wpts, f))
    dec.SetTargetReduction(float(min(max(1.0 - goal / len(f), 0.0), 0.995)))
    dec.VolumePreservationOn()
    dec.Update()
    out = dec.GetOutput()
    if out.GetNumberOfPolys() == 0:
        raise ValueError("the decimation returned no triangles")
    V = ns.vtk_to_numpy(out.GetPoints().GetData()).astype(float)
    F = ns.vtk_to_numpy(out.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    # back inside the box (volume preservation can push a vertex a few um past a face), then onto the
    # box faces: vertices within a ten-thousandth of the size of a face plane
    V = np.clip(V, lo, hi)
    snap = 1e-4 * diag
    for k in range(3):
        for plane in (lo[k], hi[k]):
            near = np.abs(V[:, k] - plane) <= snap
            V[near, k] = plane
    new = V[F]
    keep_f = np.linalg.norm(np.cross(new[:, 1] - new[:, 0], new[:, 2] - new[:, 0]), axis=1) > diag * diag * 1e-14
    new = new[keep_f]
    v0, a0 = _stats(tri)
    v1, a1 = _stats(new)
    l2, h2 = new.reshape(-1, 3).min(0), new.reshape(-1, 3).max(0)
    box = float(np.abs(np.r_[l2 - lo, h2 - hi]).max())
    report = {"method": "quadric edge collapse (VTK), volume preserving", "before": int(n0), "after": int(len(new)),
              "kept": float(len(new) / n0), "seconds": round(time.time() - t0, 1),
              "volume_change_pct": float(100 * (v1 / v0 - 1)) if v0 > 0 else None,
              "area_change_pct": float(100 * (a1 / a0 - 1)) if a0 > 0 else None,
              "box_change_um": box * 1e6, "weld_mm": tol * 1e3}
    return new, report
