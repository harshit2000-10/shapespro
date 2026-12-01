"""Triply periodic minimal surface (TPMS) cells from analytic level sets, and their descriptors.

Surface functions and conventions follow microgen 1.3.2 (as in the tpms_em project): one
cell of size (cx, cy, cz), local coordinates centred on the cell and scaled by
k = 2 pi / c per axis (so non-cubic cells are stretched surfaces), and

    sheet:          solid where |f| <= offset / 2
    skeletal upper: solid where  f  >  offset / 2
    skeletal lower: solid where  f  < -offset / 2

`level_set()` returns phi(points) < 0 inside the solid for the conforming cutter
(conform.cut_mesh / cellhom.cell_mesh): the interface is then the exact zero level of f,
not a voxel staircase. Descriptors (porosity, surface per volume, wall thickness, Euler
number and genus) are dimensionless where it matters, for design-law fitting (learn.py).
"""
import numpy as np
from numpy import cos, sin
from scipy import ndimage


def gyroid(x, y, z):
    return sin(x) * cos(y) + sin(y) * cos(z) + sin(z) * cos(x)


def schwarz_p(x, y, z):
    return cos(x) + cos(y) + cos(z)


def schwarz_d(x, y, z):
    return (sin(x) * sin(y) * sin(z) + sin(x) * cos(y) * cos(z)
            + cos(x) * sin(y) * cos(z) + cos(x) * cos(y) * sin(z))


def fischer_koch_s(x, y, z):
    return (cos(2 * x) * sin(y) * cos(z) + cos(x) * cos(2 * y) * sin(z)
            + sin(x) * cos(y) * cos(2 * z))


def lidinoid(x, y, z):
    return (0.5 * (sin(2 * x) * cos(y) * sin(z) + sin(2 * y) * cos(z) * sin(x)
                   + sin(2 * z) * cos(x) * sin(y))
            - 0.5 * (cos(2 * x) * cos(2 * y) + cos(2 * y) * cos(2 * z) + cos(2 * z) * cos(2 * x))
            + 0.3)


def schoen_frd(x, y, z):
    return 4 * cos(x) * cos(y) * cos(z) - (cos(2 * x) * cos(2 * y) + cos(2 * y) * cos(2 * z)
                                           + cos(2 * z) * cos(2 * x))


SURFACES = {"gyroid": gyroid, "schwarz_p": schwarz_p, "diamond": schwarz_d,
            "fischer_koch_s": fischer_koch_s, "lidinoid": lidinoid, "schoen_frd": schoen_frd}
NAMES = {"gyroid": "Gyroid", "schwarz_p": "Schwarz P", "diamond": "Schwarz D (diamond)",
         "fischer_koch_s": "Fischer-Koch S", "lidinoid": "Lidinoid", "schoen_frd": "Schoen F-RD"}


def _f(family, cell, p):
    """Surface function at points p (m) in the cell frame [0, cell]."""
    c = np.asarray(cell, float)
    u = (np.asarray(p, float) - c / 2) * (2 * np.pi / c)
    return SURFACES[family](u[..., 0], u[..., 1], u[..., 2])


def level_set(family, cell, offset, kind="sheet"):
    """phi(points) < 0 inside the solid (periodic; any points, metres, cell frame)."""
    half = 0.5 * offset
    if kind == "sheet":
        return lambda p: np.abs(_f(family, cell, p)) - half
    if kind == "upper":
        return lambda p: half - _f(family, cell, p)
    if kind == "lower":
        return lambda p: _f(family, cell, p) + half
    raise ValueError("kind must be sheet, upper or lower")


def occupancy(family, cell, offset, n=96, kind="sheet"):
    """Boolean solid at the centres of an n^3-per-cell grid (anisotropic cells: n along the
    longest side). Returns (solid, spacing)."""
    c = np.asarray(cell, float)
    shape = np.maximum(np.round(n * c / c.max()).astype(int), 8)
    h = c / shape
    ax = [(np.arange(k) + 0.5) * hh for k, hh in zip(shape, h)]
    P = np.stack(np.meshgrid(*ax, indexing="ij"), axis=-1)
    return level_set(family, c, offset, kind)(P) <= 0, h


def offset_for_porosity(family, porosity, kind="sheet", res=96):
    """Offset giving the requested porosity (1 - solid fraction); independent of cell shape."""
    from scipy.optimize import brentq
    t = (np.arange(res) + 0.5) / res * 2 * np.pi - np.pi
    f = SURFACES[family](*np.meshgrid(t, t, t, indexing="ij")).ravel()
    if kind == "sheet":
        vals = np.abs(f)
        return brentq(lambda o: 1 - np.mean(vals <= 0.5 * o) - porosity, 1e-9, 2 * vals.max() + 1e-6)
    sign = 1 if kind == "upper" else -1
    return brentq(lambda o: 1 - np.mean(sign * f > 0.5 * o) - porosity, -2 * np.abs(f).max(), 2 * np.abs(f).max())


def triangles(family, cell, offset, n=48, kind="sheet"):
    """Closed triangle surface (m) of one cell, capped on the cell faces (for display / STL)."""
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))       # gyroid_tpms.py
    from gyroid_tpms import extract_surface
    c = np.asarray(cell, float)
    shape = np.maximum(np.round(n * c / c.max()).astype(int), 8)
    h = c / shape
    ax = [np.arange(k + 1) * hh for k, hh in zip(shape, h)]                       # nodes incl. faces
    P = np.stack(np.meshgrid(*ax, indexing="ij"), axis=-1)
    phi = -level_set(family, c, offset, kind)(P)                                   # > 0 inside
    phi = np.pad(phi, 1, constant_values=-1.0)                                     # caps on the faces
    tri = extract_surface(phi, h, level=0.0) - h
    return np.clip(tri, 0, c)


# ------------------------------------------------------------------ descriptors ----

def euler_characteristic(solid):
    """Euler number chi = V - E + F - C of the solid voxels (26-connected), periodic in x, y, z
    (from tpms_em.descriptors). For a sheet TPMS cell, genus = 1 - chi / 2."""
    s = np.asarray(solid, bool)

    def orr(shifts):
        out = np.zeros_like(s)
        for sh in shifts:
            out |= np.roll(s, sh, axis=(0, 1, 2))
        return int(out.sum())

    e = np.eye(3, dtype=int)
    C = int(s.sum())
    F = sum(orr([(0, 0, 0), tuple(e[a])]) for a in range(3))
    E = sum(orr([tuple(i * e[b] + j * e[c]) for i in (0, 1) for j in (0, 1)])
            for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)))
    V = orr([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    return V - E + F - C


def wall_thickness(solid, spacing):
    """Mean and std of the local wall thickness (m) on the distance-map ridge, periodic
    (from tpms_em.descriptors: t = 2 EDT - h/2 on non-flat local maxima)."""
    w = 2
    s = np.pad(np.asarray(solid, bool), w, mode="wrap")
    dist = ndimage.distance_transform_edt(s, sampling=spacing)
    ridge = np.zeros_like(s)
    for ax in range(3):
        a, b = np.roll(dist, 1, ax), np.roll(dist, -1, ax)
        ridge |= (dist >= a) & (dist >= b) & ((dist > a) | (dist > b))
    ridge &= s
    crop = (slice(w, -w),) * 3
    t = 2 * dist[crop][ridge[crop]] - 0.5 * min(spacing)
    return (float(t.mean()), float(t.std())) if t.size else (float("nan"), float("nan"))


def fabric(tri):
    """(area, <n_x^2>, <n_y^2>, <n_z^2>) of a triangle surface: the area-weighted mean of the
    squared normal components (sums to 1; 1/3 each for a cubic-symmetric cell). For field
    along a, walls with normals across a block it: a laminate has zeta = 1 - <n_a^2>."""
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    a2 = np.linalg.norm(cr, axis=1)
    keep = a2 > 0
    n = cr[keep] / a2[keep, None]
    w = a2[keep] / a2[keep].sum()
    return 0.5 * float(a2.sum()), *[float(w @ n[:, k] ** 2) for k in range(3)]


def interface_stats(family, cell, offset, kind="sheet", n=96):
    """(S_v L, (<n_x^2>, <n_y^2>, <n_z^2>)) of the solid-air interface from a marching-cubes
    surface of the level set (no caps on the cell faces). The area converges as h^2: within
    0.3 % of the conforming-mesh area at n = 96 for all six families."""
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))       # gyroid_tpms.py
    from gyroid_tpms import extract_surface
    c = np.asarray(cell, float)
    shape = np.maximum(np.round(n * c / c.max()).astype(int), 8)
    h = c / shape
    ax = [np.arange(k + 1) * hh for k, hh in zip(shape, h)]
    P = np.stack(np.meshgrid(*ax, indexing="ij"), axis=-1)
    tri = extract_surface(-level_set(family, c, offset, kind)(P), h, level=0.0)
    area, *nn = fabric(tri)
    return float(area / np.prod(c) * np.cbrt(np.prod(c))), tuple(nn)


def descriptors(family, cell, offset, kind="sheet", n=128):
    """Dimensionless descriptors of one cell: porosity, S_v * L, wall/L, chi and genus per cell,
    with L the geometric-mean cell size. The surface area comes from the level set's
    co-area formula (|grad f| on the zero level), not from voxel faces."""
    c = np.asarray(cell, float)
    L = float(np.cbrt(np.prod(c)))
    solid, h = occupancy(family, c, offset, n, kind)
    chi = euler_characteristic(solid)
    t_mean, t_std = wall_thickness(solid, h)
    # area density from the co-area formula: S_v = < |grad g| delta(g) >, g = level-set value
    ax = [(np.arange(k) + 0.5) * hh for k, hh in zip(solid.shape, h)]
    P = np.stack(np.meshgrid(*ax, indexing="ij"), axis=-1)
    g = level_set(family, c, offset, kind)(P)
    gx, gy, gz = np.gradient(np.pad(g, 1, mode="wrap"), *h)
    grad = np.sqrt(gx ** 2 + gy ** 2 + gz ** 2)[1:-1, 1:-1, 1:-1]
    eps = 1.5 * float(np.median(grad)) * float(min(h))              # smeared delta width in g units
    delta = np.where(np.abs(g) < eps, (1 + np.cos(np.pi * g / eps)) / (2 * eps), 0.0)
    S_v = float((grad * delta).mean())                               # 1/m
    return {
        "porosity": float(1 - solid.mean()),
        "S_v_L": S_v * L,
        "wall_L": t_mean / L, "wall_std_L": t_std / L,
        "chi_cell": chi, "genus_cell": 1 - chi / 2,
        "aspect_x": float(c[0] / L), "aspect_y": float(c[1] / L), "aspect_z": float(c[2] / L),
        "wall_mm": t_mean * 1e3,
    }
