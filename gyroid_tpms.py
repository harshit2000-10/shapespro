#!/usr/bin/env python3
"""
gyroid_tpms.py -- solid (network) and sheet (double) TPMS generator.

Both variants come from the same implicit function f(x,y,z); only the
solid-indicator field phi differs (solid is phi >= 0):

    solid  phi = t - f                  ->  f <= t      one solid labyrinth, one void
    sheet  phi = t**2 - f**2            ->  |f| <= t    one wall, two disjoint voids
    sheet  phi = h/2 - |f| / |grad f|   ->  approximately constant wall thickness h
    (uniform)

Requires numpy only. scikit-image's marching_cubes is used if importable,
otherwise a built-in marching-tetrahedra runs instead.

    python gyroid_tpms.py                       # solid + sheet gyroid at 20% density
    python gyroid_tpms.py --type sheet --density 0.15 --cells 3 --cell 10 --res 50
    python gyroid_tpms.py --type sheet --uniform-thickness --thickness 0.6
    python gyroid_tpms.py --surface diamond --type solid --level 0.0
"""

import argparse
import numpy as np

# ---------------------------------------------------------------- surfaces --

def gyroid(x, y, z, k):
    return (np.sin(k*x)*np.cos(k*y) + np.sin(k*y)*np.cos(k*z)
            + np.sin(k*z)*np.cos(k*x))

def schwarz_p(x, y, z, k):
    return np.cos(k*x) + np.cos(k*y) + np.cos(k*z)

def diamond(x, y, z, k):
    return (np.sin(k*x)*np.sin(k*y)*np.sin(k*z)
            + np.sin(k*x)*np.cos(k*y)*np.cos(k*z)
            + np.cos(k*x)*np.sin(k*y)*np.cos(k*z)
            + np.cos(k*x)*np.cos(k*y)*np.sin(k*z))

SURFACES = {"gyroid": gyroid, "schwarz_p": schwarz_p, "diamond": diamond}

# f is bounded by ~1.5 (gyroid, diamond) and 3.0 (Schwarz P); bracket generously
LEVEL_RANGE = {"gyroid": 1.6, "schwarz_p": 3.1, "diamond": 1.6}

# ------------------------------------------------------------------- field --

def sample_field(surface, cell, cells, res):
    """Sample f on a regular grid. Returns f, spacing, box size."""
    fn = SURFACES[surface]
    k = 2.0 * np.pi / cell
    n = [c * res + 1 for c in cells]                    # inclusive of far face
    box = np.array([c * cell for c in cells], float)
    axes = [np.linspace(0.0, box[d], n[d]) for d in range(3)]
    x, y, z = np.meshgrid(*axes, indexing="ij")
    spacing = box / (np.array(n) - 1)
    return fn(x, y, z, k), spacing, box


def phi_solid(f, gmag, t):
    return t - f

def phi_sheet(f, gmag, t):
    return t*t - f*f

def phi_sheet_uniform(f, gmag, h):
    """|f|/|grad f| approximates the signed distance to the surface."""
    return 0.5*h - np.abs(f) / gmag


def voxel_density(phi):
    return float(np.count_nonzero(phi >= 0.0)) / phi.size


def solve_level(f, gmag, phi_fn, target, lo, hi, tol=2e-4, iters=60):
    """Bisect the level-set parameter for a target relative density."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        rho = voxel_density(phi_fn(f, gmag, mid))
        if abs(rho - target) < tol:
            return mid, rho
        if rho < target:
            lo = mid
        else:
            hi = mid
    mid = 0.5 * (lo + hi)
    return mid, voxel_density(phi_fn(f, gmag, mid))

# --------------------------------------------------- isosurface extraction --

_CUBE = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                  [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=np.int64)

# Kuhn decomposition: 6 tetrahedra sharing the 0-6 body diagonal. It is
# face-conforming under translation, so neighbouring cubes always agree on how
# their shared face is split -- that is what keeps the mesh watertight.
_TETS = np.array([[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6],
                  [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]], dtype=np.int64)


def _interp(v, p, ia, ib, level):
    rows = np.arange(v.shape[0])
    va, vb = v[rows, ia], v[rows, ib]
    pa, pb = p[rows, ia], p[rows, ib]
    d = vb - va
    d = np.where(np.abs(d) < 1e-30, 1e-30, d)
    w = (level - va) / d
    return pa + w[:, None] * (pb - pa)


def marching_tetrahedra(phi, spacing, level=0.0):
    """Pure-numpy isosurface extraction. Returns triangles, shape (n, 3, 3)."""
    nx, ny, nz = phi.shape
    c = np.empty((8, nx-1, ny-1, nz-1), dtype=np.float64)
    for m, (a, b, d) in enumerate(_CUBE):
        c[m] = phi[a:nx-1+a, b:ny-1+b, d:nz-1+d]

    inside = c >= level
    cnt = inside.sum(axis=0)
    ii, jj, kk = np.nonzero((cnt > 0) & (cnt < 8))          # active cubes only
    if ii.size == 0:
        return np.zeros((0, 3, 3))

    V = c[:, ii, jj, kk].T                                   # (M, 8)
    base = np.stack([ii, jj, kk], axis=1).astype(np.float64)
    P = (base[:, None, :] + _CUBE[None, :, :]) * spacing     # (M, 8, 3)

    tv = V[:, _TETS].reshape(-1, 4)                          # (6M, 4)
    tp = P[:, _TETS].reshape(-1, 4, 3)
    ins = tv >= level
    ni = ins.sum(axis=1)
    keep = (ni > 0) & (ni < 4)
    tv, tp, ins, ni = tv[keep], tp[keep], ins[keep], ni[keep]

    # a point known to lie inside the solid, used to orient triangles outward
    ref = (tp * ins[..., None]).sum(axis=1) / ni[:, None]

    tris, refs = [], []

    # 1 or 3 vertices inside -> one triangle, cutting off the minority vertex
    m3 = (ni == 1) | (ni == 3)
    if np.any(m3):
        v, p, s = tv[m3], tp[m3], ins[m3]
        n3 = v.shape[0]
        minority = np.where((ni[m3] == 1)[:, None], s, ~s)   # exactly one True
        lone = np.argmax(minority, axis=1)
        idx = np.tile(np.arange(4), (n3, 1))
        other = idx[idx != lone[:, None]].reshape(n3, 3)
        tris.append(np.stack([_interp(v, p, lone, other[:, i], level)
                              for i in range(3)], axis=1))
        refs.append(ref[m3])

    # 2 vertices inside -> a quad, split into two triangles
    m4 = ni == 2
    if np.any(m4):
        v, p, s = tv[m4], tp[m4], ins[m4]
        pin = np.nonzero(s)[1].reshape(-1, 2)                # inside pair p, q
        out = np.nonzero(~s)[1].reshape(-1, 2)               # outside pair r, s
        A = _interp(v, p, pin[:, 0], out[:, 0], level)
        B = _interp(v, p, pin[:, 0], out[:, 1], level)
        C = _interp(v, p, pin[:, 1], out[:, 1], level)
        D = _interp(v, p, pin[:, 1], out[:, 0], level)
        tris.append(np.stack([A, B, C], axis=1))
        tris.append(np.stack([A, C, D], axis=1))
        refs.append(ref[m4])
        refs.append(ref[m4])

    T = np.concatenate(tris, axis=0)
    R = np.concatenate(refs, axis=0)

    nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    outward = T.mean(axis=1) - R
    flip = np.einsum("ij,ij->i", nrm, outward) < 0.0
    T[flip] = T[flip][:, ::-1]
    return T


def extract_surface(phi, spacing, level=0.0):
    try:
        from skimage import measure
    except ImportError:
        return marching_tetrahedra(phi, spacing, level)
    verts, faces, _, _ = measure.marching_cubes(phi, level=level,
                                                spacing=tuple(spacing))
    return verts[faces]

# ------------------------------------------------------------- mesh output --

def signed_volume(tris):
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def triangle_areas(tris):
    return 0.5 * np.linalg.norm(
        np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)


def write_stl(path, tris, name="tpms"):
    n = tris.shape[0]
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.divide(nrm, ln, out=np.zeros_like(nrm), where=ln > 0)

    rec = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("a", "<u2")])
    assert rec.itemsize == 50
    data = np.zeros(n, dtype=rec)
    data["n"] = nrm
    data["v"] = tris
    with open(path, "wb") as fh:
        fh.write(name.encode()[:80].ljust(80, b"\0"))
        fh.write(np.uint32(n).tobytes())
        fh.write(data.tobytes())

# -------------------------------------------------------------- generation --

OUTSIDE = -1.0e6          # pad value; puts the cap on the box face to ~1e-6 dx


def build(surface, kind, cell, cells, res, density=None, level=None,
          uniform=False, thickness=None, verbose=True):
    f, spacing, box = sample_field(surface, cell, cells, res)

    gmag = None
    if kind == "sheet":
        g = np.gradient(f, spacing[0], spacing[1], spacing[2], edge_order=2)
        gmag = np.maximum(np.sqrt(g[0]**2 + g[1]**2 + g[2]**2), 1e-9)

    if kind == "sheet" and uniform:
        phi_fn, lo, hi = phi_sheet_uniform, 0.0, float(cell)
        param_name = "wall thickness h"
    elif kind == "sheet":
        phi_fn, lo, hi = phi_sheet, 0.0, LEVEL_RANGE[surface]
        param_name = "level t"
    else:
        R = LEVEL_RANGE[surface]
        phi_fn, lo, hi = phi_solid, -R, R
        param_name = "level t"

    if thickness is not None and kind == "sheet" and uniform:
        param, rho_vox = thickness, voxel_density(phi_fn(f, gmag, thickness))
    elif level is not None:
        param, rho_vox = level, voxel_density(phi_fn(f, gmag, level))
    else:
        param, rho_vox = solve_level(f, gmag, phi_fn, density, lo, hi)

    phi = np.pad(phi_fn(f, gmag, param), 1, mode="constant",
                 constant_values=OUTSIDE)

    tris = extract_surface(phi, spacing, level=0.0)
    tris -= spacing                                   # undo the 1-voxel pad
    np.clip(tris, 0.0, box, out=tris)                 # flatten caps onto faces

    if signed_volume(tris) < 0.0:                     # global orientation check
        tris = tris[:, ::-1]

    # Collapsing the caps onto the box faces leaves some zero-area facets.
    # They are kept on purpose: deleting them would tear the cap open, and
    # every slicer ignores them. They add nothing to volume or area.
    areas = triangle_areas(tris)
    n_degen = int(np.count_nonzero(areas <= 1e-12))

    vol = signed_volume(tris)
    bulk = float(np.prod(box))

    # surface area excluding the flat caps on the six box faces
    on_face = np.zeros(tris.shape[0], dtype=bool)
    for d in range(3):
        for plane in (0.0, box[d]):
            on_face |= np.all(np.abs(tris[:, :, d] - plane) < 1e-9, axis=1)
    area_int = float(areas[~on_face].sum())

    # Mean wall thickness. For a sheet, area_int counts both faces of the wall,
    # so t_wall = 2 * volume / area. Meaningless for a solid network.
    t_wall = 2.0 * vol / area_int if (kind == "sheet" and area_int > 0) else None

    info = dict(surface=surface, kind=kind + ("/uniform" if uniform else ""),
                param_name=param_name, param=param, rho_voxel=rho_vox,
                rho_mesh=vol / bulk, volume=vol, box=box, triangles=len(tris),
                area_internal=area_int, ssa=area_int / bulk, t_wall=t_wall,
                degenerate=n_degen, dx=float(spacing[0]),
                vox_per_wall=(t_wall / spacing[0]) if t_wall else None)
    if verbose:
        report(info)
    return tris, info


def report(i):
    b = i["box"]
    print(f"  {i['surface']} / {i['kind']}")
    print(f"    box                 {b[0]:.2f} x {b[1]:.2f} x {b[2]:.2f} mm")
    print(f"    {i['param_name']:<18}  {i['param']:+.5f}")
    print(f"    rel. density        {i['rho_voxel']:.4f} (voxel)   "
          f"{i['rho_mesh']:.4f} (mesh)")
    print(f"    solid volume        {i['volume']:.2f} mm^3")
    print(f"    internal area       {i['area_internal']:.1f} mm^2  ->  "
          f"{i['ssa']:.4f} mm^-1 specific")
    if i["t_wall"]:
        print(f"    mean wall thickness {i['t_wall']:.3f} mm  "
              f"({i['vox_per_wall']:.1f} voxels)")
        if i["vox_per_wall"] < 6.0:
            print("    WARNING: wall spans < 6 voxels; raise --res or the mesh "
                  "volume will read low")
    print(f"    triangles           {i['triangles']}  "
          f"({i['degenerate']} zero-area cap facets)")

# -------------------------------------------------------------------- main --

def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--surface", default="gyroid", choices=sorted(SURFACES))
    ap.add_argument("--type", dest="kind", default="both",
                    choices=["solid", "sheet", "both"])
    ap.add_argument("--cell", type=float, default=10.0,
                    help="unit cell size in mm (default 10)")
    ap.add_argument("--cells", type=int, nargs="+", default=[2],
                    help="cell count, 1 or 3 values (default 2)")
    ap.add_argument("--res", type=int, default=40,
                    help="voxels per unit cell (default 40)")
    ap.add_argument("--density", type=float, default=0.20,
                    help="target relative density (default 0.20)")
    ap.add_argument("--level", type=float, default=None,
                    help="use this level-set value instead of a density target")
    ap.add_argument("--uniform-thickness", action="store_true",
                    help="sheet only: near-constant wall thickness")
    ap.add_argument("--thickness", type=float, default=None,
                    help="explicit wall thickness in mm, with --uniform-thickness")
    ap.add_argument("--out", default=None, help="output .stl path")
    a = ap.parse_args()

    cells = a.cells * 3 if len(a.cells) == 1 else a.cells[:3]
    kinds = ["solid", "sheet"] if a.kind == "both" else [a.kind]

    for kind in kinds:
        uniform = a.uniform_thickness and kind == "sheet"
        tris, info = build(a.surface, kind, a.cell, cells, a.res,
                           density=a.density, level=a.level, uniform=uniform,
                           thickness=a.thickness)
        out = a.out if (a.out and len(kinds) == 1) \
            else f"tpms_{a.surface}_{kind}{'_uniform' if uniform else ''}.stl"
        write_stl(out, tris, f"{a.surface}_{kind}")
        print(f"    wrote               {out}\n")


if __name__ == "__main__":
    main()
