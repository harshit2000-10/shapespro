"""Lattice samples from STL unit cells (e.g. nTop / TPMS exports).

A closed (watertight) STL is turned into an occupancy grid by ray parity:
rays along z through every (x, y) voxel column, and a voxel centre is inside
when an odd number of surface crossings lie below it. The grid is then tiled
periodically, giving an inside(points) test that `materials.solid_fraction`
can use to assign per-tet solid fractions. No surface meshing of the thin
walls is needed, and triangle soup (no shared-vertex connectivity) is fine.
"""
import numpy as np


def read_stl(path):
    """Triangles (n, 3, 3) from a binary or ASCII STL file."""
    with open(path, "rb") as fh:
        data = fh.read()
    if len(data) >= 84:
        n = int(np.frombuffer(data, dtype="<u4", count=1, offset=80)[0])
        if 84 + 50 * n == len(data):
            rec = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
            return np.frombuffer(data, dtype=rec, count=n, offset=84)["v"].astype(float)
    text = data.decode("ascii", errors="ignore").split()
    verts = [text[i + 1:i + 4] for i, tok in enumerate(text) if tok == "vertex"]
    return np.array(verts, dtype=float).reshape(-1, 3, 3)


def voxelize(triangles, shape, lo, hi):
    """Boolean occupancy (nx, ny, nz) of a closed triangle surface at voxel centres in the box [lo, hi]."""
    shape = np.asarray(shape)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    d = (hi - lo) / shape
    nx, ny, nz = shape
    # Offsets keep rays off triangle edges and vertices, where a ray would be counted
    # in two triangles (double crossing = wrong parity for the whole column). They must
    # be well above rounding error AND differ from each other, or rays on the voxel
    # diagonal x = y still graze the shared diagonal edge of axis-aligned faces.
    xc = lo[0] + (np.arange(nx) + 0.5) * d[0] + 0.0137 * d[0]
    yc = lo[1] + (np.arange(ny) + 0.5) * d[1] + 0.0291 * d[1]
    zc = lo[2] + (np.arange(nz) + 0.5) * d[2]

    t = triangles
    i0 = np.clip(np.ceil((t[:, :, 0].min(1) - xc[0]) / d[0]), 0, nx).astype(int)
    i1 = np.clip(np.floor((t[:, :, 0].max(1) - xc[0]) / d[0]), -1, nx - 1).astype(int)
    j0 = np.clip(np.ceil((t[:, :, 1].min(1) - yc[0]) / d[1]), 0, ny).astype(int)
    j1 = np.clip(np.floor((t[:, :, 1].max(1) - yc[0]) / d[1]), -1, ny - 1).astype(int)
    ni, nj = np.maximum(i1 - i0 + 1, 0), np.maximum(j1 - j0 + 1, 0)
    count = ni * nj

    hits = np.zeros((nx, ny, nz + 1), dtype=np.int32)
    chunk = 20000
    for s in range(0, len(t), chunk):
        sl = slice(s, s + chunk)
        c = count[sl]
        tri = np.repeat(np.arange(s, min(s + chunk, len(t))), c)
        local = np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)
        ii = i0[tri] + local // np.maximum(nj[tri], 1)
        jj = j0[tri] + local % np.maximum(nj[tri], 1)
        A, Bv, C = t[tri, 0], t[tri, 1], t[tri, 2]
        v0, v1 = Bv[:, :2] - A[:, :2], C[:, :2] - A[:, :2]
        v2 = np.column_stack([xc[ii], yc[jj]]) - A[:, :2]
        den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        ok = np.abs(den) > 1e-30
        den = np.where(ok, den, 1.0)
        u = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
        v = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
        inside = ok & (u >= 0) & (v >= 0) & (u + v <= 1)
        z = A[:, 2] + u * (Bv[:, 2] - A[:, 2]) + v * (C[:, 2] - A[:, 2])
        k = np.searchsorted(zc, z[inside], side="right")      # crossing lies below centres k, k+1, ...
        np.add.at(hits, (ii[inside], jj[inside], k), 1)
    return (np.cumsum(hits[:, :, :nz], axis=2) % 2) == 1


def voxelize_any(triangles, shape, lo, hi, watertight=True):
    """voxelize(), made robust for surfaces with holes or bad triangles.

    A closed surface uses rays along z only (exact parity). An open one is
    voxelized with rays along x, y and z and each voxel takes the majority vote,
    so one hole spoils a ray column in one direction only and is outvoted.
    """
    shape = np.asarray(shape)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    occ = voxelize(triangles, shape, lo, hi)
    if watertight:
        return occ
    votes = occ.astype(np.uint8)
    for perm, back in (((1, 2, 0), (2, 0, 1)), ((2, 0, 1), (1, 2, 0))):
        p = list(perm)
        votes += np.transpose(voxelize(triangles[..., p], shape[p], lo[p], hi[p]), back)
    return votes >= 2


def is_watertight(triangles):
    """(closed, open_edges): every edge shared by exactly two triangles, vertices merged at 1e-9."""
    v = triangles.reshape(-1, 3)
    scale = max(np.abs(v).max(), 1e-12)
    key = np.round(v / scale * 1e9).astype(np.int64)
    _, vid = np.unique(key, axis=0, return_inverse=True)
    vid = vid.reshape(-1, 3)
    # zero-area triangles (repeated vertex) add nothing; marching-cubes caps contain many
    vid = vid[(vid[:, 0] != vid[:, 1]) & (vid[:, 1] != vid[:, 2]) & (vid[:, 0] != vid[:, 2])]
    e = np.sort(np.concatenate([vid[:, [0, 1]], vid[:, [1, 2]], vid[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    bad = int((counts != 2).sum())
    return bad == 0, bad


class PeriodicLattice:
    """inside(points) test for a unit cell repeated periodically from `origin`.

    `region` (optional) is a function points -> bool that limits the lattice,
    e.g. to the sample slab. With periodic=False the grid is one whole object
    (no wrap-around when smoothing for surface normals); give a region that
    keeps it to a single copy.
    """

    def __init__(self, occupancy, cell_size, origin=(0.0, 0.0, 0.0), region=None, periodic=True):
        self.occ = np.asarray(occupancy, dtype=bool)
        self.cell = np.broadcast_to(np.asarray(cell_size, float), (3,))
        self.origin = np.asarray(origin, float)
        self.region = region
        self.periodic = periodic

    @property
    def solid_fraction(self):
        return self.occ.mean()

    def _index(self, p):
        u = np.mod((p - self.origin) / self.cell, 1.0)
        idx = np.minimum((u * self.occ.shape).astype(int), np.array(self.occ.shape) - 1)
        return idx[..., 0], idx[..., 1], idx[..., 2]

    def __call__(self, p):
        inside = self.occ[self._index(p)]
        return inside & self.region(p) if self.region is not None else inside

    def surface_normals(self, smoothing):
        """Function points -> (..., 3) gradient of the indicator smoothed over `smoothing` metres.

        It is non-zero within about `smoothing` of a wall surface and points
        across the wall, as `materials.subcell_permittivity` needs.
        """
        from scipy.ndimage import gaussian_filter
        voxel = self.cell / np.array(self.occ.shape)
        smooth = gaussian_filter(self.occ.astype(np.float32), sigma=smoothing / voxel,
                                 mode="wrap" if self.periodic else "constant")
        grads = [np.gradient(smooth, axis=i) / voxel[i] for i in range(3)]

        def gradient(p):
            ijk = self._index(p)
            g = np.stack([gi[ijk] for gi in grads], axis=-1)
            return g * self.region(p)[..., None] if self.region is not None else g
        return gradient


def lattice_from_triangles(tri, resolution=128, origin=(0.0, 0.0, 0.0), region=None, periodic=True,
                           voxel=None, watertight=None, box=None):
    """PeriodicLattice from a triangle surface (n, 3, 3) of one unit cell (or one object), in metres.

    The grid has `resolution` voxels along the longest side, or cubes of edge `voxel` (m).
    Open surfaces (watertight False; checked when None) use the 3-axis majority vote.
    `box` = (lo, hi) sets the cell explicitly (default: the triangles' bounding box), e.g.
    the common cell of several bodies that each get their own lattice.
    """
    lo, hi = tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0)
    if box is not None:
        lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
    cell = hi - lo
    if voxel:
        shape = np.maximum(np.ceil(cell / voxel - 1e-9).astype(int), 1)
    else:
        shape = np.maximum(np.round(resolution * cell / cell.max()).astype(int), 1)
    if watertight is None:
        watertight = is_watertight(tri)[0]
    occ = voxelize_any(tri, shape, lo, hi, watertight)
    # Volume of the closed surface (divergence theorem) to check the voxelization.
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    volume = abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6
    info = {"cell_size": cell, "triangles": len(tri), "grid": tuple(int(n) for n in shape),
            "voxel_fraction": occ.mean(), "surface_fraction": volume / np.prod(cell),
            "watertight": bool(watertight)}
    return PeriodicLattice(occ, cell, origin, region, periodic), info
