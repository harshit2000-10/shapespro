"""Geometry of a loaded shape for the Shape analysis panel: size, porosity, surface, wall and
pore sizes, topology and tortuosity of the pore (air) and solid phases.

analyse(tri, cell, periodic, watertight) -> dict. Everything except volume and area is measured
on a voxelization (the 3-axis vote ShapeSpro simulates), so the voxel size is reported with it:
  - wall thickness / pore size: 2 x the distance map on its ridge (local thickness), per phase;
  - tortuosity per axis and phase, two kinds:
      geometric  tau_g = mean shortest path through the phase (26-neighbour voxel graph) from
                 one face of the box to the opposite one, over the straight distance;
      diffusive  tau = phi / (D_eff / D0), from a finite-volume conduction solve in the phase
                 (formation-factor tortuosity; for the solid it sets how well a conductive
                 filament carries current across the cell);
  - topology: solid bodies, closed (enclosed) pores, genus (per cell for a periodic cell).
A periodic cell wraps its faces for the distance map and the Euler number; an object does not.
"""
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse import csgraph
from scipy.sparse.linalg import cg

from . import paths  # noqa: F401  (puts femsolver on sys.path)
from femsolver import tpms
from femsolver.stl_lattice import voxelize_any

FINE_VOXELS = 2.0e6          # distance maps, topology
PATH_VOXELS = 2.4e5          # shortest paths and conduction solves (6 per shape)
AXES = "xyz"


def _grid(cell, target, n_max):
    h = max(float(cell.max()) / n_max, (float(np.prod(cell)) / target) ** (1 / 3))
    return np.maximum(np.round(cell / h).astype(int), 4)


def _caps(tri, cell):
    """Flat triangles on the box faces (cut and capped lattice cells), as in learn.shape_descriptors."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    cr = np.cross(b - a, c - a)
    nrm = np.abs(cr) / np.maximum(np.linalg.norm(cr, axis=1), 1e-300)[:, None]
    tol = 2e-3 * cell.max()
    cap = np.zeros(len(tri), bool)
    for ax in range(3):
        for plane in (0.0, cell[ax]):
            cap |= (nrm[:, ax] > 0.999) & np.all(np.abs(tri[:, :, ax] - plane) < tol, axis=1)
    return cap


def _local_thickness(phase, h, periodic, outside, max_levels=16):
    """Local thickness (m) of a phase, volume-weighted (Hildebrand & Rueegsegger): at each voxel the
    diameter of the largest ball inside the phase that covers it. Radii are scanned one voxel at a
    time (at most `max_levels` steps): a voxel lies in a ball of radius r when it is within r of a
    voxel at least r from the other phase. Beyond the box the phase repeats (periodic cell) or is
    `outside` (an object: the solid ends, the air goes on)."""
    if not phase.any():
        return None
    w = 2
    p = np.pad(phase, w, mode="wrap") if periodic else np.pad(phase, w, constant_values=outside)
    d = ndimage.distance_transform_edt(p, sampling=h)
    hm = float(min(h))
    lt = d.copy()                                  # every voxel is in its own ball
    rmax = float(d.max())
    n = int(min(max_levels, np.ceil(rmax / hm)))
    for r in np.linspace(rmax / n, rmax, n) if n else []:
        core = d >= r
        near = ndimage.distance_transform_edt(~core, sampling=h) <= r
        lt[near & p & (lt < r)] = r
    crop = (slice(w, -w),) * 3
    t = 2 * lt[crop][phase] - 0.5 * hm
    t = t[t > 0]
    if not t.size:
        return None
    return {"mean_mm": float(t.mean() * 1e3), "std_mm": float(t.std() * 1e3),
            "p5_mm": float(np.percentile(t, 5) * 1e3), "max_mm": float(t.max() * 1e3)}


def _label(mask, structure, periodic):
    """Connected components; a periodic cell joins pieces that meet across opposite faces."""
    lab, n = ndimage.label(mask, structure)
    if not periodic or n < 2:
        return lab, n
    a, b = [], []
    for ax in range(3):
        x, y = np.take(lab, 0, ax).ravel(), np.take(lab, -1, ax).ravel()
        ok = (x > 0) & (y > 0)
        a.append(x[ok])
        b.append(y[ok])
    a, b = np.concatenate(a), np.concatenate(b)
    G = sparse.coo_matrix((np.ones(len(a)), (a, b)), shape=(n + 1, n + 1))
    _, comp = csgraph.connected_components(G, directed=False)
    used = np.unique(comp[1:])
    remap = np.zeros(n + 1, np.int64)
    remap[1:] = np.searchsorted(used, comp[1:]) + 1
    return remap[lab], len(used)


def _interfaces(lab_s, lab_v, periodic):
    """Number of separate solid-air interface surfaces: distinct (solid piece, air region) pairs
    that touch across a voxel face."""
    pairs = set()
    for ax in range(3):
        for x, y in ((lab_s, lab_v), (lab_v, lab_s)):
            a = x if periodic else x[tuple(slice(0, -1) if i == ax else slice(None) for i in range(3))]
            b = np.roll(y, -1, ax) if periodic else y[tuple(slice(1, None) if i == ax else slice(None) for i in range(3))]
            ok = (a > 0) & (b > 0)
            key = (a[ok] if x is lab_s else b[ok]).astype(np.int64) * (int(lab_v.max()) + 1) + (b[ok] if x is lab_s else a[ok])
            pairs |= set(np.unique(key).tolist())
    return len(pairs)


def _spanning(phase, axis, structure):
    """Voxels of the phase connected to both box faces normal to `axis`."""
    lab, n = ndimage.label(phase, structure)
    if not n:
        return np.zeros_like(phase)
    lo = np.unique(np.take(lab, 0, axis))
    hi = np.unique(np.take(lab, -1, axis))
    keep = np.intersect1d(lo[lo > 0], hi[hi > 0])
    return np.isin(lab, keep)


def _geometric(phase, h, axis):
    """Mean shortest path through the phase from face to face along `axis` / straight distance."""
    ph = _spanning(phase, axis, np.ones((3, 3, 3)))
    if not ph.any():
        return None
    ph = np.moveaxis(ph, axis, 2)
    hh = np.asarray(h)[[a for a in range(3) if a != axis] + [axis]]
    idx = -np.ones(ph.shape, np.int64)
    n = int(ph.sum())
    idx[ph] = np.arange(n)
    rows, cols, wts = [], [], []
    for d in [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) > (0, 0, 0)]:
        sl_a = tuple(slice(max(0, -s), ph.shape[a] - max(0, s)) for a, s in enumerate(d))
        sl_b = tuple(slice(max(0, s), ph.shape[a] - max(0, -s)) for a, s in enumerate(d))
        both = ph[sl_a] & ph[sl_b]
        rows.append(idx[sl_a][both])
        cols.append(idx[sl_b][both])
        wts.append(np.full(int(both.sum()), float(np.linalg.norm(np.array(d) * hh))))
    inlet = idx[:, :, 0][ph[:, :, 0]]
    tiny = 1e-9 * float(hh.min())
    rows.append(np.full(len(inlet), n))
    cols.append(inlet)
    wts.append(np.full(len(inlet), tiny))
    G = sparse.coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(n + 1, n + 1)).tocsr()
    dist = csgraph.dijkstra(G, directed=False, indices=n)
    out = dist[idx[:, :, -1][ph[:, :, -1]]] - tiny
    out = out[np.isfinite(out)]
    L = (ph.shape[2] - 1) * hh[2]
    return float(out.mean() / L) if out.size and L > 0 else None


def _diffusive(phase, h, axis):
    """(D_eff / D0, tau = phi / (D_eff / D0)) of the phase along `axis`: finite volumes on the voxels
    (face conductance A / h between phase neighbours, potential 1 / 0 on the two end slices)."""
    phi = float(phase.mean())
    ph = np.moveaxis(_spanning(phase, axis, None), axis, 2)
    hh = np.asarray(h, float)[[a for a in range(3) if a != axis] + [axis]]
    nx, ny, nz = ph.shape
    if not ph.any() or nz < 3:
        return 0.0, None
    g = np.prod(hh) / hh ** 2                               # conductance of one face link per axis
    idx = -np.ones(ph.shape, np.int64)
    inner = ph.copy()
    inner[:, :, 0] = inner[:, :, -1] = False
    n = int(inner.sum())
    idx[inner] = np.arange(n)
    rows, cols, vals = [], [], []
    b = np.zeros(n)
    diag = np.zeros(n)
    zz = np.broadcast_to(np.arange(nz), ph.shape)
    for ax in range(3):
        sa, sb = [slice(None)] * 3, [slice(None)] * 3
        sa[ax], sb[ax] = slice(0, -1), slice(1, None)
        both = ph[tuple(sa)] & ph[tuple(sb)]
        ia, ib = idx[tuple(sa)][both], idx[tuple(sb)][both]
        za, zb = zz[tuple(sa)][both], zz[tuple(sb)][both]
        for i, j, zj in ((ia, ib, zb), (ib, ia, za)):
            m = i >= 0
            np.add.at(diag, i[m], g[ax])
            inside = m & (j >= 0)
            rows.append(i[inside])
            cols.append(j[inside])
            vals.append(np.full(int(inside.sum()), -g[ax]))
            np.add.at(b, i[m & (j < 0) & (zj == 0)], g[ax])     # neighbour on the V = 1 slice
    if n:
        A = sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                              shape=(n, n)).tocsr() + sparse.diags(diag)
        x0 = 1 - zz[inner] / (nz - 1)                        # start from the straight-through potential
        x, _ = cg(A, b, x0=x0, rtol=1e-6, maxiter=5000, M=sparse.diags(1 / np.maximum(diag, 1e-300)))
    else:
        x = np.zeros(0)
    V = np.zeros(ph.shape)
    V[:, :, 0] = 1.0
    V[inner] = x
    link = ph[:, :, 0] & ph[:, :, 1]
    flux = g[2] * float(link.sum() - V[:, :, 1][link].sum())
    ratio = flux * (nz - 1) * hh[2] / (nx * hh[0] * ny * hh[1])     # over the full box's conductance
    return ratio, (phi / ratio if ratio > 1e-9 else None)


def _euler(solid, periodic):
    return tpms.euler_characteristic(solid if periodic else np.pad(solid, 1))


def analyse(tri, cell, periodic=True, watertight=True):
    tri = np.asarray(tri, float)
    cell = np.asarray(cell, float)
    box = float(np.prod(cell))
    L = float(np.cbrt(box))
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    vol = abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum())) / 6
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    cap = _caps(tri, cell) if periodic else np.zeros(len(tri), bool)
    s_int = float(areas[~cap].sum())
    _, *nn = tpms.fabric(tri[~cap]) if (~cap).any() else (0, 1 / 3, 1 / 3, 1 / 3)

    shape = _grid(cell, FINE_VOXELS, 200)
    h = cell / shape
    solid = voxelize_any(tri, shape, np.zeros(3), cell, watertight)
    void = ~solid
    porosity = 1 - vol / box

    # topology: solid pieces (26-connected) and air regions (6-connected, the complement's match);
    # an object sits in open air (one outer region), a periodic cell joins across its faces
    lab_s, n_s = _label(solid, np.ones((3, 3, 3)), periodic)
    big = float(np.bincount(lab_s.ravel())[1:].max() / max(solid.sum(), 1)) if n_s else 0.0
    vpad = void if periodic else np.pad(void, 1, constant_values=True)
    lab_v, n_v = _label(vpad, None, periodic)
    if periodic:
        closed_ids = []                         # air of a periodic cell always reaches the next cell
    else:
        outer = lab_v[0, 0, 0]
        closed_ids = [i for i in range(1, n_v + 1) if i != outer]
        lab_v = lab_v[1:-1, 1:-1, 1:-1]
    shut = np.zeros(n_v + 1, bool)
    shut[closed_ids] = True
    closed = float(shut[lab_v].mean()) if closed_ids else 0.0
    chi = _euler(solid, periodic)
    if not periodic:
        lab_v = np.pad(lab_v, 1, constant_values=outer)
        lab_s = np.pad(lab_s, 1)
    n_if = _interfaces(lab_s, lab_v, periodic)
    # each closed interface surface of genus g adds 1 - g to chi(solid) = chi(boundary) / 2
    genus = n_if - chi

    wall = _local_thickness(solid, h, periodic, False)
    pore = _local_thickness(void, h, periodic, True)

    # tortuosity on a coarser grid (6 shortest-path and 6 conduction problems)
    pshape = _grid(cell, PATH_VOXELS, 96)
    ph = cell / pshape
    psolid = solid if np.array_equal(pshape, shape) else voxelize_any(tri, pshape, np.zeros(3), cell, watertight)
    tort = {}
    for name, phase in (("pore", ~psolid), ("solid", psolid)):
        rows = []
        for ax in range(3):
            g = _geometric(phase, ph, ax)
            ratio, tau = _diffusive(phase, ph, ax)
            rows.append({"axis": AXES[ax], "percolates": g is not None, "geometric": g, "diffusive": tau,
                         "conductance": ratio})
        tort[name] = rows

    S_v = s_int / box
    return {
        "periodic": bool(periodic),
        "size_mm": (cell * 1e3).tolist(), "box_mm3": box * 1e9, "solid_mm3": vol * 1e9, "void_mm3": (box - vol) * 1e9,
        "area_mm2": float(areas.sum() * 1e6), "interface_mm2": s_int * 1e6,
        "porosity": porosity, "porosity_voxels": float(void.mean()), "closed_porosity": closed,
        "open_porosity": float(void.mean()) - closed,
        "S_v_per_mm": S_v * 1e-3, "S_v_L": S_v * L,
        "specific_surface_per_mm": (s_int / vol * 1e-3) if vol > 0 else None,
        "hydraulic_diameter_mm": (4 * porosity / S_v * 1e3) if S_v > 0 else None,
        "wall": wall, "pore": pore,
        "solid_bodies": int(n_s), "largest_body_fraction": big, "closed_pores": len(closed_ids),
        "euler": int(chi), "interfaces": int(n_if), "genus": int(genus),
        "fabric": [float(x) for x in nn], "anisotropy": float(max(nn) / max(min(nn), 1e-9)),
        "tortuosity": tort,
        "voxel_um": float(h.max() * 1e6), "path_voxel_um": float(ph.max() * 1e6),
        "voxels": [int(x) for x in shape], "path_voxels": [int(x) for x in pshape],
    }
