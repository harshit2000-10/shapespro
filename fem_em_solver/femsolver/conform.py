"""Conforming tetrahedral meshes of arbitrary shapes by level-set cutting ("cut-cell" meshing).

Sub-cell averaging (materials.py) gives each element a mixed permittivity when a wall
passes through it, which carries an error that only slowly shrinks with the mesh size
(see examples/lattice_benchmark.py). Here the elements are cut instead, so that their
faces follow the material interface and every element holds one material:

  1. a signed distance phi (negative inside) of each body, from its voxels
     (sdf_lattice): any closed or open surface, tiled lattices, clipped cells, objects;
  2. phi at the mesh nodes; nodes very close to the surface are snapped onto it (phi = 0)
     so that no sliver elements appear;
  3. every tet in which phi changes sign is split along the zero level (linear
     interpolation on its edges) into sub-tets: one tet + one prism, or two prisms,
     or tet/pyramid pieces when a node lies on the surface. Prisms and pyramids are
     split along the face diagonals through their lowest global node index, so the
     sub-tets of neighbouring elements always share faces exactly (conforming).

The interface is the piecewise-linear zero level of phi on the (refined) mesh: its
geometric error is O(h^2 / curvature radius); walls must be thicker than about two
elements near the interface to survive (mesh sizing: interface_size()).
"""
import numpy as np

# -------------------------------------------------------------- distance fields --


def sdf_lattice(lattice):
    """Signed distance (m, negative inside) of a PeriodicLattice, as a function of points.

    From the exact Euclidean distance transform of its voxel grid (inside and outside),
    interpolated trilinearly; periodic lattices wrap, objects are padded with air. The
    lattice's region (if any) is NOT applied.
    """
    from scipy.ndimage import distance_transform_edt, map_coordinates
    occ = lattice.occ
    voxel = lattice.cell / np.array(occ.shape)
    pad = 0 if lattice.periodic else 2
    if lattice.periodic:
        # distances across the cell faces: a wrapped margin is enough, since only distances
        # near the walls matter (cutting, mesh sizing); far values are just lower bounds
        m = max(8, min(occ.shape) // 8)
        g = np.pad(occ, m, mode="wrap")
        sl = tuple(slice(m, m + k) for k in occ.shape)
        d_out = distance_transform_edt(~g, sampling=voxel)[sl]
        d_in = distance_transform_edt(g, sampling=voxel)[sl]
        g = occ
    else:
        g = np.pad(occ, pad, constant_values=False)
        d_out = distance_transform_edt(~g, sampling=voxel)
        d_in = distance_transform_edt(g, sampling=voxel)
    # voxel centres: the surface lies half a voxel between an inside and an outside centre
    phi = np.where(g, -(d_in - 0.5 * voxel.min()), d_out - 0.5 * voxel.min()).astype(np.float64)
    shape = np.array(phi.shape)

    def fn(p):
        p = np.asarray(p, float)
        u = (p - lattice.origin) / voxel - 0.5 + pad           # continuous voxel index
        if lattice.periodic:
            u = np.mod(u, np.array(occ.shape))
            mode = "grid-wrap"
        else:
            mode = "nearest"
        flat = u.reshape(-1, 3).T
        vals = map_coordinates(phi, flat, order=1, mode=mode)
        if not lattice.periodic:                               # beyond the padded grid: outside
            far = np.any((flat < 0) | (flat > (shape - 1)[:, None]), axis=0)
            vals = np.where(far, np.abs(vals) + voxel.min(), vals)
        return vals.reshape(p.shape[:-1])
    return fn


def wall_thickness(lattice, quantile=0.9):
    """Typical wall thickness (m): twice the inscribed radius at the walls' mid-surface."""
    from scipy.ndimage import distance_transform_edt, maximum_filter
    occ = lattice.occ
    if not occ.any():
        return 0.0
    voxel = lattice.cell / np.array(occ.shape)
    d = distance_transform_edt(np.pad(occ, 1, mode="wrap" if lattice.periodic else "constant"), sampling=voxel)
    d = d[1:-1, 1:-1, 1:-1]
    ridge = (d == maximum_filter(d, size=3)) & occ               # medial points
    return float(2 * np.quantile(d[ridge], quantile)) if ridge.any() else float(2 * d.max())


# ------------------------------------------------------------------- cutting ----

def _prism(v):
    """Split a prism (v0, v1, v2 bottom; v3, v4, v5 top, v[i+3] above v[i]) into 3 tets,
    using the diagonals through the lowest index on each quad face (Dompierre et al. 1999)."""
    v = list(v)
    k = int(np.argmin(v))
    if k >= 3:                                                   # put the minimum on the bottom
        v = v[3:] + v[:3]
        k -= 3
    v = [v[(k + i) % 3] for i in range(3)] + [v[3 + (k + i) % 3] for i in range(3)]
    v0, v1, v2, v3, v4, v5 = v
    if min(v1, v5) < min(v2, v4):
        return [(v0, v1, v2, v5), (v0, v1, v5, v4), (v0, v4, v5, v3)]
    return [(v0, v1, v2, v4), (v0, v4, v2, v5), (v0, v4, v5, v3)]


def _pyramid(q, apex):
    """Split a pyramid (base q0..q3 in cyclic order, apex) along the base diagonal through
    the lowest index."""
    q0, q1, q2, q3 = q
    if min(q0, q2) < min(q1, q3):
        return [(q0, q1, q2, apex), (q0, q2, q3, apex)]
    return [(q1, q2, q3, apex), (q1, q3, q0, apex)]


def cut_mesh(nodes, tets, phi, snap=0.1, phi_fn=None):
    """Split the tets crossed by the zero level of phi (node values) so the mesh conforms to it.

    Returns (nodes, tets, parent, inside): new node coordinates (old nodes first), the new
    tets, the index of each new tet's original tet, and whether it lies in phi < 0.
    Cut points closer than `snap` (fraction of the edge) to a node move that node's phi
    to 0, i.e. the surface passes through the node instead of creating a sliver.
    Uncut tets with a node ON the surface are ambiguous where the surface has an edge
    or meets a face of the mesh (e.g. a block's face on a guide wall makes phi = 0 on the
    whole wall): with `phi_fn` they are classified by phi at their centroid instead.
    """
    nodes = np.asarray(nodes, float)
    tets = np.asarray(tets, np.int64)
    phi = np.array(phi, float)
    # snapping: an edge whose zero lies within `snap` of one end puts that end on the surface
    e = np.concatenate([tets[:, [0, 1]], tets[:, [0, 2]], tets[:, [0, 3]], tets[:, [1, 2]], tets[:, [1, 3]], tets[:, [2, 3]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    fa, fb = phi[e[:, 0]], phi[e[:, 1]]
    cross = fa * fb < 0
    t = np.where(cross, fa / np.where(cross, fa - fb, 1.0), 0.5)
    phi[e[cross & (t < snap), 0]] = 0.0
    phi[e[cross & (t > 1 - snap), 1]] = 0.0

    s = np.sign(phi[tets])                                       # -1 inside, +1 outside, 0 on
    neg, pos = (s < 0).sum(1), (s > 0).sum(1)
    cut = (neg > 0) & (pos > 0)
    keep = ~cut
    out_tets = [tets[keep]]
    parent = [np.flatnonzero(keep)]
    # uncut tets: inside if no node is outside (all <= 0 and at least one < 0, or all 0 -> centroid)
    inside_keep = (pos[keep] == 0) & ((neg[keep] > 0) | (np.abs(phi[tets[keep]]).sum(1) == 0))
    if phi_fn is not None:
        amb = np.any(s[keep] == 0, axis=1)
        if amb.any():
            inside_keep[amb] = phi_fn(nodes[tets[keep][amb]].mean(axis=1)) < 0
    inside = [inside_keep]

    new_pts, edge_id = [], {}
    n0 = len(nodes)

    def cpoint(a, b):
        key = (a, b) if a < b else (b, a)
        idx = edge_id.get(key)
        if idx is None:
            fa_, fb_ = phi[a], phi[b]
            w = fa_ / (fa_ - fb_)
            new_pts.append(nodes[a] + w * (nodes[b] - nodes[a]))
            idx = edge_id[key] = n0 + len(new_pts) - 1
        return idx

    sub, par, ins = [], [], []
    for k in np.flatnonzero(cut):
        v = tets[k]
        sv = s[k]
        N = [int(x) for x, q in zip(v, sv) if q < 0]
        P = [int(x) for x, q in zip(v, sv) if q > 0]
        Z = [int(x) for x, q in zip(v, sv) if q == 0]
        pieces = []                                              # (vertices, inside)
        if len(Z) == 0 and (len(N) == 1 or len(P) == 1):
            lone, others, lone_in = (N[0], P, True) if len(N) == 1 else (P[0], N, False)
            c = [cpoint(lone, w) for w in others]
            pieces.append(((lone, c[0], c[1], c[2]), lone_in))
            pieces += [(t4, not lone_in) for t4 in _prism((c[0], c[1], c[2], others[0], others[1], others[2]))]
        elif len(Z) == 0:                                        # 2 - 2
            a, b = N
            c_, d = P
            pac, pad, pbc, pbd = cpoint(a, c_), cpoint(a, d), cpoint(b, c_), cpoint(b, d)
            pieces += [(t4, True) for t4 in _prism((a, pac, pad, b, pbc, pbd))]
            pieces += [(t4, False) for t4 in _prism((c_, pac, pbc, d, pad, pbd))]
        elif len(Z) == 1:                                        # 1 - 2 or 2 - 1 with a node on the surface
            z = Z[0]
            lone, (w1, w2), lone_in = (N[0], P, True) if len(N) == 1 else (P[0], N, False)
            p1, p2 = cpoint(lone, w1), cpoint(lone, w2)
            pieces.append(((lone, z, p1, p2), lone_in))
            pieces += [(t4, not lone_in) for t4 in _pyramid((p1, w1, w2, p2), z)]
        else:                                                    # 1 - 1 with two nodes on the surface
            z1, z2 = Z
            p = cpoint(N[0], P[0])
            pieces += [((N[0], z1, z2, p), True), ((P[0], z1, z2, p), False)]
        for t4, inn in pieces:
            sub.append(t4)
            par.append(k)
            ins.append(inn)
    if sub:
        out_tets.append(np.array(sub, np.int64))
        parent.append(np.array(par, np.int64))
        inside.append(np.array(ins, bool))
    all_nodes = np.vstack([nodes] + ([np.array(new_pts)] if new_pts else []))
    T = np.vstack(out_tets)
    # drop zero-volume pieces (all four nodes on the surface plane after snapping)
    p = all_nodes[T]
    vol = np.abs(np.einsum("ij,ij->i", p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]))) / 6
    ok = vol > 1e-12 * np.median(vol)
    return all_nodes, T[ok], np.concatenate(parent)[ok], np.concatenate(inside)[ok]


# ----------------------------------------------------- periodic unit cells (Floquet) --

def _periodic_classes(nodes, lo, hi, axes=(0, 1)):
    """(class of each node, lowest node index of each class): nodes that are translates of each other by the
    cell (lo, hi: its x-y corners) along the periodic `axes` (x and / or y) share a class."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    tol = 1e-7 * float(max(hi - lo))
    w = np.array(nodes, float)
    for ax in axes:
        w[np.abs(w[:, ax] - hi[ax]) < tol, ax] = lo[ax]
    _, rep = np.unique(np.round((w - w.min(axis=0)) / tol).astype(np.int64), axis=0, return_inverse=True)
    rep = rep.ravel()
    first = np.empty(int(rep.max()) + 1, np.int64)
    first[rep[::-1]] = np.arange(len(nodes))[::-1]
    return rep, first


def _renumber(nodes, tets):
    """Nodes sorted by (z, y, x): two nodes of a face x = const or y = const then keep their order when the face
    is translated to the opposite side of the cell (what the diagonals of a later cut, and floquet.FloquetCell,
    which pairs edges and faces by their sorted nodes, need)."""
    order = np.lexsort((nodes[:, 0], nodes[:, 1], nodes[:, 2]))
    rank = np.empty(len(nodes), np.int64)
    rank[order] = np.arange(len(nodes))
    return nodes[order], rank[tets]


def cut_mesh_periodic(nodes, tets, phi_fn, lo, hi, snap=0.1, shift=0.0, axes=(0, 1)):
    """cut_mesh along phi_fn = shift for a mesh whose faces x = lo/hi and y = lo/hi are translates of each other
    (a structured box mesh, numbered by _renumber or box_mesh), keeping them so: translated nodes get one phi
    value and are snapped together, so the cut points on opposite faces are translates as well, and the face
    diagonals agree because they go through the lowest node index, whose order a translation preserves."""
    nodes = np.asarray(nodes, float)
    rep, first = _periodic_classes(nodes, lo, hi, axes)
    fn = (lambda p: phi_fn(p) - shift) if shift else phi_fn
    phi = np.asarray(fn(nodes), float)[first[rep]]
    e = np.concatenate([tets[:, [0, 1]], tets[:, [0, 2]], tets[:, [0, 3]], tets[:, [1, 2]], tets[:, [1, 3]], tets[:, [2, 3]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    fa, fb = phi[e[:, 0]], phi[e[:, 1]]
    cross = fa * fb < 0
    t = np.where(cross, fa / np.where(cross, fa - fb, 1.0), 0.5)
    hit = np.zeros(len(first), bool)
    hit[rep[e[cross & (t < snap), 0]]] = True
    hit[rep[e[cross & (t > 1 - snap), 1]]] = True
    phi[hit[rep]] = 0.0
    return cut_mesh(nodes, tets, phi, snap=0.0, phi_fn=fn)


def _tet_volume(nodes, tets):
    P = nodes[tets]
    return np.abs(np.einsum("ti,ti->t", np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), P[:, 3] - P[:, 0])) / 6


VOLUME_TOL = 2e-3             # cut_cell: the meshed volume of a body is matched to its true volume within this


def cut_cell(nodes, tets, labels, bodies, lo, hi, h, snap=0.1, axes=(0, 1)):
    """Conforming mesh of a periodic unit cell: the structured mesh (nodes, tets) cut along each body, periodic
    in x and y (cut_mesh_periodic).

    bodies: [(phi_fn, label, volume or None)] applied in order (later bodies win); labels: the label of each tet
    before the cut. The cut surface is flat inside an element, so a convex body loses volume (a sphere at 8
    elements per cell: 6 %), which biases the result more than anything else at these mesh sizes. With a volume
    given, the level that is cut is shifted (a secant search, at most +-h/2) until the meshed body has that
    volume within VOLUME_TOL: on a sphere lattice (eps 6 - 2j, metal-backed, normal incidence) the reflectance
    was then 0.820 / 0.824 / 0.826 / 0.826 at 4 / 6 / 8 / 10 elements per cell, against 0.867 / 0.844 / 0.840
    unmatched and 0.758 / 0.799 / 0.814 / 0.817 with sub-cell averaging.
    axes: the periodic directions ((0,) for a half cell whose y faces are mirror planes, floquet.MirrorPair).
    Returns (nodes, tets, labels, stats), stats: one {"label", "shift", "volume", "target"} per body."""
    nodes, tets = _renumber(np.asarray(nodes, float), np.asarray(tets, np.int64))
    labels = np.asarray(labels, int)
    stats = []
    for phi_fn, lab, target in bodies:
        def cut(shift, nodes=nodes, tets=tets):
            n2, t2, parent, inside = cut_mesh_periodic(nodes, tets, phi_fn, lo, hi, snap, shift, axes)
            return n2, t2, parent, inside, float(_tet_volume(n2, t2)[inside].sum())
        best, d_best = cut(0.0), 0.0
        if target and best[4] > 0:
            d0, v0 = 0.0, best[4]
            d1 = 0.05 * h * np.sign(target - v0)
            for _ in range(8):
                if abs(best[4] - target) < VOLUME_TOL * target or d1 == d0:
                    break
                trial = cut(d1)
                v1 = trial[4]
                if abs(v1 - target) < abs(best[4] - target):
                    best, d_best = trial, d1
                if v1 == v0:
                    break
                d2 = float(np.clip(d1 + (target - v1) * (d1 - d0) / (v1 - v0), -0.5 * h, 0.5 * h))
                d0, v0, d1 = d1, v1, d2
        n2, t2, parent, inside, vol = best
        labels = np.where(inside, lab, labels[parent])
        nodes, tets = _renumber(n2, t2)
        stats.append({"label": int(lab), "shift": float(d_best), "volume": vol, "target": None if not target else float(target)})
    return nodes, tets, labels, stats
