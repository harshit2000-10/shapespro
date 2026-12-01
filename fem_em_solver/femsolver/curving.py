"""Second-order (curved) geometry for interface-conforming meshes.

A conforming cut mesh (conform.cut_mesh) represents an object's surface by flat triangles:
a geometric error of O(h^2 / curvature radius) that higher element orders cannot remove
(the rod-loaded cavity in tests/test_highorder.py: 1.8 % in frequency at order 2 and 3 alike).
Here the interface is lifted onto the object's true surface, given by its own triangle mesh
(an STL is normally far finer than the FEM mesh):

  1. interface vertices move to the closest point of the surface;
  2. every interface edge gets a mid-node on the surface (TetMesh.set_midpoints), so the
     tets along the interface become quadratic (10-node) elements, integrated through their
     curved map (elements.curved_tet_matrices).

Each move is limited and checked: a vertex may move at most `max_move` of its shortest edge,
and any tet whose Jacobian degenerates (min / max det J over the element < `min_quality`)
gets the moves of its nodes and mid-nodes halved, up to four times, then undone.
Vertices on the mesh boundary (ports, walls) never move. Cut the mesh with a larger snap
(CURVED_SNAP) when it is to be curved: nodes near the surface then join it and are moved onto
it, instead of leaving thin slivers that would block the curving (rod-loaded cavity, order 2,
h = 1.6 mm: frequency error 7.3e-3 cut, 1.2e-3 cut + curved; CAD mid-nodes from gmsh: 4.5e-5).
"""
import numpy as np
from scipy.spatial import cKDTree

from .elements import p2_jacobian, tet_quadrature

CURVED_SNAP = 0.3               # cut_mesh snap for meshes that will be curved


def closest_on_triangles(p, a, b, c):
    """Closest points on triangles (a, b, c) to points p, all (n, 3) (Ericson, Real-Time
    Collision Detection 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    den = np.where(np.abs(va + vb + vc) > 0, va + vb + vc, 1.0)
    v, w = vb / den, vc / den
    out = a + v[:, None] * ab + w[:, None] * ac                 # inside the face
    # Voronoi regions; Ericson tests them in the order A, B, AB, C, AC, BC (first match wins),
    # so they are assigned here in reverse order (later assignments take precedence)
    reg = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)       # edge bc
    t = (d4 - d3) / np.where((d4 - d3) + (d5 - d6) != 0, (d4 - d3) + (d5 - d6), 1.0)
    out[reg] = (b + t[:, None] * (c - b))[reg]
    reg = (vb <= 0) & (d2 >= 0) & (d6 <= 0)                     # edge ac
    t = d2 / np.where(d2 - d6 != 0, d2 - d6, 1.0)
    out[reg] = (a + t[:, None] * ac)[reg]
    reg = (d6 >= 0) & (d5 <= d6)                                # vertex c
    out[reg] = c[reg]
    reg = (vc <= 0) & (d1 >= 0) & (d3 <= 0)                     # edge ab
    t = d1 / np.where(d1 - d3 != 0, d1 - d3, 1.0)
    out[reg] = (a + t[:, None] * ab)[reg]
    reg = (d3 >= 0) & (d4 <= d3)                                # vertex b
    out[reg] = b[reg]
    reg = (d1 <= 0) & (d2 <= 0)                                 # vertex a
    out[reg] = a[reg]
    return out


class Surface:
    """Closest-point projection onto a triangle surface (n, 3, 3)."""

    def __init__(self, tri, k=24):
        self.tri = np.asarray(tri, float)
        self.tree = cKDTree(self.tri.mean(axis=1))
        self.k = min(k, len(self.tri))
        # a triangle's centroid may be farther than its closest point: the candidate search
        # radius is padded by the largest circumradius-like size
        self.size = float(np.linalg.norm(self.tri - self.tri.mean(axis=1, keepdims=True), axis=2).max())

    def closest(self, p):
        p = np.atleast_2d(np.asarray(p, float))
        _, cand = self.tree.query(p, self.k)
        cand = cand.reshape(len(p), -1)
        best = np.full(len(p), np.inf)
        out = p.copy()
        for j in range(cand.shape[1]):
            t = self.tri[cand[:, j]]
            q = closest_on_triangles(p, t[:, 0], t[:, 1], t[:, 2])
            d = np.linalg.norm(q - p, axis=1)
            better = d < best
            out[better], best[better] = q[better], d[better]
        return out, best


def _quality(nodes, tets, mid_of_tet):
    """min / max det J of quadratic tets at a few interior points (<= 0: inverted)."""
    lam, _ = tet_quadrature(3)
    J = p2_jacobian(nodes[tets], mid_of_tet, lam)
    det = np.linalg.det(J)
    sgn = np.sign(det.mean(axis=1, keepdims=True))
    return (det * sgn).min(axis=1) / np.abs(det).max(axis=1)


def interface_faces(mesh, labels, wanted):
    """Faces between tets of different labels, at least one of which is in `wanted`:
    (face index array, label of the surface each lies on)."""
    labels = np.asarray(labels)
    ft = mesh.tet_faces.ravel()
    tt = np.repeat(np.arange(len(mesh.tets)), 4)
    order = np.argsort(ft, kind="stable")
    ft, tt = ft[order], tt[order]
    pair = np.flatnonzero(ft[1:] == ft[:-1])                     # interior faces: two tets
    f, la, lb = ft[pair], labels[tt[pair]], labels[tt[pair + 1]]
    w = np.isin(la, list(wanted)) | np.isin(lb, list(wanted))
    sel = (la != lb) & w
    lab = np.where(np.isin(np.maximum(la, lb), list(wanted)), np.maximum(la, lb), np.minimum(la, lb))
    return f[sel], lab[sel]


def curve_interfaces(mesh, labels, surfaces, max_move=0.45, min_quality=0.05):
    """Lift the material interfaces of a conforming mesh onto the true surfaces, in place.

    surfaces: {label: Surface or triangles}. Returns a dict of statistics, or None when the
    mesh has no such interface."""
    surfaces = {k: (v if isinstance(v, Surface) else Surface(v)) for k, v in surfaces.items()}
    faces, flab = interface_faces(mesh, labels, surfaces.keys())
    if not len(faces):
        return None
    nodes0 = mesh.nodes.copy()
    tris = mesh.faces[faces]
    on_boundary = np.zeros(len(mesh.nodes), bool)
    on_boundary[mesh.boundary_faces.ravel()] = True

    # ---- vertices -> surface
    vlab = np.full(len(mesh.nodes), -1)
    vlab[tris.ravel()] = np.repeat(flab, 3)
    verts = np.flatnonzero((vlab >= 0) & ~on_boundary)
    target = nodes0.copy()
    for lab, surf in surfaces.items():
        v = verts[vlab[verts] == lab]
        if len(v):
            target[v] = surf.closest(nodes0[v])[0]
    e = mesh.edges
    elen = np.linalg.norm(nodes0[e[:, 1]] - nodes0[e[:, 0]], axis=1)
    hmin = np.full(len(mesh.nodes), np.inf)
    np.minimum.at(hmin, e[:, 0], elen)
    np.minimum.at(hmin, e[:, 1], elen)
    d = target - nodes0
    dn = np.linalg.norm(d, axis=1)
    cap = max_move * hmin
    d *= np.minimum(1.0, cap / np.maximum(dn, 1e-300))[:, None]
    moved = verts[np.linalg.norm(d[verts], axis=1) > 0]

    # ---- interface edges -> mid-nodes on the surface
    fe = mesh.face_edges(tris)                                   # (nf, 3)
    elab = np.full(mesh.n_edges, -1)
    elab[fe.ravel()] = np.repeat(flab, 3)
    edges = np.flatnonzero((elab >= 0) & ~(on_boundary[e[:, 0]] & on_boundary[e[:, 1]]))

    is_moved = np.zeros(len(mesh.nodes), bool)
    is_moved[moved] = True
    is_bent = np.zeros(mesh.n_edges, bool)
    is_bent[edges] = True
    touched = np.flatnonzero(is_moved[mesh.tets].any(axis=1) | is_bent[mesh.tet_edges].any(axis=1))

    scale_v = np.ones(len(mesh.nodes))
    scale_e = np.ones(mesh.n_edges)
    # mid-nodes the mesh already has (e.g. curved outer walls) keep their offset from the chord
    bulge0 = np.zeros((mesh.n_edges, 3)) if mesh.mid is None else mesh.mid - nodes0[e].mean(axis=1)
    for it in range(6):
        nodes = nodes0 + d * scale_v[:, None]
        chord = nodes[e].mean(axis=1)
        mid = chord + bulge0
        for lab, surf in surfaces.items():
            ed = edges[elab[edges] == lab]
            if len(ed):
                mid[ed] = surf.closest(chord[ed])[0]
        mid[edges] = chord[edges] + (mid[edges] - chord[edges]) * scale_e[edges, None]
        q = _quality(nodes, mesh.tets[touched], mid[mesh.tet_edges[touched]])
        bad = touched[q < min_quality]
        if not len(bad):
            break
        f = 0.5 if it < 5 else 0.0
        scale_v[np.unique(mesh.tets[bad])] *= f
        scale_e[np.unique(mesh.tet_edges[bad])] *= f
    mesh.nodes[:] = nodes
    mesh.set_midpoints(mid)
    bent = np.linalg.norm(mid[edges] - chord[edges], axis=1)
    return {"interface_faces": int(len(faces)), "vertices_moved": int((scale_v[moved] > 0).sum()),
            "vertex_move_mean_um": float(np.linalg.norm(d[moved] * scale_v[moved, None], axis=1).mean() * 1e6) if len(moved) else 0.0,
            "curved_edges": int((bent > 0).sum()), "curved_tets": int(0 if mesh.curved is None else mesh.curved.sum()),
            "bulge_max_um": float(bent.max() * 1e6) if len(bent) else 0.0,
            "limited": int((scale_e[edges] < 1).sum() + (scale_v[moved] < 1).sum())}
