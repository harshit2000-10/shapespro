"""Structured waveguide meshes and the edge elements that use them (study setting `mesher`).

Besides the unstructured gmsh tetrahedra ("gmsh"), a waveguide run can mesh the guide on a tensor-product grid
whose planes pass through every material interface, with its own spacing in each region (fine through thin
layers, coarse in the air lines):

  "voxel"  each brick of the grid split into 6 tetrahedra (mesh.box_mesh, Kuhn subdivision). An ordinary TetMesh,
           so every solver feature works on it (orders 1-3, conforming objects, the 3-D field views).
           Meshing never fails and is reproducible; about the unknowns of gmsh at the same element size.
  "hex"    the grid's bricks as lowest-order Nedelec hexahedra (HexMesh, HexSpace): one unknown per grid edge, about
           3 per brick instead of 7 for its 6 tetrahedra, so fewer unknowns and a smaller factorization for the same
           element size. Element matrices are exact and need no quadrature per element (all bricks are boxes).
  "prism"  a triangle mesh of the cross-section (gmsh, 2-D) extruded along z through the same z planes (PrismMesh,
           PrismSpace): lowest-order Nedelec prisms. The triangles can follow the outlines of a sample that is an
           extrusion along z (honeycomb, posts, patterned films: section_outlines), and the layers are as thin as
           each part needs, so thin films and laminates are meshed finely through their thickness only.

Elements (lowest order, one DOF per edge = the line integral of E along it, edges pointing from the lower to the
higher global node number, which on these meshes is always the +x, +y, +z or low-to-high triangle-vertex direction):

  brick [x0, x0 + hx] x [y0, y0 + hy] x [z0, z0 + hz], local coordinates xi, eta, zeta in [0, 1], phi_0 = 1 - t,
  phi_1 = t:   x-edge at (eta, zeta) = (j, k):  N = x_hat / hx * phi_j(eta) phi_k(zeta), and alike for y and z edges.
  prism T x [z0, z0 + hz] (T a triangle with barycentric lam_i, Whitney W_ab = lam_a grad lam_b - lam_b grad lam_a):
     horizontal edge ab of the bottom (top) triangle:  W_ab(x, y) (1 - zeta)  (W_ab(x, y) zeta)
     vertical edge at vertex i:                        lam_i(x, y) z_hat / hz
Both are tangentially continuous across shared faces (the trace on a face depends on that face's edges only), so
they conform with the triangle (port) elements of elements.tri_mass on z planes.

Mesh classes keep the attribute names of TetMesh where the solver only needs element-level data: `tets` holds
each element's nodes (8 for a brick, 6 for a prism), `tet_edges` its edges and `tet_faces` its faces, so per-element
code (materials, PML, resolution check, field maps) works on every mesh kind.
"""
import numpy as np
import scipy.sparse as sp

from .mesh import TRI_EDGES, box_mesh, grid_coords

QUAD_EDGES = np.array([[0, 1], [2, 3], [0, 2], [1, 3]])     # quad nodes [p00, p10, p01, p11]: 2 edges along u, 2 along v
KINDS = {"gmsh": "tetrahedra (gmsh)", "voxel": "voxel tetrahedra", "hex": "hexahedra (bricks)", "prism": "prisms"}
_G2 = (np.array([0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3)]), np.array([0.5, 0.5]))   # 2-point Gauss on [0, 1]
_TRAP = (np.array([0.0, 1.0]), np.array([0.5, 0.5]))                                      # trapezoid rule on [0, 1]
# Blended integration: element matrices integrated with this share of the trapezoid (vertex) rule and the rest
# exactly. With exact integration lowest-order bricks have a phase error of -(k h)^2 / 24 along each grid axis; the
# vertex rule (which turns them into the Yee scheme) has +(k h)^2 / 24. Half of each cancels the leading term. The
# curl-curl matrix must use the same blend, since it holds the same transverse mass factors (with exact stiffness
# a (k_t h)^2 / 12 error of the transverse wavenumber remains). Prisms blend along z only.
MASS_LUMP = 0.5


def _phi(t, d):
    return 1.0 - t if d == 0 else t


def _dphi(d):
    return -1.0 if d == 0 else 1.0


def _per_element(value, n):
    """(n, 3, 3) complex tensors from a scalar, per-element scalars or per-element tensors."""
    v = np.asarray(value, complex)
    if v.ndim == 3:
        return v
    return np.broadcast_to(v, (n,))[:, None, None] * np.eye(3)


def _scatter(dofs, local, n):
    rows = np.broadcast_to(dofs[:, :, None], local.shape).ravel()
    cols = np.broadcast_to(dofs[:, None, :], local.shape).ravel()
    return sp.csr_matrix((local.ravel(), (rows, cols)), shape=(n, n))


def _quad_frame(nodes, quads):
    """(p00, unit u, unit v, length u, length v) of rectangular faces [p00, p10, p01, p11]."""
    p = nodes[quads]
    du, dv = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    hu, hv = np.linalg.norm(du, axis=1), np.linalg.norm(dv, axis=1)
    return p[:, 0], du / hu[:, None], dv / hv[:, None], hu, hv


def quad_mass(nodes, quads):
    """Tangential mass matrices (n, 4, 4) of rectangular faces in the QUAD_EDGES order."""
    _, _, _, hu, hv = _quad_frame(nodes, quads)
    M1 = np.array([[1 / 3, 1 / 6], [1 / 6, 1 / 3]])
    out = np.zeros((len(quads), 4, 4))
    out[:, :2, :2] = (hv / hu)[:, None, None] * M1
    out[:, 2:, 2:] = (hu / hv)[:, None, None] * M1
    return out


def quad_projection(nodes, quads, field, n_quad=4):
    """integral(N_i . field) dS over rectangular faces, (n, 4) in the QUAD_EDGES order."""
    p0, tu, tv, hu, hv = _quad_frame(nodes, quads)
    x, w = np.polynomial.legendre.leggauss(n_quad)
    x, w = (x + 1) / 2, w / 2
    U, V = (g.ravel() for g in np.meshgrid(x, x, indexing="ij"))
    W = np.outer(w, w).ravel()
    pts = (p0[:, None] + U[None, :, None] * (hu[:, None, None] * tu[:, None]) + V[None, :, None] * (hv[:, None, None] * tv[:, None]))
    f = field(pts)                                                     # (n, q, 3)
    fu, fv = np.einsum("nqk,nk->nq", f, tu), np.einsum("nqk,nk->nq", f, tv)
    out = np.zeros((len(quads), 4), dtype=np.result_type(f, float))
    out[:, 0] = (W * (1 - V) * fu).sum(1) / hu
    out[:, 1] = (W * V * fu).sum(1) / hu
    out[:, 2] = (W * (1 - U) * fv).sum(1) / hv
    out[:, 3] = (W * U * fv).sum(1) / hv
    return out * (hu * hv)[:, None]


# =============================================================== common mesh/space code ====

class _CellMesh:
    """Edges, faces and lookups shared by HexMesh and PrismMesh."""
    kind = ""
    mid = None
    curved = None

    def _index_edges(self):
        n = len(self.nodes)
        keys = self.edges[:, 0] * n + self.edges[:, 1]
        self._edge_order = np.argsort(keys, kind="stable")
        self._edge_sorted = keys[self._edge_order]

    @property
    def n_edges(self):
        return len(self.edges)

    @property
    def n_cells(self):
        return len(self.tets)

    @property
    def centroids(self):
        return self.nodes[self.tets].mean(axis=1)

    def edge_index(self, a, b):
        """Global indices of edges (a, b), a < b."""
        k = np.asarray(a, np.int64) * len(self.nodes) + np.asarray(b, np.int64)
        return self._edge_order[np.searchsorted(self._edge_sorted, k)]

    def face_edges(self, faces):
        """(n, 3) edges of triangles (TRI_EDGES order) or (n, 4) edges of quads (QUAD_EDGES order)."""
        faces = np.asarray(faces)
        pairs = faces[:, TRI_EDGES if faces.shape[1] == 3 else QUAD_EDGES]
        return self.edge_index(pairs[..., 0], pairs[..., 1])

    @property
    def boundary_faces(self):
        raise AttributeError(f"a {self.kind} mesh has triangle and/or quad boundary faces: use boundary_face_groups")

    def make_space(self, order=1):
        if order != 1:
            raise ValueError(f"{KINDS[self.kind]} are lowest-order elements: choose element order 1 "
                             "(or the gmsh or voxel tetrahedra for higher orders)")
        return CellSpace(self)


class CellSpace:
    """Lowest-order edge-element space on a HexMesh or PrismMesh (one DOF per edge). Implements what
    assembly.py and waveguide.py need: volume and port-surface matrices, DOFs of boundary faces."""
    order = 1

    def __init__(self, mesh):
        self.mesh = mesh
        self.n_dofs = mesh.n_edges
        self.n_edges = mesh.n_edges
        self.tet_dofs = mesh.tet_edges

    def face_dofs(self, faces):
        return self.mesh.face_edges(faces)

    def dofs_on(self, faces):
        return np.unique(self.face_dofs(faces))

    def element_matrices(self, sel, eps=None, nu=None):
        """(S, T) of the elements sel with tensors eps, nu ((len(sel), 3, 3), None = identity)."""
        return self.mesh.element_matrices(np.asarray(sel), eps, nu)

    def assemble_volume(self, eps_r=1.0, mu_r=1.0, chunk=20000):
        n = self.mesh.n_cells
        mu = np.asarray(mu_r)
        nu = np.linalg.inv(mu) if mu.ndim == 3 else 1.0 / np.broadcast_to(mu.astype(complex), (n,))
        eps = np.asarray(eps_r)
        S = T = 0
        for start in range(0, n, chunk):
            sl = np.arange(start, min(start + chunk, n))
            e = _per_element(eps[sl] if eps.ndim else eps, len(sl))
            v = _per_element(nu[sl], len(sl))
            S_loc, T_loc = self.mesh.element_matrices(sl, e, v)
            S = S + _scatter(self.tet_dofs[sl], S_loc, self.n_dofs)
            T = T + _scatter(self.tet_dofs[sl], T_loc, self.n_dofs)
        return S, T

    def surface_mass(self, faces):
        faces = np.asarray(faces)
        if faces.shape[1] == 3:
            from .elements import tri_gradients, tri_mass
            g, area = tri_gradients(self.mesh.nodes, faces)
            local = tri_mass(g, area, 1)
        else:
            local = quad_mass(self.mesh.nodes, faces)
        return _scatter(self.face_dofs(faces), local, self.n_dofs)

    def surface_projection(self, faces, field):
        faces = np.asarray(faces)
        if faces.shape[1] == 3:
            from .elements import tri_projection
            local = tri_projection(self.mesh.nodes, faces, field, 1)
        else:
            local = quad_projection(self.mesh.nodes, faces, field)
        out = np.zeros(self.n_dofs, dtype=local.dtype)
        np.add.at(out, self.face_dofs(faces).ravel(), local.ravel())
        return out

    def field_at(self, x, cell, loc):
        return np.einsum("pi,pik->pk", x[self.tet_dofs[cell]], self.mesh.values(cell, loc))

    def curl_at(self, x, cell, loc):
        return np.einsum("pi,pik->pk", x[self.tet_dofs[cell]], self.mesh.curls(cell, loc))


# ============================================================================ bricks ====

def _brick_reference():
    """Reference values V[q, i, k] and curls R[q, i, k] of the 12 brick functions on the unit cube at the 8 Gauss
    points (physical: N_k = V_k / h_k, (curl N)_k = R_k h_k / (hx hy hz)), and their products integrated:
    M[i, j, k, l] = sum_q w_q V[q,i,k] V[q,j,l], K likewise with R."""
    def rule(t, w):
        Q = np.array([(a, b, c) for a in t for b in t for c in t])
        return Q, np.array([wa * wb * wc for wa in w for wb in w for wc in w])
    Q, W = rule(*_G2)
    V, R = _brick_values(Q)
    M = np.einsum("q,qik,qjl->ijkl", W, V, V)
    K = np.einsum("q,qik,qjl->ijkl", W, R, R)
    Qt, Wt = rule(*_TRAP)
    Vt, Rt = _brick_values(Qt)
    M = (1 - MASS_LUMP) * M + MASS_LUMP * np.einsum("q,qik,qjl->ijkl", Wt, Vt, Vt)
    K = (1 - MASS_LUMP) * K + MASS_LUMP * np.einsum("q,qik,qjl->ijkl", Wt, Rt, Rt)
    return M, K


def _brick_values(Q):
    """(V, R) at reference points Q (n, 3): (n, 12, 3) each, local edge order x(00,10,01,11), y(..), z(..)."""
    xi, eta, zeta = Q[:, 0], Q[:, 1], Q[:, 2]
    n = len(Q)
    V = np.zeros((n, 12, 3))
    R = np.zeros((n, 12, 3))
    corners = [(0, 0), (1, 0), (0, 1), (1, 1)]
    for c, (p, q) in enumerate(corners):
        # x-edges: phi_p(eta) phi_q(zeta);  curl (F, 0, 0) = (0, dF/dzeta, -dF/deta)
        V[:, c, 0] = _phi(eta, p) * _phi(zeta, q)
        R[:, c, 1] = _phi(eta, p) * _dphi(q)
        R[:, c, 2] = -_dphi(p) * _phi(zeta, q)
        # y-edges: phi_p(xi) phi_q(zeta);  curl (0, G, 0) = (-dG/dzeta, 0, dG/dxi)
        V[:, 4 + c, 1] = _phi(xi, p) * _phi(zeta, q)
        R[:, 4 + c, 0] = -_phi(xi, p) * _dphi(q)
        R[:, 4 + c, 2] = _dphi(p) * _phi(zeta, q)
        # z-edges: phi_p(xi) phi_q(eta);  curl (0, 0, H) = (dH/deta, -dH/dxi, 0)
        V[:, 8 + c, 2] = _phi(xi, p) * _phi(eta, q)
        R[:, 8 + c, 0] = _phi(xi, p) * _dphi(q)
        R[:, 8 + c, 1] = -_dphi(p) * _phi(eta, q)
    return V, R


_BRICK = None


class HexMesh(_CellMesh):
    """Tensor-product brick mesh of [xs] x [ys] x [zs] (each strictly increasing).

    Node (i, j, k) is i + (nx+1) (j + (ny+1) k); brick (i, j, k) is i + nx (j + ny k) with corners ordered
    di + 2 dj + 4 dk. Faces are quads [p00, p10, p01, p11] in the two in-plane axes (z faces: x then y; x faces:
    y then z; y faces: x then z), numbered z faces, then x faces, then y faces."""
    kind = "hex"

    def __init__(self, xs, ys, zs):
        self.xs, self.ys, self.zs = (np.asarray(v, float) for v in (xs, ys, zs))
        nx, ny, nz = len(self.xs) - 1, len(self.ys) - 1, len(self.zs) - 1
        self.shape = (nx, ny, nz)
        X, Y, Z = np.meshgrid(self.xs, self.ys, self.zs, indexing="ij")
        self.nodes = np.column_stack([X.ravel(order="F"), Y.ravel(order="F"), Z.ravel(order="F")])
        node = lambda i, j, k: i + (nx + 1) * (j + (ny + 1) * k)                         # noqa: E731
        I, J, K = (v.ravel(order="F") for v in np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"))
        self.tets = np.column_stack([node(I + di, J + dj, K + dk) for dk in (0, 1) for dj in (0, 1) for di in (0, 1)])
        # edges: x, then y, then z
        NX, NY = nx * (ny + 1) * (nz + 1), (nx + 1) * ny * (nz + 1)
        xe = lambda i, j, k: i + nx * (j + (ny + 1) * k)                                 # noqa: E731
        ye = lambda i, j, k: NX + i + (nx + 1) * (j + ny * k)                            # noqa: E731
        ze = lambda i, j, k: NX + NY + i + (nx + 1) * (j + (ny + 1) * k)                 # noqa: E731
        edges = []
        for ax, (mx, my, mz) in enumerate([(nx, ny + 1, nz + 1), (nx + 1, ny, nz + 1), (nx + 1, ny + 1, nz)]):
            a, b, c = (v.ravel(order="F") for v in np.meshgrid(np.arange(mx), np.arange(my), np.arange(mz), indexing="ij"))
            d = np.eye(3, dtype=int)[ax]
            edges.append(np.column_stack([node(a, b, c), node(a + d[0], b + d[1], c + d[2])]))
        self.edges = np.vstack(edges)
        corners = [(0, 0), (1, 0), (0, 1), (1, 1)]
        self.tet_edges = np.column_stack([xe(I, J + p, K + q) for p, q in corners]
                                         + [ye(I + p, J, K + q) for p, q in corners]
                                         + [ze(I + p, J + q, K) for p, q in corners])
        # faces
        FZ, FX = nx * ny * (nz + 1), (nx + 1) * ny * nz
        fz = lambda i, j, k: i + nx * (j + ny * k)                                       # noqa: E731
        fx = lambda i, j, k: FZ + i + (nx + 1) * (j + ny * k)                            # noqa: E731
        fy = lambda i, j, k: FZ + FX + i + nx * (j + (ny + 1) * k)                       # noqa: E731
        self.tet_faces = np.column_stack([fx(I, J, K), fx(I + 1, J, K), fy(I, J, K), fy(I, J + 1, K),
                                          fz(I, J, K), fz(I, J, K + 1)])
        self._index_edges()

    # ---------------------------------------------------------------- faces
    def _plane(self, axis, value, tol):
        g = (self.xs, self.ys, self.zs)[axis]
        k = int(np.argmin(np.abs(g - value)))
        return k if abs(g[k] - value) <= tol else None

    def faces_on_plane(self, axis, value, tol=1e-9):
        """All quads normal to `axis` in the grid plane at `value` (none if it is not a grid plane)."""
        nx, ny, nz = self.shape
        k = self._plane(axis, value, tol)
        if k is None:
            return np.zeros((0, 4), np.int64)
        node = lambda i, j, kk: i + (nx + 1) * (j + (ny + 1) * kk)                       # noqa: E731
        if axis == 2:
            a, b = (v.ravel(order="F") for v in np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij"))
            return np.column_stack([node(a, b, k), node(a + 1, b, k), node(a, b + 1, k), node(a + 1, b + 1, k)])
        if axis == 0:
            a, b = (v.ravel(order="F") for v in np.meshgrid(np.arange(ny), np.arange(nz), indexing="ij"))
            return np.column_stack([node(k, a, b), node(k, a + 1, b), node(k, a, b + 1), node(k, a + 1, b + 1)])
        a, b = (v.ravel(order="F") for v in np.meshgrid(np.arange(nx), np.arange(nz), indexing="ij"))
        return np.column_stack([node(a, k, b), node(a + 1, k, b), node(a, k, b + 1), node(a + 1, k, b + 1)])

    def boundary_faces_on_plane(self, axis, value, tol=1e-9):
        g = (self.xs, self.ys, self.zs)[axis]
        if abs(value - g[0]) > tol and abs(value - g[-1]) > tol:
            return np.zeros((0, 4), np.int64)
        return self.faces_on_plane(axis, value, tol)

    def boundary_face_groups(self):
        return [self.faces_on_plane(ax, v) for ax, g in enumerate((self.xs, self.ys, self.zs)) for v in (g[0], g[-1])]

    # ------------------------------------------------------------- elements
    def sizes(self, sel=slice(None)):
        P = self.nodes[self.tets[sel]]
        return P[:, 7] - P[:, 0]

    @property
    def volumes(self):
        return np.prod(self.sizes(), axis=1)

    def element_matrices(self, sel, eps=None, nu=None):
        global _BRICK
        if _BRICK is None:
            _BRICK = _brick_reference()
        M, K = _BRICK
        h = self.sizes(sel)
        vol = np.prod(h, axis=1)
        e = np.ones((len(h), 3, 3)) * np.eye(3) if eps is None else eps
        v = np.ones((len(h), 3, 3)) * np.eye(3) if nu is None else nu
        inv = 1.0 / h
        T = np.einsum("ijkl,tkl->tij", M, e * inv[:, :, None] * inv[:, None, :]) * vol[:, None, None]
        S = np.einsum("ijkl,tkl->tij", K, v * h[:, :, None] * h[:, None, :]) / vol[:, None, None]
        return S, T

    def _local(self, cell, loc):
        return np.asarray(loc)[:, :3], self.sizes(cell)

    def values(self, cell, loc):
        Q, h = self._local(cell, loc)
        return _brick_values(Q)[0] / h[:, None, :]

    def curls(self, cell, loc):
        Q, h = self._local(cell, loc)
        return _brick_values(Q)[1] * h[:, None, :] / np.prod(h, axis=1)[:, None, None]

    def sample_points(self, sel, samples):
        k = max(3, int(samples) - 2)
        u = (np.arange(k) + 0.5) / k
        U = np.array(np.meshgrid(u, u, u, indexing="ij")).reshape(3, -1).T          # (k^3, 3)
        P = self.nodes[self.tets[sel]]
        return P[:, None, 0] + U[None] * (P[:, 7] - P[:, 0])[:, None]

    def locator(self):
        return _GridLocator(self)


class _GridLocator:
    """Brick and local coordinates (xi, eta, zeta, 0) of points on a HexMesh (-1 outside)."""

    def __init__(self, mesh):
        self.mesh = mesh

    def find(self, pts):
        m = self.mesh
        nx, ny, nz = m.shape
        pts = np.atleast_2d(pts)
        ijk, loc, ok = [], np.zeros((len(pts), 4)), np.ones(len(pts), bool)
        for ax, (g, n) in enumerate(zip((m.xs, m.ys, m.zs), (nx, ny, nz))):
            c = pts[:, ax]
            tol = 1e-9 * (g[-1] - g[0])
            ok &= (c >= g[0] - tol) & (c <= g[-1] + tol)
            i = np.clip(np.searchsorted(g, c, side="right") - 1, 0, n - 1)
            loc[:, ax] = np.clip((c - g[i]) / (g[i + 1] - g[i]), 0.0, 1.0)
            ijk.append(i)
        cell = ijk[0] + nx * (ijk[1] + ny * ijk[2])
        cell[~ok] = -1
        return cell, loc


# ============================================================================ prisms ====

class PrismMesh(_CellMesh):
    """A triangle mesh of the cross-section (nodes2 (n2, 2), tris (t2, 3)) extruded through the z planes zs.

    Node i of layer plane k is i + n2 k. Prism t of layer k is t + t2 k with nodes [a, b, c] + n2 k and
    [a, b, c] + n2 (k + 1) (a < b < c). Edges: horizontal (2-D edge e in plane k: e + e2 k), then vertical
    (node i, layer k: NH + i + n2 k). Faces: triangles (t + t2 k), then side quads [p, q, p', q'] (2-D edge e,
    layer k: NT + e + e2 k)."""
    kind = "prism"

    def __init__(self, nodes2, tris, zs):
        self.nodes2 = np.asarray(nodes2, float)
        self.tris = np.sort(np.asarray(tris, np.int64), axis=1)
        self.zs = np.asarray(zs, float)
        n2, t2, nl = len(self.nodes2), len(self.tris), len(self.zs) - 1
        self.n2, self.t2, self.nl = n2, t2, nl
        self.nodes = np.column_stack([np.tile(self.nodes2, (nl + 1, 1)), np.repeat(self.zs, n2)])
        pairs = self.tris[:, TRI_EDGES].reshape(-1, 2)
        self.edges2, inv, counts = np.unique(pairs, axis=0, return_inverse=True, return_counts=True)
        self.tri_edges2 = inv.reshape(-1, 3)
        e2 = len(self.edges2)
        self.e2 = e2
        self.wall_edges2 = np.flatnonzero(counts == 1)                    # 2-D boundary edges (on the guide walls)
        k = np.arange(nl + 1)
        NH = e2 * (nl + 1)
        self.edges = np.vstack([(self.edges2[None] + n2 * k[:, None, None]).reshape(-1, 2),
                                np.column_stack([np.arange(n2 * nl), np.arange(n2 * nl) + n2])])
        T, L = (v.ravel() for v in np.meshgrid(np.arange(t2), np.arange(nl), indexing="ij"))
        order = np.argsort(T + t2 * L, kind="stable")
        T, L = T[order], L[order]                                         # element t + t2 k at row t + t2 k
        self.tets = np.column_stack([self.tris[T] + (n2 * L)[:, None], self.tris[T] + (n2 * (L + 1))[:, None]])
        self.tet_edges = np.column_stack([self.tri_edges2[T] + (e2 * L)[:, None], self.tri_edges2[T] + (e2 * (L + 1))[:, None],
                                          NH + self.tris[T] + (n2 * L)[:, None]])
        NT = t2 * (nl + 1)
        self.tet_faces = np.column_stack([T + t2 * L, T + t2 * (L + 1), NT + self.tri_edges2[T] + (e2 * L)[:, None]])
        self._layer = L
        self._tri = T
        self._index_edges()
        # in-plane barycentric gradients and areas of the section's triangles
        P = self.nodes2[self.tris]
        M = np.ones((t2, 3, 3))
        M[:, :, 1:] = P
        self._g2 = np.linalg.inv(M)[:, 1:, :].transpose(0, 2, 1)         # (t2, 3 vertices, 2)
        self._area = np.abs(np.linalg.det(M)) / 2

    # ---------------------------------------------------------------- faces
    def faces_on_plane(self, axis, value, tol=1e-9):
        if axis == 2:
            k = int(np.argmin(np.abs(self.zs - value)))
            if abs(self.zs[k] - value) > tol:
                return np.zeros((0, 3), np.int64)
            return self.tris + self.n2 * k
        return self._side_quads(axis, value, tol)

    def _side_quads(self, axis, value, tol, edges2=None):
        e = self.edges2 if edges2 is None else self.edges2[edges2]
        on = np.all(np.abs(self.nodes2[e, axis] - value) <= tol, axis=1)
        e = e[on]
        k = np.arange(self.nl)
        p, q = e[:, 0][None] + self.n2 * k[:, None], e[:, 1][None] + self.n2 * k[:, None]
        return np.column_stack([p.ravel(), q.ravel(), (p + self.n2).ravel(), (q + self.n2).ravel()])

    def boundary_faces_on_plane(self, axis, value, tol=1e-9):
        if axis == 2:
            if abs(value - self.zs[0]) > tol and abs(value - self.zs[-1]) > tol:
                return np.zeros((0, 3), np.int64)
            return self.faces_on_plane(2, value, tol)
        return self._side_quads(axis, value, tol, self.wall_edges2)

    def boundary_face_groups(self):
        e = self.edges2[self.wall_edges2]
        k = np.arange(self.nl)
        p, q = e[:, 0][None] + self.n2 * k[:, None], e[:, 1][None] + self.n2 * k[:, None]
        sides = np.column_stack([p.ravel(), q.ravel(), (p + self.n2).ravel(), (q + self.n2).ravel()])
        return [self.tris + 0, self.tris + self.n2 * self.nl, sides]

    # ------------------------------------------------------------- elements
    def heights(self, sel=slice(None)):
        return self.zs[self._layer[sel] + 1] - self.zs[self._layer[sel]]

    @property
    def volumes(self):
        return self._area[self._tri] * self.heights()

    def _basis(self, tri, hz, lam, zeta):
        """Values and curls (n, 9, 3) at points (lam (n, 3), zeta (n,)) of prisms with section tri and height hz."""
        g = self._g2[tri]                                                    # (n, 3, 2)
        n = len(tri)
        V = np.zeros((n, 9, 3))
        C = np.zeros((n, 9, 3))
        for e, (a, b) in enumerate(TRI_EDGES):
            W = lam[:, a, None] * g[:, b] - lam[:, b, None] * g[:, a]       # (n, 2)
            c = 2 * (g[:, a, 0] * g[:, b, 1] - g[:, a, 1] * g[:, b, 0])
            for top in (0, 1):
                psi = zeta if top else 1 - zeta
                dpsi = (1.0 if top else -1.0) / hz
                i = e + 3 * top
                V[:, i, :2] = W * psi[:, None]
                C[:, i, 0] = -W[:, 1] * dpsi
                C[:, i, 1] = W[:, 0] * dpsi
                C[:, i, 2] = c * psi
        for v in range(3):
            V[:, 6 + v, 2] = lam[:, v] / hz
            C[:, 6 + v, 0] = g[:, v, 1] / hz
            C[:, 6 + v, 1] = -g[:, v, 0] / hz
        return V, C

    def element_matrices(self, sel, eps=None, nu=None):
        from .elements import triangle_quadrature
        lam2, w2 = triangle_quadrature(2)                                    # exact to degree 2
        tz, wz = _G2
        n = len(sel)
        tri, hz = self._tri[sel], self.heights(sel)
        vol = self._area[tri] * hz
        e = np.ones((n, 3, 3)) * np.eye(3) if eps is None else eps
        v = np.ones((n, 3, 3)) * np.eye(3) if nu is None else nu
        S = np.zeros((n, 9, 9), dtype=np.result_type(v, float))
        T = np.zeros((n, 9, 9), dtype=np.result_type(e, float))
        for lq, wq in zip(lam2, w2):
            for zq, wzq in zip(tz, wz):
                V, C = self._basis(tri, hz, np.broadcast_to(lq, (n, 3)), np.full(n, zq))
                T += (1 - MASS_LUMP) * wq * wzq * np.einsum("tik,tkl,tjl->tij", V, e, V)
                S += (1 - MASS_LUMP) * wq * wzq * np.einsum("tik,tkl,tjl->tij", C, v, C)
            for zq, wzq in zip(*_TRAP):                                   # the blend along z (MASS_LUMP)
                V, C = self._basis(tri, hz, np.broadcast_to(lq, (n, 3)), np.full(n, zq))
                T += MASS_LUMP * wq * wzq * np.einsum("tik,tkl,tjl->tij", V, e, V)
                S += MASS_LUMP * wq * wzq * np.einsum("tik,tkl,tjl->tij", C, v, C)
        return S * vol[:, None, None], T * vol[:, None, None]

    def values(self, cell, loc):
        loc = np.asarray(loc)
        return self._basis(self._tri[cell], self.heights(cell), loc[:, :3], loc[:, 3])[0]

    def curls(self, cell, loc):
        loc = np.asarray(loc)
        return self._basis(self._tri[cell], self.heights(cell), loc[:, :3], loc[:, 3])[1]

    def sample_points(self, sel, samples):
        m = max(2, int(samples) - 2)
        lam = np.array([(i, j, m - i - j) for i in range(m + 1) for j in range(m + 1 - i)], float) / m
        kz = max(2, int(samples) - 2)
        zq = (np.arange(kz) + 0.5) / kz
        P = self.nodes[self.tets[sel]]                                       # (n, 6, 3)
        xy = np.einsum("pi,tik->tpk", lam, P[:, :3, :2])                     # (n, p, 2)
        z0, z1 = P[:, 0, 2], P[:, 3, 2]
        z = z0[:, None] + zq[None] * (z1 - z0)[:, None]                      # (n, kz)
        n, p = xy.shape[:2]
        out = np.empty((n, p, kz, 3))
        out[..., :2] = xy[:, :, None]
        out[..., 2] = z[:, None, :]
        return out.reshape(n, p * kz, 3)

    def locator(self):
        return _PrismLocator(self)


class _PrismLocator:
    """Prism and local coordinates (lam_0, lam_1, lam_2, zeta) of points on a PrismMesh (-1 outside)."""

    def __init__(self, mesh, k=16):
        from scipy.spatial import cKDTree
        self.mesh = mesh
        P = mesh.nodes2[mesh.tris]
        self.tree = cKDTree(P.mean(axis=1))
        self.k = min(k, len(P))
        self.T = np.linalg.inv(np.transpose(P[:, 1:] - P[:, :1], (0, 2, 1)))
        self.p0 = P[:, 0]

    def find(self, pts):
        m = self.mesh
        pts = np.atleast_2d(pts)
        _, cand = self.tree.query(pts[:, :2], self.k)
        cand = cand.reshape(len(pts), -1)
        tri = np.full(len(pts), -1)
        lam = np.zeros((len(pts), 3))
        best = np.full(len(pts), -np.inf)
        for c in range(cand.shape[1]):
            t = cand[:, c]
            l12 = np.einsum("pij,pj->pi", self.T[t], pts[:, :2] - self.p0[t])
            l = np.column_stack([1 - l12.sum(1), l12])
            worst = l.min(axis=1)
            better = worst > best
            tri[better], lam[better], best[better] = t[better], l[better], worst[better]
        z = pts[:, 2]
        tol = 1e-9 * (m.zs[-1] - m.zs[0])
        ok = (best >= -1e-6) & (z >= m.zs[0] - tol) & (z <= m.zs[-1] + tol)
        k = np.clip(np.searchsorted(m.zs, z, side="right") - 1, 0, m.nl - 1)
        zeta = np.clip((z - m.zs[k]) / (m.zs[k + 1] - m.zs[k]), 0.0, 1.0)
        cell = np.where(ok, tri + m.t2 * k, -1)
        return cell, np.column_stack([np.clip(lam, 0, 1), zeta])


# ===================================================================== construction ====

def axis_coords(breaks, spacing):
    """Grid through every breakpoint (sorted; points closer than 1e-9 of the span merged) with spacing(lo, hi) as
    the largest step in each interval."""
    b = np.unique(np.asarray(breaks, float))
    span = b[-1] - b[0]
    keep = np.concatenate([[True], np.diff(b) > 1e-9 * max(span, 1e-12)])
    b = b[keep]
    pts = [b[0]]
    for lo, hi in zip(b[:-1], b[1:]):
        pts.extend(grid_coords([lo, hi], spacing(lo, hi))[1:])
    return np.array(pts)


def grid_mesh(kind, xs, ys, zs, section=None):
    """The mesh of a kind on the grid planes: "voxel" (TetMesh, 6 tets per brick), "hex" (HexMesh) or "prism"
    (PrismMesh of section = (nodes2, tris) through the z planes)."""
    if kind == "voxel":
        m = box_mesh(xs, ys, zs)
    elif kind == "hex":
        m = HexMesh(xs, ys, zs)
    elif kind == "prism":
        m = PrismMesh(section[0], section[1], zs)
    else:
        raise ValueError(f"unknown structured mesh kind {kind!r}")
    m.section = (xs, ys) if kind != "prism" else section
    m.kind = kind
    return m


def with_new_z(mesh, zs):
    """The same cross-section (grid lines or triangles) on other z planes (e.g. an empty air line)."""
    if mesh.kind == "prism":
        return grid_mesh("prism", None, None, zs, mesh.section)
    return grid_mesh(mesh.kind, mesh.section[0], mesh.section[1], zs)


def cross_section_mesh(a, b, size_fn, h_max, h_min, polylines=(), verbose=False):
    """Triangle mesh (nodes2, tris) of the rectangle [0, a] x [0, b] by gmsh (Frontal-Delaunay), its edges following
    the polylines ((n, 2) arrays in m, closed when the last point equals the first); element size size_fn(x, y)."""
    import gmsh

    from .gmsh_io import GMSH_LOCK
    with GMSH_LOCK:
        gmsh.initialize(interruptible=False)
        try:
            gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
            gmsh.model.add("section")
            occ = gmsh.model.occ
            rect = occ.addRectangle(0, 0, 0, a, b)
            curves = []
            for pl in polylines:
                pl = np.asarray(pl, float)
                closed = len(pl) > 3 and np.allclose(pl[0], pl[-1])
                pts = [occ.addPoint(x, y, 0) for x, y in (pl[:-1] if closed else pl)]
                if closed:
                    pts.append(pts[0])
                curves += [(1, occ.addLine(p, q)) for p, q in zip(pts[:-1], pts[1:]) if p != q]
            if curves:
                occ.fragment([(2, rect)], curves)
            occ.synchronize()
            gmsh.option.setNumber("Mesh.MeshSizeMax", h_max)
            gmsh.option.setNumber("Mesh.MeshSizeMin", h_min)
            gmsh.option.setNumber("Mesh.Algorithm", 6)
            gmsh.model.mesh.setSizeCallback(lambda dim, tag, x, y, z, lc: min(lc, size_fn(x, y)))
            gmsh.model.mesh.generate(2)
            tags, coords, _ = gmsh.model.mesh.getNodes()
            index = np.full(int(tags.max()) + 1, -1, np.int64)
            index[tags.astype(np.int64)] = np.arange(len(tags))
            xy = coords.reshape(-1, 3)[:, :2]
            conn = []
            for _, tag in gmsh.model.getEntities(2):
                types, _, en = gmsh.model.mesh.getElements(2, tag)
                for t, c in zip(types, en):
                    if t == 2:
                        conn.append(index[c.astype(np.int64)].reshape(-1, 3))
        finally:
            gmsh.finalize()
    conn = np.vstack(conn)
    used, tris = np.unique(conn, return_inverse=True)
    nodes2 = xy[used]
    nodes2[:, 0] = np.clip(nodes2[:, 0], 0.0, a)
    nodes2[:, 1] = np.clip(nodes2[:, 1], 0.0, b)
    return nodes2, tris.reshape(-1, 3)


def _simplify(P, tol):
    """Douglas-Peucker simplification of a polyline (n, 2) to within tol (closed lines stay closed)."""
    keep = np.zeros(len(P), bool)
    keep[0] = keep[-1] = True
    todo = [(0, len(P) - 1)]
    while todo:
        i, j = todo.pop()
        if j <= i + 1:
            continue
        seg = P[j] - P[i]
        L = np.hypot(*seg)
        rel = P[i + 1:j] - P[i]
        d = np.abs(seg[0] * rel[:, 1] - seg[1] * rel[:, 0]) / L if L > 1e-15 else np.hypot(rel[:, 0], rel[:, 1])
        k = int(np.argmax(d))
        if d[k] > tol:
            keep[i + 1 + k] = True
            todo += [(i, i + 1 + k), (i + 1 + k, j)]
    return P[keep]


def section_outlines(label_at, a, b, z0, z1, g, levels=5, agree=0.995):
    """Outlines of the material regions of a part that is an extrusion along z (the same cross-section at every
    height), traced on a grid of spacing g and simplified to within g: a list of polylines (n, 2), [] for a uniform
    section, or None when the cross-section changes with z (not an extrusion). label_at(points (n, 3)) -> labels."""
    import contourpy
    nx, ny = max(int(np.ceil(a / g)), 8), max(int(np.ceil(b / g)), 8)
    xs, ys = np.linspace(0, a, nx + 1), np.linspace(0, b, ny + 1)
    X, Y = np.meshgrid(np.clip(xs, 1e-9 * a, a * (1 - 1e-9)), np.clip(ys, 1e-9 * b, b * (1 - 1e-9)), indexing="ij")
    t = z1 - z0
    imgs = []
    for f in np.linspace(0.1, 0.9, levels):
        P = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, z0 + f * t)])
        imgs.append(np.asarray(label_at(P)).reshape(X.shape))
    ref = imgs[levels // 2]
    if any(np.mean(im != ref) > 1 - agree for im in imgs):
        return None
    labs, counts = np.unique(ref, return_counts=True)
    if len(labs) < 2:
        return []
    out = []
    for m in labs:
        if m == labs[np.argmax(counts)]:
            continue
        gen = contourpy.contour_generator(xs, ys, (ref == m).T.astype(float))
        for line in gen.lines(0.5):
            line = np.asarray(line, float)
            if len(line) < 3:
                continue
            if np.hypot(*(line[0] - line[-1])) < 1e-12 * a:
                line[-1] = line[0]
            q = _simplify(line, 0.6 * g)
            closed = np.allclose(q[0], q[-1])
            if (closed and len(q) < 4) or np.hypot(*np.diff(q, axis=0).T).sum() < 2 * g:
                continue
            out.append(q)
    return out


def element_volumes(mesh):
    """Volume of every element (tets, bricks or prisms)."""
    if hasattr(mesh, "volumes"):
        return mesh.volumes
    from .elements import tet_gradients
    return tet_gradients(mesh.nodes, mesh.tets)[1]


def make_locator(mesh):
    """Point locator of any mesh kind: .find(points) -> (element or -1, local coordinates (n, 4))."""
    if hasattr(mesh, "locator"):
        return mesh.locator()
    from .fields import Locator
    return Locator(mesh)
