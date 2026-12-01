"""Hierarchical Nedelec (first kind) edge elements of order 1, 2 and 3.

Every basis function is stored symbolically as a sum of terms

    c * lam^alpha * grad(lam_m)

(lam = barycentric coordinates, alpha = exponent tuple), so element integrals
are exact via  integral(lam^alpha) = d! * measure * alpha! / (|alpha| + d)!
(d = 3 on tets, 2 on triangles) and all orders share one code path.

Order 1 (6 per tet): Whitney edge functions W_ab = lam_a grad lam_b - lam_b grad lam_a.
Order 2 (20 per tet), complete second-order space, hierarchical on top of order 1:
    + 6 edge gradients  G_ab = grad(lam_a lam_b)
    + 2 per face (i<j<k): lam_k W_ij and lam_j W_ik  (face bubbles; the third,
      lam_i W_jk, is minus their sum)
Order 3 (45 per tet), the complete third-order space, hierarchical on top of order 2:
    + 6 edge gradients  G3_ab = grad(lam_a lam_b (lam_b - lam_a))
    + 4 per face: the face-bubble gradient F3 = grad(lam_i lam_j lam_k) and three
      rotational bubbles lam_x lam_y W (chosen once, below, for linear independence)
    + 3 interior bubbles lam_c lam_d W_ab ({a, b, c, d} = {0, 1, 2, 3})
All functions are defined from sorted vertex indices. Tets and faces store
sorted global nodes, so a basis function shared by neighbouring elements is
the same function on both sides: tangential continuity with no sign bookkeeping.

Curved (second-order geometry) tets: curved_tet_matrices() integrates the same
basis numerically through the quadratic map of a 10-node tet (covariant Piola
transform), for meshes whose edges carry mid-points off the chord (TetMesh.mid).
"""
import functools
import itertools
from math import factorial

import numpy as np

from .mesh import TET_EDGES, TET_FACES, TRI_EDGES

MAX_ORDER = 3


def _unit(i, nv):
    e = [0] * nv
    e[i] = 1
    return tuple(e)


def _add(*alphas):
    return tuple(map(sum, zip(*alphas)))


def _whitney(a, b, nv, scale=None):
    """Terms of lam_a grad lam_b - lam_b grad lam_a, optionally times lam_scale
    (an index, or a tuple of indices for a product)."""
    s = (0,) * nv
    for i in ((scale,) if isinstance(scale, (int, np.integer)) else (scale or ())):
        s = _add(s, _unit(i, nv))
    return [(1.0, _add(_unit(a, nv), s), b), (-1.0, _add(_unit(b, nv), s), a)]


def _grad(poly, nv):
    """Terms of grad(sum c lam^alpha) for poly = [(c, alpha)]."""
    out = []
    for c, alpha in poly:
        for q in range(nv):
            if alpha[q]:
                out.append((c * alpha[q], tuple(x - (i == q) for i, x in enumerate(alpha)), q))
    return out


def _edge_cubic(a, b, nv):
    """grad(lam_a lam_b (lam_b - lam_a)): the third edge function."""
    ea, eb = _unit(a, nv), _unit(b, nv)
    return _grad([(1.0, _add(ea, eb, eb)), (-1.0, _add(ea, ea, eb))], nv)


def _face_gradient(i, j, k, nv):
    return _grad([(1.0, _add(_unit(i, nv), _unit(j, nv), _unit(k, nv)))], nv)


# order-3 bubble candidates, by vertex role: (scale roles, Whitney pair roles). A face
# candidate lam_x lam_y W_pq needs the face's third vertex among (x, y) so that it vanishes
# on the edge pq; an interior one lam_c lam_d W_ab uses the two vertices off the edge.
_FACE_CANDIDATES = [((2, x), (0, 1)) for x in range(3)] + [((1, x), (0, 2)) for x in range(3)] \
    + [((0, x), (1, 2)) for x in range(3)]
_CELL_CANDIDATES = [(tuple(v for v in range(4) if v not in (a, b)), (int(a), int(b))) for a, b in TET_EDGES]
_GHAT = {3: np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]]),
         4: np.array([[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])}


def _eval_terms(terms, lam, nv):
    """Values (n_points, dim) of a symbolic field on the reference simplex."""
    out = np.zeros((len(lam), nv - 1))
    for c, alpha, m in terms:
        out += (c * np.prod(lam ** np.array(alpha), axis=1))[:, None] * _GHAT[nv][m]
    return out


def _greedy(fixed, candidates, need, nv):
    """Indices of the first `need` candidates that are linearly independent of `fixed` and each other."""
    rng = np.random.default_rng(7)
    lam = rng.dirichlet(np.ones(nv), 80)
    cols = [_eval_terms(t, lam, nv).ravel() for t in fixed]
    chosen = []
    for n, t in enumerate(candidates):
        v = _eval_terms(t, lam, nv).ravel()
        A = np.column_stack(cols)
        r = v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
        if np.linalg.norm(r) > 1e-8 * np.linalg.norm(v):
            cols.append(v)
            chosen.append(n)
            if len(chosen) == need:
                return chosen
    raise RuntimeError("could not complete the order-3 Nedelec basis")


@functools.lru_cache(maxsize=None)
def _order3_patterns():
    """The order-3 rotational face bubbles (3, by vertex role on the face) and interior bubbles (3),
    selected once on the reference triangle / tet in a fixed candidate order."""
    tri = _basis_upto(2, 3) + [("G3", e, _edge_cubic(a, b, 3)) for e, (a, b) in enumerate(TRI_EDGES)] \
        + [("F3", 0, _face_gradient(0, 1, 2, 3))]
    face = _greedy([t for *_, t in tri], [_whitney(*pq, 3, scale=s) for s, pq in _FACE_CANDIDATES], 3, 3)
    tet = _with_order3(_basis_upto(2, 4), 4, [_FACE_CANDIDATES[n] for n in face], [])
    cell = _greedy([t for *_, t in tet], [_whitney(*ab, 4, scale=cd) for cd, ab in _CELL_CANDIDATES], 3, 4)
    return tuple(_FACE_CANDIDATES[n] for n in face), tuple(_CELL_CANDIDATES[n] for n in cell)


def _basis_upto(order, nv):
    edges = TET_EDGES if nv == 4 else TRI_EDGES
    faces = TET_FACES if nv == 4 else np.array([[0, 1, 2]])
    basis = [("W", e, _whitney(a, b, nv)) for e, (a, b) in enumerate(edges)]
    if order >= 2:
        basis += [("G", e, [(1.0, _unit(a, nv), b), (1.0, _unit(b, nv), a)])
                  for e, (a, b) in enumerate(edges)]
        for f, (i, j, k) in enumerate(faces):
            basis.append(("F1", f, _whitney(i, j, nv, scale=k)))
            basis.append(("F2", f, _whitney(i, k, nv, scale=j)))
    return basis


def _with_order3(basis, nv, face_pat, cell_pat):
    edges = TET_EDGES if nv == 4 else TRI_EDGES
    faces = TET_FACES if nv == 4 else np.array([[0, 1, 2]])
    basis = basis + [("G3", e, _edge_cubic(a, b, nv)) for e, (a, b) in enumerate(edges)]
    for f, verts in enumerate(faces):
        basis.append(("F3", f, _face_gradient(*verts, nv)))
        for n, (scale, (p, q)) in enumerate(face_pat):
            basis.append((f"F{4 + n}", f, _whitney(verts[p], verts[q], nv, scale=tuple(verts[r] for r in scale))))
    for n, (scale, (a, b)) in enumerate(cell_pat):
        basis.append((f"I{1 + n}", 0, _whitney(a, b, nv, scale=scale)))
    return basis


def reference_basis(order, nv):
    """Symbolic basis on a tet (nv=4) or triangle (nv=3).

    Returns a list of (kind, local_entity, terms) with kind in {"W", "G", "F1", "F2"} (orders 1-2)
    and {"G3", "F3".."F6", "I1".."I3"} (order 3); local_entity is an edge, face or (interior) 0.
    """
    if order not in (1, 2, 3):
        raise ValueError(f"order must be 1 to {MAX_ORDER}")
    basis = _basis_upto(order, nv)
    if order == 3:
        face_pat, cell_pat = _order3_patterns()
        basis = _with_order3(basis, nv, face_pat, cell_pat if nv == 4 else ())
    return basis


def _moment(alpha, d):
    """integral of lam^alpha over the reference simplex, divided by (d! * measure)."""
    num = np.prod([factorial(x) for x in alpha])
    return num / factorial(sum(alpha) + d)


_PAIRS = list(itertools.combinations(range(4), 2))          # 6 pairs (q < m)
_PAIR_INDEX = {p: i for i, p in enumerate(_PAIRS)}


def _curl_terms(terms, nv):
    """curl(c lam^a grad lam_m) = sum_q c a_q lam^(a - e_q) grad lam_q x grad lam_m.

    Returns (coeff, alpha, pair_index) with the cross product canonicalised to q < m.
    """
    out = []
    for c, alpha, m in terms:
        for q in range(nv):
            if alpha[q] == 0 or q == m:
                continue
            reduced = tuple(x - (i == q) for i, x in enumerate(alpha))
            sign = 1.0 if q < m else -1.0
            out.append((c * alpha[q] * sign, reduced, _PAIR_INDEX[(min(q, m), max(q, m))]))
    return out


class ReferenceTables:
    """Constant coefficient tensors; per-element matrices are contractions with geometry."""

    def __init__(self, order, nv):
        self.order, self.nv = order, nv
        self.basis = reference_basis(order, nv)
        nb = len(self.basis)
        d = nv - 1
        self.mass = np.zeros((nb, nb, nv, nv))
        for i, (_, _, ti) in enumerate(self.basis):
            for j, (_, _, tj) in enumerate(self.basis):
                for c1, a1, m1 in ti:
                    for c2, a2, m2 in tj:
                        self.mass[i, j, m1, m2] += c1 * c2 * _moment(_add(a1, a2), d)
        if nv == 4:
            curls = [_curl_terms(t, nv) for _, _, t in self.basis]
            self.stiff = np.zeros((nb, nb, 6, 6))
            for i, ci in enumerate(curls):
                for j, cj in enumerate(curls):
                    for c1, a1, p1 in ci:
                        for c2, a2, p2 in cj:
                            self.stiff[i, j, p1, p2] += c1 * c2 * _moment(_add(a1, a2), d)

    def values(self, lam):
        """Coefficients E[p, i, m] such that N_i(lam_p) = sum_m E[p,i,m] grad lam_m."""
        lam = np.atleast_2d(lam)
        E = np.zeros((len(lam), len(self.basis), self.nv))
        for i, (_, _, terms) in enumerate(self.basis):
            for c, alpha, m in terms:
                E[:, i, m] += c * np.prod(lam ** np.array(alpha), axis=1)
        return E

    def curl_values(self, lam):
        """Coefficients C[p, i, r] such that curl N_i(lam_p) = sum_r C[p,i,r] grad lam_q x grad lam_m,
        (q, m) = the r-th pair of _PAIRS (tets only)."""
        lam = np.atleast_2d(lam)
        C = np.zeros((len(lam), len(self.basis), 6))
        for i, (_, _, terms) in enumerate(self.basis):
            for c, alpha, r in _curl_terms(terms, self.nv):
                C[:, i, r] += c * np.prod(lam ** np.array(alpha), axis=1)
        return C


_TABLES = {}


def tables(order, nv):
    if (order, nv) not in _TABLES:
        _TABLES[(order, nv)] = ReferenceTables(order, nv)
    return _TABLES[(order, nv)]


# --------------------------------------------------------------- geometry --

def tet_gradients(nodes, tets):
    """Barycentric gradients (n_tets, 4, 3) and volumes (n_tets,)."""
    M = np.ones((len(tets), 4, 4))
    M[:, :, 1:] = nodes[tets]
    vol = np.abs(np.linalg.det(M)) / 6.0
    # Column i of inv(M) holds the coefficients [c0, cx, cy, cz] of lam_i.
    grads = np.linalg.inv(M)[:, 1:, :].transpose(0, 2, 1)
    return grads, vol


def tri_gradients(nodes, tris):
    """In-plane barycentric gradients (n_tris, 3, 3) and areas of 3-D triangles."""
    p = nodes[tris]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    nn = np.einsum("ij,ij->i", n, n)
    grads = np.stack([np.cross(n, p[:, (i + 2) % 3] - p[:, (i + 1) % 3])
                      for i in range(3)], axis=1) / nn[:, None, None]
    return grads, 0.5 * np.sqrt(nn)


# ------------------------------------------------------- element matrices --

def tet_matrices(grads, vol, order=1, eps=None, nu=None):
    """Local curl-curl and mass matrices, each (n_tets, nb, nb).

    With `eps` (n_tets, 3, 3), the mass matrix is integral(N_i . eps N_j) for a
    constant permittivity tensor per tet; otherwise it is integral(N_i . N_j).
    Likewise `nu` (n_tets, 3, 3), the inverse permeability tensor, enters the
    curl-curl matrix as integral(curl N_i . nu curl N_j).
    """
    tb = tables(order, 4)
    nb = len(tb.basis)
    if eps is None:
        G = np.einsum("tmk,tnk->tmn", grads, grads).reshape(len(vol), 16)
    else:
        G = np.einsum("tmk,tkl,tnl->tmn", grads, eps, grads).reshape(len(vol), 16)
    q, m = np.array(_PAIRS).T
    X = np.cross(grads[:, q], grads[:, m])                         # (nt, 6, 3)
    if nu is None:
        D = np.einsum("tpk,trk->tpr", X, X).reshape(len(vol), 36)
    else:
        D = np.einsum("tpk,tkl,trl->tpr", X, nu, X).reshape(len(vol), 36)
    scale = 6.0 * vol[:, None, None]
    T = (G @ tb.mass.reshape(nb * nb, 16).T).reshape(-1, nb, nb) * scale
    S = (D @ tb.stiff.reshape(nb * nb, 36).T).reshape(-1, nb, nb) * scale
    return S, T


def tri_mass(grads, area, order=1):
    """Local tangential mass matrix on triangles: integral of N_i . N_j dS."""
    tb = tables(order, 3)
    nb = len(tb.basis)
    G = np.einsum("tmk,tnk->tmn", grads, grads).reshape(len(area), 9)
    return (G @ tb.mass.reshape(nb * nb, 9).T).reshape(-1, nb, nb) * (2.0 * area[:, None, None])


def triangle_quadrature(n=5):
    """Collapsed (Duffy) Gauss rule on a triangle: barycentric points, weights summing to 1.

    Exact for polynomials of total degree <= 2n - 2.
    """
    x, w = np.polynomial.legendre.leggauss(n)
    x, w = (x + 1) / 2, w / 2
    u, v = np.meshgrid(x, x, indexing="ij")
    wu, wv = np.meshgrid(w, w, indexing="ij")
    l1 = u.ravel()
    l2 = ((1 - u) * v).ravel()
    lam = np.column_stack([1 - l1 - l2, l1, l2])
    return lam, (2 * wu * wv * (1 - u)).ravel()


def tri_projection(nodes, tris, field, order=1, n_quad=5):
    """Integral of N_i . field dS for each triangle basis function, shape (n_tris, nb).

    `field(points)` takes (..., 3) coordinates and returns (..., 3) vectors.
    """
    grads, area = tri_gradients(nodes, tris)
    lam, w = triangle_quadrature(n_quad)
    pts = np.einsum("qi,fik->fqk", lam, nodes[tris])
    f = field(pts)                                                  # (nf, nq, 3)
    E = tables(order, 3).values(lam)                                # (nq, nb, 3)
    N = np.einsum("qim,fmk->fqik", E, grads)
    return np.einsum("q,fqik,fqk->fi", w, N, f) * area[:, None]


def tet_values(grads, lam, order=1):
    """Basis values at barycentric points: (n_tets, n_points, nb, 3)."""
    E = tables(order, 4).values(lam)
    return np.einsum("pim,tmk->tpik", E, grads)


# ---------------------------------------------------------- curved (P2) tets --

def tet_quadrature(n):
    """Collapsed (Duffy) Gauss rule on the reference tet: barycentric points (n^3, 4) and
    weights summing to 1/6 (its volume). Exact for polynomials of total degree <= 2n - 3."""
    x, w = np.polynomial.legendre.leggauss(n)
    x, w = (x + 1) / 2, w / 2
    u, v, s = (a.ravel() for a in np.meshgrid(x, x, x, indexing="ij"))
    wu, wv, ws = (a.ravel() for a in np.meshgrid(w, w, w, indexing="ij"))
    x1 = u
    x2 = (1 - u) * v
    x3 = (1 - u) * (1 - v) * s
    lam = np.column_stack([1 - x1 - x2 - x3, x1, x2, x3])
    return lam, wu * wv * ws * (1 - u)**2 * (1 - v)


def p2_jacobian(X4, Xm, lam):
    """Jacobians J[t, q] = dx/dxi (3 x 3) of quadratic (10-node) tets at barycentric points.

    X4 (nt, 4, 3) vertices, Xm (nt, 6, 3) edge mid-nodes in TET_EDGES order; xi = (lam_1, lam_2, lam_3).
    x(lam) = sum_v X_v lam_v (2 lam_v - 1) + sum_e 4 Xm_e lam_a lam_b.
    """
    D = np.einsum("tvk,qv->tqvk", X4, 4 * lam - 1)                 # dx / dlam_v, lam independent
    for e, (a, b) in enumerate(TET_EDGES):
        D[:, :, a] += 4 * Xm[:, None, e] * lam[None, :, b, None]
        D[:, :, b] += 4 * Xm[:, None, e] * lam[None, :, a, None]
    return np.transpose(D[:, :, 1:] - D[:, :, :1], (0, 1, 3, 2))    # chain rule: lam_0 = 1 - sum xi


_XHAT = np.cross(_GHAT[4][np.array(_PAIRS)[:, 0]], _GHAT[4][np.array(_PAIRS)[:, 1]])     # (6, 3)


@functools.lru_cache(maxsize=None)
def _curved_reference(order):
    lam, w = tet_quadrature(order + 3)
    tb = tables(order, 4)
    N = np.einsum("qim,mk->qik", tb.values(lam), _GHAT[4])          # reference basis values (nq, nb, 3)
    C = np.einsum("qir,rk->qik", tb.curl_values(lam), _XHAT)         # reference curls (nq, nb, 3)
    return lam, w, N, C


def curved_tet_matrices(X4, Xm, order=1, eps=None, nu=None, chunk=96):
    """Local curl-curl and mass matrices (nt, nb, nb) of quadratic tets, by quadrature.

    Covariant Piola map: N = J^-T N_ref, curl N = J curl_ref N_ref / det J, so
      T_ij = sum_q w |det J| N_ref_i . (J^-1 eps J^-T) N_ref_j
      S_ij = sum_q w / |det J| curl_ref_i . (J^T nu J) curl_ref_j.
    eps, nu: (nt, 3, 3) tensors (None: identity). Also returns the Jacobian quality per tet,
    min(det J) / max(det J) over the quadrature points (<= 0: inverted)."""
    lam, w, N, C = _curved_reference(order)
    nt, nb, nq = len(X4), N.shape[1], len(w)
    dtype = complex if (eps is not None and np.iscomplexobj(eps)) or (nu is not None and np.iscomplexobj(nu)) else float
    S = np.zeros((nt, nb, nb), dtype)
    T = np.zeros((nt, nb, nb), dtype)
    quality = np.zeros(nt)
    Nf = N.transpose(0, 2, 1).reshape(nq * 3, nb)
    Cf = C.transpose(0, 2, 1).reshape(nq * 3, nb)
    for s0 in range(0, nt, chunk):
        sl = slice(s0, s0 + chunk)
        J = p2_jacobian(X4[sl], Xm[sl], lam)                           # (n, nq, 3, 3)
        det = np.linalg.det(J)
        sgn = np.sign(det[:, :1])
        quality[sl] = (det * sgn).min(1) / np.abs(det).max(1)
        adet = np.abs(det)
        Ji = np.linalg.inv(J)
        JiT = np.swapaxes(Ji, -1, -2)
        Me = Ji @ JiT if eps is None else Ji @ eps[sl][:, None] @ JiT
        Me = Me * (adet * w)[..., None, None]
        JT = np.swapaxes(J, -1, -2)
        Ke = JT @ J if nu is None else JT @ nu[sl][:, None] @ J
        Ke = Ke * (w / adet)[..., None, None]
        n = Me.shape[0]
        # T = sum_q N_q^T M_q N_q as one matrix product per tet
        A = np.einsum("qia,tqab->tiqb", N, Me).reshape(n, nb, nq * 3)
        T[sl] = A @ Nf
        A = np.einsum("qia,tqab->tiqb", C, Ke).reshape(n, nb, nq * 3)
        S[sl] = A @ Cf
    return S, T, quality


def element_matrices(mesh, sel, order=1, eps=None, nu=None):
    """(S, T) of the tets `sel` (index array) with tensor materials eps, nu ((len(sel), 3, 3) or None),
    straight tets in closed form and curved ones (mesh.curved) by quadrature."""
    sel = np.asarray(sel)
    grads, vol = tet_gradients(mesh.nodes, mesh.tets[sel])
    S, T = tet_matrices(grads, vol, order, eps, nu)
    cur = mesh.curved[sel] if getattr(mesh, "curved", None) is not None else None
    if cur is not None and cur.any():
        c = np.flatnonzero(cur)
        t = sel[c]
        Sc, Tc, _ = curved_tet_matrices(mesh.nodes[mesh.tets[t]], mesh.mid[mesh.tet_edges[t]], order,
                                        None if eps is None else eps[c], None if nu is None else nu[c])
        S, T = S.astype(np.result_type(S, Sc)), T.astype(np.result_type(T, Tc))
        S[c], T[c] = Sc, Tc
    return S, T


def curved_values(mesh, tet, lam, order=1):
    """Basis values (n_points, nb, 3) at barycentric points of the given tets (one point each),
    through the quadratic map where the tet is curved."""
    grads, _ = tet_gradients(mesh.nodes, mesh.tets[tet])
    E = tables(order, 4).values(lam)
    N = np.einsum("pim,pmk->pik", E, grads)
    cur = mesh.curved[tet] if getattr(mesh, "curved", None) is not None else None
    if cur is not None and cur.any():
        c = np.flatnonzero(cur)
        t = tet[c]
        for k, ti in enumerate(t):
            J = p2_jacobian(mesh.nodes[mesh.tets[ti]][None], mesh.mid[mesh.tet_edges[ti]][None], lam[c[k]][None])[0, 0]
            Nr = E[c[k]] @ _GHAT[4]
            N[c[k]] = Nr @ np.linalg.inv(J)                              # rows: (J^-T N_ref)^T
    return N
