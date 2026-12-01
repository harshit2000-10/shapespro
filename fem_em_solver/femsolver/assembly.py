"""Global sparse matrix assembly.

Functions take an EdgeSpace (or a TetMesh, meaning a first-order space).
"""
import numpy as np
import scipy.sparse as sp

from .elements import curved_tet_matrices, tet_gradients, tet_matrices, tri_gradients, tri_mass, tri_projection
from .space import as_space


def _scatter(dofs, local, n):
    rows = np.broadcast_to(dofs[:, :, None], local.shape).ravel()
    cols = np.broadcast_to(dofs[:, None, :], local.shape).ravel()
    return sp.csr_matrix((local.ravel(), (rows, cols)), shape=(n, n))  # sums duplicates


def per_tet(value, n_tets):
    """Broadcast a scalar or per-tet material value to an (n_tets,) array."""
    return np.broadcast_to(np.asarray(value), (n_tets,))


def assemble_volume(space, eps_r=1.0, mu_r=1.0, chunk=20000):
    """Global curl-curl matrix S (with 1/mu_r) and mass matrix T (with eps_r).

    The discrete wave equation is (S - k0^2 T) e = rhs. eps_r and mu_r may be
    scalars or per-tet arrays, and may be complex (lossy: eps' - j eps'').
    eps_r and mu_r may also be per-tet tensor arrays (n_tets, 3, 3), e.g. from
    anisotropic sub-cell averaging. Curved tets (mesh.curved) are integrated by quadrature
    through their quadratic geometry.
    """
    space = as_space(space)
    if hasattr(space, "assemble_volume"):                 # bricks / prisms (structured.CellSpace)
        return space.assemble_volume(eps_r, mu_r, chunk)
    mesh = space.mesh
    nt = len(mesh.tets)
    mu = np.asarray(mu_r)
    nu_tensor = np.linalg.inv(mu) if mu.ndim == 3 else None
    nu = None if nu_tensor is not None else 1.0 / per_tet(mu, nt)
    eps = np.asarray(eps_r)
    tensor = eps.ndim == 3
    if not tensor:
        eps = per_tet(eps, nt)
    curved = mesh.curved if getattr(mesh, "curved", None) is not None else np.zeros(nt, bool)
    straight = np.flatnonzero(~curved)
    S = T = 0
    for start in range(0, len(straight), chunk):
        sl = straight[start:start + chunk]
        grads, vol = tet_gradients(mesh.nodes, mesh.tets[sl])
        S_loc, T_loc = tet_matrices(grads, vol, space.order, eps[sl] if tensor else None,
                                    nu_tensor[sl] if nu_tensor is not None else None)
        dofs = space.tet_dofs[sl]
        S = S + _scatter(dofs, S_loc if nu is None else S_loc * nu[sl, None, None], space.n_dofs)
        T = T + _scatter(dofs, T_loc if tensor else T_loc * eps[sl, None, None], space.n_dofs)
    bent = np.flatnonzero(curved)
    if len(bent):
        eye = np.eye(3)
        e_c = eps[bent] if tensor else eps[bent][:, None, None] * eye
        n_c = nu_tensor[bent] if nu_tensor is not None else nu[bent][:, None, None] * eye
        S_loc, T_loc, _ = curved_tet_matrices(mesh.nodes[mesh.tets[bent]], mesh.mid[mesh.tet_edges[bent]],
                                              space.order, e_c, n_c)
        S = S + _scatter(space.tet_dofs[bent], S_loc, space.n_dofs)
        T = T + _scatter(space.tet_dofs[bent], T_loc, space.n_dofs)
    return S, T


def assemble_surface_mass(space, faces):
    """Global tangential mass matrix over a set of boundary triangles."""
    space = as_space(space)
    if hasattr(space, "surface_mass"):
        return space.surface_mass(faces)
    grads, area = tri_gradients(space.mesh.nodes, faces)
    return _scatter(space.face_dofs(faces), tri_mass(grads, area, space.order), space.n_dofs)


def assemble_surface_projection(space, faces, field):
    """Global vector of integral(N_i . field) dS over a set of boundary triangles."""
    space = as_space(space)
    if hasattr(space, "surface_projection"):
        return space.surface_projection(faces, field)
    local = tri_projection(space.mesh.nodes, faces, field, space.order)
    out = np.zeros(space.n_dofs, dtype=local.dtype)
    np.add.at(out, space.face_dofs(faces).ravel(), local.ravel())
    return out


def connectivity(space, faces=None):
    """Structural sparsity pattern (all ones) of the volume matrices, plus a surface's.

    Value-based patterns are unreliable: an entry summed over neighbouring
    elements can be exactly 0.0 for one material/frequency and ~1e-20 for
    another, and SciPy drops exact zeros.
    """
    space = as_space(space)
    nb = space.tet_dofs.shape[1]
    P = _scatter(space.tet_dofs, np.ones((len(space.tet_dofs), nb, nb)), space.n_dofs)
    if faces is not None and len(faces):
        fd = space.face_dofs(faces)
        P = P + _scatter(fd, np.ones((len(fd), fd.shape[1], fd.shape[1])), space.n_dofs)
    return P

