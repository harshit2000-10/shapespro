"""Resonant modes of closed PEC cavities:  S e = k^2 T e.

The curl-curl operator S vanishes on every discrete gradient field, so the
plain eigenproblem has a huge spurious k = 0 eigenspace. Iterative eigensolvers
converge badly when forced into that degenerate cluster. We remove it with a
Lagrange multiplier p enforcing weak divergence-free fields, G^T T e = 0, with
G the discrete gradient (potentials -> edge DOFs):

    [ S      T G ] [e]         [ T  0 ] [e]
    [ G^T T  0   ] [p]  = k^2  [ 0  0 ] [p]

Gradient modes move to k = infinity, the saddle-point matrix is invertible at
shift 0, and shift-invert about 0 returns exactly the lowest physical modes.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh

from .assembly import assemble_volume
from .constants import C0
from .linsolve import factorized
from .space import EdgeSpace


def cavity_modes(mesh, n_modes=10, eps_r=1.0, mu_r=1.0, order=1):
    """Lowest `n_modes` resonant frequencies (Hz) and DOF vectors of a PEC cavity.

    Materials must be lossless (real eps_r, mu_r). Returns (freqs, fields, space);
    fields[:, i] are coefficients in `space` (an EdgeSpace of the given order).
    """
    space = EdgeSpace(mesh, order)
    S, T = assemble_volume(space, eps_r, mu_r)
    walls = mesh.boundary_faces
    free = np.ones(space.n_dofs, dtype=bool)
    free[space.dofs_on(walls)] = False                    # tangential E = 0 on PEC
    G = space.discrete_gradient()
    interior = np.ones(G.shape[1], dtype=bool)
    interior[space.potentials_on(walls)] = False          # potential = 0 on PEC

    S_ff, T_ff = S[free][:, free], T[free][:, free]
    C = T_ff @ G[free][:, interior]
    n_e, n_p = S_ff.shape[0], C.shape[1]
    K = sp.bmat([[S_ff, C], [C.T, None]], format="csr")
    M = sp.block_diag([T_ff, sp.csr_matrix((n_p, n_p))], format="csr")

    OPinv = LinearOperator(K.shape, matvec=factorized(K, symmetric=True), dtype=float)
    vals, vecs = eigsh(K, k=n_modes, M=M, sigma=0.0, which="LM", OPinv=OPinv)

    order_ = np.argsort(vals)
    freqs = C0 * np.sqrt(np.abs(vals[order_])) / (2 * np.pi)
    fields = np.zeros((space.n_dofs, n_modes))
    fields[free] = vecs[:n_e, order_]
    return freqs, fields, space
