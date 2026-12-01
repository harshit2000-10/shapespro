"""Turning DOF vectors back into field vectors."""
import numpy as np

from .elements import tet_gradients, tet_values
from .space import as_space


def field_at_points(space, x, lam, tets=None):
    """E-field (n_tets, n_points, 3) at barycentric points `lam` (n_points, 4) of each tet."""
    space = as_space(space)
    mesh = space.mesh
    tets = np.arange(len(mesh.tets)) if tets is None else tets
    grads, _ = tet_gradients(mesh.nodes, mesh.tets[tets])
    N = tet_values(grads, lam, space.order)                       # (nt, np, nb, 3)
    return np.einsum("ti,tpik->tpk", x[space.tet_dofs[tets]], N)


def field_at_centroids(space, x):
    """E-field vector (n_tets, 3) at each tet centroid."""
    return field_at_points(space, x, np.full((1, 4), 0.25))[:, 0]
