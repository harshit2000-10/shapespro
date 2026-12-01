"""Global numbering of edge-element degrees of freedom.

Layout (each block only from the order that introduces it, so an order-n solution
contains the order n-1 one):
  order 1:  [ Whitney W_e for every edge ]
  order 2:  [ gradient G_e for every edge | F1_f, F2_f for every face ]
  order 3:  [ gradient G3_e for every edge | F3_f..F6_f for every face | I1_t..I3_t for every tet ]
"""
import numpy as np
import scipy.sparse as sp

from .elements import MAX_ORDER, tables

EDGE_KINDS = ("W", "G", "G3")                 # slot of each edge function
FACE_KINDS = ("F1", "F2", "F3", "F4", "F5", "F6")
CELL_KINDS = ("I1", "I2", "I3")


class EdgeSpace:
    def __init__(self, mesh, order=1):
        if order not in range(1, MAX_ORDER + 1):
            raise ValueError(f"order must be 1 to {MAX_ORDER}")
        self.mesh, self.order = mesh, order
        self.n_edges, self.n_faces, self.n_tets = mesh.n_edges, len(mesh.faces), len(mesh.tets)
        self.edge_slots = order                                # functions per edge
        self.face_slots = {1: 0, 2: 2, 3: 6}[order]            # per face
        self.cell_slots = {1: 0, 2: 0, 3: 3}[order]            # per tet
        ne, nf, nt = self.n_edges, self.n_faces, self.n_tets
        self.n_dofs = order * ne + self.face_slots * nf + self.cell_slots * nt
        self.tet_dofs = self._map(tables(order, 4).basis, mesh.tet_edges, mesh.tet_faces, np.arange(nt)[:, None])

    # ------------------------------------------------------------ numbering ----
    def edge_dof(self, slot, e):
        """Global DOF of edge function `slot` (0 W, 1 G, 2 G3) on edges e."""
        ne, nf = self.n_edges, self.n_faces
        return np.asarray(e) + (0, ne, 2 * ne + 2 * nf)[slot]

    def face_dof(self, slot, f):
        """Global DOF of face function `slot` (0..5 = F1..F6) on faces f."""
        ne, nf = self.n_edges, self.n_faces
        f = np.asarray(f)
        return 2 * ne + 2 * f + slot if slot < 2 else 3 * ne + 2 * nf + 4 * f + (slot - 2)

    def cell_dof(self, slot, t):
        ne, nf = self.n_edges, self.n_faces
        return 3 * ne + 6 * nf + 3 * np.asarray(t) + slot

    def _map(self, basis, edges, faces, tets=None):
        cols = []
        for kind, ent, _ in basis:
            if kind in EDGE_KINDS:
                cols.append(self.edge_dof(EDGE_KINDS.index(kind), edges[:, ent]))
            elif kind in FACE_KINDS:
                cols.append(self.face_dof(FACE_KINDS.index(kind), faces[:, ent]))
            else:
                cols.append(self.cell_dof(CELL_KINDS.index(kind), tets[:, 0]))
        return np.column_stack(cols)

    def face_dofs(self, tris):
        """(n_tris, nb) global DOFs of boundary triangles, ordered as the triangle basis."""
        return self._map(tables(self.order, 3).basis, self.mesh.face_edges(tris),
                         self.mesh.face_index(tris)[:, None])

    def dofs_on(self, tris):
        """Sorted unique DOFs whose tangential trace lives on the given triangles."""
        return np.unique(self.face_dofs(tris))

    # ------------------------------------------------------- scalar potentials ----
    # Potentials: one per node (P1 hat functions); for order >= 2 the edge bubble lam_a lam_b per
    # edge (gradient = G_e); for order 3 also lam_a lam_b (lam_b - lam_a) per edge (gradient = G3_e)
    # and lam_i lam_j lam_k per face (gradient = F3_f).
    def potential_index(self, kind, ent):
        """Potential numbers: kind 0 node, 1 edge bubble, 2 edge cubic, 3 face bubble."""
        nn, ne = len(self.mesh.nodes), self.n_edges
        return np.asarray(ent) + (0, nn, nn + ne, nn + 2 * ne)[kind]

    @property
    def n_potentials(self):
        nn, ne, nf = len(self.mesh.nodes), self.n_edges, self.n_faces
        return {1: nn, 2: nn + ne, 3: nn + 2 * ne + nf}[self.order]

    def discrete_gradient(self):
        """Sparse (n_dofs, n_potentials) map from scalar potentials to edge DOFs (exact: the
        gradient of every potential is a combination of basis functions)."""
        mesh = self.mesh
        ne = self.n_edges
        rows = [np.repeat(np.arange(ne), 2)]
        cols = [mesh.edges.ravel()]
        vals = [np.tile([-1.0, 1.0], ne)]
        e = np.arange(ne)
        if self.order >= 2:
            rows.append(self.edge_dof(1, e))
            cols.append(self.potential_index(1, e))
            vals.append(np.ones(ne))
        if self.order >= 3:
            f = np.arange(self.n_faces)
            rows += [self.edge_dof(2, e), self.face_dof(2, f)]
            cols += [self.potential_index(2, e), self.potential_index(3, f)]
            vals += [np.ones(ne), np.ones(len(f))]
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(self.n_dofs, self.n_potentials))

    def potentials_on(self, tris):
        """Potential indices (nodes and, for order >= 2, edge / face bubbles) on the given triangles."""
        out = [np.unique(tris)]
        if self.order >= 2:
            e = np.unique(self.mesh.face_edges(tris))
            out.append(self.potential_index(1, e))
            if self.order >= 3:
                out += [self.potential_index(2, e), self.potential_index(3, np.unique(self.mesh.face_index(tris)))]
        return np.concatenate(out)


def as_space(mesh_or_space, order=1):
    """The edge-element space of a mesh (EdgeSpace on tets; a structured mesh's own space for bricks and prisms,
    structured.CellSpace), or the space itself."""
    if isinstance(mesh_or_space, EdgeSpace) or hasattr(mesh_or_space, "tet_dofs"):
        return mesh_or_space
    if hasattr(mesh_or_space, "make_space"):
        return mesh_or_space.make_space(order)
    return EdgeSpace(mesh_or_space, order)
