"""Tetrahedral meshes with the edge/face connectivity needed by edge elements."""
import itertools

import numpy as np

# Local node pairs of the 6 edges of a tetrahedron, the 4 faces of a
# tetrahedron, and the 3 edges of a triangle. Pairs are always (low, high).
TET_EDGES = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
TET_FACES = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
TRI_EDGES = np.array([[0, 1], [0, 2], [1, 2]])


class TetMesh:
    """Tetrahedral mesh with globally oriented edges.

    Each tet's node list is sorted ascending and each global edge points from
    its lower to its higher node index. With this convention, local edge (i, j)
    with i < j of any tet already has the global direction, so assembly needs
    no sign bookkeeping.
    """

    def __init__(self, nodes, tets):
        self.nodes = np.asarray(nodes, dtype=float)
        self.tets = np.sort(np.asarray(tets, dtype=np.int64), axis=1)

        pairs = self.tets[:, TET_EDGES].reshape(-1, 2)
        self.edges, inverse = np.unique(pairs, axis=0, return_inverse=True)
        self.tet_edges = inverse.reshape(-1, 6)
        self._edge_keys = self.edges[:, 0] * len(self.nodes) + self.edges[:, 1]

        faces = self.tets[:, TET_FACES].reshape(-1, 3)
        self.faces, inverse, counts = np.unique(faces, axis=0, return_inverse=True, return_counts=True)
        self.tet_faces = inverse.reshape(-1, 4)
        self.boundary_faces = self.faces[counts == 1]
        n = len(self.nodes)
        self._face_keys = (self.faces[:, 0] * n + self.faces[:, 1]) * n + self.faces[:, 2]
        self.mid = None                     # edge mid-nodes (n_edges, 3) of a curved (second-order) mesh
        self.curved = None                  # per tet: True where an edge mid-node is off its chord

    def set_midpoints(self, mid, tol=1e-9):
        """Second-order geometry: the mid-node of every edge (n_edges, 3). Tets with an edge whose
        mid-node lies off the chord's midpoint (more than tol x its length) become curved."""
        mid = np.asarray(mid, float)
        p = self.nodes[self.edges]
        dev = np.linalg.norm(mid - p.mean(axis=1), axis=1)
        bent = dev > tol * np.linalg.norm(p[:, 1] - p[:, 0], axis=1)
        if not bent.any():
            self.mid = self.curved = None
            return self
        self.mid = mid
        self.curved = bent[self.tet_edges].any(axis=1)
        return self

    @property
    def chord_midpoints(self):
        return self.nodes[self.edges].mean(axis=1)

    @property
    def n_edges(self):
        return len(self.edges)

    @property
    def centroids(self):
        return self.nodes[self.tets].mean(axis=1)

    def edge_index(self, a, b):
        """Global indices of edges (a, b), a < b."""
        return np.searchsorted(self._edge_keys, a * len(self.nodes) + b)

    def face_edges(self, faces):
        """(n_faces, 3) global edge indices of sorted triangles."""
        pairs = faces[:, TRI_EDGES]
        return self.edge_index(pairs[..., 0], pairs[..., 1])

    def face_index(self, faces):
        """Global indices of sorted triangles in `self.faces`."""
        n = len(self.nodes)
        return np.searchsorted(self._face_keys, (faces[:, 0] * n + faces[:, 1]) * n + faces[:, 2])

    def boundary_faces_on_plane(self, axis, value, tol=1e-9):
        """Boundary triangles lying in the plane coord[axis] == value."""
        coords = self.nodes[self.boundary_faces, axis]
        return self.boundary_faces[np.all(np.abs(coords - value) < tol, axis=1)]


def grid_coords(breakpoints, h):
    """1-D grid passing through every breakpoint with spacing <= h.

    Put material interfaces in `breakpoints` so element faces align with them.
    """
    pts = [breakpoints[0]]
    for a, b in zip(breakpoints[:-1], breakpoints[1:]):
        n = max(1, int(np.ceil((b - a) / h - 1e-9)))
        pts.extend(np.linspace(a, b, n + 1)[1:])
    return np.array(pts)


def box_mesh(xs, ys, zs):
    """Structured tet mesh of a box from 1-D coordinate arrays.

    Each hexahedral cell is split into 6 tets (Kuhn subdivision), which is
    conforming across neighbouring cells.
    """
    xs, ys, zs = (np.asarray(v, dtype=float) for v in (xs, ys, zs))
    nx, ny, nz = len(xs) - 1, len(ys) - 1, len(zs) - 1
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    nodes = np.column_stack([X.ravel(order="F"), Y.ravel(order="F"), Z.ravel(order="F")])

    i, j, k = (v.ravel() for v in np.meshgrid(np.arange(nx), np.arange(ny),
                                              np.arange(nz), indexing="ij"))

    def node_id(di, dj, dk):
        return (i + di) + (nx + 1) * ((j + dj) + (ny + 1) * (k + dk))

    tets = []
    for perm in itertools.permutations(range(3)):
        corner = [0, 0, 0]
        verts = [node_id(*corner)]
        for axis in perm:
            corner[axis] = 1
            verts.append(node_id(*corner))
        tets.append(np.column_stack(verts))
    return TetMesh(nodes, np.vstack(tets))
