"""Effective permittivity of a periodic lattice from ONE conforming unit cell (quasi-static).

For a lattice whose cell is much smaller than the wavelength, the effective permittivity
tensor follows from the periodic cell problem (two-scale homogenization): for each
direction j find the periodic potential phi_j with

    div( eps (grad phi_j + e_j) ) = 0      in the cell,  phi_j periodic,

and average the displacement:  eps_eff[:, j] = < eps (grad phi_j + e_j) >.

The cell is meshed conformingly (conform.cut_mesh on a structured, translation-invariant
background, so opposite faces match and the mesh is periodic), every element holds one
material, and the problem is solved with linear (P1) elements; complex eps (lossy) is
fine. No sub-cell averaging is involved, so this is the reference for the voxel path.
The same applies to mu (replace eps by mu).

    eps_eff = homogenize_cell(lattice, eps_solid=8-4j, h=0.12e-3)     # 3x3 complex tensor
"""
import numpy as np
import scipy.sparse as sp

from .conform import cut_mesh, sdf_lattice
from .elements import tet_gradients, tri_gradients

EPS0 = 8.8541878128e-12
from .mesh import box_mesh


def cell_mesh(bodies, cell, h, snap=0.1):
    """Periodic conforming tet mesh of one cell [0, cell].

    bodies: list of (phi_fn, label) applied in order (later bodies win where they overlap);
    label 0 is the background. Returns (nodes, tets, labels).
    """
    cell = np.asarray(cell, float)
    n = np.maximum(np.round(cell / h).astype(int), 1)
    m = box_mesh(*(np.linspace(0, c, k + 1) for c, k in zip(cell, n)))
    nodes, tets = m.nodes, m.tets
    labels = np.zeros(len(tets), int)
    for phi_fn, lab in bodies:
        nodes, tets, parent, inside = cut_mesh(nodes, tets, phi_fn(nodes), snap)
        labels = np.where(inside, lab, labels[parent])
    return nodes, tets, labels


def _periodic_index(nodes, cell):
    """Reduced index of each node: nodes on opposite faces (edges, corners) share one."""
    key = np.round(np.mod(nodes, cell) / cell * 2e8).astype(np.int64)
    key = np.where(key >= 2e8, 0, key)                         # x = cell wraps to x = 0
    _, idx = np.unique(key, axis=0, return_inverse=True)
    return idx.ravel(), int(idx.max()) + 1


def coating_tau(rs, f):
    """Surface 'permittivity x thickness' (m) of a conductive sheet of R_s ohm per square at f (Hz): a film of
    conductivity sigma and thickness t has eps = -j sigma / (w eps0) over t, and sigma t = 1 / R_s. R_s may be
    complex (a sheet impedance with a reactive part)."""
    return -1j / (2 * np.pi * f * EPS0 * rs)


def interface_faces(tets, labels, lab):
    """Node triplets (m, 3) of the faces between tets of label `lab` and tets of any other label."""
    f = np.concatenate([tets[:, [0, 1, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]])
    own = np.tile(np.asarray(labels) == lab, 4)
    key = np.sort(f, axis=1)
    order = np.lexsort(key.T[::-1])
    key, own = key[order], own[order]
    pair = np.all(key[1:] == key[:-1], axis=1) & (own[1:] != own[:-1])
    return key[1:][pair]


def homogenize(nodes, tets, eps, cell, sheets=()):
    """Effective tensor (3, 3) of a periodic cell mesh with per-tet scalar values eps.
    sheets: [(faces (m, 3) node ids, tau)]: conductive coatings on internal surfaces, each a tangential surface
    term tau * grad_T phi . grad_T psi (coating_tau); they add to the averaged displacement as tau P_T (grad phi + e)."""
    from .linsolve import SparseFactor
    cell = np.asarray(cell, float)
    G, vol = tet_gradients(nodes, tets)                         # (nt, 4, 3)
    eps = np.asarray(eps, complex)
    red, nr = _periodic_index(nodes, cell)
    r = red[tets]                                               # reduced dofs per tet
    Ke = (vol * eps)[:, None, None] * np.einsum("tik,tjk->tij", G, G)
    rows = np.repeat(r, 4, axis=1).ravel()
    cols = np.tile(r, (1, 4)).ravel()
    K = sp.csr_matrix((Ke.ravel(), (rows, cols)), shape=(nr, nr))
    F = np.zeros((nr, 3), complex)
    for j in range(3):
        np.add.at(F[:, j], r.ravel(), (-(vol * eps)[:, None] * G[:, :, j]).ravel())
    surf = []
    for faces, tau in sheets:
        if not len(faces):
            continue
        g, area = tri_gradients(nodes, faces)                   # in-plane gradients (m, 3, 3), areas
        rr = red[faces]
        w = tau * area
        Ks = w[:, None, None] * np.einsum("tik,tjk->tij", g, g)
        K = K + sp.csr_matrix((Ks.ravel(), (np.repeat(rr, 3, axis=1).ravel(), np.tile(rr, (1, 3)).ravel())), shape=(nr, nr))
        for j in range(3):
            np.add.at(F[:, j], rr.ravel(), (-w[:, None] * g[:, :, j]).ravel())
        p = nodes[faces]
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        surf.append((g, rr, w, n))
    free = np.arange(1, nr)                                     # fix the constant: phi = 0 at one node
    Kf = K[free][:, free].tocsr()
    fac = SparseFactor(Kf, symmetric=True)
    phi = np.zeros((nr, 3), complex)
    phi[free] = fac.solve(F[free]).reshape(len(free), 3)
    V = vol.sum()
    out = np.zeros((3, 3), complex)
    for j in range(3):
        grad = np.einsum("tik,ti->tk", G, phi[r, j])             # grad phi_j per tet
        field = grad + np.eye(3)[j]
        out[:, j] = (eps[:, None] * field * vol[:, None]).sum(0) / V
        for g, rr, w, n in surf:                                # sheet current: tangential field on the coating
            et = np.eye(3)[j] - n * n[:, j:j + 1]
            out[:, j] += ((np.einsum("tik,ti->tk", g, phi[rr, j]) + et) * w[:, None]).sum(0) / V
    return out


def homogenize_cell(lattice, eps_solid, eps_background=1.0, h=None, snap=0.1):
    """eps_eff (3, 3) of a PeriodicLattice whose solid has eps_solid, at mesh size h (m).

    Default h: a fifth of the typical wall thickness, at most a twentieth of the cell.
    Returns (eps_eff, info) with the mesh size, element count and meshed solid fraction.
    """
    from .conform import wall_thickness
    cell = np.asarray(lattice.cell, float)
    if h is None:
        h = min(wall_thickness(lattice) / 5, cell.min() / 20)
    phi = sdf_lattice(lattice)
    shifted = lambda p: phi(p + lattice.origin)                  # noqa: E731  (cell mesh starts at 0)
    nodes, tets, labels = cell_mesh([(shifted, 1)], cell, h, snap)
    eps = np.where(labels == 1, complex(eps_solid), complex(eps_background))
    G, vol = tet_gradients(nodes, tets)
    info = {"h": h, "tets": len(tets), "solid_fraction": float(vol[labels == 1].sum() / vol.sum())}
    return homogenize(nodes, tets, eps, cell), info


def homogenize_part(bodies, cell, h, fill=(1.0, 1.0), snap=0.1, extra_sets=(), coatings=None, f=None, note=lambda m: None):
    """eps_eff and mu_eff (3x3 each; mu None if nothing is magnetic) of a periodic cell with
    several bodies. bodies: list of (PeriodicLattice, eps, mu), later bodies win where they
    overlap; fill: (eps, mu) of the empty space. All lattices share the cell and origin.
    extra_sets: more material values on the same mesh (e.g. a dispersive material at other
    frequencies), each ([eps per body], [mu per body], (fill eps, fill mu)); their tensors are
    returned in info["sets"] as (eps_eff, mu_eff or None). coatings: R_s (ohm per square, 0 = none) of a conductive
    coating on each body's surface; with coatings, f (Hz) is the frequency of the main result and each extra set
    carries its own frequency as a 4th item.
    note(msg): progress for the status line (meshing, then solving: each can take minutes on a fine cell mesh).
    Returns (eps_eff, mu_eff, info)."""
    cell = np.asarray(cell, float)
    fns = []
    for k, (lat, _, _) in enumerate(bodies, start=1):
        phi = sdf_lattice(lat)
        fns.append(((lambda f, o: (lambda p: f(p + o)))(phi, lat.origin), k))
    nodes, tets, labels = cell_mesh(fns, cell, h, snap)
    note(f"solving the cell problem ({len(tets):,} tets)")
    eps_tab = np.array([complex(fill[0])] + [complex(e) for _, e, _ in bodies])
    mu_tab = np.array([complex(fill[1])] + [complex(m) for _, _, m in bodies])
    # R_s per body: a number, or a callable f -> complex sheet impedance (a film with its skin effect)
    coat = [(interface_faces(tets, labels, k), rs) for k, rs in enumerate(coatings or [], start=1)
            if callable(rs) or rs]
    sheets_at = lambda fr: [(fc, coating_tau(complex(rs(fr)) if callable(rs) else float(rs), fr)) for fc, rs in coat]         if coat else ()                                                                          # noqa: E731
    if coat and not f:
        raise ValueError("a coated cell needs the frequency of its homogenization")
    eps_eff = homogenize(nodes, tets, eps_tab[labels], cell, sheets_at(f))
    mu_eff = homogenize(nodes, tets, mu_tab[labels], cell) if np.any(mu_tab != 1) else None
    _, vol = tet_gradients(nodes, tets)
    info = {"h": float(h), "tets": int(len(tets)),
            "fractions": [float(vol[labels == k].sum() / vol.sum()) for k in range(len(eps_tab))], "sets": [],
            "coated_faces": int(sum(len(fc) for fc, _ in coat))}
    for item in extra_sets:
        eps_b, mu_b, (fe, fm) = item[:3]
        fr = item[3] if len(item) > 3 else f
        et = np.array([complex(fe)] + [complex(e) for e in eps_b])
        mt = np.array([complex(fm)] + [complex(m) for m in mu_b])
        info["sets"].append((homogenize(nodes, tets, et[labels], cell, sheets_at(fr)),
                             homogenize(nodes, tets, mt[labels], cell) if np.any(mt != 1) else None))
    return eps_eff, mu_eff, info


class CellProblem:
    """A meshed periodic cell, solved for any set of material values without re-meshing.

    labels: material index per tet (0 = background). The cell stiffness and right-hand
    sides are linear in the per-label values, so they are assembled once per label and
    recombined for each material set: K = sum_l eps_l K_l, F = sum_l eps_l F_l.
    """

    def __init__(self, nodes, tets, labels, cell):
        self.cell = np.asarray(cell, float)
        self.labels = np.asarray(labels)
        G, vol = tet_gradients(nodes, tets)
        self.vol = vol
        red, nr = _periodic_index(nodes, self.cell)
        r = red[tets]
        self.nr = nr
        self.G, self.r = G, r
        rows = np.repeat(r, 4, axis=1).ravel()
        cols = np.tile(r, (1, 4)).ravel()
        Ke = vol[:, None, None] * np.einsum("tik,tjk->tij", G, G)
        self.K, self.F = {}, {}
        for lab in np.unique(self.labels):
            m = self.labels == lab
            self.K[lab] = sp.csr_matrix((Ke[m].ravel(), (np.repeat(r[m], 4, axis=1).ravel(),
                                                         np.tile(r[m], (1, 4)).ravel())), shape=(nr, nr))
            F = np.zeros((nr, 3))
            for j in range(3):
                np.add.at(F[:, j], r[m].ravel(), (-vol[m][:, None] * G[m][:, :, j]).ravel())
            self.F[lab] = F
        self.fractions = {int(lab): float(vol[self.labels == lab].sum() / vol.sum()) for lab in self.K}
        self.area = interface_area(nodes, tets, labels) / np.prod(self.cell) if len(self.K) > 1 else 0.0

    def solve(self, values):
        """Effective tensor (3, 3) for values {label: eps}."""
        from .linsolve import SparseFactor
        K = sum(complex(values[l]) * self.K[l] for l in self.K)
        F = sum(complex(values[l]) * self.F[l] for l in self.K)
        free = np.arange(1, self.nr)
        phi = np.zeros((self.nr, 3), complex)
        phi[free] = SparseFactor(K[free][:, free].tocsr(), symmetric=True).solve(F[free]).reshape(len(free), 3)
        eps = np.array([complex(values[l]) for l in self.labels])
        out = np.zeros((3, 3), complex)
        V = self.vol.sum()
        for j in range(3):
            field = np.einsum("tik,ti->tk", self.G, phi[self.r, j]) + np.eye(3)[j]
            out[:, j] = (eps[:, None] * field * self.vol[:, None]).sum(0) / V
        return out


def interface_area(nodes, tets, labels):
    """Total area (m^2) of the faces between tets of different labels (the material interface)."""
    f = np.concatenate([tets[:, [0, 1, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]])
    lab = np.tile(np.asarray(labels), 4)
    key = np.sort(f, axis=1)
    order = np.lexsort(key.T[::-1])
    key, lab = key[order], lab[order]
    same = np.all(key[1:] == key[:-1], axis=1) & (lab[1:] != lab[:-1])
    t = nodes[key[1:][same]]
    return float(0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum())
