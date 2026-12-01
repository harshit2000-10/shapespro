"""Bloch band structure of a periodic unit cell: the photonic bands f_n(k) of the lattice.

For one cell [0, ax] x [0, ay] x [0, az] with per-tet eps and mu (scalars or tensors), find the
frequencies of the Bloch waves  E(r + L_i) = E(r) exp(-j k_i L_i)  (time convention exp(+j w t)):

    curl(nu curl E) = k0^2 eps E        for each wavevector k on a path through the Brillouin zone.

Edge elements on a structured periodic mesh; the DOFs on the x, y, z = max faces are eliminated
with their Bloch phases (e_full = Q(k) e, as FloquetCell does for two directions), and the
gradient null space of the curl-curl operator is removed with a Lagrange multiplier, as in
eigen.py, using Bloch-periodic potentials (phi_full = Qp(k) phi):

    [ S_r      C^H ] [e]          [ T_r  0 ] [e]
    [ C        0   ] [p]  =  k0^2 [ 0    0 ] [p],    S_r = Q^H S Q,  T_r = Q^H T Q,  C = Qp^H G^H T Q

Shift-invert about a small negative shift returns the lowest bands. At Gamma the constraint rows
are dependent (a constant potential imposes nothing) and the matrix is singular; there the (2, 2)
block gets one diagonal entry, -d at the first potential, which frees that redundant row and
changes no mode. Every wavevector then has the same sparsity pattern, so the ordering is computed
once and only the numeric factorization is redone per k. Materials are taken lossless (eps', mu'):
bands of the lossless lattice.

What it tells about homogenization (homogenization_limits): along Gamma-Z (the incidence
direction of a slab) the lowest band starts as the light line of the effective medium,
f = c k / (2 pi n_eff); where it bends away from that line the cell is no longer "small",
and at the zone edge k = pi / az it ends in a Bragg stop band. Validated against the analytic
bands of a homogeneous cell (folded light lines) and of a 1-D layered crystal
(tests/test_bands.py).
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigs

from .assembly import assemble_volume
from .constants import C0
from .elements import tet_gradients, tet_quadrature, tet_values
from .linsolve import SparseFactor
from .space import EdgeSpace

POINTS = {"G": (0.0, 0.0, 0.0), "X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0),
          "M": (1.0, 1.0, 0.0), "R": (1.0, 1.0, 1.0)}           # in units of pi / L per axis
LABELS = {"G": "Γ", "X": "X", "Y": "Y", "Z": "Z", "M": "M", "R": "R"}


class BlochCell:
    """A periodic cell (structured mesh whose max faces are translates of its min faces)."""

    def __init__(self, mesh, eps_r=1.0, mu_r=1.0, order=2):
        self.mesh, self.order = mesh, order
        self.space = space = EdgeSpace(mesh, order)
        self.lo, self.hi = mesh.nodes.min(axis=0), mesh.nodes.max(axis=0)
        self.L = self.hi - self.lo
        self.S, self.T = assemble_volume(space, eps_r, mu_r)
        self.G = space.discrete_gradient()
        nt = len(mesh.tets)
        self.Tc = []                                             # |E_i|^2 integrals, for polarization
        for i in range(3):
            e = np.zeros((nt, 3, 3))
            e[:, i, i] = 1.0
            self.Tc.append(assemble_volume(space, e, 1.0)[1])
        self.T1 = self.Tc[0] + self.Tc[1] + self.Tc[2]
        self._fac, self._v0 = None, None
        # basis values x quadrature weights, for the plane-wave content of the modes
        lam, w = tet_quadrature(order + 1)
        grads, vol = tet_gradients(mesh.nodes, mesh.tets)
        self._Nw = tet_values(grads, lam, order) * (6 * vol[:, None] * w[None, :])[:, :, None, None]
        self._qp = np.einsum("qv,tvk->tqk", lam, mesh.nodes[mesh.tets])
        self._maps()

    # ---------------------------------------------------------------- periodicity ----
    def _maps(self):
        mesh, space = self.mesh, self.space
        X = mesh.nodes
        tol = 1e-7 * self.L.max()
        key = lambda p: tuple(np.round(p / tol).astype(np.int64))        # noqa: E731
        index = {key(p): i for i, p in enumerate(X)}
        shifts = []
        for ax in range(3):
            on = np.abs(X[:, ax] - self.hi[ax]) < tol
            d = np.zeros(3)
            d[ax] = self.L[ax]
            m = np.full(len(X), -1)
            for i in np.flatnonzero(on):
                j = index.get(key(X[i] - d))
                if j is None:
                    raise ValueError("the max faces of the cell are not translates of the min faces")
                m[i] = j
            shifts.append(m)

        def entity_map(ents, lookup):
            cur = ents.copy()
            w = np.zeros((len(ents), 3), int)
            for ax, m in enumerate(shifts):
                sel = np.all(m[cur] >= 0, axis=1)
                nxt = m[cur[sel]]
                if np.any(np.diff(nxt, axis=1) <= 0):
                    raise ValueError("the periodic translation reverses node order; use a structured box mesh")
                cur[sel] = nxt
                w[sel, ax] += 1
            return lookup(cur), w

        e_m, e_w = entity_map(mesh.edges, lambda c: mesh.edge_index(c[:, 0], c[:, 1]))
        f_m, f_w = entity_map(mesh.faces, mesh.face_index) if space.order >= 2 else (None, None)
        n_m, n_w = entity_map(np.arange(len(X))[:, None], lambda c: c[:, 0])
        # DOFs
        n = space.n_dofs
        master, wraps = np.arange(n), np.zeros((n, 3), int)
        ea, fa = np.arange(space.n_edges), np.arange(len(mesh.faces))
        for k in range(space.edge_slots):
            i = space.edge_dof(k, ea)
            master[i], wraps[i] = space.edge_dof(k, e_m), e_w
        for k in range(space.face_slots):
            i = space.face_dof(k, fa)
            master[i], wraps[i] = space.face_dof(k, f_m), f_w
        self._dof = self._reduction(master, wraps)
        # potentials (nodes; edge bubbles; edge cubics and face bubbles at order 3)
        npot = space.n_potentials
        pm, pw = np.arange(npot), np.zeros((npot, 3), int)
        pm[:len(X)], pw[:len(X)] = n_m, n_w
        if space.order >= 2:
            i = space.potential_index(1, ea)
            pm[i], pw[i] = space.potential_index(1, e_m), e_w
        if space.order >= 3:
            i = space.potential_index(2, ea)
            pm[i], pw[i] = space.potential_index(2, e_m), e_w
            i = space.potential_index(3, fa)
            pm[i], pw[i] = space.potential_index(3, f_m), f_w
        self._pot = self._reduction(pm, pw)
        self.n_red = self._dof[3]
        # structural pattern of the saddle-point matrix (phases have modulus 1: no cancellation in it)
        Q0, P0 = abs(self._Q(self._dof, np.zeros(3))), abs(self._Q(self._pot, np.zeros(3)))
        A_pat = Q0.T @ (abs(self.S) + abs(self.T)) @ Q0
        C_pat = P0.T @ (abs(self.G).T @ (abs(self.T) @ Q0))
        self._pattern = sp.bmat([[A_pat, C_pat.T], [C_pat, sp.eye(C_pat.shape[0])]], format="csr")
        self._d_gamma = float(abs(self.G.T @ (self.T @ self.G)).max())

    @staticmethod
    def _reduction(master, wraps):
        n = len(master)
        indep = master == np.arange(n)
        col = np.full(n, -1)
        col[indep] = np.arange(int(indep.sum()))
        return (np.arange(n), col[master], wraps, int(indep.sum()))

    def _Q(self, red, k):
        rows, cols, w, nred = red
        a = np.exp(-1j * (w * (np.asarray(k) * self.L)).sum(axis=1))
        return sp.csr_matrix((a, (rows, cols)), shape=(len(rows), nred))

    # ---------------------------------------------------------------------- solve ----
    def plane_wave_vectors(self, k):
        """b_a (n_red,) for a = x, y, z with b_a . e = integral of E_a exp(+j k.r) dV: the specular
        (0, 0, 0) spatial harmonic of a Bloch mode, which a plane wave with that k excites."""
        ph = np.exp(1j * (self._qp @ np.asarray(k, float)))                    # (nt, nq)
        Q = self._Q(self._dof, k)
        out = []
        for a in range(3):
            loc = np.einsum("tq,tqi->ti", ph, self._Nw[..., a])
            b = np.zeros(self.space.n_dofs, complex)
            np.add.at(b, self.space.tet_dofs.ravel(), loc.ravel())
            out.append(Q.T @ b)
        return out

    def bands(self, k, n_bands=8, f_scale=None):
        """Lowest n_bands frequencies (Hz) at Bloch wavevector k (rad/m, 3-vector), with
        pol: fractions of |E|^2 along x, y, z, and pw: plane-wave content along x, y, z (fraction
        of the mode's |E|^2 in its specular harmonic: ~1 for the light-line-like band a normally
        incident wave excites, 0 for modes that vary across the cell). Degenerate modes are
        rotated so that each carries one polarization of the plane-wave content."""
        k = np.asarray(k, float)
        Q, Qp = self._Q(self._dof, k), self._Q(self._pot, k)
        QH = Q.conj().T
        Sr = (QH @ self.S @ Q).tocsr()
        Tr = (QH @ self.T @ Q).tocsr()
        C = (Qp.conj().T @ (self.G.T @ (self.T @ Q))).tocsr()
        f_scale = f_scale or C0 / (2 * self.L.max())
        k_ref = 2 * np.pi * f_scale / C0
        sigma = -(0.02 * k_ref) ** 2
        n, m = Sr.shape[0], C.shape[0]
        d = np.zeros(m)
        if np.all(np.abs(k * self.L) < 1e-9):                    # Gamma: free the redundant constant-potential row
            d[0] = self._d_gamma
        K = sp.bmat([[Sr - sigma * Tr, C.conj().T], [C, sp.diags(-d)]], format="csr")
        if self._fac is None:
            self._fac = SparseFactor(K, symmetric=False, pattern=self._pattern)
        else:
            self._fac.refactor(K)
        fac = self._fac
        zeros = np.zeros(m, complex)

        def op(x):
            return fac.solve(np.concatenate([Tr @ x, zeros]))[:n]
        A = LinearOperator((n, n), matvec=op, dtype=complex)
        nb = min(n_bands, n - 2)
        # start from the previous wavevector's modes (neighbouring k: nearly the same subspace)
        v0 = self._v0 if self._v0 is not None and len(self._v0) == n else None
        mu, vec = eigs(A, k=nb, which="LM", tol=1e-9, ncv=min(n, max(2 * nb + 1, 20)), v0=v0)
        lam = sigma + 1.0 / mu
        order = np.argsort(lam.real)
        lam, vec = lam[order].real, vec[:, order]
        f = C0 * np.sqrt(np.maximum(lam, 0.0)) / (2 * np.pi)
        B = self.plane_wave_vectors(k)
        Tr1 = QH @ self.T1 @ Q
        # degenerate clusters: rotate to separate the plane-wave content by polarization
        i = 0
        while i < len(f):
            j = i + 1
            while j < len(f) and abs(f[j] - f[i]) <= 1e-5 * max(f[i], f_scale * 1e-3):
                j += 1
            if j - i > 1:
                X = vec[:, i:j]
                G = X.conj().T @ (Tr1 @ X)
                c = [X.T @ b for b in B]                         # c_a[m] = b_a . x_m
                W = sum(wt * np.outer(ca.conj(), ca) for wt, ca in zip((0.5, 1.0, 0.25), c))
                from scipy.linalg import eigh
                _, R = eigh(W, G)
                vec[:, i:j] = X @ R[:, ::-1]
            i = j
        self._v0 = vec.sum(axis=1)
        V = float(np.prod(self.L))
        x = Q @ vec
        energy = np.real(np.einsum("ij,ij->j", x.conj(), self.T1 @ x))
        pol = np.array([np.real(np.einsum("ij,ij->j", x.conj(), Tc @ x)) for Tc in self.Tc]).T
        pol /= np.maximum(pol.sum(axis=1, keepdims=True), 1e-300)
        pw = np.array([np.abs(b @ vec) ** 2 for b in B]).T / np.maximum(V * energy, 1e-300)[:, None]
        return f, pol, pw


def k_path(path, L, n_k=24):
    """Points along a path such as "G-Z" or "Z-G-X-M-G-R" (G = Gamma; X, Y, Z, M, R the zone
    corners in units of pi / L per axis). n_k points on the longest segment, the others in
    proportion. Returns (k (n, 3) rad/m, distance along the path (n,), [(position, label)])."""
    names = [p.strip().upper() for p in path.replace("Γ", "G").split("-")]
    if len(names) < 2 or any(p not in POINTS for p in names):
        raise ValueError(f"path must join points of {', '.join(POINTS)} with '-', e.g. G-Z")
    pts = [np.array(POINTS[p]) * np.pi / np.asarray(L, float) for p in names]
    seg = [np.linalg.norm(b - a) for a, b in zip(pts[:-1], pts[1:])]
    longest = max(seg)
    ks, ds, ticks = [], [], [(0.0, LABELS[names[0]])]
    d0 = 0.0
    for (a, b), s, name in zip(zip(pts[:-1], pts[1:]), seg, names[1:]):
        m = max(3, int(round(n_k * s / longest)))
        t = np.linspace(0, 1, m + 1)[(1 if ks else 0):]
        ks.extend(a + (b - a) * ti for ti in t)
        ds.extend(d0 + s * t)
        d0 += s
        ticks.append((d0, LABELS[name]))
    return np.array(ks), np.array(ds), ticks


def band_structure(cell, path="G-Z", n_k=24, n_bands=8, progress=None, cancel=None):
    """Bands along a path for a BlochCell. Returns a dict (all frequencies in Hz)."""
    ks, ds, ticks = k_path(path, cell.L, n_k)
    F, P, W = [], [], []
    for i, k in enumerate(ks):
        if cancel and cancel():
            raise RuntimeError("cancelled")
        if progress:
            progress(i / len(ks), f"Bloch modes at k {i + 1}/{len(ks)}")
        f, p, w = cell.bands(k, n_bands)
        F.append(f)
        P.append(p)
        W.append(w)
    cell._fac = None                                             # free the factorization
    return {"path": path, "k": ks, "distance": ds, "ticks": ticks, "freqs": np.array(F), "pol": np.array(P),
            "pw": np.array(W),
            "L": cell.L, "unknowns": cell.n_red, "order": cell.order, "tets": len(cell.mesh.tets)}


def homogenization_limits(res, axis_pol=1, tol=(0.01, 0.05), min_content=0.05):
    """From the Gamma-Z part of a band structure: the lowest band that a normally incident plane
    wave polarized along `axis_pol` (1 = y, the E direction of TE10 in the guide) excites, as an
    effective index n(f) = c k / (2 pi f), its long-wavelength value n0, the frequencies where n
    departs from n0 by tol[0] and tol[1], and the stop band at the zone edge Z (k = pi / az)
    between it and the next such band. None if the path has no Gamma-Z leg."""
    k, F, P = res["k"], res["freqs"], res["pw"]
    on = (np.abs(k[:, 0]) < 1e-12) & (np.abs(k[:, 1]) < 1e-12)
    idx = np.flatnonzero(on)
    if len(idx) < 3:
        return None
    # one contiguous Gamma-Z run, ordered by kz
    idx = idx[np.argsort(k[idx, 2])]
    kz = k[idx, 2]
    band1, band2 = [], []
    for i in idx:
        sel = np.flatnonzero((P[i][:, axis_pol] > min_content) & (F[i] > 0))
        if len(sel) > 1:                                           # one per (degenerate) frequency
            keep = [sel[0]] + [b for a_, b in zip(sel[:-1], sel[1:]) if F[i][b] > F[i][a_] * 1.0005]
            sel = np.array(keep)
        band1.append(F[i][sel[0]] if len(sel) else np.nan)
        band2.append(F[i][sel[1]] if len(sel) > 1 else np.nan)
    band1, band2 = np.array(band1), np.array(band2)
    pos = kz > 1e-12
    n = np.full(len(kz), np.nan)
    n[pos] = C0 * kz[pos] / (2 * np.pi * band1[pos])
    first = np.flatnonzero(pos & np.isfinite(n))
    if not len(first):
        return None
    n0 = float(n[first[0]])
    dev = np.abs(n / n0 - 1)
    lim = []
    for t in tol:
        over = np.flatnonzero(pos & (dev > t))
        if not len(over):
            lim.append(None)
            continue
        j = over[0]
        if j == 0 or not np.isfinite(dev[j - 1]):
            lim.append(float(band1[j]))
        else:                                                    # interpolate the crossing
            a = (t - dev[j - 1]) / max(dev[j] - dev[j - 1], 1e-30)
            lim.append(float(band1[j - 1] + a * (band1[j] - band1[j - 1])))
    az = res["L"][2]
    at_edge = abs(kz[-1] - np.pi / az) < 1e-6 * np.pi / az
    edge = float(band1[-1]) if at_edge else None
    upper = float(band2[-1]) if at_edge and np.isfinite(band2[-1]) else None
    gap = [edge, upper] if edge and upper and upper > edge * 1.002 else None
    return {"n0": n0, "eps_eff": n0 ** 2, "f_limits": dict(zip([f"{t:g}" for t in tol], lim)), "f_edge": edge,
            "gap": gap, "kz": kz.tolist(), "f_band1": band1.tolist(), "n_eff": n.tolist()}


def lattice_cell(part, settings, epc=8, progress=None, log=None):
    """BlochCell of one unit cell of a periodic study Part (study.py): a structured mesh of the
    cell with anisotropic sub-cell averaged eps / mu tensors (real parts), as a Floquet run."""
    import dataclasses
    from .mesh import box_mesh
    from .study import Part, StudySettings, _Stack, _material_tensors_averaged
    s = settings or StudySettings()
    say = log or (lambda m: None)
    if part.placement == "object":
        raise ValueError("a band structure needs a periodic unit cell (placement 'periodic')")
    from .study import Material
    f0 = (s.f_min_ghz + s.f_max_ghz) / 2 * 1e9

    def lossless(m):                                  # eps', mu' (at the band centre if dispersive)
        return Material(m.name, complex(m.eps_at(f0)).real, complex(m.mu_at(f0)).real)
    if any(m.dispersive for m in part.materials):
        say(f"Dispersive materials: the bands use their values at {f0 / 1e9:.2f} GHz")
    one = dataclasses.replace(part, cells_thick=1, air_before_mm=0.0, fill=lossless(part.fill),
                              bodies=[(t, lossless(m)) for t, m in part.bodies])
    lo, hi = one.bounds()
    cell = hi - lo
    s2 = dataclasses.replace(s, averaging="anisotropic" if s.averaging == "conforming" else s.averaging,
                             a_mm=cell[0] * 1e3, b_mm=cell[1] * 1e3, elements_per_cell=max(int(epc), 2))
    stack = _Stack([one], s2, 0.0, say)
    mesh = box_mesh(*(np.linspace(0.0, c, max(int(epc), 2) + 1) for c in cell))
    _, eps, mu = _material_tensors_averaged(stack, mesh, np.ones(len(mesh.tets), bool), s2)
    eps = np.real(eps)
    mu = 1.0 if mu is None else np.real(mu)
    order = min(int(getattr(s, "order", 2) or 2), 3)
    say(f"Band-structure cell {cell[0] * 1e3:.3f} x {cell[1] * 1e3:.3f} x {cell[2] * 1e3:.3f} mm: {len(mesh.tets)} tets "
        f"({epc} per side), order {order}, anisotropic sub-cell averaging, losses left out")
    return BlochCell(mesh, eps, mu, order=order)
