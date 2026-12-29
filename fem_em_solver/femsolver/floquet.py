"""Plane-wave unit-cell solver with Floquet ports: an infinite periodic array (absorber, lattice,
metasurface) under a plane wave at any incidence angle and polarization.

Geometry: one unit cell x in [0, dx], y in [0, dy], z in [z_min, z_max]. The wave comes from
z_min (port 1) and leaves through z_max (port 2), or z_max is a PEC plate (metal-backed).

Side walls are Bloch-periodic (time convention exp(+j w t), fields ~ exp(-j k.r)):

    E(x + dx) = E(x) exp(-j kx0 dx),    kx0 = k0 sin(theta) cos(phi)
    E(y + dy) = E(y) exp(-j ky0 dy),    ky0 = k0 sin(theta) sin(phi)

imposed by eliminating the DOFs on the x = dx and y = dy faces: e_full = Q e, and the reduced
system Q^H A Q (Galerkin with conjugate-phase test functions; complex, not symmetric unless the
incidence is normal).

Ports: above and below the array the field is a sum of Floquet harmonics (m, n) with

    kt = (kx0 + 2 pi m / dx,  ky0 + 2 pi n / dy),   kz = sqrt(k0^2 - |kt|^2)   (Im kz <= 0)
    TE: E_t = (z x u) exp(-j kt.rho)   admittance j kz
    TM: E_t =  u      exp(-j kt.rho)   admittance j k0^2 / kz,      u = kt / |kt|

(u = (cos phi, sin phi) when kt = 0, so at normal incidence TE has E along -x sin(phi) + y cos(phi),
i.e. along y for phi = 0). As in the waveguide ports (waveguide.py), the lowest `orders` harmonics
of both polarizations are treated exactly and all others with the admittance j k0; the modes are
complex, so the port operator is sum_n delta_n p_n p_n^H, added as bordered unknowns
c_n = p_n^H e (written without 1/delta, which is 0 for the (0,0) modes at normal incidence).

Validated against the analytic oblique-incidence slab (slab_rt) for TE and TM, lossy and
magnetic, free-standing and metal-backed (tests/test_floquet.py).
"""
import time

import numpy as np
import scipy.sparse as sp

from .assembly import assemble_surface_mass, assemble_surface_projection, assemble_volume, connectivity
from . import gpu
from .constants import C0
from .waveguide import ETA0
from .linsolve import SparseFactor, out_of_core
from .mesh import box_mesh
from .space import EdgeSpace
from .waveguide import _propagation_constant

POLS = ("TE", "TM")
FLOQUET_EPC = {4: 6, 6: 8, 8: 12}         # elements per cell at Coarse / Medium / Fine (floquet_study)


class FloquetMode:
    """TE or TM Floquet harmonic (m, n) of a dx x dy cell, for the incidence wavevector kt0."""

    def __init__(self, kind, m, n, dx, dy, kt0, phi):
        self.kind, self.m, self.n = kind, m, n
        self.kt = np.array([kt0[0] + 2 * np.pi * m / dx, kt0[1] + 2 * np.pi * n / dy])
        k = np.hypot(*self.kt)
        self.u = self.kt / k if k > 1e-9 * (2 * np.pi / max(dx, dy)) else np.array([np.cos(phi), np.sin(phi)])
        self.norm = dx * dy                                   # integral of |e|^2 over the cell face

    @property
    def name(self):
        return f"{self.kind}({self.m},{self.n})"

    def field(self, p):
        ph = np.exp(-1j * (self.kt[0] * p[..., 0] + self.kt[1] * p[..., 1]))
        d = (-self.u[1], self.u[0]) if self.kind == "TE" else (self.u[0], self.u[1])
        e = np.zeros(p.shape, complex)
        e[..., 0], e[..., 1] = d[0] * ph, d[1] * ph
        return e

    def kz(self, k0):
        return _propagation_constant(k0**2 - self.kt @ self.kt)

    def admittance(self, k0):
        kz = self.kz(k0)
        return 1j * kz if self.kind == "TE" else 1j * k0**2 / kz

    def power_weight(self, k0):
        """Re(admittance / j): power carried per |amplitude|^2 and area (0 if evanescent)."""
        return float(np.real(self.admittance(k0) / 1j))


class MirrorMode:
    """A Floquet harmonic of a cell solved as its half y in [0, dy/2] between two mirror planes (FloquetCell with
    mirror="pec" or "pmc", at phi = 0): the pair (m, n) + sign * (m, -n) of the full cell's harmonics that has the
    planes' symmetry (n = 0: one harmonic). With a PEC plane E_y is even in y and E_x odd: TE(m, n) + TE(m, -n),
    TM(m, n) - TM(m, -n), and TE(m, 0); with a PMC plane the opposite signs, and TM(m, 0). Both harmonics of a pair
    have the same kz, so the pair is a mode; its |e|^2 integrates to `scale` times that of one harmonic."""

    def __init__(self, parts, signs):
        self.parts, self.signs = parts, signs
        self.kind, self.m, self.n = parts[0].kind, parts[0].m, parts[0].n
        self.scale = len(parts)

    @property
    def name(self):
        return self.parts[0].name

    def field(self, p):
        return sum(sg * q.field(p) for sg, q in zip(self.signs, self.parts))

    def kz(self, k0):
        return self.parts[0].kz(k0)

    def admittance(self, k0):
        return self.parts[0].admittance(k0)

    def power_weight(self, k0):
        return self.parts[0].power_weight(k0)


def floquet_orders(dx, dy, count):
    """The `count` lowest (m, n) diffraction orders of a dx x dy cell (by |2 pi (m/dx, n/dy)|)."""
    r = count // 2 + 1                        # an order (m, 0) has 2 |m| - 1 lower ones: enough for any cell shape
    cands = sorted(((m / dx)**2 + (n / dy)**2, abs(m) + abs(n), m, n)
                   for m in range(-r, r + 1) for n in range(-r, r + 1))
    return [(m, n) for _, _, m, n in cands[:count]]


ORDERS_MIN, ORDERS_MAX = 9, 49          # diffraction orders treated exactly per port: the default, and the most


def orders_needed(dx, dy, f_max, angles_deg, phi_deg=0.0):
    """(count, missing): how many of the lowest diffraction orders (the floquet_orders list) a port needs so that
    every order that propagates at f_max, at any of the angles, is treated exactly; at least ORDERS_MIN and at most
    ORDERS_MAX. missing: propagating orders left out by that limit (their power is then not counted in R or T).
    An order that propagates at some frequency propagates at every higher one, so f_max decides."""
    k0 = 2 * np.pi * f_max / C0
    phi = np.radians(phi_deg)
    rm, rn = int(np.ceil(k0 * dx / np.pi)) + 1, int(np.ceil(k0 * dy / np.pi)) + 1      # |G| < 2 k0 to propagate
    m, n = (v.ravel() for v in np.meshgrid(np.arange(-rm, rm + 1), np.arange(-rn, rn + 1), indexing="ij"))
    prop = np.zeros(len(m), bool)
    for th in np.atleast_1d(angles_deg):
        kt = k0 * np.sin(np.radians(th)) * np.array([np.cos(phi), np.sin(phi)])
        prop |= (kt[0] + 2 * np.pi * m / dx)**2 + (kt[1] + 2 * np.pi * n / dy)**2 < k0**2
    index = {o: i for i, o in enumerate(floquet_orders(dx, dy, ORDERS_MAX))}
    found = [index.get((int(a), int(b))) for a, b in zip(m[prop], n[prop])]
    missing = sum(i is None for i in found)
    if missing:
        return ORDERS_MAX, missing
    return max([ORDERS_MIN] + [i + 1 for i in found]), 0


def te10_angle_deg(f, a):
    """Incidence angle (deg) of the two plane waves whose sum is the TE10 mode of a guide of width a (m) at f (Hz):
    sin(theta) = c / (2 a f), in the x-z plane (phi = 0). The guide's metal walls mirror the sample, so a unit cell
    whose mirror images fill the guide (a mirror-symmetric cell, the walls on its mirror planes: a and b whole multiples
    of half the period) under this plane wave, TE (E along y), gives the guide's S11 and S21 exactly; r00 and t00 of
    TE(0,0) are then S11 and S21, since the TE10 wave impedance is the TE plane wave's, eta0 / cos(theta)."""
    sn = C0 / (2 * a * np.asarray(f, float))
    if np.any(sn >= 1):
        raise ValueError(f"below the cutoff of the {a * 1e3:.2f} mm guide ({C0 / (2 * a) / 1e9:.3f} GHz): no TE10 wave")
    return np.degrees(np.arcsin(sn))


def tiling(a, b, dx, dy, tol=2e-3):
    """(cells across x, cells across y, exact): exact when a and b are whole multiples of half the period (the guide
    walls can then sit on mirror planes of a mirror-symmetric cell)."""
    nx, ny = a / dx, b / dy
    return nx, ny, bool(abs(2 * nx - round(2 * nx)) < 2 * tol * nx and abs(2 * ny - round(2 * ny)) < 2 * tol * ny)


def unit_cell_mesh(dx, dy, layers, h, gap, h_air=None, gap_after=None):
    """Structured periodic mesh of a unit cell: an air gap, the layers (thicknesses in m), an air gap.

    h: element size in the cell plane and in the layers; h_air: along z in the gaps (default h).
    gap_after: air behind the layers (default gap; 0 for a metal plate right behind them).
    Returns (mesh, z breakpoints [z_min, z_layer_0, ..., z_layer_end, z_max]).
    Opposite side faces are exact translates, as FloquetCell requires.
    """
    def seg(a, b, step):
        n = max(1, int(np.ceil((b - a) / step - 1e-9)))
        return np.linspace(a, b, n + 1)

    h_air = h_air or h
    xs, ys = seg(0.0, dx, h), seg(0.0, dy, h)
    zb = np.concatenate([[0.0, gap], gap + np.cumsum(layers)])
    gap_after = gap if gap_after is None else gap_after
    parts = [seg(zb[0], zb[1], h_air)]
    for a, b in zip(zb[1:-1], zb[2:]):
        parts.append(seg(a, b, h)[1:])
    if gap_after > 0:
        zb = np.append(zb, zb[-1] + gap_after)
        parts.append(seg(zb[-2], zb[-1], h_air)[1:])
    return box_mesh(xs, ys, np.concatenate(parts)), zb


class FloquetCell:
    """Unit cell of an infinite array under a plane wave (see the module docstring).

    mesh       : tet mesh of the cell whose x = max and y = max faces are translates of the
                 x = min and y = min faces (e.g. unit_cell_mesh or box_mesh), air at both z ends
    eps_r, mu_r: scalars, per-tet arrays or per-tet tensors (n_tets, 3, 3)
    theta_deg, phi_deg: incidence direction (theta from the z axis, phi from the x axis)
    orders     : diffraction orders (m, n) treated exactly at each port (both polarizations)
    terminate  : "port" (free-standing array, reflection and transmission) or "short"
                 (metal plate at z_max: a metal-backed absorber)
    backing_zs : terminate="short" only: None (PEC plate), or the plate's surface impedance Z_s (ohm; a number or
                 a callable f -> Z_s, waveguide.surface_impedance): its loss then counts in A
    mirror     : None (Bloch-periodic in x and y), or "pec" / "pmc": the mesh is the half y in [0, dy/2] of a cell
                 that is mirror-symmetric in y, its y faces are mirror planes, PEC (TE incidence: E along y) or PMC
                 (no constraint; TM incidence) and only x is Bloch-periodic; phi must be 0. Only the polarization the
                 planes allow is solved (column 0 TE for "pec", column 1 TM for "pmc"); the other column is zero
                 (MirrorPair solves both)
    """

    def __init__(self, mesh, eps_r=1.0, mu_r=1.0, order=1, theta_deg=0.0, phi_deg=0.0, orders=9,
                 terminate="port", backing_zs=None, mirror=None):
        if terminate not in ("port", "short"):
            raise ValueError("terminate must be 'port' or 'short'")
        if mirror not in (None, "pec", "pmc"):
            raise ValueError("mirror must be None, 'pec' or 'pmc'")
        if mirror and abs(phi_deg) > 1e-9:
            raise ValueError("a half cell between mirror planes needs phi = 0 (plane of incidence x-z)")
        self.mesh, self.order, self.mirror = mesh, order, mirror
        self.space = space = EdgeSpace(mesh, order)
        lo, hi = mesh.nodes.min(axis=0), mesh.nodes.max(axis=0)
        self.lo, self.hi = lo, hi
        self.dx, self.dy = hi[0] - lo[0], (hi[1] - lo[1]) * (2 if mirror else 1)     # dy: the period
        self.theta, self.phi = np.radians(theta_deg), np.radians(phi_deg)
        self.orders = floquet_orders(self.dx, self.dy, orders)
        self.terminate = terminate
        self.sample_z = (lo[2], hi[2])                         # reference planes; see set_sample
        self.incident = (0,) if mirror == "pec" else (1,) if mirror == "pmc" else (0, 1)

        ports = [mesh.boundary_faces_on_plane(2, lo[2]), mesh.boundary_faces_on_plane(2, hi[2])]
        dirichlet = np.zeros(space.n_dofs, bool)
        if mirror == "pec":                                  # tangential E = 0 on both mirror planes
            walls = np.vstack([mesh.boundary_faces_on_plane(1, lo[1]), mesh.boundary_faces_on_plane(1, hi[1])])
            dirichlet[space.dofs_on(walls)] = True
        self._back = None
        if terminate == "short":
            if backing_zs is None:
                dirichlet[space.dofs_on(ports[1])] = True
            else:                                            # lossy plate: surface-impedance term on its face
                self._back, self._back_zs = assemble_surface_mass(space, ports[1]), backing_zs
            ports = ports[:1]
        self.ports = ports
        self.n_ports = len(ports)
        self._periodic_map(dirichlet)

        self._materials = (eps_r, mu_r)
        self._dispersive = callable(eps_r) or callable(mu_r)
        self._at_f = None                                    # frequency of the assembled volume matrices
        if not self._dispersive:
            self._S, self._T = assemble_volume(space, eps_r, mu_r)
        self._Bp = [assemble_surface_mass(space, p) for p in ports]
        self._B = sum(self._Bp)
        n_cols = len(self._modes(1.0)[1]) * self.n_ports
        pat = connectivity(space, np.vstack(ports))
        Qp = abs(self._Qpattern)
        A_pat = (Qp.T @ pat @ Qp).tocsr()
        port_dofs = np.unique(np.concatenate([space.dofs_on(p) for p in ports]))
        red_port = np.unique(Qp[port_dofs].nonzero()[1])
        U_pat = sp.csr_matrix((np.ones(len(red_port) * n_cols),
                               (np.tile(red_port, n_cols), np.repeat(np.arange(n_cols), len(red_port)))),
                              shape=(self.n_red, n_cols))
        self._pattern = sp.bmat([[A_pat, U_pat], [U_pat.T, sp.eye(n_cols)]], format="csr")
        self._factor = None

    # ------------------------------------------------------------- periodicity ----
    def _periodic_map(self, dirichlet):
        """Master DOF and wrap counts (wx, wy) of every DOF; the constraint pattern."""
        mesh, space = self.mesh, self.space
        X = mesh.nodes
        tol = 1e-7 * max(self.dx, self.dy)
        key = lambda p: tuple(np.round(p / tol).astype(np.int64))        # noqa: E731
        index = {key(p): i for i, p in enumerate(X)}

        def shift_nodes(on, d):
            out = np.full(len(X), -1)
            for i in np.flatnonzero(on):
                j = index.get(key(X[i] - d))
                if j is None:
                    raise ValueError("the x = max / y = max faces are not translates of the opposite faces")
                out[i] = j
            return out

        on_x, on_y = np.abs(X[:, 0] - self.hi[0]) < tol, np.abs(X[:, 1] - self.hi[1]) < tol
        mx = shift_nodes(on_x, [self.dx, 0, 0])
        my = np.full(len(X), -1) if self.mirror else shift_nodes(on_y, [0, self.dy, 0])   # mirror planes: not paired

        def entity_map(ents, lookup):
            """For edges (n, 2) or faces (n, 3) of sorted nodes: master entity, wraps."""
            cur = ents.copy()
            wx = np.zeros(len(ents), int)
            wy = np.zeros(len(ents), int)
            for m, w in ((mx, wx), (my, wy)):
                sel = np.all(m[cur] >= 0, axis=1)
                nxt = m[cur[sel]]
                if np.any(np.diff(nxt, axis=1) <= 0):
                    raise ValueError("the periodic translation reverses node order; use a structured box mesh")
                cur[sel] = nxt
                w[sel] += 1
            return lookup(cur), wx, wy

        n = space.n_dofs
        master = np.arange(n)
        wx = np.zeros(n, int)
        wy = np.zeros(n, int)
        e_m, e_wx, e_wy = entity_map(mesh.edges, lambda c: mesh.edge_index(c[:, 0], c[:, 1]))
        e_all = np.arange(space.n_edges)
        for k in range(space.edge_slots):
            idx = space.edge_dof(k, e_all)
            master[idx], wx[idx], wy[idx] = space.edge_dof(k, e_m), e_wx, e_wy
        if space.face_slots:
            f_m, f_wx, f_wy = entity_map(mesh.faces, mesh.face_index)
            f_all = np.arange(len(mesh.faces))
            for k in range(space.face_slots):
                idx = space.face_dof(k, f_all)
                master[idx], wx[idx], wy[idx] = space.face_dof(k, f_m), f_wx, f_wy
        keep = ~dirichlet & ~dirichlet[master]
        indep = keep & (master == np.arange(n))
        col = np.full(n, -1)
        col[indep] = np.arange(int(indep.sum()))
        rows = np.flatnonzero(keep)
        self._rows, self._cols = rows, col[master[rows]]
        self._wx, self._wy = wx[rows], wy[rows]
        self.n_red = int(indep.sum())
        self.n_free = self.n_red
        self._Qpattern = sp.csr_matrix((np.ones(len(rows)), (rows, self._cols)), shape=(n, self.n_red))

    def _Q(self, kt0):
        a = np.exp(-1j * kt0[0] * self.dx) ** self._wx * np.exp(-1j * kt0[1] * self.dy) ** self._wy
        return sp.csr_matrix((a, (self._rows, self._cols)), shape=(self.space.n_dofs, self.n_red))

    def _norms(self, Q, QH, P, n_modes):
        """Modal norms on the port mesh, N = p^H (Q^H B_p Q)^-1 p with p = Q^H P: <e_h, e_h> of each mode's L2
        projection onto the port's Bloch-periodic edge elements (the analytic dx dy leaves a discretization
        mismatch that shows up as power loss at oblique incidence: A up to 1.2e-3 for a lossless slab at 45 deg)."""
        from scipy.sparse.linalg import splu
        out = []
        for k in range(self.n_ports):
            Bq = (QH @ self._Bp[k] @ Q).tocsc()
            rows = np.flatnonzero(np.asarray(abs(Bq).sum(axis=1)).ravel() > 0)
            lu = splu(sp.csc_matrix(Bq[rows][:, rows]))
            pr = [np.asarray(QH @ P[k][i]).ravel()[rows] for i in range(n_modes)]
            out.append([float(np.real(v.conj() @ lu.solve(v))) for v in pr])
        return out

    # ------------------------------------------------------------------ solving ----
    def modes(self, k0):
        kt0 = k0 * np.sin(self.theta) * np.array([np.cos(self.phi), np.sin(self.phi)])
        return kt0, [FloquetMode(kind, m, n, self.dx, self.dy, kt0, self.phi) for m, n in self.orders for kind in POLS]

    def _modes(self, k0):
        """The port modes of the system solved: the Floquet harmonics, or for a half cell the mirror-symmetric
        pairs (MirrorMode), the incident (0, 0) mode first."""
        kt0, full = self.modes(k0)
        if not self.mirror:
            return kt0, full

        def hm(kind, m, n):
            return FloquetMode(kind, m, n, self.dx, self.dy, kt0, self.phi)
        s_te, s_tm = (1, -1) if self.mirror == "pec" else (-1, 1)
        out = []
        for m, n in self.orders:
            if n == 0:
                kind = "TE" if self.mirror == "pec" else "TM"
                out.append(MirrorMode([hm(kind, m, 0)], [1]))
            elif n > 0:
                out.append(MirrorMode([hm("TE", m, n), hm("TE", m, -n)], [1, s_te]))
                out.append(MirrorMode([hm("TM", m, n), hm("TM", m, -n)], [1, s_tm]))
        return kt0, out

    def solve(self, f, theta_deg=None, phi_deg=None):
        """Both polarizations incident from port 1 at frequency f (Hz), at the cell's incidence angle
        or at (theta_deg, phi_deg) (the factorization's ordering is reused across angles). Returns a dict:

        modes   : the Floquet modes (index 0, 1 = TE(0,0), TM(0,0))
        r, t    : (n_modes, 2) complex amplitudes of each outgoing mode at the sample faces
                  (de-embedded from the port planes) for incident TE (column 0) and TM (column 1);
                  t is None for a metal-backed cell
        R, T, A : (2,) power reflectance, transmittance (all propagating orders) and absorptance
                  for incident TE and TM
        x       : (n_dofs, 2) full DOF vectors
        """
        if theta_deg is not None:
            self.theta = np.radians(theta_deg)
        if phi_deg is not None:
            self.phi = np.radians(phi_deg)
        if self._dispersive and self._at_f != f:          # frequency-dependent materials: assemble at f
            e, m = self._materials
            self._S, self._T = assemble_volume(self.space, e(f) if callable(e) else e, m(f) if callable(m) else m)
            self._at_f = f
        k0 = 2 * np.pi * f / C0
        kt0, modes = self._modes(k0)
        Q = self._Q(kt0)
        QH = Q.conj().T
        g_ref = 1j * k0
        Af = self._S - k0**2 * self._T + g_ref * self._B
        if self._back is not None:
            zs = self._back_zs(f) if callable(self._back_zs) else self._back_zs
            Af = Af + (1j * k0 * ETA0 / complex(zs)) * self._back
        A = (QH @ Af @ Q).tocsr()
        P = [[assemble_surface_projection(self.space, p, m.field) for m in modes] for p in self.ports]
        U = sp.csr_matrix(np.column_stack([QH @ P[p][i] for p in range(self.n_ports) for i in range(len(modes))]))
        norms = self._norms(Q, QH, P, len(modes))
        delta = np.array([(m.admittance(k0) - g_ref) / norms[p][i] for p in range(self.n_ports) for i, m in enumerate(modes)])
        K = sp.bmat([[A, U @ sp.diags(delta)], [U.conj().T, -sp.eye(U.shape[1])]], format="csr")
        if self._factor is None:
            self._factor = SparseFactor(K, symmetric=False, pattern=self._pattern)
        else:
            self._factor.refactor(K)
        inc = (0,) if self.mirror else (0, 1)            # incident TE(0,0), TM(0,0) from port 1 (half cell: one)
        rhs = np.zeros((K.shape[0], len(inc)), complex)
        for c, j in enumerate(inc):
            rhs[:self.n_red, c] = 2 * modes[j].admittance(k0) * (QH @ P[0][j])
        sol = self._factor.solve(rhs).reshape(K.shape[0], len(inc))
        x = Q @ sol[:self.n_red]
        amp = [np.array([P[p][i].conj() @ x / norms[p][i] for i in range(len(modes))]).reshape(len(modes), len(inc))
               for p in range(self.n_ports)]
        for c, j in enumerate(inc):
            amp[0][j, c] -= 1.0
        if self.mirror:
            # the usual layout: rows TE(0,0), TM(0,0), then the other modes; columns incident TE, TM. The polarization
            # the planes forbid has zero amplitude (its column is solved by the other half cell, MirrorPair)
            c = self.incident[0]
            te00, tm00 = self.modes(k0)[1][:2]
            modes = [te00, tm00] + modes[1:]
            pad = []
            for a in amp:
                b = np.zeros((len(a) + 1, 2), complex)
                b[c, c], b[2:, c] = a[0, 0], a[1:, 0]
                pad.append(b)
            amp = pad
            xx = np.zeros((len(x), 2), complex)
            xx[:, c] = x[:, 0]
            x = xx
        # reference planes: port planes -> sample faces (gaps g1, g2 of air)
        g1, g2 = self.sample_z[0] - self.lo[2], self.hi[2] - self.sample_z[1]
        kz = np.array([m.kz(k0) for m in modes])
        kz_in = kz[:2]
        r = amp[0] * np.exp(1j * (kz[:, None] + kz_in[None, :]) * g1)
        t = amp[1] * np.exp(1j * (kz[:, None] * g2 + kz_in[None, :] * g1)) if self.n_ports == 2 else None
        w = np.array([m.power_weight(k0) * getattr(m, "scale", 1) for m in modes])
        R = (w[:, None] * np.abs(amp[0])**2).sum(0) / w[:2]
        T = (w[:, None] * np.abs(amp[1])**2).sum(0) / w[:2] if self.n_ports == 2 else np.zeros(2)
        return {"modes": modes, "r": r, "t": t, "R": R, "T": T, "A": 1 - R - T, "x": x,
                "propagating": np.array([wi > 0 for wi in w])}

    def set_sample(self, z0, z1):
        """z range of the structure (for moving the reference planes to its faces)."""
        self.sample_z = (z0, z1)
        return self

    def sweep(self, freqs):
        """dict of arrays over frequency: r00, t00 (n_f, 2, 2) [out pol, in pol], R, T, A (n_f, 2)."""
        out = {"r00": [], "t00": [], "R": [], "T": [], "A": []}
        for f in freqs:
            s = self.solve(f)
            out["r00"].append(s["r"][:2])
            out["t00"].append(s["t"][:2] if s["t"] is not None else np.zeros((2, 2)))
            for k in ("R", "T", "A"):
                out[k].append(s[k])
        self.release()
        return {k: np.array(v) for k, v in out.items()}

    def release(self):
        self._factor = None


class MirrorPair:
    """A unit cell that is mirror-symmetric in y, solved on its half y in [0, dy/2] (about half the unknowns): TE
    between PEC mirror planes and TM between PMC ones (FloquetCell mirror="pec" / "pmc"), the two one after the other
    on the same half mesh. The interface is FloquetCell's (solve, sweep, release, set_sample, n_red, orders, space);
    phi = 0. Only one half-size factorization is kept in memory at a time, unless both fit easily (then the
    analysis is not repeated at every frequency). Exact for a symmetric cell: the cross-polarized r and t vanish
    by the symmetry (box inclusion, 30 to 55 deg: |dS| <= 6e-5 against the whole cell, order 1 and 2)."""

    KEEP_FRACTION = 0.4                     # keep both factorizations when together they take less of the free memory

    def __init__(self, mesh, eps_r=1.0, mu_r=1.0, **kw):
        self.cells = [FloquetCell(mesh, eps_r, mu_r, mirror=m, **kw) for m in ("pec", "pmc")]
        c = self.cells[0]
        self.mesh, self.space, self.order, self.orders, self.n_ports = mesh, c.space, c.order, c.orders, c.n_ports
        self.n_red = max(q.n_red for q in self.cells)
        self.n_free = self.n_red
        self.dx, self.dy, self.incident = c.dx, c.dy, (0, 1)
        self._keep = None

    @property
    def theta(self):
        return self.cells[0].theta

    @property
    def phi(self):
        return self.cells[0].phi

    def set_sample(self, z0, z1):
        for q in self.cells:
            q.set_sample(z0, z1)
        return self

    def _keep_both(self):
        """After the first factorization: keep the two factors if they fit easily (and are in memory)."""
        if self._keep is None:
            from . import linsolve, sysinfo
            impl = getattr(self.cells[0]._factor, "_impl", None)
            gb, avail = getattr(impl, "memory_gb", None), sysinfo.memory_gb()[0]
            self._keep = bool(gb and avail and not getattr(impl, "out_of_core", False) and not linsolve.OOC.used
                              and 2.2 * gb < self.KEEP_FRACTION * avail)
        return self._keep

    def solve(self, f, theta_deg=None, phi_deg=None):
        out = []
        for q in self.cells:
            out.append(q.solve(f, theta_deg=theta_deg, phi_deg=phi_deg))
            if not self._keep_both():
                q.release()
        a, b = out

        def cat(u, v):
            if u is None:
                return None
            top = np.column_stack([u[:2, 0], v[:2, 1]])
            return np.vstack([top, u[2:], v[2:]])
        R = np.array([a["R"][0], b["R"][1]])
        T = np.array([a["T"][0], b["T"][1]])
        return {"modes": a["modes"] + b["modes"][2:], "r": cat(a["r"], b["r"]), "t": cat(a["t"], b["t"]),
                "R": R, "T": T, "A": 1 - R - T, "x": np.column_stack([a["x"][:, 0], b["x"][:, 1]]),
                "propagating": np.concatenate([[a["propagating"][0], b["propagating"][1]], a["propagating"][2:],
                                               b["propagating"][2:]])}

    def sweep(self, freqs):
        return FloquetCell.sweep(self, freqs)

    def release(self):
        for q in self.cells:
            q.release()


MIRROR_TOL = 0.02          # mirror_check: at most this fraction of a body's solid voxels may differ from their mirror image


def mirror_check(stack, dy):
    """(True, "") if every body of the stacked parts is mirror-symmetric about y = dy / 2 (and so, being periodic,
    about y = 0): its voxel grid equals its mirror image within MIRROR_TOL and sits centred in the cell; otherwise
    (False, why). Uniform layers are always symmetric."""
    for it in stack.items:
        for lat, _ in it["bodies"]:
            occ = lat.occ
            if not occ.any():
                continue
            if getattr(lat, "periodic", True):
                if abs(lat.cell[1] - dy) > 1e-6 * dy:
                    return False, "a part's unit cell is not the array period in y"
                k = lat.origin[1] / (dy / 2)
                if abs(k - round(k)) > 1e-6:
                    return False, "a lattice is shifted in y off the cell's mirror planes"
            elif abs(lat.origin[1] + lat.cell[1] / 2 - dy / 2) > 1e-6 * dy:
                return False, "an object is not centred in y"
            off = np.count_nonzero(occ != occ[:, ::-1, :]) / max(np.count_nonzero(occ), 1)
            if off > MIRROR_TOL:
                return False, f"the shape is not mirror-symmetric in y ({off:.1%} of its solid voxels differ from their mirror image)"
    return True, ""


# ------------------------------------------------------------------ analytic reference ----

def slab_rt(freqs, layers, theta_deg=0.0, pol="TE", backed=False):
    """Plane-wave reflection and transmission of a stack of homogeneous layers in air, at oblique
    incidence (transfer matrices). layers: [(eps, mu, thickness_m)], first layer facing the wave.
    Returns (r, t) per frequency, referenced to the stack faces, with the same sign convention as
    FloquetCell (amplitudes of the tangential E of the TE / TM modes). backed=True puts a PEC
    plate behind the last layer (t = 0)."""
    freqs = np.atleast_1d(freqs)
    r_out, t_out = [], []
    s = np.sin(np.radians(theta_deg))
    for f in freqs:
        k0 = 2 * np.pi * f / C0
        kt = k0 * s
        kz0 = _propagation_constant(k0**2 - kt**2)

        def Y(eps, mu, kz):                       # tangential H / tangential E (times omega mu0)
            return kz / mu if pol == "TE" else k0**2 * eps / kz

        M = np.eye(2, dtype=complex)
        for eps, mu, d in layers:
            kz = _propagation_constant(k0**2 * eps * mu - kt**2)
            y = Y(eps, mu, kz)
            c, sn = np.cos(kz * d), np.sin(kz * d)
            M = M @ np.array([[c, 1j * sn / y], [1j * y * sn, c]])
        y0 = Y(1.0, 1.0, kz0)
        if backed:                                    # E_t = 0 at the back: input admittance
            yin = M[1, 1] / M[0, 1]
            r = (y0 - yin) / (y0 + yin)
            t = 0.0
        else:
            (a, b), (c, d) = M
            den = a + b * y0 + c / y0 + d
            r = (a + b * y0 - c / y0 - d) / den
            t = 2.0 / den
        r_out.append(r)
        t_out.append(t)
    return np.array(r_out), np.array(t_out)


# ---------------------------------------------------------------------- the study ----

def _adapt_cell(s, build, grid, sizes, order, angles_deg, phi_deg, say, report, stop, th_at=None, limits=None):
    """Adaptive refinement of a periodic unit cell (adaptive.py). The mesh must stay exactly periodic, so
    the structured grid is refined: the intervals of the x, y and z grids whose elements carry the largest
    error are bisected (everywhere across the cell, interfaces stay on grid planes).

    build(xs, ys, zs) -> (mesh, eps, mu, cell); grid: the starting (xs, ys, zs); sizes: (h, h_air), the
    requested element sizes, which set the finest allowed interval. Each pass solves TE and TM at every
    angle and solution frequency; Delta S is the largest change of the specular reflection (and
    transmission) coefficients. th_at(theta, f): the angle actually solved (a waveguide-equivalent study: the TE10
    angle at f). limits(mesh): the longest edge the wavelength rule allows each element; the loop does not stop on a
    small Delta S while some are longer. Returns (mesh, eps, mu, cell, history) of the last pass solved."""
    th_at = th_at or (lambda th, f: th)
    from . import adaptive as ad
    from .study import ADAPT_MIN_FACTOR, DOF_FACTOR, FIT_RAM, LONG_TOL, adaptive_settings_ok, memory_gb_for, Cancelled
    from . import sysinfo
    tol, max_passes, pct = adaptive_settings_ok(s)
    freqs = ad.solution_freqs(s)
    tr = ad.Tracker(tol, max_passes, freqs)
    h_min = min(sizes) / ADAPT_MIN_FACTOR
    total = sysinfo.memory_gb()[1]
    budget = FIT_RAM * total if total else None
    axis_pct = max(1.0, pct / 2)             # three axes refine together: about the growth of the unstructured loop
    say(f"Adaptive mesh refinement: Delta S target {tol:g}, at most {max_passes} passes, {axis_pct:g} % of the grid "
        f"intervals bisected per axis and pass, {len(angles_deg)} angle(s) (TE10-equivalent angle at each frequency)"
        if getattr(s, "floquet_guide", False) else f"Adaptive mesh refinement: Delta S target {tol:g}, at most {max_passes} passes, "
        f"{axis_pct:g} % of the grid intervals bisected per axis and pass, {len(angles_deg)} angle(s) at {', '.join(f'{f / 1e9:.2f}' for f in freqs)} GHz")
    xs, ys, zs = grid
    kept = None
    for k in range(1, max_passes + 1):
        if stop():
            raise Cancelled()
        t0 = time.time()
        report(0.02 + 0.3 * (k - 1) / max_passes, f"Adaptive pass {k}/{max_passes}: meshing")
        mesh, eps, mu, cell = build(xs, ys, zs)
        # a periodic cell is solved with an unsymmetric (LU) factorization: about twice a symmetric one
        need = 2 * memory_gb_for(DOF_FACTOR[order] * mesh.n_edges, order)
        if kept is not None and budget and need > budget:
            tr.stop(f"the next mesh ({len(mesh.tets):,} elements, about {need:.1f} GB) would not fit this PC's memory "
                    f"budget of {budget:.1f} GB")
            say("Warning: " + tr.reason + f"; using pass {k - 1}")
            break
        values, eta2, rel = [], np.zeros(len(mesh.tets)), 0.0
        try:
            for ia, th in enumerate(angles_deg):
                for i, f in enumerate(freqs):
                    if stop():
                        raise Cancelled()
                    report(0.02 + 0.3 * (k - 1 + (0.2 + 0.8 * (ia * len(freqs) + i) / (len(angles_deg) * len(freqs))) ) / max_passes,
                           f"Adaptive pass {k}/{max_passes}: {th:g} deg, {f / 1e9:.2f} GHz ({len(mesh.tets):,} elements)")
                    r = cell.solve(f, theta_deg=th_at(th, f), phi_deg=phi_deg)
                    values.append(r["r"][:2].ravel())
                    if r["t"] is not None:
                        values.append(r["t"][:2].ravel())
                    for j in range(2):                                   # TE and TM incident
                        e2, n2 = ad.residual_estimate(cell.space, r["x"][:, j], f, eps, mu)
                        eta2 += e2 / n2
                        rel = max(rel, float(np.sqrt(e2.sum() / n2)))
        except MemoryError as exc:                   # (FactorTooLarge: the factorization does not fit the free memory)
            cell.release()
            if kept is None:
                raise
            tr.stop(f"pass {k} ({len(mesh.tets):,} elements) did not fit the free memory ({exc})")
            say("Warning: " + tr.reason + f"; using pass {k - 1}")
            break
        unknowns = cell.n_red
        cell.release()
        edges = ad.edge_lengths(mesh)
        delta = tr.record(len(mesh.tets), unknowns, np.concatenate(values), rel, time.time() - t0,
                          {"h_mean_mm": float(edges.mean() * 1e3), "h_min_mm": float(edges.min() * 1e3)})
        say(f"Adaptive pass {k}: {len(mesh.tets):,} elements, {unknowns:,} unknowns, "
            + ("first solution" if delta is None else f"Delta S = {delta:.3g}") + f", error indicator {rel:.3g}")
        kept = (mesh, eps, mu, cell)
        ratio = edges.max(axis=1) / limits(mesh) if limits else np.zeros(len(mesh.tets))
        if tr.converged and ratio.max() > LONG_TOL and k < max_passes:
            tr.converged, tr.reason = False, ""
            say(f"Adaptive pass {k}: Delta S is below the target, but {int((ratio > LONG_TOL).sum()):,} elements are longer "
                f"than the wavelength rule (up to {ratio.max():.2f} x the limit): one more pass")
        if tr.done:
            break
        c = mesh.centroids
        fx, fy, fz = ad.long_intervals((xs, ys, zs), c, ratio > LONG_TOL)
        xs, nx = ad.refine_grid(xs, ad.interval_indicator(xs, c[:, 0], eta2), axis_pct, h_min, fx)
        ys, ny = ad.refine_grid(ys, ad.interval_indicator(ys, c[:, 1], eta2), axis_pct, h_min, fy)
        zs, nz = ad.refine_grid(zs, ad.interval_indicator(zs, c[:, 2], eta2), axis_pct, h_min, fz)
        if nx + ny + nz == 0:
            tr.stop("no grid interval can be refined further")
            break
    hist = tr.history()
    say(("Adaptive refinement converged: " if hist["converged"] else "Warning: adaptive refinement stopped without converging: ")
        + f"{hist['reason']} after {len(hist['passes'])} passes ({hist['tets']:,} elements, {hist['unknowns']:,} unknowns)")
    return (*kept, hist)


def floquet_study(geometry, settings=None, angles_deg=(0.0, 30.0, 45.0, 60.0), phi_deg=0.0, backing="metal",
                  progress=None, cancel=None, log=None, guide=None):
    """Plane-wave response of an infinite array of the parts: reflection (and transmission) for TE
    and TM incidence at each angle over settings.freqs.

    geometry: as for study.run_study (triangles, or a list of Part stacked along z). Periodic parts
    set the array period (their x-y unit cell, which must be the same for all of them); objects
    are placed in that cell (centred, or stretched with fit="fill"). The wave comes from the side
    of part 1. backing: "metal" (a plate right behind the last part: PEC, or the settings' wall_metal as a
    surface impedance whose loss counts in A) or "none" (free-standing).

    The structure is solved full-wave on a periodic mesh of the unit cell with the settings' element order and
    density, never homogenized. averaging="conforming": the structured mesh is cut along every body (conform.cut_cell:
    exactly periodic, each element one material, the meshed volume matched to the body's); otherwise, or when the
    cut cannot be made, materials are sub-cell averaged on the structured mesh.
    Returns a dict: freqs, angles_deg, phi_deg, backing, R, T, A (n_angles, n_freqs, 2: TE, TM),
    r00, t00 (n_angles, n_freqs, 2, 2 [out pol, in pol]) at the array faces, cell_mm,
    thickness_mm, unknowns, tets, notes.

    guide=(a, b) (m): waveguide-equivalent study (with settings.floquet_fit = "whole" the cell is first scaled in x and
    y to a / n x b / m, the nearest whole numbers of cells, so that it tiles the guide). The cell is solved at each frequency at the angle of the TE10 mode
    of that guide (te10_angle_deg, phi = 0, angles_deg ignored), and the result also holds the guide's S-parameters
    S11 = r00 and S21 = t00 of TE(0,0) at the sample faces, theta_deg (per frequency), the tiling of the guide by the
    cell, and (free-standing) eps_wg, mu_wg from NRW with the guide's cutoff. Exact for a mirror-symmetric cell that
    tiles the guide (see te10_angle_deg); otherwise the result is that of an infinitely wide array in the guide.
    With settings.floquet_half = "auto" a cell that is mirror-symmetric in y (mirror_check) is solved on its half
    (MirrorPair: about half the unknowns, a third to half the memory); res["half_cell"] says whether it was.

    Out-of-core (settings.out_of_core, linsolve.out_of_core): "auto" keeps the factors on disk when they would not
    fit the free memory, "on" always; res["out_of_core"] lists the factorizations that did.
    """
    import dataclasses
    import time
    from . import threads
    from .study import (PPW, Cancelled, StudySettings, _Stack, _as_parts, _material_tensors, _material_tensors_averaged,
                        _order, wall_impedance, wall_info, wall_text)
    from .conform import VOLUME_TOL, cut_cell, sdf_lattice
    from .mesh import TetMesh
    s = settings or StudySettings()
    say = log or (lambda m: None)
    report = progress or (lambda frac, msg: None)
    stop = cancel or (lambda: False)
    if backing not in ("metal", "none"):
        raise ValueError("backing must be 'metal' or 'none'")
    back_zs = wall_impedance(s) if backing == "metal" else None
    parts = _as_parts(geometry, s)
    guide_th = None
    if guide is not None:
        guide = (float(guide[0]), float(guide[1]))
        guide_th = te10_angle_deg(s.freqs, guide[0])
        angles_deg, phi_deg = (round(float(guide_th[len(guide_th) // 2]), 2),), 0.0      # a label: the mid-band angle

    def th_at(th, f):
        return th if guide is None else float(te10_angle_deg(f, guide[0]))
    t_start = time.time()
    fit = None
    if guide is not None and getattr(s, "floquet_fit", "as_is") == "whole":
        # scale every body in x and y so that whole cells fill the guide (the period comes from the periodic parts)
        bnd = [np.subtract(*p.bounds()[::-1]) for p in parts]
        per0 = [c for c, p in zip(bnd, parts) if p.placement != "object"] or bnd
        cx0, cy0 = float(per0[0][0]), float(per0[0][1])
        n, m = max(1, round(guide[0] / cx0)), max(1, round(guide[1] / cy0))
        sx, sy = guide[0] / n / cx0, guide[1] / m / cy0
        sc = np.array([sx, sy, 1.0])
        parts = [dataclasses.replace(p, bodies=[(np.asarray(t, float) * sc, mat) for t, mat in p.bodies]) for p in parts]
        fit = {"cells": [n, m], "scale": [sx, sy], "from_mm": [cx0 * 1e3, cy0 * 1e3], "to_mm": [guide[0] / n * 1e3, guide[1] / m * 1e3]}
        say(f"Whole cells: the {cx0 * 1e3:.3f} x {cy0 * 1e3:.3f} mm cell scaled to {fit['to_mm'][0]:.3f} x {fit['to_mm'][1]:.3f} mm "
            f"({(sx - 1) * 100:+.1f} % in x, {(sy - 1) * 100:+.1f} % in y), so {n} x {m} cells fill the guide")
    # the array period: the x-y cell of the periodic parts (objects alone: their own footprint)
    cells = [np.subtract(*p.bounds()[::-1]) for p in parts]
    per = [c for c, p in zip(cells, parts) if p.placement != "object"]
    dx, dy = (per or cells)[0][:2]
    for c in per:
        if abs(c[0] - dx) > 1e-6 * dx or abs(c[1] - dy) > 1e-6 * dy:
            raise ValueError("all periodic parts must have the same x-y unit cell for a Floquet (array) study")
    o = _order(s)
    lam_min = C0 / (s.f_max_ghz * 1e9)
    # the first evanescent orders decay by exp(-2 pi) or more over the cell size, and the port sits at least a
    # quarter of the longest free-space wavelength from the structure
    gap = max(dx, dy, 2e-3, C0 / (s.f_min_ghz * 1e9) / 4)
    s2 = dataclasses.replace(s, a_mm=dx * 1e3, b_mm=dy * 1e3, gap_mm=gap * 1e3,
                             averaging="anisotropic" if s.averaging == "conforming" else s.averaging)
    with threads.limit(s.threads) as n_threads, gpu.use(getattr(s, "compute", "auto"), say), \
            out_of_core(getattr(s, "out_of_core", "auto"), say) as ooc:
        say(f"Floquet unit cell {dx * 1e3:.3f} x {dy * 1e3:.3f} mm (an infinite array), {len(angles_deg)} angle(s), "
            f"{s.n_freq} frequencies, TE and TM, {'metal-backed' if backing == 'metal' else 'free-standing'}; "
            f"{n_threads} CPU core{'s' if n_threads > 1 else ''}")
        if guide is not None:
            nx, ny, exact = tiling(guide[0], guide[1], dx, dy)
            say(f"Waveguide-equivalent: the TE10 mode of the {guide[0] * 1e3:.2f} x {guide[1] * 1e3:.2f} mm guide is two plane "
                f"waves at {guide_th[0]:.1f} to {guide_th[-1]:.1f} deg over the band; the cell tiles it {nx:.3f} x {ny:.3f} times"
                + (" (whole multiples of half the period: exact for a mirror-symmetric cell)" if exact else
                   " (not whole multiples of half the period: the result is that of an infinitely wide array, the cut cells "
                   "at the walls are not modelled)"))
        stack = _Stack(parts, s2, gap, say)
        half = False
        if guide is not None and getattr(s, "floquet_half", "auto") != "off":
            half, why = mirror_check(stack, dy)
            say(f"Half cell: the cell is mirror-symmetric in y, so only y in [0, {dy / 2 * 1e3:.3f}] mm is solved, TE between "
                "PEC and TM between PMC mirror planes (about half the unknowns; exact by symmetry)" if half
                else f"Half cell not used: {why}; the whole unit cell is solved")
        # one unit cell is cheap, and sub-cell averaging converges slowly (nTop gyroid, carbon PLA,
        # order 2: R 0.377 / 0.370 / 0.361 at 6 / 8 / 12 elements per cell, homogenized slab 0.337),
        # so Coarse / Medium / Fine use 6 / 8 / 12 elements across the cell
        per_cell = FLOQUET_EPC.get(s.elements_per_cell, 1.4 * s.elements_per_cell)
        h = min(min(it["h"] for it in stack.items), min(dx, dy) / per_cell)
        h_air = max(h, min(lam_min / (PPW[o] * s.elements_per_cell / 6), gap / 2))

        def seg(a, b, step):
            n = max(1, int(np.ceil((b - a) / step - 1e-9)))
            return np.linspace(a, b, n + 1)

        def grids(scale):
            """x, y and z grid coordinates with every element size multiplied by `scale`."""
            zs = [seg(0.0, gap, h_air * scale)]
            zt = gap
            for it in stack.items:
                if it["z0"] > zt + 1e-12:                            # air spacer between parts
                    zs.append(seg(zt, it["z0"], h_air * scale)[1:])
                zs.append(seg(it["z0"], it["z1"], h * scale)[1:])
                zt = it["z1"]
            if backing == "none":
                zs.append(seg(zt, zt + gap, h_air * scale)[1:])
            return seg(0.0, dx, h * scale), seg(0.0, dy / 2 if half else dy, h * scale), np.concatenate(zs), zt

        z = grids(1.0)[3]
        # every diffraction order that propagates somewhere in the sweep is an exact port mode: an order left to
        # the first-order absorbing condition is neither absorbed cleanly nor counted in R and T
        n_orders, lost_orders = orders_needed(dx, dy, s.f_max_ghz * 1e9, angles_deg if guide is None else [guide_th.max()],
                                              phi_deg)

        # conforming: the bodies the mesh is cut along, [(signed distance clamped to the part's z range, material
        # index, true volume in the cell or None)]. A body of the material around it (an air marker that sets the
        # cell) is not cut; a periodic watertight body has its STL volume, which the cut is matched to
        cut = {"on": s.averaging == "conforming", "why": "", "bodies": [], "said": False}
        if cut["on"] and any(it["obj"] and it["fill"] for it in stack.items):
            cut.update(on=False, why="an object inside a fill material is not cut on the periodic mesh")
        if cut["on"]:
            for it in stack.items:
                for (lat, idx), info in zip(it["bodies"], it["infos"]):
                    if not lat.occ.any() or idx == it["fill"]:
                        continue
                    phi = (lambda fn, z0, z1: lambda p: np.maximum(fn(p), np.maximum(z0 - np.asarray(p)[..., 2],
                                                                                     np.asarray(p)[..., 2] - z1)))(
                        sdf_lattice(lat), it["z0"], it["z1"])
                    vol = (info["surface_fraction"] * dx * dy * it["t"] * (0.5 if half else 1.0)
                           if not it["obj"] and info["watertight"] and 0 < info["surface_fraction"] < 1 else None)
                    cut["bodies"].append((phi, idx, vol))
            if not cut["bodies"]:
                cut.update(on=False, why="")                         # nothing to cut (uniform layers): the grid is exact

        def make_cell(mesh, eps, mu):
            return (MirrorPair if half else FloquetCell)(
                mesh, eps, 1.0 if mu is None else mu, order=o, theta_deg=th_at(angles_deg[0], s.freqs[0]), phi_deg=phi_deg,
                orders=n_orders, terminate="short" if backing == "metal" else "port", backing_zs=back_zs).set_sample(gap, z)

        def build(xs, ys, zs):
            """(mesh, eps, mu, cell) of the unit cell on the grid; the side faces are exact translates."""
            mesh = box_mesh(xs, ys, zs)
            c = mesh.centroids
            if cut["on"]:
                try:
                    labels = np.zeros(len(mesh.tets), int)
                    for it in stack.items:                           # the fill material of a periodic part: its slab
                        if it["fill"]:
                            labels[(c[:, 2] > it["z0"]) & (c[:, 2] < it["z1"]) & it["region"](c)] = it["fill"]
                    step = float(min(np.diff(xs).min(), np.diff(ys).min(), np.diff(zs).min()))
                    nodes, tets, labels, stats = cut_cell(mesh.nodes, mesh.tets, labels, cut["bodies"], (0.0, 0.0),
                                                          (dx, dy / 2 if half else dy), step, axes=(0,) if half else (0, 1))
                    cmesh = TetMesh(nodes, tets)
                    zc = cmesh.centroids[:, 2]
                    _, eps, mu = _material_tensors(stack, cmesh, (zc > gap) & (zc < z), s2, labels)
                    cell = make_cell(cmesh, eps, mu)
                    off = [abs(st["volume"] / st["target"] - 1) for st in stats if st["target"]]
                    if not cut["said"] or (off and max(off) > 5 * VOLUME_TOL):
                        cut["said"] = True
                        say(f"Conforming unit-cell mesh: the {len(mesh.tets):,} elements of the grid cut along the surfaces into "
                            f"{len(cmesh.tets):,}, each of one material, periodic in x{'' if half else ' and y'}"
                            + (f"; meshed solid volume within {max(off):.2%} of the shape's (cut level shifted by up to "
                               f"{max(abs(st['shift']) for st in stats) * 1e6:.0f} um)" if off else ""))
                    return cmesh, eps, mu, cell
                except (ValueError, KeyError, IndexError) as exc:    # (a cut the periodic pairing does not accept)
                    cut.update(on=False, why=f"the cut mesh was not accepted ({exc})")
                    say(f"Warning: conforming unit-cell mesh not used: {cut['why']}; anisotropic sub-cell averaging instead")
            _, eps, mu = _material_tensors_averaged(stack, mesh, (c[:, 2] > gap) & (c[:, 2] < z), s2)
            return mesh, eps, mu, make_cell(mesh, eps, mu)

        adaptive = None
        if getattr(s, "adaptive", False):
            from .study import ADAPT_START, _edge_limits

            def limits(m):
                zc = m.centroids[:, 2]
                return _edge_limits(stack, m, (zc > gap) & (zc < z), s2)
            mesh, eps, mu, cell, adaptive = _adapt_cell(s, build, grids(ADAPT_START)[:3], (h, h_air), o, angles_deg, phi_deg,
                                                        say, report, stop, th_at=th_at, limits=limits)
        else:
            mesh, eps, mu, cell = build(*grids(1.0)[:3])
        h_txt = (f"h = {h * 1e3:.3f} mm in the structure, {h_air * 1e3:.3f} mm in air" if adaptive is None
                 else "refined adaptively, see above")
        say(f"Unit-cell mesh: {len(mesh.tets)} tets ({h_txt}), element order {o}")
        walls = wall_info(s, float(s.freqs[len(s.freqs) // 2])) if backing == "metal" else None
        if walls:
            say(f"Backing plate: {wall_text(walls)}; a surface impedance, its loss counts in A")
        say(f"Floquet FEM: {cell.n_red} unknowns" + (" per half cell (TE and TM solved in turn)" if half else "")
            + f", {len(cell.orders)} diffraction orders x 2 polarizations exact per port")
        freqs = s.freqs
        p0 = 0.05 if adaptive is None else 0.35
        na, nf = len(angles_deg), len(freqs)
        R, T = np.zeros((na, nf, 2)), np.zeros((na, nf, 2))
        r00, t00 = np.zeros((na, nf, 2, 2), complex), np.zeros((na, nf, 2, 2), complex)
        lobes = set()
        for ia, th in enumerate(angles_deg):
            for i, f in enumerate(freqs):
                if stop():
                    raise Cancelled()
                report(p0 + (0.95 - p0) * (ia * nf + i) / (na * nf), f"Floquet solve {th_at(th, f):.4g} deg, {f / 1e9:.2f} GHz")
                r = cell.solve(f, theta_deg=th_at(th, f), phi_deg=phi_deg)
                R[ia, i], T[ia, i], r00[ia, i] = r["R"], r["T"], r["r"][:2]
                if r["t"] is not None:
                    t00[ia, i] = r["t"][:2]
                lobes.update(f"({m.m},{m.n})" for m, p in zip(r["modes"], r["propagating"]) if p and (m.m, m.n) != (0, 0))
        volume = None
        if getattr(s, "field_maps", True):
            report(0.96, "3-D field views of the array")
            try:                                       # optional, never fail the run
                volume = _field_views(cell, stack, mesh, eps, mu, s, freqs, angles_deg, phi_deg, A=1 - R - T,
                                      gap=gap, z=z, backing=backing, say=say, th_at=th_at if guide is not None else None)
            except Exception as exc:                   # noqa: BLE001
                say(f"Warning: 3-D field views skipped ({exc})")
        cell.release()
        compute = gpu.summary()
        ooc_used = list(ooc.used)
    notes = []
    if half:
        notes.append(f"Half cell: the cell is mirror-symmetric in y, so its half (y from 0 to {dy / 2 * 1e3:.3f} mm) was solved between "
                     "mirror planes, PEC for TE and PMC for TM: the same result as the whole cell with about half the unknowns.")
    if ooc_used:
        notes.append(f"Out-of-core: the matrix factors ({ooc_used[0]['unknowns']:,} unknowns, {ooc_used[0]['in_core_gb']:.1f} GB in memory) "
                     f"did not fit the free memory and were kept on disk with about {ooc_used[0]['core_gb']:.1f} GB in memory (slower).")
    if lobes:
        notes.append(f"Grating lobes: the diffraction orders {', '.join(sorted(lobes))} propagate at some angles and "
                     "frequencies (the period is not small enough); R, T and A include their power.")
    if lost_orders:
        notes.append(f"Warning: {lost_orders} more diffraction order(s) propagate than the {n_orders} the ports treat "
                     "exactly (the cell is several wavelengths wide). Their power is not counted in R or T, so A is "
                     "overestimated at the highest frequencies and steepest angles: use a smaller period or a lower "
                     "top frequency.")
        say(notes[-1])
    if s.averaging == "conforming" and cut["on"]:
        notes.append("Conforming unit-cell mesh: the periodic mesh is cut along the surfaces (every element one material, "
                     "the meshed solid volume matched to the shape's) and the lattice is solved full-wave, not as a "
                     "homogenized slab.")
    elif s.averaging == "conforming" and cut["why"]:
        notes.append(f"Warning: the conforming unit-cell mesh was not used ({cut['why']}); the materials are sub-cell "
                     "averaged (anisotropic) on the structured periodic mesh instead, which converges more slowly with "
                     "the mesh density.")
    A = 1 - R - T
    mid = nf // 2
    eps_fs = mu_fs = None
    # mesh error bars from the last two adaptive passes: one per specular coefficient (r, t: [out pol, in pol]), the
    # largest over the angles and solution frequencies; R, T, A from d|r|^2 <= 2 |r| u + u^2 summed over the two
    # outgoing polarizations of the specular order (the power in grating lobes has no bar)
    unc = None
    if adaptive:
        from . import adaptive as ad
        bars = ad.error_bars(adaptive, 4 if backing == "metal" else 8, o)
        if bars is not None:
            ur = bars[:4].reshape(2, 2)
            ut = bars[4:].reshape(2, 2) if backing == "none" else None
            dR = (2 * np.abs(r00) * ur + ur**2).sum(axis=2)
            dT = (2 * np.abs(t00) * ut + ut**2).sum(axis=2) if ut is not None else None
            unc = {"source": "adaptive", "passes": len(adaptive["passes"]), "converged": bool(adaptive["converged"]),
                   "factor": ad.BAR_FACTOR.get(o, ad.BAR_FACTOR_HIGH), "r": ur.tolist(),
                   "t": None if ut is None else ut.tolist(), "R": dR, "T": dT, "A": dR + (dT if dT is not None else 0.0),
                   "specular_only": bool(lobes), "eps_fs": None, "mu_fs": None}
            say(f"Mesh error bars (change over the last two adaptive passes x {unc['factor']:g}): r +-{ur.max():.2g}"
                + (f", t +-{ut.max():.2g}" if ut is not None else "") + f"; R +-{dR.max():.2g}, A +-{unc['A'].max():.2g} at most"
                + (" (specular order; the grating lobes have no bar)" if lobes else "")
                + ("" if unc["converged"] else "; the refinement did not reach its target, so the bars are wide"))
        else:
            say("Note: no mesh error bars: only one adaptive pass was solved.")
    zero = [i for i, th in enumerate(angles_deg) if abs(th) < 1e-9]
    if backing == "none" and zero:
        # free-space NRW at normal incidence (TEM: no cutoff), TE(0,0) co-polarized r and t
        from .nrw import extract
        i0 = zero[0]
        eps_fs, mu_fs, _, n_br = extract(freqs, r00[i0, :, 0, 0], t00[i0, :, 0, 0], d=z - gap, inv_lc2=0.0,
                                         magnetic=stack.magnetic)
        if n_br:
            notes.append(f"Free-space NRW: phase branch n = {n_br} (the sample is more than a wavelength thick).")
        if unc:
            from .study import _extraction_bars
            fn = lambda r, t: extract(freqs, r, t, d=z - gap, inv_lc2=0.0, magnetic=stack.magnetic)[:2]   # noqa: E731
            de, dm = _extraction_bars(fn, [r00[i0, :, 0, 0], t00[i0, :, 0, 0]], [unc["r"][0][0], unc["t"][0][0]])
            unc["eps_fs"], unc["mu_fs"] = de, dm if stack.magnetic else None
        say(f"Free-space NRW (normal incidence): eps_eff = {eps_fs[mid]:.4f}"
            + (f", mu_eff = {mu_fs[mid]:.4f}" if stack.magnetic else "") + f" at {freqs[mid] / 1e9:.2f} GHz")
    wg = None
    if guide is not None:
        nx, ny, exact = tiling(guide[0], guide[1], dx, dy)
        wg = {"a_mm": guide[0] * 1e3, "b_mm": guide[1] * 1e3, "theta_deg": guide_th, "cells": [nx, ny], "exact_tiling": exact, "fit": fit,
              "half_cell": bool(half),
              "S11": r00[0, :, 0, 0].copy(), "S21": None if backing == "metal" else t00[0, :, 0, 0].copy(),
              "eps": None, "mu": None}
        if fit:
            notes.append(f"Whole cells: the {fit['from_mm'][0]:.3f} x {fit['from_mm'][1]:.3f} mm cell was scaled to {fit['to_mm'][0]:.3f} x "
                         f"{fit['to_mm'][1]:.3f} mm ({(fit['scale'][0] - 1) * 100:+.1f} % in x, {(fit['scale'][1] - 1) * 100:+.1f} % in y) so that "
                         f"{fit['cells'][0]} x {fit['cells'][1]} cells fill the guide: the results are those of the scaled geometry.")
        if not exact:
            notes.append(f"Waveguide-equivalent: the {dx * 1e3:.3f} x {dy * 1e3:.3f} mm cell fills the {guide[0] * 1e3:.2f} x "
                         f"{guide[1] * 1e3:.2f} mm guide {nx:.3f} x {ny:.3f} times, not a whole number of half-cells: these are "
                         "the S-parameters of an infinitely wide array in the guide; a sample with cut cells at the walls differs. "
                         f"A cell of {guide[0] * 1e3 / max(1, round(nx)):.3f} x {guide[1] * 1e3 / max(1, round(ny)):.3f} mm would tile it.")
        else:
            notes.append(f"Waveguide-equivalent: the cell fills the guide {nx:.3f} x {ny:.3f} times; for a mirror-symmetric cell "
                         "S11 and S21 equal those of the whole sample in the guide.")
        if backing == "none":
            from .nrw import extract
            e_wg, m_wg, _, n_br = extract(freqs, wg["S11"], wg["S21"], d=z - gap, inv_lc2=1 / (2 * guide[0])**2,
                                          magnetic=stack.magnetic)
            wg["eps"], wg["mu"] = e_wg, (m_wg if stack.magnetic else None)
            if n_br:
                notes.append(f"Waveguide NRW: phase branch n = {n_br}.")
            say(f"Waveguide-equivalent NRW: eps_eff = {e_wg[mid]:.4f}" + (f", mu_eff = {m_wg[mid]:.4f}" if stack.magnetic else "")
                + f" at {freqs[mid] / 1e9:.2f} GHz")
        say(f"Waveguide-equivalent S at {freqs[mid] / 1e9:.2f} GHz ({guide_th[mid]:.1f} deg): S11 = {wg['S11'][mid]:.4f}"
            + ("" if wg["S21"] is None else f", S21 = {wg['S21'][mid]:.4f}"))
    say(f"Floquet done in {time.time() - t_start:.0f} s: at {freqs[mid] / 1e9:.2f} GHz and {angles_deg[0]:g} deg, "
        f"R = {R[0, mid, 0]:.3f} / {R[0, mid, 1]:.3f}, A = {A[0, mid, 0]:.3f} / {A[0, mid, 1]:.3f} (TE / TM)")
    return {"freqs": freqs, "angles_deg": np.asarray(angles_deg, float), "phi_deg": float(phi_deg), "backing": backing,
            "R": R, "T": T, "A": A, "r00": r00, "t00": t00 if backing == "none" else None,
            "cell_mm": [dx * 1e3, dy * 1e3], "thickness_mm": (z - gap) * 1e3, "unknowns": cell.n_red,
            "tets": len(mesh.tets), "notes": notes, "eps_fs": eps_fs, "mu_fs": mu_fs if stack.magnetic else None,
            "adaptive": adaptive, "uncertainty": unc, "compute": compute, "volume": volume, "walls": walls, "guide": wg,
            "half_cell": bool(half), "out_of_core": ooc_used}


PANEL_MAX = (12, 6)                     # cells drawn across x and y at most


def _field_views(cell, stack, mesh, eps, mu, s, freqs, angles_deg, phi_deg, A, gap, z, backing, say, th_at=None):
    """3-D views (fields3d.py) of the unit cell under the plane wave, repeated over a panel of cells the size of
    the guide opening (settings a x b): at the frequency of the highest absorption and the band centre, at the
    angle nearest normal incidence, for TE and TM. Every cell of the infinite array is lit alike, so the panel
    shows the absorption of the whole structure. Returns {"meta", "blobs"}.

    th_at(theta, f): a waveguide-equivalent study, solved at the TE10 angle of each frequency: the panel is then
    the guide's opening filled with the array, as the sample sits in the guide. A half cell (MirrorPair) is shown
    whole: points beyond its mirror plane are taken at their mirror image (fields.MirrorLocator)."""
    from .fields import Locator, MirrorLocator, absorbed_per_element
    from .fields3d import SURFACE_BUDGET, TILE_MIN, VECTOR_BUDGET, VOLUME_BUDGET, Tiling, Views, at_meta, field_blobs
    from .elements import tet_gradients
    t0 = time.time()
    dx, dy = cell.dx, cell.dy
    nx = int(np.clip(np.ceil(s.a_mm * 1e-3 / dx - 1e-6), 1, PANEL_MAX[0]))
    ny = int(np.clip(np.ceil(s.b_mm * 1e-3 / dy - 1e-6), 1, PANEL_MAX[1]))
    n = nx * ny
    z_end = z if backing == "metal" else z + gap
    half = hasattr(cell, "cells")                                    # MirrorPair: the mesh is y in [0, dy/2]
    loc = MirrorLocator(mesh, dy / 2) if half else Locator(mesh)
    views = Views(cell.space, loc, stack, dx, dy, gap, z, z_end,
                  budgets=(max(SURFACE_BUDGET / n, TILE_MIN), VOLUME_BUDGET / n, max(VECTOR_BUDGET / n, 60)),
                  seeds=(max(1, 3 if nx < 6 else 2), max(1, 2 if ny < 4 else 1)))
    ia = int(np.argmin(np.abs(np.asarray(angles_deg, float))))
    th = float(angles_deg[ia])
    i_peak = int(np.argmax(A[ia].mean(axis=1)))
    picks = sorted({i_peak, len(freqs) // 2})
    vol = tet_gradients(mesh.nodes, mesh.tets)[1]
    eta0 = 376.730313668
    at = []
    th0 = th
    for i in picks:
        f = freqs[i]
        th = float(th_at(th0, f)) if th_at else th0
        eps_f = eps(f) if callable(eps) else eps                       # dispersive (e.g. conductive) materials
        mu_f = mu(f) if callable(mu) else mu
        mu_v = None if mu_f is None or (np.isscalar(mu_f) and mu_f == 1) else mu_f
        r = cell.solve(f, theta_deg=th, phi_deg=phi_deg)
        k0 = 2 * np.pi * f / C0
        kt = k0 * np.sin(np.radians(th)) * np.array([np.cos(np.radians(phi_deg)), np.sin(np.radians(phi_deg))])
        tiling = Tiling(views, nx, ny, kt)
        c = np.cos(np.radians(th))
        for j, pol in enumerate(POLS):
            x = r["x"][:, j]
            pe, pm = absorbed_per_element(cell.space, x, f, eps_f, mu_v)
            tot = pe + pm
            a_j = float(r["A"][j])
            # absorbed fraction per m^3: the cell absorbs a_j of the power on it; a half cell holds half of that
            dens = tot * (a_j / tot.sum() if tot.sum() > 0 else 0.0) / np.maximum(vol, 1e-300) / (2 if half else 1)
            s_inc = (c if pol == "TE" else 1 / c) / (2 * eta0)          # |E_t| = 1 V/m incident, along z
            if half:                                                        # E beyond a PEC (TE) / PMC (TM) mirror plane
                loc.kinds[1] = "pec" if pol == "TE" else "pmc"
            v = views.at(f, x, dens, mu_v, None, s_inc=s_inc)
            at.append({"f_ghz": f / 1e9, "peak": i == i_peak, "absorbed": a_j, "pol": pol, "theta_deg": th,
                       "label": f"{f / 1e9:.2f} GHz {pol}", **tiling.at(v)})
    tiling = Tiling(views, nx, ny)
    meta = tiling.meta(stack, resolved=False)                       # (drawn from the shape, also for a cut mesh)
    meta["homogenized_parts"] = []
    meta["plane_wave"] = {"theta_deg": th, "phi_deg": float(phi_deg), "backing": backing,
                          "guide": bool(th_at), "half_cell": bool(half)}
    meta["at"] = [at_meta(r) for r in at]
    blobs = tiling.geometry_blobs()
    for k, r in enumerate(at):
        blobs += field_blobs(k, r)
    say(f"3-D field views: the unit cell under the plane wave ("
        + (f"TE10 angle {at[0]['theta_deg']:.1f} to {at[-1]['theta_deg']:.1f} deg" if th_at else f"{th:g} deg")
        + f", TE and TM{', half cell mirrored' if half else ''}) repeated over {nx} x {ny} cells "
        f"({nx * dx * 1e3:.1f} x {ny * dy * 1e3:.1f} mm), {meta['surface']['faces']:,} surface triangles, "
        f"{len(picks)} frequenc{'y' if len(picks) == 1 else 'ies'} ({time.time() - t0:.0f} s)")
    return {"meta": meta, "blobs": blobs}


def write_floquet_outputs(res, out_dir, stem="floquet"):
    """CSV (one row per angle and frequency), JSON and a figure of reflection and absorption."""
    import json
    import os
    os.makedirs(out_dir, exist_ok=True)
    f_ghz = res["freqs"] / 1e9

    def rl(R):
        return 10 * np.log10(np.maximum(R, 1e-12))

    rows = ["angle_deg,f_GHz,R_TE,R_TM,T_TE,T_TM,A_TE,A_TM,R_TE_dB,R_TM_dB,r00_TE_re,r00_TE_im,r00_TM_re,r00_TM_im"]
    for ia, th in enumerate(res["angles_deg"]):
        for i, f in enumerate(f_ghz):
            R, T, A, r = res["R"][ia, i], res["T"][ia, i], res["A"][ia, i], res["r00"][ia, i]
            rows.append(",".join(f"{v:.6g}" for v in (th, f, *R, *T, *A, *rl(R), r[0, 0].real, r[0, 0].imag,
                                                      r[1, 1].real, r[1, 1].imag)))
    files = {"csv": os.path.join(out_dir, f"{stem}.csv"), "json": os.path.join(out_dir, f"{stem}.json"),
             "png": os.path.join(out_dir, f"{stem}.png")}
    with open(files["csv"], "w") as fh:
        fh.write("\n".join(rows) + "\n")
    js = {"freqs_ghz": f_ghz.tolist(), "angles_deg": res["angles_deg"].tolist(), "phi_deg": res["phi_deg"],
          "backing": res["backing"], "R": res["R"].tolist(), "T": res["T"].tolist(), "A": res["A"].tolist(),
          "r00": [[[[c.real, c.imag] for c in row] for row in m] for m in res["r00"].reshape(-1, 2, 2)],
          "cell_mm": res["cell_mm"], "thickness_mm": res["thickness_mm"], "notes": res["notes"]}
    if res.get("uncertainty"):
        from .report import _uncertainty_json
        js["uncertainty"] = _uncertainty_json(res["uncertainty"])
    wg = res.get("guide")
    if wg:
        cz = lambda v: None if v is None else [[float(c.real), float(c.imag)] for c in v]     # noqa: E731
        js["guide"] = {"a_mm": wg["a_mm"], "b_mm": wg["b_mm"], "theta_deg": np.asarray(wg["theta_deg"]).tolist(),
                       "cells": wg["cells"], "exact_tiling": wg["exact_tiling"], "S11": cz(wg["S11"]), "S21": cz(wg["S21"]),
                       "eps": cz(wg["eps"]), "mu": cz(wg["mu"])}
        rows = ["f_GHz,theta_deg,S11_re,S11_im,S21_re,S21_im,eps_re,eps_im"]
        for i, f in enumerate(f_ghz):
            s21 = wg["S21"][i] if wg["S21"] is not None else 0j
            e = wg["eps"][i] if wg["eps"] is not None else complex("nan")
            rows.append(",".join(f"{v:.8g}" for v in (f, wg["theta_deg"][i], wg["S11"][i].real, wg["S11"][i].imag,
                                                       s21.real, s21.imag, e.real, e.imag)))
        files["guide_csv"] = os.path.join(out_dir, f"{stem}_waveguide_equivalent.csv")
        with open(files["guide_csv"], "w") as fh:
            fh.write("\n".join(rows) + "\n")
    with open(files["json"], "w") as fh:
        json.dump(js, fh, indent=1)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    cmap = plt.get_cmap("viridis")
    na = len(res["angles_deg"])
    for ia, th in enumerate(res["angles_deg"]):
        c = cmap(ia / max(na - 1, 1))
        for j, (pol, ls) in enumerate((("TE", "-"), ("TM", "--"))):
            axes[0].plot(f_ghz, rl(res["R"][ia, :, j]), ls, color=c, label=f"{th:g} deg {pol}")
            axes[1].plot(f_ghz, res["A"][ia, :, j], ls, color=c)
    axes[0].set(xlabel="Frequency (GHz)", ylabel="Reflectance (dB)", title="Reflection (all propagating orders)")
    axes[1].set(xlabel="Frequency (GHz)", ylabel="Absorptance", title="Absorption", ylim=(0, 1))
    axes[0].legend(fontsize=7, ncol=2)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle(f"Infinite array, unit cell {res['cell_mm'][0]:.2f} x {res['cell_mm'][1]:.2f} mm, "
                 f"{'metal-backed' if res['backing'] == 'metal' else 'free-standing'}, phi = {res['phi_deg']:g} deg")
    fig.savefig(files["png"], dpi=130)
    plt.close(fig)
    return files


CUT_GROWTH = 1.8                        # elements of the sample region after the conforming cut, relative to the grid


def estimate_floquet(parts, settings):
    """Size, time and memory of a Floquet study before meshing (study.estimate_stack's interface:
    parts = dicts with cell_mm, placement, cells_thick, air_before_mm, materials). Calibrated on
    nTop gyroid unit cells (order 2: 6.33 unknowns per tet, ~2.4 s per solve at 52k unknowns,
    PARDISO ~10 GB at 350k)."""
    from .study import PPW, _order
    s = settings
    o = min(_order(s), 3)                                    # the Floquet cell uses the built-in elements
    cells = [np.asarray(p["cell_mm"], float) for p in parts]
    per = [c for c, p in zip(cells, parts) if p.get("placement", "periodic") != "object"]
    dx, dy = (per or cells)[0][:2]
    t = sum(c[2] * (int(p.get("cells_thick", 2)) if p.get("placement", "periodic") != "object" else 1)
            + float(p.get("air_before_mm", 0.0)) * (k > 0) for k, (c, p) in enumerate(zip(cells, parts)))
    h = min(dx, dy) / FLOQUET_EPC.get(s.elements_per_cell, 1.4 * s.elements_per_cell)
    gap = max(dx, dy, 2.0, C0 / (s.f_min_ghz * 1e9) / 4 * 1e3)
    lam = C0 / (s.f_max_ghz * 1e9) * 1e3
    h_air = max(h, min(lam / (PPW[o] * s.elements_per_cell / 6), gap / 2))
    from .study import unit_cell_guide
    guide = unit_cell_guide(s)
    n_gaps = (2 if s.ports == 2 else 1) if guide else (1 if s.floquet_backing == "metal" else 2)
    # the conforming cut splits the elements the surfaces cross: the sample's part of the mesh grew 1.6 to 1.8 times
    # on a sphere lattice at 6 to 8 elements per cell (the upper value is used)
    grow = CUT_GROWTH if s.averaging == "conforming" else 1.0
    nz = grow * np.ceil(t / h) + n_gaps * np.ceil(gap / h_air)
    tets = 6 * np.ceil(dx / h) * np.ceil(dy / h) * nz
    unknowns = tets * {1: 1.17, 2: 6.33, 3: 18.5}[o]
    solves = (1 if guide else len(s.floquet_angles)) * s.n_freq
    half = bool(guide and getattr(s, "floquet_half", "auto") != "off")
    if half:
        # a mirror-symmetric cell (checked when the run starts): two half-cell systems in turn, the larger (TM, PMC
        # planes) 54 % of the whole cell's unknowns (box inclusion, order 1 and 2), one factorization in memory
        unknowns *= 0.54
    seconds = solves * (2 if half else 1) * 2.4 * (unknowns / 52e3) ** 1.55 + 10
    memory_gb = 10.0 * (unknowns / 350e3) ** 1.5 + 0.5
    errors = []
    for c in per:
        if abs(c[0] - dx) > 1e-6 * dx or abs(c[1] - dy) > 1e-6 * dy:
            errors.append("all periodic parts must have the same x-y unit cell for a plane-wave (array) study")
            break
    return {"unknowns": int(unknowns), "seconds": float(seconds), "memory_gb": float(memory_gb), "h_mm": float(h),
            "thickness_mm": float(t), "cell_mm": [float(dx), float(dy)], "tets": int(tets), "order": o,
            "fills": True, "error": errors[0] if errors else None, "floquet": True, "parts": [], "half_cell": half}
