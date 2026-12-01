"""Driven two-port rectangular waveguide with modal wave ports.

Weak form (time convention exp(+j w t), outward normal n):

    integral[ (1/mu_r) curl N . curl E - k0^2 eps_r N . E ] dV
        + surface integral[ N . (n x curl E) ] dS = 0

At an air-filled port, a mode with transverse profile e_n leaving the guide
satisfies n x curl E = gamma_n E_t, with modal admittance

    gamma_n = j beta_n          (TE)
    gamma_n = j k0^2 / beta_n   (TM)

and the incident TE10 wave adds -2 gamma_10 E_inc. The exact port operator is
the sum over all modes, sum_n gamma_n e_n <e_n, E_t> / <e_n, e_n>. We keep the
lowest `port_modes` modes exactly and treat every remaining component with the
TE10 admittance (an absorbing condition):

    gamma_10 * B  +  sum_{n >= 2} (gamma_n - gamma_10) / N_n * P_n P_n^T

B is the port tangential mass matrix and P_n = integral(N . e_n) dS. With
port_modes = 1 only the first term remains. The low-rank sum is added as
extra unknowns c_n = delta_n P_n^T e (a bordered matrix), which keeps the
system sparse and complex symmetric:

    [ A0      P   ] [e]   [b]
    [ P^T  -1/delta ] [c] = [0]

With more port modes, ports can sit much closer to discontinuities, because
evanescent higher-order modes are then absorbed correctly instead of being
reflected.
"""
import numpy as np
import scipy.sparse as sp

from .assembly import assemble_surface_mass, assemble_surface_projection, assemble_volume, connectivity
from .constants import C0
from .linsolve import SparseFactor
from .space import as_space


ETA0 = 376.730313668                     # free-space wave impedance (ohm)


def _at(value, f):
    return value(f) if callable(value) else value


MU0 = 4e-7 * np.pi                       # vacuum permeability (H/m); good conductors are non-magnetic here

# metals of waveguide walls, shorts and backing plates: key -> (name, conductivity in S/m at room temperature)
WALL_METALS = {
    "pec": ("Perfect conductor", 0.0),
    "silver": ("Silver", 6.17e7),
    "copper": ("Copper", 5.80e7),
    "gold": ("Gold", 4.10e7),
    "aluminium": ("Aluminium (pure)", 3.77e7),
    "al6061": ("Aluminium 6061", 2.50e7),
    "brass": ("Brass", 1.59e7),
}
SIGMA_MIN = 1e5                          # S/m: below this the surface-impedance (good-conductor) model is not valid


def skin_depth(f, sigma):
    """Skin depth (m) of a non-magnetic conductor of conductivity sigma (S/m) at f (Hz)."""
    return 1.0 / np.sqrt(np.pi * np.asarray(f, float) * MU0 * sigma)


def surface_impedance(f, sigma, rough_m=0.0):
    """Leontovich surface impedance Z_s = (1 + j) R_s of a good conductor for the e^{+jwt} convention, with
    R_s = sqrt(pi f mu0 / sigma) = 1 / (sigma delta). rough_m: rms surface roughness (m); R_s and X_s are scaled
    by the Hammerstad-Jensen factor 1 + (2/pi) atan(1.4 (rough / delta)^2) (at most 2: a very rough wall doubles
    its loss)."""
    f = np.asarray(f, float)
    rs = np.sqrt(np.pi * f * MU0 / sigma)
    if rough_m > 0:
        rs = rs * (1 + 2 / np.pi * np.arctan(1.4 * (rough_m / skin_depth(f, sigma))**2))
    return (1 + 1j) * rs


def te10_wall_attenuation(f, a, b, sigma, rough_m=0.0):
    """Attenuation (Np/m) of the TE10 mode of an empty a x b guide whose walls have conductivity sigma
    (Pozar 3.96): alpha_c = R_s / (b eta0 sqrt(1 - (fc/f)^2)) (1 + 2 b/a (fc/f)^2)."""
    f = np.asarray(f, float)
    q = (C0 / (2 * a) / f)**2
    rs = surface_impedance(f, sigma, rough_m).real
    return rs / (b * ETA0 * np.sqrt(1 - q)) * (1 + 2 * b / a * q)


def _propagation_constant(k_sq):
    """sqrt with the branch for exp(-j beta z): Re(beta) >= 0 and Im(beta) <= 0."""
    beta = np.sqrt(np.asarray(k_sq, dtype=complex))
    return np.where(beta.imag > 0, -beta, beta)


class RectMode:
    """TE_mn or TM_mn mode of an air-filled a x b rectangular guide (x in [x0, x0+a], y in [y0, y0+b]).

    Transverse field normalised by kc, so TE10 is exactly sin(pi x / a) y-hat.
    """

    def __init__(self, kind, m, n, a, b, x0=0.0, y0=0.0):
        self.kind, self.m, self.n = kind, m, n
        self.a, self.b, self.x0, self.y0 = a, b, x0, y0
        self.kx, self.ky = m * np.pi / a, n * np.pi / b
        self.kc = np.hypot(self.kx, self.ky)

        def cos2(k, L):
            return L if k == 0 else L / 2

        def sin2(k, L):
            return 0.0 if k == 0 else L / 2
        cx, sx, cy, sy = cos2(m, a), sin2(m, a), cos2(n, b), sin2(n, b)
        if kind == "TE":
            self.norm = (self.ky**2 * cx * sy + self.kx**2 * sx * cy) / self.kc**2
        else:
            self.norm = (self.kx**2 * cx * sy + self.ky**2 * sx * cy) / self.kc**2

    @property
    def name(self):
        return f"{self.kind}{self.m}{self.n}"

    def field(self, p):
        x, y = p[..., 0] - self.x0, p[..., 1] - self.y0
        cx, sx = np.cos(self.kx * x), np.sin(self.kx * x)
        cy, sy = np.cos(self.ky * y), np.sin(self.ky * y)
        e = np.zeros(p.shape)
        if self.kind == "TE":
            e[..., 0] = -self.ky * cx * sy
            e[..., 1] = self.kx * sx * cy
        else:
            e[..., 0] = self.kx * cx * sy
            e[..., 1] = self.ky * sx * cy
        return e / self.kc

    def beta(self, k0):
        return _propagation_constant(k0**2 - self.kc**2)

    def admittance(self, k0):
        beta = self.beta(k0)
        return 1j * beta if self.kind == "TE" else 1j * k0**2 / beta


def symmetric_mode(mode, symmetry):
    """True if the mode has the symmetry of TE10 about the planes a symmetric guide is cut along: x = a/2 (a PMC
    plane: E_y even, so m odd) and y = b/2 (a PEC plane: E_y even, E_x odd, so n even)."""
    sx, sy = symmetry
    return (not sx or mode.m % 2 == 1) and (not sy or mode.n % 2 == 0)


def rect_modes(a, b, count, x0=0.0, y0=0.0):
    """The `count` lowest-cutoff modes of an a x b guide (a >= b, so TE10 first)."""
    cands = []
    for m in range(12):
        for n in range(12):
            kc = np.hypot(m / a, n / b)
            if (m, n) != (0, 0):
                cands.append((kc, 0, m, n, "TE"))
            if m >= 1 and n >= 1:
                cands.append((kc, 1, m, n, "TM"))
    cands.sort()
    return [RectMode(kind, m, n, a, b, x0, y0) for _, _, m, n, kind in cands[:count]]


class RectWaveguide:
    """Rectangular waveguide along z, broad wall along x, ports at z_min and z_max.

    eps_r and mu_r may be scalars, per-tet arrays, or callables f -> value for
    dispersive materials. Walls other than the two ports are PEC; the guide must
    be air-filled at the port planes.

    order      : 1 or 2, polynomial order of the edge elements
    port_modes : number of waveguide modes treated exactly at each port
    terminate  : "port" (two-port), or "short" to close z_max with a PEC wall
                 (one-port, e.g. a metal-backed sample; S21 is then 0), or "pml": no
                 port 2; the air guide continues into a perfectly matched layer
                 z in [z0, z0 + d] ended by a PEC wall, and S21 is read on the
                 plane z0 (see pml_tensor). Port 2 is driven from that plane by a
                 TE10 current sheet (see _solve), so S12 and S22 are solved too, on
                 the same factorization.
    pml        : (z0, d, alpha_max) for terminate="pml"
    symmetry   : (sx, sy). The mesh is the part x <= a/2 (sx) and / or y <= b/2 (sy) of a guide whose sample is
                 mirror-symmetric about those planes; the TE10 drive has the same symmetry, so the plane x = a/2 is
                 a PMC wall (the natural condition: nothing to impose) and y = b/2 a PEC wall, and the result is the
                 whole guide's. a and b are the whole guide's; the port modes kept are the symmetric ones among the
                 lowest `port_modes` of the whole guide (the others are not excited), so S equals the whole guide's
                 to round-off. Modal norms and projections are integrals over the cut port, as is the field: S is
                 a ratio of the two and needs no scaling.
    walls      : None (every wall PEC), or (Z_s, span): the walls, and the metal short of terminate="short",
                 are a good conductor of surface impedance Z_s (ohm; a number or a callable f -> Z_s, see
                 surface_impedance) wherever a wall face's centre lies in z span = (z_lo, z_hi) (None: all of
                 them); the rest stay PEC. The Leontovich condition E_t = Z_s H x n (n outward) adds
                 j k0 eta0 / Z_s * integral(N_t . E_t) dS over those faces (the same form as a wave port's
                 j beta B with the wave impedance k0 eta0 / beta).

    The sparse factorization's ordering is computed once and reused for every
    frequency (only the numeric factorization is repeated).
    """

    sheets = ()                                    # resistive sheets (set_sheets); none by default
    _wall = None                                   # lossy-wall surface term (walls=...); subclasses may not set it
    wall_faces = 0

    def __init__(self, mesh, eps_r=1.0, mu_r=1.0, order=1, port_modes=1, terminate="port", sheets=None, pml=None,
                 walls=None, symmetry=(False, False)):
        self.mesh = mesh
        self.symmetry = sx, sy = (bool(symmetry[0]), bool(symmetry[1]))
        self.space = space = as_space(mesh, order)
        self.terminate = terminate
        if terminate == "pml":
            if pml is None:
                raise ValueError("terminate='pml' needs pml=(z0, d, alpha_max)")
            lam = pml_tensor(mesh, *pml)
            eps_r, mu_r = _with_pml(eps_r, lam, len(mesh.tets)), _with_pml(mu_r, lam, len(mesh.tets))
        self.eps_r, self.mu_r = eps_r, mu_r
        lo, hi = mesh.nodes.min(axis=0), mesh.nodes.max(axis=0)
        self.a, self.b = (hi[0] - lo[0]) * (2 if sx else 1), (hi[1] - lo[1]) * (2 if sy else 1)
        if self.a < self.b:
            raise ValueError("broad wall must lie along x (a >= b)")
        self.modes = [m for m in rect_modes(self.a, self.b, port_modes, lo[0], lo[1]) if symmetric_mode(m, (sx, sy))]
        self.kc = self.modes[0].kc

        ports = [mesh.boundary_faces_on_plane(2, lo[2]), mesh.boundary_faces_on_plane(2, hi[2])]
        monitor = None
        if terminate == "short":
            ports = ports[:1]                         # the z_max plane joins the PEC walls
        elif terminate == "pml":
            ports = ports[:1]                         # the end of the PML joins the PEC walls
            z0 = pml[0]
            if hasattr(mesh, "faces_on_plane"):       # bricks / prisms
                monitor = mesh.faces_on_plane(2, z0, 1e-9 * max(1.0, abs(z0)) + 1e-12)
            else:
                on = np.all(np.abs(mesh.nodes[mesh.faces, 2] - z0) < 1e-9 * max(1.0, abs(z0)) + 1e-12, axis=1)
                monitor = mesh.faces[on]              # internal faces where the PML starts (the old port 2)
            if not len(monitor):
                raise ValueError("the mesh has no node plane where the PML starts")
        elif terminate != "port":
            raise ValueError("terminate must be 'port', 'short' or 'pml'")
        self.n_ports = len(ports)                     # wave ports (with the port boundary condition)
        # symmetry planes: x = a/2 is a PMC wall (left free), y = b/2 a PEC wall (never a lossy metal one)
        groups = _wall_faces(mesh, [lo[2], hi[2]][:len(ports)], free=[(0, hi[0])] if sx else ())
        lossy = []
        if walls is not None:
            _, span = walls
            tol = 1e-9 * max(1.0, abs(hi[2])) + 1e-12
            ytol = 1e-9 * max(1.0, abs(hi[1])) + 1e-12
            pec = []
            for g in groups:
                zc = mesh.nodes[g, 2].mean(axis=1)
                on = np.ones(len(g), bool) if span is None else (zc >= span[0] - tol) & (zc <= span[1] + tol)
                if sy:
                    on &= ~np.all(np.abs(mesh.nodes[g, 1] - hi[1]) < ytol, axis=1)
                pec.append(g[~on])
                lossy.append(g[on])
            groups = pec
        free = np.ones(space.n_dofs, dtype=bool)
        dirichlet = [space.dofs_on(g) for g in groups if len(g)]
        if any(len(g) for g in lossy):
            # the port planes' rims stay PEC: the port modes are those of a PEC guide (a lossy rim would leak
            # the wall term into the modal norms: +0.005 dB of false loss at order 1 in a copper WR-90)
            rim = np.intersect1d(np.unique(np.concatenate([space.dofs_on(g) for g in lossy if len(g)])),
                                 np.unique(np.concatenate([space.dofs_on(p) for p in ports])))
            dirichlet.append(rim)
        if dirichlet:
            free[np.unique(np.concatenate(dirichlet))] = False
        self.free = free
        self.n_free = int(free.sum())
        self.wall_faces = sum(len(g) for g in lossy)          # faces with the surface impedance
        self._wall = None
        if self.wall_faces:
            M = sum(assemble_surface_mass(space, g) for g in lossy if len(g))
            self._wall, self._wall_zs = M[free][:, free], walls[0]

        Bp = [assemble_surface_mass(space, p) for p in ports]
        self.B = sum(Bp)[free][:, free]
        planes = ports + ([monitor] if monitor is not None else [])
        Bp = Bp + ([assemble_surface_mass(space, monitor)] if monitor is not None else [])
        # P[plane][mode]: full-length projection vectors (the ports, then the PML's monitor plane)
        self.P = [[assemble_surface_projection(space, p, mode.field) for mode in self.modes] for p in planes]
        # Modal norms on the port mesh, N = P^T B_p^-1 P = <e_h, e_h> of the mode's L2 projection e_h onto
        # the port's edge elements. Extracting with the analytic norm (a b / 2 for TE10) instead leaves a
        # discretization mismatch that shows up as power loss: |S11|^2 + |S21|^2 = 0.9985 in an empty WR-90
        # at 1 mm order-1 elements, 0.99997 with these norms.
        self.norms = [[self._discrete_norm(Bp[k], self.P[k][n]) for n in range(len(self.modes))] for k in range(len(planes))]
        self._Bp = Bp
        # Bordered columns for the higher modes of both ports
        cols = [self.P[p][n][free] for p in range(self.n_ports) for n in range(1, len(self.modes))]
        self.U = sp.csr_matrix(np.column_stack(cols)) if cols else None

        # Fixed sparsity pattern for reusing the factorization across frequencies.
        pattern = connectivity(space, np.vstack(ports))[free][:, free]
        if self.U is not None:
            pattern = sp.bmat([[pattern, abs(self.U)], [abs(self.U.T), sp.eye(self.U.shape[1])]])
        self._pattern = sp.csr_matrix(pattern)

        self._fixed = not (callable(eps_r) or callable(mu_r))
        if self._fixed:
            self._S, self._T = self._volume(None)
        self._factor = None
        self.set_sheets(sheets)

    def set_sheets(self, sheets):
        """Resistive sheets on internal surfaces: [(faces (n, 3) node ids, R_s)], R_s in ohm per square (a number
        or a callable f -> R_s). A sheet carries the surface current J_s = E_t / R_s, which adds
        j w mu0 / R_s * integral(N_t . E_t) dS = j k0 eta0 / R_s * M_s to the system (a thin conductive coating,
        or a resistive film such as a Salisbury screen)."""
        self.sheets = []
        for faces, rs in sheets or []:
            faces = np.asarray(faces)
            if len(faces):
                self.sheets.append((assemble_surface_mass(self.space, faces)[self.free][:, self.free], rs))

    def projection_floor(self, port=0):
        """|<e_n, e_TE10>| / sqrt(N_n N_TE10) on the port mesh, per mode: how much of a unit TE10 field the
        projection onto mode n reads although the continuous modes are orthogonal (the floor below which a
        higher-mode amplitude is numerical)."""
        Bp, P, N = self._Bp[port], self.P[port], self.norms[port]
        on_port = np.asarray(abs(Bp).sum(axis=1)).ravel() > 0
        idx = np.flatnonzero(self.free & on_port)
        from scipy.sparse.linalg import spsolve
        x0 = spsolve(sp.csc_matrix(Bp[idx][:, idx]), P[0][idx])
        return [float(abs(P[n][idx] @ x0) / np.sqrt(abs(N[n] * N[0]))) if n else 1.0 for n in range(len(self.modes))]

    def _discrete_norm(self, Bp, P):
        on_port = np.asarray(abs(Bp).sum(axis=1)).ravel() > 0
        idx = np.flatnonzero(self.free & on_port)
        if not len(idx):
            return 0.0
        from scipy.sparse.linalg import spsolve
        Bs = sp.csc_matrix(Bp[idx][:, idx])
        return float(np.real(P[idx] @ spsolve(Bs, P[idx])))

    def _volume(self, f):
        S, T = assemble_volume(self.space, _at(self.eps_r, f), _at(self.mu_r, f))
        return S[self.free][:, self.free], T[self.free][:, self.free]

    def _system(self, f):
        S, T = (self._S, self._T) if self._fixed else self._volume(f)
        k0 = 2 * np.pi * f / C0
        g_ref = self.modes[0].admittance(k0)
        A = S - k0**2 * T + g_ref * self.B
        for M, rs in self.sheets:
            A = A + (1j * k0 * ETA0 / complex(_at(rs, f))) * M
        if self._wall is not None:                     # lossy metal walls (surface impedance)
            A = A + (1j * k0 * ETA0 / complex(_at(self._wall_zs, f))) * self._wall
        if self.U is None:
            return A.tocsr(), g_ref
        delta = np.array([(m.admittance(k0) - g_ref) / self.norms[p][n + 1]
                          for p in range(self.n_ports) for n, m in enumerate(self.modes[1:])])
        K = sp.bmat([[A, self.U], [self.U.T, sp.diags(-1.0 / delta)]], format="csr")
        return K, g_ref

    def _solve(self, f, ports):
        """DOF vectors (n_dofs, len(ports)) for a unit TE10 wave incident at each listed port.

        One factorization serves every excitation; it is also reused at the next frequency.
        """
        K, g_ref = self._system(f)
        if self._factor is None:
            self._factor = SparseFactor(K, symmetric=True, pattern=self._pattern)
        else:
            self._factor.refactor(K)
        rhs = np.zeros((K.shape[0], len(ports)), dtype=complex)
        for j, p in enumerate(ports):
            # incident wave from port p:  n x curl E = gamma E_t - 2 gamma E_inc.
            # The same right-hand side on the PML's monitor plane (p = 1 with terminate="pml") is a TE10 current
            # sheet inside the air guide: the jump 2 gamma e_10 of n x curl E launches a unit TE10 wave to each
            # side. One goes to the sample (the wave incident at port 2), the other is absorbed by the PML, and
            # so is the sample's reflection, which crosses the sheet unchanged: the field on the plane is 1 + S22.
            rhs[:self.n_free, j] = 2 * g_ref * self.P[p][0][self.free]
        sol = self._factor.solve(rhs).reshape(K.shape[0], len(ports))
        X = np.zeros((self.space.n_dofs, len(ports)), dtype=complex)
        X[self.free] = sol[:self.n_free]
        return X

    def solve(self, f):
        """Return (S11, S21, DOF vector) at frequency f (Hz), referenced to the port planes."""
        x = self._solve(f, [0])[:, 0]
        s11 = self.P[0][0] @ x / self.norms[0][0] - 1.0
        s21 = self.P[1][0] @ x / self.norms[1][0] if len(self.P) == 2 else 0.0
        return s11, s21, x

    def sweep(self, freqs):
        out = np.array([self.solve(f)[:2] for f in freqs])
        return out[:, 0], out[:, 1]

    def sparams(self, f):
        """Full 2x2 TE10 scattering matrix at f (both ports excited, one factorization)."""
        if len(self.P) != 2:
            return self.sparams_x(f)[0]
        X = self._solve(f, [0, 1])
        S = np.array([[self.P[i][0] @ X[:, j] / self.norms[i][0] for j in (0, 1)] for i in (0, 1)])
        return S - np.eye(2)

    def sparams_x(self, f):
        """(2x2 S-matrix, DOF vector for TE10 incident at port 1) at f; one factorization. A one-port
        (terminate="short") guide gives S11 only (the other entries are 0). With a PML, port 2 is the plane
        where the PML starts and its drive is a TE10 current sheet there (see _solve)."""
        if len(self.P) == 2:                           # two wave ports, or port 1 and the PML's monitor plane
            X = self._solve(f, [0, 1])
            S = np.array([[self.P[i][0] @ X[:, j] / self.norms[i][0] for j in (0, 1)] for i in (0, 1)]) - np.eye(2)
        else:
            X = self._solve(f, [0])
            S = np.zeros((2, 2), complex)
            S[0, 0] = self.P[0][0] @ X[:, 0] / self.norms[0][0] - 1.0
        return S, X[:, 0]

    def sweep_sparams(self, freqs):
        """(n_freqs, 2, 2) scattering matrices."""
        return np.array([self.sparams(f) for f in freqs])

    def mode_amplitudes(self, x):
        """(2, port_modes) outgoing modal amplitudes at port 1 and port 2 (incident TE10 removed)."""
        c = np.array([[self.P[p][n] @ x / self.norms[p][n] for n in range(len(self.modes))] for p in range(len(self.P))])
        c[0, 0] -= 1.0
        return c

    def release(self):
        """Free the stored factorization (it is otherwise kept for the next frequency)."""
        self._factor = None


def _wall_faces(mesh, open_z, tol=1e-9, free=()):
    """Groups of wall faces: every boundary face except those of the open port planes z = open_z (faces with all
    nodes on such a plane) and of the planes in `free` [(axis, value)] (PMC symmetry planes). Tet meshes have one
    group of boundary triangles; brick and prism meshes give their groups of quads and triangles
    (boundary_face_groups)."""
    groups = mesh.boundary_face_groups() if hasattr(mesh, "boundary_face_groups") else [mesh.boundary_faces]
    out = []
    for bf in groups:
        bf = np.asarray(bf)
        if not len(bf):
            continue
        z = mesh.nodes[bf, 2]
        port = np.zeros(len(bf), bool)
        for zp in open_z:
            port |= np.all(np.abs(z - zp) < tol, axis=1)
        for ax, v in free:
            port |= np.all(np.abs(mesh.nodes[bf, ax] - v) < tol * max(1.0, abs(v)) + 1e-12, axis=1)
        if (~port).any():
            out.append(bf[~port])
    return out



PML_ORDER = 2                            # grading of the PML loss: alpha(z) = alpha_max ((z - z0) / d)^PML_ORDER


def pml_alpha_max(beta_min, d, reflection=1e-4):
    """Peak stretch alpha_max of a graded PML of thickness d (m) whose round-trip reflection of a mode with
    propagation constant beta_min (rad/m, the slowest mode it must absorb) is `reflection` in theory:
    |R| = exp(-2 beta_min alpha_max d / (PML_ORDER + 1))."""
    return (PML_ORDER + 1) * np.log(1.0 / reflection) / (2.0 * beta_min * d)


def pml_tensor(mesh, z0, d, alpha_max):
    """Uniaxial PML tensor Lambda = diag(s, s, 1/s), s = 1 - j alpha(z), for the tets beyond z0. A wave
    exp(-j beta z) becomes exp(-j beta z) exp(-beta integral(alpha dz)) inside it (stretched coordinates along z:
    matched at every frequency). Returns (mask of the PML tets, their tensors)."""
    zc = mesh.centroids[:, 2]
    sel = zc > z0
    u = np.clip((zc[sel] - z0) / d, 0.0, 1.0)
    st = 1.0 - 1j * alpha_max * u**PML_ORDER
    lam = np.zeros((int(sel.sum()), 3, 3), complex)
    lam[:, 0, 0] = lam[:, 1, 1] = st
    lam[:, 2, 2] = 1.0 / st
    return sel, lam


def _with_pml(value, pml, nt):
    """eps or mu (scalar, per-tet, tensor array, or a callable of f) with the PML tensor in the PML tets
    (air there: eps = mu = Lambda)."""
    sel, lam = pml

    def conv(v):
        v = np.asarray(v)
        if v.ndim == 3:
            t = v.astype(complex).copy()
        else:
            t = np.broadcast_to(np.asarray(v, complex), (nt,))[:, None, None] * np.eye(3)
        t[sel] = lam
        return t
    return (lambda f: conv(value(f))) if callable(value) else conv(value)


def deembed(freqs, a, S, l1, l2, beta=None):
    """Move the reference planes of (n_freqs, 2, 2) S-matrices inward by l1 (port 1) and l2 (port 2)
    of empty guide, e.g. from the mesh ends onto the sample faces. beta: phase constant of the air line
    (default the analytic TE10 value; study.air_line_beta gives the mesh's own)."""
    if beta is None:
        beta = _propagation_constant((2 * np.pi * np.asarray(freqs) / C0)**2 - (np.pi / a)**2)
    ph = np.stack([np.exp(1j * beta * l1), np.exp(1j * beta * l2)], axis=1)   # (nf, 2)
    return S * ph[:, :, None] * ph[:, None, :]


MODAL_NOTE = ("S-parameters are normalised to the TE10 mode of the empty guide (modal power waves), not\n"
              "renormalised to 50 ohm; the 'R 50' in the option line is only the format's required field.")


def write_touchstone(path, freqs, S, comment=""):
    """Write (n_freqs, 2, 2) S-matrices as a Touchstone v1 .s2p file (Hz, real/imag; TE10-modal, see MODAL_NOTE)."""
    with open(path, "w") as fh:
        for line in (comment + "\n" + MODAL_NOTE).strip().splitlines():
            fh.write(f"! {line}\n")
        fh.write("# HZ S RI R 50\n")
        for f, s in zip(freqs, S):
            vals = [s[0, 0], s[1, 0], s[0, 1], s[1, 1]]      # S11 S21 S12 S22
            fh.write(f"{f:.6e} " + " ".join(f"{v.real:+.9e} {v.imag:+.9e}" for v in vals) + "\n")


def read_touchstone(path):
    """Read a 2-port Touchstone v1 file (RI, MA or DB). Returns (freqs_hz, S of shape (n, 2, 2))."""
    unit, fmt = 1.0, "MA"
    scale = {"HZ": 1.0, "KHZ": 1e3, "MHZ": 1e6, "GHZ": 1e9}
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.split("!")[0].strip()
            if not line:
                continue
            if line.startswith("#"):
                tok = line[1:].upper().split()
                unit = next((scale[t] for t in tok if t in scale), 1e9)
                fmt = next((t for t in tok if t in ("RI", "MA", "DB")), "MA")
                continue
            rows.extend(float(v) for v in line.split())
    d = np.array(rows).reshape(-1, 9)
    a, b = d[:, 1::2], d[:, 2::2]
    if fmt == "RI":
        v = a + 1j * b
    elif fmt == "MA":
        v = a * np.exp(1j * np.radians(b))
    else:
        v = 10 ** (a / 20) * np.exp(1j * np.radians(b))
    S = np.empty((len(d), 2, 2), dtype=complex)
    S[:, 0, 0], S[:, 1, 0], S[:, 0, 1], S[:, 1, 1] = v.T          # file order: S11 S21 S12 S22
    return d[:, 0] * unit, S


def shorted_layer_reflection(freqs, a, eps, thickness, mu=1.0):
    """Exact TE10 reflection of a homogeneous layer filling the guide, backed by a PEC short.

    Reference plane at the layer's front face; eps / mu may be arrays over freqs.
    """
    k0 = 2 * np.pi * np.asarray(freqs, float) / C0
    kc = np.pi / a
    b0 = _propagation_constant(k0**2 - kc**2)
    bs = _propagation_constant(k0**2 * eps * mu - kc**2)
    z_in = 1j * (mu * b0 / bs) * np.tan(bs * thickness)
    return (z_in - 1) / (z_in + 1)


def layered_sparams(freqs, a, layers):
    """Exact TE10 S-parameters of a waveguide filled with layers across its full cross-section.

    `layers` is a list of (thickness, eps_r, mu_r) from port 1 to port 2; empty
    sections are layers with eps_r = mu_r = 1. Uses an ABCD cascade with TE wave
    impedances normalised to the empty guide.
    """
    freqs = np.asarray(freqs, dtype=float)
    kc = np.pi / a
    k0 = 2 * np.pi * freqs / C0
    beta0 = _propagation_constant(k0**2 - kc**2)
    A, B, C, D = (np.ones_like(beta0), np.zeros_like(beta0),
                  np.zeros_like(beta0), np.ones_like(beta0))
    for d, eps, mu in layers:
        beta = _propagation_constant(k0**2 * eps * mu - kc**2)
        z = mu * beta0 / beta
        c, s = np.cos(beta * d), np.sin(beta * d)
        A, B, C, D = (A * c + B * 1j * s / z, A * 1j * z * s + B * c,
                      C * c + D * 1j * s / z, C * 1j * z * s + D * c)
    den = A + B + C + D
    return (A + B - C - D) / den, 2.0 / den
