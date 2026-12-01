"""Fields and absorbed power of a waveguide solution.

For one FEM solution (TE10 of unit amplitude incident from port 1) this gives:
  - |E| on three cut planes through the sample (E-plane xz at y = b/2, H-plane yz at x = a/2,
    and the xy cross-section at the middle of the sample), relative to the incident peak;
  - the absorbed power density q = (w eps0 / 2) E^H eps'' E  (+ the magnetic part), per watt
    incident, on the same planes;
  - the absorbed power integrated exactly over every element (element mass matrices with the
    loss tensors), split by part and by material, as fractions of the incident power. Their
    sum is the absorptance A = 1 - |S11|^2 - |S21|^2 (a check of the whole solution).

Loss tensors: electric -Im(eps) (eps = eps' - j eps''); magnetic Im(nu) with nu = mu^-1, since
H = (j / w mu0) nu curl E gives (w mu0 / 2) H^H mu'' H = (1 / 2 w mu0) curl E^H Im(nu) curl E.
"""
import numpy as np
from scipy.spatial import cKDTree

from .constants import C0
from .elements import curved_values, element_matrices

EPS0 = 8.8541878128e-12
MU0 = 4e-7 * np.pi


def _tensor(v, n):
    """Per-element 3x3 tensors from a scalar, per-element scalars or tensors."""
    v = np.asarray(v, complex)
    if v.ndim == 0:
        return np.broadcast_to(v * np.eye(3), (n, 3, 3))
    if v.ndim == 1:
        return v[:, None, None] * np.eye(3)
    return v


def incident_power(f, a, b):
    """Time-average power (W) of a TE10 wave with transverse field sin(pi x / a) y-hat (1 V/m peak)."""
    k0 = 2 * np.pi * f / C0
    beta = np.sqrt(k0**2 - (np.pi / a)**2 + 0j).real
    z_te = 2 * np.pi * f * MU0 / beta
    return a * b / 4 / z_te


def absorbed_per_element(space, x, f, eps, mu=None, chunk=20000):
    """(electric, magnetic) absorbed power (W) in each element for the DOF vector x."""
    mesh = space.mesh
    nt = len(mesh.tets)
    w = 2 * np.pi * f
    e_t = _tensor(eps, nt)
    m_t = None if mu is None else _tensor(mu, nt)
    pe, pm = np.zeros(nt), np.zeros(nt)
    lossy_e = np.abs(e_t.imag).reshape(nt, -1).max(axis=1) > 0
    lossy_m = np.zeros(nt, bool) if m_t is None else np.abs(m_t.imag).reshape(nt, -1).max(axis=1) > 0
    idx = np.flatnonzero(lossy_e | lossy_m)
    for start in range(0, len(idx), chunk):
        sel = idx[start:start + chunk]
        xl = x[space.tet_dofs[sel]]
        loss_e = -np.asarray(e_t[sel]).imag
        nu = None
        if m_t is not None:
            nu = np.linalg.inv(np.asarray(m_t[sel])).imag
        if hasattr(space, "element_matrices"):           # bricks / prisms (structured.CellSpace)
            S, T = space.element_matrices(sel, eps=loss_e, nu=nu)
        else:
            S, T = element_matrices(mesh, sel, space.order, eps=loss_e, nu=nu)
        pe[sel] = 0.5 * w * EPS0 * np.einsum("ti,tij,tj->t", xl.conj(), T, xl).real
        if nu is not None:
            pm[sel] = np.einsum("ti,tij,tj->t", xl.conj(), S, xl).real / (2 * w * MU0)
    return pe, pm


class Locator:
    """Element and barycentric coordinates of arbitrary points (nearest-centroid candidates)."""

    def __init__(self, mesh, k=24):
        self.mesh = mesh
        self.tree = cKDTree(mesh.centroids)
        self.k = min(k, len(mesh.tets))
        P = mesh.nodes[mesh.tets]                                     # (nt, 4, 3)
        self.T = np.linalg.inv(np.transpose(P[:, 1:] - P[:, :1], (0, 2, 1)))
        self.p0 = P[:, 0]

    def find(self, pts):
        _, cand = self.tree.query(pts, self.k)
        cand = np.atleast_2d(cand)
        tet = np.full(len(pts), -1)
        lam = np.zeros((len(pts), 4))
        best = np.full(len(pts), -np.inf)
        for c in range(cand.shape[1]):
            t = cand[:, c]
            l123 = np.einsum("pij,pj->pi", self.T[t], pts - self.p0[t])
            l = np.column_stack([1 - l123.sum(1), l123])
            worst = l.min(axis=1)
            better = worst > best
            tet[better], lam[better], best[better] = t[better], l[better], worst[better]
        tet[best < -1e-6] = -1
        return tet, np.clip(lam, 0, 1)


class FoldedLocator:
    """Locator of a mesh that is part of a mirror-symmetric problem: x <= x_plane and / or y <= y_plane (a half or
    quarter waveguide, a half unit cell). A point beyond a plane is found at its mirror image, so field magnitudes
    and the absorbed power, which have the symmetry, come out right as they are. Vectors there are reflected with
    reflect(): the Poynting vector as a true vector (its component across the plane flips); E as + (PMC plane) or
    - (PEC plane) the reflected vector. copies: how many mirror images of the mesh make the whole problem."""

    def __init__(self, base, x_plane=None, y_plane=None, x_kind="pmc", y_kind="pec"):
        self.base = base
        self.planes = {0: x_plane, 1: y_plane}
        self.kinds = {0: x_kind, 1: y_kind}
        self.copies = 2 ** sum(v is not None for v in self.planes.values())

    @property
    def y_mirror(self):                                   # (the half-cell interface floquet uses)
        return self.planes[1]

    def find(self, pts):
        p = np.array(pts, float, copy=True)
        for ax, v in self.planes.items():
            if v is not None:
                m = p[:, ax] > v
                p[m, ax] = 2 * v - p[m, ax]
        return self.base.find(p)

    def reflect(self, pts, E=None, S=None):
        """E and S (n, 3) at pts (in place): reflected where pts lie beyond a plane."""
        for ax, v in self.planes.items():
            if v is None:
                continue
            m = np.asarray(pts)[:, ax] > v
            if not m.any():
                continue
            if S is not None:
                S[m, ax] *= -1
            if E is not None:
                E[m, ax] *= -1
                if self.kinds[ax] == "pec":
                    E[m] *= -1
        return E, S


def MirrorLocator(mesh, y_mirror, k=24):
    """Half unit cell y <= y_mirror (floquet.MirrorPair); set .kinds[1] to "pec" (TE) or "pmc" (TM) per solution."""
    return FoldedLocator(Locator(mesh, k), y_plane=float(y_mirror))


def field_at(space, x, tet, lam):
    """E (n_points, 3) at points given by element and barycentric coordinates (each its own).
    In curved tets the barycentric coordinates are those of the straight tet (a plotting
    approximation of the point's position); the basis goes through the quadratic map. Bricks and prisms take their
    own local coordinates (structured.py locators)."""
    if hasattr(space, "field_at"):
        return space.field_at(x, np.asarray(tet), lam)
    N = curved_values(space.mesh, np.asarray(tet), lam, space.order)
    return np.einsum("pi,pik->pk", x[space.tet_dofs[tet]], N)


def plane_maps(space, x, f, eps, loss_density, planes, locator):
    """|E| and absorbed power density on planes: {name: (axis_u_pts, axis_v_pts, points (nu, nv, 3))}."""
    out = {}
    nt = len(space.mesh.tets)
    e_t = _tensor(eps, nt)
    w = 2 * np.pi * f
    for name, (u, v, pts) in planes.items():
        shape = pts.shape[:2]
        P = pts.reshape(-1, 3)
        tet, lam = locator.find(P)
        ok = tet >= 0
        E = np.zeros((len(P), 3), complex)
        E[ok] = field_at(space, x, tet[ok], lam[ok])
        q = np.zeros(len(P))
        le = -np.asarray(e_t[tet[ok]]).imag
        q[ok] = 0.5 * w * EPS0 * np.einsum("pi,pij,pj->p", E[ok].conj(), le, E[ok]).real + loss_density[tet[ok]]
        mag = np.linalg.norm(np.abs(E), axis=1)
        mag[~ok] = np.nan
        q[~ok] = np.nan
        out[name] = {"u_mm": (u * 1e3).tolist(), "v_mm": (v * 1e3).tolist(),
                     "E": mag.reshape(shape), "q": q.reshape(shape)}
    return out


def guide_planes(a, b, z0, z1, pad, n=150):
    """Cut planes through a sample between z0 and z1 in an a x b guide (m)."""
    za, zb = z0 - pad, z1 + pad
    L = max(a, zb - za)
    h = L / n
    xs = np.linspace(0, a, max(int(round(a / h)), 8) + 1)
    ys = np.linspace(0, b, max(int(round(b / h)), 6) + 1)
    zs = np.linspace(za, zb, max(int(round((zb - za) / h)), 8) + 1)
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    xz = np.stack([X, np.full_like(X, b / 2), Z], axis=-1)
    Y, Z2 = np.meshgrid(ys, zs, indexing="ij")
    yz = np.stack([np.full_like(Y, a / 2), Y, Z2], axis=-1)
    X2, Y2 = np.meshgrid(xs, ys, indexing="ij")
    xy = np.stack([X2, Y2, np.full_like(X2, 0.5 * (z0 + z1))], axis=-1)
    # nudge points off the outer walls so they fall inside elements
    eps = 1e-9
    for P in (xz, yz, xy):
        P[..., 0] = np.clip(P[..., 0], eps, a - eps)
        P[..., 1] = np.clip(P[..., 1], eps, b - eps)
    return {"xz": (xs, zs, xz), "yz": (ys, zs, yz), "xy": (xs, ys, xy)}


def solution_report(space, x, f, a, b, eps, mu, groups, planes=None, locator=None, density=False):
    """Absorbed power by group and the plane maps for one solution.
    groups: {name: boolean mask or weight array over elements}. Returns a dict; with density=True
    also "_density": the absorbed fraction of the incident power per m^3 in each element."""
    pinc = incident_power(f, a, b)
    pe, pm = absorbed_per_element(space, x, f, eps, mu)
    from .structured import element_volumes
    vol = element_volumes(space.mesh)
    total = (pe + pm) / pinc
    by = {k: float((w * total).sum()) for k, w in groups.items()}
    out = {"f_ghz": f / 1e9, "absorbed": float(total.sum()), "electric": float(pe.sum() / pinc),
           "magnetic": float(pm.sum() / pinc), "groups": by}
    if density:
        out["_density"] = total / np.maximum(vol, 1e-300)
    if planes is not None:
        dens_m = pm / np.maximum(vol, 1e-30)
        maps = plane_maps(space, x, f, eps, dens_m, planes, locator)
        for m in maps.values():
            m["q"] = m["q"] / pinc                                   # W/m^3 per W incident
        out["maps"] = maps
    return out
