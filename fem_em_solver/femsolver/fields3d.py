"""3-D views of a waveguide solution: where the sample absorbs, and how the power flows through it.

For the solutions kept for the field maps (TE10 of 1 V/m peak incident from port 1) this samples:
  surface   the sample's own triangles placed in the guide (periodic cells tiled), each with the
            absorbed power density just inside the material next to it (the larger of the two sides);
  volume    the absorbed power density on a regular grid over the sample (clipping-plane cut faces,
            and the share of the power absorbed above a level);
  vectors   E (complex, for the time animation Re(E e^{jwt})) and the time-average Poynting vector
            S = 1/2 Re(E x H*) on a coarser grid through the sample and the air next to it;
  lines     power-flow lines: S followed from seeds in front of the sample (port 1 side);
  profiles  absorbed power against depth (z) and per unit-cell layer, and against the distance from
            the nearest material surface.
Plane-wave (Floquet) runs use the same views on one unit cell, normalized to the plane wave, and
Tiling repeats them over a panel of cells: under a plane wave every cell of the infinite array absorbs
alike, and E only gains the Bloch phase from cell to cell.
  fields    for publication renders, in absolute units for P_REF_W (1 W) of incident power: the power-loss
            density (W/m^3), |E| (V/m) and |H| (A/m, peak) on every surface triangle, and the same three on
            two cut planes through the middle of the sample (x = a/2 and y = b/2, from the air in front
            to the back of the sample).
Units: densities are fractions of the incident power absorbed per mm^3; S is relative to the mean
incident power density P_inc / (a b); E is relative to the incident peak field. Coordinates are in
mm with z = 0 on the sample's front face (as the interface's 3-D view draws the guide).

Density is the element average of the exact element integral (fields.absorbed_per_element), so it
is the same quantity that sums to 1 - |S11|^2 - |S21|^2. Where lattice walls are thinner than the
elements (sub-cell averaging) or a lattice is homogenized (conforming model), the walls are not
resolved and the surface colours show the averaged field (meta "resolved").
"""
import numpy as np

from .elements import _PAIRS, tables, tet_gradients
from .fields import MU0, _tensor, field_at, incident_power

SURFACE_BUDGET = 300_000        # triangles of the sample surface, all tiles together
TILE_MIN = 800                  # triangles per periodic tile at least (else a quarter of the tiles is shown)
VOLUME_BUDGET = 250_000         # points of the absorption grid
VECTOR_BUDGET = 4_500           # points of the arrow grid
CHUNK = 150_000                 # points per locator call (memory: CHUNK x 24 candidates)
PLANE_N = 300                   # points along the longer side of a cut plane
PLANE_MAX = 120_000             # points per cut plane at most
EH_CHUNK = 50_000               # points per field evaluation (memory: chunk x basis x 6)
P_REF_W = 1.0                   # incident power the absolute fields are scaled to (time average, W)


# ------------------------------------------------------------------ geometry
def _lod(tri, max_triangles):
    """(vertices, faces) of triangles (n, 3, 3), simplified by vertex clustering to the budget."""
    v = tri.reshape(-1, 3)
    lo = v.min(0)
    span = v.max(0) - lo
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum()
    g = np.sqrt(2.2 * area / max_triangles) if len(tri) > max_triangles else max(span.max(), 1e-12) * 1e-6
    v = v - lo
    for _ in range(40):
        q = np.floor(v / g).astype(np.int64)
        n = q.max(0) + 1
        _, inv, counts = np.unique((q[:, 0] * n[1] + q[:, 1]) * n[2] + q[:, 2], return_inverse=True, return_counts=True)
        inv = inv.ravel()
        pos = np.stack([np.bincount(inv, v[:, k]) for k in range(3)], axis=1) / counts[:, None]
        f = inv.reshape(-1, 3)
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
        fs = np.sort(f, axis=1)
        m = len(counts)
        _, first = np.unique((fs[:, 0] * m + fs[:, 1]) * m + fs[:, 2], return_index=True)
        f = f[np.sort(first)]
        if len(f) <= max_triangles:
            break
        g *= 1.15
    return pos + lo, f[:max_triangles]


def sample_surface(stack, a, b, budget=SURFACE_BUDGET):
    """(vertices (m), faces, part index per face, note): the stack's surfaces as the solver placed them."""
    verts, faces, part_of, notes = [], [], [], []
    n_items = len(stack.items)
    budget = budget / max(n_items, 1)
    base = 0
    for k, it in enumerate(stack.items):
        part = it["part"]
        if it["obj"]:
            tri = np.concatenate([np.asarray(t, float) for t in it["tris"]])
            V, F = _lod(tri, int(budget))
            tiles = [np.zeros(3)]
        else:
            lo, _ = part.bounds()
            cell = it["cell"]
            tri = np.concatenate([np.asarray(t, float) for t, _ in part.bodies]) - lo
            # the lattice starts at its origin (a cell corner on the walls, or shifted to centre a cell in the guide);
            # the cells cut by the walls are clipped below
            o = [v - c if v > 1e-12 else 0.0 for v, c in zip(it.get("origin", (0.0, 0.0)), cell[:2])]
            nx, ny, nz = int(np.ceil((a - o[0]) / cell[0] - 1e-6)), int(np.ceil((b - o[1]) / cell[1] - 1e-6)), int(part.cells_thick)
            tiles = [np.array([o[0] + ix * cell[0], o[1] + iy * cell[1], it["z0"] + iz * cell[2]])
                     for ix in range(nx) for iy in range(ny) for iz in range(nz)]
            if len(tiles) * TILE_MIN > budget:          # too many cells to draw well: a quarter (the TE10 field
                tiles = [t for t in tiles if t[0] + cell[0] / 2 <= a / 2 + 1e-12 and t[1] + cell[1] / 2 <= b / 2 + 1e-12]
                notes.append(f"part {k + 1}: the cells with x < a/2 and y < b/2 are shown (a quarter of the guide)")
                if len(tiles) * TILE_MIN > 4 * budget:   # still a great many: the front layers only
                    zs = sorted({round(t[2], 12) for t in tiles})
                    keep = zs[:max(1, int(4 * budget / TILE_MIN / max(len(tiles) / len(zs), 1)))]
                    tiles = [t for t in tiles if round(t[2], 12) in keep]
                    notes.append(f"part {k + 1}: only the first {len(keep)} cell layer(s) are shown")
            V, F = _lod(tri, int(max(budget / len(tiles), 200)))
        for t in tiles:
            P = V + t
            c = P[F].mean(axis=1)
            gx, gy = (0.0, 0.0) if it["obj"] else (float(v) * 1e-3 for v in getattr(stack.s, "side_gap_mm", (0.0, 0.0)))
            ok = (c[:, 0] >= gx) & (c[:, 0] <= a - gx) & (c[:, 1] >= gy) & (c[:, 1] <= b - gy)   # cells past the walls / gaps
            verts.append(P)
            faces.append(F[ok] + base)
            part_of.append(np.full(int(ok.sum()), k, np.uint8))
            base += len(P)
    return np.concatenate(verts), np.concatenate(faces), np.concatenate(part_of), notes


# ------------------------------------------------------------------ fields at points
def _locate(loc, pts):
    tet = np.empty(len(pts), np.int64)
    lam = np.empty((len(pts), 4))
    for s in range(0, len(pts), CHUNK):
        tet[s:s + CHUNK], lam[s:s + CHUNK] = loc.find(pts[s:s + CHUNK])
    return tet, lam


def curl_at(space, x, tet, lam):
    """curl E (n, 3) at points (straight-tet basis; curved tets are approximated by their chords)."""
    if hasattr(space, "curl_at"):                        # bricks / prisms (structured.CellSpace)
        return space.curl_at(x, np.asarray(tet), lam)
    grads, _ = tet_gradients(space.mesh.nodes, space.mesh.tets[tet])
    q, m = np.array(_PAIRS).T
    X = np.cross(grads[:, q], grads[:, m])                                      # (n, 6, 3)
    C = tables(space.order, 4).curl_values(lam)                                 # (n, nb, 6)
    return np.einsum("pi,pir,prk->pk", x[space.tet_dofs[tet]], C, X)


def eh_at(space, x, f, mu, tet, lam):
    """(E, H) at located points (tet >= 0). H = (j / w mu0) mu^-1 curl E (time convention e^{+jwt})."""
    E = field_at(space, x, tet, lam)
    cE = curl_at(space, x, tet, lam)
    w = 2 * np.pi * f
    if mu is None:
        nuc = cE
    else:
        nu = np.linalg.inv(np.asarray(_tensor(mu, len(space.mesh.tets))[tet]))
        nuc = np.einsum("pij,pj->pi", nu, cE)
    return E, 1j / (w * MU0) * nuc


def _poynting(E, H):
    return 0.5 * np.cross(E, H.conj()).real


def eh_mag(space, x, f, mu, tet, lam):
    """(|E|, |H|) (peak, sqrt(sum |E_i|^2)) at points; NaN where tet < 0. In chunks (the curl tables are large)."""
    n = len(tet)
    Em, Hm = np.full(n, np.nan), np.full(n, np.nan)
    for s in range(0, n, EH_CHUNK):
        t, l = tet[s:s + EH_CHUNK], lam[s:s + EH_CHUNK]
        ok = t >= 0
        if ok.any():
            e, h = eh_at(space, x, f, mu, t[ok], l[ok])
            idx = np.flatnonzero(ok) + s
            Em[idx] = np.sqrt((np.abs(e) ** 2).sum(axis=1))
            Hm[idx] = np.sqrt((np.abs(h) ** 2).sum(axis=1))
    return Em, Hm


FIELD_KEYS = ("loss_W", "E_mag", "H_mag")
PLANE_KEYS = ("loss", "E", "H")


def field_blobs(k, r):
    """Blobs of solution k for fields3d.bin: the views and, when present, the absolute fields."""
    out = [(f"{k}_surface", r["surface"]), (f"{k}_volume", r["volume"]), (f"{k}_E_re", r["E_re"]),
           (f"{k}_E_im", r["E_im"]), (f"{k}_S", r["S"]), (f"{k}_lines", r["lines"]["points"]),
           (f"{k}_lines_mag", r["lines"]["mag"])]
    if "loss_W" in r:
        out += [(f"{k}_{q}", r[q]) for q in FIELD_KEYS]
        out += [(f"{k}_p{ax}_{q}", r["planes"][ax][q]) for ax in ("x", "y") for q in PLANE_KEYS]
    return out


def at_meta(r):
    """The JSON part of a solution's views (the arrays go to fields3d.bin)."""
    skip = {"surface", "volume", "E_re", "E_im", "S", "lines", "planes", *FIELD_KEYS}
    out = {k: v for k, v in r.items() if k not in skip} | {"lines_n": r["lines"]["n"]}
    if "loss_W" in r:                                   # colour-bar ranges: max and 99th percentile
        rng = {}
        for q, arr in (("loss", r["loss_W"]), ("E", r["E_mag"]), ("H", r["H_mag"])):
            v = np.asarray(arr, float)
            v = v[np.isfinite(v)]
            rng[q] = [float(v.max()) if len(v) else 0.0, float(np.percentile(v, 99)) if len(v) else 0.0]
        out["field_range"] = rng
    return out


# ------------------------------------------------------------------ the views
class Views:
    """Locations computed once per mesh; `at(f, x, density, mu)` samples one solution."""

    def __init__(self, space, loc, stack, a, b, z1, z2, z_end, budgets=(SURFACE_BUDGET, VOLUME_BUDGET, VECTOR_BUDGET),
                 seeds=(9, 4)):
        self.space, self.loc, self.a, self.b, self.z1, self.z2 = space, loc, a, b, z1, z2
        self.seeds = seeds
        mesh = space.mesh
        h = float(stack.h)
        self.h = h
        from .structured import element_volumes
        self.vol = element_volumes(mesh)
        self.cent = mesh.centroids
        # surface: points just inside either side of each face, at two depths
        V, F, part_of, self.notes = sample_surface(stack, a, b, budgets[0])
        self.V, self.F, self.part_of = V, F, part_of
        P = V[F]
        c = P.mean(axis=1)
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
        offs = [s * d * h for d in (0.06, 0.3) for s in (1, -1)]
        pts = np.concatenate([c + o * n for o in offs])
        pts[:, 0] = np.clip(pts[:, 0], 1e-9, a - 1e-9)
        pts[:, 1] = np.clip(pts[:, 1], 1e-9, b - 1e-9)
        s_tet, s_lam = _locate(loc, pts)
        self.s_tet = s_tet.reshape(len(offs), len(F))
        self.s_near = (s_tet[:2 * len(F)], s_lam[:2 * len(F)])       # just outside and inside each face (|E|, |H|)
        # absorption grid over the sample (cell centres)
        t = z2 - z1
        g = max(h / 2, (a * b * t / budgets[1]) ** (1 / 3))
        self.gn = [max(int(round(L / g)), 2) for L in (a, b, t)]
        ax = [(np.arange(n_) + 0.5) * L / n_ for n_, L in zip(self.gn, (a, b, t))]
        ax[2] = ax[2] + z1
        G = np.stack(np.meshgrid(*ax, indexing="ij"), axis=-1).reshape(-1, 3)
        self.g_tet = _locate(loc, G)[0]
        self.g_axes = ax
        # arrow grid: sample and the air next to it
        pad = min(max(0.35 * t, 2 * h), 3e-3)
        za, zb = max(z1 - pad, 1e-6), min(z2 + pad, z_end - 1e-6)
        gv = max((a * b * (zb - za) / budgets[2]) ** (1 / 3), h / 2)
        self.vn = [max(int(round(L / gv)), 2) for L in (a, b, zb - za)]
        vax = [(np.arange(n_) + 0.5) * L / n_ for n_, L in zip(self.vn, (a, b, zb - za))]
        vax[2] = vax[2] + za
        Gv = np.stack(np.meshgrid(*vax, indexing="ij"), axis=-1).reshape(-1, 3)
        self.v_pts = Gv
        self.v_loc = _locate(loc, Gv)
        self.v_axes = vax
        self.box = (za, zb)
        self.step = gv / 3
        # cut planes through the middle: x = a/2 (y-z) and y = b/2 (x-z), over the arrow box in z
        self.planes = {}
        for ax, (L, at) in {"x": (b, a / 2), "y": (a, b / 2)}.items():
            gp = max(L, zb - za) / PLANE_N
            nu, nz = max(int(round(L / gp)), 4), max(int(round((zb - za) / gp)), 4)
            if nu * nz > PLANE_MAX:
                s_ = np.sqrt(nu * nz / PLANE_MAX)
                nu, nz = max(int(nu / s_), 4), max(int(nz / s_), 4)
            u = (np.arange(nu) + 0.5) * L / nu
            zz = za + (np.arange(nz) + 0.5) * (zb - za) / nz
            U, Z = np.meshgrid(u, zz, indexing="ij")
            P = np.column_stack([np.full(U.size, at), U.ravel(), Z.ravel()] if ax == "x" else [U.ravel(), np.full(U.size, at), Z.ravel()])
            self.planes[ax] = {"n": (nu, nz), "u": u, "z": zz, "at": at, "loc": _locate(loc, P)}
        # depth and distance from a material surface: element pairs sharing a face
        tf = mesh.tet_faces.ravel()
        order = np.argsort(tf, kind="stable")
        tfs = tf[order]
        same = np.flatnonzero(tfs[1:] == tfs[:-1])
        owner = np.repeat(np.arange(len(mesh.tets)), mesh.tet_faces.shape[1])[order]
        self.pairs = np.column_stack([owner[same], owner[same + 1]])

    # -------------------------------------------------------------- one solution
    def at(self, f, x, density, mu, mixed=None, s_inc=None):
        """Views of one solution. density: absorbed fraction of P_inc per m^3 per element.
        s_inc: incident power density (W/m^2) that S is relative to (default: the TE10 wave of the guide)."""
        a, b = self.a, self.b
        if s_inc is None:
            s_inc = incident_power(f, a, b) / (a * b)
        to_mm3 = 1e-9
        dens = np.concatenate([density, [0.0]])                       # index -1 (not located) -> 0
        surf = dens[self.s_tet].max(axis=0) * to_mm3
        vol = dens[self.g_tet] * to_mm3
        tet, lam = self.v_loc
        ok = tet >= 0
        E = np.zeros((len(tet), 3), complex)
        S = np.zeros((len(tet), 3))
        if ok.any():
            e, hh = eh_at(self.space, x, f, mu, tet[ok], lam[ok])
            E[ok], S[ok] = e, _poynting(e, hh) / s_inc
        if hasattr(self.loc, "reflect"):         # points found at their mirror image (symmetric mesh): reflect the vectors
            self.loc.reflect(self.v_pts, E, S)
        lines = self._lines(f, x, mu, s_inc)
        prof = self._profiles(density, mixed)
        out = {"surface": surf.astype(np.float32), "volume": vol.astype(np.float32),
               "E_re": E.real.astype(np.float32), "E_im": E.imag.astype(np.float32), "S": S.astype(np.float32),
               "lines": lines, "profiles": prof,
               "S_net": float(np.mean(S[ok, 2])) if ok.any() else None}
        out.update(self._absolute(f, x, mu, dens, s_inc * a * b))
        return out

    def _absolute(self, f, x, mu, dens, p_inc):
        """Loss density (W/m^3), |E| (V/m), |H| (A/m) for P_REF_W incident: on the surface triangles (the
        loss on the lossy side, the fields averaged over the two sides) and on the two cut planes."""
        sc = np.sqrt(P_REF_W / p_inc)                                   # the solution is for p_inc (W) incident
        nF = len(self.F)
        Em, Hm = eh_mag(self.space, x, f, mu, *self.s_near)
        def side_mean(v):                                              # NaN on a side outside the mesh
            v = v.reshape(2, nF)
            n = np.isfinite(v).sum(axis=0)
            return np.where(n > 0, np.nansum(v, axis=0) / np.maximum(n, 1), 0.0)
        E_s, H_s = side_mean(Em) * sc, side_mean(Hm) * sc
        out = {"loss_W": (dens[self.s_tet].max(axis=0) * P_REF_W).astype(np.float32),
               "E_mag": np.nan_to_num(E_s).astype(np.float32), "H_mag": np.nan_to_num(H_s).astype(np.float32),
               "P_inc_W": P_REF_W, "planes": {}}
        for ax, pl in self.planes.items():
            tet, lam = pl["loc"]
            e, h = eh_mag(self.space, x, f, mu, tet, lam)
            loss = np.where(tet >= 0, dens[tet] * P_REF_W, np.nan)
            out["planes"][ax] = {"loss": loss.astype(np.float32), "E": (e * sc).astype(np.float32), "H": (h * sc).astype(np.float32)}
        return out

    def _field(self, f, x, mu, pts, s_inc):
        tet, lam = self.loc.find(pts)
        S = np.full((len(pts), 3), np.nan)
        ok = tet >= 0
        if ok.any():
            e, hh = eh_at(self.space, x, f, mu, tet[ok], lam[ok])
            S[ok] = _poynting(e, hh) / s_inc
        if hasattr(self.loc, "reflect"):
            self.loc.reflect(pts, None, S)
        return S

    def _lines(self, f, x, mu, s_inc):
        """Power-flow lines from a grid of seeds at the front of the arrow box, by midpoint steps along S."""
        a, b = self.a, self.b
        nx, ny = self.seeds
        za, zb = self.box
        xs, ys = (np.arange(nx) + 0.5) * a / nx, (np.arange(ny) + 0.5) * b / ny
        p = np.array([[xx, yy, za + 0.02 * (zb - za)] for xx in xs for yy in ys])
        n = len(p)
        paths = [[q.copy()] for q in p]
        mags = [[] for _ in range(n)]
        alive = np.ones(n, bool)
        S0 = self._field(f, x, mu, p, s_inc)
        m0 = np.linalg.norm(S0, axis=1)
        for k in range(n):
            mags[k].append(float(m0[k]) if np.isfinite(m0[k]) else 0.0)
        alive &= np.isfinite(m0) & (m0 > 1e-6)
        ds = self.step
        steps = int(3 * ((zb - za) + a) / ds)
        for _ in range(steps):
            idx = np.flatnonzero(alive)
            if not len(idx):
                break
            q = p[idx]
            S1 = self._field(f, x, mu, q, s_inc)
            ok1 = np.isfinite(S1).all(axis=1)
            S1[~ok1] = 0.0
            d1 = S1 / np.maximum(np.linalg.norm(S1, axis=1, keepdims=True), 1e-300)
            mid = q + 0.5 * ds * d1
            S2 = self._field(f, x, mu, mid, s_inc)
            ok2 = np.isfinite(S2).all(axis=1)
            S2[~ok2] = 0.0
            m2 = np.linalg.norm(S2, axis=1)
            d2 = S2 / np.maximum(m2[:, None], 1e-300)
            new = q + ds * d2
            inside = ((new[:, 0] > 0) & (new[:, 0] < a) & (new[:, 1] > 0) & (new[:, 1] < b)
                      & (new[:, 2] > za) & (new[:, 2] < zb))
            good = ok1 & ok2 & (m2 > 0) & inside
            for j, i in enumerate(idx):
                if good[j]:
                    paths[i].append(new[j].copy())
                    mags[i].append(float(m2[j]))
                    if m2[j] < 0.03 * m0[i]:                    # its power is gone: absorbed (or reflected away)
                        alive[i] = False
                else:
                    alive[i] = False
            p[idx] = np.where(good[:, None], new, q)
        keep = [i for i in range(n) if len(paths[i]) > 2]
        shift = np.array([0.0, 0.0, self.z1])                         # mm, z = 0 on the sample front
        return {"n": [len(paths[i]) for i in keep],
                "points": (np.concatenate([np.array(paths[i]) for i in keep]) - shift).astype(np.float32) * 1e3 if keep else np.zeros((0, 3), np.float32),
                "mag": np.concatenate([np.array(mags[i]) for i in keep]).astype(np.float32) if keep else np.zeros(0, np.float32)}

    def _profiles(self, density, mixed):
        """Absorbed fraction of P_inc per depth bin, per unit-cell layer, and per distance from a surface."""
        z1, z2 = self.z1, self.z2
        # fraction of P_inc per element (a symmetric mesh, fields.FoldedLocator: each element stands for its images too)
        P = density * self.vol * getattr(self.loc, "copies", 1)
        cz = self.cent[:, 2]
        t = z2 - z1
        nb = int(np.clip(round(t / (self.h / 2)), 12, 120))
        edges = np.linspace(z1, z2, nb + 1)
        depth = np.histogram(cz, edges, weights=P)[0]
        lossy = density > 0
        # a lossy element touches a surface if it shares a face with a lossless one, or mixes materials
        surf = np.zeros(len(P), bool)
        i, j = self.pairs[:, 0], self.pairs[:, 1]
        diff = lossy[i] != lossy[j]
        surf[i[diff & lossy[i]]] = True
        surf[j[diff & lossy[j]]] = True
        if mixed is not None:
            surf |= lossy & mixed
        dist = None
        if surf.any() and lossy.any():
            from scipy.spatial import cKDTree
            d, _ = cKDTree(self.cent[surf]).query(self.cent[lossy])
            w = max(self.h / 2, 1e-6)
            nd = int(np.clip(np.ceil(d.max() / w) + 1, 2, 60))
            de = np.arange(nd + 1) * w
            dist = {"edges_mm": (de * 1e3).tolist(), "fraction": np.histogram(np.minimum(d, de[-1] - 1e-12), de, weights=P[lossy])[0].tolist(),
                    "mixed": float(P[lossy & (mixed if mixed is not None else np.zeros(len(P), bool))].sum() / max(P.sum(), 1e-300))}
        return {"depth": {"edges_mm": ((edges - z1) * 1e3).tolist(), "fraction": depth.tolist()}, "distance": dist}

    # -------------------------------------------------------------- packaging
    def meta(self, stack, resolved):
        z1 = self.z1
        return {"surface": {"vertices": int(len(self.V)), "faces": int(len(self.F)), "notes": self.notes},
                "volume": {"n": self.gn, "axes_mm": [((ax - (z1 if k == 2 else 0)) * 1e3).tolist() for k, ax in enumerate(self.g_axes)]},
                "vectors": {"n": self.vn, "axes_mm": [((ax - (z1 if k == 2 else 0)) * 1e3).tolist() for k, ax in enumerate(self.v_axes)]},
                "box_mm": [0.0, self.a * 1e3, 0.0, self.b * 1e3, (self.box[0] - z1) * 1e3, (self.box[1] - z1) * 1e3],
                "thickness_mm": (self.z2 - z1) * 1e3, "h_mm": self.h * 1e3, "resolved": resolved,
                "parts": [{"name": it["part"].name or f"part {k + 1}", "z0_mm": (it["z0"] - z1) * 1e3, "z1_mm": (it["z1"] - z1) * 1e3,
                           "cell_z_mm": None if it["obj"] else float(it["cell"][2] * 1e3), "object": bool(it["obj"])}
                          for k, it in enumerate(stack.items)],
                "fields": {"P_ref_W": P_REF_W, "units": {"loss": "W/m³", "E": "V/m", "H": "A/m"},
                           "planes": {ax: {"n": list(pl["n"]), "at_mm": pl["at"] * 1e3, "u_mm": (pl["u"] * 1e3).tolist(),
                                           "z_mm": ((pl["z"] - z1) * 1e3).tolist()} for ax, pl in self.planes.items()}}}

    def geometry_blobs(self):
        z1 = self.z1
        V = self.V.copy()
        V[:, 2] -= z1
        return [("surface_vertices", (V * 1e3).astype(np.float32)), ("surface_faces", self.F.astype(np.uint32)),
                ("surface_part", self.part_of.astype(np.uint8))]


def pack(blobs):
    """(bytes, index): float32 / uint32 / uint8 arrays laid end to end, 4-byte aligned; index[name] =
    {offset, dtype, shape}."""
    out, index, at = [], {}, 0
    for name, arr in blobs:
        arr = np.ascontiguousarray(arr)
        raw = arr.tobytes()
        index[name] = {"offset": at, "dtype": str(arr.dtype), "shape": list(arr.shape)}
        pad = (-len(raw)) % 4
        out.append(raw + b"\0" * pad)
        at += len(raw) + pad
    return b"".join(out), index


# ------------------------------------------------------------------ plane wave: the unit cell over a panel
class Tiling:
    """The views of one unit cell repeated over nx x ny cells. Densities and the time-average S are periodic
    under any plane wave; E gains exp(-j kt . shift) per cell (kt: the incident transverse wavevector, 1/m)."""

    def __init__(self, views, nx, ny, kt=(0.0, 0.0)):
        self.v, self.nx, self.ny, self.kt = views, int(nx), int(ny), kt
        self.n = self.nx * self.ny
        self.offsets = [(ix * views.a, iy * views.b) for ix in range(self.nx) for iy in range(self.ny)]

    def _grid(self, arr, n):
        """A field on a (x, y, z) grid of the cell (C order, ij), repeated over the cells."""
        tail = arr.shape[1:]
        g = arr.reshape(*n, *tail)
        return np.tile(g, (self.nx, self.ny, 1) + (1,) * len(tail)).reshape(-1, *tail)

    def _axes(self, axes, a, b):
        return [np.concatenate([ax + k * L for k in range(m)]) if i < 2 else ax
                for i, (ax, L, m) in enumerate(zip(axes, (a, b, 0), (self.nx, self.ny, 1)))]

    def at(self, r):
        v = self.v
        out = dict(r)
        out["surface"] = np.tile(r["surface"], self.n)
        out["volume"] = self._grid(r["volume"], v.gn)
        E = self._grid(r["E_re"] + 1j * r["E_im"], v.vn).reshape(self.nx, v.vn[0], self.ny, v.vn[1], v.vn[2], 3)
        ph = np.exp(-1j * (self.kt[0] * np.arange(self.nx) * v.a))[:, None, None, None, None, None] \
            * np.exp(-1j * (self.kt[1] * np.arange(self.ny) * v.b))[None, None, :, None, None, None]
        E = (E * ph).reshape(-1, 3)
        out["E_re"], out["E_im"] = E.real.astype(np.float32), E.imag.astype(np.float32)
        out["S"] = self._grid(r["S"], v.vn)
        ln = r["lines"]
        shifts = np.array([[ox * 1e3, oy * 1e3, 0.0] for ox, oy in self.offsets], np.float32)
        out["lines"] = {"n": list(ln["n"]) * self.n,
                        "points": (ln["points"][None] + shifts[:, None]).reshape(-1, 3).astype(np.float32) if len(ln["points"]) else ln["points"],
                        "mag": np.tile(ln["mag"], self.n)}
        if "loss_W" in r:                                  # magnitudes are periodic (the Bloch phase drops out)
            for q in FIELD_KEYS:
                out[q] = np.tile(r[q], self.n)             # the cut planes stay one cell wide (meta "reps")
        return out

    def meta(self, stack, resolved):
        v = self.v
        m = v.meta(stack, resolved)
        A, B = v.a * self.nx, v.b * self.ny
        z1 = v.z1
        m["surface"]["faces"] *= self.n
        m["surface"]["vertices"] *= self.n
        m["volume"]["n"] = [v.gn[0] * self.nx, v.gn[1] * self.ny, v.gn[2]]
        m["volume"]["axes_mm"] = [((ax - (z1 if k == 2 else 0)) * 1e3).tolist() for k, ax in enumerate(self._axes(v.g_axes, v.a, v.b))]
        m["vectors"]["n"] = [v.vn[0] * self.nx, v.vn[1] * self.ny, v.vn[2]]
        m["vectors"]["axes_mm"] = [((ax - (z1 if k == 2 else 0)) * 1e3).tolist() for k, ax in enumerate(self._axes(v.v_axes, v.a, v.b))]
        m["box_mm"][1], m["box_mm"][3] = A * 1e3, B * 1e3
        m["tiles"] = [self.nx, self.ny]
        m["cell_mm"] = [v.a * 1e3, v.b * 1e3]
        for ax, reps, L in (("x", self.ny, v.b), ("y", self.nx, v.a)):   # x = a/2 runs along y, y = b/2 along x
            m["fields"]["planes"][ax].update(reps=reps, period_mm=L * 1e3)    # one cell stored, drawn reps times
        return m

    def geometry_blobs(self):
        v = self.v
        V = v.V.copy()
        V[:, 2] -= v.z1
        Vs = np.concatenate([V + np.array([ox, oy, 0.0]) for ox, oy in self.offsets])
        Fs = np.concatenate([v.F + k * len(V) for k in range(self.n)])
        return [("surface_vertices", (Vs * 1e3).astype(np.float32)), ("surface_faces", Fs.astype(np.uint32)),
                ("surface_part", np.tile(v.part_of, self.n).astype(np.uint8))]


def write(volume, out_dir):
    """fields3d.bin and fields3d.json in out_dir from {"meta", "blobs"}; returns their paths."""
    import json
    import os
    raw, index = pack(volume["blobs"])
    paths = {"fields3d.bin": os.path.join(out_dir, "fields3d.bin"), "fields3d.json": os.path.join(out_dir, "fields3d.json")}
    with open(paths["fields3d.bin"], "wb") as fh:
        fh.write(raw)
    with open(paths["fields3d.json"], "w") as fh:
        json.dump({**volume["meta"], "index": index, "bytes": len(raw)}, fh)
    return paths
