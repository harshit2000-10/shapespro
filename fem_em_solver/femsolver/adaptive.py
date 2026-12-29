"""Adaptive mesh refinement driven by the change of the S-parameters between passes (the HFSS procedure).

One pass: solve on the current mesh at the solution frequencies, estimate the error of the field in
every tetrahedron, refine the elements with the largest error, mesh again. After pass N

    Delta S = max over frequencies, i, j of | S_ij(pass N) - S_ij(pass N-1) |

and the loop stops when Delta S is below the target in two passes in a row (the usual HFSS setting is 0.005 to 0.01), when
the maximum number of passes is reached, or when the next mesh would not fit the memory. The final
mesh is the last one solved, so the S-parameters of the whole sweep are computed on a mesh whose
Delta S was verified.

Error indicator (residual estimator for the vector wave equation curl(nu curl E) - k0^2 eps E = 0,
nu = mu^-1, Beck, Hiptmair, Hoppe and Wohlmuth 1999 and Monk 2003, ch. 8). For an element T with
longest edge h_T and faces F (h_F: longest edge of F, [.] the jump across F):

    eta_T^2 = h_T^2 || curl(nu curl E_h) - k0^2 eps E_h ||_T^2
            + 1/2 sum_F  h_F || [n x nu curl E_h] ||_F^2          tangential H is continuous
            + 1/2 sum_F  k0^2 h_F || [n . eps E_h] ||_F^2         normal D is continuous

Every term has the units of ||curl E||^2 (field^2 x length), so the sum is comparable with the energy
norm ||E||^2 = sum_T V_T (|nu| |curl E|^2 + k0^2 |eps| |E|^2). The first term is k0^2 eps E_h at
order 1 (curl E_h is constant); from order 2 up the curl of nu curl E_h is added from the vertex values.
Faces on PEC walls and ports carry no term. Elements of a periodic cell are not coupled across the
periodic faces (the estimate there is the interior residual only).

The refined elements are the given percentage of the elements with the largest indicator, like HFSS's
"maximum refinement per pass" (elements with a negligible indicator are skipped).
"""
import numpy as np
from scipy.spatial import cKDTree

from .constants import C0
from .elements import tet_gradients
from .fields import _tensor, field_at
from .fields3d import curl_at
from .mesh import TET_EDGES, TET_FACES

CHUNK = 40_000                 # elements per field evaluation (memory: CHUNK x basis functions x 6)
NOISE = 1e-3                   # an element whose indicator is below this fraction of the largest is not refined
SHRINK = 0.7                   # element size (edge) of a marked element in the next mesh, relative to now (a marked
                               # element becomes about 3: 30 % marked -> about +60 % elements per pass)
FLOOR_FACTOR = 1.3             # elements within this factor of the mesher's minimum size are not marked
CONFIRM = 2                     # passes in a row whose Delta S must be below the target. One is not proof: the change can
                                # be small by chance on coarse meshes (Schwarz P PLA cell: 0.0070, target 0.01, with a true
                                # error of 0.023; on a finer start 0.0061 was followed by 0.0119)
MIN_GROWTH = 0.03              # a pass that changed the mesh by less than this fraction cannot confirm convergence


def _at(v, f):
    return v(f) if callable(v) else v


def _eval(space, x, tets, lams):
    """(E, curl E) at the points (element tets[i], barycentric coordinates lams[i])."""
    n = len(tets)
    E, B = np.empty((n, 3), complex), np.empty((n, 3), complex)
    for s in range(0, n, CHUNK):
        sl = slice(s, s + CHUNK)
        E[sl] = field_at(space, x, tets[sl], lams[sl])
        B[sl] = curl_at(space, x, tets[sl], lams[sl])
    return E, B


def edge_lengths(mesh):
    """(n_tets, 6) edge lengths."""
    P = mesh.nodes[mesh.tets]
    return np.linalg.norm(P[:, TET_EDGES[:, 0]] - P[:, TET_EDGES[:, 1]], axis=2)


def residual_estimate(space, x, f, eps, mu=None):
    """(eta2, norm2): squared error indicator per element (n_tets,) and the squared energy norm of the
    solution, for the DOF vector x at frequency f (Hz). eps, mu: scalars, per-element arrays or tensors,
    or callables f -> those (dispersive). eta2 / norm2 summed over the elements is the squared relative
    error indicator."""
    mesh = space.mesh
    nt = len(mesh.tets)
    k0 = 2 * np.pi * f / C0
    eps_t = np.asarray(_tensor(_at(eps, f), nt))
    nu_t = np.broadcast_to(np.eye(3), (nt, 3, 3)) if mu is None else np.linalg.inv(np.asarray(_tensor(_at(mu, f), nt)))
    grads, vol = tet_gradients(mesh.nodes, mesh.tets)
    h = edge_lengths(mesh).max(axis=1)

    # interior residual at the centroids
    tets = np.arange(nt)
    E0, B0 = _eval(space, x, tets, np.full((nt, 4), 0.25))
    R = k0**2 * np.einsum("tij,tj->ti", eps_t, E0)
    if space.order >= 2:                                   # curl(nu curl E_h) from the vertex values (exact at order 2)
        # sampled at (0.7, 0.1, 0.1, 0.1) towards each vertex, not at the vertex itself: the mapping of a curved
        # element can be singular exactly at a corner. A linear function's vertex values follow from these four
        # samples: sample_v = 0.6 vertex_v + 0.1 sum(vertex), so vertex_v = (sample_v - 0.1 sum(sample)) / 0.6
        C = np.empty((nt, 4, 3), complex)
        for v in range(4):
            lam = np.full((nt, 4), 0.1)
            lam[:, v] = 0.7
            C[:, v] = np.einsum("tij,tj->ti", nu_t, _eval(space, x, tets, lam)[1])
        C = (C - 0.1 * C.sum(axis=1, keepdims=True)) / 0.6
        G = np.einsum("tvk,tvj->tjk", C, grads)            # G[t, j, k] = d_j (nu curl E)_k
        R = R - np.stack([G[:, 1, 2] - G[:, 2, 1], G[:, 2, 0] - G[:, 0, 2], G[:, 0, 1] - G[:, 1, 0]], axis=1)
    eta2 = h**2 * vol * (np.abs(R)**2).sum(axis=1)

    # jumps across the interior faces
    flat = mesh.tet_faces.ravel()
    srt = np.argsort(flat, kind="stable")
    same = flat[srt][1:] == flat[srt][:-1]
    first, second = srt[:-1][same], srt[1:][same]
    if len(first):
        t1, l1 = np.divmod(first, 4)
        t2, l2 = np.divmod(second, 4)
        P = mesh.nodes[mesh.tets[t1][np.arange(len(t1))[:, None], TET_FACES[l1]]]          # (nf, 3, 3)
        cross = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        area = 0.5 * np.linalg.norm(cross, axis=1)
        n_hat = cross / np.maximum(2 * area, 1e-300)[:, None]
        h_f = np.max([np.linalg.norm(P[:, i] - P[:, j], axis=1) for i, j in ((0, 1), (0, 2), (1, 2))], axis=0)
        sides = []
        for t, l in ((t1, l1), (t2, l2)):
            lam = np.full((len(t), 4), 1 / 3)
            lam[np.arange(len(t)), l] = 0.0
            E, B = _eval(space, x, t, lam)
            sides.append((np.einsum("tij,tj->ti", nu_t[t], B), np.einsum("tij,tj->ti", eps_t[t], E)))
        jt = np.cross(n_hat, sides[0][0] - sides[1][0])
        jn = np.einsum("ti,ti->t", n_hat, sides[0][1] - sides[1][1])
        part = 0.5 * area * h_f * ((np.abs(jt)**2).sum(axis=1) + k0**2 * np.abs(jn)**2)
        np.add.at(eta2, t1, part)
        np.add.at(eta2, t2, part)

    nu_s = np.abs(np.trace(nu_t, axis1=1, axis2=2)) / 3
    eps_s = np.abs(np.trace(eps_t, axis1=1, axis2=2)) / 3
    norm2 = float((vol * (nu_s * (np.abs(B0)**2).sum(axis=1) + k0**2 * eps_s * (np.abs(E0)**2).sum(axis=1))).sum())
    return eta2, max(norm2, 1e-300)


def mark(eta2, percent, eligible=None, floor=NOISE):
    """Indices of the elements to refine: the `percent` % of the elements (at least one) with the largest
    indicator, as HFSS's "maximum refinement per pass"; elements whose indicator is below `floor` x the
    largest are numerical noise and are left alone. eligible: boolean per element (False: cannot be
    refined further)."""
    n = len(eta2)
    score = np.where(eligible, eta2, 0.0) if eligible is not None else np.asarray(eta2, float)
    order = np.argsort(score)[::-1]
    top = score[order[0]] if n else 0.0
    if top <= 0:
        return order[:0]
    k = max(1, int(round(n * percent / 100.0)))
    k = min(k, int(np.count_nonzero(score[order[:k]] >= floor * top)))
    return order[:k]


class SizeField:
    """Target element size at any point: the size at the nearest node of the mesh it was made from, shrunk
    by `shrink` at every node of a marked element. The size at a node is the volume-weighted mean edge length
    of its elements (this also damps thin slivers from a conforming cut, which would ask for tiny elements).
    A field that shrinks single scattered elements is not followed by the mesher; one that shrinks whole
    neighbourhoods (all corners of the marked elements) is.
    scale (optional): a factor per element (1 = keep) applied at its nodes as well, the smaller of the two winning:
    for elements that must shrink by a known ratio (longer than the wavelength rule allows)."""

    def __init__(self, mesh, marked, shrink=SHRINK, scale=None):
        h = edge_lengths(mesh).mean(axis=1)
        _, vol = tet_gradients(mesh.nodes, mesh.tets)
        w = np.repeat(vol, 4)
        nodes = mesh.tets.ravel()
        num = np.bincount(nodes, weights=w * np.repeat(h, 4), minlength=len(mesh.nodes))
        den = np.bincount(nodes, weights=w, minlength=len(mesh.nodes))
        self.h = num / np.maximum(den, 1e-300)
        factor = np.ones(len(mesh.nodes))
        factor[np.unique(mesh.tets[marked])] = shrink
        if scale is not None:
            np.minimum.at(factor, nodes, np.repeat(np.asarray(scale, float), 4))
        self.h *= factor
        self.tree = cKDTree(mesh.nodes)

    def __call__(self, x, y, z):
        return float(self.h[self.tree.query((x, y, z))[1]])


def refine_grid(coords, indicator, percent, min_step, force=None):
    """Bisect the intervals of a 1-D grid with the largest indicator (the same marking rule as `mark`,
    on intervals). Intervals shorter than 2 min_step are kept. force: indices of intervals to split whatever
    their indicator (elements over the wavelength rule). Returns (new coords, intervals split)."""
    coords = np.asarray(coords, float)
    ok = np.diff(coords) >= 2 * min_step
    idx = mark(np.asarray(indicator, float), percent, ok)
    if force is not None and len(force):
        force = np.asarray(force, int)
        idx = np.union1d(idx, force[ok[force]]).astype(int)
    if not len(idx):
        return coords, 0
    mid = 0.5 * (coords[idx] + coords[idx + 1])
    return np.sort(np.concatenate([coords, mid])), len(idx)


def interval_indicator(coords, centroid_coord, eta2):
    """Sum of the element indicators in each interval of a 1-D grid (by the elements' centroid coordinate)."""
    i = np.clip(np.searchsorted(coords, centroid_coord, side="right") - 1, 0, len(coords) - 2)
    return np.bincount(i, weights=eta2, minlength=len(coords) - 1)


def long_intervals(grid, centroids, long):
    """For the elements marked `long` (over the wavelength rule), the grid intervals to split, one index array per
    axis: each element's longest box side, the one that shortens its longest edge most."""
    if not np.any(long):
        return [np.zeros(0, int)] * 3
    c = np.asarray(centroids)[long]
    i = [np.clip(np.searchsorted(g, c[:, k], side="right") - 1, 0, len(g) - 2) for k, g in enumerate(grid)]
    side = np.stack([np.diff(g)[i[k]] for k, g in enumerate(grid)], axis=1).argmax(axis=1)
    return [np.unique(i[k][side == k]) for k in range(3)]


def solution_freqs(s):
    """Frequencies (Hz) of the adaptive solves: the settings' adaptive_freq_ghz, else band start, centre, end."""
    g = tuple(getattr(s, "adaptive_freq_ghz", ()) or ())
    if not g:
        g = (s.f_min_ghz, 0.5 * (s.f_min_ghz + s.f_max_ghz), s.f_max_ghz) if s.f_max_ghz > s.f_min_ghz else (s.f_min_ghz,)
    return np.array(sorted(set(float(v) for v in g))) * 1e9


class Tracker:
    """Delta S bookkeeping over the passes; `history()` is the JSON-friendly record kept with the results."""

    def __init__(self, tol, max_passes, freqs):
        self.tol, self.max_passes, self.freqs = float(tol), int(max_passes), np.asarray(freqs, float)
        self.rows, self.prev, self.converged, self.reason = [], None, False, ""
        self.streak = 0                    # passes in a row with Delta S below the target
        self.change = None                 # |value(N) - value(N-1)| of every compared value, last pass that refined

    def record(self, tets, unknowns, values, error, seconds, extra=None):
        """Add a pass; values: the complex S entries compared between passes. Returns Delta S (None on pass 1)."""
        values = np.asarray(values, complex).ravel()
        change = None if self.prev is None else np.abs(values - self.prev)
        delta = None if change is None else float(change.max())
        grown = True if not self.rows else abs(tets - self.rows[-1]["tets"]) >= MIN_GROWTH * self.rows[-1]["tets"]
        if change is not None and (grown or self.change is None):
            self.change = change           # (two solutions on the same mesh say nothing about its error)
        self.rows.append({"pass": len(self.rows) + 1, "tets": int(tets), "unknowns": int(unknowns), "delta_s": delta,
                          "error": float(error), "seconds": float(seconds), **(extra or {})})
        self.prev = values
        if delta is not None:
            if not grown:                      # the mesher cannot go finer: a small Delta S proves nothing
                self.reason = "the mesh stopped changing (minimum element size reached)"
            else:
                self.streak = self.streak + 1 if delta < self.tol else 0
                if self.streak >= CONFIRM:
                    self.converged = True
                    self.reason = f"Delta S {delta:.2g} is below the target {self.tol:g}, {CONFIRM} passes in a row"
        return delta

    @property
    def done(self):
        return self.converged or len(self.rows) >= self.max_passes or bool(self.reason)

    def stop(self, reason):
        self.reason = reason

    def error_estimate(self):
        """Rough size of the S-parameter error left after the last pass, or None. If Delta S shrinks by the
        factor r from one pass to the next, the changes still to come add up to Delta S r / (1 - r) (a
        geometric series). It is only an estimate: remeshing adds noise of the order of 1e-3 to Delta S, and
        a non-geometric decay (resonances, pollution) breaks it. Needs r < 0.85."""
        d = [row["delta_s"] for row in self.rows if row["delta_s"] is not None]
        if len(d) < 2 or d[-2] <= 0:
            return None
        r = d[-1] / d[-2]
        return float(d[-1] * r / (1 - r)) if r < 0.85 else None

    def history(self):
        last = self.rows[-1] if self.rows else {}
        reason = self.reason or (f"reached the maximum of {self.max_passes} passes" if len(self.rows) >= self.max_passes else "")
        return {"target": self.tol, "max_passes": self.max_passes, "freqs_ghz": (self.freqs / 1e9).tolist(),
                "converged": bool(self.converged), "reason": reason, "passes": self.rows,
                "delta_s": last.get("delta_s"), "tets": last.get("tets"), "unknowns": last.get("unknowns"),
                "error_estimate": self.error_estimate(),
                "change": None if self.change is None else self.change.tolist()}


# Error bars from the last two passes. Delta S is a change between two meshes, not the error of the last one, so the
# bar is that change times a factor measured on slabs with an exact solution (lossy and lossless, eps 2 to 12, WR-90):
# first-order elements keep a phase error that the refinement of 30 % of the elements removes slowly, and the true
# error was 2 to 4 times the last change; from order 2 on the true error was at or below the last change.
BAR_FACTOR = {1: 3.0}
BAR_FACTOR_HIGH = 1.5


def error_bars(hist, per_solution, order=2):
    """Mesh-convergence error bar of each compared value, or None when fewer than two passes were solved.

    hist: Tracker.history(); per_solution: number of values recorded per solution (frequency, angle): the result
    has that many entries, each the largest change of that value between the last two passes over the solutions,
    times BAR_FACTOR for the element order, and widened to the geometric-series estimate of the change still to
    come when that is larger. It covers the discretization only: not the material data, the geometry or the model."""
    ch = hist.get("change") if hist else None
    if not ch:
        return None
    worst = np.asarray(ch, float).reshape(-1, int(per_solution)).max(axis=0)
    ds, est = hist.get("delta_s"), hist.get("error_estimate")
    widen = max(1.0, est / ds) if est and ds else 1.0
    return worst * BAR_FACTOR.get(int(order), BAR_FACTOR_HIGH) * widen
