"""Geometry pre-check: the first stage every shape passes before it reaches the study.

A port of the TPMS Geometry Lab engine (E:/chatgpt/tpms-geometry-lab/src/engine): a strict, diagnostic
screening of a triangle surface. It does not repair anything and it is not a CAD validator.

precheck(tri, cell, ...) -> report dict (findings, shells, boundary networks, statistics, gate).
screen_intersections(tri, report, ...) -> the optional triangle/triangle intersection screen.

Coordinates are compared at float32 precision (what an STL file stores), so vertices that differ only by
float64 rounding in an in-memory mesh are the same vertex; a weld tolerance closes larger seams.

Policy, as in the Lab: the principal topology is the set of finite, unique, non-degenerate facets;
excluded facet ids are always reported (1-based, in file order). Open edges have one incident
facet, non-manifold edges more than two; a vertex link must be one path or one cycle. Slivers use
q = 4 sqrt(3) A / sum(edge^2) (equilateral = 1). Lengths are reported in mm.

gate: "pass" (nothing to look at), "review" (a defect worth a decision before simulating), "blocked" (the
surface cannot be used: fewer than four usable facets). The Lab's labels are kept in the report, but the gate
follows what matters to the voxelizing solver: holes, flipped or branching facets, point contacts, self-
intersections and lost data hold it; zero-area / duplicate facets, slivers and short edges are listed as
warnings (marching-cubes meshes are full of them and the voxelizer does not mind).

Weld: vertices closer than the tolerance are one vertex. Default (None) is 1e-6 of the bounding-box diagonal,
the size of float rounding between two facets of one vertex; 0 is exact matching.
"""
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

MAX_TRIANGLES = 3_000_000          # topology above this is skipped (reported as not checked)
LIST_CAP = 200                     # facet ids / coordinates kept per finding in the report
SCREEN_AUTO_MAX = 250_000          # the pre-check runs the intersection screen by itself up to this size (the Lab's file limit)
SLIVER_Q, SMALL_EDGE_MM = 0.05, 0.01

ISSUES = {                         # key: (title, severity, what it means)
    "nonFinite": ("Non-finite coordinates", "defect",
                  "Facets containing NaN or infinite coordinates are excluded."),
    "degenerate": ("Degenerate facets", "warning",
                   "Repeated vertices or area <= diagonal^2 x 1e-14 (zero-area slivers). Excluded from the principal topology; they add nothing to the solid."),
    "duplicateExact": ("Exact duplicate facets", "warning",
                       "Identical vertex triplets, whatever the winding. Only the first represents each triplet."),
    "duplicateWeld": ("Weld-induced duplicates", "warning",
                      "Different vertex triplets that become identical after tolerance welding."),
    "boundary": ("Open boundary edges", "warning",
                 "Edges with one incident facet: holes in the surface."),
    "nonManifoldEdge": ("Non-manifold edges", "defect", "Edges shared by more than two facets."),
    "nonManifoldVertex": ("Non-manifold vertices", "defect",
                          "Disconnected or branching vertex link, including point contacts between facet fans."),
    "winding": ("Winding conflicts", "defect",
                "Two facets traverse their shared edge in the same direction (a flipped neighbour)."),
    "sliver": ("Sliver triangles", "warning",
               "Quality q = 4 sqrt(3) A / sum(edge^2) below the threshold (1 is equilateral). A meshing heuristic."),
    "smallEdge": ("Small facet edges", "warning", "Unique edges shorter than the threshold. A meshing heuristic."),
}
DEFECTS = [k for k, v in ISSUES.items() if v[1] == "defect"]


# ------------------------------------------------------------------ vertices
def _exact_vertices(v):
    """(points, ids): identical coordinates share an id; ids follow first appearance."""
    key = np.ascontiguousarray(v + 0.0).view(np.dtype((np.void, 24))).ravel()      # +0.0: -0 == 0
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty(len(order), np.int64)
    rank[order] = np.arange(len(order))
    return v[first[order]], rank[inv.ravel()]


def _weld(points, tol):
    """(points, mapping) after merging each point into the lowest-index representative within tol
    (order dependent and not transitive, as in the Lab)."""
    from scipy.spatial import cKDTree
    pairs = cKDTree(points).query_pairs(tol, output_type="ndarray")      # i < j, within tol
    rep = np.arange(len(points))
    is_rep = np.ones(len(points), bool)
    if len(pairs):
        order = np.argsort(pairs[:, 1], kind="stable")                   # lower neighbours of each point j
        hi, lo = pairs[order, 1], pairs[order, 0]
        first = np.searchsorted(hi, np.unique(hi))
        for j, a, b in zip(np.unique(hi), first, np.append(first[1:], len(hi))):
            cand = [i for i in lo[a:b] if is_rep[i]]
            if cand:
                rep[j], is_rep[j] = min(cand), False
    keep = np.flatnonzero(is_rep)
    new = np.full(len(points), -1, np.int64)
    new[keep] = np.arange(len(keep))
    return points[keep], new[rep]


# ------------------------------------------------------------------ analysis
def _components(n, a, b):
    if n == 0:
        return 0, np.zeros(0, int)
    g = coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n))
    return connected_components(g, directed=False)


def _cap(ids):
    ids = np.unique(ids)
    return {"count": int(len(ids)), "ids": (ids[:LIST_CAP] + 1).tolist()}


def analyse_topology(tri, weld=None, small_edge=SMALL_EDGE_MM * 1e-3, sliver=SLIVER_Q, keep_arrays=False):
    """Core of the pre-check on triangles (n, 3, 3) in metres. Returns (findings, stats, shells, networks, arrays)."""
    tri = np.asarray(tri, float).astype(np.float32).astype(float)    # coordinates as an STL file stores them
    n = len(tri)
    cnt = {k: 0 for k in ISSUES}
    ids = {k: [] for k in ISSUES}           # facet indices (0-based) per issue
    edge_xyz = {k: [] for k in ISSUES}      # (m, 2, 3) edge coordinates per issue
    vert_xyz = {k: [] for k in ISSUES}

    def record(key, facets, edges=None, verts=None, count=None):
        facets = np.asarray(facets, np.int64)
        cnt[key] += int(count if count is not None else len(facets))
        ids[key].append(facets)
        if edges is not None and len(edges):
            edge_xyz[key].append(edges)
        if verts is not None and len(verts):
            vert_xyz[key].append(verts)

    finite = np.isfinite(tri).all(axis=(1, 2))
    record("nonFinite", np.flatnonzero(~finite))
    fidx = np.flatnonzero(finite)
    if not len(fidx):
        stats = {"input_facets": n, "retained_facets": 0, "exact_vertices": 0, "merged_vertices": 0, "unique_edges": 0,
                 "surface_area_mm2": 0.0, "weld_mm": 0.0}
        return _build_findings(ids, cnt, edge_xyz, vert_xyz), stats, [], [], None
    pts, vid = _exact_vertices(tri[fidx].reshape(-1, 3))
    ex = vid.reshape(-1, 3)                                    # exact vertex ids of the finite facets
    lo, hi = pts.min(0), pts.max(0)
    diag = float(np.linalg.norm(hi - lo))
    area_thr = diag * diag * 1e-14
    if weld is None:
        weld = 1e-6 * diag
    stats_weld = weld
    if weld > 0:
        wpts, wmap = _weld(pts, weld)
    else:
        wpts, wmap = pts, np.arange(len(pts))
    wid = wmap[ex]
    v = wpts[wid]                                              # (f, 3, 3) analysis coordinates
    cr = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    area = np.linalg.norm(cr, axis=1) / 2
    cr0 = np.cross(tri[fidx, 1] - tri[fidx, 0], tri[fidx, 2] - tri[fidx, 0])
    area0 = np.linalg.norm(cr0, axis=1) / 2
    distinct = (wid[:, 0] != wid[:, 1]) & (wid[:, 1] != wid[:, 2]) & (wid[:, 0] != wid[:, 2])
    degenerate = ~distinct | (area <= area_thr) | (area0 <= area_thr)
    record("degenerate", fidx[degenerate])
    keep = ~degenerate
    # duplicates among the retained: exact triplets first, then weld-induced
    kid = np.flatnonzero(keep)
    exs, wds = np.sort(ex[kid], axis=1), np.sort(wid[kid], axis=1)
    _, first_ex = np.unique(exs, axis=0, return_index=True)
    is_first = np.zeros(len(kid), bool)
    is_first[first_ex] = True
    record("duplicateExact", fidx[kid[~is_first]])
    kid2 = kid[is_first]
    _, first_w = np.unique(wds[is_first], axis=0, return_index=True)
    is_first_w = np.zeros(len(kid2), bool)
    is_first_w[first_w] = True
    record("duplicateWeld", fidx[kid2[~is_first_w]])
    use = kid2[is_first_w]                                     # indices into fidx: the retained facets
    face_orig = fidx[use]
    F = wid[use]                                               # (m, 3) analysis vertex ids
    m = len(F)
    rv = v[use]
    lens = np.stack([np.linalg.norm(rv[:, 1] - rv[:, 0], axis=1), np.linalg.norm(rv[:, 2] - rv[:, 1], axis=1),
                     np.linalg.norm(rv[:, 0] - rv[:, 2], axis=1)], 1)
    q = 4 * np.sqrt(3) * area[use] / np.maximum((lens ** 2).sum(1), 1e-300)
    record("sliver", face_orig[q < sliver])
    surface_area = float(area0[use].sum())

    stats = {"input_facets": n, "retained_facets": int(m), "exact_vertices": int(len(pts)),
             "merged_vertices": int(len(wpts)), "weld_mm": stats_weld * 1e3, "bounds_min_mm": (lo * 1e3).tolist(), "bounds_max_mm": (hi * 1e3).tolist(),
             "diagonal_mm": diag * 1e3, "surface_area_mm2": surface_area * 1e6, "area_threshold_m2": area_thr}
    arrays = None
    shells, networks = [], []
    if m:
        # edges of the retained facets
        a = F.reshape(-1)
        b = np.roll(F, -1, axis=1).reshape(-1)
        fac = np.repeat(np.arange(m), 3)
        lo_e, hi_e = np.minimum(a, b), np.maximum(a, b)
        nv = len(wpts)
        key = lo_e.astype(np.int64) * nv + hi_e
        ukey, einv, ecount = np.unique(key, return_inverse=True, return_counts=True)
        einv = einv.ravel()
        ne = len(ukey)
        stats["unique_edges"] = int(ne)
        eu, ev = ukey // nv, ukey % nv
        elen = np.linalg.norm(wpts[eu] - wpts[ev], axis=1)
        sign = np.where(a < b, 1, -1)
        sign_sum = np.bincount(einv, weights=sign, minlength=ne)
        inc_count = ecount
        # which facets touch each kind of edge: edge -> first incident facet via sorted order
        order = np.argsort(einv, kind="stable")
        starts = np.concatenate([[0], np.cumsum(ecount)[:-1]])
        edge_pts = lambda e: np.stack([wpts[eu[e]], wpts[ev[e]]], 1) * 1e3          # noqa: E731
        bnd = np.flatnonzero(inc_count == 1)
        nm = np.flatnonzero(inc_count > 2)
        wnd = np.flatnonzero((inc_count == 2) & (np.abs(sign_sum) == 2))
        small = np.flatnonzero(elen < small_edge)
        # per-facet incidence for the full lists: mark facets on any bad edge
        def mark(e):
            hit = np.zeros(ne, bool)
            hit[e] = True
            return np.unique(fac[hit[einv]])
        record("boundary", face_orig[mark(bnd)] if len(bnd) else [], edge_pts(bnd[:LIST_CAP]), count=len(bnd))
        record("nonManifoldEdge", face_orig[mark(nm)] if len(nm) else [], edge_pts(nm[:LIST_CAP]), count=len(nm))
        record("winding", face_orig[mark(wnd)] if len(wnd) else [], edge_pts(wnd[:LIST_CAP]), count=len(wnd))
        record("smallEdge", face_orig[mark(small)] if len(small) else [], edge_pts(small[:LIST_CAP]), count=len(small))

        # vertex links: corners (facet, vertex) joined across every edge that holds both facets
        corner = lambda f, vtx: f * 3 + np.argmax(F[f] == vtx[:, None], axis=1)    # noqa: E731
        # corner k = facet k // 3, position k % 3, at vertex F.reshape(-1)[k]
        ca, cb = [], []
        # for each edge, link the corner of the first incident facet with the corner of each other facet, at both ends
        multi = np.flatnonzero(inc_count >= 2)
        if len(multi):
            firsts = fac[order[starts[multi]]]
            reps = np.repeat(np.arange(len(multi)), ecount[multi] - 1)
            offs = np.concatenate([np.arange(1, c) for c in ecount[multi]])
            others = fac[order[starts[multi][reps] + offs]]
            fe = firsts[reps]
            for end in (eu, ev):
                vtx = end[multi][reps]
                ca.append(corner(fe, vtx))
                cb.append(corner(others, vtx))
        nc, comp = _components(m * 3, np.concatenate(ca) if ca else np.zeros(0, int),
                               np.concatenate(cb) if cb else np.zeros(0, int))
        vert_of_corner = F.reshape(-1)
        pairs = np.unique(np.stack([vert_of_corner, comp], 1), axis=0)
        fans = np.bincount(pairs[:, 0], minlength=nv)
        branching = np.zeros(nv, bool)
        branching[eu[nm]] = True
        branching[ev[nm]] = True
        bad_v = np.flatnonzero((fans > 1) | branching)
        if len(bad_v):
            bad_flag = np.zeros(nv, bool)
            bad_flag[bad_v] = True
            on = bad_flag[vert_of_corner]
            record("nonManifoldVertex", face_orig[np.unique(fac[on])], None, wpts[bad_v[:LIST_CAP]] * 1e3, count=len(bad_v))
            stats["nonmanifold_vertices_on_box_faces"] = _on_box_faces(wpts[bad_v], wpts[bad_v], lo, hi)

        # shells: facets connected across any shared edge
        fa, fb = [], []
        if len(multi):
            fa.append(fac[order[starts[multi][reps] + offs]])
            fb.append(firsts[reps])
        nsh, sh_lab = _components(m, np.concatenate(fa) if fa else np.zeros(0, int), np.concatenate(fb) if fb else np.zeros(0, int))
        bad_closure = np.zeros(m, bool)
        bad_closure[fac[(inc_count != 2)[einv]]] = True
        bad_wind = np.zeros(m, bool)
        hit = np.zeros(ne, bool)
        hit[wnd] = True
        bad_wind[fac[hit[einv]]] = True
        area_each = area0[use]
        for s in range(nsh):
            sel = np.flatnonzero(sh_lab == s)
            t = tri[face_orig[sel]].reshape(-1, 3)
            shells.append({"id": s + 1, "facets": int(len(sel)), "closed": bool(not bad_closure[sel].any()),
                           "winding_consistent": bool(not bad_wind[sel].any()),
                           "area_mm2": float(area_each[sel].sum() * 1e6),
                           "signed_volume_mm3": float(_signed_volume(tri[face_orig[sel]]) * 1e9),
                           "min_mm": (t.min(0) * 1e3).tolist(), "max_mm": (t.max(0) * 1e3).tolist()})
        shells.sort(key=lambda s: -s["facets"])
        # boundary networks: boundary edges connected through shared vertices
        if len(bnd):
            vs, vinv = np.unique(np.concatenate([eu[bnd], ev[bnd]]), return_inverse=True)
            nb_ = len(bnd)
            nn, lab = _components(len(vs), vinv[:nb_], vinv[nb_:])
            deg = np.bincount(vinv, minlength=len(vs))
            edges_per = np.bincount(lab[vinv[:nb_]], minlength=nn)
            verts_per = np.bincount(lab, minlength=nn)
            bad_deg = np.bincount(lab, weights=(deg != 2), minlength=nn)
            for k in np.argsort(-edges_per)[:50]:
                networks.append({"edges": int(edges_per[k]), "vertices": int(verts_per[k]),
                                 "simple_loop": bool(verts_per[k] >= 3 and bad_deg[k] == 0)})
            stats["boundary_networks"] = int(nn)
            stats["boundary_on_box_faces"] = _on_box_faces(wpts[eu[bnd]], wpts[ev[bnd]], lo, hi)
        if keep_arrays:
            arrays = {"faces": F, "points": wpts, "face_orig": face_orig}
    else:
        stats["unique_edges"] = 0

    return _build_findings(ids, cnt, edge_xyz, vert_xyz), stats, shells, networks, arrays


def _build_findings(ids, cnt, edge_xyz, vert_xyz):
    findings = []
    for key, (title, sev, text) in ISSUES.items():
        allf = np.concatenate(ids[key]) if ids[key] else np.zeros(0, np.int64)
        capped = _cap(allf)
        f = {"key": key, "title": title, "severity": sev, "details": text, "count": cnt[key],
             "facet_count": capped["count"], "facet_ids": capped["ids"]}
        if edge_xyz[key]:
            f["edges_mm"] = np.concatenate(edge_xyz[key])[:LIST_CAP].round(5).tolist()
        if vert_xyz[key]:
            f["vertices_mm"] = (np.concatenate(vert_xyz[key])[:LIST_CAP]).round(5).tolist()
        findings.append(f)
    return findings


def _signed_volume(t):
    p = t[0, 0]
    return float(np.einsum("ij,ij->i", t[:, 0] - p, np.cross(t[:, 1] - p, t[:, 2] - p)).sum() / 6)


def _on_box_faces(p, q, lo, hi, rel=1e-3):
    """Share of boundary edges that lie entirely on one face of the bounding box."""
    tol = rel * float(np.max(hi - lo))
    on = np.zeros(len(p), bool)
    for ax in range(3):
        for side in (lo[ax], hi[ax]):
            on |= (np.abs(p[:, ax] - side) < tol) & (np.abs(q[:, ax] - side) < tol)
    return float(on.mean()) if len(p) else 0.0


# ------------------------------------------------------------------ gate
def precheck(tri, name="", periodic=None, weld=None, small_edge_mm=SMALL_EDGE_MM, sliver=SLIVER_Q):
    """Full pre-check of a triangle surface (n, 3, 3) in metres. `periodic`: the shape is a unit cell cut by
    its box (open edges on the box faces are then expected); None = decide from where the open edges are."""
    t0 = time.time()
    tri = np.asarray(tri, float)
    if len(tri) > MAX_TRIANGLES:
        return {"state": "skipped", "gate": "review", "gate_reason": f"{len(tri):,} triangles is above the {MAX_TRIANGLES:,} "
                "the pre-check handles; the topology was not examined.", "triangles": int(len(tri)), "findings": [],
                "messages": [], "shells": [], "networks": [], "stats": {}, "screen": None, "settings": {}}
    findings, stats, shells, networks, _ = analyse_topology(tri, weld, small_edge_mm * 1e-3, sliver)
    by = {f["key"]: f for f in findings}
    bnd = by["boundary"]
    box_share = stats.get("boundary_on_box_faces")
    cut_only = bnd["count"] > 0 and box_share is not None and box_share > 0.98
    if cut_only and periodic is not False:
        bnd["severity"] = "info"
        bnd["details"] += " All of them lie on the faces of the bounding box: the cell is cut by its box, as a periodic unit cell is."
    nmv = by["nonManifoldVertex"]
    if nmv["count"] and not by["nonManifoldEdge"]["count"] and stats.get("nonmanifold_vertices_on_box_faces", 0) > 0.98 and periodic is not False:
        nmv["severity"] = "info"
        nmv["details"] += " All of them lie on the faces of the bounding box: the cut cell touches the box face at single points, as a cut TPMS cell does."
    nshell = len(shells)
    msgs = []
    blocked = stats["retained_facets"] < 4
    if blocked:
        msgs.append("Fewer than four usable facets remain after excluding malformed ones: there is no surface to simulate.")
    for k in DEFECTS:
        f = by[k]
        if f["count"] and f["severity"] == "defect":
            msgs.append({"nonFinite": "Some facets have NaN or infinite coordinates and are ignored: re-export the file.",
                         "degenerate": "Zero-area facets were found; they are ignored by the topology and add nothing to the solid.",
                         "duplicateExact": "Repeated facets were found; the voxelizer is not affected, but the file is untidy.",
                         "nonManifoldEdge": "Edges shared by three or more facets make the inside/outside of the surface ambiguous.",
                         "nonManifoldVertex": "Surface touches itself at single points; the solid is ill-defined there.",
                         "winding": "Some facets are flipped against their neighbours; the signed volume and the inside test can be wrong."}[k])
    if bnd["count"] and bnd["severity"] != "info":
        msgs.append(f"{bnd['count']:,} open boundary edges: the surface has holes"
                    + (" (the study closes small ones with its 3-axis voxel vote)." if bnd["count"] < 0.01 * max(stats.get("unique_edges", 1), 1) else "."))
    if nshell > 1:
        msgs.append(f"{nshell} separate shells: fine for a multi-body part or a sheet TPMS with two sides; tiny shells may be debris.")
    defects = [k for k in DEFECTS if by[k]["count"] and by[k]["severity"] == "defect"] + (["boundary"] if bnd["count"] and bnd["severity"] != "info" else [])
    cosmetic = [k for k in ("degenerate", "duplicateExact", "duplicateWeld") if by[k]["count"]]
    if cosmetic:
        msgs.append("Zero-area or repeated facets are listed as warnings: the study ignores them, they do not hold the gate.")
    if blocked:
        gate, reason = "blocked", "no usable surface"
    elif defects:
        gate, reason = "review", "; ".join(by[k]["title"].lower() for k in defects)
    else:
        gate, reason = "pass", "clean"
    return {"state": "done", "gate": gate, "gate_reason": reason, "name": name, "triangles": int(len(tri)),
            "findings": findings, "shells": shells[:50], "shell_count": nshell, "networks": networks, "stats": stats,
            "messages": msgs, "screen": None, "seconds": round(time.time() - t0, 3),
            "settings": {"weld_mm": stats["weld_mm"], "weld_auto": weld is None, "small_edge_mm": small_edge_mm, "sliver_q": sliver,
                         "periodic": periodic}}


def add_dropped(report, n):
    """Facets with non-finite coordinates that the file reader removed before the check: count them as findings."""
    if not n or report.get("state") != "done":
        return report
    f = next(f for f in report["findings"] if f["key"] == "nonFinite")
    f["count"] += n
    f["details"] += f" {n:,} were removed by the file reader before this check (their ids are not available)."
    report["messages"].append(f"{n:,} facet(s) with NaN or infinite coordinates were dropped when the file was read: re-export it.")
    if report["gate"] == "pass":
        report["gate"], report["gate_reason"] = "review", "non-finite coordinates"
    return report


def apply_screen(report, screen):
    """Attach an intersection screen to a report and fold its result into the gate."""
    report["screen"] = screen
    if screen["state"] == "Complete" and screen["pairs_total"] and report["gate"] == "pass":
        report["gate"], report["gate_reason"] = "review", "triangles that cross or touch (intersection candidates)"
    if screen["pairs_total"]:
        report["messages"] = [m for m in report["messages"] if "intersection" not in m] + [
            f"{screen['pairs_total']:,} triangle pairs cross or touch (self-intersection candidates): check them, they can make the solid ambiguous."]
    return report


# ------------------------------------------------------------------ intersection screen
def _seg_tri(p, q, t, eps):
    """Vectorised segment (p, q) against triangle t: (k,3) (k,3) (k,3,3) -> bool (k)."""
    n0 = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    nl = np.linalg.norm(n0, axis=1)
    ok = nl > 0
    n = n0 / np.where(ok, nl, 1)[:, None]
    d0 = np.einsum("ij,ij->i", n, p - t[:, 0])
    d1 = np.einsum("ij,ij->i", n, q - t[:, 0])
    ok &= ~(((d0 > eps) & (d1 > eps)) | ((d0 < -eps) & (d1 < -eps)))
    den = d0 - d1
    ok &= np.abs(den) >= eps
    f = d0 / np.where(ok, den, 1)
    ok &= (f >= 0) & (f <= 1)
    r = p + (q - p) * f[:, None]
    for i in range(3):
        e = t[:, (i + 1) % 3] - t[:, i]
        ok &= np.einsum("ij,ij->i", np.cross(e, r - t[:, i]), n) >= -eps * np.linalg.norm(e, axis=1)
    return ok


def _orient(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _coplanar(a, b, n, e):
    """Scalar port of the Lab's coplanar overlap/contact test for one pair."""
    ax = int(np.argmax(np.abs(n)))
    keep = [i for i in range(3) if i != ax]
    aa, bb = [p[keep] for p in a], [p[keep] for p in b]
    tol = e * max(max(np.linalg.norm(p - a[0]) for p in list(a) + list(b)), e)

    def inside(p, t):
        o = [_orient(t[i], t[(i + 1) % 3], p) for i in range(3)]
        return all(x >= -tol for x in o) or all(x <= tol for x in o)
    if any(inside(p, bb) for p in aa) or any(inside(p, aa) for p in bb):
        return True
    for i in range(3):
        for j in range(3):
            p, q, r, s = aa[i], aa[(i + 1) % 3], bb[j], bb[(j + 1) % 3]
            v = [_orient(p, q, r), _orient(p, q, s), _orient(r, s, p), _orient(r, s, q)]
            if (max(min(p[0], q[0]), min(r[0], s[0])) <= min(max(p[0], q[0]), max(r[0], s[0])) + e
                    and max(min(p[1], q[1]), min(r[1], s[1])) <= min(max(p[1], q[1]), max(r[1], s[1])) + e
                    and ((v[0] >= -tol and v[1] <= tol) or (v[1] >= -tol and v[0] <= tol))
                    and ((v[2] >= -tol and v[3] <= tol) or (v[3] >= -tol and v[2] <= tol))):
                return True
    return False


def _pairs_narrow(A, B, eps):
    """kind per pair: 0 none, 1 crossing/contact, 2 coplanar overlap/contact."""
    na0, nb0 = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]), np.cross(B[:, 1] - B[:, 0], B[:, 2] - B[:, 0])
    la, lb = np.linalg.norm(na0, axis=1), np.linalg.norm(nb0, axis=1)
    valid = (la > 0) & (lb > 0)
    na, nb = na0 / np.where(valid, la, 1)[:, None], nb0 / np.where(valid, lb, 1)[:, None]
    par = valid & (np.linalg.norm(np.cross(na, nb), axis=1) < 1e-8)
    dist = np.abs(np.einsum("ij,ikj->ik", na, B - A[:, :1]))
    cop = par & (dist <= eps).all(axis=1)
    kind = np.zeros(len(A), np.int8)
    for i in np.flatnonzero(cop):
        if _coplanar(A[i], B[i], na[i], eps):
            kind[i] = 2
    todo = valid & ~cop
    if todo.any():
        At, Bt = A[todo], B[todo]
        hit = np.zeros(len(At), bool)
        for i in range(3):
            hit |= _seg_tri(At[:, i], At[:, (i + 1) % 3], Bt, eps)
            hit |= _seg_tri(Bt[:, i], Bt[:, (i + 1) % 3], At, eps)
        kind[np.flatnonzero(todo)[hit]] = 1
    return kind


def screen_intersections(tri, max_seconds=15.0, max_candidates=1_500_000, max_pairs=10_000, weld=None):
    """Bounded triangle/triangle intersection screen over the retained facets (as the Lab: pairs that share
    an analysis vertex are skipped). Uniform-grid broad phase, vectorised narrow phase.
    Returns {"state": Complete|Partial|Failed, "pairs": [[id, id, kind]], "pairs_total", "examined", ...}."""
    t0 = time.time()
    tri = np.asarray(tri, float)
    out = {"state": "Complete", "reason": "Bounded candidate screen finished. Zero candidates is not a proof of "
           "non-intersection or CAD validity.", "pairs": [], "pairs_total": 0, "examined": 0, "excluded_shared_vertex": 0,
           "epsilon": 0.0, "limits": {"seconds": max_seconds, "candidates": max_candidates, "pairs": max_pairs}}
    if len(tri) > MAX_TRIANGLES:
        out.update(state="Partial", reason=f"{len(tri):,} triangles is above the {MAX_TRIANGLES:,} the screen handles.")
        return out
    _, _, _, _, arr = analyse_topology(tri, weld, keep_arrays=True)
    if arr is None or len(arr["faces"]) == 0:
        out.update(state="Partial", reason="No retained facets to screen.")
        return out
    F, P, orig = arr["faces"], arr["points"], arr["face_orig"]
    T = P[F]                                                    # (m, 3, 3)
    m = len(F)
    lo_b, hi_b = T.min(1), T.max(1)
    diag = float(np.linalg.norm(hi_b.max(0) - lo_b.min(0)))
    eps = max(diag * 1e-10, float(np.abs(T).max()) * np.finfo(float).eps * 32, 1e-300)
    out["epsilon"] = eps
    ext = (hi_b - lo_b).max(1)
    h = max(2.0 * float(np.median(ext)), diag / 400, 1e-12)
    g0 = lo_b.min(0)
    c_lo = np.floor((lo_b - g0) / h).astype(np.int64)
    c_hi = np.floor((hi_b - g0) / h).astype(np.int64)
    span = c_hi - c_lo + 1
    n_cells = span.prod(1)
    if n_cells.sum() > 10_000_000:
        out.update(state="Partial", reason="Triangles are too large against the grid for a bounded screen.")
        return out
    # (cell key, triangle) entries
    tri_of = np.repeat(np.arange(m), n_cells)
    local = np.arange(len(tri_of)) - np.repeat(np.cumsum(n_cells) - n_cells, n_cells)
    sx, sy = span[tri_of, 0], span[tri_of, 1]
    cx, cy, cz = local % sx, (local // sx) % sy, local // (sx * sy)
    cell = c_lo[tri_of] + np.stack([cx, cy, cz], 1)
    dims = cell.max(0) + 2
    key = (cell[:, 0] * dims[1] + cell[:, 1]) * dims[2] + cell[:, 2]
    order = np.argsort(key, kind="stable")
    key, tri_of, cell = key[order], tri_of[order], cell[order]
    bounds = np.flatnonzero(np.diff(key)) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [len(key)]])
    size = ends - starts
    group_of = np.repeat(np.arange(len(size)), size)
    end_of = ends[group_of]
    partners = end_of - np.arange(len(key)) - 1                 # entries after this one in the same cell
    pairs_all = []
    chunk = 400_000
    cum = np.cumsum(partners)
    pos = 0
    examined = shared = 0
    n_entries = len(key)
    while pos < n_entries:
        if time.time() - t0 > max_seconds:
            out.update(state="Partial", reason="Runtime limit reached; screening is incomplete.")
            break
        base = cum[pos - 1] if pos else 0
        stop = int(np.searchsorted(cum, base + chunk, side="right"))
        stop = max(stop, pos + 1)
        stop = min(stop, n_entries)
        cnt = partners[pos:stop]
        total = int(cnt.sum())
        if total:
            i_ent = np.repeat(np.arange(pos, stop), cnt)
            off = np.arange(total) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            j_ent = i_ent + 1 + off
            a, b = tri_of[i_ent], tri_of[j_ent]
            a, b = np.minimum(a, b), np.maximum(a, b)
            cx = cell[i_ent]
            ok = ((a != b) & (lo_b[a] <= hi_b[b] + eps).all(1) & (lo_b[b] <= hi_b[a] + eps).all(1)
                  & (cx == np.maximum(c_lo[a], c_lo[b])).all(1))          # a pair is taken in one cell only
            a, b = a[ok], b[ok]
            if len(a):
                share = (F[a][:, :, None] == F[b][:, None, :]).any((1, 2))
                shared += int(share.sum())
                a, b = a[~share], b[~share]
                if examined + len(a) > max_candidates:
                    a, b = a[:max_candidates - examined], b[:max_candidates - examined]
                    out.update(state="Partial", reason="Examined-candidate limit reached; screening is incomplete.")
                examined += len(a)
                if len(a):
                    kind = _pairs_narrow(T[a], T[b], eps)
                    hit = np.flatnonzero(kind)
                    pairs_all.extend([int(orig[a[k]]) + 1, int(orig[b[k]]) + 1, int(kind[k])] for k in hit)
        pos = stop
        if out["state"] == "Partial":
            break
        if len(pairs_all) >= max_pairs:
            out.update(state="Partial", reason="Reported-pair limit reached; screening is incomplete.")
            break
    out["pairs_total"] = len(pairs_all)
    out["pairs"] = [[a, b, "coplanar overlap/contact" if k == 2 else "crossing/contact"] for a, b, k in pairs_all[:LIST_CAP]]
    out["examined"], out["excluded_shared_vertex"] = examined, shared
    out["seconds"] = round(time.time() - t0, 3)
    return out


# ------------------------------------------------------------------ text report
def report_text(report, filename=""):
    r = report
    s = r.get("stats", {})
    lines = [f"GEOMETRY PRE-CHECK REPORT (after TPMS Geometry Lab)  {filename or r.get('name', '')}",
             f"Gate: {r['gate'].upper()} ({r['gate_reason']})", f"Triangles: {r['triangles']:,}  retained: {s.get('retained_facets', '-')}"
             f"  unique edges: {s.get('unique_edges', '-')}  shells: {r.get('shell_count', '-')}",
             f"Surface area: {s.get('surface_area_mm2', 0):.3f} mm2   settings: {r.get('settings')}", "", "FINDINGS"]
    for f in r["findings"]:
        lines.append(f"{f['severity'].upper():8s} {f['title']}: {f['count']}")
        if f["count"]:
            lines.append(f"         {f['details']}")
            lines.append(f"         source facets (1-based): {', '.join(map(str, f['facet_ids'][:50]))}{' ...' if f['facet_count'] > 50 else ''}")
    sc = r.get("screen")
    lines += ["", "INTERSECTION SCREEN", "  not run" if not sc else f"  {sc['state']}: {sc['pairs_total']} pairs, {sc['examined']:,} candidates examined. {sc['reason']}"]
    if sc:
        lines += [f"    facets {a} x {b}: {k}" for a, b, k in sc["pairs"][:50]]
    lines += ["", "NOTES"] + [f"  - {m}" for m in r["messages"]]
    lines += ["", "SCOPE", "  STL screening only. It does not certify CAD validity, minimum wall thickness, near gaps, or shell nesting."]
    return "\n".join(lines)
