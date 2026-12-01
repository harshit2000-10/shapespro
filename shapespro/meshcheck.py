"""Mesh quality of a loaded shape, and repair of a surface that is not watertight.

analyse(tri, cell) -> dict of counts, statistics, issues and a verdict. The most useful number
for a simulation is `fraction_gap`: the solid fraction from the triangles (signed volume)
against the voxel reading ShapeSpro uses (3-axis majority vote); if they agree, small defects do
not change the simulated sample.

repair(tri, cell) -> (triangles, report). Two stages:
  1. clean-up (keeps every good triangle): merge duplicate vertices, drop degenerate and
     duplicate triangles, make the winding consistent and outward, fill small holes;
  2. if the surface is still not closed (e.g. edges shared by 3+ triangles), rebuild it: the
     solid is voxelized with the 3-axis vote at about the mesh's own edge length, smoothed by
     a fraction of a voxel and re-meshed by marching cubes, which always gives a closed
     surface; cut faces on the box boundary stay flat.
"""
import numpy as np

from . import paths  # noqa: F401  (puts femsolver and gyroid_tpms on sys.path)
from femsolver.stl_lattice import voxelize_any

MAX_REBUILD_TRIANGLES = 1_500_000


def _mesh(tri):
    import trimesh
    tri = np.asarray(tri, float)
    return trimesh.Trimesh(tri.reshape(-1, 3), np.arange(3 * len(tri)).reshape(-1, 3), process=True, validate=False)


def _vote_fraction(tri, cell, n=128):
    shape = np.maximum(np.round(n * cell / cell.max()).astype(int), 4)
    return float(voxelize_any(tri, shape, np.zeros(3), cell, watertight=False).mean())


def analyse(tri, cell):
    """Quality report of a triangle surface (metres) in [0, cell]."""
    tri = np.asarray(tri, float)
    cell = np.asarray(cell, float)
    m = _mesh(tri)
    L = float(cell.max())
    area = m.area_faces
    degenerate = int((area <= 1e-12 * L * L).sum())
    faces_sorted = np.sort(m.faces, axis=1)
    duplicate = int(len(faces_sorted) - len(np.unique(faces_sorted, axis=0)))
    # holes and non-manifold edges of the surface itself: zero-area and repeated triangles (cosmetic,
    # e.g. marching-cubes slivers) collapse onto their neighbours' edges and would be miscounted
    # drop only triangles with a repeated vertex; zero-area triangles with three distinct (collinear)
    # vertices still close the surface (marching-cubes slivers) and must stay for the edge count
    f = m.faces
    m.update_faces((f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2]))
    m.update_faces(m.unique_faces())
    keys = m.edges_sorted[:, 0].astype(np.int64) * len(m.vertices) + m.edges_sorted[:, 1]
    _, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    open_edges, nonmanifold = int((cnt == 1).sum()), int((cnt > 2).sum())
    closed = open_edges == 0 and nonmanifold == 0
    bad = m.edges_sorted[cnt[inv] != 2]
    on_faces = None                  # where the defects are: on the box faces (cut and capped lattice) or inside
    if len(bad):
        p = m.vertices[bad].reshape(-1, 3)
        tol = 1e-3 * L
        hit = np.zeros(len(p), bool)
        for ax in range(3):
            hit |= (np.abs(p[:, ax]) < tol) | (np.abs(p[:, ax] - cell[ax]) < tol)
        on_faces = float(hit.mean())
    lengths = m.edges_unique_length
    angles = np.degrees(m.face_angles.min(axis=1))
    signed = float(m.volume)
    vol_frac = abs(signed) / float(np.prod(cell))
    vote = _vote_fraction(tri, cell)
    try:
        winding = bool(m.is_winding_consistent)
    except Exception:
        winding = None
    bodies = int(m.body_count)
    issues = []
    if open_edges:
        issues.append(f"{open_edges} open edges (holes in the surface)")
    if nonmanifold:
        issues.append(f"{nonmanifold} edges shared by 3 or more triangles (non-manifold)")
    if degenerate:
        issues.append(f"{degenerate} zero-area triangles")
    if duplicate:
        issues.append(f"{duplicate} duplicate triangles")
    if winding is False:
        issues.append("inconsistent triangle orientation (some normals flipped)")
    if signed < 0 and closed:
        issues.append("the surface is inside out (normals point inwards)")
    gap = abs(vol_frac - vote)
    structural = open_edges or nonmanifold or winding is False or (signed < 0 and closed)
    if not issues:
        verdict = "good"
    elif not structural or (gap < 0.005 and (open_edges + nonmanifold) < 1e-3 * len(lengths)):
        verdict = "minor"            # cosmetic, or defects too small to change the voxelized solid
    else:
        verdict = "repair"
    return {
        "triangles": int(len(tri)), "vertices": int(len(m.vertices)), "bodies": bodies,
        "open_edges": open_edges, "nonmanifold_edges": nonmanifold, "degenerate": degenerate,
        "duplicate": duplicate, "winding_consistent": winding, "inside_out": bool(signed < 0 and closed),
        "watertight": closed, "defects_on_box_faces": on_faces,
        "edge_um": [float(lengths.min() * 1e6), float(np.median(lengths) * 1e6), float(lengths.max() * 1e6)],
        "slivers_pct": float((angles < 5).mean() * 100), "min_angle_deg": float(angles.min()),
        "fraction_triangles": vol_frac, "fraction_voxels": vote, "fraction_gap": gap,
        "area_mm2": float(area.sum() * 1e6), "issues": issues, "verdict": verdict,
    }


def _fix_winding(m):
    """Make neighbouring triangles agree in orientation (a shared edge runs opposite ways in the
    two), walking each connected patch breadth-first from one triangle; then turn the whole
    surface outward if its volume is negative. SciPy only (trimesh's version needs networkx)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order, connected_components
    F = m.faces.copy()
    adj, edges = m.face_adjacency, m.face_adjacency_edges
    if len(adj):
        def forward(f, u, v):                    # does edge u -> v run along triangle f's order?
            pu, pv = np.argmax(F[f] == u[:, None], 1), np.argmax(F[f] == v[:, None], 1)
            return (pv - pu) % 3 == 1
        clash = forward(adj[:, 0], edges[:, 0], edges[:, 1]) == forward(adj[:, 1], edges[:, 0], edges[:, 1])
        n = len(F)
        g = coo_matrix((np.where(clash, 2, 1), (adj[:, 0], adj[:, 1])), shape=(n, n)).tocsr()
        g = g + g.T
        flip = np.zeros(n, bool)
        _, comp = connected_components(g, directed=False)
        for c in np.unique(comp):
            seed = int(np.flatnonzero(comp == c)[0])
            order, pred = breadth_first_order(g, seed, directed=False, return_predecessors=True)
            for f in order[1:]:
                flip[f] = flip[pred[f]] ^ (g[pred[f], f] == 2)
        F[flip] = F[flip][:, ::-1]
        m.faces = F
    if m.volume < 0:
        m.invert()


def _clean(tri):
    """(mesh, steps done): the gentle clean-up, every good triangle kept."""
    import trimesh
    m = _mesh(tri)
    n = len(m.faces)
    m.update_faces(m.nondegenerate_faces())
    m.update_faces(m.unique_faces())
    m.remove_unreferenced_vertices()
    steps = ["merged duplicate vertices"]
    if len(m.faces) < n:
        steps.append(f"removed {n - len(m.faces)} zero-area or duplicate triangles")
    if not m.is_winding_consistent or m.volume < 0:
        _fix_winding(m)
        steps.append("made the triangle orientation consistent and outward")
    if not m.is_watertight:
        try:
            trimesh.repair.fill_holes(m)
            steps.append("filled small holes")
        except ImportError:          # needs networkx; the rebuild stage closes what is left
            pass
    return m, steps


def _rebuild(tri, cell, edge):
    """Closed surface of the voted voxel solid, smoothed by 0.6 voxel, flat on the box faces."""
    from scipy import ndimage
    from gyroid_tpms import extract_surface
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum()
    h = min(max(1.25 * edge, np.sqrt(2.5 * area / MAX_REBUILD_TRIANGLES), cell.max() / 900),
            cell.min() / 8, cell.max() / 80)                 # coarse CAD triangles: still resolve the part
    while np.prod(np.ceil(cell / h)) > 60e6:              # voxel budget (~0.5 GB while smoothing)
        h *= 1.15
    shape = np.maximum(np.ceil(cell / h).astype(int), 2)
    spacing = cell / shape
    occ = voxelize_any(tri, shape, np.zeros(3), cell, watertight=False).astype(np.float32)
    occ = ndimage.gaussian_filter(occ, 0.6, mode="nearest")       # smooth, without eroding the box faces
    phi = np.pad(occ - 0.5, 1, constant_values=-0.5)
    out = extract_surface(phi, spacing, level=0.0) - spacing * 0.5
    return np.clip(out, 0, cell), float(spacing.max())


def repair(tri, cell):
    """(triangles in metres, report) - see the module docstring."""
    tri = np.asarray(tri, float)
    cell = np.asarray(cell, float)
    before = analyse(tri, cell)
    m, steps = _clean(tri)
    out = np.array(m.triangles)                           # a writable copy (trimesh caches read-only)
    method = "clean-up"
    if not m.is_watertight:
        edge = float(np.median(m.edges_unique_length)) if len(m.edges_unique_length) else cell.max() / 200
        out, h = _rebuild(tri, cell, edge)
        method = "rebuilt"
        steps.append(f"the surface still had defects, so it was rebuilt as a closed surface from a {h * 1e6:.0f} um voxel "
                     "model (3-axis vote, smoothed, flat cut faces)")
    after = analyse(out, cell)
    return out, {"method": method, "steps": steps, "before": before, "after": after}
