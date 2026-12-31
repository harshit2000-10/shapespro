"""Sample geometry for both codes, from the same level set |F| < t.

  hfss_step(case)      a closed solid of the HFSS domain, triangle nodes exactly on the level set, as a STEP file
  shapespro_cell(case) one unit cell as triangles, from ShapeSpro's own TPMS generator (an independent triangulation)

The level t is found from the exact volume integral; the facets of the HFSS solid are then moved (< 1 % of the cell) so
that their enclosed volume equals the target, since flat facets cut a little off a curved wall.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, ROOT]
from cases import domain  # noqa: E402

GEO = os.path.join(HERE, "runs", "geo")
W = 2.54                                   # mm, working cell; the result is scaled to the case's cell
SHIFT = {"P": (0.0, 0.0), "G": (np.pi / 4, np.pi / 4)}     # lateral cell window in which the solid is one piece


def F(fam, p, shift=(0.0, 0.0)):
    x, y, z = (2 * np.pi / W * p[:, i] + (shift[i] if i < 2 else 0.0) for i in range(3))
    s, c = np.sin, np.cos
    if fam == "P":
        return c(x) + c(y) + c(z), np.stack([-s(x), -s(y), -s(z)], 1) * 2 * np.pi / W
    return (s(x) * c(y) + s(y) * c(z) + s(z) * c(x),
            np.stack([c(x) * c(y) - s(z) * s(x), c(y) * c(z) - s(x) * s(y), c(z) * c(x) - s(y) * s(z)], 1) * 2 * np.pi / W)


def level(fam, solid, n=160):
    """t with volume fraction of |F| < t equal to `solid` (midpoint grid over one period)."""
    g = (np.arange(n) + 0.5) / n * W
    p = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    return float(np.quantile(np.abs(F(fam, p)[0]), solid))


def volume(P, tr):
    e = P[tr]
    return float(np.einsum("ij,ij->i", e[:, 0], np.cross(e[:, 1], e[:, 2])).sum() / 6)


def patch(fam, t, box, h, per, solid):
    """Closed triangle surface of {|F| < t} in the box, near-uniform triangles of size h, volume = solid x box."""
    import pyvista as pv
    from remesh_surface import remesh
    B, sh = np.asarray(box, float), SHIFT[fam]

    def snap_to(P, on, lev):
        P = P.copy()
        free = ~((np.abs(P) < 1e-6) | (np.abs(P - B) < 1e-6))
        for _ in range(30):
            f, g = F(fam, P, sh)
            g = g * free
            r = np.sign(f) * (np.abs(f) - lev)
            P[on] -= np.clip((r / np.maximum((g ** 2).sum(1), 1e-9))[:, None] * g, -0.02, 0.02)[on]
            P = np.clip(P, 0, B)
        return P

    n = np.ceil(B / (h / 2)).astype(int) + 1
    grid = pv.ImageData(dimensions=n, spacing=B / (n - 1))
    f, g = F(fam, np.asarray(grid.points, float), sh)
    v = np.abs(f) - t
    gm = np.maximum(np.linalg.norm(g, axis=1), 0.3 * 2 * np.pi / W) * 0.09 * h   # keep nodes off the surface: no slivers
    v, gm = v.reshape(n[::-1]), gm.reshape(n[::-1])
    if per:
        for q in (v, gm):
            q[:, :, -1] = q[:, :, 0]
            q[:, -1, :] = q[:, 0, :]
    grid["v"] = np.where(np.abs(v) < gm, np.where(v < 0, -gm, gm), v).ravel()
    sf = grid.clip_scalar("v", value=0.0, invert=True).extract_surface().triangulate().clean(tolerance=1e-4 * h, absolute=True)
    X = snap_to(np.asarray(sf.points, float), np.abs(np.asarray(sf["v"])) < 1e-6, t)
    sf.points = np.where(np.abs(X) < 1e-7, 0, X)
    sf = sf.clean(tolerance=1e-6, absolute=True).triangulate()
    P, tr = remesh(np.asarray(sf.points, float), sf.faces.reshape(-1, 4)[:, 1:], B, h, lambda x: F(fam, x, sh)[0], t,
                   lambda P, on: (snap_to(P, on, t), on), W if per else None)
    on = np.abs(np.abs(F(fam, P, sh)[0]) - t) < 1e-5
    m = pv.PolyData(P, np.c_[np.full(len(tr), 3), tr]).compute_normals(auto_orient_normals=True, consistent_normals=True, split_vertices=False)
    tr = m.faces.reshape(-1, 4)[:, 1:]
    lev, goal = t, solid * B.prod()
    for _ in range(6):                     # facets inside a curved wall lose volume: shift the level to give it back
        err = goal - abs(volume(P, tr))
        if abs(err) < 1e-5 * goal:
            break
        d = 1e-3
        dv = (abs(volume(snap_to(P, on, lev + d), tr)) - abs(volume(P, tr))) / d
        lev += err / dv
        P = snap_to(P, on, lev)
    return P, tr, lev


def mirror_tile(P, tr, half, counts):
    """Fill counts = (nx, ny, nz) half-cells with mirror images; faces on the inner interfaces disappear."""
    pts, tris = [], []
    for i in range(counts[0]):
        for j in range(counts[1]):
            for k in range(counts[2]):
                q = P.copy()
                flips = 0
                for ax, m in enumerate((i, j, k)):
                    if m % 2:
                        q[:, ax] = half[ax] - q[:, ax]
                        flips += 1
                    q[:, ax] += m * half[ax]
                tris.append((tr[:, ::-1] if flips % 2 else tr) + sum(map(len, pts)))
                pts.append(q)
    return weld(np.vstack(pts), np.vstack(tris), half, counts)


def weld(P, tr, half, counts):
    key, idx = np.unique(np.round(P / 2e-6).astype(np.int64), axis=0, return_inverse=True)
    idx = idx.ravel()
    Q = np.zeros((len(key), 3))
    Q[idx] = P
    tr = idx[tr]
    inner = np.zeros(len(tr), bool)
    for ax in range(3):
        for m in range(1, counts[ax]):
            inner |= (np.abs(Q[tr][:, :, ax] - m * half[ax]) < 1e-6).all(1)
    tr = tr[~inner]
    used, inv = np.unique(tr, return_inverse=True)
    return Q[used], inv.reshape(-1, 3)


def open_edges(tr):
    e = np.sort(np.vstack([tr[:, [0, 1]], tr[:, [1, 2]], tr[:, [2, 0]]]), axis=1)
    _, n = np.unique(e, axis=0, return_counts=True)
    return int((n != 2).sum())


def write_step(P, tr, path):
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing)
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.gp import gp_Pnt
    from OCP.Interface import Interface_Static
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS, TopoDS_Compound
    sw = BRepBuilderAPI_Sewing(1e-6)
    V = [gp_Pnt(*map(float, x)) for x in P]
    for i, j, k in tr:
        sw.Add(BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakePolygon(V[i], V[j], V[k], True).Wire(), True).Face())
    sw.Perform()
    to = getattr(TopoDS, "Shell_s", None) or TopoDS.Shell
    x, solids = TopExp_Explorer(sw.SewedShape(), TopAbs_SHELL), []
    while x.More():
        u = ShapeUpgrade_UnifySameDomain(BRepBuilderAPI_MakeSolid(to(x.Current())).Solid(), True, True, False)
        u.SetAngularTolerance(1e-7)
        u.SetLinearTolerance(1e-7)
        u.Build()
        solids.append(u.Shape())
        x.Next()
    comp, bb = TopoDS_Compound(), BRep_Builder()
    bb.MakeCompound(comp)
    w = STEPControl_Writer()
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    for q in solids:
        bb.Add(comp, q)
        w.Transfer(q, STEPControl_AsIs)
    w.Write(path)
    x, nf = TopExp_Explorer(comp, TopAbs_FACE), 0
    while x.More():
        nf += 1
        x.Next()
    return dict(solids=len(solids), step_faces=nf, step_valid=bool(BRepCheck_Analyzer(comp).IsValid()))


def hfss_step(c, h=0.30, force=False):
    """(path, info) of the STEP solid of a lattice case. h: triangle size in a 2.54 mm cell."""
    os.makedirs(GEO, exist_ok=True)
    ax, by = domain(c)
    tag = f"{c['family']}_s{c['solid']:g}_c{'x'.join(f'{v:g}' for v in c['cell'])}_n{c['n']}_h{h:g}"
    path = os.path.join(GEO, tag + ".step")
    if os.path.exists(path) and os.path.exists(path[:-5] + ".json") and not force:
        return path, json.load(open(path[:-5] + ".json"))
    t = level(c["family"], c["solid"])
    if c["family"] == "P":
        half = np.array([W / 2] * 3)
        P, tr, lev = patch("P", t, half, h, False, c["solid"])
        cells = np.array([ax / c["cell"][0], by / c["cell"][1], c["n"]]) * 2
        counts = np.round(cells).astype(int)
        assert np.allclose(cells, counts), "the domain must be a whole number of half-cells"
        P, tr = mirror_tile(P, tr, half, counts)
    else:
        P, tr, lev = patch(c["family"], t, (W, W, W * c["n"]), h, True, c["solid"])
    P = P * (np.array(c["cell"]) / W)
    box = np.array([ax, by, c["t"]])
    P = np.where(np.abs(P) < 1e-9, 0, P)
    info = dict(level=t, level_facets=lev, triangles=len(tr), open_edges=open_edges(tr), solid=abs(volume(P, tr)) / box.prod(),
                box_mm=box.tolist(), h_mm=h)
    assert info["open_edges"] == 0, "the surface is not closed"
    info.update(write_step(P, tr, path))
    json.dump(info, open(path[:-5] + ".json", "w"), indent=1)
    return path, info


def shapespro_cell(c, res=64):
    """(triangles in metres, solid fraction of the facets) of one unit cell, by ../../gyroid_tpms.py."""
    import gyroid_tpms
    fam = {"P": "schwarz_p", "G": "gyroid"}[c["family"]]
    tri, info = gyroid_tpms.build(fam, "sheet", cell=1.0, cells=[1, 1, 1], res=res, level=level(c["family"], c["solid"]), verbose=False)
    return np.asarray(tri, float) * np.array(c["cell"]) * 1e-3, float(info["rho_mesh"])


if __name__ == "__main__":
    from cases import CASES
    for n in sys.argv[1:] or [k for k, c in CASES.items() if c["kind"] == "tpms"]:
        path, info = hfss_step(CASES[n])
        print(n, json.dumps(info), "| ShapeSpro cell solid %.4f" % shapespro_cell(CASES[n])[1], flush=True)
