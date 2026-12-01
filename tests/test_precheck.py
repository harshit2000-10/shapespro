"""Geometry pre-check (the TPMS Geometry Lab checks, ported): known defects are found and clean
surfaces pass. Run: python tests/test_precheck.py"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from shapespro import precheck as pc  # noqa: E402

V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float) * 1e-3          # a 1 mm tetrahedron
TETRA = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]]                              # outward


def tetra(skip=None):
    f = [t for i, t in enumerate(TETRA) if i != skip]
    return V[f]


def counts(tri, **kw):
    r = pc.precheck(tri, **kw)
    return r, {f["key"]: f["count"] for f in r["findings"] if f["count"]}


def box(sx=1e-3, sy=1e-3, sz=1e-3, o=(0, 0, 0)):
    v = np.array([[0, 0, 0], [sx, 0, 0], [sx, sy, 0], [0, sy, 0], [0, 0, sz], [sx, 0, sz], [sx, sy, sz], [0, sy, sz]], float) + o
    f = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
    return v[f]


def test_closed_solid_passes():
    r, c = counts(tetra())
    assert r["gate"] == "pass" and c == {} and r["stats"]["unique_edges"] == 6 and r["shell_count"] == 1
    assert r["shells"][0]["closed"] and r["shells"][0]["winding_consistent"]
    assert abs(r["shells"][0]["signed_volume_mm3"] - 1 / 6) < 1e-5          # outward -> positive
    r, c = counts(box())
    assert r["gate"] == "pass" and c == {}


def test_open_surface_is_reviewed():
    from shapespro.shapes import primitive_shape
    ball = primitive_shape("sphere", 10, 10, 10).tri
    r, c = counts(ball[1:])                                                    # a sphere missing one facet: a real hole
    assert c.get("boundary") == 3 and r["gate"] == "review" and not r["shells"][0]["closed"]
    assert len(r["findings"][4]["edges_mm"]) == 3
    # a periodic cell cut by its box: open edges lie on the box faces only -> expected, still a pass
    sheet = box()[[0, 1, 4, 5, 6, 7]]                                          # 4 sides + top, open bottom is on a box face
    r, c = counts(sheet)
    assert c.get("boundary") and r["findings"][4]["severity"] == "info" and r["gate"] == "pass"
    r, c = counts(sheet, periodic=False)                                       # the same as a whole object: a real hole
    assert r["gate"] == "review"


def test_flipped_facet_is_a_winding_conflict():
    t = box().copy()
    t[3] = t[3][::-1]
    r, c = counts(t)
    assert c.get("winding") == 3 and r["gate"] == "review"


def test_duplicates_degenerates_and_nonfinite():
    t = box()
    r, c = counts(np.vstack([t, t[:2]]))
    assert c.get("duplicateExact") == 2 and r["gate"] == "pass"            # cosmetic: a warning, the gate stays open
    r, c = counts(np.vstack([t, t[:1][:, ::-1]]))                              # same triangle, opposite winding
    assert c.get("duplicateExact") == 1
    r, c = counts(np.vstack([t, [[[0, 0, 0], [1e-3, 0, 0], [2e-3, 0, 0]]]]))      # collinear
    assert c.get("degenerate") == 1 and r["findings"][1]["facet_ids"] == [13]
    bad = np.vstack([t, [[[np.nan, 0, 0], [1e-3, 0, 0], [0, 1e-3, 0]]]])
    r, c = counts(bad)
    assert c.get("nonFinite") == 1 and r["findings"][0]["facet_ids"] == [13]
    r, c = counts(np.full((3, 3, 3), np.nan))                                  # nothing finite: blocked, not a crash
    assert r["gate"] == "blocked" and c.get("nonFinite") == 3


def test_branching_edge_and_bow_tie():
    a = tetra()
    fin = np.array([[V[0], V[1], [0.5e-3, -1e-3, 0.2e-3]]])                    # a third facet on the edge V0-V1... plus the tetra's two
    r, c = counts(np.vstack([a, fin]))
    assert c.get("nonManifoldEdge") == 1 and c.get("nonManifoldVertex", 0) >= 2 and r["gate"] == "review"
    # two tetrahedra touching at one vertex: every edge is fine, the vertex is not
    b = tetra() + np.array([1e-3, 0, 0])                                       # shares the point (1,0,0)
    r, c = counts(np.vstack([a, b]))
    assert c.get("nonManifoldVertex") == 1 and "nonManifoldEdge" not in c and r["shell_count"] == 2
    # separate shells with no contact are not an error
    r, c = counts(np.vstack([tetra(), tetra() + np.array([5e-3, 0, 0])]))
    assert r["shell_count"] == 2 and c == {} and r["gate"] == "pass"


def test_weld_closes_a_tiny_seam():
    t = box().copy()
    t[6:] += 1e-9 * np.array([1, 0, 0])                                       # one side shifted by a hair: seam of open edges
    r, c = counts(t, weld=0.0)                                                # exact matching: a seam
    assert c.get("boundary", 0) > 0
    r, c = counts(t, weld=1e-8)
    assert c == {} and r["gate"] == "pass"
    r, c = counts(t)                                                          # default: 1e-6 of the size, closes it too
    assert c == {} and r["settings"]["weld_auto"]
    t[6:] += 1e-5 * np.array([1, 0, 0])                                       # 10 um is a real gap, not rounding
    r, c = counts(t)
    assert c.get("boundary", 0) > 0


def test_slivers_and_small_edges():
    t = np.vstack([box(), [[[0, 0, 2e-3], [1e-3, 0, 2e-3], [0.5e-3, 1e-6, 2e-3]]]])
    r, c = counts(t)
    assert c.get("sliver") == 1 and "smallEdge" not in c                       # long and thin, edges all above 10 um
    t = np.vstack([box(), [[[0, 0, 2e-3], [5e-6, 0, 2e-3], [0, 1e-3, 2e-3]]]])       # one 5 um edge
    r, c = counts(t)
    assert c.get("smallEdge") == 1


def test_intersection_screen():
    a = box()
    r = pc.screen_intersections(a)
    assert r["state"] == "Complete" and r["pairs_total"] == 0                  # a clean box
    both = np.vstack([a, box(o=(0.5e-3, 0.5e-3, 0.5e-3))])                     # two overlapping cubes
    r = pc.screen_intersections(both)
    assert r["state"] == "Complete" and r["pairs_total"] > 0
    far = np.vstack([a, box(o=(3e-3, 0, 0))])
    assert pc.screen_intersections(far)["pairs_total"] == 0
    rep = pc.precheck(both)
    pc.apply_screen(rep, pc.screen_intersections(both))
    assert rep["gate"] == "review" and "self-intersection" in " ".join(rep["messages"])
    # coplanar overlapping triangles
    tri = np.array([[[0, 0, 0], [2e-3, 0, 0], [0, 2e-3, 0]], [[0.2e-3, 0.2e-3, 0], [3e-3, 0.2e-3, 0], [0.2e-3, 3e-3, 0]]])
    r = pc.screen_intersections(tri)
    assert r["pairs_total"] == 1 and r["pairs"][0][2] == "coplanar overlap/contact"


def test_report_text_and_speed():
    from shapespro.shapes import primitive_shape
    s = primitive_shape("sphere", 10, 10, 10)
    t0 = time.time()
    r = pc.precheck(s.tri)
    assert r["gate"] == "pass"
    txt = pc.report_text(r, "sphere")
    assert "FINDINGS" in txt and "Gate: PASS" in txt
    print(f"    sphere {len(s.tri)} triangles: {time.time() - t0:.2f} s")


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        fn()
        print("PASS", name)
