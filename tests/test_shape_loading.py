"""Loading shapes: implausible file units are corrected, and big meshes get a display copy within
the triangle budget that keeps the shape. Run: python tests/test_shape_loading.py"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from shapespro.shapes import _lod, load_file, plausible_unit  # noqa: E402


def _stl(path, tri):
    with open(path, "w") as fh:
        fh.write("solid t\n")
        for t in tri:
            fh.write("facet normal 0 0 0\nouter loop\n" + "".join(f"vertex {x} {y} {z}\n" for x, y, z in t)
                     + "endloop\nendfacet\n")
        fh.write("endsolid t\n")


def _box(sx, sy, sz):
    v = np.array([[0, 0, 0], [sx, 0, 0], [sx, sy, 0], [0, sy, 0], [0, 0, sz], [sx, 0, sz], [sx, sy, sz], [0, sy, sz]], float)
    f = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
    return v[f]


def test_plausible_unit():
    assert plausible_unit(3.0, "mm") == ("mm", None)                       # normal
    assert plausible_unit(0.003, "mm")[0] == "m"                           # a 3 mm cell written in metres
    assert plausible_unit(25.0, "m")[0] == "mm"                            # written in mm, read as m
    u, note = plausible_unit(1e-8, "mm")                                   # nothing sensible: keep, but warn
    assert u == "mm" and "check the file" in note


def test_metres_file_loads_as_mm():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "cell_in_metres.stl")
        _stl(p, _box(0.003, 0.003, 0.003))
        sh = load_file(p, "mm")
        assert np.allclose(sh.cell, 3e-3) and "size check" in sh.source
        assert "taken as m" in sh.info()["units_note"]
        sh = load_file(p, "m")                                             # stated correctly: no note
        assert np.allclose(sh.cell, 3e-3) and "units_note" not in sh.info()


def test_lod_budget_and_shape():
    """A fine sphere (80k triangles) simplified to 20k keeps its size and stays round."""
    import trimesh
    s = trimesh.creation.icosphere(subdivisions=6, radius=1e-3)
    tri = np.asarray(s.triangles) + 1e-3
    out = _lod(tri, 20_000, np.array([2e-3] * 3)) * 1e-3                   # mm -> m
    r = np.linalg.norm(out.reshape(-1, 3) - 1e-3, axis=1)
    print(f"    {len(tri)} -> {len(out)} triangles, radius {r.min() * 1e3:.4f}-{r.max() * 1e3:.4f} mm")
    assert 5_000 < len(out) <= 20_000 and r.min() > 0.97e-3 and r.max() < 1.001e-3


def test_mesh_quality_and_repair():
    from shapespro import meshcheck
    from shapespro.shapes import stl_bytes
    cell = np.array([10.0, 8.0, 3.0]) * 1e-3
    box = _box(*cell)
    q = meshcheck.analyse(box, cell)
    assert q["verdict"] == "good" and q["watertight"] and abs(q["fraction_triangles"] - 1) < 1e-9
    # clean-up path: a duplicate and a flipped triangle on a closed surface -> fixed, nothing rebuilt
    bad = np.concatenate([box, box[:1]])
    bad[3] = bad[3][::-1]
    q = meshcheck.analyse(bad, cell)
    assert q["duplicate"] == 1 and q["verdict"] != "good"
    out, rep = meshcheck.repair(bad, cell)
    assert rep["method"] == "clean-up" and len(out) == 12 and rep["after"]["verdict"] == "good"
    # rebuild path: a missing triangle (a hole) -> closed surface of the same solid
    holed = box[1:]
    q = meshcheck.analyse(holed, cell)
    assert q["open_edges"] == 3 and not q["watertight"]
    out, rep = meshcheck.repair(holed, cell)
    a = rep["after"]
    print(f"    holed box -> {rep['method']}: {a['triangles']} triangles, watertight {a['watertight']}, "
          f"solid fraction {a['fraction_triangles']:.4f}")
    assert a["watertight"] and abs(a["fraction_triangles"] - 1) < 0.01
    # binary STL export round trip
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.stl")
        with open(p, "wb") as fh:
            fh.write(stl_bytes(box * 1e3))
        assert np.allclose(load_file(p, "mm").cell, cell)


def test_quality_agrees_with_watertight_check():
    """Marching-cubes cells have collinear zero-area slivers; dropping them would open fake holes,
    so the analysis must agree with the load-time watertight check (library cells are closed)."""
    from shapespro import meshcheck
    from shapespro.shapes import library_shape
    sh = library_shape("gyroid", "sheet", 0.3, 2.465)
    q = meshcheck.analyse(sh.tri, sh.cell)
    assert sh.watertight and q["watertight"] and q["open_edges"] == 0 and q["verdict"] != "repair", q


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS  {name}")
