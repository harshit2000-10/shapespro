"""Any-shape support: file readers, open-mesh voxelization and whole-object placement."""
import os
import sys
import tempfile
import zipfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from femsolver import RectWaveguide, layered_sparams  # noqa: E402

A, B = 22.86, 10.16                       # WR-90, mm
EPS = 4.0 - 1.0j


def _volume(tri):
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    return abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6


def _block(x, y, z):
    import trimesh
    return np.asarray(trimesh.creation.box((x, y, z)).triangles)


def test_readers_all_formats():
    import gmsh
    import trimesh
    from femsolver.shape_io import read_shape
    from femsolver.stl_lattice import is_watertight
    d = tempfile.mkdtemp()
    m = trimesh.creation.box((1, 2, 3))
    for ext in ("stl", "obj", "ply", "off", "glb"):
        m.export(os.path.join(d, "box." + ext))
    # 3MF in centimetres, with a component transform and a build transform
    V = "".join(f'<vertex x="{x}" y="{y}" z="{z}"/>' for x, y, z in m.vertices)
    T = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in m.faces)
    with zipfile.ZipFile(os.path.join(d, "box.3mf"), "w") as z:
        z.writestr("3D/3dmodel.model", f'<?xml version="1.0"?><model unit="centimeter" '
                   'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources>'
                   f'<object id="1"><mesh><vertices>{V}</vertices><triangles>{T}</triangles></mesh></object>'
                   '<object id="2"><components><component objectid="1" transform="1 0 0 0 1 0 0 0 1 5 0 0"/>'
                   '</components></object></resources><build><item objectid="2" transform="1 0 0 0 1 0 0 0 1 0 0 1"/>'
                   '</build></model>')
    # STEP: 10 x 8 x 3 mm plate with a 4 mm hole
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    b = gmsh.model.occ.addBox(0, 0, 0, 10, 8, 3)
    c = gmsh.model.occ.addCylinder(5, 4, -1, 0, 0, 5, 2)
    gmsh.model.occ.cut([(3, b)], [(3, c)])
    gmsh.model.occ.synchronize()
    gmsh.write(os.path.join(d, "part.step"))
    gmsh.finalize()

    for ext in ("stl", "obj", "ply", "off", "glb"):
        tri, unit = read_shape(os.path.join(d, "box." + ext))
        assert unit is None and is_watertight(tri)[0] and np.isclose(_volume(tri), 6.0), ext
    tri, unit = read_shape(os.path.join(d, "box.3mf"))
    v = tri.reshape(-1, 3)
    assert unit == "mm" and np.isclose(_volume(tri), 6000.0)
    assert np.allclose(v.min(0), [45, -10, -5]) and np.allclose(v.max(0), [55, 10, 25])
    tri, unit = read_shape(os.path.join(d, "part.step"))
    exact = 10 * 8 * 3 - np.pi * 4 * 3
    print(f"    STEP: {len(tri)} triangles, volume {_volume(tri):.2f} vs {exact:.2f} mm^3")
    assert unit == "mm" and is_watertight(tri)[0] and abs(_volume(tri) / exact - 1) < 2e-3


def test_open_mesh_majority_vote():
    """A sphere with a hole at each pole: z-rays through both holes see no surface and empty
    whole columns; x- and y-rays do not pass through the holes and outvote them."""
    import trimesh
    from femsolver.stl_lattice import is_watertight, voxelize, voxelize_any
    tri = np.asarray(trimesh.creation.icosphere(subdivisions=3, radius=1.0).triangles)
    c = tri.mean(axis=1)
    holed = tri[~((np.abs(c[:, 0]) < 0.2) & (np.abs(c[:, 1]) < 0.2))]
    assert not is_watertight(holed)[0]
    lo, hi, shape = tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0), np.array([80, 80, 80])
    closed = voxelize(tri, shape, lo, hi).mean()        # same grid for all three
    z_only = voxelize(holed, shape, lo, hi).mean()
    voted = voxelize_any(holed, shape, lo, hi, watertight=False).mean()
    print(f"    closed {closed:.4f}, holed: z-rays {z_only:.4f}, 3-axis vote {voted:.4f}")
    assert abs(z_only - closed) > 0.02 and abs(voted - closed) < 0.002


def test_rotation_keeps_shape():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "ShapeSpro"))
    try:
        from shapespro.shapes import Shape
    except ImportError:
        print("    ShapeSpro not found, skipped")
        return
    s = Shape(_block(10, 8, 3) * 1e-3, "plate", "test")
    r = s.rotated("x")
    assert np.allclose(r.cell * 1e3, [10, 3, 8]) and np.isclose(r.volume, s.volume)
    assert np.allclose(r.rotated("x", 3).cell, s.cell)          # four quarter turns = identity


def test_whole_object_fill_and_full_width_match_slab():
    from femsolver.study import StudySettings, run_study
    kw = dict(eps_solid=EPS, n_freq=3, check_metal_backed=False, placement="object", rcs_angle_points=21, adaptive=False, order=1, averaging="anisotropic")
    for tri, fit in [(_block(10, 10, 5), "fill"), (_block(A, B, 5), "as_is")]:
        r = run_study(tri * 1e-3, StudySettings(fit=fit, **kw))
        r11, r21 = layered_sparams(r["freqs"], A * 1e-3, [(5e-3, EPS, 1)])
        err = max(np.abs(r["S"][:, 0, 0] - r11).max(), np.abs(r["S"][:, 1, 0] - r21).max())
        e_eps = np.abs(r["eps1"] / EPS - 1).max()
        print(f"    {fit}: |dS| {err:.4f}, eps {e_eps:.2%}")
        assert r["layout"]["fills"] and r["rcs"] is not None
        assert err < 0.005 and e_eps < 0.006


def test_partial_object_matches_conforming_mesh():
    """Centred 8 x 10.16 x 5 mm block (voxels + sub-cell averaging, order 1) vs a gmsh mesh
    that follows the block faces exactly, with 2nd-order elements."""
    from femsolver.gmsh_io import box_sample, waveguide_with_sample
    from femsolver.study import StudySettings, run_study
    from femsolver.waveguide import deembed
    dims = (8.0, B, 5.0)
    r = run_study(_block(*dims) * 1e-3, StudySettings(adaptive=False, order=1, averaging="anisotropic", eps_solid=EPS, n_freq=3, placement="object", check_metal_backed=False))
    assert not r["layout"]["fills"] and r["eps1"] is None and r["rcs"] is None and r["notes"]
    gap = 5.0
    x0 = (A - dims[0]) / 2
    mesh, ins = waveguide_with_sample(A * 1e-3, B * 1e-3, (2 * gap + dims[2]) * 1e-3,
                                      box_sample(x0 * 1e-3, 0, gap * 1e-3, dims[0] * 1e-3, dims[1] * 1e-3, dims[2] * 1e-3),
                                      h_air=2e-3, h_sample=0.8e-3)
    wg = RectWaveguide(mesh, eps_r=np.where(ins, EPS, 1.0), order=2, port_modes=6)
    ref = deembed(r["freqs"], A * 1e-3, np.array([wg.sparams(f) for f in r["freqs"]]), gap * 1e-3, gap * 1e-3)
    err = np.abs(r["S"] - ref).max()
    print(f"    max |dS| vs conforming 2nd-order mesh: {err:.4f}")
    assert err < 0.006


def test_object_too_big_is_refused():
    from femsolver.study import StudySettings, estimate
    e = estimate((30, 8, 5), StudySettings(adaptive=False, order=1, averaging="anisotropic", placement="object"))
    assert e["error"] and "does not fit" in e["error"]
    assert estimate((30, 8, 5), StudySettings(adaptive=False, order=1, averaging="anisotropic", placement="object", fit="fill"))["error"] is None


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"PASS  {name}  ({time.time() - t0:.1f} s)", flush=True)
