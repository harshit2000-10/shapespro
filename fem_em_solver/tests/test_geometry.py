"""Tests for unstructured gmsh meshes and implicit-geometry material assignment."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from femsolver import RectWaveguide, box_mesh, grid_coords, layered_sparams  # noqa: E402
from femsolver.materials import mix, solid_fraction  # noqa: E402

A, B = 0.02286, 0.01016
Z1, Z2, L = 0.015, 0.020, 0.035
EPS = 6.0 - 1.5j
FREQS = np.array([8.2e9, 10e9, 12.4e9])


def exact():
    return layered_sparams(FREQS, A, [(Z1, 1, 1), (Z2 - Z1, EPS, 1), (L - Z2, 1, 1)])


def test_gmsh_slab_matches_analytic():
    try:
        import gmsh  # noqa: F401
    except ImportError:
        print("    gmsh not installed, skipped")
        return
    from femsolver.gmsh_io import box_sample, waveguide_with_sample
    h = A / 16
    mesh, in_sample = waveguide_with_sample(A, B, L, box_sample(0, 0, Z1, A, B, Z2 - Z1), h_air=h, h_sample=h / 2)
    vol = np.abs(np.linalg.det(np.concatenate(
        [np.ones((len(mesh.tets), 4, 1)), mesh.nodes[mesh.tets]], axis=2))) / 6
    assert np.isclose(vol[in_sample].sum(), A * B * (Z2 - Z1), rtol=1e-9)
    s11, s21 = RectWaveguide(mesh, eps_r=np.where(in_sample, EPS, 1.0)).sweep(FREQS)
    r11, r21 = exact()
    assert np.abs(s11 - r11).max() < 0.015 and np.abs(s21 - r21).max() < 0.015
    # Unstructured gmsh tets with second-order elements
    mesh, in_sample = waveguide_with_sample(A, B, L, box_sample(0, 0, Z1, A, B, Z2 - Z1), h_air=A / 8, h_sample=A / 12)
    s11, s21 = RectWaveguide(mesh, eps_r=np.where(in_sample, EPS, 1.0), order=2).sweep(FREQS)
    err = max(np.abs(s11 - r11).max(), np.abs(s21 - r21).max())
    print(f"    gmsh mesh, order 2: max error {err:.1e}")
    assert err < 5e-3   # 2.6e-3 with gmsh 4.15; meshes differ slightly between gmsh versions


def test_solid_fraction_of_misaligned_slab_converges():
    """Slab faces deliberately NOT on mesh planes: sub-cell averaging must still converge."""
    def inside(p):
        return (p[..., 2] > Z1) & (p[..., 2] < Z2)

    r11, r21 = exact()
    errors = []
    for n in (12, 20):
        h = A / n
        # uniform z grid, ignoring the slab faces
        mesh = box_mesh(grid_coords([0, A], h), grid_coords([0, B], h), grid_coords([0, L], h))
        frac = solid_fraction(mesh, inside, samples=6)
        vol = np.abs(np.linalg.det(np.concatenate(
            [np.ones((len(mesh.tets), 4, 1)), mesh.nodes[mesh.tets]], axis=2))) / 6
        assert abs((frac * vol).sum() / (A * B * (Z2 - Z1)) - 1) < 0.02
        s11, s21 = RectWaveguide(mesh, eps_r=mix(frac, EPS)).sweep(FREQS)
        errors.append(max(np.abs(s11 - r11).max(), np.abs(s21 - r21).max()))
    print(f"    errors h=a/12: {errors[0]:.4f}, h=a/20: {errors[1]:.4f}")
    assert errors[1] < errors[0] and errors[1] < 0.04


def test_subcell_averaging_of_laminate_finer_than_mesh():
    """eps=6 / air layers stacked along y (across E of TE10), period 1 mm, mesh 1.9 mm.

    Long-wavelength limit: the TE10 wave sees eps_yy = harmonic mean = 1.714.
    Isotropic (arithmetic) averaging would give 3.5; the tensor averaging must
    give ~1.714 although every tet contains several interfaces.
    """
    from femsolver.materials import subcell_permittivity
    eps_s, period, z1, z2, L = 6.0, B / 10, 0.015, 0.020, 0.035

    def inside(p):
        return (np.mod(p[..., 1], period) < period / 2) & (p[..., 2] > z1) & (p[..., 2] < z2)

    def normal(p):
        return np.broadcast_to(np.array([0.0, 1.0, 0.0]), p.shape)

    h = A / 12
    mesh = box_mesh(grid_coords([0, A], h), grid_coords([0, B], h), grid_coords([0, z1, z2, L], h))
    in_slab = (mesh.centroids[:, 2] > z1) & (mesh.centroids[:, 2] < z2)
    _, eps = subcell_permittivity(mesh, inside, normal, eps_s, samples=8, mask=in_slab)
    s11, s21 = RectWaveguide(mesh, eps_r=eps).sweep(FREQS)
    harmonic = 1 / (0.5 / eps_s + 0.5)
    r11, r21 = layered_sparams(FREQS, A, [(z1, 1, 1), (z2 - z1, harmonic, 1), (L - z2, 1, 1)])
    a11, _ = layered_sparams(FREQS, A, [(z1, 1, 1), (z2 - z1, 0.5 * eps_s + 0.5, 1), (L - z2, 1, 1)])
    err = max(np.abs(s11 - r11).max(), np.abs(s21 - r21).max())
    print(f"    vs harmonic-mean slab: {err:.4f}   (arithmetic-mean slab differs by {np.abs(a11 - r11).max():.2f})")
    assert err < 0.03


def test_voxelizer_axis_aligned_solids():
    """Regression: rays grazing the shared diagonal edge of axis-aligned faces were counted
    twice, emptying whole voxel columns (a solid cube came out 99.4 % full)."""
    from femsolver.stl_lattice import lattice_from_triangles
    c = 2.5e-3
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float) * c
    F = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
    for res in (64, 128, 160):
        _, info = lattice_from_triangles(V[np.array(F)], res)
        assert info["voxel_fraction"] == 1.0, (res, info["voxel_fraction"])
    # half cube (prism cut along the x+y diagonal): exact 0.5, voxel sampling within 0.5/res
    P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]], float) * c
    Fp = [[0, 2, 1], [3, 4, 5], [0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [2, 0, 3], [2, 3, 5]]
    _, info = lattice_from_triangles(P[np.array(Fp)], 160)
    assert abs(info["voxel_fraction"] - 0.5) < 0.5 / 160 + 1e-9, info["voxel_fraction"]


def test_solid_cell_study_matches_homogeneous_slab():
    """End to end (STL -> voxels -> gmsh -> FEM -> de-embedding -> NRW -> RCS): a 100 %-solid unit
    cell is a homogeneous slab, so every output has an exact answer."""
    from femsolver.rcs import metal_backed_reflection
    from femsolver.study import StudySettings, run_study
    c = 2.5e-3
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float) * c
    F = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
    eps = 4.0 - 1.0j
    res = run_study(V[np.array(F)], StudySettings(adaptive=False, order=1, averaging="anisotropic", eps_solid=eps, cells_thick=2, n_freq=4, elements_per_cell=6,
                                                   check_points=2, rcs_angle_points=31))
    f, S, d = res["freqs"], res["S"], res["thickness_m"]
    r11, r21 = layered_sparams(f, 22.86e-3, [(d, eps, 1)])
    err_s = max(np.abs(S[:, 0, 0] - r11).max(), np.abs(S[:, 1, 0] - r21).max())
    err_eps = np.abs(res["eps1"] / eps - 1).max()
    g = metal_backed_reflection(f, eps, d, 0.0)[:, 0]
    err_rcs = np.abs(res["rcs"]["reduction_db"] - 20 * np.log10(np.abs(g))).max()
    dgam = np.abs(res["check"]["gamma_fem"] - res["check"]["gamma_model"]).max()
    print(f"    filled {res['filled']:.4f}, |dS| {err_s:.4f}, eps {err_eps:.2%}, RCS {err_rcs:.3f} dB, check |dGamma| {dgam:.4f}")
    assert res["filled"] > 0.9999
    assert err_s < 0.005 and err_eps < 0.006 and err_rcs < 0.1 and dgam < 0.02


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"PASS  {name}  ({time.time() - t0:.1f} s)", flush=True)
