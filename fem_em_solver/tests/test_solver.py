"""Verification tests. Run with `python tests/test_solver.py` or `pytest`."""
import os
import sys

import numpy as np
from scipy.sparse.linalg import spsolve

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from femsolver import C0, RectWaveguide, assemble_volume, box_mesh, cavity_modes, grid_coords, layered_sparams  # noqa: E402
from femsolver.assembly import assemble_surface_mass  # noqa: E402
from femsolver.elements import tet_gradients, tet_values  # noqa: E402
from femsolver.postprocess import field_at_points  # noqa: E402
from femsolver.space import EdgeSpace  # noqa: E402

RNG = np.random.default_rng(0)
A, B = 0.02286, 0.01016   # WR-90


def jittered_mesh():
    """Small box mesh with randomly perturbed interior nodes (non-uniform tets)."""
    mesh = box_mesh(np.linspace(0, 1, 4), np.linspace(0, 0.7, 4), np.linspace(0, 0.9, 4))
    lo, hi = mesh.nodes.min(axis=0), mesh.nodes.max(axis=0)
    interior = np.all((mesh.nodes > lo + 1e-9) & (mesh.nodes < hi - 1e-9), axis=1)
    mesh.nodes[interior] += RNG.uniform(-0.04, 0.04, (interior.sum(), 3))
    return mesh


def constant_field_dofs(space, E0):
    """DOFs of the constant field E0: edge line integrals in the Whitney block, zeros elsewhere."""
    mesh = space.mesh
    d = np.zeros(space.n_dofs)
    d[:mesh.n_edges] = (mesh.nodes[mesh.edges[:, 1]] - mesh.nodes[mesh.edges[:, 0]]) @ E0
    return d


def tet_quadrature(n=5):
    """Collapsed Gauss rule on the reference tet: barycentric points, weights summing to 1."""
    x, w = np.polynomial.legendre.leggauss(n)
    x, w = (x + 1) / 2, w / 2
    U, V, W = np.meshgrid(x, x, x, indexing="ij")
    WU, WV, WW = np.meshgrid(w, w, w, indexing="ij")
    l1, l2, l3 = U, (1 - U) * V, (1 - U) * (1 - V) * W
    lam = np.column_stack([(1 - l1 - l2 - l3).ravel(), l1.ravel(), l2.ravel(), l3.ravel()])
    return lam, (WU * WV * WW * (1 - U)**2 * (1 - V)).ravel() * 6


# ------------------------------------------------------------ element algebra --

def test_gradient_fields_have_zero_curl():
    mesh = jittered_mesh()
    for order in (1, 2):
        space = EdgeSpace(mesh, order)
        S, _ = assemble_volume(space)
        G = space.discrete_gradient()
        phi = RNG.standard_normal(G.shape[1])
        assert np.abs(S @ (G @ phi)).max() < 1e-12 * abs(S).max(), order


def test_mass_matrices_reproduce_constant_field_energy():
    mesh = jittered_mesh()
    E0 = np.array([0.3, -1.2, 0.7])
    port = mesh.boundary_faces_on_plane(2, 0.0)
    for order in (1, 2):
        space = EdgeSpace(mesh, order)
        _, T = assemble_volume(space)
        B = assemble_surface_mass(space, port)
        d = constant_field_dofs(space, E0)
        assert np.isclose(d @ T @ d, 1 * 0.7 * 0.9 * E0 @ E0, rtol=1e-12)
        assert np.isclose(d @ B @ d, 1 * 0.7 * (E0[0]**2 + E0[1]**2), rtol=1e-12)


def test_second_order_space_reproduces_linear_fields_and_curls():
    """The complete order-2 space contains every linear field: L2 projection is exact."""
    mesh = jittered_mesh()
    space = EdgeSpace(mesh, 2)
    S, T = assemble_volume(space)
    om, c0 = np.array([0.2, -0.5, 0.9]), np.array([1.0, 2.0, -0.5])
    M = np.array([[0.3, 0.1, 0.0], [0.0, -0.2, 0.4], [0.5, 0.0, 0.1]])

    def field(p):
        return 0.5 * np.cross(om, p) + c0 + p @ M.T

    curl = om + np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])
    lam, w = tet_quadrature()
    grads, vol = tet_gradients(mesh.nodes, mesh.tets)
    pts = np.einsum("pi,tik->tpk", lam, mesh.nodes[mesh.tets])
    local = np.einsum("p,tpik,tpk->ti", w, tet_values(grads, lam, 2), field(pts)) * vol[:, None]
    rhs = np.zeros(space.n_dofs)
    np.add.at(rhs, space.tet_dofs.ravel(), local.ravel())
    d = spsolve(T.tocsc(), rhs)
    err = np.sqrt(np.einsum("p,tpk,t->", w, (field_at_points(space, d, lam) - field(pts))**2, vol))
    assert err < 1e-10
    assert np.isclose(d @ S @ d, 0.63 * curl @ curl, rtol=1e-10)


# ------------------------------------------------------------------ cavity --

def analytic_cavity_freqs(a, b, c, f_max):
    freqs = []
    for m in range(8):
        for n in range(8):
            for p in range(8):
                f = C0 / 2 * np.sqrt((m / a)**2 + (n / b)**2 + (p / c)**2)
                if f > f_max:
                    continue
                if p >= 1 and (m, n) != (0, 0):
                    freqs.append(f)            # TE_mnp
                if m >= 1 and n >= 1:
                    freqs.append(f)            # TM_mnp
    return np.sort(freqs)


def test_cavity_resonances_match_analytic():
    c = 0.03
    exact = analytic_cavity_freqs(A, B, c, 18e9)
    for order, n, tol in [(1, 16, 0.003), (2, 8, 0.0004)]:
        h = A / n
        mesh = box_mesh(grid_coords([0, A], h), grid_coords([0, B], h), grid_coords([0, c], h))
        fem, _, _ = cavity_modes(mesh, n_modes=len(exact), order=order)
        assert np.abs(fem / exact - 1).max() < tol, (order, fem / exact - 1)


# --------------------------------------------------------------- waveguide --

def waveguide_mesh(z_breaks, h, x_breaks=(0, A)):
    """Near-isotropic mesh: all three spacings must be refined together."""
    return box_mesh(grid_coords(list(x_breaks), h), grid_coords([0, B], h), grid_coords(z_breaks, h))


def test_empty_waveguide_convergence_rates():
    L, f = 0.04, 10e9
    k0 = 2 * np.pi * f / C0
    exact = np.exp(-1j * np.sqrt(k0**2 - (np.pi / A)**2) * L)
    for order, ns, min_rate in [(1, (8, 16), 1.7), (2, (4, 8), 3.5)]:
        errors = [abs(RectWaveguide(waveguide_mesh([0, L], A / n), order=order).solve(f)[1] - exact) for n in ns]
        rate = np.log2(errors[0] / errors[1])
        assert rate > min_rate, (order, errors, rate)


def test_waveguide_slab_matches_analytic():
    z1, z2, L = 0.02, 0.03, 0.05
    eps, mu = 6.0 - 1.5j, 1.4 - 0.3j
    freqs = np.array([8.5e9, 10e9, 12e9])
    s11_ref, s21_ref = layered_sparams(freqs, A, [(z1, 1, 1), (z2 - z1, eps, mu), (L - z2, 1, 1)])
    # Similar unknown counts (53k vs 41k): order 2 is ~10x more accurate.
    for order, n, tol in [(1, 20, 0.03), (2, 10, 0.003)]:
        mesh = waveguide_mesh([0, z1, z2, L], A / n)
        in_slab = (mesh.centroids[:, 2] > z1) & (mesh.centroids[:, 2] < z2)
        wg = RectWaveguide(mesh, eps_r=np.where(in_slab, eps, 1.0), mu_r=np.where(in_slab, mu, 1.0), order=order)
        s11, s21 = wg.sweep(freqs)
        err = max(np.abs(s11 - s11_ref).max(), np.abs(s21 - s21_ref).max())
        assert err < tol, (order, err)


def test_lossless_waveguide_nearly_conserves_power():
    """Power balance is only exact in the limit h -> 0; the defect is discretization error."""
    mesh = waveguide_mesh([0, 0.015, 0.025, 0.04], A / 16)
    in_slab = np.abs(mesh.centroids[:, 2] - 0.02) < 0.005
    s11, s21, _ = RectWaveguide(mesh, eps_r=np.where(in_slab, 3.0, 1.0)).solve(10e9)
    assert abs(abs(s11)**2 + abs(s21)**2 - 1) < 0.01


def test_sweep_reuses_factorization_exactly():
    mesh = waveguide_mesh([0, 0.015, 0.02, 0.035], A / 8)
    in_slab = (mesh.centroids[:, 2] > 0.015) & (mesh.centroids[:, 2] < 0.02)
    wg = RectWaveguide(mesh, eps_r=np.where(in_slab, 6 - 1.5j, 1.0), order=2, port_modes=3)
    freqs = [8.2e9, 10e9, 12.4e9]
    s11, s21 = wg.sweep(freqs)
    for i, f in enumerate(freqs):
        wg.release()
        f11, f21, _ = wg.solve(f)
        assert abs(f11 - s11[i]) < 1e-10 and abs(f21 - s21[i]) < 1e-10


def test_dispersive_material_callable():
    z1, z2, L = 0.015, 0.02, 0.035
    mesh = waveguide_mesh([0, z1, z2, L], A / 8)
    in_slab = (mesh.centroids[:, 2] > z1) & (mesh.centroids[:, 2] < z2)

    def debye(f):
        return 2 + 4 / (1 + 1j * f / 10e9)

    wg = RectWaveguide(mesh, eps_r=lambda f: np.where(in_slab, debye(f), 1.0), order=2)
    freqs = np.array([8.2e9, 12.4e9])
    s11, s21 = wg.sweep(freqs)
    for i, f in enumerate(freqs):
        r11, r21 = layered_sparams([f], A, [(z1, 1, 1), (z2 - z1, debye(f), 1), (L - z2, 1, 1)])
        assert abs(s11[i] - r11[0]) < 1e-3 and abs(s21[i] - r21[0]) < 1e-3


def test_two_port_sparams_of_asymmetric_sample():
    """Two different layers: S22 != S11. S22 is checked against the reversed stack, and S12 = S21."""
    from femsolver.waveguide import deembed
    z1, z2, z3, L = 0.012, 0.016, 0.020, 0.032
    e1, e2 = 6.0 - 1.5j, 2.5 - 0.1j
    mesh = waveguide_mesh([0, z1, z2, z3, L], A / 10)
    zc = mesh.centroids[:, 2]
    eps = np.where((zc > z1) & (zc < z2), e1, np.where((zc > z2) & (zc < z3), e2, 1.0))
    wg = RectWaveguide(mesh, eps_r=eps, order=2, port_modes=3)
    freqs = np.array([8.2e9, 12.4e9])
    S = deembed(freqs, A, wg.sweep_sparams(freqs), z1, L - z3)      # reference planes on the sample faces
    fwd = layered_sparams(freqs, A, [(z2 - z1, e1, 1), (z3 - z2, e2, 1)])
    rev = layered_sparams(freqs, A, [(z3 - z2, e2, 1), (z2 - z1, e1, 1)])
    assert np.abs(S[:, 0, 0] - fwd[0]).max() < 3e-3
    assert np.abs(S[:, 1, 1] - rev[0]).max() < 3e-3
    assert np.abs(S[:, 1, 0] - fwd[1]).max() < 3e-3
    assert np.abs(S[:, 0, 1] - S[:, 1, 0]).max() < 1e-10           # reciprocity
    assert np.abs(S[:, 0, 0] - S[:, 1, 1]).max() > 0.05             # genuinely asymmetric


def test_touchstone_roundtrip_and_power_balance():
    """write_touchstone -> read_touchstone is lossless; R + T + A = 1; a lossless slab has A = 0."""
    import tempfile
    from femsolver.power import power_table
    from femsolver.waveguide import read_touchstone, write_touchstone
    freqs = np.linspace(8.2e9, 12.4e9, 5)
    S = np.empty((5, 2, 2), dtype=complex)
    for eps, check_lossless in [(4.0 - 0.8j, False), (4.0, True)]:
        s11, s21 = layered_sparams(freqs, A, [(0.005, eps, 1)])
        S[:, 0, 0] = S[:, 1, 1] = s11
        S[:, 1, 0] = S[:, 0, 1] = s21
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.s2p")
            write_touchstone(path, freqs, S, comment="test")
            f2, S2 = read_touchstone(path)
        assert np.allclose(f2, freqs) and np.abs(S2 - S).max() < 1e-8
        df = power_table(f2, S2)
        assert np.allclose(df.R + df["T"] + df.A, 1)
        assert np.allclose(df.R, np.abs(s11)**2) and np.allclose(df["T"], np.abs(s21)**2)
        if check_lossless:
            assert np.abs(df.A).max() < 1e-8
        else:
            assert df.A.min() > 0.01


def test_multimode_ports_absorb_evanescent_modes():
    """Off-centre block 3 mm from the ports excites evanescent TE20/TE30. With enough port
    modes the result must match a long-gap reference de-embedded to the same planes."""
    x0, x1, t, eps, f = 0.004, 0.010, 0.005, 8.0, 10e9
    beta = np.sqrt((2 * np.pi * f / C0)**2 - (np.pi / A)**2)

    def solve(gap, modes):
        mesh = waveguide_mesh([0, gap, gap + t, 2 * gap + t], A / 12, x_breaks=(0, x0, x1, A))
        c = mesh.centroids
        block = (c[:, 2] > gap) & (c[:, 2] < gap + t) & (c[:, 0] > x0) & (c[:, 0] < x1)
        wg = RectWaveguide(mesh, eps_r=np.where(block, eps, 1.0), order=2, port_modes=modes)
        s11, s21, x = wg.solve(f)
        return s11, s21, wg.mode_amplitudes(x)

    r11, r21, _ = solve(0.040, 1)
    shift = np.exp(2j * beta * 0.037)                 # move reference planes 37 mm closer
    r11, r21 = r11 * shift, r21 * shift
    s11, s21, _ = solve(0.003, 1)
    assert abs(s11 - r11) > 0.1                       # single-mode port is badly wrong here
    s11, s21, amps = solve(0.003, 8)
    assert abs(s11 - r11) < 5e-3 and abs(s21 - r21) < 5e-3
    assert abs(amps[0, 1]) > 0.1                      # TE20 strongly excited at the port
    assert abs(amps[0, 2]) < 1e-3                     # TE01 not excited (block uniform in y)


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"PASS  {name}  ({time.time() - t0:.1f} s)", flush=True)
