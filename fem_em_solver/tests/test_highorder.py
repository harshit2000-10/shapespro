"""Third-order Nedelec elements and curved (second-order geometry) tetrahedra."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from femsolver.constants import C0  # noqa: E402
from femsolver.eigen import cavity_modes  # noqa: E402
from femsolver.mesh import box_mesh, grid_coords  # noqa: E402

A, B = 22.86e-3, 10.16e-3
R, H, ROD, ER = 10e-3, 6e-3, 4e-3, 6.0           # cylindrical cavity with a coaxial dielectric rod


def _rod_cavity_tm010():
    """Exact TM010 frequency of the rod-loaded cylindrical cavity (Bessel functions)."""
    from scipy.optimize import brentq
    from scipy.special import j0, j1, y0, y1

    def g(k0):
        k1 = k0 * np.sqrt(ER)
        F = j0(k0 * ROD) * y0(k0 * R) - y0(k0 * ROD) * j0(k0 * R)
        dF = k0 * (-j1(k0 * ROD) * y0(k0 * R) + y1(k0 * ROD) * j0(k0 * R))
        return -k1 * j1(k1 * ROD) * F - dF * j0(k1 * ROD)
    ks = np.linspace(50, 2.405 / R * 1.2, 4000)
    v = [g(k) for k in ks]
    i = next(i for i in range(len(v) - 1) if v[i] * v[i + 1] < 0)
    return brentq(g, ks[i], ks[i + 1]) * C0 / (2 * np.pi)


def test_order3_basis_and_quadrature():
    from femsolver.elements import curved_tet_matrices, reference_basis, tet_gradients, tet_matrices
    assert [len(reference_basis(o, 4)) for o in (1, 2, 3)] == [6, 20, 45]
    assert [len(reference_basis(o, 3)) for o in (1, 2, 3)] == [3, 8, 15]
    m = box_mesh(np.linspace(0, 1, 3), np.linspace(0, 1.3, 3), np.linspace(0, 0.7, 3))
    m.nodes += 0.05 * np.sin(3 * m.nodes)
    g, v = tet_gradients(m.nodes, m.tets)
    eps = np.random.default_rng(0).normal(size=(len(v), 3, 3))
    eps = eps @ eps.transpose(0, 2, 1) + np.eye(3)
    for o in (1, 2, 3):                       # a straight tet through the quadratic map = the closed form
        S, T = tet_matrices(g, v, o, eps, eps)
        Sc, Tc, q = curved_tet_matrices(m.nodes[m.tets], m.chord_midpoints[m.tet_edges], o, eps, eps)
        assert np.abs(S - Sc).max() < 1e-12 * np.abs(S).max() and np.abs(T - Tc).max() < 1e-12 * np.abs(T).max()
        assert q.min() > 0.999


def test_order3_slab_and_cavity():
    from femsolver.waveguide import RectWaveguide, layered_sparams
    f = np.linspace(8.2e9, 12.4e9, 5)
    eps = 6 - 1.2j
    out = {}
    for o, h in ((2, 2.5e-3), (3, 4e-3)):
        m = box_mesh(grid_coords([0, A], h), grid_coords([0, B], h), grid_coords([0, 10e-3, 15e-3, 25e-3], h))
        zc = m.centroids[:, 2]
        wg = RectWaveguide(m, np.where((zc > 10e-3) & (zc < 15e-3), eps, 1.0), 1.0, order=o)
        s11, s21 = wg.sweep(f)
        r11, r21 = layered_sparams(f, A, [(10e-3, 1, 1), (5e-3, eps, 1), (10e-3, 1, 1)])
        out[o] = (max(np.abs(s11 - r11).max(), np.abs(s21 - r21).max()), wg.space.n_dofs)
    print(f"    slab: order 2 {out[2][1]} unknowns |dS| {out[2][0]:.1e}; order 3 {out[3][1]} unknowns |dS| {out[3][0]:.1e}")
    assert out[3][0] < 1e-4 and out[3][0] < out[2][0] / 20 and out[3][1] < out[2][1]
    d = 30e-3
    m = box_mesh(np.linspace(0, A, 5), np.linspace(0, B, 3), np.linspace(0, d, 6))
    f, _, _ = cavity_modes(m, 4, order=3)
    exact = []                                   # TE_mnp (p >= 1, m or n > 0) and TM_mnp (m, n >= 1)
    for p_, q, r in np.ndindex(4, 4, 4):
        k = C0 / 2 * np.sqrt((p_ / A) ** 2 + (q / B) ** 2 + (r / d) ** 2)
        exact += [k] * (int(r >= 1 and (p_ > 0 or q > 0)) + int(p_ >= 1 and q >= 1))
    exact = np.sort(exact)[:4]
    print(f"    cavity order 3: max relative error {np.abs(f / exact - 1).max():.1e}")
    assert np.abs(f / exact - 1).max() < 5e-4


def test_floquet_order3_oblique():
    from femsolver.floquet import FloquetCell, slab_rt, unit_cell_mesh
    mesh, zb = unit_cell_mesh(5e-3, 5e-3, [3e-3], 2.5e-3, 5e-3, gap_after=0)
    eps = np.where(mesh.centroids[:, 2] > zb[1], 4 - 0.8j, 1.0)
    c = FloquetCell(mesh, eps, order=3, theta_deg=40, terminate="short").set_sample(zb[1], zb[2])
    r = c.solve(10e9)
    for j, pol in enumerate(("TE", "TM")):
        ra, _ = slab_rt([10e9], [(4 - 0.8j, 1, 3e-3)], 40, pol, backed=True)
        assert abs(r["r"][j, j] - ra[0]) < 1e-5, (pol, abs(r["r"][j, j] - ra[0]))


def test_curved_cavity_rod_exact():
    """CAD geometry with second-order mid-nodes: the faceting error disappears."""
    from femsolver.gmsh_io import occ_mesh
    f_ex = _rod_cavity_tm010()
    err = {}
    for curved in (False, True):
        mesh, reg = occ_mesh(lambda occ: [(3, occ.addCylinder(0, 0, 0, 0, 0, H, R)),
                                          (3, occ.addCylinder(0, 0, 0, 0, 0, H, ROD))], 2e-3, curved=curved)
        f, _, _ = cavity_modes(mesh, 1, eps_r=np.where(reg == 1, ER, 1.0), order=2)
        err[curved] = abs(f[0] / f_ex - 1)
    print(f"    rod-loaded cavity TM010 {f_ex / 1e9:.4f} GHz: straight {err[False]:.1e}, curved {err[True]:.1e}")
    assert err[True] < 1e-4 and err[False] > 50 * err[True]


def test_curving_cut_interface():
    """A level-set cut mesh lifted onto the true surface (an STL of the rod) by curve_interfaces."""
    import trimesh
    from femsolver.conform import cut_mesh
    from femsolver.curving import CURVED_SNAP, Surface, curve_interfaces
    from femsolver.gmsh_io import occ_mesh
    from femsolver.mesh import TetMesh
    f_ex = _rod_cavity_tm010()
    mesh, _ = occ_mesh(lambda occ: [(3, occ.addCylinder(0, 0, 0, 0, 0, H, R))], 1.6e-3, curved=True)
    cyl = trimesh.creation.cylinder(radius=ROD, height=1.2 * H, sections=720)
    cyl.apply_translation([0, 0, H / 2])
    surf = Surface(np.array(cyl.triangles))
    err = {}
    for curved, snap in ((False, 0.1), (True, CURVED_SNAP)):
        phi = np.hypot(mesh.nodes[:, 0], mesh.nodes[:, 1]) - ROD
        nodes, tets, _, inside = cut_mesh(mesh.nodes, mesh.tets, phi, snap=snap)
        m = TetMesh(nodes, tets)
        mid = m.chord_midpoints.copy()                        # keep the outer wall round
        bd = np.unique(m.face_edges(m.boundary_faces))
        side = bd[np.abs(np.hypot(*m.nodes[m.edges[bd]][..., :2].transpose(2, 0, 1)) - R).max(axis=1) < 1e-9]
        mid[side, :2] *= (R / np.hypot(mid[side, 0], mid[side, 1]))[:, None]
        m.set_midpoints(mid)
        if curved:
            st = curve_interfaces(m, inside.astype(int), {1: surf})
            assert st["curved_edges"] > 100
        f, _, _ = cavity_modes(m, 1, eps_r=np.where(inside, ER, 1.0), order=2)
        err[curved] = abs(f[0] / f_ex - 1)
    print(f"    cut rod: straight {err[False]:.1e}, curved onto the STL {err[True]:.1e}")
    assert err[True] < err[False] / 5


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"PASS  {name}  ({time.time() - t0:.1f} s)", flush=True)
