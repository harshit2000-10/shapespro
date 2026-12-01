"""Structured meshes (femsolver/structured.py, study setting `mesher`): voxel tetrahedra, Nedelec bricks and prisms.
Run with `python tests/test_meshers.py` or `pytest`."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from femsolver import C0, layered_sparams  # noqa: E402
from femsolver.mesh import grid_coords  # noqa: E402
from femsolver.structured import axis_coords, cross_section_mesh, grid_mesh, section_outlines  # noqa: E402
from femsolver.waveguide import RectWaveguide, _propagation_constant, deembed, pml_alpha_max  # noqa: E402

A, B = 0.02286, 0.01016   # WR-90
FREQS = np.array([8.2, 10.3, 12.4]) * 1e9


def _slab_meshes(g, t, h, hs, tail=0.0):
    xs, ys = grid_coords([0, A], h), grid_coords([0, B], h)
    zs = axis_coords([0, g, g + t, 2 * g + t] + ([2 * g + t + tail] if tail else []),
                     lambda lo, hi: hs if lo >= g - 1e-12 and hi <= g + t + 1e-12 else h)
    sec = cross_section_mesh(A, B, lambda x, y: h, h, h / 4)
    return {k: grid_mesh(k, xs, ys, zs, sec) for k in ("hex", "prism", "voxel")}


def test_structured_slab_matches_analytic():
    """A lossy slab on bricks, prisms and voxel tetrahedra gives the exact layered-slab S (reciprocal), also with the
    PML behind it instead of port 2."""
    g, t, eps, h = 0.010, 0.004, 4.0 - 0.4j, 1.0e-3
    ref = layered_sparams(FREQS, A, [(t, eps, 1.0)])
    tol = {"hex": 0.004, "prism": 0.004, "voxel": 0.01}
    for kind, m in _slab_meshes(g, t, h, h / 2).items():
        c = m.centroids[:, 2]
        wg = RectWaveguide(m, eps_r=np.where((c > g) & (c < g + t), eps, 1.0), order=1, port_modes=4)
        S = deembed(FREQS, A, np.array([wg.sparams(f) for f in FREQS]), g, g)
        err = max(abs(S[:, 0, 0] - ref[0]).max(), abs(S[:, 1, 0] - ref[1]).max())
        print(f"    {kind}: {wg.n_free} unknowns, |dS| {err:.4f}")
        assert err < tol[kind], (kind, err)
        assert np.allclose(S[:, 0, 1], S[:, 1, 0], atol=1e-10)
    d = 0.02
    kmin = np.sqrt((2 * np.pi * FREQS[0] / C0) ** 2 - (np.pi / A) ** 2)
    m = _slab_meshes(g, t, h, h / 2, tail=d)["hex"]
    c = m.centroids[:, 2]
    wg = RectWaveguide(m, eps_r=np.where((c > g) & (c < g + t), eps, 1.0), order=1, port_modes=4, terminate="pml",
                       pml=(2 * g + t, d, pml_alpha_max(kmin, d, 1e-3)))
    S = deembed(FREQS, A, np.array([wg.sparams_x(f)[0] for f in FREQS]), g, g)
    err = max(abs(S[:, 0, 0] - ref[0]).max(), abs(S[:, 1, 0] - ref[1]).max())
    print(f"    hex + PML: |dS| {err:.4f}")
    assert err < 0.005


def test_brick_phase_error_is_fourth_order():
    """With the blended integration (MASS_LUMP) the TE10 phase error of bricks falls 16x per halving of the spacing."""
    f, L = 12.4e9, 0.04
    beta = _propagation_constant((2 * np.pi * f / C0) ** 2 - (np.pi / A) ** 2).real
    errs = []
    for h in (2e-3, 1e-3):
        m = grid_mesh("hex", grid_coords([0, A], h), grid_coords([0, B], h), grid_coords([0, L], h))
        s21 = RectWaveguide(m, 1.0, port_modes=1).sparams(f)[1, 0]
        errs.append(abs(np.angle(s21 * np.exp(1j * beta * L))) / (beta * L))
    print(f"    relative phase error {errs[0]:.2e} at 2 mm, {errs[1]:.2e} at 1 mm (ratio {errs[0] / errs[1]:.1f})")
    assert errs[0] < 5e-4 and errs[0] / errs[1] > 12


def test_prism_section_follows_extruded_outline():
    """section_outlines finds the outline of a post along z (and refuses a shape that changes with z); the prism
    cross-section then has nodes on the post's circle."""
    r, x0, y0 = 3e-3, A / 2, B / 2
    post = lambda P: ((P[:, 0] - x0) ** 2 + (P[:, 1] - y0) ** 2 < r ** 2).astype(int)                     # noqa: E731
    ball = lambda P: ((P[:, 0] - x0) ** 2 + (P[:, 1] - y0) ** 2 + (P[:, 2] - 3e-3) ** 2 < r ** 2).astype(int)   # noqa: E731
    lines = section_outlines(post, A, B, 0.0, 6e-3, 0.2e-3)
    assert lines and section_outlines(ball, A, B, 0.0, 6e-3, 0.2e-3) is None
    nodes2, tris = cross_section_mesh(A, B, lambda x, y: 1e-3, 1e-3, 0.25e-3, lines)
    rr = np.hypot(nodes2[:, 0] - x0, nodes2[:, 1] - y0)
    on = np.abs(rr - r) < 0.15e-3
    print(f"    {len(lines)} outline(s), {len(tris)} triangles, {on.sum()} nodes on the circle")
    assert on.sum() >= 20
    # no triangle straddles the circle: every centroid's label equals its three vertices' majority
    c = nodes2[tris].mean(axis=1)
    inside_c = np.hypot(c[:, 0] - x0, c[:, 1] - y0) < r
    inside_v = (np.hypot(nodes2[tris, 0] - x0, nodes2[tris, 1] - y0) < r + 0.15e-3).all(axis=1)
    assert np.mean(inside_c & ~inside_v) < 0.01


def _solid_cell(c, t):
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float) * [c, c, t]
    F = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6],
         [3, 0, 4], [3, 4, 7]]
    return V[np.array(F)]


def test_study_on_bricks_and_prisms():
    """End to end: a solid cell (a homogeneous slab) on bricks and prisms matches the exact slab, a thin high-eps film
    needs few unknowns (fine only through its thickness), and the estimate is close to the real mesh."""
    from femsolver.study import StudySettings, estimate_stack, run_study
    cases = [("hex", 2.5e-3, 2, 4.0 - 1.0j, "conforming", 0.005, 0.006), ("prism", 2.5e-3, 2, 4.0 - 1.0j, "conforming", 0.006, 0.006),
             ("hex", 5e-3, 1, 20.0 - 2.0j, "anisotropic", 0.01, 0.02)]
    for kind, c, n, eps, avg, tol_s, tol_eps in cases:
        t = c if n > 1 else 0.3e-3
        s = StudySettings(adaptive=False, order=1, eps_solid=eps, cells_thick=n, n_freq=4, check_points=2, rcs_angle_points=31, mesher=kind,
                          averaging=avg, field_maps=kind == "hex")
        res = run_study(_solid_cell(c, t), s)
        f, S, d = res["freqs"], res["S"], res["thickness_m"]
        r11, r21 = layered_sparams(f, A, [(d, eps, 1)])
        err = max(np.abs(S[:, 0, 0] - r11).max(), np.abs(S[:, 1, 0] - r21).max())
        e_eps = np.abs(res["eps1"] / eps - 1).max()
        est = estimate_stack([{"cell_mm": [c * 1e3, c * 1e3, t * 1e3], "cells_thick": n, "box_filled": True,
                               "materials": [{"eps": [eps.real, eps.imag]}]}], s)["unknowns"]
        print(f"    {kind} {avg} {d * 1e3:.2f} mm: {res['unknowns']} unknowns (estimate {est}), {res['tets']} {res['elements']}, "
              f"|dS| {err:.4f}, eps {e_eps:.2%}")
        assert res["mesher"] == kind and err < tol_s and e_eps < tol_eps
        assert 0.7 < est / res["unknowns"] < 1.4
        if kind == "hex" and avg == "anisotropic":
            assert res["unknowns"] < 60_000                      # gmsh would need ~5 M unknowns for this film
        if res["fields"]:
            a = res["fields"]["at"][0]
            assert abs(a["absorbed"] - a["A_sparams"]) < 0.005    # field maps integrate the brick solution exactly


def test_empty_guide_on_bricks():
    """The empty-guide test on bricks: neither the wave port nor the PML reflects measurably."""
    from femsolver.study import StudySettings, empty_guide
    out = empty_guide(StudySettings(adaptive=False, order=1, averaging="anisotropic", n_freq=3, gap_auto=False, gap_mm=15.0, pml_mm=20.0, mesher="hex"))
    for term, r in out["results"].items():
        print(f"    {term}: worst |S11| {r['worst_S11_dB']:.1f} dB, {r['unknowns']} unknowns")
        assert r["worst_S11_dB"] < -45 and max(abs(v) for v in r["S21_err_dB"]) < 0.05


def test_short_air_lines_with_port_modes():
    """The automatic air line on a grid (gap_rule: only the first mode the ports do not treat exactly must decay): an
    off-centre post (strong evanescent TE20) gives the same S with 14.5 mm lines and 6 port modes as with 51.5 mm;
    with 1 port mode the short line is clearly wrong."""
    from femsolver.study import StudySettings, required_gap_mm
    g_short = required_gap_mm(StudySettings(adaptive=False, order=1, averaging="anisotropic", mesher="hex")) * 1e-3
    assert abs(g_short - 0.0145) < 1e-9
    F = np.linspace(8.2, 12.4, 4) * 1e9
    t, px, eps = 0.006, (0.004, 0.010), 10.0 - 0.5j

    def run(kind, h, g, pm):
        xs = axis_coords([0, px[0], px[1], A], lambda lo, hi: h)
        ys = axis_coords([0, B], lambda lo, hi: h)
        zs = axis_coords([0, g, g + t, 2 * g + t], lambda lo, hi: h if lo >= g - 1e-9 and hi <= g + t + 1e-9 else 1e-3)
        m = grid_mesh(kind, xs, ys, zs)
        c = m.centroids
        post = (c[:, 2] > g) & (c[:, 2] < g + t) & (c[:, 0] > px[0]) & (c[:, 0] < px[1])
        wg = RectWaveguide(m, np.where(post, eps, 1.0), port_modes=pm)
        return deembed(F, A, np.array([wg.sparams(f) for f in F]), g, g)
    for kind, h in (("hex", 0.75e-3), ("voxel", 1e-3)):
        ref = run(kind, h, 0.0515, 6)
        d6, d1 = np.abs(run(kind, h, g_short, 6) - ref).max(), np.abs(run(kind, h, g_short, 1) - ref).max()
        print(f"    {kind}: 14.5 mm lines, |dS| vs 51.5 mm: {d6:.4f} with 6 port modes, {d1:.4f} with 1")
        assert d6 < 0.005 and d1 > 3 * d6


def test_mesher_guards():
    """Bricks and prisms are lowest order; conforming objects need tetrahedra."""
    from femsolver.study import StudySettings, check_mesher
    for bad in (dict(mesher="hex", order=2), dict(mesher="prism", order=3)):
        try:
            check_mesher(StudySettings(**bad))
        except ValueError:
            continue
        raise AssertionError(bad)
    check_mesher(StudySettings(adaptive=False, averaging="anisotropic", mesher="voxel", order=3))


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"PASS  {name}  ({time.time() - t0:.1f} s)", flush=True)
