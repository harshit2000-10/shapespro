"""Lossy metal walls (study setting `wall_metal`): a surface-impedance (Leontovich) boundary on the waveguide walls, the
one-port short and the Floquet backing plate. Run with `python tests/test_walls.py` or `pytest`."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from femsolver import C0, layered_sparams  # noqa: E402
from femsolver.floquet import FloquetCell  # noqa: E402
from femsolver.mesh import box_mesh, grid_coords  # noqa: E402
from femsolver.waveguide import ETA0, RectWaveguide, surface_impedance, te10_wall_attenuation  # noqa: E402

A, B = 0.02286, 0.01016   # WR-90
FREQS = np.array([8.2, 10.3, 12.4]) * 1e9


def _zs(sigma, rough=0.0):
    return lambda f: surface_impedance(f, sigma, rough)


def test_surface_impedance_and_roughness():
    """Z_s = (1 + j) / (sigma delta); the Hammerstad factor is 1 for a smooth wall and tends to 2 for a rough one."""
    f, sig = 10e9, 5.8e7
    delta = 1 / np.sqrt(np.pi * f * 4e-7 * np.pi * sig)
    z = surface_impedance(f, sig)
    assert abs(z.real - 1 / (sig * delta)) < 1e-12 and abs(z.imag - z.real) < 1e-15
    assert abs(surface_impedance(f, sig, 100e-6).real / z.real - 2) < 1e-3
    assert abs(surface_impedance(f, sig, delta).real / z.real - (1 + 2 / np.pi * np.arctan(1.4))) < 1e-12


def test_empty_guide_wall_loss_matches_analytic():
    """An empty WR-90 with copper (and with poorly conducting, 1e5 S/m) walls loses the analytic TE10 attenuation
    (Pozar 3.96) within 3 %, whether every wall or only a middle section is lossy; S stays reciprocal."""
    L, h = 0.08, 1.6e-3
    z1, z2 = 0.016, 0.064
    m = box_mesh(grid_coords([0, A], h), grid_coords([0, B], h), np.unique(np.r_[grid_coords([0, L], h), z1, z2]))
    pec = RectWaveguide(m)
    S0 = {f: pec.sparams(f) for f in FREQS}
    for span, length in ((None, L), ((z1, z2), z2 - z1)):
        for sig in (1e5, 5.8e7):
            wg = RectWaveguide(m, walls=(_zs(sig), span))
            for f in FREQS:
                S = wg.sparams(f)
                fem = 20 * np.log10(abs(S0[f][1, 0]) / abs(S[1, 0]))
                ana = 8.685889638 * te10_wall_attenuation(f, A, B, sig) * length
                print(f"    {'all walls' if span is None else 'section'} sigma {sig:.0e} {f / 1e9:.1f} GHz: "
                      f"{fem:.5f} dB, analytic {ana:.5f} dB")
                assert abs(fem / ana - 1) < 0.03
                assert abs(S[0, 1] - S[1, 0]) < 1e-12


def _holder_loss(f, eps, t, sig):
    """Fraction of the incident TE10 power lost in the walls of a holder filled with a lossless slab (eps, length t)
    between air lines: 1/2 R_s integral(|H_t|^2) over the walls with the exact standing-wave field of the PEC holder
    (the perturbation method), divided by the incident power a b beta0 / (4 w mu0) of a unit-amplitude wave."""
    w, mu = 2 * np.pi * f, 4e-7 * np.pi
    k0, kc = w / C0, np.pi / A
    b0, b1 = np.sqrt(k0**2 - kc**2), np.sqrt(eps * k0**2 - kc**2)
    gam = layered_sparams([f], A, [(t, eps, 1)])[0][0]          # S11 on the slab face
    # E_y = sin(pi x / a) (p e^{-j b1 z} + q e^{j b1 z}): E_y and H_x continuous at the face z = 0
    s, d = 1 + gam, b0 / b1 * (1 - gam)
    p, q = (s + d) / 2, (s - d) / 2
    z = np.linspace(0, t, 4001)
    E = p * np.exp(-1j * b1 * z) + q * np.exp(1j * b1 * z)
    Hf = p * np.exp(-1j * b1 * z) - q * np.exp(1j * b1 * z)
    hz2, hx2 = (kc / (w * mu))**2 * np.abs(E)**2, (b1 / (w * mu))**2 * np.abs(Hf)**2
    rs = surface_impedance(f, sig).real
    per_z = 0.5 * rs * (2 * B * hz2 + 2 * (A / 2) * (hx2 + hz2))   # narrow walls: H_z; broad walls: H_x and H_z
    return np.trapezoid(per_z, z) / (A * B * b0 / (4 * w * mu))


def test_filled_holder_loss_matches_perturbation():
    """A lossless dielectric slab whose holder walls are lossy: the power the walls absorb equals the perturbation
    integral of 1/2 R_s |H_t|^2 over them with the slab's exact standing-wave field (not a uniform alpha: H_x and H_z
    peak at different places in a resonant slab)."""
    g, t, eps, sig, h = 0.010, 0.010, 4.0, 1e5, 2.0e-3            # order 2 (order 1 at 0.7 mm: within 3 % too)
    F = np.linspace(8.2, 12.4, 5) * 1e9
    zs = np.unique(np.r_[grid_coords([0, 2 * g + t], h), g, g + t])
    m = box_mesh(grid_coords([0, A], h), grid_coords([0, B], h), zs)
    slab = (m.centroids[:, 2] > g) & (m.centroids[:, 2] < g + t)
    er = np.where(slab, eps, 1.0)
    S_pec = np.array([RectWaveguide(m, er, order=2).sparams(f) for f in F])
    S_met = np.array([RectWaveguide(m, er, order=2, walls=(_zs(sig), (g, g + t))).sparams(f) for f in F])
    absorbed = lambda S: 1 - np.abs(S[:, 0, 0])**2 - np.abs(S[:, 1, 0])**2      # noqa: E731
    fem = absorbed(S_met) - absorbed(S_pec)
    ana = np.array([_holder_loss(f, eps, t, sig) for f in F])
    print("    absorbed by the walls: FEM " + " ".join(f"{v:.5f}" for v in fem) + ", perturbation "
          + " ".join(f"{v:.5f}" for v in ana))
    assert np.all(np.abs(fem / ana - 1) < 0.04)


def test_floquet_backing_plate():
    """A bare metal plate under a plane wave absorbs 1 - |(Z_s - eta) / (Z_s + eta)|^2 (eta = eta0 / cos(theta) for TE,
    eta0 cos(theta) for TM); a PEC plate absorbs nothing."""
    d, g = 5e-3, 10e-3
    m = box_mesh(grid_coords([0, d], 1.25e-3), grid_coords([0, d], 1.25e-3), grid_coords([0, g], 0.5e-3))
    f, sig = 10e9, 1e5
    cell = FloquetCell(m, terminate="short", backing_zs=_zs(sig)).set_sample(g / 2, g)
    z = surface_impedance(f, sig)
    for th in (0.0, 45.0):
        r = cell.solve(f, theta_deg=th)
        c = np.cos(np.radians(th))
        exact = [1 - abs((z - e) / (z + e))**2 for e in (ETA0 / c, ETA0 * c)]
        print(f"    {th:g} deg: A {r['A'][0]:.3e} / {r['A'][1]:.3e}, exact {exact[0]:.3e} / {exact[1]:.3e} (TE / TM)")
        assert np.all(np.abs(r["A"] - exact) < 1e-4)
    pec = FloquetCell(m, terminate="short").set_sample(g / 2, g).solve(f)
    assert np.all(np.abs(pec["A"]) < 1e-4)


def _solid_cell(c, t):
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float) * [c, c, t]
    F = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6],
         [3, 0, 4], [3, 4, 7]]
    return V[np.array(F)]


def test_study_with_metal_walls():
    """End to end: a study with aluminium walls reports them, absorbs a little more than with PEC walls and raises
    NRW's eps'' by about the conductor loss; poor conductors are refused."""
    from femsolver.study import StudySettings, check_walls, run_study, wall_sigma
    c = 2.5e-3
    base = dict(eps_solid=3.0 - 0.0j, cells_thick=4, n_freq=3, check_metal_backed=False, rcs_angle_points=31, adaptive=False, order=1,
                mesher="hex", averaging="conforming", field_maps=False)
    r0 = run_study(_solid_cell(c, c), StudySettings(**base))
    r1 = run_study(_solid_cell(c, c), StudySettings(**base, wall_metal="custom", wall_sigma=2e5))
    w = r1["walls"]
    assert r0["walls"] is None and w["sigma"] == 2e5 and w["empty_loss_db"] > 0
    A0 = 1 - np.abs(r0["S"][:, 0, 0])**2 - np.abs(r0["S"][:, 1, 0])**2
    A1 = 1 - np.abs(r1["S"][:, 0, 0])**2 - np.abs(r1["S"][:, 1, 0])**2
    de = r1["eps1"].imag - r0["eps1"].imag                       # NRW eps'' (negative imaginary part: loss)
    print(f"    A {A0.mean():.5f} -> {A1.mean():.5f}; NRW eps'' changes by {-de.mean():.2e}; "
          f"empty holder {w['empty_loss_db']:.4f} dB")
    assert np.all(A1 - A0 > 1e-4) and np.all(-de > 0)
    for bad in (dict(wall_metal="custom", wall_sigma=1e3), dict(wall_metal="tin")):
        try:
            wall_sigma(StudySettings(**bad))
        except ValueError:
            continue
        raise AssertionError(bad)
    try:
        check_walls(StudySettings(adaptive=False, averaging="anisotropic", wall_metal="custom", wall_sigma=1e3))
    except ValueError:
        pass
    else:
        raise AssertionError("a poor conductor as the wall metal")
    check_walls(StudySettings(adaptive=False, order=1, averaging="anisotropic", wall_metal="copper"))


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"PASS  {name}  ({time.time() - t0:.1f} s)", flush=True)
