"""Tests for the physical-optics RCS model and metal-backed (shorted) waveguide FEM."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from femsolver import C0, RectWaveguide, box_mesh, grid_coords  # noqa: E402
from femsolver.rcs import metal_backed_reflection, plate_rcs  # noqa: E402
from femsolver.waveguide import _propagation_constant, shorted_layer_reflection  # noqa: E402

A, B = 0.02286, 0.01016
FREQS = np.linspace(8.2e9, 12.4e9, 5)


def shorted_guide_reflection(freqs, eps, d, mu=1.0):
    return shorted_layer_reflection(freqs, A, eps, d, mu)


def test_reflection_limits():
    th = np.array([0.0, 20.0, 45.0, 70.0])
    for pol in ("TE", "TM"):
        assert np.allclose(metal_backed_reflection(FREQS, 3 - 0.5j, 0.0, th, pol), -1)     # bare metal
        assert np.allclose(np.abs(metal_backed_reflection(FREQS, 3.0, 0.004, th, pol)), 1)  # lossless: |G| = 1
        assert np.all(np.abs(metal_backed_reflection(FREQS, 3 - 0.5j, 0.004, th, pol)) < 1)
    assert np.allclose(metal_backed_reflection(FREQS, 3 - 0.5j, 0.004, 0.0, "TE"),
                       metal_backed_reflection(FREQS, 3 - 0.5j, 0.004, 0.0, "TM"))
    # quarter-wave layer on metal looks like an open circuit at normal incidence: Gamma = +1
    f, eps = 10e9, 4.0
    d = C0 / f / (4 * np.sqrt(eps))
    assert np.allclose(metal_backed_reflection(f, eps, d, 0.0), 1.0)


def test_te_plane_wave_equals_te10_waveguide():
    """TE10 = two plane waves at sin(theta) = kc/k0 with E normal to the plane of incidence."""
    eps, d = 2.2 - 0.4j, 0.006
    k0 = 2 * np.pi * FREQS / C0
    theta = np.degrees(np.arcsin((np.pi / A) / k0))
    plane = np.array([metal_backed_reflection(f, eps, d, t, "TE")[0, 0] for f, t in zip(FREQS, theta)])
    assert np.allclose(plane, shorted_guide_reflection(FREQS, eps, d), atol=1e-12)


def test_plate_rcs_formula():
    f, L = 10e9, 0.18
    lam = C0 / f
    assert np.isclose(plate_rcs(f, L, L, 0.0)[0, 0], 4 * np.pi * L**4 / lam**2)
    null = np.degrees(np.arcsin(lam / (2 * L)))        # first null: k L sin(theta) = pi
    assert plate_rcs(f, L, L, null)[0, 0] < 1e-20 * plate_rcs(f, L, L, 0.0)[0, 0] + 1e-25


def test_shorted_waveguide_fem_matches_analytic():
    """FEM with terminate='short' (metal right behind the sample) vs the exact formula."""
    z1, d = 0.015, 0.005
    eps = 4.0 - 1.0j
    h = A / 10
    mesh = box_mesh(grid_coords([0, A], h), grid_coords([0, B], h), grid_coords([0, z1, z1 + d], h))
    in_slab = mesh.centroids[:, 2] > z1
    wg = RectWaveguide(mesh, eps_r=np.where(in_slab, eps, 1.0), order=2, terminate="short")
    s11 = np.array([wg.solve(f)[0] for f in FREQS])
    beta = _propagation_constant((2 * np.pi * FREQS / C0)**2 - (np.pi / A)**2)
    s11 *= np.exp(2j * beta * z1)                     # reference plane onto the sample face
    assert np.abs(s11 - shorted_guide_reflection(FREQS, eps, d)).max() < 3e-3


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"PASS  {name}  ({time.time() - t0:.1f} s)", flush=True)
