"""Round trip: FEM S-parameters of a known slab -> NRW extraction -> same eps_r, mu_r.

Uses nrw() from ../../nrw_conductivity.py, the extraction applied to measured
VNA data, so this checks that the solver and the measurement pipeline share
conventions (e^{+jwt}, eps = eps' - j eps'', reference planes at the ports).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))     # nrw_conductivity.py sits beside the ShapeSpro folder

from femsolver import RectWaveguide, box_mesh, grid_coords, layered_sparams  # noqa: E402
from nrw_conductivity import nrw  # noqa: E402

A, B = 0.02286, 0.01016                      # WR-90
Z1, Z2, L = 0.015, 0.020, 0.035              # 5 mm sample, 15 mm air on each side
EPS, MU = 6.0 - 1.5j, 1.4 - 0.3j
FREQS = np.linspace(8.2e9, 12.4e9, 9)


def extract(s11, s21):
    return nrw(FREQS, s11, s21, d=Z2 - Z1, inv_lc2=1 / (2 * A)**2, L1=Z1, L2=L - Z2)


def test_nrw_recovers_material_from_exact_sparams():
    s11, s21 = layered_sparams(FREQS, A, [(Z1, 1, 1), (Z2 - Z1, EPS, MU), (L - Z2, 1, 1)])
    eps, mu = extract(s11, s21)
    assert np.allclose(eps, EPS, rtol=1e-8) and np.allclose(mu, MU, rtol=1e-8)


def fem_extraction_errors(order, h, z_refine=1):
    mesh = box_mesh(grid_coords([0, A], h), grid_coords([0, B], h), grid_coords([0, Z1, Z2, L], h / z_refine))
    in_slab = (mesh.centroids[:, 2] > Z1) & (mesh.centroids[:, 2] < Z2)
    wg = RectWaveguide(mesh, eps_r=np.where(in_slab, EPS, 1.0), mu_r=np.where(in_slab, MU, 1.0), order=order)
    eps, mu = extract(*wg.sweep(FREQS))
    eps_err, mu_err = np.abs(eps / EPS - 1).max(), np.abs(mu / MU - 1).max()
    print(f"    order {order}, {wg.n_free} unknowns: max relative error eps {eps_err:.2%}, mu {mu_err:.2%}")
    return eps_err, mu_err


def test_nrw_recovers_material_from_fem_sparams():
    # Order 1, converging ~h^2: h = a/14, a/20, a/28 give mu errors 6.6%, 4.0%, 1.9%
    # (NRW is most sensitive in mu).
    eps_err, mu_err = fem_extraction_errors(1, A / 20, z_refine=2)
    assert eps_err < 0.02 and mu_err < 0.05
    # Order 2 with fewer unknowns: ~0.2%.
    eps_err, mu_err = fem_extraction_errors(2, A / 10)
    assert eps_err < 0.005 and mu_err < 0.005


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"PASS  {name}  ({time.time() - t0:.1f} s)", flush=True)
