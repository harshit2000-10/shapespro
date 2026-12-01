"""Bloch band structure of periodic cells (femsolver.bandstructure)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from femsolver.bandstructure import BlochCell, band_structure, homogenization_limits, k_path  # noqa: E402
from femsolver.constants import C0  # noqa: E402
from femsolver.mesh import box_mesh  # noqa: E402

L = 5e-3


def test_homogeneous_cell_folded_light_lines():
    """eps = 4: the bands are the light lines f = c |k + G| / (2 pi n) folded into the zone."""
    m = box_mesh(*(np.linspace(0, L, 5) for _ in range(3)))
    G = [np.array(g) - 1 for g in np.ndindex(3, 3, 3)]
    for o, tol in ((2, 3e-3), (3, 1e-4)):
        cell = BlochCell(m, 4.0, 1.0, order=o)
        for k in ([0, 0, 0], [0, 0, 0.5 * np.pi / L], [0.3 * np.pi / L, 0, np.pi / L]):
            f, _, _ = cell.bands(np.array(k), 6)
            ex = np.sort([C0 * np.linalg.norm(np.array(k) + 2 * np.pi / L * g) / (4 * np.pi) for g in G for _ in (0, 1)])
            ex = ex[ex > 0]
            dyn = f[f > 1e-3 * f.max()]                             # Gamma also has 3 static (uniform-field) modes
            assert len(f) - len(dyn) == (3 if not np.any(k) else 0)
            assert np.abs(dyn / ex[:len(dyn)] - 1).max() < tol, (o, k, f / 1e9, ex / 1e9)


def test_layered_crystal_stop_band():
    """1-D crystal (eps 9 / 1, half and half along z): exact Bloch dispersion and stop band."""
    from scipy.optimize import brentq
    n1, n2, d = 3.0, 1.0, L / 2
    m = box_mesh(np.linspace(0, L, 3), np.linspace(0, L, 3), np.linspace(0, L, 9))
    cell = BlochCell(m, np.where(m.centroids[:, 2] < d, n1 ** 2, n2 ** 2), 1.0, order=3)
    res = band_structure(cell, "G-Z", n_k=12, n_bands=6)
    lim = homogenization_limits(res)

    def disp(f, kz):
        w = 2 * np.pi * f / C0
        return np.cos(kz * L) - (np.cos(w * n1 * d) * np.cos(w * n2 * d)
                                 - 0.5 * (n1 / n2 + n2 / n1) * np.sin(w * n1 * d) * np.sin(w * n2 * d))
    fs = np.linspace(1e8, 40e9, 8000)
    v = disp(fs, np.pi / L)
    edges = [brentq(disp, fs[j], fs[j + 1], args=(np.pi / L,)) for j in range(len(fs) - 1) if v[j] * v[j + 1] < 0][:2]
    print(f"    stop band {lim['gap'][0] / 1e9:.4f}-{lim['gap'][1] / 1e9:.4f} GHz, exact {edges[0] / 1e9:.4f}-{edges[1] / 1e9:.4f}; "
          f"eps_eff {lim['eps_eff']:.4f} (layers in parallel: 5)")
    assert np.allclose(lim["gap"], edges, rtol=1e-4)
    assert abs(lim["eps_eff"] - 5.0) < 0.01                       # E across the layers: arithmetic mean
    assert lim["f_limits"]["0.01"] < lim["f_limits"]["0.05"] < lim["f_edge"]


def test_path_and_lattice_cell():
    ks, ds, ticks = k_path("Z-G-X-M-G-R", (L, L, L), 6)
    assert [t[1] for t in ticks] == ["Z", "Γ", "X", "M", "Γ", "R"] and np.all(np.diff(ds) > 0)
    assert np.allclose(ks[0], [0, 0, np.pi / L]) and np.allclose(ks[-1], [np.pi / L] * 3)
    # a study Part: the PLA gyroid cell's long-wavelength eps from the band slope ~ the cell homogenization
    from femsolver.bandstructure import lattice_cell
    from femsolver.shape_io import read_shape
    from femsolver.study import Material, Part, StudySettings
    here = os.path.dirname(__file__)
    stl = os.path.join(here, "..", "..", "ShapeSpro", "examples", "n top gyroid_30k.stl")
    if not os.path.isfile(stl):
        return
    tri, _ = read_shape(stl)
    part = Part(bodies=[(np.asarray(tri) * 1e-3, Material("PLA", 2.7 - 0.03j))])
    cell = lattice_cell(part, StudySettings(adaptive=False, averaging="anisotropic", order=2), epc=6)
    res = band_structure(cell, "G-Z", n_k=6, n_bands=4)
    lim = homogenization_limits(res)
    print(f"    nTop gyroid, PLA: eps_eff from the bands {lim['eps_eff']:.3f} (conforming cell 1.419), "
          f"first band within 1 % up to {lim['f_limits']['0.01'] and lim['f_limits']['0.01'] / 1e9}")
    assert abs(lim["eps_eff"] - 1.42) < 0.06
    assert lim["f_limits"]["0.01"] is None or lim["f_limits"]["0.01"] > 12.4e9


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"PASS  {name}  ({time.time() - t0:.1f} s)", flush=True)
