"""The optional PML behind port 2 (waveguide.RectWaveguide terminate="pml", study.pml_plan / empty_guide).
Run with `python tests/test_pml.py` or `pytest`."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from femsolver import C0  # noqa: E402
from femsolver.gmsh_io import box_sample, waveguide_with_sample  # noqa: E402
from femsolver.study import StudySettings, empty_guide, pml_plan  # noqa: E402
from femsolver.waveguide import RectWaveguide, deembed, layered_sparams  # noqa: E402

A, B = 0.02286, 0.01016   # WR-90
FREQS = np.array([8.2, 10.3, 12.4]) * 1e9


def _beta_min():
    k0 = 2 * np.pi * FREQS[0] / C0
    return np.sqrt(k0**2 - (np.pi / A)**2)


def test_pml_slab_matches_analytic():
    """A lossy dielectric slab with the PML behind it gives the exact layered-slab S11 and S21."""
    from femsolver.waveguide import pml_alpha_max
    g, t, eps, d, h = 0.015, 0.004, 4.0 - 0.4j, 0.020, 1.0e-3
    L = 2 * g + t
    mesh, in_s = waveguide_with_sample(A, B, L, box_sample(0, 0, g, A, B, t), h_air=h, h_sample=h / 2, tail=(d, h))
    eps_t = np.where(in_s, eps, 1.0)
    wg = RectWaveguide(mesh, eps_r=eps_t, order=1, port_modes=4, terminate="pml", pml=(L, d, pml_alpha_max(_beta_min(), d, 1e-3)))
    S = deembed(FREQS, A, np.array([wg.sparams_x(f)[0] for f in FREQS]), g, g)
    ref = layered_sparams(FREQS, A, [(t, eps, 1.0)])
    err11 = np.abs(S[:, 0, 0] - ref[0]).max()
    err21 = np.abs(S[:, 1, 0] - ref[1]).max()
    assert err11 < 0.02 and err21 < 0.02, (err11, err21)
    # port 2 is driven from the plane where the PML starts: S12 and S22 are solved, not copied
    err22, rec = np.abs(S[:, 1, 1] - ref[0]).max(), np.abs(S[:, 0, 1] - S[:, 1, 0]).max()
    assert err22 < 0.02 and rec < 2e-3, (err22, rec)
    assert not np.allclose(S[:, 1, 1], S[:, 0, 0], atol=1e-6)


def test_pml_port2_on_an_asymmetric_stack():
    """Two different layers (lossy, then low-loss): S22 differs from S11 by 0.7. With the PML behind the stack, the
    S22 and S12 of the sheet drive match the exact reversed stack as well as a real wave port 2 does, and an empty
    guide has S22 = 0 (the sheet launches a unit wave)."""
    from femsolver.mesh import box_mesh
    from femsolver.waveguide import pml_alpha_max
    g, t1, t2, d = 0.015, 0.003, 0.003, 0.020
    e1, e2 = 6.0 - 2.0j, 2.0 - 0.01j
    L = 2 * g + t1 + t2
    xs, ys = np.linspace(0, A, 11), np.linspace(0, B, 5)
    zs = np.r_[np.linspace(0, g, 8), np.linspace(g, g + t1, 6)[1:], np.linspace(g + t1, g + t1 + t2, 4)[1:],
               np.linspace(g + t1 + t2, L, 8)[1:]]
    ref = layered_sparams(FREQS, A, [(t1, e1, 1.0), (t2, e2, 1.0)])
    rev = layered_sparams(FREQS, A, [(t2, e2, 1.0), (t1, e1, 1.0)])
    assert np.abs(rev[0] - ref[0]).max() > 0.5                         # the test discriminates
    out = {}
    for term in ("port", "pml"):
        z = np.r_[zs, np.linspace(L, L + d, 11)[1:]] if term == "pml" else zs
        mesh = box_mesh(xs, ys, z)
        zc = mesh.centroids[:, 2]
        eps = np.where((zc > g) & (zc < g + t1), e1, np.where((zc > g + t1) & (zc < g + t1 + t2), e2, 1.0))
        kw = dict(terminate="pml", pml=(L, d, pml_alpha_max(_beta_min(), d, 1e-3))) if term == "pml" else {}
        wg = RectWaveguide(mesh, eps_r=eps, order=2, **kw)
        S = deembed(FREQS, A, np.array([wg.sparams_x(f)[0] for f in FREQS]), g, g)
        assert np.allclose(np.array([wg.sparams(f) for f in FREQS[:1]]), np.array([wg.sparams_x(f)[0] for f in FREQS[:1]]))
        out[term] = (np.abs(S[:, 0, 0] - ref[0]).max(), np.abs(S[:, 1, 0] - ref[1]).max(), np.abs(S[:, 1, 1] - rev[0]).max(),
                     np.abs(S[:, 0, 1] - ref[1]).max(), np.abs(S[:, 0, 1] - S[:, 1, 0]).max())
        if term == "pml":
            a2 = 1 - np.abs(S[:, 1, 1])**2 - np.abs(S[:, 0, 1])**2
            a2_ref = 1 - np.abs(rev[0])**2 - np.abs(rev[1])**2
            assert np.abs(a2 - a2_ref).max() < 0.01, (a2, a2_ref)
            empty = RectWaveguide(mesh, eps_r=1.0, order=2, **kw)
            S0 = np.array([empty.sparams_x(f)[0] for f in FREQS])
            assert np.abs(S0[:, 1, 1]).max() < 0.01 and np.abs(np.abs(S0[:, 0, 1]) - 1).max() < 0.01, S0
            out["empty"] = np.abs(S0[:, 1, 1]).max()
    print("    |S11|, |S21|, |S22|, |S12| errors and |S12 - S21|: wave port " + ", ".join(f"{v:.4f}" for v in out["port"])
          + "; PML " + ", ".join(f"{v:.4f}" for v in out["pml"]) + f"; empty guide |S22| {out['empty']:.4f}")
    assert max(out["pml"][:4]) < 0.015 and out["pml"][4] < 2e-3, out["pml"]
    assert out["pml"][2] < out["port"][2] + 0.005, out


def test_empty_guide_both_terminations():
    """With no sample, neither the wave port nor the PML reflects measurably (|S11| < -45 dB) and S21 = 1."""
    s = StudySettings(adaptive=False, order=1, averaging="anisotropic", n_freq=3, gap_auto=False, gap_mm=15.0, pml_mm=20.0)
    assert abs(pml_plan(s)[0] - 0.020) < 1e-12
    out = empty_guide(s)
    for term in ("port", "pml"):
        r = out["results"][term]
        assert r["worst_S11_dB"] < -45, (term, r["S11_dB"])
        assert max(abs(v) for v in r["S21_err_dB"]) < 0.02, (term, r["S21_err_dB"])
        assert max(abs(v) for v in r["S21_phase_deg"]) < 0.5, (term, r["S21_phase_deg"])


def test_pml_auto_thickness():
    """Auto thickness: a third of the longest TE10 guide wavelength (61 mm at 8.2 GHz in WR-90)."""
    d, amax = pml_plan(StudySettings(adaptive=False, order=1, averaging="anisotropic"))
    lam_g = 2 * np.pi / _beta_min()
    assert abs(d - lam_g / 3) < 1e-9 and amax > 0


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t = time.time()
            fn()
            print(f"PASS  {name} ({time.time() - t:.1f} s)")
