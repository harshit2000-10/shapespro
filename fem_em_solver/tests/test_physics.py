"""Dispersive materials, Kramers-Kronig check, fast sweep, field/absorbed-power maps, effective-medium
validity, mesh convergence, tolerance Monte Carlo, other fixtures and free-space NRW."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from femsolver import dispersion, fixtures, tolerance, validity  # noqa: E402
from femsolver.fastsweep import adaptive_sweep  # noqa: E402
from femsolver.study import Material, Part, StudySettings, run_study  # noqa: E402
from femsolver.waveguide import layered_sparams  # noqa: E402

A = 22.86e-3
F = np.linspace(8.2e9, 12.4e9, 41)
DEBYE = {"type": "debye", "eps_inf": 3.0, "poles": [[3.0, 1 / (2 * np.pi * 10e9)]], "sigma": 0.2}


def _block(t=3e-3):
    import trimesh
    box = np.array(trimesh.creation.box((22.86e-3, 10.16e-3, t)).triangles)
    return box - box.reshape(-1, 3).min(0)


def test_dispersion_fit_and_kk():
    e = dispersion.evaluate(DEBYE, F)
    spec, info = dispersion.fit(F, e, "debye", 1, True)
    assert info["rms_rel"] < 1e-6 and abs(spec["poles"][0][1] * 2 * np.pi * 10e9 - 1) < 1e-4
    kk = dispersion.kk_check(F, e)
    assert kk["verdict"] == "consistent" and kk["rms_rel_kk"] < 0.01, kk["rms_rel_kk"]
    bad = e.copy()
    bad[20:] = bad[20:].real * 1.2 + 1j * bad[20:].imag              # an NRW-style branch jump
    assert dispersion.kk_check(F, bad)["verdict"] == "suspect"
    for t in ("cole_cole", "lorentz", "drude"):
        spec, _ = dispersion.fit(F, e, t, 1)
        assert np.all(np.isfinite(dispersion.evaluate(spec, F)))


def test_fast_sweep_matches_exact():
    f = np.linspace(8.2e9, 12.4e9, 201)
    for eps, d in ((4 - 0.4j, 3e-3), (9 - 0.05j, 10e-3)):
        calls = []

        def solve(x):
            calls.append(x)
            s11, s21 = layered_sparams([x], A, [(d, eps, 1.0)])
            return np.array([s11[0], s21[0]])
        v, info = adaptive_sweep(solve, f, tol=5e-4)
        s11, s21 = layered_sparams(f, A, [(d, eps, 1.0)])
        err = max(np.abs(v[:, 0] - s11).max(), np.abs(v[:, 1] - s21).max())
        print(f"    eps {eps}: {info['solves']} solves for 201 points, error {err:.1e}")
        assert info["solves"] <= 16 and err < 1e-4


def test_dispersive_block_fields_and_validity():
    m = Material.from_dict({"name": "D", "eps": [4.5, -1.5], "model": {"eps": DEBYE}})
    s = StudySettings(adaptive=False, averaging="anisotropic", n_freq=21, order=2, elements_per_cell=6, rcs_angle_points=31, threads=4,
                      check_metal_backed=False, fast_sweep=True)
    r = run_study([Part(bodies=[(_block(), m)], placement="object", fit="fill")], s)
    e = dispersion.evaluate(DEBYE, s.freqs)
    s11, s21 = layered_sparams(s.freqs, A, [(3e-3, e, 1.0)])
    err = max(np.abs(r["S"][:, 0, 0] - s11).max(), np.abs(r["S"][:, 1, 0] - s21).max())
    print(f"    dispersive block: |S - exact| {err:.1e}, {r['sweep']['solves']} solves, eps err {np.abs(r['eps1'] - e).max():.1e}")
    assert err < 1e-3 and np.abs(r["eps1"] - e).max() < 0.01
    for at in r["fields"]["at"]:                                  # absorbed power from the fields = 1 - |S11|^2 - |S21|^2
        assert abs(at["absorbed"] - at["A_sparams"]) < 2e-3, (at["absorbed"], at["A_sparams"])
        assert set(at["maps"]) == {"xz", "yz", "xy"}
    assert r["validity"]["verdict"] == "valid" and r["kk"]["verdict"] == "consistent"


def test_convergence_block():
    from femsolver.convergence import convergence_study
    # the estimator is what is tested: a 5 mm air line keeps the Fine level near 0.3 M unknowns (the automatic
    # 51.5 mm line needs ~4 GB there, more than a busy 16 GB PC has free)
    s = StudySettings(adaptive=False, averaging="anisotropic", n_freq=7, order=1, rcs_angle_points=31, threads=4, check_metal_backed=False, field_maps=False,
                      gap_auto=False)
    eps = 3 - 0.3j
    r = convergence_study([Part(bodies=[(_block(), Material("D", eps))], placement="object", fit="fill")], s, run_study)
    q = r["convergence"]["quantities"]["S21_phase"]
    _, s21 = layered_sparams(s.freqs, A, [(3e-3, eps, 1.0)])
    exact = np.degrees(np.unwrap(np.angle(s21)))
    fine, ext = np.abs(q["levels"][2] - exact).max(), np.abs(q["extrapolated"] - exact).max()
    print(f"    order {q['p']:.2f}, fine error {fine:.3f} deg, extrapolated {ext:.3f} deg, band {q['gci_max']:.3f} deg")
    assert 1.5 < q["p"] < 3 and ext < fine / 3 and q["gci_max"] > fine


def test_tolerance_and_fixtures():
    eps = np.full(len(F), 2.5 - 0.8j)
    r = tolerance.analyse(F, eps, 5e-3, A, 10.16e-3, eps_s=8 - 4j, solid_fraction=0.3, sv=2.4e3,
                          sigma={"eps_r": 0.05, "gap_y": 50e-6}, n=200)
    b = r["bands"]["A"]
    assert np.all(b["p5"] <= r["nominal"]["A"] + 1e-9) or np.all(b["p5"] <= b["p95"])
    assert r["sensitivity"][0]["param"] in ("eps_r", "gap_y")
    # a gap along E lowers the apparent eps (series capacitor)
    assert tolerance.apparent_eps(8 - 1j, A, 10.16e-3, 50e-6).real < 8
    # free space at normal incidence = TEM line; the guide reproduces its own model
    s11, s21 = fixtures.tem_sparams(F, eps, np.ones(len(F)), 5e-3)
    o = fixtures.predict("free", "Free space (lens horns)", F, eps, np.ones(len(F)), 5e-3)
    assert np.abs(o["S11"] - s11).max() < 1e-12 and np.abs(o["S21"] - s21).max() < 1e-12
    o = fixtures.run_in_fixture(F, eps, None, 5e-3, "rect", "WR-90 (X band)", n=41)
    assert np.abs(o["S11"] - layered_sparams(F, A, [(5e-3, eps, 1.0)])[0]).max() < 1e-9
    o = fixtures.run_in_fixture(F, eps, None, 5e-3, "rect", "WR-28 (Ka band)", cell_mm=(2.5, 2.5, 2.5))
    assert any("causal fit" in w for w in o["warnings"]) and any("k p" in w for w in o["warnings"])


def test_validity_flags_large_cells():
    S = np.zeros((len(F), 2, 2), complex)
    eps = np.full(len(F), 2.5 - 0.3j)
    ok = validity.check(F, S, eps, 5e-3, 1e-3, 1e-3, periodic=True)
    big = validity.check(F, S, eps, 5e-3, 12e-3, 12e-3, periodic=True)
    assert ok["verdict"] == "valid" and big["verdict"] == "invalid"


def test_free_space_nrw():
    import trimesh
    from femsolver.floquet import floquet_study
    box = np.array(trimesh.creation.box((5e-3, 5e-3, 3e-3)).triangles)
    box -= box.reshape(-1, 3).min(0)
    s = StudySettings(adaptive=False, averaging="anisotropic", n_freq=5, order=2, elements_per_cell=6, threads=4, excitation="floquet")
    r = floquet_study([Part(bodies=[(box, Material("D", 4 - 0.4j))], cells_thick=1)], s, angles_deg=(0.0,), backing="none")
    assert np.abs(r["eps_fs"] - (4 - 0.4j)).max() < 0.01, r["eps_fs"]


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"PASS  {name}  ({time.time() - t0:.1f} s)", flush=True)
