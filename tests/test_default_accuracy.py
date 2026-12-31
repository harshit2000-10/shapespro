"""Regression tests for the accuracy defaults (2026-11-10): the conforming material model, element order 2 and
adaptive mesh refinement are on by default, and every adaptive run states its mesh error.

  - the defaults themselves, and the error-bar arithmetic (adaptive.Tracker / error_bars, study._extraction_bars);
  - a default waveguide run of a slab with an exact solution: the error bars of S11, S21, S12, S22, A and eps_eff
    bound the true error, no element is left longer than the wavelength rule, and the bars reach results.json,
    the health check and the written report;
  - an adaptive pass that does not fit the free memory falls back to the pass before it (after the first pass: to the chosen
    density) instead of failing the run;
  - plane-wave runs: the conforming cut of the periodic unit cell stays periodic and has the shape's volume, and it
    converges faster with the mesh density than sub-cell averaging;
  - a conforming waveguide run of a lattice whose cell is not small against the wavelength says that it is
    a quasi-static homogenization.

Run: python tests/test_default_accuracy.py   (about 6 minutes)
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from shapespro import paths  # noqa: E402,F401
from shapespro import health, report  # noqa: E402
from femsolver import adaptive as ad, layered_sparams  # noqa: E402
from femsolver import study  # noqa: E402
from femsolver.report import to_json  # noqa: E402
from femsolver.study import Material, Part, StudySettings, run_study  # noqa: E402

A_WR90 = 22.86e-3


def _box(z_mm):
    import trimesh
    return np.asarray(trimesh.creation.box(bounds=[[0, 0, 0], [10, 10, z_mm]]).triangles) * 1e-3


def _sphere_lattice(cell_mm, eps, cells_thick=2):
    import trimesh
    c = cell_mm * 1e-3
    tri = np.asarray(trimesh.creation.icosphere(subdivisions=3, radius=0.4 * c).triangles) + c / 2
    marker = np.array([[[0, 0, 0], [c, 0, 0], [0, c, 0]], [[0, 0, c], [c, c, c], [0, c, c]]])
    return [Part(bodies=[(tri, Material("lossy", eps)), (marker, Material("Air", 1.0))], placement="periodic",
                 cells_thick=cells_thick)]


def test_defaults():
    s = StudySettings()
    assert (s.averaging, s.order, s.adaptive, s.curved) == ("conforming", 2, True, True)
    assert s.adaptive_delta_s == 0.01 and s.adaptive_max_passes >= 6
    print("PASS defaults: conforming mesh, order 2 (curved interfaces), adaptive refinement to Delta S 0.01")


def test_error_bar_arithmetic():
    tr = ad.Tracker(0.01, 8, [8e9, 12e9])
    assert ad.error_bars(tr.history(), 2) is None
    tr.record(1000, 5000, [0.5, 0.2j, 0.4, 0.3j], 0.2, 1.0)
    assert ad.error_bars(tr.history(), 2) is None                      # one pass: nothing to compare
    tr.record(1500, 8000, [0.52, 0.2j, 0.4, 0.31j], 0.1, 1.0)         # changes 0.02, 0, 0, 0.01: two values per solution
    h = tr.history()
    assert np.allclose(h["change"], [0.02, 0, 0, 0.01]) and abs(h["delta_s"] - 0.02) < 1e-12
    assert np.allclose(ad.error_bars(h, 2, order=2), np.array([0.02, 0.01]) * ad.BAR_FACTOR_HIGH)
    assert np.allclose(ad.error_bars(h, 2, order=1), np.array([0.02, 0.01]) * ad.BAR_FACTOR[1])
    tr.record(1501, 8001, [0.52, 0.2j, 0.4, 0.31j], 0.1, 1.0)         # the mesh did not change: says nothing new
    assert np.allclose(tr.history()["change"], [0.02, 0, 0, 0.01])
    # a slow decay: the bars widen to the geometric-series estimate of what is still to come
    tr = ad.Tracker(1e-6, 8, [10e9])
    for k, v in enumerate((0.5, 0.6, 0.68)):                          # changes 0.1, 0.08: r = 0.8, left 0.08 * 4
        tr.record(1000 * 2**k, 1, [v], 0.1, 1.0)
    h = tr.history()
    assert abs(h["error_estimate"] - 0.32) < 1e-9
    assert np.allclose(ad.error_bars(h, 1, order=2), [0.32 * ad.BAR_FACTOR_HIGH])
    # eps = 2 a + 3 b with bars 0.1 and 0.2: |2| 0.1 sqrt(2) + |3| 0.2 sqrt(2) (both axes in quadrature, arguments summed)
    out = study._extraction_bars(lambda a, b: (2 * a + 3 * b,), [np.ones(3, complex), np.ones(3, complex)], [0.1, 0.2])
    assert np.allclose(out[0], np.sqrt(2) * 0.8)
    assert np.allclose(study._extraction_bars(lambda a, b: (2 * a + 3 * b,), [np.ones(2, complex)] * 2, [0.0, None])[0], 0)
    print("PASS error bars: last change x the order's factor, widened by the geometric estimate; linear propagation")


def test_default_run_states_its_mesh_error():
    """Lossy slab (eps 6 - 1.5j, 4 mm) filling WR-90, every setting at its default except the output sizes."""
    eps, t = 6 - 1.5j, 4e-3
    part = Part([(_box(4), Material("lossy", eps))], placement="object", fit="fill")
    log = []
    r = run_study([part], StudySettings(n_freq=5, check_metal_backed=False, field_maps=False, rcs_angle_points=21), log=log.append)
    f, S, u, h = r["freqs"], r["S"], r["uncertainty"], r["adaptive"]
    s11, s21 = layered_sparams(f, A_WR90, [(t, eps, 1)])
    true = {"S11": np.abs(S[:, 0, 0] - s11).max(), "S21": np.abs(S[:, 1, 0] - s21).max(),
            "S22": np.abs(S[:, 1, 1] - s11).max(), "S12": np.abs(S[:, 0, 1] - s21).max()}
    assert h["converged"] and len(h["passes"]) >= 2 and u and u["source"] == "adaptive" and u["converged"]
    for k, e in true.items():
        assert e <= u[k] < 0.02, (k, e, u[k])                         # the bar bounds the true error, and is not absurd
    assert max(true.values()) < 2e-3, true                            # order 2: far below the Delta S target
    d_eps = np.abs(r["eps1"] - eps)
    assert np.all(d_eps <= u["eps1"]) and u["eps1"].max() < 0.05 * abs(eps), (d_eps, u["eps1"])
    dA = np.abs(r["table"].A.values - (1 - np.abs(s11)**2 - np.abs(s21)**2))
    assert np.all(dA <= u["A"]) and u["mu1"] is None and u["eps2"] is not None
    # wavelength refinement: the coarse starting mesh leaves no element over the rule (10 % slack), so no warning
    assert r["resolution"]["ok"] and not any("mesh resolution" in m for m in log), r["resolution"]
    assert any(m.startswith("Mesh error bars") for m in log)
    d = json.loads(json.dumps(to_json(r, "x")))                       # what the interface and the report read
    assert d["uncertainty"]["S21"] == u["S21"] and len(d["uncertainty"]["eps1"]) == 5 and d["settings"]["adaptive"]
    hc = {c["key"]: c for c in health.check(d)["checks"]}
    assert hc["mesh"]["status"] == "pass" and "mesh error bars S11" in hc["mesh"]["text"], hc["mesh"]
    blocks = report.content({"id": "x"}, d, health.check(d))
    text = " ".join(b[1] for b in blocks if b[0] == "p")
    rows = {row[0]: row[1] for b in blocks if b[0] == "table" for row in b[2]}
    assert "refined adaptively" in text and "Mesh error bars" in text and "discretization error only" in text
    assert "mesh error ±" in rows[[k for k in rows if k.startswith("Effective permittivity")][0]]
    assert "Mesh error bars of the S-parameters" in rows and "order-2" in text and "conforming mesh" in text
    print(f"PASS default run: {len(h['passes'])} passes, {r['unknowns']:,} unknowns; true |dS| "
          f"{max(true.values()):.5f} inside the bars ({u['S11']:.4f} / {u['S21']:.4f}); eps_eff error "
          f"{d_eps.max():.4f} inside +-{u['eps1'].max():.4f}")


def test_a_pass_that_does_not_fit_falls_back():
    """The second adaptive pass raises FactorTooLarge (as PARDISO does when the factorization exceeds the free
    memory): the run finishes on the chosen mesh density, which is finer than the starting mesh, says so, and has no
    error bars."""
    from femsolver.linsolve import FactorTooLarge
    part = Part([(_box(4), Material("ptfe", 2.1))], placement="object", fit="fill")
    s = StudySettings(n_freq=3, check_metal_backed=False, field_maps=False, rcs_angle_points=21, gap_auto=False,
                      gap_mm=10.0, elements_per_cell=4, adaptive_delta_s=1e-6)
    real, calls = study.make_waveguide, []

    def fake(*a, **kw):
        wg = real(*a, **kw)
        calls.append(wg)
        if len(calls) == 2:                                           # the second adaptive pass
            def boom(f):
                raise FactorTooLarge(wg.n_free, 9.9, 1.0)
            wg.sparams_x = boom
        return wg
    study.make_waveguide = fake
    log = []
    try:
        r = run_study([part], s, log=log.append)
    finally:
        study.make_waveguide = real
    h = r["adaptive"]
    assert len(h["passes"]) == 1 and not h["converged"] and "did not fit the free memory" in h["reason"], h
    assert r["uncertainty"] is None and r["tets"] == h["fallback"]["tets"] > h["passes"][0]["tets"], h
    assert any("uses the chosen density instead" in m for m in log) and any("no mesh error bars" in m for m in log)
    s11, s21 = layered_sparams(r["freqs"], A_WR90, [(4e-3, 2.1, 1)])
    assert np.abs(r["S"][:, 1, 0] - s21).max() < 1e-3                 # as good as a run without refinement
    d = json.loads(json.dumps(to_json(r, "x")))
    mesh = {c["key"]: c for c in health.check(d)["checks"]}["mesh"]
    assert mesh["status"] == "warn" and "from the chosen mesh density, without refinement" in mesh["text"], mesh
    del d["adaptive"]["fallback"]                                     # the chosen density did not fit either
    mesh = {c["key"]: c for c in health.check(d)["checks"]}["mesh"]
    assert mesh["status"] == "warn" and "only the first, coarse mesh" in mesh["text"], mesh
    print(f"PASS memory fallback: the run used the chosen density ({r['tets']:,} elements) and warns: {h['reason'][:60]}...")


def test_periodic_conforming_cut():
    """conform.cut_cell on a sphere in a cubic cell: the meshed volume is the sphere's, the cell stays periodic
    (FloquetCell accepts it), and every element holds one material."""
    from femsolver.conform import VOLUME_TOL, _tet_volume, cut_cell
    from femsolver.floquet import FloquetCell
    from femsolver.mesh import TetMesh, box_mesh
    c, r0 = 2.5e-3, 1.0e-3
    exact = 4 / 3 * np.pi * r0**3
    phi = lambda p: np.linalg.norm(np.asarray(p) - c / 2, axis=-1) - r0          # noqa: E731
    # a sphere that crosses the cell faces too (centre on the x = 0 face, wrapped): the cut must match across them

    def wrap(p):
        q = np.asarray(p, float) - [0, c / 2, c / 2]
        q[..., 0] = (q[..., 0] + c / 2) % c - c / 2                               # the nearest image in x
        return np.linalg.norm(q, axis=-1) - 0.8e-3
    for name, fn, vol in (("centred", phi, exact), ("across the faces", wrap, 4 / 3 * np.pi * 0.8e-3**3)):
        for n in (5, 8):
            xs = np.linspace(0, c, n + 1)
            m = box_mesh(xs, xs, xs)
            raw = cut_cell(m.nodes, m.tets, np.zeros(len(m.tets), int), [(fn, 1, None)], (0, 0), (c, c), c / n)
            nodes, tets, labels, stats = cut_cell(m.nodes, m.tets, np.zeros(len(m.tets), int), [(fn, 1, vol)], (0, 0), (c, c), c / n)
            v = _tet_volume(nodes, tets)
            assert abs(v.sum() - c**3) < 1e-9 * c**3                              # the cut conserves the cell
            assert abs(v[labels == 1].sum() / vol - 1) < 2 * VOLUME_TOL, (name, n, stats)
            assert raw[3][0]["volume"] < vol * 0.99                               # flat facets alone lose volume
            mesh = TetMesh(nodes, tets)
            cell = FloquetCell(mesh, np.where(labels == 1, 4.0, 1.0), order=1, theta_deg=30.0)   # raises if not periodic
            assert cell.n_red > 0
            cell.release()
    print(f"PASS periodic conforming cut: volume matched within {2 * VOLUME_TOL:.1%} (unmatched {raw[3][0]['volume'] / vol:.3f} "
          "of the sphere at 8 per cell), periodic for spheres inside and across the cell faces")


def test_plane_wave_run_conforming_converges_faster():
    """Sphere lattice on metal, normal incidence: from Coarse to Medium the conforming cut changes R several times
    less than sub-cell averaging, and a default run (adaptive) reports the conforming mesh and error bars."""
    from femsolver.floquet import floquet_study
    parts = _sphere_lattice(2.5, 6 - 2j)
    R = {}
    for avg in ("conforming", "anisotropic"):
        for epc in (4, 6):
            s = StudySettings(f_min_ghz=10, f_max_ghz=10, n_freq=1, elements_per_cell=epc, averaging=avg, adaptive=False,
                              field_maps=False, threads=2)
            res = floquet_study(parts, s, angles_deg=(0,), backing="metal")
            R[avg, epc] = float(res["R"][0, 0, 0])
            assert ("Conforming unit-cell mesh" in " ".join(res["notes"])) == (avg == "conforming"), res["notes"]
            assert res["uncertainty"] is None
    d_conf, d_avg = abs(R["conforming", 6] - R["conforming", 4]), abs(R["anisotropic", 6] - R["anisotropic", 4])
    assert d_conf < 0.006 and d_avg > 2.5 * d_conf, R
    assert abs(R["conforming", 6] - R["anisotropic", 6]) < 0.03                   # the same physics
    log = []
    res = floquet_study(parts, StudySettings(n_freq=3, elements_per_cell=4, threads=2, field_maps=False),
                        angles_deg=(0, 40), backing="metal", log=log.append)
    u, h = res["uncertainty"], res["adaptive"]
    assert h and len(h["passes"]) >= 2 and u and u["t"] is None and np.shape(u["r"]) == (2, 2)
    assert u["R"].shape == res["R"].shape and 0 < u["R"].max() < 0.05 and np.allclose(u["A"], u["R"])
    assert np.allclose(res["R"][0, :, 0], res["R"][0, :, 1], atol=3 * u["R"].max() + 1e-3)   # TE = TM by symmetry
    assert any("Conforming unit-cell mesh" in m for m in log) and any(m.startswith("Mesh error bars") for m in log)
    print(f"PASS plane wave: Coarse -> Medium changes R by {d_conf:.4f} (conforming) against {d_avg:.4f} (averaging); "
          f"default run {len(h['passes'])} passes, R +-{u['R'].max():.4f}")


def test_quasi_static_warning_for_a_large_cell():
    """A 6 mm cell of eps 9 spheres in X band is 2 rad of phase: the conforming waveguide model (a homogenized
    slab) must say that it is quasi-static; a 2 mm cell of the same lattice must not."""
    out = {}
    for cell in (6.0, 2.0):
        s = StudySettings(n_freq=3, order=2, adaptive=False, check_metal_backed=False, field_maps=False,
                          rcs_angle_points=21, gap_auto=False, gap_mm=10.0, cells_thick=1)
        r = run_study(_sphere_lattice(cell, 9 - 0.5j, cells_thick=1), s)
        out[cell] = [n for n in r["notes"] if "quasi-static" in n]
        kp = max(r["validity"]["kp_z"].max(), r["validity"]["kp_t"].max())
        assert bool(out[cell]) == (kp >= 1.0), (cell, kp, r["notes"])
    assert out[6.0] and out[6.0][0].startswith("Warning") and "sub-cell averaging" in out[6.0][0] and not out[2.0]
    print("PASS quasi-static warning: given for the 6 mm cell (k p >= 1), not for the 2 mm cell")


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"      ({name}, {time.time() - t0:.1f} s)", flush=True)
