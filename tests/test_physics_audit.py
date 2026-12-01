"""Regression tests for the physics and results audit (2026-11-10):

  - a lossless sample is not called "invalid" because of numerical noise in eps'' (validity.py);
  - every propagating diffraction order of a plane-wave run is counted in R and T (floquet.orders_needed);
  - a layer whose permeability is a dispersion model gets its mu_eff extracted (study.py, stacks);
  - with a PML behind the sample port 2 is driven too (S12 and S22 used to be copies, and the checks were skipped);
  - lossy holder walls do not fail the "lossless sanity" check;
  - the written report describes the mesh, the PML and the wall metal that were used.

Run: python tests/test_physics_audit.py   (about 5 minutes)
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from shapespro import paths  # noqa: E402,F401
from shapespro import health, report  # noqa: E402
from femsolver import layered_sparams, validity  # noqa: E402
from femsolver.floquet import ORDERS_MAX, ORDERS_MIN, FloquetCell, floquet_orders, orders_needed  # noqa: E402
from femsolver.mesh import box_mesh  # noqa: E402
from femsolver.report import to_json  # noqa: E402
from femsolver.study import Material, Part, StudySettings, run_study  # noqa: E402

A_WR90 = 22.86e-3


def _box(z_mm):
    import trimesh
    return np.asarray(trimesh.creation.box(bounds=[[0, 0, 0], [10, 10, z_mm]]).triangles) * 1e-3


def _settings(**kw):
    base = dict(n_freq=3, check_points=3, rcs_angle_points=21, check_metal_backed=False, field_maps=False,
                adaptive=False, order=1, averaging="anisotropic")      # the mesh these tests were calibrated on
    base.update(kw)
    return StudySettings(**base)


def _data(res):
    return json.loads(json.dumps(to_json(res, "x")))


def _methods(data):
    blocks = report.content({"id": "x"}, data, health.check(data))
    return " ".join(b[1] for b in blocks if b[0] == "p"), blocks


def test_extraction_noise_is_not_gain():
    f = np.linspace(8.2e9, 12.4e9, 5)
    S = np.zeros((5, 2, 2), complex)
    noise = np.array([2e-4, -5e-4, 1e-4, -1e-4, 3e-4])
    ok = validity.check(f, S, 2.1 + 1j * noise, 4e-3, 0, 0, periodic=False)
    assert ok["verdict"] == "valid" and ok["passive"].all() and not ok["reasons"], ok["summary"]
    warn = validity.check(f, S, np.full(5, 2.1 + 0.021j), 4e-3, 0, 0, periodic=False)          # 1 % gain
    bad = validity.check(f, S, np.full(5, 2.1 + 0.2j), 4e-3, 0, 0, periodic=False)             # 10 % gain
    assert warn["verdict"] == "caution" and bad["verdict"] == "invalid" and "active (gain)" in bad["summary"]
    mu = validity.check(f, S, np.full(5, 2.1 - 0.1j), 4e-3, 0, 0, mu=np.full(5, 1 + 0.1j), periodic=False)
    assert mu["verdict"] == "invalid"
    print("PASS extraction noise is not gain; 1 % gain is a caution, 10 % is invalid")


def test_orders_needed():
    # a sub-wavelength cell: the default nine orders, whatever the angle
    assert orders_needed(2.5e-3, 2.5e-3, 18e9, (0, 30, 60, 80)) == (ORDERS_MIN, 0)
    # 30 mm period at 12.4 GHz (1.24 wavelengths), 60 deg: (-2, 0) propagates and is the tenth order
    n, missing = orders_needed(30e-3, 30e-3, 12.4e9, (60.0,))
    assert missing == 0 and n > ORDERS_MIN and (-2, 0) in floquet_orders(30e-3, 30e-3, n), n
    assert (-2, 0) not in floquet_orders(30e-3, 30e-3, ORDERS_MIN)
    # a cell of many wavelengths: capped, and the orders that are left out are reported
    n, missing = orders_needed(200e-3, 200e-3, 12.4e9, (0.0,))
    assert n == ORDERS_MAX and missing > 0
    # an elongated cell: every requested order exists (the candidate box used to be too small)
    assert len(floquet_orders(100e-3, 2e-3, ORDERS_MAX)) == ORDERS_MAX
    assert len(set(floquet_orders(100e-3, 2e-3, ORDERS_MAX))) == ORDERS_MAX
    print(f"PASS diffraction orders: 9 for a small cell, {orders_needed(30e-3, 30e-3, 12.4e9, (60.0,))[0]} for the grating, capped at {ORDERS_MAX}")


def test_grating_power_is_not_counted_as_absorption():
    """Lossless bars, period 30 mm, 12.4 GHz, 60 deg: with nine orders the propagating (-2, 0) order leaves through the
    absorbing condition and shows up as 2 % absorption; with the automatic count A is zero."""
    d, f, th, gap, t = 30e-3, 12.4e9, 60.0, 30e-3, 6e-3
    xs = np.linspace(0, d, 11)
    zs = np.r_[np.linspace(0, gap, 11), np.linspace(gap, gap + t, 4)[1:], np.linspace(gap + t, 2 * gap + t, 11)[1:]]
    mesh = box_mesh(xs, xs, zs)
    c = mesh.centroids
    eps = np.where((c[:, 2] > gap) & (c[:, 2] < gap + t) & (c[:, 0] < d / 2), 4.0, 1.0)
    out = {}
    for n in (ORDERS_MIN, orders_needed(d, d, f, (th,))[0]):
        cell = FloquetCell(mesh, eps, order=2, theta_deg=th, orders=n).set_sample(gap, gap + t)
        out[n] = np.abs(cell.solve(f)["A"]).max()
        cell.release()
    lost, auto = out[ORDERS_MIN], out[max(out)]
    assert lost > 0.01 and auto < 2e-3, out
    print(f"PASS lossless grating: A {lost:.4f} with 9 orders (lost order), {auto:.4f} with the automatic count")


def test_layer_with_dispersive_mu():
    """Stack of a dielectric and a layer whose mu is a relaxation model with a nominal mu of 1: the layer's mu_eff is
    extracted (it used to be forced to 1, and the loss went into eps)."""
    spec = {"type": "debye", "eps_inf": 1.0, "poles": [[0.8, 1.0 / (2 * np.pi * 10e9)]]}        # mu = 1.4 - 0.4j at 10 GHz
    mag = Material("ferrite", 2.5 - 0.2j, 1.0, model=json.dumps({"mu": spec}))
    parts = [Part([(_box(3), Material("lossy", 4 - 1j))], placement="object", fit="fill", name="lossy"),
             Part([(_box(2), mag)], placement="object", fit="fill", name="ferrite")]
    r = run_study(parts, _settings())
    mu_true = mag.mu_at(r["freqs"])
    s11, s21 = layered_sparams(r["freqs"], A_WR90, [(3e-3, 4 - 1j, 1), (2e-3, 2.5 - 0.2j, mu_true)])
    err = max(np.abs(r["S"][:, 0, 0] - s11).max(), np.abs(r["S"][:, 1, 0] - s21).max())
    lay = r["layers"][-1]
    e_eps, e_mu = np.abs(lay["eps"] / (2.5 - 0.2j) - 1).max(), np.abs(lay["mu"] / mu_true - 1).max()
    assert lay["name"] == "ferrite" and err < 0.008 and e_eps < 0.015 and e_mu < 0.015, (err, e_eps, e_mu)
    print(f"PASS dispersive-mu layer: |dS| {err:.4f}, layer eps {e_eps:.2%}, mu {e_mu:.2%}")


def test_pml_run_solves_port_2():
    """A stack of two different layers with the PML behind it: S22 and the port-2 absorption are those of the
    reversed stack (they used to be copies of S11), reciprocity is checked on solved data, and an old run's JSON
    (no "port2_solved") still has its checks skipped."""
    parts = [Part([(_box(3), Material("lossy", 6 - 2j))], placement="object", fit="fill", name="lossy"),
             Part([(_box(3), Material("low", 2 - 0.01j))], placement="object", fit="fill", name="low")]
    r = run_study(parts, _settings(port2="pml"))
    f, S = r["freqs"], r["S"]
    s11, s21 = layered_sparams(f, A_WR90, [(3e-3, 6 - 2j, 1), (3e-3, 2 - 0.01j, 1)])
    s22, s12 = layered_sparams(f, A_WR90, [(3e-3, 2 - 0.01j, 1), (3e-3, 6 - 2j, 1)])
    err = max(np.abs(S[:, 0, 0] - s11).max(), np.abs(S[:, 1, 0] - s21).max())
    err2 = max(np.abs(S[:, 1, 1] - s22).max(), np.abs(S[:, 0, 1] - s12).max())
    a2, a2_ref = r["table"].A_port2.values, 1 - np.abs(s22)**2 - np.abs(s12)**2
    assert err < 0.01 and err2 < 0.01 and np.abs(a2 - a2_ref).max() < 0.005, (err, err2, a2, a2_ref)
    assert np.abs(S[:, 1, 1] - S[:, 0, 0]).max() > 0.5                   # not a copy
    assert not any("only port 1 is driven" in n for n in r["notes"]), r["notes"]
    d = _data(r)
    checks = {c["key"]: c for c in health.check(d)["checks"]}
    assert d["port2_solved"] and checks["reciprocity"]["status"] == "pass" and checks["passivity"]["status"] == "pass"
    text, _ = _methods(d)
    assert "perfectly matched layer" in text and "port 2 was driven" in text and "wave ports with" not in text
    old = dict(d, port2_solved=False)                                    # a run saved before port 2 was driven
    assert {c["key"]: c for c in health.check(old)["checks"]}["reciprocity"]["status"] == "skipped"
    assert "port 2 was not driven" in _methods(old)[0]
    print(f"PASS PML run: |dS| {err:.4f} from port 1, {err2:.4f} from port 2 (asymmetric stack), A from port 2 within "
          f"{np.abs(a2 - a2_ref).max():.4f}; reciprocity checked")


def test_lossy_walls_and_brick_mesh_in_checks_and_report():
    part = Part([(_box(4), Material("ptfe", 2.1))], placement="object", fit="fill")
    pec = _data(run_study([part], _settings(mesher="hex")))
    c = {x["key"]: x for x in health.check(pec)["checks"]}
    assert c["lossless"]["status"] == "pass" and c["reciprocity"]["status"] == "pass"
    text, blocks = _methods(pec)
    size = [row[1] for b in blocks if b[0] == "table" for row in b[2] if row[0] == "Problem size"][0]
    assert "bricks (hexahedra)" in size and "structured brick (hexahedral) mesh" in text and "holder walls" not in text
    assert "wave ports with" in text and "perfectly matched layer" not in text

    r = run_study([part], _settings(mesher="hex", wall_metal="custom", wall_sigma=2e5))
    lossy = _data(r)
    a_max = float(np.abs(r["table"].A.values).max())
    c = {x["key"]: x for x in health.check(lossy)["checks"]}
    assert 1e-4 < a_max < 0.02, a_max                                   # the walls absorb, the sample does not
    assert c["lossless"]["status"] == "skipped" and "holder walls" in c["lossless"]["text"]
    assert c["passivity"]["status"] == "pass" and r["validity"]["verdict"] == "valid"
    text, _ = _methods(lossy)
    assert "holder walls were modelled as Custom metal" in text and "Leontovich" in text
    print(f"PASS lossy walls: A {a_max:.2e} is the metal loss (lossless check skipped); report names bricks and the wall metal")


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"      ({name}, {time.time() - t0:.1f} s)", flush=True)
