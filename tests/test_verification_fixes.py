"""Regression tests for the verification-audit fixes (2026-10-27): passive materials, automatic air line,
discrete modal norms (power conservation), Floquet port distance, resistive sheets and coatings, unit
confirmation, Touchstone labelling, mesh-resolution and port-mode reports, lateral sample gaps.
Run: python tests/test_verification_fixes.py   (about 5 minutes)"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from shapespro import paths  # noqa: E402,F401
from shapespro.shapes import library_shape, load_bytes, primitive_shape, stl_bytes  # noqa: E402
from femsolver.gmsh_io import box_sample, waveguide_with_sample  # noqa: E402
from femsolver.study import (Material, Part, StudySettings, check_passive, required_gap_mm, resolved,  # noqa: E402
                             run_study)
from femsolver.waveguide import RectWaveguide, write_touchstone  # noqa: E402

C, MU0 = 299792458.0, 4e-7 * np.pi
A_WR90, B_WR90 = 22.86e-3, 10.16e-3


def test_passive():
    check_passive(Material("ok", 8 - 4j), [1e10])
    for bad in (Material("gain", 8 + 4j), Material("gain mu", 2.0, 1 + 0.5j)):
        try:
            check_passive(bad, [1e10])
            raise AssertionError("an active material was accepted")
        except ValueError as exc:
            assert "would generate power" in str(exc)
    print("PASS passive materials")


def test_gap():
    # WR-90 at 12.4 GHz. One port mode: TE20 must decay 40 dB (ln(100)/alpha_TE20). Six port modes treat TE20 to TM11/TE30
    # exactly: on gmsh TE20 still decays 30 dB (39 mm); on a grid only the first untreated mode, TE21, must decay (14.5 mm)
    assert required_gap_mm(StudySettings(adaptive=False, order=1, averaging="anisotropic", port_modes=1)) == 51.5
    s = StudySettings(adaptive=False, order=1, averaging="anisotropic")
    assert required_gap_mm(s) == 39.0, required_gap_mm(s)
    assert required_gap_mm(StudySettings(adaptive=False, order=1, averaging="anisotropic", mesher="hex")) == 14.5 and required_gap_mm(StudySettings(adaptive=False, order=1, averaging="anisotropic", mesher="hex", port_modes=1)) == 51.5
    assert resolved(s).gap_mm == 39.0 and resolved(StudySettings(adaptive=False, order=1, averaging="anisotropic", gap_auto=False)).gap_mm == 5.0
    assert resolved(StudySettings(adaptive=False, order=1, averaging="anisotropic", excitation="floquet")).gap_mm == 5.0        # Floquet sets its own
    print("PASS automatic air line (WR-90 at 12.4 GHz: 51.5 / 39 / 14.5 mm)")


def _guide(L, d_mid, gap, h=1e-3):
    return waveguide_with_sample(A_WR90, B_WR90, L, box_sample(0, 0, gap, A_WR90, B_WR90, d_mid), h, h)


def test_power_and_sheets():
    f = np.array([8.2e9, 10.3e9, 12.4e9])
    k0, kc = 2 * np.pi * f / C, np.pi / A_WR90
    beta = np.sqrt(k0**2 - kc**2)
    Z0 = 2 * np.pi * f * MU0 / beta
    gap = 5e-3
    mesh, _ = _guide(2 * gap + 1e-3, 1e-3, gap)
    wg = RectWaveguide(mesh, 1.0, 1.0, order=1, port_modes=6)
    S = np.array([wg.sparams(fi) for fi in f])
    p = np.abs(S[:, 0, 0])**2 + np.abs(S[:, 1, 0])**2
    assert np.all(np.abs(p - 1) < 2e-4), p                                     # was 0.9985 with the analytic norm
    # ideal resistive sheet (C6) on the internal plane z = gap
    plane = mesh.faces[np.all(np.abs(mesh.nodes[mesh.faces][:, :, 2] - gap) < 1e-9, axis=1)]
    Rs = 200.0
    wg = RectWaveguide(mesh, 1.0, 1.0, order=1, port_modes=6, sheets=[(plane, Rs)])
    S = np.array([wg.sparams(fi) for fi in f])
    L = 2 * gap + 1e-3
    s11 = S[:, 0, 0] * np.exp(2j * beta * gap)
    s21 = S[:, 1, 0] * np.exp(1j * beta * L)
    assert np.abs(s11 + Z0 / (Z0 + 2 * Rs)).max() < 0.01 and np.abs(s21 - 2 * Rs / (Z0 + 2 * Rs)).max() < 0.01
    print(f"PASS power conservation (|S|^2 sum within {np.abs(p - 1).max():.1e}) and resistive sheet (C6)")


def test_floquet():
    from femsolver.floquet import floquet_study
    blk = primitive_shape("block", 3.0, 3.0, 5.0)
    s = StudySettings(adaptive=False, order=1, averaging="anisotropic", excitation="floquet", n_freq=3, floquet_angles=(45.0,), floquet_backing="none", elements_per_cell=6)
    r = floquet_study([Part([(blk.tri, Material("l", 4 + 0j))], placement="periodic", cells_thick=1)], s,
                      angles_deg=(45.0,), backing="none")
    A = np.abs(np.asarray(r["A"])).max()
    assert A < 1e-4, A                                                         # was 1.2e-3 with the analytic norm
    from femsolver.floquet import estimate_floquet
    e = estimate_floquet([{"cell_mm": [3, 3, 3]}], s)
    assert e["unknowns"] > 0
    print(f"PASS Floquet lossless floor {A:.1e} at 45 deg")


def test_coatings():
    from femsolver.cellhom import coating_tau, homogenize, interface_faces
    from femsolver.mesh import box_mesh
    p = 3e-3
    m = box_mesh(np.linspace(0, p, 7), np.linspace(0, p, 7), np.linspace(0, p, 31))
    zc = m.nodes[m.tets].mean(1)[:, 2]
    lab = np.where((zc > 1e-3) & (zc < 2e-3), 1, 0)
    eps = np.where(lab == 1, 4 - 0.4j, 1.0 + 0j)
    tau = coating_tau(377.0, 1e10)
    E = homogenize(m.nodes, m.tets, eps, [p, p, p], [(interface_faces(m.tets, lab, 1), tau)])
    par = (1 / 3) * (4 - 0.4j) + 2 / 3 + tau * 2 / p
    ser = 1 / ((1 / 3) / (4 - 0.4j) + 2 / 3)
    assert abs(E[0, 0] - par) < 1e-6 and abs(E[2, 2] - ser) < 1e-6, (E[0, 0], par, E[2, 2], ser)
    # a coating needs the conforming model
    cube = primitive_shape("block", 2.54, 2.54, 2.54)
    try:
        run_study([Part([(cube.tri, Material("c", 2.7, 1.0, "", 300.0))], cells_thick=1)],
                  StudySettings(adaptive=False, order=1, averaging="anisotropic", n_freq=3))
        raise AssertionError("a coating ran with sub-cell averaging")
    except ValueError as exc:
        assert "conforming material model" in str(exc)
    print("PASS coatings: laminate exact, refused without the conforming model")


def test_run_reports():
    """Resolution and port-mode reports, side gaps, Touchstone note (one small sub-cell run)."""
    cube = primitive_shape("block", 2.54, 2.54, 2.54)
    out = {}
    for gy in (0.0, 0.2):
        s = StudySettings(adaptive=False, order=1, n_freq=3, averaging="anisotropic", check_metal_backed=False, field_maps=False,
                          elements_per_cell=4, side_gap_mm=(0.0, gy))
        out[gy] = run_study([Part([(cube.tri, Material("PLA", 2.7 - 0.02j))], cells_thick=2)], s)
    r = out[0.0]
    assert r["gap_mm"] == 39.0 and r["resolution"]["parts"] and "rule" in r["resolution"]
    pm = r["port_modes"]
    assert pm["names"][0] == "TE10" and len(pm["port1_db"]) == len(pm["f_ghz"]) and len(pm["floor_db"]) == len(pm["names"])
    assert np.real(out[0.2]["eps1"]).mean() < np.real(r["eps1"]).mean() - 0.05   # air in series with E
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t.s2p")
        write_touchstone(path, r["freqs"], r["S"], "test")
        txt = open(path).read()
        assert "normalised to the TE10 mode" in txt and "# HZ S RI R 50" in txt
    print("PASS run reports: auto gap, resolution, port modes, side gaps, Touchstone note")


def test_holder_gap_model():
    """The air-gap model of the sample holder against the full-wave solver: a solid eps = 6 - 0.3j slab with 0.1 mm of
    air at each y wall (in series with E: eps' reads ~7 % low). gap_apparent predicts what the FEM measures, and
    gap_correct takes the FEM's eps_eff back to the material, both within 1.5 %; the two models invert each other
    exactly, also for a lossy, high-eps sample where a plain Newton start jumps to a higher LSM root."""
    from femsolver.nrw import gap_apparent, gap_correct
    eps, gy = 6 - 0.3j, 0.1e-3
    # the whole guide (wg_symmetry off): the bound is on the gap model, set on that mesh; a quarter guide's order-1 mesh
    # reads eps' 0.2 % higher (1.53 % against 1.33 %), both 0.8 % at order 2 (test_symmetry checks the symmetry itself)
    s = StudySettings(adaptive=False, order=1, n_freq=3, averaging="anisotropic", check_metal_backed=False, field_maps=False,
                      elements_per_cell=4, side_gap_mm=(0.0, gy * 1e3), wg_symmetry="off")
    r = run_study([Part([(primitive_shape("block", 2.54, 2.54, 2.54).tri, Material("m", eps))], cells_thick=2)], s)
    f, e1 = np.asarray(r["freqs"]), np.asarray(r["eps1"])
    model = gap_apparent(np.full(len(f), eps), A_WR90, B_WR90, 0.0, gy, freqs=f)
    assert np.all(e1.real < 0.95 * eps.real), e1
    assert np.max(np.abs(model - e1) / abs(eps)) < 0.015, (model, e1)
    back = gap_correct(e1, A_WR90, B_WR90, 0.0, gy, freqs=f)
    assert np.max(np.abs(back - eps) / abs(eps)) < 0.015, back
    fs = np.linspace(8.2e9, 12.4e9, 9)
    for e in (2.7 - 0.03j, 10 - 10j, 30 - 2j):
        for gx, g in ((0.0, 0.05e-3), (0.0, 0.2e-3), (0.1e-3, 0.05e-3)):
            m = gap_apparent(np.full(len(fs), e), A_WR90, B_WR90, gx, g, freqs=fs)
            assert np.all(np.isfinite(m)) and np.max(np.abs(gap_correct(m, A_WR90, B_WR90, gx, g, freqs=fs) - e)) < 1e-9, (e, g)
    print("PASS holder air gap: model = FEM within 1.5 %, correction recovers the material, exact round trip")


def test_units_gate():
    ball = primitive_shape("sphere", 3, 3, 3).tri                              # metres: 0.003 across
    sh = load_bytes(stl_bytes(ball), "metres.stl", "mm")                       # written in m, loaded as mm
    pc = sh.ensure_precheck()
    assert pc["gate"] == "review" and not sh.gate_ok and pc["findings"][0]["key"] == "unitsInferred", pc["gate_reason"]
    sh.accept_gate()
    assert sh.gate_ok and sh.gate_how == "auto" and sh.precheck["gate"] == "pass"
    assert sh.ensure_precheck(True)["gate"] == "pass"
    print("PASS unit confirmation gate")


def test_hfss_style_conductivity():
    """eps(f) = eps' - j (eps'' + sigma / (w eps0)) like HFSS; film coatings with the skin effect."""
    f = np.array([8.2e9, 12.4e9])
    m = Material.from_dict({"name": "c", "eps": [4.0, -0.2], "sigma": 2.0})
    want = 0.2 + 2.0 / (2 * np.pi * f * 8.8541878128e-12)
    assert m.dispersive and np.allclose(-m.eps_at(f).imag, want) and np.allclose(m.eps_at(f).real, 4.0)
    thin = Material.from_dict({"name": "t", "eps": [2.7, 0], "coating_sigma": 1e4, "coating_um": 20})
    assert thin.coated and abs(thin.coating_rs(1e10).real - 5.0) < 0.01               # t << skin depth: 1 / (sigma t)
    cu = Material.from_dict({"name": "cu", "eps": [2.7, 0], "coating_sigma": 5.8e7, "coating_um": 10})
    rs = 1 / (5.8e7 * np.sqrt(1 / (np.pi * 1e10 * MU0 * 5.8e7)))
    z = complex(cu.coating_rs(1e10))
    assert abs(z.real - rs / 2) < 1e-4 and abs(z.imag - rs / 2) < 1e-4               # thick: (1 + j) / (2 sigma delta)
    assert Material.from_dict(cu.to_dict()).key == cu.key
    for bad in ({"sigma": -1}, {"coating_um": -5}):
        try:
            Material.from_dict({"name": "x", "eps": [2, 0], **bad})
            raise AssertionError("a negative conductivity or thickness was accepted")
        except ValueError:
            pass
    print("PASS HFSS-style conductivity and film coatings")


def test_lattice_loss_by_material():
    """A homogenized lattice's loss is all in its lossy material (air is lossless): the material share of the
    absorbed power must equal the part's, also in elements that fall in the lattice's voids."""
    sh = library_shape("gyroid", "sheet", 0.3, 2.54)
    s = StudySettings(adaptive=False, order=1, n_freq=3, averaging="conforming", check_metal_backed=False, field_maps=True,
                      elements_per_cell=4, gap_auto=False, mesh_fit=False)
    r = run_study([Part([(sh.body(b), Material("CPLA", 6.0 - 2.0j)) for b in range(sh.n_bodies)], cells_thick=2)], s)
    assert r["fields"]["at"]
    for rep in r["fields"]["at"]:
        g = rep["groups"]
        part = next(v for k, v in g.items() if k.startswith("part:"))
        assert abs(g["material:CPLA"] - part) < 1e-9 * max(part, 1e-12), g
        assert abs(rep["absorbed"] - rep["A_sparams"]) < 0.01, rep
    print("PASS lattice loss by material: the material share equals the part's absorbed power")


if __name__ == "__main__":
    test_lattice_loss_by_material()
    test_hfss_style_conductivity()
    test_passive()
    test_gap()
    test_holder_gap_model()
    test_units_gate()
    test_coatings()
    test_power_and_sheets()
    test_floquet()
    test_run_reports()
