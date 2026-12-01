"""Floquet unit-cell solver: oblique-incidence slabs (TE, TM, lossy, magnetic, free and metal-backed)
against the analytic transfer-matrix result, energy conservation with propagating grating lobes,
and a full lattice study."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from femsolver.floquet import FloquetCell, floquet_study, slab_rt, unit_cell_mesh  # noqa: E402
from femsolver.mesh import box_mesh  # noqa: E402

F = 10e9


def _slab_cell(eps, mu, d, theta, phi=0.0, backed=False, h=1.0e-3):
    mesh, zb = unit_cell_mesh(4e-3, 4e-3, [d], h, gap=4e-3, gap_after=0 if backed else None)
    zc = mesh.centroids[:, 2]
    inside = (zc > zb[1]) & (zc < zb[2])
    return FloquetCell(mesh, np.where(inside, eps, 1.0), np.where(inside, mu, 1.0), order=2, theta_deg=theta,
                       phi_deg=phi, terminate="short" if backed else "port").set_sample(zb[1], zb[2])


def test_slab_oblique_te_tm():
    eps, d = 4 - 0.4j, 3e-3
    for theta in (0, 30, 60):
        s = _slab_cell(eps, 1.0, d, theta).solve(F)
        for j, pol in enumerate(("TE", "TM")):
            r, t = slab_rt(F, [(eps, 1.0, d)], theta, pol)
            assert abs(s["r"][j, j] - r[0]) < 2e-3 and abs(s["t"][j, j] - t[0]) < 2e-3, (theta, pol)
            assert abs(s["r"][1 - j, j]) < 1e-4                          # no cross-polarization
        print(f"    theta {theta}: r_TE {s['r'][0, 0]:.4f}, r_TM {s['r'][1, 1]:.4f}")


def test_metal_backed_magnetic_any_azimuth():
    eps, mu, d = 6 - 1.5j, 2 - 1j, 2e-3
    for theta, phi in ((0, 0), (45, 45), (70, 20)):
        s = _slab_cell(eps, mu, d, theta, phi, backed=True, h=0.75e-3).solve(F)
        for j, pol in enumerate(("TE", "TM")):
            r, _ = slab_rt(F, [(eps, mu, d)], theta, pol, backed=True)
            assert abs(s["r"][j, j] - r[0]) < 2e-3, (theta, phi, pol)
            assert abs(s["R"][j] + s["A"][j] - 1) < 1e-12 and s["T"][j] == 0


def test_grating_lobes_conserve_energy():
    """A lossless grating with a period of 1.5 wavelengths: power is spread over six propagating
    orders and sums to one (Bloch phases and multi-order ports together)."""
    dx, dy = 45e-3, 6e-3
    mesh, zb = unit_cell_mesh(dx, dy, [6e-3], 2.0e-3, gap=12e-3, h_air=2.5e-3)
    c = mesh.centroids
    grating = (c[:, 2] > zb[1]) & (c[:, 2] < zb[2]) & (c[:, 0] < dx / 2)
    cell = FloquetCell(mesh, np.where(grating, 4.0, 1.0), order=2, theta_deg=25, phi_deg=30, orders=25)
    s = cell.set_sample(zb[1], zb[2]).solve(F)
    k0 = 2 * np.pi * F / 299792458.0
    w = np.array([m.power_weight(k0) for m in s["modes"]])
    diffracted = sum(w[i] * abs(s["r"][i, 0])**2 for i in range(2, len(w))) / w[0]
    print(f"    R+T = {s['R'] + s['T']}, power in the (m,n) != (0,0) reflected orders (TE in): {diffracted:.3f}")
    assert np.all(np.abs(s["R"] + s["T"] - 1) < 2e-4) and diffracted > 0.01 and s["propagating"].sum() == 6


def test_lattice_study_symmetric_cell():
    """A cubic sphere lattice (metal-backed): at normal incidence TE and TM agree (symmetry), and
    the absorptance is physical."""
    import trimesh
    from femsolver.study import Material, Part, StudySettings
    sph = trimesh.creation.icosphere(subdivisions=3, radius=1.0e-3)
    tri = np.asarray(sph.triangles) + 1.25e-3
    marker = np.array([[[0, 0, 0], [2.5e-3, 0, 0], [0, 2.5e-3, 0]], [[0, 0, 2.5e-3], [2.5e-3, 2.5e-3, 2.5e-3], [0, 2.5e-3, 2.5e-3]]])
    parts = [Part(bodies=[(tri, Material("lossy", 6 - 2j)), (marker, Material("Air", 1.0))], placement="periodic",
                  cells_thick=2)]
    res = floquet_study(parts, StudySettings(adaptive=False, averaging="anisotropic", n_freq=3, order=2, elements_per_cell=4, threads=2),
                        angles_deg=(0, 40), backing="metal")
    R, A = res["R"], res["A"]
    print(f"    R(0 deg) TE {R[0, :, 0].round(4)} TM {R[0, :, 1].round(4)}; A(40 deg) {A[1].round(3).tolist()}")
    assert np.allclose(R[0, :, 0], R[0, :, 1], atol=2e-3)
    assert np.all((A > 0) & (A < 1)) and res["T"].max() == 0


def test_waveguide_equivalent_unit_cell():
    """One unit cell at the TE10 angle, sin(theta) = c / (2 a f), gives the S-parameters of the whole sample in the
    guide when the (mirror-symmetric) cell tiles it: a lossy box inclusion in a 5.715 x 5.08 mm cell, 4 x 2 cells
    across WR-90, both meshed exactly. (Order 2 at h = 1.3 mm: |dS| 3.7e-4 over 8.2-12.4 GHz.)"""
    from femsolver import RectWaveguide, box_mesh, grid_coords
    from femsolver.floquet import te10_angle_deg, tiling
    a, b, h, eps, gap, t = 0.02286, 0.01016, 2.3e-3, 6 - 2j, 10e-3, 5e-3
    dx, dy, inc = a / 4, b / 2, np.array([3.0e-3, 2.6e-3, 2.5e-3])
    zc = gap + t / 2
    zs = grid_coords(sorted({0.0, gap, zc - inc[2] / 2, zc + inc[2] / 2, gap + t, 2 * gap + t}), h)
    assert tiling(a, b, dx, dy)[2] and not tiling(a, b, 5.5e-3, 5e-3)[2]
    freqs = np.array([8.5e9, 10.5e9, 12.2e9])

    def inside(c, cx, cy):
        return (np.abs(c[:, 0] - cx) < inc[0] / 2) & (np.abs(c[:, 1] - cy) < inc[1] / 2) & (np.abs(c[:, 2] - zc) < inc[2] / 2)

    cx, cy = dx / 2 + dx * np.arange(4), dy / 2 + dy * np.arange(2)
    brk = lambda cs, L, w: sorted({0.0, L, *(cs - w / 2), *(cs + w / 2)})          # noqa: E731
    mesh = box_mesh(grid_coords(brk(cx, a, inc[0]), h), grid_coords(brk(cy, b, inc[1]), h), zs)
    c = mesh.centroids
    ins = np.zeros(len(c), bool)
    for x0 in cx:
        for y0 in cy:
            ins |= inside(c, x0, y0)
    guide = RectWaveguide(mesh, eps_r=np.where(ins, eps, 1.0), order=2, port_modes=6)
    S = np.array([guide.solve(f)[:2] for f in freqs])
    m1 = box_mesh(grid_coords(brk(np.array([dx / 2]), dx, inc[0]), h), grid_coords(brk(np.array([dy / 2]), dy, inc[1]), h), zs)
    cell = FloquetCell(m1, np.where(inside(m1.centroids, dx / 2, dy / 2), eps, 1.0), order=2, orders=9, terminate="port")
    F = []
    for f, th in zip(freqs, te10_angle_deg(freqs, a)):
        r = cell.solve(f, theta_deg=th, phi_deg=0.0)
        F.append((r["r"][0, 0], r["t"][0, 0]))
    d = np.abs(S - np.array(F)).max()
    print(f"    full guide {guide.n_free} unknowns, one cell {cell.n_red}: max |dS| = {d:.2e}; |S11| {np.abs(S[:, 0]).round(3)}")
    assert d < 3e-3
    assert np.abs(S[:, 0]).min() > 0.05                                   # the inclusion reflects: not a trivial match


def test_half_cell_mirror_pair():
    """A cell mirror-symmetric in y (not in x) solved on its half between PEC (TE) and PMC (TM) mirror planes
    (MirrorPair) gives the whole cell's r and t, both polarizations, at oblique incidence in the x-z plane."""
    from femsolver.floquet import MirrorPair
    dx, dy, t, gap, h = 6e-3, 5e-3, 4e-3, 8e-3, 0.5e-3
    seg = lambda a, b: np.linspace(a, b, max(1, int(np.ceil((b - a) / h - 1e-9))) + 1)   # noqa: E731
    zs = np.concatenate([seg(0, gap), seg(gap, gap + t)[1:], seg(gap + t, 2 * gap + t)[1:]])

    def eps_of(m):
        c = m.centroids
        slab = (c[:, 2] > gap) & (c[:, 2] < gap + t)
        ins = slab & (c[:, 0] > 0.5e-3) & (c[:, 0] < 3.5e-3) & (np.abs(c[:, 1] - dy / 2) < 1.5e-3)
        return np.where(ins, 6.0 - 2.0j, np.where(slab, 2.0 - 0.1j, 1.0))
    full, half = box_mesh(seg(0, dx), seg(0, dy), zs), box_mesh(seg(0, dx), seg(0, dy / 2), zs)
    cf = FloquetCell(full, eps_of(full), orders=9).set_sample(gap, gap + t)
    cp = MirrorPair(half, eps_of(half), orders=9).set_sample(gap, gap + t)
    d = 0.0
    for f, th in ((8.2e9, 40.0), (12.4e9, 55.0)):
        a, b = cf.solve(f, theta_deg=th), cp.solve(f, theta_deg=th)
        d = max(d, np.abs(a["r"][[0, 1], [0, 1]] - b["r"][[0, 1], [0, 1]]).max(), np.abs(a["t"][[0, 1], [0, 1]] - b["t"][[0, 1], [0, 1]]).max(),
                np.abs(a["R"] - b["R"]).max())
    print(f"    whole cell {cf.n_red} unknowns, half cell {cp.cells[0].n_red} (TE) / {cp.cells[1].n_red} (TM): max |dS| {d:.1e}")
    assert d < 2e-4 and cp.n_red < 0.6 * cf.n_red


def test_half_cell_study():
    """floquet_study in a waveguide-equivalent run: a sphere lattice (mirror-symmetric) is solved as a half cell, with
    the conforming cut periodic in x only, and agrees with the whole cell; an off-centre sphere is solved whole."""
    import trimesh
    from femsolver.study import Material, Part, StudySettings
    a, b = 0.02286, 0.01016
    dx, dy, dz = a / 4, b / 2, 5.0e-3

    def part(shift):
        sph = np.asarray(trimesh.creation.icosphere(subdivisions=3, radius=1.6e-3).triangles) + [dx / 2, dy / 2 + shift, dz / 2]
        marker = np.array([[[0, 0, 0], [dx, 0, 0], [0, dy, 0]], [[0, 0, dz], [dx, dy, dz], [0, dy, dz]]])
        return [Part(bodies=[(sph, Material("lossy", 6 - 2j)), (marker, Material("Air", 1.0))], placement="periodic", cells_thick=1)]
    kw = dict(adaptive=False, averaging="conforming", n_freq=3, order=1, elements_per_cell=6, threads=2, a_mm=a * 1e3, b_mm=b * 1e3)
    out = {}
    for half in ("auto", "off"):
        out[half] = floquet_study(part(0.0), StudySettings(floquet_half=half, **kw), backing="none", guide=(a, b))
    h, w = out["auto"], out["off"]
    d = max(np.abs(h["guide"]["S11"] - w["guide"]["S11"]).max(), np.abs(h["guide"]["S21"] - w["guide"]["S21"]).max())
    print(f"    half cell {h['unknowns']} unknowns, whole {w['unknowns']}: max |dS| {d:.1e}; |S11| {np.abs(w['guide']['S11']).round(3)}")
    assert h["half_cell"] and not w["half_cell"] and h["guide"]["half_cell"]
    assert d < 5e-3 and h["unknowns"] < 0.65 * w["unknowns"] and np.abs(w["guide"]["S11"]).min() > 0.05
    shifted = floquet_study(part(0.6e-3), StudySettings(floquet_half="auto", **dict(kw, n_freq=1)), backing="none", guide=(a, b))
    assert not shifted["half_cell"]


def test_half_cell_field_views():
    """The 3-D views of a waveguide-equivalent run (the sample across the guide at the TE10 angle): a half cell is shown
    whole through its mirror image, with the same absorbed power, loss density and fields as the whole cell."""
    import trimesh
    from femsolver.study import Material, Part, StudySettings
    a, b = 0.02286, 0.01016
    dx, dy, dz = a / 4, b / 2, 5.0e-3
    sph = np.asarray(trimesh.creation.icosphere(subdivisions=3, radius=1.6e-3).triangles) + [dx / 2, dy / 2, dz / 2]
    marker = np.array([[[0, 0, 0], [dx, 0, 0], [0, dy, 0]], [[0, 0, dz], [dx, dy, dz], [0, dy, dz]]])
    part = [Part(bodies=[(sph, Material("lossy", 6 - 2j)), (marker, Material("Air", 1.0))], placement="periodic", cells_thick=1)]
    out = {}
    for half in ("auto", "off"):
        s = StudySettings(adaptive=False, averaging="anisotropic", n_freq=3, order=1, elements_per_cell=6, threads=2,
                          a_mm=a * 1e3, b_mm=b * 1e3, floquet_half=half, field_maps=True)
        v = floquet_study(part, s, backing="none", guide=(a, b))["volume"]
        out[half] = (dict(v["blobs"]), v["meta"])
    (bh, mh), (bw, mw) = out["auto"], out["off"]
    assert mh["plane_wave"]["guide"] and mh["plane_wave"]["half_cell"] and len(mh["at"]) == len(mw["at"])
    for k in range(len(mh["at"])):
        dep = sum(mh["at"][k]["profiles"]["depth"]["fraction"])
        assert abs(dep - mh["at"][k]["absorbed"]) < 1e-6 * max(dep, 1e-9) + 1e-9          # the mirrored half counts
    ratios = {q: float(np.abs(bh[f"0_{q}"]).sum() / np.abs(bw[f"0_{q}"]).sum()) for q in ("loss_W", "E_mag", "H_mag", "volume")}
    print(f"    half / whole, TE at {mh['at'][0]['label']}: " + ", ".join(f"{q} {r:.3f}" for q, r in ratios.items()))
    assert all(abs(r - 1) < 0.03 for r in ratios.values())


def test_out_of_core_factorization():
    """PARDISO with the factors on disk (linsolve.out_of_core "on") solves the Floquet system exactly as in memory,
    records the factorization, and removes its temporary folder afterwards."""
    import os
    from femsolver import linsolve
    if not linsolve.HAVE_PARDISO:
        print("    skipped: no MKL PARDISO")
        return
    dx = dy = 5e-3
    m = box_mesh(np.linspace(0, dx, 9), np.linspace(0, dy, 9), np.linspace(0, 20e-3, 33))
    eps = np.where((m.centroids[:, 2] > 8e-3) & (m.centroids[:, 2] < 12e-3), 4 - 1j, 1.0)
    ref = FloquetCell(m, eps, order=2).set_sample(8e-3, 12e-3).solve(10e9, theta_deg=30)
    with linsolve.out_of_core("on") as ooc:
        cell = FloquetCell(m, eps, order=2).set_sample(8e-3, 12e-3)
        r = cell.solve(10e9, theta_deg=30)
        used, folder = list(ooc.used), ooc.dir
        cell.release()
    d = max(np.abs(r["r"] - ref["r"]).max(), np.abs(r["t"] - ref["t"]).max())
    print(f"    {cell.n_red} unknowns out-of-core: |dS| {d:.1e}, in-core would be {used[0]['in_core_gb'] * 1024:.0f} MB, kept "
          f"{used[0]['core_gb'] * 1024:.0f} MB")
    assert used and d < 1e-6 and (folder is None or not os.path.isdir(folder))


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"PASS  {name}  ({time.time() - t0:.1f} s)", flush=True)
