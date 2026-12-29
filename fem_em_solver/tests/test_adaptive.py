"""Adaptive mesh refinement driven by the change of the S-parameters between passes (femsolver/adaptive.py).

The error indicator, the marking and size field, the Delta S bookkeeping, and the loop end to end: a waveguide
study (against the exact layered slab), a dielectric rod (adaptive vs uniform meshes at equal size), and a plane-wave
study of a metal-backed slab (against the exact oblique-incidence solution).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from femsolver import RectWaveguide, box_mesh, grid_coords, layered_sparams  # noqa: E402
from femsolver import adaptive as ad  # noqa: E402

A, B = 0.02286, 0.01016
Z1, Z2, L = 0.015, 0.020, 0.035
EPS = 6.0 - 1.5j
FREQS = np.array([8.2e9, 10e9, 12.4e9])


def _box(x0, x1, y0, y1, z0, z1):
    import trimesh
    m = trimesh.creation.box(bounds=[[x0, y0, z0], [x1, y1, z1]])
    return np.asarray(m.triangles) * 1e-3


def _slab_indicator(n):
    """Relative error indicator and per-element indicators of the eps = 6 - 1.5j slab on a uniform mesh A/n."""
    h = A / n
    mesh = box_mesh(grid_coords([0, A], h), grid_coords([0, B], h), grid_coords([0, Z1, Z2, L], h))
    eps = np.where((mesh.centroids[:, 2] > Z1) & (mesh.centroids[:, 2] < Z2), EPS, 1.0)
    wg = RectWaveguide(mesh, eps_r=eps)
    f = 10e9
    _, x = wg.sparams_x(f)
    eta2, norm2 = ad.residual_estimate(wg.space, x, f, eps)
    return mesh, eta2, norm2


def test_indicator_falls_with_the_mesh_and_finds_the_slab():
    rel, where = [], []
    for n in (6, 10, 16):
        mesh, eta2, norm2 = _slab_indicator(n)
        rel.append(np.sqrt(eta2.sum() / norm2))
        z = mesh.centroids[eta2 >= np.sort(eta2)[-len(eta2) // 10], 2]
        where.append(((z > Z1) & (z < Z2)).mean())            # the worst 10 % of the elements
    print(f"    relative indicator at A/6, A/10, A/16: {np.round(rel, 3)}; worst 10 % inside the slab: {np.round(where, 2)}")
    assert rel[0] > rel[1] > rel[2], "the indicator must fall as the mesh is refined"
    assert rel[0] / rel[2] > 1.5, "about first order in h (an energy-norm error)"
    assert min(where) > 0.5, "the slab (14 % of the volume, the shortest wavelength) holds most of the largest indicators"


def test_indicator_tracks_the_true_error():
    """Coarser mesh -> larger true S error and larger indicator (the indicator is a usable error measure)."""
    r11, r21 = layered_sparams(FREQS, A, [(Z1, 1, 1), (Z2 - Z1, EPS, 1), (L - Z2, 1, 1)])
    true, ind = [], []
    for n in (6, 10, 16):
        h = A / n
        mesh = box_mesh(grid_coords([0, A], h), grid_coords([0, B], h), grid_coords([0, Z1, Z2, L], h))
        eps = np.where((mesh.centroids[:, 2] > Z1) & (mesh.centroids[:, 2] < Z2), EPS, 1.0)
        wg = RectWaveguide(mesh, eps_r=eps)
        s11, s21 = wg.sweep(FREQS)
        true.append(max(np.abs(s11 - r11).max(), np.abs(s21 - r21).max()))
        _, x = wg.sparams_x(10e9)
        e2, n2 = ad.residual_estimate(wg.space, x, 10e9, eps)
        ind.append(np.sqrt(e2.sum() / n2))
    print(f"    true |dS| {np.round(true, 4)}, indicator {np.round(ind, 3)}")
    assert true[0] > true[1] > true[2] and ind[0] > ind[1] > ind[2]


def test_marking_size_field_and_grid():
    eta2 = np.array([5.0, 1.0, 9.0, 0.0, 3.0, 8.0, 2.0, 4.0, 6.0, 7.0])
    assert sorted(ad.mark(eta2, 30)) == [2, 5, 9]                          # the 3 largest of 10
    assert list(ad.mark(eta2, 1)) == [2]                                   # at least one
    assert len(ad.mark(np.zeros(5), 30)) == 0                              # nothing to refine
    assert 2 not in ad.mark(eta2, 30, eligible=eta2 != 9.0)                # an element at the size floor is skipped
    assert len(ad.mark(np.array([1.0, 1e-9, 1e-9, 1e-9]), 100)) == 1       # numerical noise is not refined
    mesh = box_mesh(np.linspace(0, 1, 5), np.linspace(0, 1, 5), np.linspace(0, 1, 5))
    marked = np.flatnonzero(mesh.centroids[:, 0] < 0.3)
    fld = ad.SizeField(mesh, marked, shrink=0.5)
    near, far = fld(0.1, 0.5, 0.5), fld(0.9, 0.5, 0.5)
    assert near < 0.62 * far and far > 0.2, (near, far)                      # finer where marked, same elsewhere
    xs, n = ad.refine_grid([0, 1, 2, 3, 4], [0.1, 5.0, 0.1, 0.1], 25, 0.1)
    assert n == 1 and list(xs) == [0, 1, 1.5, 2, 3, 4]
    xs, n = ad.refine_grid([0, 1, 2], [5.0, 1.0], 50, 0.6)                   # too short to split (floor): untouched
    assert n == 0 and list(xs) == [0, 1, 2]
    xs, n = ad.refine_grid([0, 1, 2, 3, 4], [0.1, 5.0, 0.2, 0.1], 25, 0.1, force=np.array([3]))
    assert n == 2 and list(xs) == [0, 1, 1.5, 2, 3, 3.5, 4]                  # over the wavelength rule: split as well
    g = (np.array([0, 1, 2.0]), np.array([0, 1.0]), np.array([0, 3.0, 4.0]))
    fx, fy, fz = ad.long_intervals(g, np.array([[0.5, 0.5, 1.0], [1.5, 0.5, 3.5]]), np.array([True, False]))
    assert not len(fx) and not len(fy) and list(fz) == [0]                   # its longest side is along z
    i = ad.interval_indicator(np.array([0, 1, 2.0]), np.array([0.5, 0.6, 1.5]), np.array([1.0, 2.0, 4.0]))
    assert list(i) == [3.0, 4.0]


def test_tracker_delta_s_and_stopping():
    f = np.array([1e9])
    tr = ad.Tracker(0.01, 5, f)
    s = np.array([0.5 + 0.1j, 0.2])
    assert tr.record(1000, 900, s, 0.9, 1.0) is None and not tr.done
    d = tr.record(1500, 1400, s + 0.05, 0.8, 1.0)
    assert np.isclose(d, 0.05) and not tr.done                               # |dS| = max over entries
    d = tr.record(2300, 2100, s + 0.05 + 0.004j, 0.7, 1.0)
    assert np.isclose(d, 0.004) and not tr.converged and not tr.done         # one small change can be chance
    tr.record(3400, 3100, s + 0.05 + 0.006j, 0.6, 1.0)
    assert tr.converged and tr.done
    h = tr.history()
    assert h["converged"] and len(h["passes"]) == 4 and h["tets"] == 3400 and h["target"] == 0.01
    # a small change followed by a large one starts the count again (Schwarz P PLA cell: 0.0061, 0.0119, 0.0019)
    tr, v = ad.Tracker(0.01, 9, f), 0.0
    for k, dv in enumerate([0, 0.006, 0.012, 0.002]):
        v += dv
        tr.record(1000 * 2**k, 1000, [v], 0.9, 1.0)
        assert not tr.converged and not tr.done
    tr.record(16000, 1000, [v + 0.001], 0.9, 1.0)
    assert tr.converged
    # the mesh did not change: a small Delta S proves nothing
    tr = ad.Tracker(0.01, 5, f)
    tr.record(1000, 900, s, 0.9, 1.0)
    tr.record(1005, 905, s, 0.9, 1.0)
    assert not tr.converged and tr.done and "stopped changing" in tr.history()["reason"]
    # maximum passes
    tr = ad.Tracker(1e-6, 2, f)
    tr.record(1000, 900, s, 0.9, 1.0)
    tr.record(1500, 1400, s + 0.1, 0.8, 1.0)
    assert tr.done and not tr.converged and "maximum of 2 passes" in tr.history()["reason"]
    # rough remaining error from geometric decay: deltas 0.04, 0.02 -> r = 0.5 -> 0.02
    tr = ad.Tracker(1e-6, 9, f)
    base = np.array([0.0])
    for k, dv in enumerate([0, 0.04, 0.02]):
        base = base + dv
        tr.record(1000 * 2**k, 1000, base, 0.9, 1.0)
    assert np.isclose(tr.error_estimate(), 0.02)


def test_solution_freqs():
    from femsolver.study import StudySettings
    assert np.allclose(ad.solution_freqs(StudySettings(adaptive=False, order=1, averaging="anisotropic", f_min_ghz=8, f_max_ghz=12)), [8e9, 10e9, 12e9])
    assert np.allclose(ad.solution_freqs(StudySettings(adaptive=False, order=1, averaging="anisotropic", adaptive_freq_ghz=(11.0, 9.5))), [9.5e9, 11e9])


def test_rod_adaptive_beats_uniform_at_equal_size():
    """A dielectric rod across the guide: the field is concentrated at the rod, so refining only there reaches an
    accuracy that uniform meshes of the same size do not (reference: a mesh about 4x finer in the rod)."""
    try:
        import gmsh  # noqa: F401
    except ImportError:
        print("    gmsh not installed, skipped")
        return
    from femsolver.gmsh_io import cylinder_post, waveguide_with_sample
    Lg, rod = 0.04, 0.0035
    eps_rod = 12.0 - 0.6j
    freqs = np.array([8.2e9, 10.3e9, 12.4e9])
    sample = cylinder_post(A / 2 + 0.002, 0, Lg / 2, rod, B)

    def solve(h_air, h_s, field=None):
        mesh, ins = waveguide_with_sample(A, B, Lg, sample, h_air=h_air, h_sample=h_s, size_fn=field, min_factor=16)
        eps = np.where(ins, eps_rod, 1.0)
        wg = RectWaveguide(mesh, eps_r=eps, port_modes=3)
        S, eta2 = [], np.zeros(len(mesh.tets))
        for f in freqs:
            Sf, x = wg.sparams_x(f)
            S.append(Sf)
            e2, n2 = ad.residual_estimate(wg.space, x, f, eps)
            eta2 += e2 / n2
        return np.array(S), mesh, wg.n_free, eta2

    ref = solve(A / 22, A / 22 * 0.5)[0]                                     # about 90 000 unknowns
    err = lambda S: np.abs(S - ref).max()                                   # noqa: E731
    field, prev, rows = None, None, []
    for _ in range(4):
        S, mesh, n, eta2 = solve(A / 5, A / 5, field)
        rows.append((n, err(S), None if prev is None else np.abs(S - prev).max()))
        prev = S
        field = ad.SizeField(mesh, ad.mark(eta2, 30), shrink=0.6)
    uni = {}
    for k in (10, 17):
        S, _, n, _ = solve(A / k, A / k)
        uni[k] = (n, err(S))
    print("    adaptive (unknowns, error, Delta S): " + "; ".join(f"{n}, {e:.3f}, {'-' if d is None else format(d, '.3f')}" for n, e, d in rows))
    print(f"    uniform A/10: {uni[10][0]} unknowns, error {uni[10][1]:.3f}; A/17: {uni[17][0]} unknowns, error {uni[17][1]:.3f}")
    (n3, e3, _), (n4, e4, _) = rows[2], rows[3]
    assert n3 < 1.3 * uni[10][0] and e3 < 0.5 * uni[10][1], "pass 3 vs a uniform mesh of the same size"
    assert n4 < uni[17][0] and e4 < 0.8 * uni[17][1], "pass 4 vs a uniform mesh with more unknowns"
    assert rows[3][1] < 0.2 * rows[0][1], "the true error falls through the passes"
    deltas = [r[2] for r in rows[1:]]
    assert deltas[0] > deltas[1] > deltas[2], "Delta S falls through the passes, as the error does"


def test_study_adaptive_waveguide_slab():
    """run_study with adaptive=True on a homogeneous slab: converges on the S-parameters, matches the exact layered
    solution, and keeps the pass history with the result."""
    from femsolver.study import Material, Part, StudySettings, run_study
    e = 6.0 - 1.5j
    part = Part([(_box(0, 10, 0, 10, 0, 4), Material("lossy", e))], placement="object", fit="fill")
    s = StudySettings(order=1, averaging="anisotropic", n_freq=3, check_metal_backed=False, field_maps=False, rcs_angle_points=21, gap_auto=False,
                      gap_mm=12.0, elements_per_cell=6, adaptive=True, adaptive_delta_s=0.01, adaptive_max_passes=6, port_modes=3)
    msgs = []
    res = run_study([part], s, log=msgs.append)
    h = res["adaptive"]
    r11, r21 = layered_sparams(res["freqs"], A, [(4e-3, e, 1)])
    err = max(np.abs(res["S"][:, 0, 0] - r11).max(), np.abs(res["S"][:, 1, 0] - r21).max())
    print(f"    {len(h['passes'])} passes, converged {h['converged']} ({h['reason']}), {res['tets']} tets, error {err:.4f}")
    assert 2 <= len(h["passes"]) <= 6 and h["passes"][0]["delta_s"] is None
    assert h["converged"] and h["delta_s"] < 0.01, h
    assert h["tets"] == res["tets"] and h["unknowns"] == res["unknowns"]       # the sweep ran on the last mesh
    assert [p["tets"] for p in h["passes"]] == sorted(p["tets"] for p in h["passes"])
    assert err < 0.06
    assert any(m.startswith("Adaptive pass") for m in msgs)


def test_study_adaptive_memory_guard_stops_the_loop():
    """When the next mesh would not fit the memory budget the loop stops on the last mesh that fits."""
    from femsolver import study
    from femsolver.study import Material, Part, StudySettings, run_study
    part = Part([(_box(0, 10, 0, 10, 0, 4), Material("lossy", 4.0 - 0.5j))], placement="object", fit="fill")
    s = StudySettings(order=1, averaging="anisotropic", n_freq=3, check_metal_backed=False, field_maps=False, rcs_angle_points=21, gap_auto=False,
                      gap_mm=10.0, elements_per_cell=4, adaptive=True, adaptive_delta_s=1e-6, adaptive_max_passes=6)
    real = study.FIT_RAM
    total = study.sysinfo.memory_gb()[1]
    study.FIT_RAM = 0.005 / total                              # a 5 MB budget: about 3 000 unknowns, the second mesh is larger
    try:
        res = run_study([part], s)
    finally:
        study.FIT_RAM = real
    h = res["adaptive"]
    print(f"    stopped after {len(h['passes'])} pass(es): {h['reason']}")
    assert not h["converged"] and "memory" in h["reason"]


def test_study_adaptive_skipped_in_convergence_study():
    from femsolver.convergence import convergence_study  # noqa: F401  (adaptive=False inside: see the replace call)
    import inspect
    assert "adaptive=False" in inspect.getsource(convergence_study)


def test_adaptive_estimate():
    from femsolver.study import StudySettings, estimate
    plain = estimate((30, 8, 5), StudySettings(adaptive=False, order=1, averaging="anisotropic", placement="object", fit="fill"))
    ada = estimate((30, 8, 5), StudySettings(order=1, averaging="anisotropic", placement="object", fit="fill", adaptive=True))
    print(f"    plain {plain['unknowns']} unknowns / {plain['seconds']:.0f} s; adaptive {ada['unknowns']} / {ada['seconds']:.0f} s "
          f"(start {ada['adaptive']['start_unknowns']})")
    assert "adaptive" not in plain and ada["adaptive"]["start_unknowns"] < ada["unknowns"] <= plain["unknowns"]
    assert ada["memory_gb"] <= plain["memory_gb"] and ada["seconds"] > 0


def test_floquet_adaptive_slab():
    """Metal-backed lossy slab under a plane wave: the adaptive cell refinement converges and matches the exact
    oblique-incidence reflectance (TE and TM, 0 and 45 degrees); the periodic faces stay exact translates."""
    from femsolver.floquet import floquet_study, slab_rt
    from femsolver.study import Material, Part, StudySettings
    e, t = 4.0 - 1.0j, 3e-3
    part = Part([(_box(0, 5, 0, 5, 0, 3), Material("lossy", e))], placement="object", fit="fill")
    s = StudySettings(averaging="anisotropic", f_min_ghz=8, f_max_ghz=18, n_freq=4, order=1, threads=2, elements_per_cell=6, adaptive=True,
                      adaptive_delta_s=0.005, adaptive_max_passes=6)
    res = floquet_study([part], s, angles_deg=(0, 45), backing="metal")
    h = res["adaptive"]
    err = 0.0
    for ia, th in enumerate((0, 45)):
        for ip, pol in enumerate(("TE", "TM")):
            r, _ = slab_rt(res["freqs"], [(e, 1, t)], th, pol, backed=True)
            err = max(err, np.abs(res["R"][ia, :, ip] - np.abs(r)**2).max())
    print(f"    {len(h['passes'])} passes, converged {h['converged']}, {res['tets']} tets, |dR| {err:.4f}")
    assert h["converged"] and h["tets"] == res["tets"] and err < 6e-3


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"PASS  {name}  ({time.time() - t0:.1f} s)", flush=True)
