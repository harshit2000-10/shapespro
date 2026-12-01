"""Symmetric waveguide runs: a sample mirror-symmetric about the guide's centre lines solved on a half or quarter of
the guide (PMC wall on x = a/2, PEC wall on y = b/2), against the whole guide; the symmetry check of a placed
sample (study.guide_symmetry); a study end to end (S, the field maps' absorbed power)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from femsolver import RectWaveguide, box_mesh, grid_coords  # noqa: E402

A, B = 0.02286, 0.01016


def _guide(sym, order, terminate):
    """A lossy inclusion centred in a dielectric slab, meshed over the part of the guide that `sym` keeps."""
    h = 1.2e-3
    a, b = A / 2 if sym[0] else A, B / 2 if sym[1] else B
    xb = sorted({0, a, *(v for v in (A / 2 - 4e-3, A / 2 + 4e-3, A / 2) if v <= a + 1e-12)})
    yb = sorted({0, b, *(v for v in (B / 2 - 2.5e-3, B / 2 + 2.5e-3, B / 2) if v <= b + 1e-12)})
    zb = [0, 0.010, 0.013, 0.017, 0.020] + ([0.030] if terminate == "port" else [])
    m = box_mesh(grid_coords(xb, h), grid_coords(yb, h), grid_coords(zb, h))
    c = m.centroids
    slab = (c[:, 2] > 0.010) & (c[:, 2] < 0.020)
    ins = (np.abs(c[:, 0] - A / 2) < 4e-3) & (np.abs(c[:, 1] - B / 2) < 2.5e-3) & (c[:, 2] > 0.013) & (c[:, 2] < 0.017)
    return RectWaveguide(m, eps_r=np.where(ins, 6 - 2j, np.where(slab, 2.2 - 0.05j, 1.0)), order=order, port_modes=6,
                         terminate=terminate, symmetry=sym)


def test_half_and_quarter_guide_match_the_whole():
    """Order 2: the half guides and the quarter give the whole guide's S (two-port and one-port) to the mesh's own
    asymmetry (the box mesh is not mirror-symmetric), with the symmetric port modes only."""
    freqs = [8.5e9, 11.0e9]
    for term in ("port", "short"):
        ref = None
        for sym in [(False, False), (True, False), (False, True), (True, True)]:
            wg = _guide(sym, 2, term)
            S = np.array([wg.sparams(f) for f in freqs])
            if ref is None:
                ref, n0 = S, wg.n_free
                continue
            d = np.abs(S - ref).max()
            print(f"    {term:5s} {sym}: {wg.n_free} unknowns ({wg.n_free / n0:.2f}), modes {[m.name for m in wg.modes]}, |dS| {d:.1e}")
            assert d < 1e-4
            assert all(m.m % 2 == 1 for m in wg.modes) if sym[0] else True
            assert all(m.n % 2 == 0 for m in wg.modes) if sym[1] else True
        assert np.abs(ref[:, 0, 0]).min() > 0.05                          # the inclusion reflects: not a trivial match


def _lattice(cx, cy, shift=0.0, r=1.7e-3):
    import trimesh
    from femsolver.study import Material, Part
    cz = 5e-3
    sph = np.asarray(trimesh.creation.icosphere(subdivisions=3, radius=r).triangles) + [cx / 2 + shift, cy / 2, cz / 2]
    marker = np.array([[[0, 0, 0], [cx, 0, 0], [0, cy, 0]], [[0, 0, cz], [cx, cy, cz], [0, cy, cz]]])
    return [Part(bodies=[(sph, Material("lossy", 5 - 1.5j)), (marker, Material("Air", 1.0))], placement="periodic", cells_thick=1)]


def test_symmetry_check():
    """guide_symmetry: a symmetric cell is cut when the lattice is centred (or a whole number of cells fits), not
    when it starts at the wall with cut cells of different sizes, nor when the cell itself is asymmetric."""
    from femsolver.study import StudySettings, _Stack, guide_symmetry
    cases = [((5.5e-3, 5.0e-3, 0.0), "centre", (True, True)),
             ((5.5e-3, 5.0e-3, 0.0), "wall", (False, False)),
             ((A / 4, B / 2, 0.0), "wall", (True, True)),                  # 4 x 2 cells: symmetric from the wall
             ((5.5e-3, 5.0e-3, 0.8e-3), "centre", (False, True))]          # sphere off-centre in x
    for (cx, cy, shift), align, want in cases:
        s = StudySettings(averaging="anisotropic", lattice_align=align)
        got, why = guide_symmetry(_Stack(_lattice(cx, cy, shift), s, 8e-3), s)
        print(f"    cell {cx * 1e3:.3f} x {cy * 1e3:.3f}, shift {shift * 1e3:.1f} mm, {align}: {got} {why}")
        assert got == want


def test_study_quarter_guide():
    """A study of a centred sphere lattice (sub-cell averaging) runs on a quarter of the guide; on brick meshes whose
    whole-guide grid has the centre lines (so the quarter is the same mesh), S matches the whole guide, and the field
    maps' absorbed power (the quarter's, times 4) matches 1 - |S11|^2 - |S21|^2."""
    import femsolver.study as st
    from femsolver.study import StudySettings, run_study
    orig = st._structured_grid

    def grid(regions, s, a, b, L, tail=None):
        extra = list(regions)
        if a > 0.75 * s.a_mm * 1e-3:
            extra.append((s.a_mm * 5e-4, s.a_mm * 5e-4, 0, b, 0, 0, 1, 1, 1))
        if b > 0.75 * s.b_mm * 1e-3:
            extra.append((0, a, s.b_mm * 5e-4, s.b_mm * 5e-4, 0, 0, 1, 1, 1))
        return orig(extra, s, a, b, L, tail)
    st._structured_grid = grid
    try:
        out = {}
        for sym in ("off", "auto"):
            s = StudySettings(averaging="anisotropic", adaptive=False, order=1, n_freq=3, elements_per_cell=4, threads=2,
                              lattice_align="centre", wg_symmetry=sym, mesher="hex", gap_mm=8.0, field_maps=True)
            out[sym] = run_study(_lattice(5.5e-3, 5.0e-3), s)
    finally:
        st._structured_grid = orig
    w, q = out["off"], out["auto"]
    d = np.abs(q["S"] - w["S"]).max()
    fa = [(a["absorbed"], a["A_sparams"]) for a in q["fields"]["at"]]
    print(f"    whole {w['unknowns']} unknowns, quarter {q['unknowns']}: |dS| {d:.1e}; absorbed (fields, S) {np.round(fa, 4).tolist()}")
    assert q["symmetry"]["copies"] == 4 and w["symmetry"]["copies"] == 1
    assert d < 3e-4 and q["unknowns"] < 0.3 * w["unknowns"]
    assert all(abs(f - s_) < 2e-3 for f, s_ in fa)


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"PASS  {name}  ({time.time() - t0:.1f} s)", flush=True)
