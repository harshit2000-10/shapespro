"""Several materials in one study: magnetic layers, stacks, multi-body parts and fill materials.

Every case is built so that the exact answer is a layered slab (layered_sparams).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from femsolver import layered_sparams  # noqa: E402

A, B = 22.86, 10.16                      # WR-90, mm
E1, E2 = 4.0 - 1.0j, 2.5 - 0.2j
M2 = 1.8 - 0.6j                          # a magnetic (ferrite-like) material


def _box(x0, x1, y0, y1, z0, z1):
    import trimesh
    m = trimesh.creation.box(bounds=[[x0, y0, z0], [x1, y1, z1]])
    return np.asarray(m.triangles) * 1e-3


def _settings(**kw):
    from femsolver.study import StudySettings
    base = dict(n_freq=3, check_points=3, rcs_angle_points=21, adaptive=False, order=1, averaging="anisotropic")
    base.update(kw)
    return StudySettings(**base)


def _err(res, layers):
    r11, r21 = layered_sparams(res["freqs"], A * 1e-3, layers)
    S = res["S"]
    return max(np.abs(S[:, 0, 0] - r11).max(), np.abs(S[:, 1, 0] - r21).max())


def test_magnetic_slab_recovers_eps_and_mu():
    from femsolver.study import Material, Part, run_study
    part = Part([(_box(0, 10, 0, 10, 0, 3), Material("ferrite", E2, M2))], placement="object", fit="fill")
    r = run_study([part], _settings(check_metal_backed=False))
    err = _err(r, [(3e-3, E2, M2)])
    e_eps, e_mu = np.abs(r["eps1"] / E2 - 1).max(), np.abs(r["mu1"] / M2 - 1).max()
    print(f"    |dS| {err:.4f}, eps {e_eps:.2%}, mu {e_mu:.2%}")
    assert r["magnetic"] and err < 0.006 and e_eps < 0.01 and e_mu < 0.01


def test_two_layer_stack_with_magnetic_layer():
    """Dielectric layer + magnetic layer: full-wave S, per-layer homogenization, metal-backed check, RCS."""
    from femsolver.rcs import multilayer_metal_backed_reflection
    from femsolver.study import Material, Part, run_study
    lossy = Part([(_box(0, 10, 0, 10, 0, 3), Material("lossy", E1))], placement="object", fit="fill", name="lossy")
    ferrite = Part([(_box(0, 10, 0, 10, 0, 2), Material("ferrite", E2, M2))], placement="object", fit="fill",
                   air_before_mm=1.0, name="ferrite")
    r = run_study([lossy, ferrite], _settings())
    exact = [(3e-3, E1, 1), (1e-3, 1, 1), (2e-3, E2, M2)]
    err = _err(r, exact)
    L = r["layers"]
    assert [x["name"] for x in L] == ["lossy", "air spacer", "ferrite"]
    e1 = np.abs(L[0]["eps"] / E1 - 1).max()
    e2, m2 = np.abs(L[2]["eps"] / E2 - 1).max(), np.abs(L[2]["mu"] / M2 - 1).max()
    g_exact = multilayer_metal_backed_reflection(r["freqs"], [(E1, 1, 3e-3), (1, 1, 1e-3), (E2, M2, 2e-3)], 0.0)[:, 0]
    rcs_err = np.abs(r["rcs"]["reduction_db"] - 20 * np.log10(np.abs(g_exact))).max()
    dgam = np.abs(r["check"]["gamma_fem"] - r["check"]["gamma_model"]).max()
    print(f"    stack |dS| {err:.4f}; layer eps {e1:.2%}, ferrite eps {e2:.2%} mu {m2:.2%}; "
          f"RCS {rcs_err:.3f} dB; check |dGamma| {dgam:.4f}")
    assert r["eps1"] is None and r["hs"] is None and len(r["parts"]) == 2
    assert np.isclose(r["thickness_m"], 6e-3)
    assert err < 0.008 and max(e1, e2, m2) < 0.012 and rcs_err < 0.15 and dgam < 0.02


def test_touching_parts_with_different_element_sizes():
    """Regression: points on the face shared by two touching parts were labelled with the later
    part's material, putting a thin spurious ferrite layer into part 1 (check |dGamma| 0.038)."""
    from femsolver.study import Material, Part, run_study
    low = Part([(_box(0, 10, 0, 10, 0, 4.9), Material("low", 1.42 - 0.01j))], placement="object", fit="fill")
    fer = Part([(_box(0, 10, 0, 10, 0, 1.5), Material("ferrite", 8 - 0.5j, 2.5 - 1.2j))], placement="object", fit="fill")
    r = run_study([low, fer], _settings(elements_per_cell=4))
    err = _err(r, [(4.9e-3, 1.42 - 0.01j, 1), (1.5e-3, 8 - 0.5j, 2.5 - 1.2j)])
    dgam = np.abs(r["check"]["gamma_fem"] - r["check"]["gamma_model"]).max()
    print(f"    touching parts {[round(p['thickness_m'] * 1e3, 2) for p in r['parts']]} mm thick; |dS| {err:.4f}, check |dGamma| {dgam:.4f}")
    assert err < 0.008 and dgam < 0.01


def test_multibody_part_and_fill_material():
    """One part, two bodies stacked inside it (interface NOT on a mesh face) -> layered slab;
    and a half-height body whose empty half is a fill material -> layered slab too."""
    from femsolver.study import Material, Part, run_study
    s = _settings(check_metal_backed=False)
    two = Part([(_box(0, 10, 0, 10, 0, 2.2), Material("a", E1)), (_box(0, 10, 0, 10, 2.2, 5), Material("b", E2))],
               placement="object", fit="fill")
    r = run_study([two], s)
    err_bodies = _err(r, [(2.2e-3, E1, 1), (2.8e-3, E2, 1)])
    fr = {f["name"]: round(f["fraction"], 3) for f in r["material_fractions"]}
    # The part's box is its bodies' bounding box: a 0.3 mm marker body of the fill material at the
    # top makes it 5 mm tall, so 2 .. 5 mm is fill material above the 2 mm body.
    lower = Part([(_box(0, 10, 0, 10, 0, 2.0), Material("a", E1)), (_box(0, 10, 0, 10, 4.7, 5.0), Material("resin", E2))],
                 placement="object", fit="fill", fill=Material("resin", E2))
    r3 = run_study([lower], s)
    err_fill = _err(r3, [(2e-3, E1, 1), (3e-3, E2, 1)])
    print(f"    two bodies |dS| {err_bodies:.4f} (fractions {fr}); fill material |dS| {err_fill:.4f}")
    # The interface at 2.2 mm is off the mesh faces, so its meshed position depends on the mesh realization:
    # with everything else fixed, changing only the air lines (8 / 15 / 26 / 40 / 51.5 mm) gave fraction a =
    # 0.447 / 0.441 / 0.441 / 0.446 / 0.450 and |dS| = 0.0071 / 0.0078 / 0.0071 / 0.0109 / 0.0095 at Coarse.
    assert abs(fr["a"] - 0.44) < 0.012 and abs(fr["b"] - 0.56) < 0.012
    # interfaces off the mesh faces are carried by sub-cell averaging: 0.012 / 0.007 / 0.005
    # at 4 / 6 / 8 elements per cell (conforming interfaces give ~0.0015)
    assert err_bodies < 0.012 and err_fill < 0.012


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"PASS  {name}  ({time.time() - t0:.1f} s)", flush=True)
