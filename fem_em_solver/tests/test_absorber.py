"""Absorber design from the design law and angle x frequency maps (femsolver.absorber)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from femsolver.absorber import angle_map, band_metrics, optimize, rl_db, stack_reflection  # noqa: E402
from femsolver.floquet import slab_rt  # noqa: E402
from femsolver.waveguide import shorted_layer_reflection  # noqa: E402

F = np.linspace(8e9, 12e9, 9)


def test_stack_reflection_matches_references():
    lay = [(4 - 1.1j, None, 1.3 - 0.2j, 3e-3), (2.2 - 0.1j, None, 1.0, 2e-3)]
    for th in (0, 35):
        for pol in ("TE", "TM"):
            r, _ = slab_rt(F, [(e, m, d) for e, _, m, d in lay], th, pol, backed=True)
            assert np.abs(stack_reflection(F, lay, th, pol) - r).max() < 1e-12
            r, t = slab_rt(F, [(e, m, d) for e, _, m, d in lay], th, pol)
            r2, t2 = stack_reflection(F, lay, th, pol, backed=False)
            assert np.abs(r2 - r).max() < 1e-12 and np.abs(t2 - t).max() < 1e-12
    g = stack_reflection(F, [(4 - 1.1j, None, 1.0, 3e-3)], incidence="guide")
    assert np.abs(g - shorted_layer_reflection(F, 22.86e-3, 4 - 1.1j, 3e-3)).max() < 1e-12
    # uniaxial: TM depends on eps_z at oblique incidence, TE does not
    iso = stack_reflection(F, [(3.0, 3.0, 1.0, 3e-3)], 50, "TM")
    uni = stack_reflection(F, [(3.0, 2.0, 1.0, 3e-3)], 50, "TM")
    assert np.abs(iso - uni).max() > 1e-3
    assert np.abs(stack_reflection(F, [(3.0, 2.0, 1.0, 3e-3)], 50, "TE") - stack_reflection(F, [(3.0, None, 1.0, 3e-3)], 50, "TE")).max() == 0


def test_band_metrics_and_angle_map():
    f = np.linspace(8, 12, 41)
    m = band_metrics(f, np.where((f >= 9) & (f <= 10), -20.0, -5.0), -10)
    assert abs(m["bandwidth_ghz"] - 1.1) < 1e-9 and m["contiguous_ghz"] == [9.0, 10.0]     # each point: half a step either side
    assert abs(band_metrics(f, np.full(41, -20.0), -10)["bandwidth_ghz"] - 4.0) < 1e-12
    mp = angle_map(F, [(4 - 1.1j, None, 1.0, 3e-3)], np.array([0.0, 30.0, 60.0]))
    assert mp["TE"].shape == (3, len(F)) and np.allclose(mp["TE"][0], mp["TM"][0])
    assert np.allclose(mp["A_TE"], 1 - 10 ** (mp["TE"] / 10))


def test_optimizer_front():
    from femsolver.learn import DEFAULT_LAW, DesignLaw
    law = DesignLaw.load(DEFAULT_LAW)
    res = optimize(law, 8.2, 12.4, 8 - 4j, families=["gyroid"], max_layers=2, max_cells=6, n_grid=9)
    front = res["front"]
    bw = [d["metrics"]["bandwidth_ghz"] for d in front]
    print("    front: " + ", ".join(f"{d['thickness_mm']:.1f} mm -> {d['metrics']['bandwidth_ghz']:.2f} GHz" for d in front))
    assert res["reached"] and all(b2 > b1 for b1, b2 in zip(bw, bw[1:]))
    assert all(d1["thickness_mm"] < d2["thickness_mm"] for d1, d2 in zip(front, front[1:]))
    # the reported reflection is the transfer-matrix reflection of the reported layers
    from femsolver.absorber import LawLayers
    d = front[-1]
    LL = LawLayers(law, np.linspace(8.2e9, 12.4e9, 41), 8 - 4j, (2.5, 2.5, 2.5))
    lay = []
    for l in d["layers"]:
        et, ez, mu, _ = LL.tensors("gyroid", np.array(l["porosity"]))
        lay.append((et, ez, mu, l["thickness_mm"] * 1e-3))
    rl = rl_db(stack_reflection(np.linspace(8.2e9, 12.4e9, 41), lay, incidence="guide"))
    assert np.abs(rl - np.array(d["rl_db"])).max() < 1e-9
    assert d["angle_map"]["TE"] and len(d["angle_map"]["angles_deg"]) == 33


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"PASS  {name}  ({time.time() - t0:.1f} s)", flush=True)
