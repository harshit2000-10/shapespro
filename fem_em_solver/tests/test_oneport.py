"""One-port (metal-backed) waveguide studies: S11 against the exact shorted layer, eps_eff from the
short-circuited line method, and outputs without transmission data."""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from femsolver.nrw import shorted_eps  # noqa: E402
from femsolver.study import Material, Part, StudySettings, run_study  # noqa: E402
from femsolver.waveguide import shorted_layer_reflection  # noqa: E402

A = 22.86e-3


def test_shorted_eps_inverts_the_model():
    f = np.linspace(8.2e9, 12.4e9, 12)
    for eps, d in ((4 - 0.4j, 3e-3), (8 - 4j, 2e-3), (2.7 - 0.03j, 10e-3)):
        e = shorted_eps(f, A, shorted_layer_reflection(f, A, eps, d), d, eps_start=(1 + eps) / 2)
        assert np.max(np.abs(e - eps)) < 1e-9, (eps, d)


def test_one_port_study_block():
    import trimesh
    box = np.array(trimesh.creation.box((22.86e-3, 10.16e-3, 3e-3)).triangles)
    box -= box.reshape(-1, 3).min(0)
    eps = 4 - 0.4j
    s = StudySettings(adaptive=False, averaging="anisotropic", ports=1, n_freq=5, order=2, elements_per_cell=6, rcs_angle_points=31, threads=2)
    r = run_study([Part(bodies=[(box, Material("D", eps))], placement="object", fit="fill")], s)
    g = shorted_layer_reflection(s.freqs, A, eps, 3e-3)
    err = np.abs(r["S"][:, 0, 0] - g).max()
    print(f"    max |S11 - exact| {err:.4f}, eps_eff {np.round(r['eps1'][[0, -1]], 4)}")
    assert err < 3e-3 and np.all(r["S"][:, 1, 0] == 0) and np.max(np.abs(r["eps1"] - eps)) < 0.02
    assert np.allclose(r["table"].A, 1 - np.abs(g)**2, atol=5e-3) and r["rcs"] is not None and r["check"] is None
    from femsolver.report import write_outputs
    with tempfile.TemporaryDirectory() as d:
        paths = write_outputs(r, d, "one", "box")
        js = json.load(open(paths["results.json"]))
        assert "one.s1p" in [os.path.basename(p) for p in paths.values()]
        assert js["ports"] == 1 and js["S21"] is None and js["SE_T_dB"] is None and len(js["RL_dB"]) == 5


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"PASS  {name}  ({time.time() - t0:.1f} s)", flush=True)
