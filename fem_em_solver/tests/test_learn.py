"""Design laws: physics baselines, TPMS descriptors, the DesignLaw predictor and its inverse.
PySR itself is not needed here (the law is a saved equation)."""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from femsolver import learn, tpms  # noqa: E402

CUBE = (2.5, 2.5, 2.5)
GEOM = [n for n in learn.FEATURES if n not in ("eps_s_r", "tan_s")]


def test_baselines_bounds():
    """HS and Bruggeman sit inside the Wiener bounds and reach the pure phases at f = 0, 1."""
    f = np.linspace(0.05, 0.95, 19)
    for eps_s in (2.7, 8.0):
        lo, hi = learn.wiener(f, eps_s)
        hs = learn.hs_upper(f, eps_s)
        br = learn.bruggeman(f, eps_s).real
        assert np.all(lo <= hs + 1e-12) and np.all(hs <= hi + 1e-12)
        assert np.all(lo <= br + 1e-9) and np.all(br <= hi + 1e-9)
    assert abs(learn.bruggeman(1e-9, 8 - 4j) - 1) < 1e-6 and abs(learn.bruggeman(1 - 1e-9, 8 - 4j) - (8 - 4j)) < 1e-6
    # zeta = 0 and 1 give the bounds
    lo, hi = learn.wiener(0.3, 4 - 0.4j)
    assert abs(learn.eps_from_zeta(0, 0.3, 4 - 0.4j) - lo) < 1e-12 and abs(learn.eps_from_zeta(1, 0.3, 4 - 0.4j) - hi) < 1e-12


def test_family_descriptors():
    """Analytic gyroid descriptors match the conforming-mesh values the sweep measured
    (S_v L = 5.949 for the cubic sheet gyroid at porosity 0.7) and the genus is 5."""
    d = learn.family_descriptors("gyroid", 0.7, CUBE)
    print(f"    gyroid 0.7: S_v L {d[0]['S_v_L']:.4f}, genus {d[0]['genus_cell']:.0f}")
    assert abs(d[0]["S_v_L"] / 5.9487 - 1) < 0.01 and d[0]["genus_cell"] == 5
    assert all(abs(x["aspect_E"] - 1) < 1e-9 for x in d)
    d = learn.family_descriptors("gyroid", 0.6, (3.667, 2.5, 2.5))       # 6x4x2 cell
    assert abs(d[0]["S_v_L"] / 5.8955 - 1) < 0.01 and d[0]["aspect_E"] > 1.2 > d[1]["aspect_E"]
    assert d[0]["fab_E"] > 2 / 3 > d[1]["fab_E"]          # walls align with the stretched axis


def test_shape_descriptors_match_family():
    """Descriptors measured on a cell's triangles (any imported cell) agree with the analytic ones."""
    c = np.array(CUBE) * 1e-3
    off = tpms.offset_for_porosity("gyroid", 0.7)
    tri = tpms.triangles("gyroid", c, off, n=64)
    m = learn.shape_descriptors(tri, c)[0]
    a = learn.family_descriptors("gyroid", 0.7, CUBE)[0]
    print(f"    mesh: porosity {m['porosity']:.4f}, S_v L {m['S_v_L']:.3f}, genus {m['genus_cell']:.0f} | "
          f"analytic: {a['porosity']:.4f}, {a['S_v_L']:.3f}, {a['genus_cell']:.0f}")
    assert abs(m["porosity"] - a["porosity"]) < 0.01
    assert abs(m["S_v_L"] / a["S_v_L"] - 1) < 0.03
    assert m["genus_cell"] == 5
    assert all(abs(x["fab_E"] - 2 / 3) < 0.01 for x in learn.shape_descriptors(tri, c))   # cubic symmetry


def _toy_law():
    feats = learn.FEATURES
    return learn.DesignLaw({
        "target": "zeta_r", "features": feats, "equation": "0.83 + 0.47*log(aspect_E) - 0.2*porosity",
        "zeta_i_mean": 0.0, "families": ["gyroid", "schwarz_p", "diamond"], "n_rows": 1,
        "ranges": {"porosity": [0.5, 0.8], "S_v_L": [3.5, 12], "genus_cell": [3, 21], "aspect_E": [0.6, 1.35], "fab_E": [0.35, 0.85],
                   "eps_s_r": [2.7, 8], "tan_s": [0.011, 0.5]},
        "fit_errors": {}, "pareto": [], "validation": {}})


def test_designlaw_predict_and_warnings():
    law = _toy_law()
    out = law.predict_family("gyroid", 0.7, CUBE, 2.7 - 0.03j)
    lo, hi = out["wiener"]
    assert out["warnings"] == [] and lo.real < out["eps"][1].real < hi.real
    assert abs(out["eps"][0] - out["eps"][2]) < 1e-12                      # cubic: isotropic
    out = law.predict_family("gyroid", 0.92, CUBE, 12 - 0.1j)               # porosity and eps out of range
    assert any("porosity" in w for w in out["warnings"]) and any("eps_s_r" in w for w in out["warnings"])
    out = law.predict_family("lidinoid", 0.7, CUBE, 2.7 - 0.03j, kind="upper")
    assert any("not one of the fitted" in w for w in out["warnings"]) and any("skeletal" in w for w in out["warnings"])
    with tempfile.TemporaryDirectory() as d:                                 # JSON round trip
        p = os.path.join(d, "law.json")
        with open(p, "w") as fh:
            json.dump(law.data, fh)
        x = {**learn.family_descriptors("gyroid", 0.6, CUBE)[1], "eps_s_r": 4.0, "tan_s": 0.1}
        assert abs(learn.DesignLaw.load(p).zeta(x)[0] - law.zeta(x)[0]) < 1e-12


def test_designlaw_inverse():
    """inverse() returns the porosity whose prediction hits the target."""
    law = _toy_law()
    p = law.inverse("gyroid", CUBE, 2.7 - 0.03j, target=1.6)
    got = law.predict_family("gyroid", p, CUBE, 2.7 - 0.03j)["eps"][1].real
    print(f"    target 1.6 -> porosity {p:.4f} -> eps' {got:.4f}")
    assert abs(got - 1.6) < 2e-3
    assert law.inverse("gyroid", CUBE, 2.7 - 0.03j, target=5.0) is None   # beyond the solid itself


def test_installed_law_beats_hs():
    """The installed law (femsolver/data) reproduces the dataset better than Hashin-Shtrikman."""
    path = os.path.join(os.path.dirname(__file__), "..", "results", "design_laws", "tpms_dataset.csv")
    if not (os.path.isfile(learn.DEFAULT_LAW) and os.path.isfile(path)):
        print("    (no dataset or law installed: skipped)")
        return
    law = learn.DesignLaw.load(learn.DEFAULT_LAW)
    df = learn.load(path)
    f, es, e = learn._rows(df)
    pred = np.array([law.predict([r[GEOM].to_dict()], complex(r.eps_s_r, r.eps_s_i))["eps"][0]
                     for _, r in df.iterrows()])
    law_err = np.mean(np.abs(pred.real / e.real - 1)) * 100
    hs_err = np.mean(np.abs(learn.hs_upper(f, es).real / e.real - 1)) * 100
    print(f"    eps' mean error: law {law_err:.2f} %, HS upper {hs_err:.2f} % ({len(df)} rows)")
    assert law_err < hs_err and law_err < 2.0


def test_ntop_gyroid_vs_conforming():
    """An imported cell the law never saw (nTop gyroid STL, 29.8 % solid): descriptors measured on
    its mesh, eps_yy against the conforming cell homogenization (README: 1.419-0.0067j, 2.538-0.819j)."""
    stl = os.path.join(os.path.dirname(__file__), "..", "..", "ShapeSpro", "examples", "n top gyroid_30k.stl")
    if not (os.path.isfile(stl) and os.path.isfile(learn.DEFAULT_LAW)):
        print("    (nTop example or law missing: skipped)")
        return
    from femsolver.shape_io import read_shape
    tri = np.asarray(read_shape(stl)[0], float) * 1e-3
    tri -= tri.reshape(-1, 3).min(0)
    desc = learn.shape_descriptors(tri, tri.reshape(-1, 3).max(0))
    assert desc[1]["genus_cell"] == 5 and abs(desc[1]["S_v_L"] / 5.935 - 1) < 0.01
    law = learn.DesignLaw.load(learn.DEFAULT_LAW)
    for eps_s, ref in ((2.7 - 0.03j, 1.419 - 0.0067j), (8 - 4j, 2.538 - 0.819j)):
        e = law.predict(desc, eps_s)["eps"][1]
        print(f"    eps_s {eps_s}: law {e:.4f}, conforming FEM {ref}")
        assert abs(e.real / ref.real - 1) < 0.015 and abs(e.imag / ref.imag - 1) < 0.06



def test_user_rows_become_dataset_rows():
    """Cell solves added by the user turn into dataset rows (zeta from the Wiener bounds) for a refit."""
    rows = [{"porosity": 0.7, "S_v_L": 5.9, "genus_cell": 5.0, "aspect_E": 1.0, "fab_E": 0.6667, "eps_s_r": 8.0,
             "tan_s": 0.5, "eps_r": 2.2537, "eps_i": -0.792, "family": "gyroid"}]
    df = learn.user_frame(rows, weight=5)
    lo, hi = learn.wiener(0.3, 8 - 4j)
    z = (complex(2.2537, -0.792) - lo) / (hi - lo)
    assert abs(df["zeta_r"][0] - z.real) < 1e-12 and df["weight"][0] == 5 and df["eps_s_i"][0] == -4.0

if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"PASS  {name}  ({time.time() - t0:.1f} s)", flush=True)
