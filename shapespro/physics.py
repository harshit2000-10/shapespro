"""Post-run physics tools on saved runs, and dispersion fitting of materials.

    angle_map(run_dir, ...)            plane-wave reflection of the run's homogenized sample over angle x frequency
    fit_material(...)                  causal dispersion model + Kramers-Kronig check of eps(f) data
All take and return plain JSON-ready data; complex numbers travel as [re, im] (loss as eps'' > 0
where the interface shows it).
"""
import json
import os

import numpy as np

from . import paths  # noqa: F401  (puts femsolver on sys.path)
from femsolver import dispersion


def _run(run_dir):
    with open(os.path.join(run_dir, "results.json")) as fh:
        return json.load(fh)


def _cx(v):
    """Complex array from results.json ({"re": [...], "im": [...]}) or [[re, im], ...]."""
    if v is None:
        return None
    if isinstance(v, dict):
        return np.asarray(v["re"], float) + 1j * np.asarray(v["im"], float)
    return np.array([complex(a, b) for a, b in v])


def _sample(d):
    """(freqs Hz, eps_eff, mu_eff or None, thickness m) of a run with a single homogenized layer."""
    if d.get("kind") == "floquet":
        raise ValueError("a plane-wave run has no waveguide eps_eff: use a waveguide run (or a free-space one at 0 deg)")
    eps = _cx(d.get("eps1"))
    if eps is None or not np.all(np.isfinite(eps)):
        raise ValueError("this run has no eps_eff for the whole sample (a stack, or an object that does not fill "
                         "the guide); the angle map needs one full-width layer")
    return np.array(d["freq_ghz"]) * 1e9, eps, _cx(d.get("mu1")), d["thickness_mm"] * 1e-3


def angle_map(run_dir, backing="metal", angle_max=80.0, thickness_mm=None):
    """TE and TM reflection (dB) and absorptance of the run's homogenized sample (eps_eff, mu_eff from
    NRW, isotropic) as a plane wave hits it from 0 to angle_max degrees: metal-backed or free-standing."""
    from femsolver.absorber import angle_map as amap
    d = _run(run_dir)
    if d.get("kind") == "floquet":                    # the free-space NRW of a free-standing array at 0 deg
        if not d.get("eps_fs"):
            raise ValueError("this plane-wave run has no free-space eps_eff (it needs a free-standing array at 0 deg)")
        f, eps, mu, t = np.array(d["freq_ghz"]) * 1e9, _cx(d["eps_fs"]), _cx(d.get("mu_fs")), d["thickness_mm"] * 1e-3
    else:
        f, eps, mu, t = _sample(d)
    if thickness_mm:
        t = float(thickness_mm) * 1e-3
    step = 2.5 if angle_max > 40 else 1.0
    m = amap(f, [(eps, None, 1.0 if mu is None else mu, t)], np.arange(0.0, float(angle_max) + 1e-9, step),
             backed=backing == "metal")
    return {"freq_ghz": m["f_ghz"], "angles_deg": m["angles_deg"], "TE": m["TE"].tolist(), "TM": m["TM"].tolist(),
            "A_TE": m["A_TE"].tolist(), "A_TM": m["A_TM"].tolist(), "backing": backing, "thickness_mm": t * 1e3,
            "magnetic": mu is not None}


def fit_material(f_ghz, eps_r, eps_i, kind="auto", n_poles=1, sigma=True, band_ghz=None):
    """Causal fit of eps(f) data (eps_i = loss eps'' > 0) and its Kramers-Kronig check. Returns the model
    spec, the fit quality, every model tried, the KK prediction, and model curves over the data and the
    band of interest (band_ghz) for plotting."""
    f = np.asarray(f_ghz, float) * 1e9
    e = np.asarray(eps_r, float) - 1j * np.abs(np.asarray(eps_i, float))
    ok = np.isfinite(e) & (f > 0)
    f, e = f[ok], e[ok]
    if len(f) < 2:
        raise ValueError("need at least two frequencies to fit a dispersion model")
    o = np.argsort(f)
    f, e = f[o], e[o]
    if kind == "auto":
        spec, info, tries = dispersion.best_fit(f, e, sigma=sigma)
    else:
        spec, info = dispersion.fit(f, e, kind, int(n_poles), sigma)
        tries = [{"kind": kind, "n_poles": int(n_poles), "spec": spec, **info}]
    kk = dispersion.kk_check(f, e) if len(f) >= 4 else None
    lo = min(f.min(), (band_ghz[0] * 1e9) if band_ghz else f.min())
    hi = max(f.max(), (band_ghz[1] * 1e9) if band_ghz else f.max())
    grid = np.geomspace(lo, hi, 160) if hi / lo > 4 else np.linspace(lo, hi, 160)
    m = dispersion.evaluate(spec, grid)
    out = {"spec": spec, "describe": info["describe"], "rms_rel": info["rms_rel"], "max_rel": info["max_rel"],
           "tries": [{"kind": t["kind"], "n_poles": t["n_poles"], "rms_rel": t["rms_rel"], "describe": t["describe"]}
                     for t in tries],
           "data": {"f_ghz": (f / 1e9).tolist(), "eps_r": e.real.tolist(), "eps_i": (-e.imag).tolist()},
           "model": {"f_ghz": (grid / 1e9).tolist(), "eps_r": m.real.tolist(), "eps_i": (-m.imag).tolist()},
           "kk": None if kk is None else {"eps_r_kk": kk["eps_r_kk"].tolist(), "rms_rel_kk": kk["rms_rel_kk"],
                                          "verdict": kk["verdict"], "sigma": kk["sigma"]}}
    if band_ghz:
        fb = np.array(band_ghz, float) * 1e9
        mid = dispersion.evaluate(spec, [fb.mean()])[0]
        out["band_ghz"] = list(band_ghz)
        out["nominal"] = [float(mid.real), float(-mid.imag)]
        out["extrapolated"] = bool(fb[0] < f.min() * 0.999 or fb[1] > f.max() * 1.001)
    return out


def fit_material_record(rec, run_band_ghz=None, **kw):
    """fit_material on a library record's measured curve."""
    c = rec.get("curve")
    if not c or len(c.get("f_ghz", [])) < 2:
        raise ValueError(f"'{rec.get('name')}' has no measured curve to fit; enter data or use a run's eps_eff")
    er = np.asarray(c["eps_r"], float)
    ei = er * np.asarray(c.get("tan_d", np.zeros(len(er))), float)
    return fit_material(c["f_ghz"], er, ei, band_ghz=run_band_ghz, **kw)


def fit_run(run_dir, band_ghz=None, **kw):
    """fit_material on a run's extracted eps_eff (e.g. to reuse a lattice as a dispersive material)."""
    d = _run(run_dir)
    f, eps, _, _ = _sample(d)
    return fit_material(f / 1e9, eps.real, -eps.imag, band_ghz=band_ghz, **kw)
