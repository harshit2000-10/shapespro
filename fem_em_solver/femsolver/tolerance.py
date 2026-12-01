"""Tolerance (uncertainty) analysis of a run by Monte Carlo on the homogenized sample.

A finished run gives eps_eff(f) (and mu_eff) of the sample. Manufacturing and measurement
tolerances are propagated through exact models of the fixture, so thousands of samples cost
milliseconds instead of FEM runs:

  solid eps' and loss tangent  (relative std. dev.)    } through the lattice's mixing position
  wall thickness               (std. dev., m)           } zeta between the Wiener bounds, held
                                                          fixed (the topology does not change):
      eps_eff = lo + zeta (hi - lo),  zeta = (eps_eff - lo) / (hi - lo) from the run;
      a wall change dt moves the solid fraction by S_v dt / 2 (both faces of every wall);
  sample thickness             (std. dev., m)
  air gaps to the guide walls  (uniform 0..max, m): the sample is smaller than the opening.
      Along E (y, broad walls): the gap is in series with the sample,
          eps_app = b / ((b - g) / eps + g)          (the dominant waveguide error);
      along x (narrow walls, parallel to E): parallel, weighted by the TE10 field sin^2(pi x / a).

Each sample's S-parameters come from the exact layered model of the fixture (waveguide two-port
or shorted one-port). Results: percentiles (5, 50, 95) of |S11|, |S21| in dB, A, the eps an
NRW measurement would report, and a one-at-a-time sensitivity of mean A and best return loss.
"""
import numpy as np

from .learn import wiener
from .waveguide import layered_sparams, shorted_layer_reflection

PARAMS = ("eps_r", "tan_d", "wall", "thickness", "gap_y", "gap_x")


def _db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-12))


def _xgap_weight(g, a):
    """Share of the TE10 field energy sin^2(pi x / a) within g / 2 of each narrow wall."""
    h = np.clip(np.asarray(g, float) / 2, 0, a / 2)
    return 2 * (h - a / (2 * np.pi) * np.sin(2 * np.pi * h / a)) / a


def apparent_eps(eps, a, b, gap_y=0.0, gap_x=0.0):
    """eps a waveguide measurement sees for a sample with air gaps (series along E, parallel across)."""
    e = b / ((b - gap_y) / eps + gap_y)
    return e - (e - 1) * _xgap_weight(gap_x, a)


def analyse(freqs, eps_eff, thickness, a, b, ports=2, mu_eff=None, eps_s=None, solid_fraction=None,
            sv=None, sigma=None, n=500, seed=0):
    """Monte Carlo over the tolerances in `sigma` (dict; missing = 0):
        eps_r, tan_d: relative std. dev. of the solid's eps' and loss tangent
        wall, thickness: std. dev. (m);  gap_y, gap_x: largest air gap (m, uniform from 0)
    eps_s / solid_fraction / sv (interface area per volume, 1/m) describe the lattice; without them
    the eps_r / tan_d tolerances act on eps_eff directly and wall is ignored."""
    sig = {k: float((sigma or {}).get(k, 0.0)) for k in PARAMS}
    f = np.asarray(freqs, float)
    eps_eff = np.asarray(eps_eff, complex)
    mu_eff = np.ones_like(eps_eff) if mu_eff is None else np.asarray(mu_eff, complex)
    lattice = eps_s is not None and solid_fraction is not None and 0 < solid_fraction < 1
    if lattice:
        lo, hi = wiener(solid_fraction, complex(eps_s))
        zeta = (eps_eff - lo) / (hi - lo)
    rng = np.random.default_rng(seed)

    def draw(k):
        if k in ("gap_y", "gap_x"):
            return rng.uniform(0, 1, n) * sig[k]
        return rng.standard_normal(n) * sig[k]
    d = {k: draw(k) for k in PARAMS}

    def sample_eps(de_r, dtan, dwall):
        if lattice:
            es = complex(eps_s)
            tan = -es.imag / es.real
            es_k = es.real * (1 + de_r) * (1 - 1j * tan * (1 + dtan))
            fs = np.clip(solid_fraction + (sv or 0.0) * dwall / 2, 1e-3, 0.999)
            lo_k, hi_k = wiener(fs, es_k)
            return lo_k + zeta * (hi_k - lo_k)
        tan = -eps_eff.imag / eps_eff.real
        return eps_eff.real * (1 + de_r) * (1 - 1j * tan * (1 + dtan))

    def model(e, t, gy, gx):
        e_app = apparent_eps(e, a, b, gy, gx)
        if ports == 1:
            s11 = shorted_layer_reflection(f, a, e_app, t, mu_eff)
            return s11, np.zeros_like(s11), e_app
        s11, s21 = layered_sparams(f, a, [(t, e_app, mu_eff)])
        return s11, s21, e_app

    def metrics(s11, s21):
        A = 1 - np.abs(s11)**2 - np.abs(s21)**2
        return {"S11_dB": _db(s11), "S21_dB": _db(s21) if ports == 2 else None, "A": A}

    nom = model(eps_eff, thickness, 0.0, 0.0)
    nominal = metrics(*nom[:2])
    samples = {"S11_dB": [], "S21_dB": [], "A": [], "eps_r": [], "eps_i": []}
    for i in range(n):
        e = sample_eps(d["eps_r"][i], d["tan_d"][i], d["wall"][i])
        s11, s21, e_app = model(e, max(thickness + d["thickness"][i], 1e-6), d["gap_y"][i], d["gap_x"][i])
        m = metrics(s11, s21)
        for k in ("S11_dB", "A"):
            samples[k].append(m[k])
        if ports == 2:
            samples["S21_dB"].append(m["S21_dB"])
        samples["eps_r"].append(e_app.real)
        samples["eps_i"].append(-e_app.imag)
    bands = {}
    for k, v in samples.items():
        if not v:
            continue
        v = np.array(v)
        bands[k] = {"p5": np.percentile(v, 5, axis=0), "p50": np.percentile(v, 50, axis=0),
                    "p95": np.percentile(v, 95, axis=0), "std": v.std(axis=0)}

    # one-at-a-time sensitivity: +1 sigma (gaps: their maximum) on band-mean A and best return loss
    sens = []
    base_A, base_rl = float(nominal["A"].mean()), float(-nominal["S11_dB"].max() if ports == 2 else -nominal["S11_dB"].min())
    for k in PARAMS:
        if not sig[k]:
            continue
        kw = {"de_r": 0.0, "dtan": 0.0, "dwall": 0.0}
        t, gy, gx = thickness, 0.0, 0.0
        if k == "eps_r":
            kw["de_r"] = sig[k]
        elif k == "tan_d":
            kw["dtan"] = sig[k]
        elif k == "wall":
            kw["dwall"] = sig[k]
        elif k == "thickness":
            t = thickness + sig[k]
        elif k == "gap_y":
            gy = sig[k]
        else:
            gx = sig[k]
        s11, s21, _ = model(sample_eps(**kw), t, gy, gx)
        m = metrics(s11, s21)
        rl = float(-m["S11_dB"].max() if ports == 2 else -m["S11_dB"].min())
        sens.append({"param": k, "dA_mean": float(m["A"].mean() - base_A), "d_best_rl_dB": rl - base_rl,
                     "dS11_dB_max": float(np.abs(m["S11_dB"] - nominal["S11_dB"]).max())})
    sens.sort(key=lambda r: -abs(r["dS11_dB_max"]))
    return {"freqs": f, "n": n, "sigma": sig, "lattice_model": bool(lattice), "nominal": nominal,
            "bands": bands, "sensitivity": sens, "ports": ports}
