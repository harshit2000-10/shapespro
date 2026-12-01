"""Frequency-dependent (dispersive) materials: causal models, fitting to data, Kramers-Kronig check.

Convention: exp(+j w t), so a lossy material has eps = eps' - j eps'' with eps'' > 0.

A model is a JSON-ready dict ("spec"):
    {"type": "constant",   "eps": [eps', eps'']}
    {"type": "debye",      "eps_inf": .., "poles": [[d_eps, tau_s], ...], "sigma": S/m}
    {"type": "cole_cole",  "eps_inf": .., "d_eps": .., "tau": s, "alpha": 0..1, "sigma": S/m}
    {"type": "lorentz",    "eps_inf": .., "poles": [[d_eps, f0_hz, gamma_hz], ...], "sigma": S/m}
    {"type": "drude",      "eps_inf": .., "fp": hz, "gamma": hz}
    {"type": "table",      "f_hz": [...], "eps_r": [...], "eps_i": [...]}      (measured; interpolated)

    eps = evaluate(spec, freqs)                                   # complex array
    spec, info = fit(freqs, eps, "debye", n_poles=2, sigma=True)   # least squares, causal by construction
    kk = kk_check(freqs, eps)                                     # eps' predicted from eps'' and the error

Debye: eps_inf + sum d / (1 + j w tau); Cole-Cole: d / (1 + (j w tau)^(1 - alpha)); Lorentz:
d f0^2 / (f0^2 - f^2 + j f gamma); Drude: -fp^2 / (f^2 - j f gamma); conductivity: -j sigma / (w eps0).
Every model except "table" is causal, so it satisfies Kramers-Kronig exactly.
"""
import json

import numpy as np

EPS0 = 8.8541878128e-12
TYPES = ("constant", "debye", "cole_cole", "lorentz", "drude", "table")


def _w(f):
    return 2 * np.pi * np.asarray(f, float)


def evaluate(spec, freqs):
    """Complex eps (eps' - j eps'') of a model at freqs (Hz)."""
    if isinstance(spec, str):
        spec = json.loads(spec)
    f = np.asarray(freqs, float)
    t = spec["type"]
    if t == "constant":
        e = spec["eps"]
        return np.full(f.shape, complex(e[0], -abs(e[1])) if isinstance(e, (list, tuple)) else complex(e))
    if t == "table":
        ff = np.asarray(spec["f_hz"], float)
        o = np.argsort(ff)
        er = np.interp(f, ff[o], np.asarray(spec["eps_r"], float)[o])
        ei = np.interp(f, ff[o], np.abs(np.asarray(spec["eps_i"], float))[o])
        return er - 1j * ei
    w = _w(f)
    e = np.full(f.shape, complex(spec.get("eps_inf", 1.0)))
    if t == "debye":
        for d, tau in spec["poles"]:
            e = e + d / (1 + 1j * w * tau)
    elif t == "cole_cole":
        e = e + spec["d_eps"] / (1 + (1j * w * spec["tau"]) ** (1 - spec.get("alpha", 0.0)))
    elif t == "lorentz":
        for d, f0, g in spec["poles"]:
            e = e + d * f0**2 / (f0**2 - f**2 + 1j * f * g)
    elif t == "drude":
        e = e - spec["fp"]**2 / (f**2 - 1j * f * spec["gamma"])
    else:
        raise ValueError(f"unknown dispersion model '{t}' (one of {', '.join(TYPES)})")
    sigma = spec.get("sigma", 0.0)
    if sigma:
        e = e - 1j * sigma / (w * EPS0)
    return e


def describe(spec):
    """One line for logs and reports."""
    if isinstance(spec, str):
        spec = json.loads(spec)
    t = spec["type"]
    sig = f", sigma {spec['sigma']:.3g} S/m" if spec.get("sigma") else ""
    if t == "constant":
        e = spec["eps"]
        return f"constant {e[0]:.4g} - j{abs(e[1]):.4g}"
    if t == "table":
        return f"measured table, {len(spec['f_hz'])} points, {min(spec['f_hz']) / 1e9:.3g}-{max(spec['f_hz']) / 1e9:.3g} GHz"
    if t == "debye":
        poles = "; ".join(f"d {d:.3g}, tau {tau * 1e12:.3g} ps" for d, tau in spec["poles"])
        return f"Debye eps_inf {spec['eps_inf']:.4g}, {poles}{sig}"
    if t == "cole_cole":
        return (f"Cole-Cole eps_inf {spec['eps_inf']:.4g}, d {spec['d_eps']:.3g}, tau {spec['tau'] * 1e12:.3g} ps, "
                f"alpha {spec.get('alpha', 0):.3f}{sig}")
    if t == "lorentz":
        poles = "; ".join(f"d {d:.3g}, f0 {f0 / 1e9:.4g} GHz, gamma {g / 1e9:.3g} GHz" for d, f0, g in spec["poles"])
        return f"Lorentz eps_inf {spec['eps_inf']:.4g}, {poles}{sig}"
    if t == "drude":
        return f"Drude eps_inf {spec['eps_inf']:.4g}, fp {spec['fp'] / 1e9:.4g} GHz, gamma {spec['gamma'] / 1e9:.4g} GHz"
    return t


# ---------------------------------------------------------------- fitting ----

def _pack(kind, n, sigma):
    """(names, x0 builder, unpack) for the least-squares parameter vector (log scales for rates)."""
    def unpack(x, fmin, fmax):
        x = np.clip(x, -80, 80)
        i = 0
        spec = {"type": kind, "eps_inf": 1.0 + np.exp(x[i])}
        i += 1
        if kind == "debye":
            spec["poles"] = [[float(np.exp(x[i + 2 * k])), float(np.exp(x[i + 2 * k + 1]))] for k in range(n)]
            i += 2 * n
        elif kind == "cole_cole":
            spec.update(d_eps=float(np.exp(x[i])), tau=float(np.exp(x[i + 1])), alpha=float(0.95 / (1 + np.exp(-x[i + 2]))))
            i += 3
        elif kind == "lorentz":
            spec["poles"] = [[float(np.exp(x[i + 3 * k])), float(np.exp(x[i + 3 * k + 1])), float(np.exp(x[i + 3 * k + 2]))]
                             for k in range(n)]
            i += 3 * n
        elif kind == "drude":
            spec.update(fp=float(np.exp(x[i])), gamma=float(np.exp(x[i + 1])))
            i += 2
        spec["eps_inf"] = float(spec["eps_inf"])
        if sigma and kind != "drude":
            spec["sigma"] = float(np.exp(x[i]))
        return spec
    return unpack


def _starts(kind, n, sigma, f, eps, rng):
    fmin, fmax = float(f.min()), float(f.max())
    fc = np.sqrt(fmin * fmax)
    er = float(np.median(eps.real))
    ei = float(np.median(np.abs(eps.imag)))
    for trial in range(12):
        s = rng.uniform(-1.5, 1.5) if trial else 0.0
        x = [np.log(max(eps.real.min() * 0.8 - 1, 0.05))]
        if kind == "debye":
            for k in range(n):
                x += [np.log(max(ei * 2 / n, 1e-3)), np.log(1 / (2 * np.pi * fc * 10 ** (s + 1.2 * (k - (n - 1) / 2))))]
        elif kind == "cole_cole":
            x += [np.log(max(ei * 2, 1e-3)), np.log(1 / (2 * np.pi * fc * 10 ** s)), rng.uniform(-2, 1)]
        elif kind == "lorentz":
            for k in range(n):
                x += [np.log(max(er * 0.3, 1e-3)), np.log(fmax * 10 ** (abs(s) + 0.3 * (k + 1))), np.log(fc * 10 ** s)]
        elif kind == "drude":
            x += [np.log(fc * 10 ** (1 + s)), np.log(fc * 10 ** s)]
        if sigma and kind != "drude":
            x.append(np.log(max(ei * 2 * np.pi * fc * EPS0 * 0.3, 1e-9)))
        yield np.array(x)


def fit(freqs, eps, kind="debye", n_poles=1, sigma=True, seed=0):
    """Least-squares fit of a causal model to complex eps data (relative error on eps' and eps'').
    Returns (spec, info) with info = {"rms_rel": .., "max_rel": .., "n_params": ..}."""
    from scipy.optimize import least_squares
    f = np.asarray(freqs, float)
    eps = np.asarray(eps, complex)
    eps = eps.real - 1j * np.abs(eps.imag)
    if kind == "constant":
        spec = {"type": "constant", "eps": [float(np.median(eps.real)), float(np.median(-eps.imag))]}
        return spec, _info(spec, f, eps, 2)
    if kind == "table":
        spec = {"type": "table", "f_hz": f.tolist(), "eps_r": eps.real.tolist(), "eps_i": (-eps.imag).tolist()}
        return spec, _info(spec, f, eps, 0)
    n = int(n_poles) if kind in ("debye", "lorentz") else 1
    unpack = _pack(kind, n, sigma)
    scale_r = np.maximum(np.abs(eps.real), 1e-6)
    scale_i = np.maximum(np.abs(eps.imag), 0.05 * np.abs(eps.real).mean() + 1e-9)

    def resid(x):
        e = evaluate(unpack(x, f.min(), f.max()), f)
        return np.concatenate([(e.real - eps.real) / scale_r, (e.imag - eps.imag) / scale_i])
    best = None
    rng = np.random.default_rng(seed)
    for x0 in _starts(kind, n, sigma, f, eps, rng):
        try:
            r = least_squares(resid, x0, method="trf", max_nfev=4000, x_scale="jac")
        except (ValueError, FloatingPointError, OverflowError, ZeroDivisionError):
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        raise ValueError(f"the {kind} model could not be fitted to these data")
    spec = unpack(best.x, f.min(), f.max())
    return spec, _info(spec, f, eps, len(best.x))


def _info(spec, f, eps, n_params):
    e = evaluate(spec, f)
    rel = np.abs(e - eps) / np.abs(eps)
    return {"rms_rel": float(np.sqrt(np.mean(rel**2))), "max_rel": float(rel.max()), "n_params": int(n_params),
            "describe": describe(spec)}


def best_fit(freqs, eps, sigma=True):
    """The simplest causal model within 1 % of the best one tried (constant, Debye 1-2, Cole-Cole,
    Lorentz 1). Returns (spec, info, table of every attempt)."""
    tries = []
    for kind, n in (("constant", 0), ("debye", 1), ("debye", 2), ("cole_cole", 1), ("lorentz", 1)):
        try:
            spec, info = fit(freqs, eps, kind, max(n, 1), sigma)
        except ValueError:
            continue
        tries.append({"kind": kind, "n_poles": n, "spec": spec, **info})
    best = min(t["rms_rel"] for t in tries)
    pick = next(t for t in sorted(tries, key=lambda t: t["n_params"]) if t["rms_rel"] <= best + 0.01)
    return pick["spec"], {k: pick[k] for k in ("rms_rel", "max_rel", "n_params", "describe")}, tries


# ---------------------------------------------------------------- Kramers-Kronig ----

def _pv(wk, wg, g):
    """P int g(w') / (w'^2 - wk^2) dw' over the grid wg (wk strictly inside): the singular part
    g(wk) / (w'^2 - wk^2) is integrated exactly, the rest is smooth (trapezoid rule)."""
    gk = float(np.interp(wk, wg, g))
    with np.errstate(divide="ignore", invalid="ignore"):
        smooth = (g - gk) / (wg**2 - wk**2)
    bad = ~np.isfinite(smooth)
    smooth[bad] = np.interp(wk, wg, np.gradient(g, wg)) / (2 * wk)
    a, b = wg[0], wg[-1]
    return float(np.trapezoid(smooth, wg)) + gk * np.log(abs((b - wk) * (a + wk) / ((b + wk) * (wk - a)))) / (2 * wk)


def kk_real_from_imag(freqs, eps, tails=None, f_ref=None, n=6000):
    """eps'(f) predicted from eps''(f) by the singly subtractive Kramers-Kronig relation, anchored
    at eps'(f_ref) (band centre by default):

        eps'(w) - eps'(w0) = (2/pi) P int w' eps''(w') [1/(w'^2 - w^2) - 1/(w'^2 - w0^2)] dw'

    Inside the band eps'' is the data; outside it comes from `tails` (a causal model spec, e.g. the
    best fit), from f/100 to 100 f, so the truncation error is small. The conductivity (sigma / w eps0,
    which has no eps' partner) is taken out of eps'' first. Returns (eps' predicted, sigma)."""
    f = np.asarray(freqs, float)
    eps = np.asarray(eps, complex)
    o = np.argsort(f)
    fs, es = f[o], eps[o]
    sigma = float(tails.get("sigma", 0.0)) if tails else 0.0
    ws = _w(fs)
    ei = np.abs(es.imag) - sigma / (ws * EPS0)
    wg = np.unique(np.concatenate([np.geomspace(ws[0] / 100, ws[0], n // 4, endpoint=False),
                                   np.linspace(ws[0], ws[-1], n // 2),
                                   np.geomspace(ws[-1], ws[-1] * 100, n // 4)[1:]]))
    inside = (wg >= ws[0]) & (wg <= ws[-1])
    eig = np.zeros_like(wg)
    eig[inside] = np.interp(wg[inside], ws, ei)
    if tails:
        t = dict(tails)
        t["sigma"] = 0.0
        eig[~inside] = np.abs(evaluate(t, wg[~inside] / (2 * np.pi)).imag)
    g = wg * eig
    if f_ref is None:
        f_ref = float(np.sqrt(fs[0] * fs[-1]))
    w0 = 2 * np.pi * f_ref
    er0 = float(np.interp(f_ref, fs, es.real))
    p0 = _pv(w0, wg, g)
    out = np.array([er0 + 2 / np.pi * (_pv(wk, wg, g) - p0) for wk in _w(f)])
    return out, sigma


def kk_check(freqs, eps):
    """Kramers-Kronig consistency of measured or extracted eps: eps' predicted from eps'' over the band,
    its error, and how well a causal model (best_fit) reproduces the data. A dataset that no causal
    model fits within a few % (or whose eps' disagrees with the KK prediction) is suspect: a calibration
    error, a wrong sample length or reference plane, or an NRW branch jump."""
    f = np.asarray(freqs, float)
    eps = np.asarray(eps, complex)
    ok = np.isfinite(eps)
    f, eps = f[ok], eps[ok]
    spec, info, tries = best_fit(f, eps)
    # tails outside the band from the best frequency-dependent causal model (a constant eps'' is not causal)
    causal = [t for t in tries if t["kind"] != "constant"]
    tails = min(causal, key=lambda t: t["rms_rel"])["spec"] if causal else None
    pred, sigma = kk_real_from_imag(f, eps, tails=tails)
    err = np.abs(pred - eps.real) / np.abs(eps.real)
    rms_kk = float(np.sqrt(np.mean(err**2)))
    verdict = "consistent" if max(rms_kk, info["rms_rel"]) < 0.02 else "minor" if max(rms_kk, info["rms_rel"]) < 0.06 else "suspect"
    return {"freqs": f, "eps_r_kk": pred, "sigma": sigma, "rms_rel_kk": rms_kk, "max_rel_kk": float(err.max()),
            "causal_fit": spec, "causal_rms_rel": info["rms_rel"], "causal_describe": info["describe"],
            "verdict": verdict}
