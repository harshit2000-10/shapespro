"""The homogenized sample of a run in other measurement fixtures (exact models).

eps_eff / mu_eff from a run describe the sample as a material. With them the same sample can be
predicted in fixtures the FEM did not model:

  rectangular waveguides  WR-187 ... WR-28 (TE10, the guide filled across: layered ABCD model)
  coaxial airlines        GPC-14, APC-7 / N, 3.5 mm (TEM: no cutoff, a washer-shaped sample)
  free space              plane wave at normal or oblique incidence (TE / TM), with or without a
                          metal plate behind (transfer matrices; lens-horn or arch setups)

Outside the run's band eps_eff comes from a causal fit (dispersion.best_fit) of the run's
eps_eff, so the prediction extrapolates smoothly and stays Kramers-Kronig consistent; it is
flagged, and so is any frequency where the cell stops being small against the wavelength or a
higher-order mode can propagate in the loaded fixture.
"""
import numpy as np

from . import dispersion
from .constants import C0
from .floquet import slab_rt
from .validity import KP_OK
from .waveguide import layered_sparams, shorted_layer_reflection

RECT = {   # name: (a_mm, b_mm, f_min_GHz, f_max_GHz)
    "WR-187 (C band)": (47.549, 22.149, 3.95, 5.85),
    "WR-137 (C band)": (34.849, 15.799, 5.85, 8.20),
    "WR-90 (X band)": (22.86, 10.16, 8.20, 12.40),
    "WR-62 (Ku band)": (15.799, 7.899, 12.40, 18.00),
    "WR-42 (K band)": (10.668, 4.318, 18.00, 26.50),
    "WR-28 (Ka band)": (7.112, 3.556, 26.50, 40.00),
}
COAX = {   # name: (inner diameter mm, outer diameter mm, f_min_GHz, f_max_GHz)
    "GPC-14 airline": (6.204, 14.285, 0.1, 8.5),
    "APC-7 / N airline (7 mm)": (3.040, 7.000, 0.1, 18.0),
    "3.5 mm airline": (1.520, 3.500, 0.1, 26.5),
}
FREE = {"Free space (lens horns)": (1.0, 40.0)}


def tem_sparams(freqs, eps, mu, d):
    """TEM line (coax) filled with a layer: S11, S21 (reference planes on the faces)."""
    k0 = 2 * np.pi * np.asarray(freqs, float) / C0
    n = np.sqrt(eps * mu)
    n = np.where(n.real < 0, -n, n)
    z = np.sqrt(mu / eps)
    c, s = np.cos(k0 * n * d), np.sin(k0 * n * d)
    A, B, C, D = c, 1j * z * s, 1j * s / z, c
    den = A + B + C + D
    return (A + B - C - D) / den, 2.0 / den


def tem_shorted(freqs, eps, mu, d):
    k0 = 2 * np.pi * np.asarray(freqs, float) / C0
    n = np.sqrt(eps * mu)
    n = np.where(n.real < 0, -n, n)
    zin = 1j * np.sqrt(mu / eps) * np.tan(k0 * n * d)
    return (zin - 1) / (zin + 1)


def material_model(freqs_run, eps_run, mu_run=None):
    """f -> (eps, mu): the run's values inside its band (interpolated), a causal fit outside."""
    f0 = np.asarray(freqs_run, float)
    e0 = np.asarray(eps_run, complex)
    ok = np.isfinite(e0)
    spec, info, _ = dispersion.best_fit(f0[ok], e0[ok])
    mspec = None
    if mu_run is not None and np.any(np.abs(np.asarray(mu_run) - 1) > 1e-9):
        mspec, _, _ = dispersion.best_fit(f0[ok], np.asarray(mu_run, complex)[ok])

    def fn(f):
        f = np.asarray(f, float)
        inside = (f >= f0[ok].min()) & (f <= f0[ok].max())
        e = dispersion.evaluate(spec, f)
        e[inside] = np.interp(f[inside], f0[ok], e0[ok].real) + 1j * np.interp(f[inside], f0[ok], e0[ok].imag)
        m = np.ones_like(e) if mspec is None else dispersion.evaluate(mspec, f)
        if mspec is not None:
            mr = np.asarray(mu_run, complex)[ok]
            m[inside] = np.interp(f[inside], f0[ok], mr.real) + 1j * np.interp(f[inside], f0[ok], mr.imag)
        return e, m
    return fn, {"eps_fit": info["describe"], "fit_rms": info["rms_rel"], "band_ghz": [f0[ok].min() / 1e9, f0[ok].max() / 1e9]}


def predict(kind, name, freqs, eps, mu, thickness, backing="none", theta_deg=0.0, pol="TE", cell_mm=None):
    """S11, S21 (S21 = 0 when metal-backed), A and warnings of a sample (eps, mu arrays over freqs)."""
    f = np.asarray(freqs, float)
    k0 = 2 * np.pi * f / C0
    warn = []
    metal = backing == "metal"
    if kind == "rect":
        a, b = RECT[name][0] * 1e-3, RECT[name][1] * 1e-3
        if metal:
            s11, s21 = shorted_layer_reflection(f, a, eps, thickness, mu), np.zeros(len(f), complex)
        else:
            s11, s21 = layered_sparams(f, a, [(thickness, eps, mu)])
        # TE20 is not excited by a symmetric sample, but TE30 / TE11 can be by an imperfect one
        fc = C0 / (2 * a) * np.array([3, np.hypot(1, a / b)]) / np.sqrt(np.abs(eps * mu)).max()
        if f.max() > fc.min():
            warn.append(f"higher-order modes (TE30 / TE11) can propagate in the loaded guide above {fc.min() / 1e9:.1f} GHz")
        if f.min() < C0 / (2 * a):
            warn.append(f"below the TE10 cutoff of the empty guide ({C0 / (2 * a) / 1e9:.2f} GHz)")
    elif kind == "coax":
        di, do = COAX[name][0] * 1e-3, COAX[name][1] * 1e-3
        if metal:
            s11, s21 = tem_shorted(f, eps, mu, thickness), np.zeros(len(f), complex)
        else:
            s11, s21 = tem_sparams(f, eps, mu, thickness)
        f_te11 = C0 / (np.pi * (di + do) / 2) / np.sqrt(np.abs(eps * mu))
        if np.any(f > f_te11):
            warn.append(f"the TE11 mode of the loaded coax can propagate above {f_te11.min() / 1e9:.1f} GHz")
        if cell_mm is not None and max(cell_mm) > (do - di) / 2 * 1e3 / 3:
            warn.append("the coax gap holds fewer than three lattice cells: the washer is not a homogeneous material")
    else:
        rt = [slab_rt([fi], [(complex(e), complex(m), thickness)], theta_deg, pol, backed=metal)
              for fi, e, m in zip(f, np.broadcast_to(eps, f.shape), np.broadcast_to(mu, f.shape))]
        s11 = np.array([r[0][0] for r in rt], complex)
        s21 = np.zeros(len(f), complex) if metal else np.array([r[1][0] for r in rt], complex)
    A = 1 - np.abs(s11)**2 - np.abs(s21)**2
    if cell_mm is not None:
        n = np.sqrt(eps * mu)
        kp = np.abs(n.real) * k0 * max(cell_mm) * 1e-3
        if kp.max() > KP_OK:
            warn.append(f"the lattice cell reaches k p = {kp.max():.2f} rad: the effective medium loses accuracy "
                        f"above {f[np.argmax(kp > KP_OK)] / 1e9:.1f} GHz")
    return {"S11": s11, "S21": s21, "A": A, "warnings": warn}


def run_in_fixture(freqs_run, eps_run, mu_run, thickness, kind, name, f_min_ghz=None, f_max_ghz=None, n=201,
                   backing="none", theta_deg=0.0, pol="TE", cell_mm=None):
    """Predict a run's sample (eps_eff, mu_eff over its band) in another fixture and band."""
    cat = {"rect": RECT, "coax": COAX, "free": FREE}[kind]
    lo, hi = cat[name][-2], cat[name][-1]
    f1, f2 = f_min_ghz or lo, f_max_ghz or hi
    f = np.linspace(f1, f2, n) * 1e9
    fn, info = material_model(freqs_run, eps_run, mu_run)
    eps, mu = fn(f)
    out = predict(kind, name, f, eps, mu, thickness, backing, theta_deg, pol, cell_mm)
    b0, b1 = info["band_ghz"]
    if f1 < b0 - 1e-9 or f2 > b1 + 1e-9:
        out["warnings"].insert(0, f"outside the run's band ({b0:.2f}-{b1:.2f} GHz) eps_eff comes from a causal fit "
                                  f"({info['eps_fit']}, {info['fit_rms']:.1%} rms in band): an extrapolation")
    out.update(freqs=f, eps=eps, mu=mu, model=info)
    return out
