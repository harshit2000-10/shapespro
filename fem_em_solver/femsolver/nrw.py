"""Nicolson-Ross-Weir extraction (same equations as ../nrw_conductivity.py).

Complex S11, S21 of a slab of thickness d (reference planes on the slab faces)
-> complex eps_r, mu_r, with e^{+jwt} convention (eps = eps' - j eps'').
inv_lc2 = 1 / lambda_c^2: 1/(2a)^2 for TE10 in rectangular guide, 0 for TEM.
"""
import cmath

import numpy as np

from .constants import C0


def nrw(freqs, s11, s21, d, inv_lc2=0.0, n=0, non_magnetic=False):
    """Return (eps_r, mu_r) arrays. `n` adds 2*pi*n branch turns to the phase of T."""
    f = np.asarray(freqs, dtype=float)
    s11, s21 = np.asarray(s11, complex), np.asarray(s21, complex)
    lam0 = C0 / f
    X = (s11**2 - s21**2 + 1) / (2 * s11)
    root = np.sqrt(X**2 - 1 + 0j)
    gamma = X + root
    swap = np.abs(gamma) > 1
    gamma = np.where(swap, X - root, gamma)
    T = (s11 + s21 - gamma) / (1 - (s11 + s21) * gamma)
    phase = np.unwrap(np.angle(T)) - 2 * np.pi * n
    inv_lam = -1j * (-np.log(np.abs(T)) - 1j * phase) / (2 * np.pi * d)
    if non_magnetic:
        mu = np.ones_like(inv_lam)
    else:
        mu = (1 + gamma) / (1 - gamma) * inv_lam / np.sqrt(1 / lam0**2 - inv_lc2)
    eps = lam0**2 / mu * (inv_lam**2 + inv_lc2)
    return eps, mu


def slab_sparams(freqs, eps, d, inv_lc2=0.0, mu=1.0):
    """S11, S21 of a homogeneous slab (thickness d, reference planes on its faces) in a guide with cutoff
    1/lambda_c^2 = inv_lc2 (0 for TEM). Same convention as nrw(): eps = eps' - j eps''."""
    f = np.asarray(freqs, float)
    k0 = 2 * np.pi * f / C0
    kc2 = (2 * np.pi) ** 2 * inv_lc2
    g0 = np.sqrt(kc2 - k0**2 + 0j)
    g = np.sqrt(kc2 - k0**2 * np.asarray(eps, complex) * mu + 0j)
    g0 = np.where(g0.real < 0, -g0, g0)                 # decaying / outgoing: Re >= 0, j beta for propagating
    g = np.where(g.real < 0, -g, g)
    gam = (mu * g0 - g) / (mu * g0 + g)                 # Z = j w mu / gamma; Gamma = (Z - Z0) / (Z + Z0)
    t = np.exp(-g * d)
    den = 1 - gam**2 * t**2
    return gam * (1 - t**2) / den, t * (1 - gam**2) / den


def iterative_eps(freqs, s11, s21, d, inv_lc2=0.0, eps_seed=None, mu=1.0, iters=60):
    """Permittivity of a non-magnetic (or known-mu) slab that best fits BOTH measured S11 and S21 (least squares,
    Gauss-Newton on the complex eps), the iterative method of NIST (Baker-Jarvis et al., NIST TN 1355).

    Unlike NRW it does not divide by S11, so it stays stable at the frequencies where the slab is a multiple of
    half a guided wavelength thick (S11 -> 0), where NRW gives spikes. Each frequency starts from its neighbour's
    root (continuation from the most reflective point, where NRW is reliable), which keeps one branch. eps_seed:
    starting values (e.g. NRW's) per frequency. Points that do not converge are NaN."""
    f = np.atleast_1d(np.asarray(freqs, float))
    s11, s21 = np.atleast_1d(np.asarray(s11, complex)), np.atleast_1d(np.asarray(s21, complex))
    n = len(f)
    seed = np.full(n, np.nan + 0j) if eps_seed is None else np.atleast_1d(np.asarray(eps_seed, complex))
    out = np.full(n, np.nan + 0j)

    def solve(i, x):
        meas = np.array([s11[i], s21[i]])
        for _ in range(iters):
            r = np.array(slab_sparams(f[i], x, d, inv_lc2, mu)).ravel() - meas
            h = 1e-7 * max(abs(x), 1.0)
            jac = (np.array(slab_sparams(f[i], x + h, d, inv_lc2, mu)).ravel()
                   - np.array(slab_sparams(f[i], x - h, d, inv_lc2, mu)).ravel()) / (2 * h)   # holomorphic in eps
            jj = np.vdot(jac, jac).real
            if not jj > 0:
                return None
            step = np.vdot(jac, r) / jj
            if abs(step) > 0.3 * abs(x):                      # damped: stay on the branch
                step *= 0.3 * abs(x) / abs(step)
            x = x - step
            if not np.isfinite(x) or x.real <= 0:
                return None
            if abs(step) < 1e-10 * max(abs(x), 1.0):
                return x
        return x if abs(step) < 1e-5 * max(abs(x), 1.0) else None

    good = np.isfinite(seed) & (seed.real > 0)
    i0 = int(np.argmax(np.where(good, np.abs(s11), -1))) if good.any() else 0
    x0 = seed[i0] if good[i0] else complex(2.0, 0.0)
    for order in (range(i0, n), range(i0 - 1, -1, -1)):
        x = x0
        for i in order:
            for start in (x, seed[i]):                       # the neighbour's root first, then the seed
                if not (np.isfinite(start) and start.real > 0):
                    continue
                y = solve(i, complex(start))
                if y is not None:
                    out[i] = x = y
                    break
    return out


def branch(freqs, s11, s21, d, inv_lc2=0.0, magnetic=False, n_max=30):
    """The phase branch n of NRW for a sample more than a guided wavelength thick, where the phase of T is
    ambiguous by 2 pi n: every branch fits the S-parameters at each frequency, but only the right one gives a
    material that varies slowly across the band; the others give eps' falling roughly as (n c / 2 f d)^2. The
    branch with the flattest eps' (and mu') and eps', mu' > 0 is chosen; n = 0 for a thin sample."""
    best, score_best = 0, np.inf
    with np.errstate(all="ignore"):
        for n in range(n_max + 1):
            e, m = nrw(freqs, s11, s21, d=d, inv_lc2=inv_lc2, n=n, non_magnetic=not magnetic)
            er, mr = e.real, m.real
            if not (np.all(np.isfinite(er)) and np.all(er > 0) and np.all(mr > 0)):
                continue
            score = np.std(er) / np.mean(er) + (np.std(mr) / np.mean(mr) if magnetic else 0.0)
            if score < score_best - 1e-12:
                best, score_best = n, score
    return best


def extract(freqs, s11, s21, d, inv_lc2=0.0, magnetic=False):
    """(eps, mu, eps_nrw, n) of a slab: NRW on the branch n chosen by branch(), and for a non-magnetic slab the
    iterative fit of S11 and S21 seeded by it (stable at the half-wavelength resonances), NRW's value kept where the
    fit does not converge. mu is NRW's for a magnetic slab (both unknown: the iterative method needs mu), else 1."""
    n = branch(freqs, s11, s21, d, inv_lc2, magnetic) if len(np.atleast_1d(freqs)) > 2 else 0
    eps_nrw, mu = nrw(freqs, s11, s21, d=d, inv_lc2=inv_lc2, n=n, non_magnetic=not magnetic)
    if magnetic:
        return eps_nrw, mu, eps_nrw, n
    with np.errstate(all="ignore"):
        it = iterative_eps(freqs, s11, s21, d, inv_lc2, eps_seed=eps_nrw)
    return np.where(np.isfinite(it), it, eps_nrw), mu, eps_nrw, n


def gap_correct(eps_m, a, b, gap_x=0.0, gap_y=0.0, freqs=None):
    """Permittivity of the sample material from the apparent eps_m of a sample that does not fill a rectangular
    guide (TE10, broad wall a along x, height b along y): air gaps gap_x at EACH x side wall and gap_y at EACH
    y wall (the sample is a - 2 gap_x by b - 2 gap_y, centred). Non-magnetic sample.

      - y gaps (E is along y, so they are in series with it; they matter most): with freqs, the exact correction:
        the eps whose partially filled guide has the dominant (LSM_y) mode with the apparent propagation constant
        beta^2 = k0^2 eps_m - (pi/a)^2 (transverse resonance, Champlin & Glover 1966). Without freqs, the
        quasi-static series capacitor b / eps_m = (b - 2 gap_y) / eps + 2 gap_y (NIST TN 1355), which is ~2 %
        high in X band for eps = 6 and a 0.1 mm gap; the exact one agrees with the full-wave FEM to ~0.1 %.
      - x gaps (parallel; the TE10 field vanishes at those walls): perturbation weighted by sin^2(pi x / a),
        eps_m = (1 - w) eps + w, w = g/a - sin(pi g / a) / pi, g = 2 gap_x.
    Points where no solution is found are NaN."""
    eps_m = np.atleast_1d(np.asarray(eps_m, complex))
    g = 2 * float(gap_x)
    w = g / a - np.sin(np.pi * g / a) / np.pi if g > 0 else 0.0
    eps_s = (eps_m - w) / (1 - w)
    gy = float(gap_y)
    if gy <= 0:
        return eps_s
    den = b / eps_s - 2 * gy
    with np.errstate(all="ignore"):
        series = (b - 2 * gy) / den
    series = np.where((den.real > 0) & (series.real > 0), series, np.nan + 0j)
    if freqs is None:
        return series
    out = np.full(len(eps_s), np.nan + 0j)
    k0s = 2 * np.pi * np.broadcast_to(np.asarray(freqs, float), eps_s.shape) / C0
    for i, (e_app, k0, x) in enumerate(zip(eps_s, k0s, series)):
        if not np.isfinite(e_app):
            continue
        # Newton on eps through the exact forward model (_apparent_y follows the TE10-like mode from gap 0, so a
        # lossy, high-eps sample taller than half a wavelength cannot jump to a higher LSM root)
        for x in [complex(e_app)] + ([complex(x)] if np.isfinite(x) and x.real > 0 else []):   # gap-0 value, then series
            x = _invert_y(x, e_app, k0, a, b, gy)
            if x is not None:
                out[i] = x
                break
    return out


def _invert_y(x, e_app, k0, a, b, gy):
    """eps with _apparent_y(eps) = e_app by damped Newton from x; None if it does not converge."""
    for _ in range(40):
        h = 1e-6 * max(abs(x), 1.0)
        f0, fp, fm = (_apparent_y(x + d, k0, a, b, gy) for d in (0, h, -h))
        if f0 is None or fp is None or fm is None:
            return None
        r, dr = f0 - e_app, (fp - fm) / (2 * h)
        if dr == 0:
            return None
        step = r / dr
        if abs(step) > 0.3 * abs(x):
            step *= 0.3 * abs(x) / abs(step)
        x -= step
        if abs(step) < 1e-10 * max(abs(x), 1.0):
            return x if x.real > 0 and abs(r) < 1e-6 * max(abs(e_app), 1.0) else None
    return None


def _lsm_res(eps, u, k0, a, b, gy):
    """Transverse resonance of the dominant mode (LSM_y, from TE10) of a guide whose middle b - 2 gy (in y) is filled
    with eps and the gy at each broad wall is air: zero when beta^2 = u is that mode's propagation constant.
    psi = cos(k_y y) in the air gap, cos(k_y (y - b/2)) in the sample; psi and psi' / eps continuous at y = gy.
    k tan(k t) is even in k, so the branch of the square roots does not matter.
    On scalars (cmath: the continuation calls it thousands of times per point)."""
    kc2 = (cmath.pi / a) ** 2
    ka = cmath.sqrt(k0 ** 2 - kc2 - u)
    kd = cmath.sqrt(k0 ** 2 * eps - kc2 - u)
    return ka * cmath.tan(ka * gy) + kd / eps * cmath.tan(kd * (b / 2 - gy))


def _apparent_y(eps, k0, a, b, gy, steps=64):
    """The apparent (TE10, NRW) permittivity of a guide whose middle b - 2 gy is filled with eps, air gy at each
    broad wall: the LSM_y root beta^2 followed by damped Newton from gap 0 (beta^2 = k0^2 eps - kc^2) to gy in equal
    steps, so it stays on the mode that is TE10 without a gap. None where it does not converge."""
    kc2 = (cmath.pi / a) ** 2
    u = k0 ** 2 * eps - kc2
    sc = max(abs(u), k0 ** 2)
    for k in range(1, steps + 1):
        g = gy * k / steps
        for _ in range(40):
            h = 1e-7 * sc
            try:
                r = _lsm_res(eps, u, k0, a, b, g)
                dr = (_lsm_res(eps, u + h, k0, a, b, g) - _lsm_res(eps, u - h, k0, a, b, g)) / (2 * h)
            except (ValueError, ZeroDivisionError, OverflowError):
                return None
            if dr == 0:
                return None
            step = r / dr
            if abs(step) > 0.3 * sc:
                step *= 0.3 * sc / abs(step)
            u -= step
            if abs(step) < 1e-11 * sc:
                break
        else:
            return None
    return (u + kc2) / k0 ** 2


def gap_apparent(eps, a, b, gap_x=0.0, gap_y=0.0, freqs=None):
    """The forward model of gap_correct: the apparent eps_m that a measurement (NRW, TE10) reads for a non-magnetic
    sample of permittivity eps with air gaps gap_x at EACH x wall and gap_y at EACH y wall. With freqs the y gaps are
    exact (LSM_y transverse resonance, _apparent_y), without them the quasi-static series capacitor (which is far off
    for a high-eps sample: eps 30 with 0.2 mm gaps reads ~28 at 12 GHz, the series model says 14); the x gaps are the
    TE10-weighted perturbation. Points with no solution are NaN."""
    eps = np.atleast_1d(np.asarray(eps, complex))
    gy = float(gap_y)
    out = eps.copy()
    if gy > 0:
        if freqs is None:
            with np.errstate(all="ignore"):
                out = b / ((b - 2 * gy) / eps + 2 * gy)
        else:
            out = np.full(len(eps), np.nan + 0j)
            k0s = 2 * np.pi * np.broadcast_to(np.asarray(freqs, float), eps.shape) / C0
            for i, (e, k0) in enumerate(zip(eps, k0s)):
                if np.isfinite(e):
                    x = _apparent_y(complex(e), float(k0), a, b, gy)
                    if x is not None and x.real > 0:
                        out[i] = x
    g = 2 * float(gap_x)
    w = g / a - np.sin(np.pi * g / a) / np.pi if g > 0 else 0.0
    return (1 - w) * out + w


def shorted_eps(freqs, a, gamma, d, eps_start, tol=1e-9):
    """Permittivity of a non-magnetic layer that fills a rectangular guide (broad wall a) with a
    metal short right behind it, from its TE10 reflection gamma at the layer's front face (the
    short-circuited line method: one port, so mu = 1 is assumed).

    Solves waveguide.shorted_layer_reflection(f, a, eps, d) = gamma by Newton's method at each
    frequency, started from the previous frequency's root (the first from eps_start), which keeps
    the solution on one branch. Points that do not converge or would be active (eps'' < 0 in
    eps' - j eps'', i.e. Im eps > 0) are NaN.
    """
    from .waveguide import shorted_layer_reflection
    freqs, gamma = np.atleast_1d(np.asarray(freqs, float)), np.atleast_1d(np.asarray(gamma, complex))
    out = np.full(len(freqs), np.nan + 0j)
    e = complex(eps_start)

    def model(f, x):
        return complex(np.asarray(shorted_layer_reflection(f, a, x, d)).ravel()[0])

    for i, (f, g) in enumerate(zip(freqs, gamma)):
        x = e
        for _ in range(80):
            h = 1e-7 * max(abs(x), 1.0)
            r = model(f, x) - g
            dr = (model(f, x + h) - model(f, x - h)) / (2 * h)        # analytic: one direction suffices
            if dr == 0:
                break
            step = r / dr
            if abs(step) > 0.3 * abs(x):                              # damped: stay near the branch
                step *= 0.3 * abs(x) / abs(step)
            x -= step
            if abs(step) < tol * max(abs(x), 1.0):
                break
        if abs(model(f, x) - g) < 1e-6 and x.imag <= 1e-9 and x.real > 0:
            out[i] = x
            e = x
    return out
