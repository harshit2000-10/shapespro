"""Absorber design: metal-backed TPMS layers optimized with the design law, and
reflection maps over incidence angle and frequency.

Reflection of a stack of homogeneous (uniaxial) layers on a metal plate, by transfer
matrices, vectorized over many designs at once (stack_reflection). The incidence can be

  "free"   a plane wave in free space at angle theta, TE or TM (kt = k0 sin theta);
  "guide"  TE10 in a rectangular guide of width a (kt = pi / a), the WR-90 bench.

Layers are uniaxial (eps_t across the layer, eps_z along its normal): TE sees eps_t only; TM
has kz^2 = k0^2 eps_t mu - kt^2 eps_t / eps_z. The same formulas as floquet.slab_rt (which
the Floquet FEM is validated against), extended to anisotropic layers.

Optimizer (optimize): each layer is a sheet TPMS of one family, a whole number of cubic cells
thick, with a porosity; its eps_eff(f) comes from the fitted design law (learn.DesignLaw):
zeta (the position between the Wiener bounds) from the law at the solid's nominal eps,
then eps_eff(f) = eps_harm(f) + zeta (eps_arith(f) - eps_harm(f)) with the solid's eps(f),
so dispersive solids are followed across the band. For every layer count and split of the
cells, porosities are searched on a grid (all designs at once), the best ones refined
continuously, and the result is the Pareto front: the widest band below the target
reflection for each total thickness. These are quasi-static predictions: verify the chosen
design full-wave (a Floquet or one-port waveguide run).
"""
import itertools

import numpy as np

from .constants import C0


def _sqrt_branch(x):
    """sqrt for exp(-j kz z): Re >= 0, Im <= 0."""
    r = np.sqrt(np.asarray(x, complex))
    return np.where(r.imag > 0, -r, r)


def stack_reflection(freqs, layers, theta_deg=0.0, pol="TE", incidence="free", a=22.86e-3, backed=True):
    """Reflection coefficient of metal-backed layers, shape (..., n_freqs).

    layers: [(eps_t, eps_z, mu, thickness_m)], first layer facing the wave; each value a scalar
    or an array broadcasting to (..., n_freqs) (eps_z None = isotropic). incidence "free"
    (plane wave at theta, pol TE or TM) or "guide" (TE10 in a guide of width a; theta ignored).
    backed=False: free-standing layers with air behind them (returns (r, t)).
    Referenced to the front face of the stack."""
    f = np.asarray(freqs, float)
    k0 = 2 * np.pi * f / C0
    if incidence == "guide":
        kt2 = (np.pi / a) ** 2 + 0 * k0
        pol = "TE"
    else:
        kt2 = (k0 * np.sin(np.radians(theta_deg))) ** 2

    def admittance(eps_t, eps_z, mu, kz):
        return kz / mu if pol == "TE" else k0 ** 2 * eps_t / kz

    M00 = M11 = 1.0 + 0j
    M01 = M10 = 0j
    for eps_t, eps_z, mu, d in layers:
        eps_t = np.asarray(eps_t, complex)
        eps_z = eps_t if eps_z is None else np.asarray(eps_z, complex)
        mu = np.asarray(mu, complex)
        kz = _sqrt_branch(k0 ** 2 * eps_t * mu - (kt2 if pol == "TE" else kt2 * eps_t / eps_z))
        y = admittance(eps_t, eps_z, mu, kz)
        c, s = np.cos(kz * d), np.sin(kz * d)
        a00, a01, a10, a11 = c, 1j * s / y, 1j * y * s, c
        M00, M01, M10, M11 = (M00 * a00 + M01 * a10, M00 * a01 + M01 * a11,
                              M10 * a00 + M11 * a10, M10 * a01 + M11 * a11)
    kz0 = _sqrt_branch(k0 ** 2 - kt2)
    y0 = admittance(1.0, 1.0, 1.0, kz0)
    if not backed:
        den = M00 + M01 * y0 + M10 / y0 + M11
        return (M00 + M01 * y0 - M10 / y0 - M11) / den, 2.0 / den
    yin = M11 / M01
    return (y0 - yin) / (y0 + yin)


def rl_db(r):
    return 20 * np.log10(np.maximum(np.abs(r), 1e-6))


def angle_map(freqs, layers, angles_deg=None, backed=True):
    """Plane-wave reflection (dB) of layers over incidence angle x frequency, TE and TM; with
    backed=False (free-standing) also the absorptance 1 - |r|^2 - |t|^2.
    Returns {"angles_deg", "f_ghz", "TE", "TM" (n_angles, n_f) dB, "A_TE", "A_TM" (absorptance)}."""
    angles = np.arange(0.0, 81.0, 2.5) if angles_deg is None else np.asarray(angles_deg, float)
    out = {"angles_deg": angles.tolist(), "f_ghz": (np.asarray(freqs) / 1e9).tolist()}
    for pol in ("TE", "TM"):
        R, A = [], []
        for th in angles:
            if backed:
                r = stack_reflection(freqs, layers, th, pol)
                A.append(1 - np.abs(r) ** 2)
            else:
                r, t = stack_reflection(freqs, layers, th, pol, backed=False)
                A.append(1 - np.abs(r) ** 2 - np.abs(t) ** 2)
            R.append(rl_db(r))
        out[pol], out["A_" + pol] = np.array(R), np.array(A)
    return out


def band_metrics(f_ghz, rl, target):
    """Bandwidth (GHz, total where RL <= target), the widest contiguous run, and RL stats."""
    f = np.asarray(f_ghz, float)
    ok = np.asarray(rl) <= target
    w = np.zeros(len(f))
    if len(f) > 1:
        d = np.diff(f) / 2
        w[:-1] += d
        w[1:] += d
    total = float((w * ok).sum())
    best, run, start = (None, None), 0.0, None
    span = 0.0
    for i, flag in enumerate(ok):
        if flag and start is None:
            start = i
        if (not flag or i == len(ok) - 1) and start is not None:
            end = i if flag else i - 1
            w = f[end] - f[start]
            if w >= span:
                span, best = w, (float(f[start]), float(f[end]))
            start = None
    return {"bandwidth_ghz": total, "fraction": float(ok.mean()), "contiguous_ghz": [best[0], best[1]] if best[0] is not None else None,
            "rl_min_db": float(np.min(rl)), "rl_max_db": float(np.max(rl)), "rl_mean_db": float(np.mean(rl))}


# --------------------------------------------------------------------- the law ----

class LawLayers:
    """eps_eff(f) of sheet-TPMS layers from the design law, on a porosity grid per family."""

    def __init__(self, law, freqs, eps_s, cell_mm=(2.5, 2.5, 2.5), kind="sheet", mu_s=None, n_grid=31,
                 porosity=None):
        from .learn import family_descriptors, wiener
        self.law, self.cell = law, tuple(float(c) for c in cell_mm)
        self.freqs = np.asarray(freqs, float)
        self.eps_s = np.broadcast_to(np.asarray(eps_s, complex), self.freqs.shape)
        self.mu_s = None if mu_s is None else np.broadcast_to(np.asarray(mu_s, complex), self.freqs.shape)
        r = law.data["ranges"]["porosity"]
        lo, hi = porosity or (float(r[0]), float(r[1]))
        self.p = np.linspace(lo, hi, n_grid)
        self.kind = kind
        mid = len(self.freqs) // 2
        e0 = complex(self.eps_s[mid])
        m0 = None if self.mu_s is None else complex(self.mu_s[mid])
        self._zeta, self._sigma, self.warnings = {}, {}, []
        self._wiener = wiener
        self._desc = family_descriptors
        self._e0, self._m0 = e0, m0

    def _family(self, fam):
        if fam in self._zeta:
            return
        Z = np.zeros((len(self.p), 3), complex)
        Zm = np.zeros((len(self.p), 3), complex) if self._m0 is not None else None
        sig = np.zeros(len(self.p))
        for i, p in enumerate(self.p):
            desc = self._desc(fam, float(p), self.cell, self.kind)
            out = self.law.predict(desc, self._e0)
            self.warnings += [w for w in out["warnings"] if w not in self.warnings and not w.startswith("porosity")]
            lo, hi = self._wiener(1 - p, self._e0)
            Z[i] = (np.array(out["eps"]) - lo) / (hi - lo)
            sig[i] = max(s[0] for s in out["sigma"])
            if Zm is not None:
                m = self.law.predict(desc, self._m0)
                lo, hi = self._wiener(1 - p, self._m0)
                Zm[i] = (np.array(m["eps"]) - lo) / (hi - lo)
        self._zeta[fam] = (Z, Zm)
        self._sigma[fam] = sig

    def tensors(self, fam, porosity):
        """eps_t (= eps_y, the E direction at normal incidence), eps_z and mu_t, shape
        porosity.shape + (n_freqs,); and the law's relative 1-sigma of eps'."""
        self._family(fam)
        Z, Zm = self._zeta[fam]
        p = np.asarray(porosity, float)
        zi = [np.interp(p, self.p, Z[:, a].real) + 1j * np.interp(p, self.p, Z[:, a].imag) for a in (1, 2)]
        fs = (1 - p)[..., None]
        lo, hi = self._wiener(fs, self.eps_s)
        eps_t = lo + zi[0][..., None] * (hi - lo)
        eps_z = lo + zi[1][..., None] * (hi - lo)
        mu = 1.0
        if Zm is not None:
            zm = np.interp(p, self.p, Zm[:, 1].real) + 1j * np.interp(p, self.p, Zm[:, 1].imag)
            lo, hi = self._wiener(fs, self.mu_s)
            mu = lo + zm[..., None] * (hi - lo)
        return eps_t, eps_z, mu, np.interp(p, self.p, self._sigma[fam])


# -------------------------------------------------------------------- optimizer ----

def _score(rl, target):
    """Smooth figure of merit: the fraction of the band below the target (softened over 1 dB),
    plus a small reward for depth (so equal bandwidths prefer the deeper design)."""
    return (1 / (1 + np.exp(np.clip(rl - target, -40, 40)))).mean(-1) + 0.002 * np.clip(-rl, 0, 40).mean(-1)


def optimize(law, f_min_ghz, f_max_ghz, eps_s, mu_s=None, families=None, cell_mm=2.5, max_layers=2,
             max_cells=8, target_db=-10.0, incidence="guide", a_mm=22.86, angles_deg=(0.0,), kind="sheet",
             n_freq=41, n_grid=13, progress=None, cancel=None):
    """Pareto-optimal metal-backed absorbers from the design law.

    eps_s, mu_s: solid permittivity / permeability, scalars or callables f (Hz) -> value.
    families: TPMS families (default: the law's); cell_mm: cubic cell size; layers of 1..max_layers,
    at most max_cells cells in total; target_db: reflection level that counts as absorbed.
    incidence "guide" (TE10 in a guide of width a_mm) or "free" (plane wave; with angles_deg the
    worst case over those angles and both polarizations is optimized).

    Returns {"front": [design...] (best per total thickness, Pareto-filtered), "designs": all best
    per (family, thickness), "freqs_ghz", "settings"}; a design has family, layers [{porosity,
    cells, thickness_mm, eps (at the band centre)}], thickness_mm, solid_mm (solid volume per
    area), rl_db (normal incidence / TE10), metrics, sigma (law), rl_band (RL with eps' +/- sigma);
    front designs also have an angle_map (free-space TE / TM reflection over 0-80 deg, dB)."""
    from scipy.optimize import minimize
    say = progress or (lambda f, m: None)
    stop = cancel or (lambda: False)
    freqs = np.linspace(f_min_ghz, f_max_ghz, n_freq) * 1e9
    f_ghz = freqs / 1e9
    es = eps_s(freqs) if callable(eps_s) else np.full(len(freqs), complex(eps_s))
    ms = None if mu_s is None else (mu_s(freqs) if callable(mu_s) else np.full(len(freqs), complex(mu_s)))
    if ms is not None and np.allclose(ms, 1):
        ms = None
    families = list(families or law.data["families"])
    cell = float(cell_mm)
    LL = LawLayers(law, freqs, es, (cell, cell, cell), kind, ms)
    a = a_mm * 1e-3
    cases = [(0.0, "TE")] if incidence == "guide" else [(th, pol) for th in angles_deg for pol in ("TE", "TM")]

    def response(fam, P, cells):
        """RL (dB), worst case over the cases, for porosities P (..., n_layers) and cell counts."""
        layers = []
        for j, n in enumerate(cells):
            et, ez, mu, _ = LL.tensors(fam, P[..., j])
            layers.append((et, ez, mu, n * cell * 1e-3))
        worst = None
        for th, pol in cases:
            rl = rl_db(stack_reflection(freqs, layers, th, pol, incidence, a))
            worst = rl if worst is None else np.maximum(worst, rl)
        return worst

    grid = np.linspace(LL.p[0], LL.p[-1], n_grid)
    splits = [c for L in range(1, max_layers + 1) for c in itertools.product(range(1, max_cells + 1), repeat=L)
              if sum(c) <= max_cells]
    best = {}                                    # (family, total cells) -> (score, family, P, cells)
    jobs = [(fam, c) for fam in families for c in splits]
    for k, (fam, cells) in enumerate(jobs):
        if stop():
            raise RuntimeError("cancelled")
        if k % 8 == 0:
            say(0.85 * k / len(jobs), f"{fam}: {len(cells)} layer(s), {sum(cells)} cells")
        L = len(cells)
        P = np.array(list(itertools.product(grid, repeat=L)))           # (n_designs, L)
        s = _score(response(fam, P, cells), target_db)
        i = int(np.argmax(s))
        key = (fam, sum(cells))
        if key not in best or s[i] > best[key][0]:
            best[key] = (float(s[i]), fam, P[i], cells)
    # continuous refinement of the best design per (family, thickness)
    out = []
    lo, hi = LL.p[0], LL.p[-1]
    for k, (key, (s0, fam, P0, cells)) in enumerate(sorted(best.items())):
        if stop():
            raise RuntimeError("cancelled")
        say(0.85 + 0.13 * k / len(best), f"refining {fam}, {sum(cells)} cells")

        def neg(x):
            return -float(_score(response(fam, np.clip(x, lo, hi)[None], cells), target_db)[0])
        r = minimize(neg, P0, method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-5, "maxiter": 200})
        P = np.clip(r.x, lo, hi) if -r.fun >= s0 else P0
        out.append(_design(fam, P, cells, cell, LL, freqs, response, target_db, incidence, a))
    # Pareto front: thicker only if it absorbs a wider band
    front = []
    for n in sorted({d["cells"] for d in out}):
        cand = max((d for d in out if d["cells"] == n), key=lambda d: (d["metrics"]["bandwidth_ghz"], -d["metrics"]["rl_max_db"]))
        if cand["metrics"]["bandwidth_ghz"] > (front[-1]["metrics"]["bandwidth_ghz"] if front else 0.0) + 1e-9:
            front.append(cand)
    reached = bool(front)
    if not front and out:                         # nothing reaches the target: the closest design
        front = [min(out, key=lambda d: d["metrics"]["rl_min_db"])]
    for d in front:                              # angle x frequency maps of the front (free space, metal-backed)
        lay = []
        for l in d["layers"]:
            et, ez, mu, _ = LL.tensors(d["family"], np.array(l["porosity"]))
            lay.append((et, ez, mu, l["thickness_mm"] * 1e-3))
        m = angle_map(freqs, lay, np.arange(0.0, 80.1, 2.5))
        d["angle_map"] = {"angles_deg": m["angles_deg"], "TE": m["TE"].tolist(), "TM": m["TM"].tolist()}
    say(1.0, "done")
    return {"front": front, "reached": reached, "designs": sorted(out, key=lambda d: (d["cells"], -d["metrics"]["bandwidth_ghz"])),
            "freqs_ghz": f_ghz.tolist(),
            "settings": {"f_min_ghz": f_min_ghz, "f_max_ghz": f_max_ghz, "target_db": target_db, "cell_mm": cell,
                         "max_layers": max_layers, "max_cells": max_cells, "incidence": incidence, "a_mm": a_mm,
                         "angles_deg": list(angles_deg), "families": families, "kind": kind,
                         "porosity_range": [float(lo), float(hi)]}}


def _design(fam, P, cells, cell, LL, freqs, response, target, incidence, a):
    f_ghz = freqs / 1e9
    rl = response(fam, P[None], cells)[0]
    mid = len(freqs) // 2
    layers, phys, sig = [], [], []
    for p, n in zip(P, cells):
        et, ez, mu, s = LL.tensors(fam, np.array(p))
        layers.append({"porosity": float(p), "solid_fraction": float(1 - p), "cells": int(n),
                       "thickness_mm": float(n * cell), "eps": [float(et[mid].real), float(et[mid].imag)],
                       "eps_z": [float(ez[mid].real), float(ez[mid].imag)]})
        phys.append((et, ez, mu, n * cell * 1e-3))
        sig.append(float(s))
    # sensitivity: every layer's eps' moved by the law's 1-sigma (both ways)
    band = []
    for sgn in (-1, 1):
        lay = [(et.real * (1 + sgn * s) + 1j * et.imag, ez.real * (1 + sgn * s) + 1j * ez.imag, mu, d)
               for (et, ez, mu, d), s in zip(phys, sig)]
        band.append(rl_db(stack_reflection(freqs, lay, 0.0, "TE", incidence, a)))
    rl0 = rl_db(stack_reflection(freqs, phys, 0.0, "TE", incidence, a))
    from .validity import KP_OK
    n_eff = max(np.sqrt(abs(l["eps"][0] + 1j * l["eps"][1])) for l in layers)
    kp = 2 * np.pi * freqs[-1] / C0 * n_eff * cell * 1e-3
    warn = [w.replace("eps_s_r", "the solid's eps'").replace("tan_s", "the solid's loss tangent") for w in LL.warnings]
    if kp > KP_OK:
        warn.append(f"phase per cell k p = {kp:.2f} rad at the top of the band (> {KP_OK:g}): the quasi-static law "
                    "loses accuracy here; verify full-wave or use a smaller cell")
    return {"family": fam, "layers": layers, "cells": int(sum(cells)), "thickness_mm": float(sum(cells) * cell),
            "solid_mm": float(sum((1 - p) * n * cell for p, n in zip(P, cells))),
            "rl_db": rl0.tolist(), "rl_worst_db": rl.tolist(), "rl_band": [np.minimum(*band).tolist(), np.maximum(*band).tolist()],
            "metrics": band_metrics(f_ghz, rl, target), "metrics_nominal": band_metrics(f_ghz, rl0, target),
            "sigma": max(sig), "kp": float(kp), "warnings": warn}
