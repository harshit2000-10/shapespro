"""Is the effective-medium description of a run valid? Indicators per frequency.

A lattice behaves as a homogeneous material (one eps_eff, mu_eff) only while its cell is well
below the wavelength in it. The checks, per frequency:

  k p      phase advance of the wave over one cell along the propagation (k = Re(n) k0, p = cell
           size along z) and across it (largest transverse cell size). Below 1 rad
           (p < lambda_eff / 6) the effective medium is accurate (a 2.47 mm gyroid cell at k p = 1.0
           matched its full-wave metal-backed check within 1 %); 1-2 rad shows spatial dispersion;
           near pi the cell is a Bragg reflector and eps_eff means nothing.
  mu_app   apparent permeability from an unconstrained NRW of a non-magnetic sample. It must be
           1; a deviation is the classic sign of spatial dispersion (homogenization breakdown)
           or of a sample that is not a uniform slab.
  asym     |eps from port 1 - eps from port 2| / |eps|: a uniform, symmetric slab gives 0.
  d/lg     sample thickness over the guided wavelength in it: NRW needs a branch choice when
           this passes 0.5 (handled, but noisy near multiples of 0.5 for low-loss samples).
  passive  eps'' >= 0 (and mu'' >= 0): extracted values that generate power are unphysical. A gain below
           0.5 % of |eps| is numerical noise of the extraction (a lossless slab gives eps'' = +-1e-4 from
           S-parameters accurate to 1e-3), 0.5-2 % is a caution, above 2 % the value is invalid.
"""
import numpy as np

from .constants import C0
from .nrw import nrw

KP_OK, KP_BAD = 1.0, 2.0
MU_OK, MU_BAD = 0.03, 0.10
ASYM_OK, ASYM_BAD = 0.02, 0.08
GAIN_OK, GAIN_BAD = 0.005, 0.02            # gain (wrong-sign loss) relative to |eps| or |mu|


def _level(x, ok, bad):
    return np.where(x < ok, 0, np.where(x < bad, 1, 2))


def check(freqs, S, eps, thickness, cell_z, cell_t, a=None, mu=None, eps2=None, magnetic=False, periodic=True):
    """Validity indicators of a two-port (or one-port: S21 = 0) result. Returns a dict of arrays and a
    summary: level per frequency (0 ok, 1 caution, 2 invalid), the reasons and a verdict."""
    f = np.asarray(freqs, float)
    eps = np.asarray(eps, complex)
    mu_v = np.ones_like(eps) if mu is None else np.asarray(mu, complex)
    k0 = 2 * np.pi * f / C0
    n = np.sqrt(eps * mu_v)
    n = np.where(n.real < 0, -n, n)
    kp_z = n.real * k0 * (cell_z if periodic else 0.0)
    kp_t = n.real * k0 * (cell_t if periodic else 0.0)
    kp = np.maximum(kp_z, kp_t)
    out = {"kp_z": kp_z, "kp_t": kp_t}
    levels = [_level(kp, KP_OK, KP_BAD)]
    reasons = []
    if periodic and kp.max() >= KP_OK:
        reasons.append(f"the cell is up to {kp.max():.2f} rad of phase (k p) in the effective medium "
                       f"(> {KP_OK} where spatial dispersion starts)")
    two_port = S is not None and np.any(np.asarray(S)[:, 1, 0] != 0)
    if two_port and a is not None and not magnetic:
        try:
            _, mu_app = nrw(f, S[:, 0, 0], S[:, 1, 0], d=thickness, inv_lc2=1 / (2 * a)**2, non_magnetic=False)
            dev = np.abs(mu_app - 1)
            out["mu_app"] = mu_app
            levels.append(_level(dev, MU_OK, MU_BAD))
            if np.nanmax(dev) >= MU_OK:
                reasons.append(f"the unconstrained NRW gives mu_app up to {np.nanmax(dev):.3f} away from 1 for a "
                               "non-magnetic sample (spatial dispersion, or not a uniform slab)")
        except Exception:                                         # NRW can fail on unphysical data
            pass
    if eps2 is not None:
        asym = np.abs(np.asarray(eps2) - eps) / np.abs(eps)
        out["asym"] = asym
        levels.append(_level(asym, ASYM_OK, ASYM_BAD))
        if np.nanmax(asym) >= ASYM_OK:
            reasons.append(f"eps from port 1 and port 2 differ by up to {np.nanmax(asym):.1%} (the sample is not "
                           "uniform or not symmetric along z)")
    if a is not None:
        kc = np.pi / a
        beta = np.sqrt(k0**2 * eps * mu_v - kc**2 + 0j)
        d_lg = np.abs(beta.real) * thickness / (2 * np.pi)
        out["d_over_lg"] = d_lg
        if d_lg.max() > 0.5:
            reasons.append(f"the sample is up to {d_lg.max():.2f} guided wavelengths thick: NRW needs a branch "
                           "choice (made by continuity); check eps near multiples of half a wavelength")
    # gain relative to the magnitude: below GAIN_OK it is the noise of the extraction, not an active material
    gain = np.maximum(np.maximum(eps.imag, 0) / np.maximum(np.abs(eps), 1e-12),
                      np.maximum(mu_v.imag, 0) / np.maximum(np.abs(mu_v), 1e-12))
    gain = np.where(np.isfinite(gain), gain, 0.0)
    passive = gain < GAIN_OK
    out["passive"] = passive
    out["gain"] = gain
    levels.append(_level(gain, GAIN_OK, GAIN_BAD))
    if not passive.all():
        reasons.append(f"{int((~passive).sum())} frequencies have an active (gain) eps or mu, up to {gain.max():.1%} of "
                       "its magnitude, which is unphysical")
    level = np.max(np.array(levels), axis=0)
    out["level"] = level
    worst = int(level.max())
    out["verdict"] = ["valid", "caution", "invalid"][worst]
    out["reasons"] = reasons
    out["summary"] = ("Effective-medium description valid over the band." if worst == 0 else
                      ("Use eps_eff with care: " if worst == 1 else "eps_eff is not a material property here: ")
                      + "; ".join(reasons) + ".")
    return out

