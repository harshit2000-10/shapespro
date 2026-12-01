"""Monostatic radar cross section of a flat plate, bare or coated, by physical optics.

The coating is described by its effective permittivity (e.g. NRW eps_eff of a
lattice from the waveguide FEM), valid when the lattice cell is much smaller
than the wavelength. The coated plate's RCS is the PEC plate's PO RCS times the
local reflection coefficient of an infinite metal-backed slab:

    sigma_PEC(theta) = 4 pi (Lx Ly / lambda)^2 [cos(theta) sinc(k Lx sin(theta))]^2
    sigma_coated     = sigma_PEC * |Gamma(theta, pol)|^2
    RCS reduction    = 20 log10 |Gamma|          (dB, negative = smaller echo)

theta is measured from the plate normal, in the plane containing side Lx.
pol "TE" has E perpendicular to the plane of incidence (along the Ly side),
"TM" has E in it. PO neglects edge diffraction: reliable near normal incidence
and up to roughly +-40 deg for plates several wavelengths wide; at wider angles
it underestimates the sidelobe floor.
"""
import numpy as np

from .constants import C0


def _kz(eps_mu, s2):
    """Normalised k_z / k0 = sqrt(eps*mu - sin^2) on the e^{-j kz z} branch (Im <= 0)."""
    q = np.sqrt(np.asarray(eps_mu - s2, dtype=complex))
    return np.where(q.imag > 0, -q, q)


def metal_backed_reflection(freqs, eps, thickness, theta_deg, pol="TE", mu=1.0):
    """Plane-wave reflection coefficient of a slab (eps, mu, thickness) on a PEC plane.

    eps (and mu) may be scalars or arrays over freqs. Returns (n_freqs, n_angles).
    """
    f = np.atleast_1d(np.asarray(freqs, float))[:, None]
    eps = np.broadcast_to(np.asarray(eps, complex), f.shape[:1])[:, None]
    mu = np.broadcast_to(np.asarray(mu, complex), f.shape[:1])[:, None]
    th = np.radians(np.atleast_1d(theta_deg))[None, :]
    s2, c = np.sin(th)**2, np.cos(th)
    k0 = 2 * np.pi * f / C0
    q = _kz(eps * mu, s2)
    if pol.upper() == "TE":
        z_slab, z_air = mu / q, 1 / c           # impedances normalised to eta0
    else:
        z_slab, z_air = q / eps, c
    z_in = 1j * z_slab * np.tan(k0 * q * thickness)
    return (z_in - z_air) / (z_in + z_air)


def multilayer_metal_backed_reflection(freqs, layers, theta_deg, pol="TE"):
    """Plane-wave reflection of a stack of layers on a PEC plane, (n_freqs, n_angles).

    `layers` lists (eps, mu, thickness) from the incident side to the metal; eps and mu
    may be scalars or arrays over freqs. One layer gives metal_backed_reflection().
    The TE result at sin(theta) = lambda / 2a is the TE10 reflection of the same stack
    in a shorted rectangular waveguide (see waveguide.shorted_layer_reflection).
    """
    f = np.atleast_1d(np.asarray(freqs, float))[:, None]
    th = np.radians(np.atleast_1d(theta_deg))
    th = np.broadcast_to(th[None, :] if th.ndim == 1 else th, (f.shape[0], th.shape[-1]))
    s2, c = np.sin(th)**2, np.cos(th)
    k0 = 2 * np.pi * f / C0
    z_in = np.zeros(np.broadcast(f, th).shape, dtype=complex)        # PEC: Z = 0
    for eps, mu, d in reversed(list(layers)):
        eps = np.broadcast_to(np.asarray(eps, complex), f.shape[:1])[:, None]
        mu = np.broadcast_to(np.asarray(mu, complex), f.shape[:1])[:, None]
        q = _kz(eps * mu, s2)
        z = mu / q if pol.upper() == "TE" else q / eps
        t = np.tan(k0 * q * d)
        z_in = z * (z_in + 1j * z * t) / (z + 1j * z_in * t)
    z_air = 1 / c if pol.upper() == "TE" else c
    return (z_in - z_air) / (z_in + z_air)


def plate_rcs(freqs, size_x, size_y, theta_deg):
    """Monostatic PO RCS (m^2) of a PEC rectangular plate, (n_freqs, n_angles)."""
    f = np.atleast_1d(np.asarray(freqs, float))[:, None]
    th = np.radians(np.atleast_1d(theta_deg))[None, :]
    k = 2 * np.pi * f / C0
    lam = C0 / f
    sinc = np.sinc(k * size_x * np.sin(th) / np.pi)        # np.sinc(x) = sin(pi x)/(pi x)
    return 4 * np.pi * (size_x * size_y / lam)**2 * (np.cos(th) * sinc)**2


def dbsm(sigma):
    return 10 * np.log10(sigma)
