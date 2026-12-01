"""Material assignment from implicit geometry (TPMS level sets, STL lattices).

Thin-walled lattices are hard to mesh conformingly. Instead, keep a simple
mesh and give each tet an effective permittivity from the geometry inside it.

Isotropic averaging (`mix`) uses the arithmetic mean of eps. That is correct
for E parallel to a wall, but far too high for E crossing it (the exact
answer there is the harmonic mean), so lattices whose walls are thinner than
the elements come out too dielectric.

Anisotropic sub-cell averaging (`subcell_permittivity`, as in Meep: Kottke,
Farjadpour & Johnson, PRE 77, 036611, 2008) fixes this. Each mixed tet gets a
tensor, the arithmetic mean along the interface and the harmonic mean across
it, with the interface normal taken as the principal axis of the averaged
outer product of geometry gradients inside the tet. A thin wall inside one
tet is a laminate, for which this tensor is exact.
"""
import itertools

import numpy as np


def _barycentric_lattice(m):
    pts = [c for c in itertools.product(range(m + 1), repeat=4) if sum(c) == m]
    return np.array(pts, dtype=float) / m


def _sample_points(mesh, sel, samples):
    if hasattr(mesh, "sample_points"):                  # bricks / prisms (structured.py)
        return mesh.sample_points(sel, samples)
    lam = _barycentric_lattice(samples)
    return np.einsum("pi,tik->tpk", lam, mesh.nodes[mesh.tets[sel]])


def solid_fraction(mesh, inside, samples=4, mask=None, chunk=20000):
    """Fraction of each tet's volume where `inside(points) -> bool` is true.

    Points are a barycentric lattice of order `samples` ((s+1)(s+2)(s+3)/6
    points per tet). `mask` limits the evaluation to some tets (others get 0).
    """
    idx = np.arange(len(mesh.tets)) if mask is None else np.flatnonzero(mask)
    frac = np.zeros(len(mesh.tets))
    for start in range(0, len(idx), chunk):
        sel = idx[start:start + chunk]
        frac[sel] = inside(_sample_points(mesh, sel, samples)).mean(axis=1)
    return frac


def hashin_shtrikman(fraction, eps_solid, eps_background=1.0):
    """(lower, upper) Hashin-Shtrikman bounds on the quasi-static eps of an isotropic two-phase mix.

    Any lattice with cubic symmetry (gyroid, Schwarz, diamond...) much smaller
    than the wavelength must have its bulk effective eps' between these bounds.
    Returned in (eps_background-matrix, eps_solid-matrix) form; for
    eps_solid > eps_background the first is the lower bound.
    """
    f, e1, e2 = fraction, eps_background, eps_solid
    if abs(e2 - e1) < 1e-12 or abs(e2) < 1e-12:      # solid identical to the background (or zero): nothing to bound
        return e1, e1
    lower = e1 + f / (1 / (e2 - e1) + (1 - f) / (3 * e1))
    upper = e2 + (1 - f) / (1 / (e1 - e2) + f / (3 * e2))
    return lower, upper


def mix(fraction, value_solid, value_background=1.0):
    """Isotropic volume average (arithmetic mean) of partially filled tets."""
    return fraction * value_solid + (1 - fraction) * value_background


def subcell_permittivity(mesh, inside, gradient, eps_solid, eps_background=1.0,
                         samples=4, mask=None, chunk=20000):
    """Per-tet permittivity tensors (n_tets, 3, 3) by anisotropic sub-cell averaging.

    inside(points)   -> bool, True in the solid
    gradient(points) -> (..., 3) vectors normal to the solid's surface near it
                        (any sign or magnitude, e.g. the gradient of a smoothed
                        indicator or of a level-set function)
    Returns (fraction, eps_tensor).
    """
    nt = len(mesh.tets)
    idx = np.arange(nt) if mask is None else np.flatnonzero(mask)
    frac = np.zeros(nt)
    eps = np.zeros((nt, 3, 3), dtype=complex)
    eps[:] = np.eye(3) * eps_background
    for start in range(0, len(idx), chunk):
        sel = idx[start:start + chunk]
        pts = _sample_points(mesh, sel, samples)
        f = inside(pts).mean(axis=1)
        frac[sel] = f
        g = gradient(pts)                                            # (n, p, 3)
        M = np.einsum("tpi,tpj->tij", g, g)                          # structure tensor
        _, vecs = np.linalg.eigh(M)
        n = vecs[:, :, -1]                                           # principal axis = interface normal
        has_normal = np.trace(M, axis1=1, axis2=2) > 0
        e_par = f * eps_solid + (1 - f) * eps_background             # along the interface
        e_ser = 1.0 / (f / eps_solid + (1 - f) / eps_background)     # across it
        e_ser = np.where(has_normal, e_ser, e_par)
        nn = np.einsum("ti,tj->tij", n, n)
        eps[sel] = e_par[:, None, None] * np.eye(3) + (e_ser - e_par)[:, None, None] * nn
    return frac, eps


def subcell_tensors(mesh, labels, gradient, eps_table, mu_table=None, background=0,
                    samples=4, mask=None, chunk=20000, geometry=False):
    """Per-tet eps and mu tensors for any number of materials (anisotropic sub-cell averaging).

    labels(points)   -> int array, the material index at each point (into eps_table / mu_table)
    gradient(points) -> (..., 3) vectors normal to the material interfaces near them
    eps_table, mu_table: values per material index (mu_table None = non-magnetic)
    Tets outside `mask` get the `background` material.

    Along the interface the tensor takes the arithmetic mean of the sampled values,
    across it the harmonic mean: for two materials this is `subcell_permittivity`.
    The same rule holds for mu (normal B and tangential H are continuous).
    Returns (fractions (n_tets, n_materials), eps (n_tets, 3, 3), mu (n_tets, 3, 3) or None);
    with geometry=True also (nn, has_normal), so that subcell_eval() can redo the tensors for other
    material values (dispersive materials at each frequency) without sampling the shape again.
    """
    eps_table = np.asarray(eps_table, complex)
    nm = len(eps_table)
    mu_table = None if mu_table is None else np.asarray(mu_table, complex)
    magnetic = mu_table is not None and np.any(mu_table != 1)
    nt = len(mesh.tets)
    idx = np.arange(nt) if mask is None else np.flatnonzero(mask)
    frac = np.zeros((nt, nm))
    frac[:, background] = 1.0
    eye = np.eye(3)
    eps = np.zeros((nt, 3, 3), dtype=complex)
    eps[:] = eye * eps_table[background]
    mu = None
    NN = np.zeros((nt, 3, 3)) if geometry else None
    HN = np.zeros(nt, bool) if geometry else None
    if magnetic:
        mu = np.zeros((nt, 3, 3), dtype=complex)
        mu[:] = eye * mu_table[background]

    def tensor(values, has_normal, nn):
        par = values.mean(axis=1)                                   # along the interface
        ser = np.where(has_normal, 1.0 / (1.0 / values).mean(axis=1), par)   # across it
        return par[:, None, None] * eye + (ser - par)[:, None, None] * nn

    for start in range(0, len(idx), chunk):
        sel = idx[start:start + chunk]
        pts = _sample_points(mesh, sel, samples)
        lab = labels(pts)
        frac[sel] = (lab[..., None] == np.arange(nm)).mean(axis=1)
        g = gradient(pts)
        M = np.einsum("tpi,tpj->tij", g, g)
        _, vecs = np.linalg.eigh(M)
        n = vecs[:, :, -1]
        nn = np.einsum("ti,tj->tij", n, n)
        has_normal = np.trace(M, axis1=1, axis2=2).real > 0
        eps[sel] = tensor(eps_table[lab], has_normal, nn)
        if geometry:
            NN[sel], HN[sel] = nn, has_normal
        if magnetic:
            mu[sel] = tensor(mu_table[lab], has_normal, nn)
    if geometry:
        return frac, eps, mu, (NN, HN)
    return frac, eps, mu


def subcell_eval(frac, geometry, table):
    """Per-tet tensors (n_tets, 3, 3) of the sub-cell averaging rule for material values `table`,
    from the fractions and interface normals that subcell_tensors(geometry=True) returned:
    arithmetic mean along the interface, harmonic across it."""
    nn, has_normal = geometry
    table = np.asarray(table, complex)
    par = frac @ table
    ser = np.where(has_normal, 1.0 / (frac @ (1.0 / table)), par)
    return par[:, None, None] * np.eye(3) + (ser - par)[:, None, None] * nn
