"""X-band S-parameters and NRW effective permittivity of a TPMS lattice sample in WR-90.

The lattice comes from the implicit functions in ../../gyroid_tpms.py (solid where
f <= LEVEL). Each tet gets an effective permittivity tensor from the walls
inside it (anisotropic sub-cell averaging, with the wall normal from grad f),
so no conforming mesh of the thin walls is needed. Check convergence by
raising CELL_DIVISIONS. A cubic lattice's effective eps' should land between
the Hashin-Shtrikman bounds printed at the end.

Run:  python examples/tpms_sample.py
"""
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from femsolver import RectWaveguide, box_mesh, grid_coords  # noqa: E402
from femsolver.materials import hashin_shtrikman, mix, subcell_permittivity  # noqa: E402
from gyroid_tpms import SURFACES  # noqa: E402
from nrw_conductivity import nrw  # noqa: E402

# ======================================================================
#  EDIT HERE
# ======================================================================
SURFACE = "gyroid"            # gyroid / schwarz_p / diamond
CELLS = (4, 2, 1)             # unit cells across x (broad wall), y, z (thickness)
THICKNESS_MM = 5.0            # sample thickness along the guide
LEVEL = 0.0                   # solid where f <= LEVEL (0 -> ~50% solid for gyroid)
EPS_SOLID = 3.0 - 0.4j        # permittivity of the printed material
GAP_MM = 15.0                 # empty guide each side of the sample
CELL_DIVISIONS = 8            # elements per unit cell inside the sample
ORDER = 1                     # 1 is usually enough here: sub-cell averaging leaves a geometry
                              # error that a higher field order cannot remove (use a gmsh
                              # conforming mesh with order 2 when the geometry allows it)
F_GHZ = np.linspace(8.2, 12.4, 15)
# ======================================================================

A, B = 22.86e-3, 10.16e-3
OUT = os.path.join(HERE, "out")


def main():
    os.makedirs(OUT, exist_ok=True)
    z1 = GAP_MM * 1e-3
    z2 = z1 + THICKNESS_MM * 1e-3
    L = z2 + GAP_MM * 1e-3
    cell = np.array([A / CELLS[0], B / CELLS[1], (z2 - z1) / CELLS[2]])
    surface = SURFACES[SURFACE]

    def inside(p):
        u = (p - np.array([0, 0, z1])) / cell          # coordinates in unit cells
        solid = surface(u[..., 0], u[..., 1], u[..., 2], 2 * np.pi) <= LEVEL
        tol = 1e-9                                      # points on the faces may round below z1
        return solid & (p[..., 2] >= z1 - tol) & (p[..., 2] <= z2 + tol)

    def normal(p):
        u = (p - np.array([0, 0, z1])) / cell
        g = np.empty(p.shape)
        for i in range(3):
            du = np.zeros(3)
            du[i] = 1e-4
            g[..., i] = (surface(*np.moveaxis(u + du, -1, 0), 2 * np.pi)
                         - surface(*np.moveaxis(u - du, -1, 0), 2 * np.pi)) / (2e-4 * cell[i])
        return g

    h = cell / CELL_DIVISIONS
    h_gap = min(1.4e-3, 2 * h.max())
    mesh = box_mesh(grid_coords([0, A], h[0]), grid_coords([0, B], h[1]),
                    np.unique(np.concatenate([grid_coords([0, z1], h_gap), grid_coords([z1, z2], h[2]),
                                              grid_coords([z2, L], h_gap)])))
    in_slab = (mesh.centroids[:, 2] > z1) & (mesh.centroids[:, 2] < z2)
    frac, eps = subcell_permittivity(mesh, inside, normal, EPS_SOLID, samples=5, mask=in_slab)
    vol = np.abs(np.linalg.det(np.concatenate([np.ones((len(mesh.tets), 4, 1)), mesh.nodes[mesh.tets]], axis=2))) / 6
    solid = (frac * vol).sum() / (A * B * (z2 - z1))
    print(f"{SURFACE} {CELLS}, solid fraction {solid:.1%}")

    wg = RectWaveguide(mesh, eps_r=eps, order=ORDER)
    print(f"mesh: {len(mesh.tets)} tets, {wg.n_free} unknowns")
    t0 = time.time()
    s11, s21 = wg.sweep(F_GHZ * 1e9)
    print(f"sweep: {len(F_GHZ)} frequencies in {time.time() - t0:.1f} s")

    eps_eff, _ = nrw(F_GHZ * 1e9, s11, s21, d=z2 - z1, inv_lc2=1 / (2 * A)**2, L1=z1, L2=L - z2, non_magnetic=True)
    print(f"NRW effective eps at {F_GHZ[len(F_GHZ) // 2]:.1f} GHz: {eps_eff[len(F_GHZ) // 2]:.3f}")
    hs_lo, hs_hi = hashin_shtrikman(solid, EPS_SOLID)
    print(f"Hashin-Shtrikman bounds (bulk, isotropic): {hs_lo.real:.3f} .. {hs_hi.real:.3f}")

    eps_mean = mix(solid, EPS_SOLID)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    sel = np.abs(mesh.centroids[:, 2] - (z1 + z2) / 2) < h[2] / 2
    c = mesh.centroids[sel]
    axes[0].tripcolor(mtri.Triangulation(c[:, 0] * 1e3, c[:, 1] * 1e3), frac[sel], cmap="Greys", vmin=0, vmax=1)
    axes[0].set(xlabel="x (mm)", ylabel="y (mm)", aspect="equal",
                title=f"solid fraction, mid-thickness cross-section ({solid:.0%} solid)")

    ax = axes[1]
    ax.plot(F_GHZ, 20 * np.log10(np.abs(s11)), "o-", label="S11 TPMS (FEM)")
    ax.plot(F_GHZ, 20 * np.log10(np.abs(s21)), "s-", label="S21 TPMS (FEM)")
    ax.set(xlabel="Frequency (GHz)", ylabel="dB", title="S-parameters")
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.plot(F_GHZ, eps_eff.real, "o-", label="eps' (NRW of FEM)")
    ax.plot(F_GHZ, -eps_eff.imag, "s-", label="eps'' (NRW of FEM)")
    ax.axhspan(hs_lo.real, hs_hi.real, color="C2", alpha=0.15,
               label=f"Hashin-Shtrikman bounds {hs_lo.real:.2f}-{hs_hi.real:.2f}")
    ax.axhline(eps_mean.real, color="gray", ls=":", lw=1, label=f"arithmetic mean {eps_mean.real:.2f}")
    ax.set(xlabel="Frequency (GHz)", ylabel="eps_eff", title="Effective permittivity")
    ax.legend(fontsize=8)
    for ax in axes[1:]:
        ax.grid(alpha=0.3)
    fig.suptitle(f"{SURFACE} {CELLS} lattice, {THICKNESS_MM} mm thick, eps_solid = {EPS_SOLID}")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "tpms_sample.png"), dpi=150)
    print(f"plot written to {OUT}")


if __name__ == "__main__":
    main()
