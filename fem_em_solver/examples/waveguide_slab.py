"""X-band (WR-90) S-parameters of a material slab: FEM vs exact solution.

Run:  python examples/waveguide_slab.py
Writes PNGs to examples/out/.
"""
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from femsolver import RectWaveguide, box_mesh, field_at_centroids, grid_coords, layered_sparams  # noqa: E402

# ======================================================================
#  EDIT HERE
# ======================================================================
A_MM, B_MM = 22.86, 10.16          # WR-90
THICKNESS_MM = 5.0                 # sample thickness
GAP_MM = 15.0                      # empty guide on each side (keep >= ~lambda_g/2)
EPS_R = 6.0 - 1.5j                 # eps' - j eps''
MU_R = 1.0 - 0.0j
F_GHZ = np.linspace(8.2, 12.4, 22)
ORDER = 2                          # element order: error ~ 1/N^2 (order 1) or 1/N^4 (order 2)
MESH_DIVISIONS = 10                # elements across the broad wall
PORT_MODES = 1                     # >1 only needed when the sample sits close to a port
# ======================================================================

OUT = os.path.join(os.path.dirname(__file__), "out")


def main():
    os.makedirs(OUT, exist_ok=True)
    a, b = A_MM * 1e-3, B_MM * 1e-3
    z1 = GAP_MM * 1e-3
    z2 = z1 + THICKNESS_MM * 1e-3
    L = z2 + GAP_MM * 1e-3
    freqs = F_GHZ * 1e9

    h = a / MESH_DIVISIONS
    mesh = box_mesh(grid_coords([0, a], h), grid_coords([0, b], h), grid_coords([0, z1, z2, L], h / 2))
    in_slab = (mesh.centroids[:, 2] > z1) & (mesh.centroids[:, 2] < z2)
    wg = RectWaveguide(mesh, eps_r=np.where(in_slab, EPS_R, 1.0), mu_r=np.where(in_slab, MU_R, 1.0),
                       order=ORDER, port_modes=PORT_MODES)
    print(f"mesh: {len(mesh.tets)} tets, order {ORDER}, {wg.n_free} unknowns")

    t0 = time.time()
    s11, s21 = wg.sweep(freqs)
    print(f"sweep: {len(freqs)} frequencies in {time.time() - t0:.1f} s")
    r11, r21 = layered_sparams(freqs, a, [(z1, 1, 1), (z2 - z1, EPS_R, MU_R), (L - z2, 1, 1)])
    print(f"max |S11 - exact| = {np.abs(s11 - r11).max():.4f}, max |S21 - exact| = {np.abs(s21 - r21).max():.4f}")

    plot_sparams(F_GHZ, s11, s21, r11, r21)
    plot_field(wg.space, wg.solve(freqs[len(freqs) // 2])[2], b, z1, z2, F_GHZ[len(freqs) // 2])
    print(f"plots written to {OUT}")


def db(x):
    return 20 * np.log10(np.abs(x))


def plot_sparams(f, s11, s21, r11, r21):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    ax.plot(f, db(r11), "-", color="C0", label="S11 exact")
    ax.plot(f, db(s11), "o", color="C0", ms=4, label="S11 FEM")
    ax.plot(f, db(r21), "-", color="C1", label="S21 exact")
    ax.plot(f, db(s21), "o", color="C1", ms=4, label="S21 FEM")
    ax.set(xlabel="Frequency (GHz)", ylabel="Magnitude (dB)", title="Magnitude")
    ax.legend()

    ax = axes[1]
    ax.plot(f, np.degrees(np.angle(r11)), "-", color="C0", label="S11 exact")
    ax.plot(f, np.degrees(np.angle(s11)), "o", color="C0", ms=4, label="S11 FEM")
    ax.plot(f, np.degrees(np.angle(r21)), "-", color="C1", label="S21 exact")
    ax.plot(f, np.degrees(np.angle(s21)), "o", color="C1", ms=4, label="S21 FEM")
    ax.set(xlabel="Frequency (GHz)", ylabel="Phase (deg)", title="Phase")

    ax = axes[2]
    for s_a, s_b, style, label in [(r11, r21, "-", "exact"), (s11, s21, "o", "FEM")]:
        ax.plot(f, np.abs(s_a)**2, style, color="C0", ms=4, label=f"R {label}")
        ax.plot(f, np.abs(s_b)**2, style, color="C1", ms=4, label=f"T {label}")
        ax.plot(f, 1 - np.abs(s_a)**2 - np.abs(s_b)**2, style, color="C2", ms=4, label=f"A {label}")
    ax.set(xlabel="Frequency (GHz)", ylabel="Power fraction", title="Reflection / transmission / absorption")
    ax.legend(fontsize=8, ncol=2)

    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle(f"WR-90, {THICKNESS_MM} mm slab, eps_r = {EPS_R}, mu_r = {MU_R}")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "waveguide_slab_sparams.png"), dpi=150)
    plt.close(fig)


def plot_field(space, x, b, z1, z2, f_ghz):
    """|E| on tets whose centroids lie near the y = b/2 mid-plane."""
    c = space.mesh.centroids
    E = np.linalg.norm(np.abs(field_at_centroids(space, x)), axis=1)
    sel = np.abs(c[:, 1] - b / 2) < 0.15 * b
    tri = mtri.Triangulation(c[sel, 2] * 1e3, c[sel, 0] * 1e3)
    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.tripcolor(tri, E[sel], shading="gouraud", cmap="inferno")
    for z in (z1, z2):
        ax.axvline(z * 1e3, color="w", ls="--", lw=1)
    ax.set(xlabel="z (mm)", ylabel="x (mm)", aspect="equal",
           title=f"|E| in the guide mid-plane at {f_ghz:.1f} GHz\n"
                 "incident from the left, sample between dashed lines")
    fig.colorbar(im, ax=ax, label="|E| per unit incident field", shrink=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "waveguide_slab_field.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
