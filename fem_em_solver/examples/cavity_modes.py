"""Resonant modes of a closed rectangular cavity (WR-90 section shorted at both ends).

Run:  python examples/cavity_modes.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from femsolver import C0, box_mesh, cavity_modes, field_at_centroids, grid_coords  # noqa: E402

A, B, C = 0.02286, 0.01016, 0.030     # cavity dimensions (m)
N_MODES = 10
ORDER = 2                             # element order: 1 or 2
H = A / 8                             # mesh size (order 1 needs ~A/16 for similar accuracy)

OUT = os.path.join(os.path.dirname(__file__), "out")


def analytic_modes(a, b, c, n):
    """Sorted (frequency, label) of the lowest TE_mnp / TM_mnp modes (z = long axis)."""
    modes = []
    for m in range(8):
        for nn in range(8):
            for p in range(8):
                f = C0 / 2 * np.sqrt((m / a)**2 + (nn / b)**2 + (p / c)**2)
                if p >= 1 and (m, nn) != (0, 0):
                    modes.append((f, f"TE{m}{nn}{p}"))
                if m >= 1 and nn >= 1:
                    modes.append((f, f"TM{m}{nn}{p}"))
    return sorted(modes)[:n]


def main():
    os.makedirs(OUT, exist_ok=True)
    mesh = box_mesh(grid_coords([0, A], H), grid_coords([0, B], H), grid_coords([0, C], H))
    freqs, fields, space = cavity_modes(mesh, n_modes=N_MODES, order=ORDER)

    print(f"{len(mesh.tets)} tets, order {ORDER}, {space.n_dofs} unknowns\n")
    print(f"{'mode':>8} {'FEM (GHz)':>11} {'exact (GHz)':>12} {'error':>9}")
    for f_fem, (f_ex, label) in zip(freqs, analytic_modes(A, B, C, N_MODES)):
        print(f"{label:>8} {f_fem / 1e9:11.4f} {f_ex / 1e9:12.4f} {100 * (f_fem / f_ex - 1):+8.3f}%")

    c = mesh.centroids
    sel = np.abs(c[:, 1] - B / 2) < 0.15 * B
    tri = mtri.Triangulation(c[sel, 2] * 1e3, c[sel, 0] * 1e3)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, i in zip(axes, range(3)):
        E = np.linalg.norm(field_at_centroids(space, fields[:, i]), axis=1)
        ax.tripcolor(tri, E[sel], shading="gouraud", cmap="inferno")
        ax.set(xlabel="z (mm)", ylabel="x (mm)", aspect="equal",
               title=f"mode {i + 1}: {freqs[i] / 1e9:.3f} GHz")
    fig.suptitle("|E| in the y = b/2 plane")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "cavity_modes.png"), dpi=150)
    print(f"\nplot written to {OUT}")


if __name__ == "__main__":
    main()
