"""Mesh convergence study: S-parameter error vs number of unknowns, order 1 vs order 2.

Edge elements of order p converge as h^(2p) for S-parameters and resonances
(order 1: h^2, order 2: h^4). Seeing those slopes is the standard check that an
FEM code is implemented correctly, and shows why order 2 is worth it.

Run:  python examples/convergence.py
"""
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from femsolver import RectWaveguide, box_mesh, grid_coords, layered_sparams  # noqa: E402

A, B = 0.02286, 0.01016
Z1, Z2, L = 0.015, 0.020, 0.035
EPS, MU = 6.0 - 1.5j, 1.0
F = 10e9
DIVISIONS = {1: [6, 8, 12, 16, 24], 2: [4, 6, 8, 12, 16]}

OUT = os.path.join(os.path.dirname(__file__), "out")


def main():
    os.makedirs(OUT, exist_ok=True)
    r11, r21 = layered_sparams([F], A, [(Z1, 1, 1), (Z2 - Z1, EPS, MU), (L - Z2, 1, 1)])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    print(f"{'order':>5} {'N':>4} {'h (mm)':>7} {'unknowns':>9} {'error':>9} {'time':>7}")
    for order, divisions in DIVISIONS.items():
        hs, dofs, errs = [], [], []
        for n in divisions:
            h = A / n
            mesh = box_mesh(grid_coords([0, A], h), grid_coords([0, B], h), grid_coords([0, Z1, Z2, L], h))
            in_slab = (mesh.centroids[:, 2] > Z1) & (mesh.centroids[:, 2] < Z2)
            t0 = time.time()
            wg = RectWaveguide(mesh, eps_r=np.where(in_slab, EPS, 1.0), mu_r=np.where(in_slab, MU, 1.0), order=order)
            s11, s21, _ = wg.solve(F)
            hs.append(h * 1e3)
            dofs.append(wg.n_free)
            errs.append(max(abs(s11 - r11[0]), abs(s21 - r21[0])))
            print(f"{order:5d} {n:4d} {h * 1e3:7.2f} {wg.n_free:9d} {errs[-1]:9.2e} {time.time() - t0:6.1f}s")
        hs, errs = np.array(hs), np.array(errs)
        slope = np.polyfit(np.log(hs[-3:]), np.log(errs[-3:]), 1)[0]
        print(f"      fitted order (finest 3 meshes): {slope:.2f}  (expected {2 * order})\n")
        axes[0].loglog(hs, errs, "o-", label=f"order {order} (slope {slope:.1f})")
        axes[1].loglog(dofs, errs, "o-", label=f"order {order}")
        ref = errs[-1] * (hs / hs[-1])**(2 * order)
        axes[0].loglog(hs, ref, "k--" if order == 1 else "k:", lw=1, label=f"h^{2 * order} reference")

    axes[0].set(xlabel="element size h (mm)", ylabel="max |S - exact|", title=f"Error vs mesh size at {F / 1e9:.0f} GHz")
    axes[1].set(xlabel="unknowns", ylabel="max |S - exact|", title="Error vs cost")
    for ax in axes:
        ax.grid(which="both", alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "convergence.png"), dpi=150)
    print(f"plot written to {OUT}")


if __name__ == "__main__":
    main()
