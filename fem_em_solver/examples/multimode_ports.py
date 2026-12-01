"""Why multi-mode ports matter: an off-centre dielectric block close to the ports.

A block that does not fill the cross-section scatters into higher-order modes
(TE20, TE30, ...). Below their cutoff these are evanescent, but they decay over
only a few mm, so a port placed close to the sample still sees them. A
single-mode (TE10) port reflects them back and corrupts S11/S21; a port that
treats the first few modes exactly absorbs them.

The reference is the same block with 40 mm of empty guide on each side
(higher modes have decayed), de-embedded to the short-gap port planes.

Run:  python examples/multimode_ports.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from femsolver import C0, RectWaveguide, box_mesh, grid_coords  # noqa: E402

A, B = 0.02286, 0.01016
X0, X1 = 0.004, 0.010           # block spans x in [X0, X1], full height, off centre
THICKNESS = 0.005
EPS = 8.0
F_GHZ = np.linspace(8.2, 12.4, 9)
ORDER, N = 2, 12
LONG_GAP = 0.040
GAPS = [0.002, 0.004, 0.008]
MODE_COUNTS = [1, 2, 6, 12, 20]   # lowest-cutoff modes; TE40 is the 12th in WR-90

OUT = os.path.join(os.path.dirname(__file__), "out")


def solve(gap, port_modes):
    h = A / N
    mesh = box_mesh(grid_coords([0, X0, X1, A], h), grid_coords([0, B], h),
                    grid_coords([0, gap, gap + THICKNESS, 2 * gap + THICKNESS], h))
    c = mesh.centroids
    block = (c[:, 2] > gap) & (c[:, 2] < gap + THICKNESS) & (c[:, 0] > X0) & (c[:, 0] < X1)
    wg = RectWaveguide(mesh, eps_r=np.where(block, EPS, 1.0), order=ORDER, port_modes=port_modes)
    s11, s21 = wg.sweep(F_GHZ * 1e9)
    return s11, s21, wg


def main():
    os.makedirs(OUT, exist_ok=True)
    beta = np.sqrt((2 * np.pi * F_GHZ * 1e9 / C0)**2 - (np.pi / A)**2)
    r11, r21, _ = solve(LONG_GAP, 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    print(f"{'gap (mm)':>8} " + " ".join(f"{m:>3} mode{'s' if m > 1 else ' '}" for m in MODE_COUNTS))
    for gap in GAPS:
        shift = np.exp(2j * beta * (LONG_GAP - gap))
        errs = []
        for m in MODE_COUNTS:
            s11, s21, wg = solve(gap, m)
            errs.append(max(np.abs(s11 - r11 * shift).max(), np.abs(s21 - r21 * shift).max()))
        print(f"{gap * 1e3:8.1f} " + " ".join(f"{e:9.1e}" for e in errs))
        axes[0].semilogy(MODE_COUNTS, errs, "o-", label=f"port {gap * 1e3:.0f} mm from block")
    print("modes used:", ", ".join(m.name for m in wg.modes))

    axes[0].set(xlabel="modes treated exactly at each port", ylabel="max |S - reference|",
                title="Error vs number of port modes")
    axes[0].set_xticks(MODE_COUNTS)
    axes[0].grid(which="both", alpha=0.3)
    axes[0].legend()

    gap = GAPS[0]
    shift = np.exp(2j * beta * (LONG_GAP - gap))
    for m, style in [(1, "s--"), (MODE_COUNTS[-1], "o-")]:
        s11, _, _ = solve(gap, m)
        axes[1].plot(F_GHZ, 20 * np.log10(np.abs(s11)), style, label=f"{m} port mode{'s' if m > 1 else ''}")
    axes[1].plot(F_GHZ, 20 * np.log10(np.abs(r11 * shift)), "k-", lw=1, label="reference (40 mm gaps)")
    axes[1].set(xlabel="Frequency (GHz)", ylabel="|S11| (dB)", title=f"Port {gap * 1e3:.0f} mm from the block")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "multimode_ports.png"), dpi=150)
    print(f"plot written to {OUT}")


if __name__ == "__main__":
    main()
