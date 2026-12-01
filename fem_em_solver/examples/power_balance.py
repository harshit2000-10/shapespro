"""Linear reflectance / transmittance / absorbance from any 2-port .s2p file.

Works on simulated (femsolver) and measured (VNA) Touchstone files alike, with
the same definitions as ../../absorption_analysis.py:
    R = |S11|^2,  T = |S21|^2,  A = 1 - R - T,  A_eff = A / (1 - R),  SE_T = SE_R + SE_A

Run:  python examples/power_balance.py [file.s2p ...]
      (default: examples/out/ntop_gyroid_PLA.s2p)
Writes <name>_RTA.xlsx (sheets per_frequency, summary), <name>_RTA.csv and
<name>_RTA.png next to each input file.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from femsolver.power import plot_power, power_table, summarise, write_results  # noqa: E402
from femsolver.waveguide import read_touchstone  # noqa: E402

BANDS_GHZ = [(8.2, 9.5), (9.5, 11.5), (11.5, 12.4)]


def report(path):
    freqs, S = read_touchstone(path)
    df = power_table(freqs, S)
    stem = os.path.splitext(path)[0]
    xlsx, csv = write_results(stem, df)
    plot_power(f"{stem}_RTA.png", df, title=os.path.basename(path))

    print(f"== {os.path.basename(path)}: {len(df)} points, {df.freq_ghz.min():.2f}-{df.freq_ghz.max():.2f} GHz")
    bad = df.freq_ghz[df.R + df["T"] > 1 + 1e-9]
    if len(bad):
        print(f"   R + T > 1 (unphysical, measurement error) at {list(bad.round(2))} GHz")
    print(f"   {'band (GHz)':>12} {'R':>7} {'T':>7} {'A':>7} {'A_eff':>7} {'|S11|':>7} {'|S21|':>7} {'SE_T dB':>8}")
    for lo, hi in BANDS_GHZ + [(df.freq_ghz.min(), df.freq_ghz.max())]:
        b = df[(df.freq_ghz >= lo - 1e-9) & (df.freq_ghz <= hi + 1e-9)]
        print(f"   {lo:5.1f}-{hi:<5.1f} {b.R.mean():7.4f} {b['T'].mean():7.4f} {b.A.mean():7.4f} "
              f"{b.A_eff.mean():7.4f} {b.S11_mag.mean():7.4f} {b.S21_mag.mean():7.4f} {b.SE_T_dB.mean():8.3f}")
    print(f"   (band means; full table in {os.path.basename(xlsx)})")
    print(f"   outputs: {xlsx}\n            {csv}\n            {stem}_RTA.png")
    return df, summarise(df)


if __name__ == "__main__":
    files = sys.argv[1:] or [os.path.join(HERE, "out", "ntop_gyroid_PLA.s2p")]
    for p in files:
        report(p)
