"""Compare several 2-port .s2p files (simulated and/or measured) against a reference.

The FIRST file is the reference. Each other file gets its difference from it:
complex |dS|, and differences in R, T, A (linear) and |S| (dB). Frequencies of
the other files are interpolated onto the reference grid when they differ.

Run:  python examples/compare_s2p.py ref.s2p other.s2p [...] [--labels a,b,c] [--out stem]
Writes <stem>_compare.png and <stem>_compare.xlsx (sheets: per_frequency, summary).
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from femsolver.power import power_table  # noqa: E402
from femsolver.waveguide import read_touchstone  # noqa: E402


def load(path, f_ref=None):
    f, S = read_touchstone(path)
    if f_ref is not None and (len(f) != len(f_ref) or not np.allclose(f, f_ref)):
        S = np.stack([np.stack([np.interp(f_ref, f, S[:, i, j].real) + 1j * np.interp(f_ref, f, S[:, i, j].imag)
                                for j in (0, 1)], axis=1) for i in (0, 1)], axis=1)
        f = f_ref
    return f, S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--labels", default=None, help="comma-separated, same order as files")
    ap.add_argument("--out", default=None, help="output path stem (default: next to the first file)")
    args = ap.parse_args()
    labels = args.labels.split(",") if args.labels else [os.path.splitext(os.path.basename(p))[0] for p in args.files]
    stem = args.out or os.path.join(os.path.dirname(os.path.abspath(args.files[0])), "comparison")

    f, S_ref = load(args.files[0])
    data = [(labels[0], S_ref, power_table(f, S_ref))]
    for p, lab in zip(args.files[1:], labels[1:]):
        _, S = load(p, f)
        data.append((lab, S, power_table(f, S)))
    ref = data[0][2]
    fg = f / 1e9

    rows, per_freq = [], {"freq_ghz": fg}
    for lab, S, df in data:
        for q in ("R", "T", "A", "S11_dB", "S21_dB"):
            per_freq[f"{q}[{lab}]"] = df[q].values
    for lab, S, df in data[1:]:
        d11, d21 = np.abs(S[:, 0, 0] - S_ref[:, 0, 0]), np.abs(S[:, 1, 0] - S_ref[:, 1, 0])
        per_freq[f"|dS11|[{lab}]"], per_freq[f"|dS21|[{lab}]"] = d11, d21
        rows.append({"compared": f"{lab} vs {labels[0]}",
                     "max |dS11|": d11.max(), "max |dS21|": d21.max(),
                     "max |dR|": np.abs(df.R - ref.R).max(), "max |dT|": np.abs(df["T"] - ref["T"]).max(),
                     "max |dA|": np.abs(df.A - ref.A).max(),
                     "mean A (this)": df.A.mean(), "mean A (ref)": ref.A.mean(),
                     "max |dS11| dB": np.abs(df.S11_dB - ref.S11_dB).max(),
                     "max |dS21| dB": np.abs(df.S21_dB - ref.S21_dB).max()})
    summary = pd.DataFrame(rows).set_index("compared")
    with pd.ExcelWriter(f"{stem}_compare.xlsx") as xl:
        pd.DataFrame(per_freq).to_excel(xl, sheet_name="per_frequency", index=False)
        summary.to_excel(xl, sheet_name="summary")

    styles = ["-", "--", ":", "-."]
    markers = ["o", "s", "^", "d"]
    fig, axes = plt.subplots(2, 3, figsize=(17, 8.5))
    for k, (lab, S, df) in enumerate(data):
        st, mk = styles[k % 4], markers[k % 4]
        kw = dict(ls=st, marker=mk, ms=3.5, markevery=max(1, len(fg) // 11), label=lab)
        axes[0, 0].plot(fg, df.S11_dB, color="tab:blue", **kw)
        axes[0, 1].plot(fg, df.S21_dB, color="tab:orange", **kw)
        axes[0, 2].plot(fg, df.R, color="tab:blue", **kw)
        axes[0, 2].plot(fg, df["T"], color="tab:orange", **kw)
        axes[1, 0].plot(fg, df.A, color="tab:green", **kw)
        if k:
            axes[1, 1].semilogy(fg, np.abs(S[:, 0, 0] - S_ref[:, 0, 0]), color=f"C{k}", ls=st, label=f"|dS11| {lab}")
            axes[1, 1].semilogy(fg, np.abs(S[:, 1, 0] - S_ref[:, 1, 0]), color=f"C{k}", ls=":", label=f"|dS21| {lab}")
            axes[1, 2].plot(fg, df.A - ref.A, color=f"C{k}", ls=st, marker=mk, ms=3.5, label=f"A {lab} − ref")
            axes[1, 2].plot(fg, df.R - ref.R, color=f"C{k}", ls=":", label=f"R {lab} − ref")
    titles = [("|S11| (dB)", "dB"), ("|S21| (dB)", "dB"), ("R (blue) and T (orange), linear", "fraction"),
              ("Absorbance A = 1 − R − T", "fraction"), (f"Complex difference from {labels[0]}", "|ΔS|"),
              (f"Difference from {labels[0]} (linear)", "Δ fraction")]
    for ax, (t, yl) in zip(axes.ravel(), titles):
        ax.set(title=t, ylabel=yl, xlabel="Frequency (GHz)")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7.5)
    axes[1, 2].axhline(0, color="k", lw=0.8)
    fig.suptitle(f"Reference: {labels[0]}")
    fig.tight_layout()
    fig.savefig(f"{stem}_compare.png", dpi=140)

    pd.set_option("display.width", 200)
    print(summary.to_string(float_format=lambda v: f"{v:.2e}"))
    print(f"\noutputs: {stem}_compare.png\n         {stem}_compare.xlsx")


if __name__ == "__main__":
    main()
