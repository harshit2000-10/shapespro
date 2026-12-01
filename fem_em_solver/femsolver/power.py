"""Linear power balance from 2-port S-parameters (same definitions as ../absorption_analysis.py).

For a wave incident on port 1:
    R = |S11|^2                 reflectance (reflected power fraction)
    T = |S21|^2                 transmittance
    A = 1 - R - T               absorbance
    A_eff = A / (1 - R)         share of the power that entered the sample and was absorbed
    SE_T = -20 log10|S21|       total shielding effectiveness (dB) = SE_R + SE_A
    SE_R = -10 log10(1 - R)     reflection part
    SE_A = SE_T - SE_R          absorption part
The same quantities for incidence on port 2 use S22 and S12.
"""
import numpy as np


def power_table(freqs, S, eps_eff=None, ports=2):
    """pandas DataFrame, one row per frequency, from (n, 2, 2) S-matrices.
    ports=1 (metal-backed one-port): S11 only, T = 0, A = 1 - R, return loss RL = -20 log10 |S11|."""
    import pandas as pd

    df = pd.DataFrame({"freq_hz": freqs, "freq_ghz": np.asarray(freqs) / 1e9})
    if ports == 1:
        s11 = S[:, 0, 0]
        df["S11_mag"] = np.abs(s11)
        df["S11_dB"] = 20 * np.log10(np.abs(s11))
        df["S11_phase_deg"] = np.degrees(np.angle(s11))
        df["RL_dB"] = -df["S11_dB"]
        df["R"] = df["S11_mag"] ** 2
        df["T"] = 0.0
        df["A"] = 1 - df["R"]
        df["A_eff"] = df["A"]
        if eps_eff is not None:
            df["eps_eff_real"] = np.real(eps_eff)
            df["eps_eff_loss"] = -np.imag(eps_eff)
        return df
    names = {"S11": S[:, 0, 0], "S21": S[:, 1, 0], "S12": S[:, 0, 1], "S22": S[:, 1, 1]}
    for name, s in names.items():
        df[f"{name}_mag"] = np.abs(s)                       # linear magnitude
        df[f"{name}_dB"] = 20 * np.log10(np.abs(s))
        df[f"{name}_phase_deg"] = np.degrees(np.angle(s))
    for port, (refl, trans) in {"": ("S11", "S21"), "_port2": ("S22", "S12")}.items():
        R, T = df[f"{refl}_mag"] ** 2, df[f"{trans}_mag"] ** 2
        df[f"R{port}"] = R
        df[f"T{port}"] = T
        df[f"A{port}"] = 1 - R - T
        df[f"A_eff{port}"] = (1 - R - T) / (1 - R)
        if not port:
            df["SE_T_dB"] = -df["S21_dB"]
            df["SE_R_dB"] = -10 * np.log10(1 - R)
            df["SE_A_dB"] = df["SE_T_dB"] - df["SE_R_dB"]
    if eps_eff is not None:
        df["eps_eff_real"] = np.real(eps_eff)
        df["eps_eff_loss"] = -np.imag(eps_eff)
    return df


SUMMARY_COLUMNS = ["S11_mag", "S21_mag", "S11_dB", "S21_dB", "R", "T", "A", "A_eff",
                   "SE_R_dB", "SE_A_dB", "SE_T_dB"]


def summarise(df):
    """mean / median / min / max and where the extremes occur, per quantity."""
    cols = [c for c in SUMMARY_COLUMNS + ["eps_eff_real", "eps_eff_loss"] if c in df]
    stats = df[cols].agg(["mean", "median", "min", "max"]).T
    stats["f_at_min_GHz"] = [df.freq_ghz[df[c].idxmin()] for c in cols]
    stats["f_at_max_GHz"] = [df.freq_ghz[df[c].idxmax()] for c in cols]
    return stats


def write_results(path_stem, df):
    """Write <stem>_RTA.xlsx (sheets per_frequency, summary) and <stem>_RTA.csv. Returns the paths."""
    import pandas as pd

    xlsx, csv = f"{path_stem}_RTA.xlsx", f"{path_stem}_RTA.csv"
    with pd.ExcelWriter(xlsx) as xl:
        df.to_excel(xl, sheet_name="per_frequency", index=False)
        summarise(df).to_excel(xl, sheet_name="summary")
    df.to_csv(csv, index=False)
    return xlsx, csv


def plot_power(path, df, title=""):
    """Linear-scale figure: R/T/A, absorption detail, and |S| magnitudes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = df.freq_ghz
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    ax = axes[0]
    ax.plot(f, df.R, "o-", ms=3.5, color="tab:blue", label="Reflectance R = |S11|²")
    ax.plot(f, df["T"], "s-", ms=3.5, color="tab:orange", label="Transmittance T = |S21|²")
    ax.plot(f, df.A, "^-", ms=3.5, color="tab:green", label="Absorbance A = 1 − R − T")
    ax.set(ylim=(0, 1), ylabel="fraction of incident power", title="Power balance (linear)")
    for x, y, c in [(f.iloc[-1], df.R.iloc[-1], "tab:blue"), (f.iloc[-1], df["T"].iloc[-1], "tab:orange"),
                    (f.iloc[-1], df.A.iloc[-1], "tab:green")]:
        ax.annotate(f"{y:.3f}", (x, y), xytext=(4, 0), textcoords="offset points", va="center", color=c, fontsize=8)

    ax = axes[1]
    ax.plot(f, df.A, "^-", ms=3.5, color="tab:green", label="A (port 1 incidence)")
    ax.plot(f, df.A_port2, "--", color="tab:green", alpha=0.6, label="A (port 2 incidence)")
    ax.plot(f, df.A_eff, "d-", ms=3.5, color="tab:purple", label="A_eff = A / (1 − R)")
    ax.set(ylabel="fraction", title="Absorption (zoomed)")
    ax.set_ylim(0, max(df.A_eff.max(), df.A.max()) * 1.25)

    ax = axes[2]
    ax.plot(f, df.S11_mag, "o-", ms=3.5, color="tab:blue", label="|S11|")
    ax.plot(f, df.S22_mag, "--", color="tab:blue", alpha=0.6, label="|S22|")
    ax.plot(f, df.S21_mag, "s-", ms=3.5, color="tab:orange", label="|S21|")
    ax.set(ylim=(0, 1), ylabel="linear magnitude", title="S-parameter magnitudes (linear)")
    span = f.max() - f.min()
    axes[0].set_xlim(f.min() - 0.02 * span, f.max() + 0.1 * span)     # room for end labels
    for ax in axes:
        ax.set_xlabel("Frequency (GHz)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
