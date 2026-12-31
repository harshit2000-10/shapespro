"""Compare the finished runs: summary.csv, spectra.csv, summary.md and hfss_vs_shapespro.png in results/.

Slabs are compared with the exact solution as well. The same extraction (ShapeSpro's NRW + iterative fit) turns both
codes' S11, S21 into an effective permittivity, so a difference in eps comes from the fields, not from the extraction.
"""
import csv
import json
import os
import sys

import numpy as np

from cases import A, CASES, TEXT
from geometry import HERE, ROOT

sys.path.insert(0, os.path.join(ROOT, "fem_em_solver"))
from femsolver import layered_sparams  # noqa: E402
from femsolver.nrw import extract  # noqa: E402
from femsolver.waveguide import shorted_layer_reflection  # noqa: E402

OUT = os.path.join(HERE, "results_server_fine" if "--fine" in sys.argv else "results")
MODEL = {"layer": "homogenized layer", "cell": "unit cell, full wave", "whole": "whole lattice, full wave"}


def load(name, fn):
    p = os.path.join(HERE, "runs", name, fn)
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    for k in ("S11", "S21"):
        d[k] = None if d[k] is None else np.array(d[k]["re"]) + 1j * np.array(d[k]["im"])
    d["f"] = np.array(d["freq_ghz"])
    return d


def exact(c, f):
    if c["kind"] != "slab":
        return None
    f, a, t = f * 1e9, A * 1e-3, c["t"] * 1e-3
    if c["ports"] == 1:
        return dict(S11=shorted_layer_reflection(f, a, c["eps"], t), S21=None)
    s11, s21 = layered_sparams(f, a, [(t, c["eps"], 1)])
    return dict(S11=s11, S21=s21)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, spectra, plots = [], [], []
    for name, c in CASES.items():
        h = load(name, "hfss.json")
        # default-setting runs; with --fine a fine (server) run is used where there is one
        runs = {m: ("--fine" in sys.argv and load(name, f"shapespro_{m}_fine.json")) or load(name, f"shapespro_{m}.json") for m in MODEL}
        if h is None or not any(runs.values()):
            continue
        ex = exact(c, h["f"])
        plots.append((name, h, runs, ex))
        for m, s in runs.items():
            if s is None:
                continue
            at = [int(np.argmin(np.abs(s["f"] - x))) for x in h["f"]]
            assert np.allclose(s["f"][at], h["f"], atol=1e-6), "the two runs have different frequencies"
            for k in ("S11", "S21"):
                if h[k] is None or s[k] is None:
                    continue
                p, q = s[k][at], h[k]
                e = np.abs(p - q)
                row = dict(case=name, sample=TEXT[name], shapespro_model=MODEL[m] if c["kind"] == "tpms" else "solid slab", settings="fine" if s.get("fine") else "default", parameter=k, points=len(q),
                           median_dS=np.median(e), max_dS=e.max(), max_d_mag=np.abs(np.abs(p) - np.abs(q)).max(),
                           max_d_dB=np.abs(20 * np.log10(np.abs(p) / np.abs(q))).max(), max_d_phase_deg=np.abs(np.degrees(np.angle(p / q))).max(),
                           shapespro_vs_exact=np.abs(p - ex[k]).max() if ex else None, hfss_vs_exact=np.abs(q - ex[k]).max() if ex else None,
                           shapespro_mesh_bar=s.get("mesh_bar_" + k), d_eps_percent=None)
                if k == "S11" and h["S21"] is not None and len(q) > 2:
                    kw = dict(d=c["t"] * 1e-3, inv_lc2=1 / (2 * A * 1e-3) ** 2)
                    e1, e2 = (extract(h["f"] * 1e9, u, v, **kw)[0] for u, v in ((p, s["S21"][at]), (q, h["S21"])))
                    row["d_eps_percent"] = 100 * np.max(np.abs(e1 - e2) / np.abs(e2))
                    row["eps_shapespro"], row["eps_hfss"] = (f"{v.mean().real:.3f} - {-v.mean().imag:.4f}j" for v in (e1, e2))
                rows.append(row)
                spectra += [dict(case=name, shapespro_model=m, settings="fine" if s.get("fine") else "default", parameter=k, f_ghz=x, shapespro_re=a.real, shapespro_im=a.imag, hfss_re=b.real, hfss_im=b.imag)
                            for x, a, b in zip(h["f"], p, q)]
    if not rows:
        print("no case has both an HFSS and a ShapeSpro result yet")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    fmt = lambda v: "" if v is None else f"{v:.4g}" if isinstance(v, (float, np.floating)) else v
    for fn, data, ks in (("summary.csv", rows, keys), ("spectra.csv", spectra, list(spectra[0]))):
        with open(os.path.join(OUT, fn), "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, ks)
            w.writeheader()
            w.writerows([{k: fmt(r.get(k)) if fn == "summary.csv" else r[k] for k in ks} for r in data])
    md = ["# ShapeSpro against HFSS", "", "WR-90, 8.2-12.4 GHz, reference planes on the sample faces. dS = complex S (ShapeSpro) - S (HFSS).", "",
          "| Sample | ShapeSpro model | Settings | | median abs dS | max abs dS | max dB | max phase (deg) | max eps diff (%) | ShapeSpro - exact | HFSS - exact |", "|" + "---|" * 11]
    for r in rows:
        md.append("| " + " | ".join(str(fmt(r.get(k))) for k in ("sample", "shapespro_model", "settings", "parameter", "median_dS", "max_dS", "max_d_dB", "max_d_phase_deg", "d_eps_percent", "shapespro_vs_exact", "hfss_vs_exact")) + " |")
    open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md[4:]))
    figure(plots)


def figure(plots):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "Arial", "font.size": 8})
    nc = min(3, len(plots))
    nr = -(-len(plots) // nc)
    fig, ax = plt.subplots(nr, nc, figsize=(2.45 * nc + 0.3, 2.1 * nr + 0.45), squeeze=False)
    col = {"S11": "#2a78d6", "S21": "#eb6834"}
    for a, (name, h, runs, ex) in zip(ax.flat, plots):
        for k, c in col.items():
            if h[k] is None:
                continue
            for m, ls in (("layer", "-"), ("cell", "--"), ("whole", ":")):
                if runs[m] is not None:
                    a.plot(runs[m]["f"], np.abs(runs[m][k]), ls, color=c, lw=1.4)
            a.plot(h["f"], np.abs(h[k]), "o", ms=4, mfc="white", mec=c, mew=1.1)
        a.set_title(TEXT[name], fontsize=7.5, loc="left")
        a.set(ylim=(0, 1.02), xlim=(8, 12.6), xlabel="Frequency (GHz)", ylabel="|S|")
        a.grid(color="#e4e4e2", lw=0.5)
        a.spines[["top", "right"]].set_visible(False)
    for a in ax.flat[len(plots):]:
        a.axis("off")
    whole = any(r["whole"] is not None for _, _, r, _ in plots)
    hd = [Line2D([], [], color=c, lw=1.4) for c in col.values()] + [Line2D([], [], color="#555", ls=x) for x in (("-", "--", ":") if whole else ("-", "--"))] + [Line2D([], [], color="#555", marker="o", mfc="white", ls="", ms=4)]
    fig.legend(hd, ["|S11|", "|S21|", "ShapeSpro, layer", "ShapeSpro, unit cell"] + (["ShapeSpro, whole lattice"] if whole else []) + ["HFSS"], loc="upper center", ncol=6 if nc > 2 else 3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.96 if nr > 1 else 0.88))
    fig.savefig(os.path.join(OUT, "hfss_vs_shapespro.png"), dpi=300)


if __name__ == "__main__":
    main()
