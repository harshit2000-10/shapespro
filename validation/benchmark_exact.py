"""Exact-solution benchmark of ShapeSpro.

Every case below has a closed-form answer, so the error of the solver is measured, not argued:

  A  Dielectric / lossy slabs filling WR-90: FEM S11, S21, S12, S22 against the exact layered-guide (ABCD) solution.
  B  The same runs: effective permittivity (NRW) against the material's true epsilon.
  C  Reflection loss of a metal-backed slab: RL from the eps the software extracted (the transmission-line model the
     Results page uses) against the exact RL of the true material.
  D  Plane wave on a metal-backed homogeneous slab (periodic unit cell, Floquet): FEM reflection, TE and TM at
     0, 30 and 45 degrees, against the exact result.

Output: validation/benchmark_exact_<date>.json, .csv, a figure (PNG) and a one-page summary (Markdown) in
validation/benchmark_exact/.  Use --quick to skip case D.

Run:  python validation/benchmark_exact.py [--quick]      (set SHAPESPRO_HOME to an empty folder)
"""
import csv
import datetime
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "fem_em_solver"))
os.environ.setdefault("SHAPESPRO_HOME", os.path.join(os.environ.get("TEMP", HERE), "shapespro_bench_home"))
from shapespro import paths  # noqa: E402,F401
from femsolver import layered_sparams  # noqa: E402
from femsolver.rcs import metal_backed_reflection  # noqa: E402
from femsolver.study import Material, Part, StudySettings, run_study  # noqa: E402

A_WR90 = 22.86e-3
QUICK = "--quick" in sys.argv
OUT = os.path.join(HERE, "benchmark_exact")
os.makedirs(OUT, exist_ok=True)


def box(x_mm, y_mm, z_mm):
    import trimesh
    return np.asarray(trimesh.creation.box(bounds=[[0, 0, 0], [x_mm, y_mm, z_mm]]).triangles) * 1e-3


def rl_db(freqs, eps, d, mu=1.0):
    """RL (dB) of a slab on metal at normal incidence (the closed form of the Results page)."""
    return 20 * np.log10(np.abs(metal_backed_reflection(freqs, eps, d, [0.0])[:, 0]))


rows, figs = [], {}


def record(case, name, metric, value, limit, unit="", note=""):
    ok = bool(value <= limit)
    rows.append(dict(case=case, name=name, metric=metric, value=float(value), limit=float(limit), unit=unit, ok=ok, note=note))
    print(f"{'PASS' if ok else 'FAIL'}  {case:2s} {name:34s} {metric:28s} {value:10.5f} {unit:3s} (limit {limit:g})", flush=True)


# ------------------------------------------------------------------------------------------------ A, B, C
SLABS = [("PTFE-like  e=2.1", 2.1, 4e-3), ("PLA  e=2.7-0.03j", 2.7 - 0.03j, 4e-3), ("lossy  e=6-1.5j", 6 - 1.5j, 4e-3),
         ("carbon PLA  e=8-4j", 8 - 4j, 3e-3), ("high-e  e=12-0.5j", 12 - 0.5j, 4e-3)]
for name, eps, t in SLABS:
    t0 = time.time()
    part = Part([(box(10, 10, t * 1e3), Material("slab", eps))], placement="object", fit="fill")
    r = run_study([part], StudySettings(n_freq=11, check_metal_backed=False, field_maps=False, rcs_angle_points=21))
    f, S = r["freqs"], r["S"]
    s11, s21 = layered_sparams(f, A_WR90, [(t, eps, 1)])
    dS = max(np.abs(S[:, 0, 0] - s11).max(), np.abs(S[:, 1, 0] - s21).max(), np.abs(S[:, 1, 1] - s11).max(), np.abs(S[:, 0, 1] - s21).max())
    bar = (r.get("uncertainty") or {}).get("S11")
    record("A", name, "max |dS| (all four S)", dS, 0.01, "", f"{r['unknowns']:,} unknowns, {time.time() - t0:.0f} s"
           + (f", mesh bar {bar:.4f}" if bar else ""))
    e_fem = np.asarray(r["eps1"], complex)
    err = np.abs(e_fem - eps) / abs(eps)
    record("B", name, "eps_eff error (max, %)", 100 * err.max(), 1.0, "%")
    rl_true = rl_db(f, eps, t)
    rl_fem = rl_db(f, e_fem, t)
    dr = np.abs(rl_fem - rl_true)
    # RL near a deep null is hypersensitive in dB; judge it on the reflection coefficient and report dB where RL > -30
    g_true, g_fem = 10 ** (rl_true / 20), 10 ** (rl_fem / 20)
    record("C", name, "RL: max |dGamma|", np.abs(g_fem - g_true).max(), 0.01, "",
           f"RLmin exact {rl_true.min():.2f} dB, from FEM eps {rl_fem.min():.2f} dB")
    figs[name] = dict(f=f, s11=np.abs(S[:, 0, 0]), s11x=np.abs(s11), s21=np.abs(S[:, 1, 0]), s21x=np.abs(s21),
                      rl_fem=rl_fem, rl_x=rl_true)

# ------------------------------------------------------------------------------------------------ D
planewave = None
if not QUICK:
    from femsolver.floquet import floquet_study
    import trimesh
    for name, eps, c_mm in [("slab e=6-1.5j, 4 mm on metal", 6 - 1.5j, 4.0)]:
        c = c_mm * 1e-3
        solid = np.asarray(trimesh.creation.box(bounds=[[0, 0, 0], [c, c, c]]).triangles)
        marker = np.array([[[0, 0, 0], [c, 0, 0], [0, c, 0]], [[0, 0, c], [c, c, c], [0, c, c]]])
        part = Part([(solid, Material("slab", eps)), (marker, Material("Air", 1.0))], placement="periodic", cells_thick=1)
        t0 = time.time()
        ang = (0, 30, 45)
        res = floquet_study([part], StudySettings(f_min_ghz=8.2, f_max_ghz=12.4, n_freq=5, field_maps=False, threads=2),
                            angles_deg=ang, backing="metal")
        f = res["freqs"]
        worst = 0.0
        for ia, th in enumerate(ang):
            for ip, pol in enumerate(("TE", "TM")):
                ex = np.abs(metal_backed_reflection(f, eps, c, [th], pol)[:, 0])
                fem = np.sqrt(np.clip(res["R"][ia, :, ip], 0, None))
                d = np.abs(fem - ex).max()
                worst = max(worst, d)
                record("D", f"{name} {pol} {th} deg", "max |d|r||", d, 0.01, "")
        print(f"      D took {time.time() - t0:.0f} s, {res['unknowns']:,} unknowns")
        planewave = dict(f=f, ang=ang)

# ------------------------------------------------------------------------------------------------ outputs
stamp = datetime.date.today().strftime("%Y%m%d")
with open(os.path.join(OUT, f"benchmark_exact_{stamp}.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
json.dump(rows, open(os.path.join(OUT, f"benchmark_exact_{stamp}.json"), "w", encoding="utf-8"), indent=1)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    for name, d in figs.items():
        l, = ax[0].plot(d["f"] / 1e9, d["s11x"], "-", lw=1.2, label=name)
        ax[0].plot(d["f"] / 1e9, d["s11"], "o", ms=3.5, color=l.get_color(), mfc="none")
        ax[1].plot(d["f"] / 1e9, d["s21x"], "-", lw=1.2, color=l.get_color())
        ax[1].plot(d["f"] / 1e9, d["s21"], "o", ms=3.5, color=l.get_color(), mfc="none")
        ax[2].plot(d["f"] / 1e9, d["rl_x"], "-", lw=1.2, color=l.get_color())
        ax[2].plot(d["f"] / 1e9, d["rl_fem"], "o", ms=3.5, color=l.get_color(), mfc="none")
    for a, t, y in zip(ax, ("|S11|", "|S21|", "RL on metal (dB)"), ("|S$_{11}$|", "|S$_{21}$|", "RL (dB)")):
        a.set_xlabel("Frequency (GHz)"); a.set_ylabel(y); a.set_title(t, fontsize=10); a.grid(alpha=.3)
    ax[2].set_ylim(-60, 2)
    ax[0].legend(fontsize=7)
    fig.suptitle("ShapeSpro (circles) against the exact solution (lines): slabs in WR-90", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"benchmark_exact_{stamp}.png"), dpi=200)
except Exception as e:
    print("figure skipped:", e)

n_ok = sum(r["ok"] for r in rows)
md = [f"# ShapeSpro exact-solution benchmark ({stamp})", "",
      f"{n_ok} of {len(rows)} checks within their limits.", "",
      "| Case | Material / setup | Metric | Value | Limit | Note |", "|---|---|---|---|---|---|"]
for r in rows:
    md.append(f"| {r['case']} | {r['name']} | {r['metric']} | {r['value']:.5f}{r['unit']} | {r['limit']:g} | {'PASS' if r['ok'] else 'FAIL'}; {r['note']} |")
open(os.path.join(OUT, f"benchmark_exact_{stamp}.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print(f"\n{n_ok}/{len(rows)} checks pass. Files in {OUT}")
sys.exit(0 if n_ok == len(rows) else 1)
