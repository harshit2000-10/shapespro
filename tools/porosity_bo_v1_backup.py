"""Porosity -> S-parameters with Bayesian optimisation on the ShapeSpro FEM (sheet resistance fixed).

Examples
  python tools/porosity_bo.py --family gyroid --phi 0.5 0.9 --rs 200 --method bo --budget 15
  python tools/porosity_bo.py --equation "sin(X)*cos(Y)+sin(Y)*cos(Z)+sin(Z)*cos(X)" --phi 0.6 0.95 \
         --cell 4 8 --f 8.2 12.4 --ports 1 --goal eab --method bo --budget 25
  python tools/porosity_bo.py ... --method grid      (same budget, for comparison: grid | random | nm | bo)
A range given as two numbers is optimised; one number is fixed. Results (CSV, S-parameters, plots,
best.json, best-cell STL) go to --out; rerunning with the same --out resumes from the saved runs.
"""
import argparse
import ast
import csv
import json
import os
import sys
import time

import numpy as np
from scipy.linalg import cho_solve
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "fem_em_solver"))
sys.path.insert(0, os.path.join(HERE, ".."))
from femsolver import tpms                                             # noqa: E402
from femsolver.absorber import band_metrics                            # noqa: E402
from femsolver.study import Material, Part, StudySettings, run_study   # noqa: E402

# ------------------------------------------------------------------ custom TPMS equation ----
_OK_FUNCS = {"sin": np.sin, "cos": np.cos, "tan": np.tan, "exp": np.exp, "sqrt": np.sqrt, "abs": np.abs}


def register_equation(expr):
    """Add a user equation F(X, Y, Z) (radians, period 2*pi) to tpms.SURFACES as 'custom'."""
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in {"X", "Y", "Z", "pi", *_OK_FUNCS}:
            raise ValueError(f"unknown name {node.id!r} (use X, Y, Z, pi, sin, cos, tan, exp, sqrt, abs)")
        if isinstance(node, (ast.Attribute, ast.Subscript, ast.Lambda)):
            raise ValueError("only arithmetic and sin/cos/tan/exp/sqrt/abs are allowed")
    code = compile(tree, "<tpms>", "eval")

    def surface(x, y, z):
        return eval(code, {"__builtins__": {}}, {"X": x, "Y": y, "Z": z, "pi": np.pi, **_OK_FUNCS})
    t = np.linspace(-np.pi, np.pi, 9)                                  # periodicity check on opposite faces
    a, b = np.meshgrid(t, t, indexing="ij")
    for face in ((-np.pi, a, b), (a, -np.pi, b), (a, b, -np.pi)):
        other = tuple(np.pi if np.isscalar(v) else v for v in face)
        if not np.allclose(surface(*face), surface(*other), atol=1e-9):
            raise ValueError("the equation is not 2*pi-periodic in X, Y and Z")
    tpms.SURFACES["custom"] = surface
    return "custom"


# ------------------------------------------------------------------ one FEM evaluation ----

def build_parts(a, phi, cell_mm):
    kind = "sheet" if a.kind == "sheet" else "upper"
    offset = tpms.offset_for_porosity(a.family, phi, kind)
    cell = np.full(3, cell_mm * 1e-3)
    tri = tpms.triangles(a.family, cell, offset, n=a.res, kind=kind)
    mat = Material("solid", complex(a.eps[0], -abs(a.eps[1])), coating_ohm=a.rs)
    return [Part(bodies=[(tri, mat)], placement="periodic", cells_thick=a.cells)], tri, offset


def score(a, f_ghz, S):
    s11, s21 = S[:, 0, 0], S[:, 1, 0]
    A = 1 - np.abs(s11) ** 2 - np.abs(s21) ** 2
    rl = 20 * np.log10(np.maximum(np.abs(s11), 1e-12))
    if a.goal == "mean_abs":
        return float(A.mean()), A, rl
    if a.goal == "eab":                                    # bandwidth where absorption >= 1 - 10^(target/10)
        ok_rl = 10 * np.log10(np.maximum(1 - A, 1e-12)) if a.ports == 2 else rl
        return band_metrics(f_ghz, ok_rl, a.target)["bandwidth_ghz"], A, rl
    i = int(np.argmin(np.abs(f_ghz - a.f0)))               # "rl_at": deepest RL at f0
    return float(-rl[i]), A, rl


def evaluate(a, x, adaptive=None):
    phi, cell = x["phi"], x.get("cell_mm", a.cell[0])
    parts, tri, offset = build_parts(a, phi, cell)
    s = StudySettings(f_min_ghz=a.f[0], f_max_ghz=a.f[1], n_freq=a.nf, ports=a.ports, cells_thick=a.cells,
                      order=a.order, elements_per_cell=a.epc, adaptive=a.adaptive if adaptive is None else adaptive,
                      field_maps=False, check_metal_backed=False)
    t0 = time.time()
    r = run_study(parts, s)
    f_ghz = s.freqs / 1e9
    sc, A, rl = score(a, f_ghz, r["S"])
    return {"phi": phi, "cell_mm": cell, "offset": offset, "score": sc, "seconds": time.time() - t0,
            "f_ghz": f_ghz, "S": r["S"], "A": A, "rl": rl, "tri": tri}


# ------------------------------------------------------------------ Gaussian process + EI ----

def matern52(X1, X2, ell):
    d = np.sqrt(((X1[:, None, :] - X2[None, :, :]) ** 2).sum(-1)) / ell
    return (1 + np.sqrt(5) * d + 5 * d ** 2 / 3) * np.exp(-np.sqrt(5) * d)


class GP:
    def fit(self, X, y):
        self.X, self.m0, self.sd = X, y.mean(), (y.std() or 1.0)
        yn = (y - self.m0) / self.sd
        best = None
        for ell in np.geomspace(0.03, 3, 25):              # type-II ML over length scale and noise
            for noise in (1e-6, 1e-4, 1e-2):
                K = matern52(X, X, ell) + noise * np.eye(len(X))
                try:
                    L = np.linalg.cholesky(K)
                except np.linalg.LinAlgError:
                    continue
                alpha = cho_solve((L, True), yn)
                nll = 0.5 * yn @ alpha + np.log(np.diag(L)).sum()
                if best is None or nll < best[0]:
                    best = (nll, ell, L, alpha)
        _, self.ell, self.L, self.alpha = best
        return self

    def predict(self, Xs):
        Ks = matern52(Xs, self.X, self.ell)
        mean = Ks @ self.alpha
        v = cho_solve((self.L, True), Ks.T)
        var = np.clip(1 - np.einsum("ij,ji->i", Ks, v), 1e-12, None)
        return self.m0 + self.sd * mean, self.sd * np.sqrt(var)


def expected_improvement(m, s, best, xi=0.01):
    z = (m - best - xi) / s
    return (m - best - xi) * norm.cdf(z) + s * norm.pdf(z)


# ------------------------------------------------------------------ the optimisation loop ----

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", default="gyroid", help=f"one of {sorted(tpms.SURFACES)}")
    p.add_argument("--equation", help="own TPMS equation in X, Y, Z (overrides --family)")
    p.add_argument("--kind", default="sheet", choices=["sheet", "network"])
    p.add_argument("--phi", type=float, nargs="+", default=[0.5, 0.9], help="porosity: min max (or one fixed value)")
    p.add_argument("--cell", type=float, nargs="+", default=[5.0], help="cell size mm: one value, or min max to optimise")
    p.add_argument("--cells", type=int, default=2, help="cells through the thickness")
    p.add_argument("--rs", type=float, default=0.0, help="fixed coating sheet resistance (ohm/sq), 0 = none")
    p.add_argument("--eps", type=float, nargs=2, default=[2.7, 0.03], help="solid eps' eps''")
    p.add_argument("--f", type=float, nargs=2, default=[8.2, 12.4], help="band GHz")
    p.add_argument("--nf", type=int, default=21)
    p.add_argument("--ports", type=int, default=2, choices=[1, 2], help="2 = two-port WR-90, 1 = on a metal short")
    p.add_argument("--goal", default="mean_abs", choices=["mean_abs", "eab", "rl_at"])
    p.add_argument("--target", type=float, default=-10.0, help="eab: RL threshold dB")
    p.add_argument("--f0", type=float, default=10.0, help="rl_at: frequency GHz")
    p.add_argument("--method", default="bo", choices=["bo", "grid", "random", "nm"])
    p.add_argument("--budget", type=int, default=15, help="number of FEM runs")
    p.add_argument("--init", type=int, default=5, help="bo: initial Latin-hypercube runs")
    p.add_argument("--order", type=int, default=2)
    p.add_argument("--epc", type=float, default=6, help="elements per cell (search mesh)")
    p.add_argument("--adaptive", action="store_true", help="adaptive mesh during the search (slower)")
    p.add_argument("--final-check", action="store_true", help="rerun the best design with adaptive refinement")
    p.add_argument("--res", type=int, default=48, help="surface resolution per cell")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="porosity_bo_out")
    a = p.parse_args()
    if a.equation:
        a.family = register_equation(a.equation)
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "spec.json"), "w"), indent=1)

    names, lo, hi = [], [], []
    for name, rng in (("phi", a.phi), ("cell_mm", a.cell)):
        if len(rng) == 2:
            names.append(name); lo.append(rng[0]); hi.append(rng[1])
    if not names:
        raise SystemExit("give at least one range (e.g. --phi 0.5 0.9)")
    lo, hi, d = np.array(lo), np.array(hi), len(names)
    fixed = {"phi": a.phi[0], "cell_mm": a.cell[0]}

    def to_x(u):
        x = dict(fixed)
        x.update({n: float(v) for n, v in zip(names, lo + np.clip(u, 0, 1) * (hi - lo))})
        return x

    # resume: earlier runs in this folder
    hist_csv = os.path.join(a.out, "history.csv")
    runs = []
    if os.path.exists(hist_csv):
        for row in csv.DictReader(open(hist_csv)):
            z = np.load(os.path.join(a.out, f"run_{int(row['run']):03d}.npz"))
            runs.append({**{k: float(row[k]) for k in ("phi", "cell_mm", "offset", "score", "seconds")},
                         "f_ghz": z["f"], "S": z["S"], "A": z["A"], "rl": z["rl"], "method": row["method"]})
        print(f"resumed {len(runs)} runs from {hist_csv}")

    def f(u):
        x = to_x(u)
        for r in runs:                                        # cache
            if all(abs(r[n] - x[n]) < 1e-4 for n in names):
                return r["score"]
        i = len(runs)
        print(f"[{i + 1}/{a.budget}] " + ", ".join(f"{n}={x[n]:.4f}" for n in names), flush=True)
        r = evaluate(a, x)
        r["method"] = a.method
        runs.append(r)
        np.savez(os.path.join(a.out, f"run_{i:03d}.npz"), f=r["f_ghz"], S=r["S"], A=r["A"], rl=r["rl"])
        new = not os.path.exists(hist_csv)
        with open(hist_csv, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["run", "method", "phi", "cell_mm", "offset", "score", "seconds"])
            w.writerow([i, a.method, r["phi"], r["cell_mm"], r["offset"], r["score"], round(r["seconds"], 1)])
        print(f"      score {r['score']:.4f}  ({r['seconds']:.0f} s)", flush=True)
        return r["score"]

    rng = np.random.default_rng(a.seed)
    U = lambda: np.array([[(r[n] - l) / (h - l) for n, l, h in zip(names, lo, hi)] for r in runs])
    if a.method == "grid":
        k = max(2, int(round(a.budget ** (1 / d))))
        for u in np.stack(np.meshgrid(*[np.linspace(0, 1, k)] * d, indexing="ij"), -1).reshape(-1, d):
            f(u)
    elif a.method == "random":
        while len(runs) < a.budget:
            f(rng.random(d))
    elif a.method == "nm":
        from scipy.optimize import minimize, minimize_scalar
        if d == 1:
            minimize_scalar(lambda t: -f(np.array([t])), bounds=(0, 1), method="bounded",
                            options={"maxiter": a.budget, "xatol": 1e-3})
        else:
            minimize(lambda u: -f(np.clip(u, 0, 1)), np.full(d, 0.5), method="Nelder-Mead",
                     options={"maxfev": a.budget, "xatol": 1e-3, "fatol": 1e-4})
    else:                                                     # Bayesian optimisation
        n0 = min(a.init, a.budget)
        lhs = (np.argsort(rng.random((n0, d)), axis=0) + rng.random((n0, d))) / n0
        for u in lhs:
            if len(runs) < n0:
                f(u)
        while len(runs) < a.budget:
            X, y = U(), np.array([r["score"] for r in runs])
            gp = GP().fit(X, y)
            best_u = X[np.argmax(y)]
            cand = np.vstack([rng.random((4000, d)), np.clip(best_u + 0.05 * rng.standard_normal((1000, d)), 0, 1)])
            cand = cand[np.min(np.linalg.norm(cand[:, None] - X[None], axis=-1), axis=1) > 1e-3]
            m, s = gp.predict(cand)
            ei = expected_improvement(m, s, y.max())
            if ei.max() < 1e-6 * (abs(y.max()) + 1e-9):
                print("expected improvement negligible: stopping early")
                break
            f(cand[np.argmax(ei)])

    best = max(runs, key=lambda r: r["score"])
    out = {k: best[k] for k in ("phi", "cell_mm", "offset", "score")}
    out.update(goal=a.goal, rs_ohm=a.rs, runs=len(runs), method=a.method)
    if a.final_check:
        fin = evaluate(a, {"phi": best["phi"], "cell_mm": best["cell_mm"]}, adaptive=True)
        out["score_adaptive"] = fin["score"]
        out["mesh_change"] = fin["score"] - best["score"]
    json.dump(out, open(os.path.join(a.out, "best.json"), "w"), indent=1)
    print("BEST:", json.dumps(out, indent=1))

    # STL of the best cell (mm)
    try:
        import trimesh
        _, tri, _ = build_parts(a, best["phi"], best["cell_mm"])
        v = tri.reshape(-1, 3) * 1e3
        trimesh.Trimesh(v, np.arange(len(v)).reshape(-1, 3), process=True).export(os.path.join(a.out, "best_cell.stl"))
    except Exception as e:                                    # noqa: BLE001
        print("STL export skipped:", e)
    plots(a, runs, names, lo, hi)


# ------------------------------------------------------------------ plots ----

def plots(a, runs, names, lo, hi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    phis = np.array([r["phi"] for r in runs])
    cmap = plt.get_cmap("viridis")
    norm_c = plt.Normalize(phis.min(), phis.max() if phis.max() > phis.min() else phis.min() + 1e-6)
    fig, ax = plt.subplots(1, 3 if a.ports == 2 else 2, figsize=(15 if a.ports == 2 else 10, 4.2),
                           layout="constrained")
    for r in sorted(runs, key=lambda r: r["phi"]):
        c = cmap(norm_c(r["phi"]))
        ax[0].plot(r["f_ghz"], 20 * np.log10(np.abs(r["S"][:, 0, 0]) + 1e-12), color=c)
        if a.ports == 2:
            ax[1].plot(r["f_ghz"], 20 * np.log10(np.abs(r["S"][:, 1, 0]) + 1e-12), color=c)
        ax[-1].plot(r["f_ghz"], r["A"], color=c)
    ax[0].set_ylabel("|S11| (dB)")
    if a.ports == 2:
        ax[1].set_ylabel("|S21| (dB)")
    ax[-1].set_ylabel("Absorption")
    for x in ax:
        x.set_xlabel("Frequency (GHz)")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm_c, cmap=cmap), ax=ax, label="Porosity")
    fig.savefig(os.path.join(a.out, "S_vs_porosity.png"), dpi=200, bbox_inches="tight")

    # score vs porosity (+ GP mean and 95 % band when porosity is the only variable)
    fig, ax = plt.subplots(figsize=(6, 4))
    sc = np.array([r["score"] for r in runs])
    ax.scatter(phis, sc, c="k", zorder=3, label="FEM runs")
    if names == ["phi"] and len(runs) >= 3:
        gp = GP().fit((phis[:, None] - lo[0]) / (hi[0] - lo[0]), sc)
        t = np.linspace(0, 1, 300)[:, None]
        m, s = gp.predict(t)
        x = lo[0] + t[:, 0] * (hi[0] - lo[0])
        ax.plot(x, m, label="GP mean")
        ax.fill_between(x, m - 2 * s, m + 2 * s, alpha=0.25, label="95 % band")
    ax.set_xlabel("Porosity")
    ax.set_ylabel(a.goal)
    ax.legend()
    fig.savefig(os.path.join(a.out, "score_vs_porosity.png"), dpi=200, bbox_inches="tight")

    # convergence: best score so far vs number of FEM runs
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(np.arange(1, len(sc) + 1), np.maximum.accumulate(sc), marker="o")
    ax.set_xlabel("FEM runs")
    ax.set_ylabel(f"best {a.goal}")
    ax.set_title(a.method)
    fig.savefig(os.path.join(a.out, "convergence.png"), dpi=200, bbox_inches="tight")

    # |S11| and absorption maps over porosity x frequency (runs sorted by porosity)
    if len(runs) >= 3:
        order = np.argsort(phis)
        f_ghz = runs[0]["f_ghz"]
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for k, (data, lab) in enumerate(((np.array([20 * np.log10(np.abs(runs[i]["S"][:, 0, 0]) + 1e-12) for i in order]), "|S11| (dB)"),
                                         (np.array([runs[i]["A"] for i in order]), "Absorption"))):
            im = ax[k].pcolormesh(f_ghz, phis[order], data, shading="gouraud", cmap="viridis")
            ax[k].set_xlabel("Frequency (GHz)")
            ax[k].set_ylabel("Porosity")
            fig.colorbar(im, ax=ax[k], label=lab)
        fig.savefig(os.path.join(a.out, "maps_porosity_frequency.png"), dpi=200, bbox_inches="tight")
    print("plots written to", a.out)


if __name__ == "__main__":
    main()
