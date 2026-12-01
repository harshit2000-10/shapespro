"""Porosity -> S-parameters with Bayesian optimisation on the ShapeSpro FEM (sheet resistance fixed).

Uniform porosity (one value for the whole sample):
  python tools/porosity_bo.py --family gyroid --phi 0.4 0.75 --rs 200 --method bo --budget 15
  python tools/porosity_bo.py --equation "sin(X)*cos(Y)+sin(Y)*cos(Z)+sin(Z)*cos(X)" --phi 0.4 0.75 \
         --cell 4 8 --f 8.2 12.4 --ports 1 --goal eab --method bo --budget 25

Graded porosity c(z) (--grade): the value changes with depth z (z = 0 at the front face, facing the wave)
      v(z) = front + (back - front) * (z / d)^q          d = cells * cell size
  --profile porosity : v is the porosity phi(z)                     (default)
  --profile level    : v is the level c(z) of the TPMS equation, F(X,Y,Z) = c(z):
                       sheet  : solid where |F| <= c(z)   (bigger c = thicker walls = lower porosity)
                       network: solid where  F  >  c(z)
  python tools/porosity_bo.py --grade --front 0.5 0.75 --back 0.3 0.6 --q 0.5 3 --cells 4 --rs 200 --budget 25
  python tools/porosity_bo.py --grade --profile level --front 0.45 0.8 --back 0.8 1.3 --cells 3 --budget 20
  (gyroid sheet: level c 0.45 ~ porosity 0.71, c 0.8 ~ 0.48, c 1.3 ~ 0.12; above porosity ~0.75 runs get slow)

The graded sample is simulated as a stack of layers, one per unit cell, each with the porosity averaged
over its depth (ShapeSpro homogenises each periodic layer from a conforming unit-cell mesh). The STL of
the best design is the continuous c(z) column for printing.

A range given as two numbers is optimised; one number is fixed. Results (CSV, S-parameters, plots,
best.json, STL) go to --out; rerunning with the same --out resumes from the saved runs.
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
from femsolver import gpu, threads, tpms                               # noqa: E402
from femsolver import study as st                                      # noqa: E402
from femsolver.absorber import band_metrics                            # noqa: E402
from femsolver.linsolve import out_of_core                             # noqa: E402
from femsolver.study import Material, Part, StudySettings              # noqa: E402

# ------------------------------------------------------------------ custom TPMS equation ----
_OK_FUNCS = {"sin": np.sin, "cos": np.cos, "tan": np.tan, "exp": np.exp, "sqrt": np.sqrt, "abs": np.abs}


def register_equation(expr):
    """Add a user equation F(X, Y, Z) (radians, period 2*pi) to tpms.SURFACES as 'custom'."""
    expr = expr.replace("^", "**")                                     # allow x^2 for powers
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in {"X", "Y", "Z", "pi", *_OK_FUNCS}:
            raise ValueError(f"unknown name {node.id!r} (use X, Y, Z, pi, sin, cos, tan, exp, sqrt, abs)")
        if isinstance(node, (ast.Attribute, ast.Subscript, ast.Lambda)):
            raise ValueError("only arithmetic and sin/cos/tan/exp/sqrt/abs are allowed")
    code = compile(tree, "<tpms>", "eval")

    def surface(x, y, z):
        return eval(code, {"__builtins__": {}}, {"X": x, "Y": y, "Z": z, "pi": np.pi, **_OK_FUNCS})
    P = np.random.default_rng(1).uniform(-np.pi, np.pi, (3, 200))      # periodicity: F(p + 2 pi e_k) = F(p)
    f0 = np.broadcast_to(surface(*P), P.shape[1])
    if not np.all(np.isfinite(f0)):
        raise ValueError("the equation gives inf/nan (division by zero?)")
    for k, ax in enumerate("XYZ"):
        Q = P.copy()
        Q[k] += 2 * np.pi
        if not np.allclose(f0, surface(*Q), atol=1e-9 * (1 + np.abs(f0).max())):
            raise ValueError(f"the equation is not 2*pi-periodic in {ax} (use whole multiples: cos(2*{ax}) is fine, "
                             f"cos({ax}/2) is not)")
    if np.ptp(f0) < 1e-12:
        raise ValueError("the equation is constant")
    tpms.SURFACES["custom"] = surface
    return "custom"


# ------------------------------------------------------------------ porosity <-> level ----
PHI_MIN, PHI_MAX = 0.02, 0.98                                          # keep every layer a real wall / real gap
_FVALS = {}


def _fvals(family, res=96):
    if family not in _FVALS:
        t = (np.arange(res) + 0.5) / res * 2 * np.pi - np.pi
        _FVALS[family] = np.sort(tpms.SURFACES[family](*np.meshgrid(t, t, t, indexing="ij")).ravel())
    return _FVALS[family]


def porosity_of_level(family, kind, c):
    """Porosity of the solid |F| <= c (sheet) or F > c (network); same sampling as tpms.offset_for_porosity."""
    f = _fvals(family)
    if kind == "sheet":
        return 1 - np.mean(np.abs(f) <= c)
    return 1 - np.mean(f > c)


def tkind(a):
    return "sheet" if a.kind == "sheet" else "upper"


def profile(a, x, z):
    """Graded value at depth fraction z in [0, 1] (0 = front face)."""
    return x["front"] + (x["back"] - x["front"]) * np.power(np.clip(z, 0, 1), x["q"])


def porosity_at(a, x, z):
    v = profile(a, x, z)
    if a.profile == "porosity":
        return np.asarray(v, float)
    return np.array([porosity_of_level(a.family, a.kind, c) for c in np.atleast_1d(v)])


def layer_porosities(a, x):
    """Porosity of each layer (one per cell), averaged over the layer's depth."""
    n = a.cells
    out = []
    for k in range(n):
        z = (k + (np.arange(16) + 0.5) / 16) / n
        out.append(float(np.clip(np.mean(porosity_at(a, x, z)), PHI_MIN, PHI_MAX)))
    return out


# ------------------------------------------------------------------ geometry ----

def material(a):
    return Material("solid", complex(a.eps[0], -abs(a.eps[1])), coating_ohm=a.rs)


def build_parts(a, x):
    """ShapeSpro parts for design x. Returns (parts, layer porosities, layer offsets, first-cell triangles)."""
    cell = np.full(3, x["cell_mm"] * 1e-3)
    mat = material(a)
    if not a.grade:
        offset = tpms.offset_for_porosity(a.family, x["phi"], tkind(a))
        tri = tpms.triangles(a.family, cell, offset, n=a.res, kind=tkind(a))
        return [Part(bodies=[(tri, mat)], placement="periodic", cells_thick=a.cells)], [x["phi"]], [offset], tri
    phis = layer_porosities(a, x)
    parts, offs, tri0 = [], [], None
    for k, phi in enumerate(phis):
        off = tpms.offset_for_porosity(a.family, phi, tkind(a))
        tri = tpms.triangles(a.family, cell, off, n=a.res, kind=tkind(a))
        tri0 = tri if tri0 is None else tri0
        parts.append(Part(bodies=[(tri, mat)], placement="periodic", cells_thick=1, name=f"layer {k + 1}"))
        offs.append(off)
    return parts, phis, offs, tri0


def graded_column(a, x, n=None):
    """Closed triangle surface (m) of one column of cells through the whole thickness with the CONTINUOUS
    c(z) (for printing / STL). Uniform designs give the same column with a constant level."""
    from gyroid_tpms import extract_surface
    n = n or a.res
    cz = x["cell_mm"] * 1e-3
    cell = np.array([cz, cz, cz])
    shape = np.array([n, n, n * a.cells])
    h = np.array([cz, cz, cz * a.cells]) / shape
    ax = [np.arange(k + 1) * hh for k, hh in zip(shape, h)]
    P = np.stack(np.meshgrid(*ax, indexing="ij"), axis=-1)
    F = tpms._f(a.family, cell, P)                                     # periodic in z: same F in every cell
    zf = ax[2] / (cz * a.cells)
    if not a.grade:
        c = np.full_like(zf, tpms.offset_for_porosity(a.family, x["phi"], tkind(a)) / 2)
    elif a.profile == "level":
        c = profile(a, x, zf)
    else:
        zs = np.linspace(0, 1, 41)
        cs = [tpms.offset_for_porosity(a.family, float(np.clip(p, PHI_MIN, PHI_MAX)), tkind(a)) / 2
              for p in porosity_at(a, x, zs)]
        c = np.interp(zf, zs, cs)
    c = c[None, None, :]
    inside = (c - np.abs(F)) if a.kind == "sheet" else (F - c)            # > 0 inside the solid
    inside = np.pad(inside, 1, constant_values=-1.0)                    # caps on the faces
    tri = extract_surface(inside, h, level=0.0) - h
    return np.clip(tri, 0, h * shape)


def write_stl(tri, path):
    import trimesh
    v = tri.reshape(-1, 3) * 1e3
    trimesh.Trimesh(v, np.arange(len(v)).reshape(-1, 3), process=True).export(path)


# ------------------------------------------------------------------ one FEM evaluation ----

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


def solve_s(parts, s):
    """S-parameters of the stack only (what run_study does in step 1-3, without NRW, per-layer runs,
    metal-backed check and RCS, which the optimisation does not use)."""
    s = st.resolved(s)
    adapt = bool(s.adaptive) and st.mesher(s) == "gmsh"
    with threads.limit(s.threads), gpu.use(getattr(s, "compute", "auto"), None), \
            out_of_core(getattr(s, "out_of_core", "auto"), None):
        S, _ = st._two_port(parts, s, lambda m: None, lambda f, m: None, lambda: None, (0.0, 1.0),
                            ports=s.ports, fields=False, adapt=adapt)
    return S, s.freqs / 1e9


def evaluate(a, x, adaptive=None):
    parts, phis, offs, tri = build_parts(a, x)
    s = StudySettings(f_min_ghz=a.f[0], f_max_ghz=a.f[1], n_freq=a.nf, ports=a.ports,
                      cells_thick=1 if a.grade else a.cells, order=a.order, elements_per_cell=a.epc,
                      adaptive=a.adaptive if adaptive is None else adaptive,
                      field_maps=False, check_metal_backed=False)
    t0 = time.time()
    S, f_ghz = solve_s(parts, s)
    sc, A, rl = score(a, f_ghz, S)
    r = dict(x)
    r.update(phi=float(np.mean(phis)), offset=float(np.mean(offs)), layers=";".join(f"{p:.4f}" for p in phis),
             score=sc, seconds=time.time() - t0, f_ghz=f_ghz, S=S, A=A, rl=rl)
    return r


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
LABELS = {"phi": "Porosity", "cell_mm": "Cell size (mm)", "front": "Front value", "back": "Back value",
          "q": "Grading exponent q"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", default="gyroid", help=f"one of {sorted(tpms.SURFACES)}")
    p.add_argument("--equation", help="own TPMS equation in X, Y, Z (overrides --family)")
    p.add_argument("--kind", default="sheet", choices=["sheet", "network"])
    p.add_argument("--phi", type=float, nargs="+", default=[0.5, 0.9], help="uniform porosity: min max (or one fixed value)")
    p.add_argument("--grade", action="store_true", help="graded porosity c(z) instead of one uniform porosity")
    p.add_argument("--profile", default="porosity", choices=["porosity", "level"],
                   help="graded: --front/--back are porosities, or levels c of the TPMS equation")
    p.add_argument("--front", type=float, nargs="+", default=[0.5, 0.9], help="graded: value at the front face (min max, or fixed)")
    p.add_argument("--back", type=float, nargs="+", default=[0.3, 0.8], help="graded: value at the back face (min max, or fixed)")
    p.add_argument("--q", type=float, nargs="+", default=[1.0], help="graded: exponent of (z/d)^q (min max, or fixed; 1 = linear)")
    p.add_argument("--cell", type=float, nargs="+", default=[5.0], help="cell size mm: one value, or min max to optimise")
    p.add_argument("--cells", type=int, default=2, help="cells through the thickness (graded: one layer per cell)")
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
    if a.grade and a.cells < 2:
        raise SystemExit("--grade needs --cells 2 or more (one layer per cell)")
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "spec.json"), "w"), indent=1)

    var = (("front", a.front), ("back", a.back), ("q", a.q), ("cell_mm", a.cell)) if a.grade \
        else (("phi", a.phi), ("cell_mm", a.cell))
    names, lo, hi = [], [], []
    for name, rng in var:
        if len(rng) == 2:
            names.append(name); lo.append(rng[0]); hi.append(rng[1])
    if not names:
        raise SystemExit("give at least one range (e.g. --phi 0.5 0.9, or --grade --front 0.6 0.9)")
    lo, hi, d = np.array(lo), np.array(hi), len(names)
    fixed = {n: r[0] for n, r in var}
    cols = [n for n, _ in var]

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
            r = {k: (float(v) if k not in ("method", "layers") else v) for k, v in row.items() if v != ""}
            r.update(f_ghz=z["f"], S=z["S"], A=z["A"], rl=z["rl"])
            if all(n in r for n in names):
                runs.append(r)
        print(f"resumed {len(runs)} runs from {hist_csv}")

    def f(u):
        x = to_x(u)
        for r in runs:                                        # cache
            if all(abs(r[n] - x[n]) < 1e-4 for n in names):
                return r["score"]
        i = len(runs)
        print(f"[{i + 1}/{a.budget}] " + ", ".join(f"{n}={x[n]:.4f}" for n in names), flush=True)
        top = max(layer_porosities(a, x)) if a.grade else x["phi"]
        if top > 0.78:
            print(f"      note: porosity {top:.2f} has very thin walls: this run can take long and need a lot of RAM "
                  "(16 GB PC: keep porosity below ~0.75)", flush=True)
        r = evaluate(a, x)
        r["method"] = a.method
        runs.append(r)
        np.savez(os.path.join(a.out, f"run_{i:03d}.npz"), f=r["f_ghz"], S=r["S"], A=r["A"], rl=r["rl"])
        new = not os.path.exists(hist_csv)
        with open(hist_csv, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["run", "method", *cols, "phi", "offset", "layers", "score", "seconds"])
            w.writerow([i, a.method, *[r[c] for c in cols], r["phi"], r["offset"], r["layers"], r["score"],
                        round(r["seconds"], 1)])
        extra = f"  layer porosities {r['layers'].replace(';', ' ')}" if a.grade else ""
        print(f"      score {r['score']:.4f}  ({r['seconds']:.0f} s){extra}", flush=True)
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
    bx = {c: best[c] for c in cols}
    out = dict(bx, mean_porosity=best["phi"], layer_porosities=best["layers"], score=best["score"])
    if a.grade:
        out.update(profile=a.profile, cells=a.cells,
                   thickness_mm=a.cells * best["cell_mm"])
    out.update(goal=a.goal, rs_ohm=a.rs, runs=len(runs), method=a.method)
    if a.final_check:
        fin = evaluate(a, bx, adaptive=True)
        out["score_adaptive"] = fin["score"]
        out["mesh_change"] = fin["score"] - best["score"]
    json.dump(out, open(os.path.join(a.out, "best.json"), "w"), indent=1)
    print("BEST:", json.dumps(out, indent=1))

    try:                                                      # STL: one cell, and the full-thickness column
        _, _, _, tri = build_parts(a, bx)
        write_stl(tri, os.path.join(a.out, "best_cell.stl"))
        write_stl(graded_column(a, bx), os.path.join(a.out, "best_column.stl"))
    except Exception as e:                                    # noqa: BLE001
        print("STL export skipped:", e)
    plots(a, runs, names, lo, hi, bx)


# ------------------------------------------------------------------ plots ----

def plots(a, runs, names, lo, hi, best_x):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    phis = np.array([r["phi"] for r in runs])
    plab = "Mean porosity" if a.grade else "Porosity"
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
    fig.colorbar(plt.cm.ScalarMappable(norm=norm_c, cmap=cmap), ax=ax, label=plab)
    fig.savefig(os.path.join(a.out, "S_vs_porosity.png"), dpi=200, bbox_inches="tight")

    sc = np.array([r["score"] for r in runs])
    if not a.grade:
        # score vs porosity (+ GP mean and 95 % band when porosity is the only variable)
        fig, ax = plt.subplots(figsize=(6, 4))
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
    else:
        # score vs each optimised variable
        fig, ax = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.8), layout="constrained", squeeze=False)
        for k, n in enumerate(names):
            ax[0, k].scatter([r[n] for r in runs], sc, c=phis, cmap=cmap, norm=norm_c, edgecolor="k", zorder=3)
            ax[0, k].set_xlabel(LABELS[n] if n not in ("front", "back") else
                                f"{LABELS[n]} ({'porosity' if a.profile == 'porosity' else 'level c'})")
            ax[0, k].set_ylabel(a.goal)
        fig.colorbar(plt.cm.ScalarMappable(norm=norm_c, cmap=cmap), ax=ax, label=plab)
        fig.savefig(os.path.join(a.out, "score_vs_parameters.png"), dpi=200, bbox_inches="tight")

        # best profile: continuous c(z) and the simulated layers
        zf = np.linspace(0, 1, 200)
        d_mm = a.cells * best_x["cell_mm"]
        phis_l = layer_porosities(a, best_x)
        fig, ax = plt.subplots(1, 2 if a.profile == "level" else 1, figsize=(11 if a.profile == "level" else 6, 4),
                               layout="constrained", squeeze=False)
        ax[0, 0].plot(zf * d_mm, np.clip(porosity_at(a, best_x, zf), PHI_MIN, PHI_MAX), label="continuous (printed)")
        ax[0, 0].stairs(phis_l, np.linspace(0, d_mm, a.cells + 1), color="k", lw=1.5, baseline=None, label="layers (simulated)")
        ax[0, 0].set_xlabel("Depth z from the front face (mm)")
        ax[0, 0].set_ylabel("Porosity")
        ax[0, 0].set_ylim(0, 1)
        ax[0, 0].legend()
        if a.profile == "level":
            ax[0, 1].plot(zf * d_mm, profile(a, best_x, zf))
            ax[0, 1].set_xlabel("Depth z from the front face (mm)")
            ax[0, 1].set_ylabel("Level c(z)")
        fig.suptitle(f"Best design: {a.goal} = {max(sc):.4f}")
        fig.savefig(os.path.join(a.out, "best_profile.png"), dpi=200, bbox_inches="tight")

    # convergence: best score so far vs number of FEM runs
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(np.arange(1, len(sc) + 1), np.maximum.accumulate(sc), marker="o")
    ax.set_xlabel("FEM runs")
    ax.set_ylabel(f"best {a.goal}")
    ax.set_title(a.method)
    fig.savefig(os.path.join(a.out, "convergence.png"), dpi=200, bbox_inches="tight")

    # |S11| and absorption maps over porosity x frequency (uniform runs, sorted by porosity)
    if len(runs) >= 3 and not a.grade:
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
