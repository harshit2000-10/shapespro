"""Design laws for TPMS lattices by symbolic regression (PySR), validated family-out.

Data: femsolver.sweep (conforming unit-cell homogenization, one row per geometry, material
and field direction). Target: zeta, the position of eps_ii between the Wiener bounds,

    eps_ii = eps_harm + zeta (eps_arith - eps_harm),   eps_arith = f eps_s + (1 - f),
                                                       eps_harm  = 1 / (f / eps_s + 1 - f),

so the physics (mixing, contrast, solid fraction) is built in and the law only has to
describe what the topology adds. zeta is dimensionless and bounded (0..1 for real values).

Validation: leave-one-family-out (train on 5 TPMS families, test on the sixth). A law is
reported against baselines that need no regression:
  hs_upper    Hashin-Shtrikman upper bound (isotropic; bicontinuous sheet TPMS sit near it)
  bruggeman   symmetric effective-medium theory with one depolarisation factor fitted
              on the training folds
  mean_zeta   the training mean of zeta (null model)

PySR is optional: it is imported inside fit_pysr() only. Equations are saved as text
(SymPy strings) with their feature ranges, never as pickles.

    data = load("results/design_laws/tpms_dataset.csv")
    report = lofo(data)                            # per-family errors, law vs baselines
    law = fit_final(data, "results/design_laws/zeta_law.json")
    DesignLaw.load(".../zeta_law.json").eps(porosity=0.7, S_v_L=5.9, ...)
"""
import functools
import json
import os

import numpy as np

from . import tpms

# wall_L is left out: for a sheet it is ~ 2 (1 - porosity) / S_v_L, and it needs a fine distance
# map to compute, while these four geometry features are cheap for any cell (shape_descriptors).
# fab_E = 1 - <n_E^2> (wall orientation; the zeta of a laminate with the same walls) separates
# families that the other features cannot (Schoen F-RD vs Fischer-Koch S, both genus 21).
FEATURES = ["porosity", "S_v_L", "genus_cell", "aspect_E", "fab_E", "eps_s_r", "tan_s"]
UNITS_NOTE = ("dimensionless: S_v_L = interface area / cell volume x L, aspect_E = cell size along E / L, "
              "L = cbrt(cell volume), fab_E = 1 - area mean of n_E^2 over the interface")


def load(path, min_wall_over_h=1.5):
    """Dataset as a pandas DataFrame, with tan_s = eps''/eps' of the solid; rows whose walls
    were resolved by fewer than `min_wall_over_h` elements are dropped (and counted)."""
    import pandas as pd
    df = pd.read_csv(path)
    df["tan_s"] = -df["eps_s_i"] / df["eps_s_r"]
    n = len(df)
    df = df[df["wall_over_h"] >= min_wall_over_h].reset_index(drop=True)
    df.attrs["dropped_unresolved"] = n - len(df)
    return df


# ---------------------------------------------------------------- physics baselines --

def wiener(f, eps_s, eps_b=1.0):
    """(harmonic, arithmetic) Wiener bounds."""
    return 1 / (f / eps_s + (1 - f) / eps_b), f * eps_s + (1 - f) * eps_b


def hs_upper(f, eps_s, eps_b=1.0):
    """Hashin-Shtrikman bound with the solid as matrix (upper for eps_s > eps_b)."""
    return eps_s + (1 - f) / (1 / (eps_b - eps_s) + f / (3 * eps_s))


def bruggeman(f, eps_s, N=1 / 3, eps_b=1.0):
    """Symmetric Bruggeman EMT with depolarisation factor N (complex, solved by Newton)."""
    f, eps_s = np.broadcast_arrays(np.asarray(f, float), np.asarray(eps_s, complex))
    e = f * eps_s + (1 - f) * eps_b + 0j

    def g(e):
        return f * (eps_s - e) / (e + N * (eps_s - e)) + (1 - f) * (eps_b - e) / (e + N * (eps_b - e))
    for _ in range(60):
        d = 1e-7 * np.abs(e) + 1e-12
        e = e - g(e) / ((g(e + d) - g(e)) / d)
    return e


def eps_from_zeta(zeta, f, eps_s):
    lo, hi = wiener(f, eps_s)
    return lo + zeta * (hi - lo)


def _rows(df):
    f = 1 - df["porosity"].to_numpy()
    es = df["eps_s_r"].to_numpy() + 1j * df["eps_s_i"].to_numpy()
    e = df["eps_r"].to_numpy() + 1j * df["eps_i"].to_numpy()
    return f, es, e


def fit_bruggeman_N(df):
    """Depolarisation factor minimising the relative eps' error (grid search, robust)."""
    f, es, e = _rows(df)
    Ns = np.linspace(0.02, 0.98, 97)
    err = [np.mean(np.abs(bruggeman(f, es, N).real / e.real - 1)) for N in Ns]
    return float(Ns[int(np.argmin(err))])


def baseline_errors(train, test):
    """Relative errors of eps' and eps'' on `test` for each baseline (fitted on `train`)."""
    f, es, e = _rows(test)
    preds = {"hs_upper": hs_upper(f, es),
             "bruggeman": bruggeman(f, es, fit_bruggeman_N(train)),
             "mean_zeta": eps_from_zeta(train["zeta_r"].mean() + 1j * train["zeta_i"].mean(), f, es)}
    return {k: _errors(p, e) for k, p in preds.items()}


def _errors(pred, true):
    rel_r = np.abs(pred.real / true.real - 1)
    rel_i = np.abs(pred.imag / true.imag - 1)
    return {"mape_eps_r": float(np.mean(rel_r) * 100), "max_eps_r": float(np.max(rel_r) * 100),
            "mape_eps_i": float(np.mean(rel_i) * 100), "max_eps_i": float(np.max(rel_i) * 100)}


# ---------------------------------------------------------------------- PySR ----

def make_regressor(seed=0, niterations=150, maxsize=20, **kw):
    from pysr import PySRRegressor
    opts = dict(
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["sqrt", "exp", "log"],
        nested_constraints={"exp": {"exp": 0, "log": 0}, "log": {"exp": 0, "log": 0}, "sqrt": {"sqrt": 0}},
        maxsize=maxsize, niterations=niterations, populations=15,
        model_selection="best", deterministic=True, parallelism="serial", random_state=seed,
        progress=False, verbosity=0, temp_equation_file=True, delete_tempfiles=True,
    )
    opts.update(kw)
    return PySRRegressor(**opts)


def fit_pysr(df, target="zeta_r", features=FEATURES, **kw):
    """Fitted PySRRegressor for `target` from `features` (rows weighted by a "weight" column if any)."""
    model = make_regressor(**kw)
    w = df["weight"].to_numpy(float) if "weight" in df else None
    model.fit(df[features].to_numpy(), df[target].to_numpy(), weights=w, variable_names=list(features))
    return model


def lofo(df, families=None, target="zeta_r", features=FEATURES, log=print, progress=None, **kw):
    """Leave-one-family-out: PySR law vs baselines on each held-out family.
    Returns a list of per-fold dicts (also with the fold's chosen equation)."""
    out = []
    fams = families or sorted(df["family"].unique())
    for k, fam in enumerate(fams):
        if progress:
            progress(k / len(fams), f"validation fold {k + 1}/{len(fams)}: law fitted without {fam}")
        train, test = df[df["family"] != fam], df[df["family"] == fam]
        model = fit_pysr(train, target, features, **kw)
        z = model.predict(test[features].to_numpy())
        f, es, e = _rows(test)
        zi = train["zeta_i"].mean()                               # imaginary part: training mean
        law = _errors(eps_from_zeta(z + 1j * zi, f, es), e)
        base = baseline_errors(train, test)
        eq = str(model.sympy())
        row = {"family": fam, "n_test": len(test), "equation": eq, "law": law, **{k: v for k, v in base.items()}}
        out.append(row)
        log(f"{fam:15s} law eps' MAPE {law['mape_eps_r']:.2f}% (max {law['max_eps_r']:.2f}) | "
            + " | ".join(f"{k} {v['mape_eps_r']:.2f}%" for k, v in base.items()) + f"   {eq}")
    return out


def summarize(folds):
    """Pooled LOFO errors (weighted by test rows) of the law and each baseline."""
    out = {}
    for key in [k for k in folds[0] if isinstance(folds[0][k], dict)]:
        n = np.array([f["n_test"] for f in folds], float)
        out[key] = {m: float(np.sum(n * [f[key][m] for f in folds]) / n.sum()) if m.startswith("mape")
                    else float(max(f[key][m] for f in folds)) for m in folds[0][key]}
    return out


def fit_final(df, path, target="zeta_r", features=FEATURES, max_complexity=None, validation=None, **kw):
    """Fit on all data and save the chosen equation, the Pareto front, feature ranges and the
    LOFO validation summary as JSON."""
    import sympy
    model = fit_pysr(df, target, features, **kw)
    eqs = model.equations_
    # PySR's "best": the largest score jump among equations within 1.5x of the lowest loss
    pick = model.get_best() if max_complexity is None else \
        eqs[eqs["complexity"] <= max_complexity].sort_values("loss").iloc[0]
    expr = sympy.sympify(str(pick["sympy_format"]))
    z = sympy.lambdify([sympy.Symbol(n) for n in features], expr, "numpy")(*df[features].to_numpy().T)
    f, es, e = _rows(df)
    law = {
        "target": target, "features": list(features), "equation": str(expr), "latex": sympy.latex(expr),
        "complexity": int(pick["complexity"]), "zeta_i_mean": float(df["zeta_i"].mean()),
        "ranges": {n: [float(df[n].min()), float(df[n].max())] for n in features},
        "families": sorted(df["family"].unique()), "n_rows": int(len(df)),
        "fit_errors": _errors(eps_from_zeta(np.asarray(z) + 1j * df["zeta_i"].mean(), f, es), e),
        "pareto": [{"complexity": int(r.complexity), "loss": float(r.loss), "equation": str(r.sympy_format)}
                   for r in eqs.itertuples()],
        "validation": validation or {}, "dropped_unresolved": int(df.attrs.get("dropped_unresolved", 0)),
        "note": UNITS_NOTE,
    }
    with open(path, "w") as fh:
        json.dump(law, fh, indent=1)
    return law


# ------------------------------------------------------------- geometry inputs ----

POROSITY_GRID = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95)


TABLE_CACHE = os.path.join(os.path.dirname(__file__), "data", "family_tables.json")


def _table_cache():
    try:
        with open(TABLE_CACHE) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


@functools.lru_cache(maxsize=64)
def family_table(family, kind="sheet", aspect=(1.0, 1.0, 1.0)):
    """Descriptors of a TPMS family vs porosity for one cell shape (~20 s to compute; kept in
    memory and on disk in data/family_tables.json). `aspect` = cell sizes / L. Returns arrays
    porosity, S_v_L, fab (porosities x 3 axes) and the genus per cell."""
    key = f"{family}|{kind}|{','.join(f'{a:.4f}' for a in aspect)}|{','.join(f'{p:g}' for p in POROSITY_GRID)}"
    hit = _table_cache().get(key)
    if hit:
        return {"porosity": np.array(hit["porosity"]), "S_v_L": np.array(hit["S_v_L"]), "fab": np.array(hit["fab"]),
                "genus_cell": float(hit["genus_cell"])}
    c = np.asarray(aspect, float) * 2.5e-3                  # absolute size is irrelevant
    stats = [tpms.interface_stats(family, c, tpms.offset_for_porosity(family, float(p), kind), kind)
             for p in POROSITY_GRID]
    off = tpms.offset_for_porosity(family, 0.7, kind)
    genus = 1 - tpms.euler_characteristic(tpms.occupancy(family, c, off, 96, kind)[0]) / 2
    out = {"porosity": np.array(POROSITY_GRID, float), "S_v_L": np.array([s[0] for s in stats]),
           "fab": 1 - np.array([s[1] for s in stats]), "genus_cell": float(genus)}
    try:                                                    # best effort: a read-only install still works
        cache = _table_cache()
        cache[key] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in out.items()}
        with open(TABLE_CACHE + ".tmp", "w") as fh:
            json.dump(cache, fh)
        os.replace(TABLE_CACHE + ".tmp", TABLE_CACHE)
    except OSError:
        pass
    return out


def family_descriptors(family, porosity, cell_mm, kind="sheet"):
    """Law inputs (one dict per field axis x, y, z) for a TPMS family at a porosity."""
    cell = np.asarray(cell_mm, float)
    L = float(np.cbrt(np.prod(cell)))
    t = family_table(family, kind, tuple(np.round(cell / L, 4)))
    from scipy.interpolate import PchipInterpolator
    p = np.clip(porosity, POROSITY_GRID[0], POROSITY_GRID[-1])
    sv = float(PchipInterpolator(t["porosity"], t["S_v_L"])(p))
    fab = PchipInterpolator(t["porosity"], t["fab"], axis=0)(p)
    return [{"porosity": float(porosity), "S_v_L": sv, "genus_cell": t["genus_cell"], "aspect_E": float(cell[a] / L),
             "fab_E": float(fab[a])} for a in range(3)]


def shape_descriptors(tri, cell, n=96):
    """Law inputs (per axis) for any periodic unit cell given as a closed triangle surface (m)
    in [0, cell]: porosity from the enclosed volume, S_v L from the triangles that are not cap
    faces on the cell boundary (also their orientation, fab_E), genus from the periodic Euler
    number of a voxelization."""
    from .stl_lattice import voxelize_any, is_watertight
    tri = np.asarray(tri, float)
    cell = np.asarray(cell, float)
    L = float(np.cbrt(np.prod(cell)))
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    vol = abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    # caps: flat faces on the cell boundary (CAD exports such as nTop put them ~1e-3 L off the plane)
    cr = np.cross(b - a, c - a)
    nrm = np.abs(cr) / np.maximum(np.linalg.norm(cr, axis=1), 1e-300)[:, None]
    tol = 2e-3 * cell.max()
    cap = np.zeros(len(tri), bool)
    for ax in range(3):
        for plane in (0.0, cell[ax]):
            cap |= (nrm[:, ax] > 0.999) & np.all(np.abs(tri[:, :, ax] - plane) < tol, axis=1)
    shape = np.maximum(np.round(n * cell / cell.max()).astype(int), 8)
    solid = voxelize_any(tri, shape, np.zeros(3), cell, is_watertight(tri)[0])
    genus = 1 - tpms.euler_characteristic(solid) / 2
    _, *nn = tpms.fabric(tri[~cap])
    return [{"porosity": float(1 - vol / np.prod(cell)), "S_v_L": float(area[~cap].sum() / np.prod(cell) * L),
             "genus_cell": float(genus), "aspect_E": float(cell[ax] / L), "fab_E": 1 - nn[ax]} for ax in range(3)]


def quasi_static_ratio(cell_mm, eps_s, f_max_ghz=12.4):
    """Largest cell side over the shortest wavelength in the solid; homogenization (a cell-
    averaged eps) needs this well below 1 (< ~0.2 for a few %)."""
    lam_mm = 299.792458 / f_max_ghz / np.sqrt(abs(complex(eps_s)))
    return float(max(cell_mm) / lam_mm)


# ------------------------------------------------------------------- the law ----

class DesignLaw:
    """A saved law: eps_ii of a TPMS-like cell from its descriptors, with range warnings.

        law = DesignLaw.load("zeta_law.json")
        law.predict_family("gyroid", 0.7, (2.5, 2.5, 2.5), 2.7 - 0.03j)   # eps per axis + warnings
        law.inverse("gyroid", (2.5, 2.5, 2.5), 2.7 - 0.03j, target=1.5)   # porosity for eps_yy' = 1.5
    """

    def __init__(self, data, residuals=None):
        import sympy
        self.data = data
        self.features = data["features"]
        self._fn = sympy.lambdify([sympy.Symbol(n) for n in self.features], sympy.sympify(data["equation"]), "numpy")
        self.residuals = residuals            # training-set errors per row (uncertainty model)
        self.user_rows = []                   # cell solves added by the user (local corrections)

    @classmethod
    def load(cls, path):
        with open(path) as fh:
            data = json.load(fh)
        res_path = os.path.join(os.path.dirname(path), "zeta_law_residuals.json")
        residuals = None
        if os.path.isfile(res_path):
            with open(res_path) as fh:
                residuals = json.load(fh)
        return cls(data, residuals)

    # ------------------------------------------------------------ uncertainty ----
    def _x(self, d):
        """Feature vector scaled to the fitted ranges (0..1 inside them)."""
        return np.array([(float(d[n]) - self.data["ranges"][n][0]) / max(self.data["ranges"][n][1] - self.data["ranges"][n][0], 1e-12)
                         for n in self.features])

    def uncertainty(self, d):
        """(sigma of eps' relative, sigma of eps'' relative) of the law at features d: the RMS training
        error of the nearby rows (Gaussian kernel in the scaled feature space), inflated by the
        leave-one-family-out / in-sample error ratio, and growing outside the fitted ranges."""
        if not self.residuals:
            v = self.data.get("validation", {}).get("law") or self.data.get("fit_errors") or {}
            return v.get("mape_eps_r", 1.0) / 100 * 1.25, v.get("mape_eps_i", 3.0) / 100 * 1.25
        R = self.residuals
        X = np.array(R["x"])
        x = self._x(d)
        d2 = ((X - x)**2).sum(axis=1)
        w = np.exp(-d2 / (2 * R["bandwidth"]**2))
        W = w.sum()
        er, ei = np.array(R["rel_r"]), np.array(R["rel_i"])
        g_r, g_i = np.sqrt(np.mean(er**2)), np.sqrt(np.mean(ei**2))
        # few neighbours: blend towards twice the global error
        a = W / (W + 3.0)
        s_r = a * np.sqrt((w * er**2).sum() / max(W, 1e-30)) + (1 - a) * 2 * g_r
        s_i = a * np.sqrt((w * ei**2).sum() / max(W, 1e-30)) + (1 - a) * 2 * g_i
        out = np.maximum(np.maximum(-x, x - 1), 0).sum()            # distance outside the ranges
        k = R["lofo_ratio_r"] * (1 + 3 * out), R["lofo_ratio_i"] * (1 + 3 * out)
        return float(s_r * k[0]), float(s_i * k[1])

    def set_user_rows(self, rows):
        """Cell solves by the user: [{features..., "eps_r", "eps_i"}] (true eps along the axis)."""
        self.user_rows = list(rows or [])

    def _user_correction(self, d):
        """(relative correction of eps' and eps'', weight) from the user's cell solves near d."""
        if not self.user_rows:
            return 0.0, 0.0, 0.0
        x = self._x(d)
        num_r = num_i = W = 0.0
        for r in self.user_rows:
            w = float(np.exp(-((self._x(r) - x)**2).sum() / (2 * 0.06**2)))
            if w < 1e-6:
                continue
            pred = r["_pred"]
            num_r += w * (r["eps_r"] / pred.real - 1)
            num_i += w * (abs(r["eps_i"]) / max(abs(pred.imag), 1e-12) - 1)
            W += w
        if W == 0:
            return 0.0, 0.0, 0.0
        return num_r / W, num_i / W, W

    def zeta(self, x):
        """(zeta, warnings) for a dict of features."""
        vals, warn = [], []
        for n in self.features:
            v = float(x[n])
            lo, hi = self.data["ranges"][n]
            span = max(hi - lo, 1e-12)
            if v < lo - 0.02 * span or v > hi + 0.02 * span:
                warn.append(f"{n} = {v:.3g} is outside the fitted range {lo:.3g} to {hi:.3g}: extrapolating")
            vals.append(v)
        return float(np.clip(self._fn(*vals), -0.05, 1.05)), warn

    def _raw(self, d, eps_s):
        z, w = self.zeta(d)
        zc = z + 1j * self.data["zeta_i_mean"]
        return complex(eps_from_zeta(zc, 1 - d["porosity"], eps_s)), z, w

    def predict(self, desc, eps_s):
        """eps_eff per axis for descriptors `desc` (list of 3 dicts) and solid eps_s (complex), with
        an uncertainty per axis (sigma: relative 1-sigma of eps' and eps'') and the user's local
        corrections (cell solves added with add_user_row) applied."""
        eps_s = complex(eps_s)
        mat = {"eps_s_r": eps_s.real, "tan_s": -eps_s.imag / eps_s.real}
        for r in self.user_rows:
            if "_pred" not in r:
                r["_pred"] = self._raw(r, complex(r["eps_s_r"], -r["tan_s"] * r["eps_s_r"]))[0]
        eps, zs, warn, sig, corr = [], [], [], [], []
        for d in desc:
            x = {**d, **mat}
            e, z, w = self._raw(x, eps_s)
            s_r, s_i = self.uncertainty(x)
            c_r, c_i, W = self._user_correction(x)
            if W > 0:
                e = complex(e.real * (1 + c_r), e.imag * (1 + c_i))
                shrink = 1 / np.sqrt(1 + W / 0.3)
                s_r, s_i = s_r * shrink, s_i * shrink
            eps.append(e)
            zs.append(z)
            sig.append([s_r, s_i])
            corr.append(float(W))
            warn += [x for x in w if x not in warn]
        if abs(eps_s) > 5 and min(d["aspect_E"] for d in desc) < 0.75:
            warn.append("strongly compressed cell with a high-contrast solid: the law leaves out the contrast "
                        "dependence that appears here (up to ~9 % in eps' in the training data); check with a cell solve")
        f = 1 - desc[0]["porosity"]
        lo, hi = wiener(f, eps_s)
        return {"eps": eps, "zeta": zs, "wiener": (complex(lo), complex(hi)), "warnings": warn,
                "sigma": sig, "user_weight": corr}

    def predict_family(self, family, porosity, cell_mm, eps_s, kind="sheet", f_max_ghz=12.4):
        out = self.predict(family_descriptors(family, porosity, cell_mm, kind), eps_s)
        if family not in self.data["families"]:
            out["warnings"].append(f"{family} is not one of the fitted families: extrapolating")
        if kind != "sheet":
            out["warnings"].append("the law is fitted to sheet TPMS; skeletal (solid) cells extrapolate")
        r = quasi_static_ratio(cell_mm, eps_s, f_max_ghz)
        if r > 0.2:
            out["warnings"].append(f"cell = {r:.2f} wavelengths in the solid at {f_max_ghz:g} GHz: "
                                   "the quasi-static eps_eff loses accuracy; check with a full-wave run")
        return out

    def inverse(self, family, cell_mm, eps_s, target, axis=1, kind="sheet"):
        """Porosity giving Re(eps_axis) = target (axis 1 = y, the E direction in the guide),
        or None if the target is outside what porosities 0.30 to 0.95 can give."""
        from scipy.optimize import brentq

        def g(p):
            return self.predict(family_descriptors(family, p, cell_mm, kind), eps_s)["eps"][axis].real - target
        lo, hi = POROSITY_GRID[0], POROSITY_GRID[-1]
        if g(lo) * g(hi) > 0:
            return None
        return float(brentq(g, lo, hi, xtol=1e-4))


DEFAULT_LAW = os.path.join(os.path.dirname(__file__), "data", "zeta_law.json")


def main(csv_path, out_dir, **kw):
    """LOFO report + final law: writes lofo.json and zeta_law.json to out_dir and installs the
    law as femsolver/data/zeta_law.json (what ShapeSpro loads)."""
    import shutil
    os.makedirs(out_dir, exist_ok=True)
    df = load(csv_path)
    print(f"{len(df)} rows ({df.attrs['dropped_unresolved']} dropped: walls under-resolved), "
          f"{df['family'].nunique()} families")
    folds = lofo(df, **kw)
    summary = summarize(folds)
    with open(os.path.join(out_dir, "lofo.json"), "w") as fh:
        json.dump({"folds": folds, "summary": summary}, fh, indent=1)
    for k, v in summary.items():
        print(f"pooled {k:10s} eps' MAPE {v['mape_eps_r']:.2f}% (max {v['max_eps_r']:.2f}%), "
              f"eps'' MAPE {v['mape_eps_i']:.2f}%")
    law = fit_final(df, os.path.join(out_dir, "zeta_law.json"), validation=summary, **kw)
    print("final law:", law["equation"], "| fit eps' MAPE", round(law["fit_errors"]["mape_eps_r"], 3), "%")
    os.makedirs(os.path.dirname(DEFAULT_LAW), exist_ok=True)
    shutil.copy(os.path.join(out_dir, "zeta_law.json"), DEFAULT_LAW)
    return law


# ------------------------------------------------------------- uncertainty data ----

def build_residuals(csv_path, law_path=DEFAULT_LAW, out=None, bandwidth=0.12):
    """Training-set relative errors of a saved law per row, with the scaled features: the data of
    DesignLaw.uncertainty (written next to the law as zeta_law_residuals.json)."""
    with open(law_path) as fh:
        data = json.load(fh)
    out = out or os.path.join(os.path.dirname(law_path), "zeta_law_residuals.json")
    return _write_residuals(load(csv_path), data, out, bandwidth)


def _write_residuals(df, data, out, bandwidth=0.12):
    law = DesignLaw(data)
    X, er, ei = [], [], []
    for _, row in df.iterrows():
        d = {n: row[n] for n in law.features}
        es = complex(row["eps_s_r"], row["eps_s_i"])
        e, _, _ = law._raw(d, es)
        X.append(law._x(d).tolist())
        er.append(float(e.real / row["eps_r"] - 1))
        ei.append(float(e.imag / row["eps_i"] - 1))
    v = data.get("validation", {}).get("law")
    fe = data["fit_errors"]
    out_data = {"x": X, "rel_r": er, "rel_i": ei, "bandwidth": bandwidth, "features": law.features,
                "lofo_ratio_r": float(v["mape_eps_r"] / fe["mape_eps_r"]) if v else 1.25,
                "lofo_ratio_i": float(v["mape_eps_i"] / fe["mape_eps_i"]) if v else 1.25,
                "note": "relative errors of the law on its training rows; uncertainty = kernel RMS x LOFO ratio"}
    with open(out, "w") as fh:
        json.dump(out_data, fh)
    return out


def cell_solve(family, porosity, cell_mm, eps_s, kind="sheet", log=None):
    """Conforming cell homogenization of a library TPMS cell (the design law's ground truth):
    rows per axis with the law's features and the solved eps (for DesignLaw.set_user_rows)."""
    import time
    from .cellhom import CellProblem, cell_mesh
    from .sweep import mesh_size
    t0 = time.time()
    cell_mm = np.asarray(cell_mm, float)
    c = cell_mm * 1e-3
    offset = tpms.offset_for_porosity(family, porosity, kind)
    desc = tpms.descriptors(family, c, offset, kind)
    h = mesh_size(desc, cell_mm)
    nodes, tets, labels = cell_mesh([(tpms.level_set(family, c, offset, kind), 1)], c, h * 1e-3)
    cp = CellProblem(nodes, tets, labels, c)
    f = cp.fractions.get(1, 0.0)
    eps_s = complex(eps_s)
    eff = cp.solve({0: 1.0, 1: eps_s})
    feats = family_descriptors(family, 1 - f, cell_mm, kind)
    rows = []
    for ax in range(3):
        e = eff[ax, ax]
        rows.append({**feats[ax], "eps_s_r": eps_s.real, "tan_s": -eps_s.imag / eps_s.real,
                     "eps_r": float(e.real), "eps_i": float(e.imag), "family": family, "kind": kind,
                     "cell_mm": cell_mm.tolist(), "axis": "xyz"[ax], "tets": int(len(tets)),
                     "seconds": round(time.time() - t0, 1)})
    if log:
        log(f"cell solve {family} porosity {1 - f:.3f}: {len(tets)} tets, eps_yy {eff[1, 1]:.4f} ({time.time() - t0:.0f} s)")
    return rows


def suggest(law, eps_s, cell_mm=(2.5, 2.5, 2.5), kind="sheet", families=None, porosities=None, n=5, axis=1):
    """Where the law is least certain for this material and cell: [(family, porosity, sigma_r)] sorted."""
    families = families or law.data["families"]
    porosities = porosities if porosities is not None else np.round(np.arange(0.45, 0.86, 0.05), 2)
    out = []
    for fam in families:
        for p in porosities:
            try:
                pr = law.predict(family_descriptors(fam, float(p), cell_mm, kind), eps_s)
            except Exception:
                continue
            out.append({"family": fam, "porosity": float(p), "sigma_r": pr["sigma"][axis][0],
                        "sigma_i": pr["sigma"][axis][1], "eps": [pr["eps"][axis].real, pr["eps"][axis].imag]})
    out.sort(key=lambda r: -r["sigma_r"])
    return out[:n]


# ------------------------------------------------------------- refit with new data ----

DEFAULT_DATASET = os.path.join(os.path.dirname(__file__), "data", "tpms_dataset.csv")


def user_frame(rows, weight=5.0):
    """Dataset rows (same columns as load()) from cell solves added with DesignLaw.set_user_rows:
    zeta from the solved eps and the Wiener bounds of the row's solid fraction."""
    import pandas as pd
    out = []
    for r in rows:
        f = 1 - float(r["porosity"])
        es = complex(r["eps_s_r"], -float(r["tan_s"]) * float(r["eps_s_r"]))
        e = complex(r["eps_r"], r["eps_i"])
        lo, hi = wiener(f, es)
        z = (e - lo) / (hi - lo)
        out.append({**{n: float(r[n]) for n in ("porosity", "S_v_L", "genus_cell", "aspect_E", "fab_E")},
                    "family": str(r.get("family") or "user"), "eps_s_r": es.real, "eps_s_i": es.imag,
                    "tan_s": float(r["tan_s"]), "eps_r": e.real, "eps_i": e.imag, "zeta_r": z.real, "zeta_i": z.imag,
                    "wall_over_h": 99.0, "weight": float(weight), "source": "user"})
    return pd.DataFrame(out)


def refit(out_dir, user_rows=(), dataset=DEFAULT_DATASET, validate=True, weight=5.0, niterations=150,
          log=print, progress=None):
    """Fit a new law on the dataset plus the user's cell solves (weighted), optionally validated
    leave-one-family-out, and write it to out_dir (zeta_law.json + zeta_law_residuals.json) without
    installing it. Returns the law dict with "compare": the current law's errors on the same data."""
    import pandas as pd
    progress = progress or (lambda f, m: None)
    df = load(dataset)
    df["weight"] = 1.0
    df["source"] = "dataset"
    user = user_frame(user_rows, weight)
    if len(user):
        df = pd.concat([df, user], ignore_index=True)
    log(f"{len(df)} rows: {int((df['source'] == 'dataset').sum())} from the dataset, {len(user)} from your cell "
        f"solves (weight {weight:g}), {df['family'].nunique()} families")
    summary = None
    if validate:
        n = df["family"].nunique()
        folds = lofo(df, log=log,
                     progress=lambda f, m: progress(0.02 + 0.8 * f, m), niterations=niterations)
        summary = summarize(folds)
        log(f"leave-one-family-out over {n} families: eps' {summary['law']['mape_eps_r']:.2f} % mean, "
            f"{summary['law']['max_eps_r']:.2f} % max (Hashin-Shtrikman {summary['hs_upper']['mape_eps_r']:.2f} %)")
    progress(0.84 if validate else 0.05, "fitting the final law on all rows")
    os.makedirs(out_dir, exist_ok=True)
    law = fit_final(df, os.path.join(out_dir, "zeta_law.json"), validation=summary, niterations=niterations)
    progress(0.97, "error model of the new law")
    with open(os.path.join(out_dir, "zeta_law.json")) as fh:
        data = json.load(fh)
    _write_residuals(df, data, os.path.join(out_dir, "zeta_law_residuals.json"))
    # the current law on the same rows, for a side-by-side comparison
    cur = DesignLaw.load(DEFAULT_LAW)
    f, es, e = _rows(df)
    pred = np.array([cur._raw({n: row[n] for n in cur.features}, complex(row["eps_s_r"], row["eps_s_i"]))[0]
                     for _, row in df.iterrows()])
    law["compare"] = {"current_equation": cur.data["equation"], "current_fit": _errors(pred, e),
                      "current_validation": cur.data.get("validation", {}).get("law"), "user_rows": len(user)}
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump(law, fh, indent=1)
    log(f"new law: {law['equation']} | eps' {law['fit_errors']['mape_eps_r']:.2f} % mean on all rows "
        f"(current law {law['compare']['current_fit']['mape_eps_r']:.2f} %)")
    progress(1.0, "done")
    return law


def install(candidate_dir, history_dir):
    """Make a refitted law the active one; the current law is kept in history_dir/<stamp>/."""
    import shutil
    import time as _t
    data_dir = os.path.dirname(DEFAULT_LAW)
    stamp = _t.strftime("%Y%m%d-%H%M%S")
    keep = os.path.join(history_dir, stamp)
    os.makedirs(keep, exist_ok=True)
    for name in ("zeta_law.json", "zeta_law_residuals.json"):
        if os.path.isfile(os.path.join(data_dir, name)):
            shutil.copy(os.path.join(data_dir, name), os.path.join(keep, name))
    for name in ("zeta_law.json", "zeta_law_residuals.json"):
        shutil.copy(os.path.join(candidate_dir, name), os.path.join(data_dir, name))
    return stamp


def _cli():
    import argparse
    import sys
    if len(sys.argv) < 2 or sys.argv[1] != "refit":            # python -m femsolver.learn [csv] [out_dir]
        main(sys.argv[1] if len(sys.argv) > 1 else "results/design_laws/tpms_dataset.csv",
             sys.argv[2] if len(sys.argv) > 2 else "results/design_laws")
        return
    ap = argparse.ArgumentParser(description="Refit the TPMS design law on the dataset + user cell solves "
                                             "(prints PROGRESS / LOG lines, then DONE or FAILED)")
    ap.add_argument("cmd")
    ap.add_argument("--out", required=True)
    ap.add_argument("--user", default="")
    ap.add_argument("--weight", type=float, default=5.0)
    ap.add_argument("--iterations", type=int, default=150)
    ap.add_argument("--no-validate", action="store_true")
    a = ap.parse_args()
    rows = []
    if a.user and os.path.isfile(a.user):
        with open(a.user) as fh:
            rows = json.load(fh)

    def say(m):
        print("LOG " + " ".join(str(m).split()), flush=True)

    def prog(f, m):
        print(f"PROGRESS {f:.4f} {m}", flush=True)
    try:
        refit(a.out, rows, validate=not a.no_validate, weight=a.weight, niterations=a.iterations, log=say, progress=prog)
        print("DONE", flush=True)
    except Exception as exc:                                   # reported to the app, which shows it
        print("FAILED " + " ".join(str(exc).split()), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    _cli()
