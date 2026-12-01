"""Instant eps_eff of a lattice part from the fitted TPMS design law (femsolver.learn).

The law (PySR, conforming cell homogenization data) gives eps along x, y and z of a sheet
TPMS cell in milliseconds, so the Material step can show it before any FEM run, and can
invert it: which solid fraction of a library cell gives a target eps' along E (y).
Library cells use the analytic family descriptors; imported cells use descriptors measured
on their triangles (porosity, interface area, genus), which only makes sense for a periodic
TPMS-like unit cell.
"""
import json
import os
import threading
import time

from . import paths  # noqa: F401  (puts femsolver on sys.path)
from femsolver import learn

LAW_PATH = os.path.join(paths.SOLVER_DIR, "femsolver", "data", "zeta_law.json")
USER_ROWS = os.path.join(paths.USER_DATA_DIR, "law_user_rows.json")   # the user's cell solves (refinements)
REFIT_DIR = os.path.join(paths.USER_DATA_DIR, "law_refit")             # the last PySR refit (a candidate law)
HISTORY_DIR = os.path.join(paths.USER_DATA_DIR, "law_history")         # laws replaced by a refit (restorable)
KIND = {"sheet": "sheet", "solid": "upper"}          # ShapeSpro library kind -> tpms.py kind
_law = None
_lock = threading.Lock()


def law():
    """The loaded DesignLaw, or None when no law has been fitted yet."""
    global _law
    with _lock:
        if _law is None and os.path.isfile(LAW_PATH):
            _law = learn.DesignLaw.load(LAW_PATH)
            _law.set_user_rows(_read_rows())
        return _law


def _read_rows():
    try:
        with open(USER_ROWS) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return []


def _write_rows(rows):
    os.makedirs(os.path.dirname(USER_ROWS), exist_ok=True)
    clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    with open(USER_ROWS + ".tmp", "w") as fh:
        json.dump(clean, fh, indent=1)
    os.replace(USER_ROWS + ".tmp", USER_ROWS)


def info():
    L = law()
    if L is None:
        return {"available": False}
    d = L.data
    return {"available": True, "equation": d["equation"], "families": d["families"], "n_rows": d["n_rows"],
            "ranges": d["ranges"], "fit_errors": d["fit_errors"], "validation": d.get("validation", {}),
            "features": d["features"], "uncertainty": L.residuals is not None,
            "user_rows": len(L.user_rows), "refine": REFINE.status(), "pysr": pysr_available(),
            "refit": REFIT.status(brief=True), "history": history()}


def warm(families=("gyroid", "schwarz_p", "diamond")):
    """Compute the cubic descriptor tables of the library families in the background."""
    def run():
        for f in families:
            try:
                learn.family_table(f, "sheet", (1.0, 1.0, 1.0))
            except Exception:
                pass
    threading.Thread(target=run, daemon=True).start()


def _descriptors(shape):
    lib = shape.extra.get("library")
    if lib:
        sf = float(shape.volume / shape.cell.prod())
        return learn.family_descriptors(lib["surface"], 1 - sf, shape.cell * 1e3, KIND.get(lib["kind"], "sheet")), lib
    desc = getattr(shape, "_law_desc", None)
    if desc is None:
        desc = shape._law_desc = learn.shape_descriptors(shape.tri, shape.cell)
    return desc, None


def predict(shape, eps, f_max_ghz=12.4, mu=None):
    """eps_eff (and mu_eff for a magnetic solid: the same static cell problem) per axis, plus
    the inputs used and warnings, for a loaded shape and solid eps, mu."""
    L = law()
    if L is None:
        return {"available": False}
    eps_s = complex(eps[0], -abs(eps[1]))
    desc, lib = _descriptors(shape)
    out = L.predict(desc, eps_s)
    warn = out["warnings"]
    if lib:
        if lib["surface"] not in L.data["families"]:
            warn.append(f"{lib['surface']} is not one of the fitted families: extrapolating")
        if lib["kind"] != "sheet":
            warn.append("the law is fitted to sheet TPMS; skeletal (solid) cells extrapolate")
    else:
        warn.append("imported cell: the law assumes a periodic sheet-TPMS-like cell (descriptors measured on the mesh)")
    r = learn.quasi_static_ratio(shape.cell * 1e3, eps_s, f_max_ghz)
    if r > 0.2:
        warn.append(f"the cell is {r:.2f} wavelengths in the solid at {f_max_ghz:g} GHz: the static eps_eff "
                    "loses accuracy, check with a full-wave run")
    mu_out = None
    if mu is not None and (mu[0] != 1 or mu[1] != 0):
        m = L.predict(desc, complex(mu[0], -abs(mu[1])))
        mu_out = [[e.real, e.imag] for e in m["eps"]]
        warn += [w.replace("eps_s_r", "mu_s_r") for w in m["warnings"] if w not in warn]
    sig = out.get("sigma") or [[None, None]] * 3
    return {"available": True, "eps": [[e.real, e.imag] for e in out["eps"]], "mu": mu_out, "zeta": out["zeta"],
            "sigma": [[float(a), float(b)] for a, b in sig], "user_weight": out.get("user_weight"),
            "wiener": [[w.real, w.imag] for w in out["wiener"]], "warnings": warn,
            "inputs": desc[0] | {"aspect": [d["aspect_E"] for d in desc], "fab": [d.get("fab_E") for d in desc]},
            "family": lib["surface"] if lib else None, "kind": lib["kind"] if lib else None,
            "validation": L.data.get("validation", {})}


def inverse(family, kind, cell_mm, eps, target, axis=1):
    """Solid fraction of a library cell for which Re(eps_axis) = target, or None."""
    L = law()
    if L is None:
        return {"available": False}
    eps_s = complex(eps[0], -abs(eps[1]))
    p = L.inverse(family, cell_mm, eps_s, float(target), axis, KIND.get(kind, "sheet"))
    if p is None:
        lo = L.predict(learn.family_descriptors(family, learn.POROSITY_GRID[-1], cell_mm), eps_s)["eps"][axis].real
        hi = L.predict(learn.family_descriptors(family, learn.POROSITY_GRID[0], cell_mm), eps_s)["eps"][axis].real
        return {"available": True, "solid_fraction": None, "reachable": [lo, hi]}
    pred = L.predict(learn.family_descriptors(family, p, cell_mm, KIND.get(kind, "sheet")), eps_s)
    return {"available": True, "solid_fraction": 1 - p, "eps": [[e.real, e.imag] for e in pred["eps"]],
            "warnings": pred["warnings"]}


# ------------------------------------------------------------- active learning ----

class _Refine:
    """One background cell solve at a time: the conforming unit-cell homogenization (the law's ground
    truth) of a library cell or of a loaded shape; the rows join the user corrections of the law."""

    def __init__(self):
        self.state, self.message, self.result, self.error = "idle", "", None, None
        self._lock = threading.Lock()

    def status(self):
        with self._lock:
            return {"state": self.state, "message": self.message, "result": self.result, "error": self.error}

    def start(self, job, label):
        with self._lock:
            if self.state == "running":
                raise RuntimeError("a cell solve is already running")
            self.state, self.message, self.result, self.error = "running", label, None, None
        threading.Thread(target=self._run, args=(job, label), daemon=True).start()

    def _run(self, job, label):
        t0 = time.time()
        try:
            rows = job()
            L = law()
            with _lock:
                all_rows = _read_rows() + rows
                _write_rows(all_rows)
                if L is not None:
                    L.set_user_rows(_read_rows())
            with self._lock:
                self.state = "done"
                self.message = f"{label}: eps_yy {rows[1]['eps_r']:.4f} - j{abs(rows[1]['eps_i']):.4f} ({time.time() - t0:.0f} s)"
                self.result = rows
        except Exception as exc:
            with self._lock:
                self.state, self.error = "failed", str(exc)


REFINE = _Refine()


def refine_library(family, kind, porosity, cell_mm, eps):
    eps_s = complex(eps[0], -abs(eps[1]))
    REFINE.start(lambda: learn.cell_solve(family, float(porosity), cell_mm, eps_s, KIND.get(kind, "sheet")),
                 f"{family} {kind}, porosity {float(porosity):.2f}")


def refine_shape(shape, eps):
    """Cell solve of a loaded periodic shape (imported or library) with the solid eps."""
    eps_s = complex(eps[0], -abs(eps[1]))

    def job():
        from femsolver.cellhom import homogenize_cell
        from femsolver.stl_lattice import lattice_from_triangles
        desc, lib = _descriptors(shape)
        lat, _ = lattice_from_triangles(shape.tri, 160)
        eff, info = homogenize_cell(lat, eps_s)
        return [{**desc[ax], "eps_s_r": eps_s.real, "tan_s": -eps_s.imag / eps_s.real,
                 "eps_r": float(eff[ax, ax].real), "eps_i": float(eff[ax, ax].imag), "axis": "xyz"[ax],
                 "family": lib["surface"] if lib else shape.name, "kind": lib["kind"] if lib else "imported",
                 "cell_mm": (shape.cell * 1e3).tolist(), "tets": int(info["tets"])} for ax in range(3)]
    REFINE.start(job, shape.name)


def suggest(eps, kind="sheet", cell_mm=(2.5, 2.5, 2.5), n=5):
    L = law()
    if L is None:
        return []
    return learn.suggest(L, complex(eps[0], -abs(eps[1])), cell_mm, KIND.get(kind, "sheet"), n=n)


def user_rows():
    return [{k: v for k, v in r.items() if not k.startswith("_")} for r in _read_rows()]


def clear_user_rows():
    L = law()
    with _lock:
        _write_rows([])
        if L is not None:
            L.set_user_rows([])


# ------------------------------------------------------------- PySR refit ----

def pysr_available():
    import importlib.util
    return importlib.util.find_spec("pysr") is not None


def _python():
    """A console-less Python for the refit process (the app may run under pythonw)."""
    import sys
    exe = sys.executable
    alt = os.path.join(os.path.dirname(exe), "python.exe")
    return alt if exe.lower().endswith("pythonw.exe") and os.path.isfile(alt) else exe


class _Refit:
    """PySR refit of the law in its own process (femsolver.learn refit): the dataset plus the user's
    cell solves, optionally validated leave-one-family-out. The result is a candidate in REFIT_DIR
    that becomes the active law only through install()."""

    def __init__(self):
        self.state, self.progress, self.message, self.log, self.result, self.error = "idle", 0.0, "", [], None, None
        self.proc = None
        self._lock = threading.Lock()
        self.started = None
        cand = os.path.join(REFIT_DIR, "summary.json")
        if os.path.isfile(cand):                              # a candidate from an earlier session
            try:
                with open(cand) as fh:
                    self.result = json.load(fh)
                self.state = "done"
                self.message = "a refitted law is waiting: use it or discard it"
            except (OSError, ValueError):
                pass

    def status(self, brief=False):
        with self._lock:
            out = {"state": self.state, "progress": self.progress, "message": self.message, "error": self.error,
                   "elapsed_s": time.time() - self.started if self.started and self.state == "running" else None,
                   "result": None if self.result is None else {k: self.result.get(k) for k in
                                                               ("equation", "complexity", "n_rows", "families", "fit_errors",
                                                                "validation", "compare", "pareto")}}
            if not brief:
                out["log"] = self.log[-40:]
            return out

    def start(self, validate=True, weight=5.0, iterations=150):
        import shutil
        import subprocess
        if not pysr_available():
            raise RuntimeError("PySR is not installed (pip install pysr); the saved law works without it")
        with self._lock:
            if self.state == "running":
                raise RuntimeError("a refit is already running")
            shutil.rmtree(REFIT_DIR, ignore_errors=True)
            os.makedirs(REFIT_DIR, exist_ok=True)
            with open(os.path.join(REFIT_DIR, "user_rows.json"), "w") as fh:
                json.dump(user_rows(), fh)
            cmd = [_python(), "-u", "-m", "femsolver.learn", "refit", "--out", REFIT_DIR,
                   "--user", os.path.join(REFIT_DIR, "user_rows.json"), "--weight", str(float(weight)),
                   "--iterations", str(int(iterations))] + ([] if validate else ["--no-validate"])
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            self.proc = subprocess.Popen(cmd, cwd=paths.SOLVER_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                                         creationflags=flags)
            self.state, self.progress, self.error, self.result = "running", 0.0, None, None
            self.message = "starting Julia and PySR (about 30 s the first time)"
            self.log = [f"Refit started: {'with' if validate else 'without'} leave-one-family-out validation, "
                        f"{len(user_rows())} rows from your cell solves (weight {weight:g}), {iterations} iterations"]
            self.started = time.time()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        proc = self.proc
        tail = []
        for line in proc.stdout:
            line = line.rstrip()
            with self._lock:
                if line.startswith("PROGRESS "):
                    _, f, *msg = line.split(" ", 2)
                    self.progress, self.message = float(f), (msg[0] if msg else "")
                elif line.startswith("LOG "):
                    self.log.append(line[4:])
                elif line.startswith("FAILED "):
                    self.error = line[7:]
                elif line and line != "DONE":
                    tail.append(line)
                    tail = tail[-8:]
        proc.wait()
        with self._lock:
            if self.state == "cancelled":
                return
            cand = os.path.join(REFIT_DIR, "summary.json")
            if proc.returncode == 0 and os.path.isfile(cand):
                with open(cand) as fh:
                    self.result = json.load(fh)
                self.state, self.progress = "done", 1.0
                self.message = f"done in {time.time() - self.started:.0f} s"
            else:
                self.state = "failed"
                self.error = self.error or ("the PySR process ended (exit code %s)%s" % (proc.returncode,
                                            (": " + " | ".join(tail[-3:])) if tail else ""))

    def cancel(self):
        with self._lock:
            if self.state != "running" or self.proc is None:
                return
            self.state, self.message = "cancelled", "stopped"
            self.proc.terminate()

    def discard(self):
        import shutil
        with self._lock:
            if self.state == "running":
                raise RuntimeError("stop the refit first")
            shutil.rmtree(REFIT_DIR, ignore_errors=True)
            self.state, self.result, self.message, self.error, self.log = "idle", None, "", None, []

    def install(self):
        global _law
        import shutil
        with self._lock:
            if self.state != "done" or self.result is None:
                raise RuntimeError("no refitted law to use")
            stamp = learn.install(REFIT_DIR, HISTORY_DIR)
            with _lock:
                _law = None                                    # reloaded (with the user rows) on next use
            shutil.rmtree(REFIT_DIR, ignore_errors=True)
            eq = self.result["equation"]
            self.state, self.result, self.message, self.log = "idle", None, f"now using {eq}", []
            return stamp


REFIT = _Refit()


def history():
    """Laws replaced by refits, newest first: [{"stamp", "equation", "n_rows"}]."""
    out = []
    if os.path.isdir(HISTORY_DIR):
        for d in sorted(os.listdir(HISTORY_DIR), reverse=True):
            f = os.path.join(HISTORY_DIR, d, "zeta_law.json")
            try:
                with open(f) as fh:
                    data = json.load(fh)
                out.append({"stamp": d, "equation": data["equation"], "n_rows": data.get("n_rows")})
            except (OSError, ValueError, KeyError):
                continue
    return out


def restore(stamp):
    """Go back to a law from the history (the current one is kept in the history too)."""
    global _law
    import re as _re
    if not _re.fullmatch(r"[0-9-]+", stamp or ""):
        raise ValueError("bad history entry")
    src = os.path.join(HISTORY_DIR, stamp)
    if not os.path.isfile(os.path.join(src, "zeta_law.json")):
        raise ValueError("no such law in the history")
    import shutil
    learn.install(src, HISTORY_DIR)
    shutil.rmtree(src, ignore_errors=True)
    with _lock:
        _law = None
