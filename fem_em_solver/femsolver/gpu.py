"""Optional GPU acceleration of the sparse direct solve (NVIDIA cuDSS through nvmath-python).

ShapeSpro runs everywhere: without an NVIDIA GPU, without the GPU libraries, or with a GPU that is
slower than the CPU, every study uses the CPU solver (Intel MKL PARDISO) exactly as before. The GPU
is used only when it is present, its libraries are installed, and it proves itself on the actual problem.

Why the GPU is not simply "on". The cost of a study is the factorization of a large sparse complex
matrix in double precision. That is irregular work whose speed on a GPU depends on the card's
double-precision rate: data-centre cards (A100, H100, V100) run FP64 at half the single-precision rate,
but most workstation and gaming cards (Quadro P1000, RTX) run it at 1/32 to 1/64, which a multi-core
CPU matches or beats. So the choice is measured, not assumed:

  compute = "cpu"   never use the GPU
  compute = "gpu"   use it for every system of at least GPU_MIN unknowns (a residual check guards the answer)
  compute = "auto"  (default) the first factorization of each size is done by both: the GPU is kept
                    only if its solution is as accurate and the refactorization + solve is at least
                    1 / RACE_MARGIN times faster; otherwise the CPU is kept

Whatever the mode, a GPU failure (no memory, driver error, wrong answer) falls back to the CPU for the rest
of the run, with a warning in the log, and the study completes.

Components: `detect()` (nvidia-smi, no CUDA needed), `NvmathSolver` (cuDSS on one fixed sparsity
pattern), `POLICY` / `use()` (per-run mode and decisions), `benchmark()` (self-test and CPU/GPU timing
on real waveguide matrices; `shapespro --gpu-test`).

Installing the optional libraries (NVIDIA driver with CUDA 12 support, then):
    pip install "nvmath-python[cu12]"
In the installed (frozen) app, install into %LOCALAPPDATA%\\ShapeSpro\\gpu with the same Python version as the
app (3.14): pip install --target "%LOCALAPPDATA%\\ShapeSpro\\gpu" "nvmath-python[cu12]"
"""
import contextlib
import importlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

MIN_UNKNOWNS = {"auto": 40_000, "gpu": 2_000}   # smaller systems: transfers and launches cost more than the solve
RACE_MARGIN = 0.8                                 # auto: the GPU must take less than this fraction of the CPU's time
RESIDUAL_OK = 1e-8                                # |A x - b| / |b| accepted from the GPU (and 10x the CPU's)
FULL_FP64 = re.compile(r"\b(P100|V100|GV100|A100|GA100|H100|H200|GH200|B100|B200|GB200)\b", re.I)


class GpuError(RuntimeError):
    """The GPU solver could not be created or failed; the study continues on the CPU."""


# ------------------------------------------------------------------------------ libraries
def libs_dir():
    """Folder of the optional GPU libraries of the installed app (pip --target, or the app's own installer,
    shapespro.gpusetup), or None. A folder the app's installer made says which Python it is for (shapespro_gpu.json);
    it is used only by that Python version (from source too), since its extension modules are compiled for it."""
    d = os.environ.get("SHAPESPRO_GPU_LIBS") or os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"),
                                                               "ShapeSpro", "gpu")
    if not os.path.isdir(d):
        return None
    try:
        with open(os.path.join(d, "shapespro_gpu.json"), encoding="utf-8") as fh:
            want = str(json.load(fh).get("python", ""))
        return d if want == f"{sys.version_info[0]}.{sys.version_info[1]}" else None
    except (OSError, ValueError):                            # a hand-made pip --target folder: as before
        return d if (os.environ.get("SHAPESPRO_GPU_LIBS") or getattr(sys, "frozen", False)) else None


def _pth(d):
    """Process the folder's .pth files as site.addsitedir does (pywin32 adds its folders and DLLs this way): lines
    are folders to add, or 'import ...' lines to run."""
    for name in sorted(f for f in os.listdir(d) if f.endswith(".pth")):
        try:
            with open(os.path.join(d, name), encoding="utf-8") as fh:
                lines = fh.read().splitlines()
        except OSError:
            continue
        for line in lines:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith(("import ", "import\t")):
                try:
                    exec(line, {})                              # noqa: S102 - the .pth semantics (files we installed)
                except Exception:                               # noqa: BLE001 - a broken .pth must not stop the app
                    pass
                continue
            p = os.path.join(d, line)
            if os.path.isdir(p) and p not in sys.path:
                sys.path.append(p)


def _ensure_path():
    d = libs_dir()
    if d and d not in sys.path:
        sys.path.append(d)
        _pth(d)
        # cuda.pathfinder (which nvmath uses to load cuDSS, cuBLAS, cuBLASLt, ...) looks for the wheels' DLLs only under
        # site.getsitepackages(), which lists every entry of site.PREFIXES and its Lib\site-packages: without this the
        # folder is not searched and the first GPU solve fails with 'Failure finding "known cublasLt DLL"'
        import site
        if d not in site.PREFIXES:
            site.PREFIXES.append(d)
        for root, _dirs, files in os.walk(d):               # nvidia/<lib>/bin holds the CUDA DLLs on Windows
            if os.name == "nt" and os.path.basename(root) == "bin" and any(f.lower().endswith(".dll") for f in files):
                try:
                    os.add_dll_directory(root)
                except OSError:
                    pass
    return d


def _nvmath():
    """(nvmath.sparse.advanced, None) or (None, reason). Imported once; the import itself does not touch the GPU."""
    if "advanced" in _CACHE:
        return _CACHE["advanced"]
    _ensure_path()
    try:
        out = (importlib.import_module("nvmath.sparse.advanced"), None)
    except Exception as exc:                                  # noqa: BLE001 (missing package, DLLs, old version)
        out = (None, f"{type(exc).__name__}: {exc}")
    _CACHE["advanced"] = out
    return out


_CACHE = {}
_FACTORY = [None]          # tests, or another back end: callable(indptr, indices, data, n, symmetric, dtype) -> engine


def set_engine_factory(factory):
    """Replace the GPU engine (a fake one in tests). None restores the nvmath engine."""
    _FACTORY[0] = factory
    _CACHE.pop("detect", None)


# ------------------------------------------------------------------------------ detection
def _smi(args):
    exe = shutil.which("nvidia-smi") or next((p for p in (r"C:\Windows\System32\nvidia-smi.exe",
                                                           r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe") if os.path.isfile(p)), None)
    if not exe:
        return None
    try:
        r = subprocess.run([exe] + args, capture_output=True, text=True, timeout=10,
                           creationflags=0x08000000 if os.name == "nt" else 0)           # CREATE_NO_WINDOW
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None


def _other_adapters():
    """Names of the display adapters Windows reports (Intel, AMD, ...), to say which GPU the PC has when it is not
    an NVIDIA one; [] elsewhere or when unknown."""
    if os.name != "nt":
        return []
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_VideoController).Name"],
                           capture_output=True, text=True, timeout=15, creationflags=0x08000000)
    except (OSError, subprocess.SubprocessError):
        return []
    names = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip()]
    return [n for n in names if "nvidia" not in n.lower() and "basic display" not in n.lower()]


def detect(refresh=False):
    """What GPU hardware and libraries this computer has. Cheap (one nvidia-smi call, no CUDA initialisation).
    {present, name, memory_gb, compute_cap, driver, fp64, libs, usable, state, text}"""
    if not refresh and "detect" in _CACHE:
        return _CACHE["detect"]
    info = {"present": False, "name": None, "memory_gb": None, "compute_cap": None, "driver": None, "fp64": None,
            "gpus": [], "libs": False, "usable": False, "state": "none", "text": "No NVIDIA GPU found: studies run on the CPU."}
    out = _smi(["--query-gpu=name,memory.total,compute_cap,driver_version", "--format=csv,noheader,nounits"]) \
        or _smi(["--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"])
    if out:
        rows = [[c.strip() for c in line.split(",")] for line in out.splitlines()]
        info["gpus"] = [r[0] for r in rows]
        r = rows[0]
        info["present"], info["name"] = True, r[0]
        try:
            info["memory_gb"] = round(float(r[1]) / 1024, 1)
        except (ValueError, IndexError):
            pass
        info["compute_cap"] = r[2] if len(r) == 4 else None
        info["driver"] = r[-1]
        info["fp64"] = "full" if FULL_FP64.search(r[0]) else "limited"
    if not info["present"]:                     # name the GPU the PC does have, and why it cannot do the solve
        others = _other_adapters()
        info["others"] = others
        if others:
            info["text"] = (f"No NVIDIA GPU: this PC has {' and '.join(others)}. The GPU solver needs an NVIDIA GPU with CUDA "
                            "(it factors double-precision complex matrices with cuDSS); there is no such solver for integrated "
                            "Intel or AMD graphics, which also have little or no double-precision speed. Studies run on the CPU "
                            "(Intel MKL PARDISO), which is the fastest choice on this PC.")
    if _FACTORY[0] is not None:
        info["libs"], info["usable"], info["state"] = True, True, "ready"
        info["text"] = "GPU solver engine installed (test)."
    elif info["present"]:
        _ensure_path()
        info["libs"] = importlib.util.find_spec("nvmath") is not None
        label = f"NVIDIA {info['name']}" + (f", {info['memory_gb']:g} GB" if info["memory_gb"] else "")
        try:                                     # the CUDA 12 libraries need driver R528 or newer on Windows (R525 on Linux)
            old_driver = float(str(info["driver"]).split(".")[0]) < (528 if os.name == "nt" else 525)
        except ValueError:
            old_driver = False
        info["driver_ok"] = not old_driver
        if not info["libs"]:
            info["state"] = "no_libs"
            info["text"] = (f"{label} found, but the GPU solver library (nvmath-python) is not installed: studies run on the CPU. "
                            "Install it with “Install GPU support” below (no Python needed), or pip install "
                            "\"nvmath-python[cu12]\" when running from source.")
        else:
            info["usable"], info["state"] = True, "ready"
            slow = " Its double-precision rate is low, so Auto will use the GPU only if the test shows it is faster." \
                if info["fp64"] == "limited" else ""
            info["text"] = f"{label} found, GPU solver installed.{slow}"
        if old_driver:
            info["text"] += (f" Its driver ({info['driver']}) is older than the CUDA 12 libraries need (R528 or newer): update the "
                             "NVIDIA driver, or the GPU solver will fail and studies fall back to the CPU.")
    _CACHE["detect"] = info
    return info


def available():
    """True when a GPU solve can be tried: hardware and libraries present, and the library imports."""
    if _FACTORY[0] is not None:
        return True
    d = detect()
    return bool(d["present"] and d["libs"] and _nvmath()[0] is not None)


def refresh():
    """Look again (the user installed the GPU libraries or a driver while the app was open)."""
    importlib.invalidate_caches()
    _CACHE.pop("advanced", None)
    return detect(refresh=True)


# ------------------------------------------------------------------------------ the engine
class NvmathSolver:
    """cuDSS sparse direct solver (nvmath.sparse.advanced.DirectSolver) on one fixed CSR pattern.

    symmetric: `data` holds the UPPER triangle of a complex (or real) symmetric matrix, as cuDSS expects
    (matrix type SYMMETRIC, view UPPER, LDL^T); otherwise the full matrix (general LU). The factors stay on
    the GPU; with hybrid=True cuDSS keeps them in host memory and streams them (slower, for GPUs whose memory
    is too small).
    """

    def __init__(self, indptr, indices, data, n, symmetric, dtype, hybrid=False):
        sparse, why = _nvmath()
        if sparse is None:
            raise GpuError(f"the GPU solver library is not available ({why})")
        import scipy.sparse as sp
        self.n, self.dtype = n, dtype
        self.A = sp.csr_matrix((np.array(data, dtype=dtype), np.asarray(indices, np.int32), np.asarray(indptr, np.int32)),
                               shape=(n, n))
        opts = sparse.DirectSolverOptions(
            sparse_system_type=sparse.DirectSolverMatrixType.SYMMETRIC if symmetric else sparse.DirectSolverMatrixType.GENERAL,
            sparse_system_view=sparse.DirectSolverMatrixViewType.UPPER if symmetric else sparse.DirectSolverMatrixViewType.FULL)
        exe = sparse.ExecutionCUDA(device_id=0, hybrid_memory_mode_options=sparse.HybridMemoryModeOptions(hybrid_memory_mode=bool(hybrid)))
        self.solver = sparse.DirectSolver(self.A, np.zeros((n, 1), dtype=dtype, order="F"), options=opts, execution=exe)
        self.solver.plan()                    # reordering and symbolic factorization, once
        self.solver.factorize()

    def refactor(self, data):
        self.A.data[:] = data
        self.solver.reset_operands(a=self.A)
        self.solver.factorize()               # numerical values changed: factorize again, same plan

    def solve(self, b):
        b = np.asarray(b, dtype=self.dtype)
        cols = b.reshape(self.n, -1)
        out = np.empty_like(cols)
        for j in range(cols.shape[1]):        # one right-hand side at a time (the solver is bound to one column)
            self.solver.reset_operands(b=np.asfortranarray(cols[:, j:j + 1]))
            out[:, j] = np.asarray(self.solver.solve()).reshape(-1)
        return out.reshape(b.shape)

    def close(self):
        try:
            self.solver.free()
        except Exception:                      # noqa: BLE001
            pass


def _is_memory_error(exc):
    m = f"{type(exc).__name__} {exc}".lower()
    return "memory" in m or "alloc" in m


def make_engine(indptr, indices, data, n, symmetric, dtype):
    """A GPU engine for the pattern (device memory first, then host-streamed factors), or GpuError."""
    if _FACTORY[0] is not None:
        try:
            return _FACTORY[0](indptr, indices, data, n, symmetric, dtype)
        except GpuError:
            raise
        except Exception as exc:               # noqa: BLE001
            raise GpuError(f"{type(exc).__name__}: {exc}") from exc
    try:
        return NvmathSolver(indptr, indices, data, n, symmetric, dtype)
    except GpuError:
        raise
    except Exception as exc:                   # noqa: BLE001
        if not _is_memory_error(exc):
            raise GpuError(f"{type(exc).__name__}: {exc}") from exc
        try:                                   # the factors do not fit in the GPU's memory: stream them from the host
            return NvmathSolver(indptr, indices, data, n, symmetric, dtype, hybrid=True)
        except Exception as exc2:              # noqa: BLE001
            raise GpuError(f"out of GPU memory ({type(exc2).__name__}: {exc2})") from exc2


# ------------------------------------------------------------------------------ policy of a run
class _Policy:
    def __init__(self):
        self.reset("auto", None)

    def reset(self, mode, log):
        if mode not in ("auto", "cpu", "gpu"):
            mode = "auto"
        self.mode, self.log = mode, log or (lambda msg: None)
        self.decisions, self.events, self.disabled = {}, [], None
        self.counts = {"cpu": 0, "gpu": 0}
        self.depth = 0

    def min_unknowns(self):
        return MIN_UNKNOWNS.get(self.mode, MIN_UNKNOWNS["auto"])

    def wants_gpu(self, n):
        return self.mode != "cpu" and not self.disabled and n >= self.min_unknowns() and available()

    def disable(self, reason):
        if not self.disabled:
            self.disabled = reason
            self.log(f"Warning: the GPU solver failed ({reason}); the rest of the study runs on the CPU.")

    def decide(self, key, winner, **info):
        self.decisions[key] = winner
        self.events.append({"n": key[2], "symmetric": key[0], "winner": winner, **info})


POLICY = _Policy()


@contextlib.contextmanager
def use(mode, log=None):
    """Run a study with the compute mode "auto" / "cpu" / "gpu" (nested use keeps the outer policy)."""
    global POLICY
    if POLICY.depth:
        POLICY.depth += 1
        try:
            yield POLICY
        finally:
            POLICY.depth -= 1
        return
    outer = POLICY
    POLICY = _Policy()
    POLICY.reset(mode, log)
    POLICY.depth = 1
    try:
        yield POLICY
    finally:
        POLICY = outer


def summary():
    """What this run used, for the results: {requested, used, gpu, decisions, disabled}."""
    p = POLICY
    d = detect()
    used = "gpu" if p.counts["gpu"] and not p.counts["cpu"] else "cpu" if not p.counts["gpu"] else "mixed"
    return {"requested": p.mode, "used": used, "gpu": d["name"] if d["present"] or _FACTORY[0] else None,
            "gpu_factors": p.counts["gpu"], "cpu_factors": p.counts["cpu"], "decisions": p.events, "disabled": p.disabled}


# ------------------------------------------------------------------------------ self-test and benchmark
def _waveguide_matrices(sizes_mm):
    """(n, K) of a WR-90 guide section at element sizes: the complex symmetric bordered FEM matrices the study factors."""
    from .mesh import box_mesh, grid_coords
    from .waveguide import RectWaveguide
    a, b, L = 0.02286, 0.01016, 0.03
    for h in sizes_mm:
        h *= 1e-3
        mesh = box_mesh(grid_coords([0, a], h), grid_coords([0, b], h), grid_coords([0, L], h))
        wg = RectWaveguide(mesh, eps_r=1.0, port_modes=3)
        K, _ = wg._system(10e9)                      # bordered by the higher port modes: larger than n_free
        yield K.shape[0], K.tocsr()


def benchmark(sizes_mm=(1.6, 1.1, 0.8), progress=None):
    """Self-test and timing on real waveguide matrices, CPU against GPU, factorization + two right-hand sides.
    Returns {detect, rows, ok, verdict}; each row has n, cpu_s, gpu_s, speedup, residuals, error."""
    from . import linsolve
    say = progress or (lambda msg: None)
    info = detect(refresh=True)
    rows = []
    res = {"detect": info, "rows": rows, "ok": False, "verdict": ""}
    if not available():
        res["verdict"] = info["text"] if not info["present"] or not info["libs"] else \
            f"The GPU solver library could not be loaded: {_nvmath()[1]}"
        return res
    rng = np.random.default_rng(3)
    for n, K in _waveguide_matrices(sizes_mm):
        row = {"n": n, "cpu_s": None, "gpu_s": None, "speedup": None, "cpu_residual": None, "gpu_residual": None, "error": None}
        rows.append(row)
        b = rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2))
        say(f"{n:,} unknowns: CPU")
        try:
            with use("cpu"):
                cpu = linsolve.SparseFactor(K, symmetric=True)
                t0 = time.perf_counter()
                cpu.refactor(K)
                x = cpu.solve(b)
                row["cpu_s"] = time.perf_counter() - t0
                row["cpu_residual"] = linsolve.residual(K, x, b)
        except MemoryError as exc:
            row["error"] = f"CPU: {exc}"
        say(f"{n:,} unknowns: GPU")
        try:
            g = linsolve.make_gpu_factor(K, symmetric=True)
            t0 = time.perf_counter()
            g.refactor(K)
            x = g.solve(b)
            row["gpu_s"] = time.perf_counter() - t0
            row["gpu_residual"] = linsolve.residual(K, x, b)
            g.close()
        except GpuError as exc:
            row["error"] = f"GPU: {exc}"
            break                                  # larger systems will not fit either
        if row["cpu_s"] and row["gpu_s"]:
            row["speedup"] = row["cpu_s"] / row["gpu_s"]
    good = [r for r in rows if r["gpu_s"] is not None]
    res["ok"] = bool(good) and all(r["gpu_residual"] is not None and r["gpu_residual"] <= max(10 * (r["cpu_residual"] or 0), RESIDUAL_OK)
                                   for r in good)
    last = good[-1] if good else None
    if not good:
        res["verdict"] = "The GPU solver did not run: " + (rows[-1]["error"] if rows and rows[-1]["error"] else "no result") + ". Studies use the CPU."
    elif not res["ok"]:
        res["verdict"] = "The GPU answer did not match the CPU's: the GPU will not be used."
    elif last["speedup"] and last["speedup"] >= 1 / RACE_MARGIN:
        res["verdict"] = (f"The GPU is {last['speedup']:.1f}x faster at {last['n']:,} unknowns: Auto will use it for systems of "
                          f"{MIN_UNKNOWNS['auto']:,} unknowns and more.")
    else:
        res["verdict"] = (f"The GPU is {(last['speedup'] or 0):.2f}x the speed of the CPU at {last['n']:,} unknowns: not faster, so Auto "
                          "uses the CPU. A card with a high double-precision rate (A100, H100, V100) would change this.")
    return res
