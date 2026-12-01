"""GPU back end: detection, the choice between CPU and GPU, and the fall-backs (femsolver/gpu.py, linsolve.py).

No GPU is needed: a fake engine stands in for cuDSS (a SciPy factorization with a controllable speed, accuracy and
failures), so the policy is tested exactly as it runs on a real card. What is NOT covered here is cuDSS itself:
that needs the hardware (`shapespro --gpu-test` checks it on the user's machine).
"""
import contextlib
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from femsolver import gpu, linsolve  # noqa: E402


class FakeEngine:
    """cuDSS stand-in: rebuilds the matrix from the CSR data (upper triangle if symmetric) and factors it with SuperLU."""
    made = []

    def __init__(self, indptr, indices, data, n, symmetric, dtype, delay=0.0, wrong=0.0, fail_after=None):
        self.indptr, self.indices, self.n, self.symmetric = indptr, indices, n, symmetric
        self.delay, self.wrong, self.fail_after = delay, wrong, fail_after
        self.calls, self.closed = 0, False
        FakeEngine.made.append(self)
        self.refactor(data)

    def _tick(self):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("CUDA error: an illegal memory access was encountered")
        time.sleep(self.delay)

    def refactor(self, data):
        self._tick()
        U = sp.csr_matrix((np.array(data), self.indices, self.indptr), shape=(self.n, self.n))
        A = U + sp.triu(U, 1).T if self.symmetric else U
        self.lu = splu(A.tocsc())

    def solve(self, b):
        self._tick()
        x = self.lu.solve(np.asarray(b))
        return x * (1 + self.wrong)

    def close(self):
        self.closed = True


class SlowCpu:
    """The CPU factorization, made to take `delay` seconds longer per refactorization."""

    def __init__(self, impl, delay):
        self.impl, self.delay = impl, delay

    def refactor(self, A):
        time.sleep(self.delay)
        self.impl.refactor(A)

    def solve(self, b):
        return self.impl.solve(b)


@contextlib.contextmanager
def environment(factory=None, cpu_delay=0.0, min_auto=1000, engines=True):
    """Fake GPU present (factory) or no GPU libraries; thresholds lowered so small test matrices qualify."""
    real_cpu, real_min = linsolve._cpu_impl, dict(gpu.MIN_UNKNOWNS)
    saved = (gpu._FACTORY[0], dict(gpu._CACHE))
    FakeEngine.made.clear()
    gpu.MIN_UNKNOWNS.update(auto=min_auto, gpu=min_auto)
    if factory is not None:
        gpu.set_engine_factory(factory)
    else:
        gpu.set_engine_factory(None)
        gpu._CACHE["advanced"] = (None, "disabled for the test")
    if cpu_delay:
        linsolve._cpu_impl = lambda A, sym, dt, pat=None: SlowCpu(real_cpu(A, sym, dt, pat), cpu_delay)
    try:
        yield
    finally:
        linsolve._cpu_impl = real_cpu
        gpu.MIN_UNKNOWNS.update(real_min)
        gpu._FACTORY[0] = saved[0]
        gpu._CACHE.clear()
        gpu._CACHE.update(saved[1])


def factory(**kw):
    return lambda indptr, indices, data, n, sym, dt: FakeEngine(indptr, indices, data, n, sym, dt, **kw)


def matrix(side=60, symmetric=True, seed=0):
    """A complex FEM-like matrix on a side x side grid: symmetric (A = A^T), or not."""
    n = side * side
    T = sp.diags([-1, 2.2, -1], [-1, 0, 1], shape=(side, side))
    A = sp.kron(sp.eye(side), T) + sp.kron(T, sp.eye(side)) + 0.3j * sp.eye(n)
    if not symmetric:
        A = A + sp.diags(np.full(n - 1, 0.4 + 0.1j), 1) + sp.diags(np.full(n - side, 0.2j), side)   # one-sided couplings
    return sp.csr_matrix(A)


def rhs(n, k=2, seed=1):
    r = np.random.default_rng(seed)
    return r.standard_normal((n, k)) + 1j * r.standard_normal((n, k))


def _solve_twice(A, symmetric, b):
    f = linsolve.SparseFactor(A, symmetric=symmetric)
    x1 = f.solve(b)
    f.refactor(A * 1.0)
    return f, x1, f.solve(b)


def test_without_gpu_every_mode_is_the_cpu():
    A, b = matrix(), rhs(3600)
    with environment(factory=None):
        for mode in ("auto", "cpu", "gpu"):
            with gpu.use(mode) as p:
                _, x1, x2 = _solve_twice(A, True, b)
                assert linsolve.residual(A, x1, b) < 1e-10 and linsolve.residual(A, x2, b) < 1e-10
                assert p.counts == {"cpu": 1, "gpu": 0} and gpu.summary()["used"] == "cpu", (mode, p.counts)
    assert not FakeEngine.made


def test_auto_keeps_a_fast_accurate_gpu_and_remembers():
    A, b = matrix(), rhs(3600)
    logs = []
    with environment(factory(), cpu_delay=0.15):
        with gpu.use("auto", logs.append) as p:
            f, x1, x2 = _solve_twice(A, True, b)
            assert isinstance(f._impl, linsolve._Cudss), "the GPU, 0.15 s faster per factorization, wins the race"
            assert linsolve.residual(A, x1, b) < 1e-10 and linsolve.residual(A, x2, b) < 1e-10
            ev = p.events[0]
            assert ev["winner"] == "gpu" and ev["gpu_s"] < 0.8 * ev["cpu_s"] and ev["gpu_residual"] < 1e-10
            n_engines = len(FakeEngine.made)
            f2 = linsolve.SparseFactor(A, symmetric=True)               # same size class: no second race
            assert isinstance(f2._impl, linsolve._Cudss) and len(FakeEngine.made) == n_engines + 1
            assert len(p.events) == 1
            s = gpu.summary()
            assert s["used"] == "gpu" and s["requested"] == "auto" and s["decisions"][0]["winner"] == "gpu"
    assert any("using the GPU" in m for m in logs), logs


def test_auto_rejects_a_slower_gpu():
    A, b = matrix(), rhs(3600)
    with environment(factory(delay=0.2)):
        with gpu.use("auto") as p:
            f, x1, _ = _solve_twice(A, True, b)
            assert isinstance(f._impl, linsolve._Pardiso) or not isinstance(f._impl, linsolve._Cudss)
            assert p.events[0]["winner"] == "cpu" and gpu.summary()["used"] == "cpu"
            assert FakeEngine.made[0].closed, "the losing GPU factorization is released"
            assert linsolve.residual(A, x1, b) < 1e-10


def test_auto_rejects_an_inaccurate_gpu_and_forced_mode_falls_back():
    A, b = matrix(), rhs(3600)
    with environment(factory(wrong=1e-3), cpu_delay=0.15):
        with gpu.use("auto") as p:
            f, x1, _ = _solve_twice(A, True, b)
            assert not isinstance(f._impl, linsolve._Cudss) and p.events[0]["winner"] == "cpu"
            assert linsolve.residual(A, x1, b) < 1e-10
    logs = []
    with environment(factory(wrong=1e-3)):
        with gpu.use("gpu", logs.append) as p:
            f, x1, _ = _solve_twice(A, True, b)
            assert not isinstance(f._impl, linsolve._Cudss) and "inaccurate" in p.disabled
            assert linsolve.residual(A, x1, b) < 1e-10
    assert any(m.startswith("Warning: the GPU solver failed") for m in logs)


def test_gpu_that_cannot_be_created_falls_back():
    A, b = matrix(), rhs(3600)

    def broken(*a):
        raise RuntimeError("cudss: out of memory")
    logs = []
    with environment(broken):
        with gpu.use("auto", logs.append) as p:
            f, x1, _ = _solve_twice(A, True, b)
            assert not isinstance(f._impl, linsolve._Cudss) and "out of memory" in p.disabled
            assert linsolve.residual(A, x1, b) < 1e-10
    assert any("Warning" in m for m in logs)


def test_gpu_failure_during_a_sweep_is_invisible():
    """The GPU dies after a few calls: the factorization moves to the CPU and every later solve is still right."""
    A, b = matrix(), rhs(3600)
    with environment(factory(fail_after=4)):
        with gpu.use("gpu") as p:
            f = linsolve.SparseFactor(A, symmetric=True)
            assert isinstance(f._impl, linsolve._Cudss)
            for k in range(1, 5):                                      # engine calls 3..: fails inside this loop
                f.refactor(A * (1 + 0.01 * k))
                x = f.solve(b)
                assert linsolve.residual(A * (1 + 0.01 * k), x, b) < 1e-10, k
            assert not isinstance(f._impl, linsolve._Cudss) and p.disabled and "illegal memory" in p.disabled


def test_cpu_mode_and_small_systems_never_touch_the_gpu():
    A, b = matrix(), rhs(3600)
    with environment(factory()):
        with gpu.use("cpu"):
            _solve_twice(A, True, b)
        assert not FakeEngine.made
    with environment(factory(), min_auto=10**6):                        # below the size where the GPU can pay off
        with gpu.use("auto"):
            _solve_twice(A, True, b)
        assert not FakeEngine.made


def test_unsymmetric_matrices_use_the_general_path():
    A, b = matrix(symmetric=False), rhs(3600)
    with environment(factory(), cpu_delay=0.15):
        with gpu.use("auto") as p:
            f, x1, x2 = _solve_twice(A, False, b)
            assert isinstance(f._impl, linsolve._Cudss) and p.events[0]["symmetric"] is False
            assert linsolve.residual(A, x1, b) < 1e-10 and linsolve.residual(A, x2, b) < 1e-10


def test_detection_of_a_quadro_p1000():
    out = "Quadro P1000, 4096, 6.1, 551.61"
    real_smi, real_spec = gpu._smi, gpu.importlib.util.find_spec
    try:
        gpu._smi = lambda args: out if "compute_cap" in args[0] else None
        gpu.importlib.util.find_spec = lambda name, *a: None if name == "nvmath" else real_spec(name, *a)
        gpu._FACTORY[0] = None
        d = gpu.detect(refresh=True)
        assert d["present"] and d["name"] == "Quadro P1000" and d["memory_gb"] == 4.0 and d["compute_cap"] == "6.1"
        assert d["fp64"] == "limited" and d["state"] == "no_libs" and not d["usable"] and "not installed" in d["text"]
        gpu.importlib.util.find_spec = lambda name, *a: object() if name == "nvmath" else real_spec(name, *a)
        d = gpu.detect(refresh=True)
        assert d["libs"] and d["state"] == "ready" and "double-precision rate is low" in d["text"]
        gpu._smi = lambda args: "NVIDIA A100-SXM4-40GB, 40960, 8.0, 550.54" if "compute_cap" in args[0] else None
        assert gpu.detect(refresh=True)["fp64"] == "full"
        gpu._smi = lambda args: None
        d = gpu.detect(refresh=True)
        assert not d["present"] and d["state"] == "none" and "No NVIDIA GPU" in d["text"]
    finally:
        gpu._smi, gpu.importlib.util.find_spec = real_smi, real_spec
        gpu.detect(refresh=True)


def test_benchmark_reports_speed_and_accuracy():
    with environment(factory(), cpu_delay=0.05):
        r = gpu.benchmark(sizes_mm=(3.0, 2.2))
    rows = r["rows"]
    print("    " + "; ".join(f"{x['n']} unknowns: cpu {x['cpu_s']:.2f} s, gpu {x['gpu_s']:.2f} s, residuals {x['cpu_residual']:.0e} / {x['gpu_residual']:.0e}" for x in rows))
    assert len(rows) == 2 and r["ok"] and all(x["gpu_residual"] < 1e-8 for x in rows) and r["verdict"]
    with environment(factory=None):
        r = gpu.benchmark(sizes_mm=(3.0,))
        assert not r["ok"] and not r["rows"] and r["verdict"]


def test_plane_wave_study_on_the_gpu_matches_the_cpu():
    """A whole Floquet study (unsymmetric matrices, several frequencies) with the GPU forced gives the CPU's answer."""
    import trimesh
    from femsolver.floquet import floquet_study
    from femsolver.study import Material, Part, StudySettings
    box = np.asarray(trimesh.creation.box(bounds=[[0, 0, 0], [5, 5, 3]]).triangles) * 1e-3
    part = Part([(box, Material("lossy", 4.0 - 1.0j))], placement="object", fit="fill")
    kw = dict(f_min_ghz=8, f_max_ghz=12, n_freq=3, order=1, threads=2, elements_per_cell=4, adaptive=False, averaging="anisotropic")
    ref = floquet_study([part], StudySettings(compute="cpu", **kw), angles_deg=(0, 40), backing="metal")
    with environment(factory()):
        res = floquet_study([part], StudySettings(compute="gpu", **kw), angles_deg=(0, 40), backing="metal")
    err = np.abs(res["R"] - ref["R"]).max()
    print(f"    {res['unknowns']} unknowns, |dR| GPU vs CPU {err:.1e}, used {res['compute']['used']}, matrices {res['compute']['gpu_factors']}")
    assert ref["compute"]["used"] == "cpu" and res["compute"]["used"] == "gpu" and res["compute"]["gpu_factors"] >= 1
    assert err < 1e-8


def test_installed_library_folder_is_searched_for_cuda_dlls():
    """The app installs the GPU wheels into its own folder (shapespro.gpusetup), not into site-packages. nvmath loads
    cuDSS, cuBLAS and cuBLASLt through cuda.pathfinder, which searches only site.getsitepackages(): the folder must be
    listed there, or the first GPU solve fails with 'Failure finding "known cublasLt DLL"' (seen on an NVIDIA PC)."""
    import json
    import shutil
    import site
    import tempfile
    d = tempfile.mkdtemp(prefix="gpulibs_")
    old_env, old_path, old_prefixes = os.environ.get("SHAPESPRO_GPU_LIBS"), list(sys.path), list(site.PREFIXES)
    try:
        bindir = os.path.join(d, "nvidia", "cublas", "bin")
        os.makedirs(bindir)
        open(os.path.join(bindir, "cublasLt64_12.dll"), "wb").close()
        with open(os.path.join(d, "shapespro_gpu.json"), "w", encoding="utf-8") as fh:
            json.dump({"python": f"{sys.version_info[0]}.{sys.version_info[1]}"}, fh)
        os.environ["SHAPESPRO_GPU_LIBS"] = d
        assert gpu._ensure_path() == d
        assert d in sys.path and d in site.getsitepackages()
        found = [p for p in site.getsitepackages() if os.path.isfile(os.path.join(p, "nvidia", "cublas", "bin", "cublasLt64_12.dll"))]
        assert found == [d], found
        print("    the GPU library folder is in sys.path and in site.getsitepackages()")
    finally:
        sys.path[:] = old_path
        site.PREFIXES[:] = old_prefixes
        if old_env is None:
            os.environ.pop("SHAPESPRO_GPU_LIBS", None)
        else:
            os.environ["SHAPESPRO_GPU_LIBS"] = old_env
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"PASS  {name}  ({time.time() - t0:.1f} s)", flush=True)
