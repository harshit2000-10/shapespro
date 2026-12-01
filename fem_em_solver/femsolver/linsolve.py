"""Sparse direct solver backend.

Calls Intel MKL PARDISO directly (the library is located through pypardiso),
which gives us what pypardiso does not expose:

- complex matrices, and symmetric storage: our FEM matrices are complex
  symmetric (A = A^T, not Hermitian), so PARDISO factors only one triangle
  (mtype 6), roughly 4x less work than the 2n x 2n real equivalent form;
- separate phases: the fill-reducing ordering / symbolic analysis is done once
  per sparsity pattern and only the numeric factorization is redone when the
  values change (e.g. at every frequency of a sweep).

Without MKL, falls back to SciPy SuperLU with a reverse Cuthill-McKee ordering.

Optionally the factorization runs on an NVIDIA GPU (cuDSS, gpu.py): chosen by `gpu.POLICY` ("cpu", "gpu", or
"auto", which keeps the GPU only if it is as accurate and clearly faster on the actual matrix), and abandoned
for the CPU the moment it fails.
"""
import ctypes
import time
import weakref

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import reverse_cuthill_mckee
from scipy.sparse.linalg import splu

from . import gpu, sysinfo

try:
    import pypardiso
    _MKL = pypardiso.PyPardisoSolver().libmkl
except Exception:   # pypardiso missing, or MKL not loadable
    _MKL = None

HAVE_PARDISO = _MKL is not None

if HAVE_PARDISO:
    _pardiso = _MKL.pardiso
    _i32p = ctypes.POINTER(ctypes.c_int32)
    _pardiso.argtypes = [ctypes.POINTER(ctypes.c_int64), _i32p, _i32p, _i32p, _i32p, _i32p,
                         ctypes.c_void_p, _i32p, _i32p, _i32p, _i32p, _i32p, _i32p,
                         ctypes.c_void_p, ctypes.c_void_p, _i32p]
    _pardiso.restype = None


def _cpu_impl(A, symmetric, dtype, pattern=None):
    return _Pardiso(A, symmetric, dtype, pattern) if HAVE_PARDISO else _SuperLU(A, dtype)


class SparseFactor:
    """Factorization of a sparse matrix whose values may change but whose pattern does not.

        f = SparseFactor(A, symmetric=True)   # ordering + factorization
        x = f.solve(b)                        # b may be (n,) or (n, k)
        f.refactor(A2)                        # same pattern, new values: numeric phase only

    `symmetric=True` means A == A.T (complex symmetric allowed, not Hermitian). Runs on the CPU unless the
    GPU policy (gpu.POLICY) picks the GPU for a matrix this size; if the GPU then fails, the factorization
    moves to the CPU and the caller never notices.
    """

    def __init__(self, A, symmetric=False, pattern=None):
        """`pattern` (optional) is a matrix whose nonzero structure contains that of
        every matrix later passed to `refactor`; by default A's own structure is used."""
        A = sp.csr_matrix(A)
        self.n = A.shape[0]
        self.symmetric = symmetric
        self.dtype = np.complex128 if np.iscomplexobj(A.data) else np.float64
        self._pattern, self._A = pattern, A
        self._impl = _choose_impl(A, symmetric, self.dtype, pattern)

    def _on_cpu(self, A):
        """The GPU failed: continue on the CPU with the matrix in hand."""
        old, self._impl = self._impl, _cpu_impl(A, self.symmetric, self.dtype, self._pattern)
        _close(old)

    def refactor(self, A):
        A = sp.csr_matrix(A)
        self._A = A
        try:
            self._impl.refactor(A)
        except gpu.GpuError as exc:
            gpu.POLICY.disable(str(exc))
            self._on_cpu(A)

    def solve(self, b):
        b = np.asarray(b)
        if np.iscomplexobj(b) and self.dtype == np.float64:
            return self.solve(b.real) + 1j * self.solve(b.imag)
        try:
            return self._impl.solve(b.astype(self.dtype))
        except gpu.GpuError as exc:
            gpu.POLICY.disable(str(exc))
            self._on_cpu(self._A)
            return self._impl.solve(b.astype(self.dtype))

    def close(self):
        """Release the GPU memory now (the CPU factors are freed with the object)."""
        _close(self._impl)

    __call__ = solve


def _close(impl):
    f = getattr(impl, "close", None)
    if f:
        f()


def residual(A, x, b):
    """Relative residual |A x - b| / |b| of a solution."""
    A = sp.csr_matrix(A)
    return float(np.linalg.norm(A @ x - b) / max(np.linalg.norm(b), 1e-300))


class _Cudss:
    """The GPU implementation (cuDSS through gpu.make_engine) on a fixed sparsity pattern."""

    def __init__(self, A, symmetric, dtype, pattern=None):
        self.dtype = dtype
        self.pat = _FixedPattern(A, symmetric, dtype, pattern)
        self.pat.fill(A)
        self.eng = gpu.make_engine(self.pat.indptr, self.pat.indices, self.pat.data.copy(), self.pat.n, symmetric, dtype)

    def _guard(self, fn, *args):
        try:
            return fn(*args)
        except gpu.GpuError:
            raise
        except Exception as exc:               # noqa: BLE001 (any CUDA / driver / library failure)
            raise gpu.GpuError(f"{type(exc).__name__}: {exc}") from exc

    def refactor(self, A):
        self.pat.fill(A)
        self._guard(self.eng.refactor, self.pat.data)

    def solve(self, b):
        x = self._guard(self.eng.solve, np.asfortranarray(b, dtype=self.dtype))
        return np.ascontiguousarray(x)

    def close(self):
        try:
            self.eng.close()
        except Exception:                      # noqa: BLE001
            pass


def make_gpu_factor(A, symmetric=False, pattern=None):
    """A GPU factorization of A (raises gpu.GpuError when there is none): used by the benchmark."""
    A = sp.csr_matrix(A)
    return _Cudss(A, symmetric, np.complex128 if np.iscomplexobj(A.data) else np.float64, pattern)


def _bucket(n):
    return int(round(2 * np.log2(max(n, 2))))


def _fall_back(pol, key, reason, g, A, symmetric, dtype, pattern):
    """The GPU failed or was wrong on this matrix: remember it, release the GPU, continue on the CPU."""
    pol.decide(key, "cpu", reason=reason)
    pol.disable(reason)
    if g is not None:
        g.close()
    pol.counts["cpu"] += 1
    return _cpu_impl(A, symmetric, dtype, pattern)


def _choose_impl(A, symmetric, dtype, pattern):
    """CPU, GPU, or (auto) the faster of the two, decided once per size class by a race on this matrix."""
    pol = gpu.POLICY
    n = A.shape[0]
    if not pol.wants_gpu(n):
        pol.counts["cpu"] += 1
        return _cpu_impl(A, symmetric, dtype, pattern)
    key = (symmetric, np.dtype(dtype).name, _bucket(n))
    known = pol.decisions.get(key)
    if known == "cpu":
        pol.counts["cpu"] += 1
        return _cpu_impl(A, symmetric, dtype, pattern)
    try:
        g = _Cudss(A, symmetric, dtype, pattern)
    except gpu.GpuError as exc:
        return _fall_back(pol, key, str(exc), None, A, symmetric, dtype, pattern)
    if known == "gpu":
        pol.counts["gpu"] += 1
        return g
    rng = np.random.default_rng(7)
    b = rng.standard_normal((n, 2)).astype(dtype)
    if dtype == np.complex128:
        b = b + 1j * rng.standard_normal((n, 2))
    if pol.mode == "gpu":                      # forced: no race, but the answer must be right
        try:
            r = residual(A, g.solve(b), b)
        except gpu.GpuError as exc:
            return _fall_back(pol, key, str(exc), g, A, symmetric, dtype, pattern)
        if not np.isfinite(r) or r > gpu.RESIDUAL_OK:
            return _fall_back(pol, key, f"the GPU solution was inaccurate (residual {r:.1e})", g, A, symmetric, dtype, pattern)
        pol.decide(key, "gpu", residual=r)
        pol.log(f"Compute: GPU solver, {n:,} unknowns (residual {r:.1e}).")
        pol.counts["gpu"] += 1
        return g
    cpu = _cpu_impl(A, symmetric, dtype, pattern)
    times, res = {}, {}
    for name, impl in (("cpu", cpu), ("gpu", g)):
        try:
            t0 = time.perf_counter()
            impl.refactor(A)
            x = impl.solve(b)
            times[name] = time.perf_counter() - t0
            res[name] = residual(A, x, b)
        except gpu.GpuError as exc:
            pol.decide(key, "cpu", reason=str(exc))
            pol.disable(str(exc))
            g.close()
            pol.counts["cpu"] += 1
            return cpu
    exact = bool(np.isfinite(res["gpu"]) and res["gpu"] <= max(10 * res["cpu"], gpu.RESIDUAL_OK))
    faster = times["gpu"] < gpu.RACE_MARGIN * times["cpu"]
    win = "gpu" if exact and faster else "cpu"
    pol.decide(key, win, cpu_s=times["cpu"], gpu_s=times["gpu"], cpu_residual=res["cpu"], gpu_residual=res["gpu"])
    pol.log(f"Compute: {n:,} unknowns, refactorization + solve {times['cpu']:.2f} s on the CPU, {times['gpu']:.2f} s on the GPU"
            f"{'' if exact else ' (its answer was less accurate)'}: using the {win.upper()}.")
    if win == "gpu":
        _close(cpu)
        pol.counts["gpu"] += 1
        return g
    g.close()
    pol.counts["cpu"] += 1
    return cpu


def factorized(A, symmetric=False):
    """Factorize A once and return a function b -> A^-1 b."""
    return SparseFactor(A, symmetric).solve


def solve(A, b, symmetric=False):
    return SparseFactor(A, symmetric).solve(b)


class FactorTooLarge(MemoryError):
    """A sparse factorization that does not fit in the free memory (predicted, or PARDISO error -2)."""

    def __init__(self, n, need_gb, avail_gb):
        self.n, self.need_gb, self.avail_gb = n, need_gb, avail_gb
        need = f"needs {need_gb:.1f} GB" if need_gb else "ran out of memory"
        free = f", {avail_gb:.1f} GB free" if avail_gb else ""
        super().__init__(f"the matrix factorization ({n:,} unknowns) {need}{free}")


class _OocPolicy:
    """Out-of-core factorization (PARDISO keeps the factors in files on disk, only part of them in memory):
    "auto" (only when the in-core factors would not fit the free memory), "on" (always, at most a third of the
    in-core memory), or "off" (never: a factorization that does not fit raises FactorTooLarge). 125k unknowns,
    complex unsymmetric: 1.5 GB in core; out-of-core 1.1 GB at 4x the time, or 0.25 GB at 10x."""

    def __init__(self):
        self.mode, self.dir, self.say, self.used = "auto", None, None, []

    def note(self, n, need_gb, core_gb):
        self.used.append({"unknowns": int(n), "in_core_gb": float(need_gb), "core_gb": float(core_gb)})
        if self.say and len(self.used) == 1:
            self.say(f"Out-of-core factorization: {n:,} unknowns would need {need_gb:.1f} GB in memory; the factors are "
                     f"kept on disk ({self.dir}) with about {core_gb:.1f} GB in memory (slower, typically 3 to 10 times)")


OOC = _OocPolicy()


def _ooc_configure(core_gb):
    """Point PARDISO's out-of-core files at a private temporary folder and set its in-memory budget (MB). The folder
    must be given with a trailing separator (a file prefix such as C:/tmp/f fails with error -10 on Windows)."""
    import os
    import tempfile
    if OOC.dir is None or not os.path.isdir(OOC.dir):
        OOC.dir = tempfile.mkdtemp(prefix="shapespro_ooc_")
    os.environ["MKL_PARDISO_OOC_PATH"] = OOC.dir.replace("\\", "/").rstrip("/") + "/"
    os.environ["MKL_PARDISO_OOC_MAX_CORE_SIZE"] = str(max(64, int(core_gb * 1024)))
    os.environ["MKL_PARDISO_OOC_KEEP_FILE"] = "0"


class out_of_core:
    """with out_of_core(mode, say): the OOC policy (see _OocPolicy) for the factorizations made inside; the
    temporary folder is removed afterwards. Yields the policy (its `used` lists the out-of-core factorizations)."""

    def __init__(self, mode="auto", say=None):
        self.mode, self.say = mode if mode in ("auto", "on", "off") else "auto", say

    def __enter__(self):
        self._old = (OOC.mode, OOC.say, OOC.used)
        OOC.mode, OOC.say, OOC.used = self.mode, self.say, []
        return OOC

    def __exit__(self, *exc):
        import shutil
        OOC.mode, OOC.say, _ = self._old
        if OOC.dir:
            shutil.rmtree(OOC.dir, ignore_errors=True)        # (files still open by a live factor stay until released)
            OOC.dir = None
        return False


class _FixedPattern:
    """CSR storage of a fixed sparsity pattern into which the values of each new matrix are scattered. Symmetric
    matrices keep the upper triangle and every diagonal entry (even a zero one, as PARDISO and cuDSS require)."""

    def __init__(self, A, symmetric, dtype, pattern=None):
        self.symmetric = symmetric
        P = abs(sp.csr_matrix(pattern)) + abs(A) if pattern is not None else A
        P = sp.triu(P, format="coo") if symmetric else P.tocoo()
        if symmetric:
            d = np.arange(A.shape[0])
            P = sp.coo_matrix((np.concatenate([P.data, np.zeros(len(d), P.dtype)]),
                               (np.concatenate([P.row, d]), np.concatenate([P.col, d]))), shape=A.shape)
        P = P.tocsr()
        P.sum_duplicates()
        P.sort_indices()
        self.n = A.shape[0]
        self.indptr = P.indptr.astype(np.int32)
        self.indices = P.indices.astype(np.int32)
        rows = np.repeat(np.arange(self.n, dtype=np.int64), np.diff(self.indptr))
        self._keys = rows * self.n + self.indices
        self.data = np.zeros(len(self.indices), dtype=dtype)

    def fill(self, A):
        """Scatter the values of A into `data` (in place); A must lie within the pattern."""
        M = sp.triu(A, format="csr") if self.symmetric else A
        M = sp.csr_matrix(M)
        M.sum_duplicates()
        rows = np.repeat(np.arange(self.n, dtype=np.int64), np.diff(M.indptr))
        pos = np.searchsorted(self._keys, rows * self.n + M.indices)
        if len(pos) and (pos.max() >= len(self._keys) or np.any(self._keys[pos] != rows * self.n + M.indices)):
            raise ValueError("matrix has entries outside the factorized sparsity pattern")
        self.data[:] = 0
        self.data[pos] = M.data


class _Pardiso:
    def __init__(self, A, symmetric, dtype, pattern=None):
        self.dtype = dtype
        is_complex = dtype == np.complex128
        self.mtype = {(False, False): 11, (False, True): -2,
                      (True, False): 13, (True, True): 6}[(is_complex, symmetric)]
        self.symmetric = symmetric

        # Fixed sparsity pattern (upper triangle, full diagonal, for the symmetric types)
        self.pat = _FixedPattern(A, symmetric, dtype, pattern)
        self.n, self.indptr, self.indices, self.data = self.pat.n, self.pat.indptr, self.pat.indices, self.pat.data

        self.pt = np.zeros(64, dtype=np.int64)
        self.iparm = np.zeros(64, dtype=np.int32)
        ip = self.iparm
        ip[0] = 1                        # use the values below
        ip[1] = 2                        # METIS nested-dissection ordering
        ip[9] = 8 if symmetric else 13   # pivot perturbation 1e-8 / 1e-13
        ip[10] = 1                       # scaling      } improve accuracy of
        ip[12] = 1                       # matching     } indefinite systems
        ip[17] = -1                      # report nnz(L+U) in iparm[17]
        ip[34] = 1                       # zero-based indices
        self._finalizer = weakref.finalize(self, _release, self.pt, self.mtype)

        self._set_values(A)
        self._call(11)                   # ordering + symbolic factorization
        # PARDISO predicts its peak memory after the analysis: refuse before allocating it, or (OOC policy) keep the
        # factors on disk instead
        self.memory_gb = max(int(ip[14]), int(ip[15]) + int(ip[16])) / 2**20
        self.ooc_gb = int(ip[62]) / 2**20                 # the least memory an out-of-core factorization needs
        self.out_of_core = False
        avail = sysinfo.memory_gb()[0]
        mode = OOC.mode
        if mode == "on" or (mode == "auto" and avail and self.memory_gb > 0.9 * avail):
            if avail and self.ooc_gb > 0.9 * avail:
                raise FactorTooLarge(self.n, self.ooc_gb, avail)
            # in-core share of the factors: as much as fits (fast), "on": at most a third of what in-core would take
            core = min(self.memory_gb, 0.6 * avail) if avail else 0.5 * self.memory_gb
            if mode == "on":
                core = min(core, self.memory_gb / 3)
            _ooc_configure(max(core, 1.5 * self.ooc_gb, 0.25))
            ip[59] = 2                   # out-of-core: the factors live in files, PARDISO keeps `core` GB in memory
            self.out_of_core = True
            OOC.note(self.n, self.memory_gb, core)
        elif avail and self.memory_gb > 0.9 * avail:
            raise FactorTooLarge(self.n, self.memory_gb, avail)
        self._call(22)                   # numeric factorization

    def _set_values(self, A):
        self.pat.fill(A)

    def refactor(self, A):
        self._set_values(A)
        self._call(22)

    def solve(self, b):
        b = np.asfortranarray(b, dtype=self.dtype)
        x = np.zeros_like(b)
        nrhs = 1 if b.ndim == 1 else b.shape[1]
        self._call(33, b, x, nrhs)
        return np.ascontiguousarray(x)

    def _call(self, phase, b=None, x=None, nrhs=1):
        if b is None:
            b = x = np.zeros(self.n, dtype=self.dtype)
        err = ctypes.c_int32(0)
        i32 = ctypes.c_int32
        _pardiso(self.pt.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                 ctypes.byref(i32(1)), ctypes.byref(i32(1)), ctypes.byref(i32(self.mtype)),
                 ctypes.byref(i32(phase)), ctypes.byref(i32(self.n)),
                 self.data.ctypes.data, self.indptr.ctypes.data_as(_i32p),
                 self.indices.ctypes.data_as(_i32p), None, ctypes.byref(i32(nrhs)),
                 self.iparm.ctypes.data_as(_i32p), ctypes.byref(i32(0)),
                 b.ctypes.data, x.ctypes.data, ctypes.byref(err))
        if err.value == -2:
            raise FactorTooLarge(self.n, getattr(self, "memory_gb", None), sysinfo.memory_gb()[0])
        if err.value in (-9, -10, -11) and getattr(self, "out_of_core", False):
            raise FactorTooLarge(self.n, getattr(self, "ooc_gb", None), sysinfo.memory_gb()[0]) if err.value == -9 else \
                RuntimeError(f"out-of-core factorization: {'cannot open' if err.value == -10 else 'cannot read or write'} "
                             f"its files in {OOC.dir} (error {err.value}: is the disk full?)")
        if err.value != 0:
            raise RuntimeError(f"PARDISO phase {phase} failed with error {err.value}")


def _release(pt, mtype):
    if not pt.any():
        return
    err = ctypes.c_int32(0)
    i32 = ctypes.c_int32
    dummy = np.zeros(1)
    idx = np.zeros(1, dtype=np.int32)
    _pardiso(pt.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), ctypes.byref(i32(1)), ctypes.byref(i32(1)),
             ctypes.byref(i32(mtype)), ctypes.byref(i32(-1)), ctypes.byref(i32(1)), dummy.ctypes.data,
             idx.ctypes.data_as(_i32p), idx.ctypes.data_as(_i32p), None, ctypes.byref(i32(1)),
             np.zeros(64, dtype=np.int32).ctypes.data_as(_i32p), ctypes.byref(i32(0)),
             dummy.ctypes.data, dummy.ctypes.data, ctypes.byref(err))


class _SuperLU:
    def __init__(self, A, dtype):
        self.perm = reverse_cuthill_mckee((A != 0).tocsr(), symmetric_mode=True)
        self.refactor(A)

    def refactor(self, A):
        self.lu = splu(A[self.perm][:, self.perm].tocsc(), permc_spec="NATURAL")

    def solve(self, b):
        y = self.lu.solve(b[self.perm])
        x = np.empty_like(y)
        x[self.perm] = y
        return x
