"""Check whether the ShapeSpro FEM can use all CPU cores on this PC.  Run:  python tools/check_threads.py"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fem_em_solver"))
print("Python", sys.version.split()[0], "| logical CPUs:", os.cpu_count())
for k in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    if os.environ.get(k):
        print(f"  WARNING: {k}={os.environ[k]} is set and limits the threads")
for mod in ("psutil", "threadpoolctl", "pypardiso"):
    try:
        __import__(mod)
        print(f"  {mod:14s} OK")
    except Exception as e:                                         # noqa: BLE001
        print(f"  {mod:14s} MISSING ({e.__class__.__name__}: {e})  ->  pip install {mod}")
from femsolver import linsolve, threads                            # noqa: E402
print("physical cores the solver will use:", threads.available())
print("MKL PARDISO (multi-threaded solver):", "YES" if linsolve.HAVE_PARDISO else
      "NO -> falls back to SciPy SuperLU, single-threaded and much slower")
try:
    from threadpoolctl import threadpool_info
    for p in threadpool_info():
        print(f"  thread pool {p['internal_api']:9s} {p['num_threads']:3d} threads  ({os.path.basename(p['filepath'])})")
except Exception:                                                  # noqa: BLE001
    pass
if linsolve.HAVE_PARDISO:                                          # quick timing: 1 core vs all cores
    import numpy as np
    import scipy.sparse as sp
    n = 60
    I = sp.identity(n)
    L = sp.diags([-1, 2, -1], [-1, 0, 1], (n, n), dtype=float)
    A = (sp.kron(sp.kron(L, I), I) + sp.kron(sp.kron(I, L), I) + sp.kron(sp.kron(I, I), L)).tocsr().astype(complex)
    for k in (1, threads.available()):
        with threads.limit(k):
            t = time.time()
            linsolve.SparseFactor(A, symmetric=True).solve(np.ones(A.shape[0]))
            print(f"  factor {A.shape[0]:,} unknowns on {k:2d} core(s): {time.time() - t:.2f} s")
