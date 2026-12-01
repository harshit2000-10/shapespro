"""How many CPU cores a study may use.

One limit covers every parallel part of the solver: MKL PARDISO (the sparse factorizations,
by far the largest share of a run), the BLAS libraries behind NumPy and SciPy (OpenBLAS,
OpenMP).

    with threads.limit(4):
        run_study(...)
"""
import contextlib
import os

MAX_THREADS = 64                    # upper limit offered by the interface (the PC's physical cores decide)
current = 1                         # the active limit


def physical_cores():
    """Physical CPU cores (hyper-threads do not speed up the factorizations: on a 14-core / 18-thread Core Ultra 5
    125H a 226k-unknown WR-90 factorization took 6.7 s on 14 threads and 7.2 s on 18)."""
    try:
        import psutil
        n = psutil.cpu_count(logical=False)
    except Exception:                        # noqa: BLE001 - psutil missing or the count unknown
        n = None
    return n or os.cpu_count() or 1


def available():
    """Largest core count a study may ask for on this machine: its physical cores."""
    return max(1, min(MAX_THREADS, physical_cores()))


def clamp(n):
    try:
        n = int(n)
    except (TypeError, ValueError):
        n = available()
    return max(1, min(n, available()))


@contextlib.contextmanager
def limit(n):
    """Run the block with at most n threads in MKL and the BLAS/OpenMP pools."""
    global current
    n = clamp(n)
    old_mkl = None
    try:                                     # threadpoolctl sets (and restores) MKL, OpenBLAS and OpenMP
        from threadpoolctl import threadpool_limits
        pools = threadpool_limits(limits=n)
    except ImportError:                      # without it, at least the PARDISO threads
        pools = contextlib.nullcontext()
        from .linsolve import _MKL
        if _MKL is not None:
            old_mkl = _MKL.MKL_Get_Max_Threads()
            _MKL.MKL_Set_Num_Threads(n)
    old_current, current = current, n
    try:
        with pools:
            yield n
    finally:
        current = old_current
        if old_mkl is not None:
            from .linsolve import _MKL
            _MKL.MKL_Set_Num_Threads(old_mkl)


def environment(n):
    """Environment variables that limit a new process's thread pools from its first import."""
    n = str(clamp(n))
    return {k: n for k in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
