"""CPU cores and memory: the thread limit is applied and restored, and a problem that cannot fit in
memory stops with a clear message right after meshing instead of an allocation traceback."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from femsolver import sysinfo, threads  # noqa: E402
from femsolver.study import ProblemTooLarge, StudySettings, run_study  # noqa: E402


def test_thread_limit():
    from threadpoolctl import threadpool_info
    pools = lambda: {i["filepath"]: i["num_threads"] for i in threadpool_info()}
    before = pools()
    with threads.limit(2) as n:
        assert n == 2 and set(pools().values()) == {2} and threads.current == 2
    after = pools()                       # libraries loaded inside the block keep their own default
    assert {k: after[k] for k in before} == before
    assert threads.clamp(99) == threads.available() <= threads.MAX_THREADS and threads.clamp(0) == 1


def test_memory_known():
    avail, total = sysinfo.memory_gb()
    assert total and 0 < avail <= total


def test_too_large_stops_after_meshing():
    import femsolver.study as st
    real = sysinfo.memory_gb
    st.sysinfo.memory_gb = lambda: (1e-4, 1e-4)        # pretend the PC has 0.1 MB of RAM
    logs = []
    try:
        s = StudySettings(adaptive=False, order=1, averaging="anisotropic", n_freq=2, check_metal_backed=False, rcs_angle_points=31, placement="object", threads=1)
        block = np.array([[0, 0, 0], [5, 0, 0], [5, 5, 0], [0, 5, 0], [0, 0, 2], [5, 0, 2], [5, 5, 2], [0, 5, 2]], float) * 1e-3
        f = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
        run_study(block[f], s, log=logs.append)
        raise AssertionError("ran despite the memory check")
    except ProblemTooLarge as exc:
        print("    " + str(exc)[:110] + "...")
        assert "Too large for this PC" in str(exc) and any(m.startswith("Mesh:") for m in logs)
    finally:
        st.sysinfo.memory_gb = real


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"PASS  {name}  ({time.time() - t0:.1f} s)", flush=True)
