"""Run the ShapeSpro side of the comparison on a server. Restartable: finished jobs are skipped.

    python run_all.py --procs 4 --threads 12           the small and medium jobs, 4 at a time
    python run_all.py --big --threads 48               the whole-lattice jobs, one at a time with all cores
    python run_all.py --list                           what is done, what is left

Each job is its own process with its own log in logs/, so one failure or a full memory does not stop the others.
"""
import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "validation", "hfss_compare")
sys.path.insert(0, WORK)
from cases import CASES  # noqa: E402

SMALL = [(n, m) for n, c in CASES.items() for m in (("layer", "cell") if c["kind"] == "tpms" else ("cell" if c["model"] == "cell" else "layer",))]
BIG = [(n, "whole") for n in ("L1_P5_pla", "L2_P5_carbon", "L3_P5_carbon_1p", "L4_P2_carbon")]
EXTRA = [("G1_gyroid_carbon", "whole")]            # no symmetry: by far the largest


def result(job):
    p = os.path.join(WORK, "runs", job[0], f"shapespro_{job[1]}_fine.json")
    return json.load(open(p)) if os.path.exists(p) else None


def go(job, threads):
    if result(job):
        return job, 0, 0.0
    env = dict(os.environ, SS_THREADS=str(threads), OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), MPLBACKEND="Agg",
               SHAPESPRO_HOME=os.path.join(HERE, "home"))
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    t = time.time()
    with open(os.path.join(HERE, "logs", "_".join(job) + ".log"), "w") as fh:
        rc = subprocess.run([sys.executable, "run_shapespro.py", job[0], "--" + job[1], "--fine"], cwd=WORK, env=env, stdout=fh,
                            stderr=subprocess.STDOUT).returncode
    return job, rc if result(job) else rc or 1, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--big", action="store_true", help="the whole-lattice jobs")
    ap.add_argument("--gyroid", action="store_true", help="with --big: also the whole gyroid sample (hundreds of GB)")
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for j in SMALL + BIG + EXTRA:
            r = result(j)
            print(f"{'done' if r else '-':5s} {j[0]:20s} {j[1]:6s}" + (f" {r['unknowns']:>10,} unknowns {r['seconds']:7.0f} s  bar {r['mesh_bar_S11']}" if r else ""))
        return 0
    jobs = (BIG + (EXTRA if a.gyroid else [])) if a.big else SMALL
    bad = 0
    with cf.ThreadPoolExecutor(1 if a.big else a.procs) as ex:
        for job, rc, s in ex.map(lambda j: go(j, a.threads), jobs):
            bad += rc != 0
            print(f"{'ok    ' if rc == 0 else 'FAILED'} {job[0]} {job[1]} {s:.0f} s" + ("" if rc == 0 else f"  see logs/{job[0]}_{job[1]}.log"), flush=True)
    print(f"{len(jobs) - bad} of {len(jobs)} jobs have a result", flush=True)
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
