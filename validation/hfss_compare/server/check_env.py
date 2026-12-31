"""Checks the Python environment, then solves a slab with a known answer (about a minute). Exit code 0 = ready."""
import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "fem_em_solver")]
os.environ.setdefault("SHAPESPRO_HOME", os.path.join(HERE, "home"))
os.environ.setdefault("MPLBACKEND", "Agg")
missing = []
for m in ("numpy", "scipy", "matplotlib", "pandas", "openpyxl", "sympy", "gmsh", "trimesh", "skimage", "pypardiso"):
    try:
        importlib.import_module(m)
    except Exception as e:                      # gmsh raises OSError where a system library is missing
        missing.append(f"{m}: {type(e).__name__} {e}")
if missing:
    print("NOT READY. pip install -r requirements.txt\n  " + "\n  ".join(missing))
    sys.exit(1)
import numpy as np                              # noqa: E402
import trimesh                                  # noqa: E402
from femsolver import layered_sparams           # noqa: E402
from femsolver.study import Material, Part, StudySettings, run_study      # noqa: E402

eps = 8 - 4j
tri = np.asarray(trimesh.creation.box(bounds=[[0, 0, 0], [10, 10, 3]]).triangles) * 1e-3
s = StudySettings(n_freq=3, check_metal_backed=False, field_maps=False, rcs_angle_points=21, threads=4)
r = run_study([Part([(tri, Material("slab", eps))], placement="object", fit="fill")], s)
s11, s21 = layered_sparams(r["freqs"], 22.86e-3, [(3e-3, eps, 1)])
err = max(np.abs(r["S"][:, 0, 0] - s11).max(), np.abs(r["S"][:, 1, 0] - s21).max())
print(f"slab check: max |dS| against the exact solution {err:.5f} ({'OK' if err < 0.005 else 'WRONG'}), {r['elapsed_s']:.0f} s")
sys.exit(0 if err < 0.005 else 1)
