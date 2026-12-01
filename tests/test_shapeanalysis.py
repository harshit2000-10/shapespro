"""Shape analysis (shapeanalysis.py) against shapes with known answers: wall thickness of a plate
and a sphere, tortuosity of straight and 45-degree channels, porosity and genus of a sheet gyroid."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shapespro import shapeanalysis as sa  # noqa: E402
from shapespro.shapes import library_shape  # noqa: E402


def _origin(tri):
    tri = np.array(tri)
    tri -= tri.reshape(-1, 3).min(0)
    return tri, tri.reshape(-1, 3).max(0)


def test_tortuosity_of_channels():
    h = np.full(3, 1e-4)
    straight = np.zeros((40, 40, 40), bool)
    straight[10:20, 10:20, :] = True
    assert abs(sa._geometric(straight, h, 2) - 1) < 1e-9 and sa._geometric(straight, h, 0) is None
    ratio, tau = sa._diffusive(straight, h, 2)
    assert abs(ratio - 0.0625) < 1e-6 and abs(tau - 1) < 1e-4
    slanted = np.zeros((60, 20, 60), bool)
    for z in range(60):
        slanted[max(0, z - 6):z + 6, :, z] = True
    _, tau = sa._diffusive(slanted, h, 2)
    assert abs(tau - 2) < 0.03, tau                    # 1 / cos^2(45 deg)


def test_plate_and_sphere():
    import trimesh
    tri, cell = _origin(trimesh.creation.box((10e-3, 10e-3, 2e-3)).triangles)
    r = sa.analyse(tri, cell, periodic=False)
    assert r["porosity"] < 1e-9 and abs(r["wall"]["mean_mm"] - 2) < 0.1 and r["genus"] == 0
    assert all(abs(t["diffusive"] - 1) < 1e-6 for t in r["tortuosity"]["solid"])
    tri, cell = _origin(trimesh.creation.icosphere(5, 2e-3).triangles)
    r = sa.analyse(tri, cell, periodic=False)
    assert abs(r["wall"]["max_mm"] - 4) < 0.15 and abs(r["porosity"] - (1 - np.pi / 6)) < 0.01
    assert r["solid_bodies"] == 1 and r["closed_pores"] == 0 and r["genus"] == 0


def test_sheet_gyroid():
    sh = library_shape("gyroid", "sheet", 0.3, 5.0)
    r = sa.analyse(sh.tri, sh.cell, periodic=True, watertight=sh.watertight)
    print(f"    porosity {r['porosity']:.3f}, wall {r['wall']['mean_mm']:.3f} mm, pore {r['pore']['mean_mm']:.3f} mm, "
          f"tau air {r['tortuosity']['pore'][1]['diffusive']:.2f} solid {r['tortuosity']['solid'][1]['diffusive']:.2f}")
    assert abs(r["porosity"] - 0.7) < 0.01 and r["solid_bodies"] == 1
    assert r["interfaces"] == 2 and r["genus"] == 10                  # two surfaces of genus 5 per cubic cell
    assert abs(r["anisotropy"] - 1) < 0.02
    taus = [t["diffusive"] for t in r["tortuosity"]["solid"]]
    assert max(taus) - min(taus) < 0.02 and 1.3 < taus[0] < 2.2       # cubic symmetry


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"PASS  {name}  ({time.time() - t0:.1f} s)", flush=True)
