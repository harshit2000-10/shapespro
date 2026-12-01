"""Plane-wave reflection of an infinite TPMS absorber array with Floquet ports.

One unit cell (any STL), stacked `cells` deep, metal-backed (or free-standing), TE and TM at
several incidence angles over a band. Writes a CSV, a JSON and a figure.

    python examples/floquet_absorber.py "ShapeSpro/examples/n top gyroid_30k.stl" --eps 8-4j --cells 2
    python examples/floquet_absorber.py cell.stl --angles 0 20 40 60 --phi 45 --backing none --fine
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from femsolver.floquet import floquet_study, write_floquet_outputs  # noqa: E402
from femsolver.shape_io import read_shape  # noqa: E402
from femsolver.study import Material, Part, StudySettings  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("stl", help="unit cell (mesh or CAD file), in mm unless --units")
ap.add_argument("--units", default="mm", choices=["mm", "m"])
ap.add_argument("--eps", default="2.7-0.03j", help="solid permittivity, e.g. 8-4j")
ap.add_argument("--mu", default="1")
ap.add_argument("--cells", type=int, default=2, help="cells through the thickness")
ap.add_argument("--angles", type=float, nargs="+", default=[0, 30, 45, 60])
ap.add_argument("--phi", type=float, default=0.0, help="azimuth of the plane of incidence (deg from x)")
ap.add_argument("--backing", default="metal", choices=["metal", "none"])
ap.add_argument("--band", type=float, nargs=2, default=[8.2, 12.4], metavar=("F_MIN", "F_MAX"))
ap.add_argument("--points", type=int, default=22)
ap.add_argument("--fine", action="store_true", help="12 elements per cell instead of 8")
ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "out", "floquet"))
args = ap.parse_args()

tri, unit = read_shape(args.stl)
tri = np.asarray(tri, float) * (1e-3 if (unit or args.units) == "mm" else 1.0)
tri -= tri.reshape(-1, 3).min(0)
mat = Material("solid", complex(args.eps.replace(" ", "")), complex(args.mu.replace(" ", "")))
part = Part(bodies=[(tri, mat)], placement="periodic", cells_thick=args.cells)
s = StudySettings(f_min_ghz=args.band[0], f_max_ghz=args.band[1], n_freq=args.points, order=2,
                  elements_per_cell=8 if args.fine else 6)
res = floquet_study([part], s, angles_deg=args.angles, phi_deg=args.phi, backing=args.backing, log=print)
stem = os.path.splitext(os.path.basename(args.stl))[0].replace(" ", "_")
files = write_floquet_outputs(res, args.out, stem)
mid = len(res["freqs"]) // 2
print("\nAt %.2f GHz:" % (res["freqs"][mid] / 1e9))
for ia, th in enumerate(res["angles_deg"]):
    R = res["R"][ia, mid]
    print(f"  {th:4.0f} deg: reflectance {10 * np.log10(R[0]):6.1f} dB (TE) {10 * np.log10(R[1]):6.1f} dB (TM),"
          f" absorbed {res['A'][ia, mid, 0]:.1%} / {res['A'][ia, mid, 1]:.1%}")
for n in res["notes"]:
    print("Note:", n)
print("Wrote", ", ".join(files.values()))
