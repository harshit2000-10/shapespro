"""Waveguide S-parameters, R/T/A, effective permittivity and RCS of any 3-D shape.

The shape is a periodic unit cell (tiled; default) or one whole object (placement "object").
Any format of femsolver.shape_io works: STL, OBJ, PLY, OFF, 3MF, GLB, STEP, IGES.

Command-line front end to femsolver.study.run_study (the same pipeline ShapeSpro uses):
 1. waveguide FEM with the unit cell tiled across the guide (anisotropic sub-cell averaging)
 2. NRW effective permittivity
 3. physical-optics RCS of a coated metal plate vs the bare plate, with a full-wave
    check of the metal-backed reflection

Outputs (results/<LABEL>/): results.png, RCS.png, results.xlsx (+ .s2p / results.json if WRITE_EXTRAS)

Accuracy for the nTop gyroid (PLA, 29.8% solid, 2 cells): eps_eff at 10.3 GHz is
1.421 / 1.427 / 1.431 at 4 / 6 / 8 elements per cell and 1.426 / 1.427 / 1.428 for
1 / 2 / 4 cells, i.e. at the Hashin-Shtrikman upper bound (1.426) as expected for a
sheet TPMS. A 100 %-solid cell reproduces the homogeneous slab to 0.2 % in eps.

Run:  python examples/stl_lattice_sample.py [path/to/shape [LABEL [EPS_SOLID [PLACEMENT [FIT]]]]]
      e.g.  python examples/stl_lattice_sample.py "E:\\n top\\n top gyroid_30k.stl" gyroid_carbon 8-4j
            python examples/stl_lattice_sample.py part.step part_PLA 2.7-0.03j object as_is
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from femsolver.report import write_outputs  # noqa: E402
from femsolver.shape_io import read_shape  # noqa: E402
from femsolver.study import StudySettings, run_study  # noqa: E402

# ======================================================================
#  EDIT HERE
# ======================================================================
STL_FILE = r"E:\n top\n top gyroid_30k.stl"   # one watertight unit cell
STL_UNIT = 1e-3                 # mesh-file units in metres (mm -> 1e-3); 3MF/STEP carry their own
LABEL = "gyroid_30k_PLA"
SETTINGS = StudySettings(
    eps_solid=2.7 - 0.03j,      # printed material, eps' - j eps''
    cells_thick=2,              # sample thickness along the guide, in unit cells
    a_mm=22.86, b_mm=10.16,     # WR-90
    f_min_ghz=8.2, f_max_ghz=12.4, n_freq=22,
    elements_per_cell=6,        # raise to check convergence
    port_modes=6,
    panel_mm=(180.0, 180.0),    # RCS: coated metal plate
)
WRITE_EXTRAS = False            # also write <LABEL>.s2p and results.json
# ======================================================================

RESULTS = os.path.join(HERE, "..", "results")


def main():
    tri, unit = read_shape(STL_FILE)
    res = run_study(tri * (1e-3 if unit == "mm" else STL_UNIT), SETTINGS,
                    progress=lambda f, msg: print(f"  [{f:4.0%}] {msg}", flush=True),
                    log=print)
    out = os.path.abspath(os.path.join(RESULTS, LABEL))
    write_outputs(res, out, LABEL, os.path.basename(STL_FILE), extras=WRITE_EXTRAS)
    t = res["table"]
    mid = len(res["freqs"]) // 2
    if res["eps1"] is not None:
        print(f"eps_eff at {res['freqs'][mid] / 1e9:.1f} GHz: {res['eps1'][mid]:.4f}   "
              f"(HS bounds {res['hs'][0].real:.3f}..{res['hs'][1].real:.3f})")
    print(f"band mean R = {t.R.mean():.4f}, T = {t['T'].mean():.4f}, A = {t.A.mean():.4f}")
    if res["rcs"] is not None:
        red = res["rcs"]["reduction_db"]
        print(f"RCS reduction at normal incidence: {red.min():.2f} .. {red.max():.2f} dB")
    for note in res["notes"]:
        print("note:", note)
    print(f"results in {out}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        STL_FILE = sys.argv[1]
        LABEL = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(os.path.basename(STL_FILE))[0].replace(" ", "_")
        if len(sys.argv) > 3:
            SETTINGS.eps_solid = complex(sys.argv[3].replace(" ", ""))
        if len(sys.argv) > 4:
            SETTINGS.placement = sys.argv[4]
        if len(sys.argv) > 5:
            SETTINGS.fit = sys.argv[5]
    main()
