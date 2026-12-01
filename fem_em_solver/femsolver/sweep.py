"""Design-law dataset: effective permittivity of TPMS lattices over geometry and material.

Each geometry (family, porosity, cell shape) is meshed ONCE as a conforming periodic unit
cell on its analytic level set (tpms.py, cellhom.py: exact walls, no averaging) and
solved for every solid permittivity in the material list. One row per (geometry,
material, field direction), with dimensionless descriptors, so results are independent
of the absolute cell size (quasi-static homogenization).

Targets written per row (field along axis i):
  eps_r, eps_i       effective permittivity eps_ii = eps_r + 1j eps_i
  zeta_r, zeta_i     position between the Wiener bounds:
                     zeta = (eps_ii - eps_harmonic) / (eps_arithmetic - eps_harmonic)
                     (0 = layers across the field, 1 = layers along it; valid for any
                     anisotropic two-phase cell), using the meshed solid fraction.

    python -m femsolver.sweep out.csv              # resumable: finished geometries are skipped
    python -m femsolver.sweep out.csv refine       # re-run under-resolved thin-wall geometries finer
"""
import csv
import itertools
import os
import time

import numpy as np

from . import tpms
from .cellhom import CellProblem, cell_mesh

FAMILIES = list(tpms.SURFACES)
POROSITIES = (0.5, 0.6, 0.7, 0.8)
CELLS_MM = {"cubic": (2.5, 2.5, 2.5), "6x4x2": (3.667, 2.5, 2.5), "8x8x2": (2.75, 1.25, 2.5)}
MATERIALS = {"PLA": 2.7 - 0.03j, "mid": 4.0 - 0.4j, "carbon": 8.0 - 4.0j}
FIELDS = ["family", "kind", "cell_set", "porosity_target", "porosity", "S_v_L", "wall_L", "wall_std_L",
          "chi_cell", "genus_cell", "aspect_x", "aspect_y", "aspect_z", "axis", "aspect_E", "fab_E", "S_v_L_mesh", "material",
          "eps_s_r", "eps_s_i", "eps_r", "eps_i", "zeta_r", "zeta_i", "wiener_lo_r", "wiener_hi_r",
          "h_mm", "wall_over_h", "tets", "seconds"]


def mesh_size(desc, cell_mm, per_wall=2.5, cells_per=45):
    """Element size (mm): wall / per_wall, but not below L / cells_per (keeps one cell < ~1M tets)."""
    L = float(np.cbrt(np.prod(cell_mm)))
    return max(desc["wall_L"] * L / per_wall, L / cells_per)


def run_geometry(family, porosity, cell_set, kind="sheet", materials=None, log=print, cells_per=45):
    """Rows for one geometry and all materials."""
    materials = materials or MATERIALS
    cell_mm = np.asarray(CELLS_MM[cell_set], float)
    t0 = time.time()
    offset = tpms.offset_for_porosity(family, porosity, kind)
    desc = tpms.descriptors(family, cell_mm * 1e-3, offset, kind)
    h = mesh_size(desc, cell_mm, cells_per=cells_per)
    c = cell_mm * 1e-3
    nodes, tets, labels = cell_mesh([(tpms.level_set(family, c, offset, kind), 1)], c, h * 1e-3)
    cp = CellProblem(nodes, tets, labels, c)
    f = cp.fractions.get(1, 0.0)
    L = float(np.cbrt(np.prod(cell_mm)))
    sv, nn = tpms.interface_stats(family, c, offset, kind)       # same method as learn.family_descriptors
    rows = []
    for mname, eps_s in materials.items():
        eff = cp.solve({0: 1.0, 1: eps_s})
        arith = f * eps_s + (1 - f)
        harm = 1 / (f / eps_s + (1 - f))
        for ax in range(3):
            e = eff[ax, ax]
            z = (e - harm) / (arith - harm)
            rows.append({
                "family": family, "kind": kind, "cell_set": cell_set, "porosity_target": porosity,
                "porosity": 1 - f, "S_v_L": sv, "S_v_L_mesh": cp.area * L * 1e-3, "wall_L": desc["wall_L"],
                "wall_std_L": desc["wall_std_L"], "chi_cell": desc["chi_cell"], "genus_cell": desc["genus_cell"],
                "aspect_x": desc["aspect_x"], "aspect_y": desc["aspect_y"], "aspect_z": desc["aspect_z"],
                "axis": "xyz"[ax], "aspect_E": cell_mm[ax] / L, "fab_E": 1 - nn[ax], "material": mname,
                "eps_s_r": eps_s.real, "eps_s_i": eps_s.imag, "eps_r": e.real, "eps_i": e.imag,
                "zeta_r": z.real, "zeta_i": z.imag, "wiener_lo_r": harm.real, "wiener_hi_r": arith.real,
                "h_mm": h, "wall_over_h": desc["wall_L"] * L / h, "tets": len(tets),
                "seconds": round(time.time() - t0, 1),
            })
    log(f"{family:15s} {cell_set:6s} porosity {porosity:.2f}: {len(tets):7d} tets, h {h * 1e3:.0f} um, "
        f"walls/h {desc['wall_L'] * L / h:.1f}, eps_xx(PLA) {rows[0]['eps_r']:.4f}  [{time.time() - t0:.0f} s]")
    return rows


def run(path, families=FAMILIES, porosities=POROSITIES, cell_sets=tuple(CELLS_MM), kind="sheet"):
    """Run the sweep, appending to the CSV at `path`; geometries already in it are skipped."""
    done = set()
    if os.path.isfile(path):
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                done.add((r["family"], r["cell_set"], float(r["porosity_target"]), r["kind"]))
    new = not os.path.isfile(path)
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for fam, cs, por in itertools.product(families, cell_sets, porosities):
            if (fam, cs, float(por), kind) in done:
                continue
            for row in run_geometry(fam, por, cs, kind):
                w.writerow(row)
            fh.flush()


def add_interface_columns(path):
    """Add fab_E (1 - <n_E^2>, wall orientation) to a dataset written before it existed, and
    set S_v_L to the marching-cubes value (the conforming-mesh one is kept as S_v_L_mesh)."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    cache = {}
    for r in rows:
        key = (r["family"], r["cell_set"], float(r["porosity_target"]), r["kind"])
        if key not in cache:
            c = np.asarray(CELLS_MM[key[1]], float) * 1e-3
            cache[key] = tpms.interface_stats(key[0], c, tpms.offset_for_porosity(key[0], key[2], key[3]), key[3])
        sv, nn = cache[key]
        if not r.get("S_v_L_mesh"):
            r["S_v_L_mesh"] = r["S_v_L"]
        r["S_v_L"], r["fab_E"] = sv, 1 - nn["xyz".index(r["axis"])]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def refine(path, min_wall_over_h=2.0, cells_per=70):
    """Re-run the geometries whose walls got fewer than `min_wall_over_h` elements (thin walls
    of high-genus cells hit the L/45 floor) with a finer floor, replacing their rows."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    todo = sorted({(r["family"], r["cell_set"], float(r["porosity_target"]), r["kind"])
                   for r in rows if float(r["wall_over_h"]) < min_wall_over_h})
    for fam, cs, por, kind in todo:
        new = run_geometry(fam, por, cs, kind, cells_per=cells_per)
        rows = [r for r in rows if (r["family"], r["cell_set"], float(r["porosity_target"]), r["kind"])
                != (fam, cs, por, kind)] + new
        with open(path, "w", newline="") as fh:                  # rewrite after each geometry
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2 and sys.argv[2] == "refine":
        refine(sys.argv[1])
    elif len(sys.argv) > 2 and sys.argv[2] == "interface":
        add_interface_columns(sys.argv[1])
    else:
        run(sys.argv[1] if len(sys.argv) > 1 else "tpms_dataset.csv")
