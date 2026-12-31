"""The comparison cases: one definition, used by the geometry, HFSS, ShapeSpro and report steps.

All samples fill a WR-90 guide (22.86 x 10.16 mm), 8.2-12.4 GHz, reference planes on the sample faces, e^{+jwt}.

HFSS solves the smallest domain that is EXACTLY equivalent to the whole guide:
  x: half the guide, a magnetic wall (PMC) at x = a/2, the symmetry plane of TE10;
  y: for a slab or a lattice with mirror planes at y = 0 and y = by, and b a whole multiple of by, electric walls there
     (TE10 has only Ey and no y variation, so its field repeats by reflection).
A gyroid has no mirror planes. The metal walls would cut it, so it is compared as one unit cell of the infinite array at
the TE10 angle (sin th = c/2af), which is ShapeSpro's "Infinite array - one unit cell" model.
"""
A, B = 22.86, 10.16                       # mm, WR-90
F = [8.2, 8.8, 9.4, 10.0, 10.6, 11.2, 11.8, 12.4]   # GHz
PLA, CARBON = 2.7 - 0.03j, 8.0 - 4.0j     # nominal material values, identical in both codes

# kind slab: thickness t (mm).  kind tpms: family, solid fraction, cell (mm, x y z), cells through the thickness.
# ports 2: S11 and S21.  ports 1: a metal short right behind the sample.
CASES = {
    # controls: an exact answer exists, so both codes are checked against it and the phase conventions are proven
    "C1_slab_pla":        dict(kind="slab", t=4.0, eps=PLA, ports=2),
    "C2_slab_carbon":     dict(kind="slab", t=3.0, eps=CARBON, ports=2),
    "C3_slab_carbon_1p":  dict(kind="slab", t=3.0, eps=CARBON, ports=1),
    # lattices whose mirror planes fall on the guide walls: a whole lattice sample in WR-90
    "L1_P5_pla":          dict(kind="tpms", family="P", solid=0.45, cell=(5.715, 5.08, 5.08), n=1, eps=PLA, ports=2),
    "L2_P5_carbon":       dict(kind="tpms", family="P", solid=0.45, cell=(5.715, 5.08, 5.08), n=1, eps=CARBON, ports=2),
    "L3_P5_carbon_1p":    dict(kind="tpms", family="P", solid=0.45, cell=(5.715, 5.08, 5.08), n=1, eps=CARBON, ports=1),
    "L4_P2_carbon":       dict(kind="tpms", family="P", solid=0.45, cell=(2.54, 2.54, 2.54), n=2, eps=CARBON, ports=2),
    # validity flag of the layer model: a sample expected to be "valid", and one just below the caution/invalid limit
    "L5_P2_pla":          dict(kind="tpms", family="P", solid=0.45, cell=(2.54, 2.54, 2.54), n=2, eps=PLA, ports=2),
    "L6_P4_carbon":       dict(kind="tpms", family="P", solid=0.45, cell=(3.81, 10.16 / 3, 3.81), n=1, eps=CARBON, ports=2),
    # gyroid, one cell of the infinite array at the TE10 angle
    "C4_cell_slab":       dict(kind="slab", t=3.0, eps=CARBON, ports=2, model="cell", cell=(2.54, 2.54, 2.54)),
    "G1_gyroid_carbon":   dict(kind="tpms", family="G", solid=0.40, cell=(2.54, 2.54, 2.54), n=1, eps=CARBON, ports=2, model="cell"),
}
for _n, _c in CASES.items():
    _c.setdefault("model", "guide")
    _c["name"] = _n
    if _c["kind"] == "tpms":
        _c["t"] = _c["cell"][2] * _c["n"]

TEXT = {"C1_slab_pla": "PLA slab, 4 mm", "C2_slab_carbon": "Carbon-PLA slab, 3 mm", "C3_slab_carbon_1p": "Carbon-PLA slab on metal, 3 mm",
        "L1_P5_pla": "Schwarz P 5 mm cell, PLA", "L2_P5_carbon": "Schwarz P 5 mm cell, carbon-PLA",
        "L3_P5_carbon_1p": "Schwarz P 5 mm cell on metal, carbon-PLA", "L4_P2_carbon": "Schwarz P 2.54 mm cell, 2 cells, carbon-PLA",
        "L5_P2_pla": "Schwarz P 2.54 mm cell, 2 cells, PLA", "L6_P4_carbon": "Schwarz P 3.8 mm cell, carbon-PLA",
        "C4_cell_slab": "Carbon-PLA slab, unit-cell model", "G1_gyroid_carbon": "Gyroid 2.54 mm cell, carbon-PLA"}


def domain(c):
    """Lateral size (mm) of the piece HFSS solves."""
    if c["model"] == "cell":
        return c["cell"][0], c["cell"][1]
    return A / 2, (c["cell"][1] / 2 if c["kind"] == "tpms" else 2.0)
