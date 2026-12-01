"""Shapes for ShapeSpro: mesh/CAD files, built-in TPMS cells and primitives.

A shape is a triangle surface in metres. The study either tiles it as a periodic
unit cell or places it once as a whole object (StudySettings.placement).
Open (non-watertight) surfaces are accepted; the study voxelizes them with a
3-axis majority vote. Large meshes get a lighter display mesh for the 3D viewport.
"""
import os
import uuid

import numpy as np

from . import paths  # noqa: F401  (puts femsolver and gyroid_tpms on sys.path)
from femsolver.shape_io import CAD_FORMATS, FORMATS, body_labels, read_shape
from femsolver.stl_lattice import is_watertight

UNITS = {"mm": 1e-3, "cm": 1e-2, "m": 1.0, "inch": 0.0254}
DISPLAY_MAX_TRIANGLES = 120_000
INSTANCE_MAX_TRIANGLES = 30_000


class Shape:
    def __init__(self, triangles_m, name, source, extra=None):
        self.tri = np.ascontiguousarray(triangles_m, dtype=float)
        self.id = uuid.uuid4().hex[:12]          # lets a run request prove which shape it means
        self.name = name
        self.source = source
        lo, hi = self.tri.reshape(-1, 3).min(0), self.tri.reshape(-1, 3).max(0)
        self.tri -= lo                                   # cell starts at the origin
        self.cell = hi - lo
        a, b, c = self.tri[:, 0], self.tri[:, 1], self.tri[:, 2]
        self.volume = abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6
        self.area = float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2)
        self.watertight, self.open_edges = is_watertight(self.tri)
        self.extra = extra or {}
        self.labels = np.zeros(len(self.tri), dtype=np.int32)    # body of each triangle (after split())
        self.n_bodies = 1
        self._display = None
        self._instance = None
        self.quality = None                      # meshcheck.analyse() report, once asked for
        self.geometry = {}                       # shapeanalysis.analyse() per use: "periodic" / "object"
        self.original = None                     # the shape this one was repaired from (undo)
        self.precheck = None                     # precheck.precheck() report: the gate every shape passes first
        self.gate_ok = False                     # the gate is open: passed, or the user accepted the findings
        self.gate_how = None                     # "auto" (clean) or "user" (accepted with findings)

    def ensure_precheck(self, force=False, **settings):
        """Run the geometry pre-check (the Geometry Lab's checks) once. A clean result opens the gate by
        itself; findings leave it closed until the user accepts them (or the mesh is repaired)."""
        if self.precheck is not None and not force:
            return self.precheck
        from . import precheck
        try:
            rep = precheck.precheck(self.tri, self.name, **settings)
            precheck.add_dropped(rep, self.extra.get("dropped_nonfinite", 0))
            if rep["state"] == "done" and rep["gate"] != "blocked" and len(self.tri) <= precheck.SCREEN_AUTO_MAX:
                self.run_screen(rep, settings.get("weld"))
        except Exception as exc:                  # a checker bug must never lock the user out of the software
            rep = {"state": "failed", "gate": "review", "gate_reason": f"the pre-check itself failed: {exc}", "name": self.name,
                   "triangles": int(len(self.tri)), "findings": [], "messages": [f"The pre-check failed ({exc}); inspect the mesh yourself."],
                   "shells": [], "networks": [], "stats": {}, "screen": None, "settings": {}}
        self._units_finding(rep)
        self.precheck = rep
        self.gate_ok, self.gate_how = (True, "auto") if rep["gate"] == "pass" else (False, None)
        return rep

    def _units_finding(self, rep):
        """An inferred file unit holds the gate (review) until the user confirms the size."""
        uc = self.extra.get("units_check")
        if not uc or uc.get("confirmed") or rep.get("gate") == "blocked":
            return
        text = (f"{uc['note']} Confirm that the shape is {uc['size_mm']:.4g} mm across "
                f"(or set File units and load it again).")
        rep["findings"].insert(0, {"key": "unitsInferred", "title": "File unit inferred from the size", "severity": "defect",
                                   "details": text, "count": 1, "facet_count": 0, "facet_ids": []})
        rep["messages"].insert(0, text)
        if rep["gate"] == "pass":
            rep["gate"] = "review"
            rep["gate_reason"] = f"the file unit was inferred ({uc['read_as']}): confirm the size, {uc['size_mm']:.4g} mm"

    def run_screen(self, rep=None, weld=None):
        """Triangle/triangle intersection screen, folded into the report (and the gate: pairs found reopen it)."""
        from . import precheck
        rep = rep or self.precheck
        try:
            screen = precheck.screen_intersections(self.tri, weld=weld)
        except Exception as exc:
            screen = {"state": "Failed", "reason": f"the screen failed: {exc}", "pairs": [], "pairs_total": 0, "examined": 0, "seconds": 0}
        was = rep["gate"]
        precheck.apply_screen(rep, screen)
        if rep is self.precheck and was == "pass" and rep["gate"] != "pass":
            self.gate_ok, self.gate_how = False, None
        return screen

    def accept_gate(self):
        """The user continues with the findings (not possible when the gate is blocked)."""
        if self.precheck is None or self.precheck["gate"] == "blocked":
            raise ValueError("this surface cannot be used: " + (self.precheck or {}).get("gate_reason", "not checked"))
        rep = self.precheck
        units = next((f for f in rep["findings"] if f["key"] == "unitsInferred"), None)
        if self.extra.get("units_check"):
            self.extra["units_check"] = dict(self.extra["units_check"], confirmed=True)     # the user confirmed the size
        if units is not None:                    # the size is confirmed: that finding is resolved, not accepted
            rep["findings"].remove(units)
            rep["messages"] = [m for m in rep["messages"] if m != units["details"]]
            if rep["gate_reason"].startswith("the file unit was inferred"):
                rep["gate"], rep["gate_reason"] = "pass", "passed (size confirmed by the user)"
                self.gate_ok, self.gate_how = True, "auto"
                return
        self.gate_ok, self.gate_how = True, "user"

    def precheck_info(self):
        r = self.precheck
        if r is None:
            return None
        sc = r.get("screen")
        return {"state": r["state"], "gate": r["gate"], "reason": r["gate_reason"], "accepted": self.gate_ok, "how": self.gate_how,
                "messages": r["messages"], "seconds": r.get("seconds"), "shells": r.get("shell_count"),
                "stats": {k: r["stats"].get(k) for k in ("retained_facets", "unique_edges", "exact_vertices", "surface_area_mm2")},
                "findings": [{k: f[k] for k in ("key", "title", "severity", "count", "details")} | {"facet_ids": f["facet_ids"][:12]}
                             for f in r["findings"] if f["count"]],
                "settings": r.get("settings"),
                "screen": None if not sc else {k: sc[k] for k in ("state", "reason", "pairs_total", "examined", "seconds")} | {"pairs": sc["pairs"][:10]}}

    def split(self):
        """Separate the connected bodies (each can then get its own material). Returns the count."""
        self.labels, self.n_bodies = body_labels(self.tri)
        self._display = self._instance = None
        return self.n_bodies

    def body(self, b):
        """Triangles (m) of body b, in the shape's frame."""
        return self.tri if self.n_bodies == 1 else self.tri[self.labels == b]

    def bodies_info(self):
        out = []
        for b in range(self.n_bodies):
            t = self.body(b)
            lo, hi = t.reshape(-1, 3).min(0), t.reshape(-1, 3).max(0)
            vol = abs(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum()) / 6
            out.append({"triangles": int(len(t)), "fraction": float(vol / np.prod(self.cell)),
                        "size_mm": ((hi - lo) * 1e3).round(3).tolist()})
        return out

    def info(self):
        return {
            "id": self.id, "name": self.name, "source": self.source, "triangles": int(len(self.tri)),
            "cell_mm": (self.cell * 1e3).round(4).tolist(),
            "solid_fraction": float(self.volume / np.prod(self.cell)),
            "watertight": bool(self.watertight), "open_edges": int(self.open_edges),
            "display_triangles": int(len(self.display()[0])),
            "bodies": self.bodies_info(),
            "placement_hint": self.extra.get("placement_hint"),
            "quality": self.quality, "geometry": self.geometry or None, "repaired": self.original is not None,
            "precheck": self.precheck_info(),
            **{k: v for k, v in self.extra.items() if k != "placement_hint"},
        }

    def display(self):
        """(triangles in mm float32, body label uint8 per triangle) for the unit-cell view."""
        if self._display is None:
            self._display = self._lod_bodies(DISPLAY_MAX_TRIANGLES)
        return self._display

    def instance(self):
        """Lighter (triangles, labels) for drawing many tiled copies."""
        if self._instance is None:
            self._instance = self._lod_bodies(INSTANCE_MAX_TRIANGLES)
        return self._instance

    def _lod_bodies(self, max_triangles):
        tris, labs = [], []
        for b in range(self.n_bodies):
            t = _lod(self.body(b), max(max_triangles // self.n_bodies, 4000), self.cell, self.watertight)
            tris.append(t)
            labs.append(np.full(len(t), min(b, 255), dtype=np.uint8))
        return np.concatenate(tris), np.concatenate(labs)

    def rotated(self, axis, quarter_turns=1):
        """A new Shape turned by 90 degrees about x, y or z (right-handed), re-based at the origin."""
        i = "xyz".index(axis)
        j, k = (i + 1) % 3, (i + 2) % 3
        t = self.tri.copy()
        for _ in range(quarter_turns % 4):
            t[..., j], t[..., k] = -t[..., k].copy(), t[..., j].copy()
        extra = dict(self.extra)
        extra["rotations"] = extra.get("rotations", []) + [f"{90 * (quarter_turns % 4)} deg about {axis}"]
        shape = Shape(t, self.name, self.source, extra)
        shape.labels, shape.n_bodies = self.labels.copy(), self.n_bodies     # same triangle order
        shape.precheck, shape.gate_ok, shape.gate_how = self.precheck, self.gate_ok, self.gate_how    # same topology
        return shape


def _lod(tri, max_triangles, cell, watertight=True):
    """The mesh itself if small enough, else a simplified copy by vertex clustering: vertices are
    merged per grid cell (at their mean position) and collapsed triangles dropped, with the grid
    made coarser until the copy fits the budget. Unlike a voxel re-mesh this keeps the smooth
    surface of a fine TPMS export instead of turning it into steps."""
    if len(tri) <= max_triangles:
        return (tri * 1e3).astype(np.float32)
    v = tri.reshape(-1, 3)
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum()
    g = max(np.sqrt(2.2 * area / max_triangles), cell.max() * 1e-4)
    v = v - v.min(0)
    for _ in range(30):
        q = np.floor(v / g).astype(np.int64)                   # grid cell of each vertex, as one integer key
        n = q.max(0) + 1
        _, inv, counts = np.unique((q[:, 0] * n[1] + q[:, 1]) * n[2] + q[:, 2], return_inverse=True, return_counts=True)
        pos = np.stack([np.bincount(inv, v[:, k]) for k in range(3)], axis=1) / counts[:, None]
        f = inv.reshape(-1, 3)
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
        fs = np.sort(f, axis=1)
        m = len(counts)
        _, first = np.unique((fs[:, 0] * m + fs[:, 1]) * m + fs[:, 2], return_index=True)
        f = f[np.sort(first)]
        if len(f) <= max_triangles:
            return (pos[f] * 1e3).astype(np.float32)
        g *= 1.15
    return (pos[f[:max_triangles]] * 1e3).astype(np.float32)


SIZE_MM = (0.05, 5000.0)     # plausible largest size of a sample or unit cell in a waveguide study


def plausible_unit(size, unit):
    """(unit, note) for a mesh-file read in `unit` whose largest side is `size` (in that unit).
    Mesh formats carry no unit, and lattice tools often write metres: read as mm, a 3 mm cell
    becomes 3 micrometres (a million-fold tiling, a blank 3-D view, a meaningless estimate).
    A size outside SIZE_MM is re-read in the unit that brings it inside, if one does."""
    mm = size * UNITS[unit] * 1e3
    if SIZE_MM[0] <= mm <= SIZE_MM[1]:
        return unit, None
    for u in ("mm", "m", "cm", "inch"):                   # the units lattice and CAD tools write, most common first
        new = size * UNITS[u] * 1e3
        if u != unit and 0.5 <= new <= 1000:
            return u, (f"Read in {unit} the shape would be {mm:.4g} mm across, which cannot be a waveguide sample, "
                       f"so its numbers were taken as {u}: {new:.4g} mm. If that is wrong, set File units and load it again.")
    return unit, (f"The shape is {mm:.4g} mm across in {unit}; check the file's unit.")


def load_file(path, units="mm"):
    """Shape from any supported mesh or CAD file. 3MF and CAD files carry their own unit;
    for the others an implausible size is re-read in a likely unit (plausible_unit)."""
    read = {}
    tri, fixed = read_shape(path, read)
    unit = fixed or units
    note = None
    if not fixed:
        v = tri.reshape(-1, 3)
        unit, note = plausible_unit(float((v.max(0) - v.min(0)).max()), unit)
    tri = tri * UNITS[unit]
    ext = os.path.splitext(path)[1].lower()
    kind = "CAD" if ext in CAD_FORMATS else ext[1:].upper()
    source = f"{kind} file ({unit}{', from the file' if fixed else ', size check' if note and unit != units else ''})"
    extra = {"path": path}
    if note:
        extra["units_note"] = note
        # the unit is an inference (or the size is implausible): the geometry check holds the shape until the
        # user confirms the size (accept_gate), so a mm / m mix-up cannot reach a run unnoticed
        extra["units_check"] = {"requested": units, "read_as": unit, "size_mm": float(np.ptp(tri.reshape(-1, 3), axis=0).max() * 1e3),
                                "note": note, "confirmed": False}
    if read.get("dropped_nonfinite"):
        extra["dropped_nonfinite"] = read["dropped_nonfinite"]       # reported by the geometry check
    return Shape(tri, os.path.basename(path), source, extra)


def load_bytes(data, filename, units="mm", save_dir=None):
    name = os.path.basename(filename) or "upload.stl"
    ext = os.path.splitext(name)[1].lower()
    if ext not in FORMATS:
        raise ValueError(f"unsupported file type '{ext or name}'. Supported: {', '.join(FORMATS)}")
    path = None
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, name)
        with open(path, "wb") as fh:
            fh.write(data)
    import tempfile
    if path is None:
        fd, path = tempfile.mkstemp(suffix=ext)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
    shape = load_file(path, units)
    shape.name = name
    return shape


load_stl_file, load_stl_bytes = load_file, load_bytes       # old names


def stl_bytes(tri):
    """Binary STL of triangles (n, 3, 3)."""
    tri = np.asarray(tri, np.float32)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-30)
    rec = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = nrm, tri
    return b"ShapeSpro STL".ljust(80, b" ") + np.uint32(len(tri)).tobytes() + rec.tobytes()


def _stem(name):
    """The name without its file extension ("Gyroid sheet, 30%, 2.5 mm" has none: ".5 mm" is not one)."""
    stem, ext = os.path.splitext(name)
    return stem if ext.lower() in FORMATS else name


def _save_stl(folder, name, tri):
    """Write triangles (m) as binary STL folder/name, never replacing a different file: an existing file with
    other content keeps its name and this one gets _2, _3, ... Returns (name, path)."""
    data = stl_bytes(tri * 1e3)
    os.makedirs(folder, exist_ok=True)
    stem, ext = os.path.splitext(name)
    for k in range(1, 1000):
        n = name if k == 1 else f"{stem}_{k}{ext}"
        path = os.path.join(folder, n)
        if not os.path.exists(path):
            break
        with open(path, "rb") as fh:
            if fh.read() == data:                # the same surface again: reuse the file
                return n, path
    with open(path, "wb") as fh:
        fh.write(data)
    return n, path


def repaired_shape(shape, out_dir=None):
    """A watertight copy of `shape` (meshcheck.repair), saved as <name>_repaired.stl next to the uploads (or in
    out_dir). The original stays reachable as .original (undo)."""
    from . import meshcheck
    tri, report = meshcheck.repair(shape.tri, shape.cell)
    stem = _stem(shape.name)
    extra = {k: v for k, v in shape.extra.items() if k not in ("units_note", "path", "repair", "simplify")}
    name, path = _save_stl(out_dir or paths.UPLOADS_DIR, f"{stem}_repaired.stl", tri)
    extra.update(path=path, repair={k: report[k] for k in ("method", "steps", "before", "after")})
    new = Shape(tri, name, f"Repaired ({report['method']}) from {shape.name}", extra)
    new.quality = report["after"]
    new.original = getattr(shape, "original", None) or shape
    return new


def simplified_shape(shape, keep=0.25, target=None):
    """A copy of `shape` with fewer triangles (simplify.simplify), saved next to the uploads as
    <name>_simplified.stl. Undo goes back to the shape it was made from (.original)."""
    from .simplify import simplify
    tri, report = simplify(shape.tri, keep, target)
    stem = _stem(shape.name)
    extra = {k: v for k, v in shape.extra.items() if k not in ("units_note", "path", "repair", "simplify", "dropped_nonfinite")}
    name, path = _save_stl(paths.UPLOADS_DIR, f"{stem.removesuffix('_simplified')}_simplified.stl", tri)
    extra.update(path=path, simplify=report)
    new = Shape(tri, name, f"Simplified ({report['before']:,} to {report['after']:,} triangles) from {shape.name}", extra)
    new.original = shape
    if shape.n_bodies > 1:                       # the bodies stay separate surfaces: split them again
        new.split()
    return new


LIBRARY = {
    "gyroid": "Gyroid",
    "schwarz_p": "Schwarz P (primitive)",
    "diamond": "Schwarz D (diamond)",
    "fischer_koch_s": "Fischer–Koch S",
    "lidinoid": "Lidinoid",
    "schoen_frd": "Schoen F-RD",
}


PRIMITIVES = {   # name: (label, which of x, y, z the size fields mean, typical placement)
    "block": ("Block", "width x, height y, thickness z", "object"),
    "cylinder": ("Cylinder (axis along z)", "diameter x, length z", "object"),
    "sphere": ("Sphere", "diameter x", "object"),
    "cone": ("Cone (axis along z)", "base diameter x, height z", "object"),
    "pyramid": ("Pyramid (apex towards +z)", "base x by y, height z", "periodic"),
    "wedge": ("Wedge (ridge along x)", "width x, base y, height z", "periodic"),
}


def primitive_shape(kind="block", x=10.0, y=10.0, z=5.0):
    """Closed primitive solid, sizes in mm, corner at the origin."""
    import trimesh
    x, y, z = (float(v) for v in (x, y, z))
    if min(x, y, z) <= 0:
        raise ValueError("sizes must be positive")
    if kind == "block":
        m = trimesh.creation.box((x, y, z))
    elif kind == "cylinder":
        m = trimesh.creation.cylinder(radius=x / 2, height=z, sections=96)
    elif kind == "sphere":
        m = trimesh.creation.icosphere(subdivisions=4, radius=x / 2)
    elif kind == "cone":
        m = trimesh.creation.cone(radius=x / 2, height=z, sections=96)
    elif kind == "pyramid":
        v = np.array([[0, 0, 0], [x, 0, 0], [x, y, 0], [0, y, 0], [x / 2, y / 2, z]], float)
        f = [[0, 2, 1], [0, 3, 2], [0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]
        m = trimesh.Trimesh(v, f)
    elif kind == "wedge":
        v = np.array([[0, 0, 0], [x, 0, 0], [x, y, 0], [0, y, 0], [0, y / 2, z], [x, y / 2, z]], float)
        f = [[0, 2, 1], [0, 3, 2], [0, 1, 5], [0, 5, 4], [2, 3, 4], [2, 4, 5], [1, 2, 5], [0, 4, 3]]
        m = trimesh.Trimesh(v, f)
    else:
        raise ValueError(f"unknown primitive '{kind}'")
    label, _, hint = PRIMITIVES[kind]
    dims = {"block": f"{x:g} x {y:g} x {z:g}", "cylinder": f"d {x:g}, L {z:g}", "sphere": f"d {x:g}",
            "cone": f"d {x:g}, h {z:g}", "pyramid": f"{x:g} x {y:g}, h {z:g}", "wedge": f"{x:g} x {y:g}, h {z:g}"}[kind]
    return Shape(np.asarray(m.triangles) * 1e-3, f"{label.split(' (')[0]} {dims} mm", "Primitive",
                 {"primitive": {"kind": kind, "x": x, "y": y, "z": z}, "placement_hint": hint})


def library_shape(surface="gyroid", kind="sheet", density=0.3, cell_mm=2.5, resolution=40):
    """One TPMS unit cell at a target solid fraction: ../gyroid_tpms.py for gyroid, Schwarz P and D,
    femsolver.tpms (the design law's families) for the others."""
    from gyroid_tpms import SURFACES, build
    extra = {"library": {"surface": surface, "kind": kind, "density": density, "cell_mm": cell_mm},
             "placement_hint": "periodic"}
    if surface in SURFACES:
        tri, info = build(surface, kind, cell=float(cell_mm), cells=[1, 1, 1], res=int(resolution),
                          density=float(density), verbose=False)
        if info.get("t_wall"):
            extra["wall_thickness_mm"] = float(info["t_wall"])
        tri = tri * 1e-3
    else:
        from femsolver import tpms
        if surface not in tpms.SURFACES:
            raise ValueError(f"unknown TPMS surface '{surface}'")
        k = "sheet" if kind == "sheet" else "upper"
        cell = np.full(3, float(cell_mm) * 1e-3)
        tri = tpms.triangles(surface, cell, tpms.offset_for_porosity(surface, 1 - float(density), k),
                             n=max(int(resolution), 48), kind=k)
    shape = Shape(tri, "", "Shape library", extra)
    # name after the solid fraction actually obtained (the level-set search is approximate)
    actual = shape.volume / np.prod(shape.cell)
    shape.name = f"{LIBRARY.get(surface, surface)} {kind}, {actual:.1%}, {cell_mm:g} mm"
    return shape
