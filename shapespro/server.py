"""ShapeSpro local server: JSON API + the web interface. Listens on 127.0.0.1 only.

A project is a list of parts (each one loaded shape, stacked along the guide) and a list
of materials (complex eps and mu). Shapes live here; the interface keeps the project and
saves it with POST /api/project so a reload or a second window sees the same thing.
"""
import json
import math
import mimetypes
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from .version import __version__
from . import designlaw, emptyguide, figure, gpusetup, health, materials, meshcheck, paths, physics, precheck, report, runnotes, shapeanalysis, shapebatch, sysprofile, training, validation
from .jobs import BATCH_MAX, BATCHES_DIR, Manager, build_parts, user_settings
from .shapes import (LIBRARY, PRIMITIVES, UNITS, library_shape, load_bytes, load_file, primitive_shape,
                     repaired_shape, simplified_shape, stl_bytes)
from femsolver import gpu, sysinfo, threads
from femsolver.shape_io import FORMATS
from femsolver.waveguide import WALL_METALS
from femsolver.study import (FIT_RAM, WAVEGUIDES, too_large_factor, Material, check_passive, StudySettings, estimate, estimate_stack, fit_to_memory,
                             too_large_message)

VERSION = __version__

EXAMPLE_STL = os.path.join(paths.APP_DIR, "examples", "n top gyroid_30k.stl")
MAX_SHAPES = 24


class State:
    def __init__(self):
        self.shapes = OrderedDict()      # id -> Shape
        self.current = None              # id of the shape loaded last (single-shape API)
        self.project = None              # {"parts": [...], "materials": [...]} from the interface
        self.manager = Manager()
        self.lock = threading.Lock()

    @property
    def shape(self):
        return self.shapes.get(self.current)

    def add(self, shape, replace=None):
        shape.ensure_precheck()                    # every shape passes the geometry pre-check first
        with self.lock:
            if replace in self.shapes:
                items = [(shape.id, shape) if k == replace else (k, v) for k, v in self.shapes.items()]
                self.shapes = OrderedDict(items)
            else:
                self.shapes[shape.id] = shape
                while len(self.shapes) > MAX_SHAPES:            # forget the oldest unused shapes
                    used = {p.get("shape_id") for p in (self.project or {}).get("parts", [])}
                    old = next((k for k in self.shapes if k not in used and k != shape.id), None)
                    if old is None:
                        break
                    del self.shapes[old]
            self.current = shape.id


STATE = State()
LAST_SEEN = [time.time()]      # last request from any open ShapeSpro page (the page pings every 10 s)


def _defaults():
    return {"settings": StudySettings(mesh_fit=True).to_dict(), "fit_ram": FIT_RAM, "waveguides": WAVEGUIDES, "wall_metals": WALL_METALS, "materials": materials.presets(),
            "material_library": materials.library(), "material_categories": materials.CATEGORIES,
            "library": LIBRARY, "units": list(UNITS), "version": VERSION, "formats": list(FORMATS),
            "primitives": {k: {"label": v[0], "sizes": v[1], "placement": v[2]} for k, v in PRIMITIVES.items()},
            "example": os.path.isfile(EXAMPLE_STL), "installed": paths.FROZEN,
            "cpu": {"logical": os.cpu_count() or 1, "physical": threads.physical_cores(), "max_threads": threads.available()},
            "system": sysprofile.profile(projects_dir=paths.PROJECTS_DIR), "gpu": gpu.detect()}


GPU_TEST = {"state": "idle", "result": None, "error": None}
_GPU_LOCK = threading.Lock()


def _gpu_test_start():
    """Run `shapespro --gpu-test` in a separate process (a driver crash cannot take the app down) and keep its result."""
    with _GPU_LOCK:
        if GPU_TEST["state"] == "running":
            return
        GPU_TEST.update(state="running", result=None, error=None)
    out = os.path.join(tempfile.gettempdir(), f"shapespro_gpu_test_{os.getpid()}.json")
    cmd = [sys.executable] if paths.FROZEN else [sys.executable, os.path.join(paths.APP_DIR, "ShapeSpro.py")]
    cmd += ["--gpu-test", "--out", out]

    def work():
        try:
            if os.path.exists(out):
                os.remove(out)
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1800,
                           creationflags=0x08000000 if os.name == "nt" else 0)
            with open(out, encoding="utf-8") as fh:
                GPU_TEST.update(state="done", result=json.load(fh))
            gpu.refresh()
        except subprocess.TimeoutExpired:
            GPU_TEST.update(state="failed", error="the GPU test took more than 30 minutes and was stopped")
        except (OSError, ValueError) as exc:
            GPU_TEST.update(state="failed", error=f"the GPU test ended without a result ({exc}); the process may have crashed in the "
                                                  "GPU driver: studies use the CPU")
    threading.Thread(target=work, daemon=True, name="GPU test").start()


def _estimate(parts, s):
    """Problem size of a waveguide study, or of a plane-wave (Floquet) unit-cell study."""
    from femsolver.study import unit_cell_guide
    if s.excitation == "floquet" or unit_cell_guide(s):
        from femsolver.floquet import estimate_floquet
        return estimate_floquet(parts, s)
    return estimate_stack(parts, s)


def _fitted(parts, s):
    """(settings, estimate, fit info or None): with "Fit to this PC" on, the mesh coarsened until the
    run fits this PC's memory (femsolver.study.fit_to_memory); otherwise the settings as they are."""
    s = sysprofile.apply(s)                       # "Optimise for this PC": all physical cores, compute auto, mesh fitted
    if not s.mesh_fit:
        return s, _estimate(parts, s), None
    avail, total = sysinfo.memory_gb()
    s2, info = fit_to_memory(_estimate, parts, s, total, avail)
    return s2, _estimate(parts, s2), info


def _add_run_files(run_dir, names):
    """Add file names to a run's meta.json (its export buttons and file list), written atomically."""
    p = os.path.join(run_dir, "meta.json")
    with open(p, encoding="utf-8") as fh:
        meta = json.load(fh)
    meta["files"] = sorted(set(meta.get("files") or []) | set(names))
    with open(p + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    os.replace(p + ".tmp", p)


def _material_lists():
    return {"materials": materials.presets(), "material_library": materials.library(),
            "material_categories": materials.CATEGORIES}


def _gate_closed(shapes):
    """Message if a shape has not passed the geometry pre-check (the gate in front of the study), else None."""
    for sh in shapes:
        if not sh.gate_ok:
            why = sh.precheck["gate_reason"] if sh.precheck else "not checked"
            return (f"Geometry pre-check: {sh.name} has not passed ({why}). Open step 1 and repair the mesh, or "
                    "continue with the findings, before running a study.")
    return None


def _parts_for_estimate(body):
    """Estimate input from a project: cell size, placement and materials per part."""
    mats = {m["name"]: m for m in body.get("materials", [])}
    mats["Air"] = {"name": "Air", "eps": [1, 0], "mu": [1, 0]}
    out = []
    for p in body["parts"]:
        shape = STATE.shapes.get(p.get("shape_id"))
        if shape is None:
            raise KeyError("a part's shape is no longer loaded")
        out.append(_estimate_part(shape, p, mats))
    return out


def _estimate_part(shape, p, mats):
    names = list(p.get("bodies") or []) + [p.get("fill", "Air")]
    return {"cell_mm": shape.cell * 1e3, "placement": p.get("placement", "periodic"),
            "box_filled": shape.n_bodies == 1 and shape.volume >= 0.999 * float(shape.cell.prod()),
            "solid_fraction": float(shape.volume / shape.cell.prod()),
            "surface_mm2": shape.area * 1e6,
            "fit": p.get("fit", "as_is"), "cells_thick": int(p.get("cells_thick", 2)),
            "air_before_mm": float(p.get("air_before_mm", 0.0)),
            "materials": [mats[n] for n in names if n in mats]}


def _shape_study(shape, b):
    """(geometry, settings dict) of one file of a shapes batch: the shape as the only part, every body made of
    b["material"], placement / cells thick / fit from b, settings from b["settings"]. Raises Refused or
    ValueError (the message names the problem) when it cannot run."""
    mat = dict(b["material"])
    name = mat["name"]
    part = {"shape_id": shape.id, "bodies": [name] * shape.n_bodies, "fill": "Air", "placement": b.get("placement", "periodic"),
            "fit": b.get("fit", "as_is"), "cells_thick": int(b.get("cells_thick", 2))}
    mats = {name: mat, "Air": {"name": "Air", "eps": [1, 0], "mu": [1, 0]}}
    s, est, fit = _fitted([_estimate_part(shape, part, mats)], user_settings(b.get("settings", {})))
    total = sysinfo.memory_gb()[1]
    if total and est["memory_gb"] > too_large_factor(s) * total:
        detail = "even at the coarsest accurate mesh, " if fit and fit["changed"] else ""
        raise Refused(413, too_large_message(est["unknowns"], est["memory_gb"], total, detail + "the estimate is "))
    geometry = build_parts([part], [mat], {shape.id: shape})
    for m in geometry[0].materials:
        check_passive(m, s.freqs)
    return geometry, s.to_dict()


def _finite(x):
    """x with NaN / inf floats as None, for valid JSON (a run can hold NaN, e.g. eps_eff where extraction failed)."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_finite(v) for v in x]
    return x


class Refused(Exception):
    """A request the server turns down with an HTTP status and a message for the user."""

    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code


def _project_study(b):
    """(geometry, settings dict, shape name) of a study of the project in request body b; Refused if it
    cannot run (shape changed, pre-check not passed, too large for this PC, an active material)."""
    ids = [q.get("shape_id") for q in b["parts"]]
    if any(i not in STATE.shapes for i in ids):
        raise Refused(409, "the loaded shape changed in another window; reload ShapeSpro")
    held = _gate_closed([STATE.shapes[i] for i in ids])
    if held:
        raise Refused(409, held)
    s, est, fit = _fitted(_parts_for_estimate(b), user_settings(b.get("settings", {})))
    total = sysinfo.memory_gb()[1]
    if total and est["memory_gb"] > too_large_factor(s) * total:       # it would only crash, after a long mesh
        detail = "even at the coarsest accurate mesh, " if fit and fit["changed"] else ""
        raise Refused(413, too_large_message(est["unknowns"], est["memory_gb"], total, detail + "the estimate is "))
    geometry = build_parts(b["parts"], b.get("materials", []), STATE.shapes)
    for part in geometry:                        # refuse active (gain) materials before any solving
        for m in part.materials:
            check_passive(m, s.freqs)
    names = [STATE.shapes[i].name for i in ids]
    return geometry, s.to_dict(), names[0] if len(names) == 1 else " + ".join(names)


BATCH_MAT_KEYS = ("sigma", "coating_ohm", "coating_sigma", "coating_um")


def _batch_variants(b):
    """Project bodies, one per study of a batch: material b["target"] given each variant's material (name, eps,
    mu and, as in step 2, optionally a conductivity sigma, a coating and a dispersion model); everything else as
    in b. The target's own dispersion model and conductivity are dropped; a coating key a variant leaves out is
    kept from the target."""
    variants = b.get("variants") or []
    if not 1 <= len(variants) <= BATCH_MAX:
        raise ValueError(f"a batch runs 1 to {BATCH_MAX} materials")
    target = b.get("target")
    mats = b.get("materials", [])
    base = next((m for m in mats if m["name"] == target), None)
    if base is None:
        raise ValueError(f"no material named '{target}' in the project")
    used = {n for p in b["parts"] for n in list(p.get("bodies") or []) + [p.get("fill", "Air")]}
    if target not in used:
        raise ValueError(f"'{target}' is not used by any part")
    others = {m["name"] for m in mats if m["name"] != target} | {"Air"}
    out, seen = [], set()
    for k, v in enumerate(variants):
        name = str(v.get("name") or "").strip() or f"Material {k + 1}"
        if name in seen:
            raise ValueError(f"two rows have the same name ({name})")
        seen.add(name)
        solid = name if name not in others else f"{name} (batch)"
        mat = {key: val for key, val in base.items() if key not in ("model", "sigma", "preset", "loss_mode")}
        mat.update(name=solid, eps=[float(v["eps"][0]), -abs(float(v["eps"][1]))],
                   mu=[float(v.get("mu", [1, 0])[0]), -abs(float(v.get("mu", [1, 0])[1]))])
        if not (mat["eps"][0] > 0 and mat["mu"][0] > 0):
            raise ValueError(f"{name}: ε′ and μ′ must be positive")
        for key in BATCH_MAT_KEYS:
            if key in v:
                x = float(v[key] or 0)
                if not (x >= 0 and math.isfinite(x)):
                    raise ValueError(f"{name}: {key.replace('_', ' ')} must be a positive number")
                if x > 0:
                    mat[key] = x
                else:
                    mat.pop(key, None)
        if v.get("model"):
            mat["model"] = v["model"]
        if v.get("loss_mode"):
            mat["loss_mode"] = v["loss_mode"]
        Material.from_dict(mat)                                     # a bad value is refused before anything runs
        swap = lambda n: solid if n == target else n               # noqa: E731
        parts = [dict(p, bodies=[swap(n) for n in p.get("bodies") or []], fill=swap(p.get("fill", "Air")))
                 for p in b["parts"]]
        spec = {k: mat[k] for k in (*BATCH_MAT_KEYS, "model", "loss_mode") if mat.get(k)}
        out.append({"name": name, "eps": mat["eps"], "mu": mat["mu"], "material": spec,
                    "body": dict(b, parts=parts, materials=[m for m in mats if m["name"] != target] + [mat])})
    return target, out


class Handler(BaseHTTPRequestHandler):
    server_version = "ShapeSpro/" + VERSION

    def log_message(self, fmt, *args):          # keep the console quiet
        pass

    # ---------------------------------------------------------------- helpers
    def _send(self, code, body, ctype="application/json", headers=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json_body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def _error(self, code, msg):
        self._send(code, {"error": msg})

    def _file(self, path, download_name=None):
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
        if path.endswith(".js"):
            ctype = "text/javascript"
        with open(path, "rb") as fh:
            data = fh.read()
        headers = {"Content-Disposition": f'attachment; filename="{download_name}"'} if download_name else None
        self._send(200, data, ctype, headers)

    # ---------------------------------------------------------------- routes
    def do_GET(self):
        LAST_SEEN[0] = time.time()
        try:
            self._get()
        except Exception as exc:
            traceback.print_exc()
            self._error(500, str(exc))

    def do_POST(self):
        LAST_SEEN[0] = time.time()
        try:
            self._post()
        except Refused as exc:
            self._error(exc.code, str(exc))
        except (ValueError, KeyError) as exc:
            self._error(400, str(exc).strip("'\""))
        except Exception as exc:
            traceback.print_exc()
            self._error(500, str(exc))

    def do_DELETE(self):
        mm = re.fullmatch(r"/api/materials/(.+)", urlparse(self.path).path)
        if mm:
            try:
                materials.delete_user(unquote(mm.group(1)))
                return self._send(200, _material_lists())
            except KeyError:
                return self._error(404, "no such user material")
        m = re.fullmatch(r"/api/runs/([^/]+)", urlparse(self.path).path)
        if not m:
            return self._error(404, "not found")
        try:
            STATE.manager.delete(unquote(m.group(1)))
            self._send(200, {"ok": True})
        except KeyError:
            self._error(404, "no such run")

    def _get(self):
        url = urlparse(self.path)
        p, q = url.path, parse_qs(url.query)
        if p == "/" or p == "/index.html":
            return self._file(os.path.join(paths.WEB_DIR, "index.html"))
        if p.startswith("/static/"):
            f = os.path.normpath(os.path.join(paths.WEB_DIR, unquote(p[len("/static/"):])))
            if not f.startswith(os.path.normpath(paths.WEB_DIR)) or not os.path.isfile(f):
                return self._error(404, "not found")
            return self._file(f)
        if p == "/api/state":
            mgr = STATE.manager
            return self._send(200, {"shape": STATE.shape.info() if STATE.shape else None,
                                    "shapes": [s.info() for s in STATE.shapes.values()],
                                    "project": STATE.project,
                                    "busy": mgr.busy(), "job": mgr.job.status() if mgr.job else None,
                                    "runs": mgr.runs(), **_defaults()})
        if p == "/api/shape/stl":                     # download the shape (e.g. a repaired mesh) as binary STL
            shape = STATE.shapes.get(q.get("id", [STATE.current])[0])
            if shape is None:
                return self._error(404, "no such shape")
            name = os.path.splitext(shape.name)[0] + ".stl"
            return self._send(200, stl_bytes(shape.tri * 1e3), "model/stl",
                              {"Content-Disposition": f'attachment; filename="{name}"'})
        if p == "/api/shape/precheck/report":          # the pre-check report as a download (txt or json)
            shape = STATE.shapes.get(q.get("id", [STATE.current])[0])
            if shape is None or shape.precheck is None:
                return self._error(404, "no such shape")
            stem = os.path.splitext(shape.name)[0]
            if q.get("format", ["txt"])[0] == "json":
                return self._send(200, json.dumps({"application": "ShapeSpro geometry pre-check (after TPMS Geometry Lab)",
                                                   "file": shape.name, "accepted": shape.gate_ok, "how": shape.gate_how,
                                                   **shape.precheck}, indent=1), "application/json",
                                  {"Content-Disposition": f'attachment; filename="{stem}_precheck.json"'})
            return self._send(200, precheck.report_text(shape.precheck, shape.name), "text/plain; charset=utf-8",
                              {"Content-Disposition": f'attachment; filename="{stem}_precheck.txt"'})
        if p in ("/api/shape/mesh", "/api/shape/instance", "/api/shape/labels"):
            shape = STATE.shapes.get(q.get("id", [STATE.current])[0])
            if shape is None:
                return self._error(404, "no such shape")
            lite = p.endswith("instance") or q.get("kind", ["display"])[0] == "instance"
            tri, labels = shape.instance() if lite else shape.display()
            return self._send(200, (labels if p.endswith("labels") else tri).tobytes(), "application/octet-stream")
        if p == "/api/project":
            return self._send(200, STATE.project or {})
        if p == "/api/ping":
            return self._send(200, {"ok": True, "app": "ShapeSpro", "version": VERSION, "busy": STATE.manager.busy()})
        if p == "/api/designlaw":
            return self._send(200, designlaw.info())
        if p == "/api/designlaw/refine":
            return self._send(200, designlaw.REFINE.status())
        if p == "/api/designlaw/rows":
            return self._send(200, designlaw.user_rows())
        if p == "/api/designlaw/refit":
            return self._send(200, designlaw.REFIT.status())
        if p == "/api/emptyguide":                      # the empty-guide test: progress and the last result
            return self._send(200, emptyguide.TEST.status())
        if p == "/api/materials":
            return self._send(200, _material_lists())
        if p == "/api/system":                          # this PC and how the runs use it (free memory read again)
            return self._send(200, sysprofile.profile(projects_dir=paths.PROJECTS_DIR))
        if p == "/api/materials/export":                # the user's materials as a library file
            return self._send(200, materials.export_user(), "application/json",
                              {"Content-Disposition": 'attachment; filename="ShapeSpro_materials.json"'})
        if p == "/api/figure/fonts":
            return self._send(200, {"fonts": figure.fonts(), "formats": list(figure.FORMATS)})
        if p == "/api/gpu":
            return self._send(200, {"detect": gpu.detect(), "test": dict(GPU_TEST), "install": gpusetup.INSTALLER.status(),
                                    "plan": gpusetup.plan()})
        if p == "/api/job":
            job = STATE.manager.job
            since = int(q.get("since", ["0"])[0])
            out = job.status(since) if job else {"state": "idle"}
            b = STATE.manager.batch
            if b is not None and b.state == "running":
                out["batch"] = {"id": b.id, "label": b.label, "i": b.current, "n": len(b.items), "phase": getattr(b, "phase", None)}
            return self._send(200, out)
        if p == "/api/batch":
            return self._send(200, {"batches": STATE.manager.batches(), "max": BATCH_MAX})
        m = re.fullmatch(r"/api/validation/([^/]+)", p)
        if m:                                          # measurements loaded for a run's validation
            try:
                return self._send(200, validation.load(unquote(m.group(1))))
            except KeyError:
                return self._error(404, "no such run")
        if p == "/api/runs":
            return self._send(200, STATE.manager.runs())
        m = re.fullmatch(r"/api/runs/([^/]+)/figures", p)
        if m:                                          # the figures saved in the run folder (figures/)
            try:
                d = STATE.manager.run_dir(unquote(m.group(1)))
            except KeyError:
                return self._error(404, "no such run")
            fd = os.path.join(d, "figures")
            return self._send(200, {"figures": sorted(os.listdir(fd)) if os.path.isdir(fd) else [],
                                    "training": all(os.path.isfile(os.path.join(d, f)) for f in training.FILES)})
        m = re.fullmatch(r"/api/runs/([^/]+)/report", p)
        if m:                                          # the run report (report.py): Word or PDF, built in memory
            run_id = unquote(m.group(1))
            try:
                d = STATE.manager.run_dir(run_id)
            except KeyError:
                return self._error(404, "no such run")
            with open(os.path.join(d, "meta.json"), encoding="utf-8") as fh:
                meta = json.load(fh)
            with open(os.path.join(d, "results.json"), encoding="utf-8") as fh:
                data = json.load(fh)
            try:
                hc = health.check(data) if data.get("kind") != "floquet" else None
            except Exception:                           # noqa: BLE001 - the report goes out without the checks
                hc = None
            fmt = "pdf" if q.get("fmt", ["docx"])[0] == "pdf" else "docx"
            body, ctype, name = report.build(d, meta, data, hc, fmt, runnotes.get(run_id))
            return self._send(200, body, ctype, {"Content-Disposition": f'attachment; filename="{name}"'})
        m = re.fullmatch(r"/api/runs/([^/]+)(/files/(.+))?", p)
        if m:
            try:
                d = STATE.manager.run_dir(unquote(m.group(1)))
            except KeyError:
                return self._error(404, "no such run")
            if m.group(3) is None:                      # the results, with the solver health checks (health.py)
                with open(os.path.join(d, "results.json"), encoding="utf-8") as fh:
                    data = json.load(fh)
                try:
                    data["health"] = health.check(data)
                except Exception as exc:                # noqa: BLE001 - a check must never hide the results
                    data["health"] = {"verdict": "skipped", "checks": [], "error": str(exc)}
                return self._send(200, json.dumps(_finite(data), allow_nan=False))
            name = os.path.basename(unquote(m.group(3)))
            f = os.path.join(d, name)
            if not os.path.isfile(f):
                return self._error(404, "no such file")
            inline = q.get("inline", ["0"])[0] == "1"
            return self._file(f, None if inline else f"{m.group(1)}_{name}")
        return self._error(404, "not found")

    def _post(self):
        p = urlparse(self.path).path
        if p == "/api/shape/upload":
            n = int(self.headers.get("Content-Length") or 0)
            name = unquote(self.headers.get("X-Filename", "upload.stl"))
            units = self.headers.get("X-Units", "mm")
            shape = load_bytes(self.rfile.read(n), name, units, save_dir=paths.UPLOADS_DIR)
            return self._set_shape(shape, self.headers.get("X-Replace"))
        if p == "/api/shape/path":
            body = self._json_body()
            path = body.get("path", "").strip().strip('"')
            if not os.path.isfile(path):
                return self._error(400, f"file not found: {path}")
            return self._set_shape(load_file(path, body.get("units", "mm")), body.get("replace"))
        if p == "/api/shape/example":
            if not os.path.isfile(EXAMPLE_STL):
                return self._error(404, "example STL missing")
            shape = load_file(EXAMPLE_STL, "mm")
            shape.source = "Example project (mm)"
            shape.extra["placement_hint"] = "periodic"
            return self._set_shape(shape, self._json_body().get("replace"))
        if p == "/api/shape/clear":
            sid = self._json_body().get("id")
            with STATE.lock:
                if sid:
                    STATE.shapes.pop(sid, None)
                    if STATE.current == sid:
                        STATE.current = next(reversed(STATE.shapes), None) if STATE.shapes else None
                else:
                    STATE.shapes.clear()
                    STATE.current = None
            return self._send(200, {"ok": True})
        if p == "/api/shape/library":
            b = self._json_body()
            return self._set_shape(library_shape(b.get("surface", "gyroid"), b.get("kind", "sheet"),
                                                 float(b.get("density", 0.3)), float(b.get("cell_mm", 2.5))), b.get("replace"))
        if p == "/api/shape/primitive":
            b = self._json_body()
            shape = primitive_shape(b.get("kind", "block"), b.get("x", 10), b.get("y", 10), b.get("z", 5))
            return self._set_shape(shape, b.get("replace"))
        if p == "/api/shape/geometry":
            b = self._json_body()
            shape = STATE.shapes.get(b.get("id") or STATE.current)
            if shape is None:
                return self._error(409, "the shape changed in another window; reload ShapeSpro")
            use = "object" if b.get("placement") == "object" else "periodic"
            if use not in shape.geometry:
                shape.geometry[use] = shapeanalysis.analyse(shape.tri, shape.cell, use == "periodic", shape.watertight)
            return self._send(200, shape.geometry[use])
        if p in ("/api/shape/precheck", "/api/shape/precheck/accept", "/api/shape/precheck/screen"):
            b = self._json_body()
            shape = STATE.shapes.get(b.get("id") or STATE.current)
            if shape is None:
                return self._error(409, "the shape changed in another window; reload ShapeSpro")
            if p.endswith("accept"):
                shape.accept_gate()
            elif p.endswith("screen"):
                cfg = shape.precheck["settings"]
                shape.run_screen(weld=None if cfg.get("weld_auto", True) else cfg["weld_mm"] * 1e-3)
            else:                                           # check again with other thresholds
                num = lambda k, d: float(b[k]) if b.get(k) not in (None, "") else d       # noqa: E731
                shape.ensure_precheck(True, weld=None if b.get("weld_mm") in (None, "") else num("weld_mm", 0.0) * 1e-3,
                                      small_edge_mm=num("small_edge_mm", precheck.SMALL_EDGE_MM),
                                      sliver=num("sliver", precheck.SLIVER_Q))
            return self._send(200, shape.info())
        if p in ("/api/shape/analyse", "/api/shape/repair", "/api/shape/unrepair"):
            sid = self._json_body().get("id") or STATE.current
            shape = STATE.shapes.get(sid)
            if shape is None:
                return self._error(409, "the shape changed in another window; reload ShapeSpro")
            if p.endswith("analyse"):
                if getattr(shape, "quality", None) is None:
                    shape.quality = meshcheck.analyse(shape.tri, shape.cell)
                return self._send(200, shape.quality)
            if p.endswith("unrepair"):
                if getattr(shape, "original", None) is None:
                    return self._error(400, "this shape was not repaired or simplified")
                return self._set_shape(shape.original, sid)
            new = repaired_shape(shape)
            STATE.add(new, sid)
            return self._send(200, {"shape": new.info(), "report": new.extra["repair"]})
        if p == "/api/shape/simplify":
            b = self._json_body()
            sid = b.get("id") or STATE.current
            shape = STATE.shapes.get(sid)
            if shape is None:
                return self._error(409, "the shape changed in another window; reload ShapeSpro")
            keep = float(b.get("keep", 0.25))
            target = int(b["target"]) if b.get("target") else None
            if not 0.005 <= keep <= 0.9:
                return self._error(400, "keep must be between 0.005 and 0.9 of the triangles")
            new = simplified_shape(shape, keep, target)
            STATE.add(new, sid)                         # the simplified surface is checked again (the gate)
            return self._send(200, {"shape": new.info(), "report": new.extra["simplify"]})
        if p in ("/api/shape/rotate", "/api/shape/split"):
            b = self._json_body()
            sid = b.get("id") or b.get("shape_id") or STATE.current
            shape = STATE.shapes.get(sid)
            if shape is None:
                return self._error(409, "the shape changed in another window; reload ShapeSpro")
            if p.endswith("split"):
                shape.split()
                return self._send(200, shape.info())
            if b.get("axis") not in ("x", "y", "z"):
                return self._error(400, "axis must be x, y or z")
            return self._set_shape(shape.rotated(b["axis"], int(b.get("turns", 1))), sid)
        if p == "/api/project":
            b = self._json_body()
            if not isinstance(b.get("parts"), list) or not isinstance(b.get("materials"), list):
                return self._error(400, "project needs parts and materials lists")
            STATE.project = {"parts": b["parts"], "materials": b["materials"], "active": int(b.get("active", 0))}
            return self._send(200, {"ok": True})
        if p == "/api/estimate":
            body = self._json_body()
            if "parts" in body:                                         # a project: stack of parts
                if not body["parts"]:
                    return self._send(200, {})
                s = user_settings(body.get("settings", {}))
                try:
                    _, est, fit = _fitted(_parts_for_estimate(body), s)
                except KeyError:
                    return self._send(200, {})
                est["fit"] = fit
            else:                                                       # single shape, settings only
                if STATE.shape is None:
                    return self._send(200, {})
                est = estimate(STATE.shape.cell * 1e3, user_settings(body))
            est["available_gb"], est["total_gb"] = sysinfo.memory_gb()
            return self._send(200, est)
        if p == "/api/emptyguide":                      # the guide with no sample: wave port and/or PML behind
            b = self._json_body()
            if STATE.manager.busy():
                return self._error(409, "a study is running: run the empty-guide test when it has finished")
            try:
                s = sysprofile.apply(user_settings(b.get("settings") or {}))
                emptyguide.TEST.start(s.to_dict(), b.get("terminations") or ["port", "pml"])
            except (RuntimeError, ValueError, TypeError) as exc:
                return self._error(409, str(exc))
            return self._send(200, emptyguide.TEST.status())
        if p == "/api/emptyguide/cancel":
            emptyguide.TEST.cancel()
            return self._send(200, emptyguide.TEST.status())
        if p == "/api/run":
            if emptyguide.TEST.running():
                return self._error(409, "the empty-guide test is running: start the study when it has finished")
            b = self._json_body()
            if "parts" in b:
                geometry, settings_dict, shape_name = _project_study(b)
            else:
                if STATE.shape is None:
                    return self._error(400, "load a shape first")
                if b.get("shape_id") and b["shape_id"] != STATE.shape.id:
                    return self._error(409, "the loaded shape changed in another window; reload ShapeSpro")
                held = _gate_closed([STATE.shape])
                if held:
                    return self._error(409, held)
                geometry, shape_name = STATE.shape.tri, STATE.shape.name
                settings_dict = b.get("settings", {})
            try:
                job = STATE.manager.start(geometry, shape_name, b.get("label", "study"), settings_dict)
            except RuntimeError as exc:
                return self._error(409, str(exc))
            return self._send(200, job.status())
        if p == "/api/materials":
            b = self._json_body()
            rec = materials.save_user(b.get("material") or {}, b.get("replace"))
            return self._send(200, {"saved": rec, **_material_lists()})
        if p == "/api/materials/import":
            n = int(self.headers.get("Content-Length") or 0)
            if n > 20 * 2**20:
                return self._error(400, "file too large (20 MB maximum)")
            name = unquote(self.headers.get("X-Filename", "data.csv"))
            if name.lower().endswith(".json"):           # a material library exported from ShapeSpro
                added, skipped = materials.import_library(self.rfile.read(n))
                return self._send(200, {"library": True, "added": added, "skipped": skipped, **_material_lists()})
            band = self.headers.get("X-Band")
            band = tuple(float(x) for x in band.split(",")) if band else None
            rec = materials.material_from_file(self.rfile.read(n), name, None, band)
            return self._send(200, rec)
        if p == "/api/designlaw":
            b = self._json_body()
            shape = STATE.shapes.get(b.get("shape_id"))
            if shape is None:
                return self._error(404, "no such shape")
            return self._send(200, designlaw.predict(shape, b.get("eps", [2.7, 0.03]), float(b.get("f_max_ghz", 12.4)),
                                                     b.get("mu")))
        if p == "/api/designlaw/inverse":
            b = self._json_body()
            return self._send(200, designlaw.inverse(b["family"], b.get("kind", "sheet"), b["cell_mm"],
                                                     b.get("eps", [2.7, 0.03]), b["target"], int(b.get("axis", 1))))
        if p == "/api/designlaw/suggest":
            b = self._json_body()
            return self._send(200, designlaw.suggest(b.get("eps", [2.7, 0.03]), b.get("kind", "sheet"),
                                                     b.get("cell_mm", (2.5, 2.5, 2.5)), int(b.get("n", 5))))
        if p == "/api/designlaw/refine":
            b = self._json_body()
            try:
                if b.get("shape_id"):
                    shape = STATE.shapes.get(b["shape_id"])
                    if shape is None:
                        return self._error(404, "no such shape")
                    designlaw.refine_shape(shape, b.get("eps", [2.7, 0.03]))
                else:
                    designlaw.refine_library(b["family"], b.get("kind", "sheet"), b["porosity"],
                                             b.get("cell_mm", (2.5, 2.5, 2.5)), b.get("eps", [2.7, 0.03]))
            except RuntimeError as exc:
                return self._error(409, str(exc))
            return self._send(200, designlaw.REFINE.status())
        if p.startswith("/api/designlaw/refit") or p == "/api/designlaw/restore":
            b = self._json_body()
            try:
                if p == "/api/designlaw/refit":
                    designlaw.REFIT.start(bool(b.get("validate", True)), float(b.get("weight", 5.0)),
                                          int(min(max(int(b.get("iterations", 150)), 10), 1000)))
                elif p.endswith("/cancel"):
                    designlaw.REFIT.cancel()
                elif p.endswith("/discard"):
                    designlaw.REFIT.discard()
                elif p.endswith("/install"):
                    designlaw.REFIT.install()
                elif p == "/api/designlaw/restore":
                    designlaw.restore(b.get("stamp"))
                else:
                    return self._error(404, "not found")
            except (RuntimeError, ValueError) as exc:
                return self._error(409, str(exc))
            return self._send(200, {"refit": designlaw.REFIT.status(), "info": designlaw.info()})
        if p == "/api/designlaw/rows/clear":
            designlaw.clear_user_rows()
            return self._send(200, {"ok": True})
        if p == "/api/material/fit":
            b = self._json_body()
            band = b.get("band_ghz")
            kw = {"kind": b.get("kind", "auto"), "n_poles": int(b.get("n_poles", 1)), "sigma": bool(b.get("sigma", True))}
            try:
                if b.get("run_id"):
                    out = physics.fit_run(STATE.manager.run_dir(b["run_id"]), band, **kw)
                elif b.get("material"):
                    rec = next((m for m in materials.library() if m["name"] == b["material"]), None)
                    if rec is None:
                        return self._error(404, "no such material")
                    out = physics.fit_material_record(rec, band, **kw)
                else:
                    out = physics.fit_material(b["f_ghz"], b["eps_r"], b["eps_i"], band_ghz=band, **kw)
            except (ValueError, KeyError) as exc:
                return self._error(400, str(exc))
            return self._send(200, out)
        m = re.fullmatch(r"/api/runs/([^/]+)/anglemap", p)
        if m:
            try:
                d = STATE.manager.run_dir(unquote(m.group(1)))
            except KeyError:
                return self._error(404, "no such run")
            b = self._json_body()
            try:
                return self._send(200, physics.angle_map(d, b.get("backing", "metal"),
                                                         float(min(max(float(b.get("angle_max", 80)), 10), 85)),
                                                         b.get("thickness_mm")))
            except (ValueError, KeyError) as exc:
                return self._error(400, str(exc))
        if p in ("/api/figure", "/api/figure/zplane", "/api/figure/heatmap"):  # publication figure: figure editor,
            b = self._json_body()                                                  # the Z_in plane, or a heatmap
            try:
                fn = {"/api/figure/zplane": figure.render_zplane, "/api/figure/heatmap": figure.render_heatmap}.get(p, figure.render)
                data, ctype, notes = fn(b.get("spec") or {}, b.get("format", "pdf"), b.get("dpi", 600))
            except ValueError as exc:
                return self._error(400, str(exc))
            headers = {"X-Figure-Notes": "; ".join(notes).replace("−", "-").encode("ascii", "replace").decode()} if notes else {}
            name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(b.get("file") or "figure"))[:80]
            if b.get("download"):
                headers["Content-Disposition"] = f'attachment; filename="{name}.{b.get("format", "pdf")}"'
            return self._send(200, data, ctype, headers)
        if p == "/api/gpu/test":
            _gpu_test_start()
            return self._send(200, dict(GPU_TEST))
        if p == "/api/gpu/install":                   # download, verify and unpack the GPU libraries (gpusetup.py)
            b = self._json_body()
            src = (b.get("from") or "").strip().strip('"') or None

            def done():                                    # load them and run the GPU test right away
                gpu.refresh()
                _gpu_test_start()
            try:
                gpusetup.INSTALLER.start(src, on_done=done)
            except (RuntimeError, ValueError) as exc:
                return self._error(409, str(exc))
            return self._send(200, {"install": gpusetup.INSTALLER.status(), "plan": gpusetup.plan()})
        if p == "/api/gpu/install/cancel":
            gpusetup.INSTALLER.cancel()
            return self._send(200, {"install": gpusetup.INSTALLER.status()})
        if p == "/api/gpu/refresh":
            return self._send(200, {"detect": gpu.refresh(), "test": dict(GPU_TEST)})
        if p == "/api/job/cancel":
            STATE.manager.cancel()
            return self._send(200, {"ok": True})
        if p == "/api/batch/shapes/upload":           # one file of a shapes batch, into uploads/batch_<token>/
            n = int(self.headers.get("Content-Length") or 0)
            name = unquote(self.headers.get("X-Filename", ""))
            try:                                       # refuse before the body is read (it may be gigabytes)
                shapebatch.check_upload(name, n)
            except ValueError:
                self.close_connection = True           # the unread body must not be parsed as the next request
                raise
            return self._send(200, shapebatch.stage_file(self.headers.get("X-Token", ""), name, self.rfile, n))
        if p == "/api/batch/shapes":                   # one file at a time: analyse, fix and simulate it, then the next
            b = self._json_body()
            files = [os.path.basename(str(f)) for f in b.get("files") or []]
            if not 1 <= len(files) <= shapebatch.MAX_FILES:
                return self._error(400, f"a shapes batch runs 1 to {shapebatch.MAX_FILES} files")
            if len({f.lower() for f in files}) != len(files):
                return self._error(400, "two files have the same name (names must differ by more than upper / lower case)")
            d = shapebatch.folder(b.get("token"))
            missing = [f for f in files if not os.path.isfile(os.path.join(d, f))]
            if missing:
                return self._error(400, f"not uploaded: {', '.join(missing)}")
            mat = b.get("material") or {}
            if not str(mat.get("name") or "").strip() or str(mat["name"]).strip() == "Air":
                return self._error(400, "choose the material of the shapes")
            mat["name"] = str(mat["name"]).strip()
            check_passive(Material.from_dict(mat), user_settings(b.get("settings", {})).freqs)
            if STATE.manager.busy():
                return self._error(409, "a study is already running")
            label = str(b.get("label") or "").strip() or f"{len(files)} shapes · {mat['name']}"
            shapebatch.cleanup(BATCHES_DIR)            # uploads of batches that never started or were deleted
            batch = shapebatch.ShapeBatch(label, b["token"], files, b.get("units", "mm"), mat, b.get("accept_findings", True),
                                          lambda shape: _shape_study(shape, b), excitation=b.get("settings", {}).get("excitation"))
            try:
                STATE.manager.start_pipeline(batch)
            except RuntimeError as exc:
                return self._error(409, str(exc))
            return self._send(200, batch.record())
        if p == "/api/batch":                          # the same study once per material (variants)
            b = self._json_body()
            if not b.get("parts"):
                return self._error(400, "load a shape first")
            if STATE.manager.busy():
                return self._error(409, "a study is already running")
            target, variants = _batch_variants(b)
            label = str(b.get("label") or "batch").strip() or "batch"
            items, shape_name = [], None
            for v in variants:                         # every study is checked before the first one starts
                try:
                    geometry, settings_dict, shape_name = _project_study(v["body"])
                except Refused as exc:
                    raise Refused(exc.code, f"{v['name']}: {exc}")
                items.append({"name": v["name"], "eps": v["eps"], "mu": v["mu"], "material": v["material"], "label": f"{label} · {v['name']}",
                              "geometry": geometry, "settings": settings_dict})
            try:
                batch = STATE.manager.start_batch(label, target, shape_name, items)
            except RuntimeError as exc:
                return self._error(409, str(exc))
            return self._send(200, batch.record())
        if p == "/api/validation/nrw":                 # eps_eff of measured S-parameters (same NRW as the solver)
            return self._send(200, validation.measured_eps(self._json_body()))
        m = re.fullmatch(r"/api/runs/([^/]+)/training", p)
        if m:                                          # write the training data into the run folder (training.py)
            try:
                d = STATE.manager.run_dir(unquote(m.group(1)))
            except KeyError:
                return self._error(404, "no such run")
            names = training.write(d)
            _add_run_files(d, names)
            return self._send(200, {"files": names})
        m = re.fullmatch(r"/api/runs/([^/]+)/figure", p)
        if m:                                          # one PNG of the results page, into the run's figures/ folder
            try:
                d = STATE.manager.run_dir(unquote(m.group(1)))
            except KeyError:
                return self._error(404, "no such run")
            n = int(self.headers.get("Content-Length") or 0)
            name = os.path.basename(unquote(self.headers.get("X-Filename", "")))
            name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)[:120]
            if not name.lower().endswith(".png") or not 0 < n <= 25 * 2**20:
                return self._error(400, "a figure must be a .png of at most 25 MB")
            body = self.rfile.read(n)
            if body[:8] != b"\x89PNG\r\n\x1a\n":
                return self._error(400, "not a PNG image")
            fd = os.path.join(d, "figures")
            os.makedirs(fd, exist_ok=True)
            with open(os.path.join(fd, name + ".tmp"), "wb") as fh:
                fh.write(body)
            os.replace(os.path.join(fd, name + ".tmp"), os.path.join(fd, name))
            return self._send(200, {"saved": f"figures/{name}"})
        m = re.fullmatch(r"/api/runs/([^/]+)/note", p)
        if m:                                          # notes and tags of a run (runnotes.py)
            run_id = unquote(m.group(1))
            try:
                STATE.manager.run_dir(run_id)
            except KeyError:
                return self._error(404, "no such run")
            b = self._json_body()
            return self._send(200, runnotes.set(run_id, b.get("note", ""), b.get("tags") or []))
        if p == "/api/gapsens":                         # eps a measurement reads with air gaps in the holder
            return self._send(200, validation.gap_sensitivity(self._json_body()))
        m = re.fullmatch(r"/api/validation/([^/]+)", p)
        if m:
            run_id = unquote(m.group(1))
            try:
                STATE.manager.run_dir(run_id)
            except KeyError:
                return self._error(404, "no such run")
            validation.save(run_id, self._json_body())
            return self._send(200, {"ok": True})
        if p == "/api/batch/delete":
            bid = self._json_body().get("id")
            rec = next((x for x in STATE.manager.batches() if x and x.get("id") == bid), None)
            try:
                STATE.manager.delete_batch(bid)
            except (KeyError, OSError):
                return self._error(404, "no such batch, or it is running")
            if rec and rec.get("kind") == "shapes" and rec.get("token"):
                shapebatch.remove_folder(rec["token"])  # its uploads and repaired copies; the runs keep their results
            return self._send(200, {"ok": True})
        m = re.fullmatch(r"/api/runs/([^/]+)/open", p)
        if m:
            try:
                d = STATE.manager.run_dir(unquote(m.group(1)))
            except KeyError:
                return self._error(404, "no such run")
            if hasattr(os, "startfile"):
                os.startfile(d)
            return self._send(200, {"ok": True, "path": d})
        return self._error(404, "not found")

    def _set_shape(self, shape, replace=None):
        STATE.add(shape, replace)
        return self._send(200, shape.info())


def serve(port=8765, host="127.0.0.1"):
    """Start the server on the first free port from `port`. Returns (server, url)."""
    for p in range(port, port + 50):
        try:
            httpd = ThreadingHTTPServer((host, p), Handler)
            break
        except OSError:
            continue
    else:
        raise RuntimeError("no free port")
    httpd.daemon_threads = True
    if designlaw.law() is not None:
        designlaw.warm()
    threading.Thread(target=_serve_forever, args=(httpd,), daemon=True).start()
    return httpd, f"http://{host}:{httpd.server_address[1]}/"


def _serve_forever(httpd):
    """httpd.serve_forever, restarted after a transient socket error. Windows can fail select() with WinError 10055
    (no buffer space) when many connections are open at once; serve_forever then raises and, without this loop, the
    page stops answering while a study goes on computing in the background."""
    while True:
        try:
            httpd.serve_forever()
            return                                          # shutdown() was called
        except OSError as exc:
            print(f"server: socket error ({exc}); serving again in 1 s", flush=True)
            time.sleep(1.0)
