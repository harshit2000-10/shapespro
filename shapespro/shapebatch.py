"""Shapes batch: one material and one setup run on every file of a folder (up to 10 shapes).

The files are uploaded one by one into uploads/batch_<token>/ (stage_file; repaired copies are saved there too, so
a batch never overwrites files in uploads/), then the batch works through
three phases, each over all files before the next:
  1. analyse   - read the file, the geometry pre-check (the gate every shape passes) and the mesh quality report
  2. fix       - repair what is not clean (meshcheck.repair: clean-up, or a closed rebuild) and check it again;
                 a surface that still has findings goes on only if the user chose to continue with findings
  3. simulate  - one study per file that is ready, named after the file; every study is an ordinary run
A file that fails a phase is reported with the reason and the others carry on. A file whose unit was only
inferred from its size (a likely mm / m / inch mix-up) is never simulated without the user's confirmation: it fails
with the reason. The record is kept in batches/<id>.json like a materials batch (kind "shapes"); its upload folder
goes when the record is deleted, and folders no record refers to are removed after a day (cleanup).
"""
import datetime
import json
import os
import re
import shutil
import time

from . import meshcheck, paths
from .jobs import Batch, StageJob, _slug
from .shapes import _stem, load_file, repaired_shape
from femsolver.shape_io import FORMATS

MAX_FILES = 10
MAX_MB = 300


def folder(token):
    if not re.fullmatch(r"[A-Za-z0-9_-]{6,40}", token or ""):
        raise ValueError("bad upload token")
    return os.path.join(paths.UPLOADS_DIR, f"batch_{token}")


def check_upload(name, size):
    """Refuse a file before its body is read: unsupported type or larger than MAX_MB."""
    name = os.path.basename(name or "").strip()
    if os.path.splitext(name)[1].lower() not in FORMATS:
        raise ValueError(f"{name or 'file'}: unsupported file type. Supported: {', '.join(FORMATS)}")
    if size > MAX_MB * 2 ** 20:
        raise ValueError(f"{name}: larger than {MAX_MB} MB")
    return name


def stage_file(token, name, stream, size):
    """Save one uploaded file of a shapes batch, streamed to disk in pieces. Returns {name, bytes}."""
    name = check_upload(name, size)
    d = folder(token)
    os.makedirs(d, exist_ok=True)
    have = {n.lower(): n for n in os.listdir(d) if not n.endswith(".part")}
    if name.lower() in have and have[name.lower()] != name:     # Windows: names that differ only in case are one file
        raise ValueError(f"{name}: another file is named {have[name.lower()]} (names must differ by more than case)")
    if name.lower() not in have and len(have) >= MAX_FILES:
        raise ValueError(f"a shapes batch takes up to {MAX_FILES} files")
    tmp, left = os.path.join(d, name + ".part"), size
    with open(tmp, "wb") as fh:
        while left > 0:
            chunk = stream.read(min(left, 1 << 20))
            if not chunk:
                break
            fh.write(chunk)
            left -= len(chunk)
    if left:
        os.remove(tmp)
        raise ValueError(f"{name}: the upload was cut off")
    os.replace(tmp, os.path.join(d, name))
    return {"name": name, "bytes": size}


def remove_folder(token):
    """Delete a batch's upload folder (its originals and repaired copies); the runs keep their own results."""
    try:
        shutil.rmtree(folder(token), ignore_errors=True)
    except ValueError:
        pass


def cleanup(batches_dir, max_age_s=86400):
    """Remove batch_<token> folders that no batch record refers to and that are older than max_age_s
    (uploads of a batch that never started, or of a deleted record)."""
    used = set()
    if os.path.isdir(batches_dir):
        for n in os.listdir(batches_dir):
            try:
                with open(os.path.join(batches_dir, n), encoding="utf-8") as fh:
                    used.add(json.load(fh).get("token"))
            except (OSError, ValueError):
                continue
    if not os.path.isdir(paths.UPLOADS_DIR):
        return
    now = time.time()
    for n in os.listdir(paths.UPLOADS_DIR):
        p = os.path.join(paths.UPLOADS_DIR, n)
        if n.startswith("batch_") and os.path.isdir(p) and n[6:] not in used and now - os.path.getmtime(p) > max_age_s:
            shutil.rmtree(p, ignore_errors=True)


def _analysis(sh):
    """What the analyse phase found, for the table and the record."""
    q, pc = sh.quality or {}, sh.precheck or {}
    return {"triangles": int(len(sh.tri)), "cell_mm": [round(float(v) * 1e3, 3) for v in sh.cell],
            "solid_fraction": round(float(sh.volume / sh.cell.prod()), 4), "watertight": bool(sh.watertight),
            "open_edges": int(sh.open_edges), "bodies": q.get("bodies"), "verdict": q.get("verdict"),
            "issues": list(q.get("issues") or [])[:6], "gate": pc.get("gate"), "gate_reason": pc.get("gate_reason"),
            "findings": [f["title"] for f in pc.get("findings", []) if f.get("count")][:6],
            "units": sh.source, "units_note": sh.extra.get("units_note")}


def _unit_guess(sh):
    """The inferred-unit note when the file's unit was guessed from its size and not confirmed, else None."""
    uc = sh.extra.get("units_check")
    return None if not uc or uc.get("confirmed") else uc


def _clean(sh):
    return sh.watertight and (sh.quality or {}).get("verdict") != "repair" and sh.precheck and sh.precheck["gate"] == "pass"


class ShapeBatch(Batch):
    """items: one per file {name, state, analysis, fix, run_id, error}; prepare(shape) -> (geometry, settings dict)
    builds one study (raises with a message for the user when it cannot run)."""

    def __init__(self, label, token, files, units, material, accept_findings, prepare, excitation=None):
        self.id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "_" + _slug(label)[:40]
        self.label, self.target, self.shape_name = label, material["name"], f"{len(files)} files"
        self.created = datetime.datetime.now().isoformat(timespec="seconds")
        self.state, self.phase, self.current, self.cancelled = "running", "analyse", 0, False
        self.token, self.folder, self.units, self.material, self.accept = token, folder(token), units, material, bool(accept_findings)
        self.excitation = excitation
        self.prepare = prepare
        self.items = [{"name": f, "state": "queued", "analysis": None, "fix": None, "run_id": None, "error": None} for f in files]
        self._shapes = {}
        self._work = []

    def record(self):
        rec = super().record()
        rec.update(kind="shapes", phase=self.phase, units=self.units, accept_findings=self.accept, token=self.token,
                   material={k: v for k, v in self.material.items() if k in ("name", "eps", "mu", "sigma", "model", "loss_mode",
                                                                                  "coating_ohm", "coating_sigma", "coating_um")})
        return rec

    def _analyse(self, stage, i, it):
        """Step 1 of one file: read it and check its mesh. False if it cannot be read."""
        it["state"] = "analysing"
        self.phase = "analyse"
        self.save()
        try:
            sh = load_file(os.path.join(self.folder, it["name"]), self.units)
            sh.ensure_precheck()
            sh.quality = meshcheck.analyse(sh.tri, sh.cell)
        except Exception as exc:                                         # unreadable file
            it.update(state="failed", error=f"could not read the file: {exc}")
            stage.say(f"{it['name']}: could not read the file ({exc})", "ERROR")
            return False
        self._shapes[i] = sh
        a = it["analysis"] = _analysis(sh)
        it["state"] = "analysed"
        size = " x ".join(f"{v:g}" for v in a["cell_mm"])
        closed = "watertight" if a["watertight"] else f"{a['open_edges']} open edges"
        stage.say(f"{it['name']}: {a['triangles']:,} triangles, {size} mm, solid {a['solid_fraction']:.1%}, {closed}, "
                  f"mesh {a['verdict']}, pre-check {a['gate']}" + (f" ({a['gate_reason']})" if a["gate"] != "pass" else ""),
                  "INFO" if _clean(sh) else "WARN")
        return True

    def _fix(self, stage, i, it):
        """Step 2 of one file: repair the mesh if it needs it and check it again. False if it cannot be simulated."""
        sh = self._shapes[i]
        it["state"] = "fixing"
        self.phase = "fix"
        self.save()
        uc = _unit_guess(sh)
        if uc:                                   # never simulate at a guessed scale (mm / m / inch mix-up)
            it.update(state="failed", error=(f"file unit not confirmed: with File units = {uc['requested']} the shape would be "
                                             f"implausibly sized, so it was read as {uc['read_as']} ({uc['size_mm']:.4g} mm across). "
                                             f"Set File units to {uc['read_as']} for this folder (or fix the export) and run it again."))
            stage.say(f"{it['name']}: not simulated, the file unit was only inferred ({uc['read_as']}, "
                      f"{uc['size_mm']:.4g} mm across)", "ERROR")
            return False
        fix = {"action": "none", "note": "clean: nothing to fix"}
        if not _clean(sh):
            try:
                new = repaired_shape(sh, out_dir=self.folder)
                new.ensure_precheck()
                rank = {"pass": 0, "review": 1, "blocked": 2}
                if rank.get(new.precheck["gate"], 1) <= rank.get(sh.precheck["gate"], 1):
                    rep = new.extra["repair"]
                    fix = {"action": "repaired", "method": rep["method"], "file": new.name,
                           "steps": rep["steps"][:4], "watertight": bool(new.watertight), "gate": new.precheck["gate"]}
                    sh = self._shapes[i] = new
                    stage.say(f"{it['name']}: repaired ({rep['method']}), saved as {new.name}; "
                              f"{'watertight' if new.watertight else 'still open'}, pre-check {new.precheck['gate']}")
                else:
                    fix = {"action": "kept", "note": "the repair did not improve the check; the original is used"}
                    stage.say(f"{it['name']}: the repair did not improve the pre-check; the original is used", "WARN")
            except Exception as exc:
                fix = {"action": "kept", "note": f"the repair failed ({exc}); the original is used"}
                stage.say(f"{it['name']}: the repair failed ({exc}); the original is used", "WARN")
        if not sh.gate_ok:                       # findings left after the fix
            gate, why = sh.precheck["gate"], sh.precheck["gate_reason"]
            if gate != "blocked" and self.accept:
                sh.accept_gate()
                fix["continued"] = why
                stage.say(f"{it['name']}: continuing with the pre-check findings ({why})", "WARN")
            else:
                it.update(state="failed", fix=fix, error=f"geometry pre-check not passed: {why}"
                          + ("" if gate == "blocked" else " (turn on 'Continue with findings' to simulate it anyway)"))
                stage.say(f"{it['name']}: not simulated, the pre-check is {gate} ({why})", "ERROR")
                return False
        it.update(state="ready", fix=fix)
        return True

    def run(self, mgr):
        """One file at a time, in order: analyse, fix and simulate file 1, then file 2, ... A file that fails
        is reported and the next one starts; the shape of a finished file is released before the next."""
        stage = StageJob(self.label)
        mgr.set_job(stage)
        n = len(self.items)
        mat = self.material["name"]
        stage.say(f"Shapes batch '{self.label}': {n} files, material {mat}. One file at a time: analyse, fix, simulate")
        try:
            for i, it in enumerate(self.items):
                if self.cancelled:
                    break
                self.current = i
                if mgr.job is not stage:                 # the previous file's study ran: show the batch's own steps again
                    stage.progress = 0.0
                    mgr.set_job(stage)
                stage.message = f"File {i + 1}/{n}: analysing {it['name']}"
                ok = self._analyse(stage, i, it)
                if ok and not self.cancelled:
                    stage.message = f"File {i + 1}/{n}: fixing {it['name']}"
                    ok = self._fix(stage, i, it)
                if not ok or self.cancelled:
                    self._shapes.pop(i, None)
                    continue
                sh = self._shapes[i]
                self.phase = "simulate"
                try:
                    geometry, settings = self.prepare(sh)
                except Exception as exc:
                    it.update(state="failed", error=str(exc))
                    stage.say(f"{it['name']}: cannot run ({exc})", "ERROR")
                    self._shapes.pop(i, None)
                    continue
                it["state"] = "running"
                self.save()
                job = mgr.run_study(geometry, sh.name, f"{_stem(it['name'])} · {mat}", settings,
                                    intro=f"Shapes batch '{self.label}': file {i + 1} of {n}, {it['name']}")
                it.update(state=job.state, run_id=job.run_id, error=job.error)
                if job.state == "cancelled":
                    self.cancelled = True
                self._shapes.pop(i, None)                # free the mesh before the next file
                self.save()
        except Exception as exc:                                                    # a bug must not leave it "running"
            stage.say(f"Shapes batch stopped by an error: {exc}", "ERROR")
            stage.error = str(exc)
        finally:
            for it in self.items:
                if it["state"] not in ("done", "failed", "cancelled"):
                    it["state"] = "skipped"
            self._shapes = {}
            self.phase = "done"
            self.state = "cancelled" if self.cancelled else "done"
            self.save()
            stage.state = "cancelled" if self.cancelled else "failed" if stage.error else "done"
            stage.message = "Stopped" if self.cancelled else "Shapes batch finished"
