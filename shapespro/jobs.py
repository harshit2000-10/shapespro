"""Background simulation jobs and the run history on disk.

Each study runs in its own child process, so Stop ends it at once (even inside a long
matrix factorization) and frees its memory. The child streams progress and log lines back
through a queue and writes the run folder under a ".partial" name, renamed when complete.

A batch runs several studies one after another (the same setup, one material changed per
study); its record, with the run id of each study, is kept in batches/<id>.json.
"""
import datetime
import glob
import itertools
import json
import multiprocessing
import os
import queue
import re
import shutil
import threading
import time
import traceback

import numpy as np

from . import paths, runnotes
from femsolver import threads
from femsolver.report import _uncertainty_json, materials_text, write_outputs
from femsolver.study import AIR, Material, Part, ProblemTooLarge, StudySettings, run_study, unit_cell_guide


def _slug(text):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")[:60] or "run"


def user_settings(d):
    """StudySettings from the interface's settings. The plane-wave (infinite array) excitation was removed from
    ShapeSpro: settings saved with it run as a waveguide study (the waveguide's unit-cell model still uses the
    Floquet solver internally)."""
    d = dict(d or {})
    if d.get("excitation") == "floquet":
        d["excitation"] = "waveguide"
    return StudySettings.from_dict(d)


def build_parts(spec, materials, shapes):
    """femsolver Parts from the app's project: spec = [{shape_id, bodies: [material name per body],
    fill, placement, fit, cells_thick, air_before_mm, name}], materials = [{name, eps, mu}]."""
    mats = {"Air": AIR}
    for m in materials:
        mat = Material.from_dict(m)
        if mat.name in mats:
            raise ValueError(f"two materials are named '{mat.name}'")
        mats[mat.name] = mat
    if not spec:
        raise ValueError("add at least one part")
    parts = []
    for k, p in enumerate(spec):
        shape = shapes.get(p.get("shape_id"))
        if shape is None:
            raise KeyError(f"part {k + 1}: its shape is no longer loaded; reload ShapeSpro")
        names = list(p.get("bodies") or [])
        if len(names) != shape.n_bodies:
            raise ValueError(f"part {k + 1}: {shape.n_bodies} bodies but {len(names)} materials")
        for n in names + [p.get("fill", "Air")]:
            if n not in mats:
                raise ValueError(f"part {k + 1}: unknown material '{n}'")
        parts.append(Part(bodies=[(shape.body(b), mats[n]) for b, n in enumerate(names)],
                          placement=p.get("placement", "periodic"), fit=p.get("fit", "as_is"),
                          cells_thick=int(p.get("cells_thick", 2)), fill=mats[p.get("fill", "Air")],
                          air_before_mm=float(p.get("air_before_mm", 0.0)) if k else 0.0,
                          name=str(p.get("name") or shape.name)))
    return parts


_job_ids = itertools.count(1)


class StageJob:
    """Stands in /api/job for a batch's own steps (reading, checking and repairing files): a log and a
    progress bar, no solver. It stays "running" until the batch's first study replaces it."""

    def __init__(self, label):
        self.id = next(_job_ids)
        self.label = label
        self.state, self.progress, self.message = "running", 0.0, "Starting"
        self.log, self.run_id, self.error = [], None, None
        self.started = time.time()
        self._lock = threading.Lock()

    def say(self, msg, level=None):
        Job.say(self, msg, level)

    def status(self, since=0):
        return Job.status(self, since)

    def cancel(self):
        pass                                     # the batch sees its own cancelled flag between files


class Job:
    def __init__(self, geometry, shape_name, label, settings):
        """geometry: triangles (one material, settings.eps_solid) or a list of femsolver Parts."""
        self.geometry, self.shape_name, self.label, self.settings = geometry, shape_name, label, settings
        self.id = next(_job_ids)
        self.state = "queued"          # queued, running, done, failed, cancelled
        self.progress, self.message = 0.0, "Queued"
        self.log = []
        self.run_id = None
        self.error = None
        self.started = time.time()
        self._cancel = threading.Event()
        self._lock = threading.Lock()

    def say(self, msg, level=None):
        with self._lock:
            self.log.append({"t": datetime.datetime.now().strftime("%H:%M:%S"),
                             "lvl": level or _level(msg), "msg": msg})

    def status(self, since=0):
        with self._lock:
            return {"job_id": self.id, "state": self.state, "progress": self.progress, "message": self.message,
                    "log": self.log[since:], "log_size": len(self.log), "run_id": self.run_id,
                    "error": self.error, "label": self.label,
                    "elapsed_s": time.time() - self.started}

    def cancel(self):
        """Stop the run now: the worker process is terminated and nothing is saved."""
        self._cancel.set()

    def run(self):
        self.state = "running"
        if isinstance(self.geometry, list):
            mats = sorted({m.name for p in self.geometry for m in p.materials} - {"Air"})
            self.say(f"Study '{self.label}' started: {len(self.geometry)} part(s), materials {', '.join(mats)}")
        else:
            self.say(f"Study '{self.label}' started: {self.shape_name}, eps_solid = {self.settings.eps_solid}")
        try:                                                  # the PC and how this run uses it (sysprofile.py)
            from . import sysprofile
            st = self.settings
            self.say(sysprofile.summary_line() + f" Run: {st.threads} threads, compute {getattr(st, 'compute', 'auto')}, "
                     f"mesh {'fitted to memory' if st.mesh_fit else 'as set'}"
                     f"{' (Optimise for this PC)' if getattr(st, 'auto_system', False) else ''}.")
        except Exception:                                     # noqa: BLE001 - the log line is informative only
            pass
        ctx = multiprocessing.get_context("spawn")
        q = ctx.Queue()
        proc = ctx.Process(target=_worker, args=(self.geometry, self.shape_name, self.label, self.settings, q),
                           daemon=True, name="ShapeSpro study")
        env = threads.environment(self.settings.threads)       # thread pools sized from the first import
        saved = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            proc.start()
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.message = "Starting the solver process"
        finished = False
        while not finished:
            if self._cancel.is_set():
                proc.terminate()
                proc.join(10)
                _remove_partial()
                self.state, self.message = "cancelled", "Stopped"
                self.say(f"Simulation stopped by user at {self.progress:.0%}. Nothing was saved.", "WARN")
                break
            try:
                kind, *data = q.get(timeout=0.2)
            except queue.Empty:
                if not proc.is_alive():                       # crashed (e.g. out of memory) without a message
                    _remove_partial()
                    self.state, self.message = "failed", "Failed"
                    self.error = f"the solver process ended unexpectedly (exit code {proc.exitcode}); it may have run out of memory"
                    self.say(self.error, "ERR")
                    break
                continue
            if kind == "progress":
                self.progress, self.message = data
            elif kind == "log":
                self.say(*data)
            elif kind == "done":
                self.run_id = data[0]
                self.state, self.progress, self.message = "done", 1.0, "Finished"
                finished = True
            elif kind == "failed":
                self.state, self.message, self.error = "failed", "Failed", data[0]
                finished = True
        proc.join(10)
        self.geometry = None                                  # free the shapes held for the worker


def _remove_partial():
    for d in glob.glob(os.path.join(paths.PROJECTS_DIR, "*.partial")):
        shutil.rmtree(d, ignore_errors=True)


def _worker(geometry, shape_name, label, settings, q):
    """Child process: run the study, save the run folder, report through the queue."""
    def say(msg, level=None):
        q.put(("log", msg, level))

    try:
        progress = lambda frac, msg: q.put(("progress", frac, msg))          # noqa: E731
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        run_id = f"{stamp}_{_slug(label)}"
        out = os.path.join(paths.PROJECTS_DIR, run_id)
        tmp = out + ".partial"
        if settings.mesh_note:
            say(settings.mesh_note, "WARN")
        if settings.excitation == "floquet" or unit_cell_guide(settings):
            files, summ = _floquet_run(geometry, shape_name, label, settings, tmp, progress, say)
        else:
            if settings.convergence:
                from femsolver.convergence import convergence_study
                res = convergence_study(geometry, settings, run_study, progress=progress, log=say)
            else:
                res = run_study(geometry, settings, progress=progress, log=say)
            q.put(("progress", 0.99, "Saving results"))
            files = write_outputs(res, tmp, _slug(label), shape_name, extras=True, title=label)
            summ = summary(res)
        try:                                                  # solver health checks (health.py) for the run list
            from . import health
            with open(os.path.join(tmp, "results.json"), encoding="utf-8") as fh:
                h = health.check(json.load(fh))
            summ["health"] = h["verdict"]
            for c in h["checks"]:
                if c["status"] in ("warn", "fail"):
                    say(f"Health check {c['name']}: {c['status']}. {c['text']}", "WARN")
        except Exception as exc:                              # noqa: BLE001
            say(f"Health checks skipped: {exc}", "WARN")
        meta = {"id": run_id, "label": label, "shape": shape_name, "files": sorted(files),
                "created": datetime.datetime.now().isoformat(timespec="seconds"),
                "settings": settings.to_dict(), "summary": summ}
        try:                                                  # training data of the run (training.py), in its folder
            from . import training
            meta["files"] = sorted(set(meta["files"]) | set(training.write(tmp, meta)))
        except Exception as exc:                              # noqa: BLE001 - the run is saved without it
            say(f"Training data not written: {exc}", "WARN")
        with open(os.path.join(tmp, "meta.json"), "w") as fh:
            json.dump(meta, fh, indent=1)
        os.replace(tmp, out)
        say(f"Results saved to {out}", "OK")
        q.put(("done", run_id))
    except ProblemTooLarge as exc:                            # a clear message; no traceback needed
        say(str(exc), "ERR")
        q.put(("failed", str(exc)))
    except MemoryError as exc:                                # numpy's ArrayMemoryError is one
        msg = ("Out of memory: the problem does not fit in this PC's RAM"
               + (f" ({exc})" if str(exc) else "") + ". Close other programs to free memory, or make the "
               "problem smaller: the sub-cell averaging material model, a coarser mesh density, a smaller sample, "
               "or one periodic unit cell.")
        say(msg, "ERR")
        q.put(("failed", msg))
    except Exception as exc:                                  # report, keep the server alive
        say(str(exc), "ERR")
        for line in traceback.format_exc().splitlines()[-6:]:
            say("   " + line, "ERR")
        q.put(("failed", str(exc)))


def _floquet_run(geometry, shape_name, label, settings, out_dir, progress, say):
    """Plane-wave (Floquet) study of an infinite array: figure, CSV, JSON and the results.json the
    interface reads. Returns (file names, run summary)."""
    from femsolver.floquet import floquet_study, write_floquet_outputs
    t0 = time.time()
    guide = None
    if unit_cell_guide(settings):        # a waveguide study solved as an infinite array: port 2 or the metal short
        import dataclasses
        guide = (settings.a_mm * 1e-3, settings.b_mm * 1e-3)
        backing = "none" if settings.ports == 2 else "metal"
        fs = dataclasses.replace(settings, excitation="floquet", floquet_backing=backing)
        say(f"Waveguide study, sample model: infinite array from one unit cell ({'two-port' if backing == 'none' else 'one-port, metal short'})")
    else:
        fs = settings
    res = floquet_study(geometry, fs, angles_deg=fs.floquet_angles, phi_deg=fs.floquet_phi,
                        backing=fs.floquet_backing, progress=progress, log=say, guide=guide)
    progress(0.99, "Saving results")
    write_floquet_outputs(res, out_dir, "floquet")
    if res.get("volume"):                                        # 3-D absorption views of the array (fields3d.py)
        from femsolver.fields3d import write as write_fields3d
        write_fields3d(res["volume"], out_dir)
    parts = geometry if isinstance(geometry, list) else []
    mats = {m.key: m for p in parts for m in p.materials}
    info = {"settings": settings, "materials": [m.to_dict() for m in mats.values()]}
    mtext = materials_text(info)
    R, T, A = res["R"], res["T"], res["A"]
    f = res["freqs"] / 1e9
    with np.errstate(divide="ignore"):
        rdb = 10 * np.log10(np.maximum(R, 1e-12))
    i_best = int(np.argmin(rdb[0].max(axis=1)))                   # first angle, worse of TE / TM
    data = {
        "kind": "floquet", "label": label, "shape": shape_name, "settings": settings.to_dict(),
        "materials_text": mtext, "materials": info["materials"] or [
            {"name": "solid", "eps": [settings.eps_solid.real, settings.eps_solid.imag], "mu": [1.0, 0.0]}], "freq_ghz": f.tolist(), "angles_deg": res["angles_deg"].tolist(),
        "phi_deg": res["phi_deg"], "backing": res["backing"], "R": R.tolist(), "T": T.tolist(), "A": A.tolist(),
        "r00": [[[[c.real, c.imag] for c in m.ravel()] for m in row] for row in res["r00"]],
        "cell_mm": res["cell_mm"], "thickness_mm": res["thickness_mm"], "unknowns": res["unknowns"],
        "tets": res["tets"], "elapsed_s": time.time() - t0, "notes": res["notes"], "adaptive": res.get("adaptive"),
        "uncertainty": _uncertainty_json(res.get("uncertainty")),
        "compute": res.get("compute"), "walls": res.get("walls"),
        "half_cell": bool(res.get("half_cell")), "out_of_core": res.get("out_of_core") or None,
        "eps_fs": None if res.get("eps_fs") is None else {"re": res["eps_fs"].real.tolist(), "im": res["eps_fs"].imag.tolist()},
        "mu_fs": None if res.get("mu_fs") is None else {"re": res["mu_fs"].real.tolist(), "im": res["mu_fs"].imag.tolist()},
        "describe": f"{res['thickness_mm']:.3f} mm thick, unit cell {res['cell_mm'][0]:.3f} x {res['cell_mm'][1]:.3f} mm",
    }
    wg = res.get("guide")
    cz = lambda v: None if v is None else {"re": np.real(v).tolist(), "im": np.imag(v).tolist()}      # noqa: E731
    if wg:
        data["guide"] = {"a_mm": wg["a_mm"], "b_mm": wg["b_mm"], "theta_deg": np.asarray(wg["theta_deg"]).tolist(),
                         "cells": wg["cells"], "exact_tiling": wg["exact_tiling"], "fit": wg.get("fit"), "half_cell": bool(wg.get("half_cell")), "S11": cz(wg["S11"]), "S21": cz(wg["S21"]),
                         "eps": cz(wg["eps"]), "mu": cz(wg["mu"])}
        data["describe"] += f" · waveguide-equivalent, {wg['a_mm']:.2f} x {wg['b_mm']:.2f} mm guide"
    with open(os.path.join(out_dir, "results.json"), "w") as fh:
        json.dump(data, fh)
    summ = {"kind": "floquet", "R_mean": float(R[0].mean()), "T_mean": float(T[0].mean()), "A_mean": float(A[0].mean()),
            "R_best_db": float(rdb[0].max(axis=1)[i_best]), "f_best_ghz": float(f[i_best]),
            "angles_deg": res["angles_deg"].tolist(), "backing": res["backing"],
            "eps_eff_mid": None if res.get("eps_fs") is None else [float(res["eps_fs"][len(f) // 2].real),
                                                                   float(res["eps_fs"][len(f) // 2].imag)],
            "rcs_reduction_max_db": None, "placement": "periodic", "thickness_mm": res["thickness_mm"],
            "unknowns": res["unknowns"], "materials_text": mtext, "f_mid_ghz": float(f[len(f) // 2])}
    if wg:
        summ["guide"] = True
        if wg["eps"] is not None:
            summ["eps_eff_mid"] = [float(wg["eps"][len(f) // 2].real), float(wg["eps"][len(f) // 2].imag)]
    if res.get("adaptive"):
        ad = res["adaptive"]
        summ["adaptive"] = {"converged": ad["converged"], "passes": len(ad["passes"]), "delta_s": ad["delta_s"], "tets": ad["tets"]}
    if res.get("uncertainty"):
        un = res["uncertainty"]
        summ["uncertainty"] = {"r": float(np.max(un["r"])), "R": float(np.max(un["R"])), "A": float(np.max(un["A"]))}
    say(f"Plane-wave study saved: best reflectance {summ['R_best_db']:.1f} dB at {summ['f_best_ghz']:.2f} GHz "
        f"({res['angles_deg'][0]:g} deg, worse polarization)", "OK")
    return sorted(os.listdir(out_dir)), summ


def _level(msg):
    m = msg.lower()
    if m.startswith("error"):
        return "ERR"
    if m.startswith("warn") or "not watertight" in m:
        return "WARN"
    if m.startswith(("two-port sweep done", "metal-backed check:", "done in", "adaptive refinement converged")):
        return "OK"
    return "INFO"


def summary(res):
    t, r = res["table"], res["rcs"]
    mid = len(res["freqs"]) // 2
    out = {
        "R_mean": float(t.R.mean()), "T_mean": float(t["T"].mean()), "A_mean": float(t.A.mean()),
        "eps_eff_mid": None if res["eps1"] is None else [float(res["eps1"][mid].real), float(res["eps1"][mid].imag)],
        "f_mid_ghz": float(res["freqs"][mid] / 1e9),
        "rcs_reduction_max_db": None if r is None else float(r["reduction_db"].min()),
        "rcs_reduction_min_db": None if r is None else float(r["reduction_db"].max()),
        "placement": res.get("placement", "periodic"),
        "thickness_mm": float(res["thickness_m"] * 1e3), "unknowns": int(res["unknowns"]),
        "elapsed_s": float(res["elapsed_s"]),
        "hs": None if res.get("hs") is None else [float(res["hs"][0].real), float(res["hs"][1].real)],
        "mu_eff_mid": None if res.get("mu1") is None else [float(res["mu1"][mid].real), float(res["mu1"][mid].imag)],
        "layers_mid": None if res["eps1"] is not None or not res.get("layers") else
        [{"name": L["name"], "eps": [float(L["eps"][mid].real), float(L["eps"][mid].imag)],
          "mu": [float(L["mu"][mid].real), float(L["mu"][mid].imag)], "thickness_mm": float(L["thickness_m"] * 1e3)}
         for L in res["layers"] if L["name"] != "air spacer"],
        "n_parts": len(res.get("parts") or [1]),
        "materials_text": materials_text(res),
    }
    if res["check"] is not None:
        c = res["check"]
        out["check_max_dgamma"] = float(abs(c["gamma_fem"] - c["gamma_model"]).max())
    if res.get("validity") is not None:
        out["validity"] = res["validity"]["verdict"]
    if res.get("kk") is not None:
        out["kk"] = res["kk"]["verdict"]
    if res.get("convergence") is not None:
        q = res["convergence"]["quantities"]
        out["convergence"] = {k: float(v["gci_max"]) for k, v in q.items()}
    if res.get("compute"):
        out["compute"] = res["compute"]["used"]
    if res.get("adaptive"):
        ad = res["adaptive"]
        out["adaptive"] = {"converged": ad["converged"], "passes": len(ad["passes"]), "delta_s": ad["delta_s"], "tets": ad["tets"]}
    if res.get("uncertainty"):
        un = res["uncertainty"]
        e = un.get("eps1")
        out["uncertainty"] = {"S": float(max(un[k] for k in ("S11", "S21", "S12", "S22") if un[k] is not None)),
                              "A": float(np.max(un["A"])),
                              "eps_mid": None if e is None or not np.isfinite(e[mid]) else float(e[mid])}
    if res.get("sweep"):
        out["fast_sweep"] = {"solves": res["sweep"]["solves"], "points": res["sweep"]["points"]}
    if res.get("fields"):
        pk = next((a for a in res["fields"]["at"] if a["peak"]), res["fields"]["at"][0])
        out["fields_peak"] = {"f_ghz": float(pk["f_ghz"]), "absorbed": float(pk["absorbed"])}
    return out


BATCH_MAX = 10
BATCHES_DIR = os.path.join(paths.DATA_DIR, "batches")


class Batch:
    """Studies run one after another. items: [{name, eps, mu, label, geometry, settings}]; a failed study
    does not stop the batch, Stop ends the running study and skips the rest."""

    def __init__(self, label, target, shape_name, items):
        self.id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "_" + _slug(label)[:40]
        self.label, self.target, self.shape_name = label, target, shape_name
        self.created = datetime.datetime.now().isoformat(timespec="seconds")
        self.state = "running"                     # running, done, cancelled
        self.current = 0
        self.cancelled = False
        self.excitation = items[0]["settings"].get("excitation") if items else None
        self._work = [(it.pop("geometry"), it.pop("settings")) for it in items]
        self.items = [dict(it, state="queued", run_id=None, error=None) for it in items]

    def record(self):
        rec = {"id": self.id, "label": self.label, "target": self.target, "shape": self.shape_name,
               "created": self.created, "state": self.state, "current": self.current, "excitation": self.excitation,
               "items": [dict(it) for it in self.items]}
        return rec

    def save(self):
        os.makedirs(BATCHES_DIR, exist_ok=True)
        tmp = os.path.join(BATCHES_DIR, self.id + ".json.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.record(), fh, indent=1)
        os.replace(tmp, os.path.join(BATCHES_DIR, self.id + ".json"))


class Manager:
    """One study at a time; finished runs live in projects/<run_id>/."""

    def __init__(self):
        os.makedirs(paths.PROJECTS_DIR, exist_ok=True)
        self.job = None
        self.batch = None
        self._lock = threading.Lock()

    def busy(self):
        return (self.job is not None and self.job.state in ("queued", "running")) or \
            (self.batch is not None and self.batch.state == "running")

    def start(self, geometry, shape_name, label, settings_dict):
        with self._lock:
            if self.busy():
                raise RuntimeError("a study is already running")
            settings = user_settings(settings_dict)
            self.job = Job(geometry, shape_name, label or "study", settings)
            threading.Thread(target=self.job.run, daemon=True).start()
            return self.job

    def start_pipeline(self, batch):
        """A batch that prepares its own studies (shapebatch.ShapeBatch): batch.run(self) in a thread."""
        with self._lock:
            if self.busy():
                raise RuntimeError("a study is already running")
            self.batch = batch
            batch.save()
            threading.Thread(target=batch.run, args=(self,), daemon=True).start()
            return batch

    def set_job(self, job):
        with self._lock:
            self.job = job

    def run_study(self, geometry, shape_name, label, settings_dict, intro=None):
        """Run one study now, in this thread (a pipeline batch's simulation step). Returns the Job."""
        job = Job(geometry, shape_name, label, user_settings(settings_dict))
        if intro:
            job.say(intro)
        self.set_job(job)
        job.run()
        return job

    def start_batch(self, label, target, shape_name, items):
        """items: [{name, eps, mu, label, geometry, settings dict}], run in order."""
        with self._lock:
            if self.busy():
                raise RuntimeError("a study is already running")
            self.batch = Batch(label, target, shape_name, items)
            self.batch.save()
            threading.Thread(target=self._run_batch, args=(self.batch,), daemon=True).start()
            return self.batch

    def _run_batch(self, b):
        for i, (it, (geometry, settings)) in enumerate(zip(b.items, b._work)):
            if b.cancelled:
                it["state"] = "skipped"
                continue
            b.current = i
            job = Job(geometry, b.shape_name, it["label"], user_settings(settings))
            job.say(f"Batch '{b.label}': study {i + 1} of {len(b.items)}, {it['name']}")
            with self._lock:
                self.job = job
            it["state"] = "running"
            b.save()
            job.run()
            it.update(state=job.state, run_id=job.run_id, error=job.error)
            if job.state == "cancelled":
                b.cancelled = True
            b.save()
        b._work = []
        b.state = "cancelled" if b.cancelled else "done"
        b.save()

    def cancel(self):
        """Stop the running study; in a batch, the studies still waiting are skipped."""
        if self.batch is not None and self.batch.state == "running":
            self.batch.cancelled = True
        if self.job:
            self.job.cancel()

    def batch_status(self):
        """The running (or last) batch, with the progress of its running study."""
        b = self.batch
        if b is None:
            return None
        out = b.record()
        job = self.job
        if b.state == "running" and job is not None and job.state == "running":
            out["progress"], out["message"] = job.progress, job.message
        return out

    def batches(self):
        """Every saved batch, newest first."""
        out = []
        if not os.path.isdir(BATCHES_DIR):
            return out
        for n in sorted(os.listdir(BATCHES_DIR), reverse=True):
            if not n.endswith(".json"):
                continue
            if self.batch is not None and n == self.batch.id + ".json":
                out.append(self.batch_status())
                continue
            try:
                with open(os.path.join(BATCHES_DIR, n), encoding="utf-8") as fh:
                    rec = json.load(fh)
            except (OSError, ValueError):
                continue
            if rec.get("state") == "running":                   # the app closed while it ran
                rec["state"] = "cancelled"
                if "phase" in rec:
                    rec["phase"] = "done"
                for it in rec["items"]:                         # any unfinished step (a shapes batch has more)
                    if it["state"] not in ("done", "failed", "cancelled", "skipped"):
                        it["state"] = "skipped"
            out.append(rec)
        return out

    def delete_batch(self, batch_id):
        """Forget a batch record (its runs stay in the run history)."""
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", batch_id or "") or (self.batch and self.batch.id == batch_id and self.busy()):
            raise KeyError(batch_id)
        os.remove(os.path.join(BATCHES_DIR, batch_id + ".json"))

    def runs(self):
        out, notes = [], runnotes.all()
        for d in sorted(os.listdir(paths.PROJECTS_DIR), reverse=True):
            if d.endswith(".partial"):
                continue
            meta = os.path.join(paths.PROJECTS_DIR, d, "meta.json")
            if os.path.isfile(meta):
                with open(meta) as fh:
                    m = json.load(fh)
                m.update(notes.get(m.get("id")) or {"note": "", "tags": []})      # the user's notes and tags (runnotes.py)
                out.append(m)
        return out

    def run_dir(self, run_id):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", run_id or ""):
            raise KeyError(run_id)
        d = os.path.join(paths.PROJECTS_DIR, run_id)
        if not os.path.isdir(d):
            raise KeyError(run_id)
        return d

    def delete(self, run_id):
        shutil.rmtree(self.run_dir(run_id))
