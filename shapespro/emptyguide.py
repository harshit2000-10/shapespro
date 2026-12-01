"""Empty-guide test: the waveguide with no sample, solved with the run's mesh settings, to show how much each
termination behind the sample reflects (the modal wave port and/or the optional PML; femsolver.study.empty_guide).

It runs in its own process, like a study, so running out of memory cannot take the server down, and it is
refused while a study runs (both would compete for the memory). The last result is kept until the next test.
"""
import multiprocessing
import os
import queue
import threading
import time

from . import paths  # noqa: F401  (makes femsolver importable)
from femsolver import threads
from femsolver.study import StudySettings


def _worker(settings, terms, q):
    try:
        from femsolver.study import empty_guide
        out = empty_guide(settings, terms, say=lambda m: q.put(("log", m)),
                          report=lambda frac, msg: q.put(("progress", frac, msg)))
        q.put(("done", out))
    except Exception as exc:                                   # noqa: BLE001 - reported to the user
        q.put(("error", f"{type(exc).__name__}: {exc}"))


class EmptyGuideTest:
    def __init__(self):
        self._lock = threading.Lock()
        self.state, self.progress, self.message, self.error, self.result, self.log = "idle", 0.0, "", None, None, []
        self.started = None
        self._cancel = threading.Event()

    def running(self):
        return self.state == "running"

    def status(self):
        with self._lock:
            return {"state": self.state, "progress": self.progress, "message": self.message, "error": self.error,
                    "elapsed_s": time.time() - self.started if self.started and self.state == "running" else None,
                    "log": self.log[-20:], "result": self.result}

    def start(self, settings_dict, terms):
        terms = [t for t in ("port", "pml") if t in (terms or [])]
        if not terms:
            raise ValueError("choose the wave port, the PML, or both")
        s = StudySettings.from_dict(settings_dict or {})
        if s.excitation != "waveguide":
            raise ValueError("the empty-guide test is for waveguide runs: choose Waveguide in step 3")
        with self._lock:
            if self.state == "running":
                raise RuntimeError("an empty-guide test is already running")
            self.state, self.progress, self.message, self.error, self.log = "running", 0.0, "Starting", None, []
            self.started = time.time()
            self._cancel.clear()
        threading.Thread(target=self._run, args=(s, terms), daemon=True, name="Empty-guide test").start()

    def cancel(self):
        self._cancel.set()

    def _run(self, s, terms):
        ctx = multiprocessing.get_context("spawn")
        q = ctx.Queue()
        proc = ctx.Process(target=_worker, args=(s, terms, q), daemon=True, name="ShapeSpro empty-guide test")
        env = threads.environment(s.threads)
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
        while True:
            if self._cancel.is_set():
                proc.terminate()
                proc.join(10)
                with self._lock:
                    self.state, self.message = "cancelled", "Stopped"
                return
            try:
                kind, *data = q.get(timeout=0.2)
            except queue.Empty:
                if not proc.is_alive():
                    with self._lock:
                        self.state, self.message = "failed", "Failed"
                        self.error = f"the solver process ended unexpectedly (exit code {proc.exitcode}); it may have run out of memory"
                    return
                continue
            with self._lock:
                if kind == "progress":
                    self.progress, self.message = data
                elif kind == "log":
                    self.log.append(data[0])
                elif kind == "done":
                    self.state, self.progress, self.message, self.result = "done", 1.0, "Finished", data[0]
                elif kind == "error":
                    self.state, self.message, self.error = "failed", "Failed", data[0]
            if kind in ("done", "error"):
                proc.join(10)
                return


TEST = EmptyGuideTest()
