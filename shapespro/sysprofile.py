"""This PC's configuration, and the settings that use it best ("Optimise for this PC").

    profile(refresh=False) -> {cpu, memory, gpu, solver, disk, plan, notes}

What is detected: the CPU model and its physical and logical cores, total and free memory, the GPU (and whether
the GPU solver can use it), the sparse solver library, and the free disk space where the runs are saved.

What it decides (plan), applied to every estimate and run while "Optimise for this PC" is on (settings.auto_system):
  threads  every physical core: the factorizations do not profit from hyper-threads (on a 14-core / 18-thread
           Core Ultra 5 125H a 226k-unknown WR-90 factorization took 6.7 s on 14 threads, 7.8 s on the old default
           of 6 and 7.2 s on 18)
  compute  "auto": an NVIDIA GPU with the solver library is used only where it proves as accurate and faster on
           the actual matrix; without one, the CPU (MKL PARDISO)
  mesh     fitted to this PC's memory at run time (femsolver.study.fit_to_memory): the requested mesh when it fits,
           otherwise coarsened until it fits 75 % of the RAM and 90 % of the memory free now, so a run does not
           run out of memory; the run's report records the mesh it used
"""
import os
import platform
import shutil
import time

from . import paths  # noqa: F401  (puts femsolver on the path)
from femsolver import gpu, sysinfo, threads

_CACHE = {}


def cpu_name():
    """The processor's marketing name (Windows registry; platform elsewhere)."""
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return " ".join(str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).split())
        except OSError:
            pass
    return platform.processor() or platform.machine() or "unknown CPU"


def _static():
    """The parts that do not change while the program runs (CPU, GPU, solver library); detected once."""
    if "static" not in _CACHE:
        from femsolver import linsolve
        g = gpu.detect()
        _CACHE["static"] = {
            "cpu": {"name": cpu_name(), "physical": threads.physical_cores(), "logical": os.cpu_count() or 1},
            "gpu": {"name": g.get("name"), "others": g.get("others", []), "present": bool(g.get("present")),
                    "usable": bool(g.get("usable")), "fp64": g.get("fp64"), "memory_gb": g.get("memory_gb"), "text": g.get("text", "")},
            "solver": "Intel MKL PARDISO" if linsolve.HAVE_PARDISO else "SciPy SuperLU (MKL not found: slower)",
            "os": f"{platform.system()} {platform.release()}",
        }
    return _CACHE["static"]


def profile(refresh=False, projects_dir=None):
    """The configuration and the plan; free memory and disk are read again every time."""
    st = _static()
    avail, total = sysinfo.memory_gb()
    disk = None
    if projects_dir:
        try:
            disk = shutil.disk_usage(projects_dir).free / 2**30
        except OSError:
            pass
    from femsolver.study import FIT_RAM
    budget = None if not total else min(FIT_RAM * total, 0.9 * avail if avail else FIT_RAM * total)
    g = st["gpu"]
    plan = {"threads": threads.available(), "compute": "auto", "mesh_fit": True,
            "memory_budget_gb": budget, "device": "GPU where it proves faster, otherwise CPU" if g["usable"] else "CPU"}
    notes = []
    if not g["present"]:
        notes.append(g["text"] or "No NVIDIA GPU: studies run on the CPU.")
    elif not g["usable"]:
        notes.append(g["text"])
    elif g["fp64"] == "limited":
        notes.append(f"{g['name']}: low double-precision rate; Auto keeps it only where it is faster than the CPU.")
    if total and total < 12:
        notes.append(f"{total:.0f} GB of RAM: fine meshes and thick samples will be coarsened to fit; close other programs for large runs.")
    if avail is not None and total and avail < 0.35 * total:
        notes.append(f"Only {avail:.1f} of {total:.1f} GB is free now: other programs are using memory, so large runs will be coarsened more.")
    if disk is not None and disk < 5:
        notes.append(f"Only {disk:.1f} GB free on the drive where runs are saved: 3-D fields and large runs need several GB.")
    if "SuperLU" in st["solver"]:
        notes.append("Intel MKL PARDISO was not found: the sparse solver is several times slower.")
    return {"cpu": st["cpu"], "gpu": g, "solver": st["solver"], "os": st["os"],
            "memory": {"total_gb": total, "available_gb": avail}, "disk_free_gb": disk, "plan": plan, "notes": notes,
            "checked": time.strftime("%H:%M:%S")}


def apply(s):
    """The settings with the plan applied when "Optimise for this PC" is on (s.auto_system); unchanged otherwise.
    The mesh itself is fitted later, by the caller's fit_to_memory, now that mesh_fit is on."""
    if not getattr(s, "auto_system", False):
        return s
    from dataclasses import replace
    return replace(s, threads=threads.available(), compute="auto", mesh_fit=True)   # a convergence study keeps its meshes (fit_to_memory)


def summary_line(p=None):
    """One line for the run log: what this PC is and how the run uses it."""
    p = p or profile()
    m = p["memory"]
    g = p["gpu"]
    gtxt = (f"GPU {g['name']} (used where faster)" if g["usable"] else
            f"no usable GPU ({', '.join(g['others']) or g['name'] or 'none'}) -> CPU")
    return (f"This PC: {p['cpu']['name']}, {p['cpu']['physical']} cores / {p['cpu']['logical']} threads, "
            f"{(m['total_gb'] or 0):.1f} GB RAM ({(m['available_gb'] or 0):.1f} GB free), {gtxt}, {p['solver']}.")
