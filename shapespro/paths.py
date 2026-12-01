"""Locations used by ShapeSpro; also makes the solver importable.

Program files (APP_DIR: web, data, examples) are read-only once installed under Program Files. Everything the
user creates (runs, uploads, logs, saved materials, design-law refits) goes to DATA_DIR:

  - SHAPESPRO_HOME environment variable, if set;
  - a source checkout (not frozen) keeps the old layout, so existing runs stay where they are;
  - an installed (frozen) app uses Documents\\ShapeSpro, with logs and settings in %LOCALAPPDATA%\\ShapeSpro.
"""
import os
import sys

FROZEN = bool(getattr(sys, "frozen", False))
APP_DIR = (getattr(sys, "_MEIPASS", None) or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT_DIR = os.path.dirname(APP_DIR)                                      # folder holding fem_em_solver
WEB_DIR = os.path.join(APP_DIR, "web")


def _solver_dir():
    for d in (os.environ.get("SHAPESPRO_SOLVER"),
              APP_DIR if FROZEN else None,                               # installed app: femsolver sits in the bundle
              os.path.join(APP_DIR, "fem_em_solver"),                    # merged repository
              os.path.join(ROOT_DIR, "fem_em_solver")):                  # sibling folder (development)
        if d and os.path.isdir(os.path.join(d, "femsolver")):
            return d
    return os.path.join(ROOT_DIR, "fem_em_solver")


SOLVER_DIR = _solver_dir()


def _documents():
    home = os.path.expanduser("~")
    for d in (os.path.join(home, "Documents"), os.path.join(home, "OneDrive", "Documents")):
        if os.path.isdir(d):
            return d
    return home


def _data_dirs():
    env = os.environ.get("SHAPESPRO_HOME")
    if env:
        return env, env
    if not FROZEN:
        return APP_DIR, APP_DIR
    local = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "ShapeSpro")
    return os.path.join(_documents(), "ShapeSpro"), local


DATA_DIR, STATE_DIR = _data_dirs()                  # user files / logs + window profile
PROJECTS_DIR = os.path.join(DATA_DIR, "projects")
UPLOADS_DIR = os.path.join(DATA_DIR, "uploads")
USER_DATA_DIR = os.path.join(DATA_DIR, "data")      # saved materials, design-law refits (shipped data stays in APP_DIR/data)
LOG_DIR = os.path.join(STATE_DIR, "logs")

if FROZEN:                                          # Intel MKL (PARDISO) is bundled in Library/bin
    _mkl = os.path.join(APP_DIR, "Library", "bin")
    if os.path.isdir(_mkl):
        os.environ.setdefault("PYPARDISO_MKL_RT", os.path.join(_mkl, "mkl_rt.3.dll"))
        os.add_dll_directory(_mkl)

for p in (SOLVER_DIR, ROOT_DIR, APP_DIR):           # femsolver package; gyroid_tpms.py lives in ROOT_DIR
    if p not in sys.path:
        sys.path.insert(0, p)
