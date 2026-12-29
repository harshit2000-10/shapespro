# PyInstaller spec: one-folder Windows build.   Run from the ShapeSpro folder:  pyinstaller packaging/ShapeSpro.spec
import os
from PyInstaller.utils.hooks import collect_all, collect_submodules

APP = os.path.abspath(os.path.join(SPECPATH, ".."))             # noqa: F821  (SPECPATH is set by PyInstaller)
ROOT = os.path.dirname(APP)
SOLVER = os.path.join(APP, "fem_em_solver")                     # repository layout (solver inside the repo)
if not os.path.isdir(os.path.join(SOLVER, "femsolver")):
    SOLVER = os.path.join(ROOT, "fem_em_solver")                # older layout: sibling folder

datas = [(os.path.join(APP, d), d) for d in ("web", "examples")]
# the shipped material library only: data/msu_thz/*.xlsx are the sources it is compiled from
# (python -m shapespro.materials build-msu) and run notes / user materials live in the user's data folder
datas += [(os.path.join(APP, "data", "materials", "msu_thz.json"), os.path.join("data", "materials"))]
datas += [(os.path.join(SOLVER, "femsolver", "data"), os.path.join("femsolver", "data"))]
binaries = []
# solver modules the app never imports (used by the solver's own tests and scripts only)
LIB_ONLY = ("femsolver.bandstructure", "femsolver.tolerance", "femsolver.fixtures")
hidden = collect_submodules("shapespro") + [m for m in collect_submodules("femsolver") if m not in LIB_ONLY] + ["gyroid_tpms"]
hidden += ["psutil", "winreg"]                                   # sysprofile: physical cores, CPU name
# standard-library modules that nvmath-python / cuda-bindings / cuda-core / cuda-pathfinder import (scanned from their
# wheels): they are loaded at run time from %LOCALAPPDATA%\ShapeSpro\gpu (shapespro/gpusetup.py), not bundled, so the
# app must already contain the standard modules they need
hidden += ["ctypes", "ctypes.util", "ctypes.wintypes", "dataclasses", "glob", "logging", "logging.handlers", "pickle", "platform",
           "random", "shlex", "sysconfig", "timeit", "rlcompleter", "site", "importlib.metadata", "importlib.resources",
           "numbers", "atexit", "weakref", "tempfile", "pathlib", "hashlib", "zipfile", "urllib.request", "ssl"]
hidden += ["matplotlib.backends.backend_pdf", "matplotlib.backends.backend_ps", "matplotlib.backends.backend_svg"]  # figure editor

import gmsh                                                       # gmsh.py is a single module; its DLL sits outside the package
binaries += [(gmsh.libpath, ".")]                                 # gmsh.py looks for it beside itself

import skimage.measure                                             # noqa: F401  (required: without it gyroid_tpms falls back to
hidden += ["skimage.measure"]                                     # marching tetrahedra, whose cells often fail the pre-check)

import glob, pypardiso                                            # Intel MKL runtime for PARDISO (found by shapespro/paths.py)
_mkl = os.path.dirname(str(pypardiso.PyPardisoSolver().libmkl._name))
_skip = ("blacs", "scalapack", "cdft", "msmpi", "intelmpi", "tbb", "_db", "stubs")
binaries += [(f, os.path.join("Library", "bin")) for f in glob.glob(os.path.join(_mkl, "*.dll"))
             if os.path.basename(f).startswith(("mkl_", "libiomp5md", "libimalloc")) and not any(k in f for k in _skip)]

for pkg in ("pypardiso", "vtkmodules", "trimesh", "openpyxl", "docx", "pymupdf",
            "webview", "pythonnet", "clr_loader", "proxy_tools", "bottle"):    # packages with DLLs / data files
    try:
        d, b, h = collect_all(pkg)
        datas += d; binaries += b; hidden += h
    except Exception as exc:
        print("collect_all failed for", pkg, exc)

# Optional extras are not bundled (the app detects their absence), nor are unrelated packages from this PC.
EXCLUDES = ["pysr", "juliacall", "julia", "torch", "tensorflow", "sklearn", "numba", "nvmath", "cupy", "cuda",
            "pyarrow",                                           # optional for pandas, never used here (84 MB)
            "tkinter", "IPython", "jupyter", "notebook", "pytest", "PyQt5", "PyQt6", "PySide2", "PySide6",
            "webview.platforms.qt", "webview.platforms.gtk", "webview.platforms.cocoa"] + list(LIB_ONLY)

a = Analysis([os.path.join(APP, "ShapeSpro.py")], pathex=[APP, ROOT, SOLVER], binaries=binaries, datas=datas,   # noqa: F821
             hiddenimports=hidden, excludes=EXCLUDES, noarchive=False)
# logos the app never loads (the README and the docs use them from the repository)
UNUSED_ASSETS = {"logo-wordmark.png", "logo-wordmark.svg", "logo_32.png", "logo_64.png", "logo_128.png", "logo_256.png", "logo_512.png"}
a.datas = [d for d in a.datas if not (os.path.basename(d[0]) in UNUSED_ASSETS and "assets" in d[0].replace("\\", "/").split("/"))]
pyz = PYZ(a.pure)                                                                                               # noqa: F821
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="ShapeSpro", console=False,                           # noqa: F821
          icon=os.path.join(APP, "web", "assets", "ShapeSpro.ico"))
coll = COLLECT(exe, a.binaries, a.datas, name="ShapeSpro", strip=False, upx=False)                              # noqa: F821
