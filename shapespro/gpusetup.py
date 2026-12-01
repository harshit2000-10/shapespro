"""Install the NVIDIA GPU solver libraries into the installed app, with no Python or pip on the PC.

The installed (frozen) ShapeSpro runs its own Python 3.14 and has no pip, so `pip install "nvmath-python[cu12]"` can only
be done by hand with a matching Python. This module does it itself: it downloads the exact wheels listed in
gpu_manifest.py (every package that pip install would fetch for Windows x64 / CPython 3.14), checks each one's SHA-256,
unpacks them into %LOCALAPPDATA%\\ShapeSpro\\gpu (femsolver.gpu.libs_dir) and writes a marker with the Python version.
Downloads land in gpu.download first and are kept until the install finishes, so an interrupted install resumes.

Offline PC: `ShapeSpro.exe --gpu-pack D:\\folder` on any PC with internet writes the wheels to a folder; copy it over and
install from that folder (the app's "Install from a folder" field, or `ShapeSpro.exe --gpu-install --from D:\\folder`).
The files are checked against the same SHA-256 list either way.
"""
import hashlib
import json
import os
import shutil
import sys
import threading
import time
import urllib.request
import zipfile

from .version import __version__
from .gpu_manifest import PACKAGES, PLATFORM, PYTHON, REQUIREMENT

MARKER = "shapespro_gpu.json"
CHUNK = 1 << 20


def gpu_dir():
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return os.environ.get("SHAPESPRO_GPU_LIBS") or os.path.join(base, "ShapeSpro", "gpu")


def total_bytes():
    return sum(p["size"] for p in PACKAGES)


def python_ok():
    """The manifest's wheels are compiled for one Python version and platform."""
    return tuple(sys.version_info[:2]) == tuple(PYTHON) and os.name == "nt" and sys.maxsize > 2**32


def installed():
    """The marker of an installed set, or None."""
    try:
        with open(os.path.join(gpu_dir(), MARKER), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def plan():
    """What an install would do, for the interface."""
    d = gpu_dir()
    try:
        free = shutil.disk_usage(os.path.dirname(d) if os.path.isdir(os.path.dirname(d)) else os.path.expanduser("~")).free
    except OSError:
        free = None
    return {"dir": d, "download_mb": round(total_bytes() / 1e6), "need_mb": round(3.2 * total_bytes() / 1e6),
            "free_mb": None if free is None else round(free / 1e6), "packages": len(PACKAGES), "requirement": REQUIREMENT,
            "python_ok": python_ok(), "python": f"{PYTHON[0]}.{PYTHON[1]}", "installed": installed()}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _target(name):
    """Where a wheel member goes in a --target install ('X.data/purelib|platlib/...' -> root; other .data skipped)."""
    parts = name.split("/")
    if parts[0].endswith(".data"):
        if len(parts) > 2 and parts[1] in ("purelib", "platlib"):
            return "/".join(parts[2:])
        return None                                       # scripts, headers, data: not needed by the app
    return name


def unpack(wheel, dest):
    """Unpack one wheel into dest as pip install --target does (members only below dest)."""
    root = os.path.abspath(dest)
    with zipfile.ZipFile(wheel) as z:
        for info in z.infolist():
            rel = _target(info.filename)
            if not rel or rel.endswith("/"):
                continue
            out = os.path.abspath(os.path.join(root, rel))
            if not out.startswith(root + os.sep):
                raise ValueError(f"{os.path.basename(wheel)}: member {info.filename!r} would land outside the folder")
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with z.open(info) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst, CHUNK)


class Installer:
    """One install at a time, in a background thread; status() for the interface."""

    def __init__(self):
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self.state, self.message, self.error, self.done, self.log = "idle", "", None, 0, []
        self.started = None

    def status(self):
        with self._lock:
            return {"state": self.state, "message": self.message, "error": self.error, "done_mb": round(self.done / 1e6),
                    "total_mb": round(total_bytes() / 1e6), "progress": self.done / max(total_bytes(), 1),
                    "elapsed_s": time.time() - self.started if self.started and self.state == "running" else None,
                    "log": self.log[-12:]}

    def running(self):
        return self.state == "running"

    def _say(self, msg, **kw):
        with self._lock:
            self.message = msg
            self.log.append(msg)
            for k, v in kw.items():
                setattr(self, k, v)

    def start(self, source=None, on_done=None):
        if not python_ok():
            raise ValueError(f"the GPU libraries are packaged for the installed app (Windows x64, Python {PYTHON[0]}.{PYTHON[1]}); "
                             f"this ShapeSpro runs Python {sys.version_info[0]}.{sys.version_info[1]}: install them with "
                             f'pip install "{REQUIREMENT}" instead')
        if source and not os.path.isdir(source):
            raise ValueError(f"folder not found: {source}")
        with self._lock:
            if self.state == "running":
                raise RuntimeError("the GPU libraries are already being installed")
            self.state, self.error, self.done, self.log, self.message = "running", None, 0, [], "Starting"
            self.started = time.time()
            self._cancel.clear()
        threading.Thread(target=self._run, args=(source, on_done), daemon=True, name="GPU install").start()

    def cancel(self):
        self._cancel.set()

    def _run(self, source, on_done):
        try:
            self.install(source)
            self._say("GPU libraries installed", state="done")
            if on_done:
                on_done()
        except _Cancelled:
            self._say("Stopped; the files downloaded so far are kept for the next attempt", state="cancelled")
        except Exception as exc:                          # noqa: BLE001 - reported to the user
            self._say(f"Failed: {exc}", state="failed", error=f"{type(exc).__name__}: {exc}")

    def install(self, source=None):
        """Fetch (or take from `source`), verify and unpack every package, then swap the new set in."""
        d = gpu_dir()
        cache, staging = d + ".download", d + ".partial"
        os.makedirs(cache, exist_ok=True)
        need = 3.2 * total_bytes()                         # wheels + unpacked libraries (+ the old set while swapping)
        free = shutil.disk_usage(cache).free
        if free < need * (0.4 if source else 1.0):
            raise OSError(f"not enough disk space: about {need / 1e9:.1f} GB needed on {os.path.splitdrive(cache)[0] or '/'}, "
                          f"{free / 1e9:.1f} GB free")
        files = []
        for k, p in enumerate(PACKAGES):
            self._check()
            here = os.path.join(source, p["file"]) if source else None
            if here and os.path.isfile(here):
                self._say(f"Checking {p['name']} {p['version']} ({k + 1}/{len(PACKAGES)})")
                if _sha256(here) != p["sha256"]:
                    raise ValueError(f"{p['file']} in {source} does not match its SHA-256: download it again")
                files.append(here)
                self.done += p["size"]
                continue
            if source:
                raise FileNotFoundError(f"{p['file']} is missing from {source} (make the folder with --gpu-pack)")
            files.append(self._download(p, cache, k))
        self._check()
        shutil.rmtree(staging, ignore_errors=True)
        os.makedirs(staging)
        for k, (p, f) in enumerate(zip(PACKAGES, files)):
            self._check()
            self._say(f"Unpacking {p['name']} ({k + 1}/{len(PACKAGES)})")
            unpack(f, staging)
        with open(os.path.join(staging, MARKER), "w", encoding="utf-8") as fh:
            json.dump({"python": f"{PYTHON[0]}.{PYTHON[1]}", "platform": PLATFORM, "requirement": REQUIREMENT,
                       "packages": {p["name"]: p["version"] for p in PACKAGES}, "installed": time.strftime("%Y-%m-%d %H:%M"),
                       "by": f"ShapeSpro {__version__}"}, fh, indent=1)
        old = d + ".old"
        shutil.rmtree(old, ignore_errors=True)
        if os.path.isdir(d):
            os.replace(d, old)
        os.replace(staging, d)
        shutil.rmtree(old, ignore_errors=True)
        shutil.rmtree(cache, ignore_errors=True)

    def _check(self):
        if self._cancel.is_set():
            raise _Cancelled()

    def _download(self, p, cache, k):
        path = os.path.join(cache, p["file"])
        if os.path.isfile(path) and os.path.getsize(path) == p["size"] and _sha256(path) == p["sha256"]:
            self.done += p["size"]                         # kept from an earlier attempt
            return path
        part = path + ".part"
        for attempt in range(3):
            self._say(f"Downloading {p['name']} {p['version']} ({k + 1}/{len(PACKAGES)}, {p['size'] / 1e6:.0f} MB)")
            start = self.done
            h = hashlib.sha256()
            try:
                req = urllib.request.Request(p["url"], headers={"User-Agent": f"ShapeSpro/{__version__} (GPU setup)"})
                with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as out:
                    for block in iter(lambda: r.read(CHUNK), b""):
                        self._check()
                        out.write(block)
                        h.update(block)
                        self.done += len(block)
                if h.hexdigest() != p["sha256"]:
                    raise ValueError(f"{p['file']}: the download does not match its SHA-256")
                os.replace(part, path)
                return path
            except _Cancelled:
                raise
            except Exception as exc:                      # noqa: BLE001 - network: retry twice
                self.done = start
                if attempt == 2:
                    raise RuntimeError(f"could not download {p['file']} from PyPI ({exc}); check the internet connection, "
                                       "or install from a folder made with --gpu-pack") from exc
                time.sleep(3)
        raise RuntimeError("unreachable")


class _Cancelled(Exception):
    pass


def make_pack(folder, progress=print):
    """Download every wheel into `folder` (any PC with internet) for an offline install."""
    os.makedirs(folder, exist_ok=True)
    inst = Installer()
    for k, p in enumerate(PACKAGES):
        path = os.path.join(folder, p["file"])
        if os.path.isfile(path) and _sha256(path) == p["sha256"]:
            progress(f"  have   {p['file']}")
            continue
        got = inst._download(p, folder, k)
        progress(f"  got    {os.path.basename(got)}")
    with open(os.path.join(folder, "README.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"ShapeSpro GPU libraries ({REQUIREMENT}, Windows x64, Python {PYTHON[0]}.{PYTHON[1]}): {len(PACKAGES)} wheels.\n"
                 "On the PC with the NVIDIA GPU: ShapeSpro -> Mesh & solver -> Compute device -> Install from a folder,\n"
                 "or run:  ShapeSpro.exe --gpu-install --from <this folder>\n")
    return folder


INSTALLER = Installer()
