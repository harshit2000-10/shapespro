"""Start ShapeSpro: the local server plus a desktop window.

    python -m shapespro              # opens the app window; closing it stops the server
    python -m shapespro --server     # server only (open the printed URL in any browser)

The window is a native pywebview (WebView2) window when pywebview is installed, otherwise a Microsoft Edge
app window, otherwise the default browser. Starting ShapeSpro while it is already running just opens a
new window on the running instance.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import webbrowser

from . import paths
from .version import __version__

EDGE_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]
TITLE = "ShapeSpro — Lattice EM Simulation Studio"
WINDOW = (1600, 960)


def find_edge():
    for p in EDGE_CANDIDATES:
        if os.path.isfile(p):
            return p
    return shutil.which("msedge")


INSTANCE_FILE = os.path.join(paths.STATE_DIR, "instance.json")      # {"url": ...} of the running server


def _ping(url):
    try:
        with urllib.request.urlopen(url + "api/ping", timeout=1.5) as r:
            return json.loads(r.read()).get("app") == "ShapeSpro"
    except Exception:
        return False


def running_instance(port):
    """URL of the ShapeSpro server already running on this PC, or None (no port scan: a refused
    connection on Windows can take seconds)."""
    try:
        with open(INSTANCE_FILE, encoding="utf-8") as fh:
            url = json.load(fh)["url"]
        if _ping(url):
            return url
    except Exception:
        pass
    return None


def remember_instance(url):
    try:
        os.makedirs(paths.STATE_DIR, exist_ok=True)
        with open(INSTANCE_FILE, "w", encoding="utf-8") as fh:
            json.dump({"url": url}, fh)
    except OSError:
        pass


def window_pywebview(url):
    """Native window; returns False when pywebview (or WebView2) is unavailable."""
    try:
        import webview
    except ImportError:
        return False
    try:
        webview.settings["ALLOW_DOWNLOADS"] = True            # exports (CSV, STL, reports) save from the page
    except Exception:
        pass
    icon = os.path.join(paths.WEB_DIR, "assets", "ShapeSpro.ico")
    webview.create_window(TITLE, url, width=WINDOW[0], height=WINDOW[1], min_size=(1100, 700))
    os.makedirs(os.path.join(paths.STATE_DIR, "window"), exist_ok=True)
    try:
        webview.start(storage_path=os.path.join(paths.STATE_DIR, "window"), icon=icon if os.path.isfile(icon) else None)
    except Exception as exc:                                  # no WebView2 runtime: fall back to Edge
        print("pywebview failed:", exc, flush=True)
        return False
    return True


def window_edge(url):
    edge = find_edge()
    if not edge:
        return False
    profile = os.path.join(paths.STATE_DIR, "window")
    proc = subprocess.Popen([edge, f"--app={url}", f"--user-data-dir={profile}",
                             f"--window-size={WINDOW[0]},{WINDOW[1]}", "--no-first-run", "--no-default-browser-check"])
    proc.wait()
    return True


def open_window(url, httpd=None):
    """Show the app; returns when the window is closed. With `httpd`, also waits for pages to stop pinging."""
    native = window_pywebview(url)
    if not (native or window_edge(url)):
        webbrowser.open(url)
        try:
            while httpd is not None:
                time.sleep(3600)
        except KeyboardInterrupt:
            pass
        return
    if httpd is not None and not native:
        # Edge may hand the window to an already running instance and exit at once, so quit only
        # when no ShapeSpro page has pinged for 30 s (pages ping every 10 s) and no study is running.
        from .server import LAST_SEEN
        while httpd_busy() or time.time() - LAST_SEEN[0] < 30:
            time.sleep(2)
    else:
        while httpd is not None and httpd_busy():             # a study keeps running after its window closed
            time.sleep(2)


def gpu_command(args):
    """--gpu-info / --gpu-test: what GPU this PC has and, for the test, whether the GPU solver works and is faster.
    The installed app has no console, so the JSON also goes to --out (the app's Test GPU button reads it)."""
    import json
    from femsolver import gpu
    out = {"detect": gpu.detect(refresh=True)}
    lines = [out["detect"]["text"]]
    d = out["detect"]
    if d["present"]:
        lines.append(f"  {d['name']} · {d['memory_gb']} GB · compute capability {d['compute_cap']} · driver {d['driver']} · "
                     f"FP64 {'full rate' if d['fp64'] == 'full' else 'limited (about 1/32 of FP32)'}")
    if args.gpu_test:
        out = gpu.benchmark(progress=lambda m: print("  testing " + m, flush=True))
        if out["rows"]:
            lines.append("  unknowns   CPU s    GPU s   speed-up   residual CPU / GPU")
        for r in out["rows"]:
            lines.append(f"  {r['n']:>8,}  {r['cpu_s'] or float('nan'):7.2f}  {r['gpu_s'] or float('nan'):7.2f}   "
                         f"{(r['speedup'] or float('nan')):6.2f}x   {r['cpu_residual'] or 0:.0e} / {r['gpu_residual'] or 0:.0e}"
                         + (f"   {r['error']}" if r["error"] else ""))
        lines.append(out["verdict"])
    print("\n".join(lines), flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh)


def gpu_setup_command(args):
    """--gpu-install [--from DIR] / --gpu-pack DIR (shapespro.gpusetup), with progress on the console."""
    from . import gpusetup
    p = gpusetup.plan()
    if args.gpu_pack:
        print(f"Downloading {p['packages']} GPU library wheels ({p['download_mb']:,} MB) into {args.gpu_pack}", flush=True)
        gpusetup.make_pack(args.gpu_pack, progress=lambda m: print(m, flush=True))
        print("Done. Copy the folder to the GPU PC and run: ShapeSpro.exe --gpu-install --from <folder>", flush=True)
        return
    inst = gpusetup.INSTALLER
    print(f"Installing {p['requirement']} into {p['dir']} ({p['download_mb']:,} MB"
          + (f" from {args.from_dir})" if args.from_dir else " download)"), flush=True)
    inst.start(args.from_dir)
    last = None
    while inst.running():
        st = inst.status()
        if st["message"] != last:
            last = st["message"]
            print(f"  {st['progress']:5.1%}  {last}", flush=True)
        time.sleep(0.5)
    st = inst.status()
    print(st["message"] if st["state"] == "done" else f"Install {st['state']}: {st['error'] or st['message']}", flush=True)
    if st["state"] == "done":
        from femsolver import gpu
        print(gpu.refresh()["text"], flush=True)
        print("Next: ShapeSpro.exe --gpu-test (or Test GPU speed in Mesh & solver)", flush=True)


def main():
    ap = argparse.ArgumentParser(prog="shapespro")
    ap.add_argument("--server", action="store_true", help="run the server only")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--version", action="store_true")
    ap.add_argument("--gpu-info", action="store_true", help="show the NVIDIA GPU and the GPU libraries this PC has")
    ap.add_argument("--gpu-test", action="store_true", help="test the GPU solver and time it against the CPU")
    ap.add_argument("--out", help="with --gpu-info / --gpu-test: also write the result as JSON to this file")
    ap.add_argument("--gpu-install", action="store_true", help="download and install the NVIDIA GPU solver libraries")
    ap.add_argument("--from", dest="from_dir", help="with --gpu-install: install from this folder (made with --gpu-pack)")
    ap.add_argument("--gpu-pack", metavar="FOLDER", help="download the GPU libraries into FOLDER, for a PC without internet")
    args = ap.parse_args()
    if args.version:
        print(__version__)
        return
    if args.gpu_info or args.gpu_test:
        return gpu_command(args)
    if args.gpu_install or args.gpu_pack:
        return gpu_setup_command(args)

    os.makedirs(paths.LOG_DIR, exist_ok=True)
    if sys.stdout is None or not sys.stdout.isatty():     # pythonw / installed app: no console
        log = open(os.path.join(paths.LOG_DIR, "server.log"), "a", buffering=1)
        sys.stdout = sys.stderr = log

    if not args.server:
        url = running_instance(args.port)
        if url:                                           # already running: open another window on it
            print(f"ShapeSpro already running at {url}", flush=True)
            open_window(url)
            return

    from .server import serve                             # heavy imports only for the process that serves
    httpd, url = serve(args.port)
    print(f"ShapeSpro {__version__} running at {url}", flush=True)
    remember_instance(url)
    if args.server:
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            return
    open_window(url, httpd)


def httpd_busy():
    """Keep the process alive while a study is still running after the window closes."""
    from .server import STATE
    return STATE.manager.busy()


if __name__ == "__main__":
    main()
