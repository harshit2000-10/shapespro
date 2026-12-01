"""Screenshots for the 1.19 manual: a throwaway server (temporary SHAPESPRO_HOME), a two-file shapes batch of a lossy
gyroid with fast settings, then headless Edge over CDP captures the batch view and the new results sections.

    python docshots119.py        -> img/v119_*.png
"""
import base64
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

import websocket

APP = pathlib.Path(__file__).resolve().parents[2]
OUT = pathlib.Path(__file__).resolve().parent / "img"
PORT, DBG = 8794, 9334
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
FILES = [APP / "examples" / "n top gyroid_30k.stl",
         pathlib.Path.home() / "Documents" / "ShapeSpro" / "uploads" / "gyroid_eps0.75_1x1x1_simplified.stl"]
home = tempfile.mkdtemp(prefix="ss_docs_")
base = f"http://127.0.0.1:{PORT}"


def get(p, timeout=30):
    with urllib.request.urlopen(base + p, timeout=timeout) as r:
        return json.load(r)


def post(p, body, headers=None, timeout=120):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    req = urllib.request.Request(base + p, data=data, method="POST", headers=headers or {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def run_batch():
    s = dict(get("/api/state").get("settings") or {})
    s.update(order=1, elements_per_cell=4, adaptive=False, field_maps=False, check_metal_backed=False,
             averaging="anisotropic", n_freq=15)
    token = "docs" + str(int(time.time()))
    names = []
    for k, f in enumerate(FILES):
        name = ["gyroid_ntop.stl", "gyroid_eps075.stl"][k]
        names.append(name)
        post("/api/batch/shapes/upload", f.read_bytes(), {"Content-Type": "application/octet-stream", "X-Token": token,
                                                         "X-Filename": name})
    mat = {"name": "Carbon-loaded PLA", "eps": [8.0, -4.0], "mu": [1, 0]}
    rec = post("/api/batch/shapes", {"token": token, "label": "gyroids, carbon PLA", "files": names, "units": "mm",
                                     "material": mat, "accept_findings": True, "placement": "periodic",
                                     "cells_thick": 2, "fit": "as_is", "settings": s})
    t0 = time.time()
    while time.time() - t0 < 1200:
        b = next(x for x in get("/api/batch")["batches"] if x["id"] == rec["id"])
        if b["state"] != "running":
            print("batch", b["state"], [it["state"] for it in b["items"]], f"{time.time() - t0:.0f} s")
            return
        time.sleep(3)
    raise SystemExit("batch did not finish")


class Page:
    def __init__(self):
        self.prof = tempfile.mkdtemp(prefix="ss_edge_")
        self.p = subprocess.Popen([EDGE, "--headless=new", f"--remote-debugging-port={DBG}", f"--user-data-dir={self.prof}",
                                   "--window-size=1440,3200", "--hide-scrollbars", "about:blank"])
        for _ in range(60):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{DBG}/json"))
                ws = next(t["webSocketDebuggerUrl"] for t in tabs if t["type"] == "page")
                break
            except Exception:
                time.sleep(0.5)
        self.ws = websocket.create_connection(ws, timeout=240)
        self.n = 0
        self.cmd("Emulation.setDeviceMetricsOverride", width=1440, height=3200, deviceScaleFactor=2, mobile=False)

    def cmd(self, method, **params):
        self.n += 1
        self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        while True:
            m = json.loads(self.ws.recv())
            if m.get("id") == self.n:
                if "error" in m:
                    raise RuntimeError(m["error"])
                return m.get("result", {})

    def js(self, expr):
        r = self.cmd("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True)
        return r.get("result", {}).get("value")

    def shot(self, selector, name, pad=8):
        self.js(f"document.querySelector({json.dumps(selector)}).scrollIntoView({{block:'start'}})")
        time.sleep(2.5)
        r = self.js(f"""(() => {{ const e = document.querySelector({json.dumps(selector)}); if (!e) return null;
            const b = e.getBoundingClientRect(); return [b.left + scrollX, b.top + scrollY, b.width, b.height]; }})()""")
        if not r:
            print("missing", selector)
            return
        x, y, w, h = r
        img = self.cmd("Page.captureScreenshot", format="png", captureBeyondViewport=True,
                       clip=dict(x=max(x - pad, 0), y=max(y - pad, 0), width=w + 2 * pad, height=h + 2 * pad, scale=1))
        (OUT / name).write_bytes(base64.b64decode(img["data"]))
        print("saved", name, int(w), "x", int(h))

    def close(self):
        self.ws.close()
        self.p.terminate()
        time.sleep(1)
        shutil.rmtree(self.prof, ignore_errors=True)


def click_text(pg, sel, text):
    return pg.js(f"""(() => {{ const e = [...document.querySelectorAll({json.dumps(sel)})].find((x) => x.textContent.trim().startsWith({json.dumps(text)}));
        if (e) e.click(); return !!e; }})()""")


def main():
    env = dict(os.environ, SHAPESPRO_HOME=home)
    log = open(os.path.join(home, "server_out.log"), "w")
    srv = subprocess.Popen([sys.executable, "ShapeSpro.py", "--server", "--port", str(PORT)], cwd=APP, env=env,
                           stdout=log, stderr=subprocess.STDOUT)
    pg = None
    try:
        for _ in range(90):
            try:
                get("/api/state")
                break
            except Exception:
                time.sleep(1)
        if "--no-run" not in sys.argv:
            run_batch()
        pg = Page()
        pg.cmd("Page.enable")
        pg.cmd("Page.navigate", url=base + "/")
        time.sleep(6)
        # no console or status bar over the shots
        pg.js("""(() => { const st = document.createElement('style'); st.textContent =
            '.console, #console, .statusbar, #statusbar, footer, .status-bar { display: none !important; }';
            document.head.appendChild(st); })()""")
        # Batch tab, many shapes: the finished batch and the form with its settings
        print("batch tab", click_text(pg, "#tabs *", "Batch"))
        time.sleep(2)
        pg.js("document.querySelector('button[data-mode=shapes]')?.click()")
        time.sleep(3)
        pg.shot("section[aria-labelledby=bs-h3]", "v119_batch_settings.png")
        pg.js("""(() => { const h = [...document.querySelectorAll('h2')].find((x) => /result/i.test(x.textContent) && x.closest('section'));
                 if (h) h.closest('section').id = 'docres'; })()""")
        pg.shot("#docres", "v119_batch_results.png")
        # Results tab: the newest run
        print("results tab", click_text(pg, "#tabs *", "Results"))
        time.sleep(8)
        for sel, name in (("#c-rlmap", "v119_rlmap.png"), ("#c-absmap", "v119_absmap.png"), ("#c-absd", "v119_absd.png"),
                          ("#c-zmap", "v119_zmap.png"), ("#c-delta", "v119_delta.png"),
                          ("section[aria-labelledby=pr-cst]", "v119_constitutive.png")):
            pg.shot(sel, name)
    finally:
        if pg:
            pg.close()
        srv.terminate()
        time.sleep(1)
        shutil.rmtree(home, ignore_errors=True)


if __name__ == "__main__":
    main()
