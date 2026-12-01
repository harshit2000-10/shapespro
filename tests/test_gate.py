"""The geometry check as a gate over the server API: clean shapes open it by themselves, others stay locked until
repaired or accepted, and /api/run refuses a shape whose gate is closed. No study is run.
Run: python tests/test_gate.py"""
import json
import os
import sys
import urllib.error
import urllib.request

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from shapespro.server import serve  # noqa: E402
from shapespro.shapes import primitive_shape, stl_bytes  # noqa: E402


def main():
    httpd, url = serve(8920)
    base = url.rstrip("/")

    def call(path, data=None, raw=False, headers=None, body=None):
        req = urllib.request.Request(base + path, method="POST" if (data is not None or body is not None) else "GET",
                                     data=body if body is not None else json.dumps(data).encode() if data is not None else None,
                                     headers=headers or {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as r:
                out = r.read()
                return out if raw else json.loads(out or b"{}")
        except urllib.error.HTTPError as e:
            return {"_status": e.code, **json.loads(e.read() or b"{}")}

    settings = call("/api/state")["settings"]

    def run(shape_id):
        return call("/api/run", {"label": "gate test", "settings": settings, "materials": [{"name": "P", "eps": [2.7, -0.03], "mu": [1, 0]}],
                                 "parts": [{"shape_id": shape_id, "placement": "object", "fit": "as_is", "bodies": ["P"], "fill": "Air"}]})

    # 1. a clean closed solid opens the gate by itself
    block = call("/api/shape/primitive", {"kind": "block", "x": 10, "y": 8, "z": 3})
    pc = block["precheck"]
    assert pc["gate"] == "pass" and pc["accepted"] and pc["how"] == "auto" and pc["screen"]["state"] == "Complete", pc

    # 2. a sphere with a hole: review, locked, run refused, then accepted by the user
    ball = primitive_shape("sphere", 8, 8, 8).tri * 1e3
    up = call("/api/shape/upload", headers={"X-Filename": "holed.stl", "X-Units": "mm"}, body=stl_bytes(ball[3:]))
    pc = up["precheck"]
    assert pc["gate"] == "review" and not pc["accepted"] and any(f["key"] == "boundary" for f in pc["findings"]), pc
    refused = run(up["id"])
    assert refused["_status"] == 409 and "Geometry pre-check" in refused["error"], refused
    done = call("/api/shape/precheck/accept", {"id": up["id"]})
    assert done["precheck"]["accepted"] and done["precheck"]["how"] == "user"
    from shapespro.server import STATE, _gate_closed             # past the gate (a real run is not started here)
    assert _gate_closed([STATE.shapes[up["id"]]]) is None

    # 3. the report downloads
    txt = call(f"/api/shape/precheck/report?id={up['id']}&format=txt", raw=True).decode()
    assert "Gate: REVIEW" in txt and "Open boundary edges" in txt
    js = json.loads(call(f"/api/shape/precheck/report?id={up['id']}&format=json", raw=True))
    assert js["gate"] == "review" and js["accepted"] is True and js["file"] == "holed.stl"

    # 4. repair, then the new shape is checked again
    rep = call("/api/shape/repair", {"id": up["id"]})
    assert rep["shape"]["precheck"] is not None and rep["shape"]["repaired"]
    # 5. check again with an exact weld: reported as not automatic
    again = call("/api/shape/precheck", {"id": rep["shape"]["id"], "weld_mm": "0"})
    assert again["precheck"]["settings"]["weld_auto"] is False and again["precheck"]["settings"]["weld_mm"] == 0

    # 6. nothing usable: blocked, and it cannot be accepted
    tiny = call("/api/shape/upload", headers={"X-Filename": "two.stl", "X-Units": "mm"}, body=stl_bytes(ball[:2]))
    assert tiny["precheck"]["gate"] == "blocked" and not tiny["precheck"]["accepted"]
    no = call("/api/shape/precheck/accept", {"id": tiny["id"]})
    assert no["_status"] == 400 and "cannot be used" in no["error"], no
    assert run(tiny["id"])["_status"] == 409

    # 7. a rotated copy keeps the gate state of its source
    rot = call("/api/shape/rotate", {"id": block["id"], "axis": "z"})
    assert rot["precheck"]["accepted"] and rot["precheck"]["gate"] == "pass"
    print("PASS test_gate")
    httpd.shutdown()


if __name__ == "__main__":
    main()
