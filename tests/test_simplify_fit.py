"""Simplify shape (fewer triangles, checked again) and Fit to this PC (the mesh coarsened until the run fits
the memory). No study is run.
Run: python tests/test_simplify_fit.py"""
import json
import os
import sys
import urllib.error
import urllib.request

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from shapespro.server import serve  # noqa: E402
from shapespro.shapes import library_shape, primitive_shape, simplified_shape  # noqa: E402
from femsolver.study import FIT_MIN_EPC, StudySettings, estimate_stack, fit_to_memory  # noqa: E402


def test_simplify():
    sh = library_shape("gyroid", "sheet", 0.3, 2.5)
    sh.ensure_precheck()
    n = len(sh.tri)
    new = simplified_shape(sh, keep=0.25)
    r = new.extra["simplify"]
    assert abs(len(new.tri) - 0.25 * n) < 0.05 * n, (len(new.tri), n)
    assert np.allclose(new.cell, sh.cell, atol=1e-9), (new.cell, sh.cell)          # the cell box stays exact
    assert abs(r["volume_change_pct"]) < 1.0, r
    pc = new.ensure_precheck()
    assert pc["gate"] == "pass", pc["gate_reason"]
    assert new.original is sh
    try:
        simplified_shape(primitive_shape("block", 10, 8, 3), keep=0.5)       # 12 triangles: nothing to simplify
        raise AssertionError("simplifying a 12-triangle block should be refused")
    except ValueError:
        pass
    print(f"PASS simplify: {n:,} -> {len(new.tri):,} triangles, volume {r['volume_change_pct']:+.3f} %, "
          f"box {r['box_change_um']:.3f} um, {r['seconds']} s, gate {pc['gate']}")


def test_fit():
    mat = [{"eps": [8, -4], "mu": [1, 0]}]
    small = [{"cell_mm": [2.5, 2.5, 2.5], "cells_thick": 2, "materials": mat}]
    big = [{"cell_mm": [1.0, 1.0, 1.0], "cells_thick": 10, "materials": mat}]
    s = StudySettings(adaptive=False, order=1, averaging="anisotropic", elements_per_cell=8)
    s2, info = fit_to_memory(estimate_stack, small, s, 16.0)
    assert s2 is s and not info["changed"] and info["fits"]
    s2, info = fit_to_memory(estimate_stack, big, s, 16.0)
    assert info["changed"] and info["fits"] and FIT_MIN_EPC <= s2.elements_per_cell < 8, info
    assert estimate_stack(big, s2)["memory_gb"] <= info["budget_gb"] and s2.mesh_note.startswith("Fit to this PC")
    assert s2.h_air_mm > s.h_air_mm
    s3, info = fit_to_memory(estimate_stack, big, s, 0.5)                 # cannot fit: floor, and suggestions
    assert not info["fits"] and abs(s3.elements_per_cell - FIT_MIN_EPC) < 1e-6
    assert any("1 cell thick" in x["change"] for x in info["suggestions"]) or not info["suggestions"]
    s4, info = fit_to_memory(estimate_stack, big, StudySettings(adaptive=False, order=1, averaging="anisotropic", elements_per_cell=8, convergence=True), 16.0)
    assert not info["changed"]                                             # a convergence study keeps its levels
    # a run with a fractional density goes through StudySettings round trips
    back = StudySettings.from_dict(json.loads(json.dumps(s2.to_dict())))
    assert back.elements_per_cell == s2.elements_per_cell and back.mesh_note == s2.mesh_note
    print(f"PASS fit: Fine {estimate_stack(big, s)['memory_gb']:.0f} GB -> {s2.elements_per_cell:.2f} per cell "
          f"{estimate_stack(big, s2)['memory_gb']:.1f} GB")


def test_server():
    httpd, url = serve(8921)
    base = url.rstrip("/")

    def call(path, data=None):
        req = urllib.request.Request(base + path, method="POST" if data is not None else "GET",
                                     data=json.dumps(data).encode() if data is not None else None,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            return {"_status": e.code, **json.loads(e.read() or b"{}")}

    st = call("/api/state")
    assert st["settings"]["mesh_fit"] is True and 0 < st["fit_ram"] < 1
    lib = call("/api/shape/library", {"surface": "gyroid", "kind": "sheet", "density": 0.3, "cell_mm": 2.5})
    out = call("/api/shape/simplify", {"id": lib["id"], "keep": 0.25})
    assert out["shape"]["precheck"]["gate"] == "pass" and out["shape"]["repaired"], out["shape"]["precheck"]
    assert out["shape"]["simplify"]["after"] == out["shape"]["triangles"] < lib["triangles"]
    assert call("/api/shape/simplify", {"id": lib["id"], "keep": 2})["_status"] == 409    # replaced by the copy
    assert call("/api/shape/simplify", {"id": out["shape"]["id"], "keep": 2})["_status"] == 400
    back = call("/api/shape/unrepair", {"id": out["shape"]["id"]})
    assert back["triangles"] == lib["triangles"] and "simplify" not in back

    # the estimate reports the fit; with a huge problem it changes the mesh
    sid = back["id"]
    mats = [{"name": "P", "eps": [8, -4], "mu": [1, 0]}]
    part = {"shape_id": sid, "placement": "periodic", "cells_thick": 30, "bodies": ["P"], "fill": "Air"}
    # every wall resolved (sub-cell averaging, no homogenized layer): far too large for any PC's memory
    big = dict(st["settings"], elements_per_cell=8, averaging="anisotropic", adaptive=False)
    est = call("/api/estimate", {"settings": big, "materials": mats, "parts": [part]})
    f = est["fit"]
    assert f is not None and f["changed"] and f["epc"] < 8 and est["memory_gb"] == f["memory_gb"], f
    off = call("/api/estimate", {"settings": dict(big, mesh_fit=False, auto_system=False), "materials": mats, "parts": [part]})
    assert off["fit"] is None and off["memory_gb"] == f["requested_gb"]
    print(f"PASS server: simplify + undo, estimate fit {f['requested_gb']:.0f} GB -> {f['memory_gb']:.1f} GB at {f['epc']:.2f} per cell")
    httpd.shutdown()


if __name__ == "__main__":
    test_simplify()
    test_fit()
    test_server()
