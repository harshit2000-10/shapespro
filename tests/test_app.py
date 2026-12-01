"""End-to-end smoke test of the ShapeSpro server API. Run: python tests/test_app.py"""
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from shapespro import paths  # noqa: E402
from shapespro.server import serve  # noqa: E402


def main():
    httpd, url = None, os.environ.get("SHAPESPRO_TEST_URL")      # test a running server, e.g. the installed ShapeSpro.exe --server
    if not url:
        httpd, url = serve(8900)
    base = url.rstrip("/")

    def call(path, data=None, method=None, raw=False):
        req = urllib.request.Request(base + path, method=method or ("POST" if data is not None else "GET"),
                                     data=json.dumps(data).encode() if data is not None else None,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as r:
            body = r.read()
            return body if raw else json.loads(body or b"{}")

    state = call("/api/state")
    assert "settings" in state and "WR-90 (X band)" in state["waveguides"]
    assert b"ShapeSpro" in call("/", raw=True)
    assert call("/static/app.js", raw=True).startswith(b"import")

    shape = call("/api/shape/library", {"surface": "gyroid", "kind": "sheet", "density": 0.3, "cell_mm": 2.5})
    assert shape["watertight"] and abs(shape["solid_fraction"] - 0.3) < 0.02, shape
    mesh = call("/api/shape/mesh", raw=True)
    assert len(mesh) == shape["display_triangles"] * 9 * 4

    est = call("/api/estimate", state["settings"])
    assert 20e3 < est["unknowns"] * est.get("symmetry_copies", 1) < 400e3, est     # (a symmetric run: a quarter)

    big = call("/api/shape/primitive", {"kind": "block", "x": 22.86, "y": 10.16, "z": 100, "replace": None})
    big_run = {"parts": [{"shape_id": big["id"], "placement": "object", "fit": "as_is", "bodies": ["P"], "fill": "Air"}],
               "materials": [{"name": "P", "eps": [2.7, -0.03], "mu": [1, 0]}]}
    try:                                               # far beyond this PC's memory: refused before meshing
        call("/api/run", {"label": "too big", **big_run,
                          "settings": dict(state["settings"], order=1, elements_per_cell=8, mesh_fit=False, auto_system=False)})
        raise AssertionError("an impossible run was started")
    except urllib.error.HTTPError as err:
        assert err.code == 413 and b"Too large for this PC" in err.read()
    # with Fit to this PC (the default) the same problem is coarsened until it fits instead
    fit = call("/api/estimate", {**big_run, "settings": dict(state["settings"], order=1, elements_per_cell=8)})
    assert state["settings"]["mesh_fit"] and fit["fit"]["changed"] and fit["fit"]["epc"] < 8, fit["fit"]
    # "Optimise for this PC" (the default) fits it too, even when the settings sent turn Fit off
    auto = call("/api/estimate", {**big_run, "settings": dict(state["settings"], order=1, elements_per_cell=8, mesh_fit=False)})
    assert state["settings"]["auto_system"] and auto["fit"] and auto["fit"]["changed"], auto.get("fit")
    sysinfo = call("/api/system")
    assert sysinfo["cpu"]["physical"] >= 1 and sysinfo["plan"]["threads"] == sysinfo["cpu"]["physical"] and sysinfo["plan"]["mesh_fit"], sysinfo["plan"]
    call("/api/shape/clear", {"id": big["id"]})

    q = call("/api/shape/analyse", {"id": shape["id"]})                # mesh quality of the gyroid cell
    assert q["verdict"] in ("good", "minor") and q["triangles"] == shape["triangles"], q
    holed = call("/api/shape/primitive", {"kind": "block", "x": 10, "y": 8, "z": 3, "replace": None})
    stl = call(f"/api/shape/stl?id={holed['id']}", raw=True)            # binary STL download
    assert len(stl) == 84 + 50 * holed["triangles"]
    rep = call("/api/shape/repair", {"id": holed["id"]})
    assert rep["shape"]["watertight"] and rep["shape"]["repaired"] and rep["report"]["after"]["verdict"] == "good"
    back = call("/api/shape/unrepair", {"id": rep["shape"]["id"]})
    assert back["id"] == holed["id"] and not back["repaired"]
    call("/api/shape/clear", {"id": holed["id"]})
    os.remove(os.path.join(paths.UPLOADS_DIR, rep["shape"]["name"]))

    # the plane-wave (infinite array) excitation was removed: settings saved with it run as a waveguide study
    fl_settings = dict(state["settings"], excitation="floquet", floquet_angles=[0, 40], n_freq=3, order=2, elements_per_cell=4)
    fl_parts = [{"shape_id": shape["id"], "placement": "periodic", "cells_thick": 1, "bodies": ["L"], "fill": "Air"}]
    fl_mats = [{"name": "L", "eps": [6, -2], "mu": [1, 0]}]
    est = call("/api/estimate", {"settings": fl_settings, "parts": fl_parts, "materials": fl_mats})
    assert not est.get("floquet") and est["unknowns"] > 0, est

    one = dict(state["settings"], ports=1, n_freq=3, elements_per_cell=4)   # one-port, metal short behind the sample
    call("/api/run", {"label": "one-port test", "settings": one})
    for _ in range(240):
        time.sleep(0.5)
        job = call("/api/job")
        if job["state"] not in ("running", "queued"):
            break
    assert job["state"] == "done", job
    meta = {r["id"]: r for r in call("/api/runs")}[job["run_id"]]
    d1 = call(f"/api/runs/{job['run_id']}")
    assert d1["ports"] == 1 and d1["S21"] is None and any(f.endswith(".s1p") for f in meta["files"])
    assert meta["summary"]["T_mean"] == 0 and 0 < meta["summary"]["A_mean"] < 1
    call(f"/api/runs/{job['run_id']}", method="DELETE")

    lib = call("/api/materials")                       # material library: presets, MSU set, user materials
    assert any(m["category"].startswith("MSU") for m in lib["material_library"]) and "PTFE · MSU THz" in lib["materials"]
    tmp = "__test material__"
    r = call("/api/materials", {"material": {"name": tmp, "eps": [3.3, 0.05], "mu": [1, 0], "source": "test"}})
    assert r["materials"][tmp] == [3.3, 0.05, 1.0, 0.0]
    req = urllib.request.Request(base + "/api/materials/import", data=b"f GHz,er,tand\n8.2,3.0,0.01\n12.4,3.2,0.02\n",
                                 headers={"X-Filename": "t.csv", "X-Band": "8.2,12.4"}, method="POST")
    with urllib.request.urlopen(req) as resp:
        rec = json.loads(resp.read())
    assert abs(rec["eps"][0] - 3.1) < 1e-9 and "median over" in rec["basis"], rec
    assert tmp not in call(f"/api/materials/{urllib.parse.quote(tmp)}", method="DELETE")["materials"]

    if call("/api/designlaw")["available"]:            # instant eps_eff from the fitted TPMS law
        law = call("/api/designlaw", {"shape_id": shape["id"], "eps": [2.7, -0.03], "mu": [1, 0]})
        e = law["eps"][1]
        assert law["family"] == "gyroid" and law["wiener"][0][0] < e[0] < law["wiener"][1][0], law
        assert abs(e[0] / 1.419 - 1) < 0.03, e            # conforming reference of a 30 % gyroid: 1.419
        inv = call("/api/designlaw/inverse", {"family": "gyroid", "kind": "sheet", "cell_mm": shape["cell_mm"],
                                              "eps": [2.7, -0.03], "target": 1.6})
        assert 0.3 < inv["solid_fraction"] < 0.5 and abs(inv["eps"][1][0] - 1.6) < 2e-3, inv
        assert 0 < law["sigma"][1][0] < 0.05, law["sigma"]        # error bar of the law (relative 1 sigma)


    # dispersion fit of pasted data, with its Kramers-Kronig check
    f = [8.2 + 0.42 * i for i in range(11)]
    w = [2 * 3.141592653589793 * x * 1e9 for x in f]
    tau = 1 / (2 * 3.141592653589793 * 9e9)
    er = [4 + 6 / (1 + (x * tau) ** 2) for x in w]
    ei = [6 * x * tau / (1 + (x * tau) ** 2) + 0.5 / (x * 8.8541878128e-12) for x in w]
    fit = call("/api/material/fit", {"f_ghz": f, "eps_r": er, "eps_i": ei, "kind": "auto", "band_ghz": [8.2, 12.4]})
    assert fit["spec"]["type"] == "debye" and fit["rms_rel"] < 1e-4 and fit["kk"]["verdict"] == "consistent", fit["describe"]

    settings = dict(state["settings"], n_freq=3, elements_per_cell=4, check_metal_backed=False,
                    rcs_angle_points=61, eps_solid=[4.0, -1.0])
    call("/api/run", {"label": "smoke test", "settings": settings})
    for _ in range(240):
        time.sleep(0.5)
        job = call("/api/job")
        if job["state"] not in ("running", "queued"):
            break
    assert job["state"] == "done", job
    run_id = job["run_id"]
    runs = {r["id"]: r for r in call("/api/runs")}
    meta = runs[run_id]
    for f in ("results.xlsx", "results.png", "RCS.png", "results.json", "smoke_test.s2p"):
        assert f in meta["files"], meta["files"]
    data = call(f"/api/runs/{run_id}")
    assert len(data["freq_ghz"]) == 3 and data["label"] == "smoke test"
    assert 0 < data["A"][1] < 1 and data["rcs"]["reduction_dB"][1] < 0
    assert data["validity"]["verdict"] in ("valid", "caution", "invalid") and data["fields_summary"]
    assert "smith.png" in meta["files"] and "fields.json" in meta["files"]
    fl = call(f"/api/runs/{run_id}/files/fields.json?inline=1")
    assert set(fl["at"][0]["maps"]) == {"xz", "yz", "xy"}
    am = call(f"/api/runs/{run_id}/anglemap", {"backing": "metal", "angle_max": 60})     # plane wave over angle x f
    assert np.array(am["TE"]).shape == (25, 3) and np.allclose(am["TE"][0], am["TM"][0]), am["angles_deg"]
    assert np.all(np.array(am["A_TM"]) <= 1) and am["thickness_mm"] > 0
    assert len(call(f"/api/runs/{run_id}/files/results.xlsx", raw=True)) > 5000
    call(f"/api/runs/{run_id}", method="DELETE")
    assert run_id not in {r["id"] for r in call("/api/runs")}
    t_lattice = job["elapsed_s"]

    # any shape: OBJ upload, primitives, rotation, whole-object run without eps_eff / RCS
    import trimesh
    obj = trimesh.creation.box((8.0, 10.16, 4.0)).export(file_type="obj").encode()
    req = urllib.request.Request(base + "/api/shape/upload", data=obj, method="POST",
                                 headers={"X-Filename": "block.obj", "X-Units": "mm"})
    with urllib.request.urlopen(req) as r:
        shape = json.loads(r.read())
    assert shape["name"] == "block.obj" and shape["watertight"] and shape["source"].startswith("OBJ")
    try:
        req = urllib.request.Request(base + "/api/shape/upload", data=b"x", method="POST", headers={"X-Filename": "a.xyz"})
        urllib.request.urlopen(req)
        raise AssertionError("unsupported file type accepted")
    except urllib.error.HTTPError as exc:
        assert exc.code == 400
    cyl = call("/api/shape/primitive", {"kind": "cylinder", "x": 3, "y": 3, "z": 10.16})
    assert cyl["placement_hint"] == "object" and abs(cyl["cell_mm"][2] - 10.16) < 1e-9
    rot = call("/api/shape/rotate", {"axis": "x", "shape_id": cyl["id"]})
    assert abs(rot["cell_mm"][1] - 10.16) < 1e-9 and rot["id"] != cyl["id"]
    obj_settings = dict(settings, placement="object", fit="as_is", eps_solid=[6.0, -0.5])
    est = call("/api/estimate", obj_settings)
    assert est["fills"] is False and est["error"] is None
    call("/api/run", {"label": "post test", "settings": obj_settings, "shape_id": rot["id"]})
    for _ in range(240):
        time.sleep(0.5)
        job = call("/api/job")
        if job["state"] not in ("running", "queued"):
            break
    assert job["state"] == "done", job
    run_id = job["run_id"]
    meta = {r["id"]: r for r in call("/api/runs")}[run_id]
    assert "RCS.png" not in meta["files"] and meta["summary"]["eps_eff_mid"] is None
    data = call(f"/api/runs/{run_id}")
    assert data["eps1"] is None and data["rcs"] is None and data["notes"] and data["placement"] == "object"
    assert abs(data["S11"]["re"][0]) > 0.05            # an inductive post reflects
    call(f"/api/runs/{run_id}", method="DELETE")
    os.remove(os.path.join(paths.UPLOADS_DIR, "block.obj"))

    # several materials: a two-body file split into bodies + a magnetic part, as a stack
    two = trimesh.util.concatenate([trimesh.creation.box(bounds=[[0, 0, 0], [10, 10, 2]]),
                                    trimesh.creation.box(bounds=[[0, 0, 2.5], [10, 10, 4]])])
    req = urllib.request.Request(base + "/api/shape/upload", data=two.export(file_type="obj").encode(), method="POST",
                                 headers={"X-Filename": "two_bodies.obj", "X-Units": "mm"})
    with urllib.request.urlopen(req) as r:
        two_info = json.loads(r.read())
    assert len(two_info["bodies"]) == 1
    two_info = call("/api/shape/split", {"id": two_info["id"]})
    assert len(two_info["bodies"]) == 2
    labels = call(f"/api/shape/labels?id={two_info['id']}", raw=True)
    assert len(labels) == two_info["display_triangles"] and set(labels) == {0, 1}
    sheet = call("/api/shape/primitive", {"kind": "block", "x": 10, "y": 10, "z": 1})
    materials = [{"name": "A", "eps": [4, -1], "mu": [1, 0]}, {"name": "B", "eps": [2.5, -0.2], "mu": [1, 0]},
                 {"name": "ferrite", "eps": [3, -0.2], "mu": [1.8, -0.6]}]
    parts = [{"shape_id": two_info["id"], "placement": "object", "fit": "fill", "bodies": ["A", "B"], "fill": "Air"},
             {"shape_id": sheet["id"], "placement": "object", "fit": "fill", "bodies": ["ferrite"], "fill": "Air",
              "air_before_mm": 0.5, "name": "absorber sheet"}]
    call("/api/project", {"parts": parts, "materials": materials, "active": 1})
    assert call("/api/state")["project"]["parts"][1]["name"] == "absorber sheet"
    # (sub-cell averaging: the conforming default refines along every surface of the two bodies 0.5 mm apart,
    # which this PC cannot hold: the server refuses that run and names this model as the way out)
    stack_settings = dict(settings, eps_solid=[1, 0], check_metal_backed=True, check_points=2, averaging="anisotropic")
    est = call("/api/estimate", {"settings": stack_settings, "parts": parts, "materials": materials})
    assert est["fills"] and len(est["parts"]) == 2 and abs(est["thickness_mm"] - 5.5) < 1e-9, est
    call("/api/run", {"label": "stack test", "settings": stack_settings, "parts": parts, "materials": materials})
    for _ in range(600):
        time.sleep(0.5)
        job = call("/api/job")
        if job["state"] not in ("running", "queued"):
            break
    assert job["state"] == "done", job
    run_id = job["run_id"]
    meta = {r["id"]: r for r in call("/api/runs")}[run_id]
    data = call(f"/api/runs/{run_id}")
    names = [L["name"] for L in data["layers"]]
    assert data["eps1"] is None and names == [two_info["name"], "air spacer", "absorber sheet"], names
    assert meta["summary"]["layers_mid"][1]["mu"][0] > 1.5 and "RCS.png" in meta["files"]
    assert {m["name"] for m in data["materials"]} == {"Air", "A", "B", "ferrite"}
    t_stack = job["elapsed_s"]
    call(f"/api/runs/{run_id}", method="DELETE")
    os.remove(os.path.join(paths.UPLOADS_DIR, "two_bodies.obj"))
    if httpd:
        httpd.shutdown()
    print(f"PASS  ShapeSpro API smoke test (lattice run {t_lattice:.0f} s, stack run {t_stack:.0f} s)")


if __name__ == "__main__":
    main()
