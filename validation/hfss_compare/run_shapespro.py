"""Run comparison cases in ShapeSpro with the app's default accuracy settings (order 2, adaptive refinement).

    python run_shapespro.py C1_slab_pla L1_P5_pla      results in runs/<case>/shapespro_<model>.json
    options: --layer --cell --whole (only these models), --fine (tighter Delta S target, no memory fit: for a server),
             --quick (Coarse, order 1, no refinement: a test that the job runs, not a result),
             --estimate (print the size, do not run)

A lattice can be run with three sample models, because they are different approximations:
  layer   "Whole sample in the guide": the cell is homogenized (quasi-static), the guide is solved with that layer
  cell    "Infinite array - one unit cell": the real walls are solved full-wave at the TE10 angle
  whole   every wall of the tiled lattice is meshed in the guide and solved full-wave (large; not run by default)
"""
import json
import os
import sys
import time

import numpy as np

from cases import CASES, A, B, F
from geometry import HERE, ROOT, shapespro_cell

sys.path.insert(0, os.path.join(ROOT, "fem_em_solver"))
os.environ.setdefault("SHAPESPRO_HOME", os.path.join(os.environ.get("TEMP", HERE), "shapespro_hfss_home"))
from femsolver.floquet import floquet_study  # noqa: E402
from femsolver.study import Material, Part, StudySettings, estimate_stack, run_study  # noqa: E402

FINE, QUICK = "--fine" in sys.argv, "--quick" in sys.argv


def box(x, y, z):
    import trimesh
    return np.asarray(trimesh.creation.box(bounds=[[0, 0, 0], [x, y, z]]).triangles) * 1e-3


def whole_lattice(c, res=40):
    """Triangles (m) of every cell of the sample in the guide, cells starting at the guide's corner as in HFSS."""
    import gyroid_tpms
    from geometry import level
    n = [A / c["cell"][0], B / c["cell"][1], c["n"]]
    assert np.allclose(n, np.round(n)), "the guide must hold whole cells"
    fam = {"P": "schwarz_p", "G": "gyroid"}[c["family"]]
    tri, info = gyroid_tpms.build(fam, "sheet", cell=1.0, cells=[int(round(v)) for v in n], res=res, level=level(c["family"], c["solid"]), verbose=False)
    return np.asarray(tri, float) * np.array(c["cell"]) * 1e-3, float(info["rho_mesh"])


def result_path(name, model):
    return os.path.join(HERE, "runs", name, f"shapespro_{model}{'_quick' if QUICK else '_fine' if FINE else ''}.json")


def run(name, model):
    c, t0, log = CASES[name], time.time(), []
    s = StudySettings(a_mm=A, b_mm=B, f_min_ghz=F[0], f_max_ghz=F[-1], n_freq=len(F), ports=c["ports"], check_metal_backed=False,
                      field_maps=False, rcs_angle_points=21, lattice_align="wall", floquet_guide=model == "cell", mesh_fit=not FINE,
                      threads=int(os.environ.get("SS_THREADS", "4")))
    if FINE:                                    # a server: no fitting to the free memory, smaller steps to a tighter target
        s.elements_per_cell, s.adaptive_delta_s, s.adaptive_max_passes = 8, 0.003, 12
        if model == "cell":                     # 0.01 stopped a PLA cell after two coarse passes with 0.023 error in S11
            s.adaptive_delta_s = 0.001
        if model == "whole":                    # millions of unknowns: the adaptive passes, not the density, set the accuracy
            s.elements_per_cell, s.adaptive_delta_s = 6, 0.005
    if QUICK:
        s.elements_per_cell, s.order, s.adaptive = 4, 1, False
    mat = Material("sample", c["eps"])
    if model == "whole":
        tri, solid = whole_lattice(c)
        s.placement = "object"
        part = Part([(tri, mat)], placement="object", fit="as_is")
    elif c["kind"] == "tpms":
        tri, solid = shapespro_cell(c)
        part = Part([(tri, mat)], placement="periodic", cells_thick=c["n"])
    elif model == "cell":                       # a solid block cell of the slab's thickness
        tri, solid = box(*c["cell"][:2], c["t"]), 1.0
        part = Part([(tri, mat)], placement="periodic", cells_thick=1)
    else:
        tri, solid = box(10, 10, c["t"]), 1.0
        part = Part([(tri, mat)], placement="object", fit="fill")
    if "--estimate" in sys.argv:
        if model != "cell":
            v = tri.reshape(-1, 3) * 1e3
            area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum() * 1e6
            e = estimate_stack([dict(cell_mm=(v.max(0) - v.min(0)).tolist(), placement=part.placement, fit=part.fit, cells_thick=part.cells_thick,
                                     materials=[mat.to_dict()], solid_fraction=solid, surface_mm2=area)], s)
            print(f"{name} [{model}]: solid {solid:.4f}, about {e.get('unknowns', 0):,.0f} unknowns, {e.get('memory_gb', 0):.1f} GB")
        return
    if model == "cell":
        r = floquet_study([part], s, backing="metal" if c["ports"] == 1 else "none", guide=(A * 1e-3, B * 1e-3), log=log.append)
        g = next(r[k] for k in ("guide", "waveguide", "wg") if r.get(k))
        s11, s21 = g["S11"], g["S21"]
    else:
        r = run_study([part], s, log=log.append)
        s11 = r["S"][:, 0, 0]
        s21 = r["S"][:, 1, 0] if c["ports"] == 2 else None
    pack = lambda v: None if v is None else dict(re=np.real(v).tolist(), im=np.imag(v).tolist())
    u = r.get("uncertainty") or {}
    def num(k):
        v = u.get(k)
        while isinstance(v, (list, np.ndarray)) and k in "rt" and len(v):    # unit cell: [angle][TE, TM] -> TE
            v = v[0]
        return None if v is None else float(np.max(v))
    ad = r.get("adaptive") or {}
    out = dict(case=name, model=model, freq_ghz=(np.asarray(r["freqs"]) / 1e9).tolist(), S11=pack(s11), S21=pack(s21), solid_fraction=solid,
               unknowns=int(r["unknowns"]), order=s.order, fine=FINE, mesh_bar_S11=num("S11") or num("r"), mesh_bar_S21=num("S21") or num("t"), mesh_note=r["settings"].mesh_note if hasattr(r.get("settings"), "mesh_note") else "",
               adaptive={k: ad.get(k) for k in ("converged", "reason", "target") if k in ad}, validity=str((r.get("validity") or {}).get("verdict")), seconds=time.time() - t0)
    d = os.path.join(HERE, "runs", name)
    os.makedirs(d, exist_ok=True)
    path = result_path(name, model)
    json.dump(out, open(path + ".tmp", "w"), indent=1, default=str)
    os.replace(path + ".tmp", path)              # complete or absent: an interrupted run is never taken as finished
    open(path[:-5] + ".log", "w", encoding="utf-8").write("\n".join(map(str, log)))
    print(f"{name} [{model}]: ShapeSpro done in {out['seconds']:.0f} s, {out['unknowns']:,} unknowns, {out['adaptive']}", flush=True)


if __name__ == "__main__":
    pick = [a[2:] for a in sys.argv[1:] if a in ("--layer", "--cell", "--whole")]
    failed = 0
    for n in [a for a in sys.argv[1:] if not a.startswith("--")] or list(CASES):
        c = CASES[n]
        for m in pick or (["layer", "cell"] if c["kind"] == "tpms" else ["cell" if c["model"] == "cell" else "layer"]):
            try:
                run(n, m)
            except Exception:
                import traceback
                failed = 1
                print(f"{n} [{m}]: FAILED\n{traceback.format_exc()}", flush=True)
    sys.exit(failed)
