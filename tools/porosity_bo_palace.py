"""porosity_bo.py on an INFINITE ARRAY: one TPMS unit cell, periodic in x and y, solved full-wave by Palace.

Same options, optimisers and outputs as porosity_bo.py (python tools/porosity_bo.py -h), but the sample is the
real geometry of one unit-cell column (all --cells through the thickness), repeated forever in x and y
(Palace periodic boundaries), lit by a normally incident plane wave through Floquet ports:
  --ports 2 : air on both sides (S11, S21, absorption = 1 - |S11|^2 - |S21|^2)
  --ports 1 : metal plate behind the sample (S11 / reflection loss only)
Coating (Palace interior Impedance sheet, "Crack": false, zero thickness):
  --coat top    (default) a resistive film laid ON TOP of the shape: the whole top face of the sample (the cut
                TPMS walls and the open pores at the face the wave hits first), sheet resistance --rs ohm/sq
  --coat walls  the film on every TPMS wall surface (the conformal coating of the earlier version)
  --coat both   walls with --rs and the top film with --top-rs (default: the same --rs)
  --rs 0        no coating
Graded c(z) is continuous inside the column (no layer steps): F(X, Y, Z) = c(z).

  python tools/porosity_bo_palace.py --phi 0.4 0.75 --rs 200 --method bo --budget 15 --out uc_run
  python tools/porosity_bo_palace.py --grade --front 0.5 0.75 --back 0.3 0.6 --q 0.5 3 --cells 3 --rs 200 \
         --ports 1 --budget 20 --out uc_graded

Extra options (Palace):
  --palace-exe PATH     Palace executable (default: from ~/.tpmsem/config.toml, else ~/opt/palace/bin/palace)
  --palace-mode M       wsl (Windows: Palace inside WSL) | native (Linux / macOS)
  --wsl-distro NAME     WSL distribution (default Ubuntu)
  --palace-setup CMD    shell command run before Palace, e.g. "spack load palace" or "module load palace"
  --np N                MPI ranks (default 4; at most the physical cores)
  --palace-order P      element order (default 1 = what the mesher is sized for; 2 is ~4x more memory)
  --ppl N               mesh elements per wavelength in the solid (default: mesher's own, 10 at order 1)
  --grid N              level-set grid samples per cell edge (default: from wall thickness)
  --sweep-tol T         Palace adaptive frequency sweep tolerance (default 1e-3; 0 = solve every frequency)
  --keep-palace         keep every run's Palace folder (mesh, logs) instead of only the last one
  --coat top|walls|both where the resistive coating sheet goes (default top, see above)
  --top-rs R            sheet resistance of the top film with --coat both (default: --rs)
"""
import argparse
import csv
import os
import shutil
import sys
import time
from pathlib import Path

import gmsh
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
for cand in (os.path.join(HERE, ".."), os.path.join(HERE, "..", "..", "tpms_em_studio"), os.environ.get("TPMSEM_PATH", "")):
    if cand and os.path.isdir(os.path.join(cand, "tpms_em_studio")):
        sys.path.insert(0, os.path.abspath(cand))
        break
import porosity_bo as pb                                                 # noqa: E402

from tpms_em_studio.core.config import PalaceConfig, load_config       # noqa: E402
from tpms_em_studio.core.project import (Coating, ConstantMaterial, MeshSettings, Project, Setup,  # noqa: E402
                                         SolverSettings, Sweep, TPMSGeometry)
from tpms_em_studio.core.units import GHZ, MM                           # noqa: E402
from tpms_em_studio.geometry.levelset import TPMSCell as _TPMSCell, wall_thickness_from_voxels  # noqa: E402
from tpms_em_studio.meshing.tetra import tpms as tet_tpms              # noqa: E402
from tpms_em_studio.meshing.tetra.stl_cell import StlCell              # noqa: E402
from tpms_em_studio.runners.local import LocalRunner                   # noqa: E402
from tpms_em_studio.setups import tpms as setups_tpms                  # noqa: E402
from tpms_em_studio.solvers import palace as palace_mod                # noqa: E402


# ------------------------------------------------------------------ the unit-cell column as a level set ----

class ColumnCell(StlCell):
    """cells x 1 x 1 TPMS column (mm), solid >= 0. Port 1 faces the top (z = size); depth d = size - z.
    sheet: c(d) - |F|;  network: F - c(d), with ShapeSpro's equations (femsolver.tpms.SURFACES)."""

    def __init__(self, a, x, cell_mm, cells):
        self.args, self.x = a, x
        self.cell = (cell_mm, cell_mm, cell_mm)
        self.size = (cell_mm, cell_mm, cell_mm * cells)
        self.nz = 1
        self.fn = pb.tpms.SURFACES[a.family]

    def level(self, depth_frac):
        a, x = self.args, self.x
        if not a.grade:
            return np.full_like(depth_frac, level_for_porosity(a, x["phi"]))
        v = pb.profile(a, x, depth_frac)
        if a.profile == "level":
            return v
        return level_for_porosity(a, np.clip(v, pb.PHI_MIN, pb.PHI_MAX))

    def field(self, X, Y, Z):
        a = self.args
        c = self.cell[0]
        F = self.fn(2 * np.pi * X / c, 2 * np.pi * Y / c, 2 * np.pi * Z / c)
        lev = self.level((self.size[2] - Z) / self.size[2])
        return lev - np.abs(F) if a.kind == "sheet" else F - lev

    def grid(self, xs, ys, zs):
        return self.field(*np.meshgrid(xs, ys, zs, indexing="ij")) >= 0

    def _voxels(self, n=48):
        sx, _, sz = self.size
        k = max(1, round(n * sz / sx))
        t = (np.arange(n) + 0.5) / n * sx
        tz = (np.arange(k) + 0.5) / k * sz
        return self.field(*np.meshgrid(t, t, tz, indexing="ij")) >= 0, sx / n

    def volume_fraction(self):
        return float(self._voxels()[0].mean())

    def wall_thickness_mm(self, n_per_cell=96):
        lab, h = self._voxels(n_per_cell)
        return wall_thickness_from_voxels(lab, h, periodic_z=False)


_LEVELS = {}


def level_for_porosity(a, phi):
    """Level c with porosity_of_level(c) = phi (the same porosity <-> level map as porosity_bo.py)."""
    key = (a.family, a.kind)
    if key not in _LEVELS:
        f = pb._fvals(a.family)
        cs = np.linspace(0.0, np.abs(f).max(), 400) if a.kind == "sheet" else np.linspace(f.min(), f.max(), 400)
        _LEVELS[key] = (cs, np.array([pb.porosity_of_level(a.family, pb.tkind(a), c) for c in cs]))
    cs, ph = _LEVELS[key]
    o = np.argsort(ph)
    return np.interp(phi, ph[o], cs[o])


# ------------------------------------------------------------------ Palace run ----

def coating_rs(a, opts):
    """(walls Rs, top-film Rs) in ohm/sq, 0 = none, from --coat / --rs / --top-rs."""
    top = opts.top_rs if opts.top_rs is not None else a.rs
    return {"top": (0.0, a.rs), "walls": (a.rs, 0.0), "both": (a.rs, top)}[opts.coat]


def make_project(a, cell_mm, opts, fine):
    eps1, eps2 = a.eps
    rs_walls, rs_top = coating_rs(a, opts)
    # any coating at all makes the mesher build its coating group; install_coating() then puts it where --coat says
    rs_any = rs_walls if rs_walls > 0 else rs_top
    mat = ConstantMaterial(eps_r=eps1, tan_d=abs(eps2) / eps1,
                           coating=Coating(kind="sheet", rs_ohm=rs_any) if rs_any > 0 else None)
    step = (a.f[1] - a.f[0]) / max(1, a.nf - 1)
    npl = opts.ppl * (1.5 if fine else 1.0) if opts.ppl else (15.0 if fine else None)
    return Project(
        name="porosity_unit_cell", materials={"solid": mat},
        geometry=TPMSGeometry(surface="gyroid", cell_mm=(cell_mm,) * 3, n_cells_z=a.cells, t=0.5,
                              material="solid"),           # placeholder: the real cell is ColumnCell
        setup=Setup(kind="two_port" if a.ports == 2 else "one_port", polarization="TE"),
        sweep=Sweep(f_min_ghz=a.f[0], f_max_ghz=a.f[1], step_ghz=step,
                    adaptive_tol=opts.sweep_tol if opts.sweep_tol > 0 and a.nf >= 3 else None),
        solver=SolverSettings(order=opts.palace_order, ranks=opts.np),
        mesh=MeshSettings(route="gmsh", n_per_lambda=npl,
                          voxels_per_cell=(int(opts.grid * (1.5 if fine else 1)) if opts.grid else None)))


def install_cell(cell):
    """Make TPMS-EM Studio's gmsh unit-cell setup mesh our column instead of the placeholder geometry."""
    def make_solid(geo):
        return cell, cell.size, cell.cell[0]
    setups_tpms.make_solid = make_solid
    # _prepare_tpms_gmsh meshes a TPMSCell directly (no STL periodicity check / sampling); count ours as one
    setups_tpms.TPMSCell = (_TPMSCell, ColumnCell)

TOP_FILM = "top_film"                                       # pseudo material name of the top coating sheet
_ORIG = {"build": tet_tpms.build_tpms_mesh, "sheets": setups_tpms.add_coating_sheets,
         "group": gmsh.model.addPhysicalGroup}


def _top_plane_entities(candidates):
    """Discrete 2-D entities lying entirely in the sample's top plane z = max z of the coated surfaces (the solid's
    cut faces and the open pores at the face the wave hits first). Gap walls and ports are not in that plane."""
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    z_of = dict(zip(tags.tolist(), np.asarray(xyz)[2::3].tolist()))

    def zs(ent):
        _, _, nodes = gmsh.model.mesh.getElements(2, ent)
        if not len(nodes):
            return np.array([])
        return np.array([z_of[int(q)] for q in np.concatenate([np.asarray(n) for n in nodes])])
    z_top = max(zs(e).max() for e in candidates if len(zs(e)))
    tol = 1e-6 * max(1.0, abs(z_top))
    out = []
    for _, ent in gmsh.model.getEntities(2):
        z = zs(ent)
        if len(z) and np.all(np.abs(z - z_top) < tol):
            out.append(ent)
    return out


def install_coating(a, opts):
    """Put the coating sheet where --coat says. The mesher makes one group 'coating1' = every solid/air face; here it
    becomes: walls (unchanged), top (the whole top plane of the sample) or both (walls minus the top plane as
    coating1 with --rs, the top plane as coating2 with --top-rs). Palace: interior Impedance, "Crack": false."""
    rs_walls, rs_top = coating_rs(a, opts)
    split = {}

    def group(dim, ents, tag=-1, name=""):
        if dim == 2 and name == "coating1" and opts.coat != "walls":
            top = _top_plane_entities(ents)
            if not top:
                raise RuntimeError("top coating: no surface found in the sample's top plane")
            split["top"], split["attr"] = top, tag
            if opts.coat == "top":
                return _ORIG["group"](2, top, tag, "coating1")
            walls = [e for e in ents if e not in set(top)]
            split["walls"] = walls
            _ORIG["group"](2, walls, tag, "coating1")
            return _ORIG["group"](2, top, tag + 1, "coating2")
        return _ORIG["group"](dim, ents, tag, name)

    def build(spec):
        split.clear()
        gmsh.model.addPhysicalGroup = group
        try:
            res = _ORIG["build"](spec)
        finally:
            gmsh.model.addPhysicalGroup = _ORIG["group"]
        if split:                                           # registry = what was written into the mesh
            sf = res.registry.surfaces
            if opts.coat == "top":
                sf["coating1"].update(entities=split["top"], coated=[TOP_FILM])
            else:
                sf["coating1"]["entities"] = split["walls"]
                sf["coating2"] = {"attr": split["attr"] + 1, "entities": split["top"], "interior": True,
                                  "coated": [TOP_FILM]}
            res.registry.to_json(res.registry_path)
        return res

    def sheets(spec, groups, coatings):
        coatings = dict(coatings)
        if rs_top > 0:
            coatings[TOP_FILM] = Coating(kind="sheet", rs_ohm=rs_top)
        if rs_walls <= 0:                                   # walls not coated: keep only the top film
            groups = {k: v for k, v in groups.items() if TOP_FILM in v}
        if rs_top <= 0:
            groups = {k: v for k, v in groups.items() if TOP_FILM not in v}
        return _ORIG["sheets"](spec, groups, coatings)

    tet_tpms.build_tpms_mesh = build
    setups_tpms.add_coating_sheets = sheets


def solve_unit_cell(a, x, opts, adapter, fine=False):
    cell = ColumnCell(a, x, x["cell_mm"], a.cells)
    install_cell(cell)
    install_coating(a, opts)
    proj = make_project(a, x["cell_mm"], opts, fine)
    run_dir = Path(a.out) / "palace_work" / f"run_{opts.state['run']:03d}{'_fine' if fine else ''}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    t0 = time.time()
    prepared = adapter.prepare(proj, run_dir)
    t_mesh = time.time() - t0
    for w in prepared.warnings:
        print("      palace warning:", w, flush=True)
    adapter.run(prepared)
    sp = adapter.parse(prepared)
    S = np.zeros((len(sp.f), 2, 2), complex)
    n = sp.s.shape[1]
    S[:, :n, :n] = sp.s
    info = {"tets": prepared.meta.get("mesh_elements"), "mesh_s": round(t_mesh, 1),
            "palace_s": prepared.meta.get("wall_time_s"), "peak_MB": prepared.meta.get("peak_memory_MB"),
            "vf_mesh": prepared.meta.get("setup", {}).get("volume_fraction_mesh"),
            "wall_mm": prepared.meta.get("setup", {}).get("wall_mm")}
    if not opts.keep_palace:                              # keep only the newest run folder
        for old in (Path(a.out) / "palace_work").glob("run_*"):
            if old != run_dir:
                shutil.rmtree(old, ignore_errors=True)
    return S, sp.f / GHZ, cell, info


# ------------------------------------------------------------------ main ----

def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--palace-exe")
    p.add_argument("--palace-mode", choices=["wsl", "native"])
    p.add_argument("--wsl-distro")
    p.add_argument("--palace-setup")
    p.add_argument("--np", type=int, default=4)
    p.add_argument("--palace-order", type=int, default=1)
    p.add_argument("--ppl", type=float, default=None)
    p.add_argument("--grid", type=int, default=None)
    p.add_argument("--sweep-tol", type=float, default=1e-3)
    p.add_argument("--keep-palace", action="store_true")
    p.add_argument("--coat", choices=["top", "walls", "both"], default="top")
    p.add_argument("--top-rs", type=float, default=None)
    p.add_argument("--out", default="porosity_bo_unitcell_out")
    if any(h in sys.argv[1:] for h in ("-h", "--help")):
        print(__doc__)
    opts, rest = p.parse_known_args()
    sys.argv = [sys.argv[0], *rest, "--out", opts.out]
    os.makedirs(opts.out, exist_ok=True)

    cfg = load_config().palace if not opts.palace_exe else PalaceConfig()
    if opts.palace_exe:
        cfg.executable = opts.palace_exe
    elif cfg.executable == "palace" and not Path(os.path.expanduser("~/.tpmsem/config.toml")).exists():
        cfg.executable = "~/opt/palace/bin/palace"
    if opts.palace_mode:
        cfg.mode = opts.palace_mode
    if opts.wsl_distro:
        cfg.wsl_distro = opts.wsl_distro
    if opts.palace_setup:
        cfg.setup = opts.palace_setup
    cfg.ranks = opts.np
    adapter = palace_mod.PalaceAdapter(LocalRunner(cfg))
    if not any(h in sys.argv[1:] for h in ("-h", "--help")):
        print(f"Palace {adapter.runner.palace_version()} ({cfg.mode}, {cfg.executable}, {cfg.ranks} ranks): "
              "infinite array, one unit-cell column, Floquet ports at normal incidence", flush=True)
        adapter.available_gb = adapter.runner.memory_gb()

    log_csv = os.path.join(opts.out, "palace_runs.csv")
    opts.state = {"run": max(0, sum(1 for _ in open(log_csv)) - 1) if os.path.exists(log_csv) else 0}

    def evaluate(a, x, adaptive=None):
        fine = bool(a.adaptive if adaptive is None else adaptive)
        t0 = time.time()
        S, f_ghz, cell, info = solve_unit_cell(a, x, opts, adapter, fine)
        sc, A, rl = pb.score(a, f_ghz, S)
        phis = pb.layer_porosities(a, x) if a.grade else [x["phi"]]
        r = dict(x)
        lev = cell.level(np.linspace(0, 1, 9))
        # phi stays the design value (porosity_bo's cache, resume and GP match runs on it); for a graded design it is
        # the column's level-set porosity. The meshed porosity is in palace_runs.csv.
        phi = float(1 - cell.volume_fraction()) if a.grade else x["phi"]
        rs_w, rs_t = coating_rs(a, opts)
        opts.state["rs"] = (rs_w, rs_t)
        r.update(phi=float(phi), offset=float(np.mean(lev)),
                 layers=";".join(f"{q:.4f}" for q in phis), score=sc, seconds=time.time() - t0,
                 f_ghz=f_ghz, S=S, A=A, rl=rl)
        row = {"run": opts.state["run"], "fine_mesh": int(fine), **info,
               "porosity_mesh": None if info["vf_mesh"] is None else round(1 - float(info["vf_mesh"]), 4),
               "level_front": round(float(lev[0]), 4), "level_back": round(float(lev[-1]), 4)}
        new = not os.path.exists(log_csv)
        with open(log_csv, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        print(f"      Palace: {info['tets']} tets, mesh {info['mesh_s']} s, solve {info['palace_s']} s, "
              f"peak {info['peak_MB']} MB, meshed porosity {row['porosity_mesh']}", flush=True)
        opts.state["run"] += 1
        return r

    pb.evaluate = evaluate
    pb.main()

    import json
    best_path = os.path.join(opts.out, "best.json")
    if os.path.exists(best_path):
        best = json.load(open(best_path))
        best.update(solver="palace", palace_version=adapter.palace_version, palace_order=opts.palace_order,
                    coat=opts.coat, rs_walls_ohm=opts.state.get("rs", (None, None))[0],
                    rs_top_ohm=opts.state.get("rs", (None, None))[1],
                    model="infinite array: real unit-cell geometry, periodic x/y, Floquet ports, normal incidence; "
                          "coating = zero-thickness resistive sheet (Palace Impedance), " +
                          {"top": "a film over the top face of the sample", "walls": "on the TPMS walls",
                           "both": "on the walls and a film over the top face"}[opts.coat])
        json.dump(best, open(best_path, "w"), indent=1)


if __name__ == "__main__":
    main()
