"""Conforming meshes: level-set cutting, unit-cell homogenization, conforming study mode."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

E = 8 - 4j


def _sphere_lattice(r=1e-3, cell=2.5e-3):
    import trimesh
    from femsolver.stl_lattice import lattice_from_triangles
    s = trimesh.creation.icosphere(subdivisions=5, radius=r)
    s.apply_translation([cell / 2] * 3)
    lat, _ = lattice_from_triangles(np.asarray(s.triangles), 160, box=([0, 0, 0], [cell] * 3))
    return lat


def test_cut_mesh_is_conforming_and_conserves_volume():
    import trimesh
    from femsolver import box_mesh, grid_coords
    from femsolver.conform import cut_mesh, sdf_lattice
    from femsolver.stl_lattice import lattice_from_triangles
    R = 1e-3
    tri = np.asarray(trimesh.creation.icosphere(subdivisions=5, radius=R).triangles) + 1.25e-3
    lat, _ = lattice_from_triangles(tri, origin=tri.reshape(-1, 3).min(0), periodic=False, voxel=10e-6)
    phi = sdf_lattice(lat)
    h = 0.2e-3
    m = box_mesh(grid_coords([0, 2.5e-3], h), grid_coords([0, 2.5e-3], h), grid_coords([0, 2.5e-3], h))
    nodes, tets, parent, inside = cut_mesh(m.nodes, m.tets, phi(m.nodes))
    p = nodes[tets]
    vol = np.abs(np.einsum("ij,ij->i", p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]))) / 6
    f = np.sort(np.concatenate([tets[:, [0, 1, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]]), axis=1)
    u, cnt = np.unique(f, axis=0, return_counts=True)
    c = nodes[u[cnt == 1]].mean(1)
    on_box = np.any((np.abs(c) < 1e-12) | (np.abs(c - 2.5e-3) < 1e-12), axis=1)
    ratio = vol[inside].sum() / (4 / 3 * np.pi * R**3)
    print(f"    {len(tets)} tets, unshared interior faces {int((~on_box).sum())}, sphere volume ratio {ratio:.4f}")
    assert (cnt <= 2).all() and on_box.all()                 # conforming: no hanging faces
    assert abs(vol.sum() / 2.5e-3**3 - 1) < 1e-12 and abs(ratio - 1) < 0.01


def test_cell_homogenization_laminate_exact():
    from femsolver.cellhom import homogenize_cell
    from femsolver.stl_lattice import PeriodicLattice
    occ = np.zeros((40, 40, 40), bool)
    occ[:, :20, :] = True                                      # layers stacked along y
    eff, _ = homogenize_cell(PeriodicLattice(occ, 2.5e-3), E, h=0.125e-3)
    assert abs(eff[0, 0] - (E + 1) / 2) < 1e-9 and abs(eff[2, 2] - (E + 1) / 2) < 1e-9
    assert abs(eff[1, 1] - 1 / (0.5 / E + 0.5)) < 1e-9
    assert np.abs(eff - np.diag(np.diag(eff))).max() < 1e-9


def test_cell_homogenization_sphere_lattice():
    """Cubic lattice of lossy spheres: isotropic, inside the Hashin-Shtrikman bounds, and equal
    to the full-wave conforming reference (curved order-3 mesh, 2-cell sample: 1.752-0.143j)."""
    from femsolver.cellhom import homogenize_cell
    from femsolver.materials import hashin_shtrikman
    eff, info = homogenize_cell(_sphere_lattice(), E, h=0.1e-3)
    e = eff[0, 0]
    lo, hi = hashin_shtrikman(info["solid_fraction"], E)
    print(f"    eps_eff {e:.4f}, anisotropy {abs(eff[0, 0] - eff[2, 2]):.1e}, HS {lo.real:.3f}..{hi.real:.3f}")
    assert abs(eff[0, 0] - eff[1, 1]) < 1e-3 and lo.real - 0.005 < e.real < hi.real
    assert abs(e.real / 1.752 - 1) < 0.005


def test_study_conforming_periodic_part_returns_cell_eps():
    """A periodic part in conforming mode is a homogeneous slab of the cell's eps tensor:
    NRW of the full-wave run gives that tensor's eps_yy back (order 3)."""
    import trimesh
    from femsolver.study import AIR, Material, Part, StudySettings, run_study
    s = trimesh.creation.icosphere(subdivisions=4, radius=1e-3)
    s.apply_translation([1.25e-3] * 3)
    mk = lambda c: np.asarray(trimesh.creation.box(bounds=[c, np.asarray(c) + 5e-5]).triangles)   # noqa: E731
    part = Part([(np.asarray(s.triangles), Material("s", E)), (mk([0, 0, 0]), AIR), (mk([2.45e-3] * 3), AIR)], cells_thick=2)
    logs = []
    r = run_study([part], StudySettings(adaptive=False, n_freq=3, check_points=2, rcs_angle_points=11, averaging="conforming",
                                        order=3), log=logs.append)
    line = next(m for m in logs if "homogenization" in m)
    eps_cell = complex(line.split("eps_eff = ")[1].split(" / ")[1])
    dgam = np.abs(r["check"]["gamma_fem"] - r["check"]["gamma_model"]).max()
    print(f"    cell eps_yy {eps_cell:.4f}, NRW {r['eps1'][1]:.4f}, check |dGamma| {dgam:.4f}")
    assert np.abs(r["eps1"] / eps_cell - 1).max() < 2e-3 and dgam < 0.003


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"PASS  {name}  ({time.time() - t0:.1f} s)", flush=True)
