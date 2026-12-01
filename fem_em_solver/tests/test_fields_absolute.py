"""Absolute fields of the 3-D views (fields3d.py: power-loss density, |E|, |H| for 1 W incident) on a plane-wave
run of a free-standing lossy slab (a cell filled with the material): behind the slab the wave is a single
travelling plane wave, so |E| = sqrt(T) sqrt(2 eta0 P / A) and |H| = |E| / eta0; inside, the loss density is
1/2 w eps0 eps'' |E|^2."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from femsolver.floquet import floquet_study  # noqa: E402

ETA0, EPS0 = 376.730313668, 8.8541878128e-12


def test_slab_fields_for_one_watt():
    import trimesh
    from femsolver.study import Material, Part, StudySettings
    L = 2.5e-3
    box = trimesh.creation.box(extents=(L, L, L))
    tri = np.asarray(box.triangles) + L / 2
    eps = 4.0 - 0.8j
    parts = [Part(bodies=[(tri, Material("lossy", eps))], placement="periodic", cells_thick=2)]
    res = floquet_study(parts, StudySettings(adaptive=False, averaging="anisotropic", n_freq=3, order=2, elements_per_cell=6, threads=2, field_maps=True),
                        angles_deg=(0,), backing="none")
    vol = res["volume"]
    assert vol is not None, "no 3-D views"
    meta, blobs = vol["meta"], dict(vol["blobs"])
    pl = meta["fields"]["planes"]["x"]
    nu, nz = pl["n"]
    z = np.asarray(pl["z_mm"])
    t_mm = meta["thickness_mm"]
    A_cell = L * L
    freqs = res["freqs"]
    for k, at in enumerate(meta["at"]):
        j = 0 if at["pol"] == "TE" else 1
        i = int(np.argmin(np.abs(freqs / 1e9 - at["f_ghz"])))
        T = res["T"][0, i, j]
        E = blobs[f"{k}_px_E"].reshape(nu, nz)
        H = blobs[f"{k}_px_H"].reshape(nu, nz)
        loss = blobs[f"{k}_px_loss"].reshape(nu, nz)
        behind = z > t_mm + 0.3
        assert behind.any(), "the plane does not reach behind the slab"
        e_th = np.sqrt(T) * np.sqrt(2 * ETA0 * 1.0 / A_cell)
        e_num = np.nanmedian(E[:, behind])
        assert abs(e_num / e_th - 1) < 0.02, (at["label"], e_num, e_th)
        assert abs(np.nanmedian(H[:, behind]) * ETA0 / e_num - 1) < 0.02
        inside = (z > 0.2) & (z < t_mm - 0.2)
        w = 2 * np.pi * at["f_ghz"] * 1e9
        ratio = loss[:, inside] / (0.5 * w * EPS0 * (-eps.imag) * E[:, inside] ** 2)
        assert abs(np.nanmedian(ratio) - 1) < 0.08, (at["label"], np.nanmedian(ratio))
        rng = at["field_range"]
        assert rng["E"][0] > 0 and rng["loss"][0] > 0 and rng["H"][0] > 0
        print(f"    {at['label']}: |E| behind {e_num:.1f} V/m (theory {e_th:.1f}), loss / (w eps0 eps'' |E|^2 / 2) = {np.nanmedian(ratio):.3f}")


def test_conductive_material_has_views():
    """A material with a conductivity is dispersive (eps a function of f): the 3-D views must still be made."""
    import trimesh
    from femsolver.study import Material, Part, StudySettings
    L = 2.5e-3
    tri = np.asarray(trimesh.creation.box(extents=(L, L, L)).triangles) + L / 2
    mat = Material.from_dict({"name": "conductive", "eps": [2.7, 0.0], "mu": [1, 0], "sigma": 2.0})
    res = floquet_study([Part(bodies=[(tri, mat)], placement="periodic", cells_thick=1)],
                        StudySettings(adaptive=False, averaging="anisotropic", n_freq=2, order=1, elements_per_cell=4, threads=2, field_maps=True), angles_deg=(0,), backing="metal")
    assert res["volume"] is not None, "no 3-D views for a conductive material"
    assert all(a["field_range"]["loss"][0] > 0 for a in res["volume"]["meta"]["at"])


if __name__ == "__main__":
    test_slab_fields_for_one_watt()
    print("PASS  test_slab_fields_for_one_watt")
    test_conductive_material_has_views()
    print("PASS  test_conductive_material_has_views")
