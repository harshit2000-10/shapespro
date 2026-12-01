"""Training data of a run, written into its folder: the inputs a surrogate model is given (x_), the results it should
predict (y_) and the quality flags to filter the data by (q_), as two tidy CSV tables and a data card.

    training_run.csv       one row: the run's inputs and its scalar results (band means, best |S11|, bandwidth ...)
    training_spectra.csv   one row per frequency (plane wave: per angle, polarization and frequency)
    training_card.json     every column with its meaning and unit, the conventions, the software version

Built from the run's own results.json and meta.json, so old runs can be given it too (write(run_dir)).
Conventions: e^{+jwt}; eps = eps' - j eps'' is written as eps_r = eps', eps_i = eps'' >= 0 (loss positive);
S-parameters as real and imaginary parts at the reference planes on the sample faces (waveguide: TE10-modal).
"""
import csv
import json
import os

import numpy as np

from .version import __version__

C0 = 299792458.0
FILES = ("training_run.csv", "training_spectra.csv", "training_card.json")

CARD = {
    "run_id": "the run's folder name", "created": "when the run was computed (ISO 8601)", "software": "ShapeSpro version",
    "x_excitation": "waveguide (TE10, rectangular guide) or floquet (plane wave on the infinite array)",
    "x_ports": "1 = metal-backed one-port, 2 = two-port", "x_backing": "plane wave: metal or none (free-standing)",
    "x_guide_a_mm": "broad wall of the guide (mm)", "x_guide_b_mm": "narrow wall of the guide (mm)",
    "x_shape": "geometry file", "x_placement": "periodic (unit cell tiled) or object", "x_n_parts": "parts stacked along the wave",
    "x_cells_thick": "unit cells through the thickness", "x_thickness_mm": "sample thickness (mm)",
    "x_cell_x_mm": "unit cell size along x (mm)", "x_cell_y_mm": "unit cell size along y (mm)", "x_cell_z_mm": "unit cell size along z (mm)",
    "x_solid_fraction": "volume fraction of solid in the sample (1 - porosity)", "x_surface_per_volume_1_m": "interface area / volume (1/m)",
    "x_material": "solid material name", "x_eps_s_r": "eps' of the solid", "x_eps_s_i": "eps'' of the solid (>= 0)",
    "x_mu_s_r": "mu' of the solid", "x_mu_s_i": "mu'' of the solid (>= 0)", "x_tan_s": "loss tangent of the solid eps''/eps'",
    "x_dispersive": "true if a material has a frequency-dependent model (x_eps_s_* is then its value at the band centre)",
    "x_side_gap_x_mm": "air gap at each x wall (mm)", "x_side_gap_y_mm": "air gap at each y wall (mm)",
    "x_materials_json": "all materials of the run (name, eps, mu as stored: eps imaginary part negative)",
    "x_f_min_ghz": "band start (GHz)", "x_f_max_ghz": "band stop (GHz)", "x_n_freq": "frequency points",
    "x_f_ghz": "frequency (GHz)", "x_cell_over_lambda": "cell size along the wave / free-space wavelength",
    "x_thickness_over_lambda": "thickness / free-space wavelength", "x_theta_deg": "plane wave: incidence angle (deg)",
    "x_pol": "plane wave: TE or TM",
    "y_R_mean": "band mean reflectance |S11|^2", "y_T_mean": "band mean transmittance |S21|^2", "y_A_mean": "band mean absorbance 1 - R - T",
    "y_S11_min_db": "lowest |S11| (dB); plane wave: lowest reflectance (dB, worse of TE/TM at the first angle)",
    "y_f_S11_min_ghz": "frequency of y_S11_min_db (GHz)", "y_bw_10db_ghz": "total width of the band with |S11| <= -10 dB (GHz)",
    "y_eps_eff_r_mid": "effective eps' at the band centre", "y_eps_eff_i_mid": "effective eps'' at the band centre (>= 0)",
    "y_mu_eff_r_mid": "effective mu' at the band centre (magnetic samples)", "y_mu_eff_i_mid": "effective mu'' at the band centre",
    "y_SE_mean_db": "band mean shielding effectiveness -10 log T (dB)", "y_rcs_reduction_best_db": "best monostatic RCS reduction of the coated plate (dB)",
    "y_S11_re": "Re S11", "y_S11_im": "Im S11", "y_S21_re": "Re S21", "y_S21_im": "Im S21", "y_S11_db": "|S11| (dB)", "y_S21_db": "|S21| (dB)",
    "y_R": "reflectance", "y_T": "transmittance", "y_A": "absorbance",
    "y_eps_r": "effective eps' (NRW / iterative fit)", "y_eps_i": "effective eps'' (>= 0)", "y_mu_r": "effective mu'", "y_mu_i": "effective mu'' (>= 0)",
    "y_RL_db": "return loss of the one-port run (dB, positive)", "y_SE_db": "shielding effectiveness -10 log T (dB)",
    "y_r_re": "plane wave: Re of the co-polarized specular reflection coefficient", "y_r_im": "plane wave: Im of it",
    "q_health": "solver health verdict: pass, warn or fail (filter out fail)", "q_passivity_excess": "max(R + T) - 1 (should be <= 0)",
    "q_reciprocity": "max |S12 - S21|", "q_validity": "effective-medium verdict: ok, caution or invalid", "q_kp_max": "largest phase per cell k p (rad); < 1 valid",
    "q_mu_app_dev": "max |mu_app - 1| of an unconstrained NRW (non-magnetic samples; 0 ideal)", "q_kk": "Kramers-Kronig verdict of eps_eff",
    "q_gci_S11_db": "mesh-convergence GCI of |S11| (dB), if the run has a convergence study", "q_gci_S21_db": "GCI of |S21| (dB)",
    "q_gci_eps_r": "GCI of eps'", "q_mesh_density": "elements per cell (Coarse 4 / Medium 6 / Fine 8)", "q_element_order": "finite-element order",
    "q_material_model": "conforming or sub-cell averaging", "q_unknowns": "unknowns of the final mesh", "q_tets": "tetrahedra",
    "q_elapsed_s": "solve time (s)", "q_watertight": "geometry was watertight",
}


def _f(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return ""
    return "" if not np.isfinite(v) else float(f"{v:.9g}")


def _db(z):
    return 20 * np.log10(np.maximum(np.abs(z), 1e-15))


def _band10(f, s):
    w = 0.0
    for i in range(1, len(f)):
        a, b = s[i - 1] <= -10, s[i] <= -10
        if a and b:
            w += f[i] - f[i - 1]
        elif a != b:
            t = (-10 - s[i - 1]) / (s[i] - s[i - 1])
            w += (t if a else 1 - t) * (f[i] - f[i - 1])
    return w


def _cx(d):
    return None if not d else np.asarray(d["re"], float) + 1j * np.asarray(d["im"], float)


def _inputs(meta, data):
    s = data.get("settings") or meta.get("settings") or {}
    f = np.asarray(data["freq_ghz"], float)
    mats = data.get("materials") or []
    solid = next((m for m in mats if m.get("name") != "Air"), None) or {"name": "", "eps": [np.nan, np.nan], "mu": [1, 0]}
    cell = list(data.get("cell_mm") or [np.nan] * 3) + [np.nan] * 3
    gaps = list(s.get("side_gap_mm") or [0, 0])
    fl = data.get("kind") == "floquet"
    er, ei = float(solid["eps"][0]), abs(float(solid["eps"][1]))
    return {
        "run_id": meta.get("id", ""), "created": meta.get("created", ""), "software": __version__,
        "x_excitation": "floquet" if fl else "waveguide", "x_ports": "" if fl else data.get("ports", s.get("ports", 2)),
        "x_backing": data.get("backing", "") if fl else ("metal" if data.get("ports") == 1 else "none"),
        "x_guide_a_mm": "" if fl else _f(s.get("a_mm")), "x_guide_b_mm": "" if fl else _f(s.get("b_mm")),
        "x_shape": data.get("shape", meta.get("shape", "")), "x_placement": data.get("placement", s.get("placement", "")),
        "x_n_parts": len(data.get("parts") or [1]), "x_cells_thick": s.get("cells_thick", ""), "x_thickness_mm": _f(data.get("thickness_mm")),
        "x_cell_x_mm": _f(cell[0]), "x_cell_y_mm": _f(cell[1]), "x_cell_z_mm": _f(cell[2]),
        "x_solid_fraction": _f(data.get("solid_fraction", data.get("filled"))), "x_surface_per_volume_1_m": _f(data.get("sv_per_m")),
        "x_material": solid.get("name", ""), "x_eps_s_r": _f(er), "x_eps_s_i": _f(ei),
        "x_mu_s_r": _f(solid.get("mu", [1, 0])[0]), "x_mu_s_i": _f(abs(float(solid.get("mu", [1, 0])[1]))),
        "x_tan_s": _f(ei / er if er else np.nan), "x_dispersive": bool(data.get("dispersive", False)),
        "x_side_gap_x_mm": _f(gaps[0]), "x_side_gap_y_mm": _f(gaps[1]),
        "x_materials_json": json.dumps(mats, separators=(",", ":")),
        "x_f_min_ghz": _f(f[0]), "x_f_max_ghz": _f(f[-1]), "x_n_freq": len(f),
    }


def _quality(meta, data, health):
    s = data.get("settings") or {}
    v = data.get("validity") if isinstance(data.get("validity"), dict) else {}
    conv = (data.get("convergence") or {}).get("quantities") or {}
    chk = {c["name"]: c for c in (health or {}).get("checks", [])}
    q = {"q_health": (health or {}).get("verdict", ""), "q_passivity_excess": "", "q_reciprocity": "",
         "q_validity": v.get("verdict", ""), "q_kp_max": _f(max(v["kp_z"]) if v.get("kp_z") else np.nan),
         "q_mu_app_dev": "", "q_kk": (data.get("kk") or {}).get("verdict", "") if isinstance(data.get("kk"), dict) else "",
         "q_gci_S11_db": _f((conv.get("S11_dB") or {}).get("gci_max")), "q_gci_S21_db": _f((conv.get("S21_dB") or {}).get("gci_max")),
         "q_gci_eps_r": _f((conv.get("eps_r") or {}).get("gci_max")),
         "q_mesh_density": s.get("elements_per_cell", ""), "q_element_order": s.get("order", ""), "q_material_model": s.get("averaging", ""),
         "q_unknowns": data.get("unknowns", ""), "q_tets": data.get("tets", ""), "q_elapsed_s": _f(data.get("elapsed_s")),
         "q_watertight": data.get("watertight", "")}
    if v.get("mu_app"):
        mu = _cx(v["mu_app"])
        q["q_mu_app_dev"] = _f(np.nanmax(np.abs(mu - 1)))
    if data.get("kind") != "floquet":
        R, T = np.asarray(data["R"], float), np.asarray(data["T"], float)
        q["q_passivity_excess"] = _f(np.max(R + T) - 1)
        if data.get("S12") and data.get("S21"):
            q["q_reciprocity"] = _f(np.max(np.abs(_cx(data["S12"]) - _cx(data["S21"]))))
    elif "Passivity" in chk:
        q["q_passivity_excess"] = ""
    return q


def tables(meta, data, health=None):
    """(run row dict, list of spectrum row dicts) of one run."""
    x, q = _inputs(meta, data), _quality(meta, data, health)
    f = np.asarray(data["freq_ghz"], float)
    lam = C0 / (f * 1e9) * 1e3                                       # mm
    cz, t = x["x_cell_z_mm"], x["x_thickness_mm"]
    rows, y = [], {}
    if data.get("kind") == "floquet":
        R, T, A = (np.asarray(data[k], float) for k in ("R", "T", "A"))      # [angle][freq][pol]
        r00 = np.asarray(data["r00"], float)                                 # [angle][freq][4][re, im]
        worst = R[0].max(axis=1)
        rdb = 10 * np.log10(np.maximum(worst, 1e-15))
        i = int(np.argmin(rdb))
        y = {"y_R_mean": _f(R[0].mean()), "y_T_mean": _f(T[0].mean()), "y_A_mean": _f(A[0].mean()),
             "y_S11_min_db": _f(rdb[i]), "y_f_S11_min_ghz": _f(f[i]), "y_bw_10db_ghz": _f(_band10(f, rdb))}
        if data.get("backing") != "metal":
            y["y_SE_mean_db"] = _f(np.mean(-10 * np.log10(np.maximum(T[0], 1e-15))))
        for ia, th in enumerate(data["angles_deg"]):
            for j, pol in enumerate(("TE", "TM")):
                for k, fv in enumerate(f):
                    r = r00[ia, k, 0 if j == 0 else 3]
                    rows.append({"run_id": x["run_id"], "x_theta_deg": th, "x_pol": pol, "x_f_ghz": _f(fv),
                                 "x_cell_over_lambda": _f(cz / lam[k]) if cz != "" else "", "x_thickness_over_lambda": _f(t / lam[k]) if t != "" else "",
                                 "y_r_re": _f(r[0]), "y_r_im": _f(r[1]), "y_R": _f(R[ia, k, j]), "y_T": _f(T[ia, k, j]), "y_A": _f(A[ia, k, j]),
                                 "y_SE_db": _f(-10 * np.log10(max(T[ia, k, j], 1e-15))) if data.get("backing") != "metal" else ""})
    else:
        s11 = _cx(data["S11"])
        s21 = _cx(data.get("S21")) if data.get("ports") != 1 and data.get("S21") else None
        eps, mu = _cx(data.get("eps1")), _cx(data.get("mu1"))
        R, T, A = (np.asarray(data[k], float) for k in ("R", "T", "A"))
        d11 = _db(s11)
        i, m = int(np.argmin(d11)), len(f) // 2
        y = {"y_R_mean": _f(R.mean()), "y_T_mean": _f(T.mean()) if s21 is not None else "", "y_A_mean": _f(A.mean()),
             "y_S11_min_db": _f(d11[i]), "y_f_S11_min_ghz": _f(f[i]), "y_bw_10db_ghz": _f(_band10(f, d11)),
             "y_eps_eff_r_mid": _f(eps[m].real) if eps is not None else "", "y_eps_eff_i_mid": _f(-eps[m].imag) if eps is not None else "",
             "y_mu_eff_r_mid": _f(mu[m].real) if mu is not None else "", "y_mu_eff_i_mid": _f(-mu[m].imag) if mu is not None else "",
             "y_SE_mean_db": _f(np.mean(data["SE_T_dB"])) if s21 is not None and data.get("SE_T_dB") else "",
             "y_rcs_reduction_best_db": _f(min(data["rcs"]["reduction_dB"])) if data.get("rcs") else ""}
        for k, fv in enumerate(f):
            rows.append({"run_id": x["run_id"], "x_f_ghz": _f(fv),
                         "x_cell_over_lambda": _f(cz / lam[k]) if cz != "" else "", "x_thickness_over_lambda": _f(t / lam[k]) if t != "" else "",
                         "y_S11_re": _f(s11[k].real), "y_S11_im": _f(s11[k].imag), "y_S11_db": _f(d11[k]),
                         "y_S21_re": _f(s21[k].real) if s21 is not None else "", "y_S21_im": _f(s21[k].imag) if s21 is not None else "",
                         "y_S21_db": _f(_db(s21[k])) if s21 is not None else "",
                         "y_R": _f(R[k]), "y_T": _f(T[k]) if s21 is not None else "", "y_A": _f(A[k]),
                         "y_eps_r": _f(eps[k].real) if eps is not None else "", "y_eps_i": _f(-eps[k].imag) if eps is not None else "",
                         "y_mu_r": _f(mu[k].real) if mu is not None else "", "y_mu_i": _f(-mu[k].imag) if mu is not None else "",
                         "y_RL_db": _f(data["RL_dB"][k]) if data.get("ports") == 1 and data.get("RL_dB") else "",
                         "y_SE_db": _f(data["SE_T_dB"][k]) if s21 is not None and data.get("SE_T_dB") else ""})
    return {**x, **y, **q}, rows


def _csv(path, rows):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return cols


def write(run_dir, meta=None, data=None, health=None):
    """Write the three training files into run_dir (from its results.json / meta.json unless given). Returns their names."""
    if data is None:
        with open(os.path.join(run_dir, "results.json"), encoding="utf-8") as fh:
            data = json.load(fh)
    if meta is None:
        with open(os.path.join(run_dir, "meta.json"), encoding="utf-8") as fh:
            meta = json.load(fh)
    if health is None:
        try:
            from . import health as H
            health = H.check(data)
        except Exception:                                            # noqa: BLE001 - written without the verdict
            health = None
    run, spec = tables(meta, data, health)
    c1 = _csv(os.path.join(run_dir, FILES[0]), [run])
    c2 = _csv(os.path.join(run_dir, FILES[1]), spec)
    card = {"software": f"ShapeSpro {__version__}", "run_id": meta.get("id", ""),
            "conventions": "time e^{+jwt}; eps = eps' - j eps'' written as eps_r = eps', eps_i = eps'' >= 0; S-parameters at the "
                           "reference planes on the sample faces (waveguide: TE10-modal, not renormalised to 50 ohm); "
                           "x_ = inputs, y_ = results to predict, q_ = quality flags to filter by (e.g. drop q_health = fail)",
            "tables": {FILES[0]: "one row: inputs and scalar results", FILES[1]: "one row per frequency (plane wave: per angle, polarization, frequency)"},
            "columns": {c: CARD.get(c, "") for c in dict.fromkeys(c1 + c2)}}
    with open(os.path.join(run_dir, FILES[2]), "w", encoding="utf-8") as fh:
        json.dump(card, fh, indent=1)
    return list(FILES)
