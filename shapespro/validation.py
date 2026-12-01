"""Validation of a run against measurement: the measured data a user loaded for a run, and NRW of it.

The interface parses the Touchstone / CSV files and computes the comparison; here the parsed measurements
are kept per run (validation/<run_id>.json, so they come back after a restart) and the measured S-parameters
go through the same NRW extraction the solver uses (femsolver.nrw), so measured and simulated eps_eff are
comparable.
"""
import json
import os
import re

import numpy as np

from . import paths

DIR = os.path.join(paths.DATA_DIR, "validation")
MAX_BYTES = 20 * 1024 * 1024


def _path(run_id):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", run_id or ""):
        raise KeyError(run_id)
    return os.path.join(DIR, run_id + ".json")


def load(run_id):
    p = _path(run_id)
    if not os.path.isfile(p):
        return {}
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def save(run_id, data):
    raw = json.dumps(data)
    if len(raw) > MAX_BYTES:
        raise ValueError("the measurements are too large to keep (over 20 MB)")
    os.makedirs(DIR, exist_ok=True)
    p = _path(run_id)
    with open(p + ".tmp", "w", encoding="utf-8") as fh:
        fh.write(raw)
    os.replace(p + ".tmp", p)


def _cx(pairs):
    a = np.asarray(pairs, float)
    return a[:, 0] + 1j * a[:, 1]


def gap_sensitivity(body):
    """What air gaps in the sample holder do to the measured eps of a run's sample (non-magnetic, one eps_eff).
    body: f_ghz, eps {re, im} (the run's eps_eff, eps' - j eps''), a_mm, b_mm; run_gap_mm [x, y] the side gaps the
    run itself simulated (its eps_eff is then the apparent one, corrected first); gaps_mm [[x, y], ...] per side.
    Returns {"material": eps of the sample itself, "gaps": [{"gap_mm": [x, y], "eps": apparent eps}]}; NaN -> None."""
    from femsolver.nrw import gap_apparent, gap_correct
    f = np.asarray(body["f_ghz"], float) * 1e9
    eps = np.asarray(body["eps"]["re"], float) + 1j * np.asarray(body["eps"]["im"], float)
    a, b = float(body["a_mm"]) * 1e-3, float(body["b_mm"]) * 1e-3
    if len(f) != len(eps) or len(f) < 1 or not (a > 0 and b > 0):
        raise ValueError("eps needs one value per frequency, and the guide must have a size")
    gaps = [(float(g[0]) * 1e-3, float(g[1]) * 1e-3) for g in body.get("gaps_mm") or []][:8]
    if any(gx < 0 or gy < 0 or 2 * gx >= a or 2 * gy >= b for gx, gy in gaps):
        raise ValueError("the air gaps must be positive and leave a sample in the guide")
    rx, ry = (float(v) * 1e-3 for v in (body.get("run_gap_mm") or (0, 0)))
    with np.errstate(all="ignore"):
        mat = gap_correct(eps, a, b, rx, ry, freqs=f) if (rx > 0 or ry > 0) else eps
        out = [{"gap_mm": [gx * 1e3, gy * 1e3], "eps": gap_apparent(mat, a, b, gx, gy, freqs=f)} for gx, gy in gaps]

    def js(z):
        return {"re": [None if not np.isfinite(v) else float(v) for v in z.real],
                "im": [None if not np.isfinite(v) else float(v) for v in z.imag]}
    return {"material": js(mat), "gaps": [{"gap_mm": g["gap_mm"], "eps": js(g["eps"])} for g in out]}


def measured_eps(body):
    """eps_eff (and mu_eff) of a measured sample. body: f_ghz, s11, s21 ([re, im] each), d_mm (sample thickness),
    a_mm (broad wall), magnetic; optionally b_mm (height) and gap_x_mm / gap_y_mm, the air gap at EACH x / y wall
    of a sample that does not fill the guide. The extraction is the solver's (femsolver.nrw.extract): NRW on the
    flattest phase branch, then for a non-magnetic sample the iterative fit of S11 and S21 (stable at the
    half-wavelength resonances); with gaps, the air-gap correction (femsolver.nrw.gap_correct) gives the sample
    material. Returns {"eps", "mu" or None, "eps_raw" (before the gap correction, or None), "branch"}; NaN -> None."""
    from femsolver.nrw import extract, gap_correct
    f = np.asarray(body["f_ghz"], float) * 1e9
    s11, s21 = _cx(body["s11"]), _cx(body["s21"])
    if not (len(f) == len(s11) == len(s21)) or len(f) < 2:
        raise ValueError("S11 and S21 need the same frequencies (at least two)")
    d, a = float(body["d_mm"]) * 1e-3, float(body["a_mm"]) * 1e-3
    if not (d > 0 and a > 0):
        raise ValueError("the sample thickness and the guide width must be positive")
    b = float(body.get("b_mm") or a * 1e3 / 2) * 1e-3
    gx, gy = float(body.get("gap_x_mm") or 0) * 1e-3, float(body.get("gap_y_mm") or 0) * 1e-3
    if gx < 0 or gy < 0 or 2 * gx >= a or 2 * gy >= b:
        raise ValueError("the air gaps must be positive and leave a sample in the guide")
    magnetic = bool(body.get("magnetic"))
    with np.errstate(all="ignore"):
        eps, mu, _, n = extract(f, s11, s21, d, inv_lc2=1 / (2 * a) ** 2, magnetic=magnetic)
        raw = None
        if (gx > 0 or gy > 0) and not magnetic:
            raw, eps = eps, gap_correct(eps, a, b, gx, gy, freqs=f)

    def js(z):
        return {"re": [None if not np.isfinite(v) else float(v) for v in z.real],
                "im": [None if not np.isfinite(v) else float(v) for v in z.imag]}
    return {"eps": js(eps), "mu": js(mu) if magnetic else None, "eps_raw": None if raw is None else js(raw), "branch": int(n)}
