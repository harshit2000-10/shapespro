"""Mesh-convergence study: the same run at Coarse / Medium / Fine and Richardson extrapolation.

For a quantity q computed with element sizes h1 > h2 > h3 (h ~ 1 / elements per cell),

    q(h) = q_inf + C h^p    ->   observed order p from  (q1 - q2) / (q2 - q3) = (h1^p - h2^p) / (h2^p - h3^p)

with the band-wide differences (robust against crossing curves), capped at the nominal order
2 x element order for the error estimate. Then

    q_inf = q3 + (q3 - q2) / (r^p - 1),   r = h2 / h3
    GCI   = 1.25 |q3 - q2| / (r^p - 1)            (Roache's grid convergence index, fine mesh)

GCI is the error band reported on the fine-mesh result. When the differences do not shrink
(oscillating or not yet asymptotic), p falls back to the element order's nominal 2 x order and
the result is flagged. The air elements are scaled with the level as well (h_air x 6 / level), so
the whole mesh refines by the same ratio; the Medium level is then exactly the normal run.
"""
from dataclasses import replace

import numpy as np

LEVELS = (4, 6, 8)                        # elements per cell: Coarse, Medium, Fine
NAMES = {4: "Coarse", 6: "Medium", 8: "Fine"}


def _db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-12))


def quantities(res):
    """Real-valued curves compared between meshes."""
    S = res["S"]
    q = {"S11_dB": _db(S[:, 0, 0]), "A": np.asarray(res["table"].A, float)}
    if res.get("ports", 2) == 2:
        q["S21_dB"] = _db(S[:, 1, 0])
        q["S21_phase"] = np.degrees(np.unwrap(np.angle(S[:, 1, 0])))
    else:
        q["S11_phase"] = np.degrees(np.unwrap(np.angle(S[:, 0, 0])))
    if res.get("eps1") is not None and np.all(np.isfinite(res["eps1"])):
        q["eps_r"] = res["eps1"].real
        q["eps_i"] = -res["eps1"].imag
    return q


def richardson(q1, q2, q3, h, p_nominal):
    """(p, q_inf, gci, asymptotic) for curves on meshes h = (h1, h2, h3)."""
    from scipy.optimize import brentq
    h1, h2, h3 = h
    e12 = float(np.sqrt(np.mean((q1 - q2)**2)))
    e23 = float(np.sqrt(np.mean((q2 - q3)**2)))
    p, asym = p_nominal, False
    if e23 > 1e-14 and e12 > e23:
        ratio = e12 / e23
        g = lambda p: (h1**p - h2**p) / (h2**p - h3**p) - ratio          # noqa: E731
        try:
            p = brentq(g, 0.3, 10.0)
            asym = 0.5 * p_nominal <= p <= 1.5 * p_nominal       # near the element's theoretical order
        except ValueError:
            p = p_nominal
    elif e23 <= 1e-14:
        asym = True
    r = h2 / h3
    # an observed order above the element's nominal one means the differences are not yet in the
    # asymptotic range (or a fixed error dominates): use the nominal order (conservative)
    den = r**min(p, p_nominal) - 1
    q_inf = q3 + (q3 - q2) / den
    gci = 1.25 * np.abs(q3 - q2) / den
    return float(p), q_inf, gci, asym


def convergence_study(geometry, settings, run, progress=None, log=None, levels=LEVELS):
    """Run `run(geometry, settings, progress, log)` (study.run_study) at each level; returns the finest
    result with res["convergence"] added."""
    say = log or (lambda m: None)
    report = progress or (lambda f, m: None)
    results = []
    # cost grows ~ (elements per cell)^4.5: split the progress bar accordingly
    w = np.array([lv**4.5 for lv in levels], float)
    edges = np.concatenate([[0], np.cumsum(w) / w.sum()])
    for k, lv in enumerate(levels):
        last = k == len(levels) - 1
        # the air elements refine with the level too, so every element in the model shrinks by the same ratio
        from .study import air_scale_for_level
        s_k = replace(settings, elements_per_cell=lv, convergence=False, adaptive=False,
                      h_air_mm=settings.h_air_mm * air_scale_for_level(settings, lv),
                      field_maps=settings.field_maps if last else False)
        say(f"Convergence study: {NAMES.get(lv, lv)} mesh ({lv} elements per cell), {k + 1} of {len(levels)}")
        sub = (lambda a, b: (lambda f, m: report(a + (b - a) * f, f"[{NAMES.get(lv, lv)}] {m}")))(edges[k], edges[k + 1])
        results.append(run(geometry, s_k, progress=sub, log=(lambda m, lv=lv: say(f"[{NAMES.get(lv, lv)}] {m}"))))
    fine = results[-1]
    qs = [quantities(r) for r in results]
    h = tuple(1.0 / lv for lv in levels)
    order = int(getattr(settings, "order", 1) or 1)
    rows = {}
    for name in qs[-1]:
        if not all(name in q for q in qs):
            continue
        p, q_inf, gci, asym = richardson(qs[0][name], qs[1][name], qs[2][name], h, 2.0 * order)
        rows[name] = {"p": p, "asymptotic": asym, "extrapolated": q_inf, "gci": gci,
                      "levels": [q[name] for q in qs], "gci_max": float(np.max(gci)), "gci_mean": float(np.mean(gci))}
    unk = [int(r["unknowns"]) for r in results]
    times = [float(r["elapsed_s"]) for r in results]
    fine["convergence"] = {"levels": list(levels), "names": [NAMES.get(lv, str(lv)) for lv in levels],
                           "unknowns": unk, "seconds": times, "quantities": rows}
    for name, r in rows.items():
        say(f"Convergence {name}: observed order {r['p']:.2f}{'' if r['asymptotic'] else ' (not asymptotic; nominal order used)'}, "
            f"fine-mesh error band up to {r['gci_max']:.3g} (mean {r['gci_mean']:.3g})")
    return fine
