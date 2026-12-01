"""Outputs of a study (see study.py): figures, Excel workbook, Touchstone, JSON.

A partial object (one that does not span the guide opening) has no eps_eff and no RCS:
res["eps1"] and res["rcs"] are None, RCS.png is not written and the JSON holds nulls.
A stack of several parts has no single eps_eff either (res["eps1"] None); its layers
(res["layers"], each homogenized on its own) carry eps and mu instead.
"""
import json
import os

import numpy as np

from .rcs import dbsm
from .waveguide import write_touchstone


def write_outputs(res, out_dir, label, shape_name="", extras=True, title=None):
    """results.png, RCS.png, results.xlsx (+ <label>.s2p, results.json when extras). Returns paths.

    `label` names files; `title` (default: label) is the human-readable run name.
    """
    os.makedirs(out_dir, exist_ok=True)
    title = title or label
    paths = {"results.png": os.path.join(out_dir, "results.png"),
             "results.xlsx": os.path.join(out_dir, "results.xlsx")}
    plot_results(paths["results.png"], res, title)
    if res["rcs"] is not None:
        paths["RCS.png"] = os.path.join(out_dir, "RCS.png")
        plot_rcs(paths["RCS.png"], res, title)
    elif os.path.isfile(os.path.join(out_dir, "RCS.png")):
        os.remove(os.path.join(out_dir, "RCS.png"))           # stale figure from an earlier run here
    write_workbook(paths["results.xlsx"], res, shape_name)
    if extras:
        s = res["settings"]
        comment = (f"{shape_name}, {describe(res)}, {materials_text(res)}\n"
                   f"waveguide {s.a_mm} x {s.b_mm} mm, reference planes at the sample faces")
        if _one(res):
            paths[f"{label}.s1p"] = os.path.join(out_dir, f"{label}.s1p")
            write_touchstone_s1p(paths[f"{label}.s1p"], res["freqs"], res["S"][:, 0, 0],
                                 comment + "\none-port: metal short right behind the sample")
        else:
            paths[f"{label}.s2p"] = os.path.join(out_dir, f"{label}.s2p")
            write_touchstone(paths[f"{label}.s2p"], res["freqs"], res["S"], comment=comment)
        paths["results.json"] = os.path.join(out_dir, "results.json")
        with open(paths["results.json"], "w") as fh:
            json.dump(to_json(res, title, shape_name), fh)
        if res.get("fields"):
            paths["fields.json"] = os.path.join(out_dir, "fields.json")
            with open(paths["fields.json"], "w") as fh:
                json.dump(fields_json(res["fields"]), fh, allow_nan=False)
            vol = res["fields"].get("volume")
            if vol:                                   # 3-D views (fields3d.py): one binary file + its index
                from .fields3d import pack
                raw, index = pack(vol["blobs"])
                paths["fields3d.bin"] = os.path.join(out_dir, "fields3d.bin")
                with open(paths["fields3d.bin"], "wb") as fh:
                    fh.write(raw)
                paths["fields3d.json"] = os.path.join(out_dir, "fields3d.json")
                with open(paths["fields3d.json"], "w") as fh:
                    json.dump({**vol["meta"], "index": index, "bytes": len(raw)}, fh)
        paths["smith.png"] = os.path.join(out_dir, "smith.png")
        plot_smith(paths["smith.png"], res, title)
    return paths


def _r(a, digits=4):
    """Nested lists of a float array with NaN as None, rounded to `digits` significant digits."""
    a = np.asarray(a, float)
    out = np.where(np.isfinite(a), a, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mag = np.where(out != 0, np.floor(np.log10(np.abs(out))), 0)
    out = np.round(out / 10**mag, digits - 1) * 10**mag
    lst = out.tolist()

    def nanify(x, m):
        if isinstance(x, list):
            return [nanify(a, b) for a, b in zip(x, m)]
        return x if m else None
    return nanify(lst, np.isfinite(a).tolist())


def fields_json(fl):
    """The field maps (fields.py) as JSON: planes, sample extent, and per frequency the absorbed
    power by part / material and |E|, q maps (q in W/m^3 per W incident)."""
    return {"planes": fl["planes"], "z_sample_mm": fl["z_sample_mm"], "a_mm": fl["a_mm"], "b_mm": fl["b_mm"],
            "parts": fl["parts"],
            "at": [{"f_ghz": at["f_ghz"], "peak": at["peak"], "absorbed": at["absorbed"], "A_sparams": at["A_sparams"],
                    "electric": at["electric"], "magnetic": at["magnetic"], "groups": at["groups"],
                    "maps": {k: {"E": _r(m["E"]), "q": _r(m["q"])} for k, m in at["maps"].items()}}
                   for at in fl["at"]]}


def _one(res):
    return res.get("ports", 2) == 1


def write_touchstone_s1p(path, freqs, s11, comment=""):
    """One-port Touchstone v1 (.s1p): Hz, real/imag; TE10-modal (waveguide.MODAL_NOTE)."""
    from .waveguide import MODAL_NOTE
    with open(path, "w") as fh:
        for line in (comment + "\n" + MODAL_NOTE).strip().splitlines():
            fh.write(f"! {line}\n")
        fh.write("# HZ S RI R 50\n")
        for f, v in zip(freqs, s11):
            fh.write(f"{f:.6e} {v.real:+.9e} {v.imag:+.9e}\n")


def _c(z):
    if z is None:
        return None
    z = np.asarray(z)
    return {"re": np.real(z).tolist(), "im": np.imag(z).tolist()}


def _cn(z):
    """_c with NaN / inf as None (valid JSON)."""
    if z is None:
        return None
    z = np.asarray(z, complex)
    ok = np.isfinite(z)
    return {"re": [float(v) if k else None for v, k in zip(z.real, ok)], "im": [float(v) if k else None for v, k in zip(z.imag, ok)]}


def _cx(z):
    z = complex(z)
    return f"{z.real:g}{z.imag:+g}j"


def materials_text(res):
    """'eps_solid = (2.7-0.03j)', or 'PLA eps 2.7-0.03j; ferrite eps 8-0.5j mu 2-1j' for several."""
    mats = [m for m in res.get("materials", []) if m["name"] != "Air"]
    if not mats:
        return f"eps_solid = {res['settings'].eps_solid}"
    out = []
    for m in mats:
        e, u = complex(*m["eps"]), complex(*m["mu"])
        txt = f"{m['name']} eps {_cx(e)}" + (f" mu {_cx(u)}" if u != 1 else "")
        if m.get("model"):
            from .dispersion import describe as ddesc
            txt += " (dispersive: " + "; ".join(f"{k} {ddesc(v)}" for k, v in m["model"].items() if v) + ")"
        out.append(txt)
    return "; ".join(out)


def describe(res):
    """'2 cells, 4.931 mm thick', 'object 10.000 x 8.000 x 3.000 mm, centred' or 'stack of 3 parts, 7.000 mm'."""
    s = res["settings"]
    parts = res.get("parts") or []
    if len(parts) > 1:
        return f"stack of {len(parts)} parts, {res['thickness_m'] * 1e3:.3f} mm"
    p = parts[0] if parts else {"placement": res.get("placement", "periodic"), "fit": s.fit, "cells_thick": s.cells_thick}
    if p["placement"] == "object":
        size = res["layout"]["size"]
        how = "stretched to fill the opening" if p["fit"] == "fill" else "centred"
        return f"object {size[0]:.3f} x {size[1]:.3f} x {size[2]:.3f} mm, {how}"
    return f"{p['cells_thick']} cells, {res['thickness_m'] * 1e3:.3f} mm thick"


def to_json(res, label, shape_name=""):
    """JSON-ready dict with every curve the app plots."""
    s, t, r = res["settings"], res["table"], res["rcs"]
    hs = res.get("hs")
    out = {
        "label": label, "shape": shape_name, "settings": s.to_dict(),
        "freq_ghz": (res["freqs"] / 1e9).tolist(),
        "ports": res.get("ports", 2),
        "S11": _c(res["S"][:, 0, 0]),
        "S21": None if _one(res) else _c(res["S"][:, 1, 0]),
        "S12": None if _one(res) else _c(res["S"][:, 0, 1]),
        "S22": None if _one(res) else _c(res["S"][:, 1, 1]),
        "R": t.R.tolist(), "T": t["T"].tolist(), "A": t.A.tolist(), "A_eff": t.A_eff.tolist(),
        "RL_dB": (-t.S11_dB).tolist(),
        "SE_T_dB": None if _one(res) else t.SE_T_dB.tolist(), "SE_R_dB": None if _one(res) else t.SE_R_dB.tolist(),
        "SE_A_dB": None if _one(res) else t.SE_A_dB.tolist(),
        "eps1": _c(res["eps1"]), "eps2": _c(res["eps2"]),
        "mu1": _c(res.get("mu1")), "mu2": _c(res.get("mu2")),
        "eps1_nrw": _cn(res.get("eps1_nrw")), "eps1_gap": _cn(res.get("eps1_gap")),
        "hs": None if hs is None else [float(np.real(hs[0])), float(np.real(hs[1]))],
        "filled": res["filled"], "solid_fraction": res["solid_fraction_stl"],
        "cell_mm": (np.asarray(res["cell_m"]) * 1e3).tolist(), "thickness_mm": res["thickness_m"] * 1e3,
        "triangles": res["triangles"], "unknowns": res["unknowns"], "tets": res["tets"],
        "mesher": res.get("mesher", "gmsh"), "elements": res.get("elements", "tets"),
        "walls": res.get("walls"),
        "port2_solved": bool(res.get("port2_solved", False)),      # False in old PML runs: S12, S22 were copies there
        "elapsed_s": res["elapsed_s"],
        "placement": res.get("placement", "periodic"), "watertight": bool(res.get("watertight", True)),
        "notes": list(res.get("notes", [])), "describe": describe(res), "materials_text": materials_text(res),
        "materials": res.get("materials", []), "material_fractions": res.get("material_fractions", []),
        "magnetic": bool(res.get("magnetic", False)),
        "parts": [{**{k: v for k, v in p.items() if k not in ("cell_m", "size_mm", "cover")},
                   "thickness_mm": p["thickness_m"] * 1e3, "z0_mm": p["z0_m"] * 1e3,
                   "cell_mm": (np.asarray(p["cell_m"]) * 1e3).tolist(), "size_mm": [float(v) for v in p["size_mm"]],
                   "cover": [float(v) for v in p["cover"]]} for p in res.get("parts", [])],
        "layers": None if res.get("layers") is None else
        [{"name": L["name"], "thickness_mm": L["thickness_m"] * 1e3, "eps": _c(L["eps"]), "mu": _c(L["mu"])}
         for L in res["layers"]],
        "rcs": None, "check": None,
        "sweep": res.get("sweep"), "port_modes": res.get("port_modes"), "gap_mm": res.get("gap_mm"),
        "resolution": res.get("resolution"),
        "validity": _validity_json(res.get("validity")),
        "kk": None if res.get("kk") is None else {
            "eps_r_kk": res["kk"]["eps_r_kk"].tolist(), "rms_rel_kk": res["kk"]["rms_rel_kk"],
            "max_rel_kk": res["kk"]["max_rel_kk"], "causal_fit": res["kk"]["causal_fit"],
            "causal_rms_rel": res["kk"]["causal_rms_rel"], "causal_describe": res["kk"]["causal_describe"],
            "verdict": res["kk"]["verdict"], "sigma": res["kk"]["sigma"]},
        "fields_summary": None if not res.get("fields") else [
            {"f_ghz": at["f_ghz"], "peak": at["peak"], "absorbed": at["absorbed"], "A_sparams": at["A_sparams"],
             "groups": at["groups"]} for at in res["fields"]["at"]],
        "convergence": _convergence_json(res.get("convergence")),
        "adaptive": res.get("adaptive"),
        "uncertainty": _uncertainty_json(res.get("uncertainty")),
        "compute": res.get("compute"),
        "out_of_core": res.get("out_of_core") or None,
        "sv_per_m": res.get("sv_per_m"),
        "eps_solid": None if res.get("eps_solid") is None else [res["eps_solid"].real, res["eps_solid"].imag],
        "dispersive": any(m.get("model") for m in res.get("materials", [])),
    }
    for p in out["parts"]:
        p.pop("thickness_m", None)
        p.pop("z0_m", None)
    lay = res.get("layout")
    if lay:
        out["layout"] = {"size_mm": [float(v) for v in lay["size"]], "cover": [float(v) for v in lay["cover"]],
                         "fills": bool(lay["fills"]), "h_mm": float(lay["h"])}
    if r is not None:
        out["rcs"] = {"bare_dBsm": dbsm(r["bare"]).tolist(), "coated_dBsm": dbsm(r["coated"]).tolist(),
                      "reduction_dB": r["reduction_db"].tolist(), "gamma": _c(r["gamma"]),
                      "angles": r["angles"].tolist(),
                      "patterns": {f"{fg:g}": {k: dbsm(v).tolist() for k, v in p.items()}
                                   for fg, p in r["patterns"].items()}}
    if res["check"] is not None:
        c = res["check"]
        out["check"] = {"freq_ghz": (np.asarray(c["freqs"]) / 1e9).tolist(),
                        "gamma_fem": _c(c["gamma_fem"]), "gamma_model": _c(c["gamma_model"]),
                        "bounce_deg": c["bounce_deg"].tolist()}
    return out


def _uncertainty_json(u):
    """Mesh error bars (study._uncertainty): scalars as they are, per-frequency arrays as lists (None where not finite)."""
    if u is None:
        return None
    def finite(x):
        return [finite(v) for v in x] if isinstance(x, list) else (float(x) if np.isfinite(x) else None)
    return {k: finite(v.tolist()) if isinstance(v, np.ndarray) else v for k, v in u.items()}


def uncertainty_text(u, eps=None, mu=None):
    """'S11 +-0.0015, S21 +-0.0009, ...; eps_eff +-0.034 (0.55 %), ... at most over the band' of study._uncertainty."""
    txt = ", ".join(f"{k} +-{u[k]:.2g}" for k in ("S11", "S21", "S12", "S22") if u.get(k) is not None)
    ext = []
    for name, key, val in (("eps_eff", "eps1", eps), ("mu_eff", "mu1", mu)):
        b = u.get(key)
        if b is None or val is None or not np.isfinite(np.asarray(b, float)).any():
            continue
        b = np.asarray(b, float)
        k = int(np.nanargmax(b))
        ext.append(f"{name} +-{b[k]:.2g} ({b[k] / max(abs(val[k]), 1e-12):.2%})")
    return txt + (f"; {', '.join(ext)} at most over the band" if ext else "")


def _validity_json(v):
    if v is None:
        return None
    out = {"verdict": v["verdict"], "summary": v["summary"], "reasons": v["reasons"],
           "level": np.asarray(v["level"]).astype(int).tolist(), "kp_z": v["kp_z"].tolist(), "kp_t": v["kp_t"].tolist()}
    for k in ("asym", "d_over_lg"):
        if k in v:
            out[k] = np.asarray(v[k], float).tolist()
    if "mu_app" in v:
        out["mu_app"] = _c(v["mu_app"])
    return out


def _convergence_json(c):
    if c is None:
        return None
    return {"levels": c["levels"], "names": c["names"], "unknowns": c["unknowns"], "seconds": c["seconds"],
            "quantities": {k: {"p": q["p"], "asymptotic": q["asymptotic"], "gci_max": q["gci_max"], "gci_mean": q["gci_mean"],
                               "gci": np.asarray(q["gci"]).tolist(), "extrapolated": np.asarray(q["extrapolated"]).tolist(),
                               "levels": [np.asarray(v).tolist() for v in q["levels"]]}
                           for k, q in c["quantities"].items()}}


# ---------------------------------------------------------------- figures --

def _smith_grid(ax):
    """Classic Smith grid: the unit circle, constant-resistance circles and constant-reactance arcs."""
    th = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(th), np.sin(th), color="#94A3B8", lw=1)
    for r in (0.2, 0.5, 1, 2, 5):                    # constant-resistance circles
        c, rad = r / (1 + r), 1 / (1 + r)
        ax.plot(c + rad * np.cos(th), rad * np.sin(th), color="#E2E8F0", lw=0.8)
    for x in (0.2, 0.5, 1, 2, 5):                    # constant-reactance arcs, clipped to the unit circle
        for sgn in (1, -1):
            z = 1j * sgn * x + np.linspace(0, 60, 600)
            g = (z - 1) / (z + 1)
            ax.plot(g.real, g.imag, color="#E2E8F0", lw=0.8)
    ax.axhline(0, color="#E2E8F0", lw=0.8)
    ax.set_aspect("equal")
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.axis("off")


def plot_smith(path, res, label):
    """Smith charts of the reflectance S11 (and S22) and, for a two-port run, the transmittance S21, and the
    normalized input impedance Z_in / Z0 = (1 + S11) / (1 - S11)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f = res["freqs"] / 1e9
    S = res["S"]
    two = not _one(res)
    fig, axes = plt.subplots(1, 3 if two else 2, figsize=(18.5 if two else 12.5, 5.6))
    ax, bx = axes[0], axes[-1]
    _smith_grid(ax)
    ax.plot(S[:, 0, 0].real, S[:, 0, 0].imag, color="#0D9488", lw=2, label="S11")
    ax.plot(S[0, 0, 0].real, S[0, 0, 0].imag, "o", color="#0D9488", ms=5)
    if two:
        ax.plot(S[:, 1, 1].real, S[:, 1, 1].imag, color="#7C3AED", lw=1.4, ls="--", label="S22")
    ax.legend(loc="upper left", frameon=False)
    ax.set_title(f"Reflectance S11 on the Smith chart (dot = {f[0]:.2f} GHz)")
    if two:
        tx = axes[1]
        _smith_grid(tx)                              # distance from the centre = |S21|, angle = phase of S21
        tx.plot(S[:, 1, 0].real, S[:, 1, 0].imag, color="#2563EB", lw=2, label="S21")
        tx.plot(S[0, 1, 0].real, S[0, 1, 0].imag, "o", color="#2563EB", ms=5)
        tx.legend(loc="upper left", frameon=False)
        tx.set_title(f"Transmittance S21 on the Smith chart (dot = {f[0]:.2f} GHz)")
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (1 + S[:, 0, 0]) / (1 - S[:, 0, 0])
    bx.plot(f, z.real, color="#0D9488", lw=2, label="Re Z_in / Z0")
    bx.plot(f, z.imag, color="#D97706", lw=2, label="Im Z_in / Z0")
    bx.axhline(1, color="#94A3B8", lw=0.8, ls=":")
    bx.axhline(0, color="#94A3B8", lw=0.8)
    bx.set_xlabel("Frequency (GHz)")
    bx.set_ylabel("Normalized input impedance")
    bx.set_title("Matched when Z_in / Z0 = 1 + j0" + (" (metal-backed)" if not two else ""))
    bx.legend(frameon=False)
    bx.grid(alpha=0.3)
    fig.suptitle(label)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)




def plot_results(path, res, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s, Sd, eps1, eps2, hs = res["settings"], res["S"], res["eps1"], res["eps2"], res.get("hs")
    f = res["freqs"] / 1e9
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    if _one(res):
        _plot_one_port(fig, axes, path, res, label, f)
        return
    ax = axes[0, 0]
    ax.plot(f, 20 * np.log10(np.abs(Sd[:, 0, 0])), "o-", ms=4, label="S11")
    ax.plot(f, 20 * np.log10(np.abs(Sd[:, 1, 1])), "x--", ms=5, label="S22")
    ax.plot(f, 20 * np.log10(np.abs(Sd[:, 1, 0])), "s-", ms=4, label="S21")
    ax.set(xlabel="Frequency (GHz)", ylabel="dB", title="Magnitude")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(f, np.degrees(np.angle(Sd[:, 0, 0])), "o-", ms=4, label="S11")
    ax.plot(f, np.degrees(np.angle(Sd[:, 1, 1])), "x--", ms=5, label="S22")
    ax.plot(f, np.degrees(np.angle(Sd[:, 1, 0])), "s-", ms=4, label="S21")
    ax.set(xlabel="Frequency (GHz)", ylabel="deg", title="Phase (reference planes at sample faces)")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    R, T = np.abs(Sd[:, 0, 0])**2, np.abs(Sd[:, 1, 0])**2
    ax.plot(f, R, "o-", ms=4, label="R = |S11|²")
    ax.plot(f, T, "s-", ms=4, label="T = |S21|²")
    ax.plot(f, 1 - R - T, "^-", ms=4, label="A = 1 - R - T")
    ax.set(xlabel="Frequency (GHz)", ylabel="power fraction", title="Reflection / transmission / absorption")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    title = f"{label}: {describe(res)}, guide {s.a_mm} x {s.b_mm} mm\n{materials_text(res)}"
    layers = res.get("layers")
    if eps1 is None and layers:                               # stack: one curve per layer
        ax2 = ax.twinx()
        for k, L in enumerate([L for L in layers if L["name"] != "air spacer"]):
            ax.plot(f, np.real(L["eps"]), "o-", ms=3, color=f"C{k}", label=f"eps' {L['name']}")
            if np.any(np.asarray(L["mu"]) != 1):
                ax2.plot(f, np.real(L["mu"]), "^--", ms=3, color=f"C{k}", label=f"mu' {L['name']}")
        ax.set(xlabel="Frequency (GHz)", ylabel="eps' (solid lines)", title="Effective parameters of each layer (NRW)")
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.45 * (hi - lo))                   # room for the legends above the curves
        ax.legend(fontsize=8, loc="upper left")
        if ax2.lines:
            ax2.set_ylabel("mu' (dashed)")
            lo, hi = ax2.get_ylim()
            if hi - lo < 0.2:                                     # don't magnify extraction noise
                mid = (hi + lo) / 2
                lo, hi = mid - 0.1, mid + 0.1
            ax2.set_ylim(lo, hi + 0.45 * (hi - lo))
            ax2.legend(fontsize=8, loc="upper right")
        else:
            ax2.remove()
        _finish(fig, axes, path, title)
        return
    if eps1 is None:
        t = res["table"]
        ax.plot(f, t.SE_T_dB, "o-", ms=4, label="SE total = -20 log|S21|")
        ax.plot(f, t.SE_R_dB, "s-", ms=4, label="SE reflection")
        ax.plot(f, t.SE_A_dB, "^-", ms=4, label="SE absorption")
        ax.set(xlabel="Frequency (GHz)", ylabel="dB", title="Shielding effectiveness (no eps_eff: object does not fill the guide)")
        ax.legend(fontsize=8)
        _finish(fig, axes, path, title)
        return
    ax.plot(f, eps1.real, "o-", ms=4, label="eps' (NRW, port 1)")
    ax.plot(f, eps2.real, "x--", ms=5, label="eps' (NRW, port 2)")
    if hs is not None:
        ax.axhspan(np.real(hs[0]), np.real(hs[1]), color="C2", alpha=0.15,
                   label=f"Hashin-Shtrikman bounds {np.real(hs[0]):.3f}-{np.real(hs[1]):.3f}")
        solid = res.get("materials", [])[1:2]                   # Hashin-Shtrikman: one material in air
        e_s = complex(*solid[0]["eps"]) if solid else s.eps_solid
        eps_mean = res["filled"] * e_s + (1 - res["filled"])
        ax.axhline(np.real(eps_mean), color="gray", ls=":", label=f"arithmetic mean {np.real(eps_mean):.3f}")
    mu1 = res.get("mu1")
    if mu1 is not None:
        ax.plot(f, np.real(mu1), "s-", ms=4, color="C4", label="mu' (NRW, port 1)")
    ax2 = ax.twinx()
    ax2.plot(f, -eps1.imag, "^-", color="C3", ms=4, label="eps'' (NRW, port 1)")
    if mu1 is not None:
        ax2.plot(f, -np.imag(mu1), "v--", color="C5", ms=4, label="mu'' (NRW, port 1)")
    ax2.set_ylabel("loss: eps''" + (", mu''" if mu1 is not None else ""), color="C3")
    which = "lattice" if res.get("placement", "periodic") == "periodic" else "sample"
    ax.set(xlabel="Frequency (GHz)", ylabel="eps'" + (", mu'" if mu1 is not None else ""),
           title=f"Effective {'permittivity and permeability' if mu1 is not None else 'permittivity'} of the {which}")
    ax.legend(fontsize=8, loc="upper left")
    ax2.legend(fontsize=8, loc="upper right")
    _finish(fig, axes, path, title)


def _plot_one_port(fig, axes, path, res, label, f):
    """Metal-backed one-port: S11, its phase, R and A, and eps_eff (short-circuited line) or return loss."""
    s, s11, eps1, hs = res["settings"], res["S"][:, 0, 0], res["eps1"], res.get("hs")
    rl = -20 * np.log10(np.abs(s11))
    ax = axes[0, 0]
    ax.plot(f, -rl, "o-", ms=4, label="S11 (sample on metal)")
    ax.set(xlabel="Frequency (GHz)", ylabel="dB", title="Reflection |S11| (one port, metal short behind the sample)")
    ax.legend(fontsize=8)
    ax = axes[0, 1]
    ax.plot(f, np.degrees(np.angle(s11)), "o-", ms=4, label="S11")
    ax.set(xlabel="Frequency (GHz)", ylabel="deg", title="Phase (reference plane at the sample's front face)")
    ax.legend(fontsize=8)
    ax = axes[1, 0]
    R = np.abs(s11)**2
    ax.plot(f, R, "o-", ms=4, label="R = |S11|²")
    ax.plot(f, 1 - R, "^-", ms=4, label="A = 1 - R (no transmission)")
    ax.set(xlabel="Frequency (GHz)", ylabel="power fraction", title="Reflection / absorption", ylim=(0, 1.02))
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    if eps1 is not None:
        ax.plot(f, np.real(eps1), "o-", ms=4, label="eps' (one-port, mu = 1)")
        if hs is not None:
            ax.axhspan(np.real(hs[0]), np.real(hs[1]), color="C2", alpha=0.15,
                       label=f"Hashin-Shtrikman bounds {np.real(hs[0]):.3f}-{np.real(hs[1]):.3f}")
        ax2 = ax.twinx()
        ax2.plot(f, -np.imag(eps1), "^-", color="C3", ms=4, label="eps''")
        ax2.set_ylabel("loss: eps''", color="C3")
        ax2.legend(fontsize=8, loc="upper right")
        ax.set(xlabel="Frequency (GHz)", ylabel="eps'", title="Effective permittivity (short-circuited line method)")
    else:
        ax.plot(f, rl, "o-", ms=4, color="C3", label="return loss = -20 log|S11|")
        ax.set(xlabel="Frequency (GHz)", ylabel="dB", title="Return loss (no eps_eff for this sample)")
    ax.legend(fontsize=8, loc="upper left")
    _finish(fig, axes, path, f"{label}: {describe(res)}, guide {s.a_mm} x {s.b_mm} mm, one-port (metal-backed)\n"
                             f"{materials_text(res)}")


def _finish(fig, axes, path, title):
    import matplotlib.pyplot as plt
    for ax in axes.ravel():
        ax.grid(alpha=0.3)
    fig.suptitle(title, fontsize=10.5)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_rcs(path, res, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s, r, check = res["settings"], res["rcs"], res["check"]
    stack = len(res.get("parts") or []) > 1
    model = "layer stack (each layer homogenized)" if stack else "homogeneous eps_eff"
    f = res["freqs"] / 1e9
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    ax = axes[0, 0]
    ax.plot(f, dbsm(r["bare"]), "k-", lw=1.5, label="bare metal plate")
    ax.plot(f, dbsm(r["coated"]), "o-", ms=4, color="C0", label="metal plate + sample")
    ax.set(xlabel="Frequency (GHz)", ylabel="RCS (dBsm)", title="Monostatic RCS, normal incidence")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(f, r["reduction_db"], "o-", ms=4, color="C3", label="normal incidence (used for the RCS)")
    if check is not None:
        th, fc = check["bounce_deg"], np.asarray(check["freqs"]) / 1e9
        ax.plot(fc, 20 * np.log10(np.abs(check["gamma_fem"])), "ko:", ms=4, lw=1.5,
                label=f"check, full-wave sample on metal (waveguide = TE at {th[0]:.0f}°→{th[-1]:.0f}°)")
        ax.plot(fc, 20 * np.log10(np.abs(check["gamma_model"])), "--", color="gray", lw=1,
                label=f"check, {model}, same waveguide setup")
    ax.axhline(0, color="k", lw=0.8)
    ax.set(xlabel="Frequency (GHz)", ylabel="dB", title="RCS reduction = 20 log10 |Γ|   (check: dotted vs dashed)")
    ax.legend(fontsize=8)

    ang = r["angles"]
    pats = r["patterns"]
    keys = list(pats)
    for k, fg in enumerate(keys):
        p = pats[fg]
        axes[1, 0].plot(ang, dbsm(p["te"]), color=f"C{k}", lw=1.2, label=f"coated, {fg:g} GHz (TE)")
        if k == len(keys) // 2:
            axes[1, 0].plot(ang, dbsm(p["bare"]), "k--", lw=0.9, label=f"bare, {fg:g} GHz")
        axes[1, 1].plot(ang, dbsm(p["te"]) - dbsm(p["bare"]), color=f"C{k}", lw=1.4, label=f"TE, {fg:g} GHz")
        axes[1, 1].plot(ang, dbsm(p["tm"]) - dbsm(p["bare"]), color=f"C{k}", ls="--", lw=1.2, label=f"TM, {fg:g} GHz")
    peak = max(dbsm(p["bare"]).max() for p in pats.values())
    axes[1, 0].set(xlabel="angle from normal (deg)", ylabel="RCS (dBsm)", ylim=(peak - 50, peak + 3),
                   title="Monostatic RCS vs angle")
    axes[1, 1].set(xlabel="angle from normal (deg)", ylabel="dB", title="RCS reduction vs angle")
    axes[1, 1].axhline(0, color="k", lw=0.8)
    for ax in axes[1]:
        ax.legend(fontsize=7.5)
    for ax in axes.ravel():
        ax.grid(alpha=0.3)
    fig.suptitle(f"{label}: {s.panel_mm[0]:.0f} x {s.panel_mm[1]:.0f} mm metal plate coated with "
                 f"{res['thickness_m'] * 1e3:.2f} mm of the sample (physical optics)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# --------------------------------------------------------------- workbook --

def write_workbook(path, res, shape_name=""):
    import pandas as pd

    s, t, r, check = res["settings"], res["table"], res["rcs"], res["check"]
    fg = res["freqs"] / 1e9
    pf = pd.DataFrame({"freq_GHz": fg})
    one = _one(res)
    for name in ("S11",) if one else ("S11", "S21", "S12", "S22"):
        pf[f"{name}_dB"] = t[f"{name}_dB"]
        pf[f"{name}_phase_deg"] = t[f"{name}_phase_deg"]
        pf[f"|{name}|"] = t[f"{name}_mag"]
    for col in ("RL_dB", "R", "A") if one else ("R", "T", "A", "A_eff", "R_port2", "A_port2", "SE_T_dB", "SE_R_dB", "SE_A_dB"):
        pf[col] = t[col]
    with np.errstate(divide="ignore", invalid="ignore"):
        zin = (1 + res["S"][:, 0, 0]) / (1 - res["S"][:, 0, 0])
    pf["Re Z_in/Z0"] = zin.real
    pf["Im Z_in/Z0"] = zin.imag
    if one and res["eps1"] is not None:
        pf["eps_eff_real (one-port, mu = 1)"] = np.real(res["eps1"])
        pf["eps_eff_loss (one-port, mu = 1)"] = -np.imag(res["eps1"])
    elif res["eps1"] is not None:
        pf["eps_eff_real_port1"] = res["eps1"].real
        pf["eps_eff_loss_port1"] = -res["eps1"].imag
        pf["eps_eff_real_port2"] = res["eps2"].real
        pf["eps_eff_loss_port2"] = -res["eps2"].imag
        if res.get("mu1") is not None:
            pf["mu_eff_real_port1"] = np.real(res["mu1"])
            pf["mu_eff_loss_port1"] = -np.imag(res["mu1"])
            pf["mu_eff_real_port2"] = np.real(res["mu2"])
            pf["mu_eff_loss_port2"] = -np.imag(res["mu2"])
    v = res.get("validity")
    if v is not None:
        pf["validity (0 ok, 1 caution, 2 invalid)"] = v["level"]
        pf["k p along z (rad)"] = v["kp_z"]
        if "mu_app" in v:
            pf["|mu_app - 1| (unconstrained NRW)"] = np.abs(v["mu_app"] - 1)
    if res.get("kk") is not None:
        pf["eps' predicted by Kramers-Kronig"] = res["kk"]["eps_r_kk"]
    conv = res.get("convergence")
    if conv is not None:
        for k, q in conv["quantities"].items():
            pf[f"{k} extrapolated (h->0)"] = q["extrapolated"]
            pf[f"{k} error band (GCI)"] = q["gci"]
    if r is not None:
        pf["RCS_bare_dBsm"] = dbsm(r["bare"])
        pf["RCS_coated_dBsm"] = dbsm(r["coated"])
        pf["RCS_reduction_dB"] = r["reduction_db"]
        pf["|Gamma| metal-backed (free space)"] = np.abs(r["gamma"])
        pf["absorbed on metal backing (1-|Gamma|^2)"] = 1 - np.abs(r["gamma"])**2
    layers = None
    if res["eps1"] is None and res.get("layers"):
        layers = pd.DataFrame({"freq_GHz": fg})
        for k, L in enumerate(res["layers"]):
            if L["name"] == "air spacer":
                continue
            tag = f"L{k + 1} {L['name']}"
            layers[f"{tag} eps'"] = np.real(L["eps"])
            layers[f"{tag} eps''"] = -np.imag(L["eps"])
            if np.any(np.asarray(L["mu"]) != 1):
                layers[f"{tag} mu'"] = np.real(L["mu"])
                layers[f"{tag} mu''"] = -np.imag(L["mu"])
    chk = None
    if check is not None:
        chk = pd.DataFrame({"freq_GHz": np.asarray(check["freqs"]) / 1e9,
                            "equivalent TE angle (deg)": check["bounce_deg"],
                            "|Gamma| sample on metal, waveguide FEM": np.abs(check["gamma_fem"]),
                            "|Gamma| homogenized model, waveguide": np.abs(check["gamma_model"]),
                            "|dGamma| (complex)": np.abs(check["gamma_fem"] - check["gamma_model"])})

    ang = None
    if r is not None:
        ang = pd.DataFrame({"angle_deg": r["angles"]})
        for f, p in r["patterns"].items():
            ang[f"bare_{f:g}GHz_dBsm"] = dbsm(p["bare"])
            ang[f"coated_TE_{f:g}GHz_dBsm"] = dbsm(p["te"])
            ang[f"coated_TM_{f:g}GHz_dBsm"] = dbsm(p["tm"])
            ang[f"reduction_TE_{f:g}GHz_dB"] = dbsm(p["te"]) - dbsm(p["bare"])
            ang[f"reduction_TM_{f:g}GHz_dB"] = dbsm(p["tm"]) - dbsm(p["bare"])

    cell = np.asarray(res["cell_m"]) * 1e3
    parts = res.get("parts") or []
    obj = res.get("placement", "periodic") == "object"
    rows = [("shape", shape_name), ("sample", describe(res)), ("materials", materials_text(res))]
    if len(parts) > 1:
        for k, p in enumerate(parts):
            bodies = ", ".join(b["material"] for b in p["bodies"])
            rows.append((f"part {k + 1}: {p['name']}",
                         f"{p['placement']}{' x' + str(p['cells_thick']) if p['placement'] == 'periodic' else ''}, "
                         f"{p['thickness_m'] * 1e3:.3f} mm at z = {p['z0_m'] * 1e3:.3f} mm, bodies: {bodies}, fill: {p['fill']}"))
    else:
        rows += [("placement", "whole object" if obj else "periodic unit cell, tiled"),
                 ("shape size (mm)" if obj else "unit cell (mm)", " x ".join(f"{c:.3f}" for c in cell)),
                 ("solid fraction (of its bounding box)", f"{res['solid_fraction_stl']:.4f}")]
        if parts and len(parts[0]["bodies"]) > 1:
            rows.append(("bodies", ", ".join(b["material"] for b in parts[0]["bodies"]) + f"; fill: {parts[0]['fill']}"))
    for fr in res.get("material_fractions", []):
        rows.append((f"volume fraction of the sample: {fr['name']}", f"{fr['fraction']:.4f}"))
    rows += [
        ("watertight surfaces", "yes" if res.get("watertight", True) else "no (3-axis majority-vote voxelization)"),
        ("waveguide", f"{s.a_mm} x {s.b_mm} mm, {s.f_min_ghz}-{s.f_max_ghz} GHz"),
        ("solver", "built-in FEM, "
                   f"Nedelec order {getattr(s, 'order', 1)}, {s.port_modes} port modes"),
        ("mesh", (f"{res['mesher_name']}: " if res.get("mesher", "gmsh") != "gmsh" else "")
         + (f"{res['tets']} {res.get('elements', 'tets')}, {res['unknowns']} unknowns, element size {res['layout']['h']:.3f} mm"
            if res.get("layout") and res.get("mesher", "gmsh") == "gmsh"
            else f"{res['tets']} {res.get('elements', 'tets')}, {res['unknowns']} unknowns, {s.elements_per_cell:g} elements per cell")),
        *([("mesh fitted to this PC", s.mesh_note.removeprefix("Fit to this PC: "))] if getattr(s, "mesh_note", "") else []),
        ("ports", "one port, metal short right behind the sample" if one else "two ports (transmission line)"),
        ("metal walls", "perfect conductor (lossless)" if not res.get("walls") else
         f"{res['walls']['name']}, sigma {res['walls']['sigma']:.3g} S/m"
         + (f", roughness {res['walls']['rough_um']:g} um" if res['walls']['rough_um'] else "")
         + f", R_s {res['walls']['rs_mohm']:.1f} mOhm at {res['walls']['f_ghz']:.2f} GHz (between the sample faces"
         + (" and on the short" if one else "") + f"; empty holder {res['walls']['empty_loss_db']:.4f} dB)"),
        ("mean R / T / A", f"{pf.R.mean():.4f} / {0.0 if one else pf['T'].mean():.4f} / {pf.A.mean():.4f}"),
    ]
    if one:
        rows.append(("best return loss", f"{pf.RL_dB.max():.2f} dB at {fg[int(pf.RL_dB.values.argmax())]:.2f} GHz"))
        if res["eps1"] is not None:
            e = res["eps1"]
            rows.append(("mean eps_eff (one-port, mu = 1)", f"{np.nanmean(e.real):.4f} - j{-np.nanmean(e.imag):.4f}"))
    elif res["eps1"] is not None:
        rows.append(("mean eps_eff (NRW)", f"{pf.eps_eff_real_port1.mean():.4f} - j{pf.eps_eff_loss_port1.mean():.4f}"))
        if res.get("mu1") is not None:
            rows.append(("mean mu_eff (NRW)", f"{pf.mu_eff_real_port1.mean():.4f} - j{pf.mu_eff_loss_port1.mean():.4f}"))
        if res.get("hs") is not None:
            rows.append(("Hashin-Shtrikman bounds (bulk)", f"{np.real(res['hs'][0]):.3f} .. {np.real(res['hs'][1]):.3f}"))
    elif res.get("layers"):
        for L in res["layers"]:
            if L["name"] != "air spacer":
                e, u = np.mean(L["eps"]), np.mean(L["mu"])
                rows.append((f"layer {L['name']}: mean eps_eff / mu_eff", f"{_cx(e)} / {_cx(u)}"))
    if r is not None:
        red = pf.RCS_reduction_dB
        rows += [("RCS panel", f"{s.panel_mm[0]:.0f} x {s.panel_mm[1]:.0f} mm metal plate, physical optics"),
                 ("RCS bare plate, normal incidence (dBsm)", f"{pf.RCS_bare_dBsm.min():.2f} .. {pf.RCS_bare_dBsm.max():.2f}"),
                 ("RCS reduction, normal incidence (dB)",
                  f"{red.min():.3f} .. {red.max():.3f} (max at {pf.freq_GHz[red.idxmin()]:.2f} GHz)")]
    if res.get("sweep"):
        sw = res["sweep"]
        rows.append(("fast frequency sweep", f"{sw['solves']} FEM solves for {sw['points']} frequencies (AAA rational "
                                             f"interpolation), estimated |dS| {sw['error']:.1e}"))
    cp = res.get("compute")
    if cp:
        ev = "; ".join(f"{e['n']:,} unknowns: {e['winner'].upper()}" + (f" ({e['cpu_s']:.2f} s CPU, {e['gpu_s']:.2f} s GPU)" if e.get("gpu_s") else "")
                       for e in cp.get("decisions", []))
        rows.append(("sparse solver hardware", f"requested {cp['requested']}, used {cp['used'].upper()}"
                     + (f" ({cp['gpu']})" if cp.get("gpu") else "") + (f"; {ev}" if ev else "")
                     + (f"; GPU abandoned: {cp['disabled']}" if cp.get("disabled") else "")))
    ad = res.get("adaptive")
    if ad:
        est = ad.get("error_estimate")
        rows.append(("adaptive mesh refinement",
                     f"{'converged' if ad['converged'] else 'not converged'}: {ad['reason']}; {len(ad['passes'])} passes, "
                     f"{ad['tets']:,} elements, last Delta S {'-' if ad['delta_s'] is None else format(ad['delta_s'], '.3g')} (target {ad['target']:g})"
                     + ("" if est is None else f", rough remaining error {est:.2g}")))
    un = res.get("uncertainty")
    if un:
        rows.append(("mesh error bars (discretization only)",
                     uncertainty_text(un, res.get("eps1"), res.get("mu1"))
                     + f"; change over the last two adaptive passes x {un['factor']:g}, per frequency on the sheet "
                       "mesh_error_bars"))
    if v is not None:
        rows.append(("effective-medium validity", v["summary"]))
    if res.get("kk") is not None:
        kk = res["kk"]
        rows.append(("Kramers-Kronig check of eps_eff", f"{kk['verdict']}: eps' from eps'' within {kk['rms_rel_kk']:.2%} rms; "
                                                         f"causal fit {kk['causal_describe']} ({kk['causal_rms_rel']:.2%} rms)"))
    if conv is not None:
        for k, q in conv["quantities"].items():
            rows.append((f"mesh convergence: {k}", f"order {q['p']:.2f}{'' if q['asymptotic'] else ' (nominal)'}, "
                                                    f"fine-mesh error band max {q['gci_max']:.3g}, mean {q['gci_mean']:.3g}"))
    if res.get("fields"):
        for at in res["fields"]["at"]:
            parts_txt = ", ".join(f"{k.split(':', 1)[-1]} {val:.3f}" for k, val in at["groups"].items())
            rows.append((f"absorbed power at {at['f_ghz']:.2f} GHz (fields)", f"{at['absorbed']:.4f} of incident "
                                                                           f"(S-parameters {at['A_sparams']:.4f}); {parts_txt}"))
    rows += [("note", n) for n in res.get("notes", [])]
    rows.append(("run time (s)", f"{res['elapsed_s']:.0f}"))
    if check is not None:
        rows.append(("full-wave check of metal backing: max |dGamma|",
                     f"{np.abs(check['gamma_fem'] - check['gamma_model']).max():.4f}"))
    with pd.ExcelWriter(path) as xl:
        pd.DataFrame(rows, columns=["quantity", "value"]).to_excel(xl, sheet_name="summary", index=False)
        pf.to_excel(xl, sheet_name="per_frequency", index=False)
        if un:
            cols = {"freq_GHz": fg, "S11": un["S11"], "S21": un["S21"], "S12": un["S12"], "S22": un["S22"],
                    "R": un["R"], "T": un["T"], "A": un["A"], "eps_eff_port1": un["eps1"], "eps_eff_port2": un["eps2"],
                    "mu_eff_port1": un["mu1"], "mu_eff_port2": un["mu2"]}
            pd.DataFrame({k: v for k, v in cols.items() if v is not None}).to_excel(xl, sheet_name="mesh_error_bars", index=False)
        if layers is not None:
            layers.to_excel(xl, sheet_name="layers", index=False)
        if ang is not None:
            ang.to_excel(xl, sheet_name="RCS_vs_angle", index=False)
        if chk is not None:
            chk.to_excel(xl, sheet_name="full_wave_check", index=False)
