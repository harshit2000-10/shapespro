"""Material library: built-in presets, measured data sets and the user's own materials.

A material record:
    {"name", "category", "eps": [eps', eps''], "mu": [mu', mu''], "source", "note",
     "basis": how the single value was taken from a curve, "freq_ghz": [lo, hi] of the data,
     "curve": {"f_ghz": [...], "eps_r": [...], "tan_d": [...]} (optional), "user": bool}
Losses are stored as positive numbers (eps = eps' - j eps''), as in the interface.

The solver uses one complex eps and mu per material. From a measured curve the value is
the median over the run's band when the data covers it, otherwise the median of the five
lowest-frequency points (e.g. THz data used at GHz), and `basis` says which.

    python -m shapespro.materials build-msu data/msu_thz     # compile the MSU TeSLa set
"""
import csv
import io
import json
import os
import re
import threading

import numpy as np

from . import paths

LIB_DIR = os.path.join(paths.APP_DIR, "data", "materials")       # shipped, read-only
USER_FILE = os.path.join(paths.USER_DATA_DIR, "materials", "user_materials.json")   # writable
MSU_FILE = os.path.join(LIB_DIR, "msu_thz.json")

BUILTIN = {   # name: (eps', eps'', mu', mu'')  -- typical values; replace with your measured NRW data
    "PLA": (2.7, 0.03, 1.0, 0.0),
    "PETG": (2.85, 0.04, 1.0, 0.0),
    "ABS": (2.6, 0.02, 1.0, 0.0),
    "Carbon-loaded PLA (typical)": (8.0, 4.0, 1.0, 0.0),
    "Epoxy resin (typical)": (3.5, 0.1, 1.0, 0.0),
    "Alumina": (9.6, 0.01, 1.0, 0.0),
    "Ferrite composite (typical)": (8.0, 0.5, 2.5, 1.2),
    "Carbonyl iron composite (typical)": (12.0, 1.0, 2.2, 1.0),
}
CATEGORIES = ["Built-in (typical)", "MSU TeSLa · THz measured", "My materials"]

MSU_CITATION = ("J. A. Hejase, P. R. Paladhi, P. Chahal, \"Terahertz characterization of dielectric substrates for "
                "component design and nondestructive evaluation of packages,\" IEEE Trans. Compon. Packag. Manuf. "
                "Technol. 1(11), 1685-1694, 2011. Data: MSU Electromagnetics Research Group, "
                "egr.msu.edu/emrg/thz-characterized-materials")
MSU_NAMES = {   # file stem: (display name, group)
    "RO3003": ("Rogers RO3003", "composite"), "RO3006": ("Rogers RO3006", "composite"),
    "RO3010": ("Rogers RO3010", "composite"),
    "HDPE": ("HDPE (high-density polyethylene)", "organic"), "LCP": ("LCP (liquid crystal polymer)", "organic"),
    "PC": ("Polycarbonate (PC)", "organic"), "PEEK": ("PEEK (polyether ether ketone)", "organic"),
    "PET": ("PET (polyethylene terephthalate)", "organic"), "PETG": ("PETG", "organic"),
    "PI": ("Polyimide (PI)", "organic"), "Zeonor": ("Zeonor (polynorbornene)", "organic"),
    "PP": ("Polypropylene (PP)", "organic"), "PTFE": ("PTFE", "organic"),
    "Alumina": ("Alumina (Al2O3)", "inorganic"), "InP": ("Indium phosphide (InP)", "inorganic"),
    "Pyrex": ("Pyrex glass", "inorganic"), "Quartz": ("Quartz", "inorganic"), "Si": ("Silicon (Si)", "inorganic"),
}
MSU_SUFFIX = " · MSU THz"

_lock = threading.Lock()


# ------------------------------------------------------------------ reading tables ----

_COLS = [   # (key, header patterns), checked in order; first match wins per column
    ("tan_d", r"tan|loss\s*tangent|\bdf\b|dissipation"),
    ("mu_i", r"(mu|μ|permeab)\w*.*(''|\"|imag|im\b|loss)|\bmu''|μ″|\bur''"),
    ("mu_r", r"\bmu\b|μ|permeab|\bur\b|mu'|μ′"),
    ("eps_i", r"(''|\"|imag|\bim\b|loss\s*factor|ε″|e2\b)"),
    ("eps_r", r"dielectric\s*constant|permittiv|\beps|ε|\ber\b|\bdk\b|real|\be1\b|e'"),
    ("f", r"freq|\bf\b|hz"),
]


def _num(x):
    try:
        v = float(str(x).strip().replace(",", ".")) if not isinstance(x, (int, float)) else float(x)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def read_rows(data, filename):
    """Rows (lists of cells) of the first sheet of an .xlsx, or of a CSV / TSV / whitespace table."""
    if filename.lower().endswith((".xlsx", ".xlsm")):
        import openpyxl
        wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        for ws in wb.worksheets:
            rows = [list(r) for r in ws.iter_rows(values_only=True) if any(c is not None for c in r)]
            if rows:
                return rows
        return []
    text = data.decode("utf-8-sig", errors="replace")
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith(("!", "#", "%"))]
    if not lines:
        return []
    sample = "\n".join(lines[:20])
    delim = max([",", "\t", ";"], key=sample.count)
    if sample.count(delim) == 0:
        return [ln.split() for ln in lines]
    return list(csv.reader(lines, delimiter=delim))


def parse_table(rows):
    """Columns of a measured table: dict with f_ghz, eps_r and tan_d (and mu_r, mu_i if given).
    Header names are recognised (frequency, dielectric constant / eps' / Dk, loss tangent / tan d /
    Df, eps'', mu', mu''); without a header the columns are taken as f, eps', tan d (3 columns)
    or f, eps', eps'', mu', mu'' (5 columns). Frequency units come from the header (Hz, kHz,
    MHz, GHz, THz) or, without one, from the size of the numbers (> 1e6: Hz, else GHz)."""
    first = next((i for i, r in enumerate(rows) if sum(_num(c) is not None for c in r) >= 2), None)
    if first is None:
        raise ValueError("no numeric rows found")
    data = [r for r in rows[first:] if sum(_num(c) is not None for c in r) >= 2]
    ncol = max(len(r) for r in data)
    numeric = [i for i in range(ncol) if sum(_num(r[i]) is not None for r in data if i < len(r)) >= 0.8 * len(data)]
    header = [str(c or "").strip() for c in rows[first - 1]] if first > 0 else []
    cols, unit = {}, None
    for i in numeric:
        h = header[i].lower() if i < len(header) else ""
        if not h:
            continue
        for key, pat in _COLS:
            if key not in cols and re.search(pat, h, re.I):
                cols[key] = i
                break
        m = re.search(r"\b(thz|ghz|mhz|khz|hz)\b", h, re.I)
        if cols.get("f") == i and m:
            unit = m.group(1).lower()
    if "f" not in cols or "eps_r" not in cols:                   # no usable header: by position
        order = ["f", "eps_r", "tan_d"] if len(numeric) < 5 else ["f", "eps_r", "eps_i", "mu_r", "mu_i"]
        cols = {k: numeric[j] for j, k in enumerate(order) if j < len(numeric)}
    if "eps_r" not in cols:
        raise ValueError("could not find a permittivity column")

    def col(key):
        return np.array([_num(r[cols[key]]) if cols[key] < len(r) else None for r in data], float)

    f = col("f")
    scale = {"thz": 1e3, "ghz": 1.0, "mhz": 1e-3, "khz": 1e-6, "hz": 1e-9}.get(unit) if unit else \
        (1e-9 if np.nanmax(f) > 1e6 else 1.0)
    out = {"f_ghz": f * scale, "eps_r": col("eps_r")}
    if "tan_d" in cols:
        out["tan_d"] = np.abs(col("tan_d"))
    elif "eps_i" in cols:
        out["tan_d"] = np.abs(col("eps_i")) / out["eps_r"]
    else:
        out["tan_d"] = np.zeros_like(f)
    for k in ("mu_r", "mu_i"):
        if k in cols:
            out[k] = np.abs(col(k)) if k == "mu_i" else col(k)
    ok = np.isfinite(out["f_ghz"]) & np.isfinite(out["eps_r"]) & np.isfinite(out["tan_d"])
    out = {k: v[ok] for k, v in out.items()}
    order = np.argsort(out["f_ghz"])
    out = {k: v[order] for k, v in out.items()}
    if len(out["f_ghz"]) < 1:
        raise ValueError("no complete rows (frequency, permittivity)")
    return out


def value_from_curve(curve, band_ghz=None, n_low=5):
    """(eps', eps'', mu', mu'', basis) from a measured curve: median over the band when the data
    covers part of it, else the median of the n_low lowest-frequency points."""
    f = curve["f_ghz"]
    sel = (f >= band_ghz[0]) & (f <= band_ghz[1]) if band_ghz else np.zeros(len(f), bool)
    if sel.sum() >= 1:
        basis = f"median over {band_ghz[0]:g}-{band_ghz[1]:g} GHz ({int(sel.sum())} points)"
    else:
        sel = np.zeros(len(f), bool)
        sel[:min(n_low, len(f))] = True
        basis = (f"median of the {int(sel.sum())} lowest-frequency points ({f[sel].min():.4g}-{f[sel].max():.4g} GHz)"
                 + (f"; the data ({f.min():.4g}-{f.max():.4g} GHz) does not cover the band" if band_ghz else ""))
    er = float(np.median(curve["eps_r"][sel]))
    td = float(np.median(curve["tan_d"][sel]))
    mr = float(np.median(curve["mu_r"][sel])) if "mu_r" in curve else 1.0
    mi = float(np.median(curve["mu_i"][sel])) if "mu_i" in curve else 0.0
    return er, er * td, mr, mi, basis


def material_from_file(data, filename, name=None, band_ghz=None, category="My materials", source=None):
    """A material record from a measured table (xlsx / csv / txt)."""
    curve = parse_table(read_rows(data, filename))
    er, ei, mr, mi, basis = value_from_curve(curve, band_ghz)
    f = curve["f_ghz"]
    return {"name": name or os.path.splitext(os.path.basename(filename))[0], "category": category,
            "eps": [round(er, 5), round(ei, 6)], "mu": [round(mr, 5), round(mi, 6)],
            "source": source or f"imported from {os.path.basename(filename)}", "note": "", "basis": basis,
            "freq_ghz": [float(f.min()), float(f.max())],
            "curve": {k: [round(float(x), 6) for x in v] for k, v in curve.items()}, "user": True}


# ------------------------------------------------------------------- the library ----

def _builtin():
    return [{"name": k, "category": CATEGORIES[0], "eps": [v[0], v[1]], "mu": [v[2], v[3]],
             "source": "typical value", "note": "replace with your measured NRW data", "user": False}
            for k, v in BUILTIN.items()]


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return []


def library():
    """All materials, built-in first, then the measured sets, then the user's."""
    with _lock:
        return _builtin() + _read_json(MSU_FILE) + [dict(m, user=True) for m in _read_json(USER_FILE)]


def presets():
    """{name: [eps', eps'', mu', mu'']} for the interface (the old MATERIALS shape)."""
    return {m["name"]: [m["eps"][0], m["eps"][1], m["mu"][0], m["mu"][1]] for m in library()}


def validate(rec):
    name = str(rec.get("name", "")).strip()
    if not name or len(name) > 80 or name == "Air":
        raise ValueError("a material needs a name (up to 80 characters, not 'Air')")
    try:
        eps = [float(rec["eps"][0]), abs(float(rec["eps"][1]))]
        mu = [float(rec.get("mu", [1, 0])[0]), abs(float(rec.get("mu", [1, 0])[1]))]
    except (KeyError, TypeError, ValueError, IndexError):
        raise ValueError("eps and mu must be [real, loss] numbers")
    if not all(np.isfinite(eps + mu)) or eps[0] <= 0 or mu[0] <= 0:
        raise ValueError("eps' and mu' must be positive")
    out = {"name": name, "category": "My materials", "eps": eps, "mu": mu,
           "source": str(rec.get("source", "") or "entered by hand")[:300], "note": str(rec.get("note", ""))[:500]}
    for k in ("basis", "freq_ghz", "curve"):
        if rec.get(k) is not None:
            out[k] = rec[k]
    if rec.get("measured_by_me"):                # the user's own measurement, and when it was made (YYYY-MM-DD)
        out["measured_by_me"] = True
    when = str(rec.get("measured_on") or "").strip()
    if when:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", when):
            raise ValueError("the measurement date must be YYYY-MM-DD")
        out["measured_on"] = when
    # bulk conductivity (S/m), and a surface coating as a sheet resistance (ohm per square) or a film (S/m, um)
    for k, what in (("sigma", "conductivity (S/m)"), ("coating_ohm", "coating sheet resistance (ohm per square)"),
                    ("coating_sigma", "coating conductivity (S/m)"), ("coating_um", "coating thickness (um)")):
        if rec.get(k):
            v = float(rec[k])
            if not np.isfinite(v) or v <= 0:
                raise ValueError(f"the {what} must be a positive number")
            out[k] = v
    model = rec.get("model")
    if model:                                   # dispersion model(s): checked by evaluating them once
        from femsolver import dispersion
        model = {k: v for k, v in model.items() if k in ("eps", "mu") and v}
        for spec in model.values():
            try:
                v = dispersion.evaluate(spec, [1e10])[0]
            except Exception as exc:
                raise ValueError(f"invalid dispersion model: {exc}")
            if not np.isfinite(v):
                raise ValueError("invalid dispersion model: not finite at 10 GHz")
        if model:
            out["model"] = model
    return out


def save_user(rec, replace=None):
    """Add or update a user material (by name; `replace` renames an existing one)."""
    rec = validate(rec)
    with _lock:
        fixed = {m["name"] for m in _builtin() + _read_json(MSU_FILE)}
        if rec["name"] in fixed:
            raise ValueError(f"'{rec['name']}' is a built-in material; choose another name")
        user = [m for m in _read_json(USER_FILE) if m["name"] not in (rec["name"], replace)]
        user.append(rec)
        _write(user)
    return rec


def export_user():
    """The user's materials as a portable library file (JSON bytes)."""
    import datetime
    with _lock:
        user = _read_json(USER_FILE)
    return json.dumps({"shapespro_materials": 1, "exported": datetime.datetime.now().isoformat(timespec="seconds"),
                       "materials": user}, indent=1, ensure_ascii=False).encode("utf-8")


def import_library(data):
    """Add the materials of a library file (export_user). A material with the name of one of the user's is replaced;
    one named like a built-in material is skipped. Returns (added names, skipped [(name, reason)])."""
    try:
        d = json.loads(data.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"not a ShapeSpro material library: {exc}")
    recs = d.get("materials") if isinstance(d, dict) else d
    if not isinstance(recs, list):
        raise ValueError("not a ShapeSpro material library (no 'materials' list)")
    added, skipped = [], []
    for r in recs[:500]:
        name = str((r or {}).get("name", "?")) if isinstance(r, dict) else "?"
        try:
            added.append(save_user(r)["name"])
        except (ValueError, TypeError, AttributeError) as exc:
            skipped.append((name, str(exc)))
    return added, skipped


def delete_user(name):
    with _lock:
        user = _read_json(USER_FILE)
        if not any(m["name"] == name for m in user):
            raise KeyError(name)
        _write([m for m in user if m["name"] != name])


def _write(user):
    os.makedirs(os.path.dirname(USER_FILE), exist_ok=True)
    tmp = USER_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(user, fh, indent=1, ensure_ascii=False)
    os.replace(tmp, USER_FILE)


def build_msu(folder, out=MSU_FILE):
    """Compile the MSU TeSLa THz spreadsheets (Frequency [Hz], Dielectric Constant, Loss Tangent)."""
    recs = []
    for stem, (label, group) in MSU_NAMES.items():
        path = os.path.join(folder, stem + ".xlsx")
        if not os.path.isfile(path):
            continue
        with open(path, "rb") as fh:
            rec = material_from_file(fh.read(), path, label + MSU_SUFFIX, None, CATEGORIES[1],
                                     f"MSU TeSLa terahertz measurement ({group}); cite: {MSU_CITATION}")
        f = rec["freq_ghz"]
        rec.update(user=False, note=(f"Measured {f[0] / 1e3:.2f}-{f[1] / 1e3:.2f} THz. eps' of low-loss dielectrics "
                                     "changes little down to GHz; loss tangents at THz are usually higher than at "
                                     "X band, so eps'' is an upper estimate there. Measure at your band for final numbers."))
        if stem == "Si":
            rec["note"] += " Silicon losses at GHz depend on doping (free carriers): use the wafer's resistivity."
        dup = next((r["name"] for r in recs if r["curve"]["eps_r"] == rec["curve"]["eps_r"]), None)
        if dup:     # MSU's LCP.xlsx holds the RO3003 numbers (all archived versions since 2017)
            rec["note"] = (f"UNVERIFIED: the source spreadsheet contains exactly the same data as {dup}, "
                           "probably a copy error on the source site. " + rec["note"])
        recs.append(rec)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(recs, fh, indent=1, ensure_ascii=False)
    return recs


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2 and sys.argv[1] == "build-msu":
        for r in build_msu(sys.argv[2]):
            print(f"{r['name']:45s} eps {r['eps'][0]:.3f} - j{r['eps'][1]:.4f}  tan d {r['eps'][1] / r['eps'][0]:.4f}  "
                  f"({r['freq_ghz'][0] / 1e3:.2f}-{r['freq_ghz'][1] / 1e3:.2f} THz)")
