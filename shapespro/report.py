"""One-click run report: the key results, an auto-written Methods paragraph (solver, mesh, ports, extraction,
convergence, health checks, with references), the run's figures and its full settings, as Word (.docx, editable)
or PDF. Nothing is written into the run folder: the file is built in memory and downloaded.

    build(run_dir, meta, data, health_result, fmt) -> (bytes, content_type, file_name)
"""
import datetime
import html
import io
import os

import numpy as np

from .version import __version__

REFS = {
    "nrw": "A. M. Nicolson and G. F. Ross, “Measurement of the intrinsic properties of materials by time-domain techniques,” "
           "IEEE Trans. Instrum. Meas., vol. 19, no. 4, pp. 377–382, 1970.",
    "weir": "W. B. Weir, “Automatic measurement of complex dielectric constant and permeability at microwave frequencies,” "
            "Proc. IEEE, vol. 62, no. 1, pp. 33–36, 1974.",
    "nist": "J. Baker-Jarvis, E. J. Vanzura and W. A. Kissick, “Improved technique for determining complex permittivity with the "
            "transmission/reflection method,” IEEE Trans. Microw. Theory Techn., vol. 38, no. 8, pp. 1096–1103, 1990.",
    "nedelec": "J.-C. Nédélec, “Mixed finite elements in R³,” Numer. Math., vol. 35, pp. 315–341, 1980.",
    "jin": "J.-M. Jin, The Finite Element Method in Electromagnetics, 3rd ed. Hoboken, NJ: Wiley-IEEE Press, 2014.",
    "gci": "P. J. Roache, “Perspective: a method for uniform reporting of grid refinement studies,” J. Fluids Eng., vol. 116, "
           "no. 3, pp. 405–413, 1994.",
    "po": "C. A. Balanis, Advanced Engineering Electromagnetics, 2nd ed. Hoboken, NJ: Wiley, 2012 (physical optics, ch. 11).",
}


def _f(v, n=3):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "–"
    return "–" if not np.isfinite(v) else f"{v:.{n}f}"


def _db(re, im):
    return 20 * np.log10(np.maximum(np.hypot(np.asarray(re, float), np.asarray(im, float)), 1e-12))


def _band10(f, s):
    """Total width (GHz) of the band where s <= -10 dB, interpolating at the crossings."""
    w = 0.0
    for i in range(1, len(f)):
        a, b = s[i - 1] <= -10, s[i] <= -10
        if a and b:
            w += f[i] - f[i - 1]
        elif a != b:
            t = (-10 - s[i - 1]) / (s[i] - s[i - 1])
            w += (t if a else 1 - t) * (f[i] - f[i - 1])
    return w


def content(meta, data, health_result, note=None):
    """The report as blocks: ("h", text) | ("p", text) | ("table", header, rows) | ("img", file, caption) | ("refs", list)."""
    s, kind = data.get("settings", {}), data.get("kind", "waveguide")
    f = np.asarray(data["freq_ghz"], float)
    used, blocks = [], []

    def cite(key):
        if key not in used:
            used.append(key)
        return f"[{used.index(key) + 1}]"

    created = str(meta.get("created", "")).replace("T", " ")[:16]
    blocks.append(("title", data.get("label") or meta.get("label") or meta.get("id")))
    blocks.append(("p", f"ShapeSpro {__version__} simulation report · run {meta.get('id')} · computed {created} · "
                        f"report made {datetime.datetime.now():%Y-%m-%d %H:%M}"))
    if note and (note.get("note") or note.get("tags")):
        blocks.append(("p", "Notes: " + " · ".join(filter(None, [", ".join(note.get("tags") or []), note.get("note") or ""]))))

    # ---- key results
    blocks.append(("h", "Key results"))
    rows = [["Sample", f"{data.get('shape', '')}: {data.get('describe', '')}"], ["Material", data.get("materials_text", "")],
            ["Frequencies", f"{len(f)} points, {f[0]:g}–{f[-1]:g} GHz"]]
    if kind == "floquet":
        R = np.asarray(data["R"], float)                      # [angle][freq][pol]
        worst = R[0].max(axis=1)
        i = int(np.argmin(worst))
        rdb = 10 * np.log10(np.maximum(worst, 1e-12))
        rows += [["Excitation", f"plane wave on the infinite array, θ = {', '.join(f'{a:g}' for a in data['angles_deg'])}°, "
                                f"φ = {data.get('phi_deg', 0):g}°, {'metal-backed' if data.get('backing') == 'metal' else 'free-standing'}"],
                 [f"Best reflectance (worse of TE/TM, θ = {data['angles_deg'][0]:g}°)", f"{rdb[i]:.2f} dB at {f[i]:.2f} GHz"],
                 [f"R ≤ −10 dB bandwidth (θ = {data['angles_deg'][0]:g}°)", f"{_band10(f, rdb):.2f} GHz"],
                 [f"Mean absorption A at θ = {data['angles_deg'][0]:g}° (TE / TM)", " / ".join(_f(np.mean(np.asarray(data['A'], float)[0][:, j])) for j in (0, 1))]]
        un = data.get("uncertainty") or {}
        if un.get("R") is not None:
            rows += [["Mesh error bars", f"R ±{np.nanmax(np.asarray(un['R'], float)):.2g}, A ±{np.nanmax(np.asarray(un['A'], float)):.2g} at most"
                                         + (" (specular order only)" if un.get("specular_only") else "")]]
    else:
        one = data.get("ports") == 1
        s11 = _db(data["S11"]["re"], data["S11"]["im"])
        i = int(np.argmin(s11))
        rows += [["Setup", f"{s.get('a_mm')} × {s.get('b_mm')} mm rectangular waveguide, {'one-port, metal-backed' if one else 'two-port'}"],
                 ["Reflectance R (band mean)", _f(np.mean(data["R"]))]]
        if not one:
            rows += [["Transmittance T (band mean)", _f(np.mean(data["T"]))]]
        rows += [["Absorbance A (band mean)", f"{_f(np.mean(data['A']))} ({_f(np.min(data['A']))}–{_f(np.max(data['A']))})"],
                 ["Best |S₁₁|", f"{s11[i]:.2f} dB at {f[i]:.2f} GHz"],
                 ["|S₁₁| ≤ −10 dB bandwidth", f"{_band10(f, s11):.2f} GHz"]]
        un = data.get("uncertainty") or {}

        def bar(key, m):
            b = (un.get(key) or [None] * (m + 1))[m]
            return "" if b is None else f" (mesh error ±{b:.2g})"
        if data.get("eps1"):
            m = len(f) // 2
            rows += [[f"Effective permittivity at {f[m]:.2f} GHz", f"{data['eps1']['re'][m]:.3f} − j{-data['eps1']['im'][m]:.3f}" + bar("eps1", m)]]
        if data.get("mu1"):
            m = len(f) // 2
            rows += [[f"Effective permeability at {f[m]:.2f} GHz", f"{data['mu1']['re'][m]:.3f} − j{-data['mu1']['im'][m]:.3f}" + bar("mu1", m)]]
        sb = [f"{n} ±{un[k]:.2g}" for n, k in (("S₁₁", "S11"), ("S₂₁", "S21"), ("S₁₂", "S12"), ("S₂₂", "S22")) if un.get(k) is not None]
        if sb:
            rows += [["Mesh error bars of the S-parameters", ", ".join(sb) + f"; A ±{max(x for x in un['A'] if x is not None):.2g} at most"]]
        if not one and data.get("SE_T_dB"):
            rows += [["Shielding effectiveness (band mean)", f"{np.mean(data['SE_T_dB']):.2f} dB"]]
        if data.get("rcs"):
            red = np.asarray(data["rcs"]["reduction_dB"], float)
            rows += [["Best monostatic RCS reduction", f"{red.min():.2f} dB at {f[int(np.argmin(red))]:.2f} GHz "
                                                       f"({s.get('panel_mm', ['?', '?'])[0]} × {s.get('panel_mm', ['?', '?'])[1]} mm plate, physical optics)"]]
    # the element shape of the mesh: tetrahedra unless the run used a structured brick or prism mesh
    shape_word = {"bricks": "bricks (hexahedra)", "prisms": "prisms"}.get(data.get("elements"), "tetrahedra") if kind != "floquet" else "tetrahedra"
    mesh_word = {"bricks": "a structured brick (hexahedral) mesh", "prisms": "a prism mesh"}.get(
        data.get("elements"), "a tetrahedral mesh") if kind != "floquet" else "a tetrahedral mesh"
    walls = data.get("walls")
    rows += [["Problem size", f"{data.get('unknowns', 0):,} unknowns, {data.get('tets', 0):,} {shape_word}, {data.get('elapsed_s', 0):.0f} s"]]
    blocks.append(("table", ["Quantity", "Value"], rows))

    # ---- methods
    blocks.append(("h", "Methods"))
    order = int(s.get("order", 1) or 1)
    averaged = "anisotropic sub-cell averaging of the permittivity inside each element (series and parallel mixing along and across the walls)"
    notes_txt = " ".join(str(n) for n in data.get("notes") or [])
    if s.get("averaging") == "conforming" and kind == "floquet":
        # (runs made before the periodic cut existed, and cuts that failed, were sub-cell averaged: their note says so)
        mat_model = ("a conforming periodic mesh of the unit cell, cut along the material surfaces (each element holds one "
                     "material; the meshed solid volume matched to the shape's)" if "Conforming unit-cell mesh" in notes_txt else averaged)
    elif s.get("averaging") == "conforming" and data.get("placement") == "periodic":
        mat_model = ("the lattice represented by the quasi-static effective permittivity tensor of its unit cell, computed on a "
                     "conforming mesh of one cell (each element holds one material) and assigned to the sample as a "
                     "homogeneous anisotropic slab")
    elif s.get("averaging") == "conforming":
        mat_model = "a conforming mesh cut along the material surfaces (each element holds one material)"
    else:
        mat_model = {"anisotropic": averaged}.get(s.get("averaging"), f"the “{s.get('averaging')}” material model")
    sf = data.get("solid_fraction")
    cell = data.get("cell_mm")
    geo = (f"The sample ({data.get('shape', '')}; {data.get('describe', '')}"
           + (f"; unit cell {' × '.join(f'{c:.3f}' for c in cell)} mm" if cell else "")
           + (f"; solid fraction {100 * sf:.1f} %" if sf else "") + f") was made of {data.get('materials_text', '')}.")
    if kind == "floquet":
        p1 = (f"The reflection and transmission of the infinite periodic array were computed with ShapeSpro {__version__}, a three-dimensional "
              f"frequency-domain finite-element solver of the vector wave equation {cite('jin')} (time convention e^(+jωt)). {geo} "
              f"One unit cell was solved with periodic (Floquet) boundary conditions and "
              f"{'a Floquet port above the array' if data.get('backing') == 'metal' else 'Floquet ports above and below the array'}, "
              + ("free-standing" if data.get("backing") != "metal" else
                 f"with a {walls['name']} ground plane behind it (σ = {walls['sigma']:.3g} S/m, a surface-impedance condition)" if walls
                 else "with a perfectly conducting ground plane behind it")
              + f", for plane waves at θ = {', '.join(f'{a:g}' for a in data['angles_deg'])}° and φ = {data.get('phi_deg', 0):g}°, "
              "in TE and TM polarization; "
              + ("the propagating Floquet orders treated by the ports were included in R and T (see the notes: some were not)."
                 if any("more diffraction order" in str(n) for n in data.get("notes") or [])
                 else "all propagating Floquet orders were included in R and T."))
    else:
        one = data.get("ports") == 1
        p1 = (f"The scattering parameters were computed with ShapeSpro {__version__}, a three-dimensional frequency-domain finite-element "
              f"solver of the vector wave equation {cite('jin')} (time convention e^(+jωt), ε = ε′ − jε″). {geo} "
              f"The sample filled the cross-section of a {s.get('a_mm')} × {s.get('b_mm')} mm rectangular waveguide"
              + (f" (side gaps {s['side_gap_mm'][0]} / {s['side_gap_mm'][1]} mm per wall)" if any(float(v) > 0 for v in (s.get("side_gap_mm") or [0, 0])) else "")
              + (", backed by a metal short (one-port)" if one else "")
              + (f"; a TE₁₀ wave port with {s.get('port_modes', 1)} modes was placed {s.get('gap_mm')} mm in front of the sample and the "
                 "guide behind it ended in a perfectly matched layer; "
                 + ("port 2 was driven from the plane where the layer starts, and the S-parameters were de-embedded to the "
                    "sample faces." if data.get("port2_solved") else
                    "S₁₁ and S₂₁ were de-embedded to the sample faces (port 2 was not driven: S₁₂ and S₂₂ are taken from "
                    "reciprocity and symmetry).") if s.get("port2") == "pml" and not one else
                 f"; TE₁₀ wave ports with {s.get('port_modes', 1)} modes each were placed {s.get('gap_mm')} mm from the sample faces "
                 "and the S-parameters de-embedded to the faces.")
              + (f" The holder walls were modelled as {walls['name']} (σ = {walls['sigma']:.3g} S/m) with a surface-impedance "
                 "(Leontovich) condition; the air lines were lossless." if walls else ""))
    p2 = (f"The field was discretised with order-{order} Nédélec (edge) elements {cite('nedelec')} on {mesh_word} of "
          f"{data.get('tets', 0):,} elements ({data.get('unknowns', 0):,} unknowns), with {mat_model}"
          + (" and curved (second-order) elements along the object's surface"
             if s.get("curved") and kind != "floquet" and s.get("averaging") == "conforming" and order >= 2
             and data.get("placement") == "object" else "")
          + f". The solution was computed at {len(f)} frequencies from {f[0]:g} to {f[-1]:g} GHz"
          + (f" with a reduced-order fast frequency sweep (relative tolerance {s.get('sweep_tol')})" if s.get("fast_sweep") else "") + ".")
    paras = [p1, p2]
    if kind != "floquet" and data.get("eps1"):
        one = data.get("ports") == 1
        if one:
            paras.append("The effective permittivity was obtained from the reflection of the metal-backed sample (short-circuited line, μ = 1).")
        else:
            paras.append(f"The effective permittivity{' and permeability' if data.get('mu1') else ''} of the sample as a homogeneous slab were extracted "
                         f"from S₁₁ and S₂₁ with the Nicolson–Ross–Weir method {cite('nrw')[:-1]}, {cite('weir')[1:]} on the phase branch of "
                         "smallest group-delay variation"
                         + ("" if data.get("mu1") else f", refined by an iterative fit of both S-parameters with μ = 1 {cite('nist')}, which stays stable where "
                                                       "the sample is a multiple of half a guided wavelength thick") + ".")
    ad, un = data.get("adaptive"), data.get("uncertainty")
    if ad and ad.get("passes"):
        ds = ad.get("delta_s")
        txt = (f"The mesh was refined adaptively: {len(ad['passes'])} solve-and-refine passes at "
               f"{', '.join(f'{x:.2f}' for x in ad.get('freqs_ghz', []))} GHz, each refining the elements with the largest "
               "residual error indicator, until the largest change of any "
               + ("specular reflection or transmission coefficient" if kind == "floquet" else "S-parameter")
               + f" between two passes, ΔS, fell below {ad.get('target'):g}"
               + (" twice in a row" if not ad.get("converged") or "in a row" in str(ad.get("reason")) else "")
               + (f" (final ΔS = {ds:.2g})." if ad.get("converged") and ds is not None else
                  f"; the refinement stopped before that ({ad.get('reason')})"
                  + (f", with ΔS = {ds:.2g}." if ds is not None else ".")))
        if un:
            if kind == "floquet":
                bars = [f"{n} ±{np.max(un[k]):.2g}" for n, k in (("r", "r"), ("t", "t")) if un.get(k) is not None]
                more = [f"{n} ±{np.nanmax(np.asarray(un[k], float)):.2g}" for n, k in (("R", "R"), ("A", "A")) if un.get(k) is not None]
            else:
                bars = [f"{n} ±{un[k]:.2g}" for n, k in (("S₁₁", "S11"), ("S₂₁", "S21"), ("S₁₂", "S12"), ("S₂₂", "S22")) if un.get(k) is not None]
                more = []
                for n, k, ref in (("ε_eff", "eps1", data.get("eps1")), ("μ_eff", "mu1", data.get("mu1"))):
                    b = [x for x in (un.get(k) or []) if x is not None]
                    if b and ref:
                        more.append(f"{n} ±{max(b):.2g}")
            txt += (f" Mesh error bars, the change over the last two passes times {un.get('factor', 1):g}: "
                    + ", ".join(bars) + (f"; {', '.join(more)} at most over the band" if more else "")
                    + ". They state the discretization error only, not the uncertainty of the material data, the geometry or the model.")
        paras.append(txt)
    conv = data.get("convergence")
    if conv and conv.get("quantities"):
        q = conv["quantities"]
        parts = []
        for k, lab, u in (("S11_dB", "|S₁₁|", " dB"), ("S21_dB", "|S₂₁|", " dB"), ("A", "A", ""), ("eps_r", "ε′", "")):
            if k in q and q[k].get("gci_max") is not None:
                parts.append(f"{lab} {q[k]['gci_max']:.3g}{u} (observed order {q[k].get('p', float('nan')):.2f})")
        paras.append(f"Mesh convergence was checked on three meshes ({', '.join(f'{n}: {u:,} unknowns' for n, u in zip(conv.get('names', []), conv.get('unknowns', [])))}); "
                     f"the grid convergence index {cite('gci')} of the finest mesh was at most {'; '.join(parts)}.")
    if health_result and health_result.get("checks"):
        done = [c for c in health_result["checks"] if c.get("status") != "skipped"]
        if done:
            paras.append(f"Solver health checks ({', '.join(c['name'].lower() for c in done)}) "
                         + ("all passed." if all(c["status"] == "pass" for c in done) else
                            "gave: " + "; ".join(f"{c['name'].lower()} {c['status']}" for c in done) + "."))
    val = data.get("validity")
    if isinstance(val, dict) and val.get("summary") and val.get("verdict") not in (None, "ok"):
        paras.append(f"Effective-medium validity: {val['summary']}")
    if data.get("rcs"):
        paras.append(f"The radar cross section of a {s.get('panel_mm', ['?', '?'])[0]} × {s.get('panel_mm', ['?', '?'])[1]} mm metal plate coated with the "
                     f"sample was estimated with physical optics {cite('po')} from the reflection of the homogenized sample on metal.")
    for p in paras:
        blocks.append(("p", p))
    if data.get("notes"):
        blocks.append(("h", "Solver notes"))
        for n in data["notes"]:
            blocks.append(("p", "• " + n))

    # ---- health
    if health_result and health_result.get("checks"):
        blocks.append(("h", "Solver health checks"))
        blocks.append(("table", ["Check", "Result", "Details"],
                       [[c["name"], c["status"], c.get("text", "")] for c in health_result["checks"]]))

    # ---- figures
    figs = {"results.png": "S-parameters, power balance and effective parameters.", "smith.png": "Smith chart.",
            "RCS.png": "Radar cross section of the coated plate (physical optics).", "floquet.png": "Plane-wave reflection and absorption of the array."}
    shown = [(n, c) for n, c in figs.items() if n in (meta.get("files") or [])]
    if shown:
        blocks.append(("h", "Figures"))
        for k, (n, c) in enumerate(shown, 1):
            blocks.append(("img", n, f"Figure {k}. {c}"))

    # ---- settings
    blocks.append(("h", "All settings"))
    blocks.append(("table", ["Setting", "Value"], [[k, ", ".join(map(str, v)) if isinstance(v, (list, tuple)) else str(v)] for k, v in sorted(s.items())]))
    blocks.append(("refs", [REFS[k] for k in used]))
    return blocks


# ------------------------------------------------------------------ Word
def to_docx(blocks, run_dir):
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Cm, Pt
    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Cm(2.2)
    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Calibri", Pt(10.5)
    for b in blocks:
        if b[0] == "title":
            doc.add_heading(b[1], 0)
        elif b[0] == "h":
            doc.add_heading(b[1], 1)
        elif b[0] == "p":
            doc.add_paragraph(b[1])
        elif b[0] == "table":
            t = doc.add_table(rows=1, cols=len(b[1]))
            t.style = "Light Grid Accent 1"
            for c, txt in zip(t.rows[0].cells, b[1]):
                c.text = txt
            for row in b[2]:
                cells = t.add_row().cells
                for c, txt in zip(cells, row):
                    c.text = str(txt)
            doc.add_paragraph()
        elif b[0] == "img":
            p = os.path.join(run_dir, b[1])
            if os.path.isfile(p):
                doc.add_picture(p, width=Cm(16))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                cap = doc.add_paragraph(b[2])
                cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cap.runs[0].italic = True
        elif b[0] == "refs" and b[1]:
            doc.add_heading("References", 1)
            for i, r in enumerate(b[1], 1):
                doc.add_paragraph(f"[{i}] {r}")
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


# ------------------------------------------------------------------ PDF (HTML laid out by PyMuPDF)
CSS = """
* { font-family: sans-serif; }
body { font-size: 10pt; line-height: 1.4; color: #111827; }
h1 { font-size: 18pt; margin: 0 0 4pt 0; color: #0F1A2E; }
h2 { font-size: 13pt; margin: 14pt 0 5pt 0; color: #1D4ED8; }
p { margin: 0 0 6pt 0; text-align: justify; }
table { border-collapse: collapse; width: 100%; margin: 2pt 0 8pt 0; }
th, td { border: 0.5pt solid #CBD5E1; padding: 3pt 5pt; font-size: 9pt; text-align: left; vertical-align: top; }
th { background-color: #EFF4FB; }
.cap { font-size: 9pt; font-style: italic; text-align: center; color: #475569; }
.meta { color: #475569; font-size: 9pt; }
.ref { font-size: 9pt; }
"""


def to_pdf(blocks, run_dir):
    import pymupdf
    parts = []
    archive = pymupdf.Archive(run_dir)
    for b in blocks:
        if b[0] == "title":
            parts.append(f"<h1>{html.escape(b[1])}</h1>")
        elif b[0] == "h":
            parts.append(f"<h2>{html.escape(b[1])}</h2>")
        elif b[0] == "p":
            parts.append(f"<p>{html.escape(b[1])}</p>")
        elif b[0] == "table":
            parts.append("<table><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in b[1]) + "</tr>"
                         + "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in b[2]) + "</table>")
        elif b[0] == "img" and os.path.isfile(os.path.join(run_dir, b[1])):
            parts.append(f'<p style="text-align:center"><img src="{html.escape(b[1])}" width="470"/></p><p class="cap">{html.escape(b[2])}</p>')
        elif b[0] == "refs" and b[1]:
            parts.append("<h2>References</h2>" + "".join(f'<p class="ref">[{i}] {html.escape(r)}</p>' for i, r in enumerate(b[1], 1)))
    if len(parts) > 1:
        parts[1] = parts[1].replace("<p>", '<p class="meta">', 1)
    story = pymupdf.Story(html="<body>" + "".join(parts) + "</body>", user_css=CSS, archive=archive)
    buf = io.BytesIO()
    writer = pymupdf.DocumentWriter(buf)
    page, area = pymupdf.paper_rect("a4"), pymupdf.paper_rect("a4") + (56, 56, -56, -56)
    more = 1
    while more:
        dev = writer.begin_page(page)
        more, _ = story.place(area)
        story.draw(dev)
        writer.end_page()
    writer.close()
    out = pymupdf.open("pdf", buf.getvalue())                     # page numbers in the footer
    for i, pg in enumerate(out, 1):
        pg.insert_text((page.width - 120, page.height - 28), f"ShapeSpro {__version__} · page {i} of {out.page_count}", fontsize=8, color=(0.4, 0.45, 0.55))
    return out.tobytes(deflate=True)


def build(run_dir, meta, data, health_result, fmt="docx", note=None):
    blocks = content(meta, data, health_result, note)
    stem = str(meta.get("id", "run"))[:80]
    if fmt == "pdf":
        return to_pdf(blocks, run_dir), "application/pdf", f"{stem}_report.pdf"
    return to_docx(blocks, run_dir), "application/vnd.openxmlformats-officedocument.wordprocessingml.document", f"{stem}_report.docx"
