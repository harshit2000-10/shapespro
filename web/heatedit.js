// ShapeSpro heatmap editor: the thickness × frequency maps (RL, absorption, delta function) as figures for a paper.
//
//   openHeatmapEditor(hs)   hs = { title, file, x, y, z, xLabel, yLabel, barLabel, vmin, vmax, cmap, overlays }
//                           overlays: [{ id, name, kind: "contour" | "line" | "hline" | "point", level?, z?, x?, y?,
//                                        color, ls, lw, on, label? }]
//
// The server draws the figure with matplotlib (POST /api/figure/heatmap, shapespro/figure.py render_heatmap), so the
// preview is exactly the saved file: PDF, EPS or SVG (vector axes and text, the colour map embedded at the chosen dpi)
// or TIFF / PNG. Size, font and export settings are shared with the line-chart figure editor's saved style; the edits
// of each map are kept for the session.
import { PRESETS } from "./figedit.js";

const STYLE_KEY = "shapespro.figstyle.v1";
const EDITS = new Map();
const CMAPS = [["jet", "Rainbow (jet)"], ["turbo", "Turbo"], ["viridis", "Viridis"], ["plasma", "Plasma"], ["inferno", "Inferno"],
  ["magma", "Magma"], ["cividis", "Cividis (colour-blind safe)"], ["grey", "Greyscale"], ["rdylbu", "Red–yellow–blue"],
  ["coolwarm", "Cool–warm"], ["spectral", "Spectral"], ["blues", "Blues"]];
const STYLES = [["solid", "solid"], ["dashed", "dashed"], ["dotted", "dotted"], ["dashdot", "dash-dot"], ["longdash", "long dash"]];
const FORMATS = [["pdf", "PDF · vector (LaTeX, Word)"], ["eps", "EPS · vector (older journals)"], ["svg", "SVG · vector (Inkscape, Illustrator)"],
  ["tiff", "TIFF · raster, LZW (journal upload)"], ["png", "PNG · raster (slides, web)"]];

const esc = (t) => String(t ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const opt = (list, cur) => list.map(([v, t]) => `<option value="${esc(v)}" ${String(v) === String(cur) ? "selected" : ""}>${esc(t)}</option>`).join("");
const field = (label, html, hint) => `<label class="fe-f"><span>${label}</span>${html}${hint ? `<small>${hint}</small>` : ""}</label>`;
const inp = (id, v, type = "text", extra = "") => `<input id="${id}" type="${type}" value="${esc(v ?? "")}" ${extra}>`;
const chk = (id, on, text) => `<label class="fe-c"><input id="${id}" type="checkbox" ${on ? "checked" : ""}> ${text}</label>`;
const r1 = (v) => Math.round(v * 10) / 10;
const num = (v) => (v === "" || v === null || v === undefined || !Number.isFinite(+v) ? null : +v);
const round5 = (g) => g.map((row) => row.map((v) => (Number.isFinite(v) ? +v.toPrecision(5) : null)));

function savedStyle() {
  try { return JSON.parse(localStorage.getItem(STYLE_KEY) || "null"); } catch { return null; }
}

function modelOf(hs) {
  const prev = EDITS.get(hs.file);
  const st = savedStyle() || {};
  const base = {
    preset: "els15", w: 140, h: 85, font: st.font || "Arial", pt: st.pt || 8, format: st.format || "pdf", dpi: st.dpi || 600,
    ticks: "in", mirror: true, minor: true,
    xLabel: hs.xLabel, yLabel: hs.yLabel, barLabel: hs.barLabel, title: hs.title, showTitle: false, panel: "",
    cmap: hs.cmap || "jet", reverse: false, shading: "smooth", vmin: hs.vmin, vmax: hs.vmax, cbar: "right", cbarTicks: 6,
    xMin: null, xMax: null, yMin: null, yMax: null, contourLabels: false,
    overlays: hs.overlays.map((o) => ({ id: o.id, on: !!o.on, color: o.color, ls: o.ls || "solid", lw: o.lw ?? 1 })),
  };
  if (!prev) return base;
  // keep the edits, but take overlay data (and anything new) from the current map
  const ov = base.overlays.map((o) => prev.overlays.find((p) => p.id === o.id) || o);
  return { ...base, ...prev, overlays: ov };
}

function specOf(hs, m) {
  return {
    x: hs.x.map((v) => +v.toPrecision(7)), y: hs.y.map((v) => +v.toPrecision(7)), z: round5(hs.z),
    vmin: m.vmin, vmax: m.vmax, cmap: m.cmap, reverse: m.reverse, shading: m.shading, cbar: m.cbar, cbar_label: m.barLabel,
    cbar_nticks: m.cbarTicks, x_label: m.xLabel, y_label: m.yLabel, x_min: m.xMin, x_max: m.xMax, y_min: m.yMin, y_max: m.yMax,
    width_mm: m.w, height_mm: m.h, font: m.font, font_pt: m.pt, ticks: m.ticks, mirror: m.mirror, minor: m.minor,
    title: m.title, show_title: m.showTitle, panel: m.panel, contour_labels: m.contourLabels,
    overlays: hs.overlays.map((o) => {
      const e = m.overlays.find((p) => p.id === o.id) || o;
      if (!e.on) return { kind: o.kind, on: false };
      return { kind: o.kind, name: o.name, level: o.level, z: o.z ? round5(o.z) : undefined, x: o.x, y: o.y, label: o.label,
        on: true, color: e.color, ls: e.ls, lw: e.lw };
    }),
  };
}

async function draw(spec, format, dpi, download, file) {
  const r = await fetch("/api/figure/heatmap", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ spec, format, dpi, download, file }) });
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).error || msg; } catch { /* not JSON */ }
    throw new Error(msg);
  }
  return { blob: await r.blob(), notes: r.headers.get("X-Figure-Notes") || "" };
}

function saveBlob(blob, name) {
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: name });
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

export function openHeatmapEditor(hs) {
  const host = document.getElementById("dialogHost") || document.body;
  const m = modelOf(hs);
  let fonts = [m.font];
  let previewUrl = null, timer = null, seq = 0;
  host.innerHTML = `<div class="scrim" id="scrim"><div class="dialog fe" role="dialog" aria-modal="true" aria-labelledby="he-t">
    <div class="fe-head"><div><h2 id="he-t">Heatmap editor</h2><span>${esc(hs.title)} · edit for a paper, thesis or slide · exact preview of the saved file</span></div>
      <button type="button" class="btn-icon" id="heClose" aria-label="Close the heatmap editor">✕</button></div>
    <div class="fe-body"><div class="fe-side" id="heSide"></div>
      <div class="fe-view"><div class="fe-stage" id="heStage"><img id="heImg" alt="Preview of the heatmap figure"><div class="fe-busy" id="heBusy">Drawing…</div></div>
        <div class="fe-info" id="heInfo"></div></div></div>
    <div class="foot fe-foot">
      <div class="fe-out">${field("Format", `<select id="heFmt">${opt(FORMATS, m.format)}</select>`)}
        ${field("Resolution", `<select id="heDpi">${opt([[300, "300 dpi"], [600, "600 dpi"], [1200, "1200 dpi"]], m.dpi)}</select>`)}</div>
      <button type="button" class="btn btn-sec" id="heReset" title="Back to the map's own labels, colours and lines">Reset</button>
      <button type="button" class="btn btn-pri" id="heSave">Save figure</button></div></div></div>`;
  const $ = (s) => host.querySelector(s);
  const close = () => {
    const sc = $("#scrim");
    if (!sc) return;
    EDITS.set(hs.file, m);
    sc.classList.add("out");
    setTimeout(() => { sc.remove(); if (previewUrl) URL.revokeObjectURL(previewUrl); }, 160);
    document.removeEventListener("keydown", onKey);
  };
  const onKey = (e) => { if (e.key === "Escape") close(); };
  document.addEventListener("keydown", onKey);
  $("#heClose").onclick = close;
  $("#scrim").addEventListener("click", (e) => { if (e.target.id === "scrim") close(); });

  function side() {
    const presets = Object.entries(PRESETS).map(([k, p]) => [k, p.name]);
    const ovRow = (o) => {
      const e = m.overlays.find((p) => p.id === o.id);
      return `<div class="fe-curve ${e.on ? "" : "off"}" data-id="${esc(o.id)}">
        <div class="fe-cr1"><input type="checkbox" data-k="on" ${e.on ? "checked" : ""} aria-label="Show ${esc(o.name)}">
          <span class="fe-cn" style="flex:1;min-width:0;font-size:12px">${esc(o.name)}</span>
          <input type="color" data-k="color" value="${esc(e.color)}" aria-label="Colour of ${esc(o.name)}"></div>
        <div class="fe-cr2"><select data-k="ls" aria-label="Line style of ${esc(o.name)}">${opt(STYLES, e.ls)}</select>
          <input type="number" data-k="lw" value="${e.lw}" min="0.2" max="6" step="0.1" aria-label="Line width of ${esc(o.name)} in points" style="width:64px"><small>pt</small></div></div>`;
    };
    $("#heSide").innerHTML = `
      <details open><summary>Size and font</summary>
        ${field("Journal layout", `<select id="hePre">${opt(presets, m.preset)}</select>`)}
        <div class="fe-grid2">${field("Width (mm)", inp("heW", m.w, "number", 'min="30" max="400" step="0.1"'))}${field("Height (mm)", inp("heH", m.h, "number", 'min="30" max="400" step="0.1"'))}</div>
        <div class="fe-grid2">${field("Font", `<select id="heFont">${opt(fonts.map((f) => [f, f]), m.font)}</select>`)}${field("Font size (pt)", inp("hePt", m.pt, "number", 'min="4" max="36" step="0.5"'))}</div></details>
      <details open><summary>Labels</summary>
        ${field("x axis", inp("heXl", m.xLabel))}${field("y axis", inp("heYl", m.yLabel))}${field("Colour bar", inp("heBl", m.barLabel))}
        <div class="fe-grid2">${field("Panel label", inp("hePanel", m.panel, "text", 'placeholder="(a)"'))}${field("Title", inp("heTitle", m.title))}</div>
        ${chk("heShowT", m.showTitle, "Show the title on the figure")}
        <small class="fe-hint">LaTeX math works between $ signs, e.g. $\\varepsilon_r$ or $|\\Delta|$.</small></details>
      <details open><summary>Colours</summary>
        <div class="fe-grid2">${field("Colour map", `<select id="heCm">${opt(CMAPS, m.cmap)}</select>`)}${field("Shading", `<select id="heSh">${opt([["smooth", "Smooth"], ["cells", "Grid cells"]], m.shading)}</select>`)}</div>
        <div class="fe-grid2">${field("Colour min", inp("heVmin", m.vmin, "number", 'step="any"'))}${field("Colour max", inp("heVmax", m.vmax, "number", 'step="any"'))}</div>
        <div class="fe-grid2">${field("Colour bar", `<select id="heCb">${opt([["right", "Right"], ["top", "Top"], ["none", "None"]], m.cbar)}</select>`)}${field("Colour bar ticks", inp("heCbt", m.cbarTicks, "number", 'min="2" max="12" step="1"'))}</div>
        ${chk("heRev", m.reverse, "Reverse the colour map")}</details>
      <details><summary>Axes</summary>
        <div class="fe-grid2">${field("Frequency min", inp("heXmin", m.xMin, "number", `step="any" placeholder="${r1(hs.x[0])}"`))}${field("Frequency max", inp("heXmax", m.xMax, "number", `step="any" placeholder="${r1(hs.x[hs.x.length - 1])}"`))}</div>
        <div class="fe-grid2">${field("Thickness min", inp("heYmin", m.yMin, "number", `step="any" placeholder="${r1(hs.y[0])}"`))}${field("Thickness max", inp("heYmax", m.yMax, "number", `step="any" placeholder="${r1(hs.y[hs.y.length - 1])}"`))}</div>
        <div class="fe-grid2">${field("Ticks", `<select id="heTk">${opt([["in", "Inside"], ["out", "Outside"]], m.ticks)}</select>`)}<span></span></div>
        <div class="fe-grid2">${chk("heMir", m.mirror, "Ticks on all four sides")}${chk("heMin", m.minor, "Minor ticks")}</div></details>
      <details open><summary>Lines on the map</summary>
        <div class="fe-curves">${hs.overlays.map(ovRow).join("")}</div>
        ${chk("heCl", m.contourLabels, "Label the contour lines on the map")}
        <small class="fe-hint">Width in points. A line that the map does not reach is skipped (see the note under the preview).</small></details>`;
    bind();
  }

  function bind() {
    const S = $("#heSide");
    S.querySelectorAll("input, select").forEach((el) => el.addEventListener(el.tagName === "SELECT" || el.type === "checkbox" || el.type === "color" ? "change" : "input", () => {
      if (el.id === "hePre") {
        const p = PRESETS[el.value];
        m.preset = el.value;
        if (p && p.w) { m.w = p.w; m.h = Math.round(p.w * 0.6 * 10) / 10; m.font = fonts.includes(p.font) ? p.font : m.font; m.pt = p.pt; }
        side();
        return schedule();
      }
      read();
      const row = el.closest(".fe-curve");
      if (row) row.classList.toggle("off", !row.querySelector('[data-k="on"]').checked);
      schedule();
    }));
  }

  function read() {
    const v = (id) => $(`#${id}`)?.value, c = (id) => !!$(`#${id}`)?.checked;
    if (!$("#heW")) return;
    m.w = num(v("heW")) ?? m.w; m.h = num(v("heH")) ?? m.h; m.font = v("heFont") || m.font; m.pt = num(v("hePt")) ?? m.pt;
    m.xLabel = v("heXl"); m.yLabel = v("heYl"); m.barLabel = v("heBl"); m.panel = v("hePanel"); m.title = v("heTitle"); m.showTitle = c("heShowT");
    m.cmap = v("heCm"); m.shading = v("heSh"); m.vmin = num(v("heVmin")); m.vmax = num(v("heVmax")); m.cbar = v("heCb");
    m.cbarTicks = num(v("heCbt")) ?? 6; m.reverse = c("heRev");
    m.xMin = num(v("heXmin")); m.xMax = num(v("heXmax")); m.yMin = num(v("heYmin")); m.yMax = num(v("heYmax"));
    m.ticks = v("heTk"); m.mirror = c("heMir"); m.minor = c("heMin"); m.contourLabels = c("heCl");
    m.format = v("heFmt") || m.format; m.dpi = num(v("heDpi")) ?? m.dpi;
    $("#heSide").querySelectorAll(".fe-curve").forEach((row) => {
      const e = m.overlays.find((o) => o.id === row.dataset.id);
      e.on = row.querySelector('[data-k="on"]').checked;
      e.color = row.querySelector('[data-k="color"]').value;
      e.ls = row.querySelector('[data-k="ls"]').value;
      e.lw = num(row.querySelector('[data-k="lw"]').value) ?? e.lw;
    });
  }

  function schedule() { clearTimeout(timer); timer = setTimeout(preview, 300); }

  async function preview() {
    read();
    const my = ++seq, stage = $("#heStage");
    if (!stage) return;
    const pw = stage.clientWidth - 24, ph = stage.clientHeight - 24;
    const pxmm = 96 / 25.4, fit = Math.min(pw / (m.w * pxmm), ph / (m.h * pxmm), 2.5);
    const dpi = Math.round(Math.min(Math.max(96 * fit * (window.devicePixelRatio || 1), 60), 300));
    $("#heBusy").hidden = false;
    try {
      const { blob, notes } = await draw(specOf(hs, m), "png", dpi, false, hs.file);
      if (my !== seq || !$("#heImg")) return;
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      previewUrl = URL.createObjectURL(blob);
      const img = $("#heImg");
      img.style.width = `${m.w * pxmm * fit}px`;
      img.src = previewUrl;
      $("#heInfo").innerHTML = `<span>${r1(m.w)} × ${r1(m.h)} mm (${(m.w / 25.4).toFixed(2)} × ${(m.h / 25.4).toFixed(2)} in)</span>
        <span>${esc(m.font)} ${m.pt} pt</span><span>shown at ${Math.round(fit * 100)} % of print size</span>${notes ? `<b class="fe-err">${esc(notes)}</b>` : ""}`;
    } catch (err) {
      if (my === seq && $("#heInfo")) $("#heInfo").innerHTML = `<b class="fe-err">${esc(err.message)}</b>`;
    } finally {
      if (my === seq && $("#heBusy")) $("#heBusy").hidden = true;
    }
  }

  $("#heSave").onclick = async () => {
    read();
    const b = $("#heSave");
    b.disabled = true; b.textContent = "Saving…";
    const ext = m.format === "tiff" ? "tif" : m.format;
    try {
      const { blob, notes } = await draw(specOf(hs, m), m.format, m.dpi, true, hs.file);
      saveBlob(blob, `${hs.file}.${ext}`);
      $("#heInfo").insertAdjacentHTML("beforeend", `<span class="fe-ok">Saved ${esc(hs.file)}.${ext}${["pdf", "eps", "svg"].includes(m.format) ? ` (vector axes and text, map at ${m.dpi} dpi)` : ` (${m.dpi} dpi)`}</span>`);
      if (notes) $("#heInfo").insertAdjacentHTML("beforeend", `<b class="fe-err">${esc(notes)}</b>`);
    } catch (err) {
      $("#heInfo").insertAdjacentHTML("beforeend", `<b class="fe-err">${esc(err.message)}</b>`);
    } finally {
      b.disabled = false; b.textContent = "Save figure";
    }
  };
  $("#heReset").onclick = () => { EDITS.delete(hs.file); Object.assign(m, modelOf(hs)); side(); schedule(); };
  ["#heFmt", "#heDpi"].forEach((s) => $(s).addEventListener("change", read));

  side();
  fetch("/api/figure/fonts").then((r) => r.json()).then((d) => {
    fonts = d.fonts || fonts;
    if (!fonts.includes(m.font)) m.font = fonts.includes("Arial") ? "Arial" : fonts[0];
    side();
    schedule();
  }).catch(() => schedule());
}
