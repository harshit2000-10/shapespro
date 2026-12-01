// ShapeSpro figure editor: turns any line chart into a figure for a paper, thesis or slide.
//
//   openFigureEditor(spec)   spec is the chartCard spec (charts.js) of the chart the edit button sits on
//
// The editor keeps a "figure" model (size in mm, font, labels, limits, ticks, grid, legend and one style per
// curve) and asks the server to draw it with matplotlib (POST /api/figure, shapespro/figure.py), so the preview
// is exactly the file that is saved: PDF, EPS or SVG (vector, fonts embedded) or TIFF / PNG at 300-1200 dpi.
// The style part of the model (size, font, grid, legend, palette, export) is remembered for the next figure.

const STYLE_KEY = "shapespro.figstyle.v1";
const EDITS = new Map();                         // per chart (spec.file): the labels and styles edited this session

export const PRESETS = {
  "ieee1": { name: "IEEE · single column (88.9 mm)", w: 88.9, h: 66, font: "Times New Roman", pt: 8 },
  "ieee2": { name: "IEEE · double column (181 mm)", w: 181, h: 90, font: "Times New Roman", pt: 8 },
  "els1": { name: "Elsevier · single column (90 mm)", w: 90, h: 68, font: "Arial", pt: 8 },
  "els15": { name: "Elsevier · 1.5 column (140 mm)", w: 140, h: 90, font: "Arial", pt: 8 },
  "els2": { name: "Elsevier · double column (190 mm)", w: 190, h: 100, font: "Arial", pt: 8 },
  "nat1": { name: "Nature · single column (89 mm)", w: 89, h: 67, font: "Arial", pt: 7 },
  "nat2": { name: "Nature · double column (183 mm)", w: 183, h: 95, font: "Arial", pt: 7 },
  "acs1": { name: "ACS · single column (82.5 mm)", w: 82.5, h: 62, font: "Arial", pt: 8 },
  "thesis": { name: "Thesis / report (150 mm)", w: 150, h: 100, font: "Times New Roman", pt: 11 },
  "slide": { name: "Slide 16:9 (240 mm)", w: 240, h: 135, font: "Arial", pt: 16 },
  "custom": { name: "Custom size" },
};

// Okabe & Ito (2008): distinguishable with every common colour-vision deficiency, and in greyscale by lightness order
const OKABE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#F0E442"];
const GREYS = ["#000000", "#555555", "#888888", "#333333", "#777777", "#AAAAAA"];
const STYLES = ["solid", "dashed", "dotted", "dashdot", "longdash"];
const MARKS = ["none", "circle", "square", "triangle", "diamond", "down", "cross", "plus", "star"];
const LEGEND = [["best", "Inside, best place"], ["upper right", "Inside, top right"], ["upper left", "Inside, top left"],
  ["lower right", "Inside, bottom right"], ["lower left", "Inside, bottom left"], ["center right", "Inside, right"],
  ["outside top", "Above the plot"], ["outside right", "Right of the plot"], ["none", "No legend"]];
const FORMATS = [["pdf", "PDF · vector (LaTeX, Word)"], ["eps", "EPS · vector (older journals)"], ["svg", "SVG · vector (Inkscape, Illustrator)"],
  ["tiff", "TIFF · raster, LZW (journal upload)"], ["png", "PNG · raster (slides, web)"]];

const esc = (t) => String(t ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const r1 = (v) => Math.round(v * 10) / 10;
const load = () => { try { return JSON.parse(localStorage.getItem(STYLE_KEY) || "null"); } catch { return null; } };
const save = (v) => { try { localStorage.setItem(STYLE_KEY, JSON.stringify(v)); return true; } catch { return false; } };

function dashToStyle(d) {
  if (!d || d === "none") return "solid";
  const n = String(d).trim().split(/[\s,]+/).map(Number);
  if (n.length >= 4) return "dashdot";
  return n[0] <= 2.5 ? "dotted" : "dashed";
}
const unitOf = (u) => (u || "").trim();

function defaultStyle() {
  return { preset: "ieee1", w: 88.9, h: 66, font: "Times New Roman", pt: 8, grid: "major", ticks: "in", mirror: true, minor: true,
    frame: 0.6, legend: { loc: "best", frame: true, ncol: 1, scale: 0.9 }, palette: "keep", format: "pdf", dpi: 600,
    background: "white", math: true };
}

// the figure model from a chart spec, with this session's edits of the same chart and the remembered style
function modelOf(spec) {
  const st = Object.assign(defaultStyle(), load() || {});
  const y = spec.y || {}, x = spec.x || {}, y2 = spec.y2;
  const step = (ax) => (ax.ticks && ax.ticks.length > 2 && !ax.tickLabels ? r1((ax.ticks[ax.ticks.length - 1] - ax.ticks[0]) / (ax.ticks.length - 1) * 1000) / 1000 : ax.step ?? "");
  const yu = unitOf(y.unit);
  const m = {
    file: (spec.file || "figure.png").replace(/\.png$/i, ""),
    title: spec.title || "", show_title: false, panel: "",
    x: { label: x.label || "", min: x.min, max: x.max, step: step(x), log: false },
    y: { label: y.label || (spec.title || "") + (yu ? ` (${yu})` : ""), min: y.min, max: y.max, step: y.step ?? "", log: false },
    y2: y2 ? { label: y2.label || spec.series.filter((s) => s.axis === 2 && s.label).map((s) => s.label.replace(/\s*\((right|right axis)\)\s*$/i, "").replace(/,?\s*right$/i, "")).join(", "), min: y2.min, max: y2.max, step: y2.step ?? "", log: false } : null,
    series: spec.series.map((s, i) => ({
      key: i, label: s.label || "", x: s.x, y: s.y, axis: s.axis === 2 ? 2 : 1, jump: !!s.jump,
      color: s.color || "#000000", orig: s.color || "#000000", lw: r1(Math.max(0.5, (s.w || 2) * 0.55)), ls: dashToStyle(s.dash),
      origLs: dashToStyle(s.dash), marker: s.marker ? "circle" : "none", ms: 3.5, every: 1, visible: s.tip !== false || !!s.label,
      legend: !!s.label,
    })),
    areas: (spec.areas || []).map((a) => ({ x: a.x, lo: a.lo, hi: a.hi, color: a.color, alpha: a.opacity ?? 0.18, label: a.label || "", axis: a.axis, visible: true })),
    band: spec.band ? { lo: spec.band.lo, hi: spec.band.hi, label: spec.band.label || "", show: true } : null,
    style: st,
  };
  const prev = EDITS.get(m.file);
  if (prev && prev.series.length === m.series.length) {         // same chart again: keep the text and curve edits
    m.title = prev.title; m.show_title = prev.show_title; m.panel = prev.panel;
    ["x", "y", "y2"].forEach((k) => { if (m[k] && prev[k]) Object.assign(m[k], prev[k]); });
    m.series.forEach((s, i) => Object.assign(s, prev.series[i], { x: s.x, y: s.y }));
    m.extra = prev.extra || [];
  }
  m.extra = m.extra || [];
  if (!prev) applyPalette(m, st.palette);
  return m;
}

function applyPalette(m, pal) {
  const all = [...m.series, ...m.extra];
  all.forEach((s, i) => {
    if (pal === "keep") { s.color = s.orig; s.ls = s.origLs; }
    else if (pal === "okabe") { s.color = OKABE[i % OKABE.length]; s.ls = s.origLs; }
    else if (pal === "bw") { s.color = "#000000"; s.ls = STYLES[i % STYLES.length]; if (all.length > STYLES.length) s.marker = MARKS[1 + (i % (MARKS.length - 1))]; }
    else if (pal === "grey") { s.color = GREYS[i % GREYS.length]; s.ls = STYLES[i % STYLES.length]; }
  });
  m.areas.forEach((a) => { if (pal === "bw" || pal === "grey") a.color = "#777777"; });
}

// what the server draws
function specOf(m) {
  const st = m.style, num = (v) => (v === "" || v === null || v === undefined || !isFinite(+v) ? null : +v);
  const ax = (a) => a && { label: a.label, min: num(a.min), max: num(a.max), step: num(a.step), log: !!a.log, minor: st.minor };
  return {
    width_mm: +st.w, height_mm: +st.h, font: st.font, font_pt: +st.pt, title: m.title, show_title: m.show_title, panel: m.panel,
    x: ax(m.x), y: ax(m.y), y2: m.y2 ? ax(m.y2) : null, grid: st.grid, ticks: st.ticks, mirror: st.mirror, frame_pt: +st.frame,
    legend: { loc: st.legend.loc, frame: st.legend.frame, ncol: +st.legend.ncol }, legend_scale: +st.legend.scale,
    math: st.math, background: st.background,
    band: m.band, areas: m.areas,
    series: [...m.series, ...m.extra].map((s) => ({ x: s.x, y: s.y, axis: s.axis, jump: s.jump, label: s.label, legend: s.legend && !!s.label,
      color: s.color, lw: +s.lw, ls: s.ls, marker: s.marker, ms: +s.ms, mark_every: +s.every, visible: s.visible, line: s.ls !== "none" })),
  };
}

async function draw(spec, format, dpi, download, file) {
  const r = await fetch("/api/figure", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ spec, format, dpi, download, file }) });
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).error || msg; } catch { /* not JSON */ }
    throw new Error(msg);
  }
  return { blob: await r.blob(), notes: r.headers.get("X-Figure-Notes") || "" };
}

function saveBlob(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}

function csvOf(m) {
  const ss = [...m.series, ...m.extra].filter((s) => s.visible);
  const q = (t) => `"${String(t).replace(/"/g, '""')}"`;
  const same = ss.every((s) => s.x.length === ss[0].x.length && s.x.every((v, i) => v === ss[0].x[i]));
  const val = (v) => (v === null || v === undefined || !isFinite(v) ? "" : String(v));
  if (same && ss.length) {
    const rows = [[q(m.x.label), ...ss.map((s) => q(s.label || "curve"))].join(",")];
    ss[0].x.forEach((xv, i) => rows.push([val(xv), ...ss.map((s) => val(s.y[i]))].join(",")));
    return rows.join("\r\n");
  }
  const n = Math.max(...ss.map((s) => s.x.length));
  const rows = [ss.flatMap((s) => [q(`${s.label || "curve"}: ${m.x.label}`), q(s.label || "curve")]).join(",")];
  for (let i = 0; i < n; i++) rows.push(ss.flatMap((s) => [val(s.x[i]), val(s.y[i])]).join(","));
  return rows.join("\r\n");
}

// measured or reference data to overlay: text with an x column and one or more y columns (comma, tab, semicolon or spaces)
function parseColumns(text) {
  const lines = text.split(/\r?\n/).map((l) => l.trim()).filter((l) => l && !/^[#%!]/.test(l));
  const split = (l) => l.split(/[,;\t]|\s+/).filter((c) => c !== "");
  let head = null;
  const rows = [];
  lines.forEach((l) => {
    const c = split(l), v = c.map(Number);
    if (v.every((x) => isFinite(x))) rows.push(v);
    else if (!rows.length) head = c;
  });
  if (!rows.length || rows[0].length < 2) throw new Error("no numeric columns found (need x and at least one y column)");
  const nc = Math.min(...rows.map((r) => r.length));
  return Array.from({ length: nc - 1 }, (_, k) => ({ x: rows.map((r) => r[0]), y: rows.map((r) => r[k + 1]), name: head?.[k + 1] }));
}

// ------------------------------------------------------------------ the dialog
const opt = (list, cur) => list.map(([v, t]) => `<option value="${esc(v)}" ${String(v) === String(cur) ? "selected" : ""}>${esc(t)}</option>`).join("");
const field = (label, html, hint) => `<label class="fe-f"><span>${label}</span>${html}${hint ? `<small>${hint}</small>` : ""}</label>`;
const inp = (id, v, type = "text", extra = "") => `<input id="${id}" type="${type}" value="${esc(v ?? "")}" ${extra}>`;
const chk = (id, on, text) => `<label class="fe-c"><input id="${id}" type="checkbox" ${on ? "checked" : ""}> ${text}</label>`;

export function openFigureEditor(chartSpec) {
  const host = document.getElementById("dialogHost") || document.body;
  const m = modelOf(chartSpec);
  let fonts = [m.style.font];
  let previewUrl = null, timer = null, seq = 0;

  host.innerHTML = `<div class="scrim" id="scrim"><div class="dialog fe" role="dialog" aria-modal="true" aria-labelledby="fe-t">
    <div class="fe-head"><div><h2 id="fe-t">Figure editor</h2><span>${esc(chartSpec.title || "")} · edit for a paper, thesis or slide · exact preview of the saved file</span></div>
      <button type="button" class="btn-icon" id="feClose" aria-label="Close the figure editor">✕</button></div>
    <div class="fe-body"><div class="fe-side" id="feSide"></div>
      <div class="fe-view"><div class="fe-stage" id="feStage"><img id="feImg" alt="Preview of the figure"><div class="fe-busy" id="feBusy">Drawing…</div></div>
        <div class="fe-info" id="feInfo"></div></div></div>
    <div class="foot fe-foot">
      <div class="fe-out">${field("Format", `<select id="feFmt">${opt(FORMATS, m.style.format)}</select>`)}
        ${field("Resolution", `<select id="feDpi">${opt([[300, "300 dpi"], [600, "600 dpi"], [1200, "1200 dpi (line art)"]], m.style.dpi)}</select>`)}
        ${field("Background", `<select id="feBg">${opt([["white", "White"], ["transparent", "Transparent"]], m.style.background)}</select>`)}</div>
      <button type="button" class="btn btn-sec" id="feCsv">Data (CSV)</button>
      <button type="button" class="btn btn-sec" id="feStyle" title="Use this size, font, grid, legend and palette for every figure you open">Save style as default</button>
      <button type="button" class="btn btn-pri" id="feSave">Save figure</button></div></div></div>`;

  const $ = (s) => host.querySelector(s);
  const close = () => {
    const sc = $("#scrim");
    if (!sc) return;
    EDITS.set(m.file, m);
    sc.classList.add("out");
    setTimeout(() => { sc.remove(); if (previewUrl) URL.revokeObjectURL(previewUrl); }, 160);
  };
  $("#feClose").onclick = close;
  $("#scrim").addEventListener("click", (e) => { if (e.target.id === "scrim") close(); });

  function side() {
    const st = m.style, y2 = m.y2;
    const axisRow = (k, a, name) => `<div class="fe-grid4">${field(`${name} min`, inp(`fe-${k}-min`, a.min, "number", 'step="any"'))}
      ${field(`${name} max`, inp(`fe-${k}-max`, a.max, "number", 'step="any"'))}${field("Tick step", inp(`fe-${k}-step`, a.step, "number", 'step="any" placeholder="auto"'))}
      <label class="fe-c fe-log"><input id="fe-${k}-log" type="checkbox" ${a.log ? "checked" : ""}> log</label></div>`;
    const all = [...m.series, ...m.extra];
    const curve = (s, i) => `<div class="fe-curve ${s.visible ? "" : "off"}" data-i="${i}">
      <div class="fe-cr1"><input type="checkbox" data-k="visible" ${s.visible ? "checked" : ""} aria-label="Show this curve">
        <input type="color" data-k="color" value="${esc(s.color)}" aria-label="Colour">
        <input type="text" data-k="label" value="${esc(s.label)}" placeholder="(no legend entry)" aria-label="Legend text">
        ${i >= m.series.length ? `<button type="button" class="btn-icon" data-del="${i}" aria-label="Remove this curve">✕</button>` : ""}</div>
      <div class="fe-cr2"><select data-k="ls" aria-label="Line style">${opt([...STYLES.map((v) => [v, v]), ["none", "no line"]], s.ls)}</select>
        <input type="number" data-k="lw" value="${s.lw}" min="0.1" max="6" step="0.1" aria-label="Line width (pt)" title="Line width (pt)">
        <select data-k="marker" aria-label="Marker">${opt(MARKS.map((v) => [v, v === "none" ? "no marker" : v]), s.marker)}</select>
        <input type="number" data-k="ms" value="${s.ms}" min="0.5" max="20" step="0.5" aria-label="Marker size (pt)" title="Marker size (pt)">
        <input type="number" data-k="every" value="${s.every}" min="1" max="500" step="1" aria-label="Marker on every n-th point" title="Marker on every n-th point">
        ${y2 ? `<select data-k="axis" aria-label="Axis">${opt([[1, "left"], [2, "right"]], s.axis)}</select>` : ""}</div></div>`;
    $("#feSide").innerHTML = `
      <details open><summary>Size and font</summary>
        ${field("Journal layout", `<select id="fePreset">${opt(Object.entries(PRESETS).map(([k, p]) => [k, p.name]), st.preset)}</select>`, "Typical column widths; check your journal's author guide.")}
        <div class="fe-grid2">${field("Width (mm)", inp("feW", st.w, "number", 'min="20" max="400" step="0.1"'))}${field("Height (mm)", inp("feH", st.h, "number", 'min="20" max="400" step="0.1"'))}</div>
        <div class="fe-grid2">${field("Font", `<select id="feFont">${opt(fonts.map((f) => [f, f]), st.font)}</select>`)}${field("Font size (pt)", inp("fePt", st.pt, "number", 'min="4" max="36" step="0.5"'))}</div>
        ${chk("feMath", st.math, "Typeset symbols as math (S₁₁ → <i>S</i><sub>11</sub>, ε′ → <i>ε</i>′)")}</details>
      <details open><summary>Text</summary>
        ${field("Axis label x", inp("feXl", m.x.label))}${field("Axis label y", inp("feYl", m.y.label))}${y2 ? field("Axis label right", inp("feY2l", y2.label)) : ""}
        <div class="fe-grid2">${field("Panel label", inp("fePanel", m.panel, "text", 'placeholder="(a)"'))}${field("Title", inp("feTitle", m.title))}</div>
        ${chk("feShowT", m.show_title, "Show the title on the figure (most journals put it in the caption instead)")}
        <small class="fe-hint">LaTeX math works between $ signs, e.g. $\\varepsilon_r$ or $|S_{21}|^2$.</small></details>
      <details open><summary>Axes, ticks and grid</summary>
        ${axisRow("x", m.x, "x")}${axisRow("y", m.y, "y")}${y2 ? axisRow("y2", y2, "Right") : ""}
        <div class="fe-grid2">${field("Grid", `<select id="feGrid">${opt([["none", "None"], ["major", "Major"], ["both", "Major + minor"]], st.grid)}</select>`)}
          ${field("Ticks", `<select id="feTicks">${opt([["in", "Inside"], ["out", "Outside"]], st.ticks)}</select>`)}</div>
        <div class="fe-grid2">${chk("feMirror", st.mirror, "Ticks on all four sides")}${chk("feMinor", st.minor, "Minor ticks")}</div>
        ${field("Frame and tick width (pt)", inp("feFrame", st.frame, "number", 'min="0.2" max="3" step="0.1"'))}</details>
      <details open><summary>Curves</summary>
        ${field("Colours", `<select id="fePal">${opt([["keep", "As in ShapeSpro"], ["okabe", "Colour-blind safe (Okabe–Ito)"], ["grey", "Greyscale + line styles"], ["bw", "Black + line styles (print)"]], st.palette)}</select>`)}
        <div class="fe-curves">${all.map(curve).join("")}</div>
        <small class="fe-hint">Width and marker size in points; the last number is “marker on every n-th point”.</small>
        ${m.areas.map((a, i) => chk(`feArea${i}`, a.visible, `Shaded area: ${esc(a.label || "range")}`)).join("")}
        ${m.band ? chk("feBand", m.band.show, `Shaded band: ${esc(m.band.label)}`) : ""}
        <label class="btn btn-sec fe-add">Add measured / reference data… <input type="file" id="feAdd" accept=".csv,.txt,.dat,.tsv,.s2p,.s1p" hidden></label>
        <small class="fe-hint">A text file with x in the first column (same unit as the x axis) and one or more y columns.</small></details>
      <details open><summary>Legend</summary>
        <div class="fe-grid2">${field("Position", `<select id="feLeg">${opt(LEGEND, st.legend.loc)}</select>`)}${field("Columns", inp("feNcol", st.legend.ncol, "number", 'min="1" max="8" step="1"'))}</div>
        <div class="fe-grid2">${chk("feLegF", st.legend.frame, "Frame around the legend")}${field("Legend text size", `<select id="feLegS">${opt([[0.75, "75 %"], [0.9, "90 %"], [1, "100 %"]], st.legend.scale)}</select>`)}</div></details>`;
    bind();
  }

  const val = (id) => $(`#${id}`)?.value;
  const on = (id) => !!$(`#${id}`)?.checked;
  function readAll() {
    const st = m.style;
    st.preset = val("fePreset"); st.w = +val("feW"); st.h = +val("feH"); st.font = val("feFont"); st.pt = +val("fePt"); st.math = on("feMath");
    m.x.label = val("feXl"); m.y.label = val("feYl"); if (m.y2) m.y2.label = val("feY2l");
    m.panel = val("fePanel"); m.title = val("feTitle"); m.show_title = on("feShowT");
    [["x", m.x], ["y", m.y], ["y2", m.y2]].forEach(([k, a]) => { if (!a) return; a.min = val(`fe-${k}-min`); a.max = val(`fe-${k}-max`); a.step = val(`fe-${k}-step`); a.log = on(`fe-${k}-log`); });
    st.grid = val("feGrid"); st.ticks = val("feTicks"); st.mirror = on("feMirror"); st.minor = on("feMinor"); st.frame = +val("feFrame");
    st.legend = { loc: val("feLeg"), ncol: +val("feNcol") || 1, frame: on("feLegF"), scale: +val("feLegS") };
    st.format = val("feFmt"); st.dpi = +val("feDpi"); st.background = val("feBg");
    m.areas.forEach((a, i) => { a.visible = on(`feArea${i}`); });
    if (m.band) m.band.show = on("feBand");
    const all = [...m.series, ...m.extra];
    host.querySelectorAll(".fe-curve").forEach((row) => {
      const s = all[+row.dataset.i];
      row.querySelectorAll("[data-k]").forEach((el) => {
        const k = el.dataset.k;
        s[k] = el.type === "checkbox" ? el.checked : (["lw", "ms", "every", "axis"].includes(k) ? +el.value : el.value);
      });
      row.classList.toggle("off", !s.visible);
    });
  }

  function bind() {
    host.querySelectorAll("[data-del]").forEach((b) => b.addEventListener("click", () => {
      readAll(); m.extra.splice(+b.dataset.del - m.series.length, 1); side(); schedule();
    }));
  }
  function bindOnce() {
    $("#feSide").addEventListener("input", (e) => {
      if (e.target.id === "feW" || e.target.id === "feH") $("#fePreset").value = "custom";
      if (e.target.id === "fePt" || e.target.id === "feFont") $("#fePreset").value = "custom";
      schedule();
    });
    $("#feSide").addEventListener("change", (e) => {
      if (e.target.id === "fePreset") {
        const p = PRESETS[e.target.value];
        if (p.w) { $("#feW").value = p.w; $("#feH").value = p.h; $("#fePt").value = p.pt; if (fonts.includes(p.font)) $("#feFont").value = p.font; }
      }
      if (e.target.id === "fePal") { readAll(); m.style.palette = e.target.value; applyPalette(m, e.target.value); side(); }
      if (e.target.id === "feAdd" && e.target.files[0]) addFile(e.target.files[0]);
      schedule();
    });
  }

  async function addFile(file) {
    try {
      const cols = parseColumns(await file.text());
      readAll();
      const base = file.name.replace(/\.[^.]+$/, "");
      cols.slice(0, 6).forEach((c, k) => {
        const i = m.series.length + m.extra.length;
        const color = m.style.palette === "bw" ? "#000000" : OKABE[(i + 3) % OKABE.length];
        m.extra.push({ key: `x${i}`, label: c.name || (cols.length > 1 ? `${base} ${k + 1}` : base), x: c.x, y: c.y, axis: 1, jump: false,
          color, orig: color, lw: 0.8, ls: "none", origLs: "none", marker: MARKS[1 + (k % 4)], ms: 3, every: Math.max(1, Math.round(c.x.length / 25)), visible: true, legend: true });
      });
      side();
      schedule();
    } catch (err) {
      $("#feInfo").innerHTML = `<b class="fe-err">Could not read ${esc(file.name)}: ${esc(err.message)}</b>`;
    }
  }

  function schedule() { clearTimeout(timer); timer = setTimeout(preview, 280); }

  async function preview() {
    readAll();
    const my = ++seq, stage = $("#feStage");
    if (!stage) return;
    const pw = stage.clientWidth - 24, ph = stage.clientHeight - 24;
    const pxmm = 96 / 25.4, fit = Math.min(pw / (m.style.w * pxmm), ph / (m.style.h * pxmm), 2.5);
    const dpi = Math.round(Math.min(Math.max(96 * fit * (window.devicePixelRatio || 1), 60), 400));
    $("#feBusy").hidden = false;
    try {
      const { blob, notes } = await draw(specOf(m), "png", dpi, false, m.file);
      if (my !== seq || !$("#feImg")) return;
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      previewUrl = URL.createObjectURL(blob);
      const img = $("#feImg");
      img.style.width = `${m.style.w * pxmm * fit}px`;            // print size × zoom, whatever the drawing dpi
      img.src = previewUrl;
      const pct = Math.round(fit * 100);
      $("#feInfo").innerHTML = `<span>${r1(m.style.w)} × ${r1(m.style.h)} mm (${(m.style.w / 25.4).toFixed(2)} × ${(m.style.h / 25.4).toFixed(2)} in)</span>
        <span>${esc(m.style.font)} ${m.style.pt} pt</span><span>shown at ${pct} % of print size</span>${notes ? `<b class="fe-err">${esc(notes)}</b>` : ""}`;
    } catch (err) {
      if (my === seq && $("#feInfo")) $("#feInfo").innerHTML = `<b class="fe-err">${esc(err.message)}</b>`;
    } finally {
      if (my === seq && $("#feBusy")) $("#feBusy").hidden = true;
    }
  }

  $("#feSave").onclick = async () => {
    readAll();
    const b = $("#feSave");
    b.disabled = true;
    b.textContent = "Saving…";
    try {
      const fmt = m.style.format;
      const { blob, notes } = await draw(specOf(m), fmt, m.style.dpi, true, m.file);
      saveBlob(blob, `${m.file}.${fmt === "tiff" ? "tif" : fmt}`);
      $("#feInfo").insertAdjacentHTML("beforeend", `<span class="fe-ok">Saved ${esc(m.file)}.${fmt === "tiff" ? "tif" : fmt}${["pdf", "eps", "svg"].includes(fmt) ? " (vector, fonts embedded)" : ` (${m.style.dpi} dpi)`}</span>`);
      if (notes) $("#feInfo").insertAdjacentHTML("beforeend", `<b class="fe-err">${esc(notes)}</b>`);
    } catch (err) {
      $("#feInfo").insertAdjacentHTML("beforeend", `<b class="fe-err">${esc(err.message)}</b>`);
    } finally {
      b.disabled = false;
      b.textContent = "Save figure";
    }
  };
  $("#feCsv").onclick = () => { readAll(); saveBlob(new Blob([csvOf(m)], { type: "text/csv" }), `${m.file}.csv`); };
  $("#feStyle").onclick = () => {
    readAll();
    const ok = save(m.style);
    $("#feInfo").insertAdjacentHTML("beforeend", ok ? `<span class="fe-ok">Style saved: new figures open with it.</span>` : `<b class="fe-err">This browser does not allow saving the style.</b>`);
  };
  ["#feFmt", "#feDpi", "#feBg"].forEach((s) => $(s).addEventListener("change", () => { readAll(); if (s === "#feBg") schedule(); }));

  side();
  bindOnce();
  fetch("/api/figure/fonts").then((r) => r.json()).then((d) => {
    fonts = d.fonts || fonts;
    if (!fonts.includes(m.style.font)) m.style.font = fonts.includes("Arial") ? "Arial" : fonts[0];
    readAll();
    side();
    schedule();
  }).catch(() => schedule());
  window.addEventListener("resize", schedule, { passive: true });
  new MutationObserver((_, obs) => { if (!host.querySelector(".fe")) { window.removeEventListener("resize", schedule); obs.disconnect(); } })
    .observe(host, { childList: true, subtree: true });
  $("#feClose").focus();
}
