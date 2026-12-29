// ShapeSpro batch, two kinds, compared in the same results table and charts:
//  - many materials: the same study run once per material (up to 10). Everything set in steps 1-5 stays as it
//    is; only one material of the project (the "target", e.g. the lattice solid) takes the ε and μ of each row
//    (POST /api/batch; the server checks every study before the first starts).
//  - many shapes: up to 10 files (a folder) with one material and simulation settings of their own (waveguide,
//    band, mesh, solver; copied from steps 3-5 and editable here). The files are uploaded
//    (POST /api/batch/shapes/upload), then the server takes them one at a time, in order: analyse, fix (repair,
//    check again) and simulate file 1, then file 2, ... one run per file named after it (POST /api/batch/shapes,
//    shapebatch.py).
// Batches are kept in batches/<id>.json; each study is an ordinary run in the run history.

import { chartCard, niceAxis, freqAxis } from "./charts.js";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (t) => String(t ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#7C3AED", "#000000", "#B91C1C", "#64748B"];
const KEY = "shapespro.batch.v1";
const MAX = 10;

const B = { rows: null, label: "", target: null, list: [], sel: null, pol: "TE", paste: false, timer: null, cache: {}, noRun: new Set(),
  mode: "materials", files: [], skipped: [], units: null, mat: null, srow: null,
  placement: "periodic", cells: 2, accept: true, slabel: "", upload: null, set: null, band: null };
// the settings a shapes batch has of its own (the rest, e.g. walls and air gaps, comes from steps 3-5)
const SET_KEYS = ["a_mm", "b_mm", "f_min_ghz", "f_max_ghz", "n_freq", "ports", "floquet_guide", "wg_symmetry", "mesher", "order",
  "elements_per_cell", "averaging", "mesh_fit", "port_modes", "threads", "adaptive", "adaptive_delta_s", "adaptive_max_passes",
  "adaptive_refine_pct", "fast_sweep", "field_maps", "convergence", "check_metal_backed", "check_points", "compute", "out_of_core"];
const FILE_EXT = [".stl", ".obj", ".ply", ".off", ".glb", ".gltf", ".3mf", ".step", ".stp", ".iges", ".igs", ".brep"];
let X = null;                                     // app context: { S, api, post, projectPayload, ... }

function load() {
  try {
    const v = JSON.parse(localStorage.getItem(KEY) || "null");
    const c = v?.custom;                          // older versions kept only ε, μ and σ of a custom material
    if (v) Object.assign(B, { rows: v.rows, label: v.label || "", mode: v.mode === "shapes" ? "shapes" : "materials", mat: v.mat ?? null,
      srow: v.srow || (c ? { name: "Custom material", loss: +c.sig > 0 ? "sigma" : "complex", e1: c.e1, e2: c.e2, u1: c.u1, u2: c.u2, sig: +c.sig > 0 ? c.sig : "" } : null),
      placement: v.placement || "periodic", cells: v.cells || 2, accept: v.accept !== false, units: v.units || null,
      set: v.set && typeof v.set === "object" ? v.set : null, band: v.band || null });
  } catch { /* storage unavailable */ }
}
function save() {
  try {
    localStorage.setItem(KEY, JSON.stringify({ rows: B.rows, label: B.label, mode: B.mode, mat: B.mat, srow: B.srow,
      placement: B.placement, cells: B.cells, accept: B.accept, units: B.units, set: B.set, band: B.band }));
  } catch { /* storage unavailable */ }
}
const num = (v, d) => { const x = parseFloat(String(v).replace(",", ".")); return Number.isFinite(x) ? x : d; };
const s4 = (v) => (Number.isFinite(+v) ? String(+(+v).toPrecision(4)) : "");
const EPS0 = 8.8541878128e-12;

// A row is one material, defined as in step 2 (femsolver.study.Material): the permittivity as complex ε, loss
// tangent or conductivity σ (ε″(f) = σ/(ωε₀)); μ; a surface coating (sheet resistance, or film σ + thickness);
// and a dispersion model, taken from a project or library material or fitted here to measured data (fit).
const LOSS = [["complex", "Complex ε"], ["tand", "Loss tangent"], ["sigma", "Conductivity σ"]];
const COAT = [["none", "None"], ["rs", "Sheet resistance"], ["film", "Film σ + thickness"]];
const NUMK = ["e1", "e2", "td", "sig", "u1", "u2", "rs", "cs", "ct"];
function row(o = {}) {
  const r = { name: "", loss: "complex", e1: "", e2: "", td: "", sig: "", u1: "1", u2: "0", coat: "none", rs: "", cs: "", ct: "",
    model: null, fit: null, ...o };
  NUMK.forEach((k) => (r[k] = String(r[k] ?? "")));
  return r;
}
// a step-2 or library material as a row, with everything it carries
function rowOf(m, name) {
  const e1 = +m.eps[0], e2 = Math.abs(+(m.eps[1] ?? 0));
  return row({ name: name ?? m.name, loss: m.loss_mode || (m.sigma ? "sigma" : "complex"), e1: s4(e1), e2: s4(e2), td: e1 ? s4(e2 / e1) : "0",
    sig: m.sigma ? s4(m.sigma) : "", u1: s4(m.mu?.[0] ?? 1), u2: s4(Math.abs(m.mu?.[1] ?? 0)),
    coat: m.coating_sigma && m.coating_um ? "film" : m.coating_ohm ? "rs" : "none",
    rs: m.coating_ohm ? s4(m.coating_ohm) : "", cs: m.coating_sigma ? s4(m.coating_sigma) : "", ct: m.coating_um ? s4(m.coating_um) : "",
    model: m.model && (m.model.eps || m.model.mu) ? m.model : null, fit: m.curve ? { lib: m.name } : null });
}
// the material a row stands for (eps'' and mu'' positive; the server makes them eps' - j eps'')
function rowMat(r) {
  const e1 = num(r.e1, NaN);
  return { eps: [e1, r.loss === "tand" ? e1 * Math.abs(num(r.td, NaN)) : Math.abs(num(r.e2, 0))], mu: [num(r.u1, NaN), Math.abs(num(r.u2, 0))],
    loss_mode: r.loss, sigma: r.loss === "sigma" ? num(r.sig, NaN) : 0,
    coating_ohm: r.coat === "rs" ? num(r.rs, NaN) : 0,
    coating_sigma: r.coat === "film" ? num(r.cs, NaN) : 0, coating_um: r.coat === "film" ? num(r.ct, NaN) : 0,
    ...(r.model ? { model: r.model } : {}) };
}
function setLoss(r, mode) {                        // the loss stays the same where it can, as in step 2
  const e = rowMat(r).eps;
  if (mode === "tand") r.td = e[0] > 0 && Number.isFinite(e[1]) ? s4(e[1] / e[0]) : "";
  if (mode === "complex") r.e2 = Number.isFinite(e[1]) ? s4(e[1]) : "";
  if (mode === "sigma") { r.e2 = "0"; if (!(num(r.sig, 0) > 0)) r.sig = "1"; }   // the loss is σ/(ωε₀) alone
  r.loss = mode;
}
function setCoat(r, mode) {
  r.coat = mode;
  if (mode === "rs" && !(num(r.rs, 0) > 0)) r.rs = "377";
  if (mode === "film" && !(num(r.cs, 0) > 0)) { r.cs = "1000"; r.ct = "20"; }
}
// one line on a material: σ, coating, dispersion
function extras(m) {
  return [m.sigma ? `σ ${s4(m.sigma)} S/m` : "", m.coating_ohm ? `coated ${s4(m.coating_ohm)} Ω/□` : "",
    m.coating_sigma && m.coating_um ? `film ${s4(m.coating_sigma)} S/m × ${s4(m.coating_um)} µm` : "",
    m.model ? `dispersive${m.model.describe ? ` (${m.model.describe})` : ""}` : ""].filter(Boolean).join(" · ");
}

// materials of the project that a part uses (bodies or fill), Air excluded
function targets() {
  const used = new Set(X.S.parts.flatMap((p) => [...(p.bodies || []), p.fill || "Air"]));
  return X.S.materials.filter((m) => m.name !== "Air" && used.has(m.name));
}

function rowError(r) {
  const m = rowMat(r);
  if (!(m.eps[0] > 0)) return "ε′ must be a positive number";
  if (!(m.eps[1] >= 0)) return r.loss === "tand" ? "tan δ must be a number" : "ε″ must be a number";
  if (!(m.mu[0] > 0)) return "μ′ must be a positive number";
  if (!(m.mu[1] >= 0)) return "μ″ must be a number";
  if (r.loss === "sigma" && !(m.sigma > 0)) return "σ must be a positive number (S/m)";
  if (r.coat === "rs" && !(m.coating_ohm > 0)) return "the sheet resistance must be a positive number (Ω/□)";
  if (r.coat === "film" && !(m.coating_sigma > 0 && m.coating_um > 0)) return "the film needs a positive σ (S/m) and thickness (µm)";
  return null;
}

// rows pasted from Excel / CSV: name, ε′, ε″[, μ′, μ″[, σ]] (tab, comma or semicolon); a header line is skipped
function parsePaste(text) {
  const out = [];
  for (const line of text.split(/\r?\n/)) {
    const c = line.split(/\t|;|,(?=\s*[-+.\d])/).map((s) => s.trim()).filter((s, i, a) => s !== "" || i < a.length - 1);
    if (c.length < 2) continue;
    const named = !Number.isFinite(parseFloat(c[0]));
    const v = named ? c.slice(1) : c;
    if (!Number.isFinite(parseFloat(v[0]))) continue;          // header
    const sig = Math.abs(num(v[4], 0)), e1 = num(v[0], NaN), e2 = Math.abs(num(v[1], 0));
    out.push(row({ name: named ? c[0] : `Material ${out.length + 1}`, loss: sig > 0 ? "sigma" : "complex", e1: v[0], e2, td: e1 > 0 ? s4(e2 / e1) : "",
      u1: v[2] ?? 1, u2: Math.abs(num(v[3], 0)), sig: sig || "" }));
  }
  return out;
}

export async function renderBatch(host, ctx) {
  X = ctx;
  if (!B.rows) {
    load();
    if (!B.rows || !B.rows.length) {
      const m = targets()[0];
      B.rows = [m ? rowOf(m) : row({ name: "Material 1", e1: 2.7, e2: 0.03, td: 0.0111 })];
    }
    B.rows = B.rows.map(row);                     // rows saved by an older version: ε and μ only
  }
  const tg = targets();
  if (!tg.some((m) => m.name === B.target)) B.target = tg[0]?.name || null;
  if (X.S.flPol === "TE" || X.S.flPol === "TM") B.pol = X.S.flPol;     // the polarization chosen in Results
  try { const r = await X.api("/api/batch"); B.list = r.batches; } catch { B.list = B.list || []; }
  draw(host);
}

const kindOf = (b) => (b.kind === "shapes" ? "shapes" : b.kind === "bands" ? null : "materials");   // multi-band studies (removed in 1.18) are hidden
const modeList = () => B.list.filter((b) => kindOf(b) === B.mode);
const modeBar = () => `<div class="chips bt-mode" role="group" aria-label="Batch kind">${[["materials", "Many materials · one shape"], ["shapes", "Many shapes · one material"]].map(([k, l]) =>
  `<button type="button" data-mode="${k}" aria-pressed="${B.mode === k}" class="${B.mode === k ? "on" : ""}">${l}</button>`).join("")}</div>`;

function draw(host) {
  const ml = modeList();
  if (!B.sel || !ml.some((b) => b.id === B.sel)) B.sel = ml[0]?.id || null;
  if (B.mode === "shapes") drawShapes(host);
  else drawMaterials(host);
  $$("[data-mode]", host).forEach((b) => b.onclick = () => { B.mode = b.dataset.mode; save(); draw(host); });
  drawCharts();
  if (B.list.some((b) => b.state === "running")) batchTick(host);
}

function drawMaterials(host) {
  const { S } = X;
  const busy = S.job.state === "running" || S.job.state === "queued";
  const tg = targets(), ok = X.geomOk() && !!B.target;
  const st = S.settings;
  const bad = B.rows.map(rowError);
  const names = B.rows.map((r) => r.name.trim());
  const dup = names.map((n, i) => n && names.indexOf(n) !== i);
  const canRun = ok && !busy && B.rows.length >= 1 && B.rows.length <= MAX && bad.every((e) => !e) && !dup.some(Boolean);
  const lib = S.defaults.material_library || [];
  const cats = [...new Set(lib.map((m) => m.category))];
  const tm = tg.find((m) => m.name === B.target);
  const proj = S.materials.filter((m) => m.name !== "Air"), full = B.rows.length >= MAX;
  const coated = B.rows.some((r) => r.coat !== "none");
  const coatWarn = !coated ? "" : st.averaging !== "conforming" ? "A surface coating needs “Conforming mesh · exact walls” in step 4 (sub-cell averaging cannot represent a sheet)." : "";

  host.innerHTML = `
    ${modeBar()}
    <div class="res-head"><div style="min-width:0">
      <div class="eyebrow">Batch study · one setup, many materials</div>
      <div class="res-title"><h1>Run the same study for up to ${MAX} materials</h1></div>
      <div class="res-meta">Enter the material properties below. Geometry, waveguide, band, mesh and solver stay exactly as set in steps 1–5; the studies run one after another and every result is compared here.</div>
    </div></div>
    ${!X.geomOk() ? `<div class="alert warn"><strong>Load a shape first</strong><span>Open step 1, load or create the geometry and give it a material in step 2; then come back here.</span></div>` : ""}
    <section class="sec" aria-labelledby="bt-h1">
      <div class="sec-h"><h2 id="bt-h1">Materials to compare</h2><span>${B.rows.length} of ${MAX} rows · ε = ε′ − jε″, μ = μ′ − jμ″</span></div>
      <div class="bt-top">
        <label class="bt-f"><span class="cap">Material that changes</span>
          <span class="field sel"><select id="btTarget" ${tg.length ? "" : "disabled"}>${tg.map((m) => `<option ${m.name === B.target ? "selected" : ""}>${esc(m.name)}</option>`).join("") || "<option>none</option>"}</select></span></label>
        <label class="bt-f wide"><span class="cap">Batch name</span>
          <span class="field"><input class="sans" id="btLabel" value="${esc(B.label)}" placeholder="${esc(defaultLabel())}" maxlength="60"></span></label>
      </div>
      <div class="hint">Each row is a complete material, as in step 2: permittivity as complex ε, loss tangent or conductivity σ; μ; a surface coating; and a dispersion model (kept from a project or library material, or fitted to its measured data).${tm && (tm.model || tm.sigma || tm.coating_ohm || tm.coating_sigma) ? ` ${esc(tm.name)}'s own ${[tm.model ? "dispersion model" : "", tm.sigma ? "conductivity" : "", tm.coating_ohm || tm.coating_sigma ? "coating" : ""].filter(Boolean).join(" and ")} is used only by the rows that have it.` : ""}</div>
      ${coatWarn ? `<div class="hint warn-t">${coatWarn}</div>` : ""}
      <div class="bt-scroll"><table class="keytab bt-tab bt-mat"><thead><tr><th scope="col">#</th><th scope="col">Name</th><th scope="col">Permittivity by</th><th scope="col">ε′</th><th scope="col">Loss</th><th scope="col">μ′</th><th scope="col">μ″</th><th scope="col">Surface coating</th><th scope="col">Dispersion</th><th scope="col" title="ε″/ε′ at the band centre">tan δ</th><th scope="col"><span class="sr">Remove</span></th></tr></thead>
        <tbody>${B.rows.map((r, i) => matRow(r, i, bad[i], dup[i])).join("")}
        </tbody></table></div>
      <div class="bt-tools">
        <button type="button" class="btn btn-sec" id="btAdd" ${full ? "disabled" : ""}>+ Add row</button>
        <span class="field sel bt-lib"><select id="btProj" ${full || !proj.length ? "disabled" : ""}><option value="">+ Add a project material (step 2)…</option>
          ${proj.map((m) => `<option value="${esc(m.name)}">${esc(m.name)}${extras(m) ? ` · ${esc(extras(m))}` : ""}</option>`).join("")}</select></span>
        <span class="field sel bt-lib"><select id="btLib" ${full ? "disabled" : ""}><option value="">+ Add from material library…</option>
          ${cats.map((c) => `<optgroup label="${esc(c)}">${lib.filter((m) => m.category === c).map((m) => `<option value="${esc(m.name)}">${esc(m.name)}</option>`).join("")}</optgroup>`).join("")}</select></span>
        <label class="btn btn-sec" style="cursor:pointer" title="CSV, TXT or XLSX: frequency, ε′ and tan δ or ε″ (optionally μ′, μ″)">Import data file…<input type="file" id="btImport" accept=".csv,.txt,.dat,.xlsx,.xls" hidden ${full ? "disabled" : ""}></label>
        <button type="button" class="btn btn-sec" id="btPasteBtn" aria-expanded="${B.paste}">Paste from Excel…</button>
        <button type="button" class="btn btn-sec" id="btClear" ${B.rows.length < 2 ? "disabled" : ""}>Clear rows</button>
      </div>
      ${B.paste ? `<div class="bt-paste"><label class="cap" for="btPaste">One material per line: name, ε′, ε″, μ′, μ″, σ (S/m) (μ and σ optional). Copy the cells from Excel and paste them here.</label>
        <textarea id="btPaste" rows="5" placeholder="CPLA 10%\t4.2\t0.35\nCPLA 20%\t6.8\t1.40\t1\t0\nCarbon PLA\t5.0\t0.2\t1\t0\t2.5"></textarea>
        <div class="bt-tools"><button type="button" class="btn btn-sec" id="btPasteAdd">Add these rows</button><span class="hint" id="btPasteMsg"></span></div></div>` : ""}
      <div class="bt-run">
        <div class="hint">${B.rows.length} ${B.rows.length === 1 ? "study" : "studies"} · ${`${st.a_mm} × ${st.b_mm} mm waveguide`} · ${st.f_min_ghz}–${st.f_max_ghz} GHz, ${st.n_freq} points${S.estimate?.seconds ? ` · roughly ${fmtMin(S.estimate.seconds / 60 * B.rows.length)} in all` : ""}.
          The mesh follows each material's wavelength, as in a single run.</div>
        ${busy ? `<button type="button" class="btn btn-danger" id="btStop">Stop</button>` : ""}
        <button type="button" class="btn btn-pri" id="btGo" ${canRun ? "" : "disabled"}>Run ${B.rows.length} ${B.rows.length === 1 ? "study" : "studies"}</button>
      </div>
    </section>
    ${resultsHtml()}`;
  bind(host);
}

const opts = (list, cur) => list.map(([v, l]) => `<option value="${v}" ${v === cur ? "selected" : ""}>${l}</option>`).join("");
const numIn = (i, k, v, label, ph = "") => `<input class="bt-in" data-i="${i}" data-k="${k}" value="${esc(v)}" inputmode="decimal" placeholder="${ph}" aria-label="${label}, row ${i + 1}" title="${label}">`;

function matRow(r, i, bad, dup, single = false) {
  const s = X.S.settings, fc = (+s.f_min_ghz + +s.f_max_ghz) / 2, m = rowMat(r);
  const tan = m.eps[0] > 0 ? (m.eps[1] + (m.sigma > 0 ? m.sigma / (2 * Math.PI * fc * 1e9 * EPS0) : 0)) / m.eps[0] : NaN;
  const loss = r.loss === "tand" ? numIn(i, "td", r.td, "tan δ", "tan δ")
    : r.loss === "sigma" ? `<span class="bt-u">${numIn(i, "sig", r.sig, "Conductivity σ (S/m)", "σ")}<i>S/m</i></span>`
    : numIn(i, "e2", r.e2, "ε″", "ε″");
  const coat = r.coat === "rs" ? `<span class="bt-u">${numIn(i, "rs", r.rs, "Sheet resistance (Ω/□)", "Rs")}<i>Ω/□</i></span>`
    : r.coat === "film" ? `<span class="bt-u">${numIn(i, "cs", r.cs, "Film conductivity (S/m)", "σ")}<i>S/m</i></span><span class="bt-u">${numIn(i, "ct", r.ct, "Film thickness (µm)", "t")}<i>µm</i></span>` : "";
  const disp = r.model ? `<span class="bt-chip" title="${esc(r.model.kk ? `Kramers–Kronig: ${r.model.kk}` : "dispersion model")}">${esc(r.model.describe || r.model.eps?.type || "model")}</span>
      <button type="button" class="btn-icon bt-nomod" data-i="${i}" aria-label="Use constant values, row ${i + 1}" title="Use constant values instead">×</button>`
    : r.fit ? `<button type="button" class="linkbtn bt-fit" data-i="${i}" ${B.fitting != null ? "disabled" : ""} title="Fit a causal model (auto) to this material's measured data">${B.fitting === i ? "Fitting…" : "Fit model"}</button>`
    : `<span class="bt-td">constant</span>`;
  return `<tr class="${bad || dup ? "bad" : ""}" title="${esc(bad || (dup ? "two rows have this name" : ""))}">
    <th scope="row"><span class="bt-sw" style="background:${COLORS[i % COLORS.length]}"></span>${i + 1}</th>
    <td><input class="bt-in sans" data-i="${i}" data-k="name" value="${esc(r.name)}" placeholder="Material ${i + 1}" aria-label="Name, row ${i + 1}"></td>
    <td><select class="bt-in bt-sel" data-i="${i}" data-k="loss" aria-label="Permittivity defined by, row ${i + 1}">${opts(LOSS, r.loss)}</select></td>
    <td>${numIn(i, "e1", r.e1, "ε′")}</td><td>${loss}</td>
    <td>${numIn(i, "u1", r.u1, "μ′")}</td><td>${numIn(i, "u2", r.u2, "μ″")}</td>
    <td><div class="bt-coat"><select class="bt-in bt-sel" data-i="${i}" data-k="coat" aria-label="Surface coating, row ${i + 1}">${opts(COAT, r.coat)}</select>${coat}</div></td>
    <td class="bt-disp">${disp}</td>
    <td class="bt-td">${Number.isFinite(tan) ? tan.toFixed(3) : "–"}</td>
    ${single ? "" : `<td><button type="button" class="btn-icon bt-del" data-i="${i}" aria-label="Remove row ${i + 1}" ${B.rows.length < 2 ? "disabled" : ""}>×</button></td>`}</tr>`;
}

// a dispersion model fitted to the row's measured data: a library curve or an imported file (as step 2 does)
const rowsNow = () => (B.mode === "shapes" ? [B.srow] : B.rows);
async function fitRow(host, i) {
  const r = rowsNow()[i], s = X.S.settings;
  const body = { kind: "auto", n_poles: 1, sigma: true, band_ghz: [+s.f_min_ghz, +s.f_max_ghz], ...(r.fit.lib ? { material: r.fit.lib } : r.fit) };
  B.fitting = i; draw(host);
  try {
    const f = await X.post("/api/material/fit", body);
    r.model = { eps: f.spec, describe: f.describe, kk: f.kk ? `${f.kk.verdict}, ${(f.kk.rms_rel_kk * 100).toFixed(1)} % rms` : null };
    if (f.nominal) { r.e1 = s4(f.nominal[0]); r.e2 = s4(Math.abs(f.nominal[1])); r.td = s4(Math.abs(f.nominal[1]) / f.nominal[0]); }
    X.log("OK", `Batch row ${r.name || i + 1}: dispersion model ${f.describe} (fit ${(f.rms_rel * 100).toFixed(2)} % rms${f.kk ? `, Kramers–Kronig ${f.kk.verdict}` : ""})`);
  } catch (e) { X.toast("warn", "Could not fit a model", e.message); }
  B.fitting = null; save(); draw(host);
}

async function importRow(host, file) {
  const s = X.S.settings;
  try {
    const rec = await X.api("/api/materials/import", { method: "POST", body: await file.arrayBuffer(),
      headers: { "X-Filename": encodeURIComponent(file.name), "X-Band": `${s.f_min_ghz},${s.f_max_ghz}` } });
    const r = rowOf(rec);
    const c = rec.curve;
    if (c?.f_ghz?.length > 1) r.fit = { f_ghz: c.f_ghz, eps_r: c.eps_r, eps_i: c.eps_r.map((v, k) => v * Math.abs(c.tan_d[k])) };
    B.rows.push(r);
    X.log("OK", `Batch: read ${file.name}, ε ${r.e1} − j${r.e2} (${rec.basis})`);
  } catch (e) { X.toast("warn", "Could not read the data file", e.message); }
  save(); draw(host);
}

const fmtMin = (m) => m < 1 ? "1 min" : m < 90 ? `${Math.round(m)} min` : `${(m / 60).toFixed(1)} h`;
function defaultLabel() {
  const n = X.S.shape ? X.S.shape.name.replace(/\.[a-z0-9]{2,5}$/i, "") : "batch";
  return `${n.slice(0, 40)} – materials`;
}

// the inputs of the material rows (both batch kinds); edited is called on every change
function bindRows(host, edited = () => {}) {
  $$("input.bt-in", host).forEach((el) => {
    el.oninput = () => { rowsNow()[+el.dataset.i][el.dataset.k] = el.value; edited(); save(); };
    el.onchange = () => { const at = [el.dataset.i, el.dataset.k]; draw(host); $(`.bt-in[data-i="${at[0]}"][data-k="${at[1]}"]`, host)?.focus(); };
  });
  $$("select.bt-sel", host).forEach((el) => el.onchange = () => {
    const r = rowsNow()[+el.dataset.i];
    (el.dataset.k === "loss" ? setLoss : setCoat)(r, el.value);
    edited(); save(); draw(host);
  });
  $$(".bt-fit", host).forEach((b) => b.onclick = () => fitRow(host, +b.dataset.i));
  $$(".bt-nomod", host).forEach((b) => b.onclick = () => { rowsNow()[+b.dataset.i].model = null; edited(); save(); draw(host); });
}

function bind(host) {
  bindRows(host);
  $$(".bt-del", host).forEach((b) => b.onclick = () => { B.rows.splice(+b.dataset.i, 1); save(); draw(host); });
  $("#btTarget", host).onchange = (e) => { B.target = e.target.value; draw(host); };
  $("#btLabel", host).oninput = (e) => { B.label = e.target.value; save(); };
  $("#btAdd", host).onclick = () => { B.rows.push(row({ name: `Material ${B.rows.length + 1}` })); save(); draw(host); };
  $("#btProj", host).onchange = (e) => {
    const m = X.S.materials.find((x) => x.name === e.target.value);
    if (m && B.rows.length < MAX) B.rows.push(rowOf(m));
    save(); draw(host);
  };
  $("#btLib", host).onchange = (e) => {
    const m = (X.S.defaults.material_library || []).find((x) => x.name === e.target.value);
    if (m && B.rows.length < MAX) B.rows.push(rowOf(m));
    save(); draw(host);
  };
  $("#btImport", host).onchange = (e) => { const f = e.target.files[0]; e.target.value = ""; if (f && B.rows.length < MAX) importRow(host, f); };
  $("#btPasteBtn", host).onclick = () => { B.paste = !B.paste; draw(host); if (B.paste) $("#btPaste", host)?.focus(); };
  $("#btClear", host).onclick = () => { B.rows = B.rows.slice(0, 1); save(); draw(host); };
  if ($("#btPasteAdd", host)) $("#btPasteAdd", host).onclick = () => {
    const got = parsePaste($("#btPaste", host).value);
    if (!got.length) { $("#btPasteMsg", host).textContent = "No rows found: each line needs a name and at least ε′ and ε″."; return; }
    const blank = B.rows.length === 1 && !B.rows[0].e1;
    B.rows = (blank ? [] : B.rows).concat(got).slice(0, MAX);
    B.paste = false; save(); draw(host);
  };
  $("#btGo", host).onclick = () => start(host);
  if ($("#btStop", host)) $("#btStop", host).onclick = () => X.askStop();
  bindResults(host);
  if ($("#btReuse", host)) $("#btReuse", host).onclick = () => {
    const b = B.list.find((x) => x.id === B.sel);
    B.rows = b.items.map((it) => rowOf({ eps: it.eps, mu: it.mu, ...(it.material || {}) }, it.name));
    save(); draw(host); host.closest(".scroll")?.scrollTo({ top: 0, behavior: "smooth" });
  };
}

function bindResults(host) {
  if ($("#btPick", host)) $("#btPick", host).onchange = (e) => { B.sel = e.target.value; draw(host); };
  $$("[data-open]", host).forEach((b) => b.onclick = () => X.openRun(b.dataset.open));
  $$("[data-pol]", host).forEach((b) => b.onclick = () => { B.pol = b.dataset.pol; draw(host); });
  if ($("#btCsv", host)) $("#btCsv", host).onclick = csv;
  if ($("#btTabCsv", host)) $("#btTabCsv", host).onclick = tableCsv;
  host.querySelectorAll("[data-sort]").forEach((el) => el.onclick = () => {
    const k = el.dataset.sort;
    B.sort = B.sort?.k === k ? (B.sort.dir < 0 ? null : { k, dir: -1 }) : { k, dir: k === "R" || k === "best" ? 1 : -1 };
    draw(host);
  });
}

// ------------------------------------------------------------------ many shapes: a folder, one material
// the material of the shapes: a project material (with its σ or dispersion model), a library entry, or custom values
// is B.mat (a "p::", "l::" or "c::" key) one of the materials that can be chosen now?
function matExists(key) {
  const [src, name] = (key || "").split("::");
  if (src === "c") return true;
  if (src === "p") return X.S.materials.some((x) => x.name !== "Air" && x.name === name);
  if (src === "l") return (X.S.defaults.material_library || []).some((x) => x.name === name);
  return false;
}

// the project or library material chosen in the list, as an editable row with everything it carries
function sourceRow(key) {
  const [src, name] = (key || "").split("::");
  const m = src === "p" ? X.S.materials.find((x) => x.name === name && x.name !== "Air")
    : src === "l" ? (X.S.defaults.material_library || []).find((x) => x.name === name) : null;
  return m ? rowOf(m) : null;
}
// the material sent to the server (as in step 2: ε″ and μ″ negative, only the extras that are set)
function shapeMaterial() {
  const r = B.srow, m = rowMat(r);
  return { name: r.name.trim() || "Custom material", eps: [m.eps[0], -m.eps[1]], mu: [m.mu[0], -m.mu[1]], loss_mode: m.loss_mode,
    ...Object.fromEntries(["sigma", "coating_ohm", "coating_sigma", "coating_um"].filter((k) => m[k] > 0).map((k) => [k, m[k]])),
    ...(m.model ? { model: m.model } : {}) };
}

// files picked or dropped: shape files only, up to MAX. A file with the name of one already listed (ignoring case:
// the server folder is on Windows) replaces it when picked again later, but within one folder two files with the
// same name (in different subfolders) cannot both be used: the second is skipped, not silently swapped in.
function addFiles(list) {
  const all = [...list];
  const ok = all.filter((f) => FILE_EXT.some((e) => f.name.toLowerCase().endsWith(e)));
  const key = (f) => f.name.toLowerCase();
  const fromBefore = new Set(B.files.map(key)), seen = new Map();
  B.skipped = all.filter((f) => !ok.includes(f)).map((f) => f.name);
  const path = (f) => f.webkitRelativePath || f.name;
  for (const f of ok) {
    const k = key(f);
    if (seen.has(k)) { B.skipped.push(`${path(f)} (same name as ${path(seen.get(k))})`); continue; }
    seen.set(k, f);
    if (fromBefore.has(k)) { B.files = B.files.map((g) => (key(g) === k ? f : g)); continue; }
    if (B.files.length >= MAX) { B.skipped.push(`${f.name} (over ${MAX} files)`); continue; }
    B.files.push(f);
  }
}

const fmtMB = (n) => n > 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1e3))} kB`;

function drawShapes(host) {
  const { S } = X;
  const busy = S.job.state === "running" || S.job.state === "queued";
  ensureSet();
  const st = batchSettings();
  const setBad = setError(st);
  const lib = S.defaults.material_library || [];
  const cats = [...new Set(lib.map((m) => m.category))];
  const proj = S.materials.filter((m) => m.name !== "Air");
  if (B.mat == null || !matExists(B.mat)) {          // never show one material and run another
    const gone = B.mat && B.mat.split("::")[1];
    B.mat = proj[0] ? `p::${proj[0].name}` : "c::";
    B.matNote = gone ? `The material chosen before (${gone}) no longer exists; ${proj[0] ? proj[0].name : "custom values"} is selected instead.` : "";
    B.srow = null;
    save();
  }
  if (!B.srow) B.srow = sourceRow(B.mat) || row({ name: "Custom material", e1: "5", e2: "1" });
  B.srow = row(B.srow);
  if (!B.units) B.units = S.units || "mm";
  const m = shapeMaterial();
  const custom = (B.mat || "").startsWith("c::");
  const matBad = rowError(B.srow);
  const canRun = !busy && !B.upload && B.files.length >= 1 && B.files.length <= MAX && !matBad && !setBad;
  const coatWarn = B.srow.coat === "none" ? "" : st.averaging !== "conforming" ? "A surface coating needs “Conforming mesh · exact walls” in step 4 (sub-cell averaging cannot represent a sheet)." : "";
  host.innerHTML = `
    ${modeBar()}
    <div class="res-head"><div style="min-width:0">
      <div class="eyebrow">Batch study · one material, many shapes</div>
      <div class="res-title"><h1>Simulate up to ${MAX} shape files automatically</h1></div>
      <div class="res-meta">Choose a folder (or files). ShapeSpro takes the files <b>one at a time, in order</b>: it analyses file 1, fixes it (repairs the mesh and checks it again) and simulates it, then moves on to file 2, and so on. Every file uses the material and the simulation settings below. Each result is a normal run named after its file, ready to open as soon as that file is done.</div>
    </div></div>
    <section class="sec" aria-labelledby="bs-h1">
      <div class="sec-h"><h2 id="bs-h1">Shape files</h2><span>${B.files.length} of ${MAX} · STL, OBJ, PLY, 3MF, STEP, IGES …</span></div>
      <div class="bt-drop" id="bsDrop">
        <div class="bt-tools" style="justify-content:center">
          <label class="btn btn-pri" style="cursor:pointer">Choose folder…<input type="file" id="bsFolder" webkitdirectory directory multiple hidden></label>
          <label class="btn btn-sec" style="cursor:pointer">Choose files…<input type="file" id="bsFiles" multiple accept="${FILE_EXT.join(",")}" hidden></label>
          ${B.files.length ? `<button type="button" class="btn btn-sec" id="bsClear" ${B.upload ? "disabled" : ""}>Clear list</button>` : ""}</div>
        <div class="hint" style="text-align:center">or drop the files here · the first ${MAX} shape files are used; other files in the folder are ignored</div>
      </div>
      ${B.skipped.length ? `<div class="hint warn-t">Not used: ${esc(B.skipped.slice(0, 8).join(", "))}${B.skipped.length > 8 ? ` and ${B.skipped.length - 8} more` : ""}</div>` : ""}
      ${B.files.length ? `<table class="keytab bt-tab"><thead><tr><th scope="col">#</th><th scope="col" class="bt-fn">File (the run is named after it)</th><th scope="col">Size</th><th scope="col">${B.upload ? "Upload" : ""}</th><th scope="col"><span class="sr">Remove</span></th></tr></thead><tbody>
        ${B.files.map((f, i) => `<tr><th scope="row"><span class="bt-sw" style="background:${COLORS[i % COLORS.length]}"></span>${i + 1}</th><td class="bt-fn">${esc(f.name)}</td><td class="bt-td">${fmtMB(f.size)}</td>
          <td class="bt-td">${B.upload ? (B.upload.done > i ? "✓" : B.upload.done === i ? "uploading…" : "") : ""}</td>
          <td><button type="button" class="btn-icon bs-del" data-i="${i}" aria-label="Remove ${esc(f.name)}" ${B.upload ? "disabled" : ""}>×</button></td></tr>`).join("")}</tbody></table>` : ""}
      <div class="bt-top" style="margin-top:10px">
        <label class="bt-f"><span class="cap">File units (all files)</span>
          <span class="field sel"><select id="bsUnits">${(S.defaults.units || ["mm"]).map((u) => `<option ${u === B.units ? "selected" : ""}>${u}</option>`).join("")}</select></span></label>
        <label class="bt-f wide"><span class="cap">Batch name</span>
          <span class="field"><input class="sans" id="bsLabel" value="${esc(B.slabel)}" placeholder="${esc(`${B.files.length || "N"} shapes · ${m.name}`)}" maxlength="60"></span></label>
      </div>
    </section>
    <section class="sec" aria-labelledby="bs-h2">
      <div class="sec-h"><h2 id="bs-h2">Material and placement</h2><span>the same for every file · ε = ε′ − jε″, μ = μ′ − jμ″</span></div>
      <div class="bt-top">
        <label class="bt-f wide"><span class="cap">Material of the shapes</span>
          <span class="field sel"><select id="bsMat">
            ${proj.length ? `<optgroup label="This project (step 2)">${proj.map((x) => `<option value="p::${esc(x.name)}" ${B.mat === `p::${x.name}` ? "selected" : ""}>${esc(x.name)}</option>`).join("")}</optgroup>` : ""}
            <option value="c::" ${custom ? "selected" : ""}>Custom values (edited below)…</option>
            ${cats.map((k) => `<optgroup label="Library · ${esc(k)}">${lib.filter((x) => x.category === k).map((x) => `<option value="l::${esc(x.name)}" ${B.mat === `l::${x.name}` ? "selected" : ""}>${esc(x.name)}</option>`).join("")}</optgroup>`).join("")}
          </select></span></label>
        <label class="bt-f"><span class="cap">Placement</span>
          <span class="field sel"><select id="bsPlace"><option value="periodic" ${B.placement === "periodic" ? "selected" : ""}>Periodic unit cell (lattice)</option><option value="object" ${B.placement === "object" ? "selected" : ""}>Whole object</option></select></span></label>
        ${B.placement === "periodic" ? `<label class="bt-f" style="min-width:140px"><span class="cap">Cells thick</span>
          <span class="field"><input id="bsCells" inputmode="numeric" value="${B.cells}"></span></label>` : ""}
      </div>
      <div class="hint" style="margin-top:8px">All the properties of step 2: permittivity as complex ε, loss tangent or conductivity σ; μ′ and μ″; a surface coating (sheet resistance, or film σ + thickness); and a dispersion model (kept from the material, or fitted to its measured data). The values of the chosen material are filled in; changing any of them makes it a custom material.</div>
      <div class="bt-scroll"><table class="keytab bt-tab bt-mat"><thead><tr><th scope="col">#</th><th scope="col">Name</th><th scope="col">Permittivity by</th><th scope="col">ε′</th><th scope="col">Loss</th><th scope="col">μ′</th><th scope="col">μ″</th><th scope="col">Surface coating</th><th scope="col">Dispersion</th><th scope="col" title="ε″/ε′ at the band centre, σ included">tan δ</th></tr></thead>
        <tbody>${matRow(B.srow, 0, matBad, false, true)}</tbody></table></div>
      <div class="hint" ${matBad ? 'style="color:#B91C1C"' : ""}>${matBad ? `${esc(matBad[0].toUpperCase() + matBad.slice(1))}.` : `${esc(m.name)}: ε = ${fmtC(m.eps)}, μ = ${fmtC(m.mu)}${extras(m) ? ` · ${esc(extras(m))}` : ""}`}</div>
      ${coatWarn ? `<div class="hint warn-t">${coatWarn}</div>` : ""}
      ${B.matNote ? `<div class="hint warn-t">${esc(B.matNote)}</div>` : ""}
      <label class="bt-chk"><input type="checkbox" id="bsAccept" ${B.accept ? "checked" : ""}> Continue with pre-check findings that remain after the repair (warnings only; a surface that cannot be used is always skipped)</label>
    </section>
    ${setsHtml(st, setBad)}
    <section class="sec" aria-label="Run the batch">
      <div class="bt-run">
        <div class="hint">${B.files.length} ${B.files.length === 1 ? "file" : "files"}, one after another · ${st.a_mm} × ${st.b_mm} mm waveguide, ${st.ports === 1 ? "one-port" : "two-port"} · ${st.f_min_ghz}–${st.f_max_ghz} GHz, ${st.n_freq} points · ${MESH_TXT[st.mesher || "gmsh"]}, order ${st.order || 1}, ${DENS[st.elements_per_cell] || st.elements_per_cell + "/cell"}${st.adaptive && !st.convergence ? ", adaptive" : ""}${st.mesh_fit ? ", fitted to this PC per file" : ""}.</div>
        ${busy ? `<button type="button" class="btn btn-danger" id="btStop">Stop</button>` : ""}
        <button type="button" class="btn btn-pri" id="bsGo" ${canRun ? "" : "disabled"}>${B.upload ? `Uploading ${B.upload.done}/${B.files.length}…` : `Analyse, fix and simulate ${B.files.length || ""} ${B.files.length === 1 ? "file" : "files"}`}</button>
      </div>
    </section>
    ${resultsHtml()}`;
  bindShapes(host);
  bindResults(host);
}

function bindShapes(host) {
  const pick = (e) => { addFiles(e.target.files); e.target.value = ""; draw(host); };
  $("#bsFolder", host).onchange = pick;
  $("#bsFiles", host).onchange = pick;
  const drop = $("#bsDrop", host);
  // the app loads a file dropped anywhere else as the geometry of step 1: files dropped here are for the batch only
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); e.stopPropagation(); drop.classList.add("over"); }));
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = (e) => { e.preventDefault(); e.stopPropagation(); drop.classList.remove("over"); addFiles(e.dataTransfer.files); draw(host); };
  if ($("#bsClear", host)) $("#bsClear", host).onclick = () => { B.files = []; B.skipped = []; draw(host); };
  $$(".bs-del", host).forEach((b) => b.onclick = () => { B.files.splice(+b.dataset.i, 1); draw(host); });
  $("#bsUnits", host).onchange = (e) => { B.units = e.target.value; save(); };
  $("#bsLabel", host).oninput = (e) => { B.slabel = e.target.value; };
  $("#bsMat", host).onchange = (e) => {
    B.mat = e.target.value; B.matNote = "";
    const r = sourceRow(B.mat);
    if (r) B.srow = r;                                           // custom keeps the values shown
    save(); draw(host);
  };
  $("#bsPlace", host).onchange = (e) => { B.placement = e.target.value; save(); draw(host); };
  if ($("#bsCells", host)) $("#bsCells", host).onchange = (e) => { B.cells = Math.max(1, Math.min(20, Math.round(num(e.target.value, 2)))); save(); draw(host); };
  bindRows(host, () => { if (B.mat !== "c::") { B.mat = "c::"; const sel = $("#bsMat", host); if (sel) sel.value = "c::"; } });
  $("#bsAccept", host).onchange = (e) => { B.accept = e.target.checked; save(); };
  bindSets(host);
  $("#bsGo", host).onclick = () => startShapes(host);
  if ($("#btStop", host)) $("#btStop", host).onclick = () => X.askStop();
}

async function startShapes(host) {
  const m = shapeMaterial();
  const label = B.slabel.trim() || `${B.files.length} shapes · ${m.name}`;
  const token = `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 8)}`;
  B.upload = { done: 0 };
  draw(host);
  try {
    for (const f of B.files) {                                   // one request per file: no size limit on the whole folder
      const r = await fetch("/api/batch/shapes/upload", { method: "POST", body: f,
        headers: { "Content-Type": "application/octet-stream", "X-Token": token, "X-Filename": encodeURIComponent(f.name) } });
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || `${f.name}: upload failed (${r.status})`);
      B.upload.done++;
      draw(host);
    }
    const p = X.S.parts[0];
    const rec = await X.post("/api/batch/shapes", { token, label, files: B.files.map((f) => f.name), units: B.units, material: m,
      accept_findings: B.accept, placement: B.placement, cells_thick: B.cells, fit: p?.fit || "as_is", settings: batchSettings() });
    B.sel = rec.id;
    B.list = [rec, ...B.list.filter((b) => b.id !== rec.id)];
    X.log("INFO", `Shapes batch '${label}' started: ${B.files.length} files one at a time (${B.files.map((f) => f.name).join(", ")}), material ${m.name}`);
    B.upload = null;
    X.startBatch();
  } catch (e) {
    B.upload = null;
    X.toast("warn", "Could not start the shapes batch", e.message);
  }
  draw(host);
}

async function start(host) {
  const label = B.label.trim() || defaultLabel();
  const variants = B.rows.map((r, i) => ({ name: r.name.trim() || `Material ${i + 1}`, ...rowMat(r) }));
  let rec;
  try { rec = await X.post("/api/batch", { label, target: B.target, variants, settings: X.S.settings, ...X.projectPayload() }); }
  catch (e) { return X.toast("warn", "Could not start the batch", e.message); }
  B.sel = rec.id;
  B.list = [rec, ...B.list.filter((b) => b.id !== rec.id)];
  X.log("INFO", `Batch '${label}' started: ${variants.length} studies (${variants.map((v) => v.name).join(", ")})`);
  X.startBatch();
  draw(host);
}

// ------------------------------------------------------------------ simulation settings of a shapes batch
// B.set holds SET_KEYS, copied from steps 3-5 the first time and edited here; a run sends steps 3-5's settings
// with B.set on top, so options that are not shown here (wall metal, air gaps, RCS plate) stay as in steps 3-5.
const MESH_TXT = { gmsh: "gmsh tetrahedra", voxel: "voxel tetrahedra", hex: "hexahedra", prism: "prisms" };
const DENS = { 4: "Coarse", 6: "Medium", 8: "Fine" };
const pickSet = (s) => Object.fromEntries(SET_KEYS.filter((k) => k in s).map((k) => [k, s[k]]));
function ensureSet() {
  if (!B.set) { B.set = pickSet(X.S.settings); B.band = X.S.band || "Custom"; save(); }
}
const batchSettings = () => ({ ...X.S.settings, ...B.set });
function setError(s) {
  const fc = 149.896229 / +s.a_mm;                                        // TE10 cutoff, GHz
  if (!(+s.a_mm > 0 && +s.b_mm > 0)) return "a and b must be positive (mm)";
  if (!(+s.f_min_ghz > fc)) return `Start must be above the TE₁₀ cutoff of the ${s.a_mm} mm guide, ${fc.toFixed(3)} GHz`;
  if (!(+s.f_max_ghz > +s.f_min_ghz)) return "Stop must be above Start";
  if (!(+s.n_freq >= 3)) return "at least 3 frequency points";
  return null;
}
const sSeg = (key, items, cur) => `<div class="seg c${items.length}" role="radiogroup">${items.map(([v, t]) =>
  `<button type="button" role="radio" aria-checked="${String(v) === String(cur)}" class="${String(v) === String(cur) ? "on" : ""}" data-bset="${key}" data-v="${esc(v)}">${t}</button>`).join("")}</div>`;
const sField = (key, label, val, unit) => `<label class="bt-f"><span class="cap">${label}</span>
  <span class="field"><input data-bnum="${key}" inputmode="decimal" value="${esc(val)}">${unit ? `<span class="u">${unit}</span>` : ""}</span></label>`;
const sOpt = (title, key, on, hint, off) => `<div class="opt-row"><div class="col" style="gap:2px;min-width:0"><span style="font-size:12.5px;font-weight:600">${title}</span><span class="hint">${hint}</span></div>
  ${off ? `<span class="hint">n/a</span>` : sSeg(key, [["0", "Off"], ["1", "On"]], on ? "1" : "0")}</div>`;
const sCol = (cap, html) => `<div class="col" style="gap:4px"><span class="cap">${cap}</span>${html}</div>`;
function setsHtml(s, bad) {
  const W = X.S.defaults.waveguides || {};
  const bands = Object.keys(W).concat(["Custom"]);
  const band = B.band in W ? B.band : "Custom";
  const grid = (s.mesher || "gmsh") !== "gmsh", low = ["hex", "prism"].includes(s.mesher);
  const maxT = X.S.defaults?.cpu?.max_threads || 8;
  const differs = SET_KEYS.filter((k) => k in X.S.settings && JSON.stringify(X.S.settings[k]) !== JSON.stringify(B.set[k])).length;
  const adapt = s.adaptive && !grid && !s.convergence;
  return `<section class="sec" aria-labelledby="bs-h3">
    <div class="sec-h"><h2 id="bs-h3">Simulation settings</h2><span>the same for every file · ${differs ? `${differs} setting${differs > 1 ? "s" : ""} differ from steps 3–5` : "as in steps 3–5"}</span></div>
    <div class="bt-tools"><button type="button" class="btn btn-sec" id="bsSetCopy" ${differs ? "" : "disabled"} title="Replace these settings with the ones of steps 3–5">Copy from steps 3–5</button>
      <span class="hint" style="align-self:center">Changes here are used by this batch only; steps 3–5 stay as they are. Wall metal, air gaps and the RCS plate come from steps 3 and 5.</span></div>
    <div class="col" style="gap:8px;margin-top:10px"><span class="lab">Waveguide and band</span>
      <div class="bt-top">
        <label class="bt-f wide"><span class="cap">Band preset</span><span class="field sel"><select id="bsBand">${bands.map((k) => `<option value="${esc(k)}" ${k === band ? "selected" : ""}>${esc(k)}</option>`).join("")}</select></span></label>
        ${sField("a_mm", "a (broad wall)", s.a_mm, "mm")}${sField("b_mm", "b (narrow wall)", s.b_mm, "mm")}
        ${sField("f_min_ghz", "Start", s.f_min_ghz, "GHz")}${sField("f_max_ghz", "Stop", s.f_max_ghz, "GHz")}${sField("n_freq", "Points", s.n_freq, "")}</div>
      ${bad ? `<div class="hint" style="color:#B91C1C">${esc(bad)}.</div>` : ""}
      <div class="bt-top">${sCol("Ports", sSeg("ports", [["2", "Two-port · transmission"], ["1", "One-port · metal-backed"]], s.ports || 2))}
        ${sCol("Sample model", sSeg("floquet_guide", [["0", "Whole sample in the guide"], ["1", "Infinite array · one unit cell"]], s.floquet_guide ? "1" : "0"))}
        ${s.floquet_guide ? "" : sCol("Symmetry", sSeg("wg_symmetry", [["auto", "Auto"], ["x", "Half x"], ["y", "Half y"], ["off", "Off"]], ["auto", "x", "y", "off"].includes(s.wg_symmetry) ? s.wg_symmetry : "auto"))}</div>
      <span class="hint">${s.floquet_guide ? "One unit cell at the TE₁₀ angle (about 8× fewer unknowns than the whole sample); the placement is set to Periodic unit cell." : "Symmetry Auto solves only the half or quarter of the guide that a symmetric sample allows (checked per file); Off solves the whole guide."}</span></div>
    <div class="col" style="gap:8px;margin-top:12px"><span class="lab">Mesh and solver</span>
      <div class="bt-top">
        ${sCol("Mesh type", sSeg("mesher", [["gmsh", "Tetra · gmsh"], ["voxel", "Tetra · voxel"], ["hex", "Hexa"], ["prism", "Prism"]], s.mesher || "gmsh"))}
        ${sCol("Element order", sSeg("order", [["1", "1 · linear"], ["2", "2 · quad"], ["3", "3 · cubic"]], s.order || 1))}
        ${sCol("Mesh density", sSeg("elements_per_cell", [["4", "Coarse"], ["6", "Medium"], ["8", "Fine"]], s.elements_per_cell))}</div>
      ${low ? `<div class="hint">${MESH_TXT[s.mesher]} are lowest-order elements: order 1 only.</div>` : ""}
      <div class="bt-top">
        <label class="bt-f wide"><span class="cap">Material model</span><span class="field sel"><select id="bsAvg">${[["conforming", "Conforming mesh · exact walls (recommended)"], ["anisotropic", "Sub-cell averaging · anisotropic"], ["isotropic", "Sub-cell averaging · isotropic"]].map(([v, t]) =>
          `<option value="${v}" ${s.averaging === v ? "selected" : ""}>${t}</option>`).join("")}</select></span></label>
        ${sField("port_modes", "Port modes", s.port_modes, "")}
        ${sField("threads", "CPU cores", s.threads, `of ${maxT}`)}</div>
      <span class="hint">${s.averaging === "conforming" ? "Conforming: each file's unit cell is meshed along its real walls and homogenized once, then the guide is solved with that layer. Thin-walled shapes give a large cell mesh and take longer; the messages panel shows its progress." : "Sub-cell averaging: walls thinner than the elements are averaged per element; every cell across the guide is meshed."}</span>
      ${sOpt("Fit to this PC", "mesh_fit", s.mesh_fit && !s.convergence, "If a file does not fit this PC's memory at the chosen density, its mesh is made coarser until it does (checked per file).", s.convergence)}
      ${sOpt("Adaptive mesh refinement", "adaptive", adapt, grid ? "Needs the gmsh tetrahedra." : s.convergence ? "Off during a mesh convergence study." : "Starts 2× coarser and refines where the field error is largest until ΔS is below the target twice in a row; the results get mesh error bars.", grid || s.convergence)}
      ${adapt ? `<div class="bt-top">${sField("adaptive_delta_s", "ΔS target", s.adaptive_delta_s, "")}${sField("adaptive_max_passes", "Max passes", s.adaptive_max_passes, "")}${sField("adaptive_refine_pct", "Refined per pass", s.adaptive_refine_pct, "%")}</div>` : ""}
      ${sOpt("Fast frequency sweep", "fast_sweep", s.fast_sweep, `About 10–15 FEM solves for all ${s.n_freq} points (rational interpolation).`)}
      ${sOpt("Field and absorbed-power maps", "field_maps", s.field_maps !== false, "|E| and loss density on three cut planes. Off saves time on every file.")}
      ${sOpt("Mesh convergence study", "convergence", s.convergence, "Runs Coarse, Medium and Fine for every file (about 5× the time).")}
      ${s.ports === 1 || s.floquet_guide ? "" : sOpt("Full-wave metal-backed check", "check_metal_backed", s.check_metal_backed, "Re-solves each sample with metal behind it to check the RCS model. Off saves time on every file.")}
      <div class="bt-top">${sCol("Compute device", sSeg("compute", [["auto", "Auto"], ["cpu", "CPU"], ["gpu", "GPU"]], s.compute || "auto"))}
        ${sCol("Out-of-core (factors on disk)", sSeg("out_of_core", [["auto", "Auto"], ["on", "On"], ["off", "Off"]], s.out_of_core || "auto"))}</div>
    </div>
  </section>`;
}
const NUM_RULE = { a_mm: [0.1, 1e4], b_mm: [0.1, 1e4], f_min_ghz: [0.001, 1e4], f_max_ghz: [0.001, 1e4], n_freq: [3, 401, 1],
  port_modes: [1, 24, 1], threads: [1, 1024, 1], adaptive_delta_s: [0.0005, 0.2], adaptive_max_passes: [2, 20, 1], adaptive_refine_pct: [1, 60] };
const BOOL_KEYS = ["floquet_guide", "mesh_fit", "adaptive", "fast_sweep", "field_maps", "convergence", "check_metal_backed"];
function bindSets(host) {
  const redraw = () => { save(); draw(host); };
  $$("[data-bset]", host).forEach((b) => b.onclick = () => {
    const k = b.dataset.bset, v = b.dataset.v, s = B.set;
    if (["ports", "order", "elements_per_cell"].includes(k)) s[k] = +v;
    else if (BOOL_KEYS.includes(k)) s[k] = v === "1";
    else s[k] = v;
    if (k === "mesher" && ["hex", "prism"].includes(v)) s.order = 1;                // bricks and prisms: lowest order only
    if (k === "order" && +v > 1 && ["hex", "prism"].includes(s.mesher)) s.mesher = "gmsh";
    if (k === "convergence" && s.convergence) s.adaptive = false;
    if (k === "adaptive" && s.adaptive) s.convergence = false;
    if (k === "compute" || k === "mesh_fit") s.auto_system = false;
    if (k === "floquet_guide" && s.floquet_guide) B.placement = "periodic";
    redraw();
  });
  $$("[data-bnum]", host).forEach((e) => e.onchange = () => {
    const k = e.dataset.bnum, [lo, hi, int] = NUM_RULE[k] || [-Infinity, Infinity];
    let v = num(e.value, B.set[k]);
    if (int) v = Math.round(v);
    B.set[k] = Math.max(lo, Math.min(hi, v));
    if (k === "threads") { B.set.threads = Math.min(B.set.threads, X.S.defaults?.cpu?.max_threads || 8); B.set.auto_system = false; }
    if (k === "a_mm" || k === "b_mm") B.band = "Custom";
    redraw();
  });
  $("#bsBand", host).onchange = (e) => {
    B.band = e.target.value;
    const w = (X.S.defaults.waveguides || {})[B.band];
    if (w) Object.assign(B.set, { a_mm: w[0], b_mm: w[1], f_min_ghz: w[2], f_max_ghz: w[3] });
    redraw();
  };
  $("#bsAvg", host).onchange = (e) => { B.set.averaging = e.target.value; redraw(); };
  $("#bsSetCopy", host).onclick = () => { B.set = pickSet(X.S.settings); B.band = X.S.band || "Custom"; redraw(); };
}

// ------------------------------------------------------------------ results of the selected batch
function resultsHtml() {
  const ml = modeList();
  if (!ml.length) return "";
  const b = ml.find((x) => x.id === B.sel) || ml[0];
  const shapes = kindOf(b) === "shapes";
  const runs = X.S.runs;
  const done = b.items.filter((it) => it.state === "done").length;
  const kind = firstKind(b);
  // sortable: click a result column; ★ marks the best finished study in that column
  const val = (it, k) => {
    const sm = runs.find((x) => x.id === it.run_id)?.summary;
    if (!sm) return null;
    if (k === "best") return sm.kind === "floquet" ? sm.R_best_db : bestS11Val(it.run_id)?.[0] ?? null;
    return { A: sm.A_mean, R: sm.R_mean, T: sm.T_mean }[k] ?? null;
  };
  const better = { A: 1, R: -1, T: 1, best: -1 };
  const bests = {};
  Object.keys(better).forEach((k) => {
    const v = b.items.map((it) => val(it, k)).filter((x) => x != null && Number.isFinite(x));
    if (v.length > 1) bests[k] = better[k] > 0 ? Math.max(...v) : Math.min(...v);
  });
  const star = (it, k) => (bests[k] != null && val(it, k) === bests[k] ? ' <span class="bt-star" title="best of this batch">★</span>' : "");
  const order = b.items.map((it, i) => ({ it, i }));
  if (B.sort?.k) order.sort((x, y) => {
    const a = val(x.it, B.sort.k), c = val(y.it, B.sort.k);
    if (a == null) return 1;
    if (c == null) return -1;
    return (a - c) * B.sort.dir;
  });
  const sortTh = (k, label) => `<th scope="col" aria-sort="${B.sort?.k === k ? (B.sort.dir > 0 ? "ascending" : "descending") : "none"}"><button type="button" class="bt-sort" data-sort="${k}" title="Sort by ${label}">${label}${B.sort?.k === k ? (B.sort.dir > 0 ? " ▲" : " ▼") : ""}</button></th>`;
  const rowsHtml = order.map(({ it, i }) => {
    const r = runs.find((x) => x.id === it.run_id), sm = r?.summary;
    const stTxt = { queued: "waiting", running: b.progress != null && i === b.current ? `running ${Math.round(b.progress * 100)} %` : "running",
      analysing: "analysing", analysed: "analysed", fixing: "fixing", ready: "ready to simulate",
      done: "done", failed: "failed", cancelled: "stopped", skipped: "skipped" }[it.state] || it.state;
    const best = !sm ? "" : sm.kind === "floquet" ? `${sm.R_best_db.toFixed(1)} dB @ ${sm.f_best_ghz.toFixed(2)}` : bestS11(it.run_id);
    return `<tr><th scope="row"><span class="bt-sw" style="background:${COLORS[i % COLORS.length]}"></span>${esc(it.name)}</th>
      ${shapes ? `<td class="bt-an">${analysisTxt(it.analysis)}</td><td class="bt-an">${fixTxt(it.fix)}</td>` : `<td>${fmtC(it.eps)}${it.material && extras(it.material) ? `<br><span class="hint">${esc(extras(it.material))}</span>` : ""}</td><td>${fmtC(it.mu)}</td>`}
      <td class="bt-st ${it.state}" title="${esc(it.error || "")}">${esc(stTxt)}${it.state === "running" ? `<span class="prog"><i style="width:${Math.round((b.progress || 0) * 100)}%"></i></span>` : ""}</td>
      <td>${sm ? sm.A_mean.toFixed(3) + star(it, "A") : ""}</td><td>${sm ? sm.R_mean.toFixed(3) + star(it, "R") : ""}</td>
      ${kind === "floquet" ? "" : `<td>${sm && sm.T_mean != null ? sm.T_mean.toFixed(3) + star(it, "T") : ""}</td>`}
      <td>${best}${best ? star(it, "best") : ""}</td>
      <td>${r ? `<button type="button" class="linkbtn" data-open="${esc(r.id)}">Open</button>` : ""}</td></tr>`;
  }).join("");
  const when = b.created.replace("T", " ").slice(0, 16);
  return `<section class="sec" aria-labelledby="bt-h2">
    <div class="sec-h"><h2 id="bt-h2">Batch results</h2><span>${done} of ${b.items.length} done · ${esc(b.state === "running" ? "running" : b.state === "cancelled" ? "stopped" : "finished")}</span></div>
    <div class="bt-top">
      <label class="bt-f wide"><span class="cap">Batch</span><span class="field sel"><select id="btPick">${ml.map((x) =>
        `<option value="${esc(x.id)}" ${x.id === b.id ? "selected" : ""}>${esc(x.label)} · ${x.items.length} ${kindOf(x) === "shapes" ? "files" : "materials"} · ${esc(x.created.replace("T", " ").slice(0, 16))}</option>`).join("")}</select></span></label>
      <div class="bt-tools" style="align-self:flex-end">
        <button type="button" class="btn btn-sec" id="btCsv" ${done ? "" : "disabled"}>Comparison CSV</button>
        <button type="button" class="btn btn-sec" id="btTabCsv" ${done ? "" : "disabled"} title="This table: one row per study with its key results">Results table CSV</button>
        ${shapes ? "" : `<button type="button" class="btn btn-sec" id="btReuse" title="Put these materials in the table above">Use these materials again</button>`}</div>
    </div>
    ${shapes ? `${b.state === "running" && b.items[b.current] ? `<div class="bt-phases" aria-label="Progress of the current file"><span class="ok">File ${b.current + 1} of ${b.items.length}: ${esc(b.items[b.current].name)}</span>${[["analyse", "1 Analyse"], ["fix", "2 Fix"], ["simulate", "3 Simulate"]].map(([k, l], j) => {
        const at = ["analyse", "fix", "simulate", "done"].indexOf(b.phase || "done");
        return `<span class="${at > j ? "ok" : at === j ? "on" : ""}">${at > j ? "✓ " : ""}${l}</span>`;
      }).join("")}</div>` : ""}
      <div class="hint">Material ${esc(b.target)} (${fmtC(b.material?.eps || [0, 0])}${b.material && extras(b.material) ? `, ${esc(extras(b.material))}` : ""}) · file units ${esc(b.units || "mm")} · ${b.accept_findings ? "continues with findings left after the repair" : "skips files with findings left after the repair"} · started ${esc(when)}. Each file is also a normal run in Results (Open), named after the file.</div>`
    : `<div class="hint">${esc(b.shape || "")} · material changed: ${esc(b.target)} · started ${esc(when)}. Each study is also a normal run in Results (Open), with its Excel, Touchstone and figures.</div>`}
    <div class="bt-scroll"><table class="keytab bt-res"><thead><tr><th scope="col">${shapes ? "File" : "Material"}</th>${shapes ? `<th scope="col">1 Analysis</th><th scope="col">2 Fix</th>` : `<th scope="col">ε</th><th scope="col">μ</th>`}<th scope="col">${shapes ? "3 Simulation" : "Status"}</th>
      ${sortTh("A", "A mean")}${sortTh("R", "R mean")}${kind === "floquet" ? "" : sortTh("T", "T mean")}${sortTh("best", kind === "floquet" ? "Best R (dB @ GHz)" : "Best |S₁₁| (dB @ GHz)")}<th scope="col"></th></tr></thead>
      <tbody>${rowsHtml}</tbody></table></div>
    ${b.items.filter((it) => it.state === "failed").map((it) => `<div class="alert warn"><strong>${esc(it.name)} failed</strong><span>${esc(it.error || "See the messages panel.")}</span></div>`).join("")}
    ${done ? `<div class="charts"><figure id="bt-cA"></figure><figure id="bt-cR"></figure>${kind === "floquet" ? "" : `<figure id="bt-cT"></figure>`}</div>` : ""}
  </section>`;
}

const fmtC = (c) => `${(+c[0]).toFixed(3)} − j${Math.abs(+c[1]).toFixed(3)}`;
function analysisTxt(a) {
  if (!a) return "";
  const bad = !a.watertight || a.verdict === "repair" || a.gate !== "pass";
  return `<span class="${bad ? "warn-t" : ""}">${a.triangles.toLocaleString()} tri · ${a.cell_mm.map((v) => +v.toFixed(2)).join(" × ")} mm · solid ${(a.solid_fraction * 100).toFixed(1)} %</span><br>
    <span class="hint">${a.watertight ? "watertight" : `${a.open_edges} open edges`} · mesh ${esc(a.verdict || "?")} · pre-check ${esc(a.gate || "?")}${a.findings?.length ? ` · found: ${esc(a.findings.join(", ").toLowerCase())}` : ""}</span>`;
}
function fixTxt(f) {
  if (!f) return "";
  if (f.action === "repaired") return `Repaired (${esc(f.method)})<br><span class="hint">${esc(f.file)} · ${f.watertight ? "watertight" : "still open"} · pre-check ${esc(f.gate)}${f.continued ? " · continued with findings" : ""}</span>`;
  if (f.action === "kept") return `<span class="warn-t">Original kept</span><br><span class="hint">${esc(f.note)}</span>`;
  return `Nothing to fix${f.continued ? `<br><span class="hint">continued with findings: ${esc(f.continued)}</span>` : ""}`;
}
function firstKind(b) {
  const r = X.S.runs.find((x) => b.items.some((it) => it.run_id === x.id));
  if (r) return r.summary?.kind === "floquet" ? "floquet" : "waveguide";
  return b.excitation === "floquet" ? "floquet" : "waveguide";   // no run finished yet: the batch's own setup
}
function bestS11Val(id) {
  const d = B.cache[id];
  if (!d || !d.R) return null;
  const db = d.R.map((v) => 10 * Math.log10(Math.max(v, 1e-12)));
  const i = db.indexOf(Math.min(...db));
  return [db[i], d.freq_ghz[i]];
}

// the results table as CSV, in the order shown
function tableCsv() {
  const b = B.list.find((x) => x.id === B.sel) || modeList()[0];
  if (!b) return;
  const q = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`, runs = X.S.runs;
  const lines = [`# ShapeSpro batch results: ${b.label}`, ["study", "eps'", "eps''", "mu'", "mu''", "state", "A mean", "R mean", "T mean", "best |S11| or R (dB)", "at (GHz)", "run"].join(",")];
  b.items.forEach((it) => {
    const r = runs.find((x) => x.id === it.run_id), sm = r?.summary;
    const bv = !sm ? null : sm.kind === "floquet" ? [sm.R_best_db, sm.f_best_ghz] : bestS11Val(it.run_id);
    lines.push([q(it.name), it.eps?.[0] ?? "", it.eps?.[1] ?? "", it.mu?.[0] ?? "", it.mu?.[1] ?? "", it.state,
      sm?.A_mean ?? "", sm?.R_mean ?? "", sm?.T_mean ?? "", bv ? +bv[0].toFixed(4) : "", bv ? +bv[1].toFixed(4) : "", q(it.run_id || "")].join(","));
  });
  const url = URL.createObjectURL(new Blob(["\uFEFF" + lines.join("\r\n") + "\r\n"], { type: "text/csv" }));
  const a = Object.assign(document.createElement("a"), { href: url, download: `${b.label.replace(/[^A-Za-z0-9_.-]+/g, "_").slice(0, 50)}_results_table.csv` });
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

function bestS11(id) {
  const d = B.cache[id];
  if (!d) return "";
  const db = d.R.map((v) => 10 * Math.log10(Math.max(v, 1e-12)));
  const i = db.indexOf(Math.min(...db));
  return `${db[i].toFixed(1)} dB @ ${d.freq_ghz[i].toFixed(2)}`;
}

// curves of every finished study: {name, color, f, A, R, T} (plane wave: first angle, polarization B.pol)
function curves(b) {
  return b.items.map((it, i) => {
    const d = it.run_id && B.cache[it.run_id];
    if (!d) return null;
    const c = { name: it.name, color: COLORS[i % COLORS.length], f: d.freq_ghz };
    if (d.kind === "floquet") {
      const k = B.pol === "TM" ? 1 : 0;
      c.A = d.A[0].map((v) => v[k]); c.R = d.R[0].map((v) => v[k]); c.T = null;
      c.theta = d.angles_deg[0];
    } else {
      c.A = d.A; c.R = d.R; c.T = d.ports === 1 ? null : d.T;
    }
    c.Rdb = c.R.map((v) => 10 * Math.log10(Math.max(v, 1e-12)));
    return c;
  }).filter(Boolean);
}

async function drawCharts() {
  const b = B.list.find((x) => x.id === B.sel);
  if (!b || !$("#bt-cA")) return;
  // each finished run is fetched once; a run that cannot be read (removed, unreadable) is not asked for again,
  // otherwise every redraw would fetch it again at once, in a loop that floods the server with requests
  const need = b.items.filter((it) => it.state === "done" && it.run_id && !B.cache[it.run_id] && !B.noRun.has(it.run_id));
  if (need.length) {
    if (B.fetching) return;                         // one fetch round at a time (the table redraws every 1.5 s)
    B.fetching = true;
    try {
      await Promise.all(need.map(async (it) => {
        try { B.cache[it.run_id] = await X.getRun(it.run_id); } catch { B.noRun.add(it.run_id); }
      }));
    } finally { B.fetching = false; }
    if (B.sel !== b.id) return;
    const host = $("#batch");
    if (host) return draw(host);                    // redraw once: the table's best |S11| needs the data too
  }
  const cs = curves(b);
  if (!cs.length) return;
  const plane = cs[0].theta != null;
  const FX = freqAxis(cs[0].f);
  const slug = b.label.replace(/[^A-Za-z0-9_.-]+/g, "_").slice(0, 40);
  const chips = plane ? { labels: ["TE", "TM"], cur: B.pol, onPick: (p) => { B.pol = p; drawCharts(); } } : undefined;
  const ser = (c, y) => ({ x: c.f, y, color: c.color, w: 2.2, dash: "none", label: c.name });
  chartCard($("#bt-cA"), {
    title: "Absorbance A", sub: plane ? `Plane wave at ${cs[0].theta}° · ${B.pol} · A = 1 − R − T` : "A = 1 − |S₁₁|² − |S₂₁|² · one line per material",
    x: FX, plotH: 220, y: { min: 0, max: 1, step: 0.2, dec: 1, unit: "", tipDec: 3 }, chips,
    series: cs.map((c) => ser(c, c.A)), file: `${slug}_absorbance.png`,
  });
  const lo = Math.min(...cs.flatMap((c) => c.Rdb));
  chartCard($("#bt-cR"), {
    title: plane ? "Reflectance" : "Reflection |S₁₁|", sub: plane ? `All propagating orders · dB · ${B.pol}` : "dB · one line per material",
    x: FX, plotH: 220, y: Object.assign(niceAxis(Math.max(lo, -60), 0), { unit: " dB", tipDec: 2 }), chips,
    band: lo < -10 ? { lo: Math.max(lo, -60), hi: -10, label: "below −10 dB" } : undefined,
    series: cs.map((c) => ser(c, c.Rdb)), file: `${slug}_reflection.png`,
  });
  if ($("#bt-cT") && cs.some((c) => c.T)) chartCard($("#bt-cT"), {
    title: "Transmission |S₂₁|²", sub: "Transmittance T · one line per material",
    x: FX, plotH: 220, y: { min: 0, max: 1, step: 0.2, dec: 1, unit: "", tipDec: 3 },
    series: cs.filter((c) => c.T).map((c) => ser(c, c.T)), file: `${slug}_transmission.png`,
  });
}

function csv() {
  const b = B.list.find((x) => x.id === B.sel);
  const cs = curves(b);
  if (!cs.length) return;
  const plane = cs[0].theta != null;
  const cols = ["A", "R", "Rdb", ...(cs.some((c) => c.T) ? ["T"] : [])];
  const head = { A: "A", R: "R", Rdb: plane ? "R (dB)" : "S11 (dB)", T: "T" };
  const q = (s) => `"${String(s).replace(/"/g, '""')}"`;
  const lines = [`# ShapeSpro batch: ${b.label}`, `# shape: ${b.shape}; material changed: ${b.target}${plane ? `; plane wave ${cs[0].theta} deg, ${B.pol}` : ""}`,
    ...b.items.map((it) => `# ${it.name}: eps = ${fmtC(it.eps)}, mu = ${fmtC(it.mu)}${it.material && extras(it.material) ? `, ${extras(it.material)}` : ""}, run ${it.run_id || it.state}`),
    ["f (GHz)", ...cols.flatMap((k) => cs.map((c) => q(`${head[k]} ${c.name}`)))].join(",")];
  cs[0].f.forEach((f, i) => lines.push([f, ...cols.flatMap((k) => cs.map((c) => (c[k] ? +c[k][i].toFixed(6) : "")))].join(",")));
  const url = URL.createObjectURL(new Blob([lines.join("\r\n") + "\r\n"], { type: "text/csv" }));
  const a = Object.assign(document.createElement("a"), { href: url, download: `${b.label.replace(/[^A-Za-z0-9_.-]+/g, "_").slice(0, 50)}_comparison.csv` });
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

// while a batch runs and its tab is open: refresh its table every 1.5 s
export function batchTick(host) {
  clearTimeout(B.timer);
  B.timer = setTimeout(async () => {
    if (!host.isConnected || host.closest("[hidden]")) return;
    try { B.list = (await X.api("/api/batch")).batches; } catch { return; }
    const ae = document.activeElement;
    if (ae && host.contains(ae) && ae.matches("input, textarea, select")) { batchTick(host); return; }   // do not redraw under the cursor
    draw(host);
    if (B.list.some((b) => b.state === "running")) batchTick(host);
  }, 1500);
}
