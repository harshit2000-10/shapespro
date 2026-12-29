import { Viewer } from "./viewer.js";
import { C, chartCard, niceAxis, freqAxis, angleAxis, fmtNum, figuresIn } from "./charts.js";
import { renderAnalysis, adaptiveCard, drawAdaptive, computePill, barNote } from "./analysis.js";
import { fields3dSection, initFields3d } from "./fields3d.js";
import { renderBatch } from "./batch.js";
import { renderValidationCard } from "./validation.js";
import { drawGapSection } from "./airgap.js";
import { renderCompare } from "./compare.js";
import { renderJoin } from "./join.js";
import { port2Html, bindPort2 } from "./emptyguide.js";
import { drawTDR } from "./tdr.js";
import { lossSection, drawLoss, polarFigure, drawPolarRCS, setPol, smithSection, drawSmith, coleSection, drawCole, rlSection, drawRL, seSection, drawSE, healthBox, deltaSection, drawDelta } from "./lossrcs.js";
import { constSection, drawConst } from "./constitutive.js";

// ===================================================================== helpers
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (t) => String(t ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const MINUS = "−";
const f3 = (x) => fmtNum(x, 3);
const epsStr = (re, im) => `${Number(re).toFixed(3)} ${MINUS} j${Math.abs(im).toFixed(3)}`;
const clock = () => new Date().toTimeString().slice(0, 8);
const RUN_COLORS = ["#D97706", "#0D9488", "#7C3AED", "#2563EB", "#DB2777", "#059669", "#0EA5E9", "#B91C1C"];
const STEPS = ["Geometry", "Material", "Waveguide & band", "Mesh & solver", "RCS setup", "Solve", "Results"];
const NEXT = ["Next: Material", "Next: Waveguide", "Next: Mesh", "Next: RCS setup", "Next: Solve", "Results", ""];
const C0 = 299.792458;                      // speed of light, mm·GHz

const I = {
  check: (c = "#059669", s = 14, w = 2) => `<svg width="${s}" height="${s}" viewBox="0 0 16 16" aria-hidden="true"><path d="M3.5 8.5l3 3 6-7" fill="none" stroke="${c}" stroke-width="${w}" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
  okCircle: (s = 14, bg = "#ECFDF5") => `<svg width="${s}" height="${s}" viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="7" fill="${bg}" stroke="#059669" stroke-width="1.2"/><path d="M4.8 8.3l2.2 2.2 4.2-4.8" fill="none" stroke="#059669" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
  warn: (s = 14, bg = "#FFFBEB") => `<svg width="${s}" height="${s}" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 1.8L15 14H1z" fill="${bg}" stroke="#D97706" stroke-width="1.3" stroke-linejoin="round"/><path d="M8 6v4" stroke="#D97706" stroke-width="1.6" stroke-linecap="round"/><circle cx="8" cy="12" r="0.9" fill="#D97706"/></svg>`,
  x: (c = "#4A5A78", s = 12) => `<svg width="${s}" height="${s}" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8" stroke="${c}" stroke-width="1.6" stroke-linecap="round"/></svg>`,
  info: `<svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true" style="flex-shrink:0;margin-top:1px"><circle cx="8" cy="8" r="6.5" fill="none" stroke="#2563EB" stroke-width="1.4"/><path d="M8 7.2v4" stroke="#2563EB" stroke-width="1.5" stroke-linecap="round"/><circle cx="8" cy="4.9" r="0.9" fill="#2563EB"/></svg>`,
  err: `<svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true" style="flex-shrink:0;margin-top:1px"><circle cx="8" cy="8" r="6.5" fill="none" stroke="#DC2626" stroke-width="1.5"/><path d="M8 4.8v3.8" stroke="#DC2626" stroke-width="1.6" stroke-linecap="round"/><circle cx="8" cy="11" r="0.9" fill="#DC2626"/></svg>`,
  upload: `<svg width="22" height="22" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 15V4M7.5 8.5L12 4l4.5 4.5M4 15v4h16v-4" fill="none" stroke="#2563EB" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
  play: `<svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 2.5l9.5 5.5L4 13.5z" fill="#04121C"/></svg>`,
  spin: (a = "#C9D3E2", b = "#4A5A78") => `<svg class="spin" width="14" height="14" viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6" fill="none" stroke="${a}" stroke-width="2"/><path d="M8 2a6 6 0 0 1 6 6" fill="none" stroke="${b}" stroke-width="2" stroke-linecap="round"/></svg>`,
  todo: `<svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="5.5" fill="none" stroke="#C9D3E2" stroke-width="1.5"/></svg>`,
  back: `<svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true"><path d="M13 8H4M7.5 4.5L4 8l3.5 3.5" fill="none" stroke="#4A5A78" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
  next: `<svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true"><path d="M3 8h9M8.5 4.5L12 8l-3.5 3.5" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
  trash: `<svg width="18" height="18" viewBox="0 0 16 16"><path d="M3 4.5h10M6.5 4.5V3h3v1.5M4.5 4.5l.6 9h5.8l.6-9" fill="none" stroke="#DC2626" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
  chart: `<svg width="44" height="44" viewBox="0 0 16 16" aria-hidden="true"><path d="M1.5 14.5h13M3 12l3.2-4.5 2.6 2.4L13 3.5" fill="none" stroke="#94A3B8" stroke-width="1.1" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
};

async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  const ct = r.headers.get("content-type") || "";
  const body = ct.includes("json") ? await r.json() : await r.arrayBuffer();
  if (!r.ok) throw new Error((body && body.error) || r.statusText);
  return body;
}
const post = (p, d) => api(p, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(d ?? {}) });

// ===================================================================== state
const S = {
  defaults: null, settings: null, shape: null, runs: [], step: 1, maxStep: 1, tab: "model",
  source: "stl", units: "mm", path: "", preset: "PLA", band: "WR-90 (X band)",
  lib: { surface: "gyroid", kind: "sheet", density: 30, cell: 2.465, mode: "tpms" },
  prim: { kind: "block", x: 10, y: 10, z: 5 },
  estimate: null, runName: null, job: { state: "idle", progress: 0, message: "" }, status: "ready",
  logs: [], logSize: 0, sel: null, cache: {}, smag: "dB", pat: 1, wireByStep: false,
  parts: [], active: 0, materials: [], matSel: 0, target: "new", addPreset: "PLA",
  law: { info: null, pred: null, key: "", target: "", inv: null },
  meshBusy: null, geoBusy: null, saTab: "overview", disp: { open: null, src: "lib", kind: "auto", sigma: true, text: "", run: "", busy: false, res: null },
  refine: { state: "idle", sugg: null },
  refit: { validate: true, weight: 5, iterations: 150, st: null, open: false, polling: false }, libOpen: false, flPol: "Both", flFi: null, libForm: { name: "", er: "", ei: "", td: "", ur: "1", ui: "0", source: "", mine: false, date: "" }, libImport: null,
};
// A project: parts stacked along the guide (part 1 faces port 1), each one loaded shape whose
// bodies get materials, plus the materials library. S.shape is the active part's shape.
const AIR = { name: "Air", eps: [1, 0], mu: [1, 0] };
const PPW = { 1: 30, 2: 11, 3: 7.5, 4: 6.5 };     // elements per wavelength at Medium (femsolver.study.PPW)
const ORDER_TXT = { 1: "1 · linear", 2: "2 · quad", 3: "3 · cubic", 4: "4 · quartic" };
const MAT_COLORS = ["#6FAEEA", "#F59E0B", "#10B981", "#A78BFA", "#F472B6", "#64748B", "#EF4444", "#14B8A6"];
let viewer = null, pollTimer = null, toastTimer = null;

// Every shape passes the geometry check first (precheck.py, after the TPMS Geometry Lab): clean ones open the
// gate by themselves, the others when the mesh is repaired or the findings are accepted. Steps 2-7 stay locked until then.
const gateOpen = (p) => !p.shape.precheck || p.shape.precheck.accepted;
const geomOk = () => S.parts.length > 0 && S.parts.every(gateOpen);   // open meshes are voxelized with a 3-axis vote
const activePart = () => S.parts[S.active] || null;
const matByName = (n) => (n === "Air" ? AIR : S.materials.find((m) => m.name === n) || null);
const matColor = (n) => { const i = S.materials.findIndex((m) => m.name === n); return i < 0 ? null : MAT_COLORS[i % MAT_COLORS.length]; };
const partMats = (p) => (p ? [...p.bodies, p.fill].map(matByName).filter(Boolean) : []);
const isMagnetic = (m) => m && (m.mu[0] !== 1 || m.mu[1] !== 0);
// HFSS-style conductivity and coatings (femsolver.study.Material): eps(f) = eps' - j (eps'' + sigma / (w eps0));
// a coating is a sheet resistance, or a film whose sheet impedance gamma / (2 sigma tanh(gamma t / 2)) has its skin effect
const EPS0 = 8.8541878128e-12, MU0 = 4e-7 * Math.PI;
const coatMode = (m) => (m.coating_sigma && m.coating_um ? "film" : m.coating_ohm ? "rs" : "none");
function filmZ(m, fghz) {                                   // complex sheet impedance [re, im] of a film at fghz
  const w = 2 * Math.PI * fghz * 1e9, sig = m.coating_sigma, t = m.coating_um * 1e-6;
  // gamma = sqrt(j w mu0 (sigma + j w eps0)) = sqrt(-w^2 mu0 eps0 + j w mu0 sigma)
  const re = -w * w * MU0 * EPS0, im = w * MU0 * sig, r = Math.hypot(re, im), ang = Math.atan2(im, re) / 2;
  const g = [Math.sqrt(r) * Math.cos(ang), Math.sqrt(r) * Math.sin(ang)];
  const x = [g[0] * t / 2, g[1] * t / 2];                   // tanh(x) for complex x
  const den = Math.cosh(2 * x[0]) + Math.cos(2 * x[1]);
  const th = [Math.sinh(2 * x[0]) / den, Math.sin(2 * x[1]) / den];
  const d = [2 * sig * th[0], 2 * sig * th[1]], dd = d[0] * d[0] + d[1] * d[1];
  return [(g[0] * d[0] + g[1] * d[1]) / dd, (g[1] * d[0] - g[0] * d[1]) / dd];
}
// How the permittivity's loss is given (like HFSS): complex eps (eps', eps''), loss tangent (eps', tan d; eps'' =
// eps' tan d, constant) or bulk conductivity (eps', sigma; eps''(f) = sigma / (w eps0), computed at each frequency)
const lossMode = (m) => m.loss_mode || (m.sigma ? "sigma" : "complex");
const epsLossAt = (m, fghz) => Math.abs(m.eps[1]) + (m.sigma || 0) / (2 * Math.PI * fghz * 1e9 * EPS0);
function lossHint(m) {
  const s = S.settings, fc = (s.f_min_ghz + s.f_max_ghz) / 2, mode = lossMode(m);
  if (mode === "sigma") {
    return `ε = ε′ − jσ/(ωε₀), computed at every frequency (no ε″ to enter): ε″ = ${fmtNum(epsLossAt(m, s.f_min_ghz), 3)} at ${s.f_min_ghz} GHz, ${fmtNum(epsLossAt(m, fc), 3)} at ${fmtNum(fc, 2)} GHz, ${fmtNum(epsLossAt(m, s.f_max_ghz), 3)} at ${s.f_max_ghz} GHz. For conductive fillers such as carbon black or CNT.`;
  }
  if (mode === "tand") return `ε″ = ε′ tan δ = ${fmtNum(Math.abs(m.eps[1]), 4)}, the same at every frequency (a dielectric loss, as a datasheet gives it).`;
  return "ε = ε′ − jε″, the same at every frequency (e.g. a value measured at the band centre).";
}
function coatHint(m) {
  const s = S.settings, fc = (s.f_min_ghz + s.f_max_ghz) / 2;
  const tail = " An impedance sheet on the real surface of every body of this material: it needs the conforming material model.";
  if (coatMode(m) === "film") {
    const z = filmZ(m, fc), delta = 1 / Math.sqrt(Math.PI * fc * 1e9 * MU0 * m.coating_sigma) * 1e6;
    return `Film like an HFSS layered impedance: Z<sub>s</sub> = ${fmtNum(z[0], 3)} ${z[1] < 0 ? "−" : "+"} j${fmtNum(Math.abs(z[1]), 3)} Ω/□ at ${fmtNum(fc, 2)} GHz (1/(σt) = ${fmtNum(1 / (m.coating_sigma * m.coating_um * 1e-6), 3)} Ω/□; skin depth ${fmtNum(delta, 1)} µm ${m.coating_um < delta / 3 ? "≫ thickness: a pure resistance" : "comparable to the thickness: the skin effect is included"}).${tail}`;
  }
  if (coatMode(m) === "rs") return `A frequency-independent sheet resistance, e.g. a measured R<sub>s</sub> = 1/(σ t) of a dip coat.${tail}`;
  return "None: the bodies' surfaces carry no film. Choose a sheet resistance (Ω/□) or a film conductivity and thickness (like HFSS) for a conductive coating such as MWCNT.";
}

const matText = (m) => `${lossMode(m) === "sigma" ? `ε′ ${Number(m.eps[0]).toFixed(3)}` : `ε ${epsStr(m.eps[0], m.eps[1])}`}${isMagnetic(m) ? ` · μ ${epsStr(m.mu[0], m.mu[1])}` : ""}${m.model?.eps ? " · dispersive" : ""}${m.sigma ? ` · σ ${fmtNum(m.sigma, m.sigma < 10 ? 3 : 0)} S/m` : ""}${m.coating_ohm ? ` · coated ${fmtNum(m.coating_ohm, m.coating_ohm < 10 ? 2 : 0)} Ω/□` : ""}${m.coating_sigma && m.coating_um ? ` · film ${fmtNum(m.coating_sigma, 0)} S/m × ${fmtNum(m.coating_um, 1)} µm` : ""}`;
const usedMats = () => [...new Set(S.parts.flatMap((p) => [...p.bodies, p.fill]))].filter((n) => n !== "Air");
const shortMat = (n) => n.replace(" (typical)", "");
function syncActive() {
  S.active = Math.max(0, Math.min(S.active, S.parts.length - 1));
  S.shape = activePart()?.shape || null;
}
function mkMaterial(preset, name) {
  const v = S.defaults.materials[preset] || [2.7, 0.03, 1, 0];
  let n = name || preset, k = 2;
  while (S.materials.some((m) => m.name === n) || n === "Air") n = `${name || preset} ${k++}`;
  const rec = (S.defaults.material_library || []).find((m) => m.name === preset);
  return { name: n, eps: [v[0], -Math.abs(v[1])], mu: [v[2] ?? 1, -Math.abs(v[3] ?? 0)], preset, ...(rec?.model ? { model: rec.model } : {}),
    ...Object.fromEntries(["coating_ohm", "sigma", "coating_sigma", "coating_um"].filter((k) => rec?.[k]).map((k) => [k, rec[k]])) };
}
function fitBodies(bodies, info) {
  const first = bodies[0] || S.materials[0]?.name || "Air";
  return info.bodies.map((_, i) => bodies[i] ?? first);
}
function newPart(info) {
  const s = S.settings, small = Math.max(info.cell_mm[0], info.cell_mm[1]) <= Math.min(s.a_mm, s.b_mm) / 2;
  return { shape: info, placement: info.placement_hint || (small ? "periodic" : "object"), fit: "as_is", cells_thick: 2,
    air_before_mm: 0, bodies: fitBodies([], info), fill: "Air", name: "" };
}
const partName = (p, k) => p.name || p.shape.name.replace(/\.[a-z0-9]{2,5}$/i, "") || `Part ${k + 1}`;
function projectPayload() {
  return {
    parts: S.parts.map((p) => ({ shape_id: p.shape.id, placement: p.placement, fit: p.fit, cells_thick: p.cells_thick,
      air_before_mm: p.air_before_mm, bodies: p.bodies, fill: p.fill, name: p.name })),
    materials: S.materials, active: S.active,
  };
}
let projTimer = null;
function saveProject() {
  clearTimeout(projTimer);
  projTimer = setTimeout(() => post("/api/project", projectPayload()).catch(() => {}), 250);
}
const running = () => S.job.state === "running" || S.job.state === "queued";
const bandName = (k) => k.replace(" (", " · ").replace(")", "");
const runColor = (id) => {
  const chron = [...S.runs].sort((a, b) => a.created.localeCompare(b.created));
  return RUN_COLORS[Math.max(0, chron.findIndex((r) => r.id === id)) % RUN_COLORS.length];
};
const selRun = () => S.runs.find((r) => r.id === S.sel) || S.runs[0] || null;

function log(lvl, msg) {
  S.logs.push({ t: clock(), lvl, msg });
  S.logs = S.logs.slice(-300);
  renderLog();
}

// ===================================================================== calc
// Mirror of femsolver.study.sample_layout (lengths in mm): where the shape sits in the guide.
// Mirror of femsolver.study.sample_layout (lengths in mm): where a part sits in the guide.
function layout(p = activePart()) {
  const s = S.settings, cell = p ? p.shape.cell_mm : [2.465, 2.465, 2.465];
  const a = +s.a_mm, b = +s.b_mm, epc = s.elements_per_cell;
  if (!p || p.placement !== "object") {
    const t = (p ? p.cells_thick : 2) * cell[2];
    let h = Math.min(...cell) / epc;
    if (p && s.averaging !== "conforming") {           // femsolver.study.lattice_h: also resolve lambda in the densest material
      const nMax = Math.max(1, ...partMats(p).map((m) => Math.sqrt(Math.hypot(m.eps[0], m.eps[1]) * Math.hypot(m.mu[0], m.mu[1]))));
      h = Math.min(h, C0 / s.f_max_ghz / nMax / (PPW_LATTICE[s.order || 1] * epc / 6));
    }
    const [gx, gy] = s.side_gap_mm || [0, 0];
    if (p && s.averaging === "conforming") {           // femsolver.study.cell_slab_h
      const f = p.shape.solid_fraction, m = matByName(p.bodies[0]) || AIR, fl = matByName(p.fill) || AIR;
      const n = Math.max(1, Math.sqrt(Math.hypot(f * m.eps[0] + (1 - f) * fl.eps[0], f * m.eps[1] + (1 - f) * fl.eps[1])
        * Math.hypot(f * m.mu[0] + (1 - f) * fl.mu[0], f * m.mu[1] + (1 - f) * fl.mu[1])));
      const order = s.order || 1;
      h = C0 / s.f_max_ghz / n / (PPW[order] * epc / 6);
      h = order === 1 ? Math.min(h, t * 1.5 / epc) : Math.min(h, t);
    }
    const gapErr = 2 * gx >= a || 2 * gy >= b ? `Side gaps ${gx} × ${gy} mm leave no sample in the ${a} × ${b} mm opening.` : null;
    return { obj: false, thick: t, h, size: [a - 2 * gx, b - 2 * gy, t], cover: [(a - 2 * gx) / a, (b - 2 * gy) / b], fills: true, error: gapErr, offset: [gx, gy] };
  }
  const fill = p.fit === "fill";
  const size = [fill ? a : cell[0], fill ? b : cell[1], cell[2]];
  const error = !fill && (size[0] > a * (1 + 1e-6) || size[1] > b * (1 + 1e-6))
    ? `The object is ${size[0].toFixed(2)} × ${size[1].toFixed(2)} mm across the guide, larger than the ${a} × ${b} mm opening. Rotate it, choose “Stretch to fill”, or pick a bigger waveguide.` : null;
  const cover = [Math.min(size[0] / a, 1), Math.min(size[1] / b, 1)];
  const nMax = Math.max(1, ...partMats(p).map((m) => Math.sqrt(Math.hypot(m.eps[0], m.eps[1]) * Math.hypot(m.mu[0], m.mu[1]))));
  const lam = C0 / s.f_max_ghz / nMax, order = s.order || 1;
  let h = lam / (PPW[order] * epc / 6);
  const filled = (p.shape.bodies.length === 1 && p.shape.solid_fraction >= 0.999) || s.averaging === "conforming";   // mesh follows the shape
  h = order === 1 || !filled ? Math.min(h, Math.min(...size) * 1.5 / epc) : Math.min(h, size[2]);
  return { obj: true, thick: size[2], h, size, cover, fills: Math.min(...cover) >= 0.97, error, offset: [(a - size[0]) / 2, (b - size[1]) / 2] };
}

// The whole stack: per-part layouts, total thickness, and what the run can compute.
function stackLayout() {
  const Ls = S.parts.map((p) => layout(p));
  const thick = Ls.reduce((t, L, k) => t + L.thick + (k ? +S.parts[k].air_before_mm || 0 : 0), 0);
  const errors = Ls.map((L, k) => (L.error ? (S.parts.length > 1 ? `Part ${k + 1}: ` : "") + L.error : null)).filter(Boolean);
  return { Ls, thick, fills: Ls.length > 0 && Ls.every((L) => L.fills), error: errors.join(" ") || null,
    h: Ls.length ? Math.min(...Ls.map((L) => L.h)) : 0.4 };
}

const pct1 = (x) => (x * 100).toFixed(x > 0.995 && x < 1 ? 1 : 0) + " %";
const isObj = () => activePart()?.placement === "object";
const maxThreads = () => S.defaults?.cpu?.max_threads || 8;
// the estimate says the run cannot fit in this PC's memory (the server refuses it too: femsolver.study.TOO_LARGE)
const tooLarge = () => !!(S.estimate?.total_gb && S.estimate.memory_gb > 2 * S.estimate.total_gb);

function calc() {
  const s = S.settings;
  const L = layout(), ST = stackLayout();
  const a = +s.a_mm, f1 = +s.f_min_ghz, f2 = +s.f_max_ghz, n = +s.n_freq;
  const fc = a ? C0 / (2 * a) : 0;
  const cell = S.shape ? S.shape.cell_mm : [2.465, 2.465, 2.465];
  return {
    fc10: fc, fc20: 2 * fc, bandBad: !(f1 > fc && f2 > f1 && n >= 3),
    df: n > 1 ? (f2 - f1) / (n - 1) : 0, thick: L.thick, L, ST,
    tileA: a / cell[0], tileB: s.b_mm / cell[1],
    elem: ST.h,
    plateLam: f1 ? s.panel_mm[0] / (C0 / f1) : 0,
  };
}

function presetOf(m) {
  const same = (v) => v && Math.abs(v[0] - m.eps[0]) < 1e-9 && Math.abs(v[1] - Math.abs(m.eps[1])) < 1e-9
    && Math.abs((v[2] ?? 1) - m.mu[0]) < 1e-9 && Math.abs((v[3] ?? 0) - Math.abs(m.mu[1])) < 1e-9;
  if (m.preset && same(S.defaults.materials[m.preset])) return m.preset;
  for (const [k, v] of Object.entries(S.defaults.materials)) {
    if (v && Math.abs(v[0] - m.eps[0]) < 1e-9 && Math.abs(v[1] - Math.abs(m.eps[1])) < 1e-9
      && Math.abs((v[2] ?? 1) - m.mu[0]) < 1e-9 && Math.abs((v[3] ?? 0) - Math.abs(m.mu[1])) < 1e-9) return k;
  }
  return "Custom";
}

function autoName() {
  const base = S.parts.length > 1 ? `${S.parts.length}-part stack` : S.shape ? S.shape.name.replace(/\.[a-z0-9]{2,5}$/i, "") : "study";
  return `${base} – ${usedMats().map(shortMat).join(" + ") || "air"}`;
}

// ===================================================================== init
async function init() {
  const st = await api("/api/state");
  S.defaults = st;
  S.law.info = await api("/api/designlaw").catch(() => null);
  S.settings = structuredClone(st.settings);
  restoreSettings();
  S.settings.threads = Math.max(1, Math.min(S.settings.threads || maxThreads(), maxThreads()));
  if (S.settings.auto_system === undefined) S.settings.auto_system = true;
  syncAuto();
  if (S.settings.excitation === "floquet") S.settings.excitation = "waveguide";   // the plane-wave (array) run was removed
  if ("solver" in S.settings) { delete S.settings.solver; S.settings.order = Math.min(S.settings.order || 1, 3); }   // NGSolve was removed
  if (!S.materials.length) S.materials = [mkMaterial("PLA")];
  S.runs = st.runs;
  S.sel = S.runs[0]?.id || null;
  viewer = new Viewer($("#vp"));
  bindStatic();
  // keeps the server alive while a window is open, and shows a run started from another window
  setInterval(() => api("/api/ping").then((r) => {
    if (r.busy && !running()) { S.job = { state: "running", progress: 0, message: "" }; S.status = "running"; startPolling(); renderAll(); }
  }).catch(() => {}), 10000);
  log("INFO", `ShapeSpro ${st.version} started · FEM solver ready`);
  log("INFO", "Load a 3D shape (unit cell or whole object), or choose “Load example project” to explore finished results.");
  if (!st.example) $("#vpTip").hidden = true;
  const byId = Object.fromEntries((st.shapes || []).map((x) => [x.id, x]));
  if (st.project?.parts) {                    // the project another window (or before a reload) saved
    if (st.project.materials?.length) S.materials = st.project.materials;
    S.parts = st.project.parts.filter((q) => byId[q.shape_id]).map((q) => {
      const info = byId[q.shape_id];
      return { ...newPart(info), ...q, shape: info, bodies: fitBodies(q.bodies || [], info) };
    });
    S.active = st.project.active || 0;
  } else if (st.shape) {
    S.parts = [newPart(st.shape)];
  }
  syncActive();
  if (S.parts.length) { await ensureMeshes(); updateViewer(true); refreshEstimate(); }
  const q = new URLSearchParams(location.search);              // deep links: ?tab=results, ?step=1..7
  if (["model", "results", "batch"].includes(q.get("tab"))) S.tab = q.get("tab");
  else if (q.get("tab") === "validation") S.tab = "results";            // validation is a section of Results now
  if (+q.get("step") >= 1 && +q.get("step") <= 7 && (S.parts.length || +q.get("step") === 1)) { S.step = +q.get("step"); S.maxStep = Math.max(S.maxStep, S.step); }
  if (q.has("r")) history.replaceState(null, "", location.pathname);     // after a hard refresh: a clean address again
  if (st.job && (st.job.state === "running" || st.job.state === "queued")) {
    S.job = { state: st.job.state, progress: st.job.progress || 0, message: st.job.message || "" };
    S.status = "running";
    startPolling();
  }
  renderAll();
}

function bindStatic() {
  $("#btnAbout").onclick = $("#slAbout").onclick = () => openAbout();
  $("#btnRefresh").onclick = hardRefresh;
  $("#slRuns").onclick = () => { S.tab = "results"; S.step = 7; renderAll(); };
  $("#slNew").onclick = () => { S.target = "new"; S.source = "lib"; goStep(1); };
  const pref = (k, v) => { try { if (v === undefined) return localStorage.getItem(k); localStorage.setItem(k, v); } catch { /* storage unavailable */ } return null; };
  const setSide = (c) => { $("#app").classList.toggle("collapsed", c); pref("shapespro.side", c ? "1" : "0"); };
  setSide(pref("shapespro.side") === "1");
  $("#sideCollapse").onclick = () => setSide(!$("#app").classList.contains("collapsed"));
  const setCon = (open) => { $("#console").classList.toggle("closed", !open); $("#conToggle").setAttribute("aria-expanded", open); pref("shapespro.console", open ? "1" : "0"); };
  setCon(pref("shapespro.console") === "1");
  $("#conToggle").onclick = () => setCon($("#console").classList.contains("closed"));
  $("#clearLog").onclick = () => { S.logs = []; renderLog(); };
  $("#btnStop").onclick = askStop;
  $("#fileIn").onchange = (e) => { if (e.target.files[0]) uploadFile(e.target.files[0]); e.target.value = ""; };
  $("#matFileIn").onchange = (e) => { if (e.target.files[0]) importMaterialFile(e.target.files[0]); e.target.value = ""; };
  $("#vpDrop").onclick = $("#vpBrowse").onclick = () => $("#fileIn").click();
  $("#vpLib").onclick = () => { S.source = "lib"; goStep(1); };
  $("#vpSample").onclick = () => loadExample(false);
  $$("[data-vmode]").forEach((b) => b.onclick = () => { viewer.setMode(b.dataset.vmode); renderViewportChrome(); });
  $("#vpWire").onclick = () => { viewer.setWire(!viewer.wire); renderViewportChrome(); };
  $("#vpFit").onclick = () => viewer.fit();
  $("#vpSnap").onclick = () => {
    const { w, h } = viewer.snapshot(`ShapeSpro_${viewer.mode}.png`);
    const m = $("#vpSnapMsg");
    m.innerHTML = `${I.check("#10B981")} Snapshot saved as PNG (${w} × ${h})`;
    m.hidden = false;
    setTimeout(() => (m.hidden = true), 1800);
  };
  const vp = $("#vp");
  ["dragover", "dragenter"].forEach((ev) => window.addEventListener(ev, (e) => { e.preventDefault(); $("#vpDrop").classList.add("over"); }));
  window.addEventListener("dragleave", () => $("#vpDrop").classList.remove("over"));
  window.addEventListener("drop", (e) => {
    e.preventDefault();
    $("#vpDrop").classList.remove("over");
    const f = e.dataTransfer.files[0];
    if (f) uploadFile(f);
  });
  window.addEventListener("keydown", (e) => { if (e.key === "Escape") closeDialog(); });
  void vp;
}

// ===================================================================== render: shell
function renderAll() {
  renderChrome();
  renderPill();
  renderSteps();
  renderDetails();
  renderFooter();
  renderTabs();
  renderConsoleBar();
  renderViewportChrome();
  if (S.tab === "results") renderResults();
  if (S.tab === "batch") renderBatch($("#batch"), batchContext());
}

const batchContext = () => ({
  S, api, post, projectPayload, geomOk, toast, log, askStop, getRun,
  openRun: (id) => { S.sel = id; S.tab = "results"; S.step = 7; S.cmpOn = false; S.joinOn = false; renderAll(); },
  startBatch: () => { S.job = { state: "running", progress: 0, message: "Starting the batch…" }; S.status = "running"; startPolling(true); },
});

function renderPill() {
  const p = $("#pill"), pct = Math.round(S.job.progress * 100);
  const st = running() ? "running" : S.status;
  p.className = "pill " + st;
  p.innerHTML = {
    ready: `<span class="dot"></span><span>Ready</span>`,
    running: `<span class="dot"></span><span>Running ${pct}%</span><span class="mini"><span style="width:${pct}%"></span></span>`,
    finished: `${I.check()}<span>Finished</span>`,
    cancelled: `${I.x("#B45309", 14)}<span>Stopped</span>`,
    failed: `${I.x("#B91C1C", 14)}<span>Failed</span>`,
  }[st] || "";
  const stop = $("#btnStop");
  if (stop) stop.hidden = !running();
}

// Stop the running simulation: the server terminates its solver process at once; nothing is saved.
function askStop() {
  if (!running()) return;
  const pct = Math.round(S.job.progress * 100);
  $("#dialogHost").innerHTML = `<div class="scrim" id="scrim"><div class="dialog confirm" role="alertdialog" aria-modal="true" aria-labelledby="ps-t" aria-describedby="ps-d">
    <div class="bd"><span class="ic" aria-hidden="true">${I.x("#DC2626", 18)}</span><div><h2 id="ps-t">Stop the simulation?</h2>
      <p id="ps-d">The run is ${pct}% done (${esc(S.job.message || "running")}). It stops immediately and nothing from it is saved; your settings stay as they are.${S.job.batch ? " The studies of the batch still waiting are skipped; the finished ones are kept." : ""}</p></div></div>
    <div class="foot"><button type="button" class="btn btn-sec" id="dCancel">Keep running</button><button type="button" class="btn btn-del" id="dOk">Stop simulation</button></div></div></div>`;
  $("#dCancel").onclick = closeDialog;
  $("#dOk").onclick = async () => {
    closeDialog();
    try { await post("/api/job/cancel"); log("WARN", "Stopping the simulation…"); }
    catch (e) { toast("warn", "Could not stop", e.message); }
  };
  $("#dOk").focus();
}

function stepSummary(i) {
  const s = S.settings, c = calc(), ok = geomOk();
  const used = usedMats();
  return [
    S.parts.length > 1 ? `${S.parts.length} parts · ${c.ST.thick.toFixed(2)} mm` : S.shape ? S.shape.name : "No shape loaded",
    ok ? (used.length === 1 ? matText(matByName(used[0])) : `${used.length} materials`) : "—",
    ok ? `${s.ports === 1 ? "1-port · " : ""}${s.a_mm}×${s.b_mm} · ${s.f_min_ghz}–${s.f_max_ghz} GHz` : "—",
    ok ? (S.estimate?.unknowns ? `~${Math.round(S.estimate.unknowns / 1000)}k unknowns` : `${s.elements_per_cell}/cell`) : "—",
    ok ? (c.ST.fills ? `${s.panel_mm[0]}×${s.panel_mm[1]} mm` : "n/a · partial object") : "—",
    running() ? `Running ${Math.round(S.job.progress * 100)}%` : ok ? (S.status === "finished" ? "Finished" : "Ready") : "—",
    `${S.runs.length} run(s)`,
  ][i];
}

function stepDone(n) {
  const ok = geomOk();
  if (n === 1) return ok;
  if (n <= 5) return ok && S.maxStep > n;
  return S.runs.length > 0;
}

const STEP_ICONS = ["i-cube", "i-layers", "i-wave", "i-grid", "i-target", "i-play", "i-chart"];
const svgUse = (id, cls = "ico") => `<svg class="${cls}" aria-hidden="true"><use href="#${id}"/></svg>`;

function renderSteps() {
  let done = 0;
  $("#steps").innerHTML = STEPS.map((label, i) => {
    const n = i + 1, active = n === S.step, d = stepDone(n);
    const locked = n > 1 && !geomOk() && !(n === 7 && S.runs.length);
    if (d) done++;
    const sum = stepSummary(i);
    const mark = n === 7 ? (S.runs.length ? "↗" : "○") : d ? "✓" : "○";
    return `<li><button type="button" class="step ${active ? "active" : ""}" data-step="${n}" ${locked ? "disabled" : ""} title="${esc(label)}"
      aria-current="${active ? "step" : "false"}" aria-label="Step ${n}, ${label}${d ? ", done" : ""}${locked ? ", locked until a shape is loaded" : ""}">
      ${svgUse(STEP_ICONS[i])}
      <span class="txt"><span class="lbl">${label}</span><span class="sum ${sum === "—" || sum === "No shape loaded" ? "none" : ""}">${esc(sum)}</span></span>
      <span class="mark ${d && n < 7 ? "done" : ""}" aria-hidden="true">${mark}</span></button></li>`;
  }).join("");
  $("#doneCount").textContent = `${done} / 7`;
  $$("#steps .step").forEach((b) => b.onclick = () => goStep(+b.dataset.step));
  $("#det-h").textContent = STEPS[S.step - 1];
  $("#stepOf").textContent = `Step ${S.step} of 7 · property inspector`;
}

// Header, sidebar project links, status bar: the parts of the shell outside the workspace.
function renderChrome() {
  const P = S.parts;
  const proj = !P.length ? "New study" : P.length > 1 ? `${P.length}-part stack · ${P.map((p, k) => partName(p, k)).join(" + ")}` : partName(P[0], 0);
  $("#projName").textContent = proj;
  $("#projName").title = proj;
  const where = { model: STEPS[S.step - 1], results: "Results", batch: "Batch" }[S.tab] || "";
  $("#crumb").innerHTML = `Workspace<span class="sep">/</span>${esc(S.tab === "model" ? "Setup" : "Analysis")}<span class="sep">/</span><b>${esc(where)}</b>`;
  $("#runCount").textContent = S.runs.length;
  const busy = running(), h = $("#health");
  h.classList.toggle("busy", busy);
  h.innerHTML = `<span class="status-dot"></span><span>${busy ? `Solving · ${Math.round(S.job.progress * 100)}%` : "Solver ready"}<small>${busy ? esc(S.job.message || "") : `Local · built-in FEM · ${S.settings?.threads ?? "?"} cores`}</small></span>`;
  $("#verTxt").textContent = `v${S.defaults?.version || ""} · local`;
  const used = usedMats();
  const st = busy ? `Running ${Math.round(S.job.progress * 100)}%` : { finished: "Finished", cancelled: "Stopped", failed: "Failed" }[S.status] || "Ready";
  const dot = busy ? "#D97706" : S.status === "failed" ? "#DC2626" : "#16A34A";
  $("#sbLeft").innerHTML = `${esc(proj)}${used.length ? `<span class="sep">/</span>${esc(used.map(shortMat).join(", "))}` : ""}`;
  $("#sbRight").innerHTML = `SI units · mm, GHz<span class="sep">·</span>${S.settings ? `${S.settings.f_min_ghz}–${S.settings.f_max_ghz} GHz` : ""}<span class="sep">·</span><span class="status-dot" style="background:${dot}"></span>${st}`;
}

function goStep(n) {
  if (n > 1 && S.parts.length && !geomOk() && !(n === 7 && S.runs.length)) {
    toast("warn", "Geometry check first", "A shape has not passed the geometry check. Repair the mesh or continue with its findings in step 1.");
    n = 1;
  }
  const prev = S.step;
  S.step = n;
  S.maxStep = Math.max(S.maxStep, n);
  if (n === 7) S.tab = "results";
  else S.tab = "model";
  if (viewer && S.shape) {
    if (n === 3) viewer.setMode("guide");
    else if (prev === 3 && n !== 3) viewer.setMode("cell");
    if (n === 4) { viewer.setWire(true); S.wireByStep = true; }
    else if (S.wireByStep) { viewer.setWire(false); S.wireByStep = false; }
  }
  renderAll();
}

function renderFooter() {
  const ok = geomOk();
  $("#detFoot").innerHTML = `
    <button type="button" class="btn btn-sec" id="fBack" ${S.step === 1 ? "disabled" : ""}>${I.back} Back</button>
    ${S.step < 7 ? `<button type="button" class="btn btn-pri" id="fNext" ${ok ? "" : "disabled"}>${NEXT[S.step - 1]} ${I.next}</button>` : ""}`;
  $("#fBack").onclick = () => goStep(Math.max(1, S.step - 1));
  if ($("#fNext")) $("#fNext").onclick = () => goStep(Math.min(7, S.step + 1));
}

function renderTabs() {
  const tabs = [["model", "3D Model", "", "i-cube"], ["results", "Results", S.runs.length ? String(S.runs.length) : "", "i-chart"],
    ["batch", "Batch", S.job.batch ? `${S.job.batch.i + 1}/${S.job.batch.n}` : "", "i-layers"]];
  $("#tabs").innerHTML = tabs.map(([k, l, b, ic]) =>
    `<button type="button" role="tab" class="tab ${S.tab === k ? "on" : ""}" aria-selected="${S.tab === k}" data-tab="${k}">${svgUse(ic)}${l}${b ? `<span class="badge">${b}</span>` : ""}</button>`).join("");
  $$("#tabs .tab").forEach((b) => b.onclick = () => { S.tab = b.dataset.tab; renderAll(); });
  ["model", "results", "batch"].forEach((k) => ($("#pane-" + k).hidden = S.tab !== k));
}

function renderConsoleBar() {
  const pct = running() ? Math.round(S.job.progress * 100) : S.status === "finished" ? 100 : 0;
  $("#conFill").style.width = pct + "%";
  $("#conTrack").setAttribute("aria-valuenow", pct);
  const st = $("#conStage");
  st.className = "stage" + (running() ? " run" : S.status === "finished" ? " fin" : "");
  st.textContent = running() ? `${pct}% · ${S.job.message || ""}` : S.status === "finished" ? "100% · Finished"
    : S.status === "cancelled" ? "Stopped · nothing saved" : S.status === "failed" ? "Failed · see messages" : "Idle";
}

function renderLog() {
  const n = (lv) => S.logs.filter((l) => l.lvl === lv).length;
  const nw = n("WARN"), ne = n("ERR");
  $("#nMsg").textContent = S.logs.length;
  $("#nWarn").textContent = nw;
  $("#nErr").textContent = ne;
  $("#nWarn").className = nw ? "warn" : "";
  $("#nErr").className = ne ? "err" : "";
  $("#log").innerHTML = S.logs.map((l) =>
    `<div class="log-row lv-${l.lvl}"><span class="t">${l.t}</span><span class="l">${l.lvl}</span><span class="m" title="${esc(l.msg)}">${esc(l.msg)}</span></div>`).join("");
}

function renderViewportChrome() {
  const has = !!S.shape;
  $("#vpEmpty").hidden = has;
  ["#vpTools", "#vpInfo", "#vpHint"].forEach((s) => ($(s).hidden = !has));
  if (!has) { $("#vpLegend").hidden = true; return; }
  const mode = viewer.mode, s = S.settings, sh = S.shape, c = calc();
  $$("[data-vmode]").forEach((b) => { const on = b.dataset.vmode === mode; b.classList.toggle("on", on); b.setAttribute("aria-checked", on); });
  $("#vpWire").classList.toggle("on", viewer.wire);
  $("#vpWire").setAttribute("aria-pressed", viewer.wire);
  const L = c.L, multi = S.parts.length > 1;
  $("[data-vmode=cell]").textContent = multi ? `Part ${S.active + 1}` : L.obj ? "Shape" : "Unit cell";
  const unitM = !!s.floquet_guide;
  $("[data-vmode=guide]").textContent = unitM ? "Infinite array in waveguide" : multi ? "Stack in waveguide" : L.obj ? "Object in waveguide" : "Sample in waveguide";
  const rows = mode === "guide" && unitM ? (() => {
    const G = unitGuide(), cl = s.floquet_fit === "whole" ? G.fitTo : G.cell;
    return [
      ["Guide", `${bandName(S.band).split(" ·")[0] === "Custom" ? "" : bandName(S.band).split(" ·")[0] + " · "}${s.a_mm} × ${s.b_mm} mm`],
      ["Model", "infinite array · one unit cell"],
      ["Unit cell", `${cl[0].toFixed(3)} × ${cl[1].toFixed(3)} mm${s.floquet_fit === "whole" ? " · scaled" : ""}`],
      ["Fills", s.floquet_fit === "whole" ? `${G.fitN[0]} × ${G.fitN[1]} whole cells · ∞ (walls mirror)` : `${G.nx.toFixed(2)} × ${G.ny.toFixed(2)} cells · ∞ (walls mirror)`],
      ["Thickness", `${c.ST.thick.toFixed(3)} mm`],
      ["TE₁₀ = 2 waves", `±${G.th(s.f_min_ghz).toFixed(1)}° → ±${G.th(s.f_max_ghz).toFixed(1)}°`],
      ["Behind it", s.ports === 1 ? "metal short (one-port)" : "port 2 (two-port)"],
      ["Band", `${s.f_min_ghz}–${s.f_max_ghz} GHz`]];
  })() : mode === "guide" ? [
    ["Guide", `${bandName(S.band).split(" ·")[0] === "Custom" ? "" : bandName(S.band).split(" ·")[0] + " · "}${s.a_mm} × ${s.b_mm} mm`],
    multi ? ["Stack", `${S.parts.length} parts · ${usedMats().length} materials`]
      : L.obj ? ["Placement", `${activePart().fit === "fill" ? "stretched" : "centred"} · ${pct1(L.cover[0])} × ${pct1(L.cover[1])}`]
      : ["Tiling", `${c.tileA.toFixed(2)} × ${c.tileB.toFixed(2)} × ${activePart().cells_thick} cells`],
    ["Thickness", `${c.ST.thick.toFixed(3)} mm`],
    ["Air gaps", s.ports === 1 ? `${gapMM()} mm · metal short behind` : `${gapMM()} mm / ${gapMM()} mm${s.gap_auto ? " · auto" : ""}${s.port2 === "pml" ? " · PML behind" : ""}`],
    ["Band", `${s.f_min_ghz}–${s.f_max_ghz} GHz`],
  ] : [
    ["File", sh.name], ["Size", sh.cell_mm.map((v) => v.toFixed(3)).join(" × ") + " mm"],
    ["Triangles", sh.triangles.toLocaleString("en-US")], ["Solid fraction", (sh.solid_fraction * 100).toFixed(2) + " %"],
    ["Watertight", sh.watertight ? "✓ yes" : `no · ${defectText(sh)}`],
    ...(sh.precheck ? [["Geometry check", gateBadge(sh.precheck)[1]]] : []),
    ...(sh.quality ? [["Mesh quality", VERDICT[sh.quality.verdict][1]]] : []),
    ...(geoNow(sh)?.wall ? [["Wall · pore", `${geoNow(sh).wall.mean_mm.toFixed(3)} · ${geoNow(sh).pore ? geoNow(sh).pore.mean_mm.toFixed(3) : "—"} mm`]] : []),
    ...(sh.bodies.length > 1 ? [["Bodies", `${sh.bodies.length} · ${[...new Set(activePart().bodies)].map(shortMat).join(", ")}`]] : []),
  ];
  $("#vpInfo").innerHTML = `<div class="cap">${mode === "guide" ? (unitM ? "Infinite array in waveguide" : multi ? "Stack in waveguide" : L.obj ? "Object in waveguide" : "Sample in waveguide")
    : multi ? `Part ${S.active + 1} · ${esc(partName(activePart(), S.active))}` : L.obj ? "Whole object" : "Unit cell"}</div><div class="rows">${rows.map(([k, v], i) =>
    `<div><span>${k}</span><span style="${i === 4 && mode === "cell" ? `color:${sh.watertight ? "#047857" : "#B45309"}` : ""}">${esc(v)}</span></div>`).join("")}</div>`;
  $("#vpHint").textContent = mode === "cell" ? "Drag to orbit · Scroll to zoom · Fit view resets" : "Drag to orbit · Fit view resets the section view";
  const lg = $("#vpLegend");
  lg.hidden = mode !== "guide";
  if (mode === "guide") {
    lg.innerHTML = `${usedMats().map((n) => `<span><span class="sw" style="width:10px;height:10px;border-radius:2px;background:${matColor(n)}"></span>${esc(shortMat(n))}</span>`).join("")}
      <span><span style="width:10px;height:10px;border-radius:2px;background:rgba(46,230,214,0.3);border:1.5px solid #0D9488"></span>Port 1 (incident)</span>
      ${s.ports === 1 ? `<span><span style="width:10px;height:10px;border-radius:2px;background:#9CA3AF"></span>Metal short (one-port)</span>`
        : `<span><span style="width:10px;height:10px;border-radius:2px;background:rgba(139,92,246,0.3);border:1.5px solid #7C3AED"></span>Port 2</span>`}
      <span><span style="width:12px;height:8px;border:1.5px solid #475569;border-radius:1px"></span>Guide ${s.a_mm} × ${s.b_mm} mm</span>
      <span><svg width="14" height="8" viewBox="0 0 14 8" aria-hidden="true"><path d="M1 4H11M8 1L12 4L8 7" fill="none" stroke="#0D9488" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>Incident wave</span>`;
  }
}

// ===================================================================== details per step
// Air line between each port and the sample (femsolver.study.gap_rule): with "Auto" the slowest evanescent mode the
// ports do not treat exactly (beyond the first port_modes) decays 40 dB at f_max; on gmsh meshes the exactly
// treated evanescent modes also decay 30 dB (their discrete modes are not quite orthogonal on an unstructured port).
function gapRule() {
  const s = S.settings, a = Math.max(+s.a_mm, +s.b_mm) * 1e-3, b = Math.min(+s.a_mm, +s.b_mm) * 1e-3;
  const k0 = 2 * Math.PI * s.f_max_ghz * 1e9 / C0M, np = Math.max(1, +s.port_modes || 1);
  const modes = [];                                     // femsolver.waveguide.rect_modes order: kc, then TE before TM
  for (let m = 0; m < 12; m++) for (let n = 0; n < 12; n++) {
    const kc = Math.hypot(m / a, n / b) * Math.PI;
    if (m || n) modes.push([kc, 0, `TE${m}${n}`]);
    if (m && n) modes.push([kc, 1, `TM${m}${n}`]);
  }
  modes.sort((x, y) => x[0] - y[0] || x[1] - y[1]);
  const unstructured = (s.mesher || "gmsh") === "gmsh";
  let best = null;
  for (let i = 0; i < modes.length; i++) {
    const [kc, , name] = modes[i];
    if (kc <= k0 * (1 + 1e-9)) continue;
    const alpha = Math.sqrt(kc * kc - k0 * k0);
    const c = i >= np ? [Math.log(100) / alpha, name, 40] : unstructured ? [Math.log(10 ** 1.5) / alpha, name, 30] : null;
    if (c && (!best || c[0] > best[0])) best = c;
    if (i >= np) break;
  }
  if (!best) return { mm: 150, mode: null, db: null };
  return { mm: Math.min(Math.max(Math.ceil(best[0] * 1e3 * 2) / 2, 5), 150), mode: best[1], db: best[2] };
}
const requiredGap = () => gapRule().mm;
const C0M = 299792458;
const PPW_LATTICE = { 1: 22, 2: 11, 3: 7.5, 4: 6.5 };    // femsolver.study.PPW_LATTICE
const gapMM = (auto = S.settings.gap_auto) => (auto ? (S.estimate?.gap_mm ?? requiredGap()) : +S.settings.gap_mm);
const gapRow = () => {
  const s = S.settings;
  return `<span class="k">Air gap to ports</span><div style="display:flex;gap:8px;align-items:center;min-width:0">
    ${seg("c2", [["1", "Auto"], ["0", "Set"]], s.gap_auto ? "1" : "0", "data-gauto")}
    ${s.gap_auto ? `<span class="mono" style="white-space:nowrap">${gapMM().toFixed(1)} mm</span>`
      : `<div class="field" style="max-width:110px"><input id="wGap" type="text" inputmode="decimal" value="${esc(s.gap_mm)}" aria-label="Air gap to ports"><span class="u">mm</span></div>`}</div>`;
};
const gapHint = () => {
  const s = S.settings, req = requiredGap(), g = gapMM();
  const r = gapRule(), np = +s.port_modes || 1;
  return s.gap_auto ? `<div class="hint">Auto: ${!r.mode ? "" : r.db === 40
      ? `${r.mode}, the slowest evanescent mode at ${s.f_max_ghz} GHz that the ${np === 1 ? "single-mode ports do" : `${np} port modes do`} not absorb exactly, decays 40 dB over ${req.toFixed(1)} mm of air`
      : `${r.mode} decays 30 dB over ${req.toFixed(1)} mm of air: the ports absorb it exactly, but on the unstructured gmsh port mesh its discrete mode is not quite orthogonal to TE₁₀ (on the grid meshes ${np} port modes allow a shorter line)`}, so the ports do not see the sample's near field (verification rule A4). More port modes shorten it.</div>`
    : g < req / 2 ? `<div class="err-line">${I.err}${g} mm is shorter than half the ${req.toFixed(1)} mm the evanescent modes need to decay 40 dB: results may carry port-truncation error. Use Auto.</div>`
    : g < req ? `<div class="hint warn-t">${g} mm is between half and all of the ${req.toFixed(1)} mm the evanescent modes need; the multi-mode ports absorb most of the remainder.</div>` : "";
};

const fieldRow = (id, label, value, unit, extra = "") =>
  `<label for="${id}">${label}</label><div class="field ${extra.includes("readonly") ? "ro" : ""}"><input id="${id}" type="text" inputmode="decimal" value="${esc(value)}" ${extra}>${unit ? `<span class="u">${unit}</span>` : ""}</div>`;
const selectRow = (id, label, opts, cur) =>
  `<label for="${id}">${label}</label><div class="field sel"><select id="${id}">${opts.map(([v, t]) => `<option value="${esc(v)}" ${String(v) === String(cur) ? "selected" : ""}>${esc(t)}</option>`).join("")}</select></div>`;
const seg = (cls, items, cur, attr) =>
  `<div class="seg ${cls}" role="radiogroup">${items.map(([v, t]) => `<button type="button" role="radio" aria-checked="${v === cur}" class="${v === cur ? "on" : ""}" ${attr}="${v}">${t}</button>`).join("")}</div>`;

function renderDetails() {
  const el = $("#details");
  el.innerHTML = [detGeometry, detMaterial, detWaveguide, detMesh, detRcs, detSolve, detResults][S.step - 1]();
  BIND[S.step - 1]?.(el);
  if (S.step === 2) refreshLaw();
}

const UNIT_NOTE = `<span class="hint">Mesh files (STL, OBJ, PLY, GLB) use this unit; 3MF and STEP/IGES files carry their own.</span>`;
function partsList() {
  if (!S.parts.length) return "";
  const ST = stackLayout();
  return `<section class="col" style="gap:6px" aria-labelledby="pl-h">
    <div style="display:flex;align-items:center;justify-content:space-between"><span class="lab" id="pl-h">Parts · port 1 → port 2</span>
      <span class="mono" style="font-size:11.5px;color:#5F6E8A">${ST.thick.toFixed(3)} mm total</span></div>
    <div class="runs" role="listbox" aria-label="Parts">${S.parts.map((p, k) => {
      const on = k === S.active, L = ST.Ls[k];
      const dots = [...new Set(p.bodies)].map((n) => `<span class="sw" style="background:${matColor(n) || "#CBD5E1"}" title="${esc(n)}"></span>`).join("");
      return `<div class="run ${on ? "sel" : ""}" style="display:flex;align-items:center;gap:6px;cursor:pointer" role="option" aria-selected="${on}" data-part="${k}" tabindex="0">
        <span class="mono" style="font-size:11px;color:#5F6E8A;width:20px">P${k + 1}</span>${dots}
        <span style="display:flex;flex-direction:column;gap:2px;min-width:0;flex:1"><span class="n">${esc(partName(p, k))}</span>
          <span class="m">${p.placement === "object" ? "object" : `${p.cells_thick} cells`} · ${L.thick.toFixed(2)} mm${k && p.air_before_mm ? ` · ${p.air_before_mm} mm air before` : ""}${p.fill !== "Air" ? ` · fill ${esc(shortMat(p.fill))}` : ""}</span></span>
        <button type="button" class="btn-icon" data-pmove="${k},-1" aria-label="Move part ${k + 1} towards port 1" ${k === 0 ? "disabled" : ""}>↑</button>
        <button type="button" class="btn-icon" data-pmove="${k},1" aria-label="Move part ${k + 1} towards port 2" ${k === S.parts.length - 1 ? "disabled" : ""}>↓</button>
        <button type="button" class="btn-icon" data-pdel="${k}" aria-label="Remove part ${k + 1}">${I.x()}</button></div>`;
    }).join("")}</div></section>`;
}

const replaceId = () => (S.parts.length && S.target === "replace" ? activePart().shape.id : null);

function detGeometry() {
  const sh = S.shape, src = S.source;
  let body = "";
  if (src === "stl") {
    body = `<button type="button" class="drop" id="gDrop">${I.upload}<b>Drop a 3D file here or click to browse</b><small>STL · OBJ · PLY · OFF · 3MF · GLB · STEP · IGES</small></button>
      <div class="grid2">${selectRow("gUnits", "File units", S.defaults.units.map((u) => [u, u]), S.units)}</div>${UNIT_NOTE}`;
  } else if (src === "path") {
    body = `<div class="col"><label class="lab" for="gPath">File path</label><div style="display:flex;gap:6px">
      <div class="field" style="flex:1"><input id="gPath" type="text" value="${esc(S.path)}" placeholder="E:\\folder\\part.step" style="font-size:12px"></div>
      <button type="button" class="btn btn-sec soft strong" id="gLoad">Load</button></div>
      <div class="grid2" style="margin-top:6px">${selectRow("gUnits", "File units", S.defaults.units.map((u) => [u, u]), S.units)}</div>${UNIT_NOTE}</div>`;
  } else if (S.lib.mode === "prim") {
    const P = S.prim, info = S.defaults.primitives[P.kind];
    body = `${seg("c2", [["tpms", "TPMS lattice cell"], ["prim", "Primitive solid"]], "prim", "data-libmode")}
      <div class="grid2" style="gap:10px">
      ${selectRow("pKind", "Primitive", Object.entries(S.defaults.primitives).map(([k, v]) => [k, v.label]), P.kind)}
      ${fieldRow("pX", "Size x", P.x, "mm")}${fieldRow("pY", "Size y", P.y, "mm")}${fieldRow("pZ", "Size z", P.z, "mm")}</div>
      <span class="hint">${esc(info.sizes)}. The wave travels along z with E along y; rotate the shape after creating it if needed.</span>
      <button type="button" class="btn btn-pri" id="pGen" style="height:36px">Create shape</button>`;
  } else {
    const L = S.lib;
    body = `${seg("c2", [["tpms", "TPMS lattice cell"], ["prim", "Primitive solid"]], "tpms", "data-libmode")}
      <div class="grid2" style="gap:10px">
      ${selectRow("gSurf", "Surface", Object.entries(S.defaults.library).map(([k, v]) => [k, v]), L.surface)}
      <span class="k">Type</span>${seg("c2", [["sheet", "Sheet"], ["solid", "Solid"]], L.kind, "data-kind")}
      <label for="gVf">Solid fraction</label><div style="display:flex;align-items:center;gap:10px"><input id="gVf" type="range" min="5" max="60" step="1" value="${L.density}" style="flex:1;min-width:0"><span class="mono" style="width:44px;text-align:right;font-size:12.5px" id="gVfV">${L.density} %</span></div>
      ${fieldRow("gCell", "Cell size", L.cell, "mm")}</div>
      <button type="button" class="btn btn-pri" id="gGen" style="height:36px">Generate cell</button>`;
  }
  let card = "";
  if (sh) {
    const obj = isObj(), P = activePart(), k = S.active, nb = sh.bodies.length;
    card = `<section class="box ${sh.watertight ? "" : "warn"}" aria-labelledby="ls-h">
      <div class="box-h"><h3 class="cap" id="ls-h">${S.parts.length > 1 ? `Part ${k + 1} · shape` : "Loaded shape"}</h3><button type="button" class="btn-icon" id="gUnload" aria-label="Remove this part">${I.x()}</button></div>
      <div class="mono" style="font-size:13px;font-weight:600;word-break:break-all">${esc(sh.name)}</div>
      <dl class="dl"><dt>Source</dt><dd>${esc(sh.source)}</dd>
        <dt>Triangles</dt><dd class="mono">${sh.triangles.toLocaleString("en-US")}</dd>
        <dt>${obj ? "Size (x × y × z)" : "Unit cell"}</dt><dd class="mono">${sh.cell_mm.map((v) => v.toFixed(3)).join(" × ")} mm</dd>
        ${sh.units_note ? `</dl><div class="alert warn" role="note"><strong>File units</strong><span>${esc(sh.units_note)}</span></div><dl class="dl">` : ""}
        <dt>Solid fraction</dt><dd class="mono" title="Solid volume over the bounding box">${(sh.solid_fraction * 100).toFixed(2)} %</dd>
        ${sh.wall_thickness_mm ? `<dt>Wall thickness</dt><dd class="mono">${sh.wall_thickness_mm.toFixed(3)} mm</dd>` : ""}
        <dt>Bodies</dt><dd class="mono">${nb}${nb > 1 ? ` · ${sh.bodies.map((b) => (b.fraction * 100).toFixed(1) + "%").join(" / ")}` : ""}</dd>
        <dt>Watertight</dt><dd style="display:flex;justify-content:flex-end;align-items:center;gap:6px" class="${sh.watertight ? "ok-t" : "warn-t"}">${sh.watertight ? I.okCircle() : I.warn()}${sh.watertight ? (sh.repaired ? "Yes · repaired" : "Yes") : "No"}</dd></dl>
      ${sh.watertight ? "" : `<div class="alert warn" role="alert"><strong>Not watertight: ${defectText(sh)}</strong>
        <span>The simulation voxelizes it with a 3-axis majority vote, which closes small holes. Shape analysis → Mesh below shows how much that matters; Repair mesh makes it watertight.</span></div>`}
      <div class="col" style="gap:6px"><span class="lab">Use the shape as</span>
        ${seg("c2", [["periodic", "Periodic unit cell"], ["object", "Whole object"]], obj ? "object" : "periodic", "data-place")}
        <span class="hint">${obj ? "Placed once in the guide: a complete sample, a part or any object."
          : "Tiled across the guide opening and repeated through the thickness (lattices, metamaterials)."}</span></div>
      <div class="col" style="gap:6px"><span class="lab">Orientation · wave along z, E along y</span>
        <div style="display:flex;gap:6px">${["x", "y", "z"].map((a) => `<button type="button" class="btn btn-sec soft" data-rot="${a}" style="flex:1;min-width:0;height:30px;padding:0 6px" title="Rotate 90° about ${a.toUpperCase()}" aria-label="Rotate 90° about ${a.toUpperCase()}">⟳ ${a.toUpperCase()} 90°</button>`).join("")}</div>
        ${sh.rotations?.length ? `<span class="hint">Rotated: ${esc(sh.rotations.join(", "))}</span>` : ""}</div>
      <div class="col" style="gap:6px"><span class="lab">Bodies · materials per body in step 2</span>
        <div style="display:flex;gap:6px;align-items:center"><button type="button" class="btn btn-sec soft" id="gSplit" style="height:30px;padding:0 10px" ${nb > 1 ? "disabled" : ""}>Split into bodies</button>
        <span class="hint" style="flex:1">${nb > 1 ? `${nb} separate bodies, each can have its own material.` : "Separate the disconnected pieces of a multi-body file (e.g. core + skin)."}</span></div></div>
      <div class="grid2">${fieldRow("gPName", "Part name", P.name, "", `placeholder="${esc(partName({ ...P, name: "" }, k))}"`)}
        ${k ? fieldRow("gAir", "Air before it", P.air_before_mm, "mm") : ""}</div>
    </section>`;
  } else if (S.defaults.example) {
    card = `<div class="box"><strong style="font-size:12.5px">New here?</strong>
      <span class="hint">Load the example project: the nTop gyroid cell${S.runs.length ? ` and ${S.runs.length} finished run(s)` : ""}, then open Results.</span>
      <button type="button" class="btn btn-sec strong" id="gExample" style="align-self:flex-start">Load example project</button></div>`;
  }
  const target = S.parts.length ? `<div class="col" style="gap:6px"><span class="lab">Load into</span>
    ${seg("c2", [["new", "A new part (stack it)"], ["replace", `Part ${S.active + 1} (replace shape)`]], S.target, "data-target")}</div>` : "";
  return `${partsList()}${card}${sh ? gateBox(sh) : ""}${sh && gateOpen(activePart()) ? qualityBox(sh) : ""}${target}<div class="col"><span class="lab">Source</span>${seg("c3", [["stl", "3D file"], ["path", "Path on disk"], ["lib", "Shape library"]], src, "data-src")}</div>${body}`;
}

function detMaterial() {
  const sel = S.materials[S.matSel] || S.materials[0];
  const used = (n) => S.parts.reduce((c, p) => c + p.bodies.filter((b) => b === n).length + (p.fill === n ? 1 : 0), 0);
  const list = `<section class="col" style="gap:6px" aria-labelledby="ml-h"><span class="lab" id="ml-h">Project materials</span>
    <div class="runs" role="listbox" aria-label="Materials">${S.materials.map((m, i) => `<button type="button" role="option" aria-selected="${i === S.matSel}"
      class="run ${i === S.matSel ? "sel" : ""}" data-mat="${i}"><span class="sw" style="background:${MAT_COLORS[i % MAT_COLORS.length]}"></span>
      <span style="display:flex;flex-direction:column;gap:2px;min-width:0"><span class="n">${esc(m.name)}</span><span class="m">${matText(m)} · used ${used(m.name)}×</span></span><span></span></button>`).join("")}</div>
    <div style="display:flex;gap:6px"><div class="field sel" style="flex:1"><select id="mAddPre" aria-label="Preset for a new material">${presetOptions(S.addPreset, false)}</select></div>
      <button type="button" class="btn btn-sec soft strong" id="mAdd" style="height:34px">+ Add material</button></div></section>`;
  const tan = sel.eps[0] ? Math.abs(sel.eps[1]) / sel.eps[0] : 0;
  const editor = sel ? `<section class="box" aria-labelledby="me-h"><div class="box-h"><h3 class="cap" id="me-h">Edit material</h3>
      <button type="button" class="btn-icon" id="mDel" aria-label="Delete material" ${S.materials.length < 2 ? "disabled" : ""}>${I.x()}</button></div>
    <div class="grid2" style="gap:10px">${fieldRow("mName", "Name", sel.name, "")}
      <label for="mPre">Preset</label><div class="field sel"><select id="mPre">${presetOptions(presetOf(sel), true)}</select></div>
    </div>
    <div class="col" style="gap:6px"><span class="lab">Permittivity defined by</span>
      ${seg("c3", [["complex", "Complex ε"], ["tand", "Loss tangent"], ["sigma", "Conductivity"]], lossMode(sel), "data-loss")}
      <div class="grid2" style="gap:10px">${fieldRow("mEr", "ε′ (real)", fmt4(sel.eps[0]), "")}
        ${lossMode(sel) === "complex" ? fieldRow("mEi", "ε″ (loss)", fmt4(Math.abs(sel.eps[1])), "")
          : lossMode(sel) === "tand" ? fieldRow("mTd", "tan δ", fmt4(sel.eps[0] ? Math.abs(sel.eps[1]) / sel.eps[0] : 0), "")
          : fieldRow("mSig", "Conductivity σ", fmt4(sel.sigma || 0), "S/m")}</div>
      <span class="hint">${lossHint(sel)}</span></div>
    <div class="grid2" style="gap:10px">${fieldRow("mUr", "μ′ (real)", fmt4(sel.mu[0]), "")}${fieldRow("mUi", "μ″ (loss)", fmt4(Math.abs(sel.mu[1])), "")}</div>
    <div class="col" style="gap:6px"><span class="lab">Surface coating</span>
      ${seg("c3", [["none", "None"], ["rs", "Sheet resistance"], ["film", "Film σ + thickness"]], coatMode(sel), "data-coat")}
      ${coatMode(sel) === "rs" ? `<div class="grid2">${fieldRow("mCoat", "R<sub>s</sub>", sel.coating_ohm ? fmt4(sel.coating_ohm) : "", "Ω/□")}</div>`
        : coatMode(sel) === "film" ? `<div class="grid2">${fieldRow("mCs", "Film σ", sel.coating_sigma ? fmt4(sel.coating_sigma) : "", "S/m")}${fieldRow("mCt", "Thickness", sel.coating_um ? fmt4(sel.coating_um) : "", "µm")}</div>` : ""}
      <span class="hint">${coatHint(sel)}</span></div>
    <div class="metric2"><div class="metric"><span class="k">${lossMode(sel) === "sigma" ? `ε″ at ${fmtNum((S.settings.f_min_ghz + S.settings.f_max_ghz) / 2, 2)} GHz` : "Loss tangent tan δ"}</span><span class="v">${lossMode(sel) === "sigma" ? fmtNum(epsLossAt(sel, (S.settings.f_min_ghz + S.settings.f_max_ghz) / 2), 3) : tan.toFixed(3)}</span></div>
      <div class="metric"><span class="k">Magnetic</span><span class="v">${isMagnetic(sel) ? "yes · μ ≠ 1" : "no"}</span></div></div>
    ${presetInfo(libRecord(presetOf(sel)))}
    ${dispersionBox(sel)}
    <button type="button" class="btn btn-sec soft" id="mSave" style="height:30px;align-self:flex-start;padding:0 10px"
      title="Keep this material in your library for other projects">Save to my library</button></section>` : "";
  const assign = S.parts.map((p, k) => {
    const opts = S.materials.map((m) => [m.name, m.name]);
    return `<div class="col" style="gap:6px"><span class="lab">P${k + 1} · ${esc(partName(p, k))}</span><div class="grid2" style="gap:8px">
      ${p.bodies.map((b, i) => selectRow(`as-${k}-${i}`, p.bodies.length > 1 ? `Body ${i + 1} (${(p.shape.bodies[i].fraction * 100).toFixed(1)}%)` : "Solid", opts, b)).join("")}
      ${selectRow(`af-${k}`, "Empty space", [["Air", "Air"], ...opts], p.fill)}</div></div>`;
  }).join("");
  return `${list}${editor}${libraryBox()}<section class="col" style="gap:10px" aria-label="Assign materials"><span class="lab">Assign to the parts</span>${assign}</section>
    ${lawCard()}
    <div class="info">${I.info}<div style="display:flex;flex-direction:column;gap:3px"><strong>Presets are typical values</strong>
      <span>Use ε and μ measured on your printed material for real predictions. μ ≠ 1 (ferrite, carbonyl iron) also gives μ<sub>eff</sub> from NRW.</span></div></div>`;
}

function detWaveguide() {
  return portsPick() + cellPick() + detWaveguideGuide() + (S.settings.floquet_guide ? (S.settings.ports === 1 ? wallsBlock(true) : "") : wallsBlock(false));
}

// metal of the guide walls, the one-port short and the Floquet backing plate (femsolver.waveguide.WALL_METALS)
const ETA0_W = 376.730313668;
function wallSigma() {
  const s = S.settings, m = s.wall_metal || "pec", M = S.defaults.wall_metals || {};
  return m === "custom" ? +s.wall_sigma || 0 : (M[m] || [0, 0])[1];
}
function wallRs(f) {                                     // ohm, Hammerstad roughness factor included
  const s = S.settings, sig = wallSigma(), rs = Math.sqrt(Math.PI * f * MU0 / sig);
  const r = (+s.wall_rough_um || 0) * 1e-6, delta = 1 / Math.sqrt(Math.PI * f * MU0 * sig);
  return rs * (r > 0 ? 1 + 2 / Math.PI * Math.atan(1.4 * (r / delta) ** 2) : 1);
}
function wallWord(plate) {                               // " · Copper walls" / " (copper)"; "" for PEC
  const m = S.settings.wall_metal || "pec";
  if (m === "pec") return "";
  const n = m === "custom" ? `σ ${S.settings.wall_sigma} S/m` : (S.defaults.wall_metals?.[m] || [m])[0];
  return plate ? ` (${m === "custom" ? n : n.toLowerCase()})` : ` · ${n} walls`;
}
function wallsBlock(floquet) {
  const s = S.settings, M = S.defaults.wall_metals || { pec: ["Perfect conductor", 0] }, metal = s.wall_metal || "pec";
  const opts = Object.entries(M).map(([k, [n, sg]]) => [k, k === "pec" ? "Perfect conductor · lossless" : `${n} · ${(sg / 1e7).toFixed(2)}×10⁷ S/m`])
    .concat([["custom", "Custom conductivity"]]);
  const sig = wallSigma(), ok = metal === "pec" || sig >= 1e5, f = (+s.f_min_ghz + +s.f_max_ghz) / 2 * 1e9;
  let hint;
  if (metal === "pec") hint = floquet ? "The plate is a perfect conductor: all the loss is in the array. Choose a metal to count the plate's own small loss in A."
    : "The walls and the short are perfect conductors. Choose your fixture's metal to include its wall loss in S and in NRW's ε″, μ″, as a measurement does.";
  else if (!ok) hint = "";
  else {
    const rs = wallRs(f), fg = (f / 1e9).toFixed(2);
    if (floquet) hint = `R<sub>s</sub> ${(rs * 1e3).toFixed(1)} mΩ at ${fg} GHz: the bare plate absorbs ${(400 * rs / ETA0_W).toFixed(3)} % at normal incidence. Its loss counts in A.`;
    else {
      const a = s.a_mm * 1e-3, b = s.b_mm * 1e-3, q = (299792458 / (2 * a) / f) ** 2, L = calc().ST.thick * 1e-3;
      const alpha = q < 1 ? rs / (b * ETA0_W * Math.sqrt(1 - q)) * (1 + 2 * b / a * q) : NaN;
      hint = `R<sub>s</sub> ${(rs * 1e3).toFixed(1)} mΩ at ${fg} GHz on the walls between the sample faces${s.ports === 1 ? " and on the short" : ""}. An empty holder as long as the sample loses ${(8.6859 * alpha * L).toFixed(4)} dB; the air lines stay lossless, as calibrating to the sample faces removes their loss.`;
    }
  }
  return `<div class="col" style="gap:6px"><span class="lab">${floquet ? "Backing plate metal" : "Wall metal"}</span><div class="grid2">
    ${selectRow("wWall", "Metal", opts, metal)}
    ${metal === "custom" ? fieldRow("wSig", "Conductivity σ", s.wall_sigma || "", "S/m") : ""}
    ${metal !== "pec" ? fieldRow("wRough", "Roughness", s.wall_rough_um || 0, "µm rms") : ""}</div>
    ${!ok ? `<div class="err-line" role="alert">${I.err}A wall conductivity of at least 10⁵ S/m is needed: the surface-impedance model is for good conductors.</div>` : ""}
    ${hint ? `<span class="hint">${hint}</span>` : ""}</div>`;
}

function portsPick() {
  const one = S.settings.ports === 1;
  return `<div class="col" style="gap:6px"><span class="lab">Ports</span>
    ${seg("c2", [["2", "Two-port · transmission"], ["1", "One-port · metal-backed"]], String(S.settings.ports || 2), "data-ports")}
    <span class="hint">${one ? "Port 1 faces the material; a metal short closes the guide right behind it, as in a short-circuited line measurement of a metal-backed absorber. Gives S₁₁, return loss and absorption; ε<sub>eff</sub> from S₁₁ assumes μ = 1."
      : "Port 1 and port 2 on either side of the sample: S₁₁, S₂₁, R/T/A and ε<sub>eff</sub>, μ<sub>eff</sub> by NRW."}</span></div>
    ${one || S.settings.floquet_guide ? "" : port2Html(egCtx())}`;
}

// waveguide sample model: the whole sample meshed in the guide, or an infinite array from one unit cell
// (floquet_study with guide=: the cell at the TE10 angle sin θ = c / 2af, TE; exact when the cell tiles the guide)
function cellPick() {
  const s = S.settings, unit = !!s.floquet_guide, one = s.ports === 1, G = unitGuide();
  const { cell, obj, th, fc, nx, ny, exact } = G;
  const conf = s.averaging === "conforming";
  return `<div class="col" style="gap:6px"><span class="lab">Sample model</span>
    ${seg("c2", [["whole", "Whole sample in the guide"], ["cell", "Infinite array · one unit cell"]], unit ? "cell" : "whole", "data-wgcell")}
    <span class="hint">${unit ? `The sample fills the whole ${s.a_mm} × ${s.b_mm} mm opening and is taken as infinite: the metal walls mirror it, so the guide sees an endless array. Only one unit cell is solved (Floquet ports), at the angle of the two plane waves that make up TE₁₀, sin θ = c / (2 a f): ${th(s.f_min_ghz).toFixed(1)}° at ${s.f_min_ghz} GHz to ${th(s.f_max_ghz).toFixed(1)}° at ${s.f_max_ghz} GHz, TE. Its reflection${one ? "" : " and transmission"} are the guide's S₁₁${one ? " (metal short right behind the sample)" : " and S₂₁, and ε<sub>eff</sub> follows by NRW with the guide's cutoff, as in a two-port measurement"}. About 8× fewer unknowns than the whole sample.`
      : `The sample as it sits in the holder: the unit cell repeated across the opening, cut at the walls. ${conf ? "With the conforming material model the cells are first replaced by their homogenized ε (one cell solved quasi-statically) and the guide is solved with that uniform layer." : "With sub-cell averaging every cell across the guide is meshed."}`}</span>
    ${unit ? "" : symmetryPick()}
    ${unit ? `<div class="col" style="gap:6px"><span class="lab">Fit to guide</span>
      ${seg("c2", [["as_is", "As is · real cell size"], ["whole", "Whole cells · exact fit"]], s.floquet_fit === "whole" ? "whole" : "as_is", "data-wgfit")}
      <span class="hint">${s.floquet_fit === "whole" ? `The cell is scaled to ${G.fitTo[0].toFixed(3)} × ${G.fitTo[1].toFixed(3)} mm (${G.fitPct[0] >= 0 ? "+" : ""}${G.fitPct[0].toFixed(1)} % in x, ${G.fitPct[1] >= 0 ? "+" : ""}${G.fitPct[1].toFixed(1)} % in y) so that ${G.fitN[0]} × ${G.fitN[1]} whole cells fill the guide: the result then equals the whole sample in the guide, for the scaled geometry.`
        : `The cell keeps its real size, ${cell[0].toFixed(3)} × ${cell[1].toFixed(3)} mm: the result is that of an infinitely wide array of your geometry.`}</span></div>
    <div class="col" style="gap:6px"><span class="lab">Half cell</span>
      ${seg("c2", [["auto", "Auto · if mirror-symmetric"], ["off", "Off · whole cell"]], s.floquet_half === "off" ? "off" : "auto", "data-wghalf")}
      <span class="hint">${s.floquet_half === "off" ? "The whole unit cell is solved."
        : `If the cell is mirror-symmetric in y (checked when the run starts), only its half y = 0 … ${(cell[1] / 2).toFixed(3)} mm is solved: TE between PEC (metal) mirror planes and TM between PMC planes, one after the other. Same result as the whole cell, about half the unknowns and a third to half of the memory. A cell that is not symmetric (a gyroid) is solved whole.`}</span></div>` : ""}
    ${unit && s.f_min_ghz <= fc ? `<div class="err-line" role="alert">${I.err}Start must be above the TE₁₀ cutoff of the ${s.a_mm} mm guide, ${fc.toFixed(3)} GHz.</div>` : ""}
    ${unit && obj ? `<div class="alert warn" role="note"><strong>The shape is placed as a whole object</strong><span>It is repeated at its own footprint, ${cell[0].toFixed(3)} × ${cell[1].toFixed(3)} mm, one layer thick. Set Placement to Periodic unit cell in step 1 to stack it several cells thick.</span></div>` : ""}
    ${unit && cell[0] > 0 && s.floquet_fit !== "whole" ? `<div class="alert ${exact ? "ok" : "warn"}" role="note"><strong>${exact ? "The cell tiles the guide" : "The cell does not tile the guide"}: ${nx.toFixed(3)} × ${ny.toFixed(3)} cells</strong>
      <span>${exact ? "For a mirror-symmetric cell (the walls on its mirror planes) the result equals the whole sample in the guide."
        : `A real sample with cut cells at the walls differs slightly from the infinite array (Schwarz P 5.5 × 5 mm in WR-90: |ΔS| 0.009, ε″ 1.5 %). “Whole cells” scales the cell to ${G.fitTo[0].toFixed(3)} × ${G.fitTo[1].toFixed(3)} mm, which tiles the guide exactly.`}</span></div>` : ""}</div>`;
}

// whole sample in the guide: solve only the half / quarter the placed sample is mirror-symmetric about (femsolver
// study.guide_symmetry: x = a/2 a PMC plane, y = b/2 a PEC plane), and where the lattice starts (wall or centred)
function symmetryPick() {
  const s = S.settings, mode = ["auto", "x", "y", "off"].includes(s.wg_symmetry) ? s.wg_symmetry : "auto", on = mode !== "off", centre = s.lattice_align === "centre";
  const per = S.parts.filter((p) => p.placement !== "object" && p.shape?.cell_mm);
  const tile = (n) => Math.abs(n - Math.round(n)) < 4e-3 * Math.max(n, 1);
  const fits = per.map((p) => [s.a_mm / p.shape.cell_mm[0], s.b_mm / p.shape.cell_mm[1]]);
  const sx = mode !== "y" && (centre || fits.every((f) => tile(f[0]))), sy = mode !== "x" && (centre || fits.every((f) => tile(f[1])));
  const what = sx && sy ? "a quarter of the guide (¼ of the unknowns)" : sx ? "half the guide (x ≤ a/2)" : sy ? "half the guide (y ≤ b/2)" : "the whole guide";
  const fitTxt = fits.length ? fits.map((f) => `${f[0].toFixed(2)} × ${f[1].toFixed(2)} cells`).join(", ") : "";
  const hint = {
    auto: `TE₁₀ is mirror-symmetric about the guide's centre lines. When the sample as placed is too (checked when the run starts), only that part is meshed and solved: a PMC wall on x = a/2, a PEC wall on y = b/2. S₁₁, S₂₁, ε<sub>eff</sub> and the field maps are those of the whole guide, with 2–4× fewer unknowns. One-port and two-port. Recommended: on a mirror-symmetric whole sample (Schwarz P in WR-90, same mesh density) the quarter, either half and the whole guide agreed to |ΔS| ≤ 0.0006, and the quarter leaves the most memory for a finer mesh. A shape that is not symmetric (gyroid, diamond, an off-centre object) is always solved whole.`,
    x: `Only the half x ≤ a/2 is solved, with a PMC wall on the vertical centre plane x = a/2 (parallel to y), if the sample is mirror-symmetric about it; y = b/2 is not used even when it could be. About ½ of the unknowns.`,
    y: `Only the half y ≤ b/2 is solved, with a PEC wall on the horizontal centre plane y = b/2, if the sample is mirror-symmetric about it; x = a/2 is not used. About ½ of the unknowns.`,
    off: "The whole guide is meshed and solved.",
  }[mode];
  return `<div class="col" style="gap:6px"><span class="lab">Symmetry</span>
      ${seg("c2", [["auto", "Auto · ¼ or ½ if symmetric"], ["x", "Half · x = a/2"], ["y", "Half · y = b/2"], ["off", "Off · whole guide"]], mode, "data-wgsym")}
      <span class="hint">${hint}</span></div>
    ${per.length ? `<div class="col" style="gap:6px"><span class="lab">Lattice position</span>
      ${seg("c2", [["wall", "From the wall"], ["centre", "Centred in the guide"]], centre ? "centre" : "wall", "data-wgalign")}
      <span class="hint">${centre ? `A cell is centred in the guide, so the cells cut by the two side walls match (as in a sample cut symmetrically): the sample is symmetric about both centre lines.`
        : `A cell corner sits on the x = 0, y = 0 walls; the sample spans ${fitTxt}. It is symmetric about a centre line only when a whole number of cells fits across.`}</span></div>` : ""}
    ${on ? `<div class="alert ${sx || sy ? "ok" : "warn"}" role="note"><strong>Expected: ${what}</strong><span>${per.length && !(sx && sy) && !centre ? "Choose “Centred in the guide” to make the lattice symmetric. " : ""}The run checks the sample itself too. With the conforming model a lattice is a uniform homogenized layer, so any cell whose ε tensor is diagonal (a gyroid too) is symmetric. With sub-cell averaging the geometry itself must be mirror-symmetric (Schwarz P yes, a gyroid no). An asymmetric cell or an off-centre object is solved whole, and the log says why.</span></div>` : ""}`;
}

// the unit-cell model in the guide: the cell, its tiling, the TE10 angle and the "whole cells" fit
function unitGuide() {
  const s = S.settings;
  const P = S.parts.find((p) => p.placement !== "object") || activePart();
  const cell = P?.shape?.cell_mm || [0, 0, 0], obj = !!P && P.placement === "object";
  const fc = C0 / (2 * s.a_mm), th = (fg) => Math.asin(Math.min(1, fc / fg)) * 180 / Math.PI;
  const tile = (n) => Math.abs(2 * n - Math.round(2 * n)) < 4e-3 * n;
  const nx = s.a_mm / cell[0], ny = s.b_mm / cell[1], exact = cell[0] > 0 && tile(nx) && tile(ny);
  const fitN = [Math.max(1, Math.round(nx) || 1), Math.max(1, Math.round(ny) || 1)];
  const fitTo = [s.a_mm / fitN[0], s.b_mm / fitN[1]];
  return { cell, obj, fc, th, nx, ny, exact, fitN, fitTo, fitPct: [(fitTo[0] / cell[0] - 1) * 100, (fitTo[1] / cell[1] - 1) * 100] };
}
// what the port-2 / empty-guide module (emptyguide.js) needs from the app
const egCtx = () => ({ S, api, post, toast, log, running, settingsChanged, renderDetails });

function detWaveguideGuide() {
  const s = S.settings, c = calc(), locked = S.band !== "Custom";
  const bands = Object.keys(S.defaults.waveguides).map((k) => [k, bandName(k)]).concat([["Custom", "Custom"]]);
  return `<div class="grid2">
    ${selectRow("wBand", "Band preset", bands, S.band)}
    ${fieldRow("wA", "a (broad wall)", s.a_mm, "mm", locked ? "readonly" : "")}
    ${fieldRow("wB", "b (narrow wall)", s.b_mm, "mm", locked ? "readonly" : "")}
    ${fieldRow("wF1", "Start", s.f_min_ghz, "GHz")}
    ${fieldRow("wF2", "Stop", s.f_max_ghz, "GHz")}
    ${fieldRow("wN", "Points", s.n_freq, `Δf ${c.df.toFixed(3)} GHz`)}</div>
    ${c.bandBad ? `<div class="err-line" role="alert">${I.err}Start must be above the TE₁₀ cutoff and below stop, with at least 3 points.</div>` : ""}
    <div class="strip"><span>TE<sub>10</sub> cutoff <span class="mono">${c.fc10.toFixed(3)} GHz</span></span><span>TE<sub>20</sub> cutoff <span class="mono">${c.fc20.toFixed(3)} GHz</span></span></div>
    ${S.parts.length > 1 ? `<div class="col" style="gap:6px"><span class="lab">Part to set up</span>${seg("c" + Math.min(S.parts.length, 3), S.parts.map((p, k) => [String(k), `P${k + 1}`]), String(S.active), "data-part")}
      <div class="strip" style="flex-wrap:wrap;row-gap:4px">${c.ST.Ls.map((L, k) => `<span>P${k + 1} <span class="mono">${k && S.parts[k].air_before_mm ? `+${S.parts[k].air_before_mm} air · ` : ""}${L.thick.toFixed(2)} mm</span></span>`).join("")}<span>Total <span class="mono">${c.ST.thick.toFixed(3)} mm</span></span></div></div>` : ""}
    ${S.settings.floquet_guide ? unitThickBlock(c) : c.L.obj ? placementBlock(c) : `<div class="grid2"><span class="k">Thickness</span><div style="display:flex;align-items:center;gap:8px">
        <div class="stepper"><button type="button" id="wCm" aria-label="Fewer cells" ${activePart().cells_thick <= 1 ? "disabled" : ""}>−</button><span aria-live="polite">${activePart().cells_thick}</span><button type="button" id="wCp" aria-label="More cells" ${activePart().cells_thick >= 12 ? "disabled" : ""}>+</button></div>
        <span style="font-size:12.5px;color:#334155;white-space:nowrap">cells = <span class="mono" style="font-weight:600;color:#0F1A2E">${c.thick.toFixed(3)} mm</span></span></div>
      ${gapRow()}
      ${fieldRow("wSgx", "Side gap at x walls", (s.side_gap_mm || [0, 0])[0], "mm / side")}${fieldRow("wSgy", "Side gap at y walls", (s.side_gap_mm || [0, 0])[1], "mm / side")}</div>
    ${gapHint()}
    ${(s.side_gap_mm || [0, 0]).some((v) => v > 0) ? `<div class="hint">The sample is ${(+s.a_mm - 2 * s.side_gap_mm[0]).toFixed(2)} × ${(+s.b_mm - 2 * s.side_gap_mm[1]).toFixed(2)} mm, with air at the side walls, as a printed sample that does not fill the guide. A gap at the y walls is in series with E and lowers the apparent ε; ε<sub>eff</sub> is still extracted as a measurement would.</div>`
      : `<div class="hint">Side gaps: leave 0 for a sample that fills the guide; enter the measured clearance of a printed sample to model it.</div>`}
    <div class="hint">Tiled <span class="mono" style="color:#0F1A2E">${c.tileA.toFixed(2)} × ${c.tileB.toFixed(2)}</span> cells across the guide aperture.</div>`}`;
}

function unitThickBlock(c) {
  const P = activePart(), G = unitGuide();
  if (P.placement === "object") return `<div class="hint">Thickness ${c.ST.thick.toFixed(3)} mm (the object's z size), one layer.</div>`;
  return `<div class="grid2"><span class="k">Thickness</span><div style="display:flex;align-items:center;gap:8px">
      <div class="stepper"><button type="button" id="wCm" aria-label="Fewer cells" ${P.cells_thick <= 1 ? "disabled" : ""}>−</button><span aria-live="polite">${P.cells_thick}</span><button type="button" id="wCp" aria-label="More cells" ${P.cells_thick >= 12 ? "disabled" : ""}>+</button></div>
      <span style="font-size:12.5px;color:#334155;white-space:nowrap">cells = <span class="mono" style="font-weight:600;color:#0F1A2E">${c.thick.toFixed(3)} mm</span></span></div></div>
    <div class="strip" style="flex-wrap:wrap;row-gap:4px"><span>Unit cell <span class="mono">${(S.settings.floquet_fit === "whole" ? G.fitTo : G.cell).slice(0, 2).map((v) => v.toFixed(3)).join(" × ")} mm</span></span><span>Fills the opening · ∞ beyond the walls</span></div>
    <div class="hint">Air gaps and side gaps do not apply: the unit cell has its own Floquet ports, and the array fills the guide.</div>`;
}

function placementBlock(c) {
  const s = S.settings, L = c.L;
  return `<div class="col" style="gap:6px"><span class="lab">Placement in the guide</span>
      ${seg("c2", [["as_is", "Centred, real size"], ["fill", "Stretch to fill opening"]], activePart().fit === "fill" ? "fill" : "as_is", "data-fit")}</div>
    <div class="strip" style="flex-wrap:wrap;row-gap:4px"><span>Placed <span class="mono">${L.size.map((v) => v.toFixed(2)).join("×")} mm</span></span><span>Covers <span class="mono">${pct1(L.cover[0])}×${pct1(L.cover[1])}</span></span></div>
    <div class="grid2">${gapRow()}</div>
    ${gapHint()}
    ${L.error ? `<div class="err-line" role="alert">${I.err}${esc(L.error)}</div>`
      : L.fills ? `<div class="hint">Thickness ${L.thick.toFixed(3)} mm (the object's z size). It spans the opening, so ε<sub>eff</sub> and the RCS are computed.</div>`
      : `<div class="info">${I.info}<div style="display:flex;flex-direction:column;gap:3px"><strong>Partial object: S-parameters and R/T/A only</strong>
        <span>It covers ${pct1(L.cover[0])} × ${pct1(L.cover[1])} of the opening, so it is not a slab: ε<sub>eff</sub> (NRW) and the coated-plate RCS do not apply. Choose “Stretch to fill” for a full-width sample.</span></div></div>`}`;
}

function estimateCard() {
  const e = S.estimate;
  if (!e || !e.unknowns) return `<div class="est ok" role="status"><div class="t">${I.spin("#A7F3D0", "#059669")}<strong>Estimating…</strong></div></div>`;
  const avail = e.available_gb, blocked = tooLarge();
  const warn = blocked || e.unknowns > 450e3 || (avail && e.memory_gb > 0.8 * avail);
  const k = e.unknowns >= 1e6 ? (e.unknowns / 1e6).toFixed(2) + "M" : Math.round(e.unknowns / 1000) + "k";
  const t = e.seconds < 90 ? Math.round(e.seconds) + " s" : e.seconds < 5400 ? (e.seconds / 60).toFixed(1) + " min" : (e.seconds / 3600).toFixed(1) + " h";
  const mem = e.memory_gb < 100 ? e.memory_gb.toFixed(1) : Math.round(e.memory_gb).toLocaleString("en-US");
  return `<div class="est ${blocked ? "err" : warn ? "warn" : "ok"}" role="status">
    <div class="t">${warn ? I.warn(16, "#fff") : I.okCircle(16, "#fff")}<strong>${blocked ? "Too large for this PC · Run is blocked" : warn ? "Estimated · very large problem" : "Estimated · OK for this machine"}</strong></div>
    <div class="g"><div><span class="k">Unknowns</span><span class="v">${k}</span></div><div><span class="k">Element size</span><span class="v">${e.h_mm.toFixed(3)} mm</span></div>
      <div><span class="k">Run time</span><span class="v">≈ ${t}</span></div><div><span class="k">Memory</span><span class="v">≈ ${mem} GB</span></div></div>
    ${e.adaptive ? `<span class="w">Adaptive refinement: the first mesh has ≈ ${Math.round(e.adaptive.start_unknowns / 1000)}k unknowns and grows about 50 % per pass; the figures above assume ${e.adaptive.passes} passes, ending near the chosen density at most (≈ ${Math.round(e.adaptive.plain_unknowns / 1000)}k unknowns). The loop stops earlier when ΔS is below the target, or when the next mesh would not fit the memory.</span>` : ""}
    ${fitted() ? `<span class="w">Fit to this PC: ${esc(e.fit.requested_name)} would need ≈ ${e.fit.requested_gb < 100 ? e.fit.requested_gb.toFixed(1) : Math.round(e.fit.requested_gb).toLocaleString("en-US")} GB, so the run uses ${e.fit.epc.toFixed(2)} elements per cell (expected error ≈ ${e.fit.err_pct.toFixed(1)} %). The run's report records the mesh it used.</span>` : ""}
    ${fitted() && !e.fit.fits && e.fit.suggestions.length ? `<span class="w">Would fit: ${e.fit.suggestions.map((x) => `${esc(x.change)} (${esc(x.name)}, ≈ ${x.memory_gb.toFixed(1)} GB)`).join("; ")}.</span>` : ""}
    ${blocked ? `<span class="w">Needs about ${mem} GB; this PC has ${e.total_gb.toFixed(1)} GB, so the run would run out of memory. ${S.settings.mesh_fit ? "" : "Turn on “Fit to this PC”, or use"}${S.settings.mesh_fit ? "Use" : ""} the sub-cell averaging material model (no refinement along the object's surface), a coarser mesh, a smaller or thinner sample, or one periodic unit cell instead of a whole lattice block.</span>`
      : warn && !(fitted() && e.fit.fits) ? `<span class="w">Very large problem${avail ? ` (${avail.toFixed(1)} GB free)` : ""}. Try a coarser mesh, a thinner sample or fewer frequency points.</span>` : ""}</div>`;
}

// "Optimise for this PC" (shapespro/sysprofile.py): the server applies the plan to every estimate and run; the
// interface mirrors it so the estimate, the summary and the controls show what will run
function syncAuto() {
  const s = S.settings, plan = S.defaults?.system?.plan;
  if (!s.auto_system || !plan) return;
  s.threads = plan.threads;
  s.compute = plan.compute;
  if (!s.convergence) s.mesh_fit = plan.mesh_fit;
}
function sysCard() {
  const P = S.defaults?.system;
  if (!P) return "";
  const s = S.settings, m = P.memory || {}, g = P.gpu || {}, on = !!s.auto_system, gb = (x) => (x == null ? "?" : x.toFixed(1));
  const gpuTxt = g.usable ? `${esc(g.name)}${g.memory_gb ? `, ${g.memory_gb} GB` : ""} · used where it proves faster`
    : g.present ? `${esc(g.name)} · not usable (solver library missing)` : `${esc((g.others || []).join(", ") || "none")} · not usable for the solve (needs NVIDIA)`;
  return `<div class="box sys-card"><div class="box-h"><h3 class="cap">This PC</h3>
      <button type="button" class="btn-icon" id="sysRefresh" title="Read the free memory again" aria-label="Read the free memory again">↻</button></div>
    <div class="grid2 sys-grid">
      <span class="k">CPU</span><span>${esc(P.cpu.name)} · <b>${P.cpu.physical} cores</b> / ${P.cpu.logical} threads</span>
      <span class="k">Memory</span><span><b>${gb(m.total_gb)} GB</b> · ${gb(m.available_gb)} GB free now</span>
      <span class="k">GPU</span><span>${gpuTxt}</span>
      <span class="k">Solver</span><span>${esc(P.solver)}</span>
      ${P.disk_free_gb != null ? `<span class="k">Disk</span><span>${gb(P.disk_free_gb)} GB free for runs</span>` : ""}
    </div>
    <div class="opt-row" style="margin-top:6px"><div class="col" style="gap:2px;min-width:0"><span style="font-size:12.5px;font-weight:600">Optimise for this PC</span>
      <span class="hint">${on ? `Each run uses <b>all ${P.plan.threads} physical cores</b>, <b>${esc(P.plan.device)}</b>, and a mesh <b>fitted to the memory free at run time</b>${P.plan.memory_budget_gb ? ` (≤ ${gb(P.plan.memory_budget_gb)} GB now)` : ""}, so it never runs out of memory. Changing the cores, the compute device or the fit by hand turns this off.`
        : "Off: the cores, compute device and memory fit below are used as you set them."}</span></div>
      ${seg("c2", [["0", "Off"], ["1", "On"]], on ? "1" : "0", "data-auto")}</div>
    ${(P.notes || []).map((n) => `<span class="hint sys-note">${esc(n)}</span>`).join("")}
  </div>`;
}

// Mesh type (femsolver.study.mesher, femsolver/structured.py): gmsh tetrahedra, or a grid through every interface
const MESHERS = [["gmsh", "Tetra", "gmsh"], ["voxel", "Tetra", "voxel"], ["hex", "Hexa", "bricks"], ["prism", "Prism", "extruded"]];
const MESHER_NAME = { gmsh: "tetrahedra (gmsh)", voxel: "voxel tetrahedra", hex: "hexahedra (bricks)", prism: "prisms" };
const lowOrderMesh = () => ["hex", "prism"].includes(S.settings.mesher);
const meshName = (m) => { const t = MESHER_NAME[m] || m; return t[0].toUpperCase() + t.slice(1); };
function meshTypeHtml() {
  const s = S.settings, m = s.mesher || "gmsh";
  const hint = {
    gmsh: "Unstructured tetrahedra that follow every surface. All element orders, conforming objects and adaptive refinement.",
    voxel: "A grid through every material interface, each brick split into 6 tetrahedra. Meshing never fails and is reproducible; all orders and features except adaptive refinement. It needs more unknowns than gmsh: use it when gmsh cannot mesh a shape.",
    hex: "Nédélec bricks (one unknown per grid edge, integrated with a blended rule that cancels the leading phase error). About half the unknowns and RAM of gmsh for lattices, and far less for dense layers that fill the guide (homogenized lattices, solid layers, thin films): they are meshed finely only through their thickness. The grid lines run through the whole guide, so very small cells (≲ 3 mm) can cost more than with gmsh.",
    prism: "Triangles of the cross-section extruded through layers as thin as each part needs. The triangles follow the outline of samples extruded along z (honeycombs, posts, patterned films), and thin films and laminates are fine only through their thickness. Use it for those; for other shapes the hexahedra are smaller.",
  }[m];
  const warn = lowOrderMesh() && (s.order || 1) > 1
    ? `<b class="warn-t">${meshName(m)} are lowest-order elements: choose order 1.</b>` : "";
  return `<div class="col" style="gap:6px"><span class="lab">Mesh type</span>
    <div class="seg c4 tall" role="radiogroup" aria-label="Mesh type">${MESHERS.map(([v, l, sub]) =>
      `<button type="button" role="radio" aria-checked="${v === m}" class="${v === m ? "on" : ""}" data-mesher="${v}"><span style="font-size:12.5px">${l}</span><span class="per">${sub}</span></button>`).join("")}</div>
    <span class="hint">${hint}${s.adaptive && m !== "gmsh" ? " Adaptive refinement re-meshes with gmsh, so it is skipped." : ""}</span>${warn}</div>`;
}
// grid spacing of a structured mesh from the estimate (per part: across x, across y, along z; mm)
function gridTxt() {
  const g = S.estimate?.grid_mm;
  if (!g || !g.length || !S.settings.mesher || S.settings.mesher === "gmsh") return null;
  const k = g.reduce((best, v, i) => (v[2] < g[best][2] ? i : best), 0);
  return g[k].map((v) => v.toFixed(v < 0.1 ? 3 : 2)).join(" × ");
}

function detMesh() {
  const s = S.settings, c = calc();
  const opts = [[4, "Coarse"], [6, "Medium"], [8, "Fine"]];
  const top = 3, ppw = (n) => Math.round(PPW[s.order || 1] * n / 6);
  const solver = `<div class="col" style="gap:6px"><span class="lab">Element order</span>
      ${seg("c" + top, Array.from({ length: top }, (_, i) => [String(i + 1), ORDER_TXT[i + 1]]), String(s.order || 1), "data-order")}
      <span class="hint">${(s.order || 1) === 1 ? "Linear elements: fastest. Lattices of lossy or high-contrast material come out with ε<sub>eff</sub> too high (sphere benchmark, ε 8−4j: +8 % in ε′ at Medium); use order 2 for final numbers."
        : s.order === 3 ? "Order 3 (cubic, 45 unknowns per element): about 100× more accurate than order 2 on a dense slab at the same number of unknowns. Best for dense layers, objects and final numbers; lattice walls still need their own small elements unless the material model is the conforming mesh."
        : s.averaging === "conforming" ? `Order ${s.order}: homogenized lattices, dense layers and air all use large elements.`
        : `Order ${s.order}: dense layers and air use far larger elements; lattice error is about half of order 1 at the same mesh. Lattice parts still need small elements to resolve their walls.`}</span></div>`;
  return `${sysCard()}${meshTypeHtml()}${solver}<div class="col"><span class="lab">Mesh density</span><div class="seg c3 tall" role="radiogroup">${opts.map(([n, l]) =>
      `<button type="button" role="radio" aria-checked="${s.elements_per_cell === n}" class="${s.elements_per_cell === n ? "on" : ""}" data-epc="${n}"><span style="font-size:12.5px">${l}</span><span class="per">${c.L.obj ? `${ppw(n)}/λ` : s.averaging === "conforming" ? `${{ 4: 3, 6: 5, 8: 7 }[n]}/wall` : `${n}/cell`}</span></button>`).join("")}</div>
    ${c.L.obj ? `<span class="hint">Elements per wavelength in the solid${(s.order || 1) === 1 || activePart().shape.solid_fraction < 0.999 ? ` (and at least ${(s.elements_per_cell / 1.5).toFixed(1)} across the object's smallest side)` : ""}.</span>` : ""}</div>
    ${fitRow()}
    <div class="grid2"><span class="k">Element size</span><div class="readout"><span>${gridTxt() ?? (fitted() ? S.estimate.h_mm : c.elem).toFixed(3)}</span><span class="u">mm · ${gridTxt() ? "grid x × y × z" : fitted() ? "fitted" : "auto"}</span></div>
      <span class="k">Port modes</span><div class="stepper"><button type="button" id="mmM" aria-label="Fewer port modes" ${s.port_modes <= 1 ? "disabled" : ""}>−</button><span>${s.port_modes}</span><button type="button" id="mmP" aria-label="More port modes" ${s.port_modes >= 24 ? "disabled" : ""}>+</button></div>
      <span class="k" id="cpu-l">CPU cores</span><div style="display:flex;align-items:center;gap:8px"><div class="stepper" role="group" aria-labelledby="cpu-l"><button type="button" id="cpM" aria-label="Fewer CPU cores" ${s.threads <= 1 ? "disabled" : ""}>−</button><span aria-live="polite">${s.threads}</span><button type="button" id="cpP" aria-label="More CPU cores" ${s.threads >= maxThreads() ? "disabled" : ""}>+</button></div>
        <span class="hint" style="white-space:nowrap">of ${maxThreads()} max</span></div>
      ${selectRow("mAvg", "Material model", [["conforming", "Conforming mesh · exact walls (recommended)"], ["anisotropic", "Sub-cell averaging · anisotropic"], ["isotropic", "Sub-cell averaging · isotropic"]], s.averaging)}</div>
    <span class="hint">${s.averaging === "conforming"
      ? "Lattices: ε/μ of the exact walls from one conforming unit cell, then a homogeneous slab (fast; valid for cells well below the wavelength: the run warns when k·p reaches 1, where sub-cell averaging shows the spatial dispersion). Objects: the mesh is cut along their real surface. Use order 2 or 3."
      : "Walls thinner than the elements are averaged per element: fast, but lattice ε<sub>eff</sub> can be off by a few % (see the sphere benchmark)."}</span>
    ${curvedRow()}
    <span class="hint">CPU cores: the solver (MKL PARDISO factorizations, BLAS) uses at most ${s.threads} of this PC's ${S.defaults.cpu?.physical ?? "?"} physical cores (${S.defaults.cpu?.logical ?? "?"} logical processors; the extra hyper-threads do not speed up the factorizations). More cores shorten the factorizations; fewer keep the PC responsive while a run goes.</span>
    ${S.parts.length > 1 ? partSizes(c) : ""}
    ${analysisOptions()}
    ${estimateCard()}`;
}

// "Fit to this PC": the server coarsens the mesh until the run fits the RAM (femsolver.study.fit_to_memory)
const fitted = () => !!(S.settings.mesh_fit && S.estimate?.fit?.changed);
const budgetTxt = (f) => (f.budget_from === "free" ? `90 % of the ${f.available_gb.toFixed(1)} GB free now; close programs for more`
  : `${Math.round(100 * (S.defaults.fit_ram ?? 0.75))} % of this PC's ${f.total_gb.toFixed(1)} GB`);
function fitRow() {
  const s = S.settings, f = S.estimate?.fit, gb = (x) => (x < 100 ? x.toFixed(1) : Math.round(x).toLocaleString("en-US"));
  const hint = s.convergence ? "Off during a mesh convergence study: it runs Coarse, Medium and Fine as they are."
    : !s.mesh_fit ? "Off: a run that does not fit this PC's memory is refused."
    : f?.changed ? `${f.requested_name} needs ≈ ${gb(f.requested_gb)} GB; ${f.fits ? "using" : "even"} ${f.epc.toFixed(2)} elements per cell${f.fits ? "" : " (the coarsest accurate mesh)"} needs ≈ ${gb(f.memory_gb)} GB of a ${gb(f.budget_gb)} GB budget (${budgetTxt(f)}). Expected error ≈ ${f.err_pct.toFixed(1)} % (${f.requested_err_pct.toFixed(1)} % at ${f.requested_name}).`
    : f ? `${f.requested_name} fits (≈ ${gb(f.requested_gb)} GB of a ${gb(f.budget_gb ?? 0)} GB budget, ${budgetTxt(f)}): nothing is changed.`
    : `If the chosen density does not fit this PC's memory, the mesh is made coarser until it does (not below 3 elements per cell or about 2 % expected error).`;
  return `<div class="opt-row"><div class="col" style="gap:2px;min-width:0"><span style="font-size:12.5px;font-weight:600">Fit to this PC</span>
      <span class="hint">${hint}</span></div>
    ${seg("c2", [["0", "Off"], ["1", "On"]], s.mesh_fit && !s.convergence ? "1" : "0", s.convergence ? "data-ofit-off" : "data-ofit")}</div>`;
}

// Curved (second-order) elements: the cut surface of conforming objects lifted onto their triangles (femsolver.curving)
function curvedRow() {
  const s = S.settings;
  if (s.averaging !== "conforming" || !S.parts.some((p) => p.placement === "object")) return "";
  const can = (s.order || 1) >= 2;
  return `<div class="opt-row"><div class="col" style="gap:2px;min-width:0"><span style="font-size:12.5px;font-weight:600">Curved elements on object surfaces</span>
      <span class="hint">${can ? "Second-order (10-node) elements along the cut surface, lifted onto the object's triangles: removes the faceting error that a higher order alone cannot (rod-loaded cavity: 7.3e-3 → 1.2e-3 frequency error; sphere in WR-90: |ΔS| 2.7e-2 → 5e-3 at Coarse)."
        : "Needs element order 2 or 3."}</span></div>
    ${seg("c2", [["0", "Off"], ["1", "On"]], can && s.curved !== false ? "1" : "0", can ? "data-ocurv" : "data-ocurv-off")}</div>`;
}

// Poll the GPU test (a separate process on the server) until it has a result
async function pollGpuTest() {
  for (let i = 0; i < 600; i++) {
    await new Promise((r) => setTimeout(r, 3000));
    const r = await api("/api/gpu").catch(() => null);
    if (!r) continue;
    S.gpuTest = r.test;
    S.defaults.gpu = r.detect;
    if (S.step === 4) renderDetails();
    if (r.test.state !== "running") return;
  }
}

// Compute hardware (femsolver.gpu): the sparse solve runs on the CPU, or on an NVIDIA GPU when it proves faster
function computeRow() {
  const s = S.settings, g = S.defaults.gpu || {}, T = S.gpuTest || {}, mode = s.compute || "auto";
  const hint = { auto: "Uses the CPU, and the GPU only when one is present, its solver library is installed, and a timing on your own problem shows it is both faster and as accurate. Safe on any PC.",
    cpu: "Always the CPU (Intel MKL PARDISO).",
    gpu: "Uses the GPU for every system of 2,000 unknowns or more when it is available, and falls back to the CPU if it fails. A card with a low double-precision rate (Quadro P1000, GeForce, RTX) can be slower than the CPU: run the test." }[mode];
  const rows = (T.result?.rows || []).map((r) => `<tr><th scope="row">${r.n.toLocaleString("en-US")}</th><td>${r.cpu_s == null ? "–" : r.cpu_s.toFixed(2)} s</td><td>${r.gpu_s == null ? "–" : r.gpu_s.toFixed(2)} s</td><td>${r.speedup == null ? "–" : r.speedup.toFixed(2) + "×"}</td></tr>`).join("");
  const test = T.state === "running" ? `<span class="hint">Testing the GPU (about a minute)…</span>`
    : T.state === "failed" ? `<span class="hint warn-t">${esc(T.error)}</span>`
    : T.state === "done" ? `${rows ? `<table class="satab"><thead><tr><th>unknowns</th><th>CPU</th><th>GPU</th><th>GPU speed</th></tr></thead><tbody>${rows}</tbody></table>` : ""}<span class="hint">${esc(T.result?.verdict || "")}</span>` : "";
  const can = g.state === "ready";
  return `<div class="opt-row"><div class="col" style="gap:2px;min-width:0"><span style="font-size:12.5px;font-weight:600">Compute device</span>
      <span class="hint">${hint}</span></div>
    ${seg("c3", [["auto", "Auto"], ["cpu", "CPU"], ["gpu", "GPU"]], mode, "data-ocomp")}</div>
    <div class="col" style="gap:6px"><span class="hint">${esc(g.text || "")}</span>
      ${gpuInstallHtml(g)}
      <div style="display:flex;gap:8px;flex-wrap:wrap">${can ? `<button type="button" class="btn btn-sec" id="gpuTest" ${T.state === "running" ? "disabled" : ""}>Test GPU speed</button>` : ""}
        <button type="button" class="btn btn-sec" id="gpuRefresh">Check again</button></div>${test}</div>`;
}

// Out-of-core factorization (femsolver.linsolve.out_of_core): the matrix factors on disk instead of in memory
function oocRow() {
  const mode = S.settings.out_of_core || "auto";
  const hint = { auto: "In memory as usual; only a factorization that would not fit the free memory is moved to disk (slower, but it runs instead of stopping). Recommended.",
    on: "Always on disk: the solver keeps only part of the matrix factors in memory (for 125k unknowns 0.25–1.1 GB instead of 1.5 GB) and runs 3–10× slower. “Fit to this PC” then allows a finer mesh. Needs free disk space about the size of the factors.",
    off: "Never on disk: a run whose factorization does not fit the free memory stops with an error." }[mode];
  return `<div class="opt-row"><div class="col" style="gap:2px;min-width:0"><span style="font-size:12.5px;font-weight:600">Out-of-core (factors on disk)</span>
      <span class="hint">${hint}</span></div>
    ${seg("c3", [["auto", "Auto"], ["on", "On"], ["off", "Off"]], mode, "data-oooc")}</div>`;
}

// Installing the GPU solver libraries from the app (shapespro/gpusetup.py: wheels from PyPI, SHA-256 checked, no Python
// needed), or from a folder made on a PC with internet (ShapeSpro.exe --gpu-pack <folder>)
function gpuInstallHtml(g) {
  const P = S.gpuPlan, I = S.gpuInstall || {};
  if (!g.present || !P) return "";
  const mb = (x) => `${Math.round(x).toLocaleString("en-US")} MB`;
  if (I.state === "running") return `<div class="col" style="gap:4px"><span class="hint"><b>Installing the GPU libraries</b>: ${esc(I.message)} · ${mb(I.done_mb)} of ${mb(I.total_mb)}</span>
      <div class="bar" style="height:6px;background:var(--border);border-radius:3px;overflow:hidden"><div style="height:100%;width:${Math.round(100 * I.progress)}%;background:var(--blue)"></div></div>
      <div><button type="button" class="btn btn-sec" id="gpuInstStop">Stop</button></div></div>`;
  const msg = I.state === "failed" ? `<span class="hint warn-t">${esc(I.error || I.message)}</span>`
    : I.state === "cancelled" ? `<span class="hint">${esc(I.message)}</span>`
    : I.state === "done" ? `<span class="hint">GPU libraries installed in <span class="mono">${esc(P.dir)}</span>; the GPU test runs now.</span>` : "";
  if (g.state !== "no_libs") return `${msg}${P.installed ? `<span class="hint">GPU libraries: ${esc(P.installed.requirement)} (nvmath ${esc(P.installed.packages?.["nvmath-python"] || "")}), installed ${esc(P.installed.installed)}.</span>` : ""}`;
  if (!P.python_ok) return `${msg}<span class="hint">Running from source: install them into this Python with <span class="mono">pip install "${esc(P.requirement)}"</span>, then Check again.</span>`;
  const low = P.free_mb != null && P.free_mb < P.need_mb;
  return `${msg}<span class="hint">ShapeSpro can install the NVIDIA GPU solver (${esc(P.requirement)}: cuDSS and the CUDA 12 libraries, ${P.packages} packages, ${mb(P.download_mb)} download, about ${mb(P.need_mb)} of disk while installing) into <span class="mono">${esc(P.dir)}</span>. No Python or CUDA toolkit is needed; the NVIDIA driver must be R528 or newer.${low ? ` <b class="warn-t">Only ${mb(P.free_mb)} free on that drive.</b>` : ""}</span>
    <div style="display:flex;gap:8px;flex-wrap:wrap"><button type="button" class="btn btn-pri" id="gpuInstall">Install GPU support</button></div>
    <details><summary class="hint" style="cursor:pointer">PC without internet: install from a folder</summary>
      <div class="col" style="gap:6px;margin-top:6px"><span class="hint">On a PC with internet run <span class="mono">ShapeSpro.exe --gpu-pack D:\\gpu</span>, copy the folder here, and give its path:</span>
        <div style="display:flex;gap:8px;align-items:center"><div class="field" style="flex:1;min-width:0"><input id="gpuFrom" type="text" placeholder="D:\\gpu" aria-label="Folder with the GPU library wheels"></div>
        <button type="button" class="btn btn-sec" id="gpuInstallFrom">Install</button></div></div></details>`;
}

async function loadGpu() {
  const r = await api("/api/gpu").catch(() => null);
  if (!r) return null;
  S.gpuTest = r.test; S.defaults.gpu = r.detect; S.gpuInstall = r.install; S.gpuPlan = r.plan;
  return r;
}

// Poll the GPU install until it ends (then the server starts the GPU test: poll that too)
async function pollGpuInstall() {
  for (let i = 0; i < 7200; i++) {
    await new Promise((r) => setTimeout(r, 1500));
    const r = await loadGpu();
    if (!r) continue;
    if (S.step === 4) renderDetails();
    if (r.install.state !== "running") {
      if (r.install.state === "done") { toast("ok", "GPU support installed", "Testing the GPU against the CPU now (about a minute)."); pollGpuTest(); }
      else if (r.install.state === "failed") toast("warn", "GPU install failed", r.install.error || "");
      return;
    }
  }
}

// Adaptive mesh refinement (femsolver.adaptive): solve, refine where the field error is largest, repeat until the
// S-parameters change by less than the target between two passes (the HFSS "Delta S" procedure)
function adaptiveRows() {
  const s = S.settings, grid = (s.mesher || "gmsh") !== "gmsh";
  const blocked = grid || !!s.convergence, on = !!s.adaptive && !blocked;
  const hint = grid ? "Needs the gmsh tetrahedra (Mesh type): it refines by re-meshing with gmsh."
    : s.convergence ? "Off during a mesh convergence study: it runs three fixed meshes."
    : on ? `Starts from a mesh 2× coarser than the chosen density, solves at the solution frequencies, refines the ${s.adaptive_refine_pct} % of the elements with the largest field error, and repeats until the largest change of any S-parameter between two passes (ΔS) is below ${s.adaptive_delta_s} twice in a row, or ${s.adaptive_max_passes} passes are done. The final sweep runs on the last mesh, and the results carry mesh error bars for S, ε and μ (the change over the last two passes). Elements are refined locally around the error, and elements longer than the wavelength rule are always refined.`
    : "Off: the mesh is fixed at the chosen density and the results have no mesh error bars. On (the default): it starts coarse and is refined where the error is, until ΔS (the change of the S-parameters between passes) is below a target twice in a row, and every S, ε and μ gets an error bar.";
  return `<div class="opt-row"><div class="col" style="gap:2px;min-width:0"><span style="font-size:12.5px;font-weight:600">Adaptive mesh refinement</span>
      <span class="hint">${hint}</span></div>
    ${seg("c2", [["0", "Off"], ["1", "On"]], on ? "1" : "0", blocked ? "data-oadapt-off" : "data-oadapt")}</div>
    ${on ? `<div class="grid2">${fieldRow("aDs", "ΔS target", s.adaptive_delta_s, "", `title="Converged when max |S(pass N) − S(pass N−1)| is below this in two passes in a row, so at least 3 passes are solved. HFSS: 0.005 to 0.01 for most problems."`)}
      ${fieldRow("aPass", "Max passes", s.adaptive_max_passes, "", `title="At most this many solve-and-refine passes (2 to 20; convergence needs at least 3)"`)}
      ${fieldRow("aPct", "Refined per pass", s.adaptive_refine_pct, "%", `title="Percentage of the elements with the largest error that are refined in each pass (HFSS: maximum refinement per pass)"`)}
      ${fieldRow("aFreq", "Solution freq.", (s.adaptive_freq_ghz || []).join(", "), "GHz", `placeholder="band start, centre, end" title="Frequencies solved in every pass, comma separated. Empty: band start, centre and end."`)}</div>` : ""}`;
}

// Accuracy and speed options of a waveguide run (femsolver: fastsweep.py, fields.py, convergence.py)
function analysisOptions() {
  const s = S.settings;
  const opt = (attr, on, title, hint) => `<div class="opt-row"><div class="col" style="gap:2px;min-width:0"><span style="font-size:12.5px;font-weight:600">${title}</span><span class="hint">${hint}</span></div>
    ${seg("c2", [["0", "Off"], ["1", "On"]], on ? "1" : "0", attr)}</div>`;
  return `<div class="col" style="gap:8px"><span class="lab">Accuracy and speed</span>
    ${opt("data-ofast", s.fast_sweep, "Fast frequency sweep", `About 10–15 FEM solves for all ${s.n_freq} points (adaptive AAA rational interpolation, |ΔS| < ${s.sweep_tol}). Raise the points in step 3 (up to 401) for smooth curves at almost no cost.`)}
    ${opt("data-ofld", s.field_maps !== false, "Field and absorbed-power maps", "|E| and loss density on three cut planes, absorbed power by part and material (at the band edges, centre and peak absorption).")}
    ${opt("data-oconv", s.convergence, "Mesh convergence study", "Runs Coarse, Medium and Fine (about 5× the Medium time) and reports the observed order, an extrapolated result and error bands.")}
    ${adaptiveRows()}${computeRow()}${oocRow()}</div>`;
}

// Element size of each part: the densest material (largest |n|) or the finest cell sets it.
function partSizes(c) {
  const k = c.ST.Ls.reduce((best, L, i) => (L.h < c.ST.Ls[best].h ? i : best), 0);
  const nOf = (p) => Math.max(1, ...partMats(p).map((m) => Math.sqrt(Math.hypot(m.eps[0], m.eps[1]) * Math.hypot(m.mu[0], m.mu[1]))));
  return `<div class="strip" style="flex-wrap:wrap;row-gap:4px">${c.ST.Ls.map((L, i) => `<span>P${i + 1} <span class="mono">${L.h.toFixed(3)} mm</span></span>`).join("")}</div>
    <span class="hint">Each part is meshed at its own size. P${k + 1} is the finest${S.parts[k].placement === "object"
      ? ` (wavelength in a material with |n| = ${nOf(S.parts[k]).toFixed(1)}); Coarse uses λ/20 there (about 0.5 % ε error vs 0.2 % at Medium)`
      : " (its unit cell)"}.</span>`;
}

function detRcs() {
  const s = S.settings, c = calc();
  if (s.floquet_guide) {
    return `<div class="info">${I.info}<div style="display:flex;flex-direction:column;gap:3px"><strong>Not used by the infinite-array model</strong>
      <span>The unit-cell model gives the guide's S-parameters and ε<sub>eff</sub> directly. Choose “Whole sample in the guide” in step 3 for the coated-plate RCS.</span></div></div>`;
  }
  if (!c.ST.fills) {
    const k = c.ST.Ls.findIndex((L) => !L.fills), L = c.ST.Ls[k];
    return `<div class="info">${I.info}<div style="display:flex;flex-direction:column;gap:3px"><strong>Not available for a partial object</strong>
      <span>The coated-plate RCS uses the effective ε/μ of layers that span the guide. ${S.parts.length > 1 ? `Part ${k + 1}` : "This object"} covers ${pct1(L.cover[0])} × ${pct1(L.cover[1])} of the opening, so the run gives S-parameters and R/T/A. Choose “Stretch to fill” in step 3 to treat it as a full-width sample.</span></div></div>`;
  }
  if (s.ports === 1) {
    return `<div class="grid2">${fieldRow("rW", "Plate width", s.panel_mm[0], "mm")}${fieldRow("rH", "Plate height", s.panel_mm[1], "mm")}${fieldRow("rA", "Max angle", s.rcs_angle_max, "° (±)")}</div>
      <div class="info">${I.info}<div style="display:flex;flex-direction:column;gap:3px"><strong>One-port run</strong>
        <span>The simulation already is the sample on metal, full-wave, so there is no separate check. The coated-plate RCS uses ε<sub>eff</sub> found from S₁₁ (μ = 1); it needs one full-width, non-magnetic layer.</span></div></div>
      <div class="hint">Physical optics assumes the plate is large compared with the wavelength (${c.plateLam.toFixed(1)} λ at the start frequency). Edge diffraction is not modelled; reliable to about ±40°.</div>`;
  }
  return `<div class="grid2">${fieldRow("rW", "Plate width", s.panel_mm[0], "mm")}${fieldRow("rH", "Plate height", s.panel_mm[1], "mm")}${fieldRow("rA", "Max angle", s.rcs_angle_max, "° (±)")}</div>
    <div class="box"><div style="display:flex;align-items:center;justify-content:space-between;gap:12px">
        <span id="fw-l" style="font-size:13px;font-weight:600">Full-wave check</span>
        <button type="button" role="switch" aria-checked="${s.check_metal_backed}" aria-labelledby="fw-l" class="switch ${s.check_metal_backed ? "on" : ""}" id="rFw">
          <span class="t">${s.check_metal_backed ? "On" : "Off"}</span><span class="track" aria-hidden="true"><span class="knob"></span></span></button></div>
      <p style="margin:0;font-size:12px;color:#334155;line-height:1.5">Re-solves the real sample with metal right behind it (full 3-D FEM in the waveguide) and compares its reflection Γ with the homogeneous ε<sub>eff</sub> model that physical optics uses, reported as max |ΔΓ|.</p>
      ${s.check_metal_backed ? `<div class="grid2">${fieldRow("rN", "Check points", s.check_points, "frequencies")}</div>
        <span class="hint">Solved adaptively (about 10–15 FEM solves, rational interpolation), so a dense curve costs little and resolves the absorption peak.</span>` : ""}</div>
    <div class="hint">Physical optics assumes the plate is large compared with the wavelength (${c.plateLam.toFixed(1)} λ at the start frequency). Edge diffraction is not modelled; reliable to about ±40°.</div>`;
}

const STAGES = [["Mesh sample", /voxel|meshing the waveguide/i], ["Two-port sweep", /assembl|two-port/i], ["Layer homogenization", /\(layer \d/i],
  ["NRW extraction", /nrw/i], ["Metal-backed check", /metal-backed/i], ["Physical-optics RCS", /rcs/i]];
function stageIndex() {
  const m = S.job.message || "";
  for (let i = STAGES.length - 1; i >= 0; i--) if (STAGES[i][1].test(m)) return i;
  return 0;
}

function detSolve() {
  const s = S.settings, c = calc(), run = running(), pct = Math.round(S.job.progress * 100);
  const name = S.runName ?? autoName();
  const cur = stageIndex();
  const stages = STAGES.filter((st, i) => (i < 2 || c.ST.fills) && (i !== 2 || S.parts.length > 1) && (i !== 4 || s.check_metal_backed)).map((st) => {
    const i = STAGES.indexOf(st), done = i < cur, active = i === cur;
    return `<li class="${done ? "done" : active ? "active" : ""}">${done ? I.check() : active ? I.spin("#FDE7C2", "#D97706") : I.todo}<span>${st[0]}</span><span class="note">${done ? "done" : active ? pct + "%" : "queued"}</span></li>`;
  }).join("");
  const e = S.estimate;
  const rows = [
    [1, "Geometry", S.parts.length > 1 ? S.parts.map((p, k) => `P${k + 1} ${partName(p, k)}`).join(" · ") : S.shape ? S.shape.name : "—"],
    [2, "Material", usedMats().map((n) => `${shortMat(n)} (${matText(matByName(n))})`).join(" · ") || "—"],
    [3, "Waveguide", `${S.band === "Custom" ? "Custom" : bandName(S.band).split(" ·")[0]} · ${s.a_mm} × ${s.b_mm} mm · ${s.ports === 1 ? "one-port, metal-backed" : "two-port"}${s.floquet_guide ? ` · infinite array, one unit cell${s.floquet_fit === "whole" ? " (whole cells)" : ""}` : wallWord()}`],
    [3, "Band", `${s.f_min_ghz}–${s.f_max_ghz} GHz · ${s.n_freq} points`],
    [3, "Sample", S.parts.length > 1 ? `Stack of ${S.parts.length} parts = ${c.ST.thick.toFixed(3)} mm · gaps ${gapMM()} mm`
      : c.L.obj ? `Object ${c.L.size.map((v) => v.toFixed(2)).join(" × ")} mm · ${activePart().fit === "fill" ? "stretched" : "centred"} · gaps ${gapMM()} mm`
      : `${activePart()?.cells_thick} cells = ${c.thick.toFixed(3)} mm · gaps ${gapMM()} mm`],
    [4, "Mesh", `${(s.mesher || "gmsh") !== "gmsh" ? MESHER_NAME[s.mesher] + " · " : ""}Order ${s.order || 1} · ${s.convergence ? "Coarse + Medium + Fine (convergence study)" : s.adaptive ? `adaptive from a coarse start, ΔS < ${s.adaptive_delta_s} (≤ ${s.adaptive_max_passes} passes)` : fitted() ? `fitted to this PC: ${e.fit.epc.toFixed(2)} per cell` : ({ 4: "Coarse", 6: "Medium", 8: "Fine" }[s.elements_per_cell] || "Custom")} · ${(fitted() ? e.h_mm : c.elem).toFixed(3)} mm · ${s.port_modes} modes · ${s.threads} core${s.threads > 1 ? "s" : ""}`],
    ...([[4, "Analysis", [s.fast_sweep ? "fast sweep" : "", s.field_maps !== false ? "field maps" : "", s.convergence ? "convergence study" : ""].filter(Boolean).join(" · ") || "standard"]]),
    [4, "Estimate", e?.unknowns ? `${e.unknowns >= 1e6 ? (e.unknowns / 1e6).toFixed(1) + "M" : Math.round(e.unknowns / 1000) + "k"} unknowns · ≈ ${e.seconds < 90 ? Math.round(e.seconds) + " s" : e.seconds < 5400 ? (e.seconds / 60).toFixed(1) + " min" : (e.seconds / 3600).toFixed(1) + " h"} · ≈ ${e.memory_gb < 100 ? e.memory_gb.toFixed(1) : Math.round(e.memory_gb).toLocaleString("en-US")} GB` : "—"],
    [5, "RCS", c.ST.fills ? `${s.panel_mm[0]}×${s.panel_mm[1]} mm · ±${s.rcs_angle_max}° · full-wave ${s.check_metal_backed ? "on" : "off"}` : "not applicable (partial object)"],
  ];
  const disabled = run || !geomOk() || c.bandBad || !!c.ST.error || tooLarge();
  return `<div class="col"><label class="lab" for="sName">Run name</label><div class="field" style="height:34px;${run ? "background:#F7F9FC" : ""}"><input id="sName" class="sans" type="text" value="${esc(name)}" ${run ? "disabled" : ""}></div></div>
    ${run ? `<div class="runcard"><div class="h"><span class="cap">Running</span><span class="pct">${pct}%</span></div>
      <div class="track" role="progressbar" aria-label="Run progress" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${pct}"><div style="width:${pct}%"></div></div>
      <ol class="stages">${stages}</ol></div>` : ""}
    <table class="sumtab"><caption class="cap">Settings summary</caption><tbody>${rows.map(([st, k, v]) =>
      `<tr><th scope="row">${k}</th><td><button type="button" data-goto="${st}" title="Edit this setting">${esc(v)}</button></td></tr>`).join("")}</tbody></table>
    <div class="runbtns"><button type="button" class="btn btn-pri ${run ? "busy" : ""}" id="sRun" ${disabled ? "disabled" : ""}>${run ? I.spin() : I.play} ${run ? `Running… ${pct}%` : "Run simulation"}</button>
      <button type="button" class="btn cancel ${run ? "live" : ""}" id="sCancel" ${run ? "" : "disabled"}>Stop</button></div>
    ${c.bandBad ? `<div class="err-line">${I.err}Fix the frequency band (step 3) before running.</div>` : ""}
    ${c.ST.error ? `<div class="err-line">${I.err}${S.parts.length > 1 ? "A part" : "The object"} does not fit the guide opening (step 3).</div>` : ""}
    ${tooLarge() ? `<div class="err-line">${I.err}Too large for this PC: needs about ${Math.round(S.estimate.memory_gb).toLocaleString("en-US")} GB of memory, this PC has ${S.estimate.total_gb.toFixed(1)} GB. Make it smaller in step 4.</div>` : ""}`;
}

const runHit = (r) => !S.runFilter || `${r.label} ${r.id} ${(r.tags || []).join(" ")} ${r.note || ""}`.toLowerCase().includes(S.runFilter.toLowerCase());

function detResults() {
  if (!S.runs.length) {
    return `<div style="display:flex;align-items:center;justify-content:space-between"><h3 style="margin:0;font-size:13px;font-weight:600">Saved runs</h3><span class="mono" style="font-size:12px;color:#5F6E8A">0 run(s)</span></div>
      <div class="empty-box">No runs yet.<button type="button" class="btn btn-sec strong" id="rGoSolve" style="align-self:flex-start">Go to Solve</button></div>`;
  }
  const sel = selRun();
  return `<div style="display:flex;align-items:center;justify-content:space-between"><h3 style="margin:0;font-size:13px;font-weight:600">Saved runs</h3><span class="mono" style="font-size:12px;color:#5F6E8A">${S.runs.length} run(s)</span></div>
    <span class="field"><input id="rFind" placeholder="Search runs: name, tag, note" value="${esc(S.runFilter || "")}" aria-label="Search saved runs"></span>
    <div class="runs" role="listbox" aria-label="Saved runs">${S.runs.map((r) => {
      const on = sel && r.id === sel.id;
      return `<button type="button" role="option" aria-selected="${on}" class="run ${on ? "sel" : ""}" data-run="${r.id}" ${runHit(r) ? "" : "hidden"}>
        <span class="sw" style="background:${runColor(r.id)}"></span>
        <span style="display:flex;flex-direction:column;gap:3px;min-width:0"><span class="n">${esc(r.label)}${(r.tags || []).map((t) => ` <span class="tag">${esc(t)}</span>`).join("")}</span>
        <span class="m">${r.summary.kind === "floquet" ? `Plane wave · best R ${fmtNum(r.summary.R_best_db, 1)} dB · ` : `A = ${r.summary.A_mean.toFixed(3)} · ${r.summary.rcs_reduction_max_db == null ? "S-params only" : `RCS ${fmtNum(r.summary.rcs_reduction_max_db, 1)} dB`} · `}${r.created.replace("T", " ").slice(0, 16)}${r.summary.health === "fail" ? ` · <b style="color:#B91C1C" title="A solver health check failed: see the run">health ✕</b>` : r.summary.health === "warn" ? ` · <b style="color:#B45309" title="A solver health check warns: see the run">health !</b>` : ""}</span></span>
        ${on ? I.check("#2563EB", 16, 1.8) : "<span></span>"}</button>`;
    }).join("")}</div>
    <div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px">
      <button type="button" class="btn btn-sec soft" id="rFolder" style="height:34px">Open folder</button>
      <button type="button" class="btn btn-danger" id="rDel" style="height:34px">Delete selected</button></div>`;
}

// ===================================================================== bindings per step
const onChange = (sel, fn) => { const e = $(sel); if (e) e.onchange = () => fn(e.value, e); };
const num = (v, fb) => { const x = parseFloat(String(v).replace(",", ".")); return isFinite(x) ? x : fb; };

const BIND = [
  () => {
    $$("[data-src]").forEach((b) => b.onclick = () => { S.source = b.dataset.src; renderDetails(); });
    onChange("#gUnits", (v) => { S.units = v; saveSettings(); });
    if ($("#gDrop")) $("#gDrop").onclick = () => $("#fileIn").click();
    if ($("#gLoad")) $("#gLoad").onclick = () => loadPath($("#gPath").value);
    if ($("#gPath")) { $("#gPath").onchange = (e) => (S.path = e.target.value); $("#gPath").onkeydown = (e) => { if (e.key === "Enter") loadPath(e.target.value); }; }
    $$("[data-kind]").forEach((b) => b.onclick = () => { S.lib.kind = b.dataset.kind; renderDetails(); });
    $$("[data-libmode]").forEach((b) => b.onclick = () => { S.lib.mode = b.dataset.libmode; saveSettings(); renderDetails(); });
    $$("[data-place]").forEach((b) => b.onclick = () => { activePart().placement = b.dataset.place; settingsChanged(); });
    $$("[data-rot]").forEach((b) => b.onclick = () => rotateShape(b.dataset.rot));
    $$("[data-target]").forEach((b) => b.onclick = () => { S.target = b.dataset.target; renderDetails(); });
    $$("[data-part]").forEach((b) => {
      b.onclick = (e) => { if (e.target.closest("[data-pmove],[data-pdel]")) return; selectPart(+b.dataset.part); };
      b.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); selectPart(+b.dataset.part); } };
    });
    $$("[data-pmove]").forEach((b) => b.onclick = () => { const [k, d] = b.dataset.pmove.split(",").map(Number); movePart(k, d); });
    $$("[data-pdel]").forEach((b) => b.onclick = () => removePart(+b.dataset.pdel));
    if ($("#gSplit")) $("#gSplit").onclick = splitShape;
    bindGate();
    if ($("#mqAnalyse")) $("#mqAnalyse").onclick = () => analyseMesh(S.shape.id);
    $$("[data-satab]").forEach((b) => b.onclick = () => { S.saTab = b.dataset.satab; renderDetails(); });
    if ($("#saMeasure")) $("#saMeasure").onclick = () => analyseGeometry(S.shape.id, geoUse());
    if ($("#mqRepair")) $("#mqRepair").onclick = repairMesh;
    if ($("#mqUndo")) $("#mqUndo").onclick = undoRepair;
    onChange("#gPName", (v) => { activePart().name = v.trim(); settingsChanged(); });
    onChange("#gAir", (v) => { activePart().air_before_mm = Math.max(0, num(v, 0)); settingsChanged(); });
    onChange("#pKind", (v) => { S.prim.kind = v; renderDetails(); });
    ["x", "y", "z"].forEach((k) => onChange("#p" + k.toUpperCase(), (v) => (S.prim[k] = Math.max(0.01, num(v, S.prim[k])))));
    if ($("#pGen")) $("#pGen").onclick = createPrimitive;
    onChange("#gSurf", (v) => (S.lib.surface = v));
    if ($("#gVf")) $("#gVf").oninput = (e) => { S.lib.density = +e.target.value; $("#gVfV").textContent = S.lib.density + " %"; };
    onChange("#gCell", (v) => (S.lib.cell = num(v, S.lib.cell)));
    if ($("#gGen")) $("#gGen").onclick = generate;
    if ($("#gUnload")) $("#gUnload").onclick = () => removePart(S.active);
    if ($("#gExample")) $("#gExample").onclick = () => loadExample(true);
  },
  () => {
    const m = S.materials[S.matSel];
    bindLibrary();
    $$("[data-mat]").forEach((b) => b.onclick = () => { S.matSel = +b.dataset.mat; renderDetails(); });
    onChange("#mAddPre", (v) => (S.addPreset = v));
    if ($("#mAdd")) $("#mAdd").onclick = () => { S.materials.push(mkMaterial(S.addPreset)); S.matSel = S.materials.length - 1; settingsChanged(); };
    if ($("#mDel")) $("#mDel").onclick = () => deleteMaterial(S.matSel);
    if (!m) return;
    onChange("#mName", (v) => renameMaterial(m, v.trim()));
    onChange("#mPre", (v) => {
      const p = S.defaults.materials[v];
      if (!p) return settingsChanged();
      const named = m.name === presetOf(m);                 // still named after its old preset: follow the new one
      m.eps = [p[0], -Math.abs(p[1])]; m.mu = [p[2] ?? 1, -Math.abs(p[3] ?? 0)]; m.preset = v;
      const rec = libRecord(v);
      delete m.loss_mode; delete m.sigma;                   // the preset's own loss definition
      if (rec?.sigma) m.sigma = rec.sigma;
      if (rec?.model) m.model = rec.model; else delete m.model;
      if (named && !S.materials.some((x) => x !== m && x.name === v)) renameMaterial(m, v);
      else settingsChanged();
    });
    if ($("#mSave")) $("#mSave").onclick = () => saveToLibrary({ name: m.name, eps: [m.eps[0], Math.abs(m.eps[1])], mu: [m.mu[0], Math.abs(m.mu[1])],
      source: libRecord(presetOf(m))?.source || "entered in ShapeSpro", ...(m.model ? { model: m.model } : {}) }, false);
    bindDispersion(m);
    onChange("#mEr", (v) => {
      const er = num(v, m.eps[0]), td = m.eps[0] ? Math.abs(m.eps[1]) / m.eps[0] : 0;
      m.eps = [er, lossMode(m) === "tand" ? -td * er : m.eps[1]];               // loss tangent mode keeps tan d
      settingsChanged();
    });
    onChange("#mEi", (v) => { m.eps = [m.eps[0], -Math.abs(num(v, Math.abs(m.eps[1])))]; settingsChanged(); });
    onChange("#mTd", (v) => { m.eps = [m.eps[0], -Math.abs(num(v, 0)) * m.eps[0]]; settingsChanged(); });
    $$("[data-loss]").forEach((b) => b.onclick = () => {
      const mode = b.dataset.loss;
      m.loss_mode = mode;
      if (mode === "sigma") { m.eps = [m.eps[0], 0]; if (!m.sigma) m.sigma = 1; }   // the loss is sigma / (w eps0) alone
      else delete m.sigma;
      settingsChanged();
    });
    onChange("#mUr", (v) => { m.mu = [num(v, m.mu[0]), m.mu[1]]; settingsChanged(); });
    onChange("#mUi", (v) => { m.mu = [m.mu[0], -Math.abs(num(v, Math.abs(m.mu[1])))]; settingsChanged(); });
    const posField = (sel, key, label, unit) => onChange(sel, (v) => {
      const r = String(v).trim() === "" ? 0 : num(v, m[key] || 0);
      if (r < 0 || !isFinite(r)) return toast("warn", label, `Give a positive value in ${unit}, or leave it empty.`);
      if (r) m[key] = r; else delete m[key];
      if (key !== "sigma" && r && S.settings.averaging !== "conforming") toast("warn", "Coating needs the conforming model", "Choose “Conforming mesh · exact walls” in step 4: sub-cell averaging cannot represent a sheet.");
      settingsChanged();
    });
    posField("#mSig", "sigma", "Conductivity", "S/m");
    posField("#mCoat", "coating_ohm", "Sheet resistance", "Ω/□");
    posField("#mCs", "coating_sigma", "Film conductivity", "S/m");
    posField("#mCt", "coating_um", "Film thickness", "µm");
    $$("[data-coat]").forEach((b) => b.onclick = () => {
      const mode = b.dataset.coat;
      if (mode !== "rs") delete m.coating_ohm;
      if (mode !== "film") { delete m.coating_sigma; delete m.coating_um; }
      if (mode === "rs" && !m.coating_ohm) m.coating_ohm = 377;
      if (mode === "film" && !m.coating_sigma) { m.coating_sigma = 1000; m.coating_um = 20; }
      settingsChanged();
    });
    S.parts.forEach((p, k) => {
      p.bodies.forEach((_, i) => onChange(`#as-${k}-${i}`, (v) => { p.bodies[i] = v; settingsChanged(); }));
      onChange(`#af-${k}`, (v) => { p.fill = v; settingsChanged(); });
    });
    bindLawRefine();
    bindRefit();
    onChange("#lawT", (v) => (S.law.target = v));
    if ($("#lawT")) $("#lawT").onkeydown = (e) => { if (e.key === "Enter") { S.law.target = e.target.value; solveLaw(); } };
    if ($("#lawSolve")) $("#lawSolve").onclick = () => { S.law.target = $("#lawT").value; solveLaw(); };
    if ($("#lawGen")) $("#lawGen").onclick = () => regenFromLaw(S.law.inv.solid_fraction);
  },
  () => {
    const s = S.settings;
    onChange("#wBand", (v) => { S.band = v; const w = S.defaults.waveguides[v]; if (w) Object.assign(s, { a_mm: w[0], b_mm: w[1], f_min_ghz: w[2], f_max_ghz: w[3] }); settingsChanged(); });
    onChange("#wA", (v) => { s.a_mm = num(v, s.a_mm); settingsChanged(); });
    onChange("#wB", (v) => { s.b_mm = num(v, s.b_mm); settingsChanged(); });
    onChange("#wF1", (v) => { s.f_min_ghz = num(v, s.f_min_ghz); settingsChanged(); });
    onChange("#wF2", (v) => { s.f_max_ghz = num(v, s.f_max_ghz); settingsChanged(); });
    onChange("#wN", (v) => { s.n_freq = Math.max(2, Math.min(401, Math.round(num(v, s.n_freq)))); settingsChanged(); });
    onChange("#wGap", (v) => { s.gap_mm = Math.max(1, num(v, s.gap_mm)); settingsChanged(); });
    onChange("#wSgx", (v) => { s.side_gap_mm = [Math.max(0, num(v, 0)), (s.side_gap_mm || [0, 0])[1]]; settingsChanged(); });
    onChange("#wSgy", (v) => { s.side_gap_mm = [(s.side_gap_mm || [0, 0])[0], Math.max(0, num(v, 0))]; settingsChanged(); });
    $$("[data-gauto]").forEach((b) => b.onclick = () => { s.gap_auto = b.dataset.gauto === "1"; if (!s.gap_auto) s.gap_mm = gapMM(true); settingsChanged(); });
    const P = activePart();
    if ($("#wCm")) $("#wCm").onclick = () => { P.cells_thick = Math.max(1, P.cells_thick - 1); settingsChanged(); };
    if ($("#wCp")) $("#wCp").onclick = () => { P.cells_thick = Math.min(12, P.cells_thick + 1); settingsChanged(); };
    $$("[data-fit]").forEach((b) => b.onclick = () => { P.fit = b.dataset.fit; settingsChanged(); });
    $$("[data-part]").forEach((b) => b.onclick = () => selectPart(+b.dataset.part));
    $$("[data-wgcell]").forEach((b) => b.onclick = () => {
      const unit = b.dataset.wgcell === "cell";
      if (unit === !!s.floquet_guide) return;
      s.floquet_guide = unit;
      const moved = [];
      S.parts.forEach((p, k) => {
        if (unit && p.placement === "object") { p.placement_before = "object"; p.placement = "periodic"; moved.push(k); }
        else if (!unit && p.placement_before) { p.placement = p.placement_before; delete p.placement_before; moved.push(k); }
      });
      if (moved.length && unit) toast("info", "Placement: periodic unit cell", "The infinite-array model repeats the shape as a unit cell across the guide and beyond its walls; switching back restores the whole-object placement.");
      settingsChanged(); updateViewer(true);
    });
    $$("[data-wgfit]").forEach((b) => b.onclick = () => { s.floquet_fit = b.dataset.wgfit; settingsChanged(); updateViewer(true); });
    $$("[data-wgsym]").forEach((b) => b.onclick = () => { s.wg_symmetry = b.dataset.wgsym; settingsChanged(); updateViewer(true); });
    $$("[data-wgalign]").forEach((b) => b.onclick = () => { s.lattice_align = b.dataset.wgalign; settingsChanged(); updateViewer(true); });
    $$("[data-wghalf]").forEach((b) => b.onclick = () => { s.floquet_half = b.dataset.wghalf; settingsChanged(); });
    onChange("#wWall", (v) => { s.wall_metal = v; if (v === "custom" && !(+s.wall_sigma >= 1e5)) s.wall_sigma = 3e7; settingsChanged(); });
    onChange("#wSig", (v) => { s.wall_sigma = Math.max(0, num(v, s.wall_sigma)); settingsChanged(); });
    onChange("#wRough", (v) => { s.wall_rough_um = Math.max(0, num(v, 0)); settingsChanged(); });
    $$("[data-ports]").forEach((b) => b.onclick = () => { s.ports = +b.dataset.ports; settingsChanged(); updateViewer(true); });
    if (s.ports !== 1) bindPort2(document, egCtx());
  },
  () => {
    const s = S.settings;
    $$("[data-epc]").forEach((b) => b.onclick = () => { s.elements_per_cell = +b.dataset.epc; settingsChanged(); });
    $$("[data-ofast]").forEach((b) => b.onclick = () => { s.fast_sweep = b.dataset.ofast === "1"; settingsChanged(); });
    $$("[data-ofld]").forEach((b) => b.onclick = () => { s.field_maps = b.dataset.ofld === "1"; settingsChanged(); });
    $$("[data-oconv]").forEach((b) => b.onclick = () => { s.convergence = b.dataset.oconv === "1"; if (s.convergence) s.adaptive = false; settingsChanged(); });
    $$("[data-oadapt]").forEach((b) => b.onclick = () => { s.adaptive = b.dataset.oadapt === "1"; settingsChanged(); });
    $$("[data-ocomp]").forEach((b) => b.onclick = () => { s.compute = b.dataset.ocomp; s.auto_system = false; settingsChanged(); });
    $$("[data-oooc]").forEach((b) => b.onclick = () => { s.out_of_core = b.dataset.oooc; settingsChanged(); });
    $("#gpuRefresh")?.addEventListener("click", async () => { const r = await post("/api/gpu/refresh"); S.defaults.gpu = r.detect; renderDetails(); });
    $("#gpuTest")?.addEventListener("click", async () => { S.gpuTest = await post("/api/gpu/test"); renderDetails(); pollGpuTest(); });
    if (!S.gpuPlan && S.defaults.gpu?.present && !S.gpuPlanAsked) { S.gpuPlanAsked = true; loadGpu().then((r) => { if (r && S.step === 4) renderDetails(); if (r?.install?.state === "running") pollGpuInstall(); }); }
    const gpuInst = async (from) => {
      try { const r = await post("/api/gpu/install", from ? { from } : {}); S.gpuInstall = r.install; S.gpuPlan = r.plan; }
      catch (e) { return toast("warn", "Could not start the GPU install", e.message); }
      log("INFO", from ? `Installing the GPU libraries from ${from}` : "Downloading and installing the GPU libraries");
      renderDetails(); pollGpuInstall();
    };
    $("#gpuInstall")?.addEventListener("click", () => gpuInst(null));
    $("#gpuInstallFrom")?.addEventListener("click", () => { const v = ($("#gpuFrom")?.value || "").trim(); if (!v) return toast("warn", "Folder needed", "Give the folder made with --gpu-pack."); gpuInst(v); });
    $("#gpuInstStop")?.addEventListener("click", async () => { await post("/api/gpu/install/cancel").catch(() => null); });
    onChange("#aDs", (v) => { s.adaptive_delta_s = Math.max(0.0005, Math.min(0.2, num(v, s.adaptive_delta_s))); settingsChanged(); });
    onChange("#aPass", (v) => { s.adaptive_max_passes = Math.max(2, Math.min(20, Math.round(num(v, s.adaptive_max_passes)))); settingsChanged(); });
    onChange("#aPct", (v) => { s.adaptive_refine_pct = Math.max(1, Math.min(60, num(v, s.adaptive_refine_pct))); settingsChanged(); });
    onChange("#aFreq", (v) => { s.adaptive_freq_ghz = v.split(/[,;\s]+/).map(Number).filter((x) => isFinite(x) && x > 0); settingsChanged(); });
    $$("[data-ofit]").forEach((b) => b.onclick = () => { s.mesh_fit = b.dataset.ofit === "1"; s.auto_system = false; settingsChanged(); });
    $$("[data-auto]").forEach((b) => b.onclick = () => { s.auto_system = b.dataset.auto === "1"; syncAuto(); settingsChanged(); });
    if ($("#sysRefresh")) $("#sysRefresh").onclick = async () => {
      try { S.defaults.system = await api("/api/system"); syncAuto(); settingsChanged(); } catch (e) { toast("warn", "Could not read this PC", e.message); }
    };
    $$("[data-ocurv]").forEach((b) => b.onclick = () => { s.curved = b.dataset.ocurv === "1"; settingsChanged(); });
    $$("[data-mesher]").forEach((b) => b.onclick = () => {
      s.mesher = b.dataset.mesher;
      if (lowOrderMesh()) {                              // bricks and prisms: order 1
        if ((s.order || 1) > 1) toast("info", "Order 1", `${meshName(s.mesher)} are lowest-order elements.`);
        s.order = 1;
      }
      settingsChanged();
    });
    $$("[data-order]").forEach((b) => b.onclick = () => {
      if (+b.dataset.order > 1 && lowOrderMesh()) return toast("warn", "Order 1 only", `${meshName(s.mesher)} are lowest-order elements: choose the gmsh or voxel tetrahedra in Mesh type for orders 2 and 3.`);
      s.order = +b.dataset.order; settingsChanged();
    });
    $("#mmM").onclick = () => { s.port_modes = Math.max(1, s.port_modes - 1); settingsChanged(); };
    $("#mmP").onclick = () => { s.port_modes = Math.min(24, s.port_modes + 1); settingsChanged(); };
    $("#cpM").onclick = () => { s.threads = Math.max(1, s.threads - 1); s.auto_system = false; settingsChanged(); };
    $("#cpP").onclick = () => { s.threads = Math.min(maxThreads(), s.threads + 1); s.auto_system = false; settingsChanged(); };
    onChange("#mAvg", (v) => { s.averaging = v; settingsChanged(); });
  },
  () => {
    const s = S.settings;
    onChange("#rW", (v) => { s.panel_mm = [num(v, s.panel_mm[0]), s.panel_mm[1]]; settingsChanged(); });
    onChange("#rH", (v) => { s.panel_mm = [s.panel_mm[0], num(v, s.panel_mm[1])]; settingsChanged(); });
    onChange("#rA", (v) => { s.rcs_angle_max = Math.max(5, Math.min(85, num(v, s.rcs_angle_max))); settingsChanged(); });
    onChange("#rN", (v) => { s.check_points = Math.max(2, Math.min(401, Math.round(num(v, s.check_points)))); settingsChanged(); });
    if ($("#rFw")) $("#rFw").onclick = () => { s.check_metal_backed = !s.check_metal_backed; settingsChanged(); };
  },
  () => {
    onChange("#sName", (v) => (S.runName = v));
    $$("[data-goto]").forEach((b) => b.onclick = () => goStep(+b.dataset.goto));
    $("#sRun").onclick = startRun;
    $("#sCancel").onclick = askStop;
  },
  () => {
    if ($("#rGoSolve")) $("#rGoSolve").onclick = () => goStep(6);
    $$("[data-run]").forEach((b) => b.onclick = () => { S.sel = b.dataset.run; S.tab = "results"; S.cmpOn = false; S.joinOn = false; renderAll(); });
    if ($("#rFind")) $("#rFind").oninput = (e) => {
      S.runFilter = e.target.value;
      $$("[data-run]").forEach((b) => { b.hidden = !runHit(S.runs.find((r) => r.id === b.dataset.run) || {}); });
    };
    if ($("#rFolder")) $("#rFolder").onclick = () => openFolder();
    if ($("#rDel")) $("#rDel").onclick = () => askDelete();
  },
];

// Settings survive a reload or restart (per browser profile); new fields keep their defaults.
// v2: v1 entries hold the old 15 mm gap / 2 mm air mesh defaults (1.9 % eps error), so they are dropped.
const STORE = "shapespro.settings.v2";
// Settings the interface does not show stay at the server defaults instead of being frozen in storage.
const UNSAVED = ["h_air_mm", "voxels_per_cell", "rcs_angle_points", "pattern_ghz", "mesh_note"];
function saveSettings() {
  const settings = Object.fromEntries(Object.entries(S.settings).filter(([k]) => !UNSAVED.includes(k)));
  try { localStorage.setItem(STORE, JSON.stringify({ settings, band: S.band, units: S.units, lib: S.lib, prim: S.prim, materials: S.materials })); } catch { /* storage unavailable */ }
}
function restoreSettings() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORE) || "null");
    if (!saved || !saved.settings) return;
    for (const k of Object.keys(S.settings)) if (k in saved.settings && !UNSAVED.includes(k)) S.settings[k] = saved.settings[k];
    if (saved.settings.threads === 6 || saved.settings.threads === 8) S.settings.threads = S.defaults.settings?.threads ?? S.settings.threads;   // 6 and 8 were old defaults / maxima: follow the PC's physical cores
    if (saved.settings.check_points === 8) S.settings.check_points = S.defaults.settings?.check_points ?? 101;   // the old default: the check is adaptive now
    if (!("gap_auto" in saved.settings)) S.settings.gap_auto = true;                                              // saved before the automatic air gap
    if (Array.isArray(saved.materials) && saved.materials.every((m) => m.name && m.eps && m.mu)) S.materials = saved.materials;
    if (saved.band === "Custom" || saved.band in S.defaults.waveguides) S.band = saved.band;
    if (saved.units) S.units = saved.units;
    if (saved.lib) Object.assign(S.lib, saved.lib);
    if (saved.prim && saved.prim.kind in S.defaults.primitives) Object.assign(S.prim, saved.prim);
  } catch { /* ignore a corrupt entry */ }
}

let estTimer = null;
function settingsChanged() {
  saveSettings();
  saveProject();
  updateViewer(false);
  clearTimeout(estTimer);
  estTimer = setTimeout(refreshEstimate, 200);
  renderAll();
}

async function refreshEstimate() {
  if (!S.parts.length) { S.estimate = null; return; }
  try { S.estimate = await post("/api/estimate", { settings: S.settings, ...projectPayload() }); } catch { S.estimate = null; }
  renderSteps();
  if (S.step === 4 || S.step === 6) renderDetails();
}

// ===================================================================== shapes
// fresh: a newly loaded shape (pick placement from its hint); false for a restore or a rotation.
// mode: "new" adds a part, "replace" swaps the active part's shape, "update" keeps the part
// (rotation, split: same materials where the body count allows).
async function shapeLoaded(info, announce = true, mode = "new") {
  if (mode === "new" || !activePart()) {
    S.parts.push(newPart(info));
    S.active = S.parts.length - 1;
  } else {
    const p = activePart(), fresh = mode === "replace";
    Object.assign(p, { shape: info, bodies: fitBodies(p.bodies, info) });
    if (fresh) p.placement = newPart(info).placement;
  }
  syncActive();
  await ensureMeshes();
  updateViewer(true);
  if (S.step === 3) viewer.setMode("guide");
  S.runName = null;
  if (announce) {
    log("INFO", `Loading ${info.name} (${info.source})`);
    if (info.units_note) log("WARN", info.units_note);
    if (info.precheck && !info.precheck.accepted) {
      // the geometry check dialog (gateAnnounce) takes the place of the "next step" toasts
    } else if (info.units_note) {
      log(info.watertight ? "OK" : "WARN", `${info.triangles.toLocaleString("en-US")} triangles · ${info.watertight ? "watertight" : `${info.open_edges} open edges`} · solid fraction ${(info.solid_fraction * 100).toFixed(2)} %`);
      toast("warn", "Check the file units", info.units_note, "Next step", () => goStep(2));
    } else if (info.watertight) {
      log("OK", `${info.triangles.toLocaleString("en-US")} triangles · watertight · solid fraction ${(info.solid_fraction * 100).toFixed(2)} %`);
      toast("ok", "Shape loaded", `${info.name} is watertight. Next: choose the materials.`, "Next step", () => goStep(2));
    } else {
      log("WARN", `Mesh is not watertight: ${info.open_edges} open edges · it will be voxelized with a 3-axis majority vote`);
      toast("warn", "Shape is not watertight", `${info.open_edges} open edges. The simulation closes small holes by itself; Shape analysis → Mesh in step 1 shows how much they matter, and Repair mesh fixes them.`, "Next step", () => goStep(2));
    }
  }
  if (mode !== "update") {
    const p = activePart();
    log("INFO", `${S.parts.length > 1 ? `Part ${S.active + 1}: using` : "Using"} ${info.name} as ${p.placement === "object" ? "a whole object" : "a periodic unit cell (tiled)"} · change this in step 1`);
    S.target = "replace";
  }
  saveProject();
  refreshEstimate();
  renderAll();
  gateAnnounce(info, mode);
  if (info.triangles <= 2e6 && gateOpen({ shape: info })) analyseShape(info.id);
}

// After a load: the mesh report, then the geometry for the part's current use (each once).
async function analyseShape(id) {
  const sh = S.parts.find((p) => p.shape.id === id)?.shape;
  if (sh && !sh.quality) await analyseMesh(id);
  const p = S.parts.find((q) => q.shape.id === id);
  if (p && !p.shape.geometry?.[geoUse(p)]) await analyseGeometry(id, geoUse(p));
}

async function analyseGeometry(id, use) {
  if (S.geoBusy) return;
  S.geoBusy = { id };
  if (S.step === 1) renderDetails();
  const t0 = performance.now();
  try {
    const g = await post("/api/shape/geometry", { id, placement: use });
    const sh = S.parts.find((p) => p.shape.id === id)?.shape;
    setShapeInfo(id, { geometry: { ...(sh?.geometry || {}), [use]: g } });
    const T = g.tortuosity, t = (r) => (r.percolates ? r.diffusive.toFixed(2) : "no path");
    log("OK", `Shape analysis (${use === "object" ? "whole object" : "periodic cell"}): porosity ${(g.porosity * 100).toFixed(1)} %, walls ${g.wall ? g.wall.mean_mm.toFixed(3) : "—"} mm, pores ${g.pore ? g.pore.mean_mm.toFixed(3) : "—"} mm, tortuosity along y air ${t(T.pore[1])} / solid ${t(T.solid[1])}, genus ${g.genus} · ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  } catch (e) { log("ERR", `Shape analysis failed: ${e.message}`); }
  S.geoBusy = null;
  renderAll();
}

async function ensureMeshes() {
  for (const p of S.parts) {
    const id = p.shape.id;
    if (viewer.cache.has(id)) continue;
    const q = `id=${encodeURIComponent(id)}`;
    const [m, ml, i, il] = await Promise.all([api(`/api/shape/mesh?${q}`), api(`/api/shape/labels?${q}`),
      api(`/api/shape/mesh?${q}&kind=instance`), api(`/api/shape/labels?${q}&kind=instance`)]);
    viewer.addShape(id, m, ml, i, il);
  }
  for (const id of [...viewer.cache.keys()]) if (!S.parts.some((p) => p.shape.id === id)) viewer.dropShape(id);
}

function updateViewer(refit) {
  if (!viewer) return;
  if (!S.parts.length) { viewer.unload(); return; }
  viewer.setScene({
    parts: S.parts.map((p) => ({ id: p.shape.id, cell_mm: p.shape.cell_mm, placement: p.placement, fit: p.fit, cells_thick: p.cells_thick,
      air_before_mm: +p.air_before_mm || 0, colors: p.bodies.map((n) => matColor(n) || "#CBD5E1"), fill: p.fill !== "Air" ? matColor(p.fill) : null })),
    active: S.active, settings: { ...S.settings, gap_mm: gapMM() },
  }, refit);
}

function selectPart(k) {
  S.active = k;
  syncActive();
  saveProject();
  updateViewer(false);
  renderAll();
}

function movePart(k, d) {
  const j = k + d;
  if (j < 0 || j >= S.parts.length) return;
  [S.parts[k], S.parts[j]] = [S.parts[j], S.parts[k]];
  if (S.active === k) S.active = j; else if (S.active === j) S.active = k;
  syncActive();
  settingsChanged();
}

async function removePart(k) {
  const p = S.parts[k];
  if (!p) return;
  S.parts.splice(k, 1);
  if (S.active >= k && S.active > 0) S.active--;
  syncActive();
  post("/api/shape/clear", { id: p.shape.id }).catch(() => {});
  viewer.dropShape(p.shape.id);
  log("INFO", `Removed ${partName(p, k)}`);
  if (!S.parts.length) { S.maxStep = 1; S.step = 1; S.estimate = null; S.target = "new"; }
  settingsChanged();
}

function deleteMaterial(i) {
  const m = S.materials[i];
  if (!m || S.materials.length < 2) return;
  const repl = S.materials.find((x) => x !== m).name;
  S.parts.forEach((p) => { p.bodies = p.bodies.map((b) => (b === m.name ? repl : b)); if (p.fill === m.name) p.fill = "Air"; });
  S.materials.splice(i, 1);
  S.matSel = Math.min(S.matSel, S.materials.length - 1);
  log("INFO", `Deleted material ${m.name}; its bodies now use ${repl}`);
  settingsChanged();
}

function renameMaterial(m, name) {
  if (!name || name === m.name) return renderDetails();
  if (name === "Air" || S.materials.some((x) => x !== m && x.name === name)) {
    toast("warn", "Name in use", `Another material is already called “${name}”.`);
    return renderDetails();
  }
  S.parts.forEach((p) => { p.bodies = p.bodies.map((b) => (b === m.name ? name : b)); if (p.fill === m.name) p.fill = name; });
  m.name = name;
  settingsChanged();
}

async function splitShape() {
  const p = activePart();
  try {
    const info = await post("/api/shape/split", { id: p.shape.id });
    viewer.dropShape(info.id);
    await shapeLoaded(info, false, "update");
    if (info.bodies.length > 1) {
      log("OK", `Split ${info.name} into ${info.bodies.length} bodies · give each a material in step 2`);
      toast("ok", `${info.bodies.length} bodies`, "Assign a material to each body in step 2.", "Materials", () => goStep(2));
    } else {
      toast("warn", "One body only", "The shape is a single connected piece; nothing to split.");
    }
  } catch (e) { log("ERR", e.message); toast("warn", "Could not split", e.message); }
}

async function uploadFile(file) {
  log("INFO", `Reading ${file.name} (${(file.size / 1e6).toFixed(1)} MB)…`);
  try {
    const rep = replaceId();
    const info = await api("/api/shape/upload", { method: "POST", body: await file.arrayBuffer(),
      headers: { "X-Filename": encodeURIComponent(file.name), "X-Units": S.units, ...(rep ? { "X-Replace": rep } : {}) } });
    if (rep) viewer.dropShape(rep);
    S.maxStep = 1;
    await shapeLoaded(info, true, rep ? "replace" : "new");
  } catch (e) { log("ERR", e.message); toast("warn", "Could not load the file", e.message); }
}

async function loadPath(path) {
  if (!path) return;
  S.path = path;
  log("INFO", `Loading ${path}`);
  const rep = replaceId();
  try { S.maxStep = 1; await shapeLoaded(await post("/api/shape/path", { path, units: S.units, replace: rep }), true, rep ? "replace" : "new"); }
  catch (e) { log("ERR", e.message); toast("warn", "Could not load the file", e.message); }
}

// ===================================================================== material library
// Presets come from the server's library: built-in typical values, measured sets (MSU TeSLa
// THz) and the user's own materials (data/materials/user_materials.json), which can be typed
// in, saved from the editor or imported from a measured table (frequency, eps', tan d / eps'').
const fmt4 = (x) => String(+Number(x).toFixed(4));
const libRecord = (name) => (S.defaults.material_library || []).find((m) => m.name === name) || null;

function presetOptions(cur, withCustom) {
  const lib = S.defaults.material_library || [];
  const opt = (n) => `<option value="${esc(n)}" ${n === cur ? "selected" : ""}>${esc(n)}</option>`;
  return (withCustom ? opt("Custom") : "") + (S.defaults.material_categories || []).map((g) => {
    const items = lib.filter((m) => m.category === g);
    return items.length ? `<optgroup label="${esc(g)} (${items.length})">${items.map((m) => opt(m.name)).join("")}</optgroup>` : "";
  }).join("");
}

// eps' (blue, left scale) and tan d (amber, right scale) against frequency
function curveSvg(c) {
  const W = 300, H = 84, P = 4, f = c.f_ghz, n = f.length;
  if (!n || n < 2) return "";
  const x = (v) => P + (v - f[0]) / (f[n - 1] - f[0] || 1) * (W - 2 * P);
  const line = (ys, color) => {
    const lo = Math.min(...ys), hi = Math.max(...ys), span = hi - lo || Math.abs(hi) || 1;
    const pts = ys.map((v, i) => `${x(f[i]).toFixed(1)},${(H - P - (v - lo) / span * (H - 2 * P)).toFixed(1)}`).join(" ");
    return { svg: `<polyline points="${pts}" fill="none" stroke="${color}" stroke-width="1.4"/>`, lo, hi };
  };
  const e = line(c.eps_r, "#2563EB"), t = line(c.tan_d, "#D97706");
  const unit = f[n - 1] >= 1000 ? [1000, "THz"] : [1, "GHz"];
  return `<figure style="margin:0;display:flex;flex-direction:column;gap:3px">
    <svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" role="img" aria-label="Measured ε′ and tan δ against frequency"
      style="background:var(--surface);border:1px solid var(--border);border-radius:6px">${e.svg}${t.svg}</svg>
    <figcaption class="hint" style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap">
      <span style="color:#2563EB">ε′ ${e.lo.toFixed(3)}–${e.hi.toFixed(3)}</span>
      <span>${(f[0] / unit[0]).toFixed(2)}–${(f[n - 1] / unit[0]).toFixed(2)} ${unit[1]}</span>
      <span style="color:#B45309">tan δ ${t.lo.toFixed(4)}–${t.hi.toFixed(4)}</span></figcaption></figure>`;
}

function presetInfo(rec) {
  if (!rec || rec.category === S.defaults.material_categories?.[0] && !rec.note) return "";
  return `<details class="hint" ${rec.curve ? "open" : ""}><summary style="cursor:pointer">${esc(rec.category)} · source and measured data</summary>
    <div style="display:flex;flex-direction:column;gap:6px;margin-top:6px">
      ${rec.basis ? `<span><b>Value used:</b> ${esc(rec.basis)}</span>` : ""}
      ${rec.note ? `<span>${esc(rec.note)}</span>` : ""}
      ${rec.curve ? curveSvg(rec.curve) : ""}
      ${rec.source ? `<span style="word-break:break-word"><b>Source:</b> ${esc(rec.source)}</span>` : ""}</div></details>`;
}

function libraryBox() {
  const lib = S.defaults.material_library || [], cats = S.defaults.material_categories || [];
  const mine = lib.filter((m) => m.user), F = S.libForm, imp = S.libImport;
  const counts = cats.map((g) => `${lib.filter((m) => m.category === g).length} ${g.split(" ")[0].toLowerCase()}`).join(" · ");
  return `<details class="box" id="libBox" ${S.libOpen ? "open" : ""}><summary style="cursor:pointer;display:flex;justify-content:space-between;gap:8px;align-items:center">
      <span class="cap">Material library · add new materials</span><span class="hint">${counts}</span></summary>
    <div class="col" style="gap:8px;margin-top:8px">
      <span class="lab">New material</span>
      <div class="grid2" style="gap:8px">${fieldRow("lName", "Name", F.name, "", `placeholder="e.g. My carbon PLA (NRW)"`)}
        ${fieldRow("lEr", "ε′ (real)", F.er, "", `placeholder="2.7"`)}${fieldRow("lEi", "ε″ (loss)", F.ei, "", `placeholder="0.03"`)}
        ${fieldRow("lTd", "or tan δ", F.td, "", `placeholder="sets ε″ = ε′·tan δ"`)}
        ${fieldRow("lUr", "μ′ (real)", F.ur, "")}${fieldRow("lUi", "μ″ (loss)", F.ui, "")}
        ${fieldRow("lSrc", "Source / notes", F.source, "", `placeholder="e.g. NRW, WR-90, 2026-10"`)}
        <label style="display:flex;align-items:center;gap:6px;font-size:12.5px"><input type="checkbox" id="lMine" ${F.mine ? "checked" : ""}> Measured by me</label>
        <label style="display:flex;align-items:center;gap:6px;font-size:12.5px">Measured on <span class="field" style="max-width:150px"><input type="date" id="lDate" value="${esc(F.date)}" aria-label="Measurement date"></span></label></div>
      ${imp ? `<div class="info">${I.info}<div style="display:flex;flex-direction:column;gap:4px;min-width:0;flex:1"><strong>Imported ${esc(imp.source.replace("imported from ", ""))}</strong>
        <span>${esc(imp.basis)}. The values above are filled in from it; edit them if needed, then add.</span>${curveSvg(imp.curve)}</div></div>` : ""}
      <div style="display:flex;gap:6px;flex-wrap:wrap">
        <button type="button" class="btn btn-pri" id="lAdd" style="height:34px">Add to library</button>
        <button type="button" class="btn btn-sec soft strong" id="lImport" style="height:34px" title="CSV, TXT or XLSX: frequency, ε′ and tan δ or ε″ (optionally μ′, μ″)">Import data file…</button>
        ${imp || F.name ? `<button type="button" class="btn btn-sec soft" id="lClear" style="height:34px">Clear</button>` : ""}
        <a class="btn btn-sec soft" href="/api/materials/export" style="height:34px" title="Your materials as one .json file: back them up or share them with a colleague">Export my materials</a>
        <button type="button" class="btn btn-sec soft" id="lImportLib" style="height:34px" title="Add the materials of a .json library exported from ShapeSpro">Import library (.json)…</button></div>
      <span class="hint">Import a measured table (frequency, ε′, tan δ or ε″, optionally μ′, μ″; Hz, GHz or THz). The value used is the median over the run's band (${S.settings.f_min_ghz}–${S.settings.f_max_ghz} GHz) when the data covers it, otherwise the median of its lowest-frequency points.</span>
      ${mine.length ? `<span class="lab" style="margin-top:4px">My materials (${mine.length})</span>
        <div class="col" style="gap:4px">${mine.map((m) => `<div style="display:flex;gap:6px;align-items:center;font-size:12.5px">
          <span style="flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(m.source || "")}">${esc(m.name)}${m.measured_by_me ? ` <span class="tag" title="Measured by me${m.measured_on ? ` on ${esc(m.measured_on)}` : ""}">measured${m.measured_on ? ` ${esc(m.measured_on)}` : ""}</span>` : m.measured_on ? ` <span class="tag">${esc(m.measured_on)}</span>` : ""}</span>
          <span class="mono hint">ε ${fmt4(m.eps[0])} − j${fmt4(m.eps[1])}${m.mu[0] !== 1 || m.mu[1] ? ` · μ ${fmt4(m.mu[0])} − j${fmt4(m.mu[1])}` : ""}</span>
          <button type="button" class="btn btn-sec soft" data-libuse="${esc(m.name)}" style="height:26px;padding:0 8px">Use</button>
          <button type="button" class="btn-icon" data-libdel="${esc(m.name)}" aria-label="Delete ${esc(m.name)} from the library">${I.x()}</button></div>`).join("")}</div>` : ""}
    </div></details>`;
}

// ---------------------------------------------------------------- dispersive materials
// A material can carry a causal model of eps(f) (femsolver.dispersion: Debye, Cole-Cole, Lorentz,
// Drude, conductivity, or a measured table), fitted here to the library's measured curve, to a
// run's eps_eff, or to pasted data; the fit comes with a Kramers-Kronig check. eps then holds the
// value at the band centre (mesh sizing, estimates); the solver uses the model at every frequency.
const DKINDS = [["auto", "Best causal model (auto)"], ["debye", "Debye, 1 pole"], ["debye2", "Debye, 2 poles"], ["cole_cole", "Cole–Cole"],
  ["lorentz", "Lorentz, 1 pole"], ["drude", "Drude (conductor)"], ["table", "Measured table (interpolated)"]];
function dispersionBox(m) {
  const D = S.disp, model = m.model?.eps, open = model || D.open === m.name;
  const rec = libRecord(presetOf(m)), canLib = !!rec?.curve;
  const runs = S.runs.filter((r) => r.summary?.eps_eff_mid && r.summary.kind !== "floquet");
  if (D.src === "lib" && !canLib) D.src = runs.length ? "run" : "paste";
  const fit = D.res && D.res.name === m.name ? D.res : null;
  const desc = model ? `<div class="info">${I.info}<div style="display:flex;flex-direction:column;gap:3px;min-width:0"><strong>Dispersive: ${esc(m.model.describe || model.type)}</strong>
      <span>ε at the band centre ${epsStr(m.eps[0], m.eps[1])} (mesh sizing, estimates); the solver evaluates the model at every frequency${m.model.kk ? ` · Kramers–Kronig: ${esc(m.model.kk)}` : ""}.</span></div></div>` : "";
  const form = !open ? "" : `<div class="grid2" style="gap:8px">
      ${selectRow("dSrc", "Fit to", [...(canLib ? [["lib", "this preset's measured data"]] : []), ...(runs.length ? [["run", "a run's ε_eff"]] : []), ["paste", "data I paste"]], D.src)}
      ${D.src === "run" ? selectRow("dRun", "Run", runs.map((r) => [r.id, r.label]), D.run || runs[0].id) : ""}
      ${selectRow("dKind", "Model", DKINDS, D.kind)}
      <span class="k">Conductivity σ term</span>${seg("c2", [["1", "Include"], ["0", "Leave out"]], D.sigma ? "1" : "0", "data-dsig")}</div>
    ${D.src === "paste" ? `<label class="lab" for="dText">Frequency (GHz), ε′, ε″ · one point per line</label>
      <textarea id="dText" rows="5" class="mono" style="width:100%;font-size:12px;resize:vertical" placeholder="8.2, 4.10, 1.95&#10;10.3, 3.95, 1.80&#10;12.4, 3.82, 1.66">${esc(D.text)}</textarea>` : ""}
    <div style="display:flex;gap:6px;flex-wrap:wrap"><button type="button" class="btn btn-pri" id="dFit" style="height:30px;padding:0 12px" ${D.busy ? "disabled" : ""}>${D.busy ? "Fitting…" : "Fit model"}</button>
      ${model ? `<button type="button" class="btn btn-sec soft" id="dOff" style="height:30px;padding:0 10px">Make constant again</button>` : ""}</div>
    ${fit ? `<figure id="dispFig"></figure><span class="hint">${esc(fit.describe)} · fit ${(fit.rms_rel * 100).toFixed(2)} % rms${fit.kk ? ` · Kramers–Kronig ${fit.kk.verdict} (${(fit.kk.rms_rel_kk * 100).toFixed(1)} %)` : ""}${fit.extrapolated ? " · the data does not cover the run's band: the model extrapolates there" : ""}. Tried: ${fit.tries.map((t) => `${t.kind}${t.n_poles > 1 ? " ×" + t.n_poles : ""} ${(t.rms_rel * 100).toFixed(1)} %`).join(", ")}.</span>` : ""}`;
  return `<div class="col" style="gap:6px"><span class="lab">Frequency dependence</span>
    ${seg("c2", [["const", "Constant ε"], ["disp", "Dispersive model"]], open ? "disp" : "const", "data-dmode")}${desc}${form}</div>`;
}

function bindDispersion(m) {
  const D = S.disp;
  $$("[data-dmode]").forEach((b) => b.onclick = () => {
    if (b.dataset.dmode === "const") { delete m.model; D.open = null; settingsChanged(); }
    else { D.open = m.name; renderDetails(); }
  });
  onChange("#dSrc", (v) => { D.src = v; renderDetails(); });
  onChange("#dRun", (v) => (D.run = v));
  onChange("#dKind", (v) => (D.kind = v));
  $$("[data-dsig]").forEach((b) => b.onclick = () => { D.sigma = b.dataset.dsig === "1"; renderDetails(); });
  if ($("#dText")) $("#dText").oninput = (e) => (D.text = e.target.value);
  if ($("#dOff")) $("#dOff").onclick = () => { delete m.model; D.open = null; D.res = null; settingsChanged(); };
  if ($("#dFit")) $("#dFit").onclick = () => fitDispersion(m);
  if (D.res && D.res.name === m.name && $("#dispFig")) drawDispersion(D.res);
}

async function fitDispersion(m) {
  const D = S.disp, s = S.settings;
  const kind = D.kind === "debye2" ? "debye" : D.kind, n_poles = D.kind === "debye2" ? 2 : 1;
  const body = { kind, n_poles, sigma: D.sigma, band_ghz: [+s.f_min_ghz, +s.f_max_ghz] };
  if (D.src === "lib") body.material = presetOf(m);
  else if (D.src === "run") body.run_id = D.run || S.runs.find((r) => r.summary?.eps_eff_mid)?.id;
  else {
    const rows = D.text.split(/\n/).map((l) => l.split(/[\s,;\t]+/).map(Number)).filter((r) => r.length >= 3 && r.every(isFinite));
    if (rows.length < 2) return toast("warn", "Need data", "Paste at least two lines: frequency (GHz), ε′, ε″.");
    Object.assign(body, { f_ghz: rows.map((r) => r[0]), eps_r: rows.map((r) => r[1]), eps_i: rows.map((r) => Math.abs(r[2])) });
  }
  D.busy = true; renderDetails();
  try {
    const r = await post("/api/material/fit", body);
    D.res = { ...r, name: m.name };
    m.model = { eps: r.spec, describe: r.describe, kk: r.kk ? `${r.kk.verdict}, ${(r.kk.rms_rel_kk * 100).toFixed(1)} % rms` : null };
    if (r.nominal) m.eps = [r.nominal[0], -Math.abs(r.nominal[1])];
    log("OK", `${m.name}: dispersion model ${r.describe} (fit ${(r.rms_rel * 100).toFixed(2)} % rms${r.kk ? `, Kramers–Kronig ${r.kk.verdict}` : ""})`);
  } catch (e) { toast("warn", "Could not fit a model", e.message); }
  D.busy = false;
  settingsChanged();
}

function drawDispersion(r) {
  const band = r.band_ghz || [S.settings.f_min_ghz, S.settings.f_max_ghz];
  const dl = r.data.f_ghz, overlap = dl[0] <= band[1] && dl[dl.length - 1] >= band[0];
  const lo = overlap ? Math.min(dl[0], band[0]) : band[0], hi = overlap ? Math.max(dl[dl.length - 1], band[1]) : band[1];
  const sel = (x) => x >= lo - 1e-9 && x <= hi + 1e-9;
  const mf = r.model.f_ghz.filter(sel), mr = r.model.eps_r.filter((_, i) => sel(r.model.f_ghz[i])), mi = r.model.eps_i.filter((_, i) => sel(r.model.f_ghz[i]));
  const di = dl.map((x, i) => i).filter((i) => sel(dl[i]));
  const series = [ser(mf, mr, C.teal, 2.2, "", "ε′ model"), ser(mf, mi, C.violet, 2, "", "ε″ model (right)", { axis: 2 })];
  if (di.length) {
    series.push(ser(di.map((i) => dl[i]), di.map((i) => r.data.eps_r[i]), C.teal, 1, "1 3", "ε′ data", { marker: di.length <= 40 }));
    series.push(ser(di.map((i) => dl[i]), di.map((i) => r.data.eps_i[i]), C.violet, 1, "1 3", "ε″ data (right)", { axis: 2, marker: di.length <= 40 }));
    if (r.kk) series.push(ser(di.map((i) => dl[i]), di.map((i) => r.kk.eps_r_kk[i]), C.amber, 1.6, "6 4", "ε′ from Kramers–Kronig"));
  }
  const ys = mr.concat(di.map((i) => r.data.eps_r[i]));
  chartCard($("#dispFig"), { title: "Dispersion model", sub: overlap ? "Model and data" : `Model over the band (data at ${dl[0].toFixed(0)}–${dl[dl.length - 1].toFixed(0)} GHz)`,
    x: freqAxis(mf), plotH: 150, y: Object.assign(niceAxis(Math.min(...ys) * 0.97, Math.max(...ys) * 1.03), { unit: "", tipDec: 3 }),
    y2: niceAxis(0, Math.max(...mi, ...di.map((i) => r.data.eps_i[i]), 0.01) * 1.2, 4, { zeroMin: true }), series, file: "dispersion.png" });
}

function applyLibrary(r) {
  S.defaults.materials = r.materials;
  S.defaults.material_library = r.material_library;
  S.defaults.material_categories = r.material_categories;
}

function useLibraryMaterial(name) {
  let i = S.materials.findIndex((m) => m.name === name);
  if (i < 0) { S.materials.push(mkMaterial(name, name)); i = S.materials.length - 1; }
  S.matSel = i;
}

async function saveToLibrary(rec, addToProject) {
  try {
    const r = await post("/api/materials", { material: rec });
    applyLibrary(r);
    if (addToProject) useLibraryMaterial(r.saved.name);
    log("OK", `Saved “${r.saved.name}” to the material library`);
    toast("ok", "Saved to your library", `${r.saved.name} · ε ${fmt4(r.saved.eps[0])} − j${fmt4(r.saved.eps[1])}`);
    return true;
  } catch (e) { toast("warn", "Could not save the material", e.message); return false; }
}

async function importMaterialFile(file) {
  try {
    const rec = await api("/api/materials/import", { method: "POST", body: await file.arrayBuffer(),
      headers: { "X-Filename": encodeURIComponent(file.name), "X-Band": `${S.settings.f_min_ghz},${S.settings.f_max_ghz}` } });
    if (rec.library) {                                                  // a whole library (.json) from Export my materials
      applyLibrary(rec);
      S.libOpen = true;
      log("OK", `Imported ${rec.added.length} material(s) from ${file.name}${rec.skipped.length ? `; skipped ${rec.skipped.map((x) => `${x[0]} (${x[1]})`).join(", ")}` : ""}`);
      toast(rec.added.length ? "ok" : "warn", `Imported ${rec.added.length} material(s)`, rec.skipped.length ? `Skipped ${rec.skipped.length}: ${rec.skipped.map((x) => x[0]).join(", ")}` : rec.added.join(", "));
      return renderDetails();
    }
    S.libImport = rec;
    S.libOpen = true;
    Object.assign(S.libForm, { name: rec.name, er: fmt4(rec.eps[0]), ei: fmt4(rec.eps[1]), td: "", ur: fmt4(rec.mu[0]), ui: fmt4(rec.mu[1]),
      source: rec.source });
    log("OK", `Read ${file.name}: ${rec.curve.f_ghz.length} points, ε ${fmt4(rec.eps[0])} − j${fmt4(rec.eps[1])} (${rec.basis})`);
  } catch (e) { log("ERR", e.message); toast("warn", "Could not read the data file", e.message); }
  renderDetails();
}

function bindLibrary() {
  const F = S.libForm;
  if ($("#libBox")) $("#libBox").ontoggle = (e) => (S.libOpen = e.target.open);
  [["lName", "name"], ["lEr", "er"], ["lEi", "ei"], ["lTd", "td"], ["lUr", "ur"], ["lUi", "ui"], ["lSrc", "source"]]
    .forEach(([id, k]) => { const el = $("#" + id); if (el) el.oninput = () => (F[k] = el.value); });
  if ($("#lImport")) $("#lImport").onclick = () => $("#matFileIn").click();
  if ($("#lImportLib")) $("#lImportLib").onclick = () => $("#matFileIn").click();
  if ($("#lMine")) $("#lMine").onchange = (e) => (F.mine = e.target.checked);
  if ($("#lDate")) $("#lDate").oninput = (e) => (F.date = e.target.value);
  if ($("#lClear")) $("#lClear").onclick = () => { S.libImport = null; Object.assign(F, { name: "", er: "", ei: "", td: "", ur: "1", ui: "0", source: "" }); renderDetails(); };
  if ($("#lAdd")) $("#lAdd").onclick = async () => {
    const er = num(F.er, NaN), td = num(F.td, NaN);
    const ei = isFinite(td) ? er * Math.abs(td) : Math.abs(num(F.ei, 0));
    if (!F.name.trim() || !(er > 0)) return toast("warn", "Name and ε′ needed", "Give the material a name and a positive ε′.");
    const rec = { name: F.name.trim(), eps: [er, ei], mu: [num(F.ur, 1), Math.abs(num(F.ui, 0))], source: F.source, measured_by_me: F.mine, measured_on: F.date };
    const imp = S.libImport;
    if (imp && imp.name === F.name.trim() || imp && F.source === imp.source) Object.assign(rec, { basis: imp.basis, freq_ghz: imp.freq_ghz, curve: imp.curve });
    if (await saveToLibrary(rec, true)) {
      S.libImport = null;
      Object.assign(F, { name: "", er: "", ei: "", td: "", ur: "1", ui: "0", source: "", mine: false, date: "" });
      settingsChanged();
    }
  };
  $$("[data-libuse]").forEach((b) => b.onclick = () => { useLibraryMaterial(b.dataset.libuse); settingsChanged(); });
  $$("[data-libdel]").forEach((b) => b.onclick = async () => {
    try { applyLibrary(await api("/api/materials/" + encodeURIComponent(b.dataset.libdel), { method: "DELETE" })); log("INFO", `Removed “${b.dataset.libdel}” from the library (projects keep their copy)`); }
    catch (e) { toast("warn", "Could not delete", e.message); }
    renderDetails();
  });
}

// ===================================================================== mesh quality and repair
// Step 1 shows a quality report of the active shape (meshcheck.py on the server): holes,
// non-manifold edges, degenerate triangles, orientation, edge lengths and, most useful, how
// much the defects change the voxelized solid. Repair makes a watertight copy (undo keeps the
// original); the repaired STL can be downloaded.
const VERDICT = { good: ["ok", "Good"], minor: ["warn", "Minor issues"], repair: ["err", "Needs repair"] };
const pctTxt = (x) => (x * 100).toFixed(2) + " %";
// defect count: the analysis (vertices merged, holes and non-manifold edges told apart) once it ran
const defectText = (sh) => (sh.quality ? `${sh.quality.open_edges} open + ${sh.quality.nonmanifold_edges} non-manifold edges`
  : `${sh.open_edges} open edges`);

// Shape analysis (step 1): geometry measured on the voxelized solid the simulation sees
// (shapeanalysis.py: size, porosity, surface, wall and pore sizes, topology, tortuosity of the
// air and solid phases) next to the mesh quality report. A periodic cell is measured with its
// faces wrapped, a whole object in open air, so the result is kept per use.
const SA_TABS = [["overview", "Overview"], ["pores", "Pores"], ["tort", "Tortuosity"], ["mesh", "Mesh"]];
const geoUse = (p = activePart()) => (p?.placement === "object" ? "object" : "periodic");
const geoNow = (sh) => sh.geometry?.[geoUse()];
const fx = (x, d = 3) => (x == null || !isFinite(x) ? "—" : x.toFixed(d));
const mm3 = (x) => (x >= 1000 ? x.toLocaleString("en-US", { maximumFractionDigits: 0 }) : x.toPrecision(4));

function qualityBox(sh) {
  const q = sh.quality, v = q && VERDICT[q.verdict], tab = S.saTab || "overview";
  const head = `<div class="box-h"><h3 class="cap" id="sa-h">Shape analysis</h3>${v ? `<span class="qbadge ${v[0]}" title="Mesh quality">Mesh · ${v[1]}</span>` : ""}</div>`;
  return `<section class="box ${q?.verdict === "repair" ? "warn" : ""}" aria-labelledby="sa-h">${head}
    ${seg("c4", SA_TABS, tab, "data-satab")}${tab === "mesh" ? meshTab(sh) : geoTab(sh, tab)}</section>`;
}

function geoTab(sh, tab) {
  const use = geoUse(), g = sh.geometry?.[use];
  if (S.geoBusy?.id === sh.id) {
    return `<div style="display:flex;gap:8px;align-items:center" aria-busy="true">${I.spin("#BFDBFE", "#2563EB")}
      <span class="hint">Measuring porosity, wall and pore sizes, topology and tortuosity (about 10 s)…</span></div>`;
  }
  if (!g) {
    const other = sh.geometry && Object.keys(sh.geometry)[0];
    return `<span class="hint">Size, porosity, surface area, wall and pore sizes, topology and the tortuosity of the air and solid, measured on the voxelized solid the simulation sees${other ? `. Measured so far as a ${other === "object" ? "whole object" : "periodic cell"}; this part now uses it as a ${use === "object" ? "whole object" : "periodic cell"}` : ""}.</span>
      <button type="button" class="btn btn-sec soft strong" id="saMeasure" style="align-self:flex-start;height:30px;padding:0 10px">Measure shape</button>`;
  }
  const w = g.wall, pr = g.pore, T = g.tortuosity;
  const tau = (ph, ax, k) => { const r = T[ph][ax]; return r.percolates ? fx(r[k], 2) : "no path"; };
  if (tab === "tort") {
    const row = (ax, lab) => `<tr><th scope="row">${lab}</th><td>${tau("pore", ax, "geometric")}</td><td>${tau("pore", ax, "diffusive")}</td>
      <td>${tau("solid", ax, "geometric")}</td><td>${tau("solid", ax, "diffusive")}</td></tr>`;
    const cond = (ph) => T[ph].map((r) => fx(r.conductance, 3)).join(" ");
    return `<table class="satab"><thead><tr><th></th><th colspan="2" scope="colgroup">Air (pores)</th><th colspan="2" scope="colgroup">Solid</th></tr>
        <tr><th scope="col">Axis</th><th scope="col" title="Geometric: shortest path / straight distance">τ<sub>geo</sub></th><th scope="col" title="Diffusive: porosity / relative conductance">τ<sub>diff</sub></th>
        <th scope="col" title="Geometric: shortest path / straight distance">τ<sub>geo</sub></th><th scope="col" title="Diffusive: solid fraction / relative conductance">τ<sub>diff</sub></th></tr></thead>
      <tbody>${row(0, "x")}${row(1, "y · E")}${row(2, "z · wave")}</tbody></table>
      <dl class="dl"><dt title="Conductance of the phase across the box over that of a full block (x · y · z)">σ<sub>eff</sub>/σ<sub>0</sub> air · x y z</dt><dd class="mono">${cond("pore")}</dd>
        <dt title="For a conductive filament (e.g. carbon PLA): sigma_eff / sigma_solid along x · y · z">σ<sub>eff</sub>/σ<sub>0</sub> solid · x y z</dt><dd class="mono">${cond("solid")}</dd></dl>
      <span class="hint">τ<sub>geo</sub>: mean shortest path through the phase from one face of the ${use === "object" ? "object's box" : "cell"} to the opposite one, over the straight distance (1 = straight channels). τ<sub>diff</sub> = volume fraction / relative conductance, from a conduction solve in the phase: how much the path shape slows diffusion or current. σ<sub>eff</sub>/σ<sub>0</sub>: conductance of the phase over a full block's; for the solid along E (y), the share of the filament's conductivity the lattice keeps. Computed on ${g.path_voxels.join(" × ")} voxels of ${g.path_voxel_um.toFixed(0)} µm.</span>`;
  }
  if (tab === "pores") {
    return `<dl class="dl">
        <dt>Wall thickness (mean ± sd)</dt><dd class="mono">${w ? `${fx(w.mean_mm)} ± ${fx(w.std_mm)} mm` : "—"}</dd>
        <dt title="5th percentile of the solid volume, and the largest">Thinnest 5 % · thickest</dt><dd class="mono">${w ? `${fx(w.p5_mm)} · ${fx(w.max_mm)} mm` : "—"}</dd>
        <dt>Pore size (mean ± sd)</dt><dd class="mono">${pr ? `${fx(pr.mean_mm)} ± ${fx(pr.std_mm)} mm` : "—"}</dd>
        <dt>Largest pore</dt><dd class="mono">${pr ? `${fx(pr.max_mm)} mm` : "—"}</dd>
        <dt title="4 × porosity / surface area per volume">Hydraulic pore diameter</dt><dd class="mono">${g.hydraulic_diameter_mm != null ? `${fx(g.hydraulic_diameter_mm)} mm` : "—"}</dd>
        <dt>Porosity · open · closed</dt><dd class="mono">${(g.porosity * 100).toFixed(1)} · ${(g.open_porosity * 100).toFixed(1)} · ${(g.closed_porosity * 100).toFixed(2)} %</dd>
        <dt>Closed pores</dt><dd class="mono ${g.closed_pores ? "warn-t" : ""}">${g.closed_pores}</dd>
        <dt>Solid pieces</dt><dd class="mono ${g.solid_bodies > 1 ? "warn-t" : ""}">${g.solid_bodies}${g.solid_bodies > 1 ? ` · largest ${(g.largest_body_fraction * 100).toFixed(1)} %` : ""}</dd>
        <dt title="Euler number of the solid; separate solid-air surfaces; their total genus (handles)">Euler χ · surfaces · genus</dt><dd class="mono">${g.euler} · ${g.interfaces} · ${g.genus}</dd>
        <dt title="Area-weighted mean of the squared normal components of the solid-air surface (1/3 each when isotropic)">Surface orientation ⟨n²⟩ x · y · z</dt><dd class="mono">${g.fabric.map((v) => v.toFixed(3)).join(" · ")}</dd>
        <dt title="Largest over smallest of the three">Anisotropy</dt><dd class="mono">${g.anisotropy.toFixed(2)}</dd></dl>
      <span class="hint">Wall and pore size: local thickness, the diameter of the largest sphere that fits in the solid or air around each point, averaged over the volume. ${use === "periodic" ? "Genus per cell with the faces wrapped (a sheet TPMS has two surfaces)." : "Pores that reach the outside count as open."}</span>`;
  }
  const c = calc(), elem = c.elem, thin = w?.p5_mm, k = thin && elem ? thin / elem : null, vox = thin ? thin / (g.voxel_um / 1000) : null;
  const ay = T.pore[1], sy = T.solid[1];
  return `<dl class="dl">
      <dt>${use === "object" ? "Size" : "Cell"} (x × y × z)</dt><dd class="mono">${g.size_mm.map((v) => v.toFixed(3)).join(" × ")} mm</dd>
      <dt>Volume · solid / box</dt><dd class="mono">${mm3(g.solid_mm3)} / ${mm3(g.box_mm3)} mm³</dd>
      <dt>Porosity</dt><dd class="mono">${(g.porosity * 100).toFixed(2)} %${g.closed_porosity > 1e-4 ? ` · ${(g.closed_porosity * 100).toFixed(2)} % closed` : ""}</dd>
      <dt title="${use === "periodic" ? "Solid-air surface; the cut faces on the cell boundary are left out" : "Whole surface"}">Surface area</dt><dd class="mono">${g.interface_mm2.toFixed(1)} mm²</dd>
      <dt title="Surface area per box volume; times the cell size L (dimensionless)">Specific surface S<sub>v</sub> · S<sub>v</sub>L</dt><dd class="mono">${fx(g.S_v_per_mm)} mm⁻¹ · ${fx(g.S_v_L, 2)}</dd>
      <dt>Wall thickness</dt><dd class="mono">${w ? `${fx(w.mean_mm)} mm` : "—"}</dd>
      <dt>Pore size</dt><dd class="mono">${pr ? `${fx(pr.mean_mm)} mm` : "—"}</dd>
      <dt title="Diffusive tortuosity along E (y); geometric in the Tortuosity tab">Tortuosity along E · air / solid</dt><dd class="mono">${ay.percolates ? fx(ay.diffusive, 2) : "no path"} / ${sy.percolates ? fx(sy.diffusive, 2) : "no path"}</dd>
      <dt>Topology</dt><dd class="mono">${g.solid_bodies} piece${g.solid_bodies > 1 ? "s" : ""} · genus ${g.genus}</dd></dl>
    ${k == null ? "" : S.settings.averaging === "conforming"
      ? `<div class="strip"><span>Thinnest walls</span><span class="mono">${fx(thin)} mm · meshed exactly (conforming)</span></div>`
      : `<div class="strip"><span>Thinnest walls vs elements</span><span class="mono ${k < 1.5 ? "warn-t" : ""}">${fx(thin)} mm ≈ ${k.toFixed(1)} × ${elem.toFixed(3)} mm</span></div>`}
    <span class="hint">Measured on ${g.voxels.join(" × ")} voxels of ${g.voxel_um.toFixed(0)} µm${vox != null && vox < 3 ? `: the thinnest walls are only ${vox.toFixed(1)} voxels thick, so wall size and tortuosity are approximate` : ""}. ${use === "object" ? "As a whole object: porosity is relative to its bounding box." : "As a periodic unit cell (faces wrapped)."}</span>`;
}

function meshTab(sh) {
  const q = sh.quality, busy = S.meshBusy?.id === sh.id, v = q && VERDICT[q.verdict];
  if (busy) {
    return `<div style="display:flex;gap:8px;align-items:center" aria-busy="true">${I.spin("#BFDBFE", "#2563EB")}
      <span class="hint">${esc(S.meshBusy.msg)}</span></div>`;
  }
  if (!q) {
    return `<span class="hint">Checks holes, non-manifold edges, zero-area and duplicate triangles, orientation and edge lengths, and how much the defects change the solid the simulation sees.</span>
      <button type="button" class="btn btn-sec soft strong" id="mqAnalyse" style="align-self:flex-start;height:30px;padding:0 10px">Analyse mesh</button>`;
  }
  const bad = (n) => (n ? "warn-t" : "ok-t");
  const orient = q.inside_out ? "inside out" : q.winding_consistent === false ? "some triangles flipped" : "consistent";
  const effect = q.verdict === "good" ? "Watertight and clean."
    : q.verdict === "minor" ? `Small defects${q.defects_on_box_faces != null ? ` (${Math.round(q.defects_on_box_faces * 100)} % on the cut faces of the box)` : ""}. The solid the simulation sees differs by ${(q.fraction_gap * 100).toFixed(2)} % of the volume: no real effect; repair is optional.`
    : `The defects change the solid the simulation sees by ${(q.fraction_gap * 100).toFixed(2)} % of the volume${q.open_edges + q.nonmanifold_edges ? "" : " (orientation)"}: repair the mesh before simulating.`;
  const r = sh.repair;
  const repaired = r ? `<div class="info">${I.info}<div style="display:flex;flex-direction:column;gap:4px;min-width:0"><strong>Repaired (${esc(r.method)})</strong>
      <span>${r.steps.map(esc).join("; ")}.</span>
      <span class="mono">Solid fraction ${pctTxt(r.before.fraction_triangles)} → ${pctTxt(r.after.fraction_triangles)} · triangles ${r.before.triangles.toLocaleString("en-US")} → ${r.after.triangles.toLocaleString("en-US")}</span></div></div>` : "";
  return `<dl class="dl"><dt>Triangles · vertices</dt><dd class="mono">${q.triangles.toLocaleString("en-US")} · ${q.vertices.toLocaleString("en-US")}</dd>
      <dt title="Connected pieces of the triangle surface (a sheet TPMS cell has two)">Surface shells</dt><dd class="mono">${q.bodies}</dd>
      <dt>Open edges (holes)</dt><dd class="mono ${bad(q.open_edges)}">${q.open_edges}</dd>
      <dt title="Edges shared by three or more triangles">Non-manifold edges</dt><dd class="mono ${bad(q.nonmanifold_edges)}">${q.nonmanifold_edges}</dd>
      <dt>Zero-area triangles</dt><dd class="mono ${bad(q.degenerate)}">${q.degenerate}</dd>
      <dt>Duplicate triangles</dt><dd class="mono ${bad(q.duplicate)}">${q.duplicate}</dd>
      <dt>Orientation</dt><dd class="${orient === "consistent" ? "ok-t" : "warn-t"}">${orient}</dd>
      <dt>Edge length (min · median · max)</dt><dd class="mono">${q.edge_um.map((x) => x.toFixed(x < 10 ? 1 : 0)).join(" · ")} µm</dd>
      <dt title="Triangles with an angle below 5 degrees">Sliver triangles</dt><dd class="mono">${q.slivers_pct.toFixed(1)} %</dd>
      <dt title="Signed volume of the triangles / what the voxelizer (3-axis vote) reads">Solid fraction (mesh · voxels)</dt><dd class="mono">${pctTxt(q.fraction_triangles)} · ${pctTxt(q.fraction_voxels)}</dd></dl>
    <span class="hint">${esc(effect)}</span>${repaired}
    <div style="display:flex;gap:6px;flex-wrap:wrap">
      ${q.verdict !== "good" ? `<button type="button" class="btn btn-pri" id="mqRepair" style="height:30px;padding:0 12px">Repair mesh</button>` : ""}
      ${sh.repaired ? `<button type="button" class="btn btn-sec soft" id="mqUndo" style="height:30px;padding:0 10px">${undoText(sh)}</button>` : ""}
      <a class="btn btn-sec soft" href="/api/shape/stl?id=${encodeURIComponent(sh.id)}" download style="height:30px;padding:0 10px;display:inline-flex;align-items:center;text-decoration:none">Download STL</a></div>`;
}

function setShapeInfo(id, patch) {
  S.parts.forEach((p) => { if (p.shape.id === id) Object.assign(p.shape, patch); });
  syncActive();
}

async function analyseMesh(id) {
  if (S.meshBusy) return;
  S.meshBusy = { id, msg: "Analysing the mesh…" };
  if (S.step === 1) renderDetails();
  try {
    const q = await post("/api/shape/analyse", { id });
    setShapeInfo(id, { quality: q });
    const v = VERDICT[q.verdict][1];
    log(q.verdict === "good" ? "OK" : "WARN", `Mesh quality: ${v}${q.issues.length ? " · " + q.issues.join(", ") : ""}`);
  } catch (e) { log("ERR", `Mesh analysis failed: ${e.message}`); }
  S.meshBusy = null;
  renderAll();
}

async function repairMesh() {
  const sh = S.shape;
  if (!sh || S.meshBusy) return;
  S.meshBusy = { id: sh.id, msg: `Repairing ${sh.triangles.toLocaleString("en-US")} triangles (clean-up, then a rebuild if still open)…` };
  renderDetails();
  try {
    const r = await post("/api/shape/repair", { id: sh.id });
    S.meshBusy = null;
    viewer.dropShape(sh.id);
    await shapeLoaded(r.shape, false, "update");
    const a = r.report.after;
    log("OK", `Repaired ${sh.name} (${r.report.method}): ${a.watertight ? "watertight" : `${a.open_edges} open edges left`}, solid fraction ${pctTxt(r.report.before.fraction_triangles)} → ${pctTxt(a.fraction_triangles)}, saved as uploads/${r.shape.name}`);
    toast("ok", "Mesh repaired", `${r.shape.name} · ${a.watertight ? "watertight" : "improved"} · ${a.triangles.toLocaleString("en-US")} triangles`);
  } catch (e) {
    S.meshBusy = null;
    log("ERR", `Repair failed: ${e.message}`);
    toast("warn", "Could not repair the mesh", e.message);
    renderDetails();
  }
}

async function undoRepair() {
  const sh = S.shape;
  if (!sh?.repaired) return;
  try {
    const info = await post("/api/shape/unrepair", { id: sh.id });
    viewer.dropShape(sh.id);
    await shapeLoaded(info, false, "update");
    log("INFO", `${sh.simplify ? "Simplification" : "Repair"} undone: back to ${info.name}`);
  } catch (e) { toast("warn", "Could not undo", e.message); }
}
const undoText = (sh) => (sh.simplify ? "Undo simplify" : "Undo repair");

// Simplify (step 1): fewer triangles by quadric edge collapse (simplify.py). Loading, the check, the analysis and the
// 3-D view get faster; the simulation mesh is set in step 4, so the run cost hardly changes.
S.simpKeep = 0.25;
function simplifyBlock(sh, busy) {
  const n = sh.triangles, r = sh.simplify;
  if (n < 20000 && !r) return "";
  const opts = [[0.5, "½"], [0.25, "¼"], [0.1, "1⁄10"]].filter(([k]) => k * n >= 1000);
  const big = n > 300000;
  const pctS = (x) => (x == null ? "—" : `${x >= 0 ? "+" : "−"}${Math.abs(x).toFixed(2)} %`);
  const done = r ? `<span class="mono" style="font-size:12px">${gateNum(r.before)} → ${gateNum(r.after)} triangles · volume ${pctS(r.volume_change_pct)} · area ${pctS(r.area_change_pct)} · cell ${r.box_change_um < 0.05 ? "unchanged" : `±${r.box_change_um.toFixed(2)} µm`} · ${r.seconds} s</span>` : "";
  return `<div class="gsimp"><div class="gsh"><b>Simplify shape</b><span class="mono">${gateNum(n)} triangles</span></div>
    ${done}
    <span class="hint">${big ? "A large mesh. " : ""}Fewer triangles make loading, this check, the shape analysis and the 3-D view faster. The simulation builds its own mesh (step 4, “Fit to this PC”), so its cost hardly changes. The surface keeps its shape and volume, and the cell box stays exact. The result is checked again here.</span>
    ${opts.length ? `<div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap"><span class="k" style="font-size:12px">Keep</span>
      ${seg("c" + opts.length, opts.map(([k, l]) => [String(k), l]), String(S.simpKeep), "data-simp")}</div>
      <div style="display:flex;gap:8px;align-items:center;justify-content:space-between"><span class="mono" style="font-size:12px">→ about ${gateNum(Math.round(S.simpKeep * n))} triangles</span>
      <button type="button" class="btn btn-sec strong" id="gcSimplify" style="height:30px;padding:0 12px" ${busy ? "disabled" : ""}>Simplify</button></div>` : ""}</div>`;
}

async function simplifyShape() {
  const sh = S.shape;
  if (!sh || S.gateBusy) return;
  const keep = S.simpKeep;
  S.gateBusy = { id: sh.id, msg: `Simplifying ${gateNum(sh.triangles)} triangles to about ${gateNum(Math.round(keep * sh.triangles))}, then checking the result…` };
  renderDetails();
  try {
    const r = await post("/api/shape/simplify", { id: sh.id, keep });
    S.gateBusy = null;
    viewer.dropShape(sh.id);
    await shapeLoaded(r.shape, false, "update");
    const m = r.report;
    log("OK", `Simplified ${sh.name}: ${gateNum(m.before)} → ${gateNum(m.after)} triangles in ${m.seconds} s, volume ${m.volume_change_pct?.toFixed(3)} %, saved as uploads/${r.shape.name}`);
    toast("ok", "Shape simplified", `${gateNum(m.before)} → ${gateNum(m.after)} triangles · geometry check ${r.shape.precheck ? gateLine(r.shape.precheck).split(" · ")[0] : "done"}`);
  } catch (e) {
    S.gateBusy = null;
    log("ERR", `Simplify failed: ${e.message}`);
    toast("warn", "Could not simplify the shape", e.message);
    renderDetails();
  }
}

// ===================================================================== geometry check (the gate)
// First stage of every study: the shape is screened (precheck.py, the TPMS Geometry Lab's checks: facet and
// vertex hygiene, open / non-manifold edges and vertices, winding, shells, slivers, self-intersections) before
// materials, waveguide, mesh and solver open. The result is diagnostic: nothing is changed in the mesh.
const GATE = { pass: ["ok", "Passed"], review: ["warn", "Needs review"], blocked: ["err", "Blocked"] };
const gateBadge = (pc) => (pc.accepted && pc.how === "user" ? ["warn", "Accepted with findings"] : GATE[pc.gate] || GATE.review);
const gateOf = (id) => S.parts.find((p) => p.shape.id === id)?.shape;
const gateNum = (n) => Number(n).toLocaleString("en-US");
S.gc = { weld: "", small: "", sliver: "" };

function gateBox(sh) {
  const pc = sh.precheck;
  if (!pc) return "";
  const [cls, label] = gateBadge(pc), busy = S.gateBusy?.id === sh.id, st = pc.stats || {};
  const rows = pc.findings.map((f) => `<div class="gf ${f.severity}"><span class="gd" aria-hidden="true"></span><div class="gt">
      <div class="gh"><b>${esc(f.title)}</b><span class="mono">${gateNum(f.count)}</span></div>
      <small>${esc(f.details)}${f.facet_ids.length ? ` Facets (1-based): ${f.facet_ids.slice(0, 8).join(", ")}${f.count > 8 ? " …" : ""}.` : ""}</small></div></div>`).join("");
  const sc = pc.screen;
  const screen = sc ? `<div class="gscreen ${sc.pairs_total ? "bad" : ""}"><span>Intersection screen · ${esc(sc.state)}</span>
      <span class="mono">${sc.pairs_total ? `${gateNum(sc.pairs_total)} pair(s) cross or touch` : sc.state === "Complete" ? "no candidates" : "incomplete"} · ${gateNum(sc.examined)} examined${sc.seconds != null ? ` · ${sc.seconds} s` : ""}</span></div>
      ${sc.state !== "Complete" ? `<span class="hint">${esc(sc.reason)}</span>` : ""}`
    : `<div class="gscreen"><span>Intersection screen · not run</span><button type="button" class="btn btn-sec soft" id="gcScreen" style="height:26px;padding:0 10px" ${busy ? "disabled" : ""}>Run screen</button></div>`;
  const id = encodeURIComponent(sh.id);
  const link = (fmt, text) => `<a class="btn btn-sec soft" href="/api/shape/precheck/report?id=${id}&format=${fmt}" download style="height:32px;padding:0 10px;display:inline-flex;align-items:center;text-decoration:none">${text}</a>`;
  const actions = busy ? `<div style="display:flex;gap:8px;align-items:center" aria-busy="true">${I.spin("#BFDBFE", "#2563EB")}<span class="hint">${esc(S.gateBusy.msg)}</span></div>`
    : `<div class="gbtns">
        ${pc.accepted ? `<button type="button" class="btn btn-pri" id="gcNext" style="height:32px">Next: materials ${I.next}</button>`
          : pc.gate === "blocked" ? ""
          : `<button type="button" class="btn btn-pri" id="gcRepair" style="height:32px">Repair mesh</button>
             <button type="button" class="btn btn-sec" id="gcAccept" style="height:32px" title="${unitsOnly(pc) ? "The file has no unit; its size was inferred. Confirm it to continue." : "The study voxelizes the surface; continue if the findings do not matter for this sample"}">${unitsOnly(pc) ? "Confirm size" : "Continue anyway"}</button>`}
        ${sh.repaired ? `<button type="button" class="btn btn-sec soft" id="mqUndo" style="height:32px;padding:0 10px">${undoText(sh)}</button>` : ""}
        <button type="button" class="btn btn-sec soft" id="gcRecheck" style="height:32px;padding:0 10px">Check again</button>
        ${link("txt", "Report")}${link("json", "JSON")}</div>`;
  const sett = pc.settings || {};
  return `<section class="box gate ${pc.accepted ? "" : pc.gate === "blocked" ? "err" : "warn"}" aria-labelledby="gc-h">
    <div class="box-h"><h3 class="cap" id="gc-h">Geometry check · first stage</h3><span class="qbadge ${cls}" title="${esc(pc.reason)}">${label}</span></div>
    <span class="hint">${pc.accepted ? "This shape passed the check; the study steps are open."
      : "Every shape is screened here before materials, waveguide, mesh and solver open. Nothing in the mesh is changed."}</span>
    <dl class="dl"><dt>Facets used / in file</dt><dd class="mono">${gateNum(st.retained_facets ?? 0)} / ${gateNum(sh.triangles)}</dd>
      <dt>Vertices · edges</dt><dd class="mono">${gateNum(st.exact_vertices ?? 0)} · ${gateNum(st.unique_edges ?? 0)}</dd>
      <dt title="Edge-connected pieces of the surface">Shells</dt><dd class="mono">${pc.shells ?? "—"}</dd>
      <dt>Surface area</dt><dd class="mono">${st.surface_area_mm2 != null ? gateNum(Math.round(st.surface_area_mm2 * 100) / 100) + " mm²" : "—"}</dd></dl>
    ${rows ? `<div class="gfl" role="list">${rows}</div>` : `<div class="gfl"><div class="gf ok"><span class="gd" aria-hidden="true"></span><div class="gt"><div class="gh"><b>No defects found</b></div></div></div></div>`}
    ${pc.messages.length ? `<ul class="gmsg">${pc.messages.map((m) => `<li>${esc(m)}</li>`).join("")}</ul>` : ""}
    ${screen}
    ${simplifyBlock(sh, busy)}
    <details class="gset"><summary>Thresholds</summary>
      <div class="grid2" style="gap:8px 10px;margin-top:8px">${fieldRow("gcWeld", "Weld tolerance", S.gc.weld || (sett.weld_auto ? "" : sett.weld_mm), "mm", `placeholder="auto · ${Number(sett.weld_mm || 0).toPrecision(2)}"`)}
        ${fieldRow("gcSmall", "Small edge", S.gc.small || sett.small_edge_mm || "", "mm", `placeholder="0.01"`)}
        ${fieldRow("gcSliver", "Sliver quality q", S.gc.sliver || sett.sliver_q || "", "", `placeholder="0.05"`)}</div>
      <span class="hint">Vertices closer than the weld tolerance count as one (blank = automatic, a millionth of the shape's size: float rounding; 0 = exact matching). A seam that closes with a few micrometres was a rounding gap. Press “Check again” to apply.</span></details>
    ${actions}</section>`;
}

function bindGate() {
  const on = (sel, fn) => { const el = $(sel); if (el) el.onclick = fn; };
  on("#gcRepair", repairMesh);
  on("#gcAccept", () => gateAction("accept"));
  on("#gcScreen", () => gateAction("screen"));
  on("#gcNext", () => goStep(2));
  on("#gcSimplify", simplifyShape);
  $$("[data-simp]").forEach((b) => b.onclick = () => { S.simpKeep = +b.dataset.simp; renderDetails(); });
  on("#gcRecheck", () => gateAction("", { weld_mm: $("#gcWeld")?.value, small_edge_mm: $("#gcSmall")?.value, sliver: $("#gcSliver")?.value }));
  onChange("#gcWeld", (v) => (S.gc.weld = v));
  onChange("#gcSmall", (v) => (S.gc.small = v));
  onChange("#gcSliver", (v) => (S.gc.sliver = v));
}

const gateLine = (pc) => (pc.gate === "pass" ? `passed · ${gateNum(pc.stats?.retained_facets ?? 0)} facets, ${pc.shells} shell${pc.shells === 1 ? "" : "s"}`
  : `${pc.gate === "blocked" ? "blocked" : "needs review"} · ${pc.reason}`);

async function gateAction(kind, extra = {}) {
  const sh = S.shape;
  if (!sh || S.gateBusy) return;
  const msg = { accept: "Opening the gate…", screen: "Screening the triangles for intersections (up to 15 s)…" }[kind] || "Checking the geometry…";
  S.gateBusy = { id: sh.id, msg };
  if (S.step === 1) renderDetails();
  try {
    const info = await post(`/api/shape/precheck${kind ? "/" + kind : ""}`, { id: sh.id, ...extra });
    const was = sh.precheck;
    setShapeInfo(sh.id, { precheck: info.precheck });
    const pc = info.precheck;
    log(pc.gate === "pass" ? "OK" : pc.gate === "blocked" ? "ERR" : "WARN", `Geometry check${kind === "accept" ? " (accepted by you)" : ""}: ${gateLine(pc)}`);
    if (kind === "accept") toast("ok", was && unitsOnly(was) ? "Size confirmed" : "Findings accepted", was && unitsOnly(was) ? "The study steps are open." : "The study steps are open. The surface is used as it is.", "Next step", () => goStep(2));
    else if (kind === "screen" && was?.accepted && !pc.accepted) toast("warn", "Geometry check reopened", "The intersection screen found triangles that cross or touch.");
    else if (pc.accepted && !was?.accepted) toast("ok", "Geometry check passed", sh.name, "Next step", () => goStep(2));
    S.gateBusy = null;
    renderAll();
    if (pc.accepted && !was?.accepted && sh.triangles <= 2e6) analyseShape(sh.id);
  } catch (e) {
    S.gateBusy = null;
    log("ERR", `Geometry check failed: ${e.message}`);
    toast("warn", "Geometry check failed", e.message);
    renderAll();
  }
}

// After a load: log the result; a shape that did not pass gets a dialog (clean ones go straight on).
function gateAnnounce(info, mode) {
  const pc = info.precheck;
  if (!pc) return;
  log(pc.gate === "pass" ? "OK" : pc.gate === "blocked" ? "ERR" : "WARN", `Geometry check: ${gateLine(pc)}`);
  if (pc.accepted && mode !== "update" && pc.gate === "pass") toast("ok", "Geometry check passed", `${info.name} is clean. Next: choose the materials.`, "Next step", () => goStep(2));
  if (!pc.accepted && mode !== "update") gateDialog(info.id);
}

// the only finding holding the gate is an inferred file unit: the action is to confirm the size
const unitsOnly = (pc) => pc.findings.some((f) => f.key === "unitsInferred") && !pc.findings.some((f) => f.key !== "unitsInferred" && f.severity === "defect" && f.count);

function gateDialog(id) {
  const sh = gateOf(id), pc = sh?.precheck;
  if (!pc || pc.accepted) return;
  const blocked = pc.gate === "blocked";
  const list = pc.findings.filter((f) => f.severity !== "info").slice(0, 5).map((f) => `<li><b>${esc(f.title)}</b> · ${gateNum(f.count)}</li>`).join("");
  $("#dialogHost").innerHTML = `<div class="scrim" id="scrim"><div class="dialog confirm" role="alertdialog" aria-modal="true" aria-labelledby="gd-t" aria-describedby="gd-d">
    <div class="bd"><span class="ic" aria-hidden="true">${blocked ? I.warn() : I.info}</span><div><h2 id="gd-t">Geometry check · ${blocked ? "blocked" : "needs review"}</h2>
      <p id="gd-d"><b>${esc(sh.name)}</b> did not pass the first check, so the study steps stay locked until you decide. ${esc(pc.messages.slice(0, 2).join(" "))}</p>
      ${list ? `<ul class="gd-list">${list}</ul>` : ""}</div></div>
    <div class="foot"><button type="button" class="btn btn-sec" id="gdReview">Review in step 1</button>
      ${blocked ? "" : `${unitsOnly(pc) ? "" : `<button type="button" class="btn btn-sec" id="gdRepair">Repair mesh</button>`}<button type="button" class="btn btn-pri" id="gdGo">${unitsOnly(pc) ? "Confirm size" : "Continue anyway"}</button>`}</div></div></div>`;
  $("#gdReview").onclick = () => { closeDialog(); goStep(1); };
  if (!blocked) {
    if ($("#gdRepair")) $("#gdRepair").onclick = () => { closeDialog(); repairMesh(); };
    $("#gdGo").onclick = () => { closeDialog(); gateAction("accept"); };
  }
  $("#scrim").onclick = (e) => { if (e.target.id === "scrim") closeDialog(); };
  $("#gdReview").focus();
}

// ===================================================================== Floquet results
// Results of a unit-cell (Floquet) run: the waveguide model "infinite array, one unit cell", and plane-wave runs
// saved before that excitation was removed (they still open).
const ANGLE_COLORS = [C.teal, C.blue, C.violet, C.amber, C.pink, C.green, C.grey, C.sky, C.amber2, C.y2, "#0EA5E9", "#65A30D"];


// Refresh button: a hard reload of the whole interface. The project and settings are saved first (the
// server keeps the project, the browser the settings); every file is fetched again (the server sends them
// no-store, the page URL gets a fresh mark) and the page re-reads the server state, re-attaching to a
// simulation that is still running. Comes back on the same tab and step.
async function hardRefresh() {
  const b = $("#btnRefresh");
  b.disabled = true;
  b.querySelector("svg").classList.add("spin");
  saveSettings();
  clearTimeout(projTimer);
  try { if (S.parts.length) await post("/api/project", projectPayload()); } catch { /* reload anyway */ }
  try { if ("caches" in window) for (const k of await caches.keys()) await caches.delete(k); } catch { /* none */ }
  const u = new URL(location.href);
  u.searchParams.set("tab", S.tab);
  u.searchParams.set("step", S.step);
  u.searchParams.set("r", Date.now());
  location.replace(u.toString());
}

// The saved-run picker at the top of Results (the run list of step 7, for the wide page).
function runBar(r) {
  return `<div class="runbar" role="group" aria-label="Saved runs"><span class="lab">Saved run</span>
    <div class="field sel"><select id="rbSel" aria-label="Saved run">${S.runs.map((x) => `<option value="${esc(x.id)}" ${x.id === r.id ? "selected" : ""}>${esc(x.label)} · ${x.created.replace("T", " ").slice(0, 16)}</option>`).join("")}</select></div>
    <span class="lab" style="margin-left:6px" title="TE: E parallel to the surface (s). TM: H parallel to the surface (p). Applies to every chart with a polarization: plane-wave results, Smith chart, RCS, 3-D views.">Polarization</span>
    <div class="chips" role="group" aria-label="Polarization shown in the results">${["Both", "TE", "TM"].map((p) =>
      `<button type="button" data-rbpol="${p}" aria-pressed="${(S.flPol || "Both") === p}" class="${(S.flPol || "Both") === p ? "on" : ""}">${p}</button>`).join("")}</div>
    <span class="hint" style="margin-left:auto">${S.runs.length} run(s)</span>
    <button type="button" class="btn btn-sec" id="rbCmp" title="Overlay 2–6 runs on the same charts">Compare runs…</button>
    <button type="button" class="btn btn-sec" id="rbJoin" title="Stitch runs of different frequency ranges into one curve">Join runs…</button>
    <button type="button" class="btn btn-danger" id="rbDel">Delete</button></div>`;
}
// notes and tags of a run (shapespro/runnotes.py): shown under the title, searchable in the run list and Compare
function notesBox(r) {
  const has = r.note || (r.tags || []).length;
  return `<details class="notes"><summary>${(r.tags || []).map((t) => `<span class="tag">${esc(t)}</span>`).join("")}
      <span class="hint">${has ? esc((r.note || "").split("\n")[0].slice(0, 140)) || "Notes" : "Add notes and tags to this run…"}</span></summary>
    <div class="notes-body"><label class="bt-f wide"><span class="cap">Tags (comma separated)</span><span class="field"><input id="nTags" value="${esc((r.tags || []).join(", "))}" placeholder="e.g. paper-1, X band, reference"></span></label>
      <label class="bt-f wide"><span class="cap">Notes</span><textarea id="nText" rows="3" placeholder="What changed, what to check, where the sample is…">${esc(r.note || "")}</textarea></label>
      <div><button type="button" class="btn btn-sec" id="nSave">Save notes</button></div></div></details>`;
}
function bindNotes(r) {
  if (!$("#nSave") || !r) return;
  $("#nSave").onclick = async () => {
    try {
      const out = await post(`/api/runs/${encodeURIComponent(r.id)}/note`, { note: $("#nText").value, tags: $("#nTags").value.split(",") });
      Object.assign(r, out);
      log("INFO", `Notes saved for ${r.label}`);
      toast("ok", "Notes saved", (out.tags || []).length ? `Tags: ${out.tags.join(", ")}` : "");
      renderAll();
    } catch (e) { toast("warn", "Could not save the notes", e.message); }
  };
}

// every chart of the results page as a PNG in the run folder (figures\), the same image as its own download button
async function saveFigures(r, quiet) {
  const host = $("#results"), figs = host ? figuresIn(host) : [];
  if (!figs.length) return quiet ? null : toast("warn", "No figures", "Open the run's results first.");
  const used = new Set();
  let ok = 0, bad = 0;
  for (const f of figs) {
    let name = (f.file || "figure.png").replace(/[^A-Za-z0-9._-]+/g, "_");
    if (!name.toLowerCase().endsWith(".png")) name += ".png";
    if (!name.startsWith(r.id)) name = `${r.id.slice(0, 15)}_${name}`;      // a few charts are named without the run
    for (let k = 2; used.has(name); k++) name = name.replace(/(_\d+)?\.png$/i, `_${k}.png`);
    used.add(name);
    try {
      const blob = await f.png();
      await api(`/api/runs/${encodeURIComponent(r.id)}/figure`, { method: "POST", body: blob, headers: { "X-Filename": encodeURIComponent(name) } });
      ok++;
    } catch { bad++; }
  }
  log(bad ? "WARN" : "OK", `Saved ${ok} figure(s) of ${r.label} to its folder (figures\\)${bad ? `; ${bad} could not be drawn` : ""}`);
  if (!quiet || bad) toast(bad ? "warn" : "ok", `${ok} figures saved`, `In the run folder, figures\\ · one PNG per chart as shown${bad ? ` · ${bad} failed` : ""}`, "Open folder", openFolder);
  return ok;
}

function bindRunBar() {
  bindNotes(selRun());
  const run = selRun();
  if ($("#xFigs") && run) $("#xFigs").onclick = async (e) => {
    const b = e.currentTarget;
    b.disabled = true;
    try { await saveFigures(run); } finally { b.disabled = false; }
  };
  if ($("#xTrain") && run) $("#xTrain").onclick = async () => {
    try {
      const out = await post(`/api/runs/${encodeURIComponent(run.id)}/training`, {});
      run.files = [...new Set([...(run.files || []), ...out.files])];
      log("OK", `Training data written for ${run.label}: ${out.files.join(", ")}`);
      toast("ok", "Training data written", out.files.join(" · "), "Open folder", openFolder);
    } catch (e) { toast("warn", "Could not write the training data", e.message); }
  };
  if (run && S.autoFig === run.id) {                                  // once, after the slower sections have drawn
    S.autoFig = null;
    setTimeout(() => { if (selRun()?.id === run.id && S.tab === "results" && !S.cmpOn && !S.joinOn) saveFigures(run, true); }, 9000);
  }
  if (!$("#rbSel")) return;
  $$("[data-rbpol]").forEach((b) => b.onclick = () => { S.flPol = b.dataset.rbpol; renderAll(); });
  $("#rbSel").onchange = (e) => { S.sel = e.target.value; renderAll(); };
  $("#rbDel").onclick = () => askDelete();
  $("#rbCmp").onclick = () => {
    const r = selRun();
    S.cmpOn = true;
    S.joinOn = false;
    if (!(S.cmp || []).length && r && r.summary?.kind !== "floquet") S.cmp = [r.id];
    renderAll();
  };
  $("#rbJoin").onclick = () => {
    const r = selRun();
    S.joinOn = true;
    S.cmpOn = false;
    if (!(S.join || []).length && r && r.summary?.kind !== "floquet") S.join = [r.id];
    renderAll();
  };
}


// waveguide-equivalent Floquet run (floquet.te10_angle_deg): S11, S21 of the sample in the guide, NRW eps, theta(f)
function drawGuideEquivalent(d, f, FX, slug) {
  const g = d.guide, dBc = (c) => c.re.map((x, i) => 20 * Math.log10(Math.max(Math.hypot(x, c.im[i]), 1e-9)));
  const ph = (c) => c.re.map((x, i) => Math.atan2(c.im[i], x) * 180 / Math.PI);
  const sS = [ser(f, dBc(g.S11), C.blue, 2.4, "", "|S₁₁|")];
  if (g.S21) sS.push(ser(f, dBc(g.S21), C.amber, 2.4, "", "|S₂₁|"));
  const all = sS.flatMap((s) => s.y);
  chartCard($("#c-flgs"), { title: "S-parameters (waveguide equivalent)", sub: "TE(0,0) reflection and transmission of the cell at the TE₁₀ angle, at the sample faces · dB", x: FX, plotH: 210,
    y: Object.assign(niceAxis(Math.max(-60, Math.min(...all)), 0, 5, { zeroMax: true }), { unit: " dB", tipDec: 2 }), series: sS, file: `${slug}_wg_equivalent_S.png` });
  const pS = [ser(f, ph(g.S11), C.blue, 2.2, "", "∠S₁₁", { jump: true })];
  if (g.S21) pS.push(ser(f, ph(g.S21), C.amber, 2.2, "", "∠S₂₁", { jump: true }));
  chartCard($("#c-flgp"), { title: "Phase", sub: "Degrees, at the sample faces (as a de-embedded waveguide measurement)", x: FX, plotH: 210,
    y: { min: -180, max: 180, step: 90, dec: 0, unit: "°", tipDec: 1 }, series: pS, file: `${slug}_wg_equivalent_phase.png` });
  if (g.eps) {
    const er = g.eps.re, ei = g.eps.im.map((v) => -v), sE = [ser(f, er, C.teal, 2.4, "", "ε′ (left)"), ser(f, ei, C.violet, 2.2, "", "ε″ (right)", { axis: 2 })];
    if (g.mu) sE.push(ser(f, g.mu.re, C.teal, 1.6, "6 4", "μ′ (left)"), ser(f, g.mu.im.map((v) => -v), C.violet, 1.6, "6 4", "μ″ (right)", { axis: 2 }));
    chartCard($("#c-flge"), { title: "Effective permittivity (NRW in the guide)", sub: "From S₁₁ and S₂₁ with the guide's TE₁₀ cutoff, as a waveguide measurement · ε′ left, ε″ right", x: FX, plotH: 210,
      y: Object.assign(niceAxis(0, Math.max(...er, ...(g.mu ? g.mu.re : [])) * 1.1, 6, { zeroMin: true }), { unit: "", tipDec: 3 }),
      y2: niceAxis(0, Math.max(...ei, 0.01) * 1.3, 6, { zeroMin: true }), series: sE, file: `${slug}_wg_equivalent_eps.png` });
  }
  chartCard($("#c-flgt"), { title: "TE₁₀ angle", sub: `sin θ = c / (2 a f), a = ${g.a_mm.toFixed(2)} mm: the two plane waves that make up the TE₁₀ mode`, x: FX, plotH: 210,
    y: Object.assign(niceAxis(0, 90, 6, { zeroMin: true }), { unit: "°", tipDec: 2 }), series: [ser(f, g.theta_deg, C.grey, 2.2, "", "θ")], file: `${slug}_wg_equivalent_angle.png` });
}

async function renderFloquet(host, d, r) {
  const f = d.freq_ghz, ang = d.angles_deg, FX = freqAxis(f), slug = r.id, nf = f.length;
  const pol = S.flPol || "Both", pols = pol === "Both" ? [0, 1] : [pol === "TE" ? 0 : 1];
  if (S.flFi == null || S.flFi >= nf) S.flFi = Math.floor(nf / 2);
  const fi = S.flFi;
  const dB10 = (x) => 10 * Math.log10(Math.max(x, 1e-12));
  const R = d.R, A = d.A, T = d.T, metal = d.backing === "metal";
  const worst = R[0].map((v) => Math.max(v[0], v[1]));
  const iBest = worst.indexOf(Math.min(...worst));
  const band10 = f.filter((_, i) => worst[i] < 0.1);
  const meanA = (ia, j) => A[ia].reduce((s, v) => s + v[j], 0) / nf;
  const files = r.files || [], fUrl = (n) => `/api/runs/${r.id}/files/${encodeURIComponent(n)}`;
  const k = (cls, label, value, note) => `<div class="kpi ${cls}" role="listitem"><div class="k">${label}</div><div class="vrow"><span class="v ${value.length > 12 ? "sm" : ""}">${value}</span></div><div class="d">${note}</div></div>`;
  const gd = d.guide, last = gd ? 0 : ang.length - 1;
  const aL = gd ? "TE₁₀ equivalent" : `${ang[0]}°`;
  host.innerHTML = `${runBar(r)}
    <div class="res-head">
      <div style="min-width:0"><div class="eyebrow">Simulation results · ${gd ? `waveguide equivalent, one unit cell (TE₁₀ of ${gd.a_mm.toFixed(2)} × ${gd.b_mm.toFixed(2)} mm)` : "plane wave, infinite array"}</div><div class="res-title"><span class="sw" style="background:${runColor(r.id)}"></span><h1>${esc(r.label)}</h1>
        <span class="chip-ok">${I.check("#059669", 12)}Finished</span></div>
        <div class="res-meta">${esc(d.shape)} · ${esc(d.materials_text)} · ${esc(d.describe)} · plane wave, ${metal ? "metal-backed" : "free-standing"}, φ = ${d.phi_deg}° · ${r.created.replace("T", " ").slice(0, 16)}</div></div>
      <div class="exports" role="group" aria-label="Export">
        ${files.includes("floquet.csv") ? `<a class="btn btn-sec" href="${fUrl("floquet.csv")}"><span class="sq" style="background:#059669"></span>CSV</a>` : ""}
        ${files.includes("floquet.png") ? `<a class="btn btn-sec" href="${fUrl("floquet.png")}"><span class="sq" style="background:#2563EB"></span>Figure</a>` : ""}
        <button type="button" class="btn btn-sec" id="xFigs" title="Save a PNG of every chart on this page into the run folder (figures\\)"><span class="sq" style="background:#0D9488"></span>Save figures</button><button type="button" class="btn btn-sec" id="xTrain" title="Write the training data of this run into its folder: training_run.csv, training_spectra.csv and training_card.json"><span class="sq" style="background:#7C3AED"></span>Training data</button><a class="btn btn-sec" href="/api/runs/${encodeURIComponent(r.id)}/report?fmt=docx" title="Report with key results, an auto-written Methods paragraph, figures, settings and references (editable Word)"><span class="sq" style="background:#1D4ED8"></span>Report .docx</a><a class="btn btn-sec" href="/api/runs/${encodeURIComponent(r.id)}/report?fmt=pdf" title="The same report as PDF"><span class="sq" style="background:#B91C1C"></span>Report PDF</a><button type="button" class="btn btn-sec" id="xFolder"><span class="sq" style="background:#94A3B8"></span>Open folder</button></div>
    </div>
    ${notesBox(r)}
    <div class="kpis" role="list" aria-label="Key results">
      ${k("accent", `Best reflectance · ${aL}`, `${fmtNum(dB10(worst[iBest]), 1)} dB`, `at ${f[iBest].toFixed(2)} GHz (worse of TE / TM)${barNote(d.uncertainty?.R) ? `${barNote(d.uncertainty.R)} in R` : ""}`)}
      ${k("", `−10 dB band · ${aL}`, band10.length ? `${(band10[band10.length - 1] - band10[0]).toFixed(2)} GHz` : "none", band10.length ? `${band10[0].toFixed(2)}–${band10[band10.length - 1].toFixed(2)} GHz, both polarizations` : "R stays above 10 % somewhere in TE or TM")}
      ${gd?.eps ? k("", `ε<sub>eff</sub> @ ${f[Math.floor(nf / 2)].toFixed(1)} GHz`, epsStr(gd.eps.re[Math.floor(nf / 2)], gd.eps.im[Math.floor(nf / 2)]), "NRW in the guide (its TE₁₀ cutoff)") : ""}
      ${k("", `Absorption · ${aL}`, `${meanA(0, 0).toFixed(3)} / ${meanA(0, 1).toFixed(3)}`, `band mean, TE / TM${barNote(d.uncertainty?.A?.[0])}`)}
      ${last > 0 ? k("", `Absorption · ${ang[last]}°`, `${meanA(last, 0).toFixed(3)} / ${meanA(last, 1).toFixed(3)}`, "band mean, TE / TM") : ""}
      ${!metal ? k("", `Transmission · ${aL}`, `${(T[0].reduce((s, v) => s + v[0], 0) / nf).toFixed(3)}`, "band mean, TE") : ""}
      ${k("", "Problem size", `${Math.round(d.unknowns / 1000)}k`, `unknowns${d.half_cell ? " per half cell" : ""} · unit cell ${d.cell_mm[0].toFixed(2)} × ${d.cell_mm[1].toFixed(2)} mm${d.out_of_core ? " · factors on disk" : ""} · ${d.elapsed_s < 90 ? Math.round(d.elapsed_s) + " s" : (d.elapsed_s / 60).toFixed(1) + " min"}`)}
    </div>
    ${(d.notes || []).length ? `<div class="info" style="margin:0 0 4px">${I.info}<div style="display:flex;flex-direction:column;gap:3px">${d.notes.map((n) => `<span>${esc(n)}</span>`).join("")}</div></div>` : ""}
    ${healthBox(d)}
    ${computePill(d) ? `<div style="margin:0 0 6px">${computePill(d)}</div>` : ""}
    ${gd ? `<section class="sec" aria-labelledby="pr-flg"><div class="sec-h"><h2 id="pr-flg">Waveguide equivalent: S-parameters of the sample in the guide</h2>
      <span>One unit cell at the TE₁₀ angle θ(f), TE · ${gd.cells[0].toFixed(3)} × ${gd.cells[1].toFixed(3)} cells across the guide · ${gd.exact_tiling ? "tiles it: exact for a mirror-symmetric cell" : "does not tile it: an infinitely wide array"}${gd.half_cell ? " · solved as a half cell between mirror planes" : ""}</span></div>
      <div class="charts"><figure id="c-flgs"></figure><figure id="c-flgp"></figure>${gd.eps ? `<figure id="c-flge"></figure>` : ""}<figure id="c-flgt"></figure></div></section>` : ""}
    ${d.adaptive?.passes?.length ? `<section class="sec" aria-labelledby="pr-fl-ad"><div class="sec-h"><h2 id="pr-fl-ad">Mesh accuracy</h2><span>Adaptive refinement of the unit cell</span></div>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:12px;align-items:start">${adaptiveCard(d)}<figure id="c-fladp" style="margin:0"></figure></div></section>` : ""}
    <section class="sec" aria-labelledby="pr-fl"><div class="sec-h"><h2 id="pr-fl">Plane wave on the infinite array: reflection and absorption</h2><span>One line per angle · chips switch the polarization</span></div>
      <div class="charts"><figure id="c-flr"></figure><figure id="c-fla"></figure><figure id="c-flang"></figure><figure id="c-flx"></figure></div></section>
    <section class="sec" aria-labelledby="pr-flt"><div class="sec-h"><h2 id="pr-flt">At one frequency</h2>
      <label style="display:flex;align-items:center;gap:8px;font-size:12.5px">Frequency <input type="range" id="flF" min="0" max="${nf - 1}" value="${fi}" style="width:220px" aria-label="Frequency for the table"><span class="mono" id="flFv">${f[fi].toFixed(2)} GHz</span></label></div>
      <table class="keytab" style="max-width:720px"><thead><tr><th scope="col">θ</th><th scope="col">R TE (dB)</th><th scope="col">R TM (dB)</th><th scope="col">A TE</th><th scope="col">A TM</th>${metal ? "" : `<th scope="col">T TE</th><th scope="col">T TM</th>`}</tr></thead>
        <tbody>${ang.map((a, ia) => `<tr><th scope="row">${a}°</th><td>${dB10(R[ia][fi][0]).toFixed(2)}</td><td>${dB10(R[ia][fi][1]).toFixed(2)}</td><td>${A[ia][fi][0].toFixed(3)}</td><td>${A[ia][fi][1].toFixed(3)}</td>${metal ? "" : `<td>${T[ia][fi][0].toFixed(3)}</td><td>${T[ia][fi][1].toFixed(3)}</td>`}</tr>`).join("")}</tbody></table></section>
    ${files.includes("fields3d.json") ? fields3dSection(gd ? `The sample in the ${gd.a_mm.toFixed(2)} × ${gd.b_mm.toFixed(2)} mm guide: the solved unit cell${gd.half_cell ? " (a half cell, mirrored)" : ""} repeated across the opening at the TE₁₀ angle of each frequency · where it absorbs, |E|, |H| and the loss density · drag to orbit, scroll to zoom`
      : `Plane wave at ${ang[ang.reduce((b, a, i) => (Math.abs(a) < Math.abs(ang[b]) ? i : b), 0)]}° on the whole array: the solved unit cell repeated over a panel (every cell is lit alike) · drag to orbit, scroll to zoom`) : ""}`;
  $("#xFolder").onclick = openFolder;
  bindRunBar();
  if (files.includes("fields3d.json")) initFields3d(r, pol);
  if (d.adaptive?.passes?.length) drawAdaptive($("#c-fladp"), d);
  $("#flF").oninput = (e) => { S.flFi = +e.target.value; renderFloquet(host, d, r); };
  if (gd) drawGuideEquivalent(d, f, FX, slug);
  const chips = { labels: ["Both", "TE", "TM"], cur: pol, onPick: (v) => { S.flPol = v; renderFloquet(host, d, r); } };
  const perAngle = (fn) => ang.flatMap((a, ia) => pols.map((j) => ser(f, R[ia].map((_, i) => fn(ia, i, j)), ANGLE_COLORS[ia % ANGLE_COLORS.length],
    j ? 1.6 : 2.2, j && pols.length > 1 ? "6 4" : "", `${a}° ${j ? "TM" : "TE"}`)));
  const rS = perAngle((ia, i, j) => dB10(R[ia][i][j])), all = rS.flatMap((s) => s.y);
  chartCard($("#c-flr"), { title: "Reflectance", sub: "All propagating orders · dB", x: FX, plotH: 210, chips,
    y: Object.assign(niceAxis(Math.min(...all), 0, 5, { zeroMax: true }), { unit: " dB", tipDec: 2 }), series: rS, file: `${slug}_reflectance.png` });
  chartCard($("#c-fla"), { title: "Absorption", sub: metal ? "A = 1 − R (metal-backed)" : "A = 1 − R − T", x: FX, plotH: 210, chips,
    y: { min: 0, max: 1, step: 0.2, dec: 1, unit: "", tipDec: 3 }, series: perAngle((ia, i, j) => A[ia][i][j]), file: `${slug}_absorption.png` });
  const amax = Math.max(...ang, 10), st = amax > 45 ? 15 : 10, ticks = [];
  for (let v = 0; v <= amax + 1e-9; v += st) ticks.push(v);
  const AX = { min: 0, max: amax, ticks, label: "Incidence angle θ (°)", unit: "°", dec: 0 };
  const te = ang.map((_, ia) => dB10(R[ia][fi][0])), tm = ang.map((_, ia) => dB10(R[ia][fi][1]));
  chartCard($("#c-flang"), { title: `Reflectance vs angle at ${f[fi].toFixed(2)} GHz`, sub: "TE and TM · dB · move the slider below", x: AX, plotH: 210,
    y: Object.assign(niceAxis(Math.min(...te, ...tm), 0, 5, { zeroMax: true }), { unit: " dB", tipDec: 2 }),
    series: [ser(ang, te, C.blue, 2.2, "", "TE", { marker: true }), ser(ang, tm, C.amber, 2.2, "6 4", "TM", { marker: true })].filter((s) => pol === "Both" || s.label === pol), file: `${slug}_angle.png` });
  if (d.eps_fs) {
    host.insertAdjacentHTML("beforeend", `<section class="sec" aria-labelledby="pr-fs"><div class="sec-h"><h2 id="pr-fs">Free-space ε<sub>eff</sub> · NRW at normal incidence</h2>
      <span>The free-standing array at θ = 0° as a lens-horn measurement would see it (TEM, no cutoff)</span></div><div class="charts"><figure id="c-flfs"></figure></div></section>`);
    const er = d.eps_fs.re, ei = d.eps_fs.im.map((v) => -v);
    chartCard($("#c-flfs"), { title: "Effective permittivity (free space)", sub: "ε′ left axis, ε″ right axis", x: FX, plotH: 210,
      y: Object.assign(niceAxis(0, Math.max(...er) * 1.1, 6, { zeroMin: true }), { unit: "", tipDec: 3 }), y2: niceAxis(0, Math.max(...ei, 0.01) * 1.3, 6, { zeroMin: true }),
      series: [ser(f, er, C.teal, 2.4, "", "ε′ (left)"), ser(f, ei, C.violet, 2.2, "", "ε″ (right)", { axis: 2 })], file: `${slug}_eps_free_space.png` });
  }
  setPol(pol);
  host.insertAdjacentHTML("beforeend", rlSection(d) + seSection(d) + lossSection(d) + coleSection(d) + smithSection(d));
  drawRL(d, slug);
  drawSE(d, slug);
  drawLoss(d, slug);
  drawCole(d, slug);
  drawSmith(d, slug);
  if (!metal) {
    chartCard($("#c-flx"), { title: "Transmittance", sub: "All propagating orders", x: FX, plotH: 210, chips,
      y: { min: 0, max: 1, step: 0.2, dec: 1, unit: "", tipDec: 3 }, series: perAngle((ia, i, j) => T[ia][i][j]), file: `${slug}_transmittance.png` });
  } else {
    const ph = (ia, j) => d.r00[ia].map((m) => Math.atan2(m[j * 3][1], m[j * 3][0]) * 180 / Math.PI);
    chartCard($("#c-flx"), { title: `Reflection phase at ${ang[0]}°`, sub: "Specular (0,0) order, at the array face · degrees", x: FX, plotH: 210,
      y: { min: -180, max: 180, step: 90, dec: 0, unit: "°", tipDec: 1 },
      series: [ser(f, ph(0, 0), C.blue, 2, "", "TE", { jump: true }), ser(f, ph(0, 1), C.amber, 2, "6 4", "TM", { jump: true })].filter((s) => pol === "Both" || s.label === pol), file: `${slug}_phase.png` });
  }
}

// ===================================================================== design law
// Instant eps_eff of the active part from the fitted TPMS design law (femsolver.learn, no FEM):
// a periodic part with one solid body in air. For a library cell it also inverts the law:
// the solid fraction that gives a target eps' along E (y).
function lawTarget() {
  const P = activePart();
  if (!S.law.info?.available || !P || P.placement !== "periodic" || P.bodies.length !== 1 || P.fill !== "Air") return null;
  const m = matByName(P.bodies[0]);
  if (!m || m === AIR) return null;
  return { P, m, key: `${P.shape.id}|${m.eps.join(",")}|${m.mu.join(",")}|${S.settings.f_max_ghz}` };
}

async function refreshLaw() {
  const t = lawTarget();
  if (!t || t.key === S.law.key) return;
  S.law.key = t.key;
  S.law.pred = S.law.inv = null;
  try {
    const r = await post("/api/designlaw", { shape_id: t.P.shape.id, eps: t.m.eps, mu: t.m.mu, f_max_ghz: S.settings.f_max_ghz });
    if (S.law.key === t.key) S.law.pred = r;
  } catch (e) {
    if (S.law.key === t.key) S.law.pred = { error: e.message };
  }
  if (S.step === 2) renderDetails();
}

async function solveLaw() {
  const t = lawTarget(), r = S.law.pred, target = num(S.law.target, NaN);
  if (!t || !r?.family || !isFinite(target)) return;
  try {
    S.law.inv = await post("/api/designlaw/inverse", { family: r.family, kind: r.kind, cell_mm: t.P.shape.cell_mm, eps: t.m.eps, target, axis: 1 });
  } catch (e) { S.law.inv = { error: e.message }; }
  renderDetails();
}

async function regenFromLaw(sf) {
  const lib = activePart()?.shape?.library;
  if (!lib) return;
  Object.assign(S.lib, { surface: lib.surface, kind: lib.kind, cell: lib.cell_mm, density: Math.round(sf * 1000) / 10, mode: "tpms" });
  S.target = "replace";
  await generate();
  goStep(2);
}

function lawCard() {
  if (!S.law.info?.available) return "";
  const t = lawTarget(), r = S.law.pred, v = S.law.info.validation?.law;
  const head = `<div class="box-h"><h3 class="cap" id="dl-h">Design law · instant ε<sub>eff</sub></h3></div>`;
  if (!t) return `<section class="box" aria-labelledby="dl-h">${head}<span class="hint">For a periodic lattice part with one solid body in air: ε<sub>eff</sub> from the fitted TPMS law in milliseconds, before any FEM run.</span>${refitBox()}</section>`;
  if (!r) return `<section class="box" aria-labelledby="dl-h">${head}<div style="display:flex;gap:8px;align-items:center">${I.spin("#BFDBFE", "#2563EB")}<span class="hint">Measuring the cell (porosity, interface area, genus)…</span></div></section>`;
  if (r.error || !r.available) return `<section class="box" aria-labelledby="dl-h">${head}<span class="hint">${esc(r.error || "No design law fitted.")}</span></section>`;
  const ax = ["xx", "yy", "zz"];
  const sg = r.sigma || [];
  const pm = (i, sym) => (sym === "ε" && sg[i] && sg[i][0] != null ? ` <span class="hint" title="1σ uncertainty of the law here: ε′ ± ${(sg[i][0] * 100).toFixed(1)} %, ε″ ± ${(sg[i][1] * 100).toFixed(1)} %">± ${(sg[i][0] * 100).toFixed(1)} %</span>` : "");
  const rows = (list, sym) => list.map((e, i) => `<dt>${sym}<sub>${ax[i]}</sub>${i === 1 ? " · along E" : ""}</dt><dd class="mono" style="${i === 1 ? "font-weight:600" : ""}">${epsStr(e[0], e[1])}${pm(i, sym)}</dd>`).join("");
  const inp = r.inputs, inv = S.law.inv;
  const invOut = !inv ? "" : inv.error ? `<span class="err-line">${I.err}${esc(inv.error)}</span>`
    : inv.solid_fraction == null ? `<span class="hint">Out of reach: solid fractions 5 to 70 % give ε′<sub>yy</sub> from ${inv.reachable[0].toFixed(3)} to ${inv.reachable[1].toFixed(3)}.</span>`
    : `<div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap"><span style="font-size:12.5px">Solid fraction <b class="mono">${(inv.solid_fraction * 100).toFixed(1)} %</b> → ε<sub>yy</sub> <span class="mono">${epsStr(inv.eps[1][0], inv.eps[1][1])}</span></span>
        <button type="button" class="btn btn-sec soft strong" id="lawGen" style="height:30px;padding:0 10px">Generate this cell</button></div>
        ${inv.warnings?.length ? `<span class="hint">${esc(inv.warnings.join("; "))}</span>` : ""}`;
  return `<section class="box ${r.warnings.length ? "warn" : ""}" aria-labelledby="dl-h">${head}
    <dl class="dl">${rows(r.eps, "ε")}${r.mu ? rows(r.mu, "μ") : ""}</dl>
    <dl class="dl"><dt>Cell</dt><dd>${r.family ? esc(S.defaults.library[r.family] || r.family) + " · " + esc(r.kind) : "imported · measured on the mesh"}</dd>
      <dt>Porosity · S<sub>v</sub>L · genus</dt><dd class="mono">${(inp.porosity * 100).toFixed(1)} % · ${inp.S_v_L.toFixed(2)} · ${inp.genus_cell.toFixed(0)}</dd>
      ${inp.fab?.[1] != null ? `<dt title="1 − area mean of n_y² over the walls: the ζ a laminate with these walls would have">Wall orientation along E</dt><dd class="mono">${inp.fab[1].toFixed(3)}</dd>` : ""}
      <dt>Wiener bounds (ε′)</dt><dd class="mono">${r.wiener[0][0].toFixed(3)} to ${r.wiener[1][0].toFixed(3)}</dd>
      ${v ? `<dt title="Leave-one-family-out: each family predicted by a law fitted without it">Unseen-family error</dt><dd class="mono">ε′ ${v.mape_eps_r.toFixed(1)} % mean · ${v.max_eps_r.toFixed(1)} % max</dd>` : ""}</dl>
    ${r.warnings.length ? `<div class="alert warn" role="alert"><strong>Validity notes</strong>${r.warnings.map((w) => `<span>${esc(w)}</span>`).join("")}</div>` : ""}
    ${r.family ? `<div class="col" style="gap:6px"><span class="lab">Inverse design · solid fraction for a target ε′ along E</span>
      <div style="display:flex;gap:6px"><div class="field" style="flex:1"><input id="lawT" type="text" inputmode="decimal" value="${esc(S.law.target)}" placeholder="e.g. 1.6" aria-label="Target eps' along E"></div>
      <button type="button" class="btn btn-sec soft strong" id="lawSolve" style="height:34px">Solve</button></div>${invOut}</div>` : ""}
    ${refineBox(r)}
    ${refitBox()}
    <span class="hint">Quasi-static cell homogenization: the static ε<sub>eff</sub> of the lattice, fitted on ${S.law.info.n_rows} conforming-mesh results. A full-wave run adds the frequency dependence.</span></section>`;
}

// PySR refit: a new equation from the dataset plus the user's cell solves, validated family-out,
// shown next to the current law; it replaces it only on "Use the new law" (older laws can be restored).
function refitBox() {
  const R = S.refit, info = S.law.info, st = R.st || info.refit || { state: "idle" };
  const fmtE = (v) => (v ? `${v.mape_eps_r.toFixed(2)} % mean · ${v.max_eps_r.toFixed(1)} % max` : "—");
  const running = st.state === "running", res = st.result;
  let body;
  if (!info.pysr) {
    body = `<span class="hint">${S.defaults.installed ? "Refitting needs PySR, which is not part of this installation." : `PySR is not installed on this PC (<span class="mono">pip install pysr</span>, then restart ShapeSpro).`} The saved law works without it.</span>`;
  } else if (running) {
    body = `<div class="prog" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(st.progress * 100)}"><i style="width:${Math.max(3, st.progress * 100)}%"></i></div>
      <span class="hint">${esc(st.message || "")}${st.elapsed_s ? ` · ${Math.round(st.elapsed_s)} s` : ""}</span>
      ${(st.log || []).length ? `<pre class="refit-log">${st.log.slice(-6).map(esc).join("\n")}</pre>` : ""}
      <button type="button" class="btn btn-sec soft" id="rfCancel" style="height:30px;padding:0 10px;align-self:flex-start">Stop the refit</button>`;
  } else if (st.state === "done" && res) {
    const c = res.compare || {}, same = c.current_equation === res.equation;
    const card = (title, eq, rows, fit, val, cls) => `<div class="rf-law ${cls}"><span class="cap">${title}</span><span class="mono rf-eq">${esc(eq)}</span>
        <dl class="dl"><dt>Rows</dt><dd class="mono">${rows}</dd><dt title="Error on every row, your cell solves included">Fit error ε′</dt><dd class="mono">${fit}</dd>
        <dt title="Leave-one-family-out: each family predicted by a law fitted without it">Unseen family ε′</dt><dd class="mono">${val}</dd></dl></div>`;
    body = card("Current law", c.current_equation || info.equation, info.n_rows, fmtE(c.current_fit), fmtE(c.current_validation), "")
      + card("Refitted law", res.equation, `${res.n_rows}${c.user_rows ? ` (${c.user_rows} yours)` : ""}`, fmtE(res.fit_errors), res.validation?.law ? fmtE(res.validation.law) : "not run", "new") + `
      <span class="hint">${same ? "PySR found the same equation; using it only updates the constants and the error model." : "Use the new law if its unseen-family error is not worse. You can restore the current one later."}</span>
      <div style="display:flex;gap:6px;flex-wrap:wrap"><button type="button" class="btn btn-pri" id="rfUse" style="height:30px;padding:0 12px">Use the new law</button>
        <button type="button" class="btn btn-sec soft" id="rfDiscard" style="height:30px;padding:0 10px">Discard</button></div>`;
  } else {
    body = `${st.state === "failed" ? `<span class="err-line">${I.err}${esc(st.error || "the refit failed")}</span>` : ""}
      <span class="hint">PySR searches for a new equation on the ${info.n_rows} dataset rows${info.user_rows ? ` plus your ${info.user_rows / 3} cell solve(s)` : " (add cell solves above to teach it your cells)"}. It runs in the background; ShapeSpro stays usable.</span>
      <div class="grid2" style="gap:8px"><span class="k">Validation</span>${seg("c2", [["1", "Family-out (~8 min)"], ["0", "Quick (~1 min)"]], R.validate ? "1" : "0", "data-rfval")}
        ${fieldRow("rfW", "Weight of your solves", R.weight, "×")}${fieldRow("rfIt", "PySR iterations", R.iterations, "")}</div>
      <button type="button" class="btn btn-sec soft strong" id="rfStart" style="height:30px;padding:0 10px;align-self:flex-start">Refit the law with PySR</button>`;
  }
  const hist = (info.history || []).length ? `<details class="hint"><summary style="cursor:pointer">Earlier laws (${info.history.length})</summary>
      <div class="col" style="gap:4px;margin-top:6px">${info.history.map((h) => `<div style="display:flex;gap:6px;align-items:center">
        <span class="mono" style="flex:1;min-width:0;word-break:break-all">${esc(h.equation)}</span><span>${esc(h.stamp.slice(0, 8))}</span>
        <button type="button" class="btn btn-sec soft" data-rfrest="${esc(h.stamp)}" style="height:24px;padding:0 8px">Restore</button></div>`).join("")}</div></details>` : "";
  return `<details class="col refit" ${R.open || running || st.state === "done" ? "open" : ""} id="rfBox" style="gap:6px">
    <summary class="lab" style="cursor:pointer">Refit the law · PySR symbolic regression${running ? " · running" : st.state === "done" ? " · result ready" : ""}</summary>
    <div class="col" style="gap:6px;margin-top:6px">${body}${hist}</div></details>`;
}

function bindRefit() {
  const R = S.refit;
  if ($("#rfBox")) $("#rfBox").ontoggle = (e) => (R.open = e.target.open);
  $$("[data-rfval]").forEach((b) => b.onclick = () => { R.validate = b.dataset.rfval === "1"; renderDetails(); });
  onChange("#rfW", (v) => (R.weight = Math.max(0, num(v, R.weight))));
  onChange("#rfIt", (v) => (R.iterations = Math.min(1000, Math.max(10, Math.round(num(v, R.iterations))))));
  const act = async (path, body, okMsg) => {
    try {
      const r = await post(path, body || {});
      R.st = r.refit; S.law.info = r.info;
      if (okMsg) log("OK", okMsg);
      if (path.endsWith("install") || path.endsWith("restore")) { S.law.key = ""; refreshLaw(); toast("ok", "Design law updated", r.info.equation); }
      if (R.st.state === "running") pollRefit();
    } catch (e) { toast("warn", "Design law refit", e.message); }
    renderDetails();
  };
  if ($("#rfStart")) $("#rfStart").onclick = () => act("/api/designlaw/refit", { validate: R.validate, weight: R.weight, iterations: R.iterations },
    `Design law: PySR refit started (${R.validate ? "with" : "without"} leave-one-family-out validation)`);
  if ($("#rfCancel")) $("#rfCancel").onclick = () => act("/api/designlaw/refit/cancel", null, "Design law refit stopped");
  if ($("#rfDiscard")) $("#rfDiscard").onclick = () => act("/api/designlaw/refit/discard", null, "Refitted law discarded");
  if ($("#rfUse")) $("#rfUse").onclick = () => act("/api/designlaw/refit/install", null, "Now using the refitted design law (the previous one is kept under Earlier laws)");
  $$("[data-rfrest]").forEach((b) => b.onclick = () => act("/api/designlaw/restore", { stamp: b.dataset.rfrest }, `Restored the design law from ${b.dataset.rfrest}`));
  if ((R.st || S.law.info?.refit)?.state === "running") pollRefit();
}

async function pollRefit() {
  const R = S.refit;
  if (R.polling) return;
  R.polling = true;
  for (;;) {
    await new Promise((res) => setTimeout(res, 2000));
    try { R.st = await api("/api/designlaw/refit"); } catch { break; }
    if (S.step === 2 && !document.activeElement?.closest?.("#rfBox")) renderDetails();
    if (R.st.state !== "running") {
      if (R.st.state === "done") { log("OK", `Design law refit done: ${R.st.result.equation}`); toast("ok", "Refit finished", "Compare the new law with the current one in step 2."); }
      else if (R.st.state === "failed") log("ERR", `Design law refit failed: ${R.st.error}`);
      S.law.info = await api("/api/designlaw");
      if (S.step === 2) renderDetails();
      break;
    }
  }
  R.polling = false;
}

// Active learning: a conforming cell solve (the law's ground truth, 15-60 s) of this cell or of the
// cells where the law is least certain; the results correct the law locally and shrink its error bar.
function refineBox(r) {
  const R = S.refine, info = S.law.info, busy = R.state === "running";
  const w = r.user_weight?.[1] || 0;
  const sugg = R.sugg ? `<table class="satab"><thead><tr><th scope="col">Cell</th><th scope="col">porosity</th><th scope="col">± ε′</th><th></th></tr></thead><tbody>${R.sugg.map((x, i) =>
    `<tr><th scope="row">${esc(S.defaults.library[x.family] || x.family)}</th><td>${(x.porosity * 100).toFixed(0)} %</td><td>${(x.sigma_r * 100).toFixed(1)} %</td>
      <td><button type="button" class="btn btn-sec soft" data-lsug="${i}" style="height:24px;padding:0 8px" ${busy ? "disabled" : ""}>Solve</button></td></tr>`).join("")}</tbody></table>` : "";
  return `<div class="col" style="gap:6px"><span class="lab">Refine the law · active learning</span>
    <span class="hint">${w > 0.05 ? "Corrected here by your cell solves. " : ""}A conforming cell solve (15–60 s) gives the exact static ε<sub>eff</sub>; it corrects the law near this cell and shrinks the error bar.${info.user_rows ? ` ${info.user_rows / 3} cell solve(s) stored.` : ""}</span>
    <div style="display:flex;gap:6px;flex-wrap:wrap">
      <button type="button" class="btn btn-sec soft strong" id="lawRefine" style="height:30px;padding:0 10px" ${busy ? "disabled" : ""}>${busy ? "Solving the cell…" : "Solve this cell"}</button>
      <button type="button" class="btn btn-sec soft" id="lawSuggest" style="height:30px;padding:0 10px" ${busy ? "disabled" : ""}>Where is the law least certain?</button>
      ${info.user_rows ? `<button type="button" class="btn btn-sec soft" id="lawClear" style="height:30px;padding:0 10px">Clear my solves</button>` : ""}</div>
    ${busy ? `<div style="display:flex;gap:8px;align-items:center">${I.spin("#BFDBFE", "#2563EB")}<span class="hint">${esc(R.msg || "")}</span></div>` : ""}${sugg}</div>`;
}

function bindLawRefine() {
  const t = lawTarget();
  if (!t) return;
  if ($("#lawRefine")) $("#lawRefine").onclick = () => startRefine({ shape_id: t.P.shape.id, eps: t.m.eps });
  if ($("#lawSuggest")) $("#lawSuggest").onclick = async () => {
    const r = S.law.pred;
    try {
      S.refine.sugg = await post("/api/designlaw/suggest", { eps: t.m.eps, kind: r?.kind || "sheet", cell_mm: t.P.shape.cell_mm, n: 5 });
    } catch (e) { toast("warn", "Could not rank the cells", e.message); }
    renderDetails();
  };
  $$("[data-lsug]").forEach((b) => b.onclick = () => {
    const x = S.refine.sugg[+b.dataset.lsug];
    startRefine({ family: x.family, kind: S.law.pred?.kind || "sheet", porosity: x.porosity, cell_mm: t.P.shape.cell_mm, eps: t.m.eps });
  });
  if ($("#lawClear")) $("#lawClear").onclick = async () => {
    await post("/api/designlaw/rows/clear");
    S.law.info = await api("/api/designlaw");
    S.law.key = "";
    refreshLaw();
  };
}

async function startRefine(body) {
  try { await post("/api/designlaw/refine", body); }
  catch (e) { return toast("warn", "Could not start the cell solve", e.message); }
  S.refine.state = "running";
  S.refine.msg = body.family ? `${body.family}, porosity ${(body.porosity * 100).toFixed(0)} %` : "this cell";
  log("INFO", `Design law: conforming cell solve of ${S.refine.msg} started`);
  renderDetails();
  for (;;) {
    await new Promise((res) => setTimeout(res, 1500));
    const st = await api("/api/designlaw/refine").catch(() => ({ state: "failed", error: "lost the server" }));
    if (st.state === "running") continue;
    S.refine.state = "idle";
    if (st.state === "done") { log("OK", `Design law refined: ${st.message}`); toast("ok", "Cell solved", st.message); }
    else { log("ERR", `Cell solve failed: ${st.error}`); toast("warn", "Cell solve failed", st.error || ""); }
    S.law.info = await api("/api/designlaw");
    S.law.key = "";
    S.refine.sugg = null;
    await refreshLaw();
    if (S.step === 2) renderDetails();
    return;
  }
}

async function generate() {
  const L = S.lib;
  saveSettings();
  log("INFO", `Generating ${S.defaults.library[L.surface]} ${L.kind} cell at ${L.density} % · ${L.cell} mm`);
  try {
    S.maxStep = 1;
    const rep = replaceId();
    const info = await post("/api/shape/library", { surface: L.surface, kind: L.kind, density: L.density / 100, cell_mm: L.cell, replace: rep });
    await shapeLoaded(info, false, rep ? "replace" : "new");
    log("OK", `Generated ${info.name} (closed solid)`);
    toast("ok", "Cell generated", info.name, "Next step", () => goStep(2));
  } catch (e) { log("ERR", e.message); toast("warn", "Could not generate the cell", e.message); }
}

async function createPrimitive() {
  const P = S.prim;
  saveSettings();
  try {
    S.maxStep = 1;
    const rep = replaceId();
    const info = await post("/api/shape/primitive", { ...P, replace: rep });
    await shapeLoaded(info, false, rep ? "replace" : "new");
    log("OK", `Created ${info.name} (closed solid)`);
    toast("ok", "Shape created", info.name, "Next step", () => goStep(2));
  } catch (e) { log("ERR", e.message); toast("warn", "Could not create the shape", e.message); }
}

async function rotateShape(axis) {
  const old = activePart().shape.id;
  try {
    const info = await post("/api/shape/rotate", { axis, id: old });
    viewer.dropShape(old);
    await shapeLoaded(info, false, "update");
    log("INFO", `Rotated 90° about ${axis.toUpperCase()} · now ${info.cell_mm.map((v) => v.toFixed(3)).join(" × ")} mm (x × y × z)`);
  } catch (e) { log("ERR", e.message); toast("warn", "Could not rotate", e.message); }
}

async function loadExample(openResults) {
  try {
    for (const p of S.parts) post("/api/shape/clear", { id: p.shape.id }).catch(() => {});
    S.parts = [];
    if (!S.materials.some((m) => m.name === "PLA")) S.materials.unshift(mkMaterial("PLA"));
    const info = await post("/api/shape/example");
    await shapeLoaded(info, false, "new");
    activePart().bodies = info.bodies.map(() => "PLA");
    updateViewer(false);
    saveProject();
    log("INFO", `Opened example project${S.runs.length ? ` with ${S.runs.length} saved run(s)` : ""}`);
    if (openResults && S.runs.length) {
      S.maxStep = 7; S.step = 7; S.tab = "results"; S.status = "finished";
      renderAll();
    } else {
      toast("ok", "Example cell loaded", `${info.name} is watertight. Next: choose the material.`, "Next step", () => goStep(2));
    }
  } catch (e) { log("ERR", e.message); }
}

async function unloadShape() {
  await removePart(S.active);
}

// ===================================================================== runs
async function startRun() {
  if (!geomOk()) return;
  const name = S.runName ?? autoName();
  try { await post("/api/run", { label: name, settings: S.settings, ...projectPayload() }); }
  catch (e) {
    if (/changed in another window/.test(e.message)) {
      return toast("warn", "The loaded shape changed", "Another ShapeSpro window loaded a different shape.", "Show the current shape", async () => {
        const st = await api("/api/state");
        if (st.shape) await shapeLoaded(st.shape, false); else await unloadShape();
      });
    }
    return toast("warn", /^Too large/.test(e.message) ? "Too large for this PC" : "Could not start", e.message);
  }
  S.job = { state: "running", progress: 0, message: "Starting…" };
  S.status = "running";
  startPolling(true);
}

function startPolling(fresh) {
  S.job.state = "running";
  if (fresh) S.logSize = 0;
  clearInterval(pollTimer);
  pollTimer = setInterval(pollJob, 600);
  renderAll();
}

let polling = false;
async function pollJob() {
  if (polling) return;                    // a slow reply must not let two polls fetch the same log lines
  polling = true;
  let j;
  try { j = await api(`/api/job?since=${S.logSize}`); } catch { polling = false; return; }
  polling = false;
  if (j.job_id != null && S.jobId != null && j.job_id !== S.jobId) {   // a batch moved on to its next study:
    S.jobId = j.job_id;                                                // read that study's log from its start
    S.logSize = 0;
    return;
  }
  S.jobId = j.job_id;
  (j.log || []).forEach((l) => S.logs.push(typeof l === "string" ? { t: clock(), lvl: "INFO", msg: l } : l));
  if (j.log && j.log.length) { S.logs = S.logs.slice(-300); renderLog(); }
  S.logSize = j.log_size ?? S.logSize;
  if (j.batch) S.inBatch = j.batch;
  const tag = j.batch ? `Batch ${j.batch.i + 1}/${j.batch.n} · ` : "";
  if (j.batch && !(j.state === "running" || j.state === "queued")) {   // one study of the batch ended; the next one follows
    S.job = { state: "running", progress: 0, message: `${tag}next study`, batch: j.batch };
    if (j.state === "done" && !S.runs.some((r) => r.id === j.run_id)) {
      S.runs = await api("/api/runs");
      S.sel = j.run_id;
      S.maxStep = 7;
      renderAll();
    }
    return;
  }
  S.job = { state: j.state, progress: j.progress || 0, message: tag + (j.message || ""), batch: j.batch };
  if (j.state === "running" || j.state === "queued") {
    renderPill(); renderConsoleBar(); renderSteps(); renderTabs();
    if (S.step === 6) renderDetails();
    return;
  }
  clearInterval(pollTimer);
  if (S.inBatch) {                                                     // the last study of a batch ended
    const b = S.inBatch;
    S.inBatch = null;
    S.runs = await api("/api/runs");
    if (j.run_id) S.sel = j.run_id;
    S.status = j.state === "done" ? "finished" : j.state === "cancelled" ? "cancelled" : "failed";
    S.maxStep = Math.max(S.maxStep, S.runs.length ? 7 : S.maxStep);
    log(j.state === "cancelled" ? "WARN" : "OK", `Batch '${b.label}' ${j.state === "cancelled" ? "stopped" : "finished"}`);
    toast(j.state === "cancelled" ? "warn" : "ok", j.state === "cancelled" ? `Batch '${b.label}' stopped` : `Batch '${b.label}' finished`,
      j.state === "cancelled" ? "The finished studies are kept; the rest were skipped." : `${b.n} studies · compare them in the Batch tab (a study that failed shows why there)`,
      "Open batch", () => { S.tab = "batch"; renderAll(); });
    renderAll();
    return;
  }
  if (j.state === "done") {
    S.status = "finished";
    S.runs = await api("/api/runs");
    S.sel = j.run_id;
    S.autoFig = j.run_id;                                              // its figures go into the run folder when drawn
    S.maxStep = 7;
    S.runName = null;
    const r = S.runs.find((x) => x.id === j.run_id);
    log("OK", `Study '${j.label}' finished in ${(j.elapsed_s / 60).toFixed(1)} min`);
    toast("ok", `Study '${j.label}' finished`, !r ? "" : r.summary.kind === "floquet"
      ? `Plane wave · best reflectance ${fmtNum(r.summary.R_best_db, 1)} dB at ${r.summary.f_best_ghz.toFixed(2)} GHz`
      : `A = ${r.summary.A_mean.toFixed(3)} · best RCS reduction ${fmtNum(r.summary.rcs_reduction_max_db, 2)} dB`,
      "Open results", () => { S.tab = "results"; S.step = 7; renderAll(); });
  } else if (j.state === "cancelled") {
    S.status = "cancelled";
    toast("warn", "Simulation stopped", "Nothing was saved. Settings are unchanged.");
  } else {
    S.status = "failed";
    toast("warn", "Run failed", j.error || "See the messages panel.");
  }
  renderAll();
}

async function getRun(id) {
  if (!S.cache[id]) S.cache[id] = await api(`/api/runs/${id}`);
  return S.cache[id];
}

async function openFolder() {
  const r = selRun();
  if (!r) return;
  const res = await post(`/api/runs/${r.id}/open`);
  toast("ok", "Opened run folder", res.path || "");
}

function askDelete() {
  const r = selRun();
  if (!r) return;
  $("#dialogHost").innerHTML = `<div class="scrim" id="scrim"><div class="dialog confirm" role="alertdialog" aria-modal="true" aria-labelledby="pd-t" aria-describedby="pd-d">
    <div class="bd"><span class="ic" aria-hidden="true">${I.trash}</span><div><h2 id="pd-t">Delete this run?</h2>
      <p id="pd-d">“${esc(r.label)}” and its run folder will be deleted from disk, including results.xlsx, the .s2p file and figures. This can’t be undone.</p></div></div>
    <div class="foot"><button type="button" class="btn btn-sec" id="dCancel">Cancel</button><button type="button" class="btn btn-del" id="dOk">Delete run</button></div></div></div>`;
  $("#dCancel").onclick = closeDialog;
  $("#dOk").onclick = async () => {
    await api(`/api/runs/${r.id}`, { method: "DELETE" });
    delete S.cache[r.id];
    S.runs = await api("/api/runs");
    S.sel = S.runs[0]?.id || null;
    closeDialog();
    log("INFO", `Deleted run '${r.label}'`);
    toast("ok", "Run deleted", `'${r.label}' was removed.`);
    renderAll();
  };
  $("#dOk").focus();
}

function openAbout() {
  $("#dialogHost").innerHTML = `<div class="scrim" id="scrim"><div class="dialog about" role="dialog" aria-modal="true" aria-labelledby="pa-t">
    <div class="hero"><img src="/static/assets/logo.svg" alt=""><h2 id="pa-t"><span>Shape</span><span class="wordmark"><span class="b2" style="font-size:26px">Spro</span></span></h2>
      <div class="ver">Lattice EM Simulation Studio · <span class="mono">Version ${esc(S.defaults.version)}</span></div></div>
    <div class="pts">
      <div><i style="background:#0D9488"></i><span><strong>Full-wave 3-D FEM</strong> with Nédélec edge elements and multi-mode waveguide ports.</span></div>
      <div><i style="background:#2563EB"></i><span><strong>NRW extraction</strong> of ε<sub>eff</sub> from the two-port S-parameters, checked against Hashin–Shtrikman bounds.</span></div>
      <div><i style="background:#D97706"></i><span><strong>Physical-optics RCS</strong> of a coated metal plate, with a full-wave check of the metal-backed reflection (|ΔΓ|).</span></div></div>
    <div class="foot"><button type="button" class="btn btn-sec" id="aClose">Close</button></div></div></div>`;
  $("#aClose").onclick = closeDialog;
  $("#scrim").onclick = (e) => { if (e.target.id === "scrim") closeDialog(); };
  $("#aClose").focus();
}
function closeDialog() {
  const sc = $("#scrim");
  if (!sc || sc.classList.contains("out")) return;
  sc.classList.add("out");                                      // quicker out than in
  setTimeout(() => sc.remove(), 160);
}

function toast(kind, title, body, actLabel, act) {
  clearTimeout(toastTimer);
  const host = $("#toastHost");
  host.innerHTML = `<div class="toast ${kind === "ok" ? "" : "warn"}" role="status" aria-live="polite">
    <span class="ic" aria-hidden="true">${kind === "ok" ? "✓" : "!"}</span>
    <div class="b"><strong>${esc(title)}</strong>${body ? `<span>${esc(body)}</span>` : ""}${actLabel ? `<button type="button" class="act" id="tAct">${esc(actLabel)}</button>` : ""}</div>
    <button type="button" class="btn-icon" id="tClose" aria-label="Dismiss notification">${I.x()}</button></div>`;
  $("#tClose").onclick = dismissToast;
  if (actLabel) $("#tAct").onclick = () => { dismissToast(); act(); };
  // 6 s on screen, paused while the pointer is on it or the window is hidden
  const el = host.firstElementChild;
  let left = 6000, since = 0;
  const arm = () => { since = Date.now(); toastTimer = setTimeout(() => (document.hidden ? (left = 2000, arm()) : dismissToast()), left); };
  el.onmouseenter = () => { clearTimeout(toastTimer); left = Math.max(left - (Date.now() - since), 1500); };
  el.onmouseleave = arm;
  arm();
}

function dismissToast() {
  clearTimeout(toastTimer);
  const el = $("#toastHost .toast");
  if (!el || el.classList.contains("out")) return;
  el.classList.add("out");                                      // fades and drops 6 px, then goes
  setTimeout(() => el.remove(), 160);
}

// ===================================================================== results
const mag = (c) => c.re.map((r, i) => Math.hypot(r, c.im[i]));
const dB = (c) => mag(c).map((m) => 20 * Math.log10(m));
const phs = (c) => c.re.map((r, i) => (Math.atan2(c.im[i], r) * 180) / Math.PI);
const ser = (x, y, color, w, dash, label, extra) => Object.assign({ x, y, color, w, dash: dash || "none", label }, extra || {});

async function renderResults() {
  const host = $("#results");
  const r = selRun();
  if (!r) {
    host.innerHTML = `<div class="noresults">${I.chart}<h2>No results yet</h2><p>Finish the setup steps and press Run simulation. Results open here when the run finishes.</p>
      <div style="display:flex;gap:8px"><button type="button" class="btn btn-pri" id="nrSolve" ${geomOk() ? "" : "disabled"} style="height:36px;padding:0 16px">Go to Solve</button>
      ${S.defaults.example ? `<button type="button" class="btn btn-sec" id="nrEx" style="height:36px;padding:0 16px">Load example project</button>` : ""}</div></div>`;
    $("#nrSolve").onclick = () => goStep(6);
    if ($("#nrEx")) $("#nrEx").onclick = () => loadExample(true);
    return;
  }
  if (S.cmpOn) return renderCompare(host, { S, getRun, runColor, rerender: renderAll });
  if (S.joinOn) return renderJoin(host, { S, getRun, runColor, rerender: renderAll });
  const d = await getRun(r.id);
  if (selRun()?.id !== r.id) return;
  if (d.kind === "floquet") return renderFloquet(host, d, r);
  const s = d.settings, sm = r.summary, f = d.freq_ghz, red = d.rcs ? d.rcs.reduction_dB : null;
  const iBest = red ? red.indexOf(Math.min(...red)) : -1, A = d.A;
  const chk = sm.check_max_dgamma;
  const files = r.files || [];
  const s2p = files.find((x) => x.endsWith(".s2p") || x.endsWith(".s1p")), one = d.ports === 1;
  const fUrl = (n) => `/api/runs/${r.id}/files/${encodeURIComponent(n)}`;
  const k = (cls, label, value, note, extra = "") =>
    `<div class="kpi ${cls}" role="listitem"><div class="k">${label}</div><div class="vrow">${extra}<span class="v ${value.length > 12 ? "sm" : ""}">${value}</span></div><div class="d">${note}</div></div>`;
  host.innerHTML = `${runBar(r)}
    <div class="res-head">
      <div style="min-width:0"><div class="eyebrow">Simulation results · ${one ? "one-port waveguide" : "two-port waveguide"}</div><div class="res-title"><span class="sw" style="background:${runColor(r.id)}"></span><h1>${esc(r.label)}</h1>
        <span class="chip-ok">${I.check("#059669", 12)}Finished</span></div>
        <div class="res-meta">${esc(d.shape)} · ${esc(d.materials_text || "ε = " + epsStr(s.eps_solid[0], s.eps_solid[1]))} · ${esc(d.describe || d.thickness_mm.toFixed(3) + " mm")} · ${s.a_mm}×${s.b_mm} mm guide · ${r.created.replace("T", " ").slice(0, 16)}</div></div>
      <div class="exports" role="group" aria-label="Export">
        <a class="btn btn-sec" href="${fUrl("results.xlsx")}"><span class="sq" style="background:#059669"></span>Excel</a>
        <a class="btn btn-sec" href="${fUrl("results.png")}"><span class="sq" style="background:#2563EB"></span>Figure</a>
        ${files.includes("RCS.png") ? `<a class="btn btn-sec" href="${fUrl("RCS.png")}"><span class="sq" style="background:#D97706"></span>RCS figure</a>` : ""}
        ${s2p ? `<a class="btn btn-sec" href="${fUrl(s2p)}"><span class="sq" style="background:#7C3AED"></span>Touchstone ${one ? ".s1p" : ".s2p"}</a>` : ""}
        <button type="button" class="btn btn-sec" id="xFigs" title="Save a PNG of every chart on this page into the run folder (figures\\)"><span class="sq" style="background:#0D9488"></span>Save figures</button><button type="button" class="btn btn-sec" id="xTrain" title="Write the training data of this run into its folder: training_run.csv, training_spectra.csv and training_card.json"><span class="sq" style="background:#7C3AED"></span>Training data</button><a class="btn btn-sec" href="/api/runs/${encodeURIComponent(r.id)}/report?fmt=docx" title="Report with key results, an auto-written Methods paragraph, figures, settings and references (editable Word)"><span class="sq" style="background:#1D4ED8"></span>Report .docx</a><a class="btn btn-sec" href="/api/runs/${encodeURIComponent(r.id)}/report?fmt=pdf" title="The same report as PDF"><span class="sq" style="background:#B91C1C"></span>Report PDF</a><button type="button" class="btn btn-sec" id="xFolder"><span class="sq" style="background:#94A3B8"></span>Open folder</button></div>
    </div>
    ${notesBox(r)}
    <div class="kpis" role="list" aria-label="Key results">
      ${k("", "Reflectance R", sm.R_mean.toFixed(3), `|S₁₁|², band mean${barNote(d.uncertainty?.R)}`)}
      ${one ? k("", "Best return loss", `${Math.max(...d.RL_dB).toFixed(1)} dB`, `at ${f[d.RL_dB.indexOf(Math.max(...d.RL_dB))].toFixed(2)} GHz · one-port, metal-backed`)
        : k("", "Transmittance T", sm.T_mean.toFixed(3), `|S₂₁|², band mean${barNote(d.uncertainty?.T)}`)}
      ${k("accent", "Absorbance A", sm.A_mean.toFixed(3), `${Math.min(...A).toFixed(3)} – ${Math.max(...A).toFixed(3)} over the band${barNote(d.uncertainty?.A)}`)}
      ${sm.eps_eff_mid ? k("", `ε<sub>eff</sub> @ ${sm.f_mid_ghz.toFixed(1)} GHz`, epsStr(sm.eps_eff_mid[0], sm.eps_eff_mid[1]),
          (one ? "one-port (short-circuited line), μ = 1" : sm.hs ? `HS bounds ${sm.hs[0].toFixed(2)}–${sm.hs[1].toFixed(2)}` : "NRW of the whole sample") + barNote(d.uncertainty?.eps1?.[Math.floor(f.length / 2)]))
        : sm.layers_mid ? k("", `Layers @ ${sm.f_mid_ghz.toFixed(1)} GHz`, `${sm.layers_mid.length} layers`,
          sm.layers_mid.map((L) => `${esc(L.name)}: ε′ ${L.eps[0].toFixed(2)}${L.mu[0] !== 1 || L.mu[1] !== 0 ? ` μ′ ${L.mu[0].toFixed(2)}` : ""}`).join(" · "))
        : k("", "ε<sub>eff</sub>", "n/a", "partial object, not a slab")}
      ${sm.mu_eff_mid ? k("", `μ<sub>eff</sub> @ ${sm.f_mid_ghz.toFixed(1)} GHz`, epsStr(sm.mu_eff_mid[0], sm.mu_eff_mid[1]), `magnetic sample · NRW${barNote(d.uncertainty?.mu1?.[Math.floor(f.length / 2)])}`) : ""}
      ${red ? k("amber", "Best RCS reduction", `${fmtNum(red[iBest], 2)} dB`, `at ${f[iBest].toFixed(2)} GHz, ${s.panel_mm[0]}×${s.panel_mm[1]} mm plate`)
        : one ? k("", "RCS", "n/a", "needs ε<sub>eff</sub> of one full-width non-magnetic layer")
        : k("", "SE total, band mean", `${(d.SE_T_dB.reduce((x, y) => x + y, 0) / d.SE_T_dB.length).toFixed(2)} dB`, "−20 log|S₂₁| · RCS n/a")}
      ${one ? k("", "Full-wave check", "built in", "the one-port run is the sample on metal") : chk != null ? k(chk < 0.05 ? "ok" : "bad", "Full-wave check", chk.toFixed(3), `max |ΔΓ|, sample vs ε<sub>eff</sub> · ${chk < 0.05 ? "pass" : "review"}`, chk < 0.05 ? I.okCircle(18) : I.warn(18))
        : k("", "Full-wave check", red ? "off" : "n/a", red ? "enable it in RCS setup" : "needs a full-width sample")}
      ${k("", "Problem size", `${Math.round(d.unknowns / 1000)}k`, `unknowns · ${d.mesher && d.mesher !== "gmsh" ? `${(d.tets / 1000).toFixed(d.tets < 1e4 ? 1 : 0)}k ${d.elements} · ` : ""}${d.elapsed_s < 90 ? Math.round(d.elapsed_s) + " s" : (d.elapsed_s / 60).toFixed(1) + " min"}`)}
    </div>
    ${(d.notes || []).length ? `<div class="info" style="margin:0 0 4px">${I.info}<div style="display:flex;flex-direction:column;gap:3px">${d.notes.map((n) => `<span>${esc(n)}</span>`).join("")}</div></div>` : ""}
    ${healthBox(d)}
    ${d.watertight === false ? `<div class="alert warn" style="margin:0 0 4px"><strong>Open (non-watertight) surface</strong><span>Voxelized with a 3-axis majority vote. Check the meshed solid fraction (${(d.filled * 100).toFixed(1)} % of the sample box) against your design.</span></div>` : ""}
    <section class="sec" aria-labelledby="pr-wg"><div class="sec-h"><h2 id="pr-wg">Waveguide${one ? " (one-port, metal-backed)" : ""}: S-parameters and power balance</h2><span>Hover a chart for values · chips switch the view</span></div>
      <div class="charts"><figure id="c-smag"></figure><figure id="c-phase"></figure><figure id="c-power"></figure><figure id="c-eps"></figure></div></section>
    <div id="res-val" class="va-embed"></div>
    <div id="res-gap"></div>
    <div id="res-tdr"></div>
    ${constSection(d)}
    ${rlSection(d)}
    ${deltaSection(d)}
    ${seSection(d)}
    ${lossSection(d)}
    ${coleSection(d)}
    ${smithSection(d)}
    ${d.rcs ? `<section class="sec" aria-labelledby="pr-rcs"><div class="sec-h"><h2 id="pr-rcs">Radar cross section: coated metal plate (physical optics)</h2></div>
      <div class="charts"><figure id="c-rcsf"></figure><figure id="c-rcsred"></figure><figure id="c-rcsang"></figure><figure id="c-rcsredang"></figure></div>
      ${polarFigure()}</section>` : ""}`;
  $("#xFolder").onclick = openFolder;
  bindRunBar();
  setPol(S.flPol);
  drawResultCharts(d, r);
  drawConst(d, r.id);
  drawRL(d, r.id);
  drawDelta(d, r.id);
  drawSE(d, r.id);
  drawLoss(d, r.id);
  drawCole(d, r.id);
  drawSmith(d, r.id);
  drawPolarRCS(d, r.id);
  renderAnalysis(host, d, r, { S, api, post });
  renderValidationCard($("#res-val"), { api, post, toast, log }, d, r.id);
  drawGapSection($("#res-gap"), d, r.id, { post, toast });
  drawTDR($("#res-tdr"), d, r.id, { api, toast });
}

function drawEpsChart(d, f, FX, slug) {
  if (!d.eps1 && d.layers) {
    const Ls = d.layers.filter((L) => L.name !== "air spacer"), cols = [C.teal, C.amber, C.violet, C.blue, C.pink, C.grey];
    const mag = (L) => L.mu.re.some((v, i) => v !== 1 || L.mu.im[i] !== 0);
    const series = Ls.map((L, i) => ser(f, L.eps.re, cols[i % cols.length], 2.2, "", `ε′ ${L.name}`));
    Ls.forEach((L, i) => { if (mag(L)) series.push(ser(f, L.mu.re, cols[i % cols.length], 1.6, "5 4", `μ′ ${L.name}`)); });
    const all = series.flatMap((x) => x.y);
    chartCard($("#c-eps"), {
      title: "Effective parameters of each layer", sub: "Each layer homogenized alone (NRW) · ε′ solid, μ′ dashed", x: FX, plotH: 200,
      y: Object.assign(niceAxis(0, Math.max(...all) * 1.15, 6, { zeroMin: true }), { unit: "", tipDec: 3 }),
      series, file: `${slug}_layers.png`,
    });
    return;
  }
  if (!d.eps1 && d.ports === 1) {
    chartCard($("#c-eps"), {
      title: "Return loss", sub: "−20 log|S₁₁| · one-port, metal-backed", x: FX, plotH: 200,
      y: Object.assign(niceAxis(0, Math.max(...d.RL_dB) * 1.1 || 1, 5, { zeroMin: true }), { unit: " dB", tipDec: 2 }),
      series: [ser(f, d.RL_dB, C.teal, 2.4, "", "Return loss")], file: `${slug}_return_loss.png`,
    });
    return;
  }
  if (!d.eps1) {
    const se = [].concat(d.SE_T_dB, d.SE_R_dB, d.SE_A_dB);
    chartCard($("#c-eps"), {
      title: "Shielding effectiveness", sub: "SE total = SE reflection + SE absorption · dB", x: FX, plotH: 200,
      y: Object.assign(niceAxis(Math.min(0, ...se), Math.max(...se) * 1.1 || 1, 5, { zeroMin: true }), { unit: " dB", tipDec: 2 }),
      series: [ser(f, d.SE_T_dB, C.blue, 2.4, "", "SE total"), ser(f, d.SE_R_dB, C.violet, 2, "6 4", "SE reflection"), ser(f, d.SE_A_dB, C.teal, 2, "", "SE absorption")],
      file: `${slug}_se.png`,
    });
    return;
  }
  const er = d.eps1.re, ei = d.eps1.im.map((v) => -v);
  // plain NRW (shown when the iterative fit differs): its spikes at the half-wave resonances are clipped to the chart
  const clip = (ref) => { const top = Math.max(...ref) * 1.6; return (v) => (v == null ? NaN : Math.min(Math.max(v, 0), top)); };
  chartCard($("#c-eps"), {
    title: "Effective permittivity", sub: d.ports === 1 ? "One-port, short-circuited line (μ = 1) · ε′ left, ε″ right" : `${d.mu1 || !("eps1_nrw" in d) ? "NRW extraction" : "Iterative fit of S₁₁ and S₂₁ (μ = 1), seeded by NRW"} · ε′ left axis, ε″ right axis${d.eps1_nrw ? " · grey dashed: plain NRW" : ""}${d.eps1_gap ? " · amber: corrected for the side gaps" : ""}`, x: FX, plotH: 200,
    y: Object.assign(niceAxis(0, Math.max(...er, d.hs ? d.hs[1] : 0, ...(d.mu1 ? d.mu1.re : []), ...(d.eps1_gap ? d.eps1_gap.re.filter(Number.isFinite) : [])) * 1.1, 6, { zeroMin: true }), { unit: "", tipDec: 3 }),
    y2: niceAxis(0, Math.max(...ei, ...(d.mu1 ? d.mu1.im.map((v) => -v) : []), 0.01) * 1.3, 6, { zeroMin: true }),
    band: d.hs ? { lo: d.hs[0], hi: d.hs[1], label: "Hashin–Shtrikman bounds (ε′)" } : undefined,
    series: [ser(f, er, C.teal, 2.4, "", "ε′ (left)"), ser(f, ei, C.violet, 2.2, "", "ε″ (right)", { axis: 2 }),
      ...(d.mu1 ? [ser(f, d.mu1.re, C.blue, 2, "5 4", "μ′ (left)"), ser(f, d.mu1.im.map((v) => -v), C.pink, 1.8, "5 4", "μ″ (right)", { axis: 2 })] : []),
      ...(d.eps1_nrw ? [ser(f, d.eps1_nrw.re.map(clip(er)), C.grey, 1.4, "4 3", "ε′ plain NRW (left)")] : []),
      ...(d.eps1_gap ? [ser(f, d.eps1_gap.re.map((v) => v ?? NaN), C.amber, 2.2, "", "ε′ gap-corrected (left)"), ser(f, d.eps1_gap.im.map((v) => (v == null ? NaN : -v)), C.amber, 1.8, "6 3", "ε″ gap-corrected (right)", { axis: 2 })] : [])],
    file: `${slug}_eps.png`,
  });
}

function drawResultCharts(d, r) {
  const f = d.freq_ghz, FX = freqAxis(f), slug = r.id;
  const lin = S.smag === "Linear";
  const sv = (c) => (lin ? mag(c) : dB(c));
  const one = d.ports === 1, allS = one ? sv(d.S11) : [].concat(sv(d.S11), sv(d.S21), sv(d.S12), sv(d.S22));
  chartCard($("#c-smag"), {
    title: "S-parameter magnitude", sub: `${one ? "One-port, metal-backed" : "Two-port"}, TE₁₀ · ${lin ? "linear |S|" : "dB"}`, x: FX, plotH: 200,
    y: lin ? { min: 0, max: 1, step: 0.2, dec: 1, unit: "", tipDec: 3 } : Object.assign(niceAxis(Math.min(...allS), 0, 5, { zeroMax: true }), { unit: " dB", tipDec: 2 }),
    chips: { labels: ["dB", "Linear"], cur: S.smag, onPick: (v) => { S.smag = v; drawResultCharts(d, r); } },
    series: one ? [ser(f, sv(d.S11), C.teal, 2.2, "", "|S₁₁| (sample on metal)")]
      : [ser(f, sv(d.S11), C.teal, 2.2, "", "|S₁₁|"), ser(f, sv(d.S22), C.violet, 1.6, "6 4", "|S₂₂|"), ser(f, sv(d.S21), C.blue, 2.2, "", "|S₂₁|"), ser(f, sv(d.S12), C.sky, 1.6, "2 3", "|S₁₂|")],
    file: `${slug}_sparams.png`,
  });
  chartCard($("#c-phase"), {
    title: "S-parameter phase", sub: `${one ? "One-port, metal-backed" : "Two-port"}, TE₁₀ · degrees, wrapped to ±180°`, x: FX, plotH: 200,
    y: { min: -180, max: 180, step: 90, dec: 0, unit: "°", tipDec: 1 },
    series: one ? [ser(f, phs(d.S11), C.teal, 2, "", "∠S₁₁", { jump: true })]
      : [ser(f, phs(d.S11), C.teal, 2, "", "∠S₁₁", { jump: true }), ser(f, phs(d.S22), C.violet, 1.6, "6 4", "∠S₂₂", { jump: true }),
      ser(f, phs(d.S21), C.blue, 2, "", "∠S₂₁", { jump: true }), ser(f, phs(d.S12), C.sky, 1.6, "2 3", "∠S₁₂", { jump: true })],
    file: `${slug}_phase.png`,
  });
  chartCard($("#c-power"), {
    title: "Power balance", sub: one ? "R = |S₁₁|², A = 1 − R (metal short: no transmission)" : "R = |S₁₁|², T = |S₂₁|², A = 1 − R − T", x: FX, plotH: 200,
    y: { min: 0, max: 1, step: 0.2, dec: 1, unit: "", tipDec: 3 },
    series: one ? [ser(f, d.R, C.blue, 2, "", "Reflectance R"), ser(f, d.A, C.teal, 2.8, "", "Absorbance A")]
      : [ser(f, d.R, C.blue, 2, "", "Reflectance R"), ser(f, d.T, C.violet, 2, "", "Transmittance T"), ser(f, d.A, C.teal, 2.8, "", "Absorbance A")],
    file: `${slug}_power.png`,
  });
  drawEpsChart(d, f, FX, slug);
  if (!d.rcs) return;
  const bare = d.rcs.bare_dBsm, coated = d.rcs.coated_dBsm;
  chartCard($("#c-rcsf"), {
    title: "Monostatic RCS vs frequency", sub: `Normal incidence · ${d.settings.panel_mm[0]}×${d.settings.panel_mm[1]} mm plate · dBsm`, x: FX, plotH: 200,
    y: Object.assign(niceAxis(Math.min(...coated, ...bare) - 1, Math.max(...bare) + 1), { unit: " dBsm", tipDec: 2 }),
    series: [ser(f, bare, C.grey, 2, "", "Bare plate"), ser(f, coated, C.amber, 2.6, "", "Coated plate")],
    file: `${slug}_rcs_f.png`,
  });
  const red = d.rcs.reduction_dB, series = [ser(f, red, C.amber, 2.6, "", "Physical optics (normal incidence)")];
  let lo = Math.min(...red);
  if (d.check) {
    const fc = d.check.freq_ghz || f, gF = dB(d.check.gamma_fem), gM = dB(d.check.gamma_model);  // older runs: check at every frequency
    const th = d.check.bounce_deg;
    series.push(ser(fc, gF, C.amber2, 1.6, "5 4", `Full-wave check: sample on metal (TE ${Math.round(th[0])}°→${Math.round(th[th.length - 1])}°)`, { marker: true }));
    series.push(ser(fc, gM, C.grey, 1.4, "2 3", (d.layers && d.layers.length > 1 ? "Same, layer-stack model" : "Same, homogeneous ε_eff model")));
    lo = Math.min(lo, ...gF, ...gM);
  }
  chartCard($("#c-rcsred"), {
    title: "RCS reduction vs frequency", sub: "Coated − bare, dB · check: compare the two dashed curves (same waveguide setup)", x: FX, plotH: 200,
    y: Object.assign(niceAxis(lo, 0, 6, { zeroMax: true }), { unit: " dB", tipDec: 2 }),
    series, file: `${slug}_rcs_reduction.png`,
  });
  const pats = Object.keys(d.rcs.patterns), labels = pats.map((p) => `${p} GHz`);
  S.pat = Math.min(S.pat, pats.length - 1);
  const ang = d.rcs.angles, AX = angleAxis(Math.max(...ang));
  const drawAng = () => {
    const P = d.rcs.patterns[pats[S.pat]], peak = Math.max(...P.bare);
    chartCard($("#c-rcsang"), {
      title: "RCS vs angle", sub: `${d.settings.panel_mm[0]}×${d.settings.panel_mm[1]} mm plate · monostatic · dBsm at ${labels[S.pat]}`, x: AX, plotH: 200,
      y: Object.assign(niceAxis(peak - 45, peak + 2), { unit: " dBsm", tipDec: 1 }),
      chips: { labels, cur: labels[S.pat], onPick: (v) => { S.pat = labels.indexOf(v); drawAng(); } },
      series: [ser(ang, P.bare, C.grey, 1.3, "", "Bare plate"), ser(ang, P.te, C.amber, 1.7, "", "Coated · TE"), ser(ang, P.tm, C.amber2, 1.4, "5 3", "Coated · TM")]
        .filter((s) => !(S.flPol === "TE" && s.label.endsWith("TM")) && !(S.flPol === "TM" && s.label.endsWith("TE"))),
      file: `${slug}_rcs_angle_${pats[S.pat]}GHz.png`,
    });
  };
  drawAng();
  const cols = [C.teal, C.amber, C.violet, C.blue, C.pink];
  const red2 = [];
  let lo2 = 0;
  pats.forEach((p, i) => {
    const P = d.rcs.patterns[p];
    const te = P.te.map((v, j) => v - P.bare[j]), tm = P.tm.map((v, j) => v - P.bare[j]);
    lo2 = Math.min(lo2, ...te, ...tm);
    if (S.flPol !== "TM") red2.push(ser(ang, te, cols[i % cols.length], 2, "", `${p} GHz TE`));
    if (S.flPol !== "TE") red2.push(ser(ang, tm, cols[i % cols.length], 1.6, S.flPol === "TM" ? "" : "5 4", `${p} GHz TM`));
  });
  chartCard($("#c-rcsredang"), {
    title: "RCS reduction vs angle", sub: `${S.flPol === "TE" || S.flPol === "TM" ? S.flPol : "TE solid · TM dashed"} · dB`, x: AX, plotH: 200,
    y: Object.assign(niceAxis(lo2, 0, 6, { zeroMax: true }), { unit: " dB", tipDec: 2 }),
    series: red2, file: `${slug}_rcs_reduction_angle.png`,
  });
}

init().catch((e) => { console.error(e); log("ERR", "Start-up failed: " + e.message); });
