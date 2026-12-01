// ShapeSpro validation: a waveguide run against VNA measurements of the printed sample (ASME V&V 20 style).
//
// Measured files (Touchstone .s1p/.s2p, or CSV) are parsed here; several files are repeat samples. Their reference
// planes can be moved onto the sample faces (holder longer than the sample, TRL in the empty holder):
//   S11 ← S11·e^{+j2βL1}, S22 ← S22·e^{+j2βL2}, S21, S12 ← S·e^{+jβ(L1+L2)},  β = √(k0² − (π/a)²)   (e^{+jωt})
// The comparison is made at the simulated frequencies (the measurement is interpolated), quantity by quantity:
//   E = S − D,  u_val = √(u_num² + u_input² + u_D²),  validated where |E| ≤ k·u_val
// u_num: the run's mesh-convergence GCI (if it has one); u_D: the instrument uncertainty combined with the spread
// of the repeat samples; u_input: the user's model / input uncertainty (ε of the filament, printing tolerance).
// Measured ε_eff comes from the server's NRW (the solver's own code). Data are kept per run on the server.

import { chartCard, niceAxis, freqAxis } from "./charts.js";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (t) => String(t ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const C0 = 299792458, LN10 = Math.LN10;
const SAMPLE_COLS = ["#94A3B8", "#A78BFA", "#7DD3FC", "#FDBA74", "#86EFAC", "#F9A8D4"];
const SIM = "#C1121F", MEAS = "#111827";

// quantities compared; u: default instrument uncertainty (units of the quantity; % for ε)
const Q2 = [
  { key: "S11_dB", label: "|S₁₁| (dB)", unit: "dB", u: 0.2, gci: "S11_dB" },
  { key: "S21_dB", label: "|S₂₁| (dB)", unit: "dB", u: 0.1, gci: "S21_dB" },
  { key: "S21_deg", label: "∠S₂₁ (°)", unit: "°", u: 1, gci: "S21_phase", wrap: true },
  { key: "R", label: "R = |S₁₁|²", unit: "", derived: true },
  { key: "T", label: "T = |S₂₁|²", unit: "", derived: true },
  { key: "A", label: "A = 1 − R − T", unit: "", derived: true, gci: "A" },
  { key: "eps_r", label: "ε′ (NRW)", unit: "", u: 2, rel: true, gci: "eps_r" },
  { key: "eps_i", label: "ε″ (NRW)", unit: "", u: 5, rel: true, gci: "eps_i" },
];
const Q1 = [
  { key: "S11_dB", label: "|S₁₁| (dB)", unit: "dB", u: 0.2, gci: "S11_dB" },
  { key: "S11_deg", label: "∠S₁₁ (°)", unit: "°", u: 1, gci: "S11_phase", wrap: true },
  { key: "R", label: "R = |S₁₁|²", unit: "", derived: true },
  { key: "A", label: "A = 1 − R", unit: "", derived: true, gci: "A" },
];

const V = { run: null, data: null, files: [], opts: null, q: "S11_dB", eps: {}, saveT: null, msg: "", setupOpen: false };
let X = null;

const defaults = () => ({ L1: 0, L2: 0, d_mm: null, gx: 0, gy: 0, k: 2, inst: {}, input: {} });

// ------------------------------------------------------------------ complex helpers
const cmul = (a, b) => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
const cexpj = (ph) => [Math.cos(ph), Math.sin(ph)];
const mag = (z) => Math.hypot(z[0], z[1]);
const dB = (z) => 20 * Math.log10(Math.max(mag(z), 1e-12));
const deg = (z) => Math.atan2(z[1], z[0]) * 180 / Math.PI;
const wrap180 = (x) => ((x + 180) % 360 + 360) % 360 - 180;

// ------------------------------------------------------------------ parsing
// Touchstone v1 (and the data block of v2): "# <unit> S <MA|DB|RI> R <z0>", data f + n² pairs (2-port: 11 21 12 22)
function parseTouchstone(text, name) {
  const n = /\.s(\d)p$/i.test(name) ? +name.match(/\.s(\d)p$/i)[1] : null;
  let unit = 1e9, fmt = "MA";
  const nums = [];
  for (let line of text.split(/\r?\n/)) {
    line = line.replace(/!.*$/, "").trim();
    if (!line) continue;
    if (line.startsWith("#")) {
      const t = line.slice(1).trim().toUpperCase().split(/\s+/);
      for (const w of t) {
        if (["HZ", "KHZ", "MHZ", "GHZ"].includes(w)) unit = { HZ: 1, KHZ: 1e3, MHZ: 1e6, GHZ: 1e9 }[w];
        if (["MA", "DB", "RI"].includes(w)) fmt = w;
        if (["Y", "Z", "H", "G"].includes(w)) throw new Error("only S-parameter files are supported");
      }
      continue;
    }
    if (line.startsWith("[")) continue;                                // Touchstone 2 keywords
    for (const w of line.split(/[\s,]+/)) if (w) nums.push(parseFloat(w));
  }
  const ports = n || (nums.length % 9 === 0 ? 2 : 1);
  if (ports > 2) throw new Error("only 1- and 2-port files are supported");
  const per = 1 + 2 * ports * ports;
  if (nums.length < per * 2 || nums.some((v) => !Number.isFinite(v))) throw new Error("no S-parameter data found");
  const conv = (a, b) => (fmt === "RI" ? [a, b] : fmt === "DB" ? [Math.pow(10, a / 20) * Math.cos(b * Math.PI / 180), Math.pow(10, a / 20) * Math.sin(b * Math.PI / 180)]
    : [a * Math.cos(b * Math.PI / 180), a * Math.sin(b * Math.PI / 180)]);
  const f = [], S = { S11: [], S21: [], S12: [], S22: [] };
  for (let i = 0; i + per <= nums.length; i += per) {
    f.push(nums[i] * unit / 1e9);
    const p = (k) => conv(nums[i + 1 + 2 * k], nums[i + 2 + 2 * k]);
    S.S11.push(p(0));
    if (ports === 2) { S.S21.push(p(1)); S.S12.push(p(2)); S.S22.push(p(3)); }
  }
  return { f, S: ports === 2 ? S : { S11: S.S11 }, ports };
}

// CSV with a header naming the columns: freq (Hz/MHz/GHz), and for each S: re/im, or dB/mag with deg/phase
function parseCSV(text) {
  const lines = text.split(/\r?\n/).map((l) => l.trim()).filter((l) => l && !/^[#!]/.test(l));
  const sep = lines[0].includes("\t") ? "\t" : lines[0].includes(";") ? ";" : ",";
  const head = lines[0].split(sep).map((h) => h.trim().toLowerCase().replace(/[()[\]"]/g, ""));
  const rows = lines.slice(1).map((l) => l.split(sep).map((v) => parseFloat(v))).filter((r) => r.every(Number.isFinite));
  const col = (re) => head.findIndex((h) => re.test(h));
  const fi = col(/^f|freq/);
  if (fi < 0 || !rows.length) throw new Error("CSV needs a header with a frequency column and S-parameter columns");
  const fh = head[fi], fmax = Math.max(...rows.map((r) => r[fi]));
  const fu = /ghz/.test(fh) ? 1 : /mhz/.test(fh) ? 1e-3 : /hz/.test(fh) ? 1e-9 : fmax > 1e6 ? 1e-9 : fmax > 1e3 ? 1e-3 : 1;
  const S = {};
  for (const s of ["11", "21", "12", "22"]) {
    const has = (k) => col(new RegExp(`s_?${s}.*${k}|${k}.*s_?${s}`));
    const re = has("(re|real)"), im = has("(im|imag)"), db = has("(db|log)"), lin = has("(mag|lin|abs)"), ph = has("(deg|ang|phase|pha)");
    let get = null;
    if (re >= 0 && im >= 0) get = (r) => [r[re], r[im]];
    else if ((db >= 0 || lin >= 0) && ph >= 0) get = (r) => { const m = db >= 0 ? Math.pow(10, r[db] / 20) : r[lin], a = r[ph] * Math.PI / 180; return [m * Math.cos(a), m * Math.sin(a)]; };
    if (get) S[`S${s}`] = rows.map(get);
  }
  if (!S.S11) throw new Error("no S11 columns found (need S11 re/im, or S11 dB/mag and S11 phase)");
  return { f: rows.map((r) => r[fi] * fu), S, ports: S.S21 ? 2 : 1 };
}

// ------------------------------------------------------------------ measurement processing
function shifted(file, a_mm) {
  const { L1, L2 } = V.opts, a = a_mm * 1e-3;
  const S = file.swap && file.S.S22 ? { S11: file.S.S22, S22: file.S.S11, S21: file.S.S12, S12: file.S.S21 } : file.S;
  if (!L1 && !L2) return S;
  const beta = file.f.map((fg) => { const k0 = 2 * Math.PI * fg * 1e9 / C0, kc = Math.PI / a; return Math.sqrt(Math.max(k0 * k0 - kc * kc, 0)); });
  const out = {};
  for (const [k, arr] of Object.entries(S)) {
    const L = k === "S11" ? 2 * L1 : k === "S22" ? 2 * L2 : L1 + L2;
    out[k] = arr.map((z, i) => cmul(z, cexpj(beta[i] * L * 1e-3)));
  }
  return out;
}

function interpC(fx, arr, f) {                                          // complex, linear in re and im; NaN outside
  if (f < fx[0] - 1e-9 || f > fx[fx.length - 1] + 1e-9) return [NaN, NaN];
  let i = 1;
  while (i < fx.length - 1 && fx[i] < f) i++;
  const t = (f - fx[i - 1]) / (fx[i] - fx[i - 1] || 1);
  return [arr[i - 1][0] + t * (arr[i][0] - arr[i - 1][0]), arr[i - 1][1] + t * (arr[i][1] - arr[i - 1][1])];
}
function interpR(fx, y, f) {
  if (f < fx[0] - 1e-9 || f > fx[fx.length - 1] + 1e-9) return NaN;
  let i = 1;
  while (i < fx.length - 1 && fx[i] < f) i++;
  const t = (f - fx[i - 1]) / (fx[i] - fx[i - 1] || 1);
  return y[i - 1] == null || y[i] == null ? NaN : y[i - 1] + t * (y[i] - y[i - 1]);
}

// the quantities of one S set (simulated or measured) at frequency index i
function qOf(S, i, one) {
  const s11 = S.S11[i], r = mag(s11) ** 2;
  const o = { S11_dB: dB(s11), S11_deg: deg(s11), R: r };
  if (!one && S.S21) {
    const s21 = S.S21[i], t = mag(s21) ** 2;
    Object.assign(o, { S21_dB: dB(s21), S21_deg: deg(s21), T: t, A: 1 - r - t });
  } else o.A = 1 - r;
  return o;
}

// ε of the measured sample: NRW on the right phase branch, the iterative fit (μ = 1) and, for a sample that did not
// fill the holder, the air-gap correction (femsolver.nrw on the server, the same as the solver's)
async function measuredEps(file, a_mm, b_mm, d_mm, magnetic) {
  const gx = V.opts.gx || 0, gy = V.opts.gy || 0;
  const key = `${file.id}|${V.opts.L1}|${V.opts.L2}|${d_mm}|${gx}|${gy}|${file.swap ? 1 : 0}`;
  if (V.eps[key]) return V.eps[key];
  const S = shifted(file, a_mm);
  if (!S.S21) return null;
  const r = await X.post("/api/validation/nrw", { f_ghz: file.f, s11: S.S11, s21: S.S21, d_mm, a_mm, b_mm, magnetic, gap_x_mm: gx, gap_y_mm: gy });
  V.eps[key] = r;
  return r;
}

// ------------------------------------------------------------------ comparison
async function compare() {
  const d = V.data, one = d.ports === 1, Q = one ? Q1 : Q2, f = d.freq_ghz, a = d.settings.a_mm;
  const d_mm = V.opts.d_mm || d.thickness_mm, magnetic = !!d.mu1, k = V.opts.k;
  const simS = { S11: d.S11.re.map((v, i) => [v, d.S11.im[i]]), S21: d.S21 ? d.S21.re.map((v, i) => [v, d.S21.im[i]]) : null };
  const sim = f.map((_, i) => {
    const o = qOf(simS, i, one);
    o.A = d.A[i];                                                    // the solver's own A
    if (d.eps1) { o.eps_r = d.eps1.re[i]; o.eps_i = -d.eps1.im[i]; }
    return o;
  });
  const files = V.files.filter((x) => x.include);
  const perFile = [];
  for (const file of files) {
    const S = shifted(file, a);
    const at = f.map((fg) => { const o = {}; for (const [key, arr] of Object.entries(S)) o[key] = interpC(file.f, arr, fg); return o; });
    const q = at.map((s) => (Number.isFinite(s.S11[0]) ? qOf({ S11: [s.S11], S21: s.S21 ? [s.S21] : null }, 0, one || !s.S21) : null));
    if (!one && S.S21) {
      try {
        const e = await measuredEps(file, a, d.settings.b_mm, d_mm, magnetic);
        if (e) f.forEach((fg, i) => { if (q[i]) { q[i].eps_r = interpR(file.f, e.eps.re, fg); q[i].eps_i = -interpR(file.f, e.eps.im, fg); } });
      } catch (err) { V.msg = `NRW of ${file.name} failed: ${err.message}`; }
    }
    perFile.push({ file, S, q });
  }
  const conv = d.convergence?.quantities || {};
  const rows = Q.map((qd) => {
    const out = { qd, sim: [], mean: [], sd: [], n: [], uNum: [], uD: [], uIn: [], uVal: [], E: [], pass: [] };
    f.forEach((fg, i) => {
      const s = sim[i][qd.key];
      let vals = perFile.map((p) => p.q[i]?.[qd.key]).filter((v) => Number.isFinite(v));
      let mean = NaN, sd = 0;
      if (vals.length) {
        if (qd.wrap) {                                               // phases: average around the simulated value
          const dv = vals.map((v) => wrap180(v - s));
          const md = dv.reduce((x, y) => x + y, 0) / dv.length;
          mean = wrap180(s + md);
          sd = dv.length > 1 ? Math.sqrt(dv.reduce((x, y) => x + (y - md) ** 2, 0) / (dv.length - 1)) : 0;
        } else {
          mean = vals.reduce((x, y) => x + y, 0) / vals.length;
          sd = vals.length > 1 ? Math.sqrt(vals.reduce((x, y) => x + (y - mean) ** 2, 0) / (vals.length - 1)) : 0;
        }
      }
      // instrument uncertainty
      const inst = V.opts.inst[qd.key] ?? qd.u;
      const uS = (key) => V.opts.inst[key] ?? Q.find((x) => x.key === key)?.u ?? 0;
      let uI;
      if (qd.key === "R") uI = sim[i].R * LN10 / 10 * uS("S11_dB");
      else if (qd.key === "T") uI = sim[i].T * LN10 / 10 * uS("S21_dB");
      else if (qd.key === "A") uI = Math.hypot(sim[i].R * LN10 / 10 * uS("S11_dB"), one ? 0 : (sim[i].T ?? 0) * LN10 / 10 * uS("S21_dB"));
      else uI = qd.rel ? Math.abs(mean) * (inst || 0) / 100 : inst || 0;
      const uD = Math.hypot(uI, sd);
      // numerical uncertainty: the run's GCI where it has one
      let uNum = 0;
      const g = conv[qd.gci]?.gci;
      if (g && g.length === f.length) uNum = g[i];
      else if (qd.key === "R" && conv.S11_dB?.gci?.length === f.length) uNum = sim[i].R * LN10 / 10 * conv.S11_dB.gci[i];
      else if (qd.key === "T" && conv.S21_dB?.gci?.length === f.length) uNum = sim[i].T * LN10 / 10 * conv.S21_dB.gci[i];
      const inp = V.opts.input[qd.key] || 0, uIn = qd.rel ? Math.abs(s) * inp / 100 : inp;
      const uVal = Math.sqrt(uNum ** 2 + uIn ** 2 + uD ** 2);
      const E = qd.wrap ? wrap180(s - mean) : s - mean;
      out.sim.push(s); out.mean.push(mean); out.sd.push(sd); out.n.push(vals.length);
      out.uNum.push(uNum); out.uD.push(uD); out.uIn.push(uIn); out.uVal.push(uVal); out.E.push(E);
      out.pass.push(Number.isFinite(E) ? Math.abs(E) <= k * uVal : null);
    });
    const ok = out.pass.filter((p) => p !== null);
    const Es = out.E.filter(Number.isFinite);
    out.nPts = ok.length;
    out.frac = ok.length ? ok.filter(Boolean).length / ok.length : NaN;
    out.rms = Es.length ? Math.sqrt(Es.reduce((x, y) => x + y * y, 0) / Es.length) : NaN;
    out.max = Es.length ? Math.max(...Es.map(Math.abs)) : NaN;
    out.mean_uval = ok.length ? out.uVal.filter((_, i) => out.pass[i] !== null).reduce((x, y) => x + y, 0) / ok.length : NaN;
    out.verdict = !ok.length ? "no data" : out.frac >= 0.9 ? "validated" : out.frac >= 0.6 ? "partly" : "not validated";
    return out;
  }).filter((r) => r.sim.some(Number.isFinite));
  return { rows, perFile, sim, f, one };
}

// the dip of |S11| (resonance / best match): simulated (parabola through the three points around the minimum)
// against each measured file on its own dense grid
function dips(res) {
  const d = V.data, f = d.freq_ghz;
  const s = f.map((_, i) => 20 * Math.log10(Math.max(Math.hypot(d.S11.re[i], d.S11.im[i]), 1e-12)));
  let i = s.indexOf(Math.min(...s)), fs = f[i], vs = s[i];
  const edge = i === 0 || i === f.length - 1;
  if (!edge) {
    const [y0, y1, y2] = [s[i - 1], s[i], s[i + 1]], h = f[i + 1] - f[i], den = y0 - 2 * y1 + y2;
    if (den > 0) { const dx = 0.5 * (y0 - y2) / den; fs = f[i] + dx * h; vs = y1 - 0.25 * (y0 - y2) * dx; }
  }
  const meas = res.perFile.map(({ file, S }) => {
    const m = S.S11.map(dB), j = m.indexOf(Math.min(...m));
    return { name: file.name, f: file.f[j], v: m[j], edge: j === 0 || j === m.length - 1 };
  });
  return { fs, vs, edge, meas, step: f[1] - f[0] };
}

// ------------------------------------------------------------------ UI (a section of the Results page of a waveguide run)
export async function renderValidationCard(host, ctx, d, want) {
  X = ctx;
  if (want !== V.run || !V.data) {
    host.innerHTML = `<div class="hint" style="padding:12px 0">Loading the measurements…</div>`;
    if (!(await load(want, d))) return;
  }
  if (host.isConnected) await runValidation(host);
}

async function load(want, d) {
  V.run = want; V.data = null; V.files = []; V.opts = defaults(); V.eps = {}; V.msg = "";
  const saved = await X.api(`/api/validation/${encodeURIComponent(want)}`).catch(() => ({}));
  if (V.run !== want) return false;
  V.data = d;
  V.files = saved.files || [];
  V.opts = Object.assign(defaults(), saved.opts || {});
  const st = d?.settings || {};                                     // gaps saved before they were checked: never send ones that leave no sample
  if ((st.a_mm && (V.opts.gx || 0) >= st.a_mm / 2) || (st.b_mm && (V.opts.gy || 0) >= st.b_mm / 2)) {
    V.msg = `The saved air gaps (${V.opts.gx} / ${V.opts.gy} mm per side) leave no room for a sample in the ${st.a_mm} × ${st.b_mm} mm guide, so they are ignored (0). Enter the real clearance in Reference planes and uncertainty budget.`;
    V.opts.gx = 0; V.opts.gy = 0;
  }
  return true;
}

function persist() {
  clearTimeout(V.saveT);
  const run = V.run, body = { files: V.files, opts: V.opts };
  V.saveT = setTimeout(() => X.post(`/api/validation/${encodeURIComponent(run)}`, body).catch((e) => X.toast("warn", "Could not save the measurements", e.message)), 400);
}

// run the comparison and show it; `announce` (the button, a new file) also reports the verdict in a toast
async function runValidation(host, announce = false) {
  const h = liveHost(host);
  if (!h) return;
  const go = $("#vaGo", h);
  if (go) { go.disabled = true; go.textContent = "Running the validation…"; }
  if (announce) V.eps = {};                                   // a fresh run: the measured ε again from the server
  const overall = await draw(h);
  if (!announce || !overall) return;
  if (!overall.length) return X.toast("warn", "Validation", "The measurement does not overlap the simulated frequencies.");
  const ok = overall.filter((r) => r.verdict === "validated").length;
  X.toast(ok === overall.length ? "ok" : "warn", `Validation: ${ok} / ${overall.length} quantities validated`,
    overall.filter((r) => r.verdict !== "validated").map((r) => `${r.qd.label} ${r.verdict}`).join(" · ") || `|E| ≤ ${V.opts.k}·u_val at ≥ 90 % of the frequencies for every quantity.`);
}

const fmt = (v, n = 3) => (Number.isFinite(v) ? (Math.abs(v) >= 1000 ? v.toFixed(0) : v.toFixed(n)) : "–");

// the element that shows the validation now: Results may have re-rendered while a file dialog was open
const liveHost = (host) => (host.isConnected ? host : document.getElementById("res-val"));

async function draw(host) {
  const d = V.data, one = d.ports === 1, Q = one ? Q1 : Q2, run = V.run;
  let res = null;
  if (V.msg.startsWith("The validation could not run")) V.msg = "";
  if (V.files.some((x) => x.include)) {
    try { res = await compare(); } catch (e) { V.msg = `The validation could not run: ${e.message}`; }
  }
  host = liveHost(host);
  if (!host || V.run !== run) return null;
  const conv = d.convergence?.quantities;
  const k = V.opts.k;
  const verdictCls = { validated: "ok", partly: "warn", "not validated": "bad", "no data": "" };
  const overall = res ? res.rows.filter((r) => r.nPts) : [];
  const dip = res ? dips(res) : null;
  const val = overall.filter((r) => r.verdict === "validated").length;
  const badge = !res ? `<span class="va-badge">no measurements</span>`
    : !overall.length ? `<span class="va-badge">no overlap</span>`
      : `<span class="va-badge ${val === overall.length ? "ok" : val ? "warn" : "bad"}">${val === overall.length ? "validated" : val ? "partly validated" : "not validated"} · ${val}/${overall.length}</span>`;
  const gaps = (V.opts.gx || V.opts.gy) ? ` · air gaps ${V.opts.gx || 0} / ${V.opts.gy || 0} mm` : "";
  host.innerHTML = `<section class="sec" aria-labelledby="va-h1"><div class="sec-h"><h2 id="va-h1">Validation against measurement ${badge}</h2>
      <span>Your VNA files of the printed sample · E = S − D against u<sub>val</sub> = √(u<sub>num</sub>² + u<sub>input</sub>² + u<sub>D</sub>²) (ASME V&amp;V 20) · kept with the run</span></div>
    <div class="bt-tools" style="margin-bottom:8px">
      <label class="btn btn-sec" style="cursor:pointer">Load measurement files…<input type="file" id="vaFiles" accept=".s1p,.s2p,.csv,.txt" multiple hidden></label>
      <button type="button" class="btn btn-pri" id="vaGo" ${V.files.some((x) => x.include) ? "" : `disabled title="Load a measurement file first"`}>▶ Run validation test</button></div>
    ${V.files.length ? `<div class="bt-scroll"><table class="keytab va-files"><thead><tr><th scope="col">Measurement</th><th scope="col">Ports</th><th scope="col">Points</th><th scope="col">Band (GHz)</th><th scope="col">Use</th><th scope="col">Swap ports</th><th scope="col"></th></tr></thead><tbody>
      ${V.files.map((x, i) => `<tr><th scope="row"><span class="bt-sw" style="background:${SAMPLE_COLS[i % SAMPLE_COLS.length]}"></span>${esc(x.name)}</th><td>${x.ports}</td><td>${x.f.length}</td>
        <td>${x.f[0].toFixed(3)}–${x.f[x.f.length - 1].toFixed(3)}${x.f[0] > d.freq_ghz[0] + 1e-6 || x.f[x.f.length - 1] < d.freq_ghz[d.freq_ghz.length - 1] - 1e-6 ? ` <span class="warn-t" title="does not cover the whole simulated band; points outside are skipped">⚠</span>` : ""}</td>
        <td><input type="checkbox" data-inc="${i}" ${x.include ? "checked" : ""} aria-label="Use ${esc(x.name)}"></td>
        <td>${x.ports === 2 ? `<input type="checkbox" data-swap="${i}" ${x.swap ? "checked" : ""} aria-label="Swap the ports of ${esc(x.name)}">` : "–"}</td>
        <td><button type="button" class="btn-icon bt-del" data-rm="${i}" aria-label="Remove ${esc(x.name)}">×</button></td></tr>`).join("")}</tbody></table></div>`
      : `<div class="empty-box va-drop" id="vaDrop">Drop .s2p / .s1p / CSV files of the printed sample here (several files = repeat samples), or use “Load measurement files…”. Touchstone MA, DB and RI formats in Hz, MHz or GHz; CSV with a header such as <code>freq_GHz, S11_dB, S11_deg, S21_dB, S21_deg</code> or re/im columns.</div>`}
    ${V.msg ? `<div class="alert warn"><span>${esc(V.msg)}</span></div>` : ""}
    <details class="va-setup" id="vaSetup" ${V.setupOpen ? "open" : ""}><summary><b>Reference planes and uncertainty budget</b>
        <span class="hint">L1 = ${V.opts.L1} mm, L2 = ${V.opts.L2} mm, NRW thickness ${(V.opts.d_mm || d.thickness_mm).toFixed(3)} mm${gaps} · k = ${k} ·
        ${conv ? `u<sub>num</sub> from the run's mesh convergence (GCI)` : `no convergence study in this run, so u<sub>num</sub> = 0`}</span></summary>
      <div class="va-opts">
        <label class="bt-f"><span class="cap">Port 1 plane → sample face L1 (mm)</span><span class="field"><input data-opt="L1" value="${V.opts.L1}" inputmode="decimal"></span></label>
        <label class="bt-f"><span class="cap">Port 2 plane → sample face L2 (mm)</span><span class="field"><input data-opt="L2" value="${V.opts.L2}" inputmode="decimal"></span></label>
        <label class="bt-f"><span class="cap">Measured sample thickness (mm, NRW)</span><span class="field"><input data-opt="d_mm" value="${V.opts.d_mm ?? ""}" placeholder="${d.thickness_mm.toFixed(3)} (as simulated)" inputmode="decimal"></span></label>
        <label class="bt-f"><span class="cap">Air gap at each x wall (mm)</span><span class="field"><input data-opt="gx" value="${V.opts.gx || 0}" inputmode="decimal"></span></label>
        <label class="bt-f"><span class="cap">Air gap at each y wall (mm)</span><span class="field"><input data-opt="gy" value="${V.opts.gy || 0}" inputmode="decimal"></span></label>
        <label class="bt-f"><span class="cap">Coverage factor k</span><span class="field sel"><select data-opt="k"><option value="1" ${k === 1 ? "selected" : ""}>k = 1 (68 %)</option><option value="2" ${k === 2 ? "selected" : ""}>k = 2 (95 %)</option></select></span></label>
      </div>
      <div class="hint">L1, L2: how far the calibrated planes (TRL in the empty holder) are from the sample faces, when the holder is longer than the sample; 0 if the sample fills the holder.
        Air gaps: measured clearance between the sample and the guide walls, per side (y = the narrow walls' direction, b = ${d.settings.b_mm} mm, in series with E: even 0.05 mm matters).
        The measured ε is corrected for them (exact transverse-resonance model for the y gaps, TE₁₀-weighted for the x gaps), so it compares with a simulation of the sample filling the guide${(d.settings.side_gap_mm || [0, 0]).some((v) => v > 0) ? ". This run already simulates side gaps: leave these at 0 to compare like with like" : ""}.
        Measured ε uses the solver's extraction: NRW on the flattest phase branch, then an iterative fit of S11 and S21 (μ = 1) that stays stable at the half-wavelength resonances.</div>
      <div class="bt-scroll"><table class="keytab va-budget"><thead><tr><th scope="col">Quantity</th><th scope="col" title="VNA / calibration uncertainty of one measurement">Instrument u</th><th scope="col" title="ε of the filament, printing tolerance, air gaps: what the model cannot know exactly">Model / input u</th><th scope="col">Numerical u (GCI)</th></tr></thead><tbody>
        ${Q.map((q) => `<tr><th scope="row">${esc(q.label)}</th>
          <td>${q.derived ? `<span class="hint">from |S| (propagated)</span>` : `<input class="bt-in" data-inst="${q.key}" value="${V.opts.inst[q.key] ?? q.u}" inputmode="decimal"> ${q.rel ? "%" : esc(q.unit)}`}</td>
          <td><input class="bt-in" data-input="${q.key}" value="${V.opts.input[q.key] ?? 0}" inputmode="decimal"> ${q.rel ? "%" : esc(q.unit)}</td>
          <td>${conv?.[q.gci] ? `max ${fmt(conv[q.gci].gci_max, 3)} ${esc(q.unit)}` : q.key === "R" || q.key === "T" ? (conv ? "from |S| GCI" : "–") : "–"}</td></tr>`).join("")}
      </tbody></table></div>
      <div class="hint">Standard uncertainties (1σ); the coverage factor k widens them. The spread of the repeat samples (standard deviation) is added to the instrument term automatically. Typical WR-90 TRL values: |S₂₁| ±0.05–0.1 dB, |S₁₁| ±0.1–0.3 dB (worse when |S₁₁| is small), phase ±0.5–2°.${conv ? "" : " Turn on Convergence check in step 4 and run again to include the numerical uncertainty."}</div>
    </details>
  </section>
  ${res ? resultsHtml(res, verdictCls, dip, overall) : ""}`;
  bind(host);
  if (res) drawCharts(res, host);
  return res ? overall : null;
}

function resultsHtml(res, verdictCls, dip, overall) {
  const k = V.opts.k, nf = V.files.filter((x) => x.include).length;
  const val = overall.filter((r) => r.verdict === "validated").length;
  const dfs = dip.meas.map((m) => m.f), dmean = dfs.reduce((x, y) => x + y, 0) / dfs.length;
  const dsd = dfs.length > 1 ? Math.sqrt(dfs.reduce((x, y) => x + (y - dmean) ** 2, 0) / (dfs.length - 1)) : 0;
  const shift = (dip.fs - dmean) * 1000;
  return `<section class="sec" aria-labelledby="va-h3"><div class="sec-h"><h2 id="va-h3">Validation results</h2><span>${nf} measured sample${nf > 1 ? "s" : ""} · at the ${V.data.freq_ghz.length} simulated frequencies · k = ${k}</span></div>
    <div class="kpis" role="list">
      <div class="kpi ${val === overall.length ? "ok" : val ? "" : "bad"}" role="listitem"><div class="k">Quantities validated</div><div class="vrow"><span class="v">${val} / ${overall.length}</span></div><div class="d">|E| ≤ ${k}·u<sub>val</sub> at ≥ 90 % of the frequencies</div></div>
      ${overall.slice(0, 3).map((r) => `<div class="kpi" role="listitem"><div class="k">${esc(r.qd.label)}</div><div class="vrow"><span class="v">${fmt(r.rms, r.qd.unit === "dB" ? 2 : 3)}</span></div><div class="d">RMS error ${esc(r.qd.unit)} · max ${fmt(r.max, 2)}</div></div>`).join("")}
      <div class="kpi" role="listitem"><div class="k">|S₁₁| dip</div><div class="vrow"><span class="v">${shift >= 0 ? "+" : ""}${shift.toFixed(0)} MHz</span></div><div class="d">simulated ${dip.fs.toFixed(3)} GHz vs measured ${dmean.toFixed(3)}${dsd ? ` ± ${dsd.toFixed(3)}` : ""} GHz${dip.edge || dip.meas.some((m) => m.edge) ? " · at the band edge (no resonance in band)" : ""}</div></div>
    </div>
    <div class="bt-scroll"><table class="keytab va-res"><thead><tr><th scope="col">Quantity</th><th scope="col">RMS |E|</th><th scope="col">max |E|</th><th scope="col">mean ${k}·u<sub>val</sub></th><th scope="col">points with |E| ≤ ${k}·u<sub>val</sub></th><th scope="col">Verdict</th></tr></thead><tbody>
      ${overall.map((r) => `<tr><th scope="row">${esc(r.qd.label)}</th><td>${fmt(r.rms)}</td><td>${fmt(r.max)}</td><td>${fmt(k * r.mean_uval)}</td><td>${Math.round(r.frac * 100)} % (${r.nPts})</td>
        <td class="va-v ${verdictCls[r.verdict]}">${r.verdict}</td></tr>`).join("")}</tbody></table></div>
    <div class="hint">Validated: within the combined uncertainty at ≥ 90 % of the frequencies; partly: 60–90 %. The |S₁₁| dip of the simulation is located by a parabola through its three lowest points (grid ${(dip.step * 1000).toFixed(0)} MHz); add frequencies to the run for a sharper value.</div>
    <div class="bt-tools">
      <div class="chips" role="group" aria-label="Quantity">${overall.map((r) => `<button type="button" data-vq="${r.qd.key}" class="${r.qd.key === V.q ? "on" : ""}" aria-pressed="${r.qd.key === V.q}">${esc(r.qd.label)}</button>`).join("")}</div>
      <span style="flex:1"></span>
      <button type="button" class="btn btn-sec" id="vaCsv">Comparison CSV</button>
      <button type="button" class="btn btn-sec" id="vaTex">Copy LaTeX table</button>
      <button type="button" class="btn btn-sec" id="vaMd">Copy text summary</button>
    </div>
    <div class="charts"><figure id="va-c1"></figure><figure id="va-c2"></figure></div>
  </section>`;
}

function drawCharts(res, host) {
  const rows = res.rows.filter((r) => r.nPts);
  if (!rows.length) return;
  if (!rows.some((r) => r.qd.key === V.q)) V.q = rows[0].qd.key;
  const r = rows.find((x) => x.qd.key === V.q), qd = r.qd, k = V.opts.k, f = res.f, FX = freqAxis(f);
  const slug = `${V.run}_validation_${qd.key}`;
  // dense measured curves for the overlay: each sample on its own grid, plus the mean ± k·u_D band at the simulated points
  const series = [];
  res.perFile.forEach(({ file, S }, i) => {
    let y;
    const oneS = res.one || !S.S21;
    const pick = (z, j) => qOf({ S11: [S.S11[j]], S21: S.S21 ? [S.S21[j]] : null }, 0, oneS)[qd.key];
    if (qd.key.startsWith("eps")) {
      const e = Object.entries(V.eps).find(([key]) => key.startsWith(`${file.id}|`))?.[1];
      if (!e) return;
      y = qd.key === "eps_r" ? e.eps.re : e.eps.im.map((v) => (v == null ? null : -v));
    } else y = file.f.map((_, j) => pick(null, j));
    series.push({ x: file.f, y, color: res.perFile.length > 1 ? SAMPLE_COLS[i % SAMPLE_COLS.length] : MEAS, w: res.perFile.length > 1 ? 1.2 : 1.8, dash: "none",
      label: res.perFile.length > 1 ? `Measured · ${file.name}` : `Measured (${file.name})`, jump: !!qd.wrap });
  });
  if (res.perFile.length > 1) series.push({ x: f, y: r.mean, color: MEAS, w: 2, dash: "none", label: "Measured mean", marker: true, jump: !!qd.wrap });
  series.push({ x: f, y: r.sim, color: SIM, w: 2.2, dash: "6 4", label: "ShapeSpro", marker: true, jump: !!qd.wrap });
  const ok = (v) => Number.isFinite(v);
  const areas = [{ x: f.filter((_, i) => ok(r.mean[i])), lo: r.mean.map((m, i) => m - k * r.uD[i]).filter((_, i) => ok(r.mean[i])), hi: r.mean.map((m, i) => m + k * r.uD[i]).filter((_, i) => ok(r.mean[i])), color: "#64748B", opacity: 0.16, label: `Measurement ± ${k}·u_D` }];
  if (r.uNum.some((v) => v > 0)) areas.push({ x: f, lo: r.sim.map((s, i) => s - k * r.uNum[i]), hi: r.sim.map((s, i) => s + k * r.uNum[i]), color: SIM, opacity: 0.14, label: `Simulation ± ${k}·u_num (GCI)` });
  const ys = series.flatMap((s) => s.y).concat(areas.flatMap((a) => [...a.lo, ...a.hi])).filter(ok);
  const yAx = qd.wrap ? { min: -180, max: 180, step: 90, dec: 0, unit: "°", tipDec: 1 }
    : qd.key === "R" || qd.key === "T" || qd.key === "A" ? Object.assign(niceAxis(Math.min(0, ...ys), Math.max(1, ...ys) > 1 ? Math.max(...ys) : 1, 5), { unit: "", tipDec: 3 })
      : Object.assign(niceAxis(Math.min(...ys), Math.max(...ys), 6), { unit: qd.unit ? ` ${qd.unit}` : "", tipDec: 3 });
  chartCard($("#va-c1", host), {
    title: `${qd.label}: ShapeSpro vs measurement`, sub: `${res.perFile.length} sample${res.perFile.length > 1 ? "s" : ""} · shaded: ${k}·u (measurement grey, simulation red)`,
    x: FX, plotH: 240, y: Object.assign(yAx, { label: qd.label }), areas, series, file: `${slug}.png`,
  });
  const Ev = r.E.map((v) => (ok(v) ? v : null));
  const bandX = f.filter((_, i) => ok(r.E[i]));
  const ebs = r.uVal.map((u) => k * u).filter((_, i) => ok(r.E[i]));
  const em = Math.max(...ebs, ...r.E.filter(ok).map(Math.abs), 1e-6) * 1.2;
  chartCard($("#va-c2", host), {
    title: `Validation error E = S − D · ${qd.label}`, sub: `Grey band: ±${k}·u_val = ±${k}·√(u_num² + u_input² + u_D²) · validated where E stays inside`,
    x: FX, plotH: 240, y: Object.assign(niceAxis(-em, em, 6), { label: `E (${qd.unit || "–"})`, unit: qd.unit ? ` ${qd.unit}` : "", tipDec: 3 }),
    areas: [{ x: bandX, lo: ebs.map((u) => -u), hi: ebs, color: "#64748B", opacity: 0.18, label: `±${k}·u_val` }],
    series: [{ x: f, y: f.map(() => 0), color: "#94A3B8", w: 1, dash: "3 3", label: "", tip: false },
      { x: f, y: Ev, color: SIM, w: 2.2, dash: "none", label: "E = ShapeSpro − measured", marker: true }],
    file: `${slug}_error.png`,
  });
}

function bind(host) {
  const redraw = () => runValidation(host);
  $("#vaGo", host).onclick = () => runValidation(host, true);
  $("#vaSetup", host).ontoggle = (e) => { V.setupOpen = e.target.open; };
  const add = async (list) => {
    const got = [], bad = [];
    for (const file of list) {
      try {
        const text = await file.text();
        const p = /\.s\dp$/i.test(file.name) ? parseTouchstone(text, file.name) : parseCSV(text);
        if (p.f.length < 2) throw new Error("fewer than two frequencies");
        got.push({ id: `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`, name: file.name, include: true, swap: false, ...p });
      } catch (e) { bad.push(`${file.name}: ${e.message}`); }
    }
    V.files = V.files.concat(got);
    V.msg = bad.join(" · ");
    if (got.length) { persist(); X.log("INFO", `Validation: loaded ${got.map((g) => g.name).join(", ")} for ${V.data.label}`); }
    runValidation(host, got.length > 0);
  };
  $("#vaFiles", host).onchange = (e) => { add([...e.target.files]); e.target.value = ""; };
  const drop = $("#vaDrop", host) || host;
  drop.ondragover = (e) => { e.preventDefault(); e.stopPropagation(); };
  drop.ondrop = (e) => { e.preventDefault(); e.stopPropagation(); add([...e.dataTransfer.files]); };
  $$("[data-inc]", host).forEach((c) => c.onchange = () => { V.files[+c.dataset.inc].include = c.checked; persist(); redraw(); });
  $$("[data-swap]", host).forEach((c) => c.onchange = () => { V.files[+c.dataset.swap].swap = c.checked; persist(); redraw(); });
  $$("[data-rm]", host).forEach((b) => b.onclick = () => { V.files.splice(+b.dataset.rm, 1); persist(); redraw(); });
  const num = (v, dflt) => { const x = parseFloat(String(v).replace(",", ".")); return Number.isFinite(x) ? x : dflt; };
  $$("[data-opt]", host).forEach((el) => el.onchange = () => {
    const key = el.dataset.opt;
    if (key === "gx" || key === "gy") {                                 // a gap per side: it must leave a sample in the guide
      const half = (key === "gx" ? V.data.settings.a_mm : V.data.settings.b_mm) / 2, g = num(el.value, 0);
      if (g >= half) {
        X.toast("warn", "Air gap too large", `This is the clearance on each side, not the guide size: it must be below ${half.toFixed(2)} mm (typically 0–0.2 mm).`);
        el.value = V.opts[key] || 0;
        return;
      }
    }
    V.opts[key] =key === "d_mm" ? (el.value.trim() ? num(el.value, null) : null) : key === "k" ? +el.value : key === "gx" || key === "gy" ? Math.max(0, num(el.value, 0)) : num(el.value, 0);
    persist(); redraw();
  });
  $$("[data-inst]", host).forEach((el) => el.onchange = () => { V.opts.inst[el.dataset.inst] = Math.abs(num(el.value, 0)); persist(); redraw(); });
  $$("[data-input]", host).forEach((el) => el.onchange = () => { V.opts.input[el.dataset.input] = Math.abs(num(el.value, 0)); persist(); redraw(); });
  $$("[data-vq]", host).forEach((b) => b.onclick = () => { V.q = b.dataset.vq; $$("[data-vq]", host).forEach((x) => { x.classList.toggle("on", x === b); x.setAttribute("aria-pressed", x === b); }); compare().then((res) => drawCharts(res, host)); });
  if ($("#vaCsv", host)) $("#vaCsv", host).onclick = () => compare().then(csv);
  if ($("#vaTex", host)) $("#vaTex", host).onclick = () => compare().then((res) => copy(latex(res), "LaTeX table copied"));
  if ($("#vaMd", host)) $("#vaMd", host).onclick = () => compare().then((res) => copy(summary(res), "Summary copied"));
}

function copy(text, msg) {
  navigator.clipboard.writeText(text).then(() => X.toast("ok", msg, "Paste it into your manuscript."), () => X.toast("warn", "Could not copy", "The browser blocked the clipboard."));
}

function csv(res) {
  const k = V.opts.k, d = V.data;
  const lines = [`# ShapeSpro validation: run ${V.run} (${d.label})`, `# measured: ${V.files.filter((x) => x.include).map((x) => x.name).join("; ")}`,
    `# L1 = ${V.opts.L1} mm, L2 = ${V.opts.L2} mm, NRW thickness = ${V.opts.d_mm || d.thickness_mm} mm, coverage k = ${k}; E = S - D, u_val = sqrt(u_num^2 + u_input^2 + u_D^2)`,
    "quantity,f (GHz),simulated S,measured mean D,measured sd,n samples,u_num,u_input,u_D,u_val,E,|E| <= k u_val"];
  res.rows.forEach((r) => res.f.forEach((fg, i) => lines.push([`"${r.qd.label}"`, fg, r.sim[i], r.mean[i], r.sd[i], r.n[i], r.uNum[i], r.uIn[i], r.uD[i], r.uVal[i], r.E[i], r.pass[i] === null ? "" : r.pass[i] ? 1 : 0]
    .map((v) => (typeof v === "number" ? (Number.isFinite(v) ? +v.toPrecision(7) : "") : v)).join(","))));
  const url = URL.createObjectURL(new Blob([lines.join("\r\n") + "\r\n"], { type: "text/csv" }));
  const a = Object.assign(document.createElement("a"), { href: url, download: `${V.run}_validation.csv` });
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

const texq = { "|S₁₁| (dB)": "$|S_{11}|$ (dB)", "|S₂₁| (dB)": "$|S_{21}|$ (dB)", "∠S₂₁ (°)": "$\\angle S_{21}$ (deg)", "∠S₁₁ (°)": "$\\angle S_{11}$ (deg)",
  "R = |S₁₁|²": "$R=|S_{11}|^2$", "T = |S₂₁|²": "$T=|S_{21}|^2$", "A = 1 − R − T": "$A=1-R-T$", "A = 1 − R": "$A=1-R$", "ε′ (NRW)": "$\\varepsilon'$ (NRW)", "ε″ (NRW)": "$\\varepsilon''$ (NRW)" };

function latex(res) {
  const k = V.opts.k, n = V.files.filter((x) => x.include).length;
  const rows = res.rows.filter((r) => r.nPts).map((r) => `${texq[r.qd.label] || r.qd.label} & ${fmt(r.rms)} & ${fmt(r.max)} & ${fmt(k * r.mean_uval)} & ${Math.round(r.frac * 100)}\\,\\% & ${r.verdict} \\\\`);
  return `% ShapeSpro validation of run ${V.run} against ${n} measured sample(s)
\\begin{table}[t]
\\centering
\\caption{Validation of the FEM model (ShapeSpro) against WR-90 measurements of ${n} printed sample${n > 1 ? "s" : ""} (${V.data.freq_ghz[0]}--${V.data.freq_ghz[V.data.freq_ghz.length - 1]}~GHz). $E = S - D$; $u_\\mathrm{val} = \\sqrt{u_\\mathrm{num}^2 + u_\\mathrm{input}^2 + u_D^2}$, $k = ${k}$.}
\\begin{tabular}{lccccc}
\\hline
Quantity & RMS $|E|$ & max $|E|$ & mean $k\\,u_\\mathrm{val}$ & $|E| \\le k\\,u_\\mathrm{val}$ & Verdict \\\\
\\hline
${rows.join("\n")}
\\hline
\\end{tabular}
\\end{table}
`;
}

function summary(res) {
  const k = V.opts.k, n = V.files.filter((x) => x.include).length, dip = dips(res);
  const dm = dip.meas.reduce((x, y) => x + y.f, 0) / dip.meas.length;
  const rows = res.rows.filter((r) => r.nPts);
  return `Validation of ShapeSpro run "${V.data.label}" against ${n} measured sample(s) in WR-90, ${V.data.freq_ghz[0]}–${V.data.freq_ghz[V.data.freq_ghz.length - 1]} GHz (ASME V&V 20, coverage k = ${k}).
${rows.map((r) => `- ${r.qd.label}: RMS error ${fmt(r.rms)} ${r.qd.unit}, max ${fmt(r.max)} ${r.qd.unit}; |E| <= k·u_val at ${Math.round(r.frac * 100)} % of the frequencies (${r.verdict}).`).join("\n")}
- |S11| dip: simulated ${dip.fs.toFixed(3)} GHz, measured ${dm.toFixed(3)} GHz (shift ${((dip.fs - dm) * 1000).toFixed(0)} MHz).
Numerical uncertainty: ${V.data.convergence ? "grid convergence index of the run" : "not included (no convergence study in the run)"}; input uncertainty as entered; measurement: instrument uncertainty combined with the sample-to-sample spread.`;
}
