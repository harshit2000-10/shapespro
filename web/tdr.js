// ShapeSpro: time-domain view (TDR / TDT) of a waveguide run and of the measurements loaded for it. The band-limited
// S-parameters are windowed and inverse-transformed (band-pass mode: the response is complex, its envelope is shown),
// so each reflection appears as a peak at its round-trip delay: the sample faces, an air gap, a connector or
// calibration error in a measured file. A time gate keeps one span of the response and transforms it back, the gated
// spectrum normalised by the gated window (the gate's own ripple divided out), as a VNA's gating does.

import { C, chartCard, niceAxis, freqAxis } from "./charts.js";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (t) => String(t ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const C0 = 299792458;
const T = { src: "Simulation", par: "S11", win: "Hann", gate: null, key: "" };
const SRC_COLS = [C.text, "#94A3B8", "#A78BFA", "#7DD3FC", "#FDBA74", "#86EFAC"];

// window over n points
function win(n, kind) {
  if (kind === "None" || n < 2) return Array(n).fill(1);
  return Array.from({ length: n }, (_, i) => {
    const x = i / (n - 1);
    if (kind === "Hann") return 0.5 - 0.5 * Math.cos(2 * Math.PI * x);
    const t = 2 * x - 1, beta = 6;                                     // Kaiser β = 6
    return bessel0(beta * Math.sqrt(Math.max(0, 1 - t * t))) / bessel0(beta);
  });
}
function bessel0(x) {
  let s = 1, t = 1;
  for (let k = 1; k < 30; k++) { t *= (x / (2 * k)) ** 2; s += t; }
  return s;
}

// a uniform frequency grid (Hz) and the complex values on it (linear interpolation of re and im)
function uniform(fGHz, z) {
  const n = fGHz.length, df = (fGHz[n - 1] - fGHz[0]) / (n - 1);
  const ok = fGHz.every((v, i) => !i || Math.abs(v - fGHz[i - 1] - df) < 1e-6 * Math.max(df, 1e-9));
  if (ok) return { f: fGHz.map((v) => v * 1e9), z };
  const f = Array.from({ length: n }, (_, i) => fGHz[0] + i * df);
  let j = 1;
  return { f: f.map((v) => v * 1e9), z: f.map((v) => {
    while (j < n - 1 && fGHz[j] < v) j++;
    const t = (v - fGHz[j - 1]) / (fGHz[j] - fGHz[j - 1] || 1);
    return [z[j - 1][0] + t * (z[j][0] - z[j - 1][0]), z[j - 1][1] + t * (z[j][1] - z[j - 1][1])];
  }) };
}

// h(t) = Σ w_i z_i e^{+j2π f_i t} / Σ w_i  (e^{+jωt}: a delay τ shows as a peak at t = τ)
function toTime(f, z, w, t) {
  const sw = w.reduce((a, b) => a + b, 0) || 1;
  return t.map((tt) => {
    let re = 0, im = 0;
    for (let i = 0; i < f.length; i++) {
      const ph = 2 * Math.PI * f[i] * tt, c = Math.cos(ph), s = Math.sin(ph), a = w[i] * z[i][0], b = w[i] * z[i][1];
      re += a * c - b * s; im += a * s + b * c;
    }
    return [re / sw, im / sw];
  });
}
function toFreq(f, t, h, dt) {
  return f.map((fv) => {
    let re = 0, im = 0;
    for (let k = 0; k < t.length; k++) {
      const ph = -2 * Math.PI * fv * t[k], c = Math.cos(ph), s = Math.sin(ph);
      re += h[k][0] * c - h[k][1] * s; im += h[k][0] * s + h[k][1] * c;
    }
    return [re * dt, im * dt];
  });
}

export async function drawTDR(host, d, runId, ctx) {
  if (!host || !d.S11) return;
  let meas = [];
  try { meas = ((await ctx.api(`/api/validation/${encodeURIComponent(runId)}`)).files || []).filter((x) => x.include !== false); } catch { meas = []; }
  if (!host.isConnected) return;
  const one = d.ports === 1;
  const sources = [{ name: "Simulation", f: d.freq_ghz, S11: d.S11.re.map((v, i) => [v, d.S11.im[i]]), S21: !one && d.S21 ? d.S21.re.map((v, i) => [v, d.S21.im[i]]) : null },
    ...meas.map((m) => {                                              // as the Validation section reads it: Swap ports exchanges the two faces
      const sw = m.swap && m.S.S22;
      return { name: m.name, f: m.f, S11: sw ? m.S.S22 : m.S.S11, S21: (sw ? m.S.S12 : m.S.S21) || null };
    })];
  if (!sources.some((s) => s.name === T.src)) T.src = "Simulation";
  if (T.par === "S21" && !sources.some((s) => s.S21)) T.par = "S11";
  const key = `${runId}|${T.par}|${T.win}`;
  if (T.key !== key) { T.gate = null; T.key = key; }
  const a = d.settings?.a_mm || 22.86, f0 = (d.freq_ghz[0] + d.freq_ghz[d.freq_ghz.length - 1]) / 2 * 1e9;
  const fc = C0 / (2 * a * 1e-3), vg = d.settings?.excitation === "floquet" ? C0 : C0 * Math.sqrt(Math.max(1 - (fc / f0) ** 2, 1e-6));
  const nf = d.freq_ghz.length, bw = (d.freq_ghz[nf - 1] - d.freq_ghz[0]) * 1e9, Tmax = (nf - 1) / bw;
  const res = 1 / bw * (T.win === "None" ? 1 : T.win === "Hann" ? 2 : 2.2);   // approximate width of a peak
  const tAxis = Array.from({ length: 600 }, (_, k) => (k / 600 - 0.15) * Tmax);   // exactly one period of the periodic response: no aliased copy
  const curves = sources.filter((s) => s[T.par]).map((s, i) => {
    const u = uniform(s.f, s[T.par]), w = win(u.f.length, T.win), h = toTime(u.f, u.z, w, tAxis);
    return { s, u, w, h, color: SRC_COLS[i % SRC_COLS.length] };
  });
  const dbT = (z) => 20 * Math.log10(Math.max(Math.hypot(z[0], z[1]), 1e-9));
  const ns = tAxis.map((t) => t * 1e9);
  const dist = (tns) => (T.par === "S11" ? vg * tns * 1e-9 / 2 : vg * tns * 1e-9) * 1e3;          // mm in the empty guide
  host.innerHTML = `<section class="sec" aria-labelledby="td-h"><div class="sec-h"><h2 id="td-h">Time domain (TDR / TDT)</h2>
      <span>Inverse transform of the band-limited S-parameters · peaks are reflections at their round-trip delay</span></div>
    <div class="bt-tools" style="margin-bottom:8px">
      <div class="chips" role="group" aria-label="Parameter">${["S11", ...(sources.some((s) => s.S21) ? ["S21"] : [])].map((p) => `<button type="button" data-tdp="${p}" class="${p === T.par ? "on" : ""}" aria-pressed="${p === T.par}">${p === "S11" ? "S₁₁ (reflection)" : "S₂₁ (transmission)"}</button>`).join("")}</div>
      <div class="chips" role="group" aria-label="Window">${["Hann", "Kaiser", "None"].map((p) => `<button type="button" data-tdw="${p}" class="${p === T.win ? "on" : ""}" aria-pressed="${p === T.win}">${p === "None" ? "No window" : p}</button>`).join("")}</div>
      <span class="hint">Gate (ns)</span>
      <span class="field" style="max-width:86px"><input id="tdG0" inputmode="decimal" value="${T.gate ? T.gate[0] : ""}" placeholder="start" aria-label="Gate start in ns"></span>
      <span class="field" style="max-width:86px"><input id="tdG1" inputmode="decimal" value="${T.gate ? T.gate[1] : ""}" placeholder="stop" aria-label="Gate stop in ns"></span>
      <button type="button" class="btn btn-sec" id="tdGo">Apply gate</button>${T.gate ? `<button type="button" class="btn btn-sec" id="tdOff">Remove gate</button>` : ""}
      ${sources.length > 1 ? `<label class="bt-f" style="flex-direction:row;align-items:center;gap:6px"><span class="cap" style="margin:0">Gate on</span><span class="field sel"><select id="tdSrc">${sources.map((s) => `<option ${s.name === T.src ? "selected" : ""}>${esc(s.name)}</option>`).join("")}</select></span></label>` : ""}</div>
    <div class="hint">Range without aliasing ${(Tmax * 1e9).toFixed(2)} ns (1/Δf) · resolution ≈ ${(res * 1e9).toFixed(3)} ns, ${dist(res * 1e9).toFixed(1)} mm in the empty guide (1/bandwidth, widened by the window).
      ${T.par === "S11" ? "t = 0 is the front face of the sample (the reference plane); the back face echo arrives one round trip through the sample later." : "t = 0 is the direct path from plane to plane; later peaks are multiple reflections inside the sample."}
      ${meas.length ? ` The measured files loaded in the Validation section are drawn too: a peak where the simulation has none points to the fixture, a gap or the calibration.` : " Load measured files in the Validation section to see them here too."}</div>
    <div class="charts"><figure id="td-c1"></figure><figure id="td-c2"></figure></div></section>`;

  const series = curves.map((c) => ({ x: ns, y: c.h.map(dbT), color: c.color, w: c.s.name === "Simulation" ? 2.2 : 1.6, dash: "none", label: c.s.name }));
  const ys = series.flatMap((s) => s.y), top = Math.ceil(Math.max(...ys) / 5) * 5;
  const xt = niceAxis(ns[0], ns[ns.length - 1], 7);
  const ticks = [];
  for (let v = Math.ceil(xt.min / xt.step) * xt.step; v <= ns[ns.length - 1] + 1e-9; v += xt.step) if (v >= ns[0] - 1e-9) ticks.push(+v.toFixed(6));
  chartCard($("#td-c1", host), {
    title: `${T.par === "S11" ? "Reflection" : "Transmission"} vs time · |h(t)|`, sub: `${T.win === "None" ? "no window" : T.win + " window"} · band-pass transform · dB${T.gate ? ` · green: gate ${T.gate[0]}–${T.gate[1]} ns` : ""}`,
    x: { min: ns[0], max: ns[ns.length - 1], ticks, label: "Time (ns)", unit: "ns", dec: xt.dec, head: (v) => `t = ${v.toFixed(3)} ns · ${dist(v).toFixed(1)} mm in the empty guide` },
    y: { min: top - 60, max: top, step: 10, dec: 0, unit: " dB", tipDec: 1 }, series,
    band: undefined, areas: T.gate ? [{ x: [T.gate[0], T.gate[1]], lo: [top - 60, top - 60], hi: [top, top], color: C.green, opacity: 0.12, label: "Gate" }] : [],
    file: `${runId}_tdr_${T.par}.png`,
  });

  const c2 = $("#td-c2", host);
  if (!T.gate) {
    c2.innerHTML = `<div class="empty-box" style="height:100%">Enter a gate (start and stop in ns) and press Apply gate to keep one span of the response (for example only the front-face reflection, or everything but a connector) and see its spectrum next to the original.</div>`;
  } else {
    const c = curves.find((x) => x.s.name === T.src) || curves[0];
    const dt = tAxis[1] - tAxis[0], g = tAxis.map((t) => (t * 1e9 >= T.gate[0] && t * 1e9 <= T.gate[1] ? 1 : 0));
    const ones = c.u.f.map(() => [1, 0]), hw = toTime(c.u.f, ones, c.w, tAxis);
    const Hg = toFreq(c.u.f, tAxis, c.h.map((z, k) => [z[0] * g[k], z[1] * g[k]]), dt);
    const Wg = toFreq(c.u.f, tAxis, hw.map((z, k) => [z[0] * g[k], z[1] * g[k]]), dt);
    const gated = Hg.map((z, i) => { const m = Wg[i][0] ** 2 + Wg[i][1] ** 2 || 1e-30; return [(z[0] * Wg[i][0] + z[1] * Wg[i][1]) / m, (z[1] * Wg[i][0] - z[0] * Wg[i][1]) / m]; });
    const fg = c.u.f.map((v) => v / 1e9), dbF = (z) => 20 * Math.log10(Math.max(Math.hypot(z[0], z[1]), 1e-12));
    const s2 = [{ x: fg, y: c.u.z.map(dbF), color: "#94A3B8", w: 1.8, dash: "none", label: `${c.s.name} · original` },
      { x: fg, y: gated.map(dbF), color: C.green, w: 2.4, dash: "none", label: `${c.s.name} · gated ${T.gate[0]}–${T.gate[1]} ns`, marker: true }];
    const y2 = s2.flatMap((s) => s.y).filter(Number.isFinite);
    chartCard(c2, { title: `|${T.par}| original and gated`, sub: "Gated spectrum normalised by the gated window · edges of the band are less reliable", x: freqAxis(fg), plotH: 230,
      y: Object.assign(niceAxis(Math.min(...y2), Math.max(...y2, 0), 6), { unit: " dB", tipDec: 2 }), series: s2, file: `${runId}_tdr_gated_${T.par}.png` });
  }

  const redraw = () => drawTDR(host, d, runId, ctx);
  $$("[data-tdp]", host).forEach((b) => b.onclick = () => { T.par = b.dataset.tdp; redraw(); });
  $$("[data-tdw]", host).forEach((b) => b.onclick = () => { T.win = b.dataset.tdw; redraw(); });
  if ($("#tdSrc", host)) $("#tdSrc", host).onchange = (e) => { T.src = e.target.value; redraw(); };
  if ($("#tdOff", host)) $("#tdOff", host).onclick = () => { T.gate = null; redraw(); };
  $("#tdGo", host).onclick = () => {
    const g0 = parseFloat($("#tdG0", host).value.replace(",", ".")), g1 = parseFloat($("#tdG1", host).value.replace(",", "."));
    if (!(Number.isFinite(g0) && Number.isFinite(g1) && g1 > g0)) return ctx.toast("warn", "Time gate", "Give a start and a later stop time in ns, e.g. −0.3 and 0.4 around a peak.");
    T.gate = [g0, g1]; redraw();
  };
}
