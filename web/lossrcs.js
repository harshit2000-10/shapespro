// ShapeSpro results: loss tangent, attenuation constant and the RCS pattern in polar coordinates.
//
// Loss tangents and attenuation come from the effective ε and μ of the run (NRW of the sample in the waveguide,
// per layer for a stack, or the free-space ε_eff of a plane-wave run), so old runs show them too.
//   tan δ_e = ε″ / ε′,  tan δ_m = μ″ / μ′               (ε = ε′ − jε″, μ = μ′ − jμ″)
//   free space:   k = k0 √(εμ) = β − jα                  α = −k0 Im √(εμ)
//   waveguide:    γ = √((π/a)² − k0² εμ) = α + jβ        the TE₁₀ mode in the filled guide
// 1 Np = 8.686 dB. The polar chart draws the physical-optics RCS of the plate, bare and coated: bistatic over 360°
// or monostatic over the incidence angle.

import { C, chartCard, smithCard, niceAxis, fmtNum, registerFigure, svgToPng, saveBlob, downloadCSV } from "./charts.js";
import { nrwMedium } from "./constitutive.js";
import { pngWithDpi } from "./f3fig.js";
import { openHeatmapEditor } from "./heatedit.js";
const HM_ED = `<svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true"><path d="M10.6 2.6l2.8 2.8M3 13l.7-3.4 7.6-7.6 2.7 2.7-7.6 7.6L3 13z" fill="none" stroke="#4A5A78" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
const edBtn = (id, what) => `<button type="button" class="cc-dl" id="${id}" title="Edit for publication: size, font, labels, colour map and range, lines; save PDF, EPS, SVG, TIFF or PNG" aria-label="Edit the ${what} for publication">${HM_ED} Edit</button>`;

// the polarization chosen at the top of the results ("Both", "TE" or "TM"); app.js sets it before drawing
const POL = { v: "Both" };
export function setPol(p) { POL.v = p || "Both"; }

const C0 = 299792458, NP_DB = 20 / Math.LN10, MINUS = "−";
const esc = (t) => String(t ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const COLS = [C.teal, C.amber, C.violet, C.blue, C.pink, C.grey];
const ST = { unit: "Np/m", wave: "Both" };

// complex helpers on [re, im]
const mul = (a, b) => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
function csqrt([re, im]) {
  const r = Math.hypot(re, im), s = Math.sqrt((r + re) / 2), t = Math.sqrt(Math.max(r - re, 0) / 2);
  return [s, im < 0 ? -t : t];                                   // principal root, Re ≥ 0
}

// media of a run: [{name, eps: {re, im}, mu: {re, im} | null, thickness_mm}], or [] when there is no ε
function media(d) {
  if (d.kind === "floquet" && d.guide?.eps) return [{ name: "Effective (waveguide NRW)", eps: d.guide.eps, mu: d.guide.mu, thickness_mm: d.thickness_mm }];
  if (d.kind === "floquet") return d.eps_fs ? [{ name: "Effective (free space)", eps: d.eps_fs, mu: d.mu_fs, thickness_mm: d.thickness_mm }] : bulk(d);
  if (d.eps1) return [{ name: "Effective", eps: d.eps1, mu: d.mu1, thickness_mm: d.thickness_mm }];
  return (d.layers || []).filter((L) => L.name !== "air spacer")
    .map((L) => ({ name: L.name, eps: L.eps, mu: L.mu && L.mu.re.some((v, i) => v !== 1 || L.mu.im[i] !== 0) ? L.mu : null, thickness_mm: L.thickness_mm }));
}

// ------------------------------------------------------------------ Smith chart of the absorber
// Z_in/Z₀ of the sample on a metal plate (the absorber), with the matched region |Γ| < 0.316 (RL > 10 dB) shaded.
// Waveguide runs: from the effective ε, μ (or the layers, front to back) as a plane wave at θ, TE or TM:
//   q = √(εμ − sin²θ) (Im ≤ 0), z_layer = μ/q (TE) or q/ε (TM), z = j z₁ tan(k₀ q d) on the metal, then
//   z ← z_L (z + j z_L t)/(z_L + j z t) for each layer in front; Γ = (z − z₀)/(z + z₀), z₀ = 1/cos θ (TE) or cos θ (TM).
// Plane-wave runs: the full-wave specular reflection r₀₀ of the array at each of the run's angles.
const SM = { ang: 0 };
const cx = (re, im = 0) => [re, im];
const cadd = (a, b) => [a[0] + b[0], a[1] + b[1]], csub = (a, b) => [a[0] - b[0], a[1] - b[1]];
const cdiv = (a, b) => { const d = b[0] * b[0] + b[1] * b[1]; return [(a[0] * b[0] + a[1] * b[1]) / d, (a[1] * b[0] - a[0] * b[1]) / d]; };
function ctan([a, b]) {                                                // tan(a + jb), stable for large |b|
  if (Math.abs(b) > 20) return [0, Math.sign(b)];
  const den = Math.cos(2 * a) + Math.cosh(2 * b);
  return [Math.sin(2 * a) / den, Math.sinh(2 * b) / den];
}
const J = cx(0, 1);

function absorberGamma(Ms, fg, i, th, pol) {
  const k0 = 2 * Math.PI * fg * 1e9 / C0, s2 = Math.sin(th * Math.PI / 180) ** 2, c = Math.cos(th * Math.PI / 180);
  let z = null;
  for (let l = Ms.length - 1; l >= 0; l--) {
    const M = Ms[l], eps = cx(M.eps.re[i], M.eps.im[i]), mu = M.mu ? cx(M.mu.re[i], M.mu.im[i]) : cx(1);
    let q = csqrt(csub(mul(eps, mu), cx(s2)));
    if (q[1] > 0) q = [-q[0], -q[1]];
    const zl = pol === "TE" ? cdiv(mu, q) : cdiv(q, eps);
    const t = ctan(mul(cx(k0 * M.thickness_mm * 1e-3), q));
    z = z === null ? mul(J, mul(zl, t)) : mul(zl, cdiv(cadd(z, mul(J, mul(zl, t))), cadd(zl, mul(J, mul(z, t)))));
  }
  const z0 = cx(pol === "TE" ? 1 / c : c);
  return cdiv(csub(z, z0), cadd(z, z0));
}

export function smithSection(d) {
  const ok = d.kind === "floquet" ? !!d.r00 : media(d).length && !media(d)[0].bulk;
  if (!ok) return "";
  return `<section class="sec" aria-labelledby="pr-zin"><div class="sec-h"><h2 id="pr-zin">Impedance matching: Smith chart</h2>
      <span>${d.kind === "floquet" ? "Full-wave reflection of the array" : "The sample on a metal plate (absorber), from its effective ε and μ"} · shaded: |Γ| &lt; 0.316 (RL &gt; 10 dB)</span></div>
    <div class="charts"><figure id="c-zin"></figure><figure id="c-zrl"></figure></div></section>`;
}

export function drawSmith(d, slug) {
  if (!document.getElementById("c-zin")) return;
  const f = d.freq_ghz, fl = d.kind === "floquet";
  const pols = POL.v === "Both" ? ["TE", "TM"] : [POL.v];
  const angs = fl ? d.angles_deg : [0, 15, 30, 45, 60];
  if (!angs.includes(SM.ang)) SM.ang = angs[0];
  const ia = angs.indexOf(SM.ang);
  const metal = !fl || d.backing === "metal";
  const Ms = fl ? null : d.eps1 ? media(d) : (d.layers || []).map((L) => ({ eps: L.eps, mu: L.mu, thickness_mm: L.thickness_mm }));   // air spacers kept
  const G = (pol) => (fl ? d.r00[ia].map((m) => m[pol === "TE" ? 0 : 3]) : f.map((fg, i) => absorberGamma(Ms, fg, i, SM.ang, pol)));
  const col = { TE: "#C1121F", TM: "#1D4ED8" };
  const data = pols.map((p) => ({ p, g: G(p) }));
  const curves = data.map(({ p, g }) => ({ re: g.map((v) => v[0]), im: g.map((v) => v[1]), f, color: col[p], label: `${p} · θ = ${SM.ang}°`, dash: p === "TM" && pols.length > 1 ? "6 4" : "" }));
  smithCard(document.getElementById("c-zin"), {
    title: `Smith chart · Z_in/Z₀ of the ${metal ? "absorber (sample on metal)" : "array"}`,
    sub: `${fl ? `Full-wave r₀₀ at ${SM.ang}°` : `Effective ε, μ · ${d.thickness_mm.toFixed(2)} mm on metal · plane wave at ${SM.ang}°`} · Z₀ = η₀/cos θ (TE), η₀ cos θ (TM)`,
    curves, match: true, endLabels: true, freqLabels: false, rlCircle: 10, file: `${slug}_smith_zin_${SM.ang}deg.png`,
    chips: [{ labels: angs.map((a) => `${a}°`), cur: `${SM.ang}°`, onPick: (v) => { SM.ang = parseFloat(v); drawSmith(d, slug); } }],
  });
  // reflection loss of the same curves, with the −10 dB line
  const series = data.map(({ p, g }) => ({ x: f, y: g.map((v) => 20 * Math.log10(Math.max(Math.hypot(v[0], v[1]), 1e-6))), color: col[p], w: 2.2,
    dash: p === "TM" && pols.length > 1 ? "6 4" : "none", label: `RL ${p} · θ = ${SM.ang}°` }));
  const lo = Math.min(-12, ...series.flatMap((s) => s.y));
  chartCard(document.getElementById("c-zrl"), {
    title: "Reflection loss", sub: `20 log|Γ| of the curves on the Smith chart · dB · ${pols.join(" and ")}`,
    x: { ...freqTicks(f), label: "Frequency (GHz)", unit: "GHz" }, plotH: 240,
    y: Object.assign(niceAxis(Math.max(lo, -60), 0, 6, { zeroMax: true }), { label: "RL (dB)", unit: " dB", tipDec: 2 }),
    band: { lo: Math.max(lo, -60), hi: -10, label: "RL < −10 dB (90 % absorbed)" }, series, file: `${slug}_reflection_loss_${SM.ang}deg.png`,
  });
}

// ------------------------------------------------------------------ Cole–Cole plot
// ε″ against ε′ (and μ″ against μ′ for a magnetic sample) of the effective medium, one point per frequency. A Debye
// relaxation traces a semicircle; a depressed or skewed arc points to a spread of relaxation times (Cole–Cole,
// Havriliak–Negami), several arcs to several relaxations, and a straight tail rising at low frequency to conduction loss.
export function coleSection(d) {
  const Ms = media(d);
  if (!Ms.length || Ms[0].bulk) return "";
  const mag = Ms.some((M) => M.mu);
  return `<section class="sec" aria-labelledby="pr-cole"><div class="sec-h"><h2 id="pr-cole">Cole–Cole plot</h2>
      <span>ε″ against ε′${mag ? " and μ″ against μ′" : ""} of the effective medium · one marker per frequency · a semicircle is one Debye relaxation</span></div>
    <div class="charts"><figure id="c-cole-e"></figure>${mag ? `<figure id="c-cole-m"></figure>` : ""}</div></section>`;
}

function coleCard(fig, Ms, f, key, sym, slug) {
  const S = [];
  Ms.forEach((M, i) => {
    const q = M[key];
    if (!q) return;
    const col = COLS[i % COLS.length], tag = Ms.length > 1 ? ` · ${M.name}` : "";
    const xs = [], ys = [];
    q.re.forEach((re, k) => { const im = -q.im[k]; if (Number.isFinite(re) && Number.isFinite(im)) { xs.push(re); ys.push(im); } });
    if (!xs.length) return;
    S.push(ser(xs, ys, col, 1.8, "", `${sym}″ vs ${sym}′${tag}`, { marker: true, tip: false }));
    S.push(ser([xs[0]], [ys[0]], C.grey, 0, "", `${f[0].toFixed(2)} GHz${tag}`, { marker: true, tip: false }));
  });
  if (!S.length) return;
  const X = S.flatMap((s) => s.x), Y = S.flatMap((s) => s.y);
  // at least ±5 % of the largest value on each axis, so a nearly constant ε shows as a cluster, not as a large swing
  const pad = (lo, hi, ref) => { const m = (lo + hi) / 2, w = Math.max(hi - lo, 0.1 * ref, 0.02); return [Math.min(lo, m - w / 2) - 0.08 * w, Math.max(hi, m + w / 2) + 0.08 * w]; };
  const ref = Math.max(...X.map(Math.abs), ...Y.map(Math.abs));
  const [x0, x1] = pad(Math.min(...X), Math.max(...X), ref), [y0, y1] = pad(Math.min(...Y), Math.max(...Y), ref);
  const flat = Math.max(...X) - Math.min(...X) < 0.01 * ref && Math.max(...Y) - Math.min(...Y) < 0.01 * ref;
  const xa = niceAxis(x0, x1, 6), ticks = [];
  for (let t = xa.min; t <= xa.max + 1e-9 * xa.step; t += xa.step) ticks.push(+t.toFixed(10));
  chartCard(fig, {
    title: `Cole–Cole plot · ${sym}″ vs ${sym}′`,
    sub: `Effective ${sym} of the run, ${f[0].toFixed(2)}–${f[f.length - 1].toFixed(2)} GHz (grey marker: lowest frequency) · ${sym}″ = −Im ${sym}${flat ? ` · ${sym} changes by less than 1 % over the band: no relaxation inside it` : ""}`,
    x: { min: xa.min, max: xa.max, ticks, dec: xa.dec, label: `${sym}′`, unit: "", head: (xv) => `${sym}′ = ${fmtNum(xv, 3)}` },
    y: Object.assign(niceAxis(Math.min(0, y0), y1, 6), { label: `${sym}″`, unit: "", tipDec: 3 }),
    plotH: 260, series: S, file: `${slug}_cole_cole_${key}.png`,
  });
}

export function drawCole(d, slug) {
  const Ms = media(d);
  if (!Ms.length || Ms[0].bulk) return;
  const f = d.freq_ghz;
  const fe = document.getElementById("c-cole-e"), fm = document.getElementById("c-cole-m");
  if (fe) coleCard(fe, Ms, f, "eps", "ε", slug);
  if (fm) coleCard(fm, Ms, f, "mu", "μ", slug);
}

// ------------------------------------------------------------------ Reflection loss (RL), the absorber figure
// RL = 20 log|Γ| of the sample on a metal plate at normal incidence (−10 dB = 90 % absorbed).
// Waveguide runs: transmission-line model from the run's effective ε, μ (as a VNA measurement + NRW would give),
//   Z_in = Z₀ √(μ/ε) tanh(j 2π f d √(με) / c), at the sample thickness and at other thicknesses d (one effective
//   layer only); ε and μ are interpolated linearly between the run's frequencies for smooth curves.
//   A layered run uses its stack as simulated. One-port runs also show their full-wave RL.
// Plane-wave runs on metal: the full-wave specular r₀₀ at each of the run's angles (TE and TM).
const RLS = { thick: [1, 2, 3, 4, 5] };
const RL_COLS = ["#1D4ED8", "#059669", "#D97706", "#7C3AED", "#DB2777", "#0891B2", "#65A30D", "#9A3412"];
const lerp = (x, y, xs) => xs.map((v) => {
  let i = 1;
  while (i < x.length - 1 && x[i] < v) i++;
  const t = (v - x[i - 1]) / (x[i] - x[i - 1] || 1);
  return y[i - 1] + t * (y[i] - y[i - 1]);
});
const dbG = (g) => 20 * Math.log10(Math.max(Math.hypot(g[0], g[1]), 1e-6));

// effective absorption bandwidth: total width (GHz) where RL ≤ −10 dB, crossings interpolated
function eab(x, y, lim = -10) {
  let w = 0;
  for (let i = 1; i < x.length; i++) {
    const a = y[i - 1] - lim, b = y[i] - lim, dx = x[i] - x[i - 1];
    if (a <= 0 && b <= 0) w += dx;
    else if (a <= 0 || b <= 0) { const t = a / (a - b); w += a <= 0 ? t * dx : (1 - t) * dx; }
  }
  return w;
}

// the separate frequency ranges where RL ≤ lim, crossings interpolated: [[f_from, f_to], ...]
function bands(x, y, lim = -10) {
  const out = [];
  let from = null;
  const cross = (i) => x[i - 1] + (x[i] - x[i - 1]) * (y[i - 1] - lim) / (y[i - 1] - y[i]);
  for (let i = 0; i < x.length; i++) {
    const inside = y[i] <= lim;
    if (inside && from === null) from = i === 0 ? x[0] : cross(i);
    if (!inside && from !== null) { out.push([from, cross(i)]); from = null; }
  }
  if (from !== null) out.push([from, x[x.length - 1]]);
  return out;
}

function rlOk(d) {
  if (d.kind === "floquet") return !!d.r00 && d.backing === "metal";
  const Ms = media(d);
  return Ms.length > 0 && !Ms[0].bulk;
}

export function rlSection(d) {
  if (!rlOk(d)) return "";
  const fl = d.kind === "floquet", vary = !fl && !!d.eps1;
  return `<section class="sec" aria-labelledby="pr-rl"><div class="sec-h"><h2 id="pr-rl">Reflection loss (RL)</h2>
      <span>${fl ? "Full-wave, the array on its metal backing · RL = 20 log|r₀₀|"
        : `The sample on a metal plate at normal incidence, from its effective ε and μ (transmission-line model)${vary ? " · other thicknesses for comparison" : ""}`} · −10 dB = 90 % absorbed</span></div>
    ${vary ? `<div class="pc-f" style="margin:0 0 8px">Thicknesses (mm) <input id="rl-th" type="text" value="${RLS.thick.join(", ")}" style="width:180px" aria-label="Thicknesses to compare, in mm, separated by commas">
      <span class="hint">up to 8 values, plus the sample's own ${d.thickness_mm.toFixed(2)} mm (bold)</span>
      <button type="button" class="btn btn-sec" id="rl-csv" style="height:28px;padding:0 10px;margin-left:auto">CSV</button></div>`
      : `<div class="pc-f" style="margin:0 0 8px;justify-content:flex-end"><button type="button" class="btn btn-sec" id="rl-csv" style="height:28px;padding:0 10px">CSV</button></div>`}
    <div class="charts"><figure id="c-rl"></figure></div>
    <div class="bt-scroll"><table class="keytab" id="t-rl" style="max-width:820px"></table></div>
    ${vary ? rlMapSection(d) + absMapSection(d) + zMapSection(d) : ""}</section>`;
}

export function drawRL(d, slug) {
  const fig = document.getElementById("c-rl");
  if (!fig) return;
  const f = d.freq_ghz, fl = d.kind === "floquet";
  let curves = [], sub;                                    // {label, x, y, color, w, dash, d_mm?}
  if (fl) {
    const pols = POL.v === "Both" ? ["TE", "TM"] : [POL.v];
    d.angles_deg.forEach((a, ia) => pols.forEach((p) => curves.push({
      label: `${p} · θ = ${a}°`, x: f, y: d.r00[ia].map((m) => dbG(m[p === "TE" ? 0 : 3])),
      color: RL_COLS[ia % RL_COLS.length], w: ia === 0 ? 2.6 : 1.8, dash: p === "TM" && pols.length > 1 ? "6 4" : "none" })));
    sub = `Full-wave · ${d.thickness_mm.toFixed(2)} mm on metal · ${pols.join(" and ")} · the run's ${f.length} frequencies`;
  } else {
    const fx = Array.from({ length: 401 }, (_, i) => f[0] + (f[f.length - 1] - f[0]) * i / 400);
    const Ms = d.eps1 ? media(d) : (d.layers || []).map((L) => ({ eps: L.eps, mu: L.mu, thickness_mm: L.thickness_mm }));
    const fine = Ms.map((M) => ({ thickness_mm: M.thickness_mm,
      eps: { re: lerp(f, M.eps.re, fx), im: lerp(f, M.eps.im, fx) }, mu: M.mu ? { re: lerp(f, M.mu.re, fx), im: lerp(f, M.mu.im, fx) } : null }));
    const rl = (layers) => fx.map((fg, i) => dbG(absorberGamma(layers, fg, i, 0, "TE")));
    if (d.eps1) {
      RLS.thick.filter((t) => Math.abs(t - d.thickness_mm) > 1e-3).forEach((t, j) => curves.push({
        label: `d = ${t} mm`, x: fx, y: rl([{ ...fine[0], thickness_mm: t }]), color: RL_COLS[j % RL_COLS.length], w: 1.6, dash: "none", d_mm: t }));
    }
    curves.push({ label: `d = ${d.thickness_mm.toFixed(2)} mm (this sample)`, x: fx, y: rl(fine), color: "#111111", w: 2.8, dash: "none", d_mm: d.thickness_mm, own: true });
    curves.sort((a, b) => a.d_mm - b.d_mm);
    if (d.ports === 1 && d.RL_dB) {                        // one-port: the full-wave RL of the run itself (return loss > 0 → RL < 0)
      curves.push({ label: "Full-wave (this run)", x: f, y: d.RL_dB.map((v) => -Math.abs(v)), color: "#C1121F", w: 0, dash: "none", marker: true, fw: true });
    }
    sub = `Transmission-line model from the effective ε, μ${d.eps1 ? "" : " of each layer"} · normal incidence · ε, μ interpolated between the run's ${f.length} frequencies`;
  }
  const lo = Math.min(-12, ...curves.flatMap((c) => c.y));
  chartCard(fig, {
    title: "Reflection loss vs frequency", sub,
    x: { ...freqTicks(f), label: "Frequency (GHz)", unit: "GHz" }, plotH: 300,
    y: Object.assign(niceAxis(Math.max(lo, -60), 0, 6, { zeroMax: true }), { label: "Reflection loss, RL (dB)", unit: " dB", tipDec: 2 }),
    band: { lo: Math.max(lo, -60), hi: -10, label: "RL ≤ −10 dB (90 % absorbed)" },
    series: curves.map((c) => ser(c.x, c.y, c.color, c.w, c.dash, c.label, c.marker ? { marker: true } : null)),
    file: `${slug}_reflection_loss.png`, journal: true,
  });
  // table: minimum RL, where, and the effective absorption bandwidth inside the band
  const rows = curves.map((c) => {
    const im = c.y.indexOf(Math.min(...c.y)), w = eab(c.x, c.y);
    return `<tr${c.own ? ' style="font-weight:600"' : ""}><td><span class="sq" style="background:${c.color};display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px"></span>${esc(c.label)}</td>
      <td class="mono">${c.y[im].toFixed(2)}</td><td class="mono">${c.x[im].toFixed(2)}</td><td class="mono">${w > 0 ? w.toFixed(2) : "—"}</td>
      <td class="mono">${w > 0 ? bands(c.x, c.y).map(([u, v]) => `${u.toFixed(2)} – ${v.toFixed(2)}`).join(", ") : "—"}</td></tr>`;
  }).join("");
  document.getElementById("t-rl").innerHTML = `<thead><tr><th>Curve</th><th>RL<sub>min</sub> (dB)</th><th>at (GHz)</th><th>EAB, RL ≤ −10 dB (GHz)</th><th>Range(s) (GHz)</th></tr></thead><tbody>${rows}</tbody>
    <caption style="caption-side:bottom;text-align:left;padding-top:6px" class="hint">EAB = effective absorption bandwidth, counted only inside the simulated band ${f[0].toFixed(1)}–${f[f.length - 1].toFixed(1)} GHz.</caption>`;
  drawRLMap(d, slug);
  drawAbsMap(d, slug);
  drawZMap(d, slug);
  const inp = document.getElementById("rl-th");
  if (inp) inp.onchange = () => {
    const v = inp.value.split(/[,;\s]+/).map(Number).filter((x) => x > 0 && x <= 100);
    RLS.thick = [...new Set(v)].slice(0, 8);
    drawRL(d, slug);
  };
  document.getElementById("rl-csv").onclick = () => {
    const xs = curves[0].x, same = curves.every((c) => c.x === xs);
    const lines = ["# ShapeSpro reflection loss, RL = 20 log|Gamma| (dB), sample on a metal plate" + (fl ? ", full-wave r00" : ", transmission-line model from the effective eps, mu")];
    if (same) {
      lines.push(["f (GHz)", ...curves.map((c) => `RL ${c.label} (dB)`)].join(","));
      xs.forEach((x, i) => lines.push([x.toFixed(4), ...curves.map((c) => c.y[i].toFixed(4))].join(",")));
    } else {
      curves.forEach((c) => { lines.push(`# ${c.label}`, "f (GHz),RL (dB)"); c.x.forEach((x, i) => lines.push(`${x.toFixed(4)},${c.y[i].toFixed(4)}`)); });
    }
    save(new Blob([lines.join("\r\n") + "\r\n"], { type: "text/csv" }), `${slug}_reflection_loss.csv`);
  };
}

// ------------------------------------------------------------------ RL heatmap: thickness × frequency
// RL of the simulated effective medium on a metal plate at every thickness in a range (transmission-line model, as the
// curves above): Z_in = Z₀ √(μ/ε) tanh(j 2π f d √(με) / c), RL = 20 log|(Z_in − Z₀)/(Z_in + Z₀)|. Drawn on one canvas
// with real axes (frequency across, thickness up), a colour bar, the −10 and −20 dB contours, the first quarter-wave
// line d = c / (4 f √|εμ|), the sample's own thickness and the deepest point. The PNG is the same drawing on white.
// One effective layer only (the map changes its thickness).
const RLM = { dMin: null, dMax: null, scale: "auto", cmap: "jet", lines: false };
const JET = [[0, 0, 131], [0, 60, 170], [5, 255, 255], [255, 255, 0], [250, 0, 0], [128, 0, 0]];
const VIR = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
function rampRGB(stops, t) {
  t = Math.min(1, Math.max(0, t)) * (stops.length - 1);
  const i = Math.min(Math.floor(t), stops.length - 2), w = t - i;
  return stops[i].map((c, k) => Math.round(c + (stops[i + 1][k] - c) * w));
}

export function rlMapSection(d) {
  if (d.kind === "floquet" || !d.eps1 || !d.eps1.re.every(Number.isFinite)) return "";
  return `<figure id="c-rlmap" class="cc" style="margin-top:14px"></figure>`;
}

// the grid: z[i][j] = RL (dB) at thickness th[i] (ascending) and frequency fx[j]
function rlGrid(d, dMin, dMax) {
  const f = d.freq_ghz, M = media(d)[0];
  const nv = 181, fx = Array.from({ length: nv }, (_, i) => f[0] + (f[f.length - 1] - f[0]) * i / (nv - 1));
  const fine = { eps: { re: lerp(f, M.eps.re, fx), im: lerp(f, M.eps.im, fx) }, mu: M.mu ? { re: lerp(f, M.mu.re, fx), im: lerp(f, M.mu.im, fx) } : null };
  const nu = 141, th = Array.from({ length: nu }, (_, i) => dMin + (dMax - dMin) * i / (nu - 1));
  // RL (dB) and the normalized input impedance Zin/Z0 = (1 + Γ)/(1 − Γ) (normal incidence)
  const zin = [];
  const z = th.map((t) => { const zr = []; zin.push(zr); return fx.map((fg, j) => {
    const g = absorberGamma([{ ...fine, thickness_mm: t }], fg, j, 0, "TE");
    zr.push(cdiv(cadd(cx(1), g), csub(cx(1), g)));
    return Math.max(-60, dbG(g));
  }); });
  const qw = fx.map((fg, j) => {
    const em = Math.hypot(fine.eps.re[j], fine.eps.im[j]) * (fine.mu ? Math.hypot(fine.mu.re[j], fine.mu.im[j]) : 1);
    return C0 / (4 * fg * 1e9 * Math.sqrt(em)) * 1e3;
  });
  return { fx, th, z, qw, zin };
}

// iso-line segments of z = c in data coordinates [[f, d], [f, d]]
function isoSegs(G, c) {
  const { fx, th, z } = G, out = [];
  const at = (a, b) => (c - a) / (b - a);
  const F = (j) => fx[0] + (fx[fx.length - 1] - fx[0]) * j / (fx.length - 1), T = (i) => th[0] + (th[th.length - 1] - th[0]) * i / (th.length - 1);
  for (let i = 0; i < th.length - 1; i++) for (let j = 0; j < fx.length - 1; j++) {
    const q = [z[i][j], z[i][j + 1], z[i + 1][j + 1], z[i + 1][j]], p = [];
    if ((q[0] - c) * (q[1] - c) < 0) p.push([F(j + at(q[0], q[1])), T(i)]);
    if ((q[1] - c) * (q[2] - c) < 0) p.push([F(j + 1), T(i + at(q[1], q[2]))]);
    if ((q[3] - c) * (q[2] - c) < 0) p.push([F(j + at(q[3], q[2])), T(i + 1)]);
    if ((q[0] - c) * (q[3] - c) < 0) p.push([F(j), T(i + at(q[0], q[3]))]);
    for (let k = 0; k + 1 < p.length; k += 2) out.push([p[k], p[k + 1]]);
  }
  return out;
}

// draws the whole figure into ctx (CSS pixels W × H); png = true adds the title on top; png = "journal" is the
// publication figure: no title, Arial, black text and frame, larger type (drawn at 7 in wide, 600 dpi)
function paintRLMap(ctx, W, H, G, S, png) {
  const { fx, th, z } = G;
  const jr = png === "journal";
  const font = (w, px) => jr ? `${w} ${px}px Arial, Helvetica, sans-serif` : `${w} ${px}px Inter, "Segoe UI", system-ui, sans-serif`;
  const ink = jr ? "#000" : "#0F1A2E", sub = jr ? "#000" : "#334155", fs = jr ? 13 : 11.5, fl = jr ? 14 : 12.5;
  ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, W, H);
  const top = jr ? 12 : png ? 52 : 12, L = jr ? 66 : 62, R = jr ? 86 : 92, B = jr ? 48 : 50;
  const pw = W - L - R, ph = H - top - B, x0 = L, y0 = top;
  if (png && !jr) {
    ctx.fillStyle = "#0F1A2E"; ctx.font = font(600, 15); ctx.textAlign = "left"; ctx.textBaseline = "top";
    ctx.fillText(S.title, L, 12);
    ctx.fillStyle = "#4A5A78"; ctx.font = font(400, 11.5); ctx.fillText(S.caption, L, 32);
  }
  const X = (f) => x0 + (f - fx[0]) / (fx[fx.length - 1] - fx[0]) * pw;
  const Y = (t) => y0 + ph - (t - th[0]) / (th[th.length - 1] - th[0]) * ph;
  // the map: one pixel per grid point, smoothed when scaled up
  const img = document.createElement("canvas");
  img.width = fx.length; img.height = th.length;
  const ic = img.getContext("2d"), id = ic.createImageData(fx.length, th.length);
  const stops = S.cmap === "viridis" ? VIR : JET;
  for (let i = 0; i < th.length; i++) for (let j = 0; j < fx.length; j++) {
    const c = rampRGB(stops, (z[i][j] - S.lo) / (S.hi - S.lo)), k = ((th.length - 1 - i) * fx.length + j) * 4;
    id.data[k] = c[0]; id.data[k + 1] = c[1]; id.data[k + 2] = c[2]; id.data[k + 3] = 255;
  }
  ic.putImageData(id, 0, 0);
  ctx.save(); ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, x0, y0, pw, ph); ctx.restore();
  ctx.save(); ctx.beginPath(); ctx.rect(x0, y0, pw, ph); ctx.clip();
  const line = (pts, color, w, dash, halo = "rgba(255,255,255,0.9)") => {   // a line on a halo, readable on any colour
    if (pts.length < 2) return;
    for (const [c, lw, dsh] of [[halo, w + 2.4, []], [color, w, dash]]) {
      ctx.beginPath(); pts.forEach(([f, t], k) => (k ? ctx.lineTo(X(f), Y(t)) : ctx.moveTo(X(f), Y(t))));
      ctx.strokeStyle = c; ctx.lineWidth = lw; ctx.setLineDash(dsh); ctx.stroke();
    }
  };
  const segs = (list, color, w, dash) => {
    for (const [c, lw, dsh] of [["rgba(255,255,255,0.85)", w + 2, []], [color, w, dash]]) {
      ctx.beginPath(); list.forEach(([a, b]) => { ctx.moveTo(X(a[0]), Y(a[1])); ctx.lineTo(X(b[0]), Y(b[1])); });
      ctx.strokeStyle = c; ctx.lineWidth = lw; ctx.setLineDash(dsh); ctx.stroke();
    }
  };
  if (S.lines !== false) {
  for (const c of S.iso || [{ v: -20, color: "#111", w: 1.3, dash: [4, 3] }, { v: -10, color: "#111", w: 1.6, dash: [] }]) {
    segs(isoSegs(c.z ? { ...G, z: c.z } : G, c.v), c.color, c.w, c.dash);
  }
  if (G.qw) line(fx.map((f, j) => [f, G.qw[j]]).filter((p) => p[1] >= th[0] && p[1] <= th[th.length - 1]), "#111", 1.5, [9, 3, 2, 3]);
  if (S.own >= th[0] && S.own <= th[th.length - 1]) line([[fx[0], S.own], [fx[fx.length - 1], S.own]], "#fff", 2, [], "rgba(0,0,0,0.8)");
  }
  if (S.lines !== false && S.best && S.best.rl <= -3) {  // the deepest point
    const bx = X(S.best.f), by = Y(S.best.t);
    ctx.setLineDash([]); ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(bx, by, 5.5, 0, 2 * Math.PI); ctx.fillStyle = "#fff"; ctx.fill(); ctx.strokeStyle = "#111"; ctx.stroke();
    ctx.beginPath(); ctx.arc(bx, by, 2, 0, 2 * Math.PI); ctx.fillStyle = "#111"; ctx.fill();
  }
  ctx.restore();
  // frame and axes
  ctx.setLineDash([]); ctx.strokeStyle = ink; ctx.lineWidth = 1; ctx.strokeRect(x0 + 0.5, y0 + 0.5, pw - 1, ph - 1);
  ctx.fillStyle = sub; ctx.font = font(400, fs);
  const fa = niceAxis(fx[0], fx[fx.length - 1], Math.max(3, Math.round(pw / 90)));
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  for (let v = fa.min; v <= fa.max + 1e-9; v += fa.step) {
    if (v < fx[0] - 1e-9 || v > fx[fx.length - 1] + 1e-9) continue;
    const x = X(v); ctx.beginPath(); ctx.moveTo(x, y0 + ph); ctx.lineTo(x, y0 + ph + 5); ctx.stroke();
    ctx.fillText(fmtNum(v, fa.dec), x, y0 + ph + 8);
  }
  const ta = niceAxis(th[0], th[th.length - 1], Math.max(3, Math.round(ph / 55)));
  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (let v = ta.min; v <= ta.max + 1e-9; v += ta.step) {
    if (v < th[0] - 1e-9 || v > th[th.length - 1] + 1e-9) continue;
    const y = Y(v); ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x0 - 5, y); ctx.stroke();
    ctx.fillText(fmtNum(v, ta.dec), x0 - 8, y);
  }
  ctx.fillStyle = ink; ctx.font = font(jr ? 400 : 500, fl); ctx.textAlign = "center"; ctx.textBaseline = "alphabetic";
  ctx.fillText("Frequency (GHz)", x0 + pw / 2, y0 + ph + (jr ? 42 : 40));
  ctx.save(); ctx.translate(jr ? 20 : 18, y0 + ph / 2); ctx.rotate(-Math.PI / 2); ctx.fillText(jr ? "Thickness (mm)" : "Thickness d (mm)", 0, 0); ctx.restore();
  // colour bar
  const bx = x0 + pw + 18, bw = 14;
  const grd = ctx.createLinearGradient(0, y0 + ph, 0, y0);
  for (let k = 0; k <= 20; k++) grd.addColorStop(k / 20, `rgb(${rampRGB(stops, k / 20).join(",")})`);
  ctx.fillStyle = grd; ctx.fillRect(bx, y0, bw, ph); ctx.strokeRect(bx + 0.5, y0 + 0.5, bw - 1, ph - 1);
  const cLo = Math.min(S.lo, S.hi), cHi = Math.max(S.lo, S.hi), ca = niceAxis(cLo, cHi, 5);
  ctx.fillStyle = sub; ctx.font = font(400, jr ? fs : 11); ctx.textAlign = "left"; ctx.textBaseline = "middle";
  for (let v = ca.min; v <= ca.max + 1e-9; v += ca.step) {
    if (v < cLo - 1e-9 || v > cHi + 1e-9) continue;
    const y = y0 + ph - (v - S.lo) / (S.hi - S.lo) * ph;
    ctx.beginPath(); ctx.moveTo(bx + bw, y); ctx.lineTo(bx + bw + 4, y); ctx.stroke();
    ctx.fillText(fmtNum(v, ca.dec), bx + bw + 7, y);
  }
  ctx.save(); ctx.translate(W - (jr ? 14 : 12), y0 + ph / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center"; ctx.fillStyle = ink;
  ctx.font = font(jr ? 400 : 500, jr ? fl : 12); ctx.fillText(S.barLabel || "RL (dB)", 0, 0); ctx.restore();
  return { x0, y0, pw, ph };
}

export function drawRLMap(d, slug) {
  const fig = document.getElementById("c-rlmap");
  if (!fig) return;
  const own = d.thickness_mm;
  if (RLM.dMin === null) { RLM.dMin = 0.5; RLM.dMax = Math.max(10, Math.ceil(2 * own)); }
  const dMin = Math.max(0.05, Math.min(RLM.dMin, RLM.dMax - 0.1)), dMax = Math.max(RLM.dMax, dMin + 0.1);
  const G = rlGrid(d, dMin, dMax);
  let best = { rl: 0, t: 0, f: 0 };
  G.z.forEach((row, i) => row.forEach((v, j) => { if (v < best.rl) best = { rl: v, t: G.th[i], f: G.fx[j] }; }));
  // widest −10 dB band over the thicknesses (grid count × step)
  const df = G.fx[1] - G.fx[0];
  let wide = { w: 0, t: 0 };
  G.z.forEach((row, i) => { const w = row.filter((v) => v <= -10).length * df; if (w > wide.w) wide = { w, t: G.th[i] }; });
  // the sample's own RL, at its exact thickness
  const M = media(d)[0];
  const ownMin = Math.min(...d.freq_ghz.map((fg, j) => dbG(absorberGamma([{ ...M, thickness_mm: own }], fg, j, 0, "TE"))));
  // colour range: auto = 0 dB down to the deepest value rounded to a nice step (at least −1 dB)
  const NICE = [1, 2, 3, 5, 10, 15, 20, 30, 40, 50, 60];
  const lo = RLM.scale === "auto" ? -(NICE.find((n) => n >= -best.rl - 1e-9) ?? 60) : Number(RLM.scale);
  const S = { lo, hi: 0, cmap: RLM.cmap, own, best, lines: RLM.lines,
    title: "Reflection loss heatmap · thickness × frequency",
    caption: `${d.label || slug} · effective ε, μ of the run on a metal plate, normal incidence (transmission-line model)`
      + (RLM.lines ? ` · black: −10 dB, dashed −20 dB · dash-dot: λ/4 · white: this sample (${own.toFixed(2)} mm)` : "") };
  const deep = best.rl <= -60 ? "below −60 dB" : `${best.rl.toFixed(1)} dB`;
  const sub = `RL = 20 log|Γ| of the simulated effective medium on a metal plate at every thickness from ${fmtNum(dMin, 2)} to ${fmtNum(dMax, 1)} mm`
    + (RLM.lines ? ` · black: RL = −10 dB (90 % absorbed), dashed −20 dB (99 %) · dash-dot: quarter-wave thickness c/(4f√|εμ|) · white: this sample (${own.toFixed(2)} mm)` : "");
  const opt = (v, cur, txt) => `<option value="${v}"${String(v) === String(cur) ? " selected" : ""}>${txt}</option>`;
  fig.className = "cc";
  fig.innerHTML = `
    <div class="cc-h"><figcaption class="cc-t"><b>${S.title}</b><span>${esc(sub)}</span></figcaption>
      <div class="cc-tools">${edBtn("rlm-ed", "RL heatmap")}<button type="button" class="cc-dl" id="rlm-png" title="Save the heatmap as a journal figure: PNG, 7 in wide at 600 dpi, Arial, no title" aria-label="Save the heatmap as a journal PNG">PNG</button>
        <button type="button" class="cc-dl cc-csv" id="rlm-csv" title="Save the RL grid as CSV" aria-label="Save the RL grid as CSV">CSV</button></div></div>
    <div class="pc-f" style="justify-content:flex-start;margin:6px 0 8px">
      <label>Thickness from <input id="rlm-d0" type="number" min="0.05" step="0.1" value="${+dMin.toFixed(2)}" style="width:72px"></label>
      <label>to <input id="rlm-d1" type="number" min="0.2" step="0.5" value="${+dMax.toFixed(2)}" style="width:72px"> mm</label>
      <label>Colour scale <select id="rlm-sc">${opt("auto", RLM.scale, `Auto (0 to ${fmtNum(lo, 0)} dB)`)}${opt(-10, RLM.scale, "0 to −10 dB")}${opt(-20, RLM.scale, "0 to −20 dB")}${opt(-40, RLM.scale, "0 to −40 dB")}${opt(-60, RLM.scale, "0 to −60 dB")}</select></label>
      <label>Colours <select id="rlm-cm">${opt("jet", RLM.cmap, "Rainbow")}${opt("viridis", RLM.cmap, "Viridis")}</select></label>
      <label>Lines <select id="rlm-ln">${opt("0", RLM.lines ? "1" : "0", "Off (clean map)")}${opt("1", RLM.lines ? "1" : "0", "On (contours, λ/4, sample, deepest point)")}</select></label>
    </div>
    <div style="position:relative;width:100%"><canvas style="display:block;width:100%;height:440px" role="img" aria-label="Reflection loss against thickness and frequency"></canvas><div class="hm-tip"></div></div>
    <div class="hint" style="margin-top:6px">Deepest RL ${deep.replace("-", "−")} at d = ${best.t.toFixed(2)} mm, ${best.f.toFixed(2)} GHz${RLM.lines ? " (circle)" : ""} ·
      widest RL ≤ −10 dB band ${wide.w > 0 ? `${wide.w.toFixed(2)} GHz at d = ${wide.t.toFixed(2)} mm` : "none in this range"} ·
      this sample (${own.toFixed(2)} mm): RL<sub>min</sub> ${fmtNum(ownMin, 2)} dB.
      Only the run's band ${d.freq_ghz[0].toFixed(2)}–${d.freq_ghz[d.freq_ghz.length - 1].toFixed(2)} GHz; ε and μ are interpolated between its frequencies.</div>`;
  const cv = fig.querySelector("canvas"), tip = fig.querySelector(".hm-tip");
  let box = null;
  const paint = () => {
    const W = Math.max(320, cv.clientWidth || fig.clientWidth || 800), H = 440, dpr = window.devicePixelRatio || 1;
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
    const ctx = cv.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    box = paintRLMap(ctx, W, H, G, S, false);
  };
  paint();
  if (!cv.clientWidth) requestAnimationFrame(paint);          // not laid out yet: paint again on the next frame
  cv.addEventListener("mouseleave", () => { tip.innerHTML = ""; });
  cv.addEventListener("mousemove", (e) => {
    const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    if (!box || x < box.x0 || x > box.x0 + box.pw || y < box.y0 || y > box.y0 + box.ph) { tip.innerHTML = ""; return; }
    const j = Math.round((x - box.x0) / box.pw * (G.fx.length - 1)), i = Math.round((1 - (y - box.y0) / box.ph) * (G.th.length - 1));
    const v = G.z[i][j], absorbed = 100 * (1 - 10 ** (v / 10));
    tip.innerHTML = `<div class="cc-tip" style="${x < r.width * 0.6 ? `left:${x + 14}px` : `right:${r.width - x + 14}px`};top:${Math.max(4, y - 30)}px;transform:none">
      <div class="h">f ${G.fx[j].toFixed(2)} GHz · d ${G.th[i].toFixed(2)} mm</div><div class="r"><i></i><span>RL</span><b>${fmtNum(v, 2)} dB</b></div>
      <div class="r"><i></i><span>absorbed</span><b>${absorbed.toFixed(1)} %</b></div></div>`;
  });
  const redraw = () => drawRLMap(d, slug);
  const both = () => { drawRLMap(d, slug); drawAbsMap(d, slug); drawZMap(d, slug); };
  fig.querySelector("#rlm-d0").onchange = (e) => { const v = +e.target.value; if (v > 0 && v < 100) { RLM.dMin = v; both(); } };
  fig.querySelector("#rlm-d1").onchange = (e) => { const v = +e.target.value; if (v > 0 && v <= 100) { RLM.dMax = v; both(); } };
  fig.querySelector("#rlm-sc").onchange = (e) => { RLM.scale = e.target.value; redraw(); };
  fig.querySelector("#rlm-cm").onchange = (e) => { RLM.cmap = e.target.value; redraw(); };
  fig.querySelector("#rlm-ln").onchange = (e) => { RLM.lines = e.target.value === "1"; redraw(); };
  // journal figure: 700 × 400 drawing units = 7 × 4 in at 600 dpi (4200 × 2400 px); 13-unit type = 9.4 pt
  const png = () => new Promise((resolve, reject) => {
    const W = 700, H = 400, k = 6, c = Object.assign(document.createElement("canvas"), { width: W * k, height: H * k });
    const ctx = c.getContext("2d"); ctx.scale(k, k);
    paintRLMap(ctx, W, H, G, S, "journal");
    c.toBlob((b) => (b ? pngWithDpi(b, 600).then(resolve, () => resolve(b)) : reject(new Error("could not draw the heatmap"))), "image/png");
  });
  fig.querySelector("#rlm-png").onclick = () => png().then((b) => saveBlob(b, `${slug}_rl_heatmap.png`));
  fig.querySelector("#rlm-csv").onclick = () => {
    const lines = [`# ShapeSpro RL heatmap (dB), effective eps and mu on a metal plate, normal incidence - ${d.label || slug}`,
      "# rows: thickness d (mm), columns: frequency (GHz)", ["d (mm) / f (GHz)", ...G.fx.map((f) => f.toFixed(4))].join(",")];
    G.th.forEach((t, i) => lines.push([t.toFixed(4), ...G.z[i].map((v) => v.toFixed(3))].join(",")));
    downloadCSV(`${slug}_rl_heatmap.csv`, lines);
  };
  registerFigure(fig, `${slug}_rl_heatmap.png`, png);
  fig.querySelector("#rlm-ed").onclick = () => openHeatmapEditor({
    title: "Reflection loss heatmap", file: `${slug}_rl_heatmap`, x: G.fx, y: G.th, z: G.z,
    xLabel: "Frequency (GHz)", yLabel: "Thickness (mm)", barLabel: "RL (dB)", vmin: S.lo, vmax: S.hi, cmap: RLM.cmap,
    overlays: [
      { id: "c10", name: "RL = −10 dB contour", kind: "contour", level: -10, label: "−10 dB", color: "#000000", ls: "solid", lw: 1, on: RLM.lines },
      { id: "c20", name: "RL = −20 dB contour", kind: "contour", level: -20, label: "−20 dB", color: "#000000", ls: "dashed", lw: 0.8, on: RLM.lines },
      { id: "qw", name: "Quarter-wave thickness λ/4", kind: "line", x: G.fx, y: G.qw, color: "#000000", ls: "dashdot", lw: 0.9, on: RLM.lines },
      { id: "own", name: `This sample (${own.toFixed(2)} mm)`, kind: "hline", y: own, color: "#ffffff", ls: "solid", lw: 1.2, on: RLM.lines },
      { id: "best", name: "Deepest point", kind: "point", x: best.f, y: best.t, color: "#000000", ls: "solid", lw: 1, on: RLM.lines && best.rl <= -3 },
    ] });
}

// ------------------------------------------------------------------ Absorption heatmap: thickness × frequency
// Two-port runs: the sample as measured, between the two ports (no metal behind it), at every thickness:
//   A = 1 − |S11|² − |S21|²  (in %), from the run's effective ε, μ.
// S11, S21 of a homogeneous slab of thickness d with reference planes on its faces (femsolver/nrw.py slab_sparams,
// the forward model of the NRW extraction, same convention ε = ε′ − jε″):
//   γ0 = √(kc² − k0²), γ = √(kc² − k0² εμ) (Re ≥ 0), Γ = (μγ0 − γ)/(μγ0 + γ), P = e^(−γd)
//   S11 = Γ(1 − P²)/(1 − Γ²P²),  S21 = P(1 − Γ²)/(1 − Γ²P²)
// kc = π/a for the TE10 mode of the run's waveguide (as measured), or 0 for a plane wave in free space.
// At the sample's own thickness this gives back the run's 1 − |S11|² − |S21|² (shown under the map for comparison).
// One-port runs (sample on a metal plate): A = 1 − |Γ|² of the metal-backed layer, as the RL heatmap.
// Shares the thickness range of the RL heatmap.
const ABM = { scale: "auto", cmap: "jet", lines: false, wave: "guide" };
const cexp = ([a, b]) => { const e = Math.exp(a); return [e * Math.cos(b), e * Math.sin(b)]; };
const abs2 = (z) => z[0] * z[0] + z[1] * z[1];

// two-port grid: A, R = |S11|², T = |S21|² (in %) at thickness th[i] and frequency fx[j]; hw = half-wave thickness
function absGrid2(d, dMin, dMax, wave) {
  const f = d.freq_ghz, M = media(d)[0];
  const nv = 181, fx = Array.from({ length: nv }, (_, i) => f[0] + (f[f.length - 1] - f[0]) * i / (nv - 1));
  const er = lerp(f, M.eps.re, fx), ei = lerp(f, M.eps.im, fx);
  const mr = M.mu ? lerp(f, M.mu.re, fx) : null, mi = M.mu ? lerp(f, M.mu.im, fx) : null;
  const nu = 141, th = Array.from({ length: nu }, (_, i) => dMin + (dMax - dMin) * i / (nu - 1));
  const a = d.settings?.a_mm, kc2 = wave === "guide" && a > 0 ? (Math.PI / (a * 1e-3)) ** 2 : 0;
  const A = th.map(() => []), R = th.map(() => []), T = th.map(() => []), hw = [];
  fx.forEach((fg, j) => {
    const k0 = 2 * Math.PI * fg * 1e9 / C0, mu = M.mu ? cx(mr[j], mi[j]) : cx(1);
    let g0 = csqrt(cx(kc2 - k0 * k0)), g = csqrt(csub(cx(kc2), mul(cx(k0 * k0), mul(cx(er[j], ei[j]), mu))));
    const mg0 = mul(mu, g0), gam = cdiv(csub(mg0, g), cadd(mg0, g)), gam2 = mul(gam, gam);
    hw.push(Math.abs(g[1]) > 0 ? Math.PI / Math.abs(g[1]) * 1e3 : NaN);   // d = λg/2 in the sample: S11 null
    th.forEach((t, i) => {
      const P = cexp([-g[0] * t * 1e-3, -g[1] * t * 1e-3]), P2 = mul(P, P);
      const den = csub(cx(1), mul(gam2, P2));
      const s11 = cdiv(mul(gam, csub(cx(1), P2)), den), s21 = cdiv(mul(P, csub(cx(1), gam2)), den);
      const r = abs2(s11), tr = abs2(s21);
      R[i].push(100 * r); T[i].push(100 * tr); A[i].push(Math.max(0, 100 * (1 - r - tr)));
    });
  });
  return { fx, th, z: A, R, T, qw: hw };
}

export function absMapSection(d) {
  return rlMapSection(d) ? `<figure id="c-absmap" class="cc" style="margin-top:14px"></figure>` : "";
}

export function drawAbsMap(d, slug) {
  const fig = document.getElementById("c-absmap");
  if (!fig) return;
  const own = d.thickness_mm;
  if (RLM.dMin === null) { RLM.dMin = 0.5; RLM.dMax = Math.max(10, Math.ceil(2 * own)); }
  const dMin = Math.max(0.05, Math.min(RLM.dMin, RLM.dMax - 0.1)), dMax = Math.max(RLM.dMax, dMin + 0.1);
  const two = d.ports !== 1 && !!d.S11 && !!d.S21;
  const wave = ABM.wave === "free" || !(d.settings?.a_mm > 0) ? "free" : "guide";
  let G, A, R = null, Tm = null, RLz = null;
  if (two) {
    const Q = absGrid2(d, dMin, dMax, wave);
    A = Q.z; R = Q.R; Tm = Q.T;
    G = { fx: Q.fx, th: Q.th, z: A, qw: Q.qw };
  } else {
    const Q = rlGrid(d, dMin, dMax);
    RLz = Q.z;
    A = Q.z.map((row) => row.map((v) => 100 * (1 - 10 ** (v / 10))));
    G = { fx: Q.fx, th: Q.th, z: A, qw: Q.qw };
  }
  let best = { a: -1, t: 0, f: 0 };
  A.forEach((row, i) => row.forEach((v, j) => { if (v > best.a) best = { a: v, t: G.th[i], f: G.fx[j] }; }));
  // absorption against thickness, averaged over the band, and the thickness where it is largest
  const meanA = A.map((row) => row.reduce((s, v) => s + v, 0) / row.length);
  const iMean = meanA.indexOf(Math.max(...meanA));
  // widest band with A ≥ 90 % (two-port: ≥ 50 % as well) over the thicknesses
  const df = G.fx[1] - G.fx[0], lvl = two ? 50 : 90;
  let wide = { w: 0, t: 0 };
  A.forEach((row, i) => { const w = row.filter((v) => v >= lvl).length * df; if (w > wide.w) wide = { w, t: G.th[i] }; });
  // the sample itself: two-port = the run's own 1 − |S11|² − |S21|² (the measurement); one-port = 1 − |Γ|² on metal
  let ownA;
  if (two) {
    ownA = d.freq_ghz.map((_, j) => 100 * (1 - (d.S11.re[j] ** 2 + d.S11.im[j] ** 2) - (d.S21.re[j] ** 2 + d.S21.im[j] ** 2)));
  } else {
    const M = media(d)[0];
    ownA = d.freq_ghz.map((fg, j) => { const g = absorberGamma([{ ...M, thickness_mm: own }], fg, j, 0, "TE"); return 100 * (1 - abs2(g)); });
  }
  const ownMax = Math.max(...ownA), ownMean = ownA.reduce((a, b) => a + b, 0) / ownA.length;
  // the model at the sample's own thickness (row closest to it), to check against the run
  const iOwn = G.th.reduce((b, t, i) => (Math.abs(t - own) < Math.abs(G.th[b] - own) ? i : b), 0);
  const NICE = [1, 2, 5, 10, 20, 30, 50, 70, 100];
  const hi = ABM.scale === "auto" ? (NICE.find((n) => n >= best.a - 1e-9) ?? 100) : Number(ABM.scale);
  const iso = two ? [{ v: 50, color: "#111", w: 1.3, dash: [4, 3] }, { v: 90, color: "#111", w: 1.6, dash: [] }]
    : [{ v: 99, color: "#111", w: 1.3, dash: [4, 3] }, { v: 90, color: "#111", w: 1.6, dash: [] }];
  const how = two ? `A = 1 − |S11|² − |S21|² of the sample between the two ports (${wave === "guide" ? `TE10 in the ${d.settings.a_mm} mm waveguide, as measured` : "plane wave in free space, normal incidence"})`
    : "A = 1 − |Γ|² of the sample on a metal plate, normal incidence";
  const lineTxt = two ? `black: A = 90 %, dashed 50 % · dash-dot: half-wave thickness (S11 null) · white: this sample (${own.toFixed(2)} mm)`
    : `black: A = 90 %, dashed 99 % · dash-dot: λ/4 · white: this sample (${own.toFixed(2)} mm)`;
  const S = { lo: 0, hi, cmap: ABM.cmap, own, best: { ...best, rl: ABM.lines ? -100 : 0 }, lines: ABM.lines, barLabel: "Absorption (%)", iso,
    title: `Absorption heatmap · thickness × frequency${two ? " · two-port" : ""}`,
    caption: `${d.label || slug} · ${how}, from the effective ε, μ` + (ABM.lines ? ` · ${lineTxt}` : "") };
  const sub = `${how}, from the run's effective ε, μ at every thickness from ${fmtNum(dMin, 2)} to ${fmtNum(dMax, 1)} mm`
    + (two ? "" : " (90 % = RL −10 dB, 99 % = −20 dB)") + (ABM.lines ? ` · ${lineTxt}` : "");
  const opt = (v, cur, txt) => `<option value="${v}"${String(v) === String(cur) ? " selected" : ""}>${txt}</option>`;
  fig.className = "cc";
  fig.innerHTML = `
    <div class="cc-h"><figcaption class="cc-t"><b>${S.title}</b><span>${esc(sub)}</span></figcaption>
      <div class="cc-tools">${edBtn("abm-ed", "absorption heatmap")}<button type="button" class="cc-dl" id="abm-png" title="Save the heatmap as a journal figure: PNG, 7 in wide at 600 dpi, Arial, no title" aria-label="Save the absorption heatmap as a journal PNG">PNG</button>
        <button type="button" class="cc-dl cc-csv" id="abm-csv" title="Save the absorption grid as CSV" aria-label="Save the absorption grid as CSV">CSV</button></div></div>
    <div class="pc-f" style="justify-content:flex-start;margin:6px 0 8px">
      <label>Thickness from <input id="abm-d0" type="number" min="0.05" step="0.1" value="${+dMin.toFixed(2)}" style="width:72px"></label>
      <label>to <input id="abm-d1" type="number" min="0.2" step="0.5" value="${+dMax.toFixed(2)}" style="width:72px"> mm</label>
      ${two && d.settings?.a_mm > 0 ? `<label>Wave <select id="abm-wv">${opt("guide", wave, "Waveguide TE10 (as measured)")}${opt("free", wave, "Plane wave, free space")}</select></label>` : ""}
      <label>Colour scale <select id="abm-sc">${opt("auto", ABM.scale, `Auto (0 to ${hi} %)`)}${opt(100, ABM.scale, "0 to 100 %")}</select></label>
      <label>Colours <select id="abm-cm">${opt("jet", ABM.cmap, "Rainbow")}${opt("viridis", ABM.cmap, "Viridis")}</select></label>
      <label>Lines <select id="abm-ln">${opt("0", ABM.lines ? "1" : "0", "Off (clean map)")}${opt("1", ABM.lines ? "1" : "0", `On (90 / ${two ? 50 : 99} %, ${two ? "λg/2" : "λ/4"}, sample, maximum)`)}</select></label>
    </div>
    <div style="position:relative;width:100%"><canvas style="display:block;width:100%;height:440px" role="img" aria-label="Absorption against thickness and frequency"></canvas><div class="hm-tip"></div></div>
    <div class="hint" style="margin-top:6px">Highest absorption ${best.a.toFixed(1)} % at d = ${best.t.toFixed(2)} mm, ${best.f.toFixed(2)} GHz${ABM.lines ? " (circle)" : ""} ·
      band-mean absorption largest at d = ${G.th[iMean].toFixed(2)} mm (${meanA[iMean].toFixed(1)} %) ·
      widest band with A ≥ ${lvl} % ${wide.w > 0 ? `${wide.w.toFixed(2)} GHz at d = ${wide.t.toFixed(2)} mm` : "none in this range"} ·
      this sample (${own.toFixed(2)} mm)${two ? ", measured 1 − |S11|² − |S21|²" : ""}: A<sub>max</sub> ${ownMax.toFixed(1)} %, band mean ${ownMean.toFixed(1)} %${two ? `; the map at d = ${G.th[iOwn].toFixed(2)} mm gives band mean ${meanA[iOwn].toFixed(1)} %` : ""}.
      The thickness range is shared with the RL heatmap.</div>
    ${two ? `<div class="charts" style="margin-top:10px"><figure id="c-absd"></figure></div>` : ""}`;
  const cv = fig.querySelector("canvas"), tip = fig.querySelector(".hm-tip");
  let box = null;
  const paint = () => {
    const W = Math.max(320, cv.clientWidth || fig.clientWidth || 800), H = 440, dpr = window.devicePixelRatio || 1;
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
    const ctx = cv.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    box = paintRLMap(ctx, W, H, G, S, false);
  };
  paint();
  if (!cv.clientWidth) requestAnimationFrame(paint);
  cv.addEventListener("mouseleave", () => { tip.innerHTML = ""; });
  cv.addEventListener("mousemove", (e) => {
    const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    if (!box || x < box.x0 || x > box.x0 + box.pw || y < box.y0 || y > box.y0 + box.ph) { tip.innerHTML = ""; return; }
    const j = Math.round((x - box.x0) / box.pw * (G.fx.length - 1)), i = Math.round((1 - (y - box.y0) / box.ph) * (G.th.length - 1));
    const rows = two ? `<div class="r"><i></i><span>|S11|²</span><b>${R[i][j].toFixed(1)} %</b></div><div class="r"><i></i><span>|S21|²</span><b>${Tm[i][j].toFixed(1)} %</b></div>`
      : `<div class="r"><i></i><span>RL</span><b>${fmtNum(RLz[i][j], 2)} dB</b></div>`;
    tip.innerHTML = `<div class="cc-tip" style="${x < r.width * 0.6 ? `left:${x + 14}px` : `right:${r.width - x + 14}px`};top:${Math.max(4, y - 30)}px;transform:none">
      <div class="h">f ${G.fx[j].toFixed(2)} GHz · d ${G.th[i].toFixed(2)} mm</div><div class="r"><i></i><span>absorbed</span><b>${A[i][j].toFixed(1)} %</b></div>${rows}</div>`;
  });
  // two-port: absorption against thickness (band mean, and at a few frequencies)
  if (two) {
    const nF = G.fx.length, pick = [0, Math.round((nF - 1) / 2), nF - 1];
    const cols = [C.blue, C.amber, C.pink];
    chartCard(document.getElementById("c-absd"), {
      title: "Absorption vs thickness", sub: `${how} · band mean and at three frequencies · vertical line: this sample (${own.toFixed(2)} mm)`,
      x: (() => {
        const na = niceAxis(dMin, dMax, 6), ticks = [];
        for (let v = Math.ceil(dMin / na.step - 1e-9) * na.step; v <= dMax + 1e-9; v += na.step) ticks.push(+v.toFixed(6));
        return { min: dMin, max: dMax, ticks, dec: na.dec, label: "Thickness (mm)", unit: " mm" };
      })(), plotH: 260,
      y: Object.assign(niceAxis(0, Math.max(10, hi), 5, { zeroMin: true }), { label: "Absorption (%)", unit: " %", tipDec: 1 }),
      series: [ser(G.th, meanA, "#111111", 2.6, "none", `Band mean ${G.fx[0].toFixed(1)}–${G.fx[nF - 1].toFixed(1)} GHz`),
        ...pick.map((j, k) => ser(G.th, A.map((row) => row[j]), cols[k], 1.6, "6 4", `${G.fx[j].toFixed(2)} GHz`)),
        ...(own >= dMin && own <= dMax ? [ser([own, own], [0, Math.max(10, hi)], "#8A94A6", 1, "2 3", `This sample (${own.toFixed(2)} mm)`)] : [])],
      file: `${slug}_absorption_vs_thickness.png`, journal: true,
    });
  }
  const redraw = () => { drawRLMap(d, slug); drawAbsMap(d, slug); drawZMap(d, slug); };
  fig.querySelector("#abm-d0").onchange = (e) => { const v = +e.target.value; if (v > 0 && v < 100) { RLM.dMin = v; redraw(); } };
  fig.querySelector("#abm-d1").onchange = (e) => { const v = +e.target.value; if (v > 0 && v <= 100) { RLM.dMax = v; redraw(); } };
  const wv = fig.querySelector("#abm-wv");
  if (wv) wv.onchange = (e) => { ABM.wave = e.target.value; drawAbsMap(d, slug); };
  fig.querySelector("#abm-sc").onchange = (e) => { ABM.scale = e.target.value; drawAbsMap(d, slug); };
  fig.querySelector("#abm-cm").onchange = (e) => { ABM.cmap = e.target.value; drawAbsMap(d, slug); };
  fig.querySelector("#abm-ln").onchange = (e) => { ABM.lines = e.target.value === "1"; drawAbsMap(d, slug); };
  const png = () => new Promise((resolve, reject) => {
    const W = 700, H = 400, k = 6, c = Object.assign(document.createElement("canvas"), { width: W * k, height: H * k });
    const ctx = c.getContext("2d"); ctx.scale(k, k);
    paintRLMap(ctx, W, H, G, S, "journal");
    c.toBlob((b) => (b ? pngWithDpi(b, 600).then(resolve, () => resolve(b)) : reject(new Error("could not draw the heatmap"))), "image/png");
  });
  fig.querySelector("#abm-png").onclick = () => png().then((b) => saveBlob(b, `${slug}_absorption_heatmap.png`));
  fig.querySelector("#abm-csv").onclick = () => {
    const head = (what) => [`# ShapeSpro absorption heatmap, ${what}, ${how.replace(/[−²]/g, (c) => (c === "−" ? "-" : "^2"))} - ${d.label || slug}`,
      "# rows: thickness d (mm), columns: frequency (GHz)", ["d (mm) / f (GHz)", ...G.fx.map((f) => f.toFixed(4))].join(",")];
    const lines = head("A (%)");
    G.th.forEach((t, i) => lines.push([t.toFixed(4), ...A[i].map((v) => v.toFixed(3))].join(",")));
    if (two) {
      lines.push("", ...head("|S11|^2 (%)"));
      G.th.forEach((t, i) => lines.push([t.toFixed(4), ...R[i].map((v) => v.toFixed(3))].join(",")));
      lines.push("", ...head("|S21|^2 (%)"));
      G.th.forEach((t, i) => lines.push([t.toFixed(4), ...Tm[i].map((v) => v.toFixed(3))].join(",")));
    }
    downloadCSV(`${slug}_absorption_heatmap.csv`, lines);
  };
  registerFigure(fig, `${slug}_absorption_heatmap.png`, png);
  fig.querySelector("#abm-ed").onclick = () => openHeatmapEditor({
    title: "Absorption heatmap", file: `${slug}_absorption_heatmap`, x: G.fx, y: G.th, z: A,
    xLabel: "Frequency (GHz)", yLabel: "Thickness (mm)", barLabel: "Absorption (%)", vmin: S.lo, vmax: S.hi, cmap: ABM.cmap,
    overlays: two ? [
      { id: "a90", name: "A = 90 % contour", kind: "contour", level: 90, label: "90 %", color: "#000000", ls: "solid", lw: 1, on: ABM.lines },
      { id: "a50", name: "A = 50 % contour", kind: "contour", level: 50, label: "50 %", color: "#000000", ls: "dashed", lw: 0.8, on: ABM.lines },
      { id: "hw", name: "Half-wave thickness λg/2 (S11 null)", kind: "line", x: G.fx, y: G.qw, color: "#000000", ls: "dashdot", lw: 0.9, on: ABM.lines },
      { id: "own", name: `This sample (${own.toFixed(2)} mm)`, kind: "hline", y: own, color: "#ffffff", ls: "solid", lw: 1.2, on: ABM.lines },
      { id: "best", name: "Highest absorption", kind: "point", x: best.f, y: best.t, color: "#000000", ls: "solid", lw: 1, on: ABM.lines },
    ] : [
      { id: "a90", name: "A = 90 % contour (RL −10 dB)", kind: "contour", level: 90, label: "90 %", color: "#000000", ls: "solid", lw: 1, on: ABM.lines },
      { id: "a99", name: "A = 99 % contour (RL −20 dB)", kind: "contour", level: 99, label: "99 %", color: "#000000", ls: "dashed", lw: 0.8, on: ABM.lines },
      { id: "qw", name: "Quarter-wave thickness λ/4", kind: "line", x: G.fx, y: G.qw, color: "#000000", ls: "dashdot", lw: 0.9, on: ABM.lines },
      { id: "own", name: `This sample (${own.toFixed(2)} mm)`, kind: "hline", y: own, color: "#ffffff", ls: "solid", lw: 1.2, on: ABM.lines },
      { id: "best", name: "Highest absorption", kind: "point", x: best.f, y: best.t, color: "#000000", ls: "solid", lw: 1, on: ABM.lines },
    ] });
}

// ------------------------------------------------------------------ Impedance matching heatmap: thickness × frequency
// The impedance matching index |Zin/Z0| of the same metal-backed layer, Zin/Z0 = (1 + Γ)/(1 − Γ), which for one layer
// is √(μ/ε) tanh(j 2π f d √(με) / c). |Zin/Z0| = 1 is a perfect match (the wave enters without reflection at the front
// face); ≈ 0.8–1.2 is the usual "good match" band. A good match only absorbs if the layer also attenuates, so the
// RL = −10 dB line can be drawn on top. Shares the thickness range of the RL heatmap.
const ZM = { scale: "auto", cmap: "jet", lines: false };

export function zMapSection(d) {
  return rlMapSection(d) ? `<figure id="c-zmap" class="cc" style="margin-top:14px"></figure>` : "";
}

export function drawZMap(d, slug) {
  const fig = document.getElementById("c-zmap");
  if (!fig) return;
  const own = d.thickness_mm;
  if (RLM.dMin === null) { RLM.dMin = 0.5; RLM.dMax = Math.max(10, Math.ceil(2 * own)); }
  const dMin = Math.max(0.05, Math.min(RLM.dMin, RLM.dMax - 0.1)), dMax = Math.max(RLM.dMax, dMin + 0.1);
  const R = rlGrid(d, dMin, dMax);
  const Z = R.zin.map((row) => row.map((v) => Math.hypot(v[0], v[1])));
  const G = { fx: R.fx, th: R.th, z: Z, qw: R.qw };
  // closest to a perfect match
  let best = { z: Infinity, t: 0, f: 0 };
  Z.forEach((row, i) => row.forEach((v, j) => { if (Math.abs(v - 1) < Math.abs(best.z - 1)) best = { z: v, t: G.th[i], f: G.fx[j] }; }));
  // share of the map in the 0.8–1.2 band, and the widest such band over the thicknesses
  const df = G.fx[1] - G.fx[0];
  let wide = { w: 0, t: 0 };
  Z.forEach((row, i) => { const w = row.filter((v) => v >= 0.8 && v <= 1.2).length * df; if (w > wide.w) wide = { w, t: G.th[i] }; });
  // the sample's own |Zin/Z0| at its exact thickness and the run's frequencies
  const M = media(d)[0];
  const ownZ = d.freq_ghz.map((fg, j) => {
    const g = absorberGamma([{ ...M, thickness_mm: own }], fg, j, 0, "TE"), v = cdiv(cadd(cx(1), g), csub(cx(1), g));
    return { f: fg, z: Math.hypot(v[0], v[1]) };
  });
  const ownBest = ownZ.reduce((a, b) => (Math.abs(b.z - 1) < Math.abs(a.z - 1) ? b : a));
  // colour range: |Z| = 1 sits in the middle of the auto scale 0–2; wider ranges on request
  const hi = ZM.scale === "auto" ? 2 : Number(ZM.scale);
  const S = { lo: 0, hi, cmap: ZM.cmap, own, best: { ...best, rl: ZM.lines ? -100 : 0 }, lines: ZM.lines, barLabel: "|Zin/Z0|",
    iso: [{ v: 0.8, color: "#111", w: 1.3, dash: [4, 3] }, { v: 1.2, color: "#111", w: 1.3, dash: [4, 3] }, { v: 1, color: "#fff", w: 1.8, dash: [] }],
    title: "Impedance matching heatmap · thickness × frequency",
    caption: `${d.label || slug} · |Zin/Z0| of the effective ε, μ on a metal plate, normal incidence (transmission-line model)`
      + (ZM.lines ? ` · white: |Zin/Z0| = 1, dashed 0.8 and 1.2 · dash-dot: λ/4 · white band: this sample (${own.toFixed(2)} mm)` : "") };
  const sub = `Impedance matching index |Zin/Z0|, Zin = Z0 √(μ/ε) tanh(j2πfd√(με)/c), of the simulated effective medium on a metal plate at every thickness from ${fmtNum(dMin, 2)} to ${fmtNum(dMax, 1)} mm · 1 = perfect match, colours above ${hi} clipped`
    + (ZM.lines ? ` · white: |Zin/Z0| = 1 · dashed: 0.8 and 1.2 · dash-dot: quarter-wave thickness · white band: this sample (${own.toFixed(2)} mm)` : "");
  const opt = (v, cur, txt) => `<option value="${v}"${String(v) === String(cur) ? " selected" : ""}>${txt}</option>`;
  fig.className = "cc";
  fig.innerHTML = `
    <div class="cc-h"><figcaption class="cc-t"><b>${S.title}</b><span>${esc(sub)}</span></figcaption>
      <div class="cc-tools">${edBtn("zm-ed", "impedance matching heatmap")}<button type="button" class="cc-dl" id="zm-png" title="Save the heatmap as a journal figure: PNG, 7 in wide at 600 dpi, Arial, no title" aria-label="Save the impedance matching heatmap as a journal PNG">PNG</button>
        <button type="button" class="cc-dl cc-csv" id="zm-csv" title="Save the |Zin/Z0| grid (and Re, Im) as CSV" aria-label="Save the impedance grid as CSV">CSV</button></div></div>
    <div class="pc-f" style="justify-content:flex-start;margin:6px 0 8px">
      <label>Thickness from <input id="zm-d0" type="number" min="0.05" step="0.1" value="${+dMin.toFixed(2)}" style="width:72px"></label>
      <label>to <input id="zm-d1" type="number" min="0.2" step="0.5" value="${+dMax.toFixed(2)}" style="width:72px"> mm</label>
      <label>Colour scale <select id="zm-sc">${opt("auto", ZM.scale, "0 to 2 (1 in the middle)")}${opt(3, ZM.scale, "0 to 3")}${opt(5, ZM.scale, "0 to 5")}${opt(10, ZM.scale, "0 to 10")}</select></label>
      <label>Colours <select id="zm-cm">${opt("jet", ZM.cmap, "Rainbow")}${opt("viridis", ZM.cmap, "Viridis")}</select></label>
      <label>Lines <select id="zm-ln">${opt("0", ZM.lines ? "1" : "0", "Off (clean map)")}${opt("1", ZM.lines ? "1" : "0", "On (|Z| = 1, 0.8 / 1.2, λ/4, sample, best match)")}</select></label>
    </div>
    <div style="position:relative;width:100%"><canvas style="display:block;width:100%;height:440px" role="img" aria-label="Impedance matching index against thickness and frequency"></canvas><div class="hm-tip"></div></div>
    <div class="hint" style="margin-top:6px">Closest to a perfect match |Zin/Z0| = ${best.z.toFixed(3)} at d = ${best.t.toFixed(2)} mm, ${best.f.toFixed(2)} GHz${ZM.lines ? " (circle)" : ""} ·
      widest band with 0.8 ≤ |Zin/Z0| ≤ 1.2 ${wide.w > 0 ? `${wide.w.toFixed(2)} GHz at d = ${wide.t.toFixed(2)} mm` : "none in this range"} ·
      this sample (${own.toFixed(2)} mm): closest |Zin/Z0| ${ownBest.z.toFixed(3)} at ${ownBest.f.toFixed(2)} GHz.
      A good match absorbs only if the layer also attenuates; compare with the RL heatmap. The thickness range is shared with it.</div>`;
  const cv = fig.querySelector("canvas"), tip = fig.querySelector(".hm-tip");
  let box = null;
  const paint = () => {
    const W = Math.max(320, cv.clientWidth || fig.clientWidth || 800), H = 440, dpr = window.devicePixelRatio || 1;
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
    const ctx = cv.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    box = paintRLMap(ctx, W, H, G, S, false);
  };
  paint();
  if (!cv.clientWidth) requestAnimationFrame(paint);
  cv.addEventListener("mouseleave", () => { tip.innerHTML = ""; });
  cv.addEventListener("mousemove", (e) => {
    const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    if (!box || x < box.x0 || x > box.x0 + box.pw || y < box.y0 || y > box.y0 + box.ph) { tip.innerHTML = ""; return; }
    const j = Math.round((x - box.x0) / box.pw * (G.fx.length - 1)), i = Math.round((1 - (y - box.y0) / box.ph) * (G.th.length - 1));
    const zc = R.zin[i][j];
    tip.innerHTML = `<div class="cc-tip" style="${x < r.width * 0.6 ? `left:${x + 14}px` : `right:${r.width - x + 14}px`};top:${Math.max(4, y - 30)}px;transform:none">
      <div class="h">f ${G.fx[j].toFixed(2)} GHz · d ${G.th[i].toFixed(2)} mm</div><div class="r"><i></i><span>|Zin/Z0|</span><b>${Z[i][j].toFixed(3)}</b></div>
      <div class="r"><i></i><span>Zin/Z0</span><b>${fmtNum(zc[0], 3)} ${zc[1] < 0 ? "−" : "+"} j${fmtNum(Math.abs(zc[1]), 3)}</b></div>
      <div class="r"><i></i><span>RL</span><b>${fmtNum(R.z[i][j], 2)} dB</b></div></div>`;
  });
  const redraw = () => { drawRLMap(d, slug); drawAbsMap(d, slug); drawZMap(d, slug); };
  fig.querySelector("#zm-d0").onchange = (e) => { const v = +e.target.value; if (v > 0 && v < 100) { RLM.dMin = v; redraw(); } };
  fig.querySelector("#zm-d1").onchange = (e) => { const v = +e.target.value; if (v > 0 && v <= 100) { RLM.dMax = v; redraw(); } };
  fig.querySelector("#zm-sc").onchange = (e) => { ZM.scale = e.target.value; drawZMap(d, slug); };
  fig.querySelector("#zm-cm").onchange = (e) => { ZM.cmap = e.target.value; drawZMap(d, slug); };
  fig.querySelector("#zm-ln").onchange = (e) => { ZM.lines = e.target.value === "1"; drawZMap(d, slug); };
  const png = () => new Promise((resolve, reject) => {
    const W = 700, H = 400, k = 6, c = Object.assign(document.createElement("canvas"), { width: W * k, height: H * k });
    const ctx = c.getContext("2d"); ctx.scale(k, k);
    paintRLMap(ctx, W, H, G, S, "journal");
    c.toBlob((b) => (b ? pngWithDpi(b, 600).then(resolve, () => resolve(b)) : reject(new Error("could not draw the heatmap"))), "image/png");
  });
  fig.querySelector("#zm-png").onclick = () => png().then((b) => saveBlob(b, `${slug}_impedance_matching_heatmap.png`));
  fig.querySelector("#zm-csv").onclick = () => {
    const head = (what) => [`# ShapeSpro impedance matching heatmap, ${what}, Zin/Z0 = (1 + Gamma)/(1 - Gamma), effective eps and mu on a metal plate, normal incidence - ${d.label || slug}`,
      "# rows: thickness d (mm), columns: frequency (GHz)", ["d (mm) / f (GHz)", ...G.fx.map((f) => f.toFixed(4))].join(",")];
    const lines = head("|Zin/Z0|");
    G.th.forEach((t, i) => lines.push([t.toFixed(4), ...Z[i].map((v) => v.toFixed(5))].join(",")));
    lines.push("", ...head("Re(Zin/Z0)"));
    G.th.forEach((t, i) => lines.push([t.toFixed(4), ...R.zin[i].map((v) => v[0].toFixed(5))].join(",")));
    lines.push("", ...head("Im(Zin/Z0)"));
    G.th.forEach((t, i) => lines.push([t.toFixed(4), ...R.zin[i].map((v) => v[1].toFixed(5))].join(",")));
    downloadCSV(`${slug}_impedance_matching_heatmap.csv`, lines);
  };
  registerFigure(fig, `${slug}_impedance_matching_heatmap.png`, png);
  fig.querySelector("#zm-ed").onclick = () => openHeatmapEditor({
    title: "Impedance matching heatmap", file: `${slug}_impedance_matching_heatmap`, x: G.fx, y: G.th, z: Z,
    xLabel: "Frequency (GHz)", yLabel: "Thickness (mm)", barLabel: "$|Z_{\\mathrm{in}}/Z_0|$", vmin: S.lo, vmax: S.hi, cmap: ZM.cmap,
    overlays: [
      { id: "z1", name: "|Zin/Z0| = 1 contour (perfect match)", kind: "contour", level: 1, label: "1", color: "#ffffff", ls: "solid", lw: 1.2, on: ZM.lines },
      { id: "z08", name: "|Zin/Z0| = 0.8 contour", kind: "contour", level: 0.8, label: "0.8", color: "#000000", ls: "dashed", lw: 0.8, on: ZM.lines },
      { id: "z12", name: "|Zin/Z0| = 1.2 contour", kind: "contour", level: 1.2, label: "1.2", color: "#000000", ls: "dashed", lw: 0.8, on: ZM.lines },
      { id: "rl10", name: "RL = −10 dB contour", kind: "contour", level: -10, z: R.z, label: "−10 dB", color: "#000000", ls: "dotted", lw: 1, on: false },
      { id: "qw", name: "Quarter-wave thickness λ/4", kind: "line", x: G.fx, y: G.qw, color: "#000000", ls: "dashdot", lw: 0.9, on: ZM.lines },
      { id: "own", name: `This sample (${own.toFixed(2)} mm)`, kind: "hline", y: own, color: "#ffffff", ls: "solid", lw: 1.2, on: ZM.lines },
      { id: "best", name: "Best match", kind: "point", x: best.f, y: best.t, color: "#000000", ls: "solid", lw: 1, on: ZM.lines },
    ] });
}

// ------------------------------------------------------------------ Delta-function map: impedance match vs attenuation
// The delta-function method (Ma et al., J. Mater. Chem. A 2013) asks whether a thickness d at frequency f absorbs
// because the wave both enters (impedance match) and is attenuated on its way to the metal and back:
//   |Δ| = |sinh²(K f d) − M|,  δe = atan(ε″/ε′), δm = atan(μ″/μ′)
//   K = 4π √(μ′ε′) sin((δe + δm)/2) / (c cos δe cos δm)
//   M = 4 μ′ cos δe ε′ cos δm / [(μ′ cos δe − ε′ cos δm)² + tan²((δm − δe)/2) (μ′ cos δe + ε′ cos δm)²]
// The smaller |Δ|, the better: |Δ| ≤ 0.2 is a good match, ≤ 0.4 acceptable. Drawn over the same thickness × frequency
// grid as the RL heatmap, with the RL = −10 dB line of the same ε, μ for comparison. ε, μ: the run's effective
// medium (as the RL map) or the full-NRW ε and μ (constitutive.js), which keeps any magnetic response.
const DLT = { src: "run", cap: "auto", dMin: null, dMax: null, cmap: "jet" };

export function deltaSection(d) {
  if (!rlMapSection(d)) return "";
  return `<section class="sec" aria-labelledby="pr-dlt"><div class="sec-h"><h2 id="pr-dlt">Impedance matching and attenuation: delta-function map</h2>
      <span>|Δ| = |sinh²(K f d) − M| over thickness × frequency · small |Δ|: the wave enters the absorber and is attenuated before it returns · ≤ 0.2 good, ≤ 0.4 acceptable</span></div>
    <figure id="c-delta" class="cc"></figure></section>`;
}

function deltaGrid(M, f, dMin, dMax) {
  const nv = 181, fx = Array.from({ length: nv }, (_, i) => f[0] + (f[f.length - 1] - f[0]) * i / (nv - 1));
  const e1 = lerp(f, M.eps.re, fx), e2 = lerp(f, M.eps.im, fx).map((v) => -v);
  const u1 = M.mu ? lerp(f, M.mu.re, fx) : fx.map(() => 1), u2 = M.mu ? lerp(f, M.mu.im, fx).map((v) => -v) : fx.map(() => 0);
  const KM = fx.map((fg, j) => {
    const de = Math.atan2(e2[j], e1[j]), dm = Math.atan2(u2[j], u1[j]);
    const a = u1[j] * Math.cos(de), b = e1[j] * Math.cos(dm);
    const K = 4 * Math.PI * Math.sqrt(Math.max(u1[j] * e1[j], 0)) * Math.sin((de + dm) / 2) / (C0 * Math.cos(de) * Math.cos(dm));
    const Mt = 4 * a * b / ((a - b) ** 2 + Math.tan((dm - de) / 2) ** 2 * (a + b) ** 2);
    return { K, M: Mt, f: fg * 1e9 };
  });
  const fine = { eps: { re: e1, im: e2.map((v) => -v) }, mu: { re: u1, im: u2.map((v) => -v) } };
  const nu = 141, th = Array.from({ length: nu }, (_, i) => dMin + (dMax - dMin) * i / (nu - 1));
  const z = th.map((t) => KM.map(({ K, M: Mt, f: fh }) => { const s = Math.sinh(K * fh * t * 1e-3); return Math.min(Math.abs(s * s - Mt), 1e3); }));
  const rl = th.map((t) => fx.map((fg, j) => Math.max(-60, dbG(absorberGamma([{ ...fine, thickness_mm: t }], fg, j, 0, "TE")))));
  return { fx, th, z, rl, KM };
}

export function drawDelta(d, slug) {
  const fig = document.getElementById("c-delta");
  if (!fig) return;
  const own = d.thickness_mm, f = d.freq_ghz;
  const alt = nrwMedium(d);
  if (!alt) DLT.src = "run";
  const M = DLT.src === "nrw" && alt ? alt : media(d)[0];
  if (DLT.dMin === null) { DLT.dMin = 0.5; DLT.dMax = Math.max(10, Math.ceil(2 * own)); }
  const dMin = Math.max(0.05, Math.min(DLT.dMin, DLT.dMax - 0.1)), dMax = Math.max(DLT.dMax, dMin + 0.1);
  const G = deltaGrid(M, f, dMin, dMax);
  // the share of the map that matches, and the sample's own thickness
  const all = G.z.flat(), share = (lim) => 100 * all.filter((v) => v <= lim).length / all.length;
  const ownRow = (() => { const g = deltaGrid(M, f, own, own + 1e-6); return g.z[0]; })();
  const df = G.fx[1] - G.fx[0], w02 = ownRow.filter((v) => v <= 0.2).length * df, w04 = ownRow.filter((v) => v <= 0.4).length * df;
  const jMin = ownRow.indexOf(Math.min(...ownRow));
  // auto colour range: |Δ| grows as sinh², so a range set by the large values hides the matched band. 0 to 1 when
  // anything matches (the 0.2 / 0.4 contours readable, larger values clipped), else 0 to twice the smallest value
  const NICE = [0.5, 1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000];
  const none = share(0.4) === 0, vMin = Math.min(...all);
  const autoHi = none ? NICE.find((n) => n >= 2 * vMin) ?? 1000 : 1, cap = DLT.cap === "auto" ? autoHi : +DLT.cap;
  const S = { lo: 0, hi: cap, cmap: DLT.cmap, own, best: null, barLabel: "|Δ|",
    iso: [{ v: 0.2, color: "#111", w: 1.6, dash: [] }, { v: 0.4, color: "#111", w: 1.3, dash: [4, 3] }, { z: G.rl, v: -10, color: "#fff", w: 1.4, dash: [2, 3] }],
    title: "Delta-function map · |Δ| over thickness × frequency",
    caption: `${d.label || slug} · ${M.name === "Effective" ? "effective ε, μ of the run" : M.name} · black: |Δ| = 0.2, dashed 0.4 · white dotted: RL = −10 dB · white: this sample (${own.toFixed(2)} mm)` };
  const opt = (v, cur, txt) => `<option value="${v}"${String(v) === String(cur) ? " selected" : ""}>${txt}</option>`;
  fig.className = "cc";
  fig.innerHTML = `
    <div class="cc-h"><figcaption class="cc-t"><b>${S.title}</b><span>${esc(`From ${M.name === "Effective" ? "the run's effective ε, μ (the same as the RL heatmap)" : "the full-NRW ε and μ (keeps a magnetic response)"} · black: |Δ| = 0.2 (good), dashed 0.4 (acceptable) · white dotted: RL = −10 dB of the same medium · white: this sample (${own.toFixed(2)} mm)`)}</span></figcaption>
      <div class="cc-tools">${edBtn("dlt-ed", "delta-function map")}<button type="button" class="cc-dl" id="dlt-png" title="Save the map as PNG (white background)" aria-label="Save the delta map as PNG">PNG</button>
        <button type="button" class="cc-dl cc-csv" id="dlt-csv" title="Save the |Δ| grid as CSV" aria-label="Save the delta grid as CSV">CSV</button></div></div>
    <div class="pc-f" style="justify-content:flex-start;margin:6px 0 8px">
      <label>ε, μ from <select id="dlt-src">${opt("run", DLT.src, "Run (as RL heatmap)")}${alt ? opt("nrw", DLT.src, "Full NRW (ε and μ)") : ""}</select></label>
      <label>Thickness from <input id="dlt-d0" type="number" min="0.05" step="0.1" value="${+dMin.toFixed(2)}" style="width:72px"></label>
      <label>to <input id="dlt-d1" type="number" min="0.2" step="0.5" value="${+dMax.toFixed(2)}" style="width:72px"> mm</label>
      <label>Colour scale <select id="dlt-cap">${opt("auto", DLT.cap, `Auto (0 to ${fmtNum(autoHi, 1)})`)}${opt(0.5, DLT.cap, "0 to 0.5")}${opt(1, DLT.cap, "0 to 1")}${opt(2, DLT.cap, "0 to 2")}${opt(5, DLT.cap, "0 to 5")}</select></label>
      <label>Colours <select id="dlt-cm">${opt("jet", DLT.cmap, "Rainbow")}${opt("viridis", DLT.cmap, "Viridis")}</select></label>
    </div>
    <div style="position:relative;width:100%"><canvas style="display:block;width:100%;height:440px" role="img" aria-label="Delta function against thickness and frequency"></canvas><div class="hm-tip"></div></div>
    ${none ? `<div class="alert warn" style="margin:8px 0 0"><strong>No thickness from ${fmtNum(dMin, 2)} to ${fmtNum(dMax, 1)} mm is matched (|Δ| > 0.4 everywhere)</strong><span>The smallest |Δ| on the map is ${fmtNum(Math.min(...all), 3)}: the attenuation of this medium is too low to absorb a quarter-wave layer in this band. Raise the loss (tan δ, conductive filler) or the thickness range.</span></div>` : ""}
    <div class="hint" style="margin-top:6px">|Δ| ≤ 0.2 over ${share(0.2).toFixed(1)} % of the map, ≤ 0.4 over ${share(0.4).toFixed(1)} % ·
      this sample (${own.toFixed(2)} mm): smallest |Δ| ${fmtNum(ownRow[jMin], 3)} at ${G.fx[jMin].toFixed(2)} GHz, |Δ| ≤ 0.2 over ${w02.toFixed(2)} GHz, ≤ 0.4 over ${w04.toFixed(2)} GHz.
      The delta function describes the first (quarter-wave) match: where RL ≤ −10 dB but |Δ| is large, the absorption comes from a higher-order (3λ/4, 5λ/4 …) resonance; where |Δ| is small but RL is not, the attenuation and the matching only nearly balance.</div>`;
  const cv = fig.querySelector("canvas"), tip = fig.querySelector(".hm-tip");
  let box = null;
  const paint = () => {
    const W = Math.max(320, cv.clientWidth || fig.clientWidth || 800), H = 440, dpr = window.devicePixelRatio || 1;
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
    const ctx = cv.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    box = paintRLMap(ctx, W, H, G, S, false);
  };
  paint();
  if (!cv.clientWidth) requestAnimationFrame(paint);
  cv.addEventListener("mouseleave", () => { tip.innerHTML = ""; });
  cv.addEventListener("mousemove", (e) => {
    const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    if (!box || x < box.x0 || x > box.x0 + box.pw || y < box.y0 || y > box.y0 + box.ph) { tip.innerHTML = ""; return; }
    const j = Math.round((x - box.x0) / box.pw * (G.fx.length - 1)), i = Math.round((1 - (y - box.y0) / box.ph) * (G.th.length - 1));
    tip.innerHTML = `<div class="cc-tip" style="${x < r.width * 0.6 ? `left:${x + 14}px` : `right:${r.width - x + 14}px`};top:${Math.max(4, y - 30)}px;transform:none">
      <div class="h">f ${G.fx[j].toFixed(2)} GHz · d ${G.th[i].toFixed(2)} mm</div><div class="r"><i></i><span>|Δ|</span><b>${fmtNum(G.z[i][j], 3)}</b></div>
      <div class="r"><i></i><span>RL</span><b>${fmtNum(G.rl[i][j], 2)} dB</b></div></div>`;
  });
  const redraw = () => drawDelta(d, slug);
  fig.querySelector("#dlt-src").onchange = (e) => { DLT.src = e.target.value; redraw(); };
  fig.querySelector("#dlt-d0").onchange = (e) => { const v = +e.target.value; if (v > 0 && v < 100) { DLT.dMin = v; redraw(); } };
  fig.querySelector("#dlt-d1").onchange = (e) => { const v = +e.target.value; if (v > 0 && v <= 100) { DLT.dMax = v; redraw(); } };
  fig.querySelector("#dlt-cap").onchange = (e) => { DLT.cap = e.target.value; redraw(); };
  fig.querySelector("#dlt-cm").onchange = (e) => { DLT.cmap = e.target.value; redraw(); };
  const png = () => new Promise((resolve, reject) => {
    const W = 1100, H = 700, k = 2, c = Object.assign(document.createElement("canvas"), { width: W * k, height: H * k });
    const ctx = c.getContext("2d"); ctx.scale(k, k);
    paintRLMap(ctx, W, H, G, S, true);
    c.toBlob((b) => (b ? resolve(b) : reject(new Error("could not draw the delta map"))), "image/png");
  });
  fig.querySelector("#dlt-png").onclick = () => png().then((b) => saveBlob(b, `${slug}_delta_map.png`));
  fig.querySelector("#dlt-csv").onclick = () => {
    const lines = [`# ShapeSpro delta-function map |Delta| = |sinh^2(K f d) - M| (Ma et al. 2013), ${M.name} eps and mu - ${d.label || slug}`,
      "# rows: thickness d (mm), columns: frequency (GHz)", ["d (mm) / f (GHz)", ...G.fx.map((x) => x.toFixed(4))].join(",")];
    G.th.forEach((t, i) => lines.push([t.toFixed(4), ...G.z[i].map((v) => v.toPrecision(5))].join(",")));
    downloadCSV(`${slug}_delta_map.csv`, lines);
  };
  fig.querySelector("#dlt-ed").onclick = () => openHeatmapEditor({
    title: "Delta-function map", file: `${slug}_delta_map`, x: G.fx, y: G.th, z: G.z,
    xLabel: "Frequency (GHz)", yLabel: "Thickness (mm)", barLabel: "|Δ|", vmin: S.lo, vmax: S.hi, cmap: DLT.cmap,
    overlays: [
      { id: "d02", name: "|Δ| = 0.2 contour (good match)", kind: "contour", level: 0.2, label: "0.2", color: "#000000", ls: "solid", lw: 1, on: true },
      { id: "d04", name: "|Δ| = 0.4 contour (acceptable)", kind: "contour", level: 0.4, label: "0.4", color: "#000000", ls: "dashed", lw: 0.8, on: true },
      { id: "rl10", name: "RL = −10 dB contour", kind: "contour", level: -10, z: G.rl, label: "−10 dB", color: "#ffffff", ls: "dotted", lw: 1, on: true },
      { id: "own", name: `This sample (${own.toFixed(2)} mm)`, kind: "hline", y: own, color: "#ffffff", ls: "solid", lw: 1.2, on: true },
    ] });
  registerFigure(fig, `${slug}_delta_map.png`, png);
}

// ------------------------------------------------------------------ Shielding effectiveness
// SE_T = −10 log T (total), SE_R = −10 log(1 − R) (reflection), SE_A = SE_T − SE_R = −10 log(T / (1 − R)) (absorption):
// how much of the blocking comes from reflecting the wave and how much from absorbing what enters. Waveguide two-port
// runs (T = |S₂₁|², R = |S₁₁|²) and free-standing plane-wave runs (per angle and polarization).
const SE = { ang: null };
function seOk(d) {
  return d.kind === "floquet" ? d.backing !== "metal" && !!d.T : d.ports !== 1 && Array.isArray(d.T);
}
const se3 = (R, T) => {
  const t = -10 * Math.log10(Math.max(T, 1e-12)), r = -10 * Math.log10(Math.max(1 - R, 1e-12));
  return [t, r, t - r];
};

export function seSection(d) {
  if (!seOk(d)) return "";
  return `<section class="sec" aria-labelledby="pr-se"><div class="sec-h"><h2 id="pr-se">Shielding effectiveness (SE)</h2>
      <span>SE<sub>T</sub> = −10 log T = SE<sub>R</sub> + SE<sub>A</sub> · reflection SE<sub>R</sub> = −10 log(1 − R) · absorption SE<sub>A</sub> = −10 log(T/(1 − R)) · 20 dB = 99 % blocked</span></div>
    <div class="pc-f" style="margin:0 0 8px;justify-content:flex-end"><button type="button" class="btn btn-sec" id="se-csv" style="height:28px;padding:0 10px">CSV</button></div>
    <div class="charts"><figure id="c-se"></figure><figure id="c-sesh"></figure></div>
    <div class="bt-scroll"><table class="keytab" id="t-se" style="max-width:860px"></table></div></section>`;
}

export function drawSE(d, slug) {
  const fig = document.getElementById("c-se");
  if (!fig) return;
  const f = d.freq_ghz, fl = d.kind === "floquet";
  const pols = fl ? (POL.v === "Both" ? ["TE", "TM"] : [POL.v]) : [""];
  if (fl && !d.angles_deg.includes(SE.ang)) SE.ang = d.angles_deg[0];
  const ia = fl ? d.angles_deg.indexOf(SE.ang) : 0;
  const sets = pols.map((p) => {
    const j = p === "TM" ? 1 : 0;
    const v = f.map((_, i) => (fl ? se3(d.R[ia][i][j], d.T[ia][i][j]) : se3(d.R[i], d.T[i])));
    return { p, T: v.map((x) => x[0]), R: v.map((x) => x[1]), A: v.map((x) => x[2]) };
  });
  const tag = (p) => (p ? ` ${p}` : "");
  const dash = (p) => (p === "TM" && pols.length > 1 ? "6 4" : "none");
  const series = sets.flatMap((s) => [
    { x: f, y: s.T, color: C.blue, w: 2.6, dash: dash(s.p), label: `SE total${tag(s.p)}` },
    { x: f, y: s.R, color: C.violet, w: 2, dash: dash(s.p), label: `SE reflection${tag(s.p)}` },
    { x: f, y: s.A, color: C.teal, w: 2, dash: dash(s.p), label: `SE absorption${tag(s.p)}` }]);
  const hi = Math.max(10, ...series.flatMap((s) => s.y));
  const chips = fl && d.angles_deg.length > 1 ? { labels: d.angles_deg.map((a) => `${a}°`), cur: `${SE.ang}°`, onPick: (v) => { SE.ang = parseFloat(v); drawSE(d, slug); } } : undefined;
  chartCard(fig, {
    title: "Shielding effectiveness", sub: `${fl ? `Plane wave at ${SE.ang}° · ${pols.join(" and ")}` : "Waveguide, TE₁₀"} · dB · SE total = reflection + absorption`,
    x: { ...freqTicks(f), label: "Frequency (GHz)", unit: "GHz" }, plotH: 240, chips,
    y: Object.assign(niceAxis(0, hi * 1.1, 6, { zeroMin: true }), { label: "SE (dB)", unit: " dB", tipDec: 2 }),
    band: hi >= 20 ? { lo: 20, hi: hi * 1.1, label: "SE ≥ 20 dB (99 % blocked)" } : undefined,
    series, file: `${slug}_shielding_effectiveness.png`,
  });
  // share of the total SE due to absorption: > 50 % = absorption-dominated (the wanted mechanism of an EMI absorber)
  chartCard(document.getElementById("c-sesh"), {
    title: "Absorption share of the shielding", sub: "SE_A / SE_T · above 50 % the material shields mainly by absorbing (less re-radiated)",
    x: { ...freqTicks(f), label: "Frequency (GHz)", unit: "GHz" }, plotH: 240, chips,
    y: { min: 0, max: 100, step: 20, dec: 0, unit: " %", tipDec: 1, label: "SE_A / SE_T (%)" },
    band: { lo: 50, hi: 100, label: "absorption-dominated" },
    series: sets.map((s) => ({ x: f, y: s.T.map((t, i) => (t > 1e-9 ? 100 * s.A[i] / t : 0)), color: s.p === "TM" ? C.amber : C.teal, w: 2.4, dash: dash(s.p), label: `SE_A / SE_T${tag(s.p)}` })),
    file: `${slug}_se_absorption_share.png`,
  });
  const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
  const rows = sets.map((s) => {
    const share = 100 * mean(s.A) / Math.max(mean(s.T), 1e-12), iMin = s.T.indexOf(Math.min(...s.T));
    const above = f.filter((_, i) => s.T[i] >= 20);
    return `<tr><th scope="row">${fl ? `${SE.ang}° ${s.p}` : "TE₁₀"}</th><td class="mono">${mean(s.T).toFixed(2)}</td><td class="mono">${mean(s.R).toFixed(2)}</td><td class="mono">${mean(s.A).toFixed(2)}</td>
      <td class="mono">${s.T[iMin].toFixed(2)} @ ${f[iMin].toFixed(2)}</td><td class="mono">${share.toFixed(0)} %</td>
      <td>${share >= 50 ? "absorption-dominated" : "reflection-dominated"}</td><td class="mono">${above.length === f.length ? "whole band" : above.length ? `${above.length} of ${f.length} points` : "—"}</td></tr>`;
  }).join("");
  document.getElementById("t-se").innerHTML = `<thead><tr><th></th><th>SE<sub>T</sub> mean (dB)</th><th>SE<sub>R</sub> mean (dB)</th><th>SE<sub>A</sub> mean (dB)</th><th>SE<sub>T</sub> min (dB @ GHz)</th><th>SE<sub>A</sub>/SE<sub>T</sub></th><th>Mechanism</th><th>SE<sub>T</sub> ≥ 20 dB</th></tr></thead><tbody>${rows}</tbody>
    <caption style="caption-side:bottom;text-align:left;padding-top:6px" class="hint">Means over the band in dB. The sample's own SE: ${d.thickness_mm.toFixed(2)} mm thick${fl ? `, plane wave at ${SE.ang}°` : ", in the waveguide (TE₁₀, the guide's oblique bounce, not normal incidence)"}.</caption>`;
  document.getElementById("se-csv").onclick = () => {
    const lines = [`# ShapeSpro shielding effectiveness (dB): SE_T = -10 log T, SE_R = -10 log(1 - R), SE_A = SE_T - SE_R${fl ? `; plane wave ${SE.ang} deg` : "; waveguide TE10"}`,
      ["f (GHz)", ...sets.flatMap((s) => [`SE_T${tag(s.p)}`, `SE_R${tag(s.p)}`, `SE_A${tag(s.p)}`])].join(",")];
    f.forEach((x, i) => lines.push([x.toFixed(4), ...sets.flatMap((s) => [s.T[i], s.R[i], s.A[i]].map((v) => v.toFixed(4)))].join(",")));
    save(new Blob([lines.join("\r\n") + "\r\n"], { type: "text/csv" }), `${slug}_shielding_effectiveness.csv`);
  };
}

// ------------------------------------------------------------------ Solver health checks (shapespro/health.py)
const H_ICON = { pass: "✓", warn: "!", fail: "✕", skipped: "–" };
export function healthBox(d) {
  const h = d.health;
  if (!h || !h.checks?.length) return "";
  const head = { pass: "All solver health checks pass", warn: "Solver health: review the warnings", fail: "Solver health check failed: these results are not physical" }[h.verdict] || "Solver health checks";
  return `<details class="hcheck ${h.verdict}" ${h.verdict === "pass" ? "" : "open"}><summary><span class="hb ${h.verdict}">${H_ICON[h.verdict] || "–"}</span><b>${head}</b>
      <span class="hint">${h.checks.filter((c) => c.status !== "skipped").map((c) => `${esc(c.name)} ${c.status}`).join(" · ")}</span></summary>
    <table class="keytab" style="max-width:920px;margin-top:6px"><tbody>${h.checks.map((c) => `<tr><th scope="row"><span class="hb ${c.status}">${H_ICON[c.status]}</span>${esc(c.name)}</th>
      <td>${esc(c.status)}</td><td>${esc(c.text)}${c.limit != null && c.status !== "skipped" ? ` <span class="hint">(pass ≤ ${c.limit})</span>` : ""}</td></tr>`).join("")}</tbody></table>
    ${h.verdict === "fail" ? `<div class="hint">A failure usually means the mesh is far too coarse for the material (step 4: more elements per cell or a higher order), the ports are too close to the sample (Auto air line), or a material the solver cannot represent here.</div>` : ""}</details>`;
}

// a metal-backed plane-wave run has no effective ε (no transmission to extract it from): the bulk materials
function bulk(d) {
  const f = d.freq_ghz;
  return (d.materials || []).filter((m) => m.name !== "Air" && !m.model).map((m) => {
    const e2 = f.map((fg) => Math.abs(m.eps[1]) + (m.sigma || 0) / (2 * Math.PI * fg * 1e9 * 8.8541878128e-12));
    const magnetic = m.mu[0] !== 1 || m.mu[1] !== 0;
    return { name: `${m.name} (bulk)`, bulk: true, eps: { re: f.map(() => m.eps[0]), im: e2.map((v) => -v) },
      mu: magnetic ? { re: f.map(() => m.mu[0]), im: f.map(() => -Math.abs(m.mu[1])) } : null, thickness_mm: d.thickness_mm };
  });
}

// α (Np/m) of a medium at every frequency, in free space and (a in mm) for TE₁₀ in the filled guide
function attenuation(M, f, a_mm) {
  return f.map((fg, i) => {
    const k0 = 2 * Math.PI * fg * 1e9 / C0;
    const em = mul([M.eps.re[i], M.eps.im[i]], M.mu ? [M.mu.re[i], M.mu.im[i]] : [1, 0]);
    const n = csqrt(em);
    const free = -k0 * n[1];
    let guide = null;
    if (a_mm) {
      const kc = Math.PI / (a_mm * 1e-3);
      const g = csqrt([kc * kc - k0 * k0 * em[0], -k0 * k0 * em[1]]);
      guide = Math.abs(g[0]);
    }
    return { free: Math.abs(free), guide };
  });
}

// the solid material's own tan δ (input, before homogenization), when it is not a dispersion model
function inputTand(d, f) {
  const out = [];
  for (const m of d.materials || []) {
    if (m.name === "Air" || m.model) continue;
    const e1 = m.eps[0], e2 = Math.abs(m.eps[1]);
    if (!(e1 > 0)) continue;
    const sig = m.sigma || 0;
    out.push({ name: m.name, y: f.map((fg) => (e2 + sig / (2 * Math.PI * fg * 1e9 * 8.8541878128e-12)) / e1) });
  }
  return out;
}

export function lossSection(d) {
  const Ms = media(d);
  if (!Ms.length) return "";
  const guide = d.kind !== "floquet";
  const from = Ms[0].bulk ? "the bulk material (a metal-backed array has no effective ε; a free-standing run gives the array's own)"
    : `the effective ${d.kind === "floquet" ? "free-space ε and μ (normal incidence)" : d.eps1 ? "ε and μ of the sample (NRW)" : "ε and μ of each layer"}`;
  return `<section class="sec" aria-labelledby="pr-loss"><div class="sec-h"><h2 id="pr-loss">Loss tangent and attenuation constant</h2>
      <span>From ${from} · tan δ = ε″/ε′ · α from k = β − jα</span></div>
    <div class="charts"><figure id="c-tand"></figure><figure id="c-alpha"></figure></div>
    <div class="bt-scroll"><table class="keytab" id="t-loss" style="max-width:${guide ? 1100 : 900}px"></table></div></section>`;
}

export function drawLoss(d, slug) {
  const Ms = media(d);
  if (!Ms.length || !document.getElementById("c-tand")) return;
  const f = d.freq_ghz, guide = d.kind !== "floquet", a_mm = guide ? d.settings.a_mm : null;
  const FX = { ...freqTicks(f), label: "Frequency (GHz)", unit: "GHz" };

  // loss tangents
  const tdS = [];
  Ms.forEach((M, i) => {
    const col = COLS[i % COLS.length], tag = Ms.length > 1 ? ` ${M.name}` : "";
    tdS.push(ser(f, M.eps.re.map((e1, k) => -M.eps.im[k] / e1), col, 2.4, "", `tan δₑ = ε″/ε′${tag}`));
    if (M.mu) tdS.push(ser(f, M.mu.re.map((u1, k) => -M.mu.im[k] / u1), col, 1.9, "6 4", `tan δₘ = μ″/μ′${tag}`));
  });
  if (!Ms[0].bulk) inputTand(d, f).forEach((m) => tdS.push(ser(f, m.y, C.grey, 1.4, "2 3", `${m.name} (input material)`)));
  const all = tdS.flatMap((s) => s.y).filter(Number.isFinite);
  chartCard(document.getElementById("c-tand"), {
    title: "Dielectric loss tangent", sub: `tan δ = ε″/ε′${Ms.some((M) => M.mu) ? " · magnetic μ″/μ′ dashed" : ""}${Ms[0].bulk ? "" : " · dotted: the bulk material before homogenization"}`,
    x: FX, plotH: 210, y: Object.assign(niceAxis(Math.min(0, ...all), Math.max(...all, 0.01) * 1.15, 6, { zeroMin: true }), { unit: "", tipDec: 4 }),
    series: tdS, file: `${slug}_loss_tangent.png`,
  });

  // attenuation constant
  const atts = Ms.map((M) => attenuation(M, f, a_mm));
  const draw = () => {
    const sc = ST.unit === "dB/m" ? NP_DB : 1;
    const aS = [];
    Ms.forEach((M, i) => {
      const col = COLS[i % COLS.length], tag = Ms.length > 1 ? ` ${M.name}` : "";
      if (ST.wave !== "Waveguide TE₁₀") aS.push(ser(f, atts[i].map((v) => v.free * sc), col, 2.4, "", `α, plane wave in the medium${tag}`));
      if (guide && ST.wave !== "Free space") aS.push(ser(f, atts[i].map((v) => v.guide * sc), col, 1.9, "6 4", `α, TE₁₀ in the filled ${d.settings.a_mm} mm guide${tag}`));
    });
    const ys = aS.flatMap((s) => s.y);
    chartCard(document.getElementById("c-alpha"), {
      title: "Attenuation constant α", sub: `α = −k₀ Im√(εμ)${guide ? " · TE₁₀: α = Re√((π/a)² − k₀²εμ)" : ""} · ${ST.unit} (1 Np = 8.686 dB)`,
      x: FX, plotH: 210, y: Object.assign(niceAxis(0, Math.max(...ys, 1e-6) * 1.15, 6, { zeroMin: true }), { unit: ` ${ST.unit}`, tipDec: 2 }),
      chips: { labels: guide ? ["Np/m", "dB/m", "Both", "Free space", "Waveguide TE₁₀"] : ["Np/m", "dB/m"], cur: ST.unit,
        onPick: (v) => { if (v.includes("/m")) ST.unit = v; else ST.wave = v; draw(); } },
      series: aS, file: `${slug}_attenuation.png`,
    });
    const chips = document.querySelectorAll("#c-alpha [data-chip]");
    chips.forEach((b) => { const on = b.textContent === ST.unit || b.textContent === ST.wave; b.classList.toggle("on", on); b.setAttribute("aria-pressed", on); });
  };
  draw();

  // table at the start, centre and end of the band
  const idx = [...new Set([0, Math.floor((f.length - 1) / 2), f.length - 1])];
  const mag = Ms.some((M) => M.mu);
  const rows = Ms.flatMap((M, mi) => idx.map((i) => {
    const e1 = M.eps.re[i], e2 = -M.eps.im[i], u1 = M.mu ? M.mu.re[i] : 1, u2 = M.mu ? -M.mu.im[i] : 0;
    const at = atts[mi][i], t = M.thickness_mm * 1e-3;
    return `<tr><th scope="row">${Ms.length > 1 ? `${esc(M.name)} · ` : ""}${f[i].toFixed(2)} GHz</th><td>${e1.toFixed(3)}</td><td>${e2.toFixed(3)}</td><td>${(e2 / e1).toFixed(4)}</td>
      ${mag ? `<td>${u1.toFixed(3)}</td><td>${u2.toFixed(3)}</td><td>${(u2 / u1).toFixed(4)}</td>` : ""}
      <td>${at.free.toFixed(2)}</td><td>${(at.free * NP_DB).toFixed(1)}</td>${guide ? `<td>${at.guide.toFixed(2)}</td>` : ""}
      <td>${(at.free * NP_DB * t).toFixed(2)}</td></tr>`;
  })).join("");
  document.getElementById("t-loss").innerHTML = `<thead><tr><th scope="col">Frequency</th><th scope="col">ε′</th><th scope="col">ε″</th><th scope="col">tan δₑ</th>
    ${mag ? `<th scope="col">μ′</th><th scope="col">μ″</th><th scope="col">tan δₘ</th>` : ""}
    <th scope="col">α (Np/m)</th><th scope="col">α (dB/m)</th>${guide ? `<th scope="col">α TE₁₀ (Np/m)</th>` : ""}<th scope="col" title="α (dB/m) × thickness: one pass through the sample, plane wave">Loss through ${Ms.length > 1 ? "layer" : "sample"} (dB)</th></tr></thead><tbody>${rows}</tbody>`;
}

function freqTicks(f) {
  const min = f[0], max = f[f.length - 1], span = max - min, st = span > 8 ? 2 : span >= 2.5 ? 1 : 0.5, ticks = [];
  for (let v = Math.ceil(min / st) * st; v <= max + 1e-9; v += st) ticks.push(+v.toFixed(3));
  return { min, max, ticks, dec: st < 1 ? 1 : 0 };
}
const ser = (x, y, color, w, dash, label, extra) => Object.assign({ x, y, color, w, dash: dash || "none", label }, extra || {});

// ------------------------------------------------------------------ RCS in polar coordinates
// Bistatic (full 360°, as CST's "bistatic scattering RCS"): the plate in the xy plane lit at normal incidence
// (E along y), the scattered power in one cut, θs from the backscatter direction (0°) counter-clockwise; 180° is
// straight through the plate (forward). Physical optics, plate a × b (m), cut length L across the cut:
//   σ_PEC(θs) = 4π (ab/λ)² · F(θs) · sinc²(k L sin θs / 2),  F = cos² θs in the E-plane (φ = 90°), 1 in the H-plane
// The lit side reradiates the reflected wave, so the coated plate scales it by |Γ|² (Γ of the coated metal at
// normal incidence, from the run); the shadow side (forward scattering, |θs| > 90°) forms the shadow and is the
// same with or without the coating. PO is not reliable near grazing (θs ≈ ±90°).
// Monostatic (±θmax): the existing pattern, coated TE / TM and bare, from the run.

const CUT_E = "TM · E-plane (φ = 90°)", CUT_H = "TE · H-plane (φ = 0°)";   // E in the scattering plane (TM) or across it (TE)
const PO = { mode: "Bistatic 360°", cut: CUT_E, fi: null, pat: 0, lastPol: null, style: "Journal style" };
const STYLES = ["Journal style", "CST style"];
const NA = 1441;                                                      // 0.25° steps over 360°

function bistatic(d, fi, cut) {
  const f = d.freq_ghz[fi] * 1e9, k = 2 * Math.PI * f / C0, lam = C0 / f;
  const [ax, by] = d.settings.panel_mm.map((v) => v * 1e-3);
  const eplane = cut === CUT_E;
  const L = eplane ? by : ax;                                         // E along y: the E-plane is the yz cut
  const g = d.rcs.gamma, G2 = g.re[fi] ** 2 + g.im[fi] ** 2;
  const s0 = 4 * Math.PI * (ax * by / lam) ** 2;
  const th = [], pec = [], coat = [];
  for (let i = 0; i < NA; i++) {
    const t = i * 360 / (NA - 1), r = t * Math.PI / 180;
    const x = k * L * Math.sin(r) / 2, sinc = Math.abs(x) < 1e-9 ? 1 : Math.sin(x) / x;
    const s = Math.max(s0 * (eplane ? Math.cos(r) ** 2 : 1) * sinc * sinc, 1e-30);
    const lit = Math.cos(r) > 0;
    th.push(t); pec.push(10 * Math.log10(s)); coat.push(10 * Math.log10(lit ? Math.max(s * G2, 1e-30) : s));
  }
  return { th, pec, coat, G2, f_ghz: d.freq_ghz[fi], L };
}

export function polarFigure() {
  return `<div class="charts"><figure id="c-rcscart"></figure></div><figure id="c-rcspolar" class="cc pc"></figure>`;
}

// the sample on metal against the PEC plate, RCS vs θ from −90° to 90° (Cartesian), in step with the polar chart
function sampleName(d) {
  const m = (d.materials || []).find((x) => x.name !== "Air");
  return m ? m.name.replace(/\s*\((typical|bulk)\)\s*$/i, "") : "Sample";
}

function drawCartRCS(d, slug, spec) {
  const fig = document.getElementById("c-rcscart");
  if (!fig) return;
  let x, pec, smp, smp2 = null, sub, file, cur;
  if (spec.full360) {                                                 // lit hemisphere: θs in 270–360 → −90–0, 0–90
    const B = spec.data, iL = [], iR = [];
    B.th.forEach((t, i) => { if (t >= 270 && t < 360) iL.push(i); else if (t <= 90) iR.push(i); });
    const idx = [...iL, ...iR];
    x = idx.map((i) => (B.th[i] >= 270 ? B.th[i] - 360 : B.th[i]));
    pec = idx.map((i) => B.pec[i]); smp = idx.map((i) => B.coat[i]);
    sub = `Bistatic, normal incidence · ${PO.cut} · ${B.f_ghz.toFixed(2)} GHz · ${d.settings.panel_mm[0]}×${d.settings.panel_mm[1]} mm plate · physical optics`;
    file = `${slug}_rcs_vs_theta_bistatic_${B.f_ghz.toFixed(2)}GHz.png`;
    cur = "Bistatic";
  } else {
    const p = spec.pats[PO.pat], P = d.rcs.patterns[p];
    x = d.rcs.angles; pec = P.bare; smp = POL.v === "TM" ? P.tm : P.te;
    if (POL.v === "Both") smp2 = P.tm;
    sub = `Monostatic · ${POL.v === "Both" ? "TE solid, TM dashed" : POL.v} · ${p} GHz · ${d.settings.panel_mm[0]}×${d.settings.panel_mm[1]} mm plate · physical optics`;
    file = `${slug}_rcs_vs_theta_monostatic_${p}GHz.png`;
    cur = "Monostatic";
  }
  const peak = Math.max(...pec), lo = Math.max(Math.min(...pec, ...smp), peak - 60);
  const amax = Math.round(Math.max(...x.map(Math.abs)));
  const st = amax > 60 ? 30 : amax > 30 ? 20 : 10, ticks = [];
  for (let v = -Math.floor(amax / st) * st; v <= amax + 1e-9; v += st) ticks.push(v);
  chartCard(fig, {
    title: `RCS: ${sampleName(d)} vs PEC`, sub, plotH: 240,
    x: { min: -amax, max: amax, ticks, label: "Theta (degree)", unit: "°", dec: 0 },
    y: Object.assign(niceAxis(lo, peak + 3, 6), { label: "RCS (dB m²)", unit: " dBm²", tipDec: 2 }),
    chips: { labels: ["Bistatic", "Monostatic"], cur, onPick: (v) => { PO.mode = v === "Bistatic" ? "Bistatic 360°" : "Monostatic"; drawPolarRCS(d, slug); } },
    series: [{ x, y: pec, color: "#111111", w: 1.6, dash: "none", label: "PEC" },
      { x, y: smp, color: "#C1121F", w: 1.6, dash: "none", label: `${sampleName(d)} on PEC${cur === "Monostatic" ? ` · ${POL.v === "TM" ? "TM" : "TE"}` : ""}` },
      ...(smp2 ? [{ x, y: smp2, color: "#C1121F", w: 1.4, dash: "6 4", label: `${sampleName(d)} on PEC · TM` }] : [])],
    file,
  });
}

const chipRow = (labels, cur, key) => `<div class="chips" role="group">${labels.map((l, i) =>
  `<button type="button" data-${key}="${i}" aria-pressed="${l === cur}" class="${l === cur ? "on" : ""}">${esc(l)}</button>`).join("")}</div>`;

export function drawPolarRCS(d, slug) {
  const fig = document.getElementById("c-rcspolar");
  if (!fig || !d.rcs) return;
  const f = d.freq_ghz;
  if (PO.fi == null || PO.fi >= f.length) PO.fi = d.rcs.reduction_dB.indexOf(Math.min(...d.rcs.reduction_dB));
  if (PO.lastPol !== POL.v) {                                         // the polarization chosen for the results picks the cut
    PO.lastPol = POL.v;
    if (POL.v === "TE") PO.cut = CUT_H;
    if (POL.v === "TM") PO.cut = CUT_E;
  }
  const bi = PO.mode === "Bistatic 360°";
  let spec;
  if (bi) {
    const B = bistatic(d, PO.fi, PO.cut);
    const journal = PO.style === STYLES[0];
    const peak = journal ? Math.ceil(Math.max(...B.pec) / 20) * 20 : Math.ceil(Math.max(...B.pec) / 10) * 10;
    spec = { full360: true, journal, title: `Bistatic RCS · ${B.f_ghz.toFixed(2)} GHz · ${PO.cut}`,
      sub: `${d.settings.panel_mm[0]}×${d.settings.panel_mm[1]} mm plate at normal incidence (wave from 0°) · physical optics · dBsm · coated |Γ|² = ${(10 * Math.log10(B.G2)).toFixed(2)} dB`,
      caption: `Bistatic RCS at ${B.f_ghz.toFixed(2)} GHz under ${PO.cut === CUT_E ? "TM" : "TE"}`,
      ang: B.th, peak, floor: peak - (journal ? 80 : 60),
      series: journal
        ? [{ y: B.pec, color: "#2B2B2B", w: 1.3, dash: "", label: "PEC" }, { y: B.coat, color: "#E3171E", w: 1.3, dash: "", label: sampleName(d), shadowDash: true }]
        : [{ y: B.pec, color: "#111827", w: 1.8, dash: "", label: "PEC plate" }, { y: B.coat, color: "#E8590C", w: 1.8, dash: "", label: "Coated plate (this sample on metal)", shadowDash: true }],
      file: `${slug}_rcs_bistatic_${B.f_ghz.toFixed(2)}GHz_${PO.cut === CUT_E ? "TM_phi90" : "TE_phi0"}${journal ? "_journal" : ""}`, data: B };
  } else {
    const pats = Object.keys(d.rcs.patterns);
    PO.pat = Math.min(PO.pat, pats.length - 1);
    const P = d.rcs.patterns[pats[PO.pat]];
    const peak = Math.ceil(Math.max(...P.bare) / 5) * 5;
    spec = { full360: false, title: `Monostatic RCS pattern · ${pats[PO.pat]} GHz`,
      sub: `${d.settings.panel_mm[0]}×${d.settings.panel_mm[1]} mm plate · physical optics · dBsm, 0° = normal incidence`,
      ang: d.rcs.angles, peak, floor: peak - 50,
      series: [{ y: P.bare, color: C.grey, w: 1.6, dash: "", label: "Bare plate" },
        ...(POL.v !== "TM" ? [{ y: P.te, color: C.amber, w: 2.2, dash: "", label: "Coated · TE" }] : []),
        ...(POL.v !== "TE" ? [{ y: P.tm, color: C.violet, w: 1.8, dash: "7 5", label: "Coated · TM" }] : [])],
      file: `${slug}_rcs_monostatic_${pats[PO.pat]}GHz`, pats };
  }
  drawCartRCS(d, slug, spec);
  const jr = !!spec.journal;
  const W = 560, H = jr ? 540 : bi ? 560 : 360;
  const BW = 1400, BH = jr ? 1330 : bi ? 1500 : 900;                    // the saved SVG / PNG
  fig.innerHTML = `
    <div class="cc-h"><figcaption class="cc-t"><b>${esc(spec.title)}</b><span>${esc(spec.sub)}</span></figcaption>
      <div class="cc-tools">${chipRow(["Bistatic 360°", "Monostatic"], PO.mode, "pm")}
        ${bi ? chipRow([CUT_E, CUT_H], PO.cut, "pc") + chipRow(STYLES, PO.style, "ps") : chipRow(spec.pats.map((p) => `${p} GHz`), `${spec.pats[PO.pat]} GHz`, "pf")}
        <button type="button" class="cc-dl" data-x="csv" aria-label="Save data as CSV" title="Angle and RCS of every curve (for Origin / Excel)"><b style="font-size:9.5px;color:#4A5A78">CSV</b></button>
        <button type="button" class="cc-dl" data-x="svg" aria-label="Save as SVG" title="Save as SVG (vector, for publication)"><b style="font-size:9.5px;color:#4A5A78">SVG</b></button>
        <button type="button" class="cc-dl" data-x="png" aria-label="Save as PNG" title="Save as PNG (high resolution)"><b style="font-size:9.5px;color:#4A5A78">PNG</b></button></div></div>
    ${bi ? `<label class="pc-f">Frequency <input type="range" min="0" max="${f.length - 1}" value="${PO.fi}" aria-label="Frequency of the bistatic pattern"><span class="mono">${f[PO.fi].toFixed(2)} GHz</span>
      <span class="hint">★ best reduction at ${f[d.rcs.reduction_dB.indexOf(Math.min(...d.rcs.reduction_dB))].toFixed(2)} GHz</span></label>` : ""}
    <div class="pc-plot ${bi ? "full" : ""}">${polarSVG(spec, W, H, false)}<div class="cc-tip" hidden></div></div>
    <div class="cc-legend" style="padding-left:0;justify-content:center">${spec.series.map((s) => `<span><svg width="24" height="10" viewBox="0 0 24 10" aria-hidden="true"><line x1="1" y1="5" x2="23" y2="5" stroke="${s.color}" stroke-width="${s.w}" stroke-dasharray="${s.dash || "none"}"/></svg>${esc(s.label)}</span>`).join("")}</div>
    ${jr ? `<div class="hint" style="text-align:center">Top (0°, blue sector) = back toward the source · bottom (180°, pink sector) = forward, through the plate (the same with or without the coating, so the sample curve is dashed there and the PEC curve shows through) · dashed lines mark the backscatter peak of each curve · physical optics, approximate near grazing (left and right)</div>`
      : bi ? `<div class="hint" style="text-align:center">0° = back toward the source (monostatic direction) · 180° = forward, through the plate (shadow: the same with or without the coating; the coated curve is dashed there) · physical optics is approximate near 90° and 270° (grazing)</div>` : ""}`;
  const redraw = () => drawPolarRCS(d, slug);
  fig.querySelectorAll("[data-pm]").forEach((b) => b.onclick = () => { PO.mode = b.textContent; redraw(); });
  fig.querySelectorAll("[data-pc]").forEach((b) => b.onclick = () => { PO.cut = b.textContent; redraw(); });
  fig.querySelectorAll("[data-pf]").forEach((b) => b.onclick = () => { PO.pat = +b.dataset.pf; redraw(); });
  fig.querySelectorAll("[data-ps]").forEach((b) => b.onclick = () => { PO.style = b.textContent; redraw(); });
  const rng = fig.querySelector(".pc-f input");
  if (rng) rng.oninput = () => { PO.fi = +rng.value; redraw(); fig.querySelector(".pc-f input")?.focus(); };
  const big = () => polarSVG(spec, BW, BH, true);
  fig.querySelector('[data-x="svg"]').onclick = () => save(new Blob([big()], { type: "image/svg+xml" }), `${spec.file}.svg`);
  const polarPng = () => svgToPng(big(), BW, BH);
  fig.querySelector('[data-x="png"]').onclick = () => polarPng().then((b) => save(b, `${spec.file}.png`));
  registerFigure(fig, `${spec.file}.png`, polarPng);
  if (bi) fig.querySelector('[data-x="csv"]').onclick = () => {
    const B = spec.data;
    const rows = [`# ShapeSpro bistatic RCS, physical optics: ${d.settings.panel_mm[0]} x ${d.settings.panel_mm[1]} mm plate, normal incidence, ${PO.cut}, ${B.f_ghz.toFixed(3)} GHz`,
      `# theta_s from the backscatter direction (0 deg), counter-clockwise; coated |Gamma|^2 = ${B.G2.toFixed(6)}`, "theta_s (deg),PEC plate (dBsm),Coated plate (dBsm)"];
    B.th.forEach((t, i) => rows.push(`${t},${B.pec[i].toFixed(4)},${B.coat[i].toFixed(4)}`));
    save(new Blob([rows.join("\r\n") + "\r\n"], { type: "text/csv" }), `${spec.file}.csv`);
  };
  else fig.querySelector('[data-x="csv"]').onclick = () => {
    const rows = [`# ShapeSpro monostatic RCS pattern, physical optics: ${d.settings.panel_mm[0]} x ${d.settings.panel_mm[1]} mm plate, ${spec.pats[PO.pat]} GHz`,
      ["theta (deg)", ...spec.series.map((s) => `"${s.label} (dBsm)"`)].join(",")];
    spec.ang.forEach((t, i) => rows.push([t, ...spec.series.map((s) => (Number.isFinite(s.y[i]) ? s.y[i].toFixed(4) : ""))].join(",")));
    save(new Blob([rows.join("\r\n") + "\r\n"], { type: "text/csv" }), `${spec.file}.csv`);
  };
  // hover: the angle under the pointer and the values there
  const svgEl = fig.querySelector(".pc-plot svg"), tip = fig.querySelector(".cc-tip"), g = jr ? geoJ(W, H, false) : geo(W, H, false, bi);
  svgEl.addEventListener("mouseleave", () => { tip.hidden = true; svgEl.querySelector(".pc-ray")?.remove(); });
  svgEl.addEventListener("mousemove", (e) => {
    const r = svgEl.getBoundingClientRect();
    const x = (e.clientX - r.left) * W / r.width - g.cx, y = g.cy - (e.clientY - r.top) * H / r.height;
    let th = jr ? (Math.atan2(-x, y) * 180 / Math.PI + 360) % 360
      : bi ? (Math.atan2(y, x) * 180 / Math.PI + 360) % 360 : Math.atan2(x, y) * 180 / Math.PI;
    if (!bi && Math.abs(th) > Math.max(...spec.ang.map(Math.abs)) + 0.5) { tip.hidden = true; return; }
    let i = 0;
    spec.ang.forEach((a, j) => { if (Math.abs(a - th) < Math.abs(spec.ang[i] - th)) i = j; });
    let ray = svgEl.querySelector(".pc-ray");
    if (!ray) { ray = document.createElementNS("http://www.w3.org/2000/svg", "line"); ray.setAttribute("class", "pc-ray"); svgEl.appendChild(ray); }
    const [x2, y2] = g.pt(spec.ang[i], g.R);
    ray.setAttribute("x1", g.cx); ray.setAttribute("y1", g.cy); ray.setAttribute("x2", x2); ray.setAttribute("y2", y2);
    tip.hidden = false;
    tip.style.left = `${Math.min(e.clientX - r.left + 14, r.width - 190)}px`;
    const red = spec.series[1].y[i] - spec.series[0].y[i];
    tip.innerHTML = `<div class="h">θ = ${fmtNum(spec.ang[i], 1)}°${bi ? (Math.cos(spec.ang[i] * Math.PI / 180) > 0 ? " · lit side" : " · shadow side") : ""}</div>${spec.series.map((s) => `<div class="r"><i style="background:${s.color}"></i><span>${esc(s.label)}</span><b>${fmtNum(s.y[i], 2)} dBsm</b></div>`).join("")}
      <div class="r"><i style="background:transparent"></i><span>Reduction</span><b>${fmtNum(red, 2)} dB</b></div>`;
  });
}

function save(blob, name) {
  const url = URL.createObjectURL(blob);
  const a = Object.assign(document.createElement("a"), { href: url, download: name.replace(/[^A-Za-z0-9_.-]+/g, "_") });
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

// geometry of the plot. Full circle (bistatic): 0° on the right, counter-clockwise, as in CST / MATLAB polarplot.
// Half circle (monostatic): θ from −90° (left) to +90° (right), 0° straight up.
function geo(W, H, big, full360) {
  if (full360) {
    const top = big ? 150 : 22, bottom = big ? 120 : 22, side = big ? 90 : 34;
    const R = Math.min((W - 2 * side) / 2, (H - top - bottom) / 2);
    const cx = W / 2, cy = top + R;
    return { cx, cy, R, pt: (th, r) => [cx + r * Math.cos(th * Math.PI / 180), cy - r * Math.sin(th * Math.PI / 180)] };
  }
  const top = big ? 120 : 26, bottom = big ? 110 : 40;
  const R = Math.min((W - (big ? 160 : 60)) / 2, H - top - bottom), cx = W / 2, cy = top + R;
  return { cx, cy, R, pt: (th, r) => [cx + r * Math.sin(th * Math.PI / 180), cy - r * Math.cos(th * Math.PI / 180)] };
}

// SVG paths of a 360° curve split into the lit side (cos θ > 0) and the shadow (forward) side; neighbouring
// pieces share their end point so the curve stays continuous
function sidePaths(ang, P) {
  const out = { lit: [], shadow: [] };
  let run = null, side = null;
  ang.forEach((a, i) => {
    const sd = Math.cos(a * Math.PI / 180) > 0 ? "lit" : "shadow", p = P(i);
    if (sd !== side) { if (run) run.push(p); run = [p]; out[sd].push(run); side = sd; } else run.push(p);
  });
  const toD = (pts) => pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`).join("");
  return { lit: out.lit.map(toD), shadow: out.shadow.map(toD) };
}

// Journal layout (as in published bistatic figures): 0° (backscatter) at the top, forward scattering at the
// bottom, the plate horizontal; the RCS scale on a vertical axis at the left, mirrored above and below the centre.
function geoJ(W, H, big) {
  const left = big ? 230 : 78, right = big ? 60 : 16, top = big ? 60 : 16, bottom = big ? 160 : 46;
  const R = Math.min((W - left - right) / 2, (H - top - bottom) / 2);
  const cx = left + (W - left - right) / 2, cy = top + R;
  return { cx, cy, R, ax: cx - R - (big ? 50 : 18),
    pt: (th, r) => [cx - r * Math.sin(th * Math.PI / 180), cy - r * Math.cos(th * Math.PI / 180)] };
}

function journalSVG(spec, W, H, big) {
  const { ang, series, peak, floor } = spec, g = geoJ(W, H, big);
  const k = big ? 2.6 : 1, fs = 11 * k, sw = big ? 2 : 1, step = 20;
  const font = "Times New Roman, Times, serif";
  const rad = (v) => g.R * Math.max(0, Math.min(1, (v - floor) / (peak - floor)));
  const P = (a, r) => g.pt(a, r).map((v) => v.toFixed(1)).join(" ");
  let o = `<svg xmlns="http://www.w3.org/2000/svg" ${big ? `width="${W}" height="${H}"` : ""} viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(spec.caption)}" style="width:100%;height:auto;display:block">`;
  o += `<rect width="${W}" height="${H}" fill="#fff"/>`;
  // backscatter (top) and forward (bottom) sectors, ±60°
  const wedge = (a0, a1, fill) => `<path d="M${g.cx} ${g.cy}L${P(a0, g.R)}A${g.R} ${g.R} 0 0 0 ${P(a1, g.R)}Z" fill="${fill}"/>`;
  o += wedge(-60, 60, "#CDEFF7") + wedge(120, 240, "#FBDDE0");
  for (let v = floor + step; v < peak - 1e-9; v += step) {
    o += `<circle cx="${g.cx}" cy="${g.cy}" r="${rad(v).toFixed(1)}" fill="none" stroke="#B9BEC6" stroke-width="${sw * 0.8}" stroke-dasharray="${3 * sw} ${3 * sw}"/>`;
  }
  for (let a = 0; a < 360; a += 30) {
    o += `<line x1="${g.cx}" y1="${g.cy}" x2="${P(a, g.R).split(" ")[0]}" y2="${P(a, g.R).split(" ")[1]}" stroke="#B9BEC6" stroke-width="${sw * 0.8}" stroke-dasharray="${3 * sw} ${3 * sw}"/>`;
  }
  // the RCS axis at the left: ring values above and below the centre
  const t = 5 * k;
  o += `<line x1="${g.ax}" y1="${g.cy - g.R}" x2="${g.ax}" y2="${g.cy + g.R}" stroke="#222" stroke-width="${sw * 1.2}"/>`;
  for (let v = floor; v <= peak + 1e-9; v += step) {
    const ys = v === floor ? [g.cy] : [g.cy - rad(v), g.cy + rad(v)];
    ys.forEach((y) => {
      o += `<line x1="${g.ax - t}" y1="${y.toFixed(1)}" x2="${g.ax}" y2="${y.toFixed(1)}" stroke="#222" stroke-width="${sw}"/>`;
      o += `<text x="${g.ax - t - 3 * k}" y="${(y + fs * 0.35).toFixed(1)}" text-anchor="end" font-family="${font}" font-size="${fs}" fill="#222">${v}</text>`;
    });
  }
  const tx = g.ax - t - 3 * k - fs * 1.9 - fs * 0.6;
  o += `<text transform="translate(${tx.toFixed(1)} ${g.cy}) rotate(-90)" text-anchor="middle" font-family="${font}" font-size="${fs * 1.1}" fill="#222">RCS (dBm²)</text>`;
  // the curves
  series.forEach((s) => {
    const P = (i) => g.pt(ang[i], rad(s.y[i]));
    if (s.shadowDash) {                                    // dashed on the forward side, where it lies on the PEC curve
      const sp = sidePaths(ang, P);
      sp.lit.forEach((d) => { o += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.w * k}" stroke-linejoin="round"/>`; });
      sp.shadow.forEach((d) => { o += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.w * k}" stroke-dasharray="${6 * k} ${4 * k}" stroke-linejoin="round"/>`; });
      return;
    }
    const d = s.y.map((v, i) => P(i)).map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`).join("");
    o += `<path d="${d}Z" fill="none" stroke="${s.color}" stroke-width="${s.w * k}" stroke-linejoin="round"/>`;
  });
  // dashed markers: the backscatter peak of each curve, carried to the axis
  let lastY = -Infinity;
  series.forEach((s) => {
    let im = -1;
    s.y.forEach((v, i) => { if (Math.cos(ang[i] * Math.PI / 180) > 0.5 && (im < 0 || v > s.y[im])) im = i; });
    if (im < 0) return;
    const [px, py] = g.pt(ang[im], rad(s.y[im]));
    o += `<line x1="${g.ax}" y1="${py.toFixed(1)}" x2="${px.toFixed(1)}" y2="${py.toFixed(1)}" stroke="${s.color}" stroke-opacity="0.55" stroke-width="${sw}" stroke-dasharray="${5 * sw} ${3 * sw}"/>`;
    const ty = Math.max(py - 3 * k, lastY + fs * 0.95);                // keep close values apart
    lastY = ty;
    o += `<text x="${g.ax + 4 * k}" y="${ty.toFixed(1)}" font-family="${font}" font-size="${fs * 0.85}" fill="${s.color}">${s.y[im].toFixed(1)} dBm²</text>`;
  });
  o += `<circle cx="${g.cx}" cy="${g.cy}" r="${g.R}" fill="none" stroke="#555" stroke-width="${sw * 1.2}"/>`;
  // the plate, edge-on (faces up toward the source)
  const pl = Math.max(g.R * 0.09, 10 * k);
  o += `<line x1="${g.cx - pl}" y1="${g.cy}" x2="${g.cx + pl}" y2="${g.cy}" stroke="#111" stroke-width="${4 * k}" stroke-linecap="round"/>`;
  // legend, boxed, top right
  const lw = Math.max(...series.map((s) => s.label.length)) * fs * 0.5 + 44 * k, lh = series.length * fs * 1.45 + 8 * k;
  const lx = W - lw - 6 * k, ly = 4 * k;
  o += `<rect x="${lx}" y="${ly}" width="${lw}" height="${lh}" fill="#fff" stroke="#222" stroke-width="${sw}"/>`;
  series.forEach((s, i) => {
    const y = ly + 4 * k + fs * 1.45 * (i + 0.6);
    o += `<line x1="${lx + 6 * k}" y1="${y}" x2="${lx + 30 * k}" y2="${y}" stroke="${s.color}" stroke-width="${2 * k}"/>`;
    o += `<text x="${lx + 36 * k}" y="${y + fs * 0.35}" font-family="${font}" font-size="${fs}" fill="#222">${esc(s.label)}</text>`;
  });
  o += `<text x="${g.cx}" y="${g.cy + g.R + fs * 2.6}" text-anchor="middle" font-family="${font}" font-size="${fs * 1.3}" fill="#222">${esc(spec.caption)}</text>`;
  return o + "</svg>";
}

function polarSVG(spec, W, H, big) {
  if (spec.journal) return journalSVG(spec, W, H, big);
  const { ang, series, peak, floor, full360 } = spec, g = geo(W, H, big, full360);
  const font = "Segoe UI, Inter, Arial, sans-serif", mono = "Cascadia Mono, JetBrains Mono, Consolas, monospace";
  const fs = big ? 24 : 10.5, sw = big ? 2 : 1;
  const rad = (v) => g.R * Math.max(0, Math.min(1, (v - floor) / (peak - floor)));
  let o = `<svg xmlns="http://www.w3.org/2000/svg" ${big ? `width="${W}" height="${H}"` : ""} viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(spec.title)}" style="width:100%;height:auto;display:block">`;
  if (big) {
    o += `<rect width="${W}" height="${H}" fill="#fff"/><text x="40" y="52" font-family="${font}" font-size="30" font-weight="600" fill="${C.text}">${esc(spec.title)}</text>
      <text x="40" y="86" font-family="${font}" font-size="18" fill="${C.muted}">${esc(spec.sub)}</text>`;
  }
  const step = full360 ? 20 : 10;
  if (full360) {
    for (let v = floor + step; v <= peak + 1e-9; v += step) {                // rings, dashed as in the reference style
      o += `<circle cx="${g.cx}" cy="${g.cy}" r="${rad(v)}" fill="none" stroke="${v === peak ? "#9CA3AF" : "#C7CDD6"}" stroke-width="${sw}" ${v === peak ? "" : `stroke-dasharray="${4 * sw} ${3 * sw}"`}/>`;
    }
    for (let a = 0; a < 360; a += 30) {
      const [x, y] = g.pt(a, g.R), [tx, ty] = g.pt(a, g.R + (big ? 36 : 15));
      o += `<line x1="${g.cx}" y1="${g.cy}" x2="${x}" y2="${y}" stroke="#C7CDD6" stroke-width="${sw}" stroke-dasharray="${4 * sw} ${3 * sw}"/>`;
      o += `<text x="${tx}" y="${ty + fs * 0.36}" text-anchor="middle" font-family="${font}" font-size="${fs}" fill="${C.text}">${a}</text>`;
    }
    for (let v = floor + step; v <= peak + 1e-9; v += step) {                // ring values just right of the 90° spoke
      const [x, y] = g.pt(84, rad(v) - (big ? 14 : 6));
      o += `<text x="${x}" y="${y}" text-anchor="middle" font-family="${mono}" font-size="${fs * 0.85}" fill="#B4235A">${v}</text>`;
    }
    // the plate (edge-on, along 90°–270°) and the incident wave from 0°
    const pl = Math.max(g.R * 0.05, big ? 22 : 9);
    o += `<line x1="${g.cx}" y1="${g.cy - pl}" x2="${g.cx}" y2="${g.cy + pl}" stroke="#334155" stroke-width="${big ? 7 : 3}" stroke-linecap="round"/>`;
  } else {
    for (let v = floor; v <= peak + 1e-9; v += step) {
      const r = rad(v), [x1, y1] = g.pt(-90, r), [x2, y2] = g.pt(90, r);
      o += `<path d="M${x1} ${y1}A${r} ${r} 0 0 1 ${x2} ${y2}" fill="none" stroke="${v === peak ? "#CBD5E3" : C.grid}" stroke-width="${sw}"/>`;
      if (r > 0) o += `<text x="${g.cx + r}" y="${g.cy + fs * 1.2}" text-anchor="middle" font-family="${mono}" font-size="${fs * 0.9}" fill="${C.muted}">${v}</text>`;
    }
    const amax = Math.max(...ang.map(Math.abs));
    for (let a = -90; a <= 90; a += 15) {
      const [x, y] = g.pt(a, g.R), [tx, ty] = g.pt(a, g.R + (big ? 30 : 14));
      o += `<line x1="${g.cx}" y1="${g.cy}" x2="${x}" y2="${y}" stroke="${Math.abs(a) <= amax ? C.grid : "#F3F6FA"}" stroke-width="${sw}"/>`;
      o += `<text x="${tx}" y="${ty + fs * 0.35}" text-anchor="middle" font-family="${mono}" font-size="${fs}" fill="${C.muted}">${a}°</text>`;
    }
    o += `<line x1="${g.cx - g.R}" y1="${g.cy}" x2="${g.cx + g.R}" y2="${g.cy}" stroke="#CBD5E3" stroke-width="${sw}"/>`;
    o += `<text x="${g.cx}" y="${g.cy + fs * 2.9}" text-anchor="middle" font-family="${font}" font-size="${fs}" fill="${C.muted}">RCS (dBsm) along the radius, ${floor} at the centre · incidence angle θ around</text>`;
  }
  series.forEach((s) => {
    if (full360 && s.shadowDash) {                         // dashed on the forward side, where it lies on the PEC curve
      const sp = sidePaths(ang, (i) => g.pt(ang[i], rad(s.y[i]))), m = big ? 2 : 1;
      sp.lit.forEach((d) => { o += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.w * m}" stroke-linejoin="round"/>`; });
      sp.shadow.forEach((d) => { o += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.w * m}" stroke-dasharray="${6 * m} ${4 * m}" stroke-linejoin="round"/>`; });
      return;
    }
    const d = s.y.map((v, i) => g.pt(ang[i], rad(v))).map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`).join("");
    o += `<path d="${d}${full360 ? "Z" : ""}" fill="none" stroke="${s.color}" stroke-width="${s.w * (big ? 2 : 1)}" stroke-dasharray="${s.dash ? s.dash.split(" ").map((n) => n * (big ? 2 : 1)).join(" ") : "none"}" stroke-linejoin="round"/>`;
  });
  if (full360) o += `<circle cx="${g.cx}" cy="${g.cy}" r="${g.R}" fill="none" stroke="#6B7280" stroke-width="${sw * 1.4}"/>`;
  if (big) {
    let lx = 40;
    series.forEach((s) => {
      o += `<line x1="${lx}" y1="${H - 34}" x2="${lx + 44}" y2="${H - 34}" stroke="${s.color}" stroke-width="${s.w * 2}" stroke-dasharray="${s.dash ? s.dash.split(" ").map((n) => n * 2).join(" ") : "none"}"/>
        <text x="${lx + 54}" y="${H - 27}" font-family="${font}" font-size="20" fill="${C.legend}">${esc(s.label)}</text>`;
      lx += 54 + s.label.length * 11 + 40;
    });
    if (full360) o += `<text x="40" y="${H - 66}" font-family="${font}" font-size="18" fill="${C.muted}">RCS in dBsm (red ring values) · 0° = backscatter, toward the source · 180° = forward, through the plate</text>`;
  }
  return o + "</svg>";
}
