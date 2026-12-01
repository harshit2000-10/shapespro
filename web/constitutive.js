// ShapeSpro results: full constitutive extraction of the sample, n, z, ε and μ, all four from S₁₁ and S₂₁.
//
// The ε_eff of the S-parameter card is fitted with μ = 1 (stable through the half-wavelength resonances). Here both ε and
// μ are unknown: Nicolson–Ross–Weir for TE₁₀ in a rectangular guide of width a (the same equations as
// femsolver/nrw.py), on the phase branch with the flattest ε′ and μ′, then
//   n = √(εμ)  (n′ − j n″, n″ ≥ 0: passive)       z = √(μ/ε)  (bulk wave impedance over η₀, Re z ≥ 0)
// A non-magnetic lattice must come out with μ ≈ 1; a μ′ away from 1 or a μ″ above 0 is an artificial magnetic
// response of the cell (or a cell too large to be homogenized). NRW divides by S₁₁, so where |S₁₁| is near 0 (the
// sample a multiple of half a guided wavelength thick) the values are unreliable and are left out.
// Computed in the browser from the run's own S-parameters, so older runs show it too.

import { C, chartCard, niceAxis, fmtNum, downloadCSV } from "./charts.js";

const C0 = 299792458;
const S11_MIN = 0.02;                                   // below this |S₁₁| NRW is ill-conditioned
const esc = (t) => String(t ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// complex helpers on [re, im]
const add = (a, b) => [a[0] + b[0], a[1] + b[1]], sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
const mul = (a, b) => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
const div = (a, b) => { const q = b[0] * b[0] + b[1] * b[1]; return [(a[0] * b[0] + a[1] * b[1]) / q, (a[1] * b[0] - a[0] * b[1]) / q]; };
const abs = (a) => Math.hypot(a[0], a[1]);
function sqrt([re, im]) {                               // principal root, Re ≥ 0
  const r = Math.hypot(re, im), s = Math.sqrt((r + re) / 2), t = Math.sqrt(Math.max(r - re, 0) / 2);
  return [s, im < 0 ? -t : t];
}
const ONE = [1, 0];

export const hasConstitutive = (d) => d.kind !== "floquet" && d.ports !== 1 && !!d.S11?.re && !!d.S21?.re
  && !!d.settings?.a_mm && d.thickness_mm > 0 && !!d.eps1;          // one sample (a stack has no eps1)

// NRW with both ε and μ unknown, on branch n: {eps, mu} arrays of [re, im] (e^{+jωt}: ε = ε′ − jε″)
function nrwBranch(d, n) {
  const f = d.freq_ghz, dd = d.thickness_mm * 1e-3, ilc2 = 1 / (2 * d.settings.a_mm * 1e-3) ** 2;
  let prev = null, turns = 0;
  return f.map((fg, i) => {
    const s11 = [d.S11.re[i], d.S11.im[i]], s21 = [d.S21.re[i], d.S21.im[i]];
    const lam0 = C0 / (fg * 1e9);
    const X = div(add(sub(mul(s11, s11), mul(s21, s21)), ONE), mul([2, 0], s11));
    const root = sqrt(sub(mul(X, X), ONE));
    let G = add(X, root);
    if (abs(G) > 1) G = sub(X, root);
    const s = add(s11, s21), T = div(sub(s, G), sub(ONE, mul(s, G)));
    let ph = Math.atan2(T[1], T[0]);                    // unwrapped along frequency
    if (prev !== null) { while (ph + turns - prev > Math.PI) turns -= 2 * Math.PI; while (ph + turns - prev < -Math.PI) turns += 2 * Math.PI; }
    ph += turns; prev = ph;
    const phase = ph - 2 * Math.PI * n;
    const invL = [-phase / (2 * Math.PI * dd), Math.log(abs(T)) / (2 * Math.PI * dd)];       // 1/Λ
    const mu = mul(div(add(ONE, G), sub(ONE, G)), div(invL, [Math.sqrt(1 / lam0 ** 2 - ilc2), 0]));
    const eps = div(mul([lam0 ** 2, 0], add(mul(invL, invL), [ilc2, 0])), mu);
    return { eps, mu, s11: abs(s11) };
  });
}

const cache = new WeakMap();
// {f, eps, mu, n, z: arrays of [re, im] or null where unreliable, branch, skipped}
export function nrwFull(d) {
  if (cache.has(d)) return cache.get(d);
  let best = null, score = Infinity;
  for (let n = 0; n <= 30; n++) {
    const p = nrwBranch(d, n).filter((q) => q.s11 >= S11_MIN);
    if (p.length < 2) continue;
    const er = p.map((q) => q.eps[0]), mr = p.map((q) => q.mu[0]);
    if (!er.every((v) => Number.isFinite(v) && v > 0) || !mr.every((v) => Number.isFinite(v) && v > 0)) continue;
    const cv = (a) => { const m = a.reduce((x, y) => x + y, 0) / a.length; return Math.sqrt(a.reduce((x, y) => x + (y - m) ** 2, 0) / a.length) / m; };
    const sc = cv(er) + cv(mr);
    if (sc < score - 1e-12) { score = sc; best = n; }
  }
  const n = best ?? 0, pts = nrwBranch(d, n);
  const out = { f: d.freq_ghz, branch: n, eps: [], mu: [], n: [], z: [], skipped: 0 };
  pts.forEach((q) => {
    const ok = q.s11 >= S11_MIN && [...q.eps, ...q.mu].every(Number.isFinite);
    if (!ok) { out.skipped++; out.eps.push(null); out.mu.push(null); out.n.push(null); out.z.push(null); return; }
    let ri = sqrt(mul(q.eps, q.mu));
    if (ri[1] > 0) ri = [-ri[0], -ri[1]];               // passive: n = n′ − j n″
    if (ri[0] < 0) ri = [-ri[0], -ri[1]];
    out.eps.push(q.eps); out.mu.push(q.mu); out.n.push(ri); out.z.push(sqrt(div(q.mu, q.eps)));
  });
  cache.set(d, out);
  return out;
}

// as {re, im} arrays (lossrcs.js media format), linearly filled across the left-out points; null if nothing usable
export function nrwMedium(d) {
  if (!hasConstitutive(d)) return null;
  const R = nrwFull(d), f = R.f;
  const fill = (arr, k) => {
    const xs = [], ys = [];
    arr.forEach((v, i) => { if (v) { xs.push(f[i]); ys.push(v[k]); } });
    if (xs.length < 2) return null;
    return f.map((x0) => {                              // held constant beyond the first and last usable point
      const x = Math.min(Math.max(x0, xs[0]), xs[xs.length - 1]);
      let i = 1;
      while (i < xs.length - 1 && xs[i] < x) i++;
      const t = (x - xs[i - 1]) / (xs[i] - xs[i - 1] || 1);
      return ys[i - 1] + t * (ys[i] - ys[i - 1]);
    });
  };
  const e = { re: fill(R.eps, 0), im: fill(R.eps, 1) }, m = { re: fill(R.mu, 0), im: fill(R.mu, 1) };
  if (!e.re || !m.re) return null;
  return { name: "Full NRW (ε and μ)", eps: e, mu: m, thickness_mm: d.thickness_mm };
}

export function constSection(d) {
  if (!hasConstitutive(d)) return "";
  return `<section class="sec" aria-labelledby="pr-cst"><div class="sec-h"><h2 id="pr-cst">Constitutive parameters: n, z, ε and μ</h2>
      <span>Full NRW of S₁₁ and S₂₁ with ε and μ both unknown (TE₁₀, guide width a) · n = √(εμ), z = √(μ/ε) relative to free space · e<sup>+jωt</sup>: x = x′ − j x″</span></div>
    <div class="pc-f" style="margin:0 0 8px;justify-content:flex-end"><button type="button" class="btn btn-sec" id="cst-csv" style="height:28px;padding:0 10px">CSV</button></div>
    <div class="charts"><figure id="c-cst-em"></figure><figure id="c-cst-nz"></figure></div>
    <div id="cst-note" class="hint" style="margin:4px 0 8px"></div>
    <div class="bt-scroll"><table class="keytab" id="t-cst" style="max-width:1100px"></table></div></section>`;
}

export function drawConst(d, slug) {
  if (!document.getElementById("c-cst-em")) return;
  const R = nrwFull(d), f = R.f;
  const ticks = (() => {
    const min = f[0], max = f[f.length - 1], span = max - min, st = span > 8 ? 2 : span >= 2.5 ? 1 : 0.5, t = [];
    for (let v = Math.ceil(min / st) * st; v <= max + 1e-9; v += st) t.push(+v.toFixed(3));
    return { min, max, ticks: t, dec: st < 1 ? 1 : 0, label: "Frequency (GHz)", unit: "GHz" };
  })();
  const part = (arr, k, neg) => arr.map((v) => (v ? (neg ? -v[k] : v[k]) : NaN));
  const S = (y, color, w, dash, label, extra) => Object.assign({ x: f, y, color, w, dash: dash || "none", label, marker: true }, extra || {});
  const fin = (a) => a.filter(Number.isFinite);
  const e1 = part(R.eps, 0), e2 = part(R.eps, 1, true), m1 = part(R.mu, 0), m2 = part(R.mu, 1, true);
  const n1 = part(R.n, 0), n2 = part(R.n, 1, true), z1 = part(R.z, 0), z2 = part(R.z, 1);
  const hiL = Math.max(1.2, ...fin(e1), ...fin(m1)) * 1.1;
  const r2 = [...fin(e2), ...fin(m2)], lo2 = Math.min(0, ...r2), hi2 = Math.max(0.05, ...r2);
  chartCard(document.getElementById("c-cst-em"), {
    title: "Permittivity and permeability · full NRW",
    sub: `ε and μ both extracted · ε′, μ′ left axis, ε″, μ″ right axis · branch n = ${R.branch}${R.skipped ? ` · ${R.skipped} point(s) left out where |S₁₁| < ${S11_MIN}` : ""}`,
    x: ticks, plotH: 220,
    y: Object.assign(niceAxis(0, hiL, 6, { zeroMin: true }), { label: "ε′, μ′", unit: "", tipDec: 3 }),
    y2: Object.assign(niceAxis(lo2 < 0 ? lo2 * 1.3 : 0, hi2 * 1.3, 6, lo2 < 0 ? {} : { zeroMin: true }), { label: "ε″, μ″" }),
    series: [S(e1, C.teal, 2.4, "", "ε′ (left)"), S(e2, C.violet, 2, "", "ε″ (right)", { axis: 2 }),
      S(m1, C.blue, 2.2, "6 4", "μ′ (left)"), S(m2, C.pink, 1.8, "6 4", "μ″ (right)", { axis: 2 })],
    file: `${slug}_eps_mu_full_nrw.png`,
  });
  const nHi = Math.max(1.2, ...fin(n1)) * 1.1, zr = [...fin(z1), ...fin(z2)];
  chartCard(document.getElementById("c-cst-nz"), {
    title: "Refractive index n and wave impedance z",
    sub: "n = √(εμ) left axis · z = √(μ/ε) right axis (z = 1: matched to free space) · solid: real part, dashed: imaginary",
    x: ticks, plotH: 220,
    y: Object.assign(niceAxis(0, nHi, 6, { zeroMin: true }), { label: "n′, n″", unit: "", tipDec: 3 }),
    y2: Object.assign(niceAxis(Math.min(0, ...zr) * 1.2, Math.max(1.1, ...zr) * 1.1, 6), { label: "z′, z″" }),
    series: [S(n1, C.teal, 2.4, "", "n′ (left)"), S(n2, C.teal, 1.8, "6 4", "n″ (left)"),
      S(z1, C.amber, 2.4, "", "z′ (right)", { axis: 2 }), S(z2, C.amber, 1.8, "6 4", "z″ (right)", { axis: 2 })],
    file: `${slug}_n_z.png`,
  });
  // verdict on the magnetic response, and the table at a few frequencies
  const ok = R.mu.map((v, i) => (v ? i : -1)).filter((i) => i >= 0);
  const dev = ok.length ? Math.max(...ok.map((i) => Math.hypot(R.mu[i][0] - 1, R.mu[i][1]))) : NaN;
  const magIn = (d.materials || []).some((m) => m.mu && (m.mu[0] !== 1 || m.mu[1] !== 0));
  const zm = ok.length ? ok.reduce((b, i) => (abs(sub(R.z[i], ONE)) < abs(sub(R.z[b], ONE)) ? i : b), ok[0]) : -1;
  document.getElementById("cst-note").innerHTML = !ok.length ? "No frequency gives a usable extraction (|S₁₁| too small everywhere)." :
    `${magIn ? "The materials are magnetic: μ′ and μ″ are the lattice's effective permeability." :
      dev < 0.05 ? `μ stays within ${fmtNum(dev, 3)} of 1 over the band: <b>no magnetic response</b>, the ε-only model (μ = 1) used elsewhere on this page is consistent.` :
      `μ departs from 1 by up to ${fmtNum(dev, 3)}: <b>an artificial magnetic response</b> of the non-magnetic lattice (or the cell is too large to homogenize, see <i>Effective-medium indicators</i> under Accuracy). RL and the maps below that assume μ = 1 can then differ from the full-wave result; the Δ map can use the full-NRW ε and μ instead.`}
     Best match to free space: |z − 1| = ${fmtNum(abs(sub(R.z[zm], ONE)), 3)} at ${f[zm].toFixed(2)} GHz.`;
  const idx = [...new Set([0, Math.floor((f.length - 1) / 4), Math.floor((f.length - 1) / 2), Math.floor(3 * (f.length - 1) / 4), f.length - 1])];
  const c = (v, dec = 3) => (v ? `${v[0].toFixed(dec)} ${v[1] < 0 ? "−" : "+"} j${Math.abs(v[1]).toFixed(dec)}` : "—");
  document.getElementById("t-cst").innerHTML = `<thead><tr><th scope="col">Frequency</th><th scope="col">ε</th><th scope="col">μ</th><th scope="col">n</th><th scope="col">z</th><th scope="col">|z − 1|</th><th scope="col">|S₁₁|</th></tr></thead><tbody>${
    idx.map((i) => `<tr><th scope="row">${f[i].toFixed(2)} GHz</th><td class="mono">${c(R.eps[i])}</td><td class="mono">${c(R.mu[i])}</td><td class="mono">${c(R.n[i])}</td><td class="mono">${c(R.z[i])}</td>
      <td class="mono">${R.z[i] ? abs(sub(R.z[i], ONE)).toFixed(3) : "—"}</td><td class="mono">${Math.hypot(d.S11.re[i], d.S11.im[i]).toFixed(3)}</td></tr>`).join("")}</tbody>
    <caption style="caption-side:bottom;text-align:left;padding-top:6px" class="hint">Sample ${d.thickness_mm.toFixed(2)} mm in a ${d.settings.a_mm} mm wide guide · NRW phase branch n = ${R.branch} (the flattest ε′ and μ′ with both positive). ${esc(d.label || "")}</caption>`;
  document.getElementById("cst-csv").onclick = () => {
    const lines = ["# ShapeSpro full NRW extraction (eps and mu both unknown), e^{+jwt}: x = x' - j x''; n = sqrt(eps mu), z = sqrt(mu/eps); empty where |S11| < " + S11_MIN,
      "f (GHz),eps',eps'',mu',mu'',n',n'',z',z'',|S11|"];
    f.forEach((x, i) => {
      const v = (q, neg) => (q ? [q[0].toFixed(5), (neg ? -q[1] : q[1]).toFixed(5)] : ["", ""]);
      lines.push([x.toFixed(4), ...v(R.eps[i], true), ...v(R.mu[i], true), ...v(R.n[i], true), ...v(R.z[i]), Math.hypot(d.S11.re[i], d.S11.im[i]).toFixed(5)].join(","));
    });
    downloadCSV(`${slug}_n_z_eps_mu.csv`, lines);
  };
}
