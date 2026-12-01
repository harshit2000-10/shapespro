// Results page, part 2: the physics checks and tools of a finished waveguide run.
//
//   Accuracy:    effective-medium validity (k p, apparent mu, port asymmetry), Kramers-Kronig check
//                of eps_eff, mesh convergence (three meshes, Richardson extrapolation, error bands)
//   Impedance:   Smith charts of the reflectance S11 (S22) and the transmittance S21, and the normalized input impedance
//   3-D fields:  absorption on the shape, power-flow arrows and lines, wave animation, depth charts (fields3d.js)
//   Angles:      plane-wave reflection / absorption of the homogenized sample over angle x frequency
// Everything here reads results.json / fields3d.* or calls the run's analysis endpoints.
import { C, chartCard, smithCard, heatmapCard, niceAxis, freqAxis, fmtNum } from "./charts.js";
import { fields3dSection, initFields3d } from "./fields3d.js";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (t) => String(t ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const ser = (x, y, color, w, dash, label, extra) => Object.assign({ x, y, color, w, dash: dash || "none", label }, extra || {});
const VERDICT = { valid: ["ok", "Valid"], caution: ["warn", "Caution"], invalid: ["err", "Not valid"],
  consistent: ["ok", "Consistent"], minor: ["warn", "Minor deviations"], suspect: ["err", "Suspect"] };
const QNAME = { S11_dB: "|S₁₁| (dB)", S21_dB: "|S₂₁| (dB)", A: "Absorbance A", S21_phase: "∠S₂₁ (°)", S11_phase: "∠S₁₁ (°)", eps_r: "ε′", eps_i: "ε″" };
const QCHIP = { S11_dB: "S₁₁", S21_dB: "S₂₁", A: "A", S21_phase: "∠S₂₁", S11_phase: "∠S₁₁", eps_r: "ε′", eps_i: "ε″" };

let ctx = null;
export const anState = { conv: "S11_dB",
  ang: { backing: "metal", angle_max: 80, thickness: "", pol: "TE", qty: "Reflection" },
  angRes: {} };

const badge = (v) => (VERDICT[v] ? `<span class="qbadge ${VERDICT[v][0]}">${VERDICT[v][1]}</span>` : "");

export function renderAnalysis(host, d, r, context) {
  ctx = context;
  const f = d.freq_ghz;
  const has = { val: !!d.validity, kk: !!d.kk, conv: !!d.convergence, adp: !!d.adaptive?.passes?.length, fld: !!d.fields_summary, eps: !!(d.eps1 && d.eps1.re.every(isFinite)),
    f3: (r.files || []).includes("fields3d.json"), res: !!d.resolution?.parts?.length, pm: !!d.port_modes?.f_ghz?.length };
  const sweep = (d.sweep ? `<span class="pill-note">Fast sweep · ${d.sweep.solves} FEM solves for ${d.sweep.points} frequencies · est. |ΔS| ${d.sweep.error.toExponential(1)}</span>` : "") + computePill(d);
  const sec = document.createElement("div");
  sec.innerHTML = `
    ${has.val || has.kk || has.conv || has.res || has.pm || has.adp ? `<section class="sec" aria-labelledby="an-acc"><div class="sec-h"><h2 id="an-acc">Accuracy and validity</h2>${sweep}</div>
      <div class="an-cards">
        ${has.res ? resCard(d) : ""}
        ${has.val ? `<div class="box an-card"><div class="box-h"><h3 class="cap">Effective medium</h3>${badge(d.validity.verdict)}</div><span class="hint">${esc(d.validity.summary)}</span></div>` : ""}
        ${has.kk ? `<div class="box an-card"><div class="box-h"><h3 class="cap">Kramers–Kronig</h3>${badge(d.kk.verdict)}</div><span class="hint">ε′ predicted from ε″ agrees within ${(d.kk.rms_rel_kk * 100).toFixed(2)} % rms; best causal model: ${esc(d.kk.causal_describe)} (${(d.kk.causal_rms_rel * 100).toFixed(2)} % rms).</span></div>` : ""}
        ${has.conv ? convCard(d) : ""}
        ${has.adp ? adaptiveCard(d) : ""}
      </div>
      <div class="charts">${has.val ? `<figure id="an-kp"></figure>` : ""}${has.kk ? `<figure id="an-kk"></figure>` : ""}${has.conv ? `<figure id="an-conv"></figure>` : ""}${has.adp ? `<figure id="an-adp"></figure>` : ""}${has.pm ? `<figure id="an-modes"></figure>` : ""}</div></section>`
      : sweep ? `<div style="margin:4px 0">${sweep}</div>` : ""}
    <section class="sec" aria-labelledby="an-z"><div class="sec-h"><h2 id="an-z">Impedance</h2><span>Smith charts of reflectance S₁₁ and transmittance S₂₁ · Z<sub>in</sub>/Z₀ = (1 + S₁₁)/(1 − S₁₁)</span></div>
      <div class="charts"><figure id="an-smith"></figure><figure id="an-smith-t"></figure><figure id="an-zin"></figure></div></section>
    ${has.f3 ? fields3dSection() : has.fld ? `<div class="hint" style="margin:4px 0 8px">3-D absorption and power-flow views are made by runs from this version on; run this study again to get them.</div>` : ""}
    ${has.eps ? `<section class="sec" aria-labelledby="an-ang"><div class="sec-h"><h2 id="an-ang">Angle × frequency</h2><span>Plane wave on the homogenized sample (ε<sub>eff</sub>${d.mu1 ? ", μ<sub>eff</sub>" : ""} from NRW, isotropic) · TE and TM</span></div>
      <div class="an-tool">${angForm(d)}<div class="an-out" id="an-ang-out"></div></div></section>` : ""}`;
  host.append(...sec.children);
  if (has.val) drawValidity(d, f);
  if (has.kk) drawKK(d, f);
  if (has.conv) drawConv(d, f);
  if (has.adp) drawAdaptive($("#an-adp"), d);
  if (has.pm) drawModes(d);
  drawImpedance(d, f);
  if (has.f3) initFields3d(r);
  if (has.eps) bindAng(d, r);
}

// ------------------------------------------------------------------ accuracy
// Mesh resolution of each part (femsolver.study._resolution): longest edge vs lambda/10 (order 1) or lambda/5,
// and elements across the thinnest wall (>= 3 wherever walls are meshed)
function resCard(d) {
  const R = d.resolution, ok = R.ok;
  const rows = R.parts.map((p) => `<div style="display:flex;flex-direction:column;gap:1px;padding:4px 0;border-top:1px solid var(--border)">
      <span style="font-size:12px" title="${esc(p.model)}">${esc(p.part)} <span class="hint">· ${esc(p.model)}</span></span>
      <span class="mono" style="font-size:11.5px"><span class="${p.wavelength_ok ? "" : "warn-t"}" title="longest element edge / its limit">edge ${p.max_edge_mm.toFixed(2)} / ${p.limit_mm.toFixed(2)} mm</span>${p.elements_across_wall == null ? ""
        : ` · <span class="${p.walls_ok ? "" : "warn-t"}" title="elements across the thinnest wall${p.wall_mm ? ` (${p.wall_mm.toFixed(3)} mm)` : ""}">${p.elements_across_wall.toFixed(1)}/wall</span>`}</span></div>`).join("");
  const sub = R.parts.some((p) => p.model === "sub-cell averaging" && !p.walls_ok);
  return `<div class="box an-card"><div class="box-h"><h3 class="cap">Mesh resolution</h3>${badge(ok ? "consistent" : "minor").replace("Consistent", "Resolved").replace("Minor deviations", "Under-resolved")}</div>
    <div>${rows}</div>
    <span class="hint">${esc(R.rule)}.${sub ? " Sub-cell averaging does not mesh the walls: the result rests on the averaging (sheet TPMS walls: within 0.3 % of the conforming model on the audited gyroid; compact lossy inclusions: up to 13 % high). The conforming model resolves them." : ""}</span></div>`;
}

// Higher-order waveguide modes leaving through the ports (femsolver.study._mode_report): amplitude at the port planes
// relative to the incident TE10; a value near its projection floor (dotted) is numerical, one well above it is
// near-field content of the sample that reaches the port (an air line too short for it to decay)
function drawModes(d) {
  const pm = d.port_modes, f = pm.f_ghz, names = pm.names;
  if (!pm.port1_db) { $("#an-modes").remove(); return; }                 // runs saved before this report
  const cols = [C.teal, C.blue, C.violet, C.amber, C.pink, C.grey, C.sky, C.green];
  const series = [];
  names.forEach((n, i) => {
    if (i === 0) return;
    series.push(ser(f, pm.port1_db.map((row) => row[i]), cols[i % cols.length], 2, "", `${n} at port 1`, { marker: f.length < 25 }));
    if (pm.port2_db) series.push(ser(f, pm.port2_db.map((row) => row[i]), cols[i % cols.length], 1.6, "5 4", `${n} at port 2`));
  });
  const fl = pm.floor_db ? Math.max(...pm.floor_db.slice(1)) : null;
  if (fl != null) series.push(ser([f[0], f[f.length - 1]], [fl, fl], C.grey, 1.2, "2 3", "projection floor (highest)", { tip: false }));
  const all = series.flatMap((x) => x.y).filter(isFinite);
  const fx = f.length > 1 ? f : [f[0] - 0.1, f[0] + 0.1];
  chartCard($("#an-modes"), {
    title: "Higher-order modes at the ports",
    sub: `Amplitude relative to the incident TE₁₀ at the port planes, ${d.gap_mm ?? "?"} mm of air from the sample · values near the projection floor are numerical`,
    x: freqAxis(fx), plotH: 200,
    y: Object.assign(niceAxis(Math.max(-160, Math.min(...all)), Math.min(0, Math.max(...all) + 5)), { unit: " dB", tipDec: 1 }),
    series, file: "port_modes.png",
  });
}

// Which hardware solved the sparse systems (femsolver.gpu), only when it is worth saying: the GPU was used, was
// tried and not used, or failed
export function computePill(d) {
  const c = d.compute;
  if (!c) return "";
  const ev = (c.decisions || []).find((e) => e.gpu_s);
  if (c.disabled) return `<span class="pill-note">CPU solver · GPU abandoned: ${esc(c.disabled)}</span>`;
  if (c.used !== "cpu") return `<span class="pill-note">GPU solver${c.gpu ? " · " + esc(c.gpu) : ""}${ev ? ` · ${(ev.cpu_s / ev.gpu_s).toFixed(1)}× the CPU` : ""}</span>`;
  if (ev) return `<span class="pill-note">CPU solver · the GPU measured ${(ev.cpu_s / ev.gpu_s).toFixed(2)}× the CPU, so it was not used</span>`;
  return "";
}

// Adaptive mesh refinement (femsolver.adaptive): the passes, Delta S against its target, and where the run stopped.
// Shared by the waveguide results (here) and the plane-wave results (app.js).
// Mesh error bars of a run (femsolver.study._uncertainty / floquet_study): the change of each value over the last two
// adaptive passes times a factor for the element order. Largest finite entry of a (nested) list, or null.
export const barMax = (v) => {
  if (v == null) return null;
  const flat = [v].flat(Infinity).filter((x) => typeof x === "number" && isFinite(x));
  return flat.length ? Math.max(...flat) : null;
};
export const barTxt = (v) => (v == null ? "" : `±${v < 0.001 ? v.toExponential(1) : fmtNum(v, v < 0.01 ? 4 : 3)}`);
// " · mesh ±0.0012" for a KPI note, "" when the run has no bar for it
export const barNote = (v) => (barMax(v) == null ? "" : ` · mesh ${barTxt(barMax(v))}`);

function barsTable(d) {
  const u = d.uncertainty;
  if (!u) return `<span class="hint">No mesh error bars: they need two solved passes.</span>`;
  const fl = d.kind === "floquet";
  const rows = fl
    ? [["r (specular, TE/TM)", u.r], ["t (specular, TE/TM)", u.t], ["R", u.R], ["T", u.T], ["A", u.A], ["ε<sub>eff</sub> (free space)", u.eps_fs], ["μ<sub>eff</sub> (free space)", u.mu_fs]]
    : [["S₁₁", u.S11], ["S₂₁", u.S21], ["S₁₂", u.S12], ["S₂₂", u.S22], ["R", u.R], ["T", u.T], ["A", u.A], ["ε<sub>eff</sub>", u.eps1], ["μ<sub>eff</sub>", u.mu1]];
  const body = rows.filter(([, v]) => barMax(v) != null).map(([n, v]) => `<tr><th scope="row">${n}</th><td>${barTxt(barMax(v))}</td></tr>`).join("");
  return `<table class="satab"><thead><tr><th></th><th scope="col">mesh error bar (largest over the band${fl ? " and angles" : ""})</th></tr></thead><tbody>${body}</tbody></table>
    <span class="hint">Each bar is the change of that value over the last two passes × ${u.factor} (the factor for this element order, measured on slabs with an exact solution); it bounds |Δ|, so it holds for the real and the imaginary part. It states the mesh error only, not the material data, the geometry or the model.${u.specular_only ? " Grating lobes carry power here: their part of R and T has no bar." : ""}${u.converged ? "" : " The refinement did not reach its target, so the bars are wide."}</span>`;
}

export function adaptiveCard(d) {
  const a = d.adaptive, est = a.error_estimate;
  const rows = a.passes.map((p) => `<tr><th scope="row">${p.pass}</th><td>${p.tets >= 1e4 ? Math.round(p.tets / 1000) : (p.tets / 1000).toFixed(1)}k</td><td>${p.delta_s == null ? "–" : fmtNum(p.delta_s, 3)}</td><td>${fmtNum(p.error, 3)}</td></tr>`).join("");
  return `<div class="box an-card"><div class="box-h"><h3 class="cap">Adaptive mesh refinement</h3><span class="qbadge ${a.converged ? "ok" : "warn"}">${a.converged ? "Converged" : "Not converged"}</span></div>
    <span class="hint">${esc(a.reason.charAt(0).toUpperCase() + a.reason.slice(1))} after ${a.passes.length} passes. ΔS is the largest change of any S-parameter between two passes (target ${a.target}), solved at ${a.freqs_ghz.map((x) => x.toFixed(2)).join(", ")} GHz; the sweep ran on the last mesh.${est != null ? ` Rough size of the error still left: ${fmtNum(est, est < 0.1 ? 4 : 2)}.` : ""}${a.converged ? "" : " Raise the number of passes, relax the target, or start from a finer density."}</span>
    <table class="satab"><thead><tr><th></th><th scope="col">elements</th><th scope="col">ΔS</th><th scope="col">error indicator</th></tr></thead><tbody>${rows}</tbody></table>
    <span class="hint">ΔS is a change between meshes, not the error itself. The error indicator is the residual estimate relative to the field energy (it falls as the mesh improves).</span>
    ${barsTable(d)}</div>`;
}

export function drawAdaptive(fig, d) {
  const a = d.adaptive, ps = a.passes;
  if (!fig) return;
  if (ps.length < 2) { fig.remove(); return; }
  const x = ps.map((p) => p.pass), ds = ps.map((p) => p.delta_s).slice(1), kt = ps.map((p) => p.tets / 1000);
  chartCard(fig, {
    title: "Adaptive refinement", sub: "ΔS between passes against its target (left) · elements (right)", plotH: 200,
    x: { min: 1, max: Math.max(2, x.length), ticks: x, label: "Pass", unit: "", dec: 0 },
    y: Object.assign(niceAxis(0, Math.max(a.target * 1.3, ...ds) * 1.05, 5, { zeroMin: true }), { unit: "", tipDec: 4 }),
    y2: niceAxis(0, Math.max(...kt) * 1.1, 5, { zeroMin: true }),
    series: [ser(x.slice(1), ds, C.teal, 2.4, "", "ΔS", { marker: true }), ser([1, Math.max(2, x.length)], [a.target, a.target], C.amber, 1.6, "5 4", "target", { tip: false }),
      ser(x, kt, C.violet, 1.8, "6 4", "elements, thousands (right)", { axis: 2 })], file: "adaptive_refinement.png",
  });
}

function convCard(d) {
  const c = d.convergence, q = c.quantities;
  const rows = Object.entries(q).map(([k, v]) => `<tr><th scope="row">${QNAME[k] || k}</th><td>${v.p.toFixed(2)}${v.asymptotic ? "" : "*"}</td><td>${fmtNum(v.gci_max, v.gci_max < 0.01 ? 4 : 3)}</td></tr>`).join("");
  const asym = Object.values(q).every((v) => v.asymptotic);
  return `<div class="box an-card"><div class="box-h"><h3 class="cap">Mesh convergence</h3>${badge(asym ? "consistent" : "minor").replace("Consistent", "Asymptotic").replace("Minor deviations", "Check")}</div>
    <span class="hint">${c.names.join(" / ")}: ${c.unknowns.map((u) => Math.round(u / 1000) + "k").join(" / ")} unknowns. Error band = Roache GCI of the Fine result.</span>
    <table class="satab"><thead><tr><th></th><th scope="col">order p</th><th scope="col">error band (max)</th></tr></thead><tbody>${rows}</tbody></table>
    ${asym ? "" : `<span class="hint">* not in the asymptotic range: the nominal order was used for the band.</span>`}</div>`;
}

function drawValidity(d, f) {
  const v = d.validity, FX = freqAxis(f);
  const series = [ser(f, v.kp_z, C.teal, 2.2, "", "k·p along z"), ser(f, v.kp_t, C.blue, 1.8, "6 4", "k·p across")];
  const y2 = [];
  if (v.mu_app) { const dev = v.mu_app.re.map((x, i) => Math.hypot(x - 1, v.mu_app.im[i])); y2.push(...dev); series.push(ser(f, dev, C.violet, 1.8, "", "|μ_app − 1| (right)", { axis: 2 })); }
  if (v.asym) { y2.push(...v.asym); series.push(ser(f, v.asym, C.pink, 1.6, "2 3", "port 1/2 ε asymmetry (right)", { axis: 2 })); }
  chartCard($("#an-kp"), {
    title: "Effective-medium indicators", sub: "Phase per cell k·p (left; < 1 rad valid, 1–2 caution) · apparent μ and asymmetry (right)", x: FX, plotH: 200,
    y: Object.assign(niceAxis(0, Math.max(2.2, ...v.kp_z, ...v.kp_t), 5, { zeroMin: true }), { unit: " rad", tipDec: 3 }),
    y2: y2.length ? niceAxis(0, Math.max(0.12, ...y2) * 1.1, 5, { zeroMin: true }) : undefined,
    band: { lo: 0, hi: 1, label: "valid k·p range" }, series, file: "validity.png",
  });
}

function drawKK(d, f) {
  const er = d.eps1.re, kk = d.kk.eps_r_kk;
  chartCard($("#an-kk"), {
    title: "Kramers–Kronig check of ε_eff", sub: "ε′ extracted vs ε′ predicted from ε″ (causal tails outside the band)", x: freqAxis(f), plotH: 200,
    y: Object.assign(niceAxis(Math.min(...er, ...kk) * 0.97, Math.max(...er, ...kk) * 1.03), { unit: "", tipDec: 4 }),
    series: [ser(f, er, C.teal, 2.4, "", "ε′ extracted (NRW)"), ser(f, kk, C.amber, 2, "6 4", "ε′ from Kramers–Kronig")], file: "kk_check.png",
  });
}

function drawConv(d, f) {
  const q = d.convergence.quantities, keys = Object.keys(q);
  if (!q[anState.conv]) anState.conv = keys[0];
  const c = q[anState.conv], cols = [C.grey, C.sky, C.teal];
  const lo = c.levels[2].map((v, i) => v - c.gci[i]), hi = c.levels[2].map((v, i) => v + c.gci[i]);
  const all = [].concat(...c.levels, c.extrapolated, lo, hi);
  chartCard($("#an-conv"), {
    title: "Mesh convergence", sub: `${QNAME[anState.conv] || anState.conv} on three meshes · extrapolated h → 0 · Fine ± error band`, x: freqAxis(f), plotH: 200,
    y: Object.assign(niceAxis(Math.min(...all), Math.max(...all)), { unit: "", tipDec: 4 }),
    chips: { labels: keys.map((k) => QCHIP[k] || k), cur: QCHIP[anState.conv] || anState.conv, onPick: (v) => { anState.conv = keys.find((k) => (QCHIP[k] || k) === v); drawConv(d, f); } },
    areas: [{ x: f, lo, hi, color: C.teal, label: "Fine ± GCI" }],
    series: [...c.levels.map((y, i) => ser(f, y, cols[i], i === 2 ? 2.4 : 1.5, i === 2 ? "" : "4 3", d.convergence.names[i])),
      ser(f, c.extrapolated, C.amber, 1.8, "2 3", "Extrapolated")], file: `convergence_${anState.conv}.png`,
  });
}

// ------------------------------------------------------------------ impedance
function drawImpedance(d, f) {
  const curves = [{ re: d.S11.re, im: d.S11.im, f, color: C.teal, label: d.ports === 1 ? "S₁₁ (metal-backed)" : "S₁₁" }];
  if (d.S22) curves.push({ re: d.S22.re, im: d.S22.im, f, color: C.violet, label: "S₂₂", dash: "6 4" });
  smithCard($("#an-smith"), { title: "Smith chart · reflectance S₁₁", sub: "Γ at the sample face · Z normalized to the TE₁₀ wave impedance of the empty guide", curves, file: "smith_reflectance.png" });
  if (d.S21?.re) {
    smithCard($("#an-smith-t"), { title: "Smith chart · transmittance S₂₁", mode: "transmission", file: "smith_transmittance.png",
      sub: "S₂₁ on the Smith grid · distance from the centre = |S₂₁|, angle = ∠S₂₁ (the rim is lossless transmission)",
      curves: [{ re: d.S21.re, im: d.S21.im, f, color: C.blue, label: "S₂₁" }] });
  } else {
    const fig = $("#an-smith-t");
    fig.className = "cc";
    fig.innerHTML = `<div class="cc-h"><figcaption class="cc-t"><b>Smith chart · transmittance S₂₁</b><span>One-port run</span></figcaption></div>
      <div class="empty-box" style="margin:12px">A one-port (metal-backed) run transmits nothing: S₂₁ does not exist. Run the two-port waveguide study to get the transmittance chart.</div>`;
  }
  const zr = [], zi = [], za = [];
  d.S11.re.forEach((gr, i) => {
    const gi = d.S11.im[i], den = (1 - gr) ** 2 + gi ** 2;
    zr.push((1 - gr * gr - gi * gi) / den); zi.push((2 * gi) / den); za.push(Math.hypot(zr[i], zi[i]));
  });
  const all = zr.concat(zi, za).filter(isFinite);
  chartCard($("#an-zin"), {
    title: "Normalized input impedance", sub: d.ports === 1 ? "Metal-backed: matched (no reflection) at Z_in/Z₀ = 1 + j0" : "Sample face, guide behind it matched", x: freqAxis(f), plotH: 200,
    y: Object.assign(niceAxis(Math.max(-5, Math.min(...all, 0)), Math.min(8, Math.max(...all, 1.2))), { unit: "", tipDec: 3 }),
    band: { lo: 0.9, hi: 1.1, label: "near match (Re 0.9–1.1)" },
    series: [ser(f, zr, C.teal, 2.4, "", "Re Z_in/Z₀"), ser(f, zi, C.amber, 2, "", "Im Z_in/Z₀"), ser(f, za, C.violet, 1.8, "6 4", "|Z_in/Z₀|")], file: "z_in.png",
  });
}

// ------------------------------------------------------------------ angle maps
function angForm(d) {
  const a = anState.ang;
  const opt = (v, l, cur) => `<option value="${esc(v)}" ${v === cur ? "selected" : ""}>${esc(l)}</option>`;
  return `<form class="box an-form" id="an-angf" novalidate>
    <h3 class="cap">Plane-wave incidence</h3>
    <label class="an-f"><span>Behind the sample</span><select data-ang="backing">${opt("metal", "Metal plate (absorber)", a.backing)}${opt("none", "Free space (free-standing)", a.backing)}</select></label>
    <label class="an-f"><span>Angles up to</span><span class="field"><input type="number" min="10" max="85" step="any" data-ang="angle_max" value="${a.angle_max}"><span class="u">°</span></span></label>
    <label class="an-f"><span>Thickness</span><span class="field"><input type="number" min="0.01" step="any" data-ang="thickness" value="${a.thickness || d.thickness_mm.toFixed(3)}"><span class="u">mm</span></span></label>
    <span class="hint">The run's ε<sub>eff</sub>(f) as a homogeneous layer (transfer matrices). TE: E across the plane of incidence; TM: E in it (an isotropic layer; a lattice's anisotropy changes TM at large angles, which a plane-wave run with the real cell shows).</span>
    <button type="submit" class="btn btn-pri" style="height:32px">Compute map</button></form>`;
}

function bindAng(d, r) {
  const form = $("#an-angf"), a = anState.ang;
  $$("[data-ang]", form).forEach((i) => i.onchange = () => { a[i.dataset.ang] = i.value; });
  const run = async () => {
    $$("[data-ang]", form).forEach((i) => { a[i.dataset.ang] = i.value; });
    const out = $("#an-ang-out");
    out.innerHTML = `<div class="hint" style="padding:12px">Computing…</div>`;
    try {
      const res = await ctx.post(`/api/runs/${r.id}/anglemap`, { backing: a.backing, angle_max: +a.angle_max || 80, thickness_mm: +a.thickness || null });
      anState.angRes[r.id] = res;
      drawAngles($("#an-ang-out"), res, r.id);
    } catch (err) { out.innerHTML = `<div class="alert warn"><strong>Angle map failed</strong><span>${esc(err.message)}</span></div>`; }
  };
  form.onsubmit = (e) => { e.preventDefault(); run(); };
  if (anState.angRes[r.id]) drawAngles($("#an-ang-out"), anState.angRes[r.id], r.id); else run();
}

// reflection (dB) or absorptance maps over angle x frequency, and the -10 dB bandwidth per angle
export function drawAngles(out, res, slug) {
  const a = anState.ang, f = res.freq_ghz, th = res.angles_deg, R = a.qty === "Reflection";
  out.innerHTML = `<div class="charts"><figure id="${slug}-amap"></figure><figure id="${slug}-abw"></figure></div>`;
  const z = R ? res[a.pol] : res["A_" + a.pol];
  heatmapCard($(`[id="${slug}-amap"]`), {
    title: `${R ? "Reflection" : "Absorptance"} · ${a.pol}`, sub: `${res.backing === "metal" ? "Metal-backed" : "Free-standing"} · ${res.thickness_mm.toFixed(3)} mm · ${R ? "dB, bright = low reflection" : "1 − |r|² − |t|², bright = high"}`,
    u: th, v: f, z, uLabel: "θ", vLabel: "f", uUnit: "°", vUnit: "GHz", unit: R ? " dB" : "", aspect: 0.55,
    ...(R ? { lo: -30, hi: 0, reverse: true, contour: -10, note: "white line: −10 dB" } : { lo: 0, hi: 1, contour: 0.9, note: "white line: A = 0.9" }),
    chips: [{ labels: ["TE", "TM"], cur: a.pol, onPick: (v) => { a.pol = v; drawAngles(out, res, slug); } },
      { labels: ["Reflection", "Absorption"], cur: a.qty, onPick: (v) => { a.qty = v; drawAngles(out, res, slug); } }],
    file: `${slug}_angle_map_${a.pol}.png`,
  });
  const df = f.length > 1 ? (f[f.length - 1] - f[0]) / (f.length - 1) : 0;
  const bw = (pol) => res[pol].map((row) => row.filter((v) => v <= -10).length * df);
  const te = bw("TE"), tm = bw("TM"), ticks = [];
  const amax = th[th.length - 1], st = amax > 45 ? 15 : 10;
  for (let v = 0; v <= amax + 1e-9; v += st) ticks.push(v);
  chartCard($(`[id="${slug}-abw"]`), {
    title: "Bandwidth below −10 dB vs angle", sub: `Within ${f[0]}–${f[f.length - 1]} GHz · TE and TM`, plotH: 200,
    x: { min: 0, max: amax, ticks, label: "Incidence angle θ (°)", unit: "°", dec: 0 },
    y: Object.assign(niceAxis(0, Math.max(f[f.length - 1] - f[0], 0.1), 5, { zeroMin: true }), { unit: " GHz", tipDec: 2 }),
    series: [ser(th, te, C.blue, 2.2, "", "TE"), ser(th, tm, C.amber, 2.2, "6 4", "TM")], file: `${slug}_bandwidth_vs_angle.png`,
  });
}
