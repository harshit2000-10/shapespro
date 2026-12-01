// ShapeSpro: compare saved waveguide runs. 2–6 runs overlaid on the same charts (each run in its own colour), a
// difference plot against a reference run (interpolated onto the reference's frequencies), a table of the key results
// and a table of only the settings that differ. Every chart has its CSV button (charts.js).

import { chartCard, niceAxis, freqAxis } from "./charts.js";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (t) => String(t ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const MAX = 6;
const dB = (re, im) => 20 * Math.log10(Math.max(Math.hypot(re, im), 1e-12));
const deg = (re, im) => Math.atan2(im, re) * 180 / Math.PI;

// quantities: key → { label, unit, of(d) → array or null }
const Q = {
  S11_dB: { label: "|S₁₁| (dB)", unit: " dB", of: (d) => d.S11.re.map((v, i) => dB(v, d.S11.im[i])) },
  S21_dB: { label: "|S₂₁| (dB)", unit: " dB", of: (d) => (d.S21 && d.ports !== 1 ? d.S21.re.map((v, i) => dB(v, d.S21.im[i])) : null) },
  S21_deg: { label: "∠S₂₁ (°)", unit: "°", of: (d) => (d.S21 && d.ports !== 1 ? d.S21.re.map((v, i) => deg(v, d.S21.im[i])) : null), wrap: true },
  A: { label: "Absorbance A", unit: "", of: (d) => d.A },
  R: { label: "Reflectance R", unit: "", of: (d) => d.R },
  T: { label: "Transmittance T", unit: "", of: (d) => (d.ports !== 1 ? d.T : null) },
  eps_r: { label: "ε′ (effective)", unit: "", of: (d) => d.eps1?.re || null },
  eps_i: { label: "ε″ (effective)", unit: "", of: (d) => (d.eps1 ? d.eps1.im.map((v) => -v) : null) },
  SE_T: { label: "SE total (dB)", unit: " dB", of: (d) => (d.ports !== 1 ? d.SE_T_dB || null : null) },
  RL: { label: "Return loss (dB)", unit: " dB", of: (d) => d.RL_dB || null },
};

const st = { q: "S11_dB", ref: null, filter: "" };
const lbl = (r) => `${r.label} · ${r.created.replace("T", " ").slice(5, 16)}`;   // runs often share a name: the date tells them apart

export async function renderCompare(host, ctx) {
  const { S, getRun, runColor } = ctx;
  const all = S.runs.filter((r) => r.summary?.kind !== "floquet");
  S.cmp = (S.cmp || []).filter((id) => all.some((r) => r.id === id)).slice(0, MAX);
  if (!st.ref || !S.cmp.includes(st.ref)) st.ref = S.cmp[0] || null;
  host.innerHTML = `<div class="hint" style="padding:30px">Loading the runs…</div>`;
  const data = {};
  const lost = [];
  await Promise.all(S.cmp.map(async (id) => { try { data[id] = await getRun(id); } catch { lost.push(id); } }));
  if (!host.isConnected) return;
  if (lost.length) S.cmp = S.cmp.filter((id) => !lost.includes(id));     // a run deleted or unreadable: leave it out
  const sel = S.cmp.map((id) => all.find((r) => r.id === id));
  const f = (s) => !st.filter || `${s.label} ${s.id} ${(s.tags || []).join(" ")} ${s.note || ""}`.toLowerCase().includes(st.filter.toLowerCase());
  const label = (r) => `${esc(r.label)} <span class="hint">${r.created.replace("T", " ").slice(0, 16)}</span>`;

  host.innerHTML = `
    <div class="res-head"><div style="min-width:0"><div class="eyebrow">Results · compare runs</div>
      <div class="res-title"><h1>Compare runs</h1></div>
      <div class="res-meta">Pick 2–${MAX} waveguide runs: they are drawn on the same charts, each in its own colour, with the difference to a reference run and the settings that differ.</div></div>
      <div class="exports"><button type="button" class="btn btn-sec" id="cmpBack">← Back to one run</button></div></div>
    <section class="sec" aria-labelledby="cmp-h1"><div class="sec-h"><h2 id="cmp-h1">Runs</h2><span>${S.cmp.length} of ${MAX} selected</span></div>
      <div class="bt-tools" style="margin-bottom:6px"><span class="field" style="max-width:320px"><input id="cmpFind" placeholder="Filter by name, tag or note" value="${esc(st.filter)}" aria-label="Filter runs"></span>
        ${S.cmp.length ? `<button type="button" class="btn btn-sec" id="cmpClear">Clear selection</button>` : ""}</div>
      <div class="cmp-pick">${all.filter((r) => f(r) || S.cmp.includes(r.id)).map((r) => {
        const on = S.cmp.includes(r.id);
        return `<label class="cmp-row ${on ? "on" : ""}"><input type="checkbox" data-cmp="${esc(r.id)}" ${on ? "checked" : ""} ${!on && S.cmp.length >= MAX ? "disabled" : ""}>
          <span class="sw" style="background:${runColor(r.id)}"></span><span class="cmp-n">${label(r)}${(r.tags || []).map((t) => ` <span class="tag">${esc(t)}</span>`).join("")}</span>
          <span class="hint">${r.settings?.ports === 1 ? "one-port" : "two-port"} · A =${r.summary.A_mean.toFixed(3)}</span></label>`;
      }).join("")}</div>
    </section>
    ${sel.length < 2 ? `<div class="empty-box">Tick at least two runs above to compare them.</div>` : `
    <section class="sec" aria-labelledby="cmp-h2"><div class="sec-h"><h2 id="cmp-h2">Key results</h2><span>Band means unless stated · ★ best of the selection</span></div>
      <div class="bt-scroll">${kpiTable(sel, data, runColor)}</div></section>
    <section class="sec" aria-labelledby="cmp-h3"><div class="sec-h"><h2 id="cmp-h3">Settings that differ</h2><span>Everything else is the same in all ${sel.length} runs</span></div>
      <div class="bt-scroll">${diffTable(sel, data, runColor)}</div></section>
    <section class="sec" aria-labelledby="cmp-h4"><div class="sec-h"><h2 id="cmp-h4">Overlaid results</h2><span>One colour per run · hover for values · CSV on every chart</span></div>
      <div class="charts" id="cmpCharts"></div></section>
    <section class="sec" aria-labelledby="cmp-h5"><div class="sec-h"><h2 id="cmp-h5">Difference to a reference run</h2><span>Run − reference, on the reference's frequencies</span></div>
      <div class="bt-tools" style="margin-bottom:8px"><label class="bt-f wide"><span class="cap">Reference run</span><span class="field sel"><select id="cmpRef">${sel.map((r) => `<option value="${esc(r.id)}" ${r.id === st.ref ? "selected" : ""}>${esc(r.label)} · ${r.created.replace("T", " ").slice(0, 16)}</option>`).join("")}</select></span></label>
        <div class="chips" role="group" aria-label="Quantity">${Object.entries(Q).filter(([, q]) => sel.some((r) => q.of(data[r.id]))).map(([k, q]) =>
          `<button type="button" data-cq="${k}" class="${k === st.q ? "on" : ""}" aria-pressed="${k === st.q}">${esc(q.label)}</button>`).join("")}</div></div>
      <div class="charts"><figure id="cmpDiff"></figure></div></section>`}`;

  $("#cmpBack", host).onclick = () => { S.cmpOn = false; ctx.rerender(); };
  if ($("#cmpClear", host)) $("#cmpClear", host).onclick = () => { S.cmp = []; renderCompare(host, ctx); };
  $("#cmpFind", host).oninput = (e) => {
    st.filter = e.target.value;
    $$(".cmp-row", host).forEach((row) => {
      const r = all.find((x) => x.id === $("input", row).dataset.cmp);
      row.hidden = !(f(r) || S.cmp.includes(r.id));
    });
  };
  $$("[data-cmp]", host).forEach((c) => c.onchange = () => {
    const id = c.dataset.cmp;
    S.cmp = c.checked ? [...S.cmp, id].slice(0, MAX) : S.cmp.filter((x) => x !== id);
    renderCompare(host, ctx);
  });
  if (sel.length < 2) return;
  $("#cmpRef", host).onchange = (e) => { st.ref = e.target.value; drawDiff(host, sel, data, runColor); };
  $$("[data-cq]", host).forEach((b) => b.onclick = () => {
    st.q = b.dataset.cq;
    $$("[data-cq]", host).forEach((x) => { x.classList.toggle("on", x === b); x.setAttribute("aria-pressed", x === b); });
    drawDiff(host, sel, data, runColor);
  });
  drawOverlays(host, sel, data, runColor);
  drawDiff(host, sel, data, runColor);
}

function kpiTable(sel, data, runColor) {
  const mean = (a) => (a && a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);
  const rows = sel.map((r) => {
    const d = data[r.id], s11 = Q.S11_dB.of(d), i = s11.indexOf(Math.min(...s11)), mid = Math.floor(d.freq_ghz.length / 2);
    return { r, d, A: mean(d.A), R: mean(d.R), T: d.ports === 1 ? null : mean(d.T), best: s11[i], fbest: d.freq_ghz[i],
      eps: d.eps1 ? [d.eps1.re[mid], -d.eps1.im[mid]] : null, fmid: d.freq_ghz[mid], se: d.ports === 1 ? null : mean(d.SE_T_dB),
      bw: band10(d.freq_ghz, s11), t: d.thickness_mm, time: d.elapsed_s, n: d.unknowns };
  });
  const star = (key, better) => {
    const vals = rows.map((x) => x[key]).filter((v) => v != null && Number.isFinite(v));
    if (vals.length < 2) return () => "";
    const b = better === "max" ? Math.max(...vals) : Math.min(...vals);
    return (v) => (v === b ? " ★" : "");
  };
  const sA = star("A", "max"), sR = star("R", "min"), sB = star("best", "min"), sW = star("bw", "max"), sS = star("se", "max");
  return `<table class="keytab cmp-kpi"><thead><tr><th scope="col">Run</th><th scope="col">Thickness</th><th scope="col">A</th><th scope="col">R</th><th scope="col">T</th>
      <th scope="col">Best |S₁₁|</th><th scope="col">|S₁₁| ≤ −10 dB</th><th scope="col">ε<sub>eff</sub> (mid-band)</th><th scope="col">SE total</th><th scope="col">Unknowns · time</th></tr></thead><tbody>
    ${rows.map((x) => `<tr><th scope="row"><span class="bt-sw" style="background:${runColor(x.r.id)}"></span>${esc(x.r.label)}<br><span class="hint">${x.r.created.replace("T", " ").slice(0, 16)}</span></th>
      <td>${x.t != null ? `${x.t.toFixed(3)} mm` : "–"}</td><td>${x.A.toFixed(3)}${sA(x.A)}</td><td>${x.R.toFixed(3)}${sR(x.R)}</td><td>${x.T == null ? "–" : x.T.toFixed(3)}</td>
      <td>${x.best.toFixed(2)} dB @ ${x.fbest.toFixed(2)} GHz${sB(x.best)}</td><td>${x.bw ? `${x.bw.toFixed(2)} GHz${sW(x.bw)}` : "none"}</td>
      <td>${x.eps ? `${x.eps[0].toFixed(3)} − j${x.eps[1].toFixed(3)}` : "–"}</td><td>${x.se == null ? "–" : `${x.se.toFixed(2)} dB${sS(x.se)}`}</td>
      <td>${Math.round(x.n / 1000)}k · ${x.time < 90 ? Math.round(x.time) + " s" : (x.time / 60).toFixed(1) + " min"}</td></tr>`).join("")}</tbody></table>`;
}

// total width of the band where |S11| ≤ −10 dB (linear interpolation at the crossings)
function band10(f, s) {
  let w = 0;
  for (let i = 1; i < f.length; i++) {
    const a = s[i - 1] <= -10, b = s[i] <= -10;
    if (a && b) w += f[i] - f[i - 1];
    else if (a !== b) {
      const t = (-10 - s[i - 1]) / (s[i] - s[i - 1]);
      w += a ? t * (f[i] - f[i - 1]) : (1 - t) * (f[i] - f[i - 1]);
    }
  }
  return w;
}

function flat(d) {
  const s = d.settings || {}, out = {};
  out["Shape"] = d.shape;
  out["Materials"] = d.materials_text || "";
  out["Thickness (mm)"] = d.thickness_mm != null ? +d.thickness_mm.toFixed(4) : "";
  out["Description"] = d.describe || "";
  const names = { a_mm: "Guide a (mm)", b_mm: "Guide b (mm)", f_min_ghz: "f min (GHz)", f_max_ghz: "f max (GHz)", n_freq: "Frequencies", ports: "Ports",
    cells_thick: "Cells through the thickness", elements_per_cell: "Mesh density", order: "Element order", averaging: "Material model", solver: "Solver",
    placement: "Placement", fit: "Fit", gap_mm: "Air line (mm)", side_gap_mm: "Side gaps (mm)", port_modes: "Port modes", curved: "Curved elements",
    port2: "Behind the sample (port 2)", mesher: "Mesh type", wall_metal: "Wall metal", wall_sigma: "Wall σ (S/m)", wall_rough_um: "Wall roughness (µm)", pml_mm: "PML thickness (mm)", convergence: "Convergence check", h_air_mm: "Air element size (mm)", voxels_per_cell: "Voxels per cell", eps_solid: "ε solid" };
  Object.entries(names).forEach(([k, n]) => { if (k in s) out[n] = Array.isArray(s[k]) ? s[k].join(" / ") : String(s[k]); });
  return out;
}

function diffTable(sel, data, runColor) {
  const fl = sel.map((r) => flat(data[r.id]));
  const keys = [...new Set(fl.flatMap((x) => Object.keys(x)))].filter((k) => new Set(fl.map((x) => String(x[k] ?? "–"))).size > 1);
  if (!keys.length) return `<div class="hint">No setting differs: the runs were set up the same way.</div>`;
  return `<table class="keytab"><thead><tr><th scope="col">Setting</th>${sel.map((r) => `<th scope="col"><span class="bt-sw" style="background:${runColor(r.id)}"></span>${esc(lbl(r))}</th>`).join("")}</tr></thead><tbody>
    ${keys.map((k) => `<tr><th scope="row">${esc(k)}</th>${fl.map((x) => `<td>${esc(x[k] ?? "–")}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
}

function drawOverlays(host, sel, data, runColor) {
  const box = $("#cmpCharts", host);
  const keys = Object.keys(Q).filter((k) => sel.some((r) => Q[k].of(data[r.id])));
  box.innerHTML = keys.map((k) => `<figure id="cmp-${k}"></figure>`).join("");
  const fs = sel.flatMap((r) => data[r.id].freq_ghz);
  const FX = freqAxis([Math.min(...fs), Math.max(...fs)]);
  keys.forEach((k) => {
    const q = Q[k];
    const series = sel.map((r) => ({ r, y: q.of(data[r.id]) })).filter((x) => x.y).map((x, i) => ({
      x: data[x.r.id].freq_ghz, y: x.y, color: runColor(x.r.id), w: 2, dash: i % 2 ? "6 3" : "none", label: lbl(x.r), jump: !!q.wrap }));
    const ys = series.flatMap((s) => s.y).filter(Number.isFinite);
    const y = q.wrap ? { min: -180, max: 180, step: 90, dec: 0, unit: "°", tipDec: 1 }
      : ["A", "R", "T"].includes(k) ? { min: 0, max: 1, step: 0.2, dec: 1, unit: "", tipDec: 3 }
        : Object.assign(niceAxis(Math.min(...ys), Math.max(...ys), 6), { unit: q.unit, tipDec: 3 });
    chartCard($(`#cmp-${k}`, host), { title: q.label, sub: `${series.length} runs`, x: FX, plotH: 210, y, series, file: `compare_${k}.png` });
  });
}

function interp(fx, y, f) {
  if (f < fx[0] - 1e-9 || f > fx[fx.length - 1] + 1e-9) return NaN;
  let i = 1;
  while (i < fx.length - 1 && fx[i] < f) i++;
  const t = (f - fx[i - 1]) / (fx[i] - fx[i - 1] || 1);
  return y[i - 1] + t * (y[i] - y[i - 1]);
}

function drawDiff(host, sel, data, runColor) {
  const q = Q[st.q], ref = data[st.ref], fr = ref.freq_ghz, yr = q.of(ref);
  const fig = $("#cmpDiff", host);
  if (!yr) { fig.innerHTML = `<div class="hint">The reference run has no ${esc(q.label)}.</div>`; return; }
  const wrap = (v) => (q.wrap ? ((v + 180) % 360 + 360) % 360 - 180 : v);
  const series = sel.filter((r) => r.id !== st.ref && q.of(data[r.id])).map((r) => {
    const d = data[r.id], y = q.of(d);
    return { x: fr, y: fr.map((fv, i) => { const v = interp(d.freq_ghz, y, fv); return Number.isFinite(v) ? wrap(v - yr[i]) : null; }), color: runColor(r.id), w: 2, dash: "none", label: `${lbl(r)} − reference`, marker: true };
  });
  const ys = series.flatMap((s) => s.y).filter(Number.isFinite);
  const m = Math.max(...ys.map(Math.abs), 1e-6) * 1.15;
  series.unshift({ x: fr, y: fr.map(() => 0), color: "#94A3B8", w: 1, dash: "3 3", label: "", tip: false });
  chartCard(fig, { title: `Δ ${q.label}`, sub: `Each run minus ${lbl(sel.find((r) => r.id === st.ref))}`, x: freqAxis(fr), plotH: 230,
    y: Object.assign(niceAxis(-m, m, 6), { unit: q.unit, tipDec: 3 }), series, file: `compare_diff_${st.q}.png` });
}
