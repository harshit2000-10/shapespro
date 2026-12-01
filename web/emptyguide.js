// ShapeSpro: what ends the guide behind the sample (port 2: the modal wave port, or a PML), and the empty-guide
// test: the guide with no sample, solved with the run's mesh settings, to show how much each termination reflects
// (femsolver.study.empty_guide, POST /api/emptyguide). An ideal guide gives |S11| = 0 (−∞ dB) and S21 = 1.

import { chartCard, niceAxis, freqAxis } from "./charts.js";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (t) => String(t ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const COL = { port: "#2563EB", pml: "#D97706" };
const NAME = { port: "Wave port", pml: "PML" };
const st = { terms: ["port", "pml"], status: null, timer: null, loaded: false };

const seg = (items, cur, attr) => `<div class="seg c${items.length}" role="radiogroup">${items.map(([v, l]) =>
  `<button type="button" role="radio" aria-checked="${v === cur}" class="${v === cur ? "on" : ""}" ${attr}="${v}">${l}</button>`).join("")}</div>`;

// the PML thickness used when pml_mm is 0: a third of the TE10 guide wavelength at the band start (femsolver.study.pml_plan)
export function autoPmlMM(s) {
  const k0 = 2 * Math.PI * s.f_min_ghz * 1e9 / 299792458, kc = Math.PI / (s.a_mm * 1e-3);
  const beta = Math.sqrt(Math.max(k0 * k0 - kc * kc, 1e-12));
  return Math.max(2 * Math.PI / beta / 3 * 1e3, 6 * (s.h_air_mm || 1));
}

export function port2Html(X) {
  const s = X.S.settings, pml = s.port2 === "pml";
  return `<div class="col" style="gap:6px"><span class="lab">Behind the sample (port 2)</span>
    ${seg([["port", "Wave port · exact"], ["pml", "PML · absorbing layer"]], pml ? "pml" : "port", "data-p2")}
    ${pml ? `<div class="grid2"><span class="k">PML thickness</span><div style="display:flex;gap:8px;align-items:center;min-width:0">
        ${seg([["1", "Auto"], ["0", "Set"]], +s.pml_mm > 0 ? "0" : "1", "data-pmlauto")}
        ${+s.pml_mm > 0 ? `<div class="field" style="max-width:110px"><input id="wPml" type="text" inputmode="decimal" value="${esc(s.pml_mm)}" aria-label="PML thickness"><span class="u">mm</span></div>`
          : `<span class="mono" style="white-space:nowrap">${autoPmlMM(s).toFixed(1)} mm</span>`}</div></div>` : ""}
    <span class="hint">${pml
      ? `The guide continues past the port-2 plane into a ${(+s.pml_mm > 0 ? +s.pml_mm : autoPmlMM(s)).toFixed(1)} mm perfectly matched layer (graded loss, closed by metal) that absorbs what the sample transmits. S₂₁ is read where the PML starts, and port 2 is driven from that same plane, so S₁₂ and S₂₂ are solved as with a wave port. It adds unknowns and reflects a little more than the wave port, especially near the TE₁₀ cutoff: use it to cross-check, the wave port for final results.`
      : "Port 2 is a modal wave port: the exact boundary condition of an endless air-filled guide, so nothing reflects back from it (the lowest port modes exactly, the rest absorbed)."}</span></div>
    ${emptyHtml(X)}`;
}

function emptyHtml(X) {
  const s = X.S.settings, t = st.status, run = t?.state === "running", res = t?.result;
  return `<div class="box eg-box"><div class="box-h"><h3 class="cap">Empty-guide test</h3>${run ? `<span class="hint">${Math.round((t.progress || 0) * 100)} %</span>` : ""}</div>
    <span class="hint">The guide with no sample, with this band, mesh, element order and port modes: how much each termination behind the sample reflects. An ideal guide gives |S₁₁| = −∞ dB and S₂₁ = 1; below about −40 dB nothing measurable reflects back.</span>
    <div class="chips" role="group" aria-label="Terminations to test">${[["port", "Wave port"], ["pml", "PML"]].map(([k, l]) =>
      `<button type="button" data-egt="${k}" class="${st.terms.includes(k) ? "on" : ""}" aria-pressed="${st.terms.includes(k)}">${l}</button>`).join("")}</div>
    <div class="bt-tools">${run ? `<button type="button" class="btn btn-sec" id="egStop">Stop</button><span class="hint">${esc(t.message)}</span>`
      : `<button type="button" class="btn btn-pri" id="egGo" ${st.terms.length && !X.running() ? "" : "disabled"}>Run the empty guide</button>
         <span class="hint">${X.running() ? "A study is running." : `${s.f_min_ghz}–${s.f_max_ghz} GHz · ${s.n_freq} points · ${st.terms.length === 2 ? "both" : NAME[st.terms[0]] || "–"}`}</span>`}</div>
    ${t?.state === "failed" ? `<div class="err-line" role="alert">${esc(t.error || "The test failed.")}</div>` : ""}
    ${res && !run ? resultHtml(res) : ""}</div>`;
}

function resultHtml(r) {
  const terms = Object.keys(r.results);
  return `<div class="col" style="gap:8px">${terms.map((k) => {
      const x = r.results[k], e21 = Math.max(...x.S21_err_dB.map(Math.abs)), ph = Math.max(...x.S21_phase_deg.map(Math.abs));
      return `<div class="col" style="gap:2px"><span style="font-size:12.5px;font-weight:600"><span class="bt-sw" style="background:${COL[k]}"></span>${NAME[k]}${x.pml_mm ? ` (${x.pml_mm.toFixed(1)} mm)` : ""}:
          worst |S₁₁| <span class="${x.worst_S11_dB > -40 ? "warn-t" : ""}">${x.worst_S11_dB.toFixed(1)} dB</span></span>
        <span class="hint">|S₂₁| within ${e21.toFixed(4)} dB and ${ph.toFixed(2)}° of 1 · ${Math.round(x.unknowns / 1000)}k unknowns · ${x.seconds.toFixed(0)} s</span></div>`;
    }).join("")}</div>
    <span class="hint">${r.a_mm} × ${r.b_mm} mm guide · two ${r.gap_mm.toFixed(1)} mm air lines · ${r.h_mm.toFixed(2)} mm air elements · order ${r.order} · ${r.port_modes} port modes · S de-embedded to the middle.</span>
    <div class="charts" style="grid-template-columns:1fr"><figure id="eg-s11"></figure><figure id="eg-s21"></figure></div>`;
}

function draw(host, r) {
  const f = r.freq_ghz, FX = freqAxis(f), terms = Object.keys(r.results);
  const s11 = terms.map((k) => ({ x: f, y: r.results[k].S11_dB, color: COL[k], w: 2.2, dash: "none", label: `${NAME[k]} |S₁₁|`, marker: true }));
  const lo = Math.min(...s11.flatMap((x) => x.y)), hi = Math.max(...s11.flatMap((x) => x.y));
  const y = Object.assign(niceAxis(Math.max(lo, -140), Math.max(hi, -30), 6), { unit: " dB", tipDec: 1 });
  chartCard($("#eg-s11", host), { title: "Reflection of the empty guide", sub: "|S₁₁| in dB · lower is better · shaded: below −40 dB", x: FX, plotH: 200, y,
    band: { lo: y.min, hi: -40, label: "below −40 dB" }, series: s11, file: "empty_guide_S11.png" });
  const e21 = terms.map((k) => ({ x: f, y: r.results[k].S21_err_dB, color: COL[k], w: 2.2, dash: "none", label: `${NAME[k]} |S₂₁| (dB)` }));
  const ph = terms.map((k) => ({ x: f, y: r.results[k].S21_phase_deg, color: COL[k], w: 1.6, dash: "6 4", label: `${NAME[k]} ∠S₂₁ (°, right)`, axis: 2 }));
  const m = Math.max(1e-4, ...e21.flatMap((x) => x.y.map(Math.abs))) * 1.2, mp = Math.max(0.01, ...ph.flatMap((x) => x.y.map(Math.abs))) * 1.2;
  chartCard($("#eg-s21", host), { title: "Transmission error", sub: "|S₂₁| in dB (ideal 0) solid · ∠S₂₁ in degrees (ideal 0) dashed, right axis", x: FX, plotH: 200,
    y: Object.assign(niceAxis(-m, m, 4), { unit: " dB", tipDec: 4 }), y2: Object.assign(niceAxis(-mp, mp, 4), { unit: "°" }), series: [...e21, ...ph], file: "empty_guide_S21.png" });
}

async function poll(X) {
  clearTimeout(st.timer);
  try { st.status = await X.api("/api/emptyguide"); } catch { return; }
  if (X.S.step === 3) X.renderDetails();
  if (st.status.state === "running") st.timer = setTimeout(() => poll(X), 1000);
  else if (st.status.state === "done" && st.status.result) {
    const w = Object.entries(st.status.result.results).map(([k, x]) => `${NAME[k]} ${x.worst_S11_dB.toFixed(1)} dB`).join(", ");
    X.log("OK", `Empty-guide test finished: worst |S11| ${w}`);
  }
}

export function bindPort2(host, X) {
  const s = X.S.settings;
  if (!st.loaded) { st.loaded = true; poll(X); }                 // a test started before a reload, or its last result
  $$("[data-p2]", host).forEach((b) => b.onclick = () => { s.port2 = b.dataset.p2; X.settingsChanged(); });
  $$("[data-pmlauto]", host).forEach((b) => b.onclick = () => { s.pml_mm = b.dataset.pmlauto === "1" ? 0 : +autoPmlMM(s).toFixed(1); X.settingsChanged(); });
  const inp = $("#wPml", host);
  if (inp) inp.onchange = () => { const v = parseFloat(String(inp.value).replace(",", ".")); s.pml_mm = isFinite(v) && v > 0 ? Math.min(v, 500) : 0; X.settingsChanged(); };
  $$("[data-egt]", host).forEach((b) => b.onclick = () => {
    const k = b.dataset.egt;
    st.terms = st.terms.includes(k) ? st.terms.filter((x) => x !== k) : ["port", "pml"].filter((x) => x === k || st.terms.includes(x));
    X.renderDetails();
  });
  const go = $("#egGo", host);
  if (go) go.onclick = async () => {
    try { st.status = await X.post("/api/emptyguide", { settings: s, terminations: st.terms }); }
    catch (e) { return X.toast("warn", "Could not start the empty-guide test", e.message); }
    X.log("INFO", `Empty-guide test started: ${st.terms.map((k) => NAME[k]).join(" and ")} behind, ${s.f_min_ghz}–${s.f_max_ghz} GHz`);
    poll(X);
  };
  const stop = $("#egStop", host);
  if (stop) stop.onclick = async () => { try { st.status = await X.post("/api/emptyguide/cancel", {}); } catch { /* the next poll shows it */ } };
  if (st.status?.result && st.status.state !== "running" && $("#eg-s11", host)) draw(host, st.status.result);
}
