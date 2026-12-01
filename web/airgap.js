// ShapeSpro: the air gap of the sample holder (waveguide runs). A printed sample rarely fills the WR-90 opening; the
// clearance at the walls is the largest single error of a real measurement. This section shows what a measurement of
// the run's sample reads with such gaps: the server's exact model (femsolver.nrw.gap_apparent: LSM_y transverse
// resonance for the y gaps, which are in series with E, TE10-weighted for the x gaps), the inverse of the correction
// the Validation section applies to measured ε.

import { C, chartCard, niceAxis, freqAxis } from "./charts.js";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (t) => String(t ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const PRESET = [0.025, 0.05, 0.1, 0.2];                                   // mm per side
const COLS = [C.sky, C.blue, C.violet, C.pink];
const WALLS = ["y walls", "x walls", "both"];
const G = { wall: "y walls", mine: 0.05, key: "", res: null };

// a two-port waveguide run with one non-magnetic ε_eff (a uniform slab, as NRW sees it)
export const hasGapSection = (d) => d.ports !== 1 && !!d.eps1 && !d.mu1 && !!d.settings?.a_mm;

export async function drawGapSection(host, d, runId, ctx) {
  if (!host || !hasGapSection(d)) return;
  const a = d.settings.a_mm, b = d.settings.b_mm, f = d.freq_ghz, run = d.settings.side_gap_mm || [0, 0];
  const pair = (g) => (G.wall === "y walls" ? [0, g] : G.wall === "x walls" ? [g, 0] : [g, g]);
  const gaps = [...PRESET, G.mine].map(pair);
  const key = `${runId}|${G.wall}|${G.mine}`;
  if (G.key !== key) {
    host.innerHTML = `<section class="sec"><div class="sec-h"><h2>Air gap in the sample holder</h2></div><div class="hint">Computing…</div></section>`;
    try {
      G.res = await ctx.post("/api/gapsens", { f_ghz: f, eps: d.eps1, a_mm: a, b_mm: b, run_gap_mm: run, gaps_mm: gaps });
      G.key = key;
    } catch (e) {
      host.innerHTML = `<div class="alert warn"><span>The air-gap model could not run: ${esc(e.message)}</span></div>`;
      return;
    }
  }
  if (!host.isConnected) return;
  const R = G.res, mat = R.material, mid = Math.floor(f.length / 2);
  const pct = (x, ref) => (x == null || ref == null ? "–" : `${x >= ref ? "+" : "−"}${Math.abs(100 * (x / ref - 1)).toFixed(1)} %`);
  const e1 = (z, i) => z.re[i], e2 = (z, i) => (z.im[i] == null ? null : -z.im[i]);
  const ranSides = run.some((v) => v > 0);
  const row = (g, i, own) => `<tr${own ? ' class="va-own"' : ""}><th scope="row">${own ? "Your gap: " : ""}${(Math.max(...g.gap_mm) * 1000).toFixed(0)} µm${G.wall === "both" ? " (x and y)" : ""}</th>
      <td>${e1(g.eps, mid)?.toFixed(3) ?? "–"}</td><td>${pct(e1(g.eps, mid), e1(mat, mid))}</td>
      <td>${e2(g.eps, mid)?.toFixed(3) ?? "–"}</td><td>${pct(e2(g.eps, mid), e2(mat, mid))}</td></tr>`;
  host.innerHTML = `<section class="sec" aria-labelledby="ag-h"><div class="sec-h"><h2 id="ag-h">Air gap in the sample holder</h2>
      <span>What a measurement of this sample reads when it does not fill the ${a} × ${b} mm opening · exact model (LSM transverse resonance)</span></div>
    <div class="bt-tools" style="margin-bottom:8px">
      <div class="chips" role="group" aria-label="Which walls">${WALLS.map((w) => `<button type="button" data-agw="${w}" class="${w === G.wall ? "on" : ""}" aria-pressed="${w === G.wall}">Gap at the ${w === "both" ? "x and y walls" : w}</button>`).join("")}</div>
      <label class="bt-f" style="flex-direction:row;align-items:center;gap:8px"><span class="cap" style="margin:0">Your gap per side</span>
        <span class="field" style="max-width:110px"><input id="agMine" value="${G.mine}" inputmode="decimal" aria-label="Your gap per side in mm"><span class="u">mm</span></span></label></div>
    <div class="bt-scroll"><table class="keytab" style="max-width:820px"><thead><tr><th scope="col">Gap per side</th><th scope="col">ε′ read at ${f[mid].toFixed(2)} GHz</th><th scope="col">Δε′</th><th scope="col">ε″ read</th><th scope="col">Δε″</th></tr></thead><tbody>
      <tr><th scope="row">None (sample ${ranSides ? "corrected for this run's side gaps" : "fills the guide"})</th><td>${e1(mat, mid)?.toFixed(3) ?? "–"}</td><td>–</td><td>${e2(mat, mid)?.toFixed(3) ?? "–"}</td><td>–</td></tr>
      ${R.gaps.slice(0, PRESET.length).map((g, i) => row(g, i, false)).join("")}${row(R.gaps[PRESET.length], PRESET.length, true)}</tbody></table></div>
    <div class="hint">${G.wall === "x walls" ? `Gaps at the x walls (the ${b} mm sides) are parallel to E where the TE₁₀ field is weak: they matter little.` : "Gaps at the y walls (the broad walls, top and bottom) are in series with E: even 25–50 µm lowers ε′ by several % for a high-ε sample, and more as ε grows."}
      To keep this error out of a comparison: measure the clearance (the guide opening minus the sample, halved), then either simulate it (step 3, Side gap at x / y walls) or enter it in the Validation section’s air gaps, which corrects the measured ε with the same model.${ranSides ? ` This run simulated side gaps of ${run[0]} / ${run[1]} mm, so its ε<sub>eff</sub> is the apparent one; the first row is the sample itself.` : ""}</div>
    <div class="charts"><figure id="ag-c1"></figure><figure id="ag-c2"></figure></div>
  </section>`;
  $$("[data-agw]", host).forEach((btn) => btn.onclick = () => { G.wall = btn.dataset.agw; drawGapSection(host, d, runId, ctx); });
  $("#agMine", host).onchange = (e) => {
    const v = parseFloat(String(e.target.value).replace(",", "."));
    const half = G.wall === "x walls" ? a / 2 : b / 2;
    if (!(v > 0 && v < half)) { ctx.toast("warn", "Gap per side", `Give the clearance on each side in mm, above 0 and below ${half.toFixed(2)} (typically 0.02–0.2).`); e.target.value = G.mine; return; }
    G.mine = v; drawGapSection(host, d, runId, ctx);
  };
  const FX = freqAxis(f);
  const series = (pick) => [{ x: f, y: f.map((_, i) => pick(mat, i)), color: C.text, w: 2.4, dash: "none", label: "No gap (sample)" },
    ...R.gaps.slice(0, PRESET.length).map((g, i) => ({ x: f, y: f.map((_, j) => pick(g.eps, j)), color: COLS[i], w: 1.8, dash: "none", label: `${(Math.max(...g.gap_mm) * 1000).toFixed(0)} µm` })),
    { x: f, y: f.map((_, j) => pick(R.gaps[PRESET.length].eps, j)), color: C.amber, w: 2.2, dash: "6 4", label: `Your gap ${(G.mine * 1000).toFixed(0)} µm`, marker: true }];
  const draw = (fig, pick, title, file) => {
    const s = series(pick), ys = s.flatMap((x) => x.y).filter(Number.isFinite);
    chartCard($(fig, host), { title, sub: `Gap at the ${G.wall === "both" ? "x and y walls" : G.wall}, per side · what NRW of the measured S-parameters gives`, x: FX, plotH: 210,
      y: Object.assign(niceAxis(Math.min(...ys) * 0.97, Math.max(...ys) * 1.02, 6), { unit: "", tipDec: 3 }), series: s, file: `${runId}_${file}.png` });
  };
  draw("#ag-c1", e1, "ε′ a measurement reads", "airgap_eps_real");
  draw("#ag-c2", e2, "ε″ a measurement reads", "airgap_eps_imag");
}
