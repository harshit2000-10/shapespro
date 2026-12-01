// ShapeSpro: join saved waveguide runs that cover different frequency ranges into one result. A long sweep can be
// split into shorter runs (one after another, or on different days) and stitched back here: one set of charts over
// the whole span, a check of how well neighbouring runs meet at each join, one CSV and one Touchstone file.
//
// Splitting saves time per run and keeps a crash from losing the whole sweep. It does not lower the peak memory:
// the mesh is sized at each run's highest frequency, so the run with the top range needs the same mesh as one run
// over the whole span (study.py, lambda at f_max).

import { chartCard, niceAxis, freqAxis, downloadCSV } from "./charts.js";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (t) => String(t ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const MAX = 12;
const EPS = 1e-6;                                         // GHz: frequencies closer than 1 kHz are the same point
const TOL_DB = 0.5, TOL_DEG = 5, TOL_EPS = 3;         // a join is flagged above these differences (dB, degrees, % of ε′)
const dB = (re, im) => 20 * Math.log10(Math.max(Math.hypot(re, im), 1e-12));
const deg = (re, im) => Math.atan2(im, re) * 180 / Math.PI;
const wrap = (v) => ((v + 180) % 360 + 360) % 360 - 180;
const fq = (v) => +(+v).toPrecision(10);                 // 10.399999999999999 → 10.4
const when = (r) => r.created.replace("T", " ").slice(0, 16);

const st = { overlap: "middle", filter: "" };

// linear interpolation of y(f) at x (x inside f; f ascending)
function at(f, y, x) {
  let i = 1;
  while (i < f.length - 1 && f[i] < x) i++;
  const t = (x - f[i - 1]) / (f[i] - f[i - 1] || 1);
  return y[i - 1] + t * (y[i] - y[i - 1]);
}

// what must match for the runs to be one measurement, and what only should (a warning)
const SAME = [
  ["ports", "Ports", (d) => d.ports ?? d.settings?.ports ?? 2, true],
  ["guide", "Waveguide (a × b mm)", (d) => `${d.settings?.a_mm} × ${d.settings?.b_mm}`, false],
  ["shape", "Sample", (d) => d.shape, false],
  ["mat", "Materials", (d) => d.materials_text || "", false],
  ["thick", "Thickness (mm)", (d) => (d.thickness_mm != null ? d.thickness_mm.toFixed(4) : ""), false],
  ["place", "Placement", (d) => d.settings?.placement ?? "", false],
  ["walls", "Wall metal", (d) => (d.settings?.wall_metal || "pec") === "custom" ? `${d.settings.wall_sigma} S/m` : d.settings?.wall_metal || "pec", false],
  ["mesh", "Mesh type · density · order", (d) => `${d.settings?.mesher || "gmsh"} · ${d.settings?.elements_per_cell ?? ""} · ${d.settings?.order ?? ""}`, false],
];

// The runs in frequency order, the part of each that is kept, and the joins. Returns {err} or
// {parts: [{r, d, i0, i1}], joins: [{a, b, kind, f, ...differences}], warns: []}.
export function joinPlan(runs, data, overlap = "middle") {
  const P = runs.map((r) => ({ r, d: data[r.id] })).filter((p) => p.d?.freq_ghz?.length)
    .sort((x, y) => x.d.freq_ghz[0] - y.d.freq_ghz[0] || x.d.freq_ghz.at(-1) - y.d.freq_ghz.at(-1));
  if (P.length < 2) return { err: "Tick at least two runs." };
  const warns = [];
  for (const [, name, of, hard] of SAME) {
    const vals = new Set(P.map((p) => String(of(p.d))));
    if (vals.size < 2) continue;
    if (hard) return { err: `${name} differ between the runs (${[...vals].join(", ")}): they cannot be joined.` };
    warns.push(`${name} differ between the runs (${[...vals].join(" / ")}).${name.startsWith("Waveguide") ? " The S-parameters of each part are in its own guide." : ""}`);
  }
  // the frequency where each run hands over to the next
  const cuts = [];
  for (let k = 0; k + 1 < P.length; k++) {
    const fa = P[k].d.freq_ghz, fb = P[k + 1].d.freq_ghz, hiA = fa.at(-1), loB = fb[0];
    if (fb.at(-1) <= hiA + EPS) return { err: `${P[k + 1].r.label} (${fq(loB)}–${fq(fb.at(-1))} GHz) lies inside ${P[k].r.label} (${fq(fa[0])}–${fq(hiA)} GHz): untick one of them.` };
    const kind = loB > hiA + EPS ? "gap" : loB < hiA - EPS ? "overlap" : "edge";
    const cut = kind !== "overlap" ? hiA : overlap === "lower" ? hiA : overlap === "upper" ? loB - 2 * EPS : (loB + hiA) / 2;
    cuts.push({ kind, cut, hiA, loB });
  }
  // the index range of each run that is kept: above the previous cut, up to and including its own cut
  const parts = P.map((p, k) => {
    const f = p.d.freq_ghz, lo = k ? cuts[k - 1].cut : -Infinity, hi = k < cuts.length ? cuts[k].cut : Infinity;
    let i0 = 0, i1 = f.length;
    while (i0 < f.length && f[i0] <= lo + EPS) i0++;
    while (i1 > i0 && f[i1 - 1] > hi + EPS) i1--;
    return { ...p, i0, i1 };
  });
  const empty = parts.find((p) => p.i1 <= p.i0);
  if (empty) return { err: `Nothing is left of ${empty.r.label} once the overlaps are cut: untick it, or choose another overlap rule.` };
  // how well the neighbours meet: both runs at the same frequency (an overlap or a shared edge), else the two ends
  const joins = cuts.map((c, k) => {
    const A = P[k].d, B = P[k + 1].d, fa = A.freq_ghz, fb = B.freq_ghz;
    const fm = c.kind === "gap" ? null : c.kind === "edge" ? c.hiA : Math.min(Math.max(c.cut, c.loB), c.hiA);
    const val = (d, f, x, end) => {
      const g = (o) => (x == null ? o[end] : at(f, o, x));
      const out = { s11: [g(d.S11.re), g(d.S11.im)] };
      if (d.S21 && d.ports !== 1) out.s21 = [g(d.S21.re), g(d.S21.im)];
      if (d.eps1) out.eps = g(d.eps1.re);
      return out;
    };
    const a = val(A, fa, fm, fa.length - 1), b = val(B, fb, fm, 0);
    const j = { a: P[k].r, b: P[k + 1].r, kind: c.kind, f: fm, fa: fa.at(-1), fb: fb[0],
      d11: dB(...b.s11) - dB(...a.s11), p11: wrap(deg(...b.s11) - deg(...a.s11)) };
    if (a.s21 && b.s21) { j.d21 = dB(...b.s21) - dB(...a.s21); j.p21 = wrap(deg(...b.s21) - deg(...a.s21)); }
    if (a.eps != null && b.eps != null) { j.eps = [a.eps, b.eps]; j.deps = 100 * (b.eps - a.eps) / a.eps; }
    j.bad = Math.abs(j.d11) > TOL_DB || Math.abs(j.p11) > TOL_DEG || Math.abs(j.d21 ?? 0) > TOL_DB || Math.abs(j.p21 ?? 0) > TOL_DEG || Math.abs(j.deps ?? 0) > TOL_EPS;
    return j;
  });
  joins.filter((j) => j.kind === "gap").forEach((j) => warns.push(`No data between ${fq(j.fa)} and ${fq(j.fb)} GHz (between ${j.a.label} and ${j.b.label}): the joined curve jumps across it.`));
  return { parts, joins, warns };
}

// the kept points of every part, as one result
export function joined(plan) {
  const out = { f: [], src: [], S11: [], S21: [], S12: [], S22: [], R: [], T: [], A: [], eps: [], se: [] };
  const one = plan.parts[0].d.ports === 1;
  plan.parts.forEach(({ r, d, i0, i1 }) => {
    for (let i = i0; i < i1; i++) {
      const c = (o) => (o ? [o.re[i], o.im[i]] : null);
      out.f.push(d.freq_ghz[i]); out.src.push(r);
      out.S11.push(c(d.S11));
      out.S21.push(one ? null : c(d.S21)); out.S12.push(one ? null : c(d.S12 || d.S21)); out.S22.push(one ? null : c(d.S22 || d.S11));
      out.R.push(d.R?.[i] ?? null); out.T.push(one ? null : d.T?.[i] ?? null); out.A.push(d.A?.[i] ?? null);
      out.eps.push(d.eps1 ? [d.eps1.re[i], -d.eps1.im[i]] : null);
      out.se.push(one ? null : d.SE_T_dB?.[i] ?? null);
    }
  });
  out.one = one;
  return out;
}

export async function renderJoin(host, ctx) {
  const { S, getRun, runColor } = ctx;
  const all = S.runs.filter((r) => r.summary?.kind !== "floquet");
  S.join = (S.join || []).filter((id) => all.some((r) => r.id === id)).slice(0, MAX);
  host.innerHTML = `<div class="hint" style="padding:30px">Loading the runs…</div>`;
  const data = {}, lost = [];
  await Promise.all(S.join.map(async (id) => { try { data[id] = await getRun(id); } catch { lost.push(id); } }));
  if (!host.isConnected) return;
  if (lost.length) S.join = S.join.filter((id) => !lost.includes(id));
  const sel = S.join.map((id) => all.find((r) => r.id === id));
  const plan = sel.length >= 2 ? joinPlan(sel, data, st.overlap) : { err: "Tick at least two runs." };
  const f = (r) => !st.filter || `${r.label} ${r.id} ${(r.tags || []).join(" ")} ${r.note || ""}`.toLowerCase().includes(st.filter.toLowerCase());
  const range = (r) => (r.settings ? `${r.settings.f_min_ghz}–${r.settings.f_max_ghz} GHz` : "");
  const J = plan.err ? null : joined(plan);

  host.innerHTML = `
    <div class="res-head"><div style="min-width:0"><div class="eyebrow">Results · join runs</div>
      <div class="res-title"><h1>Join runs</h1></div>
      <div class="res-meta">Tick runs of the same sample that cover different frequency ranges (for example 8.2–10.3 GHz and 10.3–12.4 GHz): they are stitched into one curve over the whole span, with a check of how well they meet at each join, one CSV and one Touchstone file.</div></div>
      <div class="exports"><button type="button" class="btn btn-sec" id="joinBack">← Back to one run</button></div></div>
    <section class="sec" aria-labelledby="jn-h1"><div class="sec-h"><h2 id="jn-h1">Runs</h2><span>${S.join.length} of ${MAX} selected · joined in frequency order</span></div>
      <div class="bt-tools" style="margin-bottom:6px"><span class="field" style="max-width:320px"><input id="joinFind" placeholder="Filter by name, tag or note" value="${esc(st.filter)}" aria-label="Filter runs"></span>
        ${S.join.length ? `<button type="button" class="btn btn-sec" id="joinClear">Clear selection</button>` : ""}</div>
      <div class="cmp-pick">${all.filter((r) => f(r) || S.join.includes(r.id)).map((r) => {
        const on = S.join.includes(r.id);
        return `<label class="cmp-row ${on ? "on" : ""}"><input type="checkbox" data-join="${esc(r.id)}" ${on ? "checked" : ""} ${!on && S.join.length >= MAX ? "disabled" : ""}>
          <span class="sw" style="background:${runColor(r.id)}"></span><span class="cmp-n">${esc(r.label)} <span class="hint">${when(r)}</span>${(r.tags || []).map((t) => ` <span class="tag">${esc(t)}</span>`).join("")}</span>
          <span class="hint"><b>${range(r)}</b> · ${r.settings?.ports === 1 ? "one-port" : "two-port"}</span></label>`;
      }).join("")}</div>
      <div class="bt-tools" style="margin-top:8px"><span class="lab">Where two runs overlap, use</span>
        <div class="chips" role="group" aria-label="Where two runs overlap">${[["middle", "each up to the middle"], ["lower", "the lower run"], ["upper", "the upper run"]].map(([k, l]) =>
          `<button type="button" data-jov="${k}" class="${st.overlap === k ? "on" : ""}" aria-pressed="${st.overlap === k}">${l}</button>`).join("")}</div></div>
      <div class="hint" style="margin-top:6px">Splitting a sweep makes each run shorter and keeps a crash from losing the whole sweep, but it does not lower the peak memory: the mesh is sized at each run's highest frequency, so the top range needs as much memory as one run over the whole span.</div>
    </section>
    ${plan.err ? `<div class="empty-box">${esc(plan.err)}</div>` : `
    ${plan.warns.map((w) => `<div class="alert warn"><span>${esc(w)}</span></div>`).join("")}
    <section class="sec" aria-labelledby="jn-h2"><div class="sec-h"><h2 id="jn-h2">Joined result</h2><span>${J.f.length} frequencies · ${fq(J.f[0])}–${fq(J.f.at(-1))} GHz · ${plan.parts.length} runs</span></div>
      <div class="bt-scroll"><table class="keytab"><thead><tr><th scope="col">#</th><th scope="col">Run</th><th scope="col">Its range (GHz)</th><th scope="col">Used (GHz)</th><th scope="col">Points used</th><th scope="col">Unknowns · time</th></tr></thead><tbody>
        ${plan.parts.map((p, k) => `<tr><th scope="row"><span class="bt-sw" style="background:${runColor(p.r.id)}"></span>${k + 1}</th><td>${esc(p.r.label)} <span class="hint">${when(p.r)}</span></td>
          <td>${fq(p.d.freq_ghz[0])}–${fq(p.d.freq_ghz.at(-1))}</td><td>${fq(p.d.freq_ghz[p.i0])}–${fq(p.d.freq_ghz[p.i1 - 1])}</td><td>${p.i1 - p.i0} of ${p.d.freq_ghz.length}</td>
          <td>${p.d.unknowns ? Math.round(p.d.unknowns / 1000) + "k" : "–"} · ${p.d.elapsed_s == null ? "–" : p.d.elapsed_s < 90 ? Math.round(p.d.elapsed_s) + " s" : (p.d.elapsed_s / 60).toFixed(1) + " min"}</td></tr>`).join("")}</tbody></table></div>
      <div class="bt-tools" style="margin-top:8px"><button type="button" class="btn btn-pri" id="joinCsv">Save joined CSV</button>
        <button type="button" class="btn btn-sec" id="joinTs">Save joined Touchstone (.${J.one ? "s1p" : "s2p"})</button></div></section>
    <section class="sec" aria-labelledby="jn-h3"><div class="sec-h"><h2 id="jn-h3">How well the runs meet</h2><span>Upper run − lower run at the join · flagged above ${TOL_DB} dB, ${TOL_DEG}° or ${TOL_EPS} % of ε′</span></div>
      <div class="bt-scroll"><table class="keytab"><thead><tr><th scope="col">Join</th><th scope="col">Where</th><th scope="col">Δ|S₁₁|</th><th scope="col">Δ∠S₁₁</th>${J.one ? "" : `<th scope="col">Δ|S₂₁|</th><th scope="col">Δ∠S₂₁</th>`}<th scope="col">ε′ below → above</th><th scope="col"></th></tr></thead><tbody>
        ${plan.joins.map((j, k) => `<tr><th scope="row">${k + 1} → ${k + 2}</th>
          <td>${j.kind === "gap" ? `ends across a gap ${fq(j.fa)}–${fq(j.fb)} GHz` : `${j.f.toFixed(3)} GHz${j.kind === "overlap" ? " (overlap)" : ""}`}</td>
          <td>${num(j.d11, 3)} dB</td><td>${num(j.p11, 2)}°</td>${J.one ? "" : `<td>${j.d21 == null ? "–" : num(j.d21, 3) + " dB"}</td><td>${j.p21 == null ? "–" : num(j.p21, 2) + "°"}</td>`}
          <td>${j.eps ? `${j.eps[0].toFixed(3)} → ${j.eps[1].toFixed(3)} (${num(j.deps, 1)} %)` : "–"}</td>
          <td>${j.bad ? `<span class="warn-t">check</span>` : `<span class="hint">ok</span>`}</td></tr>`).join("")}</tbody></table></div>
      <div class="hint" style="margin-top:6px">${plan.joins.some((j) => j.bad)
        ? "A step at a join usually means the runs differ in more than their range (mesh, settings, sample), or a mesh too coarse for the upper run. Runs with the same settings meet within a few hundredths of a dB."
        : "The runs meet smoothly: the joined curve can be used as one sweep."}</div></section>
    <section class="sec" aria-labelledby="jn-h4"><div class="sec-h"><h2 id="jn-h4">Joined charts</h2><span>One colour per run · dotted lines mark the joins · CSV on every chart</span></div>
      <div class="charts" id="joinCharts"></div></section>`}`;

  $("#joinBack", host).onclick = () => { S.joinOn = false; ctx.rerender(); };
  if ($("#joinClear", host)) $("#joinClear", host).onclick = () => { S.join = []; renderJoin(host, ctx); };
  $("#joinFind", host).oninput = (e) => {
    st.filter = e.target.value;
    $$(".cmp-row", host).forEach((row) => {
      const r = all.find((x) => x.id === $("input", row).dataset.join);
      row.hidden = !(f(r) || S.join.includes(r.id));
    });
  };
  $$("[data-join]", host).forEach((c) => c.onchange = () => {
    const id = c.dataset.join;
    S.join = c.checked ? [...S.join, id].slice(0, MAX) : S.join.filter((x) => x !== id);
    renderJoin(host, ctx);
  });
  $$("[data-jov]", host).forEach((b) => b.onclick = () => { st.overlap = b.dataset.jov; renderJoin(host, ctx); });
  if (plan.err) return;
  const slug = slugOf(plan);
  $("#joinCsv", host).onclick = () => downloadCSV(`${slug}_joined.csv`, csvLines(plan, J));
  $("#joinTs", host).onclick = () => downloadText(`${slug}_joined.${J.one ? "s1p" : "s2p"}`, touchstone(plan, J));
  drawCharts(host, plan, runColor, slug);
}

const num = (v, d) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(d);
const slugOf = (plan) => {
  const f = plan.parts.map((p) => p.d.freq_ghz);
  return `${plan.parts[0].r.label}_${f[0][0]}-${f.at(-1).at(-1)}GHz`.replace(/[^A-Za-z0-9_.-]+/g, "_").slice(0, 60);
};

function drawCharts(host, plan, runColor, slug) {
  const box = $("#joinCharts", host), one = plan.parts[0].d.ports === 1;
  const fAll = plan.parts.flatMap((p) => p.d.freq_ghz.slice(p.i0, p.i1)), FX = freqAxis([Math.min(...fAll), Math.max(...fAll)]);
  // each run over the part of it that is kept, in its colour; the joins as dotted verticals
  const per = (fn, label, dash, extra = {}) => {
    const s = plan.parts.map((p, k) => {
      const y = fn(p.d);
      return y ? { k, x: p.d.freq_ghz.slice(p.i0, p.i1), y: y.slice(p.i0, p.i1), color: runColor(p.r.id), w: 2.2, dash: dash || "none", label: `${label} · run ${k + 1}`, ...extra } : null;
    }).filter(Boolean);
    // across each join (not a gap), a short unlabelled line from the last point kept of one run to the first of the
    // next, so the joined curve is continuous; left out of the legend and the chart's CSV
    const links = s.slice(1).filter((b, i) => b.k === s[i].k + 1 && plan.joins[s[i].k].kind !== "gap").map((b) => {
      const a = s.find((x) => x.k === b.k - 1);
      return { x: [a.x.at(-1), b.x[0]], y: [a.y.at(-1), b.y[0]], color: b.color, w: 2.2, dash: dash || "none", label: "", tip: false, axis: extra.axis, jump: extra.jump };
    });
    return [...s, ...links];
  };
  const cuts = plan.joins.map((j) => (j.f ?? (j.fa + j.fb) / 2));
  const marks = (lo, hi, axis) => cuts.map((c) => ({ x: [c, c], y: [lo, hi], color: "#94A3B8", w: 1, dash: "2 3", label: "", tip: false, axis }));
  const charts = [];
  const S11 = (d) => d.S11.re.map((v, i) => dB(v, d.S11.im[i])), S21 = (d) => (one || !d.S21 ? null : d.S21.re.map((v, i) => dB(v, d.S21.im[i])));
  charts.push(["sparams", () => {
    const s = [...per(S11, "|S₁₁|"), ...per(S21, "|S₂₁|", "6 4")], ys = s.flatMap((x) => x.y).filter(Number.isFinite);
    const y = Object.assign(niceAxis(Math.min(...ys), Math.max(0, ...ys), 6), { unit: " dB", tipDec: 2 });
    return { title: "S-parameters, joined", sub: "|S₁₁| solid · |S₂₁| dashed · dB · one colour per run", y, series: [...marks(y.min, y.max), ...s] };
  }]);
  charts.push(["phase", () => {
    const s = [...per((d) => d.S11.re.map((v, i) => deg(v, d.S11.im[i])), "∠S₁₁", "none", { jump: true }),
      ...(one ? [] : per((d) => (d.S21 ? d.S21.re.map((v, i) => deg(v, d.S21.im[i])) : null), "∠S₂₁", "6 4", { jump: true }))];
    return { title: "Phase, joined", sub: "∠S₁₁ solid · ∠S₂₁ dashed · degrees, wrapped to ±180°", y: { min: -180, max: 180, step: 90, dec: 0, unit: "°", tipDec: 1 }, series: [...marks(-180, 180), ...s] };
  }]);
  charts.push(["power", () => ({ title: "Power balance, joined", sub: one ? "R solid · A dotted" : "R solid · T dashed · A dotted", y: { min: 0, max: 1, step: 0.2, dec: 1, unit: "", tipDec: 3 },
    series: [...marks(0, 1), ...per((d) => d.R, "R"), ...(one ? [] : per((d) => d.T, "T", "6 4")), ...per((d) => d.A, "A", "2 3")] })]);
  if (plan.parts.some((p) => p.d.eps1)) charts.push(["eps", () => {
    const er = per((d) => d.eps1?.re, "ε′", "none", { marker: true }), ei = per((d) => d.eps1?.im.map((v) => -v), "ε″", "6 4", { axis: 2 });
    const a = er.flatMap((s) => s.y), c = ei.flatMap((s) => s.y);
    const y = Object.assign(niceAxis(Math.min(...a) * 0.95, Math.max(...a) * 1.05, 6), { unit: "", tipDec: 3 });
    return { title: "Effective permittivity, joined", sub: "ε′ left · ε″ right · should be continuous at the joins", y, y2: niceAxis(0, Math.max(...c, 0.01) * 1.2, 6, { zeroMin: true }),
      series: [...marks(y.min, y.max), ...er, ...ei] };
  }]);
  if (!one && plan.parts.some((p) => p.d.SE_T_dB)) charts.push(["se", () => {
    const s = per((d) => d.SE_T_dB, "SE total"), v = s.flatMap((x) => x.y);
    const y = Object.assign(niceAxis(0, Math.max(...v) * 1.1, 6, { zeroMin: true }), { unit: " dB", tipDec: 2 });
    return { title: "Shielding effectiveness, joined", sub: "SE total = −20 log|S₂₁| · dB", y, series: [...marks(y.min, y.max), ...s] };
  }]);
  box.innerHTML = charts.map(([k]) => `<figure id="jn-${k}"></figure>`).join("");
  charts.forEach(([k, make]) => chartCard($(`#jn-${k}`, host), { x: FX, plotH: 230, file: `${slug}_joined_${k}.png`, ...make() }));
}

export function csvLines(plan, J) {
  const head = [`# ShapeSpro joined runs: ${fq(J.f[0])}-${fq(J.f.at(-1))} GHz from ${plan.parts.length} runs (overlaps: ${st.overlap})`,
    ...plan.parts.map((p, k) => `# run ${k + 1}: ${p.r.label} (${p.r.id}), ${fq(p.d.freq_ghz[0])}-${fq(p.d.freq_ghz.at(-1))} GHz, used ${fq(p.d.freq_ghz[p.i0])}-${fq(p.d.freq_ghz[p.i1 - 1])} GHz`),
    "# reference planes at the sample faces; S-parameters in each run's own waveguide (TE10)"];
  const cols = ["f (GHz)", "S11 re", "S11 im", "|S11| (dB)", "phase S11 (deg)"];
  if (!J.one) cols.push("S21 re", "S21 im", "|S21| (dB)", "phase S21 (deg)", "S12 re", "S12 im", "S22 re", "S22 im");
  cols.push("R");
  if (!J.one) cols.push("T");
  cols.push("A", "eps'", "eps''");
  if (!J.one) cols.push("SE total (dB)");
  cols.push("run");
  const lines = [...head, cols.join(",")];
  J.f.forEach((f, i) => {
    const s11 = J.S11[i], row = [fq(f), s11[0], s11[1], dB(...s11).toFixed(4), deg(...s11).toFixed(3)];
    if (!J.one) {
      const s21 = J.S21[i];
      row.push(s21[0], s21[1], dB(...s21).toFixed(4), deg(...s21).toFixed(3), J.S12[i][0], J.S12[i][1], J.S22[i][0], J.S22[i][1]);
    }
    row.push(J.R[i] ?? "");
    if (!J.one) row.push(J.T[i] ?? "");
    row.push(J.A[i] ?? "", J.eps[i] ? J.eps[i][0] : "", J.eps[i] ? J.eps[i][1] : "");
    if (!J.one) row.push(J.se[i] ?? "");
    row.push(`"${J.src[i].id}"`);
    lines.push(row.join(","));
  });
  return lines;
}

// Touchstone 1.1, real/imaginary, 50 Ω reference as in the runs' own files (the ports are normalised waveguide ports)
export function touchstone(plan, J) {
  const ex = (v, d) => v.toExponential(d).replace(/e([+-])(\d)$/, "e$10$2");     // e+9 → e+09, as in the runs' files
  const e = (v) => (v >= 0 ? "+" : "") + ex(v, 9);
  const lines = [`! ShapeSpro: ${plan.parts.length} runs joined into ${fq(J.f[0])}-${fq(J.f.at(-1))} GHz (overlaps: ${st.overlap})`,
    ...plan.parts.map((p, k) => `! run ${k + 1}: ${p.r.label} (${p.r.id}), used ${fq(p.d.freq_ghz[p.i0])}-${fq(p.d.freq_ghz[p.i1 - 1])} GHz`),
    "! reference planes at the sample faces", "# HZ S RI R 50"];
  J.f.forEach((f, i) => {
    const v = J.one ? [J.S11[i]] : [J.S11[i], J.S21[i], J.S12[i], J.S22[i]];
    lines.push([ex(f * 1e9, 6), ...v.flatMap(([re, im]) => [e(re), e(im)])].join(" "));
  });
  return lines.join("\r\n") + "\r\n";
}

function downloadText(name, text) {
  const url = URL.createObjectURL(new Blob([text], { type: "text/plain" }));
  const a = Object.assign(document.createElement("a"), { href: url, download: name });
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}
