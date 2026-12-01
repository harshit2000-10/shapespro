// ShapeSpro chart card: a small SVG line-chart component (design: "ChartCard").
//
//   chartCard(figureEl, {
//     title, sub, plotH,
//     x: { min, max, ticks: [...], label, unit: "GHz" | "°", tickLabels: [...] (optional), head: (x) => text (optional) },
//     y: { min, max, step, dec, unit, tipDec },  y2: { ... } (optional, right axis),
//     band: { lo, hi, label } (optional, shaded range on the left axis),
//     areas: [{ x, lo: [...], hi: [...], color, label, axis }] (optional, shaded between two curves),
//     chips: { labels, cur, onPick } (optional),
//     series: [{ x: [...], y: [...], color, w, dash, label, axis: 1|2, marker, tip, jump }],
//     file: "name.png",
//   })

export const C = {
  teal: "#0D9488", blue: "#2563EB", violet: "#7C3AED", amber: "#D97706", amber2: "#B45309",
  grey: "#64748B", green: "#059669", sky: "#60A5FA", pink: "#DB2777", greenFill: "rgba(5,150,105,0.10)",
  grid: "#E9EEF5", muted: "#4A5A78", text: "#0F1A2E", legend: "#334155", y2: "#6D28D9",
};
const MINUS = "−";
export const fmtNum = (v, d) => {
  const s = Math.abs(v).toFixed(d);
  return (v < 0 && Number(s) !== 0 ? MINUS : "") + s;
};

// "nice" axis: round min/max to a step from {1, 2, 2.5, 5} x 10^k
export function niceAxis(lo, hi, n = 5, opts = {}) {
  if (!isFinite(lo) || !isFinite(hi)) { lo = 0; hi = 1; }
  if (hi - lo < 1e-9) { const p = Math.abs(hi) * 0.1 || 1; lo -= p; hi += p; }
  const raw = (hi - lo) / n;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) || 10 * mag;
  let min = Math.floor(lo / step + 1e-9) * step, max = Math.ceil(hi / step - 1e-9) * step;
  if (opts.zeroMin) min = Math.min(0, min);
  if (opts.zeroMax) max = Math.max(0, max);
  const dec = Math.max(0, -Math.floor(Math.log10(step) + 1e-9) + (step / mag === 2.5 ? 1 : 0));
  return { min, max, step, dec };
}

export function freqAxis(f) {
  const min = f[0], max = f[f.length - 1], span = max - min;
  const st = span > 8 ? 2 : span >= 2.5 ? 1 : 0.5;
  const ticks = [];
  for (let v = Math.ceil(min / st) * st; v <= max + 1e-9; v += st) ticks.push(+v.toFixed(3));
  return { min, max, ticks, label: "Frequency (GHz)", unit: "GHz", dec: st < 1 ? 1 : 0 };
}

export function angleAxis(maxDeg) {
  const st = maxDeg > 45 ? 20 : 10;
  const ticks = [];
  for (let v = -Math.floor(maxDeg / st) * st; v <= maxDeg + 1e-9; v += st) ticks.push(v);
  return { min: -maxDeg, max: maxDeg, ticks, label: "Incidence angle θ (°)", unit: "°", dec: 0 };
}

const interp = (xs, ys, x) => {
  if (x <= xs[0]) return ys[0];
  if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
  let i = 1;
  while (xs[i] < x) i++;
  const t = (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
  return ys[i - 1] + t * (ys[i] - ys[i - 1]);
};

function ticksOf(ax) {
  const n = Math.round((ax.max - ax.min) / ax.step), out = [];
  for (let i = 0; i <= n; i++) {
    const v = ax.min + i * ax.step;
    out.push({ v, pct: ((ax.max - v) / (ax.max - ax.min)) * 100, label: fmtNum(v, ax.dec) });
  }
  return out;
}

function geometry(spec) {
  const { x, y, y2 } = spec;
  const X = (v) => ((v - x.min) / (x.max - x.min)) * 1000;
  const Y = (v, ax) => 400 - ((Math.min(Math.max(v, ax.min), ax.max) - ax.min) / (ax.max - ax.min)) * 400;
  const path = (s) => {
    const ax = s.axis === 2 ? y2 : y;
    let d = "", prev = null;
    s.x.forEach((xv, i) => {
      const v = s.y[i];
      if (v === null || v === undefined || !isFinite(v)) { prev = null; return; }
      const brk = prev === null || (s.jump && Math.abs(v - prev) > 180);
      d += (brk ? "M" : "L") + X(xv).toFixed(1) + " " + Y(v, ax).toFixed(1);
      prev = v;
    });
    return d;
  };
  let grid = "";
  x.ticks.forEach((v) => { grid += "M" + X(v).toFixed(1) + " 0V400"; });
  ticksOf(y).forEach((t) => { grid += "M0 " + Y(t.v, y).toFixed(1) + "H1000"; });
  return { X, Y, path, grid };
}

const xTick = (x, v, i) => (x.tickLabels ? x.tickLabels[i] : fmtNum(v, x.dec || 0) + (x.unit === "°" ? "°" : ""));

const lineSample = (s) =>
  `<svg width="24" height="10" viewBox="0 0 24 10" aria-hidden="true">${s.marker
    ? `<line x1="1" y1="5" x2="23" y2="5" stroke="${s.color}" stroke-width="1.5" stroke-dasharray="4 3"/><circle cx="12" cy="5" r="3.2" fill="#fff" stroke="${s.color}" stroke-width="1.8"/>`
    : `<line x1="1" y1="5" x2="23" y2="5" stroke="${s.color}" stroke-width="${Math.min(s.w || 2, 2.4)}" stroke-dasharray="${s.dash || "none"}" stroke-linecap="round"/>`}</svg>`;

const ED_ICON = `<svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true"><path d="M10.6 2.6l2.8 2.8M3 13l.7-3.4 7.6-7.6 2.7 2.7-7.6 7.6L3 13z" fill="none" stroke="#4A5A78" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>`;

const DL_ICON = `<svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 2v8M4.8 7l3.2 3.2L11.2 7M2.5 13.5h11" fill="none" stroke="#4A5A78" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>`;

const CSV_BTN = `<button type="button" class="cc-dl cc-csv" aria-label="Save the chart's data as CSV" title="Save the chart's data as CSV">CSV</button>`;

// ----------------------------------------------------------- CSV export (the data of a chart, as plotted)
const csvNum = (v) => (v == null || !Number.isFinite(+v) ? "" : String(+(+v).toPrecision(9)));
const csvTxt = (t) => `"${String(t ?? "").replace(/<[^>]+>/g, "").replace(/"/g, '""').trim()}"`;
const csvName = (file, fallback) => (file || fallback).replace(/\.(png|svg)$/i, "") + ".csv";

export function downloadCSV(name, lines) {
  const url = URL.createObjectURL(new Blob(["﻿" + lines.join("\r\n") + "\r\n"], { type: "text/csv" }));   // BOM: Excel reads ε, °, µ
  const a = Object.assign(document.createElement("a"), { href: url, download: name });
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

// every figure drawn registers how to make its PNG (the same as its download button), so a whole page of results can
// be saved at once (figuresIn + the server's /api/runs/<id>/figure)
const FIGS = new WeakMap();
export function registerFigure(fig, file, png) { FIGS.set(fig, { file, png }); fig.dataset.fig = "1"; }
export const figuresIn = (root) => [...root.querySelectorAll("[data-fig]")].map((fig) => ({ fig, ...FIGS.get(fig) })).filter((x) => x.png);
export function svgToPng(svgTxt, W, H, scale = 2) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    const url = URL.createObjectURL(new Blob([svgTxt], { type: "image/svg+xml" }));
    img.onload = () => {
      const cv = Object.assign(document.createElement("canvas"), { width: W * scale, height: H * scale });
      const ctx = cv.getContext("2d");
      ctx.scale(scale, scale);
      ctx.drawImage(img, 0, 0);
      URL.revokeObjectURL(url);
      cv.toBlob((b) => (b ? resolve(b) : reject(new Error("could not draw the figure"))), "image/png");
    };
    img.onerror = () => { URL.revokeObjectURL(url); reject(new Error("could not draw the figure")); };
    img.src = url;
  });
}
export function saveBlob(blob, file) {
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: file });
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

// line chart: one x column and a column per curve (and per shaded band) when they share x; otherwise one row per point
export function chartCSV(spec) {
  const { x, y, y2 } = spec;
  const unit = (ax) => String(ax?.unit || "").trim();
  const head = (s) => {
    const ax = s.axis === 2 ? y2 : y, u = unit(ax);
    return `${s.label}${u ? ` (${u})` : ""}${s.axis === 2 && y2 ? " [right axis]" : ""}`;
  };
  const cols = spec.series.filter((s) => s.label && s.x?.length).map((s) => ({ name: head(s), x: s.x, y: s.y }));
  (spec.areas || []).filter((a) => a.label && a.x?.length).forEach((a) => {
    cols.push({ name: `${a.label} · lower`, x: a.x, y: a.lo }, { name: `${a.label} · upper`, x: a.x, y: a.hi });
  });
  const xName = `${x.label || "x"}${x.unit && !/[(]/.test(x.label || "") ? ` (${x.unit})` : ""}`;
  const lines = [`# ${spec.title}`, ...(spec.sub ? [`# ${String(spec.sub).replace(/<[^>]+>/g, "")}`] : [])];
  if (spec.band) lines.push(`# shaded band: ${spec.band.label} = ${spec.band.lo} to ${spec.band.hi}`);
  const same = cols.length && cols.every((c) => c.x.length === cols[0].x.length && c.x.every((v, i) => Math.abs(v - cols[0].x[i]) < 1e-12 * Math.max(1, Math.abs(v))));
  if (same) {
    lines.push([csvTxt(xName), ...cols.map((c) => csvTxt(c.name))].join(","));
    cols[0].x.forEach((xv, i) => lines.push([csvNum(xv), ...cols.map((c) => csvNum(c.y[i]))].join(",")));
  } else {
    lines.push(["curve", csvTxt(xName), "value"].join(","));
    cols.forEach((c) => c.x.forEach((xv, i) => lines.push([csvTxt(c.name), csvNum(xv), csvNum(c.y[i])].join(","))));
  }
  downloadCSV(csvName(spec.file, "chart"), lines);
}

export function chartCard(fig, spec) {
  const plotH = spec.plotH || 200;
  const { x, y, y2 } = spec;
  const g = geometry(spec);
  const yt = ticksOf(y), y2t = y2 ? ticksOf(y2) : [];
  const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  let bandSvg = "";
  if (spec.band) {
    const a = g.Y(spec.band.hi, y).toFixed(1), b = g.Y(spec.band.lo, y).toFixed(1);
    bandSvg = `<path d="M0 ${a}H1000V${b}H0Z" fill="${C.greenFill}"/><path d="M0 ${a}H1000M0 ${b}H1000" fill="none" stroke="${C.green}" stroke-width="1" stroke-dasharray="4 3" vector-effect="non-scaling-stroke"/>`;
  }
  const areaPath = (a) => {
    const ax = a.axis === 2 ? y2 : y;
    const top = a.x.map((xv, i) => `${g.X(xv).toFixed(1)} ${g.Y(a.hi[i], ax).toFixed(1)}`);
    const bot = a.x.map((xv, i) => `${g.X(xv).toFixed(1)} ${g.Y(a.lo[i], ax).toFixed(1)}`).reverse();
    return "M" + top.join("L") + "L" + bot.join("L") + "Z";
  };
  const areaSvg = (spec.areas || []).map((a) => `<path d="${areaPath(a)}" fill="${a.color}" fill-opacity="${a.opacity ?? 0.16}" stroke="none"/>`).join("");
  const lines = spec.series.map((s) =>
    `<path d="${g.path(s)}" fill="none" stroke="${s.color}" stroke-width="${s.w || 2}" stroke-dasharray="${s.dash || "none"}" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"/>`).join("");
  const marks = spec.series.filter((s) => s.marker).flatMap((s) =>
    s.x.map((xv, i) => `<span class="cc-mark" style="left:${g.X(xv) / 10}%;top:${g.Y(s.y[i], s.axis === 2 ? y2 : y) / 4}%;border-color:${s.color}"></span>`)).join("");
  const legend = spec.series.filter((s) => s.label).map((s) => `<span>${lineSample(s)}${esc(s.label)}</span>`).join("") +
    (spec.areas || []).filter((a) => a.label).map((a) => `<span><svg width="24" height="10" viewBox="0 0 24 10" aria-hidden="true"><rect x="1" y="1" width="22" height="8" rx="2" fill="${a.color}" fill-opacity="${a.opacity ?? 0.16}"/></svg>${esc(a.label)}</span>`).join("") +
    (spec.band ? `<span><svg width="24" height="10" viewBox="0 0 24 10" aria-hidden="true"><rect x="1" y="1" width="22" height="8" rx="2" fill="${C.greenFill}" stroke="${C.green}" stroke-dasharray="3 2"/></svg>${esc(spec.band.label)}</span>` : "");
  const chips = spec.chips ? `<div class="chips" role="group">${spec.chips.labels.map((l, i) =>
    `<button type="button" data-chip="${i}" aria-pressed="${l === spec.chips.cur}" class="${l === spec.chips.cur ? "on" : ""}">${esc(l)}</button>`).join("")}</div>` : "";

  fig.className = "cc";
  fig.innerHTML = `
    <div class="cc-h">
      <figcaption class="cc-t"><b>${esc(spec.title)}</b><span>${esc(spec.sub || "")}</span></figcaption>
      <div class="cc-tools">${chips}${spec.journal ? `<button type="button" class="btn btn-sec cc-jr" style="height:28px;padding:0 10px" title="A figure for a paper: journal column width, fonts and axis labels; PDF, EPS, SVG or TIFF / PNG at 300–1200 dpi">Journal figure…</button>` : ""}<button type="button" class="cc-dl cc-ed" aria-label="Edit for publication" title="Edit for publication: size, fonts, labels, styles; save PDF, EPS, SVG, TIFF">${ED_ICON}</button><button type="button" class="cc-dl" aria-label="Save chart as PNG" title="Save chart as PNG">${DL_ICON}</button>${CSV_BTN}</div>
    </div>
    <div class="cc-plot ${y2 ? "y2" : ""} ${y.label ? "yl" : ""} ${y2?.label ? "yl2" : ""}" style="height:${plotH}px">
      ${y.label ? `<span class="cc-yl" style="max-width:${plotH}px" title="${esc(y.label)}">${esc(y.label)}</span>` : ""}${y2?.label ? `<span class="cc-yl r" style="max-width:${plotH}px" title="${esc(y2.label)}">${esc(y2.label)}</span>` : ""}
      <div class="cc-area">
        <svg viewBox="0 0 1000 400" preserveAspectRatio="none" role="img" aria-label="${esc(spec.title)} chart">
          ${bandSvg}<path d="${g.grid}" fill="none" stroke="${C.grid}" stroke-width="1" vector-effect="non-scaling-stroke"/>${areaSvg}${lines}
        </svg>${marks}<div class="cc-hover"></div>
      </div>
      ${yt.map((t) => `<span class="cc-tick y" style="top:${t.pct}%">${t.label}</span>`).join("")}
      ${y2t.map((t) => `<span class="cc-tick y2" style="top:${t.pct}%">${t.label}</span>`).join("")}
      ${x.ticks.map((v, i) => `<span class="cc-tick x" style="left:${((v - x.min) / (x.max - x.min)) * 100}%">${xTick(x, v, i)}</span>`).join("")}
    </div>
    <div class="cc-xl ${y2 ? "y2" : ""} ${y.label ? "yl" : ""}">${esc(x.label)}</div>
    <div class="cc-legend ${y.label ? "yl" : ""}">${legend}</div>`;
  if (y2) fig.querySelector(".cc-xl").style.marginRight = "44px";

  fig.querySelectorAll("[data-chip]").forEach((b) => b.addEventListener("click", () => spec.chips.onPick(spec.chips.labels[+b.dataset.chip])));
  fig.querySelector(".cc-dl:not(.cc-ed):not(.cc-csv)").addEventListener("click", () => exportPNG(spec));
  registerFigure(fig, spec.file || "chart.png", () => pngOf(spec));
  fig.querySelector(".cc-csv").addEventListener("click", () => chartCSV(spec));
  fig.querySelector(".cc-ed").addEventListener("click", () => import("./figedit.js").then((m) => m.openFigureEditor(spec)));
  fig.querySelector(".cc-jr")?.addEventListener("click", () => import("./figedit.js").then((m) => m.openFigureEditor(spec)));

  const area = fig.querySelector(".cc-area"), hover = fig.querySelector(".cc-hover");
  area.addEventListener("mouseleave", () => { hover.innerHTML = ""; });
  area.addEventListener("mousemove", (e) => {
    const r = area.getBoundingClientRect();
    if (!r.width) return;
    const fx = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
    const xv = x.min + fx * (x.max - x.min);
    const pct = fx * 100;
    const rows = [], dots = [];
    spec.series.forEach((s) => {
      if (s.tip === false || !s.x.length) return;
      const ax = s.axis === 2 ? y2 : y;
      const v = interp(s.x, s.y, xv);
      const dec = s.axis === 2 ? 3 : (y.tipDec ?? 2);
      rows.push(`<div class="r"><i style="background:${s.color}"></i><span>${esc(s.label)}</span><b>${fmtNum(v, dec)}${s.axis === 2 ? "" : (y.unit || "")}</b></div>`);
      dots.push(`<span class="cc-dot" style="left:${pct}%;top:${g.Y(v, ax) / 4}%;background:${s.color}"></span>`);
    });
    const head = x.head ? x.head(xv) : x.unit === "°" ? `θ = ${fmtNum(xv, 1)}°` : `f = ${xv.toFixed(2)} GHz`;
    const side = pct < 58 ? `left:calc(${pct}% + 12px)` : `right:calc(${100 - pct}% + 12px)`;
    hover.innerHTML = `<span class="cc-cross" style="left:${pct}%"></span>${dots.join("")}<div class="cc-tip" style="${side}"><div class="h">${head}</div>${rows.join("")}</div>`;
  });
}

// ----------------------------------------------------------- PNG export
export function chartSVG(spec, W = 1200, H = 720) {
  const { x, y, y2 } = spec;
  const L = y.label ? 106 : 90, R = y2 ? (y2.label ? 112 : 90) : 30, T = 92, B = 150;
  const pw = W - L - R, ph = H - T - B;
  const px = (v) => L + ((v - x.min) / (x.max - x.min)) * pw;
  const py = (v, ax) => T + ph - ((Math.min(Math.max(v, ax.min), ax.max) - ax.min) / (ax.max - ax.min)) * ph;
  const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const font = "Segoe UI, Inter, Arial, sans-serif", mono = "Cascadia Mono, JetBrains Mono, Consolas, monospace";
  let o = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}"><rect width="${W}" height="${H}" fill="#fff"/>`;
  o += `<text x="30" y="40" font-family="${font}" font-size="24" font-weight="600" fill="${C.text}">${esc(spec.title)}</text>`;
  o += `<text x="30" y="66" font-family="${font}" font-size="16" fill="${C.muted}">${esc(spec.sub || "")}</text>`;
  if (spec.band) o += `<rect x="${L}" y="${py(spec.band.hi, y)}" width="${pw}" height="${py(spec.band.lo, y) - py(spec.band.hi, y)}" fill="${C.greenFill}"/>`;
  (spec.areas || []).forEach((a) => {
    const ax = a.axis === 2 ? y2 : y;
    const top = a.x.map((xv, i) => `${px(xv).toFixed(1)} ${py(a.hi[i], ax).toFixed(1)}`);
    const bot = a.x.map((xv, i) => `${px(xv).toFixed(1)} ${py(a.lo[i], ax).toFixed(1)}`).reverse();
    o += `<path d="M${top.join("L")}L${bot.join("L")}Z" fill="${a.color}" fill-opacity="${a.opacity ?? 0.16}"/>`;
  });
  x.ticks.forEach((v, i) => { o += `<line x1="${px(v)}" y1="${T}" x2="${px(v)}" y2="${T + ph}" stroke="${C.grid}"/><text x="${px(v)}" y="${T + ph + 24}" text-anchor="middle" font-family="${mono}" font-size="15" fill="${C.muted}">${xTick(x, v, i)}</text>`; });
  ticksOf(y).forEach((t) => { o += `<line x1="${L}" y1="${py(t.v, y)}" x2="${L + pw}" y2="${py(t.v, y)}" stroke="${C.grid}"/><text x="${L - 10}" y="${py(t.v, y) + 5}" text-anchor="end" font-family="${mono}" font-size="15" fill="${C.muted}">${t.label}</text>`; });
  if (y2) ticksOf(y2).forEach((t) => { o += `<text x="${L + pw + 10}" y="${py(t.v, y2) + 5}" font-family="${mono}" font-size="15" fill="${C.y2}">${t.label}</text>`; });
  o += `<rect x="${L}" y="${T}" width="${pw}" height="${ph}" fill="none" stroke="#CBD5E3"/>`;
  spec.series.forEach((s) => {
    const ax = s.axis === 2 ? y2 : y;
    let d = "", prev = null;
    s.x.forEach((xv, i) => {
      const v = s.y[i];
      if (v === null || !isFinite(v)) { prev = null; return; }
      const brk = prev === null || (s.jump && Math.abs(v - prev) > 180);
      d += (brk ? "M" : "L") + px(xv).toFixed(1) + " " + py(v, ax).toFixed(1);
      prev = v;
    });
    o += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${(s.w || 2) * 1.3}" stroke-dasharray="${s.dash === "none" || !s.dash ? "none" : s.dash.split(" ").map((n) => n * 1.5).join(" ")}" stroke-linejoin="round" stroke-linecap="round"/>`;
    if (s.marker) s.x.forEach((xv, i) => { o += `<circle cx="${px(xv)}" cy="${py(s.y[i], ax)}" r="5" fill="#fff" stroke="${s.color}" stroke-width="2.5"/>`; });
  });
  o += `<text x="${L + pw / 2}" y="${T + ph + 56}" text-anchor="middle" font-family="${font}" font-size="17" fill="${C.text}">${esc(x.label)}</text>`;
  if (y.label) o += `<text transform="translate(28 ${T + ph / 2}) rotate(-90)" text-anchor="middle" font-family="${font}" font-size="17" fill="${C.text}">${esc(y.label)}</text>`;
  if (y2?.label) o += `<text transform="translate(${W - 24} ${T + ph / 2}) rotate(90)" text-anchor="middle" font-family="${font}" font-size="17" fill="${C.y2}">${esc(y2.label)}</text>`;
  const items = spec.series.filter((s) => s.label).map((s) => ({ label: s.label, color: s.color, dash: s.dash, w: s.w, marker: s.marker }));
  if (spec.band) items.push({ label: spec.band.label, color: C.green, band: true });
  (spec.areas || []).filter((a) => a.label).forEach((a) => items.push({ label: a.label, color: a.color, band: true, fill: a.color }));
  let lx = L, ly = T + ph + 92;
  items.forEach((it) => {
    const wTxt = it.label.length * 8.6 + 52;
    if (lx + wTxt > W - R) { lx = L; ly += 26; }
    o += it.band ? (it.fill ? `<rect x="${lx}" y="${ly - 9}" width="30" height="12" rx="2" fill="${it.fill}" fill-opacity="0.2"/>`
      : `<rect x="${lx}" y="${ly - 9}" width="30" height="12" rx="2" fill="${C.greenFill}" stroke="${C.green}" stroke-dasharray="3 2"/>`)
      : `<line x1="${lx}" y1="${ly - 3}" x2="${lx + 30}" y2="${ly - 3}" stroke="${it.color}" stroke-width="${Math.min(it.w || 2, 2.4) * 1.3}" stroke-dasharray="${it.dash && it.dash !== "none" ? it.dash : "none"}"/>`;
    o += `<text x="${lx + 38}" y="${ly + 2}" font-family="${font}" font-size="15" fill="${C.legend}">${esc(it.label)}</text>`;
    lx += wTxt;
  });
  return o + "</svg>";
}

export const pngOf = (spec) => svgToPng(chartSVG(spec), 1200, 720);
export function exportPNG(spec) {
  pngOf(spec).then((b) => saveBlob(b, spec.file || "chart.png"));
}


// ----------------------------------------------------------- Smith chart
// smithCard(fig, { title, sub, curves: [{ re: [...], im: [...], f: [...], color, label, dash }], file, freqLabels, rlCircle, mode })
// mode "transmission": the curves are S21 on the same grid (distance from the centre = |S21|, angle = phase), the hover
// reads |S21|, phase and insertion loss instead of an impedance, and the reference circle is |S21| = 0.708 (3 dB).
// Impedance Smith chart in the classic style: solid major r circles and x arcs, dashed minor ones,
// r values along the real axis and jx values around the rim. Each curve runs from an open circle
// (first frequency) to a filled dot (last frequency), with frequency ticks labelled in GHz.
// Hover shows f, Γ and Z/Z0.
const SM_MAJOR = [0.2, 0.5, 1, 2, 5];
const SM_MINOR = [0.1, 0.3, 0.4, 0.6, 0.8, 1.5, 3, 4, 10, 20];
const SM_RLAB = [0.2, 0.5, 1, 2, 5, 10];
const SM_XLAB = [0.2, 0.5, 1, 2, 5, 10];
const smFmt = (v) => String(v);

// Γ of the normalized impedance z = r + jx
const gammaOf = (r, x) => { const den = (r + 1) ** 2 + x * x; return [(r * r + x * x - 1) / den, (2 * x) / den]; };

function xArc(x, P) {
  // constant-reactance arc inside the unit circle, sampled from r = 0 to r = 1e4 on a log scale
  let d = "";
  for (let k = 0; k <= 140; k++) {
    const r = k === 0 ? 0 : Math.pow(10, -3 + (7 * k) / 140);
    const [gr, gi] = gammaOf(r, x);
    d += (k ? "L" : "M") + P(gr, gi);
  }
  return d;
}

// Nice frequencies strictly inside the band, 3 to 6 of them, for the ticks along a curve.
function smithTicks(f) {
  const lo = f[0], hi = f[f.length - 1], span = hi - lo;
  if (!(span > 0)) return [];
  const steps = [0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 25, 50, 100];
  for (const st of steps) {
    const out = [];
    for (let v = Math.ceil(lo / st) * st; v < hi - 0.04 * span; v += st) if (v > lo + 0.04 * span) out.push(+v.toFixed(4));
    if (out.length <= 6) return out;
  }
  return [];
}

function smithSVG(spec, W, forExport) {
  const k = forExport ? 2.2 : 1;                       // scale for strokes and type
  const top = forExport ? 110 : 0;
  const S = W / 2 - 36 * k, cx = W / 2, cy = top + W / 2;
  const P = (gr, gi) => (cx + gr * S).toFixed(1) + " " + (cy - gi * S).toFixed(1);
  const mono = "Cascadia Mono, JetBrains Mono, Consolas, monospace";
  const major = "#475569", minor = "#A7B3C4", rim = "#1E293B";
  const rl = spec.rlCircle ?? (spec.mode === "transmission" ? 3 : 10);
  let o = `<circle cx="${cx}" cy="${cy}" r="${S}" fill="${spec.match ? "#F1F6FC" : "#fff"}"/>`;
  // absorber style: the matched region |Γ| ≤ 10^(-RL/20) shaded under the grid
  if (spec.match && rl) o += `<circle cx="${cx}" cy="${cy}" r="${(S * Math.pow(10, -rl / 20)).toFixed(1)}" fill="#BFD7F2" fill-opacity="0.75"/>`;
  // minor grid (dashed)
  let dm = "";
  SM_MINOR.forEach((r) => { dm += `M${P(1, 0)}A${(S / (1 + r)).toFixed(1)} ${(S / (1 + r)).toFixed(1)} 0 1 0 ${P((r - 1) / (r + 1), 0)}A${(S / (1 + r)).toFixed(1)} ${(S / (1 + r)).toFixed(1)} 0 1 0 ${P(1, 0)}`; });
  SM_MINOR.forEach((x) => { dm += xArc(x, P) + xArc(-x, P); });
  o += `<path d="${dm}" fill="none" stroke="${minor}" stroke-width="${0.7 * k}" stroke-dasharray="${3 * k} ${3 * k}"/>`;
  // major grid (solid)
  let dM = `M${P(-1, 0)}L${P(1, 0)}`;
  SM_MAJOR.forEach((r) => { o += `<circle cx="${(cx + (S * r) / (1 + r)).toFixed(1)}" cy="${cy}" r="${(S / (1 + r)).toFixed(1)}" fill="none" stroke="${major}" stroke-width="${0.9 * k}"/>`; });
  SM_MAJOR.forEach((x) => { dM += xArc(x, P) + xArc(-x, P); });
  o += `<path d="${dM}" fill="none" stroke="${major}" stroke-width="${0.9 * k}"/>`;
  // return-loss reference circle |Γ| = 10^(-RL/20)
  if (rl) o += `<circle cx="${cx}" cy="${cy}" r="${(S * Math.pow(10, -rl / 20)).toFixed(1)}" fill="none" stroke="${spec.match ? "#1F2937" : C.green}" stroke-width="${1.2 * k}" stroke-dasharray="${5 * k} ${3 * k}"/>`;
  o += `<circle cx="${cx}" cy="${cy}" r="${S}" fill="none" stroke="${rim}" stroke-width="${1.8 * k}"/>`;
  // labels: r on the real axis, jx around the rim
  const fs = 9.5 * k;
  SM_RLAB.forEach((r) => {
    const x = cx + (S * (r - 1)) / (r + 1);
    o += `<text x="${(x + 2 * k).toFixed(1)}" y="${(cy - 3 * k).toFixed(1)}" font-size="${fs}" fill="${C.text}" font-family="${mono}" paint-order="stroke" stroke="#fff" stroke-width="${2.5 * k}">${smFmt(r)}</text>`;
  });
  o += `<text x="${cx - S - 5 * k}" y="${cy + 3.5 * k}" text-anchor="end" font-size="${fs}" fill="${C.text}" font-family="${mono}">0</text>`;
  o += `<text x="${cx + S + 5 * k}" y="${cy + 3.5 * k}" font-size="${fs * 1.5}" fill="${C.text}" font-family="Segoe UI, Arial, sans-serif">∞</text>`;
  SM_XLAB.forEach((x) => [1, -1].forEach((sg) => {
    const [gr, gi] = gammaOf(0, sg * x), R = S + 7 * k;
    const tx = cx + gr * R, ty = cy - gi * R;
    const anchor = gr > 0.25 ? "start" : gr < -0.25 ? "end" : "middle";
    const dy = gi > 0.25 ? -1 * k : gi < -0.25 ? 8 * k : 3.5 * k;
    o += `<text x="${tx.toFixed(1)}" y="${(ty + dy).toFixed(1)}" text-anchor="${anchor}" font-size="${fs}" fill="${C.text}" font-family="${mono}">${sg < 0 ? MINUS : ""}${smFmt(x)}j</text>`;
  }));
  // curves: line, frequency ticks with labels, open start and filled end markers
  const labels = spec.freqLabels ?? spec.curves.length <= 3;
  spec.curves.forEach((c) => {
    const n = c.re.length - 1;
    const d = c.re.map((v, i) => `${i ? "L" : "M"}${P(v, c.im[i])}`).join("");
    o += `<path d="${d}" fill="none" stroke="${c.color}" stroke-width="${2.2 * k}" stroke-dasharray="${c.dash ? c.dash.split(" ").map((v) => v * k).join(" ") : "none"}" stroke-linejoin="round" stroke-linecap="round"/>`;
    smithTicks(c.f).forEach((fv) => {
      let i = 1;
      while (i < n && c.f[i] < fv) i++;
      const t = (fv - c.f[i - 1]) / (c.f[i] - c.f[i - 1] || 1);
      const gr = c.re[i - 1] + t * (c.re[i] - c.re[i - 1]), gi = c.im[i - 1] + t * (c.im[i] - c.im[i - 1]);
      const px = cx + gr * S, py = cy - gi * S;
      let tx = (c.re[i] - c.re[i - 1]) * S, ty = -(c.im[i] - c.im[i - 1]) * S;
      const L = Math.hypot(tx, ty) || 1;
      tx /= L; ty /= L;
      let nx = -ty, ny = tx;                                   // normal, pointed away from the chart centre
      if (nx * (px - cx) + ny * (py - cy) < 0) { nx = -nx; ny = -ny; }
      o += `<path d="M${(px - nx * 3.5 * k).toFixed(1)} ${(py - ny * 3.5 * k).toFixed(1)}L${(px + nx * 3.5 * k).toFixed(1)} ${(py + ny * 3.5 * k).toFixed(1)}" stroke="${c.color}" stroke-width="${1.6 * k}"/>`;
      if (labels) {
        const lx = px + nx * 11 * k, ly = py + ny * 11 * k;
        o += `<text x="${lx.toFixed(1)}" y="${(ly + 3.5 * k).toFixed(1)}" text-anchor="${nx > 0.4 ? "start" : nx < -0.4 ? "end" : "middle"}" font-size="${fs}" font-weight="600" fill="${c.color}" font-family="${mono}" paint-order="stroke" stroke="#fff" stroke-width="${2.5 * k}">${smFmt(fv)}</text>`;
      }
    });
    o += `<circle cx="${(cx + c.re[0] * S).toFixed(1)}" cy="${(cy - c.im[0] * S).toFixed(1)}" r="${4 * k}" fill="#fff" stroke="${c.color}" stroke-width="${1.8 * k}"/>`;
    o += `<circle cx="${(cx + c.re[n] * S).toFixed(1)}" cy="${(cy - c.im[n] * S).toFixed(1)}" r="${4 * k}" fill="${c.color}"/>`;
    if (spec.endLabels) [[0, c.f[0]], [n, c.f[n]]].forEach(([i, fv], e) => {      // "8.2 GHz" at the start, "12.4 GHz" at the end
      const px = cx + c.re[i] * S, py = cy - c.im[i] * S, dx = px - cx, dy = py - cy, L = Math.hypot(dx, dy) || 1;
      const out = e ? -1 : 1;                                   // start label outward, end label towards the centre
      const lx = px + (dx / L) * 14 * k * out, ly = py + (dy / L) * 14 * k * out;
      o += `<text x="${lx.toFixed(1)}" y="${(ly + 4 * k).toFixed(1)}" text-anchor="middle" font-size="${fs * 1.15}" font-weight="700" fill="${c.color}" font-family="Segoe UI, Arial, sans-serif" paint-order="stroke" stroke="#fff" stroke-width="${3 * k}">${smFmt(+fv.toFixed(2))} GHz</text>`;
    });
  });
  return { svg: o, S, cx, cy, H: top + W };
}

export function smithCard(fig, spec) {
  const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const W = 440, g = smithSVG(spec, W, false);
  const fl = spec.curves.flatMap((c) => [c.f[0], c.f[c.f.length - 1]]);
  const f0 = Math.min(...fl), f1 = Math.max(...fl), rl = spec.rlCircle ?? (spec.mode === "transmission" ? 3 : 10);
  const T = spec.mode === "transmission", refTxt = `${T ? "|S₂₁|" : "|Γ|"} = ${Math.pow(10, -rl / 20).toFixed(3)} (${T ? "IL" : "RL"} ${rl} dB)`;
  const ring = (fill) => `<svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true"><circle cx="6" cy="6" r="4" fill="${fill ? "#334155" : "#fff"}" stroke="#334155" stroke-width="1.6"/></svg>`;
  fig.className = "cc";
  fig.innerHTML = `
    <div class="cc-h"><figcaption class="cc-t"><b>${esc(spec.title)}</b><span>${esc(spec.sub || "")}</span></figcaption>
      <div class="cc-tools">${(spec.chips || []).map((cg, gi) => `<div class="chips" role="group">${cg.labels.map((l) =>
        `<button type="button" data-sg="${gi}" aria-pressed="${l === cg.cur}" class="${l === cg.cur ? "on" : ""}">${esc(l)}</button>`).join("")}</div>`).join("")}
        <button type="button" class="cc-dl" aria-label="Save chart as PNG" title="Save chart as PNG">${DL_ICON}</button>${CSV_BTN}</div></div>
    <div class="smith-wrap"><svg viewBox="0 0 ${W} ${W}" role="img" aria-label="${esc(spec.title)}">${g.svg}<g class="sm-hover"></g></svg><div class="smith-tip"></div></div>
    <div class="cc-legend">${spec.curves.map((c) => `<span>${lineSample({ color: c.color, dash: c.dash, w: 2 })}${esc(c.label)}</span>`).join("")}
      <span>${ring(false)}${f0.toFixed(2)} GHz → ${ring(true)}${f1.toFixed(2)} GHz</span>
      ${spec.freqLabels === false ? "" : "<span>Labels on the curves: GHz</span>"}
      ${rl ? (spec.match ? `<span><svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true"><circle cx="7" cy="7" r="5.5" fill="#BFD7F2" stroke="#1F2937" stroke-dasharray="2.5 1.5"/></svg>Matched region: ${refTxt}</span>`
        : `<span><svg width="24" height="10" viewBox="0 0 24 10" aria-hidden="true"><line x1="1" y1="5" x2="23" y2="5" stroke="${C.green}" stroke-width="1.5" stroke-dasharray="5 3"/></svg>${refTxt}</span>`) : ""}</div>`;
  fig.querySelectorAll("[data-sg]").forEach((b) => b.addEventListener("click", () => spec.chips[+b.dataset.sg].onPick(b.textContent)));
  const svg = fig.querySelector(".smith-wrap svg"), tip = fig.querySelector(".smith-tip"), hov = fig.querySelector(".sm-hover");
  svg.addEventListener("mouseleave", () => { tip.innerHTML = ""; hov.innerHTML = ""; });
  svg.addEventListener("mousemove", (e) => {
    const r = svg.getBoundingClientRect(), mx = ((e.clientX - r.left) / r.width) * W, my = ((e.clientY - r.top) / r.height) * W;
    let best = null;
    spec.curves.forEach((c, k) => c.re.forEach((v, i) => {
      const dx = g.cx + v * g.S - mx, dy = g.cy - c.im[i] * g.S - my, d2 = dx * dx + dy * dy;
      if (!best || d2 < best.d2) best = { d2, k, i };
    }));
    if (!best || best.d2 > 900) { tip.innerHTML = ""; hov.innerHTML = ""; return; }
    const c = spec.curves[best.k], gr = c.re[best.i], gi = c.im[best.i];
    const den = (1 - gr) ** 2 + gi ** 2, zr = (1 - gr * gr - gi * gi) / den, zi = (2 * gi) / den;
    const mag = Math.hypot(gr, gi), ang = fmtNum(Math.atan2(gi, gr) * 180 / Math.PI, 1), loss = (-20 * Math.log10(Math.max(mag, 1e-12))).toFixed(2);
    hov.innerHTML = `<circle cx="${g.cx + gr * g.S}" cy="${g.cy - gi * g.S}" r="5.5" fill="#fff" stroke="${c.color}" stroke-width="2"/>`;
    tip.innerHTML = `<div class="h">${esc(c.label)} · ${c.f[best.i].toFixed(3)} GHz</div>` + (T
      ? `<div>|S₂₁| ${mag.toFixed(3)} ∠ ${ang}° · IL ${loss} dB</div><div>Transmitted power T = ${(mag * mag).toFixed(3)}</div>`
      : `<div>|Γ| ${mag.toFixed(3)} ∠ ${ang}° · RL ${loss} dB</div><div>Z/Z₀ ${fmtNum(zr, 3)} ${zi < 0 ? MINUS : "+"} j${Math.abs(zi).toFixed(3)}</div>`);
  });
  fig.querySelector(".cc-csv").addEventListener("click", () => {      // per curve: f, Re, Im, |S|, dB, phase
    const lines = [`# ${spec.title}`, ...(spec.sub ? [`# ${spec.sub}`] : []), ["curve", "f (GHz)", "Re", "Im", "|S|", "|S| (dB)", "phase (deg)"].join(",")];
    spec.curves.forEach((c) => c.f.forEach((fv, i) => {
      const m = Math.hypot(c.re[i], c.im[i]);
      lines.push([csvTxt(c.label), csvNum(fv), csvNum(c.re[i]), csvNum(c.im[i]), csvNum(m), csvNum(20 * Math.log10(Math.max(m, 1e-15))), csvNum(Math.atan2(c.im[i], c.re[i]) * 180 / Math.PI)].join(","));
    }));
    downloadCSV(csvName(spec.file, "smith"), lines);
  });
  const smithPng = () => {
    const WE = 1000, E = smithSVG(spec, WE, true);
    const items = spec.curves.map((c) => ({ c, w: 70 + c.label.length * 9.5 }));
    const note = `○ ${f0.toFixed(2)} GHz → ● ${f1.toFixed(2)} GHz · labels in GHz${rl ? ` · dashed green: ${refTxt}` : ""}`;
    items.push({ note, w: note.length * 9.2 });
    let lx = 40, row = 0;
    items.forEach((it) => { if (lx + it.w > WE - 30 && lx > 40) { lx = 40; row++; } it.x = lx; it.row = row; lx += it.w; });
    const H = E.H + 50 + 30 * (row + 1);
    let leg = "";
    items.forEach((it) => {
      const y = E.H + 40 + 30 * it.row;
      leg += it.note ? `<text x="${it.x}" y="${y + 6}" font-family="Segoe UI, Arial" font-size="17" fill="${C.legend}">${esc(it.note)}</text>`
        : `<line x1="${it.x}" y1="${y}" x2="${it.x + 34}" y2="${y}" stroke="${it.c.color}" stroke-width="3.5" stroke-dasharray="${it.c.dash ? it.c.dash.split(" ").map((v) => v * 1.6).join(" ") : "none"}"/>
        <text x="${it.x + 42}" y="${y + 6}" font-family="Segoe UI, Arial" font-size="17" fill="${C.legend}">${esc(it.c.label)}</text>`;
    });
    const svgTxt = `<svg xmlns="http://www.w3.org/2000/svg" width="${WE}" height="${H}" viewBox="0 0 ${WE} ${H}"><rect width="${WE}" height="${H}" fill="#fff"/>
      <text x="40" y="44" font-family="Segoe UI, Arial" font-size="26" font-weight="600" fill="${C.text}">${esc(spec.title)}</text>
      <text x="40" y="74" font-family="Segoe UI, Arial" font-size="17" fill="${C.muted}">${esc(spec.sub || "")}</text>${E.svg}${leg}</svg>`;
    return svgToPng(svgTxt, WE, H);
  };
  fig.querySelector(".cc-dl:not(.cc-csv)").addEventListener("click", () => smithPng().then((b) => saveBlob(b, spec.file || "smith.png")));
  registerFigure(fig, spec.file || "smith.png", smithPng);
}


// ----------------------------------------------------------- heat map
// heatmapCard(fig, { title, sub, u: [...], v: [...], z: [[...] per u], uLabel, vLabel, unit, log,
//                    lines: [{ v }] (horizontal markers, e.g. sample faces), contour (one iso-value, white),
//                    paths: [{ pts: [[v, u], ...], color, dash, label }] (curves over the map, in data units), chips, file })
const VIRIDIS = [[68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142], [31, 158, 137],
  [53, 183, 121], [109, 205, 89], [180, 222, 44], [253, 231, 37]];
function cmap(t) {
  t = Math.min(1, Math.max(0, t)) * (VIRIDIS.length - 1);
  const i = Math.min(Math.floor(t), VIRIDIS.length - 2), w = t - i;
  return VIRIDIS[i].map((c, k) => Math.round(c + (VIRIDIS[i + 1][k] - c) * w));
}

const sig3 = (x) => (x === 0 ? "0" : Math.abs(x) >= 1000 || Math.abs(x) < 0.01 ? x.toExponential(2) : x.toPrecision(3));

// iso-line z = c through grid z[i][j] (rows i, columns j), as SVG over the canvas (cell centres at i + 0.5, j + 0.5)
function contourSvg(z, c) {
  const nu = z.length, nv = z[0].length;
  let d = "";
  const at = (a, b) => (c - a) / (b - a);
  for (let i = 0; i < nu - 1; i++) for (let j = 0; j < nv - 1; j++) {
    const q = [z[i][j], z[i][j + 1], z[i + 1][j + 1], z[i + 1][j]];
    if (q.some((x) => x === null || !isFinite(x))) continue;
    const pts = [];
    if ((q[0] - c) * (q[1] - c) < 0) pts.push([j + at(q[0], q[1]), i]);
    if ((q[1] - c) * (q[2] - c) < 0) pts.push([j + 1, i + at(q[1], q[2])]);
    if ((q[3] - c) * (q[2] - c) < 0) pts.push([j + at(q[3], q[2]), i + 1]);
    if ((q[0] - c) * (q[3] - c) < 0) pts.push([j, i + at(q[0], q[3])]);
    for (let k = 0; k + 1 < pts.length; k += 2)
      d += `M${(pts[k][0] + 0.5).toFixed(2)} ${(pts[k][1] + 0.5).toFixed(2)}L${(pts[k + 1][0] + 0.5).toFixed(2)} ${(pts[k + 1][1] + 0.5).toFixed(2)}`;
  }
  return `<svg class="hm-contour" viewBox="0 0 ${nv} ${nu}" preserveAspectRatio="none" aria-hidden="true"><path d="${d}" fill="none" stroke="#fff" stroke-width="1.6" vector-effect="non-scaling-stroke"/></svg>`;
}

// curves over the map: data (v, u) to the canvas grid, whose cell centres are at j + 0.5, i + 0.5 (uniform u and v)
function pathsSvg(paths, u, v) {
  const nu = u.length, nv = v.length;
  const X = (x) => ((x - v[0]) / (v[nv - 1] - v[0])) * (nv - 1) + 0.5, Y = (y) => ((y - u[0]) / (u[nu - 1] - u[0])) * (nu - 1) + 0.5;
  return `<svg class="hm-contour" viewBox="0 0 ${nv} ${nu}" preserveAspectRatio="none" aria-hidden="true">${paths.map((p) =>
    `<path d="${p.pts.map((q, k) => `${k ? "L" : "M"}${X(q[0]).toFixed(2)} ${Y(q[1]).toFixed(2)}`).join("")}" fill="none" stroke="${p.color || "#fff"}" stroke-width="1.6"
      ${p.dash ? `stroke-dasharray="${p.dash}"` : ""} vector-effect="non-scaling-stroke"><title>${String(p.label || "").replace(/[<&]/g, "")}</title></path>`).join("")}</svg>`;
}

export function heatmapCard(fig, spec) {
  const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const { u, v, z } = spec, nu = u.length, nv = v.length;
  const vals = z.flat().filter((x) => x !== null && isFinite(x));
  let lo = spec.lo ?? Math.min(...vals), hi = spec.hi ?? Math.max(...vals);
  if (spec.log) { const pos = vals.filter((x) => x > 0); hi = Math.max(...pos); lo = Math.max(Math.min(...pos), hi * 1e-4); }
  const lin = (x) => Math.min(1, Math.max(0, (x - lo) / (hi - lo || 1)));
  const norm = (x) => (spec.log ? Math.log10(Math.max(x, lo) / lo) / Math.log10(hi / lo || 10) : spec.reverse ? 1 - lin(x) : lin(x));
  const uU = spec.uUnit ?? "mm", vU = spec.vUnit ?? "mm";
  const grad = [0, 0.25, 0.5, 0.75, 1].map((t) => `rgb(${cmap(spec.reverse ? 1 - t : t).join(",")})`).join(",");
  const chips = spec.chips ? spec.chips.map((c, ci) => `<div class="chips" role="group">${c.labels.map((l, i) =>
    `<button type="button" data-hchip="${ci}:${i}" aria-pressed="${l === c.cur}" class="${l === c.cur ? "on" : ""}">${esc(l)}</button>`).join("")}</div>`).join("") : "";
  // the plot keeps the true aspect ratio of the plane (u across, v down... v along the wave runs left to right)
  const aspect = spec.aspect ?? (u[nu - 1] - u[0]) / (v[nv - 1] - v[0]);
  fig.className = "cc";
  fig.innerHTML = `
    <div class="cc-h"><figcaption class="cc-t"><b>${esc(spec.title)}</b><span>${esc(spec.sub || "")}</span></figcaption>
      <div class="cc-tools">${chips}<button type="button" class="cc-dl" aria-label="Save map as PNG" title="Save map as PNG">${DL_ICON}</button>${CSV_BTN}</div></div>
    <div class="hm"><div class="hm-plot" style="aspect-ratio:${(1 / aspect).toFixed(4)}${spec.trueAspect ? `;width:min(100%, ${Math.round(420 / aspect)}px);max-height:none;justify-self:center` : ""}"><canvas></canvas>${spec.contour != null ? contourSvg(z, spec.contour) : ""}${spec.paths ? pathsSvg(spec.paths, u, v) : ""}<div class="hm-lines"></div><div class="hm-tip"></div></div>
      <div class="hm-bar"><span>${sig3(hi)}${esc(spec.unit || "")}</span><i style="background:linear-gradient(to top,${grad})"></i><span>${sig3(lo)}${esc(spec.unit || "")}</span></div></div>
    <div class="hm-ax"><span>${esc(spec.vLabel)} → (${fmtNum(v[0], 1)} to ${fmtNum(v[nv - 1], 1)} ${vU})</span><span>${esc(spec.uLabel)} ↓ (${fmtNum(u[0], 1)} to ${fmtNum(u[nu - 1], 1)} ${uU})</span>${spec.log ? "<span>log scale</span>" : ""}${spec.note ? `<span>${esc(spec.note)}</span>` : ""}</div>`;
  // canvas: v along x (wave direction for side planes), u along y
  const cv = fig.querySelector("canvas");
  cv.width = nv; cv.height = nu;
  const ctx = cv.getContext("2d"), img = ctx.createImageData(nv, nu);
  for (let i = 0; i < nu; i++) for (let j = 0; j < nv; j++) {
    const x = z[i][j], k = (i * nv + j) * 4;
    if (x === null || !isFinite(x)) { img.data[k + 3] = 0; continue; }
    const c = cmap(norm(x));
    img.data[k] = c[0]; img.data[k + 1] = c[1]; img.data[k + 2] = c[2]; img.data[k + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  fig.querySelector(".hm-lines").innerHTML = (spec.lines || []).map((l) =>
    `<span style="left:${((l.v - v[0]) / (v[nv - 1] - v[0])) * 100}%" title="${esc(l.label || "")}"></span>`).join("");
  const plot = fig.querySelector(".hm-plot"), tip = fig.querySelector(".hm-tip");
  plot.addEventListener("mouseleave", () => { tip.innerHTML = ""; });
  plot.addEventListener("mousemove", (e) => {
    const r = plot.getBoundingClientRect();
    const j = Math.min(nv - 1, Math.max(0, Math.round(((e.clientX - r.left) / r.width) * (nv - 1))));
    const i = Math.min(nu - 1, Math.max(0, Math.round(((e.clientY - r.top) / r.height) * (nu - 1))));
    const x = z[i][j];
    const px = ((e.clientX - r.left) / r.width) * 100;
    tip.innerHTML = `<div class="cc-tip" style="${px < 60 ? `left:calc(${px}% + 12px)` : `right:calc(${100 - px}% + 12px)`};top:${((e.clientY - r.top) / r.height) * 100}%">
      <div class="h">${esc(spec.vLabel)} ${fmtNum(v[j], 2)} ${vU} · ${esc(spec.uLabel)} ${fmtNum(u[i], 2)} ${uU}</div><div class="r"><b>${x === null ? "—" : sig3(x)}${esc(spec.unit || "")}</b></div></div>`;
  });
  fig.querySelectorAll("[data-hchip]").forEach((b) => b.addEventListener("click", () => {
    const [ci, i] = b.dataset.hchip.split(":").map(Number);
    spec.chips[ci].onPick(spec.chips[ci].labels[i]);
  }));
  fig.querySelector(".cc-csv").addEventListener("click", () => {      // the grid: a row per u, a column per v
    const lines = [`# ${spec.title}`, ...(spec.sub ? [`# ${spec.sub}`] : []), `# ${spec.unit ? `value: ${spec.unit} · ` : ""}rows: ${spec.uLabel || "u"} (${uU}) · columns: ${spec.vLabel || "v"} (${vU})`,
      [csvTxt(`${spec.uLabel || "u"} (${uU}) ↓ / ${spec.vLabel || "v"} (${vU}) →`), ...v.map(csvNum)].join(",")];
    u.forEach((uv, i) => lines.push([csvNum(uv), ...z[i].map(csvNum)].join(",")));
    downloadCSV(csvName(spec.file, "map"), lines);
  });
  const mapPng = () => new Promise((resolve, reject) => {
    const big = document.createElement("canvas"), sc = Math.max(1, Math.floor(1400 / nv));
    big.width = nv * sc; big.height = nu * sc;
    const bctx = big.getContext("2d");
    bctx.imageSmoothingEnabled = false;
    bctx.drawImage(cv, 0, 0, big.width, big.height);
    (spec.paths || []).forEach((p) => {                                // the curves over the map, as on screen
      const X = (x) => (((x - v[0]) / (v[nv - 1] - v[0])) * (nv - 1) + 0.5) * sc, Y = (y) => (((y - u[0]) / (u[nu - 1] - u[0])) * (nu - 1) + 0.5) * sc;
      bctx.beginPath();
      p.pts.forEach((q, k) => (k ? bctx.lineTo(X(q[0]), Y(q[1])) : bctx.moveTo(X(q[0]), Y(q[1]))));
      bctx.strokeStyle = p.color || "#fff"; bctx.lineWidth = Math.max(2, sc * 0.6);
      bctx.setLineDash(p.dash ? p.dash.split(/\s+/).map((n) => n * Math.max(2, sc * 0.6)) : []);
      bctx.stroke();
    });
    big.toBlob((blob) => (blob ? resolve(blob) : reject(new Error("could not draw the map"))), "image/png");
  });
  fig.querySelector(".cc-dl:not(.cc-csv)").addEventListener("click", () => mapPng().then((b) => saveBlob(b, spec.file || "map.png")));
  registerFigure(fig, spec.file || "map.png", mapPng);
}
