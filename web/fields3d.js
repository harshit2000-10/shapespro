// Results page, part 3: where the sample absorbs and how the power flows through it, in 3-D
// (femsolver/fields3d.py → the run's fields3d.json index and fields3d.bin arrays).
//
//   Absorption on the shape   the sample's surface, tiled as the solver placed it, coloured by the absorbed
//                             power density just inside the material; "where X % is absorbed" greys out the rest
//   Clipping plane            cuts the sample along x, y or z; the cut face shows the density inside the walls
//   Power-flow arrows         time-average Poynting vector S (direction and strength of the power flow)
//   Flow lines                S followed from port 1; a line fades as its power is absorbed
//   Wave animation            the instantaneous electric field Re(E e^{jωt}) through one period
//   Charts                    absorbed power against depth and per cell layer
//   Absolute fields           (runs that have them) power-loss density, |E| or |H| for 1 W incident on the shape,
//                             the X and Y cut planes, Jet / Turbo / Viridis, and the publication figure (f3fig.js)
// One WebGL viewer is kept for the page and moved into each new results view (browsers allow few contexts).
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { C, chartCard, niceAxis } from "./charts.js";
import { CMAPS, CMAP_NAMES, QTY, gradientCss, planeCanvas, planeTitle, pngWithDpi, publicationFigure, rangeOf, saveBlob, tickLabel, ticks } from "./f3fig.js";

// true when a rendered canvas is plain white (every 7th pixel sampled)
function isBlank(ctx, w, h) {
  const px = ctx.getImageData(0, 0, w, h).data;
  for (let i = 0; i < px.length; i += 28) if (px[i] < 250 || px[i + 1] < 250 || px[i + 2] < 250) return false;
  return true;
}

const $ = (s, el = document) => el.querySelector(s);
const esc = (t) => String(t ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const lerp3 = (a, b, t) => a.map((x, i) => x + (b[i] - x) * t);
const GREY = [0.80, 0.83, 0.87];
const DECADES = 3;                                   // log colour scale: 3 decades below the maximum
const pct = (x) => (x >= 10 ? x.toFixed(0) : x >= 1 ? x.toFixed(1) : x.toPrecision(2));

export const f3State = { i: null, heat: true, arrows: false, lines: true, anim: false, where: "eplane", keep: 100,
  clip: "off", clipPos: 0.5, scale: "log", data: {}, view: null, qty: "rel", cmap: "jet", cmax: "p99", plate: true, cells: "3", init: null,
  snapView: "current", snapRes: 2 };

// Snapshot camera angles. z is the depth into the sample (the wave enters at z = 0 and travels to +z), y is along E.
// dir: from the sample centre to the camera; up: the screen's up direction.
const SNAP_VIEWS = [["current", "Current view"], ["iso", "Isometric"], ["front", "Front (wave side)"], ["back", "Back"],
  ["side", "Side"], ["top", "Top"], ["sheet", "Four views (isometric, front, side, top)"]];
const SNAP_DIR = {
  iso: { dir: [-1.0, 0.75, -0.9], up: [0, 1, 0], name: "Isometric" },
  front: { dir: [0, 0, -1], up: [0, 1, 0], name: "Front (wave side)" },
  back: { dir: [0, 0, 1], up: [0, 1, 0], name: "Back" },
  side: { dir: [-1, 0, 0], up: [0, 1, 0], name: "Side" },
  top: { dir: [0, 1, 0], up: [0, 0, -1], name: "Top" },
};

// ------------------------------------------------------------------ data
async function load(r) {
  if (f3State.data[r.id]) return f3State.data[r.id];
  const [meta, buf] = await Promise.all([
    fetch(`/api/runs/${encodeURIComponent(r.id)}/files/fields3d.json?inline=1`).then((x) => { if (!x.ok) throw new Error(`HTTP ${x.status}`); return x.json(); }),
    fetch(`/api/runs/${encodeURIComponent(r.id)}/files/fields3d.bin?inline=1`).then((x) => { if (!x.ok) throw new Error(`HTTP ${x.status}`); return x.arrayBuffer(); })]);
  const T = { float32: Float32Array, uint32: Uint32Array, uint8: Uint8Array };
  const arr = (name) => {
    const e = meta.index[name];
    if (!e) return null;
    const n = e.shape.reduce((a, b) => a * b, 1);
    return new T[e.dtype](buf, e.offset, n);
  };
  const D = { meta, arr, id: r.id };
  // memory is kept for the last two runs opened
  const ids = Object.keys(f3State.data);
  if (ids.length >= 2) delete f3State.data[ids[0]];
  f3State.data[r.id] = D;
  return D;
}

// ------------------------------------------------------------------ section
export function fields3dSection(sub = "TE₁₀ incident from port 1 · drag to orbit, scroll to zoom") {
  return `<section class="sec" aria-labelledby="an-3d"><div class="sec-h"><h2 id="an-3d">3-D absorption and power flow</h2><span>${esc(sub)}</span></div>
    <div class="f3" id="f3"><div class="f3-view" id="f3-view"><div class="hint" style="padding:16px">Loading the 3-D fields…</div></div>
      <div class="box f3-ctl" id="f3-ctl"></div></div>
    <div class="f3-planes" id="f3-planes"></div>
    <div class="charts"><figure id="an-depth"></figure></div></section>`;
}

export async function initFields3d(r, pol = "Both") {
  const host = $("#f3-view");
  if (!host) return;
  let D;
  try { D = await load(r); } catch (e) {
    host.innerHTML = `<div class="hint" style="padding:16px">3-D fields unavailable: ${esc(e.message)}</div>`;
    return;
  }
  if (!$("#f3-view")) return;                         // the page changed while loading
  const st = f3State, at = D.meta.at;
  if (st.i === null || st.i >= at.length || st.run !== r.id) st.i = Math.max(0, at.findIndex((a) => a.peak));
  st.run = r.id;
  if (st.init !== r.id) {                                       // a run with absolute fields opens on the power loss, linear
    st.init = r.id;
    if (D.meta.fields) { st.qty = "loss"; st.scale = "lin"; } else st.qty = "rel";
  }
  st.pol = at.some((a) => a.pol) ? pol : "Both";                 // plane-wave views: only the chosen polarization
  if (st.pol !== "Both" && at[st.i].pol !== st.pol) {
    const k = at.findIndex((a) => a.pol === st.pol && a.peak);
    st.i = k >= 0 ? k : Math.max(0, at.findIndex((a) => a.pol === st.pol));
  }
  if (!st.view) st.view = new F3View();
  host.innerHTML = "";
  st.view.attach(host);
  st.view.setData(D);
  const redraw = () => { st.view.update(st); controls(D); charts(D); planes(D); };
  st.redraw = redraw;
  redraw();
}

function controls(D) {
  const st = f3State, m = D.meta, at = m.at[st.i], el = $("#f3-ctl");
  if (!el) return;
  const chip = (attr, opts, cur) => `<div class="chips" role="group">${opts.map(([v, l]) =>
    `<button type="button" data-${attr}="${v}" aria-pressed="${String(v) === String(cur)}" class="${String(v) === String(cur) ? "on" : ""}">${l}</button>`).join("")}</div>`;
  const tog = (key, label, hint) => `<label class="f3-tog"><input type="checkbox" data-tog="${key}" ${st[key] ? "checked" : ""}><span><b>${label}</b><small>${hint}</small></span></label>`;
  const thr = st.view.threshold;
  const notes = [...(m.surface.notes || [])];
  if (m.tiles) notes.unshift(`Infinite array under a uniform plane wave (${m.plane_wave.theta_deg}°, ${at.pol || "TE"}${at.pol === "TM" ? ": H along y" : ": E along y"}). `
    + `One unit cell (${m.cell_mm[0].toFixed(2)} × ${m.cell_mm[1].toFixed(2)} mm) was solved; it is shown ${m.tiles[0]} × ${m.tiles[1]} times, since every cell absorbs alike.`);
  if (!m.resolved) notes.push(m.homogenized_parts?.length
    ? `Part ${m.homogenized_parts.join(", ")} is a homogenized lattice (conforming material model): the solver sees a uniform slab, so the colours show how absorption falls with depth, not the walls. Choose sub-cell averaging, or place the shape as an object, to resolve walls.`
    : "Lattice walls thinner than the elements are averaged (sub-cell averaging): colours show the element average near each wall. A finer mesh, or the conforming model on an object, resolves the walls.");
  el.innerHTML = `
    <div class="f3-row"><span class="lab">Frequency</span>${chip("f3f", at ? m.at.map((a, i) => [i, `${a.label || `${a.f_ghz.toFixed(2)} GHz`}${a.peak ? " ★" : ""}`])
      .filter(([i]) => !st.pol || st.pol === "Both" || m.at[i].pol === st.pol) : [], st.i)}</div>
    <div class="f3-sum"><span>Absorbed <b>${(at.absorbed * 100).toFixed(1)} %</b> of the incident power</span>${at.S_net != null ? `<span>Net power flow in the box <b>${(at.S_net * 100).toFixed(0)} %</b></span>` : ""}</div>
    ${m.fields ? `<div class="f3-row"><span class="lab">On the shape</span>${chip("f3q", [["loss", "Power loss"], ["E", "|E|"], ["H", "|H|"], ["rel", "% absorbed"]], st.qty)}</div>
      <div class="f3-row"><span class="lab">Colours</span>${chip("f3m", Object.entries(CMAP_NAMES), st.cmap)}${chip("f3x", [["p99", "Max: 99 %"], ["max", "Max: peak"]], st.cmax)}</div>` : ""}
    ${m.tiles ? `<div class="f3-row"><span class="lab">Cells shown</span>${chip("f3n", [["2", "2 × 2"], ["3", "3 × 3"], ["all", `All ${m.tiles[0]} × ${m.tiles[1]}`]], st.cells)}</div>` : ""}
    <div class="f3-row col"><span class="lab">Show</span>
      ${tog("heat", m.fields && st.qty !== "rel" ? `${QTY[st.qty].label} on the shape` : "Absorption on the shape", m.fields && st.qty !== "rel" ? `${QTY[st.qty].label} in ${QTY[st.qty].unit} for ${m.fields.P_ref_W} W incident${m.tiles ? " per unit cell" : ""} (peak amplitudes)` : "Absorbed power density just inside the material")}
      ${m.plane_wave?.backing === "metal" ? tog("plate", "Metal plate", "The metal backing under the sample") : ""}
      ${tog("arrows", "Power-flow arrows", "Time-average Poynting vector S: where the power goes")}
      ${tog("lines", "Flow lines", "S followed from port 1; a line fades as its power is absorbed")}
      ${tog("anim", "Wave animation", "The electric field E(t) through one period")}</div>
    ${st.arrows || st.anim ? `<div class="f3-row"><span class="lab">Arrows in</span>${chip("f3w", [["eplane", "E-plane (y = b/2)"], ["hplane", "H-plane (x = a/2)"], ["all", "Whole volume"]], st.where)}</div>` : ""}
    ${st.qty === "E" || st.qty === "H" ? "" : `<div class="f3-row col"><label class="lab" for="f3keep">Show where ${st.keep} % of the power is absorbed</label>
      <input type="range" id="f3keep" min="10" max="100" step="5" value="${st.keep}">
      <small class="hint">${st.keep < 100 && thr ? `Coloured: density above ${pct(thr * 100)} %/mm³ (${(st.view.keepShare * 100).toFixed(0)} % of the absorbed power); the rest is grey.` : "All of the absorption is coloured. Lower the slider to keep only the hot spots."}</small></div>`}
    <div class="f3-row"><span class="lab">Cut</span>${chip("f3c", [["off", "Off"], ["x", "x"], ["y", "y"], ["z", "z"]], st.clip)}</div>
    ${st.clip !== "off" ? `<div class="f3-row col"><label class="lab" for="f3pos">Cut at ${st.clip} = ${st.view.clipValue().toFixed(2)} mm</label><input type="range" id="f3pos" min="0" max="1" step="0.01" value="${st.clipPos}">
      <small class="hint">The part with smaller ${st.clip} is removed; the cut face shows the density inside the material.</small></div>` : ""}
    <div class="f3-row"><span class="lab">Colour scale</span>${chip("f3s", [["log", "Log"], ["lin", "Linear"]], st.scale)}
      <button type="button" class="btn btn-sec soft" id="f3up" style="height:28px;padding:0 10px;margin-left:auto" title="Wave from the top, sample upright (as CST draws it)">Upright view</button></div>
    <div class="f3-row"><span class="lab">Snapshot</span>
      <select id="f3snapView" aria-label="Snapshot view" title="Camera angle of the snapshot">${SNAP_VIEWS.map(([v, l]) => `<option value="${v}" ${v === st.snapView ? "selected" : ""}>${l}</option>`).join("")}</select>
      <select id="f3snapRes" aria-label="Snapshot resolution" title="Size of the image relative to the view on screen">${[[1, "Screen size"], [2, "2× resolution"], [3, "3× resolution"]].map(([v, l]) => `<option value="${v}" ${v === st.snapRes ? "selected" : ""}>${l}</option>`).join("")}</select>
      <button type="button" class="btn btn-sec soft" id="f3snap" style="height:28px;padding:0 10px" title="Save a PNG on a white background, with the colour bar">Snapshot</button>
      <small class="hint warn-t" id="f3snapMsg" role="status"></small></div>
    ${m.fields ? `<div class="f3-row"><button type="button" class="btn btn-pri" id="f3fig" style="height:30px;padding:0 12px;width:100%">Publication figure: Power loss · |E| · |H| (PNG, 300 dpi)</button></div><div class="hint warn-t" id="f3figMsg" role="status"></div>` : ""}
    ${notes.length ? `<div class="f3-notes">${notes.map((n) => `<span>${esc(n)}</span>`).join("")}</div>` : ""}`;
  const set = (k, v) => { st[k] = v; st.redraw(); };
  el.querySelectorAll("[data-f3f]").forEach((b) => b.onclick = () => set("i", +b.dataset.f3f));
  el.querySelectorAll("[data-f3w]").forEach((b) => b.onclick = () => set("where", b.dataset.f3w));
  el.querySelectorAll("[data-f3c]").forEach((b) => b.onclick = () => set("clip", b.dataset.f3c));
  el.querySelectorAll("[data-f3s]").forEach((b) => b.onclick = () => set("scale", b.dataset.f3s));
  el.querySelectorAll("[data-f3q]").forEach((b) => b.onclick = () => set("qty", b.dataset.f3q));
  el.querySelectorAll("[data-f3m]").forEach((b) => b.onclick = () => set("cmap", b.dataset.f3m));
  el.querySelectorAll("[data-f3x]").forEach((b) => b.onclick = () => set("cmax", b.dataset.f3x));
  el.querySelectorAll("[data-f3n]").forEach((b) => b.onclick = () => { set("cells", b.dataset.f3n); st.view.uprightView(); });
  $("#f3up").onclick = () => st.view.uprightView();
  if ($("#f3fig")) $("#f3fig").onclick = async () => {
    const b = $("#f3fig"), txt = b.textContent;
    b.disabled = true; b.textContent = "Rendering…";
    const msg = $("#f3figMsg");
    msg.textContent = "";
    try {
      const a = m.at[st.i];
      const blob = await st.view.figure(st, `${a.label || a.f_ghz.toFixed(2) + " GHz"} · ${m.fields.P_ref_W} W incident${m.tiles ? " per unit cell" : ""} · ShapeSpro`);
      saveBlob(blob, `${D.id}_fields_${a.f_ghz.toFixed(2)}GHz${a.pol ? "_" + a.pol : ""}.png`);
    } catch (e) {
      msg.textContent = e.message;
    } finally { b.disabled = false; b.textContent = txt; }
  };
  el.querySelectorAll("[data-tog]").forEach((c) => c.onchange = () => set(c.dataset.tog, c.checked));
  const keep = $("#f3keep");
  if (keep) keep.oninput = () => { st.keep = +keep.value; st.view.update(st); keep.previousElementSibling.textContent = `Show where ${st.keep} % of the power is absorbed`; };
  if (keep) keep.onchange = () => st.redraw();
  const pos = $("#f3pos");
  if (pos) {
    pos.oninput = () => { st.clipPos = +pos.value; st.view.update(st); pos.previousElementSibling.textContent = `Cut at ${st.clip} = ${st.view.clipValue().toFixed(2)} mm`; };
  }
  $("#f3snapView").onchange = (e) => { st.snapView = e.target.value; };
  $("#f3snapRes").onchange = (e) => { st.snapRes = +e.target.value; };
  $("#f3snap").onclick = async () => {
    const b = $("#f3snap"), msg = $("#f3snapMsg"), a = m.at[st.i];
    b.disabled = true; msg.textContent = "";
    try {
      const caption = `${a.label || a.f_ghz.toFixed(2) + " GHz"}${a.pol ? " · " + a.pol : ""} · ${D.id}`;
      const blob = await st.view.snapshot(st, st.snapView, st.snapRes, caption);
      saveBlob(blob, `${D.id}_3d_${a.f_ghz.toFixed(2)}GHz_${st.snapView}.png`);
    } catch (e) { msg.textContent = e.message; }
    finally { b.disabled = false; }
  };
}

// the X and Y cut planes of the quantity on the shape (power loss when the shape shows % absorbed)
function planes(D) {
  const el = $("#f3-planes"), st = f3State, m = D.meta;
  if (!el) return;
  if (!m.fields) { el.innerHTML = ""; return; }
  const q = st.qty === "rel" ? "loss" : st.qty, hi = st.view.hiFor(q, st), norm = st.view.normFor(hi, st.scale);
  const tk = st.scale === "log" ? [hi * 1e-3, hi * 1e-2, hi * 1e-1, hi] : ticks(hi);
  el.innerHTML = `<div class="f3-pl-h"><b>${esc(QTY[q].label)} on the cut planes</b><span>${m.fields.P_ref_W} W incident${m.tiles ? " per unit cell" : ""} · air in front at the top, the wave travels down · dashed: the sample's faces · grey: outside the model (metal)</span></div>
    <div class="f3-pl-row">${["x", "y"].map((ax) => `<figure class="f3-pl"><div class="f3-pl-img" data-ax="${ax}"></div><figcaption>${esc(planeTitle(D, ax))}</figcaption></figure>`).join("")}
      <div class="f3-pl-cb"><span class="u">${esc(QTY[q].unit)}</span><div class="bar" style="background:${gradientCss(st.cmap)}">${tk.map((v) =>
        `<span style="bottom:${(st.scale === "log" ? norm(v) : v / hi) * 100}%">${tickLabel(v, hi)}</span>`).join("")}</div></div></div>`;
  el.querySelectorAll("[data-ax]").forEach((d) => d.appendChild(planeCanvas(D, st.i, d.dataset.ax, q, norm, st.cmap, 16, st.view.cellsW)));
}

// absorbed power against depth (with the share per unit-cell layer)
function charts(D) {
  const st = f3State, m = D.meta, at = m.at[st.i], P = at.profiles;
  const step = (edges, vals, per) => {
    const x = [], y = [];
    vals.forEach((v, i) => { const w = edges[i + 1] - edges[i]; const yy = per ? (100 * v) / w : 100 * v; x.push(edges[i], edges[i + 1]); y.push(yy, yy); });
    return { x, y };
  };
  const xAxis = (lo, hi, label, head) => {                  // the data's own range, ticks at nice steps inside it
    const ax = niceAxis(lo, hi, 6), ticks = [];
    for (let v = ax.min; v <= hi + 1e-9; v += ax.step) if (v >= lo - 1e-9) ticks.push(+v.toFixed(6));
    return { min: lo, max: hi, ticks, label, dec: ax.dec, head };
  };
  const de = P.depth.edges_mm, dv = P.depth.fraction, s = step(de, dv, true);
  const cum = [0];
  dv.forEach((v) => cum.push(cum[cum.length - 1] + v));
  const total = cum[cum.length - 1] || 1;
  // share per unit-cell layer of the periodic parts
  const layers = [];
  m.parts.forEach((p) => {
    if (!p.cell_z_mm) return;
    for (let z = p.z0_mm, k = 1; z < p.z1_mm - 1e-6; z += p.cell_z_mm, k++) {
      let a = 0;
      dv.forEach((v, i) => { const c = (de[i] + de[i + 1]) / 2; if (c >= z && c < z + p.cell_z_mm) a += v; });
      layers.push({ name: `${m.parts.length > 1 ? p.name + " · " : ""}cell layer ${k}`, a });
    }
  });
  const fig = $("#an-depth");
  if (fig) {
    chartCard(fig, {
      title: "Absorbed power against depth",
      sub: `${at.f_ghz.toFixed(2)} GHz · ${(100 * total).toFixed(1)} % of the incident power is absorbed in the sample · depth 0 = front face${layers.length > 1 ? " · share of the absorbed power per layer: " + layers.slice(0, 6).map((L) => `${L.name} ${(100 * L.a / total).toFixed(0)} %`).join(", ") : ""}`,
      x: xAxis(de[0], de[de.length - 1], "Depth into the sample (mm)", (x) => `depth ${x.toFixed(2)} mm`), plotH: 190,
      y: Object.assign(niceAxis(0, Math.max(...s.y, 1e-6) * 1.1, 5, { zeroMin: true }), { unit: " %/mm", tipDec: 2 }),
      y2: Object.assign(niceAxis(0, Math.max(100 * total, 1e-6) * 1.05, 5, { zeroMin: true }), { unit: " %", tipDec: 2 }),
      series: [{ x: s.x, y: s.y, color: C.teal, w: 2.2, label: "absorbed per mm of depth (% of incident power per mm, left axis)" },
        { x: de, y: cum.map((v) => 100 * v), color: C.y2, w: 1.8, dash: "6 4", label: "absorbed from the front face to this depth (% of incident power, right axis)", axis: 2 }],
      file: `${D.id}_absorption_depth_${at.f_ghz.toFixed(2)}GHz.png`,
    });
  }
}

// ------------------------------------------------------------------ the viewer
class F3View {
  constructor() {
    this.el = document.createElement("div");
    this.el.className = "f3-canvas";
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(window.devicePixelRatio);
    this.renderer.localClippingEnabled = true;
    this.el.appendChild(this.renderer.domElement);
    this.legend = document.createElement("div");
    this.legend.className = "f3-legend";
    this.el.appendChild(this.legend);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(32, 1, 0.01, 5000);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0xaebdd2, 1.2));
    const d1 = new THREE.DirectionalLight(0xffffff, 1.2); d1.position.set(-2, 4, -3); this.scene.add(d1);
    const d2 = new THREE.DirectionalLight(0xdbe9ff, 0.5); d2.position.set(3, -1, 2); this.scene.add(d2);
    this.root = new THREE.Group();
    this.scene.add(this.root);
    this.plane = new THREE.Plane(new THREE.Vector3(1, 0, 0), 0);
    this.phase = 0;
    this.last = performance.now();
    new ResizeObserver(() => this.resize()).observe(this.el);
    const arrow = mergeGeometries([new THREE.CylinderGeometry(0.06, 0.06, 0.62, 6).translate(0, 0.31, 0),
      new THREE.ConeGeometry(0.17, 0.38, 10).translate(0, 0.81, 0)]);
    this.arrowGeo = arrow;
    this.coneGeo = new THREE.ConeGeometry(0.5, 1.4, 10);
    const loop = () => { requestAnimationFrame(loop); this.frame(); };
    loop();
  }

  attach(host) { host.appendChild(this.el); this.resize(); }

  resize() {
    const w = this.el.clientWidth, h = this.el.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.dirty = true;
  }

  // draws only when something changed: the camera moved, a setting changed, or the animation runs
  frame() {
    if (!this.el.isConnected) return;
    const now = performance.now(), dt = (now - this.last) / 1000;
    this.last = now;
    if (this.animOn && this.E) { this.phase = (this.phase + dt * Math.PI) % (2 * Math.PI); this.drawE(); this.dirty = true; }
    if (this.controls.update()) this.dirty = true;
    if (!this.dirty) return;
    this.dirty = false;
    this.renderer.render(this.scene, this.camera);
  }

  clear() {
    while (this.root.children.length) {
      const c = this.root.children.pop();
      if (c.geometry && c.geometry !== this.arrowGeo && c.geometry !== this.coneGeo) c.geometry.dispose();
      if (c.material) { c.material.map?.dispose(); c.material.dispose(); }
    }
    this.sMesh = this.lMesh = this.lHeads = this.eMesh = this.capMesh = this.E = null;
  }

  setData(D) {
    if (this.D === D) return;
    this.D = D;
    this.clear();
    const m = D.meta, [x0, x1, y0, y1, za, zb] = m.box_mm, t = m.thickness_mm;
    this.a = x1; this.b = y1; this.t = t;
    // surface: one indexed mesh with a colour per vertex
    const V = D.arr("surface_vertices"), F = D.arr("surface_faces");
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(V, 3));
    g.setIndex(new THREE.BufferAttribute(F, 1));
    g.computeVertexNormals();
    this.nv = V.length / 3;
    this.colors = new Float32Array(V.length);
    g.setAttribute("color", new THREE.BufferAttribute(this.colors, 3));
    this.vcount = new Float32Array(this.nv);
    for (let i = 0; i < F.length; i++) this.vcount[F[i]]++;
    this.surf = new THREE.Mesh(g, new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide }));
    this.root.add(this.surf);
    this.fullIndex = F;
    this.cellsKey = null;
    this.cellsW = null;
    this.extent = [x1, y1];
    this.outlines = [];
    // guide and sample outlines
    const P = (x, y, z) => new THREE.Vector3(x, y, z);
    const box = (z0, z1, col, op) => {
      const pts = [];
      const c = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
      c.forEach(([x, y], i) => { const [u, v] = c[(i + 1) % 4]; pts.push(P(x, y, z0), P(u, v, z0), P(x, y, z1), P(u, v, z1), P(x, y, z0), P(x, y, z1)); });
      const l = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: op }));
      this.root.add(l);
      this.outlines.push(l);
    };
    box(za, zb, 0x64748B, 0.45);
    box(0, t, 0x0F766E, 0.9);
    m.parts.slice(1).forEach((p) => box(p.z0_mm, p.z0_mm, 0x0F766E, 0.6));
    if (m.plane_wave?.backing === "metal") {              // the metal backing under the sample
      const th = Math.max(0.25, (x1 - x0) * 0.02);
      this.plate = new THREE.Mesh(new THREE.BoxGeometry(x1 - x0, y1 - y0, th), new THREE.MeshLambertMaterial({ color: 0xB8BEC6 }));
      this.plate.position.set((x0 + x1) / 2, (y0 + y1) / 2, t + th / 2 + 0.01);
      this.root.add(this.plate);
    } else this.plate = null;
    const len = Math.max(2, (zb - za) * 0.35);
    const arrowIn = new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), P(x1 / 2, y1 / 2, za - len * 1.1), len, 0x0D9488, len * 0.2, len * 0.1);
    this.root.add(arrowIn);
    this.outlines.push(arrowIn);
    // arrow grid positions
    const [ax, ay, az] = m.vectors.axes_mm;
    this.vax = [ax, ay, az];
    this.vpos = [];
    for (let i = 0; i < ax.length; i++) for (let j = 0; j < ay.length; j++) for (let k = 0; k < az.length; k++) this.vpos.push([ax[i], ay[j], az[k]]);
    this.spacing = Math.min(ax[1] - ax[0] || 1, ay[1] - ay[0] || 1, az[1] - az[0] || 1);
    this.k = null;
    this.fitCam();
  }

  fitCam() {
    const [x0, x1, y0, y1, za, zb] = this.D.meta.box_mm;
    const c = new THREE.Vector3((x0 + x1) / 2, (y0 + y1) / 2, (za + zb) / 2);
    const r = Math.hypot(x1 - x0, y1 - y0, zb - za) / 2;
    this.camera.position.copy(c).add(new THREE.Vector3(-1.0, 0.75, -0.9).normalize().multiplyScalar(r * 2.9));
    this.camera.near = r / 100; this.camera.far = r * 80;
    this.camera.updateProjectionMatrix();
    this.controls.target.copy(c);
    this.dirty = true;
  }

  clipValue() {
    const st = f3State, L = { x: this.a, y: this.b, z: this.t }[st.clip] || 0;
    return st.clipPos * L;
  }

  // the absorbed-power level above which st.keep % of the absorbed power lies (from the volume grid)
  levelFor(vol, keep) {
    if (keep >= 100) return { thr: 0, share: 1 };
    const v = Array.from(vol).filter((x) => x > 0).sort((p, q) => q - p);
    const tot = v.reduce((s, x) => s + x, 0);
    let acc = 0;
    for (const x of v) { acc += x; if (acc >= (keep / 100) * tot) return { thr: x, share: acc / tot }; }
    return { thr: 0, share: 1 };
  }

  // colour-bar maximum of an absolute quantity (99th percentile or peak over the surface and the cut planes)
  hiFor(q, st) { return Math.max(rangeOf(this.D, st.i, q)[st.cmax === "max" ? "max" : "p99"], 1e-30); }
  normFor(hi, scale) {
    const lo = hi * 10 ** -DECADES;
    return scale === "log" ? (x) => Math.log10(Math.max(x, lo) / lo) / DECADES : (x) => x / hi;
  }

  // plane-wave runs: draw only the first w x w cells of the panel (tiles are stored one after another, x slowest)
  applyCells(st) {
    const m = this.D.meta, tl = m.tiles;
    const w = tl && st.cells !== "all" ? [Math.min(+st.cells, tl[0]), Math.min(+st.cells, tl[1])] : null;
    const key = w ? w.join("x") : "all";
    if (this.cellsKey === key) return;
    this.cellsKey = key;
    this.cellsW = w;
    const F = this.fullIndex;
    let idx = F;
    if (w) {
      const per = F.length / (tl[0] * tl[1]);
      idx = new Uint32Array(per * w[0] * w[1]);
      let o = 0;
      for (let ix = 0; ix < w[0]; ix++) for (let iy = 0; iy < w[1]; iy++) { const k = ix * tl[1] + iy; idx.set(F.subarray(k * per, (k + 1) * per), o); o += per; }
    }
    this.surf.geometry.setIndex(new THREE.BufferAttribute(idx, 1));
    this.extent = w ? [w[0] * m.cell_mm[0], w[1] * m.cell_mm[1]] : [this.a, this.b];
    this.outlines.forEach((o) => { o.visible = !w; });
    if (this.plate) {
      const [X, Y] = this.extent;
      this.plate.scale.set(X / this.a, Y / this.b, 1);
      this.plate.position.x = X / 2; this.plate.position.y = Y / 2;
    }
  }

  update(st) {
    const D = this.D, m = D.meta, k = st.i;
    this.applyCells(st);
    const abs = m.fields && st.qty !== "rel" ? st.qty : null;
    const surf = abs ? D.arr(`${k}_${QTY[abs].blob}`) : D.arr(`${k}_surface`), vol = D.arr(`${k}_volume`);
    const key = `${k}|${abs}|${st.cmax}`;
    if (this.k !== key) {                               // per-vertex values: mean of the faces around
      this.k = key;
      const F = D.arr("surface_faces"), vv = new Float32Array(this.nv);
      for (let f = 0; f < surf.length; f++) for (let c = 0; c < 3; c++) vv[F[3 * f + c]] += surf[f];
      for (let i = 0; i < this.nv; i++) vv[i] /= this.vcount[i] || 1;
      this.vval = vv;
      if (abs) this.hi = this.hiFor(abs, st);
      else {
        let hv = 0; for (const x of surf) if (x > hv) hv = x;
        let hg = 0; for (const x of vol) if (x > hg) hg = x;
        this.hi = Math.max(hv, hg, 1e-30);
      }
    }
    this.abs = abs;
    const lv = abs === "E" || abs === "H" ? { thr: 0, share: 1 } : this.levelFor(vol, st.keep);
    this.threshold = lv.thr * (abs === "loss" ? 1e9 : 1); this.keepShare = lv.share;   // the grid is per mm³, loss per m³
    const norm = this.normFor(this.hi, st.scale), cm = CMAPS[st.cmap] || CMAPS.jet;
    this.norm = norm; this.cm = cm;
    for (let i = 0; i < this.nv; i++) {
      const x = this.vval[i];
      const c = x <= 0 ? (abs ? cm(0) : [0.18, 0.2, 0.36]) : x < this.threshold ? GREY : cm(norm(x));
      this.colors[3 * i] = c[0]; this.colors[3 * i + 1] = c[1]; this.colors[3 * i + 2] = c[2];
    }
    this.surf.geometry.attributes.color.needsUpdate = true;
    this.surf.visible = st.heat;
    if (this.plate) this.plate.visible = st.plate;
    // clipping
    const axis = { x: 0, y: 1, z: 2 }[st.clip];
    const planes = axis === undefined ? [] : [this.plane];
    if (axis !== undefined) { const n = [0, 0, 0]; n[axis] = 1; this.plane.normal.set(...n); this.plane.constant = -this.clipValue(); }
    this.surf.material.clippingPlanes = planes;
    this.cap(st, vol, axis);
    this.arrowsS(st, planes);
    this.linesOf(st, planes);
    this.animOn = st.anim;
    this.Eprep(st, planes);
    this.legendHtml(st);
    this.dirty = true;
  }

  // arrow-grid points (C order: x slowest, z fastest) on the E-plane (y nearest b/2), the H-plane, or all
  pointsWhere(where) {
    const [ax, ay] = this.vax;
    const mid = (a) => { const c = (a[0] + a[a.length - 1]) / 2; let best = 0; a.forEach((v, i) => { if (Math.abs(v - c) < Math.abs(a[best] - c)) best = i; }); return best; };
    const jm = mid(ay), im = mid(ax), nz = this.vax[2].length, ny = ay.length;
    const out = [];
    this.vpos.forEach((p, n) => {
      const i = Math.floor(n / (ny * nz)), j = Math.floor(n / nz) % ny;
      if (where === "all" || (where === "eplane" && j === jm) || (where === "hplane" && i === im)) out.push(n);
    });
    return out;
  }

  cap(st, vol, axis) {
    if (this.capMesh) { this.root.remove(this.capMesh); this.capMesh.geometry.dispose(); this.capMesh.material.map?.dispose(); this.capMesh.material.dispose(); this.capMesh = null; }
    if (axis === undefined || !st.heat || this.abs === "E" || this.abs === "H") return;
    const fac = this.abs === "loss" ? 1e9 : 1;           // the grid is the absorbed fraction per mm³
    const m = this.D.meta, [nx, ny, nz] = m.volume.n, ax = m.volume.axes_mm;
    const n = [nx, ny, nz], p = this.clipValue();
    const A = ax[axis], L = A.length;
    let f = 0;                                         // fractional index of the cut in the grid
    if (p <= A[0]) f = 0; else if (p >= A[L - 1]) f = L - 1; else { let i = 0; while (A[i + 1] < p) i++; f = i + (p - A[i]) / (A[i + 1] - A[i]); }
    const i0 = Math.floor(f), i1 = Math.min(i0 + 1, L - 1), w = f - i0;
    const [u, v] = [0, 1, 2].filter((d) => d !== axis);
    const nu = n[u], nvv = n[v], data = new Uint8Array(nu * nvv * 4);
    const idx = (c) => (c[0] * ny + c[1]) * nz + c[2];
    for (let jv = 0; jv < nvv; jv++) for (let iu = 0; iu < nu; iu++) {
      const c0 = [0, 0, 0], c1 = [0, 0, 0];
      c0[u] = c1[u] = iu; c0[v] = c1[v] = jv; c0[axis] = i0; c1[axis] = i1;
      const q = (vol[idx(c0)] * (1 - w) + vol[idx(c1)] * w) * fac, o = (jv * nu + iu) * 4;
      if (!(q > 0)) { data[o + 3] = 0; continue; }
      const col = q < this.threshold ? GREY : this.cm(this.norm(q));
      data[o] = col[0] * 255; data[o + 1] = col[1] * 255; data[o + 2] = col[2] * 255; data[o + 3] = 255;
    }
    const tex = new THREE.DataTexture(data, nu, nvv, THREE.RGBAFormat);
    tex.magFilter = THREE.LinearFilter; tex.needsUpdate = true;
    // texture columns follow u, rows follow v. z cut: (u, v) = (x, y), the plane as built. y cut: (x, z),
    // turned +90° about x (local y → world z). x cut: (y, z), turned −90° about y (local x → world z),
    // so its texture coordinates are swapped.
    const size = [this.a, this.b, this.t];
    const geo = axis === 0 ? new THREE.PlaneGeometry(size[2], size[1]) : new THREE.PlaneGeometry(size[u], size[v]);
    if (axis === 0) {
      const uv = geo.attributes.uv;
      for (let i = 0; i < uv.count; i++) { const s0 = uv.getX(i), t0 = uv.getY(i); uv.setXY(i, t0, s0); }
    }
    const mesh = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ map: tex, transparent: true, side: THREE.DoubleSide, alphaTest: 0.5 }));
    const pos = [this.a / 2, this.b / 2, this.t / 2];
    pos[axis] = p + 1e-3;
    mesh.position.set(...pos);
    if (axis === 0) mesh.rotation.y = -Math.PI / 2;
    if (axis === 1) mesh.rotation.x = Math.PI / 2;
    this.capMesh = mesh;
    this.root.add(mesh);
  }

  arrowsS(st, planes) {
    if (this.sMesh) { this.root.remove(this.sMesh); this.sMesh.material.dispose(); this.sMesh.dispose(); this.sMesh = null; }
    if (!st.arrows) return;
    const S = this.D.arr(`${st.i}_S`), sel = this.pointsWhere(st.where);
    let smax = 1e-30;
    for (const n of sel) smax = Math.max(smax, Math.hypot(S[3 * n], S[3 * n + 1], S[3 * n + 2]));
    const inst = new THREE.InstancedMesh(this.arrowGeo, new THREE.MeshLambertMaterial({ clippingPlanes: planes }), sel.length);
    const M = new THREE.Matrix4(), Q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0), dir = new THREE.Vector3(), sc = new THREE.Vector3(), col = new THREE.Color();
    const lo = [0.98, 0.72, 0.25], hi = [0.62, 0.05, 0.10];
    sel.forEach((n, i) => {
      const s = [S[3 * n], S[3 * n + 1], S[3 * n + 2]], mag = Math.hypot(...s), r = mag / smax;
      const L = this.spacing * 1.5 * Math.sqrt(r), w = this.spacing * 1.4;
      dir.set(...s).normalize();
      Q.setFromUnitVectors(up, mag > 0 ? dir : up);
      if (r < 0.02) sc.set(0, 0, 0); else sc.set(w, L, w);          // one zero axis alone would leave NaN normals
      M.compose(new THREE.Vector3(...this.vpos[n]), Q, sc);
      inst.setMatrixAt(i, M);
      inst.setColorAt(i, col.setRGB(...lerp3(lo, hi, Math.sqrt(r))));
    });
    inst.instanceMatrix.needsUpdate = true;
    this.sMesh = inst;
    this.smax = smax;
    this.root.add(inst);
  }

  linesOf(st, planes) {
    for (const o of [this.lMesh, this.lHeads]) if (o) { this.root.remove(o); o.geometry !== this.coneGeo && o.geometry.dispose(); o.material.dispose(); o.dispose?.(); }
    this.lMesh = this.lHeads = null;
    if (!st.lines) return;
    const pts = this.D.arr(`${st.i}_lines`), mag = this.D.arr(`${st.i}_lines_mag`), ns = this.D.meta.at[st.i].lines_n;
    const pos = [], cols = [], heads = [];
    const lo = [0.86, 0.88, 0.92], hi = [0.86, 0.16, 0.20];
    let o = 0;
    ns.forEach((n) => {
      const m0 = mag[o] || 1;
      for (let i = 0; i + 1 < n; i++) {
        const a = o + i, b = a + 1;
        pos.push(pts[3 * a], pts[3 * a + 1], pts[3 * a + 2], pts[3 * b], pts[3 * b + 1], pts[3 * b + 2]);
        cols.push(...lerp3(lo, hi, Math.min(1, mag[a] / m0)), ...lerp3(lo, hi, Math.min(1, mag[b] / m0)));
      }
      for (let i = Math.floor(n / 5); i < n - 1; i += Math.max(2, Math.floor(n / 5))) heads.push([o + i, o + i + 1, Math.min(1, mag[o + i] / m0)]);
      o += n;
    });
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    g.setAttribute("color", new THREE.Float32BufferAttribute(cols, 3));
    this.lMesh = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ vertexColors: true, clippingPlanes: planes }));
    this.root.add(this.lMesh);
    const inst = new THREE.InstancedMesh(this.coneGeo, new THREE.MeshLambertMaterial({ clippingPlanes: planes }), heads.length);
    const M = new THREE.Matrix4(), Q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0), d = new THREE.Vector3(), col = new THREE.Color();
    const s = this.spacing * 0.22;
    heads.forEach(([a, b, r], i) => {
      d.set(pts[3 * b] - pts[3 * a], pts[3 * b + 1] - pts[3 * a + 1], pts[3 * b + 2] - pts[3 * a + 2]).normalize();
      Q.setFromUnitVectors(up, d);
      M.compose(new THREE.Vector3(pts[3 * a], pts[3 * a + 1], pts[3 * a + 2]), Q, new THREE.Vector3(s, s, s));
      inst.setMatrixAt(i, M);
      inst.setColorAt(i, col.setRGB(...lerp3(lo, hi, r)));
    });
    this.lHeads = inst;
    this.root.add(inst);
  }

  Eprep(st, planes) {
    if (this.eMesh) { this.root.remove(this.eMesh); this.eMesh.material.dispose(); this.eMesh.dispose(); this.eMesh = null; }
    this.E = null;
    if (!st.anim) return;
    const Er = this.D.arr(`${st.i}_E_re`), Ei = this.D.arr(`${st.i}_E_im`), sel = this.pointsWhere(st.where);
    let emax = 1e-30;
    for (const n of sel) emax = Math.max(emax, Math.hypot(Math.hypot(Er[3 * n], Ei[3 * n]), Math.hypot(Er[3 * n + 1], Ei[3 * n + 1]), Math.hypot(Er[3 * n + 2], Ei[3 * n + 2])));
    this.eMesh = new THREE.InstancedMesh(this.arrowGeo, new THREE.MeshLambertMaterial({ clippingPlanes: planes }), sel.length);
    this.E = { Er, Ei, sel, emax };
    this.root.add(this.eMesh);
    this.drawE();
  }

  drawE() {
    const { Er, Ei, sel, emax } = this.E, c = Math.cos(this.phase), s = Math.sin(this.phase);
    const M = new THREE.Matrix4(), Q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0), dir = new THREE.Vector3(), sc = new THREE.Vector3(), col = new THREE.Color();
    const lo = [0.52, 0.72, 0.98], hi = [0.08, 0.22, 0.75];
    sel.forEach((n, i) => {
      const e = [0, 1, 2].map((d) => Er[3 * n + d] * c - Ei[3 * n + d] * s), mag = Math.hypot(...e), r = mag / emax;
      dir.set(...e);
      if (mag > 0) dir.normalize(); else dir.copy(up);
      Q.setFromUnitVectors(up, dir);
      if (r < 0.03) sc.set(0, 0, 0); else sc.set(this.spacing * 1.3, this.spacing * 1.5 * r, this.spacing * 1.3);
      const p = this.vpos[n];
      M.compose(new THREE.Vector3(p[0] - dir.x * sc.y / 2, p[1] - dir.y * sc.y / 2, p[2] - dir.z * sc.y / 2), Q, sc);
      this.eMesh.setMatrixAt(i, M);
      this.eMesh.setColorAt(i, col.setRGB(...lerp3(lo, hi, r)));
    });
    this.eMesh.instanceMatrix.needsUpdate = true;
    if (this.eMesh.instanceColor) this.eMesh.instanceColor.needsUpdate = true;
  }

  legendHtml(st) {
    const lo = st.scale === "log" ? this.hi * 10 ** -DECADES : 0;
    const a = this.abs, u = a ? QTY[a].unit : "%/mm³", f = (v) => (a ? tickLabel(v, this.hi) : pct(v * 100));
    this.legend.innerHTML = `${st.heat ? `<div class="f3-cb"><b>${a ? QTY[a].label : "Absorbed power"}</b><span>${f(this.hi)} ${u}</span><i style="background:${gradientCss(st.cmap)}"></i><span>${lo ? f(lo) : "0"} ${u}</span><small>${st.scale === "log" ? "log scale" : "linear"} · ${a ? `${this.D.meta.fields.P_ref_W} W incident${st.cmax === "p99" ? " · top 1 % clipped" : ""}` : "of the incident power"}</small></div>` : ""}
      ${st.arrows ? `<div class="f3-key"><i style="background:linear-gradient(90deg,#FAB840,#9E0D1A)"></i>Power flow S (arrow length ∝ √|S|, max ${(this.smax ?? 0).toFixed(2)} × incident)</div>` : ""}
      ${st.lines ? `<div class="f3-key"><i style="background:linear-gradient(90deg,#DBE0EA,#DB2933)"></i>Flow line: power left (red = all, grey = absorbed)</div>` : ""}
      ${st.anim ? `<div class="f3-key"><i style="background:linear-gradient(90deg,#85B8FA,#1438BF)"></i>E(t), length ∝ |E| (max ${(this.E?.emax ?? 0).toFixed(2)} × incident peak)</div>` : ""}`;
  }

  // the wave coming from the top and the sample upright (z down on the screen), seen from above a corner
  uprightView() {
    const [x0, y0] = [0, 0], [x1, y1] = this.extent, t = this.t;
    const c = new THREE.Vector3((x0 + x1) / 2, (y0 + y1) / 2, t / 2);
    const r = Math.hypot(x1 - x0, y1 - y0, t) / 2;
    this.camera.up.set(0, 0, -1);
    this.controls.dispose();
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.camera.position.copy(c).add(new THREE.Vector3(-0.85, -1.3, -1.0).normalize().multiplyScalar(r * 3.7));
    this.camera.near = r / 100; this.camera.far = r * 80;
    this.camera.updateProjectionMatrix();
    this.controls.target.copy(c);
    this.dirty = true;
  }

  // the current view at w x h on white, coloured by quantity q, without the guide outline, arrows or lines
  renderTo(w, h, q) {
    const st = f3State;
    const tmp = { ...st, qty: q, keep: 100, arrows: false, lines: false, anim: false, heat: true };
    this.update(tmp);
    const hidden = this.root.children.filter((o) => o.visible && o !== this.surf && o !== this.plate && o !== this.capMesh);
    hidden.forEach((o) => { o.visible = false; });
    const pr = this.renderer.getPixelRatio(), size = new THREE.Vector2();
    this.renderer.getSize(size);
    this.renderer.setPixelRatio(1);
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
    this.renderer.setClearColor(0xffffff, 1);
    this.renderer.render(this.scene, this.camera);
    const out = Object.assign(document.createElement("canvas"), { width: w, height: h });
    const ctx = out.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(this.renderer.domElement, 0, 0);
    if (isBlank(ctx, w, h)) this.blank = true;                  // a hidden or minimised window draws nothing
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.setPixelRatio(pr);
    this.renderer.setSize(size.x, size.y, false);
    this.camera.aspect = size.x / size.y; this.camera.updateProjectionMatrix();
    hidden.forEach((o) => { o.visible = true; });
    this.update(st);
    return out;
  }

  // the publication figure as a PNG blob; WebGL draws nothing while the window is hidden, so a blank 3-D panel is
  // drawn again a moment later and, still blank, reported instead of saved (timers, not animation frames: those
  // never fire in a hidden window)
  async figure(st, label) {
    const his = {}, norms = {};
    for (const q of ["loss", "E", "H"]) { his[q] = this.hiFor(q, st); norms[q] = this.normFor(his[q], st.scale); }
    for (let attempt = 0; attempt < 3; attempt++) {
      if (attempt) await new Promise((r) => setTimeout(r, 700));
      this.blank = false;
      const blob = await publicationFigure(this.D, st.i, this, { cmap: st.cmap, his, norms, dpi: 300, label });
      if (!this.blank) return blob;
    }
    throw new Error("The 3-D view could not be drawn (the window was hidden or minimised). Keep ShapeSpro visible and try again.");
  }

  // the scene as it is shown (arrows, lines, cut, plate), at w x h on white, seen from preset `view` (SNAP_DIR) or
  // from the current camera; the camera is put back afterwards
  shot(w, h, view) {
    const cam = this.camera, saved = { pos: cam.position.clone(), up: cam.up.clone(), q: cam.quaternion.clone(), aspect: cam.aspect };
    const v = SNAP_DIR[view];
    if (v) {                                                  // the sample's box filling the image, with a margin
      const [x1, y1] = this.extent, t = this.t;
      const c = new THREE.Vector3(x1 / 2, y1 / 2, t / 2), dir = new THREE.Vector3(...v.dir).normalize();
      const right = new THREE.Vector3().crossVectors(new THREE.Vector3(...v.up), dir).normalize(), up = new THREE.Vector3().crossVectors(dir, right);
      let hw = 0, hh = 0, hd = 0;
      for (const cx of [0, x1]) for (const cy of [0, y1]) for (const cz of [0, t]) {
        const p = new THREE.Vector3(cx, cy, cz).sub(c);
        hw = Math.max(hw, Math.abs(p.dot(right))); hh = Math.max(hh, Math.abs(p.dot(up))); hd = Math.max(hd, Math.abs(p.dot(dir)));
      }
      const tan = Math.tan((cam.fov * Math.PI) / 360), dist = hd + 1.2 * Math.max(hh / tan, hw / (tan * (w / h)));
      cam.up.copy(up);
      cam.position.copy(c).addScaledVector(dir, dist);
      cam.lookAt(c);
    } else cam.lookAt(this.controls.target);                  // as the orbit controls aim it (also before their first update)
    const pr = this.renderer.getPixelRatio(), size = new THREE.Vector2();
    this.renderer.getSize(size);
    this.renderer.setPixelRatio(1);
    this.renderer.setSize(w, h, false);
    cam.aspect = w / h; cam.updateProjectionMatrix();
    this.renderer.setClearColor(0xffffff, 1);
    this.renderer.render(this.scene, cam);
    const out = Object.assign(document.createElement("canvas"), { width: w, height: h });
    const ctx = out.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(this.renderer.domElement, 0, 0);
    const blank = isBlank(ctx, w, h);
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.setPixelRatio(pr);
    this.renderer.setSize(size.x, size.y, false);
    cam.position.copy(saved.pos); cam.up.copy(saved.up); cam.quaternion.copy(saved.q);
    cam.aspect = saved.aspect; cam.updateProjectionMatrix();
    this.dirty = true;
    return { canvas: out, blank };
  }

  // the colour bar of the view on screen (as in its legend), drawn on a canvas at x, y with height h
  snapBar(g, st, x, y, h, fs) {
    const lo = st.scale === "log" ? this.hi * 10 ** -DECADES : 0, a = this.abs;
    const f = (val) => (a ? tickLabel(val, this.hi) : pct(val * 100)), u = a ? QTY[a].unit : "%/mm³", bw = fs * 1.3;
    const grd = g.createLinearGradient(0, y + h, 0, y);
    for (let i = 0; i <= 20; i++) grd.addColorStop(i / 20, `rgb(${CMAPS[st.cmap](i / 20).map((c) => Math.round(c * 255)).join(",")})`);
    g.fillStyle = "#111"; g.font = `bold ${fs}px Arial, Helvetica, sans-serif`; g.textAlign = "left"; g.textBaseline = "bottom";
    g.fillText(a ? QTY[a].label : "Absorbed power", x, y - fs * 2.1);
    g.font = `${fs * 0.85}px Arial, Helvetica, sans-serif`;
    g.fillText(`${u} · ${st.scale === "log" ? "log scale" : "linear"}`, x, y - fs * 0.9);
    g.fillStyle = grd; g.fillRect(x, y, bw, h);
    g.strokeStyle = "#333"; g.lineWidth = Math.max(1, fs / 14); g.strokeRect(x, y, bw, h);
    g.fillStyle = "#111"; g.font = `${fs * 0.9}px Arial, Helvetica, sans-serif`; g.textBaseline = "middle";
    g.fillText(f(this.hi), x + bw + fs * 0.4, y);
    g.fillText(lo ? f(lo) : "0", x + bw + fs * 0.4, y + h);
  }

  // PNG blob: one view, or a 2 x 2 sheet of four, on white, with the colour bar and a caption
  async snapshot(st, view = "current", res = 2, caption = "") {
    const views = view === "sheet" ? ["iso", "front", "side", "top"] : [view];
    const cw = this.el.clientWidth || 800, ch = this.el.clientHeight || 600;
    const k = Math.min(res, 4096 / (cw * (views.length > 1 ? 2 : 1)));
    const tw = Math.round(cw * k), th = Math.round(view === "current" ? ch * k : tw * 0.75),     // preset angles: a 4:3 frame
          fs = Math.round(14 * k), pad = Math.round(fs * 1.2);
    const cols = views.length > 1 ? 2 : 1, rows = views.length > 1 ? 2 : 1;
    const titleH = views.length > 1 ? Math.round(fs * 1.8) : 0, barW = st.heat ? Math.round(fs * 11) : 0;
    const W = pad + cols * (tw + pad) + barW, H = pad + rows * (titleH + th + pad) + (caption ? Math.round(fs * 1.6) : 0);
    const cv = Object.assign(document.createElement("canvas"), { width: W, height: H });
    const g = cv.getContext("2d");
    g.fillStyle = "#fff"; g.fillRect(0, 0, W, H);
    for (let attempt = 0; attempt < 3; attempt++) {           // WebGL draws nothing in a hidden window: wait, try again
      if (attempt) await new Promise((r) => setTimeout(r, 700));
      let blank = false;
      views.forEach((v, n) => {
        const x = pad + (n % cols) * (tw + pad), y = pad + Math.floor(n / cols) * (titleH + th + pad);
        const s = this.shot(tw, th, v);
        blank ||= s.blank;
        g.fillStyle = "#fff"; g.fillRect(x, y, tw, titleH + th);
        if (titleH) {
          g.fillStyle = "#111"; g.font = `bold ${fs}px Arial, Helvetica, sans-serif`; g.textAlign = "left"; g.textBaseline = "top";
          g.fillText(SNAP_DIR[v]?.name || "Current view", x, y);
        }
        g.drawImage(s.canvas, x, y + titleH);
      });
      if (!blank) break;
      if (attempt === 2) throw new Error("The 3-D view could not be drawn (the window was hidden or minimised). Keep ShapeSpro visible and try again.");
    }
    if (barW) this.snapBar(g, st, W - barW + fs * 0.8, pad + titleH + fs * 3.6, Math.min(rows * (titleH + th + pad) - titleH - fs * 5, fs * 22), fs);
    if (caption) { g.fillStyle = "#555"; g.font = `${fs * 0.85}px Arial, Helvetica, sans-serif`; g.textAlign = "left"; g.textBaseline = "bottom"; g.fillText(caption, pad, H - fs * 0.4); }
    const blob = await new Promise((r) => cv.toBlob(r, "image/png"));
    return pngWithDpi(blob, Math.round(96 * k));
  }
}
