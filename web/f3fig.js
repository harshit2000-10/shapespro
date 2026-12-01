// 3-D field figures: colour maps, the two cut planes as images, colour bars, and the publication figure
// (power loss · |E| · |H| side by side, each with the 3-D view, the X and Y cuts and a colour bar), saved as a
// PNG tagged with its resolution (pHYs) so a journal sees the dpi.

// ------------------------------------------------------------------ colour maps (t in 0..1 → [r, g, b] in 0..1)
const clamp = (x) => Math.min(1, Math.max(0, x));
const VIR = [[68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142], [31, 158, 137],
  [53, 183, 121], [109, 205, 89], [180, 222, 44], [253, 231, 37]];
export const CMAPS = {
  jet: (t) => { t = clamp(t); return [clamp(1.5 - Math.abs(4 * t - 3)), clamp(1.5 - Math.abs(4 * t - 2)), clamp(1.5 - Math.abs(4 * t - 1))]; },
  turbo: (t) => {                                           // Google's Turbo, polynomial fit (Mikhailov 2019)
    t = clamp(t);
    const r = 0.13572138 + t * (4.6153926 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))));
    const g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))));
    const b = 0.1066733 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))));
    return [clamp(r), clamp(g), clamp(b)];
  },
  viridis: (t) => {
    t = clamp(t) * (VIR.length - 1);
    const i = Math.min(Math.floor(t), VIR.length - 2), w = t - i;
    return VIR[i].map((c, k) => (c + (VIR[i + 1][k] - c) * w) / 255);
  },
};
export const CMAP_NAMES = { jet: "Jet", turbo: "Turbo", viridis: "Viridis" };
export const gradientCss = (name, dir = "to top") => `linear-gradient(${dir},${Array.from({ length: 11 }, (_, i) =>
  `rgb(${CMAPS[name](i / 10).map((x) => Math.round(x * 255)).join(",")})`).join(",")})`;

// ------------------------------------------------------------------ quantities
export const QTY = {
  loss: { label: "Power loss", sym: "Power Loss", unit: "W/m³", blob: "loss_W", plane: "loss" },
  E: { label: "|E|", sym: "|E|", unit: "V/m", blob: "E_mag", plane: "E" },
  H: { label: "|H|", sym: "|H|", unit: "A/m", blob: "H_mag", plane: "H" },
};

// colour-bar range of a quantity over the surface and both planes: {max, p99}
const RANGE = new Map();
export function rangeOf(D, k, q) {
  const key = `${D.id}|${k}|${q}`;
  if (RANGE.has(key)) return RANGE.get(key);
  const parts = [D.arr(`${k}_${QTY[q].blob}`), D.arr(`${k}_px_${QTY[q].plane}`), D.arr(`${k}_py_${QTY[q].plane}`)].filter(Boolean);
  const all = [];
  for (const a of parts) for (const v of a) if (Number.isFinite(v)) all.push(v);
  let max = 0;
  for (const v of all) if (v > max) max = v;
  const s = Float32Array.from(all).sort();
  const r = { max, p99: s.length ? s[Math.min(s.length - 1, Math.floor(0.99 * s.length))] : 0 };
  RANGE.set(key, r);
  return r;
}

// "nice" ticks from 0 to hi (linear) and their labels in the reference style (2.8e+05, 800, 3.6)
export function ticks(hi, n = 7) {
  if (!(hi > 0)) return [0];
  const raw = hi / n, p = 10 ** Math.floor(Math.log10(raw)), m = raw / p;
  const step = (m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10) * p;
  const out = [];
  for (let v = 0; v <= hi * (1 + 1e-9); v += step) out.push(+v.toPrecision(6));
  return out;
}
export const tickLabel = (v, hi) => (v === 0 ? "0" : hi >= 1e4 || hi < 0.01 ? v.toExponential(1).replace(/e([+-])(\d)$/, "e$10$2") : +v.toPrecision(3) + "");

// ------------------------------------------------------------------ cut planes
// an image of plane ax ("x": the y–z plane at x = a/2, "y": the x–z plane at y = b/2): columns along the
// plane, rows along z with the air in front at the top; NaN (outside the mesh: metal) grey
export function planeCanvas(D, k, ax, q, norm, cmap, pxPerMm = 12, cellsW = null) {
  const P = D.meta.fields.planes[ax], [nu, nz] = P.n, arr = D.arr(`${k}_p${ax}_${QTY[q].plane}`);
  // plane-wave runs: one cell, repeated across the panel (or across the cells shown: x = a/2 runs along y)
  const reps = cellsW ? cellsW[ax === "x" ? 1 : 0] : P.reps || 1, NU = nu * reps;
  const img = document.createElement("canvas");
  img.width = NU; img.height = nz;
  const g = img.getContext("2d"), id = g.createImageData(NU, nz);
  for (let iU = 0; iU < NU; iU++) for (let iz = 0; iz < nz; iz++) {
    const v = arr[(iU % nu) * nz + iz], o = (iz * NU + iU) * 4;
    const c = Number.isFinite(v) ? CMAPS[cmap](norm(v)) : [0.72, 0.74, 0.77];
    id.data[o] = c[0] * 255; id.data[o + 1] = c[1] * 255; id.data[o + 2] = c[2] * 255; id.data[o + 3] = 255;
  }
  g.putImageData(id, 0, 0);
  const u = P.u_mm, z = P.z_mm, du = (u[u.length - 1] - u[0]) * nu / Math.max(nu - 1, 1) * reps, dz = (z[z.length - 1] - z[0]) * nz / Math.max(nz - 1, 1);
  const out = document.createElement("canvas");
  out.width = Math.max(40, Math.round(du * pxPerMm)); out.height = Math.max(30, Math.round(dz * pxPerMm));
  const o = out.getContext("2d");
  o.imageSmoothingEnabled = true;
  o.drawImage(img, 0, 0, out.width, out.height);
  // the sample's faces (z = 0 and z = t), dashed
  const z0 = z[0] - dz / nz / 2, Y = (zz) => ((zz - z0) / dz) * out.height;
  o.setLineDash([6, 4]); o.strokeStyle = "rgba(255,255,255,0.85)"; o.lineWidth = Math.max(1, out.width / 400);
  for (const zz of [0, D.meta.thickness_mm]) { o.beginPath(); o.moveTo(0, Y(zz)); o.lineTo(out.width, Y(zz)); o.stroke(); }
  return out;
}

export const planeTitle = (D, ax) => {
  const P = D.meta.fields.planes[ax];
  return ax === "x" ? `X = ${P.at_mm.toFixed(2)} mm (y–z cut)` : `Y = ${P.at_mm.toFixed(2)} mm (x–z cut)`;
};

// ------------------------------------------------------------------ colour bar (canvas)
export function colorbar(g, x, y, w, h, cmap, hi, unit, fs) {
  const grd = g.createLinearGradient(0, y + h, 0, y);
  for (let i = 0; i <= 20; i++) grd.addColorStop(i / 20, `rgb(${CMAPS[cmap](i / 20).map((c) => Math.round(c * 255)).join(",")})`);
  g.fillStyle = grd; g.fillRect(x, y, w, h);
  g.strokeStyle = "#333"; g.lineWidth = Math.max(1, fs / 14); g.strokeRect(x, y, w, h);
  g.fillStyle = "#111"; g.font = `${fs}px Arial, Helvetica, sans-serif`; g.textBaseline = "middle"; g.textAlign = "left";
  for (const v of ticks(hi)) {
    const yy = y + h - (v / hi) * h;
    g.beginPath(); g.moveTo(x + w, yy); g.lineTo(x + w + fs * 0.35, yy); g.stroke();
    g.fillText(tickLabel(v, hi), x + w + fs * 0.5, yy);
  }
  g.textAlign = "right"; g.textBaseline = "bottom"; g.font = `${fs * 1.05}px Arial, Helvetica, sans-serif`;
  g.fillText(unit, x + w + fs * 3.6, y - fs * 0.4);
}

// ------------------------------------------------------------------ PNG with a resolution tag
const CRC = (() => { const t = new Uint32Array(256); for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; } return t; })();
function crc32(bytes) { let c = 0xFFFFFFFF; for (const b of bytes) c = CRC[(c ^ b) & 0xFF] ^ (c >>> 8); return (c ^ 0xFFFFFFFF) >>> 0; }
export async function pngWithDpi(blob, dpi) {
  const src = new Uint8Array(await blob.arrayBuffer());
  const ppm = Math.round(dpi / 0.0254);
  const chunk = new Uint8Array(21), dv = new DataView(chunk.buffer);
  dv.setUint32(0, 9); chunk.set([0x70, 0x48, 0x59, 0x73], 4);           // "pHYs"
  dv.setUint32(8, ppm); dv.setUint32(12, ppm); chunk[16] = 1;
  dv.setUint32(17, crc32(chunk.subarray(4, 17)));
  const at = 33;                                                        // after the signature (8) and IHDR (25)
  const out = new Uint8Array(src.length + 21);
  out.set(src.subarray(0, at)); out.set(chunk, at); out.set(src.subarray(at), at + 21);
  return new Blob([out], { type: "image/png" });
}

export function saveBlob(blob, name) {
  const url = URL.createObjectURL(blob);
  const a = Object.assign(document.createElement("a"), { href: url, download: name });
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

// ------------------------------------------------------------------ the publication figure
// view.renderTo(w, h, q) → a canvas of the 3-D view coloured by quantity q (the current camera); norms[q] the
// colour mapping, his[q] the colour-bar maxima. Columns: Power loss, |E|, |H|; rows: 3-D, X cut | Y cut.
export async function publicationFigure(D, k, view, opts) {
  const { cmap, his, norms, dpi = 300, label = "" } = opts;
  const qs = ["loss", "E", "H"], colW = 1100, pad = 40, fs = 30;
  const shot = 760, planeH = 330;
  const W = colW * 3 + pad * 4, H = pad + fs * 2.2 + shot + pad + fs * 1.6 + planeH + pad + fs * 1.4 + (label ? fs * 1.6 : 0);
  const cv = Object.assign(document.createElement("canvas"), { width: W, height: Math.round(H) });
  const g = cv.getContext("2d");
  g.fillStyle = "#fff"; g.fillRect(0, 0, W, H);
  for (let c = 0; c < 3; c++) {
    const q = qs[c], x0 = pad + c * (colW + pad), y0 = pad;
    // panel frame (dashed, as in many papers)
    g.setLineDash([10, 7]); g.strokeStyle = "#555"; g.lineWidth = 2;
    g.strokeRect(x0 - pad / 2, y0 - pad / 2, colW + pad, H - pad);
    g.setLineDash([]);
    g.fillStyle = "#111"; g.font = `bold ${fs * 1.25}px Arial, Helvetica, sans-serif`; g.textBaseline = "top"; g.textAlign = "left";
    g.fillText(QTY[q].sym, x0, y0);
    const img = view.renderTo(colW - 230, shot, q);
    g.drawImage(img, x0, y0 + fs * 2.2);
    colorbar(g, x0 + colW - 170, y0 + fs * 3.4, 34, shot - fs * 2.6, cmap, his[q], QTY[q].unit, fs * 0.8);
    // the two cuts, side by side
    const py = y0 + fs * 2.2 + shot + pad;
    const half = (colW - pad) / 2;
    ["x", "y"].forEach((ax, j) => {
      const pc = planeCanvas(D, k, ax, q, norms[q], cmap, 40, view.cellsW);
      const s = Math.min(half / pc.width, planeH / pc.height);
      const w = pc.width * s, h = pc.height * s, px = x0 + j * (half + pad) + (half - w) / 2;
      g.drawImage(pc, px, py + (planeH - h) / 2, w, h);
      g.strokeStyle = "#333"; g.lineWidth = 2; g.strokeRect(px, py + (planeH - h) / 2, w, h);
      g.fillStyle = "#111"; g.font = `${fs}px Arial, Helvetica, sans-serif`; g.textAlign = "center"; g.textBaseline = "top";
      g.fillText(ax === "x" ? "X = a/2" : "Y = b/2", x0 + j * (half + pad) + half / 2, py + planeH + fs * 0.4);
    });
  }
  if (label) { g.fillStyle = "#444"; g.font = `${fs * 0.75}px Arial, Helvetica, sans-serif`; g.textAlign = "left"; g.textBaseline = "bottom"; g.fillText(label, pad, H - 6); }
  const blob = await new Promise((r) => cv.toBlob(r, "image/png"));
  return pngWithDpi(blob, dpi);
}
