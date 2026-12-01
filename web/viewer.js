// ShapeSpro 3D viewport (three.js), light theme.
//
// The scene is a stack of parts along z (the wave direction). Each part is one loaded shape,
// split into bodies; every body is drawn in its material's colour. "cell" mode shows the
// active part on its own, "guide" mode the whole stack inside the waveguide with its ports.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const TEAL = 0x0D9488, VIOLET = 0x7C3AED, EDGE = 0x475569, HIDDEN = 0x94A3B8;

// Copies of a unit cell drawn in the guide view: all of them, or a corner patch that keeps the
// scene within a copy and triangle budget (millions of instances exhaust the browser's memory).
const MAX_COPIES = 20000, MAX_TRIANGLES = 6e6;
function tilePatch(nx, ny, nz, trisPerCell) {
  const cap = Math.max(1, Math.min(MAX_COPIES, Math.floor(MAX_TRIANGLES / Math.max(trisPerCell, 1))));
  const s = [nx, ny, nz];
  while (s[0] * s[1] * s[2] > cap) {
    const i = s.indexOf(Math.max(...s));
    s[i] = Math.max(1, Math.floor(s[i] * 0.8));
  }
  return s;
}

export class Viewer {
  constructor(host) {
    this.host = host;
    this.mode = "cell";
    this.wire = false;
    this.scene_ = null;               // {parts: [...], active, settings}
    this.cache = new Map();           // shape id -> {cell: [geometry per body], inst: [...]}
    this.mats = new Map();            // "color|clip" -> material
    this.labels = [];
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(window.devicePixelRatio);
    this.renderer.localClippingEnabled = true;
    this.renderer.autoClear = false;
    host.prepend(this.renderer.domElement);
    this.labelLayer = document.createElement("div");
    this.labelLayer.className = "vp-labels";
    host.appendChild(this.labelLayer);

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(32, 1, 0.01, 5000);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0xaebdd2, 1.15));
    const d1 = new THREE.DirectionalLight(0xffffff, 1.35); d1.position.set(2, 4, 3); this.scene.add(d1);
    const d2 = new THREE.DirectionalLight(0xdbe9ff, 0.45); d2.position.set(-3, -1, -2); this.scene.add(d2);
    this.group = new THREE.Group();
    this.scene.add(this.group);

    // axis gizmo (bottom-left inset)
    this.gScene = new THREE.Scene();
    this.gCam = new THREE.OrthographicCamera(-1.6, 1.6, 1.6, -1.6, 0.1, 10);
    const ax = (v, c) => { const g = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), v]); return new THREE.Line(g, new THREE.LineBasicMaterial({ color: c })); };
    this.gScene.add(ax(new THREE.Vector3(1, 0, 0), 0xEF4444), ax(new THREE.Vector3(0, 1, 0), 0x10B981), ax(new THREE.Vector3(0, 0, 1), 0x3B82F6));

    new ResizeObserver(() => this.resize()).observe(host);
    const loop = () => { requestAnimationFrame(loop); this.render(); };
    loop();
  }

  get hasShape() { return !!(this.scene_ && this.scene_.parts.length && this.scene_.parts.every((p) => this.cache.has(p.id))); }

  resize() {
    const w = this.host.clientWidth, h = this.host.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  render() {
    this.controls.update();
    const r = this.renderer, w = this.host.clientWidth, h = this.host.clientHeight;
    if (!w || !h) return;
    r.setScissorTest(false);
    r.setViewport(0, 0, w, h);
    r.clear();
    r.render(this.scene, this.camera);
    if (this.hasShape && this.mode === "cell") {          // gizmo, bottom-left
      const s = 84;
      this.gCam.position.copy(this.camera.position).sub(this.controls.target).setLength(4);
      this.gCam.lookAt(0, 0, 0);
      r.setScissorTest(true);
      r.setScissor(14, 14, s, s);
      r.setViewport(14, 14, s, s);
      r.clearDepth();
      r.render(this.gScene, this.gCam);
      r.setScissorTest(false);
    }
    this.placeLabels(w, h);
  }

  placeLabels(w, h) {
    const v = new THREE.Vector3();
    for (const L of this.labels) {
      if (L.gizmo) {
        v.copy(L.pos).applyMatrix4(this.gCam.matrixWorldInverse).applyMatrix4(this.gCam.projectionMatrix);
        L.el.style.left = 14 + (v.x * 0.5 + 0.5) * 84 + "px";
        L.el.style.top = h - 14 - (v.y * 0.5 + 0.5) * 84 + "px";
        continue;
      }
      v.copy(L.pos).project(this.camera);
      const hidden = v.z > 1;
      L.el.style.display = hidden ? "none" : "";
      L.el.style.left = (v.x * 0.5 + 0.5) * w + (L.dx || 0) + "px";
      L.el.style.top = (-v.y * 0.5 + 0.5) * h + (L.dy || 0) + "px";
    }
  }

  label(text, pos, cls, dx = 0, dy = 0, gizmo = false) {
    const el = document.createElement("div");
    el.className = "vp-label " + (cls || "");
    el.textContent = text;
    this.labelLayer.appendChild(el);
    this.labels.push({ el, pos, dx, dy, gizmo });
  }

  clear() {
    const keep = new Set([...this.cache.values()].flatMap((c) => [...c.cell, ...c.inst]));
    while (this.group.children.length) {
      const c = this.group.children.pop();
      if (c.geometry && !keep.has(c.geometry)) c.geometry.dispose();
      if (c.material && ![...this.mats.values()].includes(c.material)) c.material.dispose?.();
    }
    this.labels.forEach((L) => L.el.remove());
    this.labels = [];
  }

  // ---------------------------------------------------------------- shapes
  /** Geometry of one shape: float32 triangle buffers (mm) and uint8 body labels per triangle. */
  addShape(id, cellBuf, cellLab, instBuf, instLab) {
    this.dropShape(id);
    const split = (buf, lab) => {
      const pos = new Float32Array(buf), labels = new Uint8Array(lab);
      let nb = 1;
      for (let i = 0; i < labels.length; i++) if (labels[i] + 1 > nb) nb = labels[i] + 1;
      const counts = new Array(nb).fill(0);
      for (let i = 0; i < labels.length; i++) counts[labels[i]]++;
      const out = counts.map((c) => new Float32Array(c * 9)), at = new Array(nb).fill(0);
      for (let i = 0; i < labels.length; i++) {
        const b = labels[i];
        out[b].set(pos.subarray(i * 9, i * 9 + 9), at[b]);
        at[b] += 9;
      }
      return out.map((p) => {
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.BufferAttribute(p, 3));
        g.computeVertexNormals();
        return g;
      });
    };
    this.cache.set(id, { cell: split(cellBuf, cellLab), inst: split(instBuf, instLab) });
  }

  dropShape(id) {
    const c = this.cache.get(id);
    if (!c) return;
    [...c.cell, ...c.inst].forEach((g) => g.dispose());
    this.cache.delete(id);
  }

  /** scene: {parts: [{id, cell_mm, placement, fit, cells_thick, air_before_mm, colors: [css per body], fill: css|null}],
   *          active, settings}. Parts whose geometry is not cached yet are skipped. */
  setScene(scene, refit = false) {
    const changed = !this.scene_ || this.scene_.parts.map((p) => p.id).join() !== scene.parts.map((p) => p.id).join()
      || this.scene_.active !== scene.active;
    this.scene_ = scene;
    this.build(refit || changed);
  }

  unload() { this.scene_ = null; this.clear(); }

  setMode(mode) { if (mode !== this.mode) { this.mode = mode; this.build(true); } }
  setWire(on) { this.wire = on; this.mats.forEach((m) => { if (!m.transparent) m.wireframe = on; }); }

  mat(color, clip) {
    const key = `${color}|${clip ? clip.join(",") : ""}`;
    if (!this.mats.has(key)) {
      const m = new THREE.MeshStandardMaterial({ color: new THREE.Color(color), roughness: 0.62, metalness: 0.0, side: THREE.DoubleSide });
      if (clip) m.clippingPlanes = [new THREE.Plane(new THREE.Vector3(-1, 0, 0), clip[0]), new THREE.Plane(new THREE.Vector3(0, -1, 0), clip[1])];
      m.wireframe = this.wire;
      this.mats.set(key, m);
    }
    return this.mats.get(key);
  }

  fillBox(x0, y0, z0, dx, dy, dz, color, opacity = 0.16) {
    const box = new THREE.Mesh(new THREE.BoxGeometry(dx, dy, dz),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(color), transparent: true, opacity, depthWrite: false }));
    box.position.set(x0 + dx / 2, y0 + dy / 2, z0 + dz / 2);
    this.group.add(box);
  }

  lines(points, color, opts = {}) {
    const g = new THREE.BufferGeometry().setFromPoints(points);
    const m = opts.dash ? new THREE.LineDashedMaterial({ color, dashSize: opts.dash, gapSize: opts.dash, transparent: true, opacity: opts.opacity ?? 1 })
      : new THREE.LineBasicMaterial({ color, transparent: (opts.opacity ?? 1) < 1, opacity: opts.opacity ?? 1 });
    const l = new THREE.LineSegments(g, m);
    if (opts.dash) l.computeLineDistances();
    this.group.add(l);
    return l;
  }

  build(refit) {
    this.clear();
    if (!this.hasShape) return;
    if (this.mode === "cell") this.buildCell(); else this.buildGuide();
    if (refit) this.fit();
  }

  buildCell() {
    const part = this.scene_.parts[this.scene_.active] || this.scene_.parts[0];
    const [cx, cy, cz] = part.cell_mm;
    this.cache.get(part.id).cell.forEach((g, b) => this.group.add(new THREE.Mesh(g, this.mat(part.colors[b] || part.colors[0]))));
    if (part.fill) this.fillBox(0, 0, 0, cx, cy, cz, part.fill);
    const V = (x, y, z) => new THREE.Vector3(x * cx, y * cy, z * cz);
    const E = (a, b) => [V(...a), V(...b)];
    const vis = [[[1, 0, 0], [1, 1, 0]], [[0, 1, 0], [1, 1, 0]], [[1, 0, 0], [1, 0, 1]], [[0, 1, 0], [0, 1, 1]], [[1, 1, 0], [1, 1, 1]],
      [[0, 0, 1], [1, 0, 1]], [[0, 0, 1], [0, 1, 1]], [[1, 0, 1], [1, 1, 1]], [[0, 1, 1], [1, 1, 1]]];
    this.lines(vis.flatMap(([a, b]) => E(a, b)), EDGE, { opacity: 0.85 });
    this.lines([[[0, 0, 0], [1, 0, 0]], [[0, 0, 0], [0, 1, 0]], [[0, 0, 0], [0, 0, 1]]].flatMap(([a, b]) => E(a, b)), HIDDEN, { dash: cx * 0.03 });
    const f = (v) => v.toFixed(3);
    this.label(`x ${f(cx)} mm`, V(0.5, 0, 1), "", 0, 20);
    this.label(`y ${f(cy)} mm`, V(1, 0.5, 1), "", 44, 0);
    this.label(`z ${f(cz)} mm`, V(1, 0, 0.5), "", 34, 12);
    this.label("X", new THREE.Vector3(1.35, 0, 0), "ax-x", 0, 0, true);
    this.label("Y", new THREE.Vector3(0, 1.35, 0), "ax-y", 0, 0, true);
    this.label("Z", new THREE.Vector3(0, 0, 1.35), "ax-z", 0, 0, true);
  }

  // Plane-wave (Floquet) study: the unit cell repeated 3 x 3 (standing for the infinite array), the
  // stack along z, the metal plate behind it when metal-backed, and one arrow per incidence angle.
  buildGuide() {
    const s = this.scene_.settings;
    const a = s.a_mm, b = s.b_mm, gap = s.gap_mm;
    const P = (x, y, z) => new THREE.Vector3(x, y, z);
    const box = (z0, z1, x0 = 0, x1 = a, y0 = 0, y1 = b) => [P(x0, y0, z0), P(x1, y0, z0), P(x1, y0, z0), P(x1, y1, z0), P(x1, y1, z0), P(x0, y1, z0), P(x0, y1, z0), P(x0, y0, z0),
      P(x0, y0, z1), P(x1, y0, z1), P(x1, y0, z1), P(x1, y1, z1), P(x1, y1, z1), P(x0, y1, z1), P(x0, y1, z1), P(x0, y0, z1),
      P(x0, y0, z0), P(x0, y0, z1), P(x1, y0, z0), P(x1, y0, z1), P(x1, y1, z0), P(x1, y1, z1), P(x0, y1, z0), P(x0, y1, z1)];
    let z = 0;
    const bounds = [];
    // infinite-array model (one unit cell, Floquet ports at the TE10 angle): the array fills the opening and goes on
    // beyond the walls, which mirror it; "whole cells" scales the cell so that a whole number of cells fills the guide
    const unit = !!s.floquet_guide;
    let solved = null;
    this.scene_.parts.forEach((part, k) => {
      let [cx, cy, cz] = part.cell_mm;
      const kx = unit && s.floquet_fit === "whole" && part.placement !== "object" ? a / Math.max(1, Math.round(a / cx)) / cx : 1;
      const ky = unit && s.floquet_fit === "whole" && part.placement !== "object" ? b / Math.max(1, Math.round(b / cy)) / cy : 1;
      cx *= kx; cy *= ky;
      const geo = this.cache.get(part.id) || { cell: [], inst: [] };      // not loaded yet: outline only
      if (k) z += part.air_before_mm || 0;
      const obj = part.placement === "object", fill = part.fit === "fill";
      const t = obj ? cz : part.cells_thick * cz;
      try {
        if (obj) {                      // one whole object: centred at real size, or stretched over the opening
          const sx = fill ? a / cx : 1, sy = fill ? b / cy : 1, ox = fill ? 0 : (a - cx) / 2, oy = fill ? 0 : (b - cy) / 2;
          geo.cell.forEach((g, i) => {
            const one = new THREE.Mesh(g, this.mat(part.colors[i] || part.colors[0], [a, b]));
            one.scale.set(sx, sy, 1);
            one.position.set(ox, oy, z);
            this.group.add(one);
          });
          if (part.fill) this.fillBox(ox, oy, z, cx * sx, cy * sy, t, part.fill);
        } else {                        // periodic unit cell tiled over the opening and through the thickness
          // where the lattice starts: a cell corner on the x = 0, y = 0 walls, or a cell centred in the guide
          const cen = !unit && s.lattice_align === "centre", wrap = (v, c) => ((v % c) + c) % c;
          const ox = cen ? wrap(a / 2 - cx / 2, cx) : 0, oy = cen ? wrap(b / 2 - cy / 2, cy) : 0;
          const x0s = ox > 1e-9 ? ox - cx : 0, y0s = oy > 1e-9 ? oy - cy : 0;
          const nx = Math.ceil((a - x0s) / cx - 1e-6), ny = Math.ceil((b - y0s) / cy - 1e-6), nz = part.cells_thick;
          // Tiny cells (or a file read in the wrong unit) would need millions of copies: draw a corner
          // patch of real cells within the budget, and the slab outline for the rest.
          const [sx, sy, sz] = tilePatch(nx, ny, nz, geo.inst.reduce((s, g) => s + g.attributes.position.count / 3, 0));
          const m = new THREE.Matrix4();
          geo.inst.forEach((g, i) => {
            const inst = new THREE.InstancedMesh(g, this.mat(part.colors[i] || part.colors[0], [a, b]), sx * sy * sz);
            let n = 0;
            for (let ix = 0; ix < sx; ix++) for (let iy = 0; iy < sy; iy++) for (let iz = 0; iz < sz; iz++) {
              m.makeScale(kx, ky, 1).setPosition(x0s + ix * cx, y0s + iy * cy, z + iz * cz);
              inst.setMatrixAt(n++, m);
            }
            this.group.add(inst);
          });
          if (sx * sy * sz < nx * ny * nz) {
            this.fillBox(0, 0, z, a, b, t, part.colors[0] || "#CBD5E1", 0.12);
            this.label(`showing ${(sx * sy * sz).toLocaleString("en-US")} of ${(nx * ny * nz).toLocaleString("en-US")} cells`,
              new THREE.Vector3(a, b, z + t / 2), "dim", 0, -12);
          }
          if (part.fill) this.fillBox(0, 0, z, a, b, t, part.fill);
          if (unit && !solved) solved = { cx, cy, z, t, ix: Math.max(0, Math.floor(a / cx / 2 - 0.5)), iy: 0 };
        }
      } catch (e) {                   // one part must not blank the whole scene
        console.error("ShapeSpro viewer: part", k + 1, e);
        this.fillBox(0, 0, z, a, b, t, "#F87171", 0.12);
      }
      bounds.push([z, z + t]);
      z += t;
    });
    // one-port: the guide ends in a metal short right behind the sample (no gap, no port 2)
    const one = s.ports === 1, t = z, zEnd = one ? t : t + gap;
    const walls = new THREE.Mesh(new THREE.BoxGeometry(a, b, zEnd + gap), new THREE.MeshBasicMaterial({ color: 0x3B9BF6, transparent: true, opacity: 0.05, side: THREE.BackSide, depthWrite: false }));
    walls.position.set(a / 2, b / 2, (zEnd - gap) / 2);
    this.group.add(walls);
    this.lines(box(-gap, zEnd), EDGE, { opacity: 0.8 });
    bounds.forEach(([z0, z1], k) => this.lines(box(z0, z1), k === this.scene_.active && bounds.length > 1 ? TEAL : 0x1E3A5F,
      { opacity: k === this.scene_.active && bounds.length > 1 ? 0.9 : 0.55 }));
    if (one) {
      const plate = new THREE.Mesh(new THREE.BoxGeometry(a * 1.06, b * 1.06, Math.max(a, b) * 0.025),
        new THREE.MeshStandardMaterial({ color: 0x9CA3AF, metalness: 0.6, roughness: 0.35 }));
      plate.position.set(a / 2, b / 2, t + Math.max(a, b) * 0.0125);
      this.group.add(plate);
    }
    for (const [zz, col] of one ? [[-gap, TEAL]] : [[-gap, TEAL], [t + gap, VIOLET]]) {
      const p = new THREE.Mesh(new THREE.PlaneGeometry(a, b), new THREE.MeshBasicMaterial({ color: col === TEAL ? 0x2EE6D6 : 0x8B5CF6, transparent: true, opacity: 0.16, side: THREE.DoubleSide, depthWrite: false }));
      p.position.set(a / 2, b / 2, zz);
      this.group.add(p);
      this.lines([P(0, 0, zz), P(a, 0, zz), P(a, 0, zz), P(a, b, zz), P(a, b, zz), P(0, b, zz), P(0, b, zz), P(0, 0, zz)], col);
    }
    if (!unit && s.wg_symmetry !== "off") {   // whole sample: the symmetry planes the run is expected to cut along
      const per = this.scene_.parts.filter((p) => p.placement !== "object");
      const tile = (n) => Math.abs(n - Math.round(n)) < 4e-3 * Math.max(n, 1), cen = s.lattice_align === "centre";
      const sx = s.wg_symmetry !== "y" && (cen || per.every((p) => tile(a / p.cell_mm[0])));
      const sy = s.wg_symmetry !== "x" && (cen || per.every((p) => tile(b / p.cell_mm[1])));
      const AMBER = 0xD97706;
      if (sx) {
        this.lines([P(a / 2, 0, -gap), P(a / 2, 0, zEnd), P(a / 2, b, -gap), P(a / 2, b, zEnd), P(a / 2, 0, -gap), P(a / 2, b, -gap),
          P(a / 2, 0, zEnd), P(a / 2, b, zEnd)], AMBER, { opacity: 0.9 });
        this.label("x = a/2: PMC symmetry plane", P(a / 2, b, zEnd), "dim", 0, -32);
      }
      if (sy) {
        this.lines([P(0, b / 2, -gap), P(0, b / 2, zEnd), P(a, b / 2, -gap), P(a, b / 2, zEnd), P(0, b / 2, -gap), P(a, b / 2, -gap),
          P(0, b / 2, zEnd), P(a, b / 2, zEnd)], AMBER, { opacity: 0.9 });
        this.label("y = b/2: PEC symmetry plane", P(a, b / 2, zEnd), "dim", 0, 14);
      }
      if (sx || sy) {
        const q = new THREE.Mesh(new THREE.BoxGeometry(sx ? a / 2 : a, sy ? b / 2 : b, zEnd + gap),
          new THREE.MeshBasicMaterial({ color: AMBER, transparent: true, opacity: 0.05, depthWrite: false }));
        q.position.set((sx ? a / 2 : a) / 2, (sy ? b / 2 : b) / 2, (zEnd - gap) / 2);
        this.group.add(q);
        this.label(`solved: ${sx && sy ? "¼" : "½"} of the guide (if the cell is symmetric)`, P(sx ? a / 4 : a / 2, 0, -gap), "port1", 0, 18);
      }
    }
    if (unit) {
      if (solved) {                         // the one cell that is solved, and the array's continuation beyond the walls
        const { cx, cy, ix, iy } = solved, x0 = ix * cx, y0 = iy * cy;
        this.lines(box(solved.z, solved.z + solved.t, x0, x0 + cx, y0, y0 + cy), TEAL, { opacity: 1 });
        this.label("solved unit cell", P(x0 + cx / 2, y0 + cy, solved.z), "port1", 0, -14);
      }
      const ext = Math.max(a, b) * 0.45;
      for (const [x0, x1, y0, y1] of [[-ext, 0, 0, b], [a, a + ext, 0, b], [0, a, b, b + ext * 0.6], [0, a, -ext * 0.6, 0]]) {
        this.fillBox(x0, y0, 0, x1 - x0, y1 - y0, t, "#3B9BF6", 0.07);
        this.lines(box(0, t, x0, x1, y0, y1), 0x3B9BF6, { opacity: 0.25 });
      }
      this.label("mirrored by the walls → infinite array", P(a + ext / 2, b, t / 2), "dim", 0, -14);
      // TE10 = two plane waves at ±θ in the x-z plane (θ at the band centre)
      const fm = (s.f_min_ghz + s.f_max_ghz) / 2, sn = Math.min(1, 299.792458 / (2 * a * fm)), th = Math.asin(sn);
      const L = Math.min(gap, Math.max(a, b)) * 0.9, hit = P(a / 2, b / 2, 0);
      [1, -1].forEach((sg) => {
        const d = new THREE.Vector3(sg * Math.sin(th), 0, Math.cos(th));
        this.group.add(new THREE.ArrowHelper(d, hit.clone().sub(d.clone().multiplyScalar(L)), L * 0.95, TEAL, L * 0.1, L * 0.05));
      });
      const deg = (fg) => (Math.asin(Math.min(1, 299.792458 / (2 * a * fg))) * 180 / Math.PI).toFixed(1);
      this.label(`TE₁₀ = two plane waves at ±θ: ${deg(s.f_min_ghz)}° (${s.f_min_ghz} GHz) → ${deg(s.f_max_ghz)}° (${s.f_max_ghz} GHz)`,
        P(a / 2, b, -L * Math.cos(th)), "inc", 0, -16);
    } else this.group.add(new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), P(a / 2, b / 2, -gap - gap * 0.55), gap * 1.25, TEAL, gap * 0.13, gap * 0.07));
    // dimension bar under the guide (near edge x = 0, y = 0)
    const yd = -b * 0.28, ticks = [-gap, ...bounds.flatMap((bz) => bz), zEnd];
    const dim = [P(0, yd, -gap), P(0, yd, zEnd)];
    ticks.forEach((zz) => dim.push(P(0, yd - b * 0.05, zz), P(0, yd + b * 0.05, zz)));
    this.lines(dim, 0x4A5A78);
    this.label("Port 1 (incident)", P(a / 2, b, -gap), "port1", 0, -18);
    this.label(one ? "Metal short" : "Port 2", P(a / 2, b, zEnd), one ? "" : "port2", 0, -18);
    if (!unit) this.label("Incident TE₁₀", P(a / 2, b / 2, -gap - gap * 0.45), "inc", 0, -16);
    this.label(`${gap} mm air gap`, P(0, yd, -gap / 2), "", 0, 16);
    if (bounds.length > 1) bounds.forEach(([z0, z1], k) => this.label(`P${k + 1}`, P(0, yd, (z0 + z1) / 2), "dim", 0, -14));
    this.label(`${t.toFixed(3)} mm`, P(0, yd, t / 2), "dim", 0, 16);
    if (!one) this.label(`${gap} mm air gap`, P(0, yd, t + gap / 2), "", 0, 16);
  }

  fit() {
    if (!this.hasShape) return;
    const box = new THREE.Box3().setFromObject(this.group);
    if (box.isEmpty()) return;
    const c = box.getCenter(new THREE.Vector3());
    const r = box.getSize(new THREE.Vector3()).length() / 2;
    const st = this.scene_?.settings || {}, unit = !!st.floquet_guide;   // infinite-array model
    const dir = this.mode === "cell" ? new THREE.Vector3(1.25, 0.95, 1.55)
      : unit ? new THREE.Vector3(-0.75, 0.8, -1.2) : new THREE.Vector3(-1.0, 0.62, -0.12);
    const far = this.mode === "cell" ? 3.6 : unit ? 2.1 : 2.55;
    this.camera.position.copy(c).add(dir.normalize().multiplyScalar(r * far));
    this.camera.near = r / 100; this.camera.far = r * 60;
    this.camera.updateProjectionMatrix();
    this.controls.target.copy(c);
    this.controls.update();
  }

  snapshot(name) {
    this.render();
    const cv = this.renderer.domElement;
    const a = document.createElement("a");
    a.href = cv.toDataURL("image/png");
    a.download = name || `ShapeSpro_${this.mode}.png`;
    a.click();
    return { w: cv.width, h: cv.height };
  }
}
