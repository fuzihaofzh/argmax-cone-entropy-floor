// Shared drawing code for the "fruit" picture of argmax cones (paper figure and interactive page).
// buildScene(THREE, D) adds everything to a scene; update(camera) refreshes the view-dependent parts.
export function buildScene(THREE, D, opts = {}) {
  const BLUE = 0x3a78ad, RED = 0xc85a48, GREY = 0x8e98a2, PURPLE = 0x7b4f9e, INK = 0x1f2a33;
  const V = a => new THREE.Vector3(...a);
  const VX = D.vertices.map(V);
  const scene = new THREE.Scene();
  scene.add(new THREE.AmbientLight(0xffffff, 0.9));
  const light = new THREE.DirectionalLight(0xffffff, 0.9); scene.add(light);
  const slerp = (a, b, s) => { const w = Math.acos(Math.min(1, Math.max(-1, a.dot(b)))); if (w < 1e-9) return a.clone();
    return a.clone().multiplyScalar(Math.sin((1 - s) * w) / Math.sin(w)).add(b.clone().multiplyScalar(Math.sin(s * w) / Math.sin(w))); };
  const arcPts = (a, b, n) => Array.from({length: n + 1}, (_, k) => slerp(a, b, k / n));
  const tri = (pts, mat, order) => {
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pts.flatMap(p => p.toArray()), 3));
    g.computeVertexNormals(); const m = new THREE.Mesh(g, mat); m.renderOrder = order; scene.add(m); return m; };
  const line = (pts, mat, order) => { const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), mat);
    if (mat.isLineDashedMaterial) l.computeLineDistances(); l.renderOrder = order; scene.add(l); return l; };
  const O = new THREE.Vector3();

  // sphere silhouette disc + outline (view dependent)
  const disc = new THREE.Mesh(new THREE.CircleGeometry(1, 96), new THREE.MeshBasicMaterial({color: 0xeef1f4, transparent: true, opacity: 0.55, side: THREE.DoubleSide}));
  disc.renderOrder = 0; scene.add(disc);
  const rim = new THREE.Line(new THREE.BufferGeometry().setFromPoints(Array.from({length: 129}, (_, k) =>
    new THREE.Vector3(Math.cos(2 * Math.PI * k / 128), Math.sin(2 * Math.PI * k / 128), 0))),
    new THREE.LineBasicMaterial({color: 0x56616b, linewidth: 1.5})); rim.renderOrder = 9; scene.add(rim);

  // all cone boundaries on the sphere: split into short pieces, front solid-light / back dashed (view dependent)
  const pieces = [];
  for (const [a, b] of D.arcs) {
    const pts = arcPts(VX[a], VX[b], 10);
    for (let k = 0; k < 10; k++) {
      const mid = pts[k].clone().add(pts[k + 1]).multiplyScalar(0.5);
      const front = line([pts[k], pts[k + 1]], new THREE.LineBasicMaterial({color: 0x7d8792, linewidth: 1.25, transparent: true, opacity: 0.9}), 1);
      const back = line([pts[k], pts[k + 1]], new THREE.LineDashedMaterial({color: GREY, linewidth: 0.9, dashSize: 3, gapSize: 3, transparent: true, opacity: 0.5}), 1);
      pieces.push({mid, front, back});
    }
  }

  // every cone edge also runs to the origin: faint dashed rays from all vertices on the sphere
  const OUT = opts.out ?? 1.45, GOUT = opts.greyOut ?? 1.3;
  const ext = [];   // parts outside the sphere, drawn later as SVG paths with smooth fading gradients
  if (opts.rays !== false) for (const v of VX) {
    line([O, v], new THREE.LineDashedMaterial({color: GREY, linewidth: 0.7, dashSize: 2.5, gapSize: 2.5, transparent: true, opacity: 0.45}), 1);
    ext.push({kind: 'line', a: v, b: v.clone().multiplyScalar(GOUT), color: GREY, op: 0.45, width: 0.7, dash: '2.5,2.5', layer: 0});
  }

  // highlighted wedges: curved outer patch + flat side faces through the origin + rays and arcs as edges
  function wedge(C, color, opOuter, opSide, base) {
    const reg = C.region.map(i => VX[i]);
    const c = reg.reduce((s, p) => s.add(p), new THREE.Vector3()).normalize();
    const N = 4, outer = [];
    for (let e = 0; e < reg.length; e++) {
      const a = reg[e], b = reg[(e + 1) % reg.length];
      // subdivide spherical triangle (c, a, b)
      const P = (i, k) => { const u = i / N, v = k / N; return c.clone().multiplyScalar(1 - u - v).add(a.clone().multiplyScalar(u)).add(b.clone().multiplyScalar(v)).normalize(); };
      for (let i = 0; i < N; i++) for (let k = 0; k < N - i; k++) {
        outer.push(P(i, k), P(i + 1, k), P(i, k + 1));
        if (k < N - i - 1) outer.push(P(i + 1, k), P(i + 1, k + 1), P(i, k + 1));
      }
    }
    tri(outer, new THREE.MeshBasicMaterial({color, transparent: true, opacity: opOuter, side: THREE.DoubleSide, depthWrite: false}), base + 1);
    for (let e = 0; e < reg.length; e++) {
      const pts = arcPts(reg[e], reg[(e + 1) % reg.length], 8), side = [];
      for (let k = 0; k < 8; k++) side.push(O, pts[k], pts[k + 1]);
      tri(side, new THREE.MeshBasicMaterial({color, transparent: true, opacity: opSide + e * 1e-3, side: THREE.DoubleSide, depthWrite: false}), base);
      line(pts, new THREE.LineBasicMaterial({color, linewidth: 1.8}), 7);
      line([O, reg[e]], new THREE.LineBasicMaterial({color, linewidth: 1.2, transparent: true, opacity: 0.9}), 6);
      ext.push({kind: 'face', arc: pts, color, op: opSide * 1.6, layer: base});
      ext.push({kind: 'line', a: reg[e], b: reg[e].clone().multiplyScalar(OUT), color, op: 0.9, width: 1.2, layer: base + 0.5});
    }
  }
  wedge(D.j, RED, 0.30, 0.18, 2.0);
  wedge(D.t, BLUE, 0.30, 0.18, 4.0);

  // shared face: flat sector from the origin to the shared arc
  const [s1, s2] = D.shared.map(i => VX[i]), sp = arcPts(s1, s2, 16), sec = [];
  for (let k = 0; k < 16; k++) sec.push(O, sp[k], sp[k + 1]);
  tri(sec, new THREE.MeshBasicMaterial({color: PURPLE, transparent: true, opacity: 0.55, side: THREE.DoubleSide, depthWrite: false}), 5.5);
  line([O, ...sp, O], new THREE.LineBasicMaterial({color: 0x4a2a66, linewidth: 2.2}), 8);
  ext.push({kind: 'face', arc: sp, color: PURPLE, op: 0.5, layer: 8});
  for (const v of [s1, s2]) ext.push({kind: 'line', a: v, b: v.clone().multiplyScalar(OUT), color: 0x4a2a66, op: 0.9, width: 1.8, layer: 9});


  // origin, seeds, and g*: from w_t to the shared face
  const dot = (p, c, r) => { const s = new THREE.Mesh(new THREE.SphereGeometry(r, 20, 12), new THREE.MeshBasicMaterial({color: c}));
    s.position.copy(p); s.renderOrder = 10; scene.add(s); };
  dot(O, INK, 0.025); dot(V(D.t.seed), BLUE, 0.03); dot(V(D.j.seed), RED, 0.03);
  const A = V(D.t.seed), B = V(D.foot), dir = B.clone().sub(A), len = dir.length(); dir.normalize();
  const hl = Math.min(0.08, len * 0.3), hw = hl * 0.7;
  line([A.clone().addScaledVector(dir, hl * 0.9), B.clone().addScaledVector(dir, -hl * 0.9)], new THREE.LineBasicMaterial({color: INK, linewidth: 2.2}), 11);
  for (const [tip, d] of [[B, dir], [A, dir.clone().negate()]]) {
    const cone = new THREE.Mesh(new THREE.ConeGeometry(hw / 2, hl, 16), new THREE.MeshBasicMaterial({color: INK}));
    cone.position.copy(tip.clone().addScaledVector(d, -hl / 2));
    cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d); cone.renderOrder = 11; scene.add(cone);
  }

  function update(camera) {
    const cam = camera.position, dist = cam.length();
    // silhouette of the unit sphere seen from cam: circle centred at cam/d^2 with radius sqrt(1 - 1/d^2)
    const n = cam.clone().normalize(), rr = Math.sqrt(1 - 1 / (dist * dist));
    for (const o of [disc, rim]) { o.position.copy(n.clone().multiplyScalar(1 / dist)); o.scale.setScalar(rr); o.lookAt(cam); }
    disc.position.addScaledVector(n, -1e-3);
    for (const p of pieces) { const vis = p.mid.dot(cam) > 1; p.front.visible = vis; p.back.visible = !vis; }
    light.position.copy(cam).add(new THREE.Vector3(-2, 3, 1));
  }
  const anchors = {t: A, j: V(D.j.seed), g: A.clone().add(B).multiplyScalar(0.5), o: O};
  // Draw the parts outside the sphere into the rendered SVG so that each face and ray fades out smoothly.
  // Gradients with transparency are dropped by some PDF viewers, so the fade is built from NEST nested copies
  // that all start at the sphere and end at evenly spaced radii, each with the same small constant opacity:
  // the stacked opacity then falls off smoothly towards the outer end, using only plain alpha.
  function decorate(svg, camera, w, h, prefix = 'g', NEST = 28) {
    const NS = 'http://www.w3.org/2000/svg';
    const P = v => { const q = v.clone().project(camera); return [q.x * w / 2, -q.y * h / 2]; };
    const hex = c => '#' + c.toString(16).padStart(6, '0');
    const fmt = q => q[0].toFixed(2) + ',' + q[1].toFixed(2);
    const els = [];
    for (const x of ext.slice().sort((a, b) => a.layer - b.layer)) {
      const a = 1 - Math.pow(1 - x.op, 1 / NEST);
      for (let k = 1; k <= NEST; k++) {
        const r = k / NEST, el = document.createElementNS(NS, 'path');
        if (x.kind === 'face') {
          const R = 1 + (OUT - 1) * r;
          const inner = x.arc.map(P), outer = x.arc.map(v => P(v.clone().multiplyScalar(R))).reverse();
          el.setAttribute('d', 'M' + [...inner, ...outer].map(fmt).join('L') + 'Z');
          el.setAttribute('style', `fill:${hex(x.color)};fill-opacity:${a.toFixed(4)};stroke:none`);
        } else {
          const b = x.a.clone().lerp(x.b, r);
          el.setAttribute('d', `M${fmt(P(x.a))}L${fmt(P(b))}`);
          el.setAttribute('style', `fill:none;stroke:${hex(x.color)};stroke-opacity:${a.toFixed(4)};stroke-width:${x.width};stroke-linecap:butt` + (x.dash ? `;stroke-dasharray:${x.dash}` : ''));
        }
        els.push(el);
      }
    }
    // behind the sphere's own drawing: insert right after the silhouette disc (the first element)
    const anchor = svg.children[1] || null;
    for (const el of els) svg.insertBefore(el, anchor);
  }
  return {scene, update, anchors, decorate};
}

// SVGRenderer draws every triangle as its own <path>; anti-aliasing then leaves hairline seams. Merge runs of
// consecutive filled paths with the same style into one path so each surface is filled once without seams.
export function mergeFills(svg) {
  let prev = null;
  for (const el of Array.from(svg.children)) {
    const st = el.tagName === 'path' ? el.getAttribute('style') : null;
    if (st && st.startsWith('fill:') && !st.startsWith('fill:none')) {
      if (prev && prev.getAttribute('style') === st) { prev.setAttribute('d', prev.getAttribute('d') + el.getAttribute('d')); el.remove(); continue; }
      prev = el;
    } else prev = null;
  }
}
