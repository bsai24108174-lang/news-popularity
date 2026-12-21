import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

const SCENE_URL = "/gradio_api/file=static/scene.json";
const COL = { pop: new THREE.Color("#ffb347"), non: new THREE.Color("#4aa3ff"), you: new THREE.Color("#ff3d81"), lit: new THREE.Color("#9b8cff") };

function makeLabel(text, color = "#e8ecf4", size = 64) {
  const c = document.createElement("canvas"); c.width = 512; c.height = 128;
  const g = c.getContext("2d"); g.font = `600 ${size}px system-ui, sans-serif`; g.fillStyle = color;
  g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(text, 256, 64);
  const t = new THREE.CanvasTexture(c); t.anisotropy = 4;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: t, transparent: true, depthWrite: false }));
  s.scale.set(4, 1, 1); return s;
}

class NewsViz {
  constructor(host, data) {
    this.host = host; this.data = data; this.mode = "map"; this.clock = new THREE.Clock(); this.user = null;
    const w = host.clientWidth, h = host.clientHeight;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); this.renderer.setSize(w, h);
    host.querySelector(".nv-canvas").appendChild(this.renderer.domElement);
    this.scene = new THREE.Scene(); this.scene.fog = new THREE.FogExp2(0x070b14, 0.028);
    this.camera = new THREE.PerspectiveCamera(55, w / h, 0.1, 200); this.camera.position.set(9, 5, 11);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true; this.controls.autoRotate = true; this.controls.autoRotateSpeed = 0.5;
    this.controls.addEventListener("start", () => (this.controls.autoRotate = false));
    this.scene.add(new THREE.AmbientLight(0xffffff, 0.7));
    const dl = new THREE.DirectionalLight(0xffffff, 1.2); dl.position.set(5, 10, 7); this.scene.add(dl);
    this.mapGroup = new THREE.Group(); this.barGroup = new THREE.Group(); this.scene.add(this.mapGroup, this.barGroup);
    this.buildStars(); this.buildMap(); this.buildBars(); this.setMode("map");
    this.ray = new THREE.Raycaster(); this.mouse = new THREE.Vector2(9, 9);
    this.renderer.domElement.addEventListener("pointermove", (e) => {
      const r = this.renderer.domElement.getBoundingClientRect();
      this.mouse.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
      this.tipXY = [e.clientX - r.left, e.clientY - r.top];
    });
    host.querySelectorAll("[data-mode]").forEach((b) => b.addEventListener("click", () => this.setMode(b.dataset.mode)));
    new ResizeObserver(() => this.resize()).observe(host); this.animate();
  }
  resize() {
    const w = this.host.clientWidth, h = this.host.clientHeight; if (!w || !h) return;
    this.renderer.setSize(w, h); this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
  }
  buildStars() {
    const n = 700, p = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) { const r = 40 + Math.random() * 50, a = Math.random() * 6.283, b = Math.acos(2 * Math.random() - 1);
      p.set([r * Math.sin(b) * Math.cos(a), r * Math.cos(b), r * Math.sin(b) * Math.sin(a)], i * 3); }
    const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(p, 3));
    this.scene.add(new THREE.Points(g, new THREE.PointsMaterial({ color: 0x8fa3c7, size: 0.18, sizeAttenuation: true, transparent: true, opacity: 0.6 })));
  }
  buildMap() {
    const { points, popular } = this.data.cloud, n = points.length, S = 3.2;
    const pos = new Float32Array(n * 3), col = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const [x, y, z] = points[i]; pos.set([Math.max(-3, Math.min(3, x)) * S / 1.6, Math.max(-3, Math.min(3, y)) * S / 1.6, Math.max(-3, Math.min(3, z)) * S / 1.6], i * 3);
      (popular[i] ? COL.pop : COL.non).toArray(col, i * 3);
    }
    const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(pos, 3)); g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    this.cloud = new THREE.Points(g, new THREE.PointsMaterial({ size: 0.11, vertexColors: true, transparent: true, opacity: 0.85, depthWrite: false, blending: THREE.AdditiveBlending }));
    this.mapGroup.add(this.cloud);
    const grid = new THREE.GridHelper(14, 14, 0x2a3a5c, 0x16213a); grid.position.y = -4.2; this.mapGroup.add(grid);
    const ax = [["PC1", [5.2, -4.2, 0]], ["PC2", [0, 1.2, -5.2]], ["PC3", [0, -4.2, 5.2]]];
    ax.forEach(([t, p]) => { const l = makeLabel(t, "#7f93b8", 52); l.position.set(...p); l.scale.set(2, .5, 1); this.mapGroup.add(l); });
    // user marker
    this.you = new THREE.Group(); this.you.visible = false;
    this.core = new THREE.Mesh(new THREE.SphereGeometry(0.28, 32, 32), new THREE.MeshStandardMaterial({ color: COL.you, emissive: COL.you, emissiveIntensity: 1.6 }));
    this.halo = new THREE.Mesh(new THREE.SphereGeometry(0.55, 32, 32), new THREE.MeshBasicMaterial({ color: COL.you, transparent: true, opacity: 0.18 }));
    this.ring = new THREE.Mesh(new THREE.RingGeometry(0.7, 0.78, 64), new THREE.MeshBasicMaterial({ color: COL.you, side: THREE.DoubleSide, transparent: true, opacity: 0.8 }));
    this.ring.rotation.x = Math.PI / 2;
    this.beam = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, -8, 0)]), new THREE.LineBasicMaterial({ color: COL.you, transparent: true, opacity: 0.5 }));
    this.youLabel = makeLabel("your article", "#ff9ec2", 60); this.youLabel.position.y = 1.0;
    this.you.add(this.core, this.halo, this.ring, this.beam, this.youLabel); this.mapGroup.add(this.you);
  }
  buildBars() {
    const items = [...this.data.results.filter((r) => !/Naive/.test(r.model)).map((r) => ({ name: r.model, v: r.accuracy, auc: r.auc, src: "ours" })),
      ...this.data.literature.filter((r) => r.accuracy).map((r) => ({ name: r.model, v: r.accuracy, auc: r.auc, src: "lit" }))].sort((a, b) => b.v - a.v).slice(0, 14);
    this.bars = []; const n = items.length, gap = 1.25, x0 = -((n - 1) * gap) / 2;
    const plate = new THREE.Mesh(new THREE.BoxGeometry(n * gap + 1, 0.15, 3), new THREE.MeshStandardMaterial({ color: 0x101a2e, metalness: 0.4, roughness: 0.5 }));
    plate.position.set(0, -0.08, 0); this.barGroup.add(plate);
    items.forEach((it, i) => {
      const h = Math.max(0.05, (it.v - 0.45) * 26), c = it.src === "ours" ? COL.pop : COL.lit;
      const m = new THREE.Mesh(new THREE.BoxGeometry(0.85, 1, 0.85), new THREE.MeshStandardMaterial({ color: c, metalness: 0.3, roughness: 0.35, emissive: c, emissiveIntensity: 0.12 }));
      m.scale.y = 0.01; m.position.set(x0 + i * gap, 0, 0); m.userData = { it, h, i }; this.barGroup.add(m); this.bars.push(m);
      const short = it.name.replace(/ \(Fernandes et al\. 2015\)/, " ’15").replace(/Neural Net \+ evolutionary feature selection \(Zhang, ANU\)/, "NN+EFS (Zhang)").replace("Ensemble (RF+XGB+LGBM+MLP)", "Ensemble").replace("Logistic Regression", "LogReg");
      const nm = makeLabel(short, it.src === "ours" ? "#ffd9a0" : "#c9c2ff", 50); nm.scale.set(2.6, 0.65, 1); nm.position.set(x0 + i * gap, i % 2 ? -1.35 : -0.75, 1.9); this.barGroup.add(nm);
      const lab = makeLabel((it.v * 100).toFixed(1) + "%", "#ffffff", 70); lab.scale.set(1.6, .4, 1); lab.position.set(x0 + i * gap, h + 0.5, 0); lab.userData.h = h; this.barGroup.add(lab); m.userData.lab = lab; lab.visible = false;
    });
    this.barGroup.position.y = -2; this.barGroup.scale.setScalar(0.85);
  }
  setMode(m) {
    this.mode = m; this.mapGroup.visible = m === "map"; this.barGroup.visible = m === "bars"; this.t0 = this.clock.getElapsedTime();
    this.host.querySelectorAll("[data-mode]").forEach((b) => b.classList.toggle("on", b.dataset.mode === m));
    this.host.querySelector(".nv-legend").innerHTML = m === "map"
      ? '<i style="background:#ffb347"></i>popular (≥1400 shares) <i style="background:#4aa3ff"></i>not popular <i style="background:#ff3d81"></i>your article'
      : '<i style="background:#ffb347"></i>our models (test accuracy) <i style="background:#9b8cff"></i>published results';
    if (m === "bars") { this.camera.position.set(0, 3.5, 13.5); this.controls.target.set(0, 1.2, 0); } else { this.camera.position.set(9, 5, 11); this.controls.target.set(0, 0, 0); }
    this.controls.autoRotate = m === "map";
  }
  setPoint(d) {
    if (!d || !d.xyz) return; const S = 3.2 / 1.6, c = d.xyz.map((v) => Math.max(-3, Math.min(3, v)) * S);
    this.target = new THREE.Vector3(...c); this.you.visible = true; if (!this.youStart) this.you.position.set(0, 8, 0), this.youStart = true;
    const col = new THREE.Color().lerpColors(COL.non, COL.pop, d.prob); this.core.material.color.copy(col); this.core.material.emissive.copy(col);
    this.halo.material.color.copy(col); this.ring.material.color.copy(col); this.beam.material.color.copy(col); this.core.userData.prob = d.prob;
    this.setMode("map"); this.controls.autoRotate = false;
  }
  animate() {
    requestAnimationFrame(() => this.animate()); const t = this.clock.getElapsedTime();
    if (this.target) this.you.position.lerp(this.target, 0.07);
    if (this.you.visible) { const s = 1 + 0.12 * Math.sin(t * 3); this.halo.scale.setScalar(s * (1 + (this.core.userData.prob || 0))); this.ring.scale.setScalar(1 + ((t * 0.8) % 1) * 1.4); this.ring.material.opacity = 0.8 * (1 - ((t * 0.8) % 1)); }
    if (this.mode === "map") this.cloud.rotation.y = 0;
    if (this.mode === "bars") {
      const k = Math.min(1, (t - this.t0) / 1.2);
      this.bars.forEach((b, i) => { const kk = Math.max(0, Math.min(1, k * 1.6 - i * 0.04)); const e = 1 - Math.pow(1 - kk, 3); b.scale.y = Math.max(0.01, b.userData.h * e); b.position.y = b.scale.y / 2; b.userData.lab.position.y = b.scale.y + 0.5; });
      this.ray.setFromCamera(this.mouse, this.camera); const hit = this.ray.intersectObjects(this.bars)[0], tip = this.host.querySelector(".nv-tip");
      this.bars.forEach((b) => { b.userData.lab.visible = k >= 1; b.material.emissiveIntensity = 0.12; });
      if (hit) { const it = hit.object.userData.it; hit.object.material.emissiveIntensity = 0.6; tip.style.display = "block"; tip.style.left = this.tipXY[0] + 14 + "px"; tip.style.top = this.tipXY[1] + 14 + "px";
        tip.innerHTML = `<b>${it.name}</b><br>accuracy ${(it.v * 100).toFixed(1)}%` + (it.auc ? `<br>AUC ${it.auc.toFixed(3)}` : ""); } else tip.style.display = "none";
    } else this.host.querySelector(".nv-tip").style.display = "none";
    this.controls.update(); this.renderer.render(this.scene, this.camera);
  }
}

async function boot(host) {
  if (host.dataset.ready) return; host.dataset.ready = "1";
  try {
    const data = await (await fetch(SCENE_URL)).json();
    window.newsViz = new NewsViz(host, data); host.classList.add("ready");
    if (window.__pendingPoint) window.newsViz.setPoint(window.__pendingPoint);
  } catch (e) { host.querySelector(".nv-canvas").innerHTML = '<p style="padding:24px;color:#9fb0cf">3D view could not load (' + e.message + ')</p>'; }
}
window.newsVizSet = (d) => (window.newsViz ? window.newsViz.setPoint(d) : (window.__pendingPoint = d));
const look = () => { const h = document.getElementById("news3d"); if (h && h.clientWidth) boot(h); };
new MutationObserver(look).observe(document.documentElement, { childList: true, subtree: true }); look();
