// News Popularity 3D: a data landscape plus model orbits.
// Landscape: ground position = first 2 PCA components of 2,500 real articles,
// height = how many articles are there, colour = share of them that were popular.
import * as THREE from "https://esm.sh/three@0.170.0";
import { OrbitControls } from "https://esm.sh/three@0.170.0/examples/jsm/controls/OrbitControls.js";

const N = 80, SIZE = 12, R = 2.6, H = 3.4, BW = 0.22;
const LOW = new THREE.Color("#2f7bff"), MID = new THREE.Color("#8a5cf6"),
  HIGH = new THREE.Color("#ffc14d"), SEA = new THREE.Color("#0a1430");
const LIVE = [["Gradient Boosting", "Gradient Boosting [1] Hosseini 2022 (Our Best)", "#ff3d81"], ["AdaBoost + Random Forest", "AdaBoost + RF [2] Dipali 2025", "#ffc14d"],
  ["SMOTE + Logistic Regression", "SMOTE + LogReg [3] Lou 2023", "#38e8ff"], ["Random Forest", "Random Forest (Baseline)", "#6ee7b7"],
  ["Logistic Regression", "Logistic Regression (Baseline)", "#8a9cff"], ["Decision Tree", "Decision Tree (Baseline)", "#c084fc"]];
const clamp = THREE.MathUtils.clamp;

function label(text, color = "#fff") {
  const c = document.createElement("canvas");
  c.width = 768; c.height = 112;
  const g = c.getContext("2d");
  g.font = "700 52px system-ui, sans-serif";
  g.textAlign = "center"; g.textBaseline = "middle";
  g.shadowColor = "#000"; g.shadowBlur = 14;
  g.fillStyle = color;
  g.fillText(text, 384, 56);
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), depthTest: false }));
  s.scale.set(4.8, 0.7, 1);
  s.renderOrder = 10;
  return s;
}
const glow = (color, opacity = 1) => new THREE.MeshBasicMaterial({ color, transparent: true, opacity, side: THREE.DoubleSide, depthWrite: false });
function dispose(group) {
  group.traverse((o) => { o.geometry?.dispose(); o.material?.map?.dispose(); o.material?.dispose(); });
  group.clear();
}

class NewsViz {
  constructor(host, data) {
    this.host = host; this.data = data; this.result = null; this.drop = 0;
    this.still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 1.5));
    host.querySelector(".nv-canvas").replaceChildren(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(45, 1, 0.1, 200);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.autoRotate = !this.still;
    this.controls.autoRotateSpeed = 0.5;
    this.land = new THREE.Group(); this.orbits = new THREE.Group(); this.you = new THREE.Group(); this.paths = new THREE.Group(); this.sparks = [];
    this.scene.add(this.land, this.orbits, this.you, this.paths);
    this.buildStars();
    this.buildLand();

    this.tip = host.querySelector(".nv-tip");
    this.ray = new THREE.Raycaster();
    const el = this.renderer.domElement;
    el.addEventListener("pointermove", (e) => this.hover(e));
    el.addEventListener("pointerdown", (e) => this.hover(e));
    el.addEventListener("pointerleave", () => (this.tip.style.display = "none"));
    host.querySelectorAll("[data-mode]").forEach((b) => b.addEventListener("click", () => this.setMode(b.dataset.mode)));
    const orbit = host.querySelector("#orbitToggle");
    const sync = () => {
      orbit.classList.toggle("on", this.controls.autoRotate);
      orbit.textContent = this.controls.autoRotate ? "Orbit: ON" : "Orbit: OFF";
    };
    orbit.addEventListener("click", () => { this.controls.autoRotate = !this.controls.autoRotate; sync(); });
    sync();
    host.querySelector("#resetView").addEventListener("click", () => this.resetCamera());
    new ResizeObserver(() => this.resize()).observe(host);
    this.resize();
    this.setMode("map");
    this.renderer.setAnimationLoop((t) => this.animate(t / 1000));
  }

  buildStars() {
    const p = new Float32Array(1800);
    for (let i = 0; i < p.length; i += 3) {
      const v = new THREE.Vector3().randomDirection().multiplyScalar(40 + Math.random() * 30);
      p.set([v.x, v.y, v.z], i);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(p, 3));
    this.scene.add(new THREE.Points(g, new THREE.PointsMaterial({ color: 0x9db4ff, size: 0.14 })));
  }

  buildLand() {
    const { points, popular } = this.data.cloud;
    const dens = new Float32Array(N * N), pop = new Float32Array(N * N);
    const cell = (2 * R) / (N - 1), reach = Math.ceil((3 * BW) / cell);
    // Gaussian smoothing of the real articles onto the grid
    points.forEach(([x, y], k) => {
      const ci = Math.round((x + R) / cell), cj = Math.round((y + R) / cell);
      for (let j = cj - reach; j <= cj + reach; j++)
        for (let i = ci - reach; i <= ci + reach; i++) {
          if (i < 0 || j < 0 || i >= N || j >= N) continue;
          const dx = -R + i * cell - x, dy = -R + j * cell - y;
          const w = Math.exp(-(dx * dx + dy * dy) / (2 * BW * BW));
          dens[j * N + i] += w;
          pop[j * N + i] += w * popular[k];
        }
    });
    this.dens = dens; this.pop = pop;
    this.max = dens.reduce((a, b) => Math.max(a, b), 0);
    // Scale: smoothed weight -> approximate number of articles
    this.mean = popular.reduce((a, b) => a + b, 0) / popular.length;

    const geo = new THREE.PlaneGeometry(SIZE, SIZE, N - 1, N - 1);
    geo.rotateX(-Math.PI / 2);
    const pos = geo.attributes.position, colors = [];
    for (let v = 0; v < pos.count; v++) {
      // plane rows run from -z to +z, matching j
      const d = Math.sqrt(dens[v] / this.max);
      pos.setY(v, d * H);
      const share = (pop[v] + 4 * this.mean) / (dens[v] + 4);
      const t = clamp((share - 0.35) / 0.35, 0, 1);
      const c = t < 0.5 ? LOW.clone().lerp(MID, t * 2) : MID.clone().lerp(HIGH, t * 2 - 1);
      c.lerp(SEA, 1 - clamp(d * 4, 0, 1));
      colors.push(c.r, c.g, c.b);
    }
    geo.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
    geo.computeVertexNormals();
    this.terrain = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.55, metalness: 0.15 }));
    // Glowing contour lines, like a map
    this.terrain.material.onBeforeCompile = (s) => {
      s.vertexShader = "varying float vH;\n" + s.vertexShader.replace("#include <begin_vertex>", "#include <begin_vertex>\nvH = position.y;");
      s.fragmentShader = "varying float vH;\n" + s.fragmentShader.replace("#include <dithering_fragment>",
        "#include <dithering_fragment>\nfloat f = abs(fract(vH / 0.28 - 0.5) - 0.5) / fwidth(vH / 0.28);\ngl_FragColor.rgb += (1.0 - min(f, 1.0)) * step(0.1, vH) * 0.35;");
    };
    const sun = new THREE.DirectionalLight(0xffffff, 2.2);
    sun.position.set(-6, 9, 5);
    this.scene.add(new THREE.HemisphereLight(0xbcd0ff, 0x221144, 1.6), sun);
    this.land.add(this.terrain);
    [6.4, 7.6, 9].forEach((r, i) => {
      const ring = new THREE.Mesh(new THREE.RingGeometry(r, r + 0.025, 128), glow(0x38e8ff, 0.3 - i * 0.08));
      ring.rotation.x = -Math.PI / 2;
      this.land.add(ring);
    });
  }

  // Beacon marking the person's article on the landscape
  buildBeacon() {
    dispose(this.you);
    const [x, y] = this.result.xyz, k = SIZE / (2 * R);
    const px = clamp(x, -R, R) * k, pz = clamp(y, -R, R) * k;
    const i = Math.round((px / SIZE + 0.5) * (N - 1)), j = Math.round((pz / SIZE + 0.5) * (N - 1));
    this.ground = Math.sqrt(this.dens[j * N + i] / this.max) * H;
    this.you.position.set(px, 0, pz);
    const beam = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.14, 2, 16, 1, true), glow(0xff3d81, 0.55));
    beam.position.y = 1;
    this.gem = new THREE.Mesh(new THREE.OctahedronGeometry(0.34), new THREE.MeshBasicMaterial({ color: 0xff3d81 }));
    this.gem.position.y = 2.2;
    this.ripple = new THREE.Mesh(new THREE.RingGeometry(0.3, 0.38, 48), glow(0xff3d81));
    this.ripple.rotation.x = -Math.PI / 2;
    this.ripple.position.y = 0.08;
    const text = label(`Your article: ${(this.result.prob * 100).toFixed(1)}%`);
    text.position.y = 2.95;
    this.you.add(beam, this.gem, this.ripple, text);
    this.buildPaths();
    this.drop = this.still ? 0 : 5;
  }

  // What-if fan around the beacon: higher and green helps, lower and red hurts
  buildPaths() {
    dispose(this.paths);
    this.sparks = [];
    const from = new THREE.Vector3(this.you.position.x, this.ground + 2.2, this.you.position.z);
    this.result.suggestions.forEach((s, n) => {
      const a = (n / this.result.suggestions.length) * Math.PI * 2;
      const to = from.clone().add(new THREE.Vector3(Math.cos(a) * 4.2, clamp(s.delta * 9, -1.4, 1.4) - 1, Math.sin(a) * 4.2));
      const mid = from.clone().lerp(to, 0.5);
      mid.y += 0.5;
      const curve = new THREE.QuadraticBezierCurve3(from, mid, to), color = s.delta >= 0 ? "#5dffb0" : "#ff8080";
      const end = new THREE.Mesh(new THREE.SphereGeometry(0.16, 16, 16), glow(color));
      end.position.copy(to);
      const spark = new THREE.Mesh(new THREE.SphereGeometry(0.08, 8, 8), glow(0xffffff));
      spark.position.copy(to);
      const text = label(`${s.change} ${s.delta >= 0 ? "+" : ""}${(s.delta * 100).toFixed(1)}`, color);
      text.scale.set(3.8, 0.55, 1);
      text.position.copy(to).y += 0.4;
      this.sparks.push({ spark, curve, offset: n / 6 });
      this.paths.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 48, 0.025, 6), glow(color, 0.75)), end, spark, text);
    });
  }

  // Each model is an orbit; the further the planet travels round, the higher the value
  buildOrbits() {
    dispose(this.orbits);
    this.planets = [];
    let rows;
    if (this.mode === "live") {
      const p = this.result?.model_probabilities || {};
      rows = LIVE.filter(([key]) => key in p).map(([key, name, color]) => ({ name, color, v: p[key] }));
    } else {
      rows = LIVE.map(([key, name, color]) => ({ name, color, v: this.data.results.find((r) => r.model === key).accuracy })).sort((a, b) => b.v - a.v);
    }
    rows.forEach((row, i) => {
      const r = 1.3 + i * (this.mode === "live" ? 0.85 : 0.6);
      const track = new THREE.Mesh(new THREE.TorusGeometry(r, 0.015, 8, 128), glow(0x5b6b99, 0.45));
      const arc = new THREE.Mesh(new THREE.TorusGeometry(r, 0.09, 12, 128, Math.PI * 2 * row.v), new THREE.MeshBasicMaterial({ color: row.color }));
      track.rotation.x = arc.rotation.x = -Math.PI / 2;
      const planet = new THREE.Mesh(new THREE.SphereGeometry(0.21, 24, 24), arc.material.clone());
      const a = Math.PI * 2 * row.v;
      planet.position.set(Math.cos(a) * r, 0, -Math.sin(a) * r);
      planet.userData = row;
      const tag = label(`${row.name} ${(row.v * 100).toFixed(1)}%`, row.color);
      tag.scale.set(3.4, 0.48, 1);
      tag.position.set(planet.position.x, 0.48, planet.position.z);
      this.planets.push(planet);
      this.orbits.add(track, arc, planet, tag);
    });
    const centre = label(rows.length ? (this.mode === "live" ? "Chance of being popular" : "Test accuracy") : "Run a prediction first");
    centre.position.y = 1.2;
    this.orbits.add(centre);
    this.rows = rows;
  }

  setMode(mode) {
    this.mode = mode;
    const map = mode === "map";
    this.land.visible = this.you.visible = this.paths.visible = map;
    this.orbits.visible = !map;
    this.tip.style.display = "none";
    this.host.querySelectorAll("[data-mode]").forEach((b) => b.classList.toggle("on", b.dataset.mode === mode));
    if (!map) this.buildOrbits();
    this.legend();
    this.resetCamera();
  }

  legend() {
    const dot = (c, t) => `<span style="margin-right:12px;white-space:nowrap"><i style="background:${c}"></i>${t}</span>`;
    this.host.querySelector(".nv-legend").innerHTML = this.mode === "map"
      ? dot("#ffc14d", "Mostly popular") + dot("#8a5cf6", "Mixed") + dot("#2f7bff", "Mostly unpopular") + dot("#ff3d81", "Your article") + dot("#5dffb0", "Change that helps") + dot("#ff6b6b", "Change that hurts") + "Taller = more similar articles"
      : this.rows.map((r) => dot(r.color, `${r.name} ${(r.v * 100).toFixed(1)}%`)).join("");
  }

  resetCamera() {
    const far = Math.max(1, 1.35 / this.camera.aspect);
    const [y, z, ty] = this.mode === "map" ? [10, 14.5, 1.6] : [10, 9, 0];
    this.controls.target.set(0, ty, 0);
    this.camera.position.set(0, y * far, z * far);
    this.controls.update();
  }

  resize() {
    const w = this.host.clientWidth, h = this.host.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  hover(e) {
    const b = this.renderer.domElement.getBoundingClientRect();
    const x = e.clientX - b.left, y = e.clientY - b.top;
    this.ray.setFromCamera(new THREE.Vector2((x / b.width) * 2 - 1, 1 - (y / b.height) * 2), this.camera);
    const hit = this.ray.intersectObjects(this.mode === "map" ? [this.terrain] : this.planets)[0];
    let html = "";
    if (hit && this.mode === "map") {
      const i = Math.round((hit.point.x / SIZE + 0.5) * (N - 1)), j = Math.round((hit.point.z / SIZE + 0.5) * (N - 1));
      const d = this.dens[j * N + i];
      if (d > 1) html = `Articles like these<br><b>${Math.round((this.pop[j * N + i] / d) * 100)}% were popular</b>`;
    } else if (hit) {
      const r = hit.object.userData;
      html = `<b>${r.name}</b><br>${(r.v * 100).toFixed(1)}%`;
    }
    this.tip.innerHTML = html;
    Object.assign(this.tip.style, { display: html ? "block" : "none", left: `${Math.min(x + 14, b.width - 170)}px`, top: `${y + 14}px` });
  }

  setPrediction(d) {
    if (!d?.model_probabilities) return;
    this.result = d;
    if (d.xyz) this.buildBeacon();
    if (this.mode !== "map") { this.buildOrbits(); this.legend(); }
  }

  animate(t) {
    this.born ??= t;
    this.land.scale.y = this.still ? 1 : 1 - Math.pow(1 - Math.min(1, (t - this.born) / 1.8), 3);
    if (!this.still) this.sparks.forEach((p) => p.curve.getPoint((t * 0.35 + p.offset) % 1, p.spark.position));
    if (this.gem) {
      this.drop *= 0.92;
      this.you.position.y = this.ground + this.drop;
      if (!this.still) {
        this.gem.rotation.y = t * 1.5;
        const p = (t * 0.6) % 1;
        this.ripple.scale.setScalar(1 + p * 3);
        this.ripple.material.opacity = 1 - p;
      }
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}

export async function bootViz() {
  const host = document.getElementById("news3d");
  if (!host || host.dataset.ready) return;
  host.dataset.ready = "1";
  try {
    const data = await (await fetch("./scene.json")).json();
    window.newsViz = new NewsViz(host, data);
    if (window.__pendingPoint) window.newsViz.setPrediction(window.__pendingPoint);
  } catch (e) {
    host.querySelector(".nv-canvas").innerHTML = `<p style="padding:70px 24px;color:#9fb0cf">3D view could not load (${e.message})</p>`;
  }
}

window.newsVizSet = (d) => (window.newsViz ? window.newsViz.setPrediction(d) : (window.__pendingPoint = d));
