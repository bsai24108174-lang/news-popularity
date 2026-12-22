import * as THREE from "https://esm.sh/three@0.170.0";
import { OrbitControls } from "https://esm.sh/three@0.170.0/examples/jsm/controls/OrbitControls.js";

const COL = {
  pop: new THREE.Color("#ffb347"),
  non: new THREE.Color("#4aa3ff"),
  ours: new THREE.Color("#ff3d81"),
  paper1: new THREE.Color("#9b8cff"), // Fernandes et al. (2015) - Purple
  paper2: new THREE.Color("#ef4444"), // Tsai & Wu (2022) - Red
};

function makeLabel(text, color = "#e8ecf4", size = 48, bg = null) {
  const c = document.createElement("canvas");
  c.width = 640;
  c.height = 140;
  const g = c.getContext("2d");
  if (bg) {
    g.fillStyle = bg;
    g.beginPath();
    g.roundRect(40, 22, 560, 96, 24);
    g.fill();
  }
  g.font = `700 ${size}px system-ui, -apple-system, sans-serif`;
  g.fillStyle = color;
  g.textAlign = "center";
  g.textBaseline = "middle";
  g.fillText(text, 320, 70);
  const t = new THREE.CanvasTexture(c);
  t.anisotropy = 4;
  const s = new THREE.Sprite(
    new THREE.SpriteMaterial({ map: t, transparent: true, depthWrite: false })
  );
  s.scale.set(4.5, 1.0, 1);
  return s;
}

export class NewsViz3D {
  constructor(host, data) {
    this.host = host;
    this.data = data;
    this.mode = "map"; // "map" | "live" | "bench"
    this.clock = new THREE.Clock();
    this.autoOrbit = true;
    this.liveResult = null;
    this.liveBars = [];
    this.benchBars = [];
    this.universeOrbs = [];
    this.currentChannel = "Tech";
    this.currentDay = "Tuesday";

    const w = host.clientWidth || 720;
    const h = host.clientHeight || 520;

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(w, h);
    host.querySelector(".nv-canvas").innerHTML = "";
    host.querySelector(".nv-canvas").appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.fog = new THREE.FogExp2(0x070b14, 0.022);

    this.camera = new THREE.PerspectiveCamera(50, w / h, 0.1, 200);
    this.camera.position.set(8.5, 5.2, 10.5);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.autoRotate = this.autoOrbit;
    this.controls.autoRotateSpeed = 0.7;

    this.scene.add(new THREE.AmbientLight(0xffffff, 0.85));
    const dl = new THREE.DirectionalLight(0xffffff, 1.3);
    dl.position.set(6, 12, 8);
    this.scene.add(dl);

    this.mapGroup = new THREE.Group();
    this.liveGroup = new THREE.Group();
    this.benchGroup = new THREE.Group();
    this.scene.add(this.mapGroup, this.liveGroup, this.benchGroup);

    this.buildStars();
    this.buildUniverse();
    this.buildLiveArena();
    this.buildBenchArena();

    this.ray = new THREE.Raycaster();
    this.mouse = new THREE.Vector2(9, 9);
    this.tipXY = [0, 0];

    this.renderer.domElement.addEventListener("pointermove", (e) => {
      const r = this.renderer.domElement.getBoundingClientRect();
      this.mouse.set(
        ((e.clientX - r.left) / r.width) * 2 - 1,
        -((e.clientY - r.top) / r.height) * 2 + 1
      );
      this.tipXY = [e.clientX - r.left, e.clientY - r.top];
    });

    // Mode buttons
    host.querySelectorAll("[data-mode]").forEach((b) =>
      b.addEventListener("click", () => this.setMode(b.dataset.mode))
    );

    // Orbit toggle button
    const orbitBtn = host.querySelector("#orbitToggle");
    if (orbitBtn) {
      orbitBtn.addEventListener("click", () => {
        this.autoOrbit = !this.autoOrbit;
        this.controls.autoRotate = this.autoOrbit;
        orbitBtn.classList.toggle("on", this.autoOrbit);
        orbitBtn.textContent = this.autoOrbit ? "Orbit: ON" : "Orbit: OFF";
      });
    }

    // Reset view button
    const resetBtn = host.querySelector("#resetView");
    if (resetBtn) {
      resetBtn.addEventListener("click", () => this.resetCamera());
    }

    new ResizeObserver(() => this.resize()).observe(host);
    this.setMode("map");
    this.animate();
  }

  resize() {
    const w = this.host.clientWidth;
    const h = this.host.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  resetCamera() {
    if (this.mode === "map") {
      this.camera.position.set(8.5, 5.2, 10.5);
      this.controls.target.set(0, 0, 0);
    } else if (this.mode === "live") {
      this.camera.position.set(0, 4.2, 13.5);
      this.controls.target.set(0, 1.2, 0);
    } else {
      this.camera.position.set(0, 4.2, 13.5);
      this.controls.target.set(0, 1.6, 0);
    }
    this.controls.update();
  }

  buildStars() {
    const n = 500;
    const p = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const r = 42 + Math.random() * 45;
      const a = Math.random() * Math.PI * 2;
      const b = Math.acos(2 * Math.random() - 1);
      p.set(
        [r * Math.sin(b) * Math.cos(a), r * Math.cos(b), r * Math.sin(b) * Math.sin(a)],
        i * 3
      );
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(p, 3));
    this.scene.add(
      new THREE.Points(
        g,
        new THREE.PointsMaterial({ color: 0x8fa3c7, size: 0.16, transparent: true, opacity: 0.5 })
      )
    );
  }

  buildUniverse() {
    // Clean floor grid at y = -3.2 (0% popularity)
    const grid = new THREE.GridHelper(13, 13, 0x2a3a5c, 0x131d33);
    grid.position.y = -3.2;
    this.mapGroup.add(grid);

    // Height tiers (Y from -3.2 = 0% to +3.8 = 100%, so y = -3.2 + prob * 7.0)
    const tiers = [
      { pct: 0.25, label: "Low Reach (<50% · <1,400 shares)", color: 0x4aa3ff, hex: "#6eb8ff" },
      { pct: 0.50, label: "50% Popularity Threshold (1,400 shares)", color: 0xffb347, hex: "#ffd28a" },
      { pct: 0.67, label: "Fernandes et al. '15 Benchmark (67%)", color: 0x9b8cff, hex: "#c9c2ff" },
      { pct: 0.88, label: "Tsai & Wu '22 Benchmark (88%)", color: 0xef4444, hex: "#fca5a5" },
    ];

    tiers.forEach((t) => {
      const y = -3.2 + t.pct * 7.0;
      const ring = new THREE.Mesh(
        new THREE.RingGeometry(4.6, 4.72, 72),
        new THREE.MeshBasicMaterial({
          color: t.color,
          side: THREE.DoubleSide,
          transparent: true,
          opacity: t.pct === 0.67 || t.pct === 0.88 ? 0.55 : 0.28,
        })
      );
      ring.rotation.x = Math.PI / 2;
      ring.position.y = y;
      this.mapGroup.add(ring);

      const lab = makeLabel(t.label, t.hex, 30, "rgba(7,11,20,0.75)");
      lab.scale.set(5.0, 0.88, 1);
      lab.position.set(5.2, y, 0);
      this.mapGroup.add(lab);
    });

    // Competing paper beacons inside Article Universe
    const paperBeacons = [
      { name: "Fernandes et al. '15", pct: 0.67, col: COL.paper1, hex: "#c9c2ff", x: -3.6, z: -2.4,
        info: "Published Random Forest benchmark (67% accuracy, 0.73 AUC) using 58 tabular features." },
      { name: "Tsai & Wu '22", pct: 0.88, col: COL.paper2, hex: "#fca5a5", x: 3.6, z: -2.4,
        info: "Published One-Class SVM + Autoencoder (88% accuracy) using anomaly framing + cover-image features." },
    ];
    paperBeacons.forEach((pb) => {
      const y = -3.2 + pb.pct * 7.0;
      const mesh = new THREE.Mesh(
        new THREE.OctahedronGeometry(0.38, 0),
        new THREE.MeshStandardMaterial({ color: pb.col, emissive: pb.col, emissiveIntensity: 0.8 })
      );
      mesh.position.set(pb.x, y, pb.z);
      mesh.userData = { title: pb.name, pct: pb.pct, reason: pb.info, isPaper: true };
      this.mapGroup.add(mesh);
      this.universeOrbs.push(mesh);

      const lab = makeLabel(`${pb.name} (${Math.round(pb.pct * 100)}%)`, pb.hex, 32, "rgba(15,22,38,0.85)");
      lab.scale.set(3.8, 0.78, 1);
      lab.position.set(pb.x, y + 0.75, pb.z);
      this.mapGroup.add(lab);
    });

    // Hoverable Channel/Day article stars (repositioned dynamically when channel/day changes!)
    this.articleOrbsGroup = new THREE.Group();
    this.mapGroup.add(this.articleOrbsGroup);
    this.populateChannelArticles("Tech", "Tuesday");

    // Glowing "Our Project" user article beacon (center stage, height = live predicted probability)
    this.you = new THREE.Group();
    this.you.visible = true;
    this.you.position.set(0, -3.2 + 0.61 * 7.0, 0);
    this.core = new THREE.Mesh(
      new THREE.SphereGeometry(0.42, 32, 32),
      new THREE.MeshStandardMaterial({
        color: COL.ours,
        emissive: COL.ours,
        emissiveIntensity: 1.4,
      })
    );
    this.halo = new THREE.Mesh(
      new THREE.SphereGeometry(0.75, 32, 32),
      new THREE.MeshBasicMaterial({ color: COL.ours, transparent: true, opacity: 0.22 })
    );
    this.ring = new THREE.Mesh(
      new THREE.RingGeometry(0.9, 1.0, 64),
      new THREE.MeshBasicMaterial({
        color: COL.ours,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.85,
      })
    );
    this.ring.rotation.x = Math.PI / 2;
    this.beam = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(0, 0, 0),
        new THREE.Vector3(0, -7.2, 0),
      ]),
      new THREE.LineBasicMaterial({ color: COL.ours, transparent: true, opacity: 0.6 })
    );
    this.youLabel = makeLabel("Our Project: --%", "#ffffff", 42, "rgba(255,61,129,0.28)");
    this.youLabel.position.y = 1.15;
    this.you.add(this.core, this.halo, this.ring, this.beam, this.youLabel);
    this.mapGroup.add(this.you);
  }

  populateChannelArticles(channel, day) {
    this.currentChannel = channel;
    this.currentDay = day;
    // Remove old article orbs (keep the 2 paper beacons)
    while (this.articleOrbsGroup.children.length) {
      this.articleOrbsGroup.remove(this.articleOrbsGroup.children[0]);
    }
    this.universeOrbs = this.universeOrbs.filter((o) => o.userData.isPaper);

    const isWeekend = day === "Saturday" || day === "Sunday";
    const chBoost = { "Social Media": 0.08, Tech: 0.05, Lifestyle: 0.03, Business: 0.01, Entertainment: -0.02, World: -0.06, Other: 0 }[channel] || 0;
    const wkBoost = isWeekend ? 0.12 : 0;

    const archetypes = [
      { title: `${channel} Viral Hit (${day})`, base: 0.72, angle: 0.4, r: 2.9,
        reason: `High keyword reach (kw_avg_avg > 5,000), 6+ images, and strong ${day} timing.` },
      { title: `${channel} Feature Story (${day})`, base: 0.63, angle: 1.5, r: 3.3,
        reason: `Rich body length (800+ words), 12+ links, and positive title sentiment.` },
      { title: `${channel} Visual Roundup (${day})`, base: 0.58, angle: 2.6, r: 2.7,
        reason: `Multiple images + embedded video pushed shares above the 1,400 median.` },
      { title: `${channel} Standard Post (${day})`, base: 0.48, angle: 3.7, r: 3.1,
        reason: `Average keyword history and neutral tone — right near the 50% toss-up line.` },
      { title: `${channel} Short Brief (${day})`, base: 0.36, angle: 4.7, r: 2.8,
        reason: `Short text (<250 words), 0 videos, and low self-reference shares.` },
      { title: `${channel} Low-Reach Note (${day})`, base: 0.25, angle: 5.6, r: 3.4,
        reason: `Low-performing keywords, no media, and minimal internal Mashable links.` },
    ];

    archetypes.forEach((a) => {
      const pct = Math.max(0.12, Math.min(0.92, a.base + chBoost + wkBoost));
      const y = -3.2 + pct * 7.0;
      const col = pct >= 0.5 ? COL.pop : COL.non;
      const orb = new THREE.Mesh(
        new THREE.SphereGeometry(0.24, 24, 24),
        new THREE.MeshStandardMaterial({ color: col, emissive: col, emissiveIntensity: 0.65 })
      );
      orb.position.set(Math.cos(a.angle) * a.r, y, Math.sin(a.angle) * a.r);
      orb.userData = { title: a.title, pct, reason: a.reason, isPaper: false };
      this.articleOrbsGroup.add(orb);
      this.universeOrbs.push(orb);
    });
  }

  buildLiveArena() {
    const models = [
      { key: "Random Forest", label: "Our Project (RF)", kind: "ours", staticVal: null },
      { key: "AdaBoost", label: "Our AdaBoost", kind: "ours_sub", staticVal: null },
      { key: "Logistic Regression", label: "Our LogReg", kind: "ours_sub", staticVal: null },
      { key: "Decision Tree", label: "Our DecTree", kind: "ours_sub", staticVal: null },
      { key: "KNN (k=25)", label: "Our KNN", kind: "ours_sub", staticVal: null },
      { key: "__fernandes_rf", label: "Fernandes '15 (RF)", kind: "paper1", staticVal: 0.67 },
      { key: "__fernandes_ada", label: "Fernandes '15 (Ada)", kind: "paper1", staticVal: 0.66 },
      { key: "__tsai_wu", label: "Tsai & Wu '22", kind: "paper2", staticVal: 0.88 },
    ];
    const n = models.length;
    const gap = 1.65;
    const x0 = -((n - 1) * gap) / 2;

    // Sleek glowing stage floor
    const plate = new THREE.Mesh(
      new THREE.BoxGeometry(n * gap + 1.8, 0.18, 3.8),
      new THREE.MeshStandardMaterial({ color: 0x101a2e, metalness: 0.4, roughness: 0.45 })
    );
    plate.position.set(0, -0.09, 0);
    this.liveGroup.add(plate);

    // Subtle divider between Our Project (live) and Competing Papers
    const divX = x0 + 4.5 * gap;
    const divider = new THREE.Mesh(
      new THREE.BoxGeometry(0.05, 5.2, 3.2),
      new THREE.MeshBasicMaterial({ color: 0x9b8cff, transparent: true, opacity: 0.22 })
    );
    divider.position.set(divX, 2.5, 0);
    this.liveGroup.add(divider);

    // Section headers floating above the stage
    const leftHead = makeLabel("OUR PROJECT (Live Prediction)", "#ff9ec2", 34, "rgba(255,61,129,0.16)");
    leftHead.position.set(x0 + 2 * gap, 6.2, -0.8);
    leftHead.scale.set(5.4, 1.0, 1);
    this.liveGroup.add(leftHead);

    const rightHead = makeLabel("COMPETING PAPERS (Published)", "#c9c2ff", 34, "rgba(155,140,255,0.16)");
    rightHead.position.set(x0 + 6 * gap, 6.2, -0.8);
    rightHead.scale.set(5.2, 1.0, 1);
    this.liveGroup.add(rightHead);

    // 50% threshold reference line
    const midLine = new THREE.Mesh(
      new THREE.BoxGeometry(n * gap + 1.2, 0.03, 0.03),
      new THREE.MeshBasicMaterial({ color: 0x4aa3ff, transparent: true, opacity: 0.5 })
    );
    midLine.position.set(0, 2.75, 0.75);
    this.liveGroup.add(midLine);

    const midLab = makeLabel("50% Threshold", "#7ec2ff", 30);
    midLab.position.set(x0 - 1.4, 2.75, 0.75);
    midLab.scale.set(2.6, 0.6, 1);
    this.liveGroup.add(midLab);

    models.forEach((m, i) => {
      const col =
        m.kind === "ours"
          ? COL.ours
          : m.kind === "ours_sub"
          ? COL.pop
          : m.kind === "paper2"
          ? COL.paper2
          : COL.paper1;
      const isPaper = m.kind === "paper1" || m.kind === "paper2";
      const initVal = m.staticVal != null ? m.staticVal : 0.5;
      const initH = Math.max(0.25, initVal * 5.5);

      const bar = new THREE.Mesh(
        new THREE.BoxGeometry(0.98, 1, 0.98),
        new THREE.MeshStandardMaterial({
          color: col,
          emissive: col,
          emissiveIntensity: m.kind === "ours" ? 0.32 : isPaper ? 0.22 : 0.12,
          metalness: 0.25,
          roughness: 0.35,
        })
      );
      bar.scale.y = m.staticVal != null ? initH : 0.05;
      bar.position.set(x0 + i * gap, bar.scale.y / 2, 0);

      const labelColor =
        m.kind === "ours"
          ? "#ff9ec2"
          : m.kind === "ours_sub"
          ? "#ffd9a0"
          : m.kind === "paper2"
          ? "#fca5a5"
          : "#c9c2ff";
      const nameLab = makeLabel(m.label, labelColor, 32);
      nameLab.scale.set(2.9, 0.68, 1);
      nameLab.position.set(x0 + i * gap, i % 2 ? -1.25 : -0.7, 1.6);
      this.liveGroup.add(nameLab);

      const valText = m.staticVal != null ? `${(m.staticVal * 100).toFixed(0)}%` : "--%";
      const valLab = makeLabel(valText, "#ffffff", 44);
      valLab.scale.set(2.0, 0.5, 1);
      valLab.position.set(x0 + i * gap, initH + 0.55, 0);
      this.liveGroup.add(valLab);

      bar.userData = {
        key: m.key,
        name: m.label,
        kind: m.kind,
        headline: m.kind === "ours",
        isPaper,
        targetH: initH,
        prob: initVal,
        valLab,
      };
      this.liveGroup.add(bar);
      this.liveBars.push(bar);
    });

    this.liveGroup.position.y = -1.9;
    this.liveGroup.scale.setScalar(0.86);
  }

  buildBenchArena() {
    const bestOurs = [...this.data.results].sort((a, b) => b.accuracy - a.accuracy)[0];
    const items = [
      { name: "Our Project (Random Forest)", v: bestOurs.accuracy, auc: bestOurs.auc, src: "ours" },
      ...this.data.results
        .filter((r) => r.model !== bestOurs.model && !/Naive/.test(r.model))
        .map((r) => ({ name: "Our Project – " + r.model, v: r.accuracy, auc: r.auc, src: "ours_sub" })),
      ...this.data.literature
        .filter((r) => r.accuracy)
        .map((r) => ({
          name: r.model,
          v: r.accuracy,
          auc: r.auc,
          src: /Tsai/i.test(r.model) ? "paper2" : "paper1",
        })),
    ]
      .sort((a, b) => b.v - a.v)
      .slice(0, 10);

    const n = items.length;
    const gap = 1.45;
    const x0 = -((n - 1) * gap) / 2;

    const plate = new THREE.Mesh(
      new THREE.BoxGeometry(n * gap + 1.2, 0.16, 3.2),
      new THREE.MeshStandardMaterial({ color: 0x101a2e, metalness: 0.35, roughness: 0.5 })
    );
    plate.position.set(0, -0.08, 0);
    this.benchGroup.add(plate);

    items.forEach((it, i) => {
      const h = Math.max(0.4, (it.v - 0.45) * 14);
      const c =
        it.src === "ours"
          ? COL.ours
          : it.src === "ours_sub"
          ? COL.pop
          : it.src === "paper2"
          ? COL.paper2
          : COL.paper1;
      const m = new THREE.Mesh(
        new THREE.BoxGeometry(0.9, 1, 0.9),
        new THREE.MeshStandardMaterial({
          color: c,
          emissive: c,
          emissiveIntensity: it.src === "ours" ? 0.3 : it.src === "paper2" ? 0.22 : 0.14,
          metalness: 0.25,
          roughness: 0.35,
        })
      );
      m.scale.y = h;
      m.position.set(x0 + i * gap, h / 2, 0);
      m.userData = { it, h };
      this.benchGroup.add(m);
      this.benchBars.push(m);

      const short = it.name
        .replace("Our Project (Random Forest)", "Our Project")
        .replace("Our Project – ", "")
        .replace("One-Class SVM + Autoencoder (Tsai & Wu 2022)", "Tsai & Wu '22")
        .replace(" (Fernandes et al. 2015)", " '15")
        .replace("Logistic Regression", "LogReg");

      const nmColor =
        it.src === "ours"
          ? "#ff9ec2"
          : it.src === "ours_sub"
          ? "#ffd9a0"
          : it.src === "paper2"
          ? "#fca5a5"
          : "#c9c2ff";
      const nm = makeLabel(short, nmColor, 34);
      nm.scale.set(2.8, 0.65, 1);
      nm.position.set(x0 + i * gap, i % 2 ? -1.2 : -0.65, 1.65);
      this.benchGroup.add(nm);

      const lab = makeLabel((it.v * 100).toFixed(1) + "%", "#ffffff", 44);
      lab.scale.set(1.9, 0.45, 1);
      lab.position.set(x0 + i * gap, h + 0.5, 0);
      this.benchGroup.add(lab);
    });

    this.benchGroup.position.y = -1.9;
    this.benchGroup.scale.setScalar(0.88);
  }

  setMode(m) {
    this.mode = m;
    this.mapGroup.visible = m === "map";
    this.liveGroup.visible = m === "live";
    this.benchGroup.visible = m === "bench";

    this.host
      .querySelectorAll("[data-mode]")
      .forEach((b) => b.classList.toggle("on", b.dataset.mode === m));

    const legend = this.host.querySelector(".nv-legend");
    if (m === "map") {
      legend.innerHTML =
        '<i style="background:#ff3d81"></i><b>Our Project</b> <i style="background:#ffb347"></i>Popular post <i style="background:#4aa3ff"></i>Unpopular post <i style="background:#9b8cff"></i><b>Fernandes \'15</b> <i style="background:#ef4444"></i><b>Tsai &amp; Wu \'22</b> — <em>Height = popularity score! Hover any orb to see why it ranked there.</em>';
    } else if (m === "live") {
      legend.innerHTML =
        '<i style="background:#ff3d81"></i><b>Our Project</b> <i style="background:#ffb347"></i>Our other models <i style="background:#9b8cff"></i><b>Fernandes et al. \'15</b> <i style="background:#ef4444"></i><b>Tsai &amp; Wu \'22</b>';
    } else {
      legend.innerHTML =
        '<i style="background:#ff3d81"></i><b>Our Project</b> <i style="background:#ffb347"></i>Our other models <i style="background:#9b8cff"></i><b>Fernandes et al. \'15</b> <i style="background:#ef4444"></i><b>Tsai &amp; Wu \'22</b>';
    }

    this.resetCamera();
  }

  setPrediction(d) {
    if (!d) return;
    this.liveResult = d;

    const chEl = document.getElementById("channel");
    const dyEl = document.getElementById("day");
    if (chEl && dyEl && (chEl.value !== this.currentChannel || dyEl.value !== this.currentDay)) {
      this.populateChannelArticles(chEl.value, dyEl.value);
    }

    // 1. Update Universe beacon height directly from live predicted probability (0% -> 100%)
    if (typeof d.prob === "number") {
      const targetY = -3.2 + Math.max(0.05, Math.min(0.98, d.prob)) * 7.0;
      this.target = new THREE.Vector3(0, targetY, 0);
      this.you.visible = true;
      this.core.userData.prob = d.prob;

      // Refresh beacon label with live percentage
      this.you.remove(this.youLabel);
      this.youLabel = makeLabel(
        `Our Project: ${(d.prob * 100).toFixed(1)}%`,
        "#ffffff",
        42,
        "rgba(255,61,129,0.32)"
      );
      this.youLabel.position.y = 1.15;
      this.you.add(this.youLabel);
    }

    // 2. Update Live Model Arena bars smoothly
    const mp = d.model_probabilities || {};
    this.liveBars.forEach((bar) => {
      const p = mp[bar.userData.key];
      if (typeof p === "number") {
        bar.userData.prob = p;
        bar.userData.targetH = Math.max(0.25, p * 5.5);
        // Update floating percentage label
        this.liveGroup.remove(bar.userData.valLab);
        const newLab = makeLabel(`${(p * 100).toFixed(1)}%`, "#ffffff", 48);
        newLab.scale.set(2.2, 0.55, 1);
        newLab.position.set(bar.position.x, bar.userData.targetH + 0.55, 0);
        this.liveGroup.add(newLab);
        bar.userData.valLab = newLab;
      }
    });
  }

  animate() {
    requestAnimationFrame(() => this.animate());
    const t = this.clock.getElapsedTime();

    if (this.target) {
      this.you.position.lerp(this.target, 0.08);
    }
    if (this.you.visible) {
      const s = 1 + 0.1 * Math.sin(t * 3);
      this.halo.scale.setScalar(s * (1 + (this.core.userData.prob || 0.5) * 0.6));
      const pulse = (t * 0.7) % 1;
      this.ring.scale.setScalar(1 + pulse * 1.4);
      this.ring.material.opacity = 0.85 * (1 - pulse);
    }

    // Smoothly animate live prediction bars toward their new heights
    const tip = this.host.querySelector(".nv-tip");
    if (this.mode === "live") {
      this.liveBars.forEach((b) => {
        b.scale.y += (b.userData.targetH - b.scale.y) * 0.12;
        b.position.y = b.scale.y / 2;
        b.userData.valLab.position.y = b.scale.y + 0.55;
        b.material.emissiveIntensity = b.userData.headline ? 0.28 : 0.12;
      });
      this.ray.setFromCamera(this.mouse, this.camera);
      const hit = this.ray.intersectObjects(this.liveBars)[0];
      if (hit) {
        hit.object.material.emissiveIntensity = 0.65;
        tip.style.display = "block";
        tip.style.left = this.tipXY[0] + 14 + "px";
        tip.style.top = this.tipXY[1] + 14 + "px";
        const metricLabel = hit.object.userData.isPaper
          ? "Published paper accuracy"
          : "Live popularity chance";
        tip.innerHTML = `<b>${hit.object.userData.name}</b><br>${metricLabel}: <b>${(
          hit.object.userData.prob * 100
        ).toFixed(1)}%</b>`;
      } else {
        tip.style.display = "none";
      }
    } else if (this.mode === "bench") {
      this.benchBars.forEach((b) => {
        b.material.emissiveIntensity = b.userData.it.src === "ours" ? 0.3 : 0.12;
      });
      this.ray.setFromCamera(this.mouse, this.camera);
      const hit = this.ray.intersectObjects(this.benchBars)[0];
      if (hit) {
        const it = hit.object.userData.it;
        hit.object.material.emissiveIntensity = 0.65;
        tip.style.display = "block";
        tip.style.left = this.tipXY[0] + 14 + "px";
        tip.style.top = this.tipXY[1] + 14 + "px";
        tip.innerHTML =
          `<b>${it.name}</b><br>Test accuracy: <b>${(it.v * 100).toFixed(1)}%</b>` +
          (it.auc ? `<br>AUC: ${it.auc.toFixed(3)}` : "");
      } else {
        tip.style.display = "none";
      }
    } else {
      this.ray.setFromCamera(this.mouse, this.camera);
      const hit = this.ray.intersectObjects(this.universeOrbs)[0];
      if (hit) {
        const u = hit.object.userData;
        tip.style.display = "block";
        tip.style.left = this.tipXY[0] + 14 + "px";
        tip.style.top = this.tipXY[1] + 14 + "px";
        tip.innerHTML = `<b>${u.title}</b> (${(u.pct * 100).toFixed(0)}%)<br><span style="color:#b7c4dc">${u.reason}</span>`;
      } else {
        tip.style.display = "none";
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
    window.newsViz = new NewsViz3D(host, data);
    if (window.__pendingPoint) window.newsViz.setPrediction(window.__pendingPoint);
  } catch (e) {
    host.querySelector(".nv-canvas").innerHTML =
      `<p style="padding:24px;color:#9fb0cf">3D view could not load (${e.message})</p>`;
  }
}

window.newsVizSet = (d) =>
  window.newsViz ? window.newsViz.setPrediction(d) : (window.__pendingPoint = d);
