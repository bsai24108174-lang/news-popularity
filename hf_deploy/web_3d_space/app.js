import { Client } from "https://cdn.jsdelivr.net/npm/@gradio/client/dist/index.min.js";
import { bootViz } from "./viz.js";

const API_SPACE = "HanzuRana/News_popularity";
let clientPromise = null;
let isPredicting = false;

bootViz();

function getClient() {
  if (!clientPromise) {
    clientPromise = Client.connect(API_SPACE);
  }
  return clientPromise;
}

const SLIDER_IDS = [
  "title_words", "content_words", "links", "self_links", "images", "videos",
  "keywords", "avg_word_len", "subjectivity", "sentiment", "t_subj", "t_sent",
  "kw_avg_avg", "self_ref"
];

for (const id of SLIDER_IDS) {
  const el = document.getElementById(id);
  const out = document.getElementById(`v_${id}`);
  if (!el || !out) continue;
  const update = () => {
    const step = parseFloat(el.step || "1");
    out.textContent = step < 1 ? parseFloat(el.value).toFixed(2) : el.value;
  };
  el.addEventListener("input", update);
  update();
}

const form = document.getElementById("predictForm");
const btn = document.getElementById("predictBtn");
const statusEl = document.getElementById("apiStatus");
const verdictBox = document.getElementById("verdictBox");
const modelProbsEl = document.getElementById("modelProbs");
const suggEl = document.getElementById("suggestionsBox");

function setStatus(text, kind = "") {
  statusEl.textContent = text;
  statusEl.className = "status-pill" + (kind ? ` ${kind}` : "");
}

function renderResults(res) {
  const pct = (res.probability_popular * 100).toFixed(1);
  const thresh = Number(res.threshold_shares || 1400).toLocaleString();
  const ch = document.getElementById("channel").value;
  const dy = document.getElementById("day").value;
  verdictBox.innerHTML = `
    <h2>Our Project: ${res.verdict} (${pct}%)</h2>
    <p class="muted"><strong>${ch}</strong> article published on <strong>${dy}</strong> · <strong>${pct}%</strong> chance of reaching ≥ ${thresh} shares (Random Forest)</p>
  `;

  const entries = Object.entries(res.model_probabilities || {}).sort((a, b) => b[1] - a[1]);
  modelProbsEl.innerHTML = entries
    .map(([name, prob]) => {
      const displayName = name === "Random Forest" ? "Our Project (Random Forest)" : name;
      return `
      <div class="prob-item">
        <div class="prob-head"><span>${displayName}</span><strong>${(prob * 100).toFixed(1)}%</strong></div>
        <div class="prob-bar-bg"><div class="prob-bar" style="width:${Math.max(2, prob * 100).toFixed(1)}%"></div></div>
      </div>
    `;
    })
    .join("");

  const sug = res.suggestions || [];
  suggEl.innerHTML = sug.length
    ? sug
        .map((s) => {
          const pts = (s.delta * 100).toFixed(1);
          const sign = s.delta >= 0 ? "+" : "";
          const cls = s.delta >= 0 ? "pos" : "neg";
          return `<div class="sugg-row"><span>${s.change}</span><span class="${cls}">${sign}${pts} pts</span></div>`;
        })
        .join("")
    : `<p class="muted">No suggestions returned.</p>`;

  if (window.newsVizSet) {
    window.newsVizSet(res);
  }
}

async function runPrediction() {
  if (isPredicting) return;
  isPredicting = true;
  btn.disabled = true;
  btn.textContent = "Updating prediction…";
  setStatus("API: Predicting…", "loading");

  const payload = [
    Number(document.getElementById("title_words").value),
    Number(document.getElementById("content_words").value),
    Number(document.getElementById("links").value),
    Number(document.getElementById("self_links").value),
    Number(document.getElementById("images").value),
    Number(document.getElementById("videos").value),
    Number(document.getElementById("keywords").value),
    document.getElementById("channel").value,
    document.getElementById("day").value,
    Number(document.getElementById("avg_word_len").value),
    Number(document.getElementById("subjectivity").value),
    Number(document.getElementById("sentiment").value),
    Number(document.getElementById("t_subj").value),
    Number(document.getElementById("t_sent").value),
    Number(document.getElementById("kw_avg_avg").value),
    Number(document.getElementById("self_ref").value),
  ];

  try {
    const client = await getClient();
    const out = await client.predict("/predict", payload);
    const res = out.data[3];
    renderResults(res);
    setStatus("API: Connected");
  } catch (err) {
    clientPromise = null;
    setStatus("API: Error", "error");
    verdictBox.innerHTML = `
      <h3>Could not reach ${API_SPACE}</h3>
      <p class="muted">${err.message || err}. If the Space was sleeping, wait a moment and try again.</p>
    `;
  } finally {
    isPredicting = false;
    btn.disabled = false;
    btn.textContent = "Predict popularity";
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  runPrediction();
});

// Auto-update prediction & 3D arena immediately when switching Channel, Publish day, or tweaking any slider
let debounceTimer = null;
function schedulePrediction() {
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(() => {
    runPrediction();
  }, 350);
}

document.getElementById("channel").addEventListener("change", runPrediction);
document.getElementById("day").addEventListener("change", runPrediction);
for (const id of SLIDER_IDS) {
  const el = document.getElementById(id);
  if (el) el.addEventListener("change", schedulePrediction);
}

// Run initial prediction on load so the 3D scene & Model arena are populated immediately
runPrediction();

async function loadComparisonTables() {
  try {
    const data = await (await fetch("./scene.json")).json();
    const ours = [...(data.results || [])].sort((a, b) => b.accuracy - a.accuracy);
    const ourBody = document.querySelector("#ourModelsTable tbody");
    if (ourBody) {
      ourBody.innerHTML = ours
        .map((r, i) => `
          <tr class="${i === 0 ? "highlight" : ""}">
            <td>${r.model}</td>
            <td>${r.accuracy.toFixed(4)}</td>
            <td>${r.auc.toFixed(4)}</td>
            <td>${r.f1.toFixed(4)}</td>
          </tr>
        `)
        .join("");
    }

    const best = ours[0];
    const litRows = [
      ...(best ? [{ model: `Our Project (${best.model})`, accuracy: best.accuracy, auc: best.auc, ours: true }] : []),
      ...(data.literature || []),
    ];
    const litBody = document.querySelector("#litTable tbody");
    if (litBody) {
      litBody.innerHTML = litRows
        .map((r) => `
          <tr class="${r.ours ? "highlight" : ""}">
            <td>${r.model}</td>
            <td>${r.accuracy != null ? r.accuracy.toFixed(4) : "–"}</td>
            <td>${r.auc != null ? r.auc.toFixed(4) : "–"}</td>
          </tr>
        `)
        .join("");
    }
  } catch (err) {
    console.error("Failed to load comparison tables:", err);
  }
}

loadComparisonTables();

