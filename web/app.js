import { bootViz } from "./viz.js";
import { predict } from "./predict.js";

let modelPromise = null;
const loadModel = () => (modelPromise ||= fetch("./model.json").then((r) => { if (!r.ok) throw new Error("model.json is missing"); return r.json(); }));

bootViz();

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
  const pct = (res.prob * 100).toFixed(1);
  const thresh = Number(1400).toLocaleString();
  const ch = document.getElementById("channel").value;
  const dy = document.getElementById("day").value;
  verdictBox.innerHTML = `
    <h2>Our Project: ${res.verdict} (${pct}%)</h2>
    <p class="muted"><strong>${ch}</strong> article published on <strong>${dy}</strong> · <strong>${pct}%</strong> chance of reaching ≥ ${thresh} shares (Gradient Boosting)</p>
  `;

  const entries = Object.entries(res.model_probabilities || {}).sort((a, b) => b[1] - a[1]);
  modelProbsEl.innerHTML = entries
    .map(([name, prob]) => {
      const displayName = name;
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
  const v = (id) => Number(document.getElementById(id).value);
  const keys = { n_tokens_title: "title_words", n_tokens_content: "content_words", num_hrefs: "links", num_self_hrefs: "self_links",
    num_imgs: "images", num_videos: "videos", num_keywords: "keywords", average_token_length: "avg_word_len",
    global_subjectivity: "subjectivity", global_sentiment_polarity: "sentiment", title_subjectivity: "t_subj",
    title_sentiment_polarity: "t_sent", kw_avg_avg: "kw_avg_avg", self_reference_avg_sharess: "self_ref" };
  const over = Object.fromEntries(Object.entries(keys).map(([f, id]) => [f, v(id)]));
  try {
    setStatus("Loading models…", "loading");
    const M = await loadModel();
    renderResults(predict(M, over, document.getElementById("channel").value, document.getElementById("day").value));
    setStatus("Models ready");
  } catch (err) {
    modelPromise = null;
    setStatus("Error", "error");
    verdictBox.textContent = `Could not load the models: ${err.message}`;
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
  const { results } = await (await fetch("./scene.json")).json();
  const from = { "Gradient Boosting": "[1]", "AdaBoost + Random Forest": "[2]", "SMOTE + Logistic Regression": "[3]" };
  document.querySelector("#ourModelsTable tbody").innerHTML = [...results].sort((a, b) => b.accuracy - a.accuracy)
    .map((r) => `<tr class="${from[r.model] ? "highlight" : ""}"><td>${r.model} ${from[r.model] || ""}</td><td>${r.accuracy.toFixed(4)}</td><td>${r.auc.toFixed(4)}</td><td>${r.f1.toFixed(4)}</td></tr>`)
    .join("");
}

loadComparisonTables();
