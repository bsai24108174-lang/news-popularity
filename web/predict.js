// The trained models, evaluated in the browser: no server, no GPU, no run limit.
const sig = (z) => 1 / (1 + Math.exp(-z));
const walk = ([f, t, l, r, v], x) => { let n = 0; while (l[n] >= 0) n = Math.fround(x[f[n]]) <= t[n] ? l[n] : r[n]; return v[n]; };
const std = (x, m) => x.map((v, i) => (v - m.mean[i]) / m.scale[i]);
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
const avg = (trees, x) => trees.reduce((s, t) => s + walk(t, x), 0) / trees.length;

export const MODELS = {
  "Gradient Boosting": (M, x) => sig(M.gb.init + M.gb.rate * M.gb.trees.reduce((s, t) => s + walk(t, x), 0)),
  "AdaBoost + Random Forest": ({ ada }, x) => {
    const c = x.map((v, i) => Math.min(ada.hi[i], Math.max(ada.lo[i], v)));
    const score = ada.forests.reduce((s, f, i) => s + ada.weights[i] * (avg(f, c) > 0.5 ? 1 : -1), 0);
    return sig((2 * score) / ada.weights.reduce((a, b) => a + b, 0));
  },
  "SMOTE + Logistic Regression": ({ smote }, x) => sig(smote.b + dot(std(smote.cols.map((c) => x[c]), smote), smote.w)),
  "Random Forest": (M, x) => avg(M.rf, x),
  "Logistic Regression": (M, x) => sig(M.lr.b + dot(std(x, M.lr), M.lr.w)),
  "Decision Tree": (M, x) => avg(M.dt, x),
};
const CHANNELS = { Lifestyle: "lifestyle", Entertainment: "entertainment", Business: "bus", "Social Media": "socmed", Tech: "tech", World: "world" };
const DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"];

function row(M, over, channel, day) {
  const r = Object.fromEntries(M.feats.map((f, i) => [f, M.medians[i]]));
  for (const c of Object.values(CHANNELS)) r[`data_channel_is_${c}`] = 0;
  if (CHANNELS[channel]) r[`data_channel_is_${CHANNELS[channel]}`] = 1;
  for (const d of DAYS) r[`weekday_is_${d}`] = +(d === day.toLowerCase());
  r.is_weekend = +(day === "Saturday" || day === "Sunday");
  Object.assign(r, over);
  r.abs_title_subjectivity = Math.abs(r.title_subjectivity - 0.5);
  r.abs_title_sentiment_polarity = Math.abs(r.title_sentiment_polarity);
  r.global_rate_positive_words = Math.max(0, r.global_sentiment_polarity) * 0.08 + M.medians[M.feats.indexOf("global_rate_positive_words")] * 0.5;
  return M.feats.map((f) => r[f]);
}
const place = ({ pca }, x) => {
  const z = std(x, pca).map((v, i) => v - pca.center[i]);
  return pca.comp.map((c, k) => dot(z, c) / pca.sd[k]);
};

export function predict(M, over, channel, day) {
  const x = row(M, over, channel, day);
  const probs = Object.fromEntries(Object.entries(MODELS).map(([n, f]) => [n, f(M, x)]));
  const p = probs["Gradient Boosting"];
  const add = (k, n) => ({ ...over, [k]: over[k] + n });
  const suggestions = [
    ["Add 3 more images", add("num_imgs", 3), day], ["Add a video", add("num_videos", 1), day],
    ["Publish on a Saturday", over, "Saturday"], ["Publish on a Tuesday", over, "Tuesday"],
    ["Add 5 more links", add("num_hrefs", 5), day], ["Lengthen the title by 3 words", add("n_tokens_title", 3), day],
  ].map(([change, o, d]) => {
    const v = row(M, o, channel, d);
    return { change, delta: MODELS["Gradient Boosting"](M, v) - p, xyz: place(M, v) };
  }).sort((a, b) => b.delta - a.delta);
  const verdict = p >= 0.65 ? "Very likely popular" : p >= 0.52 ? "Leans popular" : p >= 0.48 ? "Toss-up" : p >= 0.35 ? "Leans unpopular" : "Very likely unpopular";
  return { prob: p, verdict, model_probabilities: probs, suggestions, xyz: place(M, x) };
}
