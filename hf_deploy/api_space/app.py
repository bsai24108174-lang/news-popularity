"""News Popularity Prediction API – Gradio Space (ZeroGPU, no Dockerfile).

Loads trained models from HanzuRana/news-popularity-models and exposes /predict and /predict_raw
for the 3D Website Space (HanzuRana/news-popularity-3d) and external clients.

Group: Muhammad Hanzala Rana (24108174) · Muhammad Yawar Abbas (24108288)
"""
import json
import os
import joblib
import pandas as pd
import gradio as gr
from huggingface_hub import hf_hub_download

try:
    import spaces
    GPU = spaces.GPU
except Exception:
    def GPU(fn=None, **_):
        return fn if fn else (lambda f: f)

MODEL_REPO_ID = os.environ.get("MODEL_REPO_ID", "HanzuRana/news-popularity-models")

# ----------------------------------------------------------------------------- load from HF Model repo
bundle_path = hf_hub_download(repo_id=MODEL_REPO_ID, filename="sklearn_bundle.joblib")
metrics_path = hf_hub_download(repo_id=MODEL_REPO_ID, filename="metrics.json")

B = joblib.load(bundle_path)
FEATS, MODELS, MED = B["feats"], B["models"], B["medians"]
with open(metrics_path, encoding="utf-8") as f:
    METRICS = json.load(f)

HEADLINE = "Random Forest"
SHOWN = ["Logistic Regression", "Decision Tree", "KNN (k=25)", "Random Forest", "AdaBoost"]

@GPU
def score(X: pd.DataFrame) -> dict:
    """Probability of 'popular' from every model (decorated for ZeroGPU Spaces)."""
    X = X[FEATS]
    return {n: MODELS[n].predict_proba(X)[:, 1] for n in SHOWN}

# ----------------------------------------------------------------------------- feature building
CHANNELS = {
    "Lifestyle": "data_channel_is_lifestyle",
    "Entertainment": "data_channel_is_entertainment",
    "Business": "data_channel_is_bus",
    "Social Media": "data_channel_is_socmed",
    "Tech": "data_channel_is_tech",
    "World": "data_channel_is_world",
    "Other": None,
}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

def build_row(over: dict, channel="Other", day="Wednesday") -> pd.DataFrame:
    r = dict(MED)
    for c in CHANNELS.values():
        if c:
            r[c] = 0
    if CHANNELS.get(channel):
        r[CHANNELS[channel]] = 1
    for d in DAYS:
        r[f"weekday_is_{d.lower()}"] = int(d == day)
    r["is_weekend"] = int(day in ("Saturday", "Sunday"))
    r.update({k: v for k, v in over.items() if k in r})
    r["abs_title_subjectivity"] = abs(r["title_subjectivity"] - 0.5)
    r["abs_title_sentiment_polarity"] = abs(r["title_sentiment_polarity"])
    r["global_rate_positive_words"] = (
        max(0.0, r["global_sentiment_polarity"]) * 0.08 + MED["global_rate_positive_words"] * 0.5
    )
    return pd.DataFrame([r])[FEATS]

def xyz_of(row: pd.DataFrame) -> list:
    z = B["pca"].transform(B["scaler"].transform(row[FEATS]))[0] / B["sd"]
    return [float(v) for v in z]

def _verdict(p: float) -> str:
    return (
        "Very likely popular" if p >= 0.65 else
        "Leans popular" if p >= 0.52 else
        "Toss-up" if p >= 0.48 else
        "Leans unpopular" if p >= 0.35 else
        "Very likely unpopular"
    )

def full_result(row: pd.DataFrame, channel="Other", day="Wednesday", over=None) -> dict:
    probs = score(row)
    p = float(probs[HEADLINE][0])
    suggestions = []
    if over is not None:
        tests = [
            ("Add 3 more images", {"num_imgs": over.get("num_imgs", MED["num_imgs"]) + 3}),
            ("Add a video", {"num_videos": over.get("num_videos", MED["num_videos"]) + 1}),
            ("Publish on a weekend", None),
            ("Publish on a Tuesday", "Tuesday"),
            ("Add 5 more links", {"num_hrefs": over.get("num_hrefs", MED["num_hrefs"]) + 5}),
            ("Lengthen the title by 3 words", {"n_tokens_title": over.get("n_tokens_title", MED["n_tokens_title"]) + 3}),
            ("Make the title more emotional", {"title_subjectivity": min(1.0, over.get("title_subjectivity", MED["title_subjectivity"]) + 0.3)}),
        ]
        frames, names = [], []
        for name, mod in tests:
            o = dict(over)
            d = day
            if name == "Publish on a weekend":
                d = "Saturday"
            elif isinstance(mod, str):
                d = mod
            elif mod:
                o.update(mod)
            frames.append(build_row(o, channel, d))
            names.append(name)
        pr = MODELS[HEADLINE].predict_proba(pd.concat(frames))[:, 1]
        suggestions = sorted(
            [{"change": n, "delta": float(q - p)} for n, q in zip(names, pr)],
            key=lambda d: -d["delta"],
        )
    return {
        "probability_popular": p,
        "label": "popular" if p >= 0.5 else "not popular",
        "verdict": _verdict(p),
        "model_probabilities": {k: float(v[0]) for k, v in probs.items()},
        "threshold_shares": METRICS["threshold"],
        "suggestions": suggestions,
        "xyz": xyz_of(row),
        "prob": p,
    }

# ----------------------------------------------------------------------------- endpoints
def predict(
    title_words, content_words, links, self_links, images, videos, keywords,
    channel, day, avg_word_len, subjectivity, sentiment, t_subj, t_sent, kw_avg_avg, self_ref
):
    over = dict(
        n_tokens_title=title_words,
        n_tokens_content=content_words,
        num_hrefs=links,
        num_self_hrefs=self_links,
        num_imgs=images,
        num_videos=videos,
        num_keywords=keywords,
        average_token_length=avg_word_len,
        global_subjectivity=subjectivity,
        global_sentiment_polarity=sentiment,
        title_subjectivity=t_subj,
        title_sentiment_polarity=t_sent,
        kw_avg_avg=kw_avg_avg,
        self_reference_avg_sharess=self_ref,
    )
    res = full_result(build_row(over, channel, day), channel, day, over)
    md = (
        f"## {res['verdict']}\n"
        f"**{res['probability_popular'] * 100:.1f}%** chance of reaching ≥ {res['threshold_shares']:,} shares"
    )
    sug = pd.DataFrame([
        {"What if you…": s["change"], "Change in popularity chance": f"{s['delta'] * 100:+.1f} pts"}
        for s in res["suggestions"]
    ])
    return md, {k: v for k, v in res["model_probabilities"].items()}, sug, res

def predict_raw(features_json: str) -> dict:
    """API: send a JSON object with any subset of the 58 raw dataset features."""
    over = json.loads(features_json) if features_json else {}
    r = dict(MED)
    r.update({k: v for k, v in over.items() if k in r})
    res = full_result(pd.DataFrame([r])[FEATS])
    return {k: res[k] for k in ("probability_popular", "label", "verdict", "model_probabilities", "xyz")}

CSS = """
:root{--bg:#070b14;--card:#0f1626;--line:#1f2a44;--ink:#e8ecf4;--mute:#8fa0c0;--amber:#ffb347;--pink:#ff3d81}
.gradio-container{background:var(--bg)!important;max-width:1100px!important}
.hero h1{font-size:2rem;margin:.2rem 0;background:linear-gradient(90deg,var(--amber),var(--pink));-webkit-background-clip:text;color:transparent}
.hero p{color:var(--mute);margin:.15rem 0}
.hero a{color:var(--amber);text-decoration:none}
"""

THEME = gr.themes.Base(primary_hue="amber", neutral_hue="slate").set(
    body_background_fill="#070b14",
    block_background_fill="#0f1626",
    block_border_color="#1f2a44",
    body_text_color="#e8ecf4",
    input_background_fill="#0b1120",
    button_primary_background_fill="#ffb347",
    button_primary_text_color="#10131c",
)

with gr.Blocks(title="News Popularity API") as demo:
    gr.HTML("""<div class="hero">
      <h1>News Popularity Prediction API</h1>
      <p>Powered by models from <a href="https://huggingface.co/HanzuRana/news-popularity-models" target="_blank">HanzuRana/news-popularity-models</a>
      · Interactive 3D frontend at <a href="https://huggingface.co/spaces/HanzuRana/news-popularity-3d" target="_blank">HanzuRana/news-popularity-3d</a></p>
      <p style="font-size:.85rem">Muhammad Hanzala Rana (24108174) · Muhammad Yawar Abbas (24108288)</p>
    </div>""")

    with gr.Tabs():
        with gr.Tab("Predict API (/predict)"):
            with gr.Row():
                with gr.Column():
                    channel = gr.Dropdown(list(CHANNELS), value="Tech", label="Channel")
                    day = gr.Dropdown(DAYS, value="Tuesday", label="Publish day")
                    title_words = gr.Slider(3, 20, 10, step=1, label="Title length (words)")
                    content_words = gr.Slider(0, 4000, 540, step=10, label="Body length (words)")
                    links = gr.Slider(0, 100, 10, step=1, label="Links in article")
                    self_links = gr.Slider(0, 40, 3, step=1, label="Links to other Mashable articles")
                    images = gr.Slider(0, 50, 1, step=1, label="Images")
                    videos = gr.Slider(0, 20, 0, step=1, label="Videos")
                with gr.Column():
                    keywords = gr.Slider(1, 10, 7, step=1, label="Keywords in metadata")
                    avg_word_len = gr.Slider(3, 7, 4.5, step=0.05, label="Average word length")
                    subjectivity = gr.Slider(0, 1, 0.44, step=0.01, label="Body subjectivity")
                    sentiment = gr.Slider(-0.5, 0.8, 0.12, step=0.01, label="Body sentiment polarity")
                    t_subj = gr.Slider(0, 1, 0.15, step=0.01, label="Title subjectivity")
                    t_sent = gr.Slider(-1, 1, 0, step=0.01, label="Title sentiment polarity")
                    kw_avg_avg = gr.Slider(0, 15000, 3100, step=50, label="Average shares of keywords")
                    self_ref = gr.Slider(0, 20000, 2200, step=50, label="Average shares of referenced articles")
            go = gr.Button("Predict popularity", variant="primary", size="lg")
            verdict = gr.Markdown("### Press **Predict popularity** to run inference.")
            with gr.Row():
                probs = gr.Label(label="Model-by-model probability", num_top_classes=6)
                sugg = gr.Dataframe(label="What-if suggestions", interactive=False)
            raw = gr.JSON(label="Full JSON payload (consumed by 3D Website Space)")
            inputs = [
                title_words, content_words, links, self_links, images, videos, keywords,
                channel, day, avg_word_len, subjectivity, sentiment, t_subj, t_sent, kw_avg_avg, self_ref
            ]
            go.click(predict, inputs, [verdict, probs, sugg, raw], api_name="predict")

        with gr.Tab("Model comparison"):
            gr.Markdown(
                f"Hold-out test set: **{METRICS['n_test']:,}** articles (stratified 20%). "
                f"Target: *shares ≥ {METRICS['threshold']:,}* (the dataset's median, as in the original study)."
            )
            ours_df = pd.DataFrame([
                {
                    "Model": r["model"],
                    "Accuracy": round(r["accuracy"], 4),
                    "AUC": round(r["auc"], 4),
                    "F1": round(r["f1"], 4),
                    "Precision": round(r["precision"], 4),
                    "Recall": round(r["recall"], 4),
                }
                for r in METRICS["results"]
            ]).sort_values("Accuracy", ascending=False)
            best = max(METRICS["results"], key=lambda r: r["accuracy"])
            lit_rows = [{"Source": "This project – " + best["model"], "Accuracy": round(best["accuracy"], 4), "AUC": round(best["auc"], 4)}]
            lit_rows += [{"Source": l["model"], "Accuracy": l["accuracy"], "AUC": l["auc"] if l["auc"] else "–"} for l in METRICS["literature"]]
            gr.Dataframe(ours_df, label="Our models", interactive=False)
            gr.Dataframe(pd.DataFrame(lit_rows), label="Comparison with published results on the same dataset", interactive=False)
            gr.Markdown(
                "References: (1) Fernandes, K., Vinagre, P., & Cortez, P. (2015) *A Proactive Intelligent Decision Support System for Predicting the Popularity of Online News*, EPIA 2015 · "
                "(2) Tsai, M.-J., & Wu, Y.-Q. (2022) *Predicting online news popularity based on machine learning*, Computers & Electrical Engineering · "
                "Dataset: UCI ML Repository (doi:10.24432/C5NS3V). "
                "Evaluation protocols differ (rolling windows / imbalanced anomaly framing with image features vs. our 80/20 split), so treat the table as a yardstick."
            )

        with gr.Tab("Raw JSON API (/predict_raw)"):
            gr.Markdown("""```python
from gradio_client import Client
c = Client("HanzuRana/News_popularity")
c.predict('{"num_imgs": 6, "num_videos": 1, "data_channel_is_tech": 1, "kw_avg_avg": 4200}', api_name="/predict_raw")
```""")
            api_in = gr.Textbox(
                label="Features JSON",
                value='{"num_imgs": 6, "num_videos": 1, "data_channel_is_tech": 1, "kw_avg_avg": 4200}',
            )
            api_out = gr.JSON(label="Response")
            gr.Button("Try /predict_raw", variant="primary").click(predict_raw, api_in, api_out, api_name="predict_raw")

if __name__ == "__main__":
    demo.queue().launch(theme=THEME, css=CSS, footer_links=["api"])
