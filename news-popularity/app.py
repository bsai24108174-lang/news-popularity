"""Online News Popularity – Gradio app for Hugging Face Spaces (ZeroGPU, no Dockerfile).

Group: Muhammad Hanzala Rana (24108174) · Muhammad Yawar Abbas (24108288)

* UI + 3D Three.js scene  -> Gradio Blocks
* REST/Python API         -> /gradio_api (api_name="predict" and "predict_raw"), usable with gradio_client
* ZeroGPU                 -> prediction runs inside a @spaces.GPU function (needed for a ZeroGPU Space; models are plain scikit-learn)
"""
import json, os
from pathlib import Path
import numpy as np, pandas as pd, joblib
import gradio as gr

try:
    import spaces
    GPU = spaces.GPU
except Exception:                       # running locally without the `spaces` package
    def GPU(fn=None, **_):
        return fn if fn else (lambda f: f)

ROOT = Path(__file__).parent
gr.set_static_paths(paths=[ROOT / "static"])

# ----------------------------------------------------------------------------- models
B = joblib.load(ROOT / "models/sklearn_bundle.joblib")
FEATS, MODELS, MED = B["feats"], B["models"], B["medians"]
METRICS = json.load(open(ROOT / "docs/metrics.json"))
HEADLINE = "Random Forest"          # best simple model, used for the verdict and the what-if table
SHOWN = ["Logistic Regression", "Decision Tree", "KNN (k=25)", "Random Forest", "AdaBoost"]

@GPU
def score(X: pd.DataFrame) -> dict:
    """Probability of 'popular' from every model (decorated for ZeroGPU Spaces; scikit-learn itself runs on CPU)."""
    X = X[FEATS]
    return {n: MODELS[n].predict_proba(X)[:, 1] for n in SHOWN}

# ----------------------------------------------------------------------------- feature building
CHANNELS = {"Lifestyle": "data_channel_is_lifestyle", "Entertainment": "data_channel_is_entertainment", "Business": "data_channel_is_bus",
            "Social Media": "data_channel_is_socmed", "Tech": "data_channel_is_tech", "World": "data_channel_is_world", "Other": None}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

def build_row(over: dict, channel="Other", day="Wednesday") -> pd.DataFrame:
    r = dict(MED)
    for c in CHANNELS.values():
        if c: r[c] = 0
    if CHANNELS.get(channel): r[CHANNELS[channel]] = 1
    for d in DAYS: r[f"weekday_is_{d.lower()}"] = int(d == day)
    r["is_weekend"] = int(day in ("Saturday", "Sunday"))
    r.update({k: v for k, v in over.items() if k in r})
    r["abs_title_subjectivity"] = abs(r["title_subjectivity"] - 0.5)
    r["abs_title_sentiment_polarity"] = abs(r["title_sentiment_polarity"])
    r["global_rate_positive_words"] = max(0.0, r["global_sentiment_polarity"]) * 0.08 + MED["global_rate_positive_words"] * 0.5
    return pd.DataFrame([r])[FEATS]

def xyz_of(row: pd.DataFrame) -> list:
    z = B["pca"].transform(B["scaler"].transform(row[FEATS]))[0] / B["sd"]
    return [float(v) for v in z]

def _verdict(p):
    return ("Very likely popular" if p >= .65 else "Leans popular" if p >= .52 else "Toss-up" if p >= .48 else
            "Leans unpopular" if p >= .35 else "Very likely unpopular")

def full_result(row: pd.DataFrame, channel="Other", day="Wednesday", over=None) -> dict:
    probs = score(row); p = float(probs[HEADLINE][0])
    suggestions = []
    if over is not None:
        tests = [("Add 3 more images", {"num_imgs": over.get("num_imgs", MED["num_imgs"]) + 3}),
                 ("Add a video", {"num_videos": over.get("num_videos", MED["num_videos"]) + 1}),
                 ("Publish on a weekend", None), ("Publish on a Tuesday", "Tuesday"),
                 ("Add 5 more links", {"num_hrefs": over.get("num_hrefs", MED["num_hrefs"]) + 5}),
                 ("Lengthen the title by 3 words", {"n_tokens_title": over.get("n_tokens_title", MED["n_tokens_title"]) + 3}),
                 ("Make the title more emotional", {"title_subjectivity": min(1.0, over.get("title_subjectivity", MED["title_subjectivity"]) + .3)})]
        frames, names = [], []
        for name, mod in tests:
            o = dict(over); d = day
            if name == "Publish on a weekend": d = "Saturday"
            elif isinstance(mod, str): d = mod
            elif mod: o.update(mod)
            frames.append(build_row(o, channel, d)); names.append(name)
        pr = MODELS[HEADLINE].predict_proba(pd.concat(frames))[:, 1]
        suggestions = sorted([{"change": n, "delta": float(q - p)} for n, q in zip(names, pr)], key=lambda d: -d["delta"])
    return {"probability_popular": p, "label": "popular" if p >= .5 else "not popular", "verdict": _verdict(p),
            "model_probabilities": {k: float(v[0]) for k, v in probs.items()}, "threshold_shares": METRICS["threshold"],
            "suggestions": suggestions, "xyz": xyz_of(row), "prob": p}

# ----------------------------------------------------------------------------- endpoints
def predict(title_words, content_words, links, self_links, images, videos, keywords, channel, day, avg_word_len,
            subjectivity, sentiment, t_subj, t_sent, kw_avg_avg, self_ref):
    over = dict(n_tokens_title=title_words, n_tokens_content=content_words, num_hrefs=links, num_self_hrefs=self_links, num_imgs=images,
                num_videos=videos, num_keywords=keywords, average_token_length=avg_word_len, global_subjectivity=subjectivity,
                global_sentiment_polarity=sentiment, title_subjectivity=t_subj, title_sentiment_polarity=t_sent,
                kw_avg_avg=kw_avg_avg, self_reference_avg_sharess=self_ref)
    res = full_result(build_row(over, channel, day), channel, day, over)
    md = (f"## {res['verdict']}\n**{res['probability_popular']*100:.1f}%** chance of reaching ≥ {res['threshold_shares']:,} shares")
    sug = pd.DataFrame([{"What if you…": s["change"], "Change in popularity chance": f"{s['delta']*100:+.1f} pts"} for s in res["suggestions"]])
    return md, {k: v for k, v in res["model_probabilities"].items()} , sug, res

def predict_raw(features_json: str) -> dict:
    """API: send a JSON object with any subset of the 58 raw dataset features (others default to the training median)."""
    over = json.loads(features_json) if features_json else {}
    r = dict(MED); r.update({k: v for k, v in over.items() if k in r})
    res = full_result(pd.DataFrame([r])[FEATS])
    return {k: res[k] for k in ("probability_popular", "label", "verdict", "model_probabilities", "xyz")}

# ----------------------------------------------------------------------------- 3D scene data (served as a static file)
(ROOT / "static").mkdir(exist_ok=True)
json.dump({"cloud": METRICS["cloud"], "results": METRICS["results"], "literature": METRICS["literature"]}, open(ROOT / "static/scene.json", "w"))

CSS = """
:root{--bg:#070b14;--card:#0f1626;--line:#1f2a44;--ink:#e8ecf4;--mute:#8fa0c0;--amber:#ffb347;--blue:#4aa3ff;--pink:#ff3d81}
.gradio-container{background:var(--bg)!important;max-width:1280px!important}
.hero h1{font-size:2.1rem;margin:.2rem 0;letter-spacing:-.02em;background:linear-gradient(90deg,var(--amber),var(--pink));-webkit-background-clip:text;color:transparent}
.hero p{color:var(--mute);margin:.1rem 0}
#news3d{position:relative;height:560px;border-radius:16px;overflow:hidden;border:1px solid var(--line);background:radial-gradient(120% 120% at 50% 0%,#12203d 0%,#070b14 70%)}
#news3d .nv-canvas{position:absolute;inset:0}
#news3d .nv-bar{position:absolute;top:12px;left:12px;display:flex;gap:6px;z-index:3}
#news3d button{background:rgba(15,22,38,.8);color:var(--mute);border:1px solid var(--line);padding:6px 12px;border-radius:999px;cursor:pointer;font:500 13px system-ui}
#news3d button.on{background:var(--amber);color:#10131c;border-color:var(--amber)}
#news3d .nv-legend{position:absolute;bottom:10px;left:12px;right:12px;color:var(--mute);font:12px system-ui;z-index:3}
#news3d .nv-legend i{display:inline-block;width:9px;height:9px;border-radius:50%;margin:0 5px 0 12px}
#news3d .nv-legend i:first-child{margin-left:0}
#news3d .nv-tip{position:absolute;display:none;background:rgba(7,11,20,.92);border:1px solid var(--line);color:var(--ink);padding:6px 10px;border-radius:8px;font:12px system-ui;pointer-events:none;z-index:4}
.verdict{border:1px solid var(--line);border-radius:14px;padding:6px 18px;background:var(--card)}
table th,table td,.table-wrap{background:var(--card)!important;color:var(--ink)!important}
footer{display:none!important}
"""
VIZ_HTML = """<div id="news3d"><div class="nv-canvas"></div>
<div class="nv-bar"><button data-mode="map" class="on">Article universe</button><button data-mode="bars">Model arena</button></div>
<div class="nv-tip"></div><div class="nv-legend"></div></div>"""
HEAD = '<script src="/gradio_api/file=static/viz.bundle.js" defer></script>'

THEME = gr.themes.Base(primary_hue="amber", neutral_hue="slate").set(body_background_fill="#070b14", block_background_fill="#0f1626",
        block_border_color="#1f2a44", body_text_color="#e8ecf4", input_background_fill="#0b1120", button_primary_background_fill="#ffb347",
        button_primary_text_color="#10131c", table_even_background_fill="#0f1626", table_odd_background_fill="#0b1120", table_border_color="#1f2a44", table_text_color="#e8ecf4")

def table_models():
    rows = [{"Model": r["model"], "Accuracy": round(r["accuracy"], 4), "AUC": round(r["auc"], 4), "F1": round(r["f1"], 4),
             "Precision": round(r["precision"], 4), "Recall": round(r["recall"], 4)} for r in METRICS["results"]]
    return pd.DataFrame(rows).sort_values("Accuracy", ascending=False)

def table_lit():
    ours = max(METRICS["results"], key=lambda r: r["accuracy"])
    rows = [{"Source": "This project – " + ours["model"], "Accuracy": round(ours["accuracy"], 4), "AUC": round(ours["auc"], 4)}]
    rows += [{"Source": l["model"], "Accuracy": l["accuracy"], "AUC": l["auc"] if l["auc"] else "–"} for l in METRICS["literature"]]
    return pd.DataFrame(rows)

with gr.Blocks(title="News Popularity Lab") as demo:
    gr.HTML("""<div class="hero"><h1>News Popularity Lab</h1>
    <p>Will a Mashable-style article cross 1,400 social shares? Tune the article, watch it land in 3D, compare models against published work.</p>
    <p style="font-size:.85rem">Muhammad Hanzala Rana (24108174) · Muhammad Yawar Abbas (24108288)</p></div>""")
    with gr.Tabs():
        with gr.Tab("Predict"):
            with gr.Row():
                with gr.Column(scale=5):
                    with gr.Group():
                        channel = gr.Dropdown(list(CHANNELS), value="Tech", label="Channel")
                        day = gr.Dropdown(DAYS, value="Tuesday", label="Publish day")
                    with gr.Accordion("Article structure", open=True):
                        title_words = gr.Slider(3, 20, 10, step=1, label="Title length (words)")
                        content_words = gr.Slider(0, 4000, 540, step=10, label="Body length (words)")
                        links = gr.Slider(0, 100, 10, step=1, label="Links in article")
                        self_links = gr.Slider(0, 40, 3, step=1, label="Links to other Mashable articles")
                        images = gr.Slider(0, 50, 1, step=1, label="Images")
                        videos = gr.Slider(0, 20, 0, step=1, label="Videos")
                        keywords = gr.Slider(1, 10, 7, step=1, label="Keywords in metadata")
                        avg_word_len = gr.Slider(3, 7, 4.5, step=.05, label="Average word length")
                    with gr.Accordion("Tone & reach signals", open=False):
                        subjectivity = gr.Slider(0, 1, .44, step=.01, label="Body subjectivity")
                        sentiment = gr.Slider(-.5, .8, .12, step=.01, label="Body sentiment polarity")
                        t_subj = gr.Slider(0, 1, .15, step=.01, label="Title subjectivity")
                        t_sent = gr.Slider(-1, 1, 0, step=.01, label="Title sentiment polarity")
                        kw_avg_avg = gr.Slider(0, 15000, 3100, step=50, label="Average shares of this article's keywords")
                        self_ref = gr.Slider(0, 20000, 2200, step=50, label="Average shares of the Mashable articles it links to")
                    go = gr.Button("Predict popularity", variant="primary", size="lg")
                with gr.Column(scale=7):
                    gr.HTML(VIZ_HTML)
                    verdict = gr.Markdown("### Press **Predict** to drop your article into the universe.", elem_classes="verdict")
            with gr.Row():
                probs = gr.Label(label="Model-by-model probability of being popular", num_top_classes=6)
                sugg = gr.Dataframe(label="What would move the needle (patterns in the data, not proof of cause)", interactive=False)
            raw = gr.JSON(visible=False)
            inputs = [title_words, content_words, links, self_links, images, videos, keywords, channel, day, avg_word_len,
                      subjectivity, sentiment, t_subj, t_sent, kw_avg_avg, self_ref]
            go.click(predict, inputs, [verdict, probs, sugg, raw], api_name="predict").then(
                None, [raw], None, js="(d)=>{ if(window.newsVizSet) window.newsVizSet(d); }")
        with gr.Tab("Model comparison"):
            gr.Markdown(f"Hold-out test set: **{METRICS['n_test']:,}** articles (stratified 20 %). Target: *shares ≥ {METRICS['threshold']:,}* (the dataset's median, as in the original study).")
            gr.Dataframe(table_models(), label="Our models", interactive=False)
            gr.Dataframe(table_lit(), label="Comparison with published results on the same dataset", interactive=False)
            gr.Markdown("Published figures are accuracies reported by Fernandes, Vinagre & Cortez (2015); evaluation protocols differ "
                        "(rolling windows vs. a single random split), so read the table as a rough yardstick rather than a like-for-like ranking.")
        with gr.Tab("API"):
            gr.Markdown("""### Use it from code
```python
from gradio_client import Client
c = Client("YOUR-USERNAME/news-popularity")          # your Space id
c.predict('{"num_imgs": 6, "num_videos": 1, "data_channel_is_tech": 1, "kw_avg_avg": 4200}', api_name="/predict_raw")
```
`predict_raw` accepts any subset of the 58 raw dataset features (the rest default to the training median) and returns the probability from each model, the Random Forest verdict, and the 3D coordinates. The *View API* link in the page footer lists both endpoints (`/predict`, `/predict_raw`).""")
            api_in, api_out = gr.Textbox(label="Features JSON", value='{"num_imgs": 6, "num_videos": 1, "data_channel_is_tech": 1, "kw_avg_avg": 4200}'), gr.JSON(label="Response")
            gr.Button("Try it").click(predict_raw, api_in, api_out, api_name="predict_raw")
    demo.load(None, None, None, js="()=>{ if(window.newsViz) window.newsViz.resize(); }")

if __name__ == "__main__":
    demo.queue().launch(theme=THEME, css=CSS, head=HEAD, allowed_paths=[str(ROOT / "static")], footer_links=["api"])
