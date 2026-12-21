---
title: News Popularity Lab
emoji: 📰
colorFrom: yellow
colorTo: pink
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
---

# News Popularity Lab

Predict whether an online news article will reach **≥ 1,400 social shares** (the dataset median), explore the dataset as a 3D
universe built with **Three.js**, and compare our models with published results.

**Group members:** Muhammad Hanzala Rana (24108174) · Muhammad Yawar Abbas (24108288)

## What is inside

| Part | Where |
|---|---|
| Dataset (UCI *Online News Popularity*, 39,644 articles, 58 features) | `data/OnlineNewsPopularity.csv` |
| Training + comparison of 6 scikit-learn classifiers | `training/train.py` → `models/`, `docs/metrics.json`, `docs/results.csv` |
| Web app + API (Gradio, deployable on ZeroGPU, **no Dockerfile**) | `app.py`, `requirements.txt` |
| 3D scene (Three.js, bundled) | `static/viz.bundle.js` (source: `web_src/viz.js`) |
| One-command Space upload | `deploy_to_hf.py` |

## Results (simple 80/20 stratified train/test split, 7,929 test articles)

| Model | Accuracy | AUC | F1 |
|---|---|---|---|
| Random Forest | **0.665** | **0.724** | 0.700 |
| AdaBoost | 0.662 | 0.721 | 0.693 |
| Logistic Regression | 0.655 | 0.708 | 0.684 |
| Decision Tree (depth 6) | 0.638 | 0.687 | 0.662 |
| KNN (k = 25) | 0.637 | 0.685 | 0.651 |
| Naive Bayes | 0.511 | 0.673 | 0.229 |

Most informative features (Random Forest importance): content channel, `kw_avg_avg`, `is_weekend`, `kw_max_avg`, `self_reference_*_shares`.

### Comparison with published work (same dataset, same 1,400-share threshold)

| Source | Model | Accuracy | AUC |
|---|---|---|---|
| **This project** | Random Forest | 0.665 | 0.724 |
| Fernandes, Vinagre & Cortez (2015) | Random Forest | 0.67 | 0.73 |
| Fernandes et al. (2015) | AdaBoost | 0.66 | – |
| Fernandes et al. (2015) | SVM | 0.66 | – |
| Fernandes et al. (2015) | KNN | 0.62 | – |
| Fernandes et al. (2015) | Naive Bayes | 0.62 | – |

Our simple Random Forest lands within about a point of the original study's best model. The published figures use a different
evaluation protocol (rolling windows), so treat the table as a yardstick, not a strict ranking.

References: Fernandes, K., Vinagre, P., Cortez, P. (2015) *A Proactive Intelligent Decision Support System for Predicting the
Popularity of Online News*, EPIA 2015 · Fernandes, Vinagre, Cortez & Sernadela (2015), *Online News Popularity*, UCI ML Repository,
doi:10.24432/C5NS3V · 

## Run locally

```bash
pip install -r requirements.txt
python app.py            # http://127.0.0.1:7860
python training/train.py # optional: retrain everything (under a minute)
```

## API

```python
from gradio_client import Client
c = Client("YOUR-USERNAME/news-popularity")
c.predict('{"num_imgs": 6, "num_videos": 1, "data_channel_is_tech": 1, "kw_avg_avg": 4200}', api_name="/predict_raw")
```
`/predict_raw` takes any subset of the 58 raw features (the rest default to the training median). `/predict` is the form used by the UI.

## Deploy on Hugging Face Spaces (ZeroGPU)

1. Create a write token at huggingface.co/settings/tokens.
2. `pip install huggingface_hub && export HF_TOKEN=hf_xxx && python deploy_to_hf.py YOUR-USERNAME/news-popularity`
3. Space → **Settings → Hardware → ZeroGPU**. (If your account cannot host ZeroGPU, leave it on free *CPU basic*; the same code runs there.)

The Space uses the Gradio SDK, so there is no Dockerfile. Prediction runs inside a `@spaces.GPU` function (required for ZeroGPU Spaces; the models themselves are plain scikit-learn).

## GitHub

```bash
git lfs install && git init && git add . && git commit -m "News Popularity Lab" 
git branch -M main && git remote add origin https://github.com/YOU/news-popularity.git && git push -u origin main
```
