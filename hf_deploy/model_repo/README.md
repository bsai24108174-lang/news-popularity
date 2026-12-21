---
license: mit
tags:
  - tabular-classification
  - scikit-learn
  - news-popularity
  - uci-ml
---

# News Popularity Models

Trained scikit-learn classification bundle and evaluation artifacts for predicting whether an online news article will reach **≥ 1,400 social shares** (UCI *Online News Popularity* dataset, 39,644 articles, 58 features).

**Group members:** Muhammad Hanzala Rana (24108174) · Muhammad Yawar Abbas (24108288)

## Related Spaces
- **Gradio API Space (ZeroGPU):** [HanzuRana/News_popularity](https://huggingface.co/spaces/HanzuRana/News_popularity)
- **3D Website Space (Three.js):** [HanzuRana/news-popularity-3d](https://huggingface.co/spaces/HanzuRana/news-popularity-3d)

## Published Research Compared
1. **Fernandes, K., Vinagre, P., & Cortez, P. (2015)** — *A Proactive Intelligent Decision Support System for Predicting the Popularity of Online News*, EPIA 2015 (Random Forest: 0.67 acc, 0.73 AUC).
2. **Tsai, M.-J., & Wu, Y.-Q. (2022)** — *Predicting online news popularity based on machine learning*, Computers & Electrical Engineering (One-Class SVM + Autoencoder: 0.88 acc).

## Files
- `sklearn_bundle.joblib` — Trained classifiers, feature list, training medians, StandardScaler, and 3D PCA projection.
- `metrics.json` — Hold-out test metrics, 3D article point cloud, and published benchmark figures.
- `results.csv` — Summary table of model evaluation metrics.
- `config.json` — Model metadata and environment configuration.
- `requirements.txt` — Python dependencies for loading the bundle.

## Test Results (80/20 stratified split, 7,929 test articles)

| Model | Accuracy | AUC | F1 |
|---|---:|---:|---:|
| Random Forest | **0.665** | **0.724** | 0.700 |
| AdaBoost | 0.662 | 0.721 | 0.693 |
| Logistic Regression | 0.655 | 0.708 | 0.684 |
| Decision Tree (depth 6) | 0.638 | 0.687 | 0.662 |
| KNN (k = 25) | 0.637 | 0.685 | 0.651 |
| Naive Bayes | 0.511 | 0.673 | 0.229 |

## Usage

```python
import joblib
from huggingface_hub import hf_hub_download

bundle_path = hf_hub_download(
    repo_id="HanzuRana/news-popularity-models",
    filename="sklearn_bundle.joblib",
)
bundle = joblib.load(bundle_path)
print("Models:", list(bundle["models"].keys()))
```
