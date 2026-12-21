# News Popularity Lab

Predict whether an online news article will reach **≥ 1,400 social shares** (the UCI *Online News Popularity* dataset median), explore the dataset in an interactive **Three.js 3D universe**, and compare our models against two published research papers.

**Group Members:** Muhammad Hanzala Rana (`24108174`) · Muhammad Yawar Abbas (`24108288`)

---

## Live Hugging Face Links (3-Repo Architecture, No Docker)

| Component | Hugging Face URL | SDK / Type |
|---|---|---|
| **Model Repo** | https://huggingface.co/HanzuRana/news-popularity-models | Model Repo (`sklearn_bundle.joblib`, `metrics.json`, `config.json`) |
| **Prediction API Space** | https://huggingface.co/spaces/HanzuRana/News_popularity | Gradio SDK (`@spaces.GPU`, `/predict`, `/predict_raw`) |
| **3D Website Space** | https://huggingface.co/spaces/HanzuRana/news-popularity-3d | Static SDK (HTML / CSS / Three.js) connected live to API Space |

---

## Repository Structure

```text
.
├── hf_deploy/
│   ├── model_repo/          # Uploaded to HanzuRana/news-popularity-models
│   ├── api_space/           # Uploaded to HanzuRana/News_popularity
│   ├── web_3d_space/        # Uploaded to HanzuRana/news-popularity-3d
│   └── deploy_all.py        # Deployment script (reads HF_TOKEN from env)
├── news-popularity/
│   ├── training/train.py    # Trains & evaluates 6 scikit-learn classifiers
│   ├── models/              # Trained sklearn_bundle.joblib
│   ├── docs/                # metrics.json and results.csv
│   ├── web_src/viz.js       # Three.js 3D visualization source
│   ├── static/              # Bundled Three.js scene + scene.json
│   └── app.py               # Standalone local Gradio app
├── .gitignore
├── .gitattributes
└── README.md
```

---

## Model Evaluation Results

Hold-out test set: **7,929 articles** (80/20 stratified split of 39,644 Mashable articles, 58 features, target: `shares ≥ 1,400`).

| Model | Accuracy | AUC | F1 |
|---|---:|---:|---:|
| **Random Forest** | **0.665** | **0.724** | **0.700** |
| AdaBoost | 0.662 | 0.721 | 0.693 |
| Logistic Regression | 0.655 | 0.708 | 0.684 |
| Decision Tree (depth 6) | 0.638 | 0.687 | 0.662 |
| KNN (k = 25) | 0.637 | 0.685 | 0.651 |
| Naive Bayes | 0.511 | 0.673 | 0.229 |

### Comparison with Published Research

| Source / Model | Accuracy | AUC | Notes |
|---|---:|---:|---|
| **This Project — Random Forest** | **0.665** | **0.724** | 80/20 stratified split, 58 tabular features |
| Fernandes, Vinagre & Cortez (2015) — Random Forest | 0.670 | 0.730 | Rolling-window evaluation, tabular features |
| Fernandes et al. (2015) — AdaBoost | 0.660 | – | Rolling-window evaluation |
| Fernandes et al. (2015) — SVM | 0.660 | – | Rolling-window evaluation |
| Fernandes et al. (2015) — KNN | 0.620 | – | Rolling-window evaluation |
| Fernandes et al. (2015) — Naive Bayes | 0.620 | – | Rolling-window evaluation |
| Tsai & Wu (2022) — One-Class SVM + Autoencoder | 0.880 | – | Imbalanced anomaly framing + DeepSentiBank cover-image features |

---

## How to Run Locally

### 1. Run the Standalone App
```bash
cd news-popularity
pip install -r requirements.txt
python app.py
# Open http://127.0.0.1:7860
```

### 2. Retrain Models (Optional)
Download `OnlineNewsPopularity.csv` from the UCI ML Repository into `news-popularity/data/`, then run:
```bash
cd news-popularity
python training/train.py
```

### 3. Call the Live Hugging Face API from Python
```python
from gradio_client import Client

client = Client("HanzuRana/News_popularity")
result = client.predict(
    '{"num_imgs": 6, "num_videos": 1, "data_channel_is_tech": 1, "kw_avg_avg": 4200}',
    api_name="/predict_raw",
)
print(result)
```

---

## References & Credits

1. Fernandes, K., Vinagre, P., & Cortez, P. (2015). *A Proactive Intelligent Decision Support System for Predicting the Popularity of Online News*. EPIA 2015, Springer.
2. Tsai, M.-J., & Wu, Y.-Q. (2022). *Predicting online news popularity based on machine learning*. Computers & Electrical Engineering.
3. Dataset: Fernandes, K., Vinagre, P., Cortez, P., & Sernadela, P. (2015). *Online News Popularity*. UCI Machine Learning Repository (`doi:10.24432/C5NS3V`).
4. Open-source libraries: `scikit-learn`, `pandas`, `numpy`, `joblib`, `Gradio`, `@gradio/client`, `huggingface_hub`, and `Three.js`.
