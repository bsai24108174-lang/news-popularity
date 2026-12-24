# News Popularity 3D Lab: Project Report

**Group Members:**
- **Muhammad Hanzala Rana** (`24108174`)
- **Muhammad Yawar Abbas** (`24108288`)

**Links:**
- **Live Website:** https://huggingface.co/spaces/HanzuRana/news-popularity-3d
- **Code Repository:** https://github.com/bsai24108174-lang/news-popularity
- **Models Repository:** https://huggingface.co/HanzuRana/news-popularity-models

---

## 1. Overview

News Popularity 3D Lab predicts whether an online article will reach **1,400 social shares** (the dataset median) using the UCI *Online News Popularity* dataset. Predictions and visualizations are presented on an interactive 3D landscape built from 2,500 real articles.

Predictions run **directly in the browser** via the static web application (`web/predict.js` and `web/model.json`) hosted on Hugging Face Spaces, with no separate Gradio API server required.

---

## 2. Dataset

- **Dataset:** Online News Popularity, UCI Machine Learning Repository, `doi:10.24432/C5NS3V`
- **Target:** Binary classification at the dataset median of **1,400 social shares**.
- **Evaluation Split:** Stratified 80/20 split with **7,929 test articles**.

---

## 3. Models and Results

All 8 models were evaluated on the same 80/20 stratified split (7,929 test articles).

| Model | Based on | Accuracy | AUC | F1 |
|---|---|---:|---:|---:|
| **Gradient Boosting** | [1] | 0.669 | 0.730 | 0.700 |
| **Random Forest** | baseline | 0.665 | 0.724 | 0.700 |
| **Logistic Regression** | baseline | 0.655 | 0.708 | 0.684 |
| **AdaBoost + Random Forest** | [2] | 0.644 | 0.686 | 0.682 |
| **Decision Tree** | baseline | 0.638 | 0.687 | 0.662 |
| **KNN (k=25)** | baseline | 0.637 | 0.685 | 0.651 |
| **SMOTE + Logistic Regression** | [3] | 0.629 | 0.674 | 0.643 |
| **Naive Bayes** | baseline | 0.511 | 0.673 | 0.229 |

*Exact values from `docs/results.csv`.*

### Summary of Findings
- **Best overall model:** Gradient Boosting (`[1]`) achieved the highest Accuracy (`0.669`), ROC-AUC (`0.730`), and F1 (`0.700`), slightly ahead of the Random Forest baseline (`0.665` Accuracy, `0.724` AUC, `0.700` F1).
- **Lowest performing model:** Naive Bayes achieved `0.511` Accuracy, `0.673` AUC, and `0.229` F1.

---

## 4. Literature Context (How the 3 IEEE Papers Are Used)

- **[1]** Found gradient boosting best among regression methods. We use gradient boosting as our main classifier.
- **[2]** Found AdaBoost with Random Forest best for predicting share counts, after outlier handling. We adapt it to classification and clip outliers.
- **[3]** Used SMOTE, feature selection, and logistic regression. We do the same with the top 20 features.

These are our own adaptations, not exact replications, so their reported scores are not directly comparable with ours.

---

## 5. Browser-Based Architecture and Deployment

The project is organized into a clean, static web application (`web/`):
- **Frontend & 3D Visualization:** Static HTML/CSS/JS (`web/index.html`, `web/style.css`, `web/app.js`, `web/viz.js`, `web/scene.json`) displaying the 3D landscape of 2,500 real articles and views for **Landscape**, **Models**, and **Accuracy**.
- **In-Browser Prediction:** `web/predict.js` runs predictions directly in the user's browser using the exported `web/model.json`, eliminating the need for a separate backend API server.
- **Hosting:** Deployed to Hugging Face Spaces as a static Space at https://huggingface.co/spaces/HanzuRana/news-popularity-3d, with model artifacts also hosted at https://huggingface.co/HanzuRana/news-popularity-models.

### Running Locally
```bash
python -m http.server -d web     # open http://localhost:8000
pip install -r requirements.txt
python training/train.py         # optional: retrain (needs data/OnlineNewsPopularity.csv)
python deploy_to_hf.py                # update the website
python deploy_to_hf.py --replace-old  # also replace the old API Space and model files
```

---

## 6. References

1. D. Hosseini, K. Sood, V. Bacha, "News popularity prediction with machine learning," ICCCMLA, 2022. https://ieeexplore.ieee.org/document/9989268
2. D. Dipali, S. Deokar, A. Nayak, A. Shukla, B. P. Chetia, "Predicting online news popularity: a regression-based approach," PuneCon, 2025. https://ieeexplore.ieee.org/document/11379123
3. L. Lou, J. Wang, X. Liu, "A logistic-regression-based reduced model for predicting online news popularity," CCPQT, 2023. https://ieeexplore.ieee.org/document/10336574

Dataset: Online News Popularity, UCI Machine Learning Repository, doi:10.24432/C5NS3V
