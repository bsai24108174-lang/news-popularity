# News Popularity 3D Lab — Presentation Slides

*Group Members: Muhammad Hanzala Rana (`24108174`), Muhammad Yawar Abbas (`24108288`)*

---

## Slide 1: Title Slide
**Title:** News Popularity 3D Lab  
**Subtitle:** Predicting whether an online article will reach 1,400 social shares, shown on a 3D landscape of 2,500 real articles  
**Group Members:**
- Muhammad Hanzala Rana (`24108174`)
- Muhammad Yawar Abbas (`24108288`)

**Links:**
- Live: https://huggingface.co/spaces/HanzuRana/news-popularity-3d
- Code: https://github.com/bsai24108174-lang/news-popularity
- Models: https://huggingface.co/HanzuRana/news-popularity-models

---

## Slide 2: Problem & Dataset
- **Goal:** Predict whether an online article will reach **1,400 social shares** (the dataset median).
- **Dataset:** Online News Popularity, UCI Machine Learning Repository (`doi:10.24432/C5NS3V`).
- **Evaluation:** Stratified 80/20 split (**7,929 test articles**).
- **Visualization:** Interactive 3D landscape built from **2,500 real articles**.

---

## Slide 3: How the 3 IEEE Papers Are Used
- **[1] Hosseini, Sood & Bacha (ICCCMLA, 2022):** Found gradient boosting best among regression methods. We use gradient boosting as our main classifier.
- **[2] Dipali et al. (PuneCon, 2025):** Found AdaBoost with Random Forest best for predicting share counts, after outlier handling. We adapt it to classification and clip outliers.
- **[3] Lou, Wang & Liu (CCPQT, 2023):** Used SMOTE, feature selection, and logistic regression. We do the same with the top 20 features.

*Note: These are our own adaptations, not exact replications, so their reported scores are not directly comparable with ours.*

---

## Slide 4: Models & Results (80/20 Stratified Split, 7,929 Test Articles)

| Model | Based on | Accuracy | AUC | F1 |
|---|---|---:|---:|---:|
| **Gradient Boosting** | [1] | 0.669 | 0.730 | 0.700 |
| Random Forest | baseline | 0.665 | 0.724 | 0.700 |
| Logistic Regression | baseline | 0.655 | 0.708 | 0.684 |
| AdaBoost + Random Forest | [2] | 0.644 | 0.686 | 0.682 |
| Decision Tree | baseline | 0.638 | 0.687 | 0.662 |
| KNN (k=25) | baseline | 0.637 | 0.685 | 0.651 |
| SMOTE + Logistic Regression | [3] | 0.629 | 0.674 | 0.643 |
| Naive Bayes | baseline | 0.511 | 0.673 | 0.229 |

---

## Slide 5: Browser-Based Predictions & How It Works
- **How it predicts:** `14 sliders + Channel/Day` → `44 hidden features default to dataset medians` → `web/predict.js runs exported model.json in the browser` → `Gradient Boosting verdict + model probabilities + what-if suggestions + 3D marker` (no backend API needed).
- **Interactive 3D views:**
  - **Landscape:** 2,500 real articles mapped with PCA (ground position = first 2 PCA components, height = article density, color = popularity rate, pink beacon = your article, green/red arcs = what-if changes).
  - **Models:** Live probability orbits for each model, labeled by paper source or `Baseline`.
  - **Accuracy:** Fixed hold-out test accuracy on the **7,929 unseen test articles**, not a single-article score.
- **Tabular input:** Models use pre-publication numeric features (counts, metadata, channel, publish day) rather than reading raw article text.
- **Why minimum sliders aren't 0%:** Classifiers output real probabilities (never a hard 0%), and unshown features default to dataset medians — so even extreme/0-word inputs still return a non-zero probability (e.g., *Very likely unpopular*).
- **Hosted on Hugging Face:** Static Space at https://huggingface.co/spaces/HanzuRana/news-popularity-3d.

---

## Slide 6: Our Project vs. the 3 IEEE Papers (and the 3D Space)
**Where each sits in the 3D app:**
- **Landscape view:** Shows **2,500 real articles** and drops your current article marker on top.
- **Models & Accuracy views:** Compare all **8 models** on the exact same **7,929 test articles** — highlighting our 3 paper adaptations (`[1]` Gradient Boosting, `[2]` AdaBoost + Random Forest, `[3]` SMOTE + Logistic Regression) alongside our 5 baselines. They are *not* the papers' original reported scores, since those used different setups.

**What the papers' approaches can do that ours does not:**
- **`[1]` & `[2]`** predict **continuous share counts** (regression) rather than only a binary popular/unpopular label (`≥ 1,400` shares).
- **`[3]`** focuses on a **reduced feature set** (feature selection) with SMOTE balancing to simplify the model.

**What our project does better:**
- Fair, apples-to-apples comparison of **8 models** on the **exact same 80/20 stratified split** (`7,929` test articles).
- Live, interactive **browser-based 3D visualization** with instant predictions and zero backend server needed.

**What our current models can never do (by design):**
- Cannot read or understand **raw article text, headlines, or cover images** — tabular pre-publication numbers only.
- Cannot predict **exact share counts** (binary `≥ 1,400` threshold only).
- Cannot tell which single model is "right" on a brand-new unseen article before its real shares are known.

---

## Slide 7: Live Demo & How to Run
- **Live demo:** https://huggingface.co/spaces/HanzuRana/news-popularity-3d
- **Run locally:**
  ```bash
  python -m http.server -d web     # open http://localhost:8000
  pip install -r requirements.txt
  python training/train.py         # optional: retrain (needs data/OnlineNewsPopularity.csv)
  python deploy_to_hf.py                # update the website
  python deploy_to_hf.py --replace-old  # also replace the old API Space and model files
  ```

---

## Slide 8: References
1. D. Hosseini, K. Sood, V. Bacha, "News popularity prediction with machine learning," ICCCMLA, 2022. https://ieeexplore.ieee.org/document/9989268
2. D. Dipali, S. Deokar, A. Nayak, A. Shukla, B. P. Chetia, "Predicting online news popularity: a regression-based approach," PuneCon, 2025. https://ieeexplore.ieee.org/document/11379123
3. L. Lou, J. Wang, X. Liu, "A logistic-regression-based reduced model for predicting online news popularity," CCPQT, 2023. https://ieeexplore.ieee.org/document/10336574

Dataset: Online News Popularity, UCI Machine Learning Repository, doi:10.24432/C5NS3V
