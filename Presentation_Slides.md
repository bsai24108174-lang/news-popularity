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

## Slide 5: Browser-Based Predictions & Static Hosting
- **Runs in the browser:** `web/predict.js` uses `web/model.json` directly in the client browser — no separate Gradio API backend is needed.
- **Interactive 3D views:** Switch between **Landscape**, **Models**, and **Accuracy** views.
  - **Landscape & Models** update live when you change sliders, channel, or publish day.
  - **Accuracy** stays fixed because it shows hold-out test accuracy on the **7,929 unseen test articles**, not a single-article score.
- **Tabular input:** Models use pre-publication numeric features (counts, metadata, channel, publish day) rather than reading raw article text.
- **Why minimum sliders aren't 0%:** Classifiers output real probabilities (never a hard 0%), and unshown features default to dataset medians — so even extreme/0-word inputs still return a non-zero probability (e.g., *Very likely unpopular*).
- **Hosted on Hugging Face:** Static Space at https://huggingface.co/spaces/HanzuRana/news-popularity-3d.

---

## Slide 6: Live Demo & How to Run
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

## Slide 7: References
1. D. Hosseini, K. Sood, V. Bacha, "News popularity prediction with machine learning," ICCCMLA, 2022. https://ieeexplore.ieee.org/document/9989268
2. D. Dipali, S. Deokar, A. Nayak, A. Shukla, B. P. Chetia, "Predicting online news popularity: a regression-based approach," PuneCon, 2025. https://ieeexplore.ieee.org/document/11379123
3. L. Lou, J. Wang, X. Liu, "A logistic-regression-based reduced model for predicting online news popularity," CCPQT, 2023. https://ieeexplore.ieee.org/document/10336574

Dataset: Online News Popularity, UCI Machine Learning Repository, doi:10.24432/C5NS3V
