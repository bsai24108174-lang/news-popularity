# News Popularity Lab — 10-Minute Final Presentation Slides

*11 slides · ~10 minutes total · Ready for PowerPoint, Google Slides, or Marp*

---

## Slide 1: Title Slide (0:30)
**Title:** News Popularity Lab: ML Evaluation, Literature Comparison & 3D Web Deployment  
**Subtitle:** Predicting Social Media Shares Before Publication on Hugging Face  
**Group Members:**
- Muhammad Hanzala Rana (`24108174`)
- Muhammad Yawar Abbas (`24108288`)

*Speaker Note:* Introduce the team and the core question: can we predict whether a news article will reach 1,400+ social shares before it is even published?

---

## Slide 2: Problem & Motivation (0:45)
- **Challenge:** Digital newsrooms publish hundreds of articles daily, competing for limited reader attention.
- **Goal:** Pre-publication decision support — estimate popularity from draft metadata, links, media, sentiment, and publish day.
- **Dataset:** UCI *Online News Popularity* (39,644 Mashable articles, 58 features).
- **Target:** Binary classification at the dataset median (**≥ 1,400 shares** = Popular).

*Speaker Note:* Emphasize that we only use pre-publication signals, not early clicks or retweets.

---

## Slide 3: Research Paper 1 — Fernandes, Vinagre & Cortez (2015) (1:00)
- **Paper:** *A Proactive Intelligent Decision Support System for Predicting the Popularity of Online News* (EPIA 2015).
- **Framing:** 58 tabular features, balanced binary split at 1,400 shares.
- **Evaluation:** Rolling-window temporal validation.
- **Results:**
  - **Random Forest:** **67% Accuracy, 0.73 AUC** (Best)
  - **AdaBoost / SVM:** 66% Accuracy
  - **KNN / Naive Bayes:** 62% Accuracy
- **Takeaway:** Keyword history, channel, and weekend timing are the strongest tabular signals.

---

## Slide 4: Research Paper 2 — Tsai & Wu (2022) (1:00)
- **Paper:** *Predicting online news popularity based on machine learning* (*Computers & Electrical Engineering*, 2022).
- **Innovation:** Added **visual cover-image sentiment** features (DeepSentiBank) to the UCI tabular data.
- **Framing:** Imbalanced / anomaly-detection framing for viral news.
- **Models:** Random Forest, LightGBM, XGBoost, and **One-Class SVM + Autoencoder**.
- **Result:** **88% Accuracy** with One-Class SVM + Autoencoder.

---

## Slide 5: Critical Comparison — Paper 1 vs. Paper 2 vs. Ours (1:00)

| Aspect | Fernandes et al. (2015) | Tsai & Wu (2022) | Our Project |
|---|---|---|---|
| **Features** | 58 tabular | Tabular + Cover-image (DeepSentiBank) | 58 tabular |
| **Framing** | ≥ 1,400 shares (50/50) | Imbalanced viral anomaly | ≥ 1,400 shares (50/50) |
| **Best Model** | Random Forest | One-Class SVM + Autoencoder | Random Forest |
| **Accuracy / AUC** | 67.0% / 0.730 | 88.0% / – | **66.5% / 0.724** |

*Speaker Note:* Highlight why Tsai & Wu's 88% is not an apples-to-apples jump over 67% — it uses visual features and a different anomaly framing.

---

## Slide 6: Experimental Setup & 6-Model Pipeline (0:45)
- **Split:** Stratified 80/20 hold-out (**31,715 train / 7,929 test**).
- **Preprocessing:** StandardScaler for linear/distance models; training medians saved for partial API inputs; 3D PCA fitted for visualization.
- **6 Classifiers Evaluated:** Random Forest, AdaBoost, Logistic Regression, Decision Tree (depth 6), KNN (k=25), Naive Bayes.
- **Serialized Bundle:** `sklearn_bundle.joblib` (22 MB) + `metrics.json`.

---

## Slide 7: Our Results & Feature Insights (1:00)

| Model | Accuracy | AUC | F1 |
|---|---:|---:|---:|
| **Random Forest** | **0.665** | **0.724** | **0.700** |
| **AdaBoost** | 0.662 | 0.721 | 0.693 |
| **Logistic Regression** | 0.655 | 0.708 | 0.684 |
| **Decision Tree** | 0.638 | 0.687 | 0.662 |
| **KNN (k=25)** | 0.637 | 0.685 | 0.651 |
| **Naive Bayes** | 0.511 | 0.673 | 0.229 |

- **Top Drivers:** `kw_avg_avg`, content channel, `is_weekend`, `kw_max_avg`, `self_reference_*_shares`.
- **Matches Fernandes et al. (2015)** within 0.5 pts on accuracy and 0.006 on AUC.

---

## Slide 8: 3-Repo Hugging Face Architecture (No Docker) (1:00)
1. **Model Repo:** `HanzuRana/news-popularity-models`
   - Hosts `sklearn_bundle.joblib`, `metrics.json`, `config.json`.
2. **Gradio API Space:** `HanzuRana/News_popularity`
   - Downloads model via `hf_hub_download()`, runs `@spaces.GPU`, exposes `/predict` & `/predict_raw`.
3. **Static 3D Website Space:** `HanzuRana/news-popularity-3d`
   - Pure HTML/CSS/Three.js calling the API Space live via `@gradio/client`.

---

## Slide 9: Live Demo (2:00)
*Switch to browser: https://huggingface.co/spaces/HanzuRana/news-popularity-3d*
1. Tune article sliders (Channel, Publish day, Links, Images) and click **Predict popularity**.
2. Show the live API verdict, 5-model probability bars, and **What-if suggestions** (e.g., *Publish on a weekend: +18.6 pts*).
3. Orbit the **3D Article Universe** (pulsing marker dropping into the PCA point cloud).
4. Flip to **Model Arena** (3D bars with hover tooltips comparing our models vs. both papers).

---

## Slide 10: Discussion & Limitations (0:45)
- **Tabular Ceiling (~67%):** Exogenous factors (breaking news, influencers, headline semantics, cover image) drive virality beyond metadata.
- **Correlation ≠ Causation:** "What-if" suggestions reflect historical Mashable patterns (2013–2015), not guaranteed causal lifts.
- **Future Work:** Add Transformer headline embeddings + CLIP image features, rolling-window validation, and SHAP explanations.

---

## Slide 11: Conclusion & Q&A (0:15)
- Fairly evaluated 6 models and reproduced Fernandes et al. (2015) within 0.5%.
- Critically compared tabular vs. multimodal/anomaly approaches (Tsai & Wu, 2022).
- Deployed a live, decoupled 3-repo Hugging Face system with an interactive Three.js 3D frontend.
- **Thank you! Questions?**
