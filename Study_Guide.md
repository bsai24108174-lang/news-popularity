# News Popularity 3D Lab — Viva & Presentation Study Guide

**Group Members:** Muhammad Hanzala Rana (`24108174`) · Muhammad Yawar Abbas (`24108288`)  
**Live Website:** https://huggingface.co/spaces/HanzuRana/news-popularity-3d  
**GitHub Repo:** https://github.com/bsai24108174-lang/news-popularity  
**Models Repo:** https://huggingface.co/HanzuRana/news-popularity-models

---

## 1. Quick Elevator Pitch (30 Seconds)

**News Popularity 3D Lab** is a machine learning web app that predicts whether an online news article will reach **1,400 or more social shares** (the median of the UCI *Online News Popularity* dataset) **before it is published**. We trained and compared **8 models** on the same 80/20 stratified split (**7,929 unseen test articles**), exported the trained models to `web/model.json`, and deployed a static **browser-based 3D visualization** on Hugging Face Spaces with zero backend server required.

---

## 2. Core Questions & Answers

### Q1. What is your project?
A pre-publication popularity predictor and interactive 3D visualizer built on the **UCI Online News Popularity** dataset (`doi:10.24432/C5NS3V`). It classifies an article as likely to reach **≥ 1,400 social shares** (popular) or not, and drops the article onto a **3D landscape of 2,500 real articles**.

### Q2. Did you train the models? How?
**Yes.** All 8 models were trained with **scikit-learn** on an **80/20 stratified split**:
- **Training set (80%):** Used to train the models.
- **Test set (20%):** **7,929 unseen articles** never shown during training, used to measure real test performance.
- After training, the models were exported to `web/model.json` so predictions run directly in the user's browser.
- Optional retraining command: `python training/train.py` (with `data/OnlineNewsPopularity.csv`).

### Q3. Which algorithm does it use to predict?
Our headline prediction comes from **Gradient Boosting** (inspired by paper `[1]`, Hosseini et al., 2022), which achieved the best overall performance across all three metrics.

| Model | Based on | Accuracy | AUC | F1 |
|---|---|---:|---:|---:|
| **Gradient Boosting** | `[1]` Hosseini 2022 (Our Best) | **0.669** | **0.730** | **0.700** |
| Random Forest | Baseline | 0.665 | 0.724 | 0.700 |
| Logistic Regression | Baseline | 0.655 | 0.708 | 0.684 |
| AdaBoost + Random Forest | `[2]` Dipali 2025 | 0.644 | 0.686 | 0.682 |
| Decision Tree | Baseline | 0.638 | 0.687 | 0.662 |
| KNN (`k=25`) | Baseline | 0.637 | 0.685 | 0.651 |
| SMOTE + Logistic Regression | `[3]` Lou 2023 | 0.629 | 0.674 | 0.643 |
| Naive Bayes | Baseline | 0.511 | 0.673 | 0.229 |

### Q4. How does the app predict step by step?
1. You pick **Channel**, **Publish day**, and adjust the **14 sliders**.
2. `web/app.js` gathers those inputs into a feature object.
3. The remaining **44 unshown features** (out of 58 total) automatically default to the **dataset median**.
4. `web/predict.js` evaluates the exported models from `web/model.json` **directly in the browser** — no Gradio/Python API server is needed.
5. The UI updates with:
   - The **Gradient Boosting verdict & probability** (e.g., *Leans popular — 61.3%*).
   - **Model-by-model probabilities** shown side-by-side.
   - **What-if suggestions** showing which small changes raise or lower the score.
   - The **3D article marker** on the PCA landscape.

### Q5. What do the sliders do? How do you get the best output?
Every slider controls a **pre-publication** feature (no post-publication clicks or early retweets):
- **Channel & Publish day:** Topic category (`Tech`, `Business`, `Entertainment`, `Lifestyle`, `Social Media`, `World`, `Other`) and day of week.
- **Article structure:** Title length (words), body length (words), links in article, links to other Mashable articles, images, videos, keywords in metadata, average word length.
- **Tone & reach signals:** Body subjectivity, body sentiment polarity, title subjectivity, title sentiment polarity, average shares of keywords (`kw_avg_avg`), average shares of referenced articles (`self_reference_avg_sharess`).

**How to get a higher / popular prediction:**
Check the **"What would move the needle"** panel — it runs real what-if checks for your current article. In general, higher historical keyword shares (`kw_avg_avg`), higher referenced article shares, weekend publishing, more links/images, and favorable channels tend to increase the predicted probability.

---

## 3. Tough Viva Questions (That Your Sir Will Likely Ask)

### Q6. Why is your accuracy ~66.9% and not 90%?
Because the models only see **pre-publication tabular metadata** (counts, timing, keyword history, sentiment numbers). They cannot see breaking news cycles, influencer retweets, headline wording/semantics, or cover image quality. On the balanced 1,400-share median split using tabular features alone, ~66.9% accuracy and 0.730 AUC is realistic and honest.

### Q7. Why aren't the 3 IEEE papers' original reported scores in your table?
Because our models are **our own adaptations** for fair binary classification on the exact same 80/20 split — **not exact replications**. Papers `[1]` and `[2]` focused on **regression** (predicting share counts), and `[3]` used SMOTE + reduced features with their own setup, so their reported scores are not directly comparable to ours.

### Q8. Why does Naive Bayes score so poorly (0.511 Accuracy, 0.229 F1)?
Naive Bayes assumes all input features are conditionally independent. That assumption is strongly violated in this dataset (e.g., keyword statistics, sentiment, and link features are correlated), leading to weak precision/recall balance even though its AUC is 0.673.

### Q9. Why does the "Accuracy" tab NOT change when I move the sliders?
Because **Accuracy** displays each model's **fixed hold-out test accuracy** measured on the **7,929 unseen test articles**. Test accuracy is a property of the trained model across the whole test set — it does not depend on a single article. The **Landscape** and **Models** tabs are the ones that update live.

### Q10. Why is the prediction still not 0% when every slider is set to minimum?
Two honest reasons:
1. Classifiers like Gradient Boosting and Logistic Regression output **probabilities** (`0% < p < 100%`), never a hard `0%`.
2. The 14 sliders only control 14 of the 58 features — the remaining **44 features** default to **dataset medians**, so the model never receives "all zeros."

### Q11. Why didn't you add a "write your own article" text box?
Because our trained models are **tabular models** (numeric inputs only) — they cannot read raw English sentences or images. A browser could only count words and would have to fill in median guesses for historical keyword shares and sentiment features.

### Q12. What does the 3D Landscape show?
- **Ground position (X, Z):** First 2 **PCA components** of **2,500 real articles**.
- **Height (Y):** Density of similar articles (taller = more similar articles in that area).
- **Color:** Yellow = mostly popular, purple = mixed, blue = mostly unpopular.
- **Pink beacon:** Your current article's predicted position.
- **Green / Red arcs:** What-if suggestions that help (green) or hurt (red) your predicted probability.

### Q13. What do the 3D "Models" and "Accuracy" orbit views show?
Each model is drawn as a colored orbit ring with a floating label showing its **name, paper source (or `Baseline`), and percentage**:
- `Gradient Boosting [1] Hosseini 2022 (Our Best)`
- `AdaBoost + RF [2] Dipali 2025`
- `SMOTE + LogReg [3] Lou 2023`
- `Random Forest (Baseline)`
- `Logistic Regression (Baseline)`
- `Decision Tree (Baseline)`

The further a planet travels around its orbit, the higher its live probability (**Models** view) or test accuracy (**Accuracy** view).

### Q14. What can the papers' approaches do that ours cannot — and what does ours do better?
- **Papers `[1]` & `[2]`** predict **continuous share counts** (regression), while ours predicts binary `≥ 1,400` shares.
- **Paper `[3]`** focuses on a **reduced feature set** with SMOTE balancing.
- **Our project does better** by comparing **8 models fairly on one exact 80/20 split** (`7,929` test articles) and delivering a **live, interactive browser-based 3D app** with instant what-if analysis and zero backend server.
- **What our current models can never do (by design):** read raw article text/headlines, analyze cover images, predict exact share counts, or know which single model is "right" on a brand-new article before its real shares are known.

### Q15. How did you build, organize, and host the project?
- **Repository layout:** `training/` (model training), `web/` (static HTML/CSS/JS + Three.js + `model.json` + `scene.json`), `docs/results.csv` (exact metrics), `README.md`, `Project_Report.md`, `Presentation_Slides.md`, `deploy_to_hf.py`.
- **Source code:** Hosted on GitHub (`bsai24108174-lang/news-popularity`).
- **Live deployment:** Static Hugging Face Space (`HanzuRana/news-popularity-3d`) — no Docker or backend API server needed, keeping it fast, reliable, and free.
- **Model storage:** Hugging Face model repo (`HanzuRana/news-popularity-models`).

---

## 4. Team Work Division (50 / 50)

### Muhammad Hanzala Rana (`24108174`)
- **Dataset & Preprocessing:** UCI *Online News Popularity* dataset loading, binary target creation (`≥ 1,400` shares), 80/20 stratified split (`7,929` test articles), and median defaults for unshown features.
- **Paper Adaptations & Main Model:** Implemented and evaluated **Gradient Boosting (`[1]`)**, **AdaBoost + Random Forest (`[2]`)**, and **SMOTE + Logistic Regression (`[3]`)**, plus model export to `web/model.json`.
- **Deployment & Repo:** Set up the GitHub repository, Hugging Face model repo, and static Space deployment (`deploy_to_hf.py`).
- **Presentation Slides to Lead:** **Slide 1 (Title), Slide 2 (Problem & Dataset), Slide 3 (3 IEEE Papers), Slide 5 (Browser-Based Predictions & How It Works).**
- **Viva Questions to Own:** `Q1`, `Q2`, `Q4`, `Q6`, `Q7`, `Q15`.

### Muhammad Yawar Abbas (`24108288`)
- **Baseline Models & Evaluation:** Implemented and evaluated the 5 baselines (**Random Forest, Logistic Regression, Decision Tree, KNN `k=25`, Naive Bayes**) and compiled the 8-model comparison metrics (`docs/results.csv`).
- **3D Visualization & Frontend UI:** Built and integrated the interactive Three.js 3D scene (**Landscape**, **Models**, and **Accuracy** orbit views with labels), sliders, what-if suggestions panel, and accuracy table (`web/index.html`, `web/app.js`, `web/viz.js`, `web/style.css`).
- **Documentation & Live Demo:** Co-authored `Project_Report.md`, `Presentation_Slides.md`, and led testing of the sliders and live 3D views.
- **Presentation Slides to Lead:** **Slide 4 (Models & Results), Slide 6 (Our Project vs. the 3 IEEE Papers), Slide 7 (Live Demo & How to Run), Slide 8 (References).**
- **Viva Questions to Own:** `Q3`, `Q5`, `Q8`, `Q9`, `Q10`, `Q11`, `Q12`, `Q13`, `Q14`.

*(Tip: Both of you should still read all Q&A items above in case your Sir asks either of you a question from the other person's part.)*

---

## 5. References

1. D. Hosseini, K. Sood, V. Bacha, "News popularity prediction with machine learning," ICCCMLA, 2022. https://ieeexplore.ieee.org/document/9989268
2. D. Dipali, S. Deokar, A. Nayak, A. Shukla, B. P. Chetia, "Predicting online news popularity: a regression-based approach," PuneCon, 2025. https://ieeexplore.ieee.org/document/11379123
3. L. Lou, J. Wang, X. Liu, "A logistic-regression-based reduced model for predicting online news popularity," CCPQT, 2023. https://ieeexplore.ieee.org/document/10336574

Dataset: Online News Popularity, UCI Machine Learning Repository, `doi:10.24432/C5NS3V`
