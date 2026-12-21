# Predicting Online News Popularity: Machine Learning Evaluation, Critical Literature Comparison, and Interactive 3D Web Deployment

**Group Members:**
- **Muhammad Hanzala Rana** (`24108174`)
- **Muhammad Yawar Abbas** (`24108288`)

**Live Deployment Links (Hugging Face):**
- **Model Repository:** https://huggingface.co/HanzuRana/news-popularity-models
- **Gradio Prediction API Space:** https://huggingface.co/spaces/HanzuRana/News_popularity
- **Interactive 3D Website Space (Three.js):** https://huggingface.co/spaces/HanzuRana/news-popularity-3d

---

## Abstract

Predicting whether an online news article will achieve widespread social media engagement before publication is a valuable problem for digital publishers, editors, and content strategists. In this project, we study the UCI *Online News Popularity* dataset (39,644 Mashable articles described by 58 pre-publication features) and formulate popularity prediction as a binary classification task using the standard 1,400-share median threshold. We implement and fairly evaluate six classical machine learning classifiers—Random Forest, AdaBoost, Logistic Regression, Decision Tree, K-Nearest Neighbors (KNN), and Naive Bayes—on a stratified 80/20 hold-out split (7,929 test articles). Our best model, Random Forest, achieves **66.5% accuracy**, **0.724 ROC-AUC**, and **0.700 F1-score**, closely matching the original benchmark of Fernandes, Vinagre, and Cortez (2015). We critically compare our approach against two peer-reviewed studies—Fernandes et al. (2015) and Tsai & Wu (2022)—highlighting how problem framing, feature modalities, and evaluation protocols drive reported accuracy differences. Finally, we engineer a decoupled, zero-Docker, three-repository cloud architecture on Hugging Face comprising a dedicated Model Repository, a live Gradio Prediction API Space, and a static Three.js 3D Website Space that visualizes articles and model benchmarks in real time.

---

## 1. Introduction

### 1.1 Background and Motivation
Digital newsrooms publish hundreds of articles daily across diverse channels such as Technology, Business, Entertainment, Lifestyle, Social Media, and World News. Because reader attention is scarce, social media sharing has become a primary driver of web traffic and ad revenue. While post-publication signals (such as early click-through rates or first-hour retweet velocity) can predict virality accurately, editors need **pre-publication** decision support—tools that estimate an article's popularity potential from its draft text, metadata, links, multimedia elements, and scheduled publication time before it goes live.

### 1.2 Problem Statement
Given 58 pre-publication numerical and categorical features extracted from an online news article (including word counts, link structure, image/video counts, keyword historical performance, sentiment/subjectivity polarity, content channel, and day of week), predict whether the article will reach or exceed **1,400 social shares** (`popular = 1` if `shares ≥ 1,400`, else `0`).

### 1.3 Project Objectives
1. **Critical Literature Comparison:** Review and compare two peer-reviewed papers on the UCI *Online News Popularity* dataset—Fernandes, Vinagre & Cortez (2015) and Tsai & Wu (2022).
2. **Fair Empirical Evaluation:** Train and evaluate six distinct scikit-learn classifiers on a single consistent train/test split using standardized metrics (Accuracy, ROC-AUC, F1, Precision, Recall).
3. **Decoupled Cloud Deployment:** Split the system into three separate Hugging Face repositories (Model Repo, Gradio API Space, and Static Three.js 3D Frontend Space) with no Dockerfile and free-tier hosting.
4. **Interactive 3D Decision Support:** Provide an intuitive web interface where users can tune article attributes, receive live API predictions and "what-if" editorial suggestions, and inspect their article inside a 3D PCA article universe alongside a 3D model comparison arena.

---

## 2. Literature Review: Summary of Both Papers

### 2.1 Paper 1 — Fernandes, Vinagre & Cortez (2015)
- **Full Citation:** Fernandes, K., Vinagre, P., & Cortez, P. (2015). *A Proactive Intelligent Decision Support System for Predicting the Popularity of Online News*. In *Progress in Artificial Intelligence (EPIA 2015)*, Lecture Notes in Computer Science, vol. 9273, pp. 535–546. Springer.
- **Objective:** Introduce the Mashable *Online News Popularity* dataset and design a proactive intelligent decision support system (IDSS) that predicts article popularity prior to publication and suggests actionable content optimizations.
- **Dataset & Framing:** Collected 39,644 Mashable articles published over two years (2013–2015) with 58 predictive features spanning six categories: words, links, digital media, publication time, keywords, and natural language processing (LDA topics, sentiment, and subjectivity). Popularity was binarized at the dataset median of **1,400 shares**, yielding an approximately balanced dataset (~53% popular / ~47% unpopular).
- **Methodology & Evaluation:** Evaluated five classifiers—Random Forest (RF), AdaBoost, Support Vector Machines (SVM), K-Nearest Neighbors (KNN), and Naive Bayes (NB)—using a **rolling-window** temporal evaluation scheme to respect chronological order.
- **Key Results:** Random Forest achieved the best performance (**67% accuracy**, **0.73 AUC**), followed closely by AdaBoost (**66% accuracy**) and SVM (**66% accuracy**), while KNN and Naive Bayes reached **62% accuracy**. Keyword historical performance (`kw_avg_avg`), content channel, and weekend publication were identified as top drivers.

### 2.2 Paper 2 — Tsai & Wu (2022)
- **Full Citation:** Tsai, M.-J., & Wu, Y.-Q. (2022). *Predicting online news popularity based on machine learning*. *Computers & Electrical Engineering*, Elsevier.
- **Objective:** Improve online news popularity prediction by addressing the skewed, heavy-tailed distribution of viral news shares and enriching the UCI Mashable tabular features with visual sentiment cues extracted from article cover images.
- **Dataset & Framing:** Built upon the UCI *Online News Popularity* dataset while incorporating visual cover-image features quantified via **DeepSentiBank** (adjective–noun pairs capturing visual emotion). Rather than treating popularity strictly as a balanced 50/50 median split, the authors framed viral news detection as an **imbalanced / anomaly-detection** problem.
- **Methodology:** Compared tree-based ensemble classifiers (**Random Forest**, **XGBoost**, and **LightGBM**) against a **One-Class SVM combined with an Autoencoder** designed to model the distribution of typical articles and flag high-impact/viral outliers.
- **Key Results:** The **One-Class SVM + Autoencoder** architecture achieved the highest reported performance at **88% accuracy**, outperforming standard tree-boosting baselines under their imbalanced visual + tabular problem formulation.

---

## 3. Critical Comparison of Both Papers and Our Approach

| Dimension | Fernandes et al. (2015) | Tsai & Wu (2022) | Our Project (2026) |
|---|---|---|---|
| **Dataset** | UCI *Online News Popularity* (39,644 Mashable articles) | UCI *Online News Popularity* + cover-image visual features | UCI *Online News Popularity* (39,644 Mashable articles) |
| **Feature Modality** | 58 tabular pre-publication features (text stats, links, media counts, NLP, time) | Tabular features + DeepSentiBank visual sentiment features | 58 tabular pre-publication features |
| **Target Framing** | Binary classification (`shares ≥ 1,400`, balanced median split) | Imbalanced / anomaly-detection framing for viral articles | Binary classification (`shares ≥ 1,400`, balanced median split) |
| **Models Evaluated** | Random Forest, AdaBoost, SVM, KNN, Naive Bayes | Random Forest, LightGBM, XGBoost, One-Class SVM + Autoencoder | Random Forest, AdaBoost, Logistic Regression, Decision Tree, KNN (k=25), Naive Bayes |
| **Evaluation Protocol** | Rolling-window temporal validation | Train/test split on imbalanced framing | Stratified 80/20 hold-out split (7,929 test articles) |
| **Best Reported Metric** | Random Forest: **67.0% Acc**, **0.730 AUC** | One-Class SVM + Autoencoder: **88.0% Acc** | Random Forest: **66.5% Acc**, **0.724 AUC**, **0.700 F1** |
| **Strengths** | Clean, reproducible pre-publication benchmark; respects temporal order | Incorporates multimodal (image) signals; handles skew/virality explicitly | Transparent 6-model comparison, live cloud API, interactive 3D visualization & what-if tool |
| **Limitations** | No visual or raw-text embeddings; modest ceiling (~67%) on tabular stats alone | Not directly comparable to 1,400-share median accuracy due to different framing & extra image data | Single static split (not rolling window); tabular features only |

---

## 4. Experimental Setup and System Architecture

### 4.1 Dataset and Preprocessing
We use the UCI *Online News Popularity* dataset (`OnlineNewsPopularity.csv`, 39,644 rows, 61 columns). Non-predictive identifiers (`url` and `timedelta`) are removed, leaving **58 numeric predictive features** and the target column `shares`. The binary label is defined as `y = 1` if `shares ≥ 1,400` and `0` otherwise.

- **Train/Test Split:** Stratified 80/20 split (`train_test_split(..., test_size=0.2, stratify=y, random_state=42)`), producing 31,715 training articles and **7,929 hold-out test articles**.
- **Feature Scaling & 3D Projection:** Distance- and gradient-based models (Logistic Regression, KNN) use `StandardScaler` inside scikit-learn pipelines. Separately, a `StandardScaler` + 3-component `PCA` projection is fitted on the training set to map any 58-dimensional article into 3D coordinates `(PC1, PC2, PC3)` normalized by standard deviation for visualization.
- **Inference Defaults:** Training-set feature medians are saved in `sklearn_bundle.joblib` so that partial user inputs (via the 16 UI sliders or `/predict_raw` JSON) cleanly default unspecified features to realistic dataset medians.

### 4.2 Models Implemented
All six models are trained and serialized together in `sklearn_bundle.joblib` (`scikit-learn==1.9.1`, `joblib==1.6.0`):
1. **Random Forest** (`n_estimators=200`, `max_depth=14`, `min_samples_leaf=5`) — our headline model.
2. **AdaBoost** (boosted decision stumps).
3. **Logistic Regression** (standardized linear baseline).
4. **Decision Tree** (`max_depth=6`, interpretable tree baseline).
5. **K-Nearest Neighbors** (`k=25`, standardized distance-based classifier).
6. **Gaussian Naive Bayes** (probabilistic independence baseline).

### 4.3 Three-Repository Hugging Face Cloud Architecture (No Docker)
To separate model artifacts, backend inference, and frontend presentation cleanly on the free tier without Dockerfiles, we deployed three independent Hugging Face repositories:

```text
┌────────────────────────────────────┐
│  1. Model Repo (Hugging Face Hub)  │
│  HanzuRana/news-popularity-models  │
│  • sklearn_bundle.joblib (22 MB)   │
│  • metrics.json, results.csv       │
│  • config.json, requirements.txt   │
└─────────────────┬──────────────────┘
                  │ hf_hub_download()
                  ▼
┌────────────────────────────────────┐
│  2. Gradio API Space (ZeroGPU)     │
│  HanzuRana/News_popularity         │
│  • Loads bundle from Model Repo    │
│  • @spaces.GPU inference wrapper   │
│  • Exposes /predict & /predict_raw │
└─────────────────┬──────────────────┘
                  │ @gradio/client (live HTTPS/SSE)
                  ▼
┌────────────────────────────────────┐
│  3. Static 3D Website Space        │
│  HanzuRana/news-popularity-3d      │
│  • HTML / CSS / Three.js WebGL     │
│  • 3D Article Universe & Arena     │
│  • Live verdict, probs & what-ifs  │
└────────────────────────────────────┘
```

---

## 5. Results and Analysis

### 5.1 Quantitative Model Performance
Table 5.1 summarizes the hold-out test performance across all six classifiers on the 7,929 test articles.

| Model | Accuracy | ROC-AUC | F1-Score |
|---|---:|---:|---:|
| **Random Forest** | **0.665** | **0.724** | **0.700** |
| **AdaBoost** | 0.662 | 0.721 | 0.693 |
| **Logistic Regression** | 0.655 | 0.708 | 0.684 |
| **Decision Tree (depth 6)** | 0.638 | 0.687 | 0.662 |
| **KNN (k = 25)** | 0.637 | 0.685 | 0.651 |
| **Naive Bayes** | 0.511 | 0.673 | 0.229 |

### 5.2 Key Observations from Evaluation
- **Ensemble Dominance:** Random Forest (66.5% accuracy, 0.724 AUC) and AdaBoost (66.2% accuracy, 0.721 AUC) outperform single-tree, linear, and distance-based models, capturing non-linear interactions between channel, keyword history, and timing.
- **Close Alignment with Fernandes et al. (2015):** Our Random Forest lands within **0.5 percentage points** of Fernandes et al.'s 67.0% accuracy and **0.006** of their 0.730 AUC, validating the fairness and reproducibility of our pipeline.
- **Naive Bayes Collapse on F1:** While Naive Bayes achieves a moderate ROC-AUC (0.673), its accuracy (51.1%) and F1 (0.229) suffer severely because correlated features (e.g., keyword min/avg/max shares and sentiment ratios) violate its conditional independence assumption.
- **Most Informative Features:** Random Forest feature importance highlights `kw_avg_avg` (average shares of the article's keywords), content channel (`data_channel_is_*`), `is_weekend`, `kw_max_avg`, and `self_reference_*_shares`.

### 5.3 Live API and 3D Frontend Verification
Testing the live deployment confirmed end-to-end integration:
- Submitting a default Tech article published on Tuesday (10 title words, 540 body words, 10 links, 1 image, 0 videos, `kw_avg_avg = 3100`) to `HanzuRana/News_popularity` returns **"Leans popular" (61.3% probability)**, individual probabilities across all five shown models, 3D PCA coordinates `[-0.126, -0.339, -0.120]`, and ranked "what-if" editorial suggestions (e.g., *Publish on a weekend: +18.6 pts*, *Add 5 more links: +3.6 pts*).
- In `HanzuRana/news-popularity-3d`, the Three.js WebGL scene renders:
  1. **Article Universe:** A 3D PCA point cloud of test articles colored by popularity (amber for popular, blue for unpopular), with an animated pulsing beacon and drop-beam marking the user's live predicted article.
  2. **Model Arena:** Animated 3D bar charts with hover tooltips comparing our models (amber) directly against Fernandes et al. (2015) and Tsai & Wu (2022) (purple).

---

## 6. Discussion

### 6.1 Why Tabular Popularity Prediction Plateaus Near ~67%
On the 1,400-share median split using tabular pre-publication features alone, both our models (66.5%) and Fernandes et al. (2015) (67.0%) plateau in the mid-to-high 60% range. Social media sharing is heavily influenced by exogenous factors absent from tabular metadata: breaking news cycles, influencer retweets, visual appeal of the cover image, and the actual semantic hook of the headline.

### 6.2 Interpreting Tsai & Wu (2022)'s 88% Accuracy Fairly
A critical takeaway from our literature comparison is that raw accuracy numbers cannot be compared blindly across papers with different problem framings:
- **Feature Advantage:** Tsai & Wu (2022) augmented the Mashable dataset with visual cover-image features extracted via DeepSentiBank.
- **Task Framing:** Their One-Class SVM + Autoencoder targeted an imbalanced viral/anomaly framing rather than the 50/50 median split of 1,400 shares.
In a fair tabular-only 1,400-share comparison, tree ensembles (Random Forest / AdaBoost) consistently sit around 66–67% accuracy, whereas multimodal features and alternative class definitions account for the jump reported in Tsai & Wu (2022).

### 6.3 Limitations and Editorial Responsibility
The "what-if" table in our application reflects statistical correlations in historical Mashable data (2013–2015), not causal guarantees. Editors should treat these suggestions as exploratory hypotheses rather than prescriptive rules, and avoid optimizing purely for clickbait sentiment at the expense of journalistic quality.

---

## 7. Conclusion and Future Work

We successfully built, evaluated, and deployed an end-to-end online news popularity prediction system across three decoupled Hugging Face repositories. Our Random Forest classifier (66.5% accuracy, 0.724 AUC) closely reproduces the classic benchmark of Fernandes et al. (2015), while our critical analysis contextualizes the higher accuracy reported by Tsai & Wu (2022) through multimodal features and anomaly-detection framing. The live Static Three.js frontend connects seamlessly to our Gradio API Space, turning tabular ML predictions into an interactive 3D visual experience.

**Future Work:**
1. Incorporate transformer-based headline embeddings (e.g., DeBERTa / RoBERTa) and cover-image visual embeddings (CLIP) to bridge the gap toward multimodal performance.
2. Adopt rolling-window temporal cross-validation to measure concept drift over time.
3. Add SHAP force plots to the API response for per-article local explainability.

---

## 8. References

1. Fernandes, K., Vinagre, P., & Cortez, P. (2015). *A Proactive Intelligent Decision Support System for Predicting the Popularity of Online News*. In Proceedings of the 17th Portuguese Conference on Artificial Intelligence (EPIA 2015), pp. 535–546. Springer.
2. Tsai, M.-J., & Wu, Y.-Q. (2022). *Predicting online news popularity based on machine learning*. *Computers & Electrical Engineering*, Elsevier.
3. Fernandes, K., Vinagre, P., Cortez, P., & Sernadela, P. (2015). *Online News Popularity* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5NS3V
4. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.
5. Abid, A., et al. (2019). *Gradio: Hassle-Free Sharing and Testing of ML Models in the Wild*. arXiv:1906.02569.
6. Three.js Contributors. *Three.js – JavaScript 3D Library*. https://threejs.org/
7. Hugging Face. *Hugging Face Hub & Spaces Documentation*. https://huggingface.co/docs
