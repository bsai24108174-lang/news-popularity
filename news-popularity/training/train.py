"""Simple train/test split + classic scikit-learn models.

Target: popular = shares >= 1400 (median split, as in Fernandes et al. 2015).
Run:  python training/train.py
"""
import json
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, precision_score, recall_score

ROOT, SEED, THRESH = Path(__file__).resolve().parents[1], 42, 1400
df = pd.read_csv(ROOT / "data/OnlineNewsPopularity.csv"); df.columns = df.columns.str.strip()
df = df.drop(columns=["url", "timedelta"])
shares = df.pop("shares"); y = (shares >= THRESH).astype(int); FEATS = list(df.columns)
Xtr, Xte, ytr, yte = train_test_split(df, y, test_size=0.2, stratify=y, random_state=SEED)

models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "Naive Bayes":         make_pipeline(StandardScaler(), GaussianNB()),
    "KNN (k=25)":          make_pipeline(StandardScaler(), KNeighborsClassifier(25)),
    "Decision Tree":       DecisionTreeClassifier(max_depth=6, random_state=SEED),
    "Random Forest":       RandomForestClassifier(150, min_samples_leaf=5, n_jobs=-1, random_state=SEED),
    "AdaBoost":            AdaBoostClassifier(n_estimators=200, random_state=SEED),
}
results = []
for n, m in models.items():
    m.fit(Xtr, ytr); p = m.predict_proba(Xte)[:, 1]; pred = (p >= .5).astype(int)
    results.append(dict(model=n, accuracy=accuracy_score(yte, pred), auc=roc_auc_score(yte, p), f1=f1_score(yte, pred),
                        precision=precision_score(yte, pred), recall=recall_score(yte, pred))); print(results[-1])

rf = models["Random Forest"]
top = sorted(zip(FEATS, rf.feature_importances_), key=lambda t: -t[1])[:15]
scaler = StandardScaler().fit(df); pca = PCA(3, random_state=SEED).fit(scaler.transform(df))
samp = np.random.RandomState(SEED).choice(len(df), 2500, replace=False)
co = pca.transform(scaler.transform(df.iloc[samp])); sd = co.std(axis=0)
cloud = dict(points=(co / sd).round(3).tolist(), popular=y.values[samp].tolist())
joblib.dump(dict(models=models, scaler=scaler, pca=pca, sd=sd, feats=FEATS, medians=df.median().to_dict()), ROOT / "models/sklearn_bundle.joblib", compress=3)
lit = [dict(model="Random Forest (Fernandes et al. 2015)", accuracy=0.67, auc=0.73), dict(model="AdaBoost (Fernandes et al. 2015)", accuracy=0.66, auc=None),
       dict(model="SVM (Fernandes et al. 2015)", accuracy=0.66, auc=None), dict(model="KNN (Fernandes et al. 2015)", accuracy=0.62, auc=None),
       dict(model="Naive Bayes (Fernandes et al. 2015)", accuracy=0.62, auc=None)]
json.dump(dict(results=results, top_features=top, literature=lit, cloud=cloud, n_train=len(Xtr), n_test=len(Xte), threshold=THRESH),
          open(ROOT / "docs/metrics.json", "w"), indent=1)
pd.DataFrame(results).round(4).to_csv(ROOT / "docs/results.csv", index=False)
