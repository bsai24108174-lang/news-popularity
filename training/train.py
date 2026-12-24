"""Train the models and export them for the browser. Target: popular = shares >= 1400.

Methods marked [1][2][3] are our implementations of ideas from the IEEE papers in README.md.
Run: python training/train.py
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score

ROOT, SEED = Path(__file__).resolve().parents[1], 42
df = pd.read_csv(ROOT / "data/OnlineNewsPopularity.csv"); df.columns = df.columns.str.strip()
df = df.drop(columns=["url", "timedelta"])
y = (df.pop("shares") >= 1400).astype(int); F = list(df.columns)
Xtr, Xte, ytr, yte = train_test_split(df.values, y.values, test_size=0.2, stratify=y, random_state=SEED)

# Feature selection on training data only
selector = RandomForestClassifier(150, min_samples_leaf=5, n_jobs=-1, random_state=SEED).fit(Xtr, ytr)
top = np.argsort(selector.feature_importances_)[::-1][:20]

# [2] limit outliers (1st to 99th percentile of the training data)
lo, hi = np.percentile(Xtr, [1, 99], axis=0)

# [3] SMOTE: synthetic examples of the smaller class, made between real neighbours
def smote(X, y, k=5):
    rng = np.random.RandomState(SEED)
    small = np.bincount(y).argmin(); need = np.bincount(y).max() - np.bincount(y).min()
    S = X[y == small]; Z = StandardScaler().fit(X).transform(S)
    near = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)[1][:, 1:]
    i = rng.randint(len(S), size=need); j = near[i, rng.randint(k, size=need)]
    new = S[i] + rng.rand(need, 1) * (S[j] - S[i])
    return np.vstack([X, new]), np.concatenate([y, np.full(need, small)])

base = RandomForestClassifier(15, max_depth=8, min_samples_leaf=5, n_jobs=-1, random_state=SEED)
models = {
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=SEED),  # [1]
    "AdaBoost + Random Forest": AdaBoostClassifier(base, n_estimators=15, random_state=SEED),  # [2]
    "SMOTE + Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),  # [3]
    "Random Forest": selector,
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=SEED),
    "KNN (k=25)": make_pipeline(StandardScaler(), KNeighborsClassifier(25)),
    "Naive Bayes": make_pipeline(StandardScaler(), GaussianNB()),
}

def prepare(name, X):
    if name == "AdaBoost + Random Forest": return np.clip(X, lo, hi)
    if name == "SMOTE + Logistic Regression": return X[:, top]
    return X

results = []
for name, m in models.items():
    Xfit, yfit = prepare(name, Xtr), ytr
    if name.startswith("SMOTE"): Xfit, yfit = smote(Xfit, ytr)
    p = m.fit(Xfit, yfit).predict_proba(prepare(name, Xte))[:, 1]
    results.append(dict(model=name, accuracy=accuracy_score(yte, p >= .5), auc=roc_auc_score(yte, p), f1=f1_score(yte, p >= .5)))
    print(results[-1])

def tree(t, leaf):
    return [t.feature.tolist(), t.threshold.tolist(), t.children_left.tolist(), t.children_right.tolist(),
            [round(float(leaf(v[0])), 7) if l < 0 else 0 for v, l in zip(t.value, t.children_left)]]
share = lambda v: v[1] / v.sum()
gb = models["Gradient Boosting"]
ada = models["AdaBoost + Random Forest"]
ssc, slr = [s for _, s in models["SMOTE + Logistic Regression"].steps]
lsc, lr = [s for _, s in models["Logistic Regression"].steps]
full = StandardScaler().fit(df.values); pca = PCA(3, random_state=SEED).fit(full.transform(df.values))
pick = np.random.RandomState(SEED).choice(len(df), 2500, replace=False)
co = pca.transform(full.transform(df.values[pick])); sd = co.std(axis=0)
L = lambda a: np.asarray(a).tolist()
export = dict(
    feats=F, medians=L(df.median().values),
    pca=dict(mean=L(full.mean_), scale=L(full.scale_), center=L(pca.mean_), comp=L(pca.components_), sd=L(sd)),
    gb=dict(init=float(np.log(gb.init_.class_prior_[1] / gb.init_.class_prior_[0])), rate=gb.learning_rate,
            trees=[tree(e[0].tree_, lambda v: v[0]) for e in gb.estimators_]),
    ada=dict(lo=L(lo), hi=L(hi), weights=L(ada.estimator_weights_[:len(ada.estimators_)]),
             forests=[[tree(e.tree_, share) for e in f.estimators_] for f in ada.estimators_]),
    smote=dict(cols=L(top), mean=L(ssc.mean_), scale=L(ssc.scale_), w=L(slr.coef_[0]), b=float(slr.intercept_[0])),
    rf=[tree(e.tree_, share) for e in selector.estimators_],
    dt=[tree(models["Decision Tree"].tree_, share)],
    lr=dict(mean=L(lsc.mean_), scale=L(lsc.scale_), w=L(lr.coef_[0]), b=float(lr.intercept_[0])),
)
(ROOT / "web/model.json").write_text(json.dumps(export, separators=(",", ":")))
scene = dict(results=results, n_test=len(yte), cloud=dict(points=L((co / sd).round(3)), popular=L(y.values[pick])))
(ROOT / "web/scene.json").write_text(json.dumps(scene))
pd.DataFrame(results).round(4).to_csv(ROOT / "docs/results.csv", index=False)

