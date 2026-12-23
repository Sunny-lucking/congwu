#!/usr/bin/env python3
"""在 95 维整段特征（440 条 / 21 猫）上比较模型，协议：
  A) GroupKFold(5) 单次           —— 与 MeowScope 公开的 60.2% 同口径
  B) 重复分层分组 5 折（5 seeds）  —— 更稳
  C) LOSO（留一猫）
"""
import json
import pathlib
import warnings

warnings.filterwarnings("ignore")
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss, confusion_matrix

ROOT = pathlib.Path(__file__).resolve().parent
raw = json.loads((ROOT / "exp_v2_features.json").read_text(encoding="utf-8"))
rows = raw["rows"]
CLASSES = ["brushing", "feeding", "isolation"]
X = np.array([r["vector"] for r in rows], dtype=float)
y = np.array([CLASSES.index(r["label"]) for r in rows])
groups = np.array([r["cat_id"] for r in rows])
print("样本", len(X), "维度", X.shape[1], "猫", len(set(groups)), "分布", np.bincount(y).tolist())


def m(yt, yp, pr=None):
    d = dict(acc=accuracy_score(yt, yp), bacc=balanced_accuracy_score(yt, yp), f1=f1_score(yt, yp, average="macro"))
    if pr is not None:
        d["ll"] = log_loss(yt, np.clip(pr, 1e-6, 1), labels=[0, 1, 2])
    return d


def rep(model, seeds=(0, 1, 2, 3, 4)):
    out = []
    for s in seeds:
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=s)
        yp = np.zeros(len(y), dtype=int); pr = np.zeros((len(y), 3))
        for tr, te in cv.split(X, y, groups):
            c = clone(model).fit(X[tr], y[tr]); yp[te] = c.predict(X[te]); pr[te] = c.predict_proba(X[te])
        out.append(m(y, yp, pr))
    return {k: (float(np.mean([o[k] for o in out])), float(np.std([o[k] for o in out]))) for k in out[0]}


def single_gkf(model):
    cv = GroupKFold(5)
    yp = np.zeros(len(y), dtype=int)
    for tr, te in cv.split(X, y, groups):
        c = clone(model).fit(X[tr], y[tr]); yp[te] = c.predict(X[te])
    return m(y, yp)


def loso(model):
    yp = np.zeros(len(y), dtype=int); pr = np.zeros((len(y), 3))
    for cat in sorted(set(groups)):
        te = groups == cat; tr = ~te
        c = clone(model).fit(X[tr], y[tr]); yp[te] = c.predict(X[te]); pr[te] = c.predict_proba(X[te])
    d = m(y, yp, pr)
    d["cm"] = confusion_matrix(y, yp, labels=[0, 1, 2]).tolist()
    return d


configs = {
    "RF150 d10 leaf2 (MeowScope配方)": RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_leaf=2, random_state=42, n_jobs=-1),
    "RF150 d10 leaf2 balanced": RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1),
    "RF400 leaf2 balanced": RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1),
    "ET150 d10 leaf2": ExtraTreesClassifier(n_estimators=150, max_depth=10, min_samples_leaf=2, random_state=42, n_jobs=-1),
    "ET150 d10 leaf2 balanced": ExtraTreesClassifier(n_estimators=150, max_depth=10, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1),
    "ET400 leaf2 balanced": ExtraTreesClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1),
    "LR C=1": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)),
    "LR C=1 balanced": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced")),
    "LR C=0.1": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)),
    "SVC C=4 balanced": make_pipeline(StandardScaler(), SVC(C=4.0, class_weight="balanced", probability=True, random_state=42)),
    "SVC C=1 balanced": make_pipeline(StandardScaler(), SVC(C=1.0, class_weight="balanced", probability=True, random_state=42)),
    "HGB leaf15": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0, random_state=42),
}

out = {}
print(f"{'模型':36s} {'GroupKFold5':>11s} {'重复CV acc':>13s} {'bacc':>7s} {'f1':>6s} {'LOSO acc':>8s} {'bacc':>6s} {'f1':>6s}")
for name, model in configs.items():
    a = single_gkf(model); r = rep(model); l = loso(model)
    print(f"{name:36s} {a['acc']:11.3f} {r['acc'][0]:8.3f}±{r['acc'][1]:.3f} {r['bacc'][0]:7.3f} {r['f1'][0]:6.3f} {l['acc']:8.3f} {l['bacc']:6.3f} {l['f1']:6.3f}")
    out[name] = {"gkf5_single": a, "repeated": r, "loso": l}

(ROOT / "exp_v2_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

print("\n--- 最优配置 LOSO 混淆矩阵（行真实/列预测 brushing,feeding,isolation）---")
best = max(out, key=lambda k: out[k]["loso"]["bacc"])
print("按 LOSO balanced acc 选:", best)
print(np.array(out[best]["loso"]["cm"]))
