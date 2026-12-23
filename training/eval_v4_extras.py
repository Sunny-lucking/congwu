#!/usr/bin/env python3
"""对比 v3（440 条）与 v3+extras（591 条）：同协议重复分层分组 5 折 / LOSO / GroupKFold(5)，
并检查只用 440 条训练的模型在 151 条新切分序列上的表现（同猫、新录音）。
"""
import json
import pathlib
import warnings

warnings.filterwarnings("ignore")
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, classification_report

ROOT = pathlib.Path(__file__).resolve().parent
CLASSES = ["brushing", "feeding", "isolation"]
PARAMS = dict(n_estimators=150, max_depth=12, min_samples_leaf=1, class_weight="balanced", random_state=42, n_jobs=1)


def make():
    return RandomForestClassifier(**PARAMS)


def load(which):
    rows = json.loads((ROOT / which).read_text(encoding="utf-8"))["rows"]
    X = np.array([r["vector"] for r in rows], dtype=float)
    y = np.array([CLASSES.index(r["label"]) for r in rows])
    g = np.array([r["cat_id"] for r in rows])
    return rows, X, y, g


base_rows, Xb, yb, gb = load("exp_v2_features.json")
ext_rows, Xe, ye, ge = load("extras_v3_features.json")
X = np.vstack([Xb, Xe]); y = np.concatenate([yb, ye]); g = np.concatenate([gb, ge])
src = np.array([0] * len(yb) + [1] * len(ye))


def rep_cv(X_, y_, g_, seeds=range(20)):
    out = []
    for s in seeds:
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=s)
        yp = np.zeros(len(y_), dtype=int)
        for tr, te in cv.split(X_, y_, g_):
            yp[te] = clone(make()).fit(X_[tr], y_[tr]).predict(X_[te])
        out.append((accuracy_score(y_, yp), balanced_accuracy_score(y_, yp), f1_score(y_, yp, average="macro")))
    out = np.array(out)
    return out.mean(0), out.std(0)


def gkf(X_, y_, g_):
    yp = np.zeros(len(y_), dtype=int)
    for tr, te in GroupKFold(5).split(X_, y_, g_):
        yp[te] = clone(make()).fit(X_[tr], y_[tr]).predict(X_[te])
    return (accuracy_score(y_, yp), balanced_accuracy_score(y_, yp), f1_score(y_, yp, average="macro"))


def loso(X_, y_, g_):
    yp = np.zeros(len(y_), dtype=int)
    proba = np.zeros((len(y_), 3))
    for c in sorted(set(g_)):
        te = g_ == c
        m = clone(make()).fit(X_[~te], y_[~te])
        yp[te] = m.predict(X_[te]); proba[te] = m.predict_proba(X_[te])
    return (accuracy_score(y_, yp), balanced_accuracy_score(y_, yp), f1_score(y_, yp, average="macro")), yp, proba


print("=== A. 仅原 440 条（v3 复现）")
mu, sd = rep_cv(Xb, yb, gb)
print(f"rep20: acc={mu[0]:.4f}±{sd[0]:.4f} bacc={mu[1]:.4f}±{sd[1]:.4f} f1={mu[2]:.4f}±{sd[2]:.4f}")
k = gkf(Xb, yb, gb); print(f"GKF5 : acc={k[0]:.4f} bacc={k[1]:.4f} f1={k[2]:.4f}")
l, yp_b, pa_b = loso(Xb, yb, gb); print(f"LOSO : acc={l[0]:.4f} bacc={l[1]:.4f} f1={l[2]:.4f} | majority={np.bincount(yb).max()/len(yb):.4f}")

print("\n=== B. 440 + extras 151 =", len(X), "条；分布", np.bincount(y).tolist())
print(f"多数类基线 acc={np.bincount(y).max()/len(y):.4f}")
mu2, sd2 = rep_cv(X, y, g)
print(f"rep20: acc={mu2[0]:.4f}±{sd2[0]:.4f} bacc={mu2[1]:.4f}±{sd2[1]:.4f} f1={mu2[2]:.4f}±{sd2[2]:.4f}")
k2 = gkf(X, y, g); print(f"GKF5 : acc={k2[0]:.4f} bacc={k2[1]:.4f} f1={k2[2]:.4f}")
l2, yp_2, pa_2 = loso(X, y, g); print(f"LOSO : acc={l2[0]:.4f} bacc={l2[1]:.4f} f1={l2[2]:.4f}")
print("LOSO 混淆矩阵:\n", confusion_matrix(y, yp_2, labels=[0, 1, 2]))
print(classification_report(y, yp_2, target_names=CLASSES, digits=3))

print("\n=== C. 仅用 440 条训练 -> 预测 151 条新切分片段（同猫、新录音）")
m = clone(make()).fit(Xb, yb)
pe = m.predict(Xe); ppe = m.predict_proba(Xe)
print(f"extras acc={accuracy_score(ye, pe):.4f} bacc={balanced_accuracy_score(ye, pe):.4f} f1={f1_score(ye, pe, average='macro'):.4f}")
print(confusion_matrix(ye, pe, labels=[0, 1, 2]))
for i, c in enumerate(CLASSES):
    msk = ye == i
    print(f"  {c:9s} n={msk.sum():3d} recall={accuracy_score(ye[msk], pe[msk]):.3f}")
conf = ppe.max(1)
print(f"  平均最大概率 {conf.mean():.3f} | 对了 {conf[pe == ye].mean():.3f} 错了 {conf[pe != ye].mean() if (pe != ye).any() else float('nan'):.3f}")
print("\n=== D. 仅用 440 训练的模型，对 extras 里的 brushing/feeding/isolation 预测分布")
print("pred:", np.bincount(pe, minlength=3).tolist(), "true:", np.bincount(ye, minlength=3).tolist())
