#!/usr/bin/env python3
"""评测协议：按猫分组（重复 5 折 + 留一猫 LOSO），同时看 accuracy / balanced accuracy / macro-F1。
仅做离线实验，不修改任何线上产物。用法： python training/eval_models.py [--quick]
"""
import json
import pathlib
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, log_loss

ROOT = pathlib.Path(__file__).resolve().parent
rows = [r for r in json.loads((ROOT / "features.json").read_text(encoding="utf-8")) if r.get("ok")]
X = np.nan_to_num(np.array([r["vector"] for r in rows], dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
y = np.array([r["label"] for r in rows])
groups = np.array([r["cat_id"] for r in rows])
CLASSES = ["brushing", "feeding", "isolation"]
Y_STR = y.copy()
y = np.array([CLASSES.index(v) for v in Y_STR])
cat_list = sorted(set(groups))
print(f"样本 {len(X)} | 维度 {X.shape[1]} | 猫 {len(cat_list)} | 类别 {dict(zip(*np.unique(Y_STR, return_counts=True)))}")


def metrics(yt, yp, proba=None):
    out = {
        "acc": accuracy_score(yt, yp),
        "bacc": balanced_accuracy_score(yt, yp),
        "f1": f1_score(yt, yp, average="macro"),
    }
    if proba is not None:
        out["logloss"] = log_loss(yt, np.clip(proba, 1e-6, 1), labels=[0, 1, 2])
    return out


def repeated_group_cv(model, seeds=(0, 1, 2, 3, 4), n_splits=5):
    """重复分层分组 5 折；每重复汇总所有样本预测后算指标。"""
    res = []
    for seed in seeds:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        yp = np.zeros(len(y), dtype=int)
        pr = np.zeros((len(y), 3))
        for tr, te in cv.split(X, y, groups):
            m = clone(model).fit(X[tr], y[tr])
            yp[te] = m.predict(X[te])
            pr[te] = m.predict_proba(X[te])
        r = metrics(y, yp, pr)
        r["cm"] = confusion_matrix(y, yp, labels=[0, 1, 2]).tolist()
        res.append(r)
    agg = {k: (float(np.mean([r[k] for r in res])), float(np.std([r[k] for r in res])))
           for k in ("acc", "bacc", "f1", "logloss")}
    cm = np.mean([r["cm"] for r in res], axis=0).round(1).tolist()
    return agg, cm


def loso_cv(model):
    """留一猫：每次只用 19 只猫训练，预测剩下那只猫的全部样本。"""
    yp = np.zeros(len(y), dtype=int)
    pr = np.zeros((len(y), 3))
    for cat in cat_list:
        te = groups == cat
        tr = ~te
        m = clone(model).fit(X[tr], y[tr])
        yp[te] = m.predict(X[te])
        pr[te] = m.predict_proba(X[te])
    r = metrics(y, yp, pr)
    r["cm"] = confusion_matrix(y, yp, labels=[0, 1, 2]).tolist()
    per_cat = {}
    for cat in cat_list:
        m = groups == cat
        per_cat[cat] = {"n": int(m.sum()), "acc": round(float((yp[m] == y[m]).mean()), 3)}
    return r, per_cat


def fmt(agg):
    return f"acc={agg['acc'][0]:.3f}±{agg['acc'][1]:.3f}  bacc={agg['bacc'][0]:.3f}±{agg['bacc'][1]:.3f}  f1={agg['f1'][0]:.3f}±{agg['f1'][1]:.3f}  ll={agg['logloss'][0]:.3f}"


base = {"scaler_std": StandardScaler()}
def P(*steps):
    return make_pipeline(StandardScaler(), *steps)

configs = {
    "0_majority": None,
    "1_logreg_c10 (current)": P(LogisticRegression(C=10.0, max_iter=5000)),
    "2_logreg_c1_bal": P(LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced")),
    "3_logreg_c10_bal": P(LogisticRegression(C=10.0, max_iter=5000, class_weight="balanced")),
    "4_logreg_c0.3_bal": P(LogisticRegression(C=0.3, max_iter=5000, class_weight="balanced")),
    "5_svc_c4_bal": P(SVC(C=4.0, gamma="scale", class_weight="balanced", probability=True, random_state=42)),
    "6_svc_c10_bal": P(SVC(C=10.0, gamma="scale", class_weight="balanced", probability=True, random_state=42)),
    "7_svc_c4_g.001_bal": P(SVC(C=4.0, gamma=0.001, class_weight="balanced", probability=True, random_state=42)),
    "8_svc_c4_g.002_bal": P(SVC(C=4.0, gamma=0.002, class_weight="balanced", probability=True, random_state=42)),
    "9_et_500_bal": P(ExtraTreesClassifier(n_estimators=500, class_weight="balanced", random_state=42, n_jobs=-1)),
    "10_et_500_leaf2_bal": P(ExtraTreesClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1)),
    "11_rf_500_bal": P(RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=42, n_jobs=-1)),
}

seeds = (0, 1, 2) if "--quick" in sys.argv else (0, 1, 2, 3, 4)
out = {}
for name, model in configs.items():
    if model is None:
        yp = np.full(len(y), CLASSES.index("isolation"))
        pr = np.tile([0.0, 0.0, 1.0], (len(y), 1))
        r = metrics(y, yp, pr)
        print(f"\n{name}: acc={r['acc']:.3f} bacc={r['bacc']:.3f} f1={r['f1']:.3f} ll={r['logloss']:.3f}")
        out[name] = {"majority": r}
        continue
    agg, cm = repeated_group_cv(model, seeds=seeds)
    loso, per_cat = loso_cv(model)
    print(f"\n{name}\n  重复分组CV: {fmt(agg)}\n  LOSO      : acc={loso['acc']:.3f} bacc={loso['bacc']:.3f} f1={loso['f1']:.3f} ll={loso['logloss']:.3f}")
    out[name] = {"repeated_group_cv": agg, "rep_cm": cm, "loso": loso, "loso_per_cat": per_cat}

(ROOT / "exp_results_v1.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("\n已写入 exp_results_v1.json")
