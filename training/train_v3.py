#!/usr/bin/env python3
"""v3：95 维整段特征（440 条 / 21 猫）+ 随机森林（150 棵，深度 12，叶 1，类别平衡）。

评测协议：
  - 重复分层分组 5 折（20 个种子），按猫分组，训练/测试永不同猫
  - LOSO 留一猫（21 折）
  - GroupKFold(5) 单次（与公开项目 MeowScope 的 60.2% 同口径）
产物：src/model.json（紧凑数组树结构，前端纯 TS 推理）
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
raw = json.loads((ROOT / "exp_v2_features.json").read_text(encoding="utf-8"))
rows = raw["rows"]
CLASSES = ["brushing", "feeding", "isolation"]
X = np.array([r["vector"] for r in rows], dtype=float)
y = np.array([CLASSES.index(r["label"]) for r in rows])
groups = np.array([r["cat_id"] for r in rows])
print(f"样本 {len(X)} | 特征 {X.shape[1]} | 猫 {len(set(groups))} | 分布 {np.bincount(y).tolist()}")

PARAMS = dict(n_estimators=150, max_depth=12, min_samples_leaf=1, class_weight="balanced", random_state=42, n_jobs=1)
MODEL_NAME = "rf150_d12_leaf1_balanced"


def make():
    return RandomForestClassifier(**PARAMS)


# --- 1) 重复分层分组 5 折（20 seeds）
SEEDS = range(20)
reps = []
for s in SEEDS:
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=s)
    yp = np.zeros(len(y), dtype=int)
    for tr, te in cv.split(X, y, groups):
        c = clone(make()).fit(X[tr], y[tr])
        yp[te] = c.predict(X[te])
    reps.append((accuracy_score(y, yp), balanced_accuracy_score(y, yp), f1_score(y, yp, average="macro")))
reps = np.array(reps)
rep_mean = reps.mean(0)
rep_std = reps.std(0)
print(f"重复分组5折(20 seeds): acc={rep_mean[0]:.4f}±{rep_std[0]:.4f} bacc={rep_mean[1]:.4f}±{rep_std[1]:.4f} f1={rep_mean[2]:.4f}±{rep_std[2]:.4f}")

# --- 2) GroupKFold(5) 单次
cv = GroupKFold(5)
yp = np.zeros(len(y), dtype=int)
for tr, te in cv.split(X, y, groups):
    yp[te] = clone(make()).fit(X[tr], y[tr]).predict(X[te])
gkf = (accuracy_score(y, yp), balanced_accuracy_score(y, yp), f1_score(y, yp, average="macro"))
print(f"GroupKFold(5) 单次: acc={gkf[0]:.4f} bacc={gkf[1]:.4f} f1={gkf[2]:.4f}")

# --- 3) LOSO
yp = np.zeros(len(y), dtype=int)
proba = np.zeros((len(y), 3))
for cat in sorted(set(groups)):
    te = groups == cat
    c = clone(make()).fit(X[~te], y[~te])
    yp[te] = c.predict(X[te])
    proba[te] = c.predict_proba(X[te])
loso = (accuracy_score(y, yp), balanced_accuracy_score(y, yp), f1_score(y, yp, average="macro"))
cm = confusion_matrix(y, yp, labels=[0, 1, 2]).tolist()
print(f"LOSO: acc={loso[0]:.4f} bacc={loso[1]:.4f} f1={loso[2]:.4f}")
print("LOSO 混淆矩阵（行真实/列预测 brushing, feeding, isolation）:")
print(np.array(cm))
print(classification_report(y, yp, target_names=CLASSES, digits=3))

# --- 4) 全量拟合 + 导出紧凑树
clf = make().fit(X, y)
full_pred_py = clf.predict(X)


def export_tree(est, nd=3):
    t = est.tree_

    def rec(i):
        if t.children_left[i] == -1:
            v = t.value[i][0]
            s = float(v.sum()) or 1.0
            return [-1, round(float(v[0] / s), nd), round(float(v[1] / s), nd), round(float(v[2] / s), nd)]
        return [int(t.feature[i]), round(float(t.threshold[i]), nd),
                rec(t.children_left[i]), rec(t.children_right[i])]
    return rec(0)


trees = [export_tree(e) for e in clf.estimators_]


def tree_proba(node, x):
    while node[0] >= 0:
        node = node[2] if x[node[0]] <= node[1] else node[3]
    return node[1], node[2], node[3]


def forest_proba(trees_, x):
    s = [0.0, 0.0, 0.0]
    for tr in trees_:
        p = tree_proba(tr, x)
        s[0] += p[0]; s[1] += p[1]; s[2] += p[2]
    tot = sum(s) or 1.0
    return [v / tot for v in s]


mismatch = 0
max_diff = 0.0
for i in range(len(X)):
    p = forest_proba(trees, X[i])
    py_p = clf.predict_proba(X[i:i + 1])[0]
    max_diff = max(max_diff, max(abs(p[k] - py_p[k]) for k in range(3)))
    if int(np.argmax(p)) != int(full_pred_py[i]):
        mismatch += 1
print(f"导出树回放校验: argmax 不一致 {mismatch}/{len(X)}，概率最大差 {max_diff:.4f}")

export = {
    "version": 3,
    "features": "CONTEXT_FEATURES",
    "featureCount": 95,
    "sampleRate": 22050,
    "classes": CLASSES,
    "model": MODEL_NAME,
    # 对外展示用：按重复分组 5 折的均值/标准差（按猫分组，无个体泄漏）
    "accuracy": float(rep_mean[0]),
    "balancedAccuracy": float(rep_mean[1]),
    "macroF1": float(rep_mean[2]),
    "nSamples": int(len(X)),
    "nCats": int(len(set(groups))),
    "validation": {
        "protocol": "StratifiedGroupKFold(5) x 20 seeds, grouped by cat",
        "accuracyStd": float(rep_std[0]),
        "balancedAccuracyStd": float(rep_std[1]),
        "macroF1Std": float(rep_std[2]),
        "groupKFold5Single": {"accuracy": float(gkf[0]), "balancedAccuracy": float(gkf[1]), "macroF1": float(gkf[2])},
        "leaveOneCatOut": {"accuracy": float(loso[0]), "balancedAccuracy": float(loso[1]), "macroF1": float(loso[2]),
                           "confusionMatrix": cm},
        "majorityBaseline": float(np.bincount(y).max() / len(y)),
    },
    "hyperParams": {"nEstimators": 150, "maxDepth": 12, "minSamplesLeaf": 1, "classWeight": "balanced", "randomState": 42},
    "params": {"type": "forest", "nClasses": 3,
               "mean": [round(float(v), 5) for v in X.mean(axis=0)],
               "scale": [round(float(v), 5) for v in np.maximum(X.std(axis=0), 1e-6)],
               "trees": trees},
}
out = ROOT.parent / "src" / "model.json"
text = json.dumps(export, ensure_ascii=False, separators=(",", ":"))
out.write_text(text, encoding="utf-8")
print("已导出", out, f"{len(text.encode('utf-8')) / 1024:.0f} KB")

# 保存全量模型对训练集的预测（供 JS 端到端校验）
(ROOT / "v3_full_predictions.json").write_text(json.dumps({
    "sources": [r["source"] for r in rows],
    "proba": [[round(float(v), 6) for v in clf.predict_proba(X[i:i + 1])[0]] for i in range(len(X))],
}, ensure_ascii=False), encoding="utf-8")
print("已写入 v3_full_predictions.json")
