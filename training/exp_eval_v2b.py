#!/usr/bin/env python3
"""v2 特征上的第二轮：树模型超参 / 集成 / 与旧 52 维拼接。"""
import json
import pathlib
import warnings

warnings.filterwarnings("ignore")
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

ROOT = pathlib.Path(__file__).resolve().parent
v2 = json.loads((ROOT / "exp_v2_features.json").read_text(encoding="utf-8"))
rows2 = v2["rows"]
v1 = {r["source"]: r for r in json.loads((ROOT / "features.json").read_text(encoding="utf-8"))}
CLASSES = ["brushing", "feeding", "isolation"]

X2 = np.array([r["vector"] for r in rows2], dtype=float)
y = np.array([CLASSES.index(r["label"]) for r in rows2])
g = np.array([r["cat_id"] for r in rows2])
mask_old = np.array([bool(v1.get(r["source"], {}).get("ok")) for r in rows2])
Xold = np.array([v1[r["source"]]["vector"] if v1.get(r["source"], {}).get("ok") else [0] * 52 for r in rows2], dtype=float)
Xcat = np.hstack([X2, Xold])

print("all:", len(y), "old-valid subset:", int(mask_old.sum()))


def evalx(model, X, yy, gg, seeds=(0, 1, 2, 3, 4)):
    reps = []
    for s in seeds:
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=s)
        yp = np.zeros(len(yy), dtype=int)
        for tr, te in cv.split(X, yy, gg):
            c = clone(model).fit(X[tr], yy[tr]); yp[te] = c.predict(X[te])
        reps.append((accuracy_score(yy, yp), balanced_accuracy_score(yy, yp), f1_score(yy, yp, average="macro")))
    rep = np.mean(reps, axis=0)
    yp = np.zeros(len(yy), dtype=int)
    for cat in sorted(set(gg)):
        te = gg == cat
        c = clone(model).fit(X[~te], yy[~te]); yp[te] = c.predict(X[te])
    return rep, (accuracy_score(yy, yp), balanced_accuracy_score(yy, yp), f1_score(yy, yp, average="macro"))


def report(name, model, X=X2, yy=y, gg=g):
    rep, loso = evalx(model, X, yy, gg)
    print(f"{name:44s} 重复CV acc={rep[0]:.3f} bacc={rep[1]:.3f} f1={rep[2]:.3f} | LOSO acc={loso[0]:.3f} bacc={loso[1]:.3f} f1={loso[2]:.3f}")
    return {"rep": [float(x) for x in rep], "loso": [float(x) for x in loso]}


out = {}
for name, mdl in {
    "RF400 leaf1 bal mf_sqrt": RandomForestClassifier(400, min_samples_leaf=1, class_weight="balanced", random_state=42, n_jobs=-1),
    "RF400 leaf2 bal mf_sqrt": RandomForestClassifier(400, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1),
    "RF400 leaf3 bal mf_sqrt": RandomForestClassifier(400, min_samples_leaf=3, class_weight="balanced", random_state=42, n_jobs=-1),
    "RF400 d12 leaf2 bal": RandomForestClassifier(400, max_depth=12, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1),
    "RF800 leaf2 bal": RandomForestClassifier(800, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1),
    "RF400 leaf2 bal mf0.33": RandomForestClassifier(400, min_samples_leaf=2, max_features=0.33, class_weight="balanced", random_state=42, n_jobs=-1),
    "RF400 leaf2 nobal": RandomForestClassifier(400, min_samples_leaf=2, random_state=42, n_jobs=-1),
    "ET400 leaf2 bal": ExtraTreesClassifier(400, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1),
    "ET400 leaf1 bal": ExtraTreesClassifier(400, min_samples_leaf=1, class_weight="balanced", random_state=42, n_jobs=-1),
    "ET400 leaf2 bal mf0.33": ExtraTreesClassifier(400, min_samples_leaf=2, max_features=0.33, class_weight="balanced", random_state=42, n_jobs=-1),
}.items():
    out[name] = report(name, mdl)

# 软投票：RF + ET + LR(标准化)
rf = RandomForestClassifier(400, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1)
et = ExtraTreesClassifier(400, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1)
lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced"))
out["Vote RF+ET+LR"] = report("Vote RF+ET+LR", VotingClassifier([("rf", rf), ("et", et), ("lr", lr)], voting="soft"))
rf2 = RandomForestClassifier(400, min_samples_leaf=2, class_weight="balanced", random_state=7, n_jobs=-1)
out["Vote RF+RF+ET"] = report("Vote RF+RF+ET", VotingClassifier([("rf", rf), ("rf2", rf2), ("et", et)], voting="soft"))
out["Vote RF+ET"] = report("Vote RF+ET", VotingClassifier([("rf", rf), ("et", et)], voting="soft"))

print("\n--- 旧 52 维 vs 95 维 vs 拼接（仅 410 条旧有效子集）---")
X2s, ys, gs, Xcs = X2[mask_old], y[mask_old], g[mask_old], Xcat[mask_old]
out["subset95_RF400bal"] = report("95 alone (410 subset) RF400bal", rf, X2s, ys, gs)
out["subset52_RF400bal"] = report("52 alone (410 subset) RF400bal", rf, Xold[mask_old], ys, gs)
out["subset147_RF400bal"] = report("95+52 (410 subset) RF400bal", rf, Xcs, ys, gs)
out["subset95_RF150d10"] = report("95 alone (410 subset) RF150 d10 leaf2", RandomForestClassifier(150, max_depth=10, min_samples_leaf=2, random_state=42, n_jobs=-1), X2s, ys, gs)
out["subset147_RF150d10"] = report("95+52 (410 subset) RF150 d10 leaf2", RandomForestClassifier(150, max_depth=10, min_samples_leaf=2, random_state=42, n_jobs=-1), Xcs, ys, gs)

(ROOT / "exp_v2_round2.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
