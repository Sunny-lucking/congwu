#!/usr/bin/env python3
"""CatSound 10 类情绪样本（Kaggle 100 条 + DynamicSuperb 50 条）特征提取与评测。

- 特征：与 v3 模型相同的 95 维（training/exp_v2_extract.py）
- 评测：10 类 5 折重复分层 CV（RF150/d12/leaf1/balanced），以及用 CatMeows 3 类情境模型
  预测这 150 条的分布，检查语义映射是否合理。
"""
import collections
import json
import pathlib
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import exp_v2_extract as E  # noqa: E402

WAV_DIR = ROOT / "catsound_wav"
MANIFEST = ROOT / "catsound_manifest.json"
FEATURES = ROOT / "catsound_features.json"
MODEL = ROOT.parent / "src" / "model.json"

CLASSES = ["angry", "defense", "fighting", "happy", "hunting", "mating",
           "mother call", "paining", "resting", "warning"]
CLASSES_DYN = ["angry", "defense", "fighting", "happy", "hunting", "mating",
               "mother call", "paining", "resting", "warning"]
KAGGLE_MAP = {"Angry": "angry", "Defense": "defense", "Fighting": "fighting",
              "Happy": "happy", "HuntingMind": "hunting", "Mating": "mating",
              "MotherCall": "mother call", "Paining": "paining",
              "Resting": "resting", "Warning": "warning"}


def extract_one(item):
    vec = E.extract(WAV_DIR / (item["source"] + ".wav"))
    return {"source": item["source"], "label": item["label"], "group": item["src"], "vector": vec}


def forest_proba(trees, v):
    probs = np.zeros(3)
    for tree in trees:
        node = tree
        while node[0] >= 0:
            node = node[2] if v[node[0]] <= node[1] else node[3]
        probs += np.array(node[1:4])
    return probs / len(trees)


def forest_predict_proba(model, X):
    p = model["params"]
    out = np.zeros((len(X), 3))
    for i, v in enumerate(X):
        out[i] = forest_proba(p["trees"], v)
    return out


def main():
    if FEATURES.exists():
        data = json.loads(FEATURES.read_text(encoding="utf-8"))
        rows = data["rows"]
    else:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        for m in manifest:
            if m["src"] == "kaggle":
                m["label"] = KAGGLE_MAP.get(m["label"], m["label"])
        from multiprocessing import Pool
        with Pool(4) as pool:
            rows = pool.map(extract_one, manifest, chunksize=4)
        data = {"classes": CLASSES, "rows": rows}
        FEATURES.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print("rows", len(rows), "labels", collections.Counter(r["label"] for r in rows))
    print("groups", collections.Counter(r["group"] for r in rows))

    X = np.array([r["vector"] for r in rows], float)
    y = np.array([r["label"] for r in rows])
    labels = [c for c in CLASSES if (y == c).any()]
    print("classes present", len(labels), labels)

    # ---------- 10-class CV ----------
    clf = RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_leaf=1,
                                 class_weight="balanced", random_state=42, n_jobs=1)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0)
    accs, baccs, f1s = [], [], []
    cm = np.zeros((len(labels), len(labels)), int)
    for tr, te in cv.split(X, y):
        m = clone(clf).fit(X[tr], y[tr])
        pred = m.predict(X[te])
        accs.append(accuracy_score(y[te], pred))
        baccs.append(balanced_accuracy_score(y[te], pred))
        f1s.append(f1_score(y[te], pred, average="macro"))
        cm += confusion_matrix(y[te], pred, labels=labels)
    print(f"\n10-class 5-fold x10: acc {np.mean(accs):.3f}±{np.std(accs):.3f} | "
          f"bacc {np.mean(baccs):.3f} | macroF1 {np.mean(f1s):.3f} | chance 0.10")
    # per-class metrics from aggregated confusion
    print("per-class recall / precision:")
    for i, c in enumerate(labels):
        rec = cm[i, i] / max(1, cm[i].sum())
        prec = cm[i, i] / max(1, cm[:, i].sum())
        print(f"  {c:12s} n={cm[i].sum():4d} recall={rec:.2f} precision={prec:.2f}")

    # group-held-out CV: train on Kaggle, test on DynamicSuperb and vice versa
    for tr_g, te_g in [("kaggle", "dyn"), ("dyn", "kaggle")]:
        tr = np.array([r["group"] == tr_g for r in rows])
        te = ~tr
        if len(set(y[te])) > 1 and len(set(y[tr])) > 1:
            m = clone(clf).fit(X[tr], y[tr])
            p = m.predict(X[te])
            print(f"cross-source {tr_g}->{te_g}: n={te.sum()} acc={accuracy_score(y[te],p):.3f} "
                  f"bacc={balanced_accuracy_score(y[te],p):.3f} f1={f1_score(y[te],p,average='macro'):.3f}")

    # ---------- CatMeows context model on CatSound emotions ----------
    model = json.loads(MODEL.read_text(encoding="utf-8"))
    ctx = ["brushing", "feeding", "isolation"]
    probs = forest_predict_proba(model, X)
    cmap = {}
    print("\nCatMeows 3-class context model on CatSound (mean probs & argmax counts):")
    for c in labels:
        mask = y == c
        mp = probs[mask].mean(0)
        am = probs[mask].argmax(1)
        cnt = {ctx[k]: int((am == k).sum()) for k in range(3)}
        cmap[c] = {"probs": [round(float(v), 3) for v in mp], "counts": cnt}
        print(f"  {c:12s} n={mask.sum():3d} mean[-]={mp[0]:.2f}/{mp[1]:.2f}/{mp[2]:.2f}  argmax={cnt}")

    summary = {
        "n": len(rows), "classes": labels,
        "cv": {"acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
               "bacc_mean": float(np.mean(baccs)), "f1_mean": float(np.mean(f1s))},
        "confusion_labels": labels, "confusion": cm.tolist(),
        "context": cmap,
    }
    (ROOT / "catsound_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nsaved ->", ROOT / "catsound_report.json")


if __name__ == "__main__":
    main()
