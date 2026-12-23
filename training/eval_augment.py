#!/usr/bin/env python3
"""训练折内数据增强实验（CatMeows 440 / 21 猫，与 v3 同协议）。"""
import json
import pathlib
import sys
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = pathlib.Path(__file__).resolve().parent
CLASSES = ["brushing", "feeding", "isolation"]
PARAMS = dict(n_estimators=150, max_depth=12, min_samples_leaf=1, class_weight="balanced",
              random_state=42, n_jobs=-1)

rows = json.loads((ROOT / "exp_v2_features.json").read_text(encoding="utf-8"))["rows"]
X0 = np.array([r["vector"] for r in rows], dtype=float)
y = np.array([CLASSES.index(r["label"]) for r in rows], dtype=int)
groups = np.array([r["cat_id"] for r in rows])
z = np.load(ROOT / "aug_features.npz", allow_pickle=True)
Xa = z["X"].astype(float)  # (7, 440, 95)
VARIANTS = list(dict.fromkeys(z["variant"].tolist()))
assert list(z["groups"][: len(rows)]) == list(groups)

VAR = {v: i for i, v in enumerate(VARIANTS)}
CONFIGS = {
    "base": [],
    "speed": ["speed090", "speed110"],
    "noise": ["noise20"],
    "gain": ["gain050", "gain150"],
    "speed_noise": ["speed090", "speed110", "speed090_noise20", "speed110_noise20"],
    "all": VARIANTS,
}


def run_config(name, variants, seeds=range(8), loso=False, aug_weight=1.0):
    t0 = time.time()
    vids = [VAR[v] for v in variants]
    res = []
    for s in seeds:
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=s)
        yp = np.zeros(len(y), dtype=int)
        for tr, te in cv.split(X0, y, groups):
            Xs = [X0[tr]] + [Xa[vid][tr] for vid in vids]
            ys = [y[tr]] * (1 + len(vids))
            Xtr = np.vstack(Xs); ytr = np.concatenate(ys)
            sw = None
            if vids and aug_weight != 1.0:
                sw = np.ones(len(ytr))
                sw[len(tr):] = aug_weight
            m = RandomForestClassifier(**PARAMS).fit(Xtr, ytr, sample_weight=sw)
            yp[te] = m.predict(X0[te])
        res.append((accuracy_score(y, yp), balanced_accuracy_score(y, yp), f1_score(y, yp, average="macro")))
    r = np.array(res)
    mu, sd = r.mean(0), r.std(0)
    print(f"{name:22s} rep{len(list(seeds))} acc={mu[0]:.4f}±{sd[0]:.4f} bacc={mu[1]:.4f} f1={mu[2]:.4f} ({time.time()-t0:.0f}s)", flush=True)
    out = {"name": name, "seeds": len(list(seeds)), "acc": mu[0], "acc_std": sd[0], "bacc": mu[1], "f1": mu[2]}
    if loso:
        t1 = time.time()
        yp = np.zeros(len(y), dtype=int)
        for cat in sorted(set(groups)):
            te = groups == cat
            tr = ~te
            Xs = [X0[tr]] + [Xa[vid][tr] for vid in vids]
            ys = [y[tr]] * (1 + len(vids))
            Xtr = np.vstack(Xs); ytr = np.concatenate(ys)
            m = RandomForestClassifier(**PARAMS).fit(Xtr, ytr)
            yp[te] = m.predict(X0[te])
        l = (accuracy_score(y, yp), balanced_accuracy_score(y, yp), f1_score(y, yp, average="macro"))
        out.update({"loso_acc": l[0], "loso_bacc": l[1], "loso_f1": l[2]})
        print(f"{'':22s} LOSO acc={l[0]:.4f} bacc={l[1]:.4f} f1={l[2]:.4f} ({time.time()-t1:.0f}s)", flush=True)
    return out


if __name__ == "__main__":
    names = sys.argv[1:] or ["base", "speed", "speed_noise", "all", "gain", "noise"]
    report = []
    for nm in names:
        loso = nm in ("base", "all", "speed", "speed_noise")
        report.append(run_config(nm, CONFIGS[nm], loso=loso))
        if nm == "all":
            report.append(run_config("all_aug_w0.5", CONFIGS[nm], aug_weight=0.5))
    out = ROOT / "aug_report.json"
    prev = json.loads(out.read_text()) if out.exists() else []
    keep = [x for x in prev if x["name"] not in {r["name"] for r in report}]
    out.write_text(json.dumps(keep + report, ensure_ascii=False, indent=1), encoding="utf-8")
