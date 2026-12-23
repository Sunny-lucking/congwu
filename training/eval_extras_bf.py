import json, warnings, time
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix

CL = ['brushing', 'feeding', 'isolation']
b = json.load(open('training/exp_v2_features.json'))['rows']
e = json.load(open('training/extras_v3_features.json'))['rows']
Xb = np.array([r['vector'] for r in b], float); yb = np.array([CL.index(r['label']) for r in b]); gb = np.array([r['cat_id'] for r in b])
Xe = np.array([r['vector'] for r in e], float); ye = np.array([CL.index(r['label']) for r in e]); ge = np.array([r['cat_id'] for r in e])
P = dict(n_estimators=150, max_depth=12, min_samples_leaf=1, class_weight='balanced', random_state=42, n_jobs=1)


def run(name, mask_e):
    X = np.vstack([Xb, Xe[mask_e]]); y = np.concatenate([yb, ye[mask_e]]); g = np.concatenate([gb, ge[mask_e]])
    # LOSO, report base-subset test and extras-subset test
    isb = np.arange(len(y)) < len(yb)
    yp = np.zeros(len(y), int)
    for c in sorted(set(g)):
        te = g == c
        yp[te] = RandomForestClassifier(**P).fit(X[~te], y[~te]).predict(X[te])
    mb = isb; me = ~isb
    print(f"== {name}: P={len(y)} dist={np.bincount(y).tolist()} maj={np.bincount(y).max()/len(y):.3f}")
    print(f"   LOSO base-test  acc={accuracy_score(y[mb], yp[mb]):.4f} bacc={balanced_accuracy_score(y[mb], yp[mb]):.4f} f1={f1_score(y[mb], yp[mb], average='macro'):.4f} cm={confusion_matrix(y[mb], yp[mb]).flatten().tolist()}")
    if me.any():
        print(f"   LOSO extra-test acc={accuracy_score(y[me], yp[me]):.4f} bacc={balanced_accuracy_score(y[me], yp[me]):.4f} f1={f1_score(y[me], yp[me], average='macro'):.4f}")
    # rep10
    a = []
    for s in range(10):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=s); p2 = np.zeros(len(y), int)
        for tr, te in cv.split(X, y, g):
            p2[te] = RandomForestClassifier(**P).fit(X[tr], y[tr]).predict(X[te])
        a.append((accuracy_score(y, p2), balanced_accuracy_score(y, p2), f1_score(y, p2, average='macro')))
    print("   rep10:", np.mean(a, 0).round(4), "±", np.std(a, 0).round(4))


t = time.time()
run("base only", np.zeros(len(ye), bool))
run("base + B/F extras only", ye != 2)
run("base + B/F + extra cats small(all)", np.ones(len(ye), bool))
print("done", round(time.time() - t), "s")
