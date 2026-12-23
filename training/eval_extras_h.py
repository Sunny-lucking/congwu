import json, warnings
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

CL = ['brushing', 'feeding', 'isolation']
b = json.load(open('training/exp_v2_features.json'))['rows']
e = json.load(open('training/extras_v3_features_h.json'))['rows']
Xb = np.array([r['vector'] for r in b], float); yb = np.array([CL.index(r['label']) for r in b]); gb = np.array([r['cat_id'] for r in b])
Xe = np.array([r['vector'] for r in e], float); ye = np.array([CL.index(r['label']) for r in e]); ge = np.array([r['cat_id'] for r in e])
X = np.vstack([Xb, Xe]); y = np.concatenate([yb, ye]); g = np.concatenate([gb, ge])
P = dict(n_estimators=150, max_depth=12, min_samples_leaf=1, class_weight='balanced', random_state=42, n_jobs=1)

pb = np.zeros((len(yb), 3)); pe = np.zeros((len(ye), 3))
for c in sorted(set(g)):
    m = RandomForestClassifier(**P).fit(X[g != c], y[g != c])
    tb = gb == c; te = ge == c
    if tb.any(): pb[tb] = m.predict_proba(Xb[tb])
    if te.any(): pe[te] = m.predict_proba(Xe[te])
for nm, yy, pr in [('base-test', yb, pb), ('extras-test', ye, pe)]:
    yp = pr.argmax(1)
    print(f'{nm:12s} acc={accuracy_score(yy, yp):.4f} bacc={balanced_accuracy_score(yy, yp):.4f} f1={f1_score(yy, yp, average="macro"):.4f}')
acc = (accuracy_score(yb, pb.argmax(1)) * 440 + accuracy_score(ye, pe.argmax(1)) * 151) / 591
print('pooled acc', round(acc, 4), '(base-only model pooled 0.5804; raw extras pooled 0.5804)')
a = []
for s in range(10):
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=s); yp = np.zeros(len(y), int)
    for tr, te in cv.split(X, y, g):
        yp[te] = RandomForestClassifier(**P).fit(X[tr], y[tr]).predict(X[te])
    a.append((accuracy_score(y, yp), balanced_accuracy_score(y, yp), f1_score(y, yp, average='macro')))
a = np.array(a)
print('rep10 combined+h:', a.mean(0).round(4), 'std', a.std(0).round(4), 'majority', round(np.bincount(y).max() / len(y), 3))
