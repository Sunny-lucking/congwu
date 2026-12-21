#!/usr/bin/env python3
"""用 CatMeows 的 52 维特征训练情境分类器，按猫分组 5 折交叉验证，导出最佳模型。"""
import json
import pathlib
import warnings
warnings.filterwarnings('ignore')
import numpy as np
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix

ROOT = pathlib.Path(__file__).resolve().parent
rows = [r for r in json.loads((ROOT / 'features.json').read_text(encoding='utf-8')) if r.get('ok')]
X = np.array([r['vector'] for r in rows], dtype=float)
X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
y = np.array([r['label'] for r in rows])
groups = np.array([r['cat_id'] for r in rows])
classes = ['brushing', 'feeding', 'isolation']

print('样本', len(X), '维度', X.shape[1], '每类', {c: int((y == c).sum()) for c in classes})

models = {
    'logreg': make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)),
    'logreg_c10': make_pipeline(StandardScaler(), LogisticRegression(C=10.0, max_iter=5000)),
    'svc_rbf': make_pipeline(StandardScaler(), SVC(C=4.0, gamma='scale')),
    'svc_c10': make_pipeline(StandardScaler(), SVC(C=10.0, gamma='scale')),
    'rf': RandomForestClassifier(n_estimators=400, min_samples_leaf=1, random_state=42, n_jobs=-1),
    'rf_leaf2': RandomForestClassifier(n_estimators=400, min_samples_leaf=2, random_state=42, n_jobs=-1),
    'extratrees': ExtraTreesClassifier(n_estimators=400, min_samples_leaf=1, random_state=42, n_jobs=-1),
    'gb': HistGradientBoostingClassifier(max_iter=300, random_state=42),
}

cv = GroupKFold(n_splits=5)
results = {}
for name, model in models.items():
    pred = cross_val_predict(model, X, y, groups=groups, cv=cv, n_jobs=1)
    acc = accuracy_score(y, pred)
    bal = balanced_accuracy_score(y, pred)
    f1 = f1_score(y, pred, average='macro')
    results[name] = (acc, bal, f1)
    print(f'{name:12s} acc={acc:.3f} balanced={bal:.3f} macroF1={f1:.3f}')

best_name = max(results, key=lambda k: (results[k][1], results[k][0]))
acc, bal, f1 = results[best_name]
print('\n最佳:', best_name, 'acc=%.3f balanced=%.3f F1=%.3f' % (acc, bal, f1))
best = models[best_name]
best.fit(X, y)
pred = cross_val_predict(best, X, y, groups=groups, cv=cv)
print('混淆矩阵 (行真实/列预测', classes, '):')
print(confusion_matrix(y, pred, labels=classes))

export = {
    'version': 2,
    'features': 'MODEL_FEATURES',
    'classes': classes,
    'model': best_name,
    'accuracy': float(acc), 'balancedAccuracy': float(bal), 'macroF1': float(f1),
    'nSamples': len(X), 'nCats': len(set(groups)),
}

if best_name.startswith('logreg'):
    scaler = best.named_steps['standardscaler']
    clf = best.named_steps['logisticregression']
    export['params'] = {
        'type': 'logreg', 'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist(),
        'coef': clf.coef_.tolist(), 'intercept': clf.intercept_.tolist(),
    }
elif best_name.startswith('svc'):
    scaler = best.named_steps['standardscaler']
    clf = best.named_steps['svc']
    export['params'] = {
        'type': 'svc_rbf', 'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist(),
        'gamma': float(clf.gamma),
        'supportVectors': clf.support_vectors_.tolist(),
        'dualCoef': clf.dual_coef_.tolist(), 'intercept': clf.intercept_.tolist(),
    }
elif best_name == 'gb':
    # 直方图梯度提升：导出为回归树结构较复杂，回退用 RF 导出
    raise SystemExit('gb 不支持导出，请选其他模型')
else:
    def serialize(node):
        if node.children_[0] is None:
            return {'leaf': int(node.value[0].argmax()), 'proba': node.value[0].tolist()}
        return {'feature': int(node.feature_), 'threshold': float(node.threshold_),
                'left': serialize(node.children_[0]), 'right': serialize(node.children_[1])}
    export['params'] = {
        'type': 'trees', 'nClasses': len(classes),
        'trees': [serialize(e) for e in best.estimators_],
    }

out = ROOT.parent / 'src' / 'model.json'
out.write_text(json.dumps(export, separators=(',', ':')), encoding='utf-8')
print('已导出', out, out.stat().st_size, 'bytes')
