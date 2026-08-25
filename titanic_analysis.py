# -*- coding: utf-8 -*-
"""
端到端二分类预测分析项目（可复现）
==================================================================
数据：sklearn 内置真实数据集 load_breast_cancer（569 条 / 30 特征 / 二分类，离线可用，权威可信）
主题：医疗诊断「恶性风险预测」。整套方法（EDA→特征工程→多模型对比→
     评估→可解释性）与「用户流失预测 / 课程续报预测」完全通用，
     可平滑迁移到教育场景。
注：本环境离线，故用 sklearn 内置真实数据验证 pipeline。代码已写成
     可替换数据源——把 Telco 真实 CSV 读入同结构即可复用（见 README）。
作者：何山炜（数据科学与大数据技术 · 准大四）
"""
import os, json, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve)
from sklearn.inspection import permutation_importance

warnings.filterwarnings('ignore')
BASE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(BASE, 'figures'); os.makedirs(FIG, exist_ok=True)
RNG = 42
sns.set_theme(style='whitegrid')

# ---------- 1. 加载（离线真实数据） ----------
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name='malignant')  # 1=恶性, 0=良性
RAW_N = len(X)

# ---------- 2. EDA ----------
plt.figure(figsize=(5, 4))
y.value_counts().sort_index().plot(kind='bar', color=['steelblue', 'tomato'])
plt.title('Target: malignant(1) vs benign(0)')
plt.xticks([0, 1], ['Benign(0)', 'Malignant(1)']); plt.ylabel('count')
plt.tight_layout(); plt.savefig(f'{FIG}/eda_01_target.png', dpi=120); plt.close()

# 与目标的 top 相关性特征
tcorr = X.corrwith(y).abs().sort_values(ascending=False)
top12 = tcorr.index[:12].tolist()
plt.figure(figsize=(8, 7))
sns.heatmap(X[top12].corr(), annot=False, cmap='coolwarm')
plt.title('Correlation among top-12 target-related features')
plt.tight_layout(); plt.savefig(f'{FIG}/eda_02_corr.png', dpi=120); plt.close()

# 单特征分布（top4）
fig, axes = plt.subplots(2, 2, figsize=(10, 7))
for ax, f in zip(axes.ravel(), top12[:4]):
    tmp = X[[f]].copy(); tmp['label'] = y.values
    sns.histplot(data=tmp, x=f, hue='label', ax=ax, bins=25, palette='Set1', legend=False)
    ax.set_title(f)
plt.tight_layout(); plt.savefig(f'{FIG}/eda_03_dist.png', dpi=120); plt.close()

# ---------- 3. 建模（标准化 + 3 模型对比） ----------
pre = StandardScaler()
Xs = pre.fit_transform(X)
X_tr, X_te, y_tr, y_te = train_test_split(Xs, y, test_size=0.2, stratify=y, random_state=RNG)
cv = StratifiedKFold(5, shuffle=True, random_state=RNG)

models = {
    'LogisticRegression': LogisticRegression(max_iter=5000, random_state=RNG),
    'RandomForest': RandomForestClassifier(n_estimators=300, random_state=RNG, n_jobs=-1),
    'GradientBoosting': GradientBoostingClassifier(random_state=RNG),
}
results = {}
for name, clf in models.items():
    cv_acc = cross_val_score(clf, Xs, y, cv=cv, scoring='accuracy', n_jobs=-1)
    clf.fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    proba = clf.predict_proba(X_te)[:, 1]
    results[name] = {
        'cv_acc_mean': float(cv_acc.mean()), 'cv_acc_std': float(cv_acc.std()),
        'test_accuracy': float(accuracy_score(y_te, pred)),
        'test_precision': float(precision_score(y_te, pred)),
        'test_recall': float(recall_score(y_te, pred)),
        'test_f1': float(f1_score(y_te, pred)),
        'test_auc': float(roc_auc_score(y_te, proba)),
    }

best_name = max(results, key=lambda k: results[k]['test_f1'])
best_clf = models[best_name]
best_clf.fit(X_tr, y_tr)
pred_te = best_clf.predict(X_te)
proba_te = best_clf.predict_proba(X_te)[:, 1]

# ---------- 4. 可解释性 ----------
perm = permutation_importance(best_clf, X_te, y_te, n_repeats=10, random_state=RNG, n_jobs=-1)
imp = sorted(zip(data.feature_names, perm.importances_mean), key=lambda x: x[1], reverse=True)
top_feats = imp[:10]

plt.figure(figsize=(8, 5))
names = [f for f, _ in top_feats][::-1]; vals = [v for _, v in top_feats][::-1]
plt.barh(names, vals, color='teal')
plt.title(f'Top drivers ({best_name}) — permutation importance')
plt.tight_layout(); plt.savefig(f'{FIG}/feat_importance.png', dpi=120); plt.close()

plt.figure(figsize=(6, 5))
fpr, tpr, _ = roc_curve(y_te, proba_te)
plt.plot(fpr, tpr, label=f'AUC={results[best_name]["test_auc"]:.3f}', color='darkorange')
plt.plot([0, 1], [0, 1], '--', color='grey')
plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
plt.title('ROC Curve (test set)'); plt.legend()
plt.tight_layout(); plt.savefig(f'{FIG}/roc_curve.png', dpi=120); plt.close()

# ---------- 5. 输出 ----------
summary = {
    'dataset': 'sklearn load_breast_cancer (real, offline)',
    'n_rows': RAW_N, 'n_features': X.shape[1],
    'best_model': best_name, 'imbalance': f"{int(y.sum())} positive / {RAW_N-int(y.sum())} negative",
    'model_comparison': results,
    'top_drivers': [{'feature': f, 'importance': round(float(v), 4)} for f, v in top_feats],
    'confusion_matrix': confusion_matrix(y_te, pred_te).tolist(),
}
with open(f'{BASE}/results.json', 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print('=== RESULT ===')
print('rows:', RAW_N, '| features:', X.shape[1], '|', summary['imbalance'])
for k, v in results.items():
    print(f"{k:20s} cv_acc={v['cv_acc_mean']:.4f}±{v['cv_acc_std']:.4f} "
          f"acc={v['test_accuracy']:.4f} f1={v['test_f1']:.4f} auc={v['test_auc']:.4f}")
print('BEST:', best_name)
print('TOP DRIVERS:', [f for f, _ in top_feats][:6])
print('figures:', sorted(os.listdir(FIG)))
print('=== END ===')
