"""
Telco 客户流失预测 —— 真实公开数据集端到端建模
数据：IBM Telco Customer Churn（7043 条真实标注，源自 Kaggle/blastchar，镜像自 GitHub dhairyasaigal/CustomerChurn）
输出：results.json + figures/*.png，可直接写进简历与 GitHub。
"""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             classification_report, confusion_matrix, roc_curve)

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, 'figures')
os.makedirs(FIG, exist_ok=True)
sns.set_style('whitegrid')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ---------- 1. 加载 ----------
df = pd.read_csv(os.path.join(HERE, 'telco-churn.csv'))
n_total = len(df)
y = (df['Churn'] == 'Yes').astype(int)
print(f'样本数={n_total}, 流失率={y.mean():.4f}')

# ---------- 2. 清洗 ----------
X = df.drop(columns=['Churn', 'customerID'])          # customerID 是标识符，必须丢弃防泄漏
X['TotalCharges'] = pd.to_numeric(X['TotalCharges'], errors='coerce')
X['TotalCharges'] = X['TotalCharges'].fillna(0.0)      # 11 条 tenure=0 的空值补 0
cat_cols = X.select_dtypes(include='object').columns.tolist()
num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
X_enc = pd.get_dummies(X, columns=cat_cols, drop_first=True)
X_enc = X_enc.astype(float)
print(f'特征数={X_enc.shape[1]}（数值 {len(num_cols)} + 类别编码后 {X_enc.shape[1]-len(num_cols)}）')

# ---------- 3. 划分（分层抽样，处理不平衡） ----------
X_tr, X_te, y_tr, y_te = train_test_split(
    X_enc, y, test_size=0.2, random_state=42, stratify=y)
print(f'训练={len(X_tr)} 测试={len(X_te)}')

# 数值特征标准化（供逻辑回归使用；树模型对尺度不敏感）
scaler = StandardScaler().fit(X_tr[num_cols])
X_tr_s = X_tr.copy(); X_te_s = X_te.copy()
X_tr_s[num_cols] = scaler.transform(X_tr[num_cols])
X_te_s[num_cols] = scaler.transform(X_te[num_cols])

# ---------- 4. 建模（3 类模型，逻辑回归用 class_weight 应对不平衡） ----------
models = {
    'LogisticRegression': LogisticRegression(max_iter=2000, class_weight='balanced'),
    'RandomForest':       RandomForestClassifier(n_estimators=300, random_state=42, class_weight='balanced'),
    'GradientBoosting':   GradientBoostingClassifier(random_state=42),
}
results = {}
for name, mdl in models.items():
    use_scaled = (name == 'LogisticRegression')
    Xtr, Xte = (X_tr_s, X_te_s) if use_scaled else (X_tr, X_te)
    mdl.fit(Xtr, y_tr)
    proba = mdl.predict_proba(Xte)[:, 1]
    pred = (proba >= 0.5).astype(int)
    acc = accuracy_score(y_te, pred)
    f1 = f1_score(y_te, pred)
    auc = roc_auc_score(y_te, proba)
    results[name] = {'accuracy': round(acc, 4), 'f1': round(f1, 4), 'auc': round(auc, 4)}
    print(f'{name:20s} acc={acc:.4f}  f1={f1:.4f}  auc={auc:.4f}')

# 选最佳（按 AUC）
best = max(results, key=lambda k: results[k]['auc'])
print('BEST =', best)

# ---------- 5. 可解释性：排列重要性（基于最佳模型） ----------
best_mdl = models[best]
Xtr_b, Xte_b = (X_tr_s, X_te_s) if best == 'LogisticRegression' else (X_tr, X_te)
perm = permutation_importance(best_mdl, Xte_b, y_te, n_repeats=10, random_state=42, scoring='f1')
imp = pd.Series(perm.importances_mean, index=X_enc.columns).sort_values(ascending=False)
top_feats = imp.head(12)
print('\nTop 驱动因子:')
print(top_feats.round(4).to_string())

# ---------- 6. 可视化 ----------
# 6.1 流失分布
fig, ax = plt.subplots(figsize=(5, 3.5))
y.value_counts().reindex([0, 1]).plot(kind='bar', color=['#4C72B0', '#C44E52'], ax=ax)
ax.set_xticks([0, 1]); ax.set_xticklabels(['未流失', '流失'])
ax.set_title(f'目标分布 (流失率 {y.mean()*100:.1f}%)'); ax.set_ylabel('人数')
fig.tight_layout(); fig.savefig(os.path.join(FIG, '01_target_dist.png'), dpi=120); plt.close(fig)

# 6.2 数值特征相关性热力图
fig, ax = plt.subplots(figsize=(7, 6))
corr = X[num_cols + ['tenure', 'MonthlyCharges', 'TotalCharges']].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', ax=ax, cbar_kws={'shrink': .8})
ax.set_title('数值特征相关性')
fig.tight_layout(); fig.savefig(os.path.join(FIG, '02_corr_heatmap.png'), dpi=120); plt.close(fig)

# 6.3 Top 特征重要性
fig, ax = plt.subplots(figsize=(7, 5))
top_feats[::-1].plot(kind='barh', color='#55A868', ax=ax)
ax.set_title(f'Top 驱动因子（{best} 排列重要性）'); ax.set_xlabel('重要性')
fig.tight_layout(); fig.savefig(os.path.join(FIG, '03_feature_importance.png'), dpi=120); plt.close(fig)

# 6.4 混淆矩阵（最佳模型）
pred_best = best_mdl.predict(Xte_b)
cm = confusion_matrix(y_te, pred_best)
fig, ax = plt.subplots(figsize=(4.5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=['未流失', '流失'], yticklabels=['未流失', '流失'])
ax.set_title(f'混淆矩阵 ({best})'); ax.set_xlabel('预测'); ax.set_ylabel('实际')
fig.tight_layout(); fig.savefig(os.path.join(FIG, '04_confusion_matrix.png'), dpi=120); plt.close(fig)

# 6.5 ROC 曲线（三模型）
fig, ax = plt.subplots(figsize=(5.5, 5))
for name, mdl in models.items():
    Xtr, Xte = (X_tr_s, X_te_s) if name == 'LogisticRegression' else (X_tr, X_te)
    mdl.fit(Xtr, y_tr)
    fpr, tpr, _ = roc_curve(y_te, mdl.predict_proba(Xte)[:, 1])
    ax.plot(fpr, tpr, label=f'{name} (AUC={results[name]["auc"]:.3f})')
ax.plot([0, 1], [0, 1], '--', color='gray')
ax.set_title('ROC 曲线（三模型对比）'); ax.set_xlabel('假正率'); ax.set_ylabel('真正率')
ax.legend(loc='lower right')
fig.tight_layout(); fig.savefig(os.path.join(FIG, '05_roc_curve.png'), dpi=120); plt.close(fig)

# ---------- 7. 输出 ----------
summary = {
    'dataset': 'IBM Telco Customer Churn (真实公开数据集)',
    'n_samples': int(n_total),
    'churn_rate': round(float(y.mean()), 4),
    'n_features': int(X_enc.shape[1]),
    'test_size': 0.2,
    'models': results,
    'best_model': best,
    'best_metrics': results[best],
    'top_drivers': {k: round(float(v), 4) for k, v in top_feats.items()},
    'note': '逻辑回归使用 class_weight=balanced 应对类别不平衡；评估以 AUC/F1 为主，准确率仅作参考。',
}
with open(os.path.join(HERE, 'results.json'), 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print('\nresults.json 已写出')
