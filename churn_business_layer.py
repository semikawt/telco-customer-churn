"""
项目 2 · 业务层：成本敏感决策 + 挽留 ROI 模拟
依赖：telco_churn.py 同款数据管道（确定性 random_state=42），用最佳模型 GBDT 的预测概率。
说明：MonthlyCharges 是数据集真实字段（单客月收入）；保留周期 H、挽留成本、挽留有效率
     为**明确标注的业务假设**，用于演示"把模型概率转成经营决策"的框架。
输出：business_results.json + figures/06_业务净收益.png + figures/07_阈值敏感性.png
"""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, 'figures')
os.makedirs(FIG, exist_ok=True)
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ---------- 1. 复刻管道，拿 GBDT 在测试集的流失概率 ----------
df = pd.read_csv(os.path.join(HERE, 'telco-churn.csv'))
y = (df['Churn'] == 'Yes').astype(int)
X = df.drop(columns=['Churn', 'customerID'])
X['TotalCharges'] = pd.to_numeric(X['TotalCharges'], errors='coerce').fillna(0.0)
cat_cols = X.select_dtypes(include='object').columns.tolist()
num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
X_enc = pd.get_dummies(X, columns=cat_cols, drop_first=True).astype(float)
X_tr, X_te, y_tr, y_te = train_test_split(
    X_enc, y, test_size=0.2, random_state=42, stratify=y)
gb = GradientBoostingClassifier(random_state=42).fit(X_tr, y_tr)
p = gb.predict_proba(X_te)[:, 1]                 # 测试集流失概率
y_te = y_te.values

# ---------- 2. 业务假设（清晰标注） ----------
H = 12            # 保留周期（月）：假设挽留成功可多留 12 个月
C_MONTHS = 1.0    # 挽留成本 = 1 个月月费（常见"留下就送一个月"优惠）
E = 0.30          # 挽留活动有效率：原本会走的客户中 30% 被留住
m = df.loc[X_te.index, 'MonthlyCharges'].values   # 真实单客月收入
value = m * H          # 挽留成功可保留的 12 个月价值
cost = m * C_MONTHS    # 对每个被触达客户的花费

def threshold(c_months, h, e):
    """EV 最大化下的干预阈值：p > c/(H*e) 时 intervenee 期望收益为正。"""
    return c_months / (h * e)

P_THR = threshold(C_MONTHS, H, E)

# ---------- 3. 三种策略模拟 ----------
def simulate(mask):
    tgt = mask
    n = int(tgt.sum())
    spend = float(cost[tgt].sum())
    actual_churn = y_te[tgt] == 1
    n_churn_tgt = int(actual_churn.sum())
    saved = n_churn_tgt * E                      # 期望被留住人数
    val_saved = float(value[tgt][actual_churn].mean() * saved) if n_churn_tgt > 0 else 0.0
    net = val_saved - spend
    roi = net / spend if spend > 0 else 0.0
    return dict(targeted=n, spend=round(spend, 1), actual_churn_targeted=n_churn_tgt,
                saved_expected=round(saved, 1), saved_value=round(val_saved, 1),
                net=round(net, 1), roi=round(roi, 3))

scen = {
    'do_nothing': simulate(np.zeros_like(p, dtype=bool)),
    'naive_p05':  simulate(p >= 0.5),
    'cost_sensitive': simulate(p >= P_THR),
}

# ---------- 4. 敏感性分析：阈值随成本/效率变化 ----------
sens = []
for cc in [0.5, 1.0, 2.0, 3.0]:
    for ee in [0.2, 0.3, 0.4]:
        thr = threshold(cc, H, ee)
        s = simulate(p >= thr)
        sens.append(dict(cost_months=cc, eff=ee, threshold=round(thr, 4),
                         targeted=s['targeted'], net=s['net'], roi=s['roi']))

# ---------- 5. 可视化 ----------
# 5.1 三种策略净收益 + ROI
fig, ax1 = plt.subplots(figsize=(7, 4.5))
labels = ['什么都不做', '朴素(p≥0.5)', '成本敏感(最优阈值)']
nets = [scen['do_nothing']['net'], scen['naive_p05']['net'], scen['cost_sensitive']['net']]
rois = [0, scen['naive_p05']['roi'], scen['cost_sensitive']['roi']]
x = np.arange(len(labels))
b = ax1.bar(x, nets, color=['#999999', '#4C72B0', '#55A868'], width=0.55)
ax1.set_ylabel('净收益（元，期望）'); ax1.set_title('挽留策略对比：净收益与 ROI')
ax1.set_xticks(x); ax1.set_xticklabels(labels)
for i, v in enumerate(nets):
    ax1.text(i, v + (800 if v >= 0 else -800), f'{v:,.0f}', ha='center',
             va='bottom' if v >= 0 else 'top', fontsize=9)
ax2 = ax1.twinx()
ax2.plot(x, rois, 'o--', color='#C44E52', linewidth=2)
ax2.set_ylabel('ROI（净收益/花费）', color='#C44E52')
for i, v in enumerate(rois):
    ax2.text(i, v + 0.03, f'ROI {v:.2f}', ha='center', color='#C44E52', fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(FIG, '06_业务净收益.png'), dpi=120); plt.close(fig)

# 5.2 阈值敏感性：成本↑ 或 效率↓ 都会抬高阈值
fig, ax = plt.subplots(figsize=(7, 4.5))
for ee in [0.2, 0.3, 0.4]:
    costs = np.array([0.5, 1.0, 2.0, 3.0])
    thrs = threshold(costs, H, ee)
    ax.plot(costs, thrs, 'o-', label=f'有效率 e={ee}')
ax.axhline(0.5, ls='--', color='gray', label='朴素阈值 0.5')
ax.set_xlabel('挽留成本（月费倍数）'); ax.set_ylabel('最优干预阈值')
ax.set_title('成本敏感阈值随成本 / 有效率变化'); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(FIG, '07_阈值敏感性.png'), dpi=120); plt.close(fig)

# ---------- 6. 输出 ----------
out = {
    'assumptions': {'retention_horizon_months': H, 'retention_cost_months': C_MONTHS,
                    'retention_effectiveness': E, 'note': 'MonthlyCharges 为真实字段；其余为标注的业务假设，用于演示决策框架'},
    'optimal_threshold': round(P_THR, 4),
    'scenarios': scen,
    'sensitivity': sens,
    'takeaway': ('在"挽留成本低、有效期长"假设下，最优干预阈值约 0.28（远低于 0.5），'
                 '成本敏感策略比朴素 0.5 多保留价值但 ROI 略低——体现"总价值最大化 vs 效率最大化"的取舍。')
}
with open(os.path.join(HERE, 'business_results.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print('最优阈值 =', round(P_THR, 4))
for k, v in scen.items():
    print(k, v)
print('business_results.json 已写出')
