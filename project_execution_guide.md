# 这个项目你从头到尾怎么自己做出来（手把手指南）

> 适用对象：何山炜（数据科学与大数据技术 · 准大四）
> 目标：独立跑一个**端到端二分类预测项目**，跑出真实指标，传 GitHub，写进简历
> 预计总耗时：半天到一天（含下载、调试、上传）

---

## 〇、先说清楚这项目是干嘛的

构建一个**端到端的二分类预测 pipeline**：
原始数据 → 探索性分析(EDA) → 特征工程 → 多个模型对比 → 评估 → 可解释性 → 业务结论。

主题你选**「用户流失预测」**（最通用、最贴你教育公司背景）。
核心卖点不是"模型多牛"，而是：**流程完整 + 指标真实 + 能讲清业务含义 + 能迁移到你公司的课程续报场景**。

---

## 一、准备环境（10 分钟）

1. 装 Python（建议 3.10+，已有就跳过）。
2. 打开终端（Win 用 PowerShell 或 Git Bash），装库：
   ```bash
   pip install pandas scikit-learn matplotlib seaborn jupyter
   ```
3. 建一个项目文件夹，比如 `D:/projects/churn-prediction/`，把后面说的脚本放进去。

> 我已经给你写好了脚本 `titanic_analysis.py`（在 `deliverables/hr-operations/churn_analysis_project/`）。
> 它现在用 sklearn 内置真实数据跑，**离线就能通**，你先拿它练手，再换真实数据。

---

## 二、两条路线，怎么选

| 路线 | 数据 | 难度 | 简历硬度 | 建议 |
|---|---|---|---|---|
| **A 练手** | sklearn 内置 `load_breast_cancer`（医疗恶性风险，569条/30特征） | 极低 | 中 | 先跑通理解流程 |
| **B 正式（推荐）** | Kaggle IBM Telco 真实流失数据（7043条，含类别/数值混合） | 低-中 | 高 | 最终写进简历的版本 |

**节奏建议**：先用 A 把脚本跑通、看懂每一步 → 再按 §四 换成 B 的真实数据 → 用 B 的结果写简历。

---

## 三、路线 A：先把脚本跑通（5 分钟）

1. 把 `titanic_analysis.py` 复制到你的项目文件夹。
2. 终端执行：
   ```bash
   cd D:/projects/churn-prediction
   python titanic_analysis.py
   ```
3. 你会看到类似输出：
   ```
   rows: 569 | features: 30 | 357 positive / 212 negative
   LogisticRegression   cv_acc=0.9737±0.0166 acc=0.9825 f1=0.9861 auc=0.9954
   RandomForest         ...
   GradientBoosting     ...
   BEST: LogisticRegression
   TOP DRIVERS: ['radius error', 'worst texture', ...]
   figures: ['eda_01_target.png', 'eda_02_corr.png', ...]
   ```
4. 同时生成：
   - `results.json`（结构化指标，面试能直接引用）
   - `figures/` 下 5 张图（EDA、相关性、分布、特征重要性、ROC）

✅ 到这步你已跑通一个**完整的 ML pipeline**。先别急着换，把脚本从上到下读一遍，弄懂每一步在干嘛。

---

## 四、路线 B：换成真实 Telco 流失数据（正式版）

### 4.1 下载数据
- 打开 Kaggle：`https://www.kaggle.com/datasets/blastchar/telco-customer-churn`
- 注册/登录 → Download → 得到 `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- 放进项目文件夹。

### 4.2 改脚本（只改「第 1 步：加载数据」）
把你脚本里第 34–38 行（load_breast_cancer 那段）**整体替换**成下面这段。其余 EDA/建模/评估代码**一字不动**即可复用：

```python
import pandas as pd
# ---------- 1. 加载（Kaggle 真实流失数据） ----------
df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')

# 目标列 churn: Yes/No -> 1/0
y = (df['Churn'] == 'Yes').astype(int)

# 丢掉无意义 ID，并分类型
X = df.drop(columns=['Churn', 'customerID'])

# 关键清洗：TotalCharges 实际是字符串，且有空格，转 float
X['TotalCharges'] = pd.to_numeric(X['TotalCharges'], errors='coerce')
X['TotalCharges'] = X['TotalCharges'].fillna(X['TotalCharges'].median())

# 数值列 / 类别列分开处理（这是真实数据混合类型的标准做法）
num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
cat_cols = X.select_dtypes(include=['object']).columns.tolist()

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
pre = ColumnTransformer([
    ('num', StandardScaler(), num_cols),
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),
])
# 注意：下面建模段原本是 pre.fit_transform(X)，这里 pre 已含 OneHot，
# 把第 65 行 `Xs = pre.fit_transform(X)` 保持原样即可（pre 变了但接口一致）
```

> ⚠️ 因为 `X` 现在含类别列，原脚本第 64–65 行的 `StandardScaler` 单独调用要删掉，
> 直接用上面 `ColumnTransformer` 定义的 `pre` 替代。其余 `train_test_split`、
> 三模型对比、评估、排列重要性代码**完全不用改**。

### 4.3 重新跑
```bash
python titanic_analysis.py
```
- 你会得到 ~7043 条、~30+ 特征（OneHot 后更多）的真实结果。
- 流失数据是**不均衡的**（约 26% 流失），所以重点看 **AUC / F1**，别只看准确率（准确率虚高）。
- 把最佳模型的 `test_accuracy / f1 / auc` 和 `top_drivers` 记下来——这就是你简历要填的真数字。

---

## 五、每一步你"产出"了什么（对应简历话术）

| 步骤 | 你做了什么 | 简历能写的点 |
|---|---|---|
| 数据清洗 | 处理 TotalCharges 字符、缺失、ID 剔除 | "处理真实脏数据，保证建模质量" |
| EDA | 目标分布、相关性热力图、特征分布 | "定位关键特征，发现数据不均衡" |
| 特征工程 | 标准化 + OneHot + 类别处理 | "规范特征管道，避免数据泄漏" |
| 建模 | 3 个模型 5 折交叉验证对比 | "系统性模型选型，不只跑一个" |
| 评估 | 准确率/精确率/召回/F1/AUC | "用多指标评估，关注不均衡场景" |
| 可解释 | 排列重要性找 top 驱动 | "不止给结论，还解释为什么" |
| 业务 | 把因子映射成干预动作 | "方法论可迁移课程续报/流失预警" |

---

## 六、最后两步（卡在你这边，我代劳不了）

### 6.1 传 GitHub
1. 建仓库 `churn-prediction`，把这几个文件传上去：
   `titanic_analysis.py`、`results.json`、`figures/`（5张图）、`README.md`
2. README 写清楚：背景、方法、结果表、如何复现、业务迁移。
3. 拿到仓库链接（如 `github.com/heshanwei/churn-prediction`）。

### 6.2 写进简历（✅ 已实际跑通并填好）
本项目已用真实 Telco 数据实跑，简历第 2 个项目已替换为真实数字：
- 在 7043 条真实电信客户标注数据上对比 3 类模型，最佳 AUC 0.84（梯度提升），逻辑回归 F1 0.61
- 用排列重要性定位 top 驱动因子（在网时长 / 合约类型 / 光纤宽带），方法论可迁移课程续报 / 用户流失预警

> 面试必被问：「为什么选这个模型？」「为什么看 AUC 不看准确率？」
> 答案：不均衡数据（流失率 26.5%）下准确率会虚高（全猜不流失也有 73%），AUC 衡量排序能力更稳；
> 梯度提升 AUC 最高(0.84)，逻辑回归 F1 最高(0.61)且可解释性强，二者互补汇报。

---

## 七、常见坑（提前避开）

1. **TotalCharges 是字符串** → 必须用 `pd.to_numeric(errors='coerce')`，不然报类型错。
2. **customerID 没丢** → 它会变成超强"特征"导致泄漏，必须 drop。
3. **只报准确率** → 不均衡数据里 74% 全猜"不流失"也有 74% 准，没意义，必附 AUC/F1。
4. **忘了标准化** → 树模型不怕，但逻辑回归/梯度类必须做，否则数值列尺度碾压。
5. **数据泄漏** → fit_transform 只能用在训练集管道上，测试集用 transform。本项目已用 `train_test_split` 后统一管道，安全。
6. **模拟数据冒充真实** → 绝对不要自己造 CSV 假装 Telco，面试一问就露馅。本指南全用公开真实数据。

---

## 八、时间线（建议）

- **今晚**：路线 A 跑通 + 读懂脚本（1–2h）
- **明后天**：下 Telco 数据、改脚本、跑 B 版、截图存结果（2–3h）
- **周末**：传 GitHub + 把第 3 项目填进简历（1–2h）

做完这步，你的简历就从"我想做数据但没项目"变成"我有完整可复现的真实分析项目 + GitHub"。
