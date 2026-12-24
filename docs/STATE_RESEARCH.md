# 市场状态、极端事件与预测对照

Regime 负责描述环境和评估信息量。Timing 负责将信息转换为仓位，比较收益、回撤和交易成本。默认的三档系数保留给历史研究和旧接口。新实验应把状态和交易政策分开，先看标签能否解释风险，再评估减仓是否值得。

## 日频复跑

在已安装本仓的环境中，从仓库根目录执行。公开行情取相邻 quant-timing 的静态快照。输出目录须为新目录。

```powershell
python -m quant_regime.cli history --config configs/hs300.yaml --out state/hs-study
python -m quant_regime.alternatives --market hs300 --prices ../quant-timing/data/public/indices.csv --states state/hs-study/states.csv --out state/hs-models
```

- states.csv 包含完整交易日和预热期、基础状态、持续期、阶段、60 日回撤、5 日收益、年化波动、分位数及配置摘要。单日和历史共用 state_rules.py。日线以当地交易日标记，假设当日收盘后可见，未提供实际发布时间证据。
- history.csv 只包含成熟日期、观测日、可用日和兼容仓位，供 Timing 的外部限制实验使用。跨资产每条输入记录自己的 as_of，默认要求同日，允许显式设置 rules.max_age_days（自然日）。
- events.csv 选取成熟后绝对日收益至少 3% 的冲击，选中后跳过接下来 20 个交易日。每条列出此前状态、当日阶段以及后续 1、5、20 日收益，样本末端保留缺失。只用于事后归因，不作为信号。transitions.csv 为成熟日相邻状态的经验转移。metadata.json 记录配置、时间与输入哈希。

阶段按顺序判定。单日跌至少 3%，或处于高波动且五日跌至少 5%，记为 selloff。此前十个交易日内曾较滚动高点回落至少 8%，而五日涨至少 3%，记为 rebound。高波动且五日涨至少 5% 记为 rally，其余高波动日为 volatile。此后仍较 60 日高点回落至少 10% 为 drawdown，其他为 ordinary。以上阈值是研究假设。

## 模型比较

预测下一交易日收盘到收盘的绝对涨跌幅。500 日初始训练、20 日隔离、120 日不重叠测试，逐折扩展训练。二状态高斯 HMM 设零均值、不同方差，训练期 16 次 EM，测试期只向前过滤。以次日高方差状态概率为特征。单侧 CUSUM 累计方差翻倍相对训练方差的对数似然比，阈值 4，检测后清零，记录近十日是否报警。各组都在训练数据拟合线性预测，报告测试 MSE、相对均值和 20 日波动率的误差降幅及胜出折数。模型没有仓位发布功能。

## 多仓条件研究

在数据环境安装 pandas、numpy、pyarrow、scipy、PyYAML，并能导入 a_share_multifactor、quant_risk_monitor 及其依赖。下面示例使用同级仓的源码，请将 BARRA_INPUTS 环境变量指向本地固定 200 股快照。

```powershell
$env:PYTHONPATH="src;../a-share-multifactor/src;../quant-risk-monitor/src;../quant-data-kit/src;../quant-execution/src;../quant-lab/src"
python tools/conditional.py --config configs/hs300.yaml --prices ../quant-timing/data/public/indices.csv --barra $env:BARRA_INPUTS --cta ../quant-cta --out state/conditional
```

A 股自 2023 年起每 21 个交易日分组，读取前一日因子，入场和退出分别取决策后第 1 和第 22 个交易日的收盘价。缺失价格对从相关性估计中排除并计数。CTA 分年度使用 VX multi-1x 的信号，按所选合约自身前收构造连续观察序列，用信号可用后同合约两个连续收盘价计算方向乘收益。缺少下一对价格时不计分，预热期单列。没有使用历史模拟成交利润，未计费用、保证金和可成交性。风险仓按各指数自身的前一日状态估计次日损失的历史 VaR 和 CVaR。所有结果均为回顾性研究。
