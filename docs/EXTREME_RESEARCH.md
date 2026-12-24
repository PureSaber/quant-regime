# 极端行情、预警与策略验证

## 运行

在同一个工作区准备 quant-regime、quant-data-kit、quant-timing、quant-crypto-research 与 quant-cta。当前实验需配套的本地快照、原始年报和加密归档，安装 quant-regime 的 research 扩展并将三个 Python 包的 src 放进 PYTHONPATH。常规 detect、detect-multi 和 history 无需安装研究依赖。锁定的默认环境没有包含全部可选包。

请先设置环境变量 MARKET_RAW 和 BARRA_INPUTS，分别指向原始行情目录和因子输入目录。

```powershell
$root=(Resolve-Path ..).Path
$env:PYTHONPATH="$root/quant-regime/src;$root/quant-data-kit/src;$root/quant-timing/src"
python -m quant_regime.research --root $root --raw $env:MARKET_RAW --barra $env:BARRA_INPUTS --out experiment-01
python -m quant_regime.monitor --history "$root/quant-timing/data/public/indices.csv" --out watch
python -m quant_regime.monitor --out watch
```

第一条命令使用新目录，保留输入哈希和中间表，冻结了 2023 至 2026 年原件及历史核对数。改变历史样本后需要单独版本化校验基准。第二条用本地最后 40 个交易日逐日前缀演练。第三条只访问公开指数行情，上海时间 16:30 后当日有收盘记录才写入。实时模块使用三个指数各自的价格特征，独立拟合，和离线七维实验分别计分。运行期间不会发布仓位、修改风控参数或发送委托。

## 仓库分工和口径

- quant-data-kit 的 stress_inputs 负责上期所工作簿、公开指数、加密归档与逐根行情。检查哈希、时间轴和高低价，保留原件。
- quant-regime 的 protocol.py 定义 absolute-v1、shock-v1 和 severe-v1。旧历史报告保留双向 3% 与随后 20 根冷却期。新研究用当根简单收益除以前 20 根收益的样本标准差，向下 1.5 或 2 倍，从触发后的第 6 根起可再触发。仅使用完成预热的记录。
- environment.py 按波动、流动性、杠杆、广度、传染、宏观和趋势分组，输出 has_ 标志。成交活跃度与振幅只近似流动性，持仓变化、基差、资金费率和主买流只近似杠杆压力。股票缺直接杠杆数据。广度按事前选定 200 股计算，均线覆盖至少 100 股。外部期货信号滞后两自然日，超过五日不沿用。宏观仅有债券价格代理，macro_asof 支持按发布时刻和修订版本接入正式序列。缺失中位数只在训练期估计。
- warning.py 预测未来 1、3、5、10 根内任一收盘相对当前收盘下跌至少两倍当前 20 根波动的概率。按市场和周期分别滚动，每季只用已到期的历史标签，同期训练分数的第 90 分位为阈值。四小时结果以根计。onsets.csv 另按距离一次去重冲击恰好 h 根分层，两项任务的分母不同。buildup、landmarks 与预测评估表包含事后标签，禁止作为信号源。
- quant-timing 的 rotation.py 仅在目标持有期已结束后更新条件均值，加入相当于 20 期无条件均值的收缩。比较等权、60 日动量、历史均值和状态条件均值，下一收盘成交，持有 5 个收益区间，换仓两边各计费。matched.py 用事后平均仓位构造静态对照，仅供归因。组合级约束继续归风控仓库。
- research/conditions.py 负责资产池、CTA 与择时条件表现。CTA 组合采用已有净值，状态按 17 个商品构成的可用等权价格收益计算。5、20、60 期样本有重叠，只作描述。research/stress.py 同步抽取沪深 300、黄金、债券 ETF 的 5 和 10 日区块，组合比例 60/20/20。每种情景各 1000 条、预热 20 日、观察 60 日。冲击后目标仓位 30%，至少保留 5 个信号日，重触发则重置，另测缓慢恢复、延迟和成本。现金零息，只计仓位调整成本，忽略底层再平衡、基差和保证金。情景发生概率未知。

## 输出与前瞻复核

- markets 记录第一轮跨市场研究，evolution/index.html 可逐例查看冲击、修复、再跌和到期表现。触发日、第 1 根和第 2 根分别预测随后三根。每次的起点不同，比较模型时应固定观察时刻。
- warnings 内 features.parquet 只含已知特征。warning_metrics.csv 含误报、漏报、AUC 和 Brier，warning_intervals.csv 用同期横截面共同抽取 14 或 28 个自然日区块。少于 5 块不报告区间。短样本与多重比较限制推断。
- conditions 内 trades、rotation、assets、cta、policies、matched、phases 支持复算，stress 内 joint、bands、stress 保存联合价格、分位轨迹和结果。
- watch/replay 与 watch/forward 按模型版本隔离。sources 留哈希快照，issued 每日一份，settled 逐预测成熟后冻结，paths 在 1、2、3、5、10、20 根记载事件阶段。ledger、cases、scores 与 status 可从记录重建。缺失当日收盘不补发，已发布记录不覆盖，发现未结算起点修订需人工核查。重复执行不会新增同日预测。后续模型变更应换版本并分别积累样本。
