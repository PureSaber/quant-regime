# quant-regime

[极端行情、七维预警、轮动验证与前瞻记账](docs/EXTREME_RESEARCH.md)

[日频历史、极端事件、HMM 与变点预测、跨仓条件研究](docs/STATE_RESEARCH.md)

## 从市场状态到择时输入

`quant-regime` 根据市场状态给出 0 到 1 之间的仓位系数 `position_scale`。在 Quant Studio 或 `quant-timing` 的择时配置中，将 `regime.combine` 设为 `cap`，用该系数限制模型仓位。按研究目的选择一种输入。

| 研究目的 | 生成方式 | 择时配置 |
| --- | --- | --- |
| 限制最新目标仓位 | `quant-regime detect --config configs/default.yaml --out state/regime.json` | `regime.snapshot` 指向 `state/regime.json`，读取 `as_of` 和 `position_scale` |
| 逐日回测仓位上限 | `quant-regime history --config configs/hs300.yaml --out state/hs-study` | `regime.history` 指向 `state/hs-study/history.csv`，按 `date` 读取 `position_scale` |

在本仓根目录运行上表命令。`detect` 默认读取合成样例 `tests/fixtures/index_series.csv`，至少需要 80 条有效观测。样例最后一天为 2025-04-28，状态为 `risk_on`，仓位系数为 1.0。

`history` 的沪深 300 配置读取相邻仓的公开快照 `quant-timing/data/public/indices.csv`。预热结束后，每个交易日输出一行，保留观测日期 `observation_at` 和可用日期 `available_at`。

多资产示例运行 `quant-regime detect-multi --config configs/cross_asset.yaml --out state/multi.json`。两个资产共用同一份合成样例。

Windows 环境配置见 [ENVIRONMENT.md](ENVIRONMENT.md)。

Frozen train/test state performance, switching costs, stability and macro vintage
linkage are available in [`quant_regime.evaluation`](docs/EVALUATION.md).
Run `python examples/evaluate_states.py` for the explicitly synthetic example.

[Macro-change/cross-asset linkage research](docs/MACRO_LINKAGE.md) provides frozen
per-asset OLS, matched OOS forecast baselines, release/revision lineage and coverage.
Run `python examples/macro_asset_linkage.py NEW_OUTPUT` for the independent synthetic controls.

Rule-based market regime detector for research, backtesting, and paper-trading workflows (`risk_on` / `risk_off` / `high_vol`).

The detector maps configured market features to a regime and a position scale.

## Commands

```bash
pip install -e ".[dev]"
quant-regime detect --config configs/default.yaml --out state/regime.json
pytest -q
```

## Output

`detect` writes a JSON snapshot with `as_of`, `regime`, `position_scale` and diagnostic `signals`.

The detector requires at least `max(vol_window + vol_lookback, return_window + 1)`
usable observations. Insufficient history raises an error and does not emit a normal regime or
position scale; `detect-multi` applies the same requirement to every leg.

Portfolio and paper-trading systems validate the dated output and apply their own risk rules.
