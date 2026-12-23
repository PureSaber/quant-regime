# quant-regime

[极端行情、七维预警、轮动验证与前瞻记账](docs/EXTREME_RESEARCH.md)

[日频历史、极端事件、HMM 与变点预测、跨仓条件研究](docs/STATE_RESEARCH.md) · 运行 `quant-regime history --config configs/hs300.yaml --out state/hs-study`。默认示例仍使用合成数据。

## 从市场状态到择时输入

在仓库根目录按 Commands 运行单指数示例，复现 Windows 锁定环境见 [ENVIRONMENT.md](ENVIRONMENT.md)。默认输入是 tests/fixtures/index_series.csv，示例输出 state/regime.json 对应 2025-04-28，状态 risk_on，position_scale 为 1.0。默认参数至少需要 80 个有效观测。出现 insufficient history 时先检查日期、缺口和窗口长度。

多资产示例运行 `quant-regime detect-multi --config configs/cross_asset.yaml --out state/multi.json`。两条腿复用同一测试文件，仅用于检查接口。

**Quant Studio**　通过择时方案读取已生成的文件。regime.snapshot 指向含数值 position_scale 的 JSON。历史回测请逐日用当时已知数据计算，再将含 date、position_scale 两列的 CSV 传给 regime.history。日期必须唯一，系数在 0 到 1 之间。两个参数选一个，不能把最新快照填回过去。

Frozen train/test state performance, switching costs, stability and macro vintage
linkage are available in [`quant_regime.evaluation`](docs/EVALUATION.md).
Run `python examples/evaluate_states.py` for the explicitly synthetic example.

[Macro-change/cross-asset linkage research](docs/MACRO_LINKAGE.md) provides frozen
per-asset OLS, matched OOS forecast baselines, release/revision lineage and coverage.
Run `python examples/macro_asset_linkage.py NEW_OUTPUT` for the independent synthetic controls.

Rule-based market regime detector for research, backtesting, and paper-trading workflows (`risk_on` / `risk_off` / `high_vol`).

The detector consumes configured market features and emits deterministic regime state plus a position-scaling recommendation. It is not a price forecaster, exchange-grade risk system, live broker adapter, or order-routing component.

## Commands

```bash
pip install -e ".[dev]"
quant-regime detect --config configs/default.yaml --out state/regime.json
pytest -q
```

## Output

JSON with `regime`, `position_scale`, and diagnostic `signals`.

The detector requires at least `max(vol_window + vol_lookback, return_window + 1)`
usable observations. Insufficient history raises an error and does not emit a normal regime or
position scale; `detect-multi` applies the same requirement to every leg.

Downstream systems must treat the output as research metadata. Any portfolio or paper-trading consumer remains responsible for its own validation and risk gates; this repository never sends real orders.
