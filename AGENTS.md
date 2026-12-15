# quant-regime

Rule-based market regime detector.

## Commands

```bash
pip install -e ".[dev]"
quant-regime detect --config configs/default.yaml --out state/regime.json
pytest -q
ruff check src tests
```

## 维护市场状态输入

- 修改输出时保留 regime、position_scale、signals，分别验证单序列与 configs/cross_asset.yaml 的多序列示例。预热不足时应明确报错。
- 复核时间顺序与宏观修订时，运行 python -m pytest -q tests/test_cross_asset.py tests/test_evaluation.py tests/test_linkage.py。复现环境见 ENVIRONMENT.md。
- 下游 quant-timing 分开读取历史 CSV 和单日 JSON。调整口径时同步检查择时读取及 README 的样例结果。
