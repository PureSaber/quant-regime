"""Historical, conditional attribution, plus a separately lagged rotation benchmark."""

import pandas as pd

from ..state_rules import daily_states

GROUPS = {
    "style": ["cni_value", "cni_growth"],
    "size": ["csi500", "csi1000"],
    "income": ["dividend", "cyclical"],
    "industry": ["bank", "broker", "pharma", "electronics"],
    "cross_asset": ["hs300", "gold", "bond_etf"],
}
STRATEGIES = [
    "vol9",
    "vol9_5d",
    "erc9",
    "erc9_5d",
    "all_mom20",
    "all_mom60",
    "ex_mom60",
    "cu_al_revert60",
]


def conditional(price, state, label, delay=1, start="2025-01-01"):
    pieces = []
    for h in (5, 20, 60):
        f = price.shift(-h - delay) / price.shift(-delay) - 1
        paired = f.sub(f.mean(axis=1), axis=0)
        for regime, frame in f.loc[start:].groupby(state):
            if regime == "warmup":
                continue
            for a in frame:
                z = frame[a].dropna()
                if z.empty:
                    continue
                excess = paired.loc[z.index, a]
                pieces.append(
                    {
                        "group": label,
                        "state": regime,
                        "h": h,
                        "asset": a,
                        "n": len(z),
                        "mean": z.mean(),
                        "median": z.median(),
                        "win": z.gt(0).mean(),
                        "tail05": z.quantile(0.05),
                        "relative": excess.mean(),
                        "beat_equal": excess.gt(0).mean(),
                    }
                )
    return pd.DataFrame(pieces)


def run(root, snapshot, out):
    import yaml
    from quant_timing.matched import compare_exposure
    from quant_timing.recovery import compare
    from quant_timing.rotation import backtest, summarize

    from ..events import state_history

    out.mkdir(parents=True, exist_ok=False)
    source = root / "quant-timing/data/public/indices.csv"
    px = pd.read_csv(source, index_col="date", parse_dates=True)
    data = pd.read_parquet(
        snapshot / "markets/panel.parquet", columns=["date", "market", "asset", "close"]
    )
    commodities = data[data.market == "commodity"].pivot(
        index="date", columns="asset", values="close"
    )
    px["gold"] = commodities.au
    state = daily_states(px.hs300, vol_lookback=60).regime
    summary = []
    attribution = []
    trades = []
    for pool, names in GROUPS.items():
        x = px[names].dropna()
        st = state.loc[x.index]
        attribution.append(conditional(x, st, pool))
        for delay, bps, offset in [(1, 10, k) for k in range(5)] + [(1, 20, 0), (2, 10, 0)]:
            table = backtest(x, st, offset=offset, bps=bps, delay=delay)
            meta = {"pool": pool, "bps": bps, "delay": delay, "offset": offset}
            summary.append(summarize(table).assign(**meta))
            trades.append(table.assign(**meta))
    pd.concat(summary).to_csv(out / "rotation.csv", index=False)
    pd.concat(trades).to_csv(out / "trades.csv", index=False)
    pd.concat(attribution).to_csv(out / "assets.csv", index=False)
    nav = pd.read_csv(root / "quant-cta/runs/fourth/nav.csv", index_col="date", parse_dates=True)[
        STRATEGIES
    ]
    assert nav.index.equals(commodities.index)
    # Available 2023 cohort, unlevered daily equal-return reference index.
    basket = (1 + commodities.pct_change(fill_method=None).mean(axis=1).fillna(0)).cumprod()
    cta_state = daily_states(basket, vol_lookback=60).regime
    conditional(nav, cta_state, "CTA", delay=0, start="2024-01-01").to_csv(
        out / "cta.csv", index=False
    )
    perf = []
    for name in ("hs300", "csi500", "csi1000"):
        cfg = yaml.safe_load(
            (root / "quant-timing/configs/position_only.yaml").read_text(encoding="utf8")
        )
        z = state_history(px[name], cfg["position"], name)
        dest = out / name
        dest.mkdir()
        z.to_csv(dest / "states.csv")
        _, daily, _ = compare(px[[name]], name, z)
        daily.to_csv(dest / "attribution.csv")
        observed = daily.join(z.regime.rename("state"), on="decision")
        for (strategy, status), group in observed.groupby(["strategy", "state"]):
            perf.append(
                {
                    "market": name,
                    "strategy": strategy,
                    "state": status,
                    "n": len(group),
                    "average_net": group.net.mean(),
                    "mean_excess": (group.net - group.benchmark).mean(),
                    "loss05": group.net.quantile(0.05),
                    "mean_exposure": group.weight.mean(),
                }
            )
    pd.DataFrame(perf).to_csv(out / "policies.csv", index=False)
    compare_exposure(source, out, out)
