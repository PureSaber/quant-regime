"""Paired path stress tests on a daily rebalanced risk basket. Cash earns zero."""

import numpy as np
import pandas as pd

WEIGHTS = np.array([0.6, 0.2, 0.2])
SCENARIOS = {
    "v_rebound": [-0.08, -0.025, 0.065, 0.045, 0.01],
    "prolonged": [-0.05, -0.03, -0.02, -0.03, -0.02, -0.012, -0.01, -0.015, -0.005],
    "double_dip": [-0.06, -0.025, 0.04, 0.03, 0, -0.08, -0.04, 0.01],
    "liquidity_freeze": [-0.06, -0.06, -0.05, -0.03, -0.02, 0.03, 0.05],
    "quiet_break": [-0.10, 0.005, -0.02, -0.015, -0.04, 0.01],
    "joint_selloff": [-0.04, -0.05, -0.03, -0.02, -0.02, 0.02, 0.01],
}


def paths(returns, count=1000, block=5, seed=761):
    """Keep synchronous returns together. First 20 bars are warm-up."""
    a = np.asarray(returns)
    if block < 1 or block > len(a) or a.shape[1] != 3 or not np.isfinite(a).all():
        raise ValueError("invalid return panel")
    rng = np.random.default_rng(seed)
    loc = rng.integers(len(a) - block + 1, size=(count, 79 // block + 1, 1))
    z = a[(loc + np.arange(block)).reshape(count, -1)[:, :80]]
    for name, shock in SCENARIOS.items():
        scenario = z.copy()
        if name == "quiet_break":
            scenario[:, :20] *= 0.15
        shock = np.array(shock)
        scenario[:, 20 : 20 + len(shock), 0] = shock
        if name == "joint_selloff":
            scenario[:, 20 : 20 + len(shock), 1:] = shock[:, None] * [0.7, 0.35]
        yield name, scenario @ WEIGHTS
    yield "resampled", z @ WEIGHTS


def simulate(r, policy, *, lag=1, bps=10, freeze=0):
    """A close signal enters AFTER the next close return. Blocked orders are superseded."""
    if lag < 1 or bps < 0 or policy not in ("full", "fixed70", "cut", "rebuild"):
        raise ValueError("invalid execution")
    n = len(r)
    w = np.full(n, 0.7 if policy == "fixed70" else 1.0)
    goal = w.copy()
    queue = [w.copy() for _ in range(lag)]
    hold = np.zeros(n)
    nav = np.ones(n)
    track = []
    weights = []
    turn = []
    for t in range(20, r.shape[1]):
        weights.append(w.copy())
        nav *= 1 + w * r[:, t]
        order = queue.pop(0)
        dw = np.zeros(n) if t < 20 + freeze or t == r.shape[1] - 1 else np.abs(order - w)
        nav *= 1 - dw * bps / 10000
        if t >= 20 + freeze and t < r.shape[1] - 1:
            w = order
        if policy in ("cut", "rebuild"):
            triggered = r[:, t] <= -1.5 * np.std(r[:, t - 20 : t], axis=1, ddof=1)
            hold = np.where(triggered, 5, np.maximum(0, hold - 1))
            goal = np.where(
                hold > 0, 0.3, np.minimum(1.0, goal + 0.1) if policy == "rebuild" else 1.0
            )
        queue.append(goal.copy())
        track.append(nav.copy())
        turn.append(dw)
    return np.column_stack(track), np.column_stack(weights), np.column_stack(turn)


def run(root, snapshot, out):
    out.mkdir(exist_ok=False, parents=True)
    px = pd.read_csv(
        root / "quant-timing/data/public/indices.csv", index_col="date", parse_dates=True
    )[["hs300", "bond_etf"]]
    c = pd.read_parquet(
        snapshot / "markets/panel.parquet", columns=["asset", "market", "date", "close"]
    )
    px["gold"] = c[(c.market == "commodity") & (c.asset == "au")].set_index("date").close
    px = px[["hs300", "gold", "bond_etf"]].dropna()
    px.to_csv(out / "joint.csv")
    rows = []
    bands = []
    for block in (5, 10):
        for name, r in paths(px.pct_change().iloc[1:], block=block):
            for policy, lag, bps in [
                ("full", 1, 10),
                ("fixed70", 1, 10),
                ("cut", 1, 10),
                ("rebuild", 1, 10),
                ("cut", 2, 10),
                ("cut", 1, 50),
            ]:
                nav, w, trades = simulate(
                    r, policy, lag=lag, bps=bps, freeze=4 if name == "liquidity_freeze" else 0
                )
                peak = np.maximum.accumulate(nav.clip(min=1), axis=1)
                dd = (nav / peak - 1).min(axis=1)
                same = (1 + w.mean(axis=1)[:, None] * r[:, 20:]).cumprod(axis=1)
                meta = {"scenario": name, "block": block, "policy": policy, "lag": lag, "bps": bps}
                rows.append(
                    dict(
                        **meta,
                        paths=len(nav),
                        mean=nav[:, -1].mean() - 1,
                        p05=np.quantile(nav[:, -1], 0.05) - 1,
                        dd05=np.quantile(dd, 0.05),
                        mean_dd=dd.mean(),
                        exposure=w.mean(),
                        traded=trades.sum(axis=1).mean(),
                        matched_edge=(nav[:, -1] - same[:, -1]).mean(),
                        day5=nav[:, 4].mean() - 1,
                    )
                )
                for j, (low, med, high) in enumerate(
                    np.quantile(nav, [0.05, 0.50, 0.95], axis=0).T
                ):
                    bands.append(
                        dict(
                            **meta, day=j + 1, low=low, median=med, high=high, weight=w[:, j].mean()
                        )
                    )
    pd.DataFrame(rows).to_csv(out / "stress.csv", index=False)
    pd.DataFrame(bands).to_csv(out / "bands.csv", index=False)
