"""Seven independent dimensions, as observed after a completed bar. No outcome columns."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .state_rules import daily_states

DIMENSIONS = {
    "volatility": ["vol20", "vol_ratio", "acceleration"],
    "liquidity": ["impact", "activity"],
    "leverage": ["oi_change", "basis", "funding", "flow"],
    "breadth": ["above_ma", "decliners"],
    "contagion": ["correlation", "common_drop", "external_loss"],
    "macro": ["rates_proxy", "macro_value"],
    "trend": ["momentum", "drawdown", "fall_speed"],
}


def check_prices(prices):
    if (
        not isinstance(prices.index, pd.DatetimeIndex)
        or not prices.index.is_unique
        or not prices.index.is_monotonic_increasing
        or prices.index.hasnans
    ):
        raise ValueError("required: ordered unique trading bars")
    if prices.empty or not np.isfinite(prices.to_numpy()).all() or prices.le(0).to_numpy().any():
        raise ValueError("prices must be complete finite positive observations")


def common(prices):
    """Available members only. Fully observed rolling pairs, no filling suspensions."""
    active = prices.where(prices.gt(0))
    r = active.pct_change(fill_method=None)
    ma = active.rolling(20).mean()
    eligible = ma.notna()
    x = pd.DataFrame(index=prices.index)
    x["members"] = eligible.sum(axis=1)
    x["above_ma"] = active.gt(ma).where(eligible).mean(axis=1)
    x["decliners"] = r.lt(0).where(r.notna()).mean(axis=1)
    sigma = r.rolling(20).std().shift()
    z = r / sigma.where(sigma > 0)
    x["common_drop"] = z.le(-1).where(z.notna()).mean(axis=1)
    # Mean of pair correlations for complete members via standardised portfolio variance.
    a = r.to_numpy(dtype=float)
    corr = np.full(len(a), np.nan)
    for i in range(19, len(a)):
        w = a[i - 19 : i + 1]
        w = w[:, np.isfinite(w).all(axis=0)]
        w = w[:, w.std(axis=0) > 1e-12]
        n = w.shape[1]
        if n > 1:
            tot = ((w - w.mean(axis=0)) / w.std(axis=0)).sum(axis=1)
            corr[i] = np.clip((tot.var() - n) / (n * (n - 1)), -1, 1)
    x["correlation"] = corr
    return x


def macro_asof(observations, instants, series, age=90):
    """Point-in-time observation selection by period and then released vintage."""
    from .macro import macro_context

    values = []
    for at in instants:
        if pd.Timestamp(at).tzinfo is None:
            raise ValueError("macro cutoff requires timezone")
        row = macro_context(observations, at, required_series=[series], max_age_days=age)
        values.append(float(row["values"][series]["value"]) if row["complete"] else np.nan)
    return np.array(values)


def features(bars, peers, *, rates=None, external=None, macro=None):
    c = bars.close
    check_prices(c)
    r = c.pct_change(fill_method=None)
    v = r.rolling(20).std()
    short = r.rolling(5).std()
    x = pd.DataFrame(index=c.index)
    x["close"] = c
    x["vol20"] = v
    x["vol_ratio"] = short / r.rolling(60).std()
    x["acceleration"] = short / short.shift(5) - 1
    x["momentum"] = c.pct_change(20) / v / np.sqrt(20)
    x["drawdown"] = c / c.rolling(60).max() - 1
    x["fall_speed"] = r.rolling(3).sum() / v
    x["shock_now"] = r / v.shift()
    x["fresh"] = x.shock_now.rolling(5).min() > -1.5
    x["regime"] = daily_states(c, vol_lookback=60).regime
    if "activity" in bars:
        x["activity"] = bars.activity
        amplitude = (bars.high - bars.low) / c.shift() if "high" in bars else r.abs()
        x["impact"] = np.log((amplitude / v.shift()).clip(lower=0.01)) - bars.activity
    if "inventory" in bars:
        x["oi_change"] = bars.inventory
    for k in ["basis", "funding", "flow"]:
        if k in bars:
            x[k] = bars[k]
    x = x.join(peers, how="left")
    if rates is not None:
        x["rates_proxy"] = rates.reindex(c.index)
    if external is not None:
        x["external_loss"] = external.reindex(c.index)
    if macro is not None:
        x["macro_value"] = macro.reindex(c.index)
    for keys in DIMENSIONS.values():
        for col in keys:
            if col not in x:
                x[col] = np.nan
    x = x.mask(x.isin([np.inf, -np.inf]))
    for dim, keys in DIMENSIONS.items():
        x["has_" + dim] = x[keys].notna().any(axis=1)
    return x
