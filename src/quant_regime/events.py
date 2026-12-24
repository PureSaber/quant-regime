"""Daily state history. Ex-post event outcomes never enter the decision table."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant_regime.detectors.rules import history

from .protocol import LEGACY, select_events


def state_history(close: pd.Series, rules: dict, market: str) -> pd.DataFrame:
    signals = history(close, **rules)
    close = close.astype(float).sort_index()
    idx = signals.index
    if not idx.equals(idx.normalize()) or idx.tz is not None:
        raise ValueError("expected local daily session dates")
    ret = close.pct_change(fill_method=None)
    dip = close / close.rolling(60, min_periods=1).max() - 1
    move = close.pct_change(5, fill_method=None)
    high = signals.regime.eq("high_vol")
    ready = signals.ready
    stress = ready & (ret.le(-0.03) | (high & move.le(-0.05)))
    rebound = ready & dip.shift(1).rolling(10, min_periods=1).min().le(-0.08) & move.ge(0.03)
    phase = np.select(
        [~ready, stress, rebound, high & move.ge(0.05), high, dip.le(-0.1)],
        ["warmup", "selloff", "rebound", "rally", "volatile", "drawdown"],
        default="ordinary",
    )
    signals["phase"] = phase
    signals["duration"] = (
        signals.groupby(signals.regime.ne(signals.regime.shift()).cumsum()).cumcount() + 1
    )
    signals["drawdown_60"] = dip
    signals["return_5"] = move
    signals["shock"] = ret.abs().ge(LEGACY.threshold) & ready
    signals["market"] = market
    signals["observation_at"] = idx
    signals["available_at"] = idx
    signals["schema"] = "quant-regime/daily-v1"
    signals["rules_sha256"] = hashlib.sha256(json.dumps(rules, sort_keys=True).encode()).hexdigest()
    return signals


def event_study(close, signals, *, gap=LEGACY.gap):
    """Non-overlapping shock windows. Missing forward endpoints remain unavailable."""
    if (
        not close.index.equals(signals.index)
        or not close.index.is_unique
        or not close.index.is_monotonic_increasing
    ):
        raise ValueError("unaligned event study")
    if type(gap) is not int or gap < 20:
        raise ValueError("gap must cover the 20-session horizon")
    rows = []

    for i in np.flatnonzero(select_events(signals.shock, gap)):
        p = close.iloc[i]
        shock = p / close.iloc[i - 1] - 1
        row = {
            "date": close.index[i],
            "shock": shock,
            "direction": "down" if shock < 0 else "up",
            "prior_state": signals.regime.iloc[i - 1],
            "phase": signals.phase.iloc[i],
        }
        for h in (1, 5, 20):
            row[f"forward_{h}"] = close.iloc[i + h] / p - 1 if i + h < len(close) else np.nan
        rows.append(row)
    return pd.DataFrame(
        rows,
        columns=[
            "date",
            "shock",
            "direction",
            "prior_state",
            "phase",
            "forward_1",
            "forward_5",
            "forward_20",
        ],
    )


def export_history(close, rules, market, output: Path):
    frame = state_history(close, rules, market)
    close = close.sort_index()
    events = event_study(close, frame)
    output.mkdir(parents=True, exist_ok=False)
    frame.to_csv(output / "states.csv")
    frame.loc[frame.ready, ["observation_at", "available_at", "position_scale"]].to_csv(
        output / "history.csv"
    )
    events.to_csv(output / "events.csv", index=False)
    states = frame.loc[frame.ready, "regime"]
    pairs = pd.DataFrame({"source": states.shift(), "target": states}).dropna()
    counts = pairs.groupby(["source", "target"]).size().rename("n").reset_index()
    counts["probability"] = counts.n / counts.groupby("source").n.transform("sum")
    counts.to_csv(output / "transitions.csv", index=False)
    (output / "metadata.json").write_text(
        json.dumps(
            {
                "market": market,
                "event_protocol": LEGACY.key,
                "rules": rules,
                "first": str(frame.index[0].date()),
                "last": str(frame.index[-1].date()),
                "input_hash": hashlib.sha256(close.to_csv().encode()).hexdigest(),
                "assumptions": "Session close available on the labeled local date. Retrospective only.",
                "event_count": len(events),
                "observations": len(frame),
            },
            indent=2,
        ),
        encoding="utf8",
    )
