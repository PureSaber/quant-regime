"""Daily state signals with a legacy scale mapping for existing consumers."""

import numpy as np
import pandas as pd

from quant_regime.models import RegimeLabel, RegimeResult
from quant_regime.state_rules import daily_states


def history(
    close: pd.Series, *, high_vol_scale=0.5, risk_off_scale=0.3, risk_on_scale=1.0, **rules
):
    scales = {"risk_on": risk_on_scale, "high_vol": high_vol_scale, "risk_off": risk_off_scale}
    if any(isinstance(x, bool) or not 0 <= x <= 1 for x in scales.values()):
        raise ValueError("invalid position scale")
    frame = daily_states(close, **rules)
    frame["position_scale"] = frame.regime.map(scales)
    frame["ready"] = frame.regime.ne("warmup")
    if not frame.ready.any():
        required = max(
            rules.get("vol_window", 20) + rules.get("vol_lookback", 252),
            rules.get("return_window", 20) + 1,
        )
        raise ValueError(
            f"insufficient history: need at least {required} observations, got {len(frame)}"
        )
    return frame


def detect_regime(close: pd.Series, **rules) -> RegimeResult:
    row = history(close, **rules).iloc[-1]
    if not np.isfinite([row.vol_percentile, row.window_return]).all():
        raise ValueError("insufficient usable history for regime signals")
    return RegimeResult(
        as_of=row.name.strftime("%Y-%m-%d"),
        regime=RegimeLabel(row.regime),
        position_scale=float(row.position_scale),
        signals={
            "vol_percentile": round(float(row.vol_percentile), 4),
            "return_window": rules.get("return_window", 20),
            "window_return": round(float(row.window_return), 4),
        },
    )
