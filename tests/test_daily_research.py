import numpy as np
import pandas as pd
import pytest

from quant_regime.alternatives import forecast
from quant_regime.cli import main
from quant_regime.cross_asset import detect_cross_asset
from quant_regime.detectors.rules import detect_regime
from quant_regime.events import event_study, state_history


def prices():
    rng = np.random.default_rng(33)
    steps = rng.normal(0, 0.008, 301)
    steps[[100, 101, 133, 300]] = [-0.08, 0.05, 0.067, -0.06]
    return pd.Series(
        100 * np.cumprod(1 + steps), index=pd.bdate_range("2021-01-01", periods=len(steps))
    )


def test_state_prefix_and_events():
    x = prices()
    frame = state_history(x, {"vol_lookback": 60}, "X")
    assert frame.ready.sum() == len(x) - 79
    altered = x.copy()
    altered.iloc[201:] *= 1.5
    pd.testing.assert_frame_equal(
        frame.iloc[:201], state_history(altered, {"vol_lookback": 60}, "X").iloc[:201]
    )
    for i in (79, 100, 133, 201, 300):
        last = detect_regime(x.iloc[: i + 1], vol_lookback=60)
        assert last.regime.value == frame.regime.iloc[i]
        assert last.position_scale == frame.position_scale.iloc[i]
    assert not any(c.startswith("forward") for c in frame)
    events = event_study(x, frame)
    assert x.index[100] in events.date.values and x.index[101] not in events.date.values
    assert pd.isna(events.iloc[-1].forward_20)
    assert events.set_index("date").loc[x.index[100], "forward_1"] == pytest.approx(0.05)


def test_history_cli(tmp_path):
    prices().to_csv(tmp_path / "p.csv", header=["close"], index_label="date")
    (tmp_path / "x.yaml").write_text("input: {path: p.csv, market: X}\nrules: {vol_lookback: 60}")
    main(["history", "--config", str(tmp_path / "x.yaml"), "--out", str(tmp_path / "run")])
    assert len(pd.read_csv(tmp_path / "run/history.csv")) == 222
    assert pd.read_csv(tmp_path / "run/transitions.csv").n.sum() == 221


def test_filtered_predictions_cannot_see_test_future():
    x = prices()

    def run(s):
        return forecast(
            s, state_history(s, {"vol_lookback": 60}, "X"), train=170, embargo=10, window=60
        )[0]

    a = run(x)
    y = x.copy()
    y.iloc[202:] *= 1.12
    b = run(y)
    assert len(a) == 120
    pd.testing.assert_frame_equal(
        a.filter(regex="^pred").iloc[:22], b.filter(regex="^pred").iloc[:22]
    )
    assert not np.isclose(a.outcome.iloc[21], b.outcome.iloc[21])
    assert a.hmm.between(0, 1).all()


def test_cross_asset_stale_leg(tmp_path):
    for name, x in [("new", prices()), ("old", prices().iloc[:-9])]:
        x.to_csv(tmp_path / (name + ".csv"), index_label="date", header=["close"])
    inputs = [{"name": name, "path": tmp_path / (name + ".csv")} for name in ("new", "old")]
    with pytest.raises(ValueError, match="stale"):
        detect_cross_asset(inputs, {})
    result = detect_cross_asset(inputs, {"max_age_days": 20})
    assert result.legs["old"]["as_of"] < result.as_of
