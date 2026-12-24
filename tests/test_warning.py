import json

import numpy as np
import pandas as pd
import pytest

from quant_regime.environment import common, features, macro_asof
from quant_regime.linkage_demo import synthetic_linkage
from quant_regime.monitor import MODEL, update
from quant_regime.protocol import select_events
from quant_regime.research.stress import paths, simulate
from quant_regime.warning import labels, walk


def prices(n=390):
    rng = np.random.default_rng(37)
    return pd.DataFrame(
        (1 + rng.normal(0, 0.01, (n, 2))).cumprod(axis=0),
        columns=["a", "b"],
        index=pd.bdate_range("2024-01-02", periods=n),
    )


def observe(p):
    return features(p.a.to_frame("close"), common(p))


def test_separation_and_right_censoring():
    assert np.flatnonzero(select_events([True] * 14)).tolist() == [0, 6, 12]
    with pytest.raises(ValueError):
        select_events([True], -1)
    x = pd.DataFrame(
        {"close": [100, 99, 95, 101], "vol20": [0.02] * 4},
        index=pd.date_range("2020-01-01", periods=4),
    )
    y = labels(x, 2)
    assert y.target.iloc[:2].tolist() == [1, 1] and y.target.iloc[2:].isna().all()
    assert y.lead.iloc[0] == 2 and y.end.iloc[0] == x.index[2]


def test_prefix_invariance_and_missing():
    p = prices()
    x = observe(p)
    pd.testing.assert_frame_equal(observe(p.iloc[:300]), x.iloc[:300])
    assert not x.has_leverage.any()
    assert x.correlation.iloc[-1] == pytest.approx(p.pct_change().tail(20).corr().iloc[0, 1])
    with pytest.raises(ValueError):
        observe(p.iloc[::-1])
    p.iloc[350:, 0] *= 0.7
    a, b = (walk({"a": frame}, "2025-01-01") for frame in [x, observe(p)])
    assert (a.last_label < a.date).all()
    keep = a.date < p.index[350]
    np.testing.assert_allclose(a.full[keep], b.full[keep])


def test_release_clock():
    _, m, _ = synthetic_linkage()
    first = m.iloc[0]
    at = first.available_at
    before, visible, expired = macro_asof(
        m.iloc[:1], [at - pd.Timedelta(seconds=1), at, at + pd.Timedelta(days=200)], first.series_id
    )
    assert np.isnan(before) and np.isnan(expired) and visible == float(first.value)


def test_delayed_and_blocked_trades():
    a = prices().pct_change().dropna()
    r = next(paths(a.assign(c=a.a), count=3))[1]
    nav, w, _ = simulate(r, "cut")
    assert (w[:, :2] == 1).all() and (w[:, 2] == 0.3).all()
    changed = r.copy()
    changed[:, 25:] = 0.03
    np.testing.assert_allclose(nav[:, :5], simulate(changed, "cut")[0][:, :5])
    assert (simulate(r, "cut", freeze=4)[1][:, :5] == 1).all()
    np.testing.assert_allclose(simulate(r, "full")[0], (1 + r[:, 20:]).cumprod(axis=1))


def test_forward_separation_and_settlement(tmp_path):
    p = prices(245)[["a"]]
    p.iloc[-2] = p.iloc[-3] * 0.8
    stamp = p.index[-2].tz_localize("UTC")
    assert update(p, tmp_path, now=stamp)["issued"] == 0
    assert update(p, tmp_path, now=stamp + pd.Timedelta(hours=10))["issued"] == 4
    d = tmp_path / "forward" / MODEL
    file = next((d / "issued").glob("*.json"))
    raw = file.read_bytes()
    assert json.loads(raw)["day"] == str(p.index[-2].date())
    result = update(p, tmp_path, now=p.index[-1].tz_localize("UTC") + pd.Timedelta(hours=10))
    assert result["settled"] == 1 and result["pending"] == 7
    assert file.read_bytes() == raw
    assert update(p, tmp_path, replay=3)["issued"] == 12
    assert len(list((d / "issued").glob("*.json"))) == 2
