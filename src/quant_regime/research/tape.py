"""Only observe closed bars. Clock is ordinal in trading sessions (or four-hour bars)."""

import numpy as np
import pandas as pd

from quant_regime.state_rules import daily_states

from ..protocol import SIGMA, select_events


def observe(g):
    c = g.close
    x = g.copy()
    r = c.pct_change()
    sig = r.rolling(20).std().shift(1)
    x["ret"] = r
    x["scale"] = sig
    x["shock"] = r / sig
    x["trend"] = c.pct_change(20).shift() / (np.sqrt(20) * sig)
    x["volrank"] = daily_states(c, vol_lookback=60).vol_percentile
    x["depth"] = (c.shift() / c.shift().rolling(60).max() - 1) / (np.sqrt(20) * sig)
    x["broken"] = (c < c.shift().rolling(20).min()).astype(int)
    x["trend_break"] = x.broken.eq(1) & x.trend.lt(0)
    if "high" in g:
        spread = g.high - g.low
        x["range_z"] = spread / c.shift() / sig
        x["clv"] = ((c - g.low) / spread).fillna(0.5)
        x["impact"] = np.log(x.range_z.clip(lower=0.01)) - x.activity
        x["thin"] = x.impact.gt(
            x.impact.shift().rolling(60, min_periods=59).quantile(0.9)
        ) & x.range_z.ge(2)
        x["volume_jump"] = x.activity.ge(np.log(2))
        if "inventory" in g:
            x["pressure"] = g.inventory
            x["unwind"] = g.inventory.lt(
                g.inventory.shift().rolling(60).quantile(0.1)
            ) & x.activity.gt(0)
        else:
            x["pressure"] = g.basis
            x["unwind"] = (
                g.basis.lt(g.basis.shift().rolling(60).quantile(0.1))
                & g.pflow.lt(0)
                & x.activity.gt(0)
            )
    return x


def starts(x):
    return iter(np.flatnonzero(select_events(x.shock.le(-SIGMA) & x.volrank.notna())))


def stage(p, pre, s):
    ratio = (p[-1] - p[0]) / (pre - p[0])
    move = (p[-1] / p[0] - 1) / s
    return (
        "shock"
        if len(p) == 1
        else "full"
        if ratio >= 1
        else "half"
        if ratio >= 0.5
        else "partial"
        if ratio > 0
        else "slide"
        if move <= -1
        else "below"
    )


def micro(h, m, day, close, s):
    k = 24 if m == "crypto" else 4
    st = day + pd.Timedelta(hours=k)
    sub = h.loc[st : st + pd.Timedelta(hours=5 * k - 1)]
    assert len(sub) == 5 * k
    hi = sub.high.values >= close * (1 + s)
    lo = sub.low.values <= close * (1 - s)
    for j in np.flatnonzero(hi | lo):
        return ("tied" if hi[j] and lo[j] else "up" if hi[j] else "down"), j + 1
    return "neither", 0


def event_rows(m, a, x, h, i):
    c = x.close.to_numpy()
    t = x.index
    p = c[i : i + 21]
    pre = c[i - 1]
    s = x.scale.iloc[i]
    start = t[i]
    test = start >= pd.Timestamp("2024-07-01" if m == "crypto4h" else "2025-01-01")
    meta = {
        "market": m,
        "asset": a,
        "start": start,
        "end": t[i + 5],
        "test": test,
        "scale": s,
        "shock": x.shock.iloc[i],
        "trend": x.trend.iloc[i],
        "depth": x.depth.iloc[i],
        "broken": x.broken.iloc[i],
        "rank0": x.volrank.iloc[i],
        "trend_break": x.trend_break.iloc[i],
    }
    for key in ["thin", "unwind", "volume_jump", "contract"]:
        if key in x:
            meta[key] = x[key].iloc[i]
    paths = [stage(p[: k + 1], pre, s) for k in range(6)]
    close_first = next(
        ("up" if v > 0 else "down" for v in p[1:6] / p[0] - 1 if abs(v) >= s), "neither"
    )
    e = dict(**meta, first=close_first, r5=p[5] / p[0] - 1, pre=pre, origin=p[0])
    if h is not None:
        e["hour_first"], e["hour_hit"] = micro(h, m, start, p[0], s)
    for n in (5, 10, 20):
        if len(p) <= n:
            continue
        q = p[1 : n + 1]
        hit = np.flatnonzero(q >= pre)
        half = np.flatnonzero(q >= (pre + p[0]) / 2)
        e.update(
            {
                f"touch{n}": int(bool(len(hit))),
                f"hold{n}": int(q[-1] >= pre),
                f"half{n}": int(bool(len(half))),
                f"worst{n}": q.min() / p[0] - 1,
                f"fail{n}": int(np.any(q[half[0] + 1 :] <= p[0])) if len(half) else np.nan,
            }
        )
    for k in range(-1, min(21, len(p))):
        e["v" + str(k)] = (c[i + k] / p[0] - 1) / s
    for k, st in enumerate(paths):
        e["s" + str(k)] = st
    e["repeated"] = int(x.shock.iloc[i + 1 : i + 6].le(-1.5).any())
    forecasts = []
    for k in range(3):
        pos = i + k
        q = p[: k + 1]
        ahead = p[k + 1 : k + 4] / q[-1] - 1
        delta = (q / q[0] - 1) / s
        now = x.iloc[pos]
        row = dict(
            **meta,
            k=k,
            at=t[pos],
            phase=paths[k],
            move=delta[-1],
            reclaim=(q[-1] - p[0]) / (pre - p[0]),
            bounce=delta[-1] - delta.min(),
            pullback=delta[-1] - delta.max(),
            last=now.ret / s,
            # Labels start AFTER the checkpoint. Future values never enter predictors.
            next3=ahead[-1],
            min3=ahead.min(),
            max3=ahead.max(),
            up=int(ahead[-1] > 0),
            adverse=int(ahead.min() <= -1.5 * s),
            both=int(ahead.min() <= -s and ahead.max() >= s),
            rest=p[5] / p[k] - 1,
            retained=int(p[5] >= pre),
            back=int(p[5] <= p[0]),
        )
        for v in ["activity", "clv", "pressure", "range_z", "impact", "pflow", "flow", "rel_perp"]:
            if v in x:
                row[v + "0"] = x[v].iloc[i]
                row[v] = now[v]
        forecasts.append(row)
    return e, forecasts


def build(tapes, reference):
    records = []
    rows = []
    for m, a, g, h in tapes():
        x = observe(g)
        ids = list(starts(x))
        cut = len(g) * 2 // 3
        part = observe(g.iloc[:cut])
        pd.testing.assert_frame_equal(part, x.iloc[:cut])
        assert list(starts(part)) == [i for i in ids if i < cut]
        for i in ids:
            if i + 5 >= len(x):
                continue
            e, steps = event_rows(m, a, x, h, i)
            records.append(e)
            rows.extend(steps)
    events = pd.DataFrame(records)
    df = pd.DataFrame(rows)
    ref = pd.read_csv(reference, parse_dates=["date"]).rename(columns={"date": "start"})
    idx = ["market", "asset", "start"]
    old = ref.set_index(idx).sort_index()
    new = events[events.test & events.market.ne("sep4h")].set_index(idx).sort_index()
    assert old.index.equals(new.index) and old["first"].equals(new["first"])
    np.testing.assert_allclose(old.r5, new.r5, atol=1e-12)
    assert df.groupby(idx).size().eq(3).all()
    print("All", len(old), "previous test events and forward returns reconciled.")
    return events, df
