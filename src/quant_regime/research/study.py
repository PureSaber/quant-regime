"""Market-specific versus shared models. Offline, prediction only."""

import numpy as np
import pandas as pd
from quant_data_kit.stress_inputs.panels import panels
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

from quant_regime.alternatives import indicators
from quant_regime.state_rules import daily_states

from ..protocol import SEVERE, STANDARD
from ..protocol import select_events as events

core = ["z", "trend", "depth", "vrel", "rank", "accel"]
extra = {
    "equity": [],
    "commodity": ["activity", "inventory", "location"],
    "crypto": ["activity", "flow", "funding", "basis"],
    "crypto4h": ["activity", "flow", "funding", "basis"],
}


def prepare(m, a, f):
    c = f.close
    assert c.index.is_unique and c.index.is_monotonic_increasing and (c > 0).all()
    r = c.pct_change(fill_method=None)
    s = r.rolling(20).std()
    before = s.shift()
    old = daily_states(c, vol_lookback=60)
    d = pd.DataFrame(
        {
            "market": m,
            "asset": a,
            "close": c,
            "ret": r,
            "sigma": s,
            "prior": before,
            "regime": old.regime,
            "high": old.regime.eq("high_vol").astype(float),
            "off": old.regime.eq("risk_off").astype(float),
            "z": r / before,
            "trend": c.shift().pct_change(20) / (before * np.sqrt(20)),
            "depth": (c / c.rolling(60).max() - 1) / (before * np.sqrt(20)),
            "vrel": s / r.rolling(60).std(),
            "rank": old.vol_percentile,
            "accel": r.rolling(5).std() / s,
        }
    )
    if "volume" in f:
        d["activity"] = np.log(f.volume / f.volume.shift().rolling(20).median())
    for key in extra[m] + ["contract", "okx"]:
        if key in f:
            d[key] = f[key]
    t = c.index.to_series()
    d["next_date"] = t.shift(-1)
    d["end"] = t.shift(-5)
    d["next"] = r.shift(-1)
    d["risk"] = d["next"].abs() / s
    d["r5"] = c.shift(-5) / c - 1
    d["rest"] = c.shift(-5) / c.shift(-1) - 1
    d["confirm"] = d["next"] / before
    d["reclaim"] = (c.shift(-1) - c) / (c.shift() - c).abs()
    d["tomorrow"] = d["next"].gt(0).astype(float).where(d["next"].notna())
    d["up"] = (d.r5 > 0).astype(float).where(d.r5.notna())
    d["later"] = (d.rest > 0).astype(float).where(d.rest.notna())
    d["first"] = "neither"
    d["hit_time"] = 0
    for j in range(1, 6):
        move = c.shift(-j) / c - 1
        hit = d["first"].eq("neither") & (move.abs() >= before)
        d.loc[hit, "first"] = np.where(move[hit] > 0, "up", "down")
        d.loc[hit, "hit_time"] = j
    d.loc[d.r5.isna(), "first"] = "pending"
    d["path"] = d["first"].eq("up").astype(float).where(d["first"].isin(["up", "down"]))
    d["ready"] = old.regime.ne("warmup")
    for num in [STANDARD.threshold, SEVERE.threshold]:
        d["event" if num == STANDARD.threshold else "severe"] = events(d.z.le(-num) & d.ready)
    return d.reset_index(names="date")


def fit(train, test, cols, target, balanced=False):
    y = train[target].to_numpy()
    w = np.ones(len(train))
    if balanced:
        w = 1 / train.groupby("market").market.transform("size").to_numpy()
        w = w / w.mean()
    if not cols:
        return np.full(len(test), np.average(y, weights=w))
    A = train[cols].to_numpy(float)
    B = test[cols].to_numpy(float)
    mu = np.average(A, axis=0, weights=w)
    sd = np.maximum(1e-9, np.average((A - mu) ** 2, axis=0, weights=w) ** 0.5)
    A = np.clip((A - mu) / sd, -4, 4)
    B = np.clip((B - mu) / sd, -4, 4)
    if target == "risk":
        model = Ridge(alpha=0.05 * len(y)).fit(A, y, sample_weight=w)
        return np.clip(model.predict(B), 0, None)
    model = LogisticRegression(alpha=0.10 * len(y), max_iter=500).fit(A, y, sample_weight=w)
    return model.predict_proba(B)[:, 1]


def predict(panel, fast=False):
    start = "2024-07-01" if fast else "2025-01-01"
    first = pd.Timestamp(start)
    data = panel[panel.ready & panel.date.ge("2023-01-01")].copy()
    out = []
    for q in pd.date_range(first, data.date.max(), freq="QS"):
        qe = q + pd.offsets.QuarterBegin(startingMonth=1)
        # Extra calendar-day separation covers different closing times across markets.
        tr = data[data.end.lt(q - pd.Timedelta(days=1))].copy()
        te = data[data.date.ge(q) & data.date.lt(qe) & data.end.notna()].copy()
        if te.empty:
            continue
        assert tr.end.max() < te.date.min()
        te["fold"] = str(q.to_period("Q"))
        te["last_label"] = tr.end.max()
        te["hmm"] = np.nan
        te["cusum"] = np.nan
        for (m, a), g in panel.groupby(["market", "asset"]):
            ids = te.index[(te.market == m) & (te.asset == a)]
            if not len(ids):
                continue
            x = g.loc[g.date.lt(qe), "ret"].iloc[1:]
            end = int(g.date.iloc[1:].lt(q - pd.Timedelta(days=1)).sum())
            ph, cs = indicators(x.to_numpy(), end)
            # Filtered probabilities are used directly as training features within this fold.
            hist = pd.DataFrame(
                {"hmm": ph, "cusum": pd.Series(cs).rolling(10, min_periods=1).max().to_numpy()},
                index=x.index,
            )
            te.loc[ids, ["hmm", "cusum"]] = hist.loc[ids].to_numpy()
            mask = tr.index.intersection(hist.index)
            tr.loc[mask, ["hmm", "cusum"]] = hist.loc[mask].to_numpy()
        for m, part in te.groupby("market"):
            local = tr[tr.market == m]
            assert np.isfinite(part[core + extra[m] + ["hmm", "cusum"]]).all().all()
            for task in ["risk", "up", "later", "path", "tomorrow"]:
                base = tr if task == "risk" else tr[tr.z <= -0.75]
                own = local if task == "risk" else local[local.z <= -0.75]
                if task == "path":
                    base = base[base.path.notna()]
                    own = own[own.path.notna()]
                # Use the same expanding schedule and fixed penalty in every group.
                feat = core + (["confirm"] if task == "later" else [])
                options = {
                    "baseline": (own, []),
                    "legacy": (own, ["high", "off"]),
                    "shared": (base, feat),
                    "local": (own, feat),
                    "special": (own, feat + extra[m]),
                    "hmm": (own, feat + ["hmm"]),
                    "cusum": (own, feat + ["cusum"]),
                }
                if task == "later":
                    options["wait"] = (own, core)
                if m in ["commodity", "crypto"]:
                    common = base[base.market.isin(["commodity", "crypto"])]
                    options["mix"] = (common, feat)
                    options["mixvol"] = (common, feat + ["activity"])
                if m != "equity":
                    options["volume"] = (own, feat + ["activity"])
                if task == "up":
                    options["strict"] = (own[own.event], core)
                if task == "risk":
                    for feature in extra[m]:
                        options["add" + feature] = (own, feat + [feature])
                for name, (sample, cols) in options.items():
                    te.loc[part.index, task + "_" + name] = fit(
                        sample, part, cols, task, name in ["shared", "mix", "mixvol"]
                    )
        out.append(te)
    return pd.concat(out, ignore_index=True)


def summary(p, out):
    p.to_parquet(out / "predictions.parquet", index=False)
    p[p.event | p.severe].to_csv(out / "events.csv", index=False)
    metrics = []
    for (m, year), g in p.groupby(["market", p.date.dt.year]):
        for task in ["risk", "up", "later", "path", "tomorrow"]:
            for subset in ["all"] if task == "risk" else ["event", "severe"]:
                h = g if subset == "all" else g[g[subset]]
                h = h[h[task].notna()]
                y = h[task]
                for col in h.filter(regex="^" + task + "_"):
                    pred = h[col]
                    if pred.isna().all():
                        continue
                    assert pred.notna().all()
                    loss = (pred - y) ** 2
                    baseline = (h[task + "_baseline"] - y) ** 2
                    metrics.append(
                        {
                            "market": m,
                            "year": year,
                            "task": task,
                            "sample": subset,
                            "n": len(y),
                            "dates": h.date.nunique(),
                            "model": col.split("_")[1],
                            "loss": loss.mean(),
                            "gain": 1 - loss.mean() / baseline.mean(),
                            "auc": roc_auc_score(y, pred)
                            if task != "risk" and y.nunique() > 1
                            else None,
                        }
                    )
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)


def main(out, root, raw, cache):
    out.mkdir(exist_ok=False, parents=True)
    rows = []
    for m, a, f in panels(out, root, raw, cache):
        d = prepare(m, a, f)
        rows.append(d)
        assert d.iloc[:180][core + ["regime", "event"]].equals(
            prepare(m, a, f.iloc[:180])[core + ["regime", "event"]]
        )
    panel = pd.concat(rows, ignore_index=True)
    panel.to_parquet(out / "panel.parquet", index=False)
    print("inputs ready", flush=True)
    parts = [predict(panel[panel.market.eq("crypto4h") == flag], flag) for flag in [False, True]]
    summary(pd.concat(parts, ignore_index=True), out)
