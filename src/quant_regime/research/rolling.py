"""Landmark forecasts, frozen features versus updates, same outcomes at every comparison."""

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def design(m, k):
    price = ["shock", "trend", "depth", "broken", "rank0"]
    extra = [] if m == "equity" else ["pressure", "activity", "clv", "range_z", "impact"]
    if m.startswith("crypto") or m == "sep4h":
        extra += ["flow", "pflow", "rel_perp"]
    extra0 = [v + "0" for v in extra]
    updates = ["move", "bounce", "pullback", "last"] if k else []
    flags = ["trend_break"] + (["thin", "unwind"] if extra else [])
    return {
        "base": [],
        "price": price,
        "fixed": price + extra0 + flags,
        "track": price + updates,
        "full": price + extra0 + flags + updates + (extra if k else []),
    }


def logistic(a, b, cols, t):
    y = a[t].to_numpy()
    if not cols or np.unique(y).size == 1:
        return np.full(len(b), (y.sum() + 1) / (len(y) + 2))
    A = a[cols].to_numpy(float)
    B = b[cols].to_numpy(float)
    assert np.isfinite(A).all() and np.isfinite(B).all()
    mu = A.mean(axis=0)
    sd = A.std(axis=0).clip(0.0000001)
    A = ((A - mu) / sd).clip(-4, 4)
    B = ((B - mu) / sd).clip(-4, 4)
    model = LogisticRegression(alpha=0.15 * len(y), max_iter=500).fit(A, y)
    return expit(model.decision_function(B))


def walk(df):
    output = []
    for (m, k), g in df[df.test].groupby(["market", "k"]):
        store = df[(df.market == ("crypto4h" if m == "sep4h" else m)) & (df.k == k)]
        for period, part in g.groupby(g.start.dt.to_period("Q")):
            train = store[store.end < period.start_time - pd.Timedelta(days=1)]
            assert len(train) >= 20 and train.end.max() < part.start.min()
            x = part.copy()
            x["training_end"] = train.end.max()
            x["n_train"] = len(train)
            x["quarter"] = str(period)
            for t in ["up", "adverse"]:
                for key, cols in design(m, k).items():
                    x[t + "_" + key] = logistic(train, part, cols, t)
            output.append(x)
    return pd.concat(output, ignore_index=True)


def score(p, out):
    metrics = []
    tests = []
    rng = np.random.default_rng(161216)
    for (m, k), g in p.groupby(["market", "k"]):
        for task in ["up", "adverse"]:
            for period, h in [("all", g), ("severe", g[g.shock <= -2])] + [
                (str(y), s) for y, s in g.groupby(g.start.dt.year)
            ]:
                if len(h) == 0:
                    continue
                y = h[task]
                losses = pd.DataFrame({key: (h[task + "_" + key] - y) ** 2 for key in design(m, k)})
                info = {
                    "market": m,
                    "k": k,
                    "task": task,
                    "period": period,
                    "n": len(y),
                    "days": h.start.dt.normalize().nunique(),
                }
                for key in losses:
                    pred = h[task + "_" + key]
                    auc = roc_auc_score(y, pred) if y.nunique() == 2 else np.nan
                    metrics.append(
                        dict(
                            **info,
                            model=key,
                            brier=losses[key].mean(),
                            gain=1 - losses[key].sum() / losses.base.sum(),
                            auc=auc,
                            mean_pred=pred.mean(),
                            freq=y.mean(),
                        )
                    )
                if period != "all" or m == "sep4h":
                    continue
                for mod, ref in [
                    ("full", "base"),
                    ("full", "fixed"),
                    ("full", "track"),
                    ("track", "price"),
                    ("track", "base"),
                ]:
                    if not k and ref in ["fixed", "price"]:
                        continue
                    by_q = (losses[ref] - losses[mod]).groupby(g.quarter).mean()
                    for n in (14, 28):
                        blocks = (
                            losses[[mod, ref]]
                            .groupby((g.start - pd.Timestamp("2024-01-01")).dt.days // n)
                            .sum()
                            .to_numpy()
                        )
                        idx = rng.integers(len(blocks), size=(4000, len(blocks)))
                        u, v = blocks[idx].sum(axis=1).T
                        lo, hi = np.quantile(1 - u / v, [0.025, 0.975])
                        tests.append(
                            dict(
                                **info,
                                model=mod,
                                ref=ref,
                                days_per_block=n,
                                blocks=len(blocks),
                                gain=1 - losses[mod].sum() / losses[ref].sum(),
                                low=lo,
                                high=hi,
                                wins=(by_q > 0).sum(),
                                quarters=len(by_q),
                            )
                        )
    pd.DataFrame(metrics).to_csv(out / "scores.csv", index=False)
    pd.DataFrame(tests).to_csv(out / "contrasts.csv", index=False)
