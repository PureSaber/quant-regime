"""Reliability of two exploratory splits when estimated strictly from past events."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def validate(out):
    raw = pd.read_parquet(out / "panel.parquet").sort_values(["market", "asset", "date"])
    p = pd.read_parquet(out / "predictions.parquet")
    raw["deep"] = raw.groupby(["market", "asset"]).basis.transform(
        lambda x: x < x.shift().rolling(60).quantile(0.1)
    )
    positive = (raw.inventory > 0).astype(int) + (raw.location > 0.25).astype(int)
    raw["bin"] = positive.where(raw.market == "commodity", raw.deep.astype(int))
    raw["first_up"] = raw["first"].eq("up").astype(float)
    raw["first_down"] = raw["first"].eq("down").astype(float)
    raw["test"] = pd.MultiIndex.from_frame(raw[["market", "asset", "date"]]).isin(
        pd.MultiIndex.from_frame(p[["market", "asset", "date"]])
    )
    dfs = []
    for m in ["commodity", "crypto", "crypto4h"]:
        for flag in ["event", "severe"]:
            x = raw[raw.market.eq(m) & raw[flag] & raw.end.notna()].copy()
            for period, test in x[x.test].groupby(x.date.dt.to_period("Q")):
                train = x[x.end < period.start_time - pd.Timedelta(days=1)]
                assert train.end.max() < test.date.min()
                for target in ["first_up", "first_down", "up"]:
                    rate = train[target].mean()
                    by = train.groupby("bin")[target].agg(["sum", "count"])
                    score = (by["sum"] + 20 * rate) / (by["count"] + 20)
                    dfs.append(
                        pd.DataFrame(
                            {
                                "market": m,
                                "sample": flag,
                                "target": target,
                                "quarter": str(period),
                                "asset": test.asset,
                                "date": test.date,
                                "outcome": test[target],
                                "estimate": test.bin.map(score).fillna(rate),
                                "prior": rate,
                                "bin": test.bin,
                            }
                        )
                    )
    z = pd.concat(dfs, ignore_index=True)
    z.to_csv(out / "rule-predictions.csv", index=False)
    scores = []
    for (m, flag, t), g in z.groupby(["market", "sample", "target"]):
        for y, x in [("all", g)] + [(str(year), d) for year, d in g.groupby(g.date.dt.year)]:
            error = (x.estimate - x.outcome) ** 2
            ref = (x.prior - x.outcome) ** 2
            delta = (ref - error).groupby(x.quarter).mean()
            scores.append(
                {
                    "market": m,
                    "sample": flag,
                    "target": t,
                    "period": y,
                    "n": len(x),
                    "brier": error.mean(),
                    "gain": 1 - error.sum() / ref.sum(),
                    "auc": roc_auc_score(x.outcome, x.estimate)
                    if x.outcome.nunique() > 1
                    else np.nan,
                    "wins": (delta > 0).sum(),
                    "quarters": len(delta),
                }
            )
    pd.DataFrame(scores).to_csv(out / "rule-scores.csv", index=False)
    # Verify that first-hit paths use the endpoint price on each intervening close.
    for (m, a), g in raw.groupby(["market", "asset"]):
        v = g.reset_index(drop=True)
        for i in v.index[(v.event | v.severe) & v.test]:
            j = v.iloc[i]
            f = v.close.iloc[i + 1 : i + 6].to_numpy() / j.close - 1
            hit = next(("up" if w > 0 else "down" for w in f if abs(w) >= j.prior), "neither")
            assert (
                hit == j["first"]
                and np.isclose(f[-1], j.r5)
                and np.isclose((1 + f[-1]) / (1 + f[0]) - 1, j.rest)
            )
    print("Past-only rule scores and first-hit paths checked.")
