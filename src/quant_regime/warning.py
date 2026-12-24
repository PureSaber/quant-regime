"""Causal pre-shock forecasts; predictions know no future endpoint."""

import numpy as np
import pandas as pd

from .environment import DIMENSIONS

HORIZONS = (1, 3, 5, 10)
PRICE = DIMENSIONS["volatility"] + DIMENSIONS["trend"]
ALL = [name for group in DIMENSIONS.values() for name in group]
VERSION = "close-risk-v1"


def labels(x, horizon):
    if horizon < 1:
        raise ValueError("positive horizon required")
    c = x.close
    seq = pd.concat([c.shift(-k) / c - 1 for k in range(1, horizon + 1)], axis=1)
    valid = seq.notna().all(axis=1) & x.vol20.gt(0)
    hit = seq.le(-2 * x.vol20, axis=0)
    y = hit.any(axis=1)
    return pd.DataFrame(
        {
            "target": y.astype(float).where(valid),
            "lead": (hit.to_numpy().argmax(axis=1) + 1).astype(float),
            "end": c.index.to_series().shift(-horizon),
            "worst": seq.min(axis=1).where(valid),
        },
        index=c.index,
    ).assign(lead=lambda a: a.lead.where(a.target.eq(1)))


def model(train, test, cols):
    """Ridge logistic regression. Scaling, missing value medians and cutoff use training only."""
    y = train.target.to_numpy(float)
    base = (y.sum() + 1) / (len(y) + 2)
    use = [c for c in cols if train[c].notna().sum() >= 60 and train[c].std() > 1e-10]
    med = train[use].astype(float).median()
    a = train[use].astype(float).fillna(med)
    mu = a.mean()
    sd = a.std().clip(lower=1e-9)

    def matrix(t):
        z = ((t[use].astype(float).fillna(med) - mu) / sd).clip(-4, 4).to_numpy()
        return np.column_stack([np.ones(len(t)), z])

    X = matrix(train)
    coef = np.zeros(X.shape[1])
    coef[0] = np.log(base / (1 - base))
    reg = np.eye(len(coef)) * (len(y) * 0.025)
    reg[0, 0] = 1.0e-6

    def prob(z):
        return 1 / (1 + np.exp(-np.clip(z, -25, 25)))

    for _ in range(24):
        p = prob(X @ coef)
        change = np.linalg.solve(
            X.T @ ((p * (1 - p))[:, None] * X) + reg, X.T @ (p - y) + reg @ coef
        )
        coef -= change
        if np.max(np.abs(change)) < 1e-8:
            break
    return prob(matrix(test) @ coef), np.quantile(prob(X @ coef), 0.9), base, use


def dataset(x, h):
    z = x.join(labels(x, h))
    z = z[z[PRICE].notna().all(axis=1) & z.vol20.gt(0)].copy()
    return z.reset_index(names="date")


def forecast(train, test, cols):
    pred, cut, base, use = model(train, test, cols)
    return pd.DataFrame(
        {
            "prob": pred,
            "alert": pred > cut,
            "threshold": cut,
            "base": base,
            "n_train": len(train),
            "last_label": train.end.max(),
            "features": ",".join(use),
        },
        index=test.index,
    )


def walk(frames, start, train_history=None):
    outs = []
    for h in HORIZONS:

        def join(source, h=h):
            return pd.concat(
                [dataset(x, h).assign(asset=a) for a, x in source.items()], ignore_index=True
            )

        z = join(frames)
        past = z if train_history is None else join(train_history)
        test = z[z.date.ge(start) & z.target.notna()]
        for q, g in test.groupby(test.date.dt.to_period("Q")):
            tr = past[past.end.lt(q.start_time - pd.Timedelta(days=1)) & past.target.notna()]
            if len(tr) < 120:
                raise ValueError(f"insufficient training for {q}")
            record = g[
                ["date", "asset", "end", "target", "worst", "lead", "fresh", "regime"]
            ].copy()
            record["h"] = h
            for key, cols in [("price", PRICE), ("full", ALL)]:
                score = forecast(tr, g, cols)
                record[key] = score.prob
                record[key + "_alert"] = score.alert
                record[key + "_cut"] = score.threshold
            for k in ["last_label", "n_train", "features", "base"]:
                record[k] = score[k]
            assert (record.last_label < record.date).all()
            outs.append(record)
    return pd.concat(outs, ignore_index=True)


def evaluate(p, out):
    from sklearn.metrics import average_precision_score, roc_auc_score

    rows = []
    bounds = []
    calibration = []
    rng = np.random.default_rng(72)
    for (m, h), g in p.groupby(["market", "h"]):
        for period, v in [("all", g), ("fresh", g[g.fresh])] + [
            (str(y), s) for y, s in g.groupby(g.date.dt.year)
        ]:
            if v.empty:
                continue
            y = v.target
            for key in ["price", "full"]:
                a = v[key + "_alert"]
                brier = ((y - v[key]) ** 2).mean()
                precision = y[a].mean()
                rows.append(
                    {
                        "market": m,
                        "h": h,
                        "sample": period,
                        "model": key,
                        "n": len(y),
                        "hits": int(y.sum()),
                        "rate": y.mean(),
                        "brier": brier,
                        "skill": 1 - brier / ((y - v.base) ** 2).mean(),
                        "auc": roc_auc_score(y, v[key]) if y.nunique() > 1 else np.nan,
                        "average_precision": average_precision_score(y, v[key])
                        if y.sum()
                        else np.nan,
                        "alerts": a.sum(),
                        "precision": precision,
                        "missed": int(y[~a].sum()),
                        "recall": a[y == 1].mean(),
                        "false_alarm_rate": a[y == 0].mean(),
                        "alert_false_share": 1 - precision,
                        "lead_mean": v.loc[a, "lead"].mean(),
                    }
                )
        for bucket, v in g.groupby(
            pd.cut(g.full, [-1, 0.05, 0.10, 0.20, 0.30, 0.50, 1]), observed=True
        ):
            calibration.append(
                {
                    "market": m,
                    "h": h,
                    "bin": str(bucket),
                    "n": len(v),
                    "pred": v.full.mean(),
                    "actual": v.target.mean(),
                }
            )
        for block in [14, 28]:
            loss = g[["base", "price", "full"]].sub(g.target, axis=0) ** 2
            agg = (
                loss.groupby((g.date - pd.Timestamp("2024-01-01")).dt.days // block)
                .sum()
                .to_numpy()
            )
            sims = agg[rng.integers(len(agg), size=(2000, len(agg)))].sum(axis=1)
            for i, key in enumerate(["base", "price"]):
                lo, hi = np.quantile(1 - sims[:, 2] / sims[:, i], [0.025, 0.975])
                if len(agg) < 5:
                    lo = hi = np.nan
                bounds.append(
                    {
                        "market": m,
                        "h": h,
                        "days": block,
                        "ref": key,
                        "blocks": len(agg),
                        "gain": 1 - loss.full.sum() / loss[key].sum(),
                        "low": lo,
                        "high": hi,
                    }
                )
    for name, data in [
        ("warning_metrics", rows),
        ("warning_intervals", bounds),
        ("calibration", calibration),
    ]:
        pd.DataFrame(data).to_csv(out / (name + ".csv"), index=False)
