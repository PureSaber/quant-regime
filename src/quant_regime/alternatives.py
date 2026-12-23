"""Causal volatility forecasts. Train on the past and filter (never smooth) test days."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from quant_regime.io import load_series_csv


def _filter(x, variances, transition):
    emissions = np.exp(np.maximum(-600.0, -0.5 * x[:, None] ** 2 / variances)) / np.sqrt(variances)
    probs = np.empty_like(emissions)
    prior = np.array([0.5, 0.5])
    for i, e in enumerate(emissions):
        current = prior * e
        probs[i] = current / current.sum()
        prior = probs[i] @ transition
    return probs


def fit_hmm(x, iterations=16):
    """Two zero-mean Gaussian states. EM backward pass is restricted to training."""
    x = np.asarray(x, dtype=float)
    if len(x) < 40 or not np.isfinite(x).all() or x.std() < 1e-9:
        raise ValueError("need variable training returns")
    var = x.var() * np.array([0.5, 2.0])
    trans = np.array([[0.95, 0.05], [0.1, 0.9]])
    for _ in range(iterations):
        alpha = _filter(x, var, trans)
        forecast = alpha[:-1] @ trans
        backward = alpha[:-1, :, None] * trans / forecast[:, None, :]
        gamma = alpha.copy()
        for i in range(len(x) - 2, -1, -1):
            gamma[i] = backward[i] @ gamma[i + 1]
        counts = (backward * gamma[1:, None, :]).sum(axis=0) + 0.01
        trans = counts / counts.sum(axis=1, keepdims=True)
        var = np.maximum((gamma.T @ (x * x)) / gamma.sum(axis=0).clip(min=1e-10), 1e-10)
    return var, trans


def indicators(x, training):
    """Filtering and a one-sided likelihood CUSUM for an increase in variance."""
    variance, transition = fit_hmm(x[:training])
    p = (_filter(x, variance, transition) @ transition)[:, np.argmax(variance)]
    # Log likelihood ratio: double variance versus training variance.
    llr = 0.25 * x * x / x[:training].var() - 0.5 * np.log(2.0)
    score = 0.0
    change = np.zeros(len(x))
    for i, z in enumerate(llr):
        score = max(0.0, score + z)
        if score >= 4.0:
            change[i] = 1.0
            score = 0.0
    return p, change


def forecast(close, states, *, train=500, embargo=20, window=120):
    if (
        not states.index.equals(close.index)
        or not close.index.is_monotonic_increasing
        or not close.index.is_unique
    ):
        raise ValueError("unaligned forecasts")
    if train < 100 or embargo < 1 or window < 1 or not np.isfinite(close).all() or close.min() <= 0:
        raise ValueError("invalid forecast protocol")
    rets = close.pct_change(fill_method=None)
    base = rets.rolling(20).std()
    high = states.regime.eq("high_vol")
    off = states.regime.eq("risk_off")
    preds = []
    for start in range(train + embargo, len(close) - window, window):
        stop = start + window
        end = start - embargo
        # Returns through end-1 are known. Filtering continues over the gap.
        xs = rets.iloc[1:stop].to_numpy()
        ph, cs = indicators(xs, end - 1)
        frame = pd.DataFrame(
            {
                "vol20": base.iloc[1:stop],
                "high": high.iloc[1:stop].astype(float),
                "off": off.iloc[1:stop].astype(float),
                "hmm": ph,
                "change": pd.Series(cs).rolling(10, min_periods=1).max().to_numpy(),
                "constant": 1.0,
                "outcome": rets.shift(-1).iloc[1:stop].abs(),
            }
        )
        fit = (
            frame.iloc[: end - 2]
            .loc[states.regime.reindex(frame.index[: end - 2]).ne("warmup")]
            .dropna()
        )
        test = frame.iloc[-window:]
        if len(fit) < 50 or test.isna().any().any():
            raise ValueError("incomplete state history")
        result = test[["outcome", "hmm", "change"]].copy()
        result["fold"] = len(preds) + 1
        result["last_training_return"] = close.index[end - 1]
        for key, features in {
            "mean": [],
            "state": ["high", "off"],
            "vol20": ["vol20"],
            "hmm_only": ["hmm"],
            "cusum_only": ["change"],
            "vol_state": ["vol20", "high", "off"],
            "vol_hmm": ["vol20", "hmm"],
            "vol_cusum": ["vol20", "change"],
        }.items():
            names = ["constant", *features]
            beta = np.linalg.lstsq(fit[names].to_numpy(), fit.outcome.to_numpy(), rcond=None)[0]
            result["pred_" + key] = (test[names].to_numpy() @ beta).clip(min=0)
        preds.append(result)
    if not preds:
        raise ValueError("no complete test windows")
    predictions = pd.concat(preds)
    errors = predictions.filter(regex="^pred_").sub(predictions.outcome, axis=0) ** 2
    folds = errors.groupby(predictions.fold).mean()
    summary = pd.DataFrame(
        {
            "mse": errors.mean(),
            "gain_vs_mean": 1 - errors.mean() / errors.pred_mean.mean(),
            "gain_vs_vol20": 1 - errors.mean() / errors.pred_vol20.mean(),
            "wins_vs_vol20": folds.lt(folds.pred_vol20, axis=0).sum(),
        }
    )
    return predictions, folds, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prices", "states", "market", "out"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    close = load_series_csv(Path(args.prices), "date", args.market)
    states = pd.read_csv(args.states, index_col="date", parse_dates=True)
    if not states.market.eq(args.market).all():
        raise ValueError("market mismatch")
    results = forecast(close, states)
    dest = Path(args.out)
    dest.mkdir(parents=True, exist_ok=False)
    for name, table in zip(("predictions", "folds", "summary"), results, strict=True):
        table.to_csv(dest / (name + ".csv"))


if __name__ == "__main__":
    main()
