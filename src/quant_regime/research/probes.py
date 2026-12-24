"""Check what persists in simple chronological rates and distinguish two loss anchors."""

import numpy as np
import pandas as pd


def probes(out):
    df = pd.read_parquet(out / "landmarks.parquet")
    df["touch_origin"] = (1 + df.min3) * (1 + df.move * df.scale) <= 1
    df["below_origin_1s"] = (1 + df.min3) * (1 + df.move * df.scale) <= 1 - df.scale
    df["quick"] = df.phase.eq("full")
    df["rebound_half"] = df.reclaim >= 0.5
    df["positive_rest"] = df.rest.gt(0)
    df["risk_type"] = np.select(
        [df.trend_break & df.unwind.eq(True), df.trend_break, df.unwind.eq(True)],
        ["both", "trend", "pressure"],
        "other",
    )
    cols = ["market", "k", "phase"]
    df[df.test].groupby(cols).agg(
        n=("start", "size"),
        n_dates=("start", "nunique"),
        adverse=("adverse", "sum"),
        at_or_below_origin=("touch_origin", "sum"),
        one_sigma_below=("below_origin_1s", "sum"),
        rest_positive=("positive_rest", "sum"),
        median_rest=("rest", "median"),
        held=("retained", "sum"),
    ).to_csv(out / "anchors.csv")
    df[df.test & df.k.eq(0)].groupby(["market", "risk_type"]).agg(
        n=("asset", "size"),
        adverse=("adverse", "mean"),
        up=("up", "mean"),
        rest_positive=("positive_rest", "mean"),
    ).to_csv(out / "cross.csv")
    events = pd.read_csv(out / "paths.csv", parse_dates=["start"])
    paths = df[df.test & df.k.eq(0)][
        ["asset", "market", "start", "up", "adverse", "risk_type"]
    ].merge(events, on=["asset", "market", "start"], validate="one_to_one")
    co = []
    for m, h in paths.groupby("market"):
        for period, sub in [("all", h)] + [(str(y), z) for y, z in h.groupby(h.start.dt.year)]:
            for kind, part in sub.groupby("risk_type"):
                row = {
                    "market": m,
                    "period": period,
                    "group": kind,
                    "n": len(part),
                    "dates": part.start.nunique(),
                    "up3": part.up.mean(),
                    "risk": part.adverse.mean(),
                    "bar_up": part["first"].eq("up").sum(),
                    "bar_down": part["first"].eq("down").sum(),
                }
                if part.hour_first.notna().all():
                    row.update(
                        hour_up=part.hour_first.eq("up").sum(),
                        hour_down=part.hour_first.eq("down").sum(),
                        hour_tie=part.hour_first.eq("tied").sum(),
                        inverse=((part["first"] == "up") & (part.hour_first == "down")).sum(),
                    )
                co.append(row)
    pd.DataFrame(co).to_csv(out / "clock-check.csv", index=False)
    outrows = []
    for (m, k), test in df[df.test & df.k.le(1)].groupby(["market", "k"]):
        series = "crypto4h" if m == "sep4h" else m
        history = df[df.market.eq(series) & df.k.eq(k)]
        fields = ["trend_break", "thin", "unwind"] if k == 0 else ["quick", "rebound_half"]
        for flag in fields:
            if history[flag].isna().any():
                continue
            for target in ["up", "adverse"]:
                for q, part in test.groupby(test.start.dt.to_period("Q")):
                    prior = history[history.end < q.start_time - pd.Timedelta(days=1)]
                    base = prior[target].mean()
                    agg = prior.groupby(flag)[target].agg(["sum", "size"])
                    estimate = (
                        part[flag]
                        .map((agg["sum"] + 20 * base) / (agg["size"] + 20))
                        .fillna(base)
                        .astype(float)
                    )
                    outrows.append(
                        {
                            "market": m,
                            "k": k,
                            "flag": flag,
                            "task": target,
                            "q": str(q),
                            "count": len(part),
                            "loss": ((estimate - part[target]) ** 2).sum(),
                            "reference": ((base - part[target]) ** 2).sum(),
                        }
                    )
    d = pd.DataFrame(outrows)
    d["win"] = d.loss < d.reference
    d.to_csv(out / "probe-folds.csv", index=False)
    s = d.groupby(["market", "k", "flag", "task"]).agg(
        n=("count", "sum"),
        wins=("win", "sum"),
        periods=("win", "size"),
        loss=("loss", "sum"),
        reference=("reference", "sum"),
    )
    s["gain"] = 1 - s.loss / s.reference
    s.to_csv(out / "probe-scores.csv")
