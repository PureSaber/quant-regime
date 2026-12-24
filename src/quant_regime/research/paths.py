"""Exploratory splits, never used in the rolling probability models."""

import numpy as np
import pandas as pd

from .evidence import rate


def analyze(out):
    panel = pd.read_parquet(out / "panel.parquet")
    pred = pd.read_parquet(out / "predictions.parquet")
    key = ["market", "asset", "date"]
    panel = panel.sort_values(key)
    by = panel.groupby(key[:2])
    panel["basis_change"] = by.basis.diff()
    panel["basis_repair"] = by.basis.shift(-1) - panel.basis
    panel["flow_repair"] = by.flow.shift(-1) > 0
    panel["prior_low"] = by.close.transform(lambda v: v.shift().rolling(20).min())
    panel["break_low"] = panel.close < panel.prior_low
    panel["returned"] = by.close.shift(-1) >= panel.prior_low
    panel["oi_up"] = panel.inventory > 0
    panel["off_low"] = panel.location > 0.25
    panel["joint"] = np.select(
        [panel.oi_up & panel.off_low, ~panel.oi_up & ~panel.off_low], ["both", "neither"], "one"
    )
    panel["deep_basis"] = by.basis.transform(lambda x: x < x.shift().rolling(60).quantile(0.1))
    panel["volume_jump"] = panel.activity >= np.log(2)
    panel["above"] = panel.trend >= 0
    panel["panic"] = panel.z <= -2
    panel["recovery"] = panel.reclaim >= 0.5
    panel["in_test"] = pd.MultiIndex.from_frame(panel[key]).isin(
        pd.MultiIndex.from_frame(pred[key])
    )
    rows = []
    diffs = []
    leave = []
    rng = np.random.default_rng(112)
    for m, f in panel.groupby("market"):
        commodity = m == "commodity"
        splits = ["above", "break_low", "panic", "recovery"]
        if commodity:
            splits += ["oi_up", "off_low", "joint", "volume_jump"]
        if m.startswith("crypto"):
            splits += ["deep_basis", "basis_repair", "flow_repair", "volume_jump"]
        f = f.copy()
        f["basis_repair"] = f.basis_repair > 0
        for flag in ["event", "severe"]:
            v = f[f[flag] & f.end.notna()]
            w = v[v.in_test]
            for period, h in [("prior", v[~v.in_test]), ("all", w)] + [
                (str(y), g) for y, g in w.groupby(w.date.dt.year)
            ]:
                for signal in splits:
                    after = signal in ["recovery", "basis_repair", "flow_repair"]
                    for label, z in h.groupby(signal):
                        rows.append(
                            dict(
                                market=m,
                                sample=flag,
                                period=period,
                                signal=signal,
                                group=label,
                                known_at=int(after),
                                **rate(z),
                            )
                        )
                    if period != "all":
                        continue
                    a, b = ("both", "neither") if signal == "joint" else (True, False)
                    for outcome in ["later"] if after else ["first_up", "first_down", "up"]:
                        target = (
                            h["first"].eq(outcome[6:])
                            if outcome.startswith("first")
                            else h.up
                            if outcome == "up"
                            else h.later
                        )
                        treated = h[signal].eq(a)
                        control = h[signal].eq(b)
                        if min(treated.sum(), control.sum()) < 4:
                            continue

                        def diff(frame):
                            av, an, bv, bn = frame.T
                            return av / an - bv / bn

                        val = pd.DataFrame(
                            {
                                "av": target * treated,
                                "an": treated,
                                "bv": target * control,
                                "bn": control,
                            }
                        ).astype(float)
                        for days in (14, 28):
                            blocks = (
                                val.groupby((h.date - pd.Timestamp("2024-01-01")).dt.days // days)
                                .sum()
                                .to_numpy()
                            )
                            idx = rng.integers(len(blocks), size=(3000, len(blocks)))
                            boot = blocks[idx].sum(axis=1)
                            keep = (boot[:, 1] > 0) & (boot[:, 3] > 0)
                            lo, hi = np.quantile(diff(boot[keep]), [0.025, 0.975])
                            diffs.append(
                                {
                                    "market": m,
                                    "sample": flag,
                                    "signal": signal,
                                    "target": outcome,
                                    "days": days,
                                    "n_a": treated.sum(),
                                    "n_b": control.sum(),
                                    "gap": diff(val.sum().to_numpy()),
                                    "lower": lo,
                                    "upper": hi,
                                }
                            )
                        if commodity and signal == "joint":
                            for a0 in sorted(h.asset.unique()):
                                leave.append(
                                    {
                                        "skip": a0,
                                        "sample": flag,
                                        "target": outcome,
                                        "gap": diff(val[h.asset != a0].sum().to_numpy()),
                                    }
                                )
    pd.DataFrame(rows).to_csv(out / "split.csv", index=False)
    pd.DataFrame(diffs).to_csv(out / "gap.csv", index=False)
    pd.DataFrame(leave).to_csv(out / "omit.csv", index=False)
    panel.loc[
        panel.event & panel.in_test,
        [
            "market",
            "date",
            "asset",
            "contract",
            "ret",
            "z",
            "trend",
            "regime",
            "inventory",
            "location",
            "joint",
            "flow",
            "basis",
            "funding",
            "first",
            "hit_time",
            "next",
            "reclaim",
            "r5",
            "rest",
            "end",
        ],
    ].assign(joint=lambda z: z.joint.where(z.market.eq("commodity"))).to_csv(
        out / "cases.csv", index=False
    )
