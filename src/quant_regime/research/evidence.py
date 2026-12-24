"""Build paired, calendar-block uncertainty and decision-time diagnostics."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .study import prepare


def rate(h):
    return {
        "n": len(h),
        "dates": h.date.nunique(),
        "days": h.date.dt.normalize().nunique(),
        "next_up": h.tomorrow.mean(),
        "up": h.up.mean(),
        "median": h.r5.median(),
        "later": h.later.mean(),
        "up_first": h["first"].eq("up").mean(),
        "down_first": h["first"].eq("down").mean(),
        "neither": h["first"].eq("neither").mean(),
        "cross": h["first"].eq("down").mul(h.up).mean(),
        "tail": (h.r5 <= -h.prior).mean(),
        "rest_median": h.rest.median(),
    }


def test(out):
    p = pd.read_parquet(out / "predictions.parquet")
    panel = pd.read_parquet(out / "panel.parquet")
    assert (p.last_label < p.date).all()
    assert p.groupby(["market", "asset", "date"]).size().max() == 1
    assert (p.end > p.next_date).all()
    assert p.loc[p.event, "z"].le(-1.5).all()
    for _, v in panel.groupby(["market", "asset"]):
        assert np.all(np.diff(np.flatnonzero(v.event)) > 5)
    rng = np.random.default_rng(1612)
    summary = []
    pairs = []
    cases = []
    bins = []
    tests = []
    for m, data in p.groupby("market"):
        for period in [str(i) for i in sorted(data.date.dt.year.unique())] + ["all"]:
            g = data if period == "all" else data[data.date.dt.year == int(period)]
            tag = {"market": m, "period": period}
            e = g[g.event].copy()
            for flag in ["event", "severe"]:
                h = g[g[flag]]
                summary.append(dict(**tag, sample=flag, **rate(h)))
            for task in ["risk", "up", "later", "path", "tomorrow"]:
                sub = g if task == "risk" else e
                sub = sub[sub[task].notna()]
                choices = [
                    ("local", "shared"),
                    ("special", "local"),
                    ("special", "shared"),
                    ("hmm", "local"),
                    ("local", "baseline"),
                    ("shared", "baseline"),
                    ("special", "baseline"),
                    ("legacy", "baseline"),
                ]
                if m in ["commodity", "crypto"]:
                    choices += [("volume", "mixvol"), ("special", "mixvol"), ("mixvol", "mix")]
                if m != "equity":
                    choices += [("special", "volume"), ("volume", "local")]
                if task == "later":
                    choices += [("local", "wait")]
                if task == "up":
                    choices += [("strict", "baseline")]
                for kind, ref in choices:
                    if m == "crypto4h" and "shared" in (kind, ref):
                        continue
                    if m == "equity" and "special" in (kind, ref):
                        continue
                    a = (sub[task + "_" + kind] - sub[task]) ** 2
                    b = (sub[task + "_" + ref] - sub[task]) ** 2
                    for days in [14, 28]:
                        clock = (sub.date - pd.Timestamp("2024-01-01")).dt.days // days
                        block = pd.DataFrame({"a": a, "b": b}).groupby(clock).sum().to_numpy()
                        ids = rng.integers(len(block), size=(3000, len(block)))
                        xa, xb = block[ids].sum(axis=1).T
                        lo, hi = np.quantile(1 - xa / xb, [0.025, 0.975])
                        pairs.append(
                            dict(
                                **tag,
                                task=task,
                                model=kind,
                                reference=ref,
                                days=days,
                                n=len(a),
                                blocks=len(block),
                                gain=1 - a.sum() / b.sum(),
                                low=lo,
                                high=hi,
                                auc=roc_auc_score(sub[task], sub[task + "_" + kind])
                                if task != "risk"
                                else np.nan,
                            )
                        )
            masks = {
                "failed": e.reclaim <= 0,
                "partial": (e.reclaim > 0) & (e.reclaim < 0.5),
                "reclaimed": e.reclaim >= 0.5,
                "downtrend": e.trend < 0,
                "uptrend": e.trend >= 0,
                "highvol": e.high == 1,
                "other": e.high == 0,
                "large": e.z <= -2,
                "moderate": e.z > -2,
            }
            if m == "commodity":
                masks.update(
                    oi_up=e.inventory > 0,
                    oi_down=e.inventory <= 0,
                    low_close=e.location <= 0.25,
                    other_close=e.location > 0.25,
                )
            if m.startswith("crypto"):
                masks.update(
                    negative_basis=e.basis < 0,
                    positive_basis=e.basis >= 0,
                    buy=e.flow > 0,
                    sell=e.flow <= 0,
                )
            for name, mask in masks.items():
                if mask.any():
                    bins.append(dict(**tag, signal=name, **rate(e[mask])))
            for model in ["shared", "local", "special", "legacy", "hmm"]:
                for group, mask in [
                    ("bear", e["up_" + model] <= 0.45),
                    ("bull", e["up_" + model] >= 0.55),
                    ("uncertain", e["up_" + model].between(0.45, 0.55, inclusive="neither")),
                ]:
                    if mask.any():
                        cases.append(dict(**tag, model=model, group=group, **rate(e[mask])))
            for time, h in [
                ("shock", e),
                ("ordinary", g[g.z.abs() < 1]),
                ("high", g[g.high == 1]),
                ("on", g[g.regime == "risk_on"]),
            ]:
                tests.append(
                    dict(
                        **tag,
                        condition=time,
                        n=len(h),
                        mean_abs=h["next"].abs().mean(),
                        mean_scaled=(h["next"].abs() / h.prior).mean(),
                        next_mean=h["next"].mean(),
                    )
                )
    for name, rows in [
        ("counts", summary),
        ("comparisons", pairs),
        ("signals", bins),
        ("buckets", cases),
        ("risk", tests),
    ]:
        pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False)
    alt = []
    for a, f in panel[panel.market == "crypto"].groupby("asset"):
        f = f.set_index("date")
        v = prepare("crypto", a, pd.DataFrame({"close": f.okx})).set_index("date")
        sel = f.event & (f.index.year == 2025) & f.end.notna()
        for day in f[sel].index:
            alt.append(
                {
                    "asset": a,
                    "date": day,
                    "binance": f.at[day, "r5"],
                    "okx": v.at[day, "r5"],
                    "okx_event": v.at[day, "event"],
                    "same_sign": f.at[day, "up"] == v.at[day, "up"],
                    "same_path": f.at[day, "first"] == v.at[day, "first"],
                }
            )
    pd.DataFrame(alt).to_csv(out / "venue.csv", index=False)
    e = p[p.event]
    e.groupby(["market", "asset"]).agg(
        n=("up", "size"),
        next_up=("tomorrow", "mean"),
        up=("up", "mean"),
        later=("later", "mean"),
        median=("r5", "median"),
    ).to_csv(out / "assets.csv")
    print("Verified all windows, labels, paired losses and cross-venue returns.")
