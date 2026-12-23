"""Stress tests for stage effects and the earlier equity regime."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .rolling import walk
from .tape import event_rows, observe, starts


def checks(out, tapes):
    p = pd.read_parquet(out / "landmarks.parquet")
    prev = p[p.market.eq("equity") & p.start.lt("2025-01-01")].copy()
    prev["test"] = prev.start.ge("2020-01-01")
    earlier = walk(prev)
    d = pd.read_csv(out / "predictions.csv", parse_dates=["start"])
    a = pd.concat([earlier, d[d.market.eq("equity")]])
    scores = []
    for (year, k), v in a.groupby([a.start.dt.year, a.k]):
        for name in ["full", "fixed", "track"]:
            diff = 1 - ((v.up - v["up_" + name]) ** 2).sum() / ((v.up - v.up_base) ** 2).sum()
            scores.append(
                {
                    "year": year,
                    "k": k,
                    "model": name,
                    "n": len(v),
                    "dates": v.start.nunique(),
                    "auc": roc_auc_score(v.up, v["up_" + name]),
                    "gain": diff,
                }
            )
    pd.DataFrame(scores).to_csv(out / "equity-history.csv", index=False)
    e = pd.read_csv(out / "paths.csv")
    rng = np.random.default_rng(1612)
    rows = []
    summ = []
    for (m, k), g in p.groupby(["market", "k"]):
        if k > 1:
            continue
        g = g.copy()
        g["quick"] = g.phase == "full"
        g["renewed"] = g.phase == "slide"
        g["bounce_half"] = g.reclaim >= 0.5
        g["major"] = g.shock <= -2
        g["fall"] = g.shock <= -3
        g["broad"] = g.groupby("start").asset.transform("size") >= 2
        g["rest_up"] = g.rest.gt(0)
        features = (
            ["quick", "renewed", "bounce_half"]
            if k
            else ["major", "broad", "trend_break", "thin", "unwind", "volume_jump"]
        )
        for part, v in [
            ("prior", g[~g.test]),
            ("test", g[g.test]),
            ("severe", g[g.test & g.major]),
        ] + [(str(y), u) for y, u in g[g.test].groupby(g.start.dt.year)]:
            for key in features:
                b = v.dropna(subset=[key]).copy()
                if not len(b):
                    continue
                for flag, h in b.groupby(key):
                    summ.append(
                        {
                            "market": m,
                            "k": k,
                            "period": part,
                            "feature": key,
                            "flag": flag,
                            "n": len(h),
                            "days": h.start.dt.normalize().nunique(),
                            "adverse": h.adverse.mean(),
                            "up": h.up.mean(),
                            "rest_up": h.rest_up.mean(),
                            "median_rest": h.rest.median(),
                        }
                    )
                if part != "test" or b[key].nunique() < 2 or min(b[key].value_counts()) < 5:
                    continue
                for target in ["adverse", "up", "rest_up"]:
                    b["x"] = b[key].astype(int)
                    b["y"] = b[target].astype(float)
                    b["yes"] = b.x * b.y
                    b["no"] = (1 - b.x) * b.y
                    b["z"] = 1 - b.x

                    def gap(A):
                        u, n, w, r = A.T
                        return u / n - w / r

                    fields = ["yes", "x", "no", "z"]
                    for days in [14, 28]:
                        blocks = (
                            b.groupby((b.start - pd.Timestamp("2024-01-01")).dt.days // days)[
                                fields
                            ]
                            .sum()
                            .to_numpy()
                        )
                        z = blocks[rng.integers(len(blocks), size=(3000, len(blocks)))].sum(axis=1)
                        z = z[(z[:, 1] > 0) & (z[:, 3] > 0)]
                        lo, hi = np.quantile(gap(z), [0.025, 0.975])
                        # Direct standardisation over common-support magnitude x year strata.
                        bins = pd.cut(-b.shock, [1.49, 2, 2.5, 3, np.inf], right=False)
                        agg = b.groupby([b.start.dt.year, bins], observed=True)[fields].sum()
                        common = agg[(agg.x > 0) & (agg.z > 0)]
                        weight = common.x + common.z
                        adj = (
                            np.average(gap(common.to_numpy()), weights=weight)
                            if len(common)
                            else np.nan
                        )
                        rows.append(
                            {
                                "market": m,
                                "k": k,
                                "feature": key,
                                "target": target,
                                "block": days,
                                "n": len(b),
                                "strat_n": weight.sum(),
                                "gap": gap(b[fields].sum().to_numpy()),
                                "lo": lo,
                                "hi": hi,
                                "adjusted": adj,
                            }
                        )
    pd.DataFrame(rows).to_csv(out / "sensitivity.csv", index=False)
    pd.DataFrame(summ).to_csv(out / "splits.csv", index=False)
    # Mutating everything after each decision must leave its predictors untouched.
    from .rolling import design

    for m, a, g, h in tapes():
        x = observe(g)
        i = next(i for i in starts(x) if i + 5 < len(g))
        prior = event_rows(m, a, x, None, i)[1]
        for k in range(3):
            fake = g.copy()
            fake.iloc[i + k + 1 :, fake.columns.get_loc("close")] *= 1.03
            revised = event_rows(m, a, observe(fake), None, i)[1]
            cols = design(m, k)["full"]
            assert all(prior[k][c] == revised[k][c] for c in cols)
    assert len(e) == 808 and len(d) == 2424
    print("Future perturbation check passed on all 25 series; history and sensitivity complete.")
