import json

import pandas as pd

from .rolling import score, walk
from .tape import build


def describe(e, p, out):
    durations = []
    groups = []
    detail = []
    switches = []
    clocks = []
    for m, g in e[e.test].groupby("market"):
        for n in [5, 10, 20]:
            h = g.dropna(subset=["touch" + str(n)])
            durations.append(
                {
                    "market": m,
                    "horizon": n,
                    "n": len(h),
                    "half": h[f"half{n}"].mean(),
                    "relapse_after_half": h[f"fail{n}"].mean(),
                    "full": h[f"touch{n}"].mean(),
                    "above_at_end": h[f"hold{n}"].mean(),
                    "worst_median": h[f"worst{n}"].median(),
                    "hit_full": h[f"touch{n}"].sum(),
                    "held": h[f"hold{n}"].sum(),
                }
            )
        for k in range(5):
            for (origin, dest), h in g.groupby([f"s{k}", f"s{k + 1}"]):
                switches.append(
                    {
                        "market": m,
                        "k": k,
                        "origin": origin,
                        "destination": dest,
                        "n": len(h),
                        "fraction": len(h) / g[f"s{k}"].eq(origin).sum(),
                    }
                )
        if g.hour_first.notna().all():
            for pair, h in g.groupby(["first", "hour_first"]):
                clocks.append(
                    {"market": m, "bar_first": pair[0], "hour_first": pair[1], "n": len(h)}
                )
        for k, data in p[p.market == m].groupby("k"):
            for period, h in [("all", data), ("severe", data[data.shock <= -2])] + [
                (str(y), v) for y, v in data.groupby(data.start.dt.year)
            ]:
                for field in [
                    "phase",
                    "thin",
                    "unwind",
                    "volume_jump",
                    "trend_break",
                    "broken",
                    "shared",
                ]:
                    if field == "shared":
                        cats = pd.Series("all", index=h.index)
                    else:
                        cats = h[field]
                    for tag, part in h.groupby(cats):
                        groups.append(
                            {
                                "market": m,
                                "k": k,
                                "period": period,
                                "feature": field,
                                "group": tag,
                                "n": len(part),
                                "dates": part.start.nunique(),
                                "up": part.up.mean(),
                                "adverse": part.adverse.mean(),
                                "median3": part.next3.median(),
                                "mean3": part.next3.mean(),
                                "rest_up": part.rest.gt(0).mean(),
                                "median_rest": part.rest.median(),
                                "retained": part.retained.mean(),
                                "back": part.back.mean(),
                            }
                        )
        for tag, z in [("all", g), ("severe", g[g.shock <= -2])]:
            for step in range(1, 6):
                before = z[[f"s{i}" for i in range(1, step)]].isin(["half", "full"]).any(axis=1)
                curr = z[f"s{step}"].isin(["half", "full"])
                detail.append(
                    {
                        "market": m,
                        "threshold": tag,
                        "k": step,
                        "n": len(z),
                        "first_half": (~before & curr).sum(),
                        "recovered_now": curr.sum(),
                        "below_origin": z[f"s{step}"].isin(["slide", "below"]).sum(),
                        "fully_recovered": z[f"s{step}"].eq("full").sum(),
                    }
                )
    for name, rows in [
        ("recovery", durations),
        ("transition", switches),
        ("evolution", detail),
        ("observed", groups),
        ("intrabar", clocks),
    ]:
        pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False)


def main(out, tapes, reference, manifest):
    out.mkdir(exist_ok=False)
    e, df = build(tapes, reference)
    p = walk(df)
    assert len(p) == 3 * e.test.sum()
    assert p.training_end.lt(p.start).all()
    for c in ["up", "adverse"]:
        assert p.loc[p.k == 0, c + "_full"].equals(p.loc[p.k == 0, c + "_fixed"])
    e[e.test].to_csv(out / "paths.csv", index=False)
    p.to_csv(out / "predictions.csv", index=False)
    df.to_parquet(out / "landmarks.parquet", index=False)
    score(p, out)
    describe(e, p, out)
    (out / "inputs.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print("Tested", len(p), "checkpoints")
