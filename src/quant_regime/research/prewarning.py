"""Cross-market warning experiment, no forward values in observation tables."""

import hashlib
import json

import numpy as np
import pandas as pd
from quant_data_kit.stress_inputs.tapes import tapes

from ..environment import DIMENSIONS, common, features
from ..warning import evaluate, walk


def lagged(series, index, lag=2):
    # Conservative calendar delay for asynchronous source sessions.
    s = series.copy()
    s.index = s.index + pd.Timedelta(days=lag)
    return s.reindex(index, method="ffill", tolerance=pd.Timedelta(days=5))


def prepare_frames(root, raw, barra, snapshot, out):
    manifest = {}

    def file(p):
        manifest[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        return p

    src = root / "quant-timing/data/public"
    prices = pd.read_csv(file(src / "indices.csv"), parse_dates=["date"], index_col="date")
    amount = pd.read_csv(file(src / "amounts.csv"), parse_dates=["date"], index_col="date")

    def world(code):
        path = root / "quant-cta/data/world" / code / "reference_prices.csv"
        return pd.read_csv(file(path), parse_dates=["session"], index_col="session").close

    treasury = world("ZN").pct_change(20, fill_method=None)
    external = -world("ES").pct_change(3, fill_method=None)
    cohort = json.loads(file(barra / "cohort.json").read_text())
    protocol = json.loads(file(barra / "protocol.json").read_text())
    assert manifest[str(barra / "cohort.json")] == protocol["cohort_sha256"]
    stock = pd.read_parquet(file(barra / "clean/adjusted_close.parquet"))
    volume = pd.read_parquet(file(barra / "clean/volume.parquet"))
    assert (
        set(stock.columns) == {v["code"] for v in cohort["members"]}
        and stock.index.is_unique
        and stock.index.is_monotonic_increasing
    )
    members = stock.where(volume > 0).loc[pd.Timestamp(cohort["selection_cutoff"]) :]
    market = {}
    for m, a, f, _ in tapes(snapshot / "markets", root, raw, snapshot / "contracts", manifest):
        if m == "equity":
            v = amount[a].reindex(f.index)
            f["activity"] = np.log(v / v.rolling(20).median().shift())
        market.setdefault(m, {})[a] = f
    panel = pd.read_parquet(
        snapshot / "markets/panel.parquet", columns=["date", "market", "asset", "funding"]
    )
    result = {}
    coverage = []
    allx = []
    for m, bars in market.items():
        peer = members if m == "equity" else pd.DataFrame({a: d.close for a, d in bars.items()})
        context = common(peer)
        if m == "equity":
            context = context.where(context.members.ge(100))
        result[m] = {}
        for a, f in bars.items():
            if m in ("crypto", "crypto4h"):
                f["funding"] = (
                    panel[(panel.market == m) & (panel.asset == a)].set_index("date").funding
                )
            rate = (
                prices.bond_etf.pct_change(20, fill_method=None)
                if m == "equity"
                else lagged(treasury, f.index)
            )
            z = features(f, context, rates=rate, external=lagged(external, f.index))
            result[m][a] = z
            coverage.append(
                {
                    "market": m,
                    "asset": a,
                    "n": len(z),
                    **{key: int(z["has_" + key].sum()) for key in DIMENSIONS},
                }
            )
            allx.append(z.assign(market=m, asset=a).reset_index(names="date"))
    pd.concat(allx, ignore_index=True).to_parquet(out / "features.parquet", index=False)
    pd.DataFrame(coverage).to_csv(out / "coverage.csv", index=False)
    (out / "inputs.json").write_text(json.dumps(manifest, indent=2))
    return result


def research(root, raw, barra, snapshot, out):
    out.mkdir(exist_ok=False, parents=True)
    frames = prepare_frames(root, raw, barra, snapshot, out)
    preds = []
    for m, bars in frames.items():
        start = "2024-07-01" if m == "crypto4h" else "2025-01-01"
        v = walk(bars, start, frames["crypto4h"] if m == "sep4h" else None)
        print(m, len(v), flush=True)
        preds.append(v.assign(market=m))
    p = pd.concat(preds, ignore_index=True)
    p.to_parquet(out / "warnings.parquet", index=False)
    evaluate(p, out)

    buildup(frames, p, out)


def buildup(frames, p, out):
    """Retrospective pre-event profiles. These outcomes are never inputs to the model."""
    from ..protocol import STANDARD, select_events
    from ..warning import ALL, HORIZONS

    records = []
    for (market, asset, h), g in p.groupby(["market", "asset", "h"]):
        x = frames[market][asset]
        event = pd.Series(
            select_events(x.shock_now.le(-STANDARD.threshold) & x.regime.ne("warmup")),
            index=x.index,
        )
        # Align the issued forecast to the exact session h bars before a shock.
        f = g.set_index("date")[["full", "full_alert", "price", "base", "fresh"]].join(x[ALL])
        f["onset"] = event.shift(-h).reindex(f.index)
        f["market"] = market
        f["asset"] = asset
        f["h"] = h
        records.append(f.reset_index())
    df = pd.concat(records, ignore_index=True)
    assert set(df.h) == set(HORIZONS) and df.onset.notna().all()
    df.to_parquet(out / "buildup.parquet", index=False)
    df.groupby(["market", "h", "onset"])[["full", "full_alert", "price", "base", *ALL]].mean().join(
        df.groupby(["market", "h", "onset"]).size().rename("n")
    ).reset_index().to_csv(out / "onsets.csv", index=False)
