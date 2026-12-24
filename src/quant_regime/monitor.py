"""After-close watchlist. One immutable issue and separate settlements per session."""

import hashlib
import json
import os
import tempfile
import time
from argparse import ArgumentParser
from datetime import timedelta, timezone
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from .environment import check_prices, features
from .protocol import STANDARD, select_events
from .warning import HORIZONS, PRICE, VERSION, dataset, forecast

SH = timezone(timedelta(hours=8))
SYMBOLS = {"hs300": "sh000300", "csi500": "sh000905", "csi1000": "sh000852"}
MODEL = VERSION + "-single-index-price"
URL = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData?symbol={}&scale=240&ma=no&datalen=2500"


def fetch():
    frames = {}
    for asset, symbol in SYMBOLS.items():
        request = Request(
            URL.format(symbol),
            headers={"User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn"},
        )
        for attempt in range(4):
            try:
                with urlopen(request, timeout=30) as response:
                    d = pd.DataFrame(json.load(response))
                if len(d) < 300 or not {"day", "close"}.issubset(d.columns):
                    raise ValueError("incomplete index history " + symbol)
                break
            except (OSError, HTTPException, ValueError):
                if attempt == 3:
                    raise
                time.sleep(1 + attempt)
        frames[asset] = pd.Series(d.close.to_numpy(float), index=pd.to_datetime(d.day))
    prices = pd.DataFrame(frames)
    check_prices(prices)
    return prices


def freeze(path, raw):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(raw)
    try:
        if os.name == "nt":
            os.rename(f.name, path)
        else:
            os.link(f.name, path)
    except FileExistsError:
        if path.read_bytes() != raw:
            raise ValueError(f"conflict with frozen {path}") from None
    finally:
        Path(f.name).unlink(missing_ok=True)


def save(path, data):
    freeze(path, json.dumps(data, sort_keys=True, indent=2, allow_nan=False).encode())


def issue(px, folder, mode, created):
    day = px.index[-1].date().isoformat()
    file = folder / "issued" / (day + ".json")
    if file.exists():
        return
    rows = []
    for asset in px:
        close = px[asset]
        x = features(close.to_frame("close"), pd.DataFrame(index=px.index))
        case = bool(select_events(x.shock_now.le(-STANDARD.threshold) & x.regime.ne("warmup"))[-1])
        for h in HORIZONS:
            z = dataset(x, h)
            last = z.iloc[[-1]]
            tr = z[z.end.lt(px.index[-1]) & z.target.notna()]
            if len(tr) < 120 or last.date.iloc[0] != px.index[-1]:
                raise ValueError("short or invalid history")
            f = forecast(tr, last, PRICE).iloc[0]
            rows.append(
                {
                    "asset": asset,
                    "h": h,
                    "p": float(f.prob),
                    "base": float(f.base),
                    "alert": bool(f.alert),
                    "cut": float(f.threshold),
                    "train_n": int(f.n_train),
                    "last_label": str(f.last_label.date()),
                    "regime": str(x.regime.iloc[-1]),
                    "sigma": float(x.vol20.iloc[-1]),
                    "reference": float(close.iloc[-1]),
                    "shock": float(x.shock_now.iloc[-1]),
                    "case": case,
                    "prior_close": float(close.iloc[-2]),
                    "prior_sigma": float(x.vol20.iloc[-2]),
                    "features": f.features,
                }
            )
    raw = px.to_csv(index_label="date", lineterminator="\n").encode()
    sha = hashlib.sha256(raw).hexdigest()
    freeze(folder / "sources" / (sha + ".csv"), raw)
    save(
        file,
        {
            "mode": mode,
            "issued_at": created.isoformat(),
            "model": MODEL,
            "day": day,
            "source": sha,
            "event_rule": STANDARD.key,
            "predictions": rows,
        },
    )


def settle(px, folder, mode):
    from .research.tape import stage

    rows = []
    cases = []
    for file in sorted((folder / "issued").glob("*.json")):
        item = json.loads(file.read_bytes())
        if item["mode"] != mode or item["model"] != MODEL:
            raise ValueError("mixed ledgers")
        day = item["day"]
        for pred in item["predictions"]:
            h = pred["h"]
            asset = pred["asset"]
            record = {"date": day, **pred}
            target = folder / "settled" / f"{day}-{asset}-{h}.json"
            if not target.exists():
                if pd.Timestamp(day) not in px.index:
                    raise ValueError("missing issue date")
                if not np.isclose(px.loc[day, asset], pred["reference"], rtol=1e-9):
                    raise ValueError("revision at forecast origin")
                future = px.loc[px.index > day, asset].iloc[:h]
                if len(future) == h:
                    path = future / pred["reference"] - 1
                    hit = path <= -2 * pred["sigma"]
                    save(
                        target,
                        {
                            "end": str(path.index[-1].date()),
                            "worst": float(path.min()),
                            "ret": float(path.iloc[-1]),
                            "target": int(hit.any()),
                            "path": {str(k.date()): float(v) for k, v in future.items()},
                        },
                    )
            if target.exists():
                settled = json.loads(target.read_bytes())
                settled.pop("path")
                record.update(settled)
            if pred["case"] and h == 1:
                for k in (1, 2, 3, 5, 10, 20):
                    path_file = folder / "paths" / f"{day}-{asset}-{k}.json"
                    if not path_file.exists():
                        after = px.loc[px.index > day, asset].iloc[:k]
                        if len(after) == k:
                            if pd.Timestamp(day) not in px.index or not np.isclose(
                                px.loc[day, asset], pred["reference"], rtol=1e-9
                            ):
                                raise ValueError("missing or revised event origin")
                            track = np.r_[pred["reference"], after.to_numpy()]
                            save(
                                path_file,
                                {
                                    "end": str(after.index[-1].date()),
                                    "return": track[-1] / track[0] - 1,
                                    "stage": stage(track, pred["prior_close"], pred["prior_sigma"]),
                                },
                            )
                    status = (
                        json.loads(path_file.read_bytes())
                        if path_file.exists()
                        else {"stage": "pending"}
                    )
                    cases.append(
                        {"date": day, "asset": asset, "k": k, "shock": pred["shock"], **status}
                    )
            rows.append(record)
    if not rows:
        return {"mode": mode, "issued": 0, "settled": 0, "pending": 0}
    df = pd.DataFrame(rows).reindex(
        columns=list(rows[0]) + [k for k in ("target", "ret", "end", "worst") if k not in rows[0]]
    )
    df.to_csv(folder / "ledger.csv", index=False)
    pd.DataFrame(cases, columns=["date", "asset", "k", "shock", "stage", "end", "return"]).to_csv(
        folder / "cases.csv", index=False
    )
    done = df.dropna(subset=["target"])
    scores = []
    for (asset, h), g in done.groupby(["asset", "h"]):
        loss = (g.p - g.target) ** 2
        base = (g.base - g.target) ** 2
        scores.append(
            {
                "asset": asset,
                "h": h,
                "n": len(g),
                "brier": loss.mean(),
                "base_brier": base.mean(),
                "bias": (g.p - g.target).mean(),
                "hits": (g.alert & g.target.eq(1)).sum(),
                "alerts": g.alert.sum(),
                "events": g.target.sum(),
                "recent20_bias": (g.p - g.target).tail(20).mean(),
            }
        )
    pd.DataFrame(
        scores,
        columns=[
            "asset",
            "h",
            "n",
            "brier",
            "base_brier",
            "bias",
            "hits",
            "alerts",
            "events",
            "recent20_bias",
        ],
    ).to_csv(folder / "scores.csv", index=False)
    return {
        "mode": mode,
        "issued": len(df),
        "settled": len(done),
        "pending": len(df) - len(done),
        "cases": int((df.case & df.h.eq(1)).sum()),
    }


def update(prices, base, *, replay=0, now=None):
    check_prices(prices)
    now = pd.Timestamp.now(tz=SH) if now is None else pd.Timestamp(now).tz_convert(SH)
    day = now.tz_localize(None).normalize()
    mode = "replay" if replay else "forward"
    folder = base / mode / MODEL
    folder.mkdir(parents=True, exist_ok=True)
    if replay:
        for i in range(len(prices) - replay, len(prices)):
            issue(prices.iloc[: i + 1], folder, mode, now)
    else:
        prices = (
            prices.loc[prices.index <= day]
            if (now.hour, now.minute) >= (16, 30)
            else prices.loc[prices.index < day]
        )
        if prices.empty:
            raise ValueError("no completed sessions")
        if prices.index[-1] == day and day.dayofweek < 5:
            issue(prices, folder, mode, now)
    report = settle(prices, folder, mode)
    report.update(last_close=str(prices.index[-1].date()), as_of=now.isoformat())
    (folder / "status.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--history", type=Path, help="Offline rehearsal only, last 40 sessions")
    args = parser.parse_args()
    if args.history:
        data = pd.read_csv(args.history, index_col="date", parse_dates=True)[list(SYMBOLS)]
        print(update(data, args.out, replay=40))
    else:
        print(update(fetch(), args.out))
