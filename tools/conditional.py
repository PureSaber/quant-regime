"""Offline conditional studies. Optional sibling imports only in this research driver."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from quant_regime.events import state_history


def factors(root, states, output):
    from a_share_multifactor.ic_analysis import calc_rank_ic

    cohort = json.loads((root / "cohort.json").read_text(encoding="utf8"))
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf8"))
    if hashlib.sha256((root / "cohort.json").read_bytes()).hexdigest() != protocol["cohort_sha256"]:
        raise ValueError("cohort hash mismatch")
    files = ["adjusted_close", "volume", "momentum_252_21", "book_to_price", "residual_vol_252d"]
    px, vol, mom, value, risk = [
        pd.read_parquet(root / "clean" / (name + ".parquet")) for name in files
    ]
    if (
        not px.index.is_unique
        or not px.index.is_monotonic_increasing
        or set(px.columns) != {m["code"] for m in cohort["members"]}
        or any(
            not px.index.equals(m.index) or not px.columns.equals(m.columns)
            for m in [vol, mom, value, risk]
        )
    ):
        raise ValueError("inconsistent factor panels")
    price = px.where((px > 0) & (vol > 0))
    cutoff = max(pd.Timestamp("2023-01-01"), pd.Timestamp(cohort["selection_cutoff"]))
    rows = []
    for i in range(px.index.searchsorted(cutoff, side="right"), len(px) - 22, 21):
        at = px.index[i]
        regime = states.loc[at, "regime"]
        returns = price.iloc[i + 22] / price.iloc[i + 1] - 1
        for name, signal in [
            ("momentum", mom.iloc[i - 1]),
            ("value", value.iloc[i - 1]),
            ("low_residual_vol", -risk.iloc[i - 1]),
        ]:
            eligible = (
                signal.where(price.iloc[i - 1].notna()).replace([np.inf, -np.inf], np.nan).dropna()
            )
            y = returns.reindex(eligible.index)
            rows.append(
                {
                    "date": at,
                    "entry": px.index[i + 1],
                    "exit": px.index[i + 22],
                    "regime": regime,
                    "factor": name,
                    "n": len(y),
                    "missing": y.isna().sum(),
                    "rank_ic": calc_rank_ic(eligible, y),
                }
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "factor-days.csv", index=False)
    frame.groupby(["regime", "factor"]).agg(
        n=("rank_ic", "count"), rank_ic=("rank_ic", "mean"), missing_pairs=("missing", "sum")
    ).to_csv(output / "factor-summary.csv")


def cta(root, rules, output):
    """Condition native trend votes on a chained VX close index, not on equity session dates."""
    rows = []
    for year, source in [(2024, "vx2024"), (2025, "vx")]:
        quotes = pd.read_csv(
            root / "data" / source / "quotes.csv", parse_dates=["session", "at", "available_at"]
        )
        if quotes.duplicated(["session", "instrument_id"]).any():
            raise ValueError("ambiguous CTA bars")
        quotes = quotes.sort_values(["instrument_id", "at"])
        grp = quotes.groupby("instrument_id")
        quotes["prior"] = grp.close.shift()
        quotes["prior_day"] = grp.session.shift()
        quotes["prior_available"] = grp.available_at.shift()
        for i in (1, 2):
            for k in ("close", "session", "at"):
                quotes[f"{k}{i}"] = grp[k].shift(-i)
        sig = pd.read_csv(
            root / "runs" / f"vx{year}" / "multi-1x/signals.csv", parse_dates=["available"]
        )
        bars = (
            sig.merge(
                quotes,
                left_on=["instrument", "available"],
                right_on=["instrument_id", "available_at"],
                how="left",
                validate="one_to_one",
            )
            .sort_values("session")
            .reset_index(drop=True)
        )
        if (
            bars.session.isna().any()
            or bars.session.duplicated().any()
            or not bars.available.is_monotonic_increasing
        ):
            raise ValueError("unmatched or duplicated CTA sessions")
        if (
            not (bars.prior_available < bars.available).all()
            or not (bars["at"] <= bars.available).all()
        ):
            raise ValueError("noncausal CTA bars")
        calendar = pd.Index(sorted(quotes.session.unique()))
        pos = calendar.get_indexer(bars.session)
        if (pos < 1).any() or not np.array_equal(calendar[pos - 1], bars.prior_day):
            raise ValueError("missing prior session")
        # Each segment uses the selected contract's own previous close across rolls.
        index = pd.Series(
            (bars.close / bars.prior).cumprod().to_numpy(), index=pd.DatetimeIndex(bars.session)
        )
        states = state_history(index, rules, "VX")
        bars["state"] = states.regime.to_numpy()
        bars["year"] = year
        ok = (
            (bars.at1 > bars.available)
            & (bars.at2 > bars.at1)
            & (calendar.get_indexer(bars.session1) == pos + 1)
            & (calendar.get_indexer(bars.session2) == pos + 2)
        )
        bars["forward"] = ((bars.close2 / bars.close1) - 1).where(ok)
        bars["signed_move"] = bars.direction * bars.forward
        rows.append(
            bars[
                [
                    "year",
                    "session",
                    "available",
                    "instrument",
                    "direction",
                    "state",
                    "at1",
                    "at2",
                    "forward",
                    "signed_move",
                ]
            ]
        )
    data = pd.concat(rows, ignore_index=True)
    data.to_csv(output / "cta-days.csv", index=False)
    data.groupby(["year", "state"]).agg(
        n=("signed_move", "count"),
        signals=("direction", "size"),
        mean_signed_move=("signed_move", "mean"),
        mean_abs_move=("forward", lambda v: v.abs().mean()),
    ).to_csv(output / "cta-summary.csv")


def conditional_risk(panel, rules, output):
    from quant_risk_monitor.analytics import historical_var_cvar

    rows = []
    for market in ("hs300", "csi500", "csi1000"):
        close = panel[market]
        state = state_history(close, rules, market)
        sample = pd.DataFrame(
            {"regime": state.regime, "next_return": close.pct_change(fill_method=None).shift(-1)}
        ).iloc[520:2440]
        for label, g in sample.groupby("regime"):
            risk = historical_var_cvar(g.next_return)
            rows.append(
                {
                    "market": market,
                    "state": label,
                    "n": risk.observations,
                    "var95": risk.var,
                    "cvar95": risk.cvar,
                }
            )
    pd.DataFrame(rows).to_csv(output / "risk.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prices", "barra", "cta", "config", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    rules = yaml.safe_load(args.config.read_text(encoding="utf8"))["rules"]
    panel = pd.read_csv(args.prices, index_col="date", parse_dates=True)
    args.out.mkdir(parents=True, exist_ok=False)
    factors(args.barra, state_history(panel.hs300, rules, "hs300"), args.out)
    cta(args.cta, rules, args.out)
    conditional_risk(panel, rules, args.out)


if __name__ == "__main__":
    main()
