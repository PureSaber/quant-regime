"""Render the offline event explorer, embedding only numeric and categorical research data."""

from pathlib import Path

import pandas as pd


def render(out):
    p = pd.read_csv(out / "paths.csv", keep_default_na=False)
    for key in ("thin", "unwind", "volume_jump"):
        p[key] = p[key].map({"True": True, "False": False, "": False})
        assert p[key].notna().all()
    d = pd.read_csv(out / "predictions.csv")
    for k in range(3):
        part = d[d.k == k][["market", "asset", "start", "up_full", "adverse_full"]].rename(
            columns={"up_full": f"u{k}", "adverse_full": f"r{k}"}
        )
        p = p.merge(part, on=["market", "asset", "start"], validate="one_to_one")
    assert len(p) == 808
    template = (Path(__file__).parent / "layout.html").read_text(encoding="utf-8-sig")
    (out / "index.html").write_text(
        template.replace(
            "/*RECORDS*/",
            p.sort_values(["start", "asset"]).to_json(orient="records", double_precision=7),
        ),
        encoding="utf8",
    )
