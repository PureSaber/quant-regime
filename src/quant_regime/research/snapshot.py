"""Rebuild both historical panels from sources. Requires matching sibling repositories."""

import json
from pathlib import Path

from quant_data_kit.stress_inputs.tapes import tapes

from ..protocol import protocols
from . import checks, evidence, paths, probes, run, study, validate, viewer


def replay(root, raw, out):
    if not __debug__:
        raise RuntimeError("research replay needs validation assertions enabled")
    root, raw, out = map(Path, (root, raw, out))
    out.mkdir(parents=True, exist_ok=False)
    markets = out / "markets"
    evolution = out / "evolution"
    cache = out / "contracts"
    manifest = {}
    study.main(markets, root, raw, cache)
    evidence.test(markets)
    paths.analyze(markets)
    validate.validate(markets)

    def inputs():
        return tapes(markets, root, raw, cache, manifest)

    run.main(evolution, inputs, markets / "cases.csv", manifest)
    checks.checks(evolution, inputs)
    probes.probes(evolution)
    viewer.render(evolution)
    (out / "protocols.json").write_text(json.dumps(protocols(), indent=2))
    print("Replayed cross-market signals and event paths", out)
