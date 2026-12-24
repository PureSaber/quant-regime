"""Run the frozen cross-repository experiment in a new directory."""

from argparse import ArgumentParser
from pathlib import Path


def main():
    p = ArgumentParser(description=__doc__)
    for option in ("root", "raw", "barra", "out"):
        p.add_argument("--" + option, type=Path, required=True)
    a = p.parse_args()
    from . import conditions, stress
    from .prewarning import research
    from .snapshot import replay

    replay(a.root, a.raw, a.out)
    research(a.root, a.raw, a.barra, a.out, a.out / "warnings")
    conditions.run(a.root, a.out, a.out / "conditions")
    stress.run(a.root, a.out, a.out / "stress")


if __name__ == "__main__":
    main()
