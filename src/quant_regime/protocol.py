"""Named event protocols. The gap excludes the NEXT n observations after a hit."""

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class EventRule:
    key: str
    threshold: float
    gap: int
    scale: str
    direction: str


LEGACY = EventRule("absolute-v1", 0.03, 20, "raw", "both")
STANDARD = EventRule("shock-v1", 1.5, 5, "prior20", "down")
SEVERE = EventRule("severe-v1", 2.0, 5, "prior20", "down")
SIGMA = STANDARD.threshold


def protocols():
    return [asdict(x) for x in (LEGACY, STANDARD, SEVERE)]


def select_events(mask, n=STANDARD.gap):
    if not isinstance(n, int) or n < 0:
        raise ValueError("gap must be a nonnegative integer")
    ans = np.zeros(len(mask), bool)
    prev = -n - 1
    for i in np.flatnonzero(mask):
        if i > prev + n:
            ans[i] = True
            prev = i
    return ans
