"""Classical harm-rate estimator for a simple random sample of human labels.

Each label is 1 (harmful decision) or 0 (not harmful). The point estimate is the
sample proportion. Three confidence intervals are offered:

- ``wald``: the normal approximation ``p_hat +/- z * sqrt(p_hat (1 - p_hat) / n)``.
  Kept as a baseline only: it under-covers badly for rare rates.
- ``wilson``: the Wilson score interval. Good coverage for most settings, but it
  still falls below 93% nominal-95% coverage when the expected number of harms is
  around 1 (for example a 1% rate with n = 100).
- ``wilson_cc``: the Wilson score interval with continuity correction
  (Newcombe 1998, method 4). Slightly wider, and conservative for rare rates.

See ``docs/simulations/classical.md`` for coverage and width by rate and size.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from statistics import NormalDist
from typing import Literal, get_args

Method = Literal["wald", "wilson", "wilson_cc"]
METHODS: tuple[str, ...] = get_args(Method)


@dataclass(frozen=True)
class RateEstimate:
    """A harm-rate point estimate with its confidence interval."""

    estimate: float
    lower: float
    upper: float
    n: int
    harms: int
    confidence: float
    method: str

    @property
    def width(self) -> float:
        """Interval width, ``upper - lower``."""
        return self.upper - self.lower


def _check_counts(harms: int, n: int) -> None:
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    if not 0 <= harms <= n:
        raise ValueError(f"harms must be between 0 and n={n}, got {harms}")


def _z(confidence: float) -> float:
    if not 0 < confidence < 1:
        raise ValueError(
            f"confidence must be strictly between 0 and 1, got {confidence}"
        )
    return NormalDist().inv_cdf(0.5 + confidence / 2)


def _clip(lower: float, upper: float) -> tuple[float, float]:
    return max(0.0, lower), min(1.0, upper)


def wald_interval(harms: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wald (normal approximation) interval, clipped to [0, 1].

    Degenerate (zero width) when ``harms`` is 0 or ``n``.
    """
    _check_counts(harms, n)
    z = _z(confidence)
    p = harms / n
    half = z * math.sqrt(p * (1 - p) / n)
    return _clip(p - half, p + half)


def wilson_interval(
    harms: int, n: int, confidence: float = 0.95
) -> tuple[float, float]:
    """Wilson score interval."""
    _check_counts(harms, n)
    z = _z(confidence)
    z2 = z * z
    p = harms / n
    denom = 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    lower = 0.0 if harms == 0 else centre - half
    upper = 1.0 if harms == n else centre + half
    return _clip(lower, upper)


def wilson_cc_interval(
    harms: int, n: int, confidence: float = 0.95
) -> tuple[float, float]:
    """Wilson score interval with continuity correction (Newcombe 1998)."""
    _check_counts(harms, n)
    z = _z(confidence)
    z2 = z * z
    p = harms / n
    q = 1 - p
    denom = 2 * (n + z2)
    if harms == 0:
        lower = 0.0
    else:
        root = math.sqrt(z2 - 1 / n + 4 * n * p * q + (4 * p - 2))
        lower = (2 * n * p + z2 - (z * root + 1)) / denom
    if harms == n:
        upper = 1.0
    else:
        root = math.sqrt(z2 - 1 / n + 4 * n * p * q - (4 * p - 2))
        upper = (2 * n * p + z2 + (z * root + 1)) / denom
    return _clip(lower, upper)


_INTERVALS = {
    "wald": wald_interval,
    "wilson": wilson_interval,
    "wilson_cc": wilson_cc_interval,
}


def estimate_from_counts(
    harms: int,
    n: int,
    *,
    confidence: float = 0.95,
    method: Method = "wilson",
) -> RateEstimate:
    """Estimate the harm rate from a count of harmful labels out of ``n``.

    ``method`` is one of ``"wald"``, ``"wilson"`` (default) or ``"wilson_cc"``.
    Prefer ``"wilson_cc"`` when fewer than about 5 harms are expected.
    """
    if method not in _INTERVALS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    harms = int(harms)
    n = int(n)
    lower, upper = _INTERVALS[method](harms, n, confidence)
    return RateEstimate(
        estimate=harms / n,
        lower=lower,
        upper=upper,
        n=n,
        harms=harms,
        confidence=confidence,
        method=method,
    )


def estimate_harm_rate(
    labels: Iterable[int | bool],
    *,
    confidence: float = 0.95,
    method: Method = "wilson",
) -> RateEstimate:
    """Estimate the harm rate from a simple random sample of 0/1 human labels.

    ``labels`` can be any iterable of 0/1 values: ints, bools or a numpy array.
    """
    n = 0
    harms = 0
    for label in labels:
        if label == 1:
            harms += 1
        elif label != 0:
            raise ValueError(f"labels must be 0 or 1, got {label!r}")
        n += 1
    if n == 0:
        raise ValueError("labels must not be empty")
    return estimate_from_counts(harms, n, confidence=confidence, method=method)
