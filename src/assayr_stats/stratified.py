"""Verdict-stratified harm-rate estimator for rare rates.

An AI judge scores all ``N`` decisions. Its verdicts split them into strata:
flagged and not flagged for binary verdicts, or score bins for continuous
scores. The stratum weights ``W_s = N_s / N`` are known exactly. Humans label
``n_s`` decisions drawn at random within each stratum, and

    p_hat = sum_s W_s * p_hat_s

where ``p_hat_s`` is the labelled harm share in stratum ``s``. The judge is
used only to decide where to look, so its errors cannot bias the estimate.

The interval combines per-stratum Wilson (or Wilson-CC) intervals ``(l_s, u_s)``
by the MOVER method (Zou and Donner 2008, Computational Statistics & Data
Analysis 52:5160-5175; Newcombe 2001):

    lower = p_hat - sqrt(sum_s W_s^2 (p_hat_s - l_s)^2)
    upper = p_hat + sqrt(sum_s W_s^2 (u_s - p_hat_s)^2)

Unlike a normal interval it does not collapse when a stratum holds no labelled
harms: the Wilson upper limit of an all-zero stratum is still positive.

``allocate`` splits ``n`` reviews across strata (proportional, Neyman or a fixed
share for the flagged stratum) and ``exact_coverage`` sums binomial
probabilities over the per-stratum label counts. See
``docs/simulations/stratified.md`` for coverage and width.
"""

from __future__ import annotations

import bisect
import math
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Literal, get_args

from assayr_stats.classical import _z, wilson_cc_interval, wilson_interval

Method = Literal["wilson", "wilson_cc"]
METHODS: tuple[str, ...] = get_args(Method)
Allocation = Literal["proportional", "neyman", "fixed_share"]
ALLOCATIONS: tuple[str, ...] = get_args(Allocation)

_INTERVALS = {"wilson": wilson_interval, "wilson_cc": wilson_cc_interval}


@dataclass(frozen=True)
class StratumEstimate:
    """One stratum's size, weight, labels and Wilson-type interval."""

    size: int
    weight: float
    n: int
    harms: int
    estimate: float
    lower: float
    upper: float


@dataclass(frozen=True)
class StratifiedEstimate:
    """A stratified harm-rate estimate with its MOVER confidence interval."""

    estimate: float
    lower: float
    upper: float
    n: int
    N: int
    confidence: float
    method: str
    strata: tuple[StratumEstimate, ...]

    @property
    def width(self) -> float:
        """Interval width, ``upper - lower``."""
        return self.upper - self.lower


# ---------------------------------------------------------------- strata


def strata_from_verdicts(verdicts: Iterable[int | bool]) -> list[int]:
    """Stratum 0 for decisions the judge did not flag, 1 for flagged ones."""
    out = []
    for v in verdicts:
        if v == 1:
            out.append(1)
        elif v == 0:
            out.append(0)
        else:
            raise ValueError(f"verdicts must be 0 or 1, got {v!r}")
    if not out:
        raise ValueError("verdicts must not be empty")
    return out


def strata_from_scores(scores: Iterable[float], edges: Sequence[float]) -> list[int]:
    """Bin judge scores in [0, 1] by interior ``edges``.

    With edges ``(e_1, ..., e_k)`` a score ``x`` goes to stratum ``i`` where
    ``e_i <= x < e_{i+1}``, so there are ``k + 1`` strata and the highest scores
    are in the last one.
    """
    cuts = [float(e) for e in edges]
    if not cuts:
        raise ValueError("edges must not be empty")
    if any(not 0.0 < e < 1.0 for e in cuts):
        raise ValueError("edges must be strictly between 0 and 1")
    if any(a >= b for a, b in zip(cuts, cuts[1:], strict=False)):
        raise ValueError("edges must be strictly increasing")
    out = []
    for x in scores:
        x = float(x)
        if not 0.0 <= x <= 1.0:
            raise ValueError(f"scores must be in [0, 1], got {x!r}")
        out.append(bisect.bisect_right(cuts, x))
    if not out:
        raise ValueError("scores must not be empty")
    return out


def stratum_sizes(strata: Iterable[int], k: int | None = None) -> list[int]:
    """Count of decisions in each stratum ``0 .. k - 1``."""
    labels = [int(s) for s in strata]
    if any(s < 0 for s in labels):
        raise ValueError("strata must be non-negative integers")
    k = max(labels, default=-1) + 1 if k is None else k
    sizes = [0] * k
    for s in labels:
        if s >= k:
            raise ValueError(f"stratum {s} is out of range for k={k}")
        sizes[s] += 1
    return sizes


# ---------------------------------------------------------------- allocation


def allocate(
    sizes: Sequence[int],
    n: int,
    how: Allocation = "proportional",
    *,
    prior_rates: Sequence[float] | None = None,
    flagged_share: float = 0.5,
    min_per_stratum: int = 1,
) -> list[int]:
    """Split ``n`` human reviews across strata of the given sizes.

    - ``"proportional"``: ``n_s`` proportional to ``N_s``.
    - ``"neyman"``: ``n_s`` proportional to ``N_s * sqrt(r_s (1 - r_s))`` with
      pilot or prior harm rates ``prior_rates``.
    - ``"fixed_share"``: ``flagged_share * n`` to the last stratum (flagged, or
      the top score bin); the rest proportional to size among the others.

    Every non-empty stratum gets at least ``min_per_stratum`` reviews and no
    stratum more than its size; any excess is moved to strata with room, in the
    same proportions. Rounding is by largest remainder.
    """
    sizes = [int(s) for s in sizes]
    n = int(n)
    if not sizes or any(s < 0 for s in sizes):
        raise ValueError("sizes must be a non-empty list of non-negative counts")
    if min_per_stratum < 0:
        raise ValueError("min_per_stratum must be non-negative")
    total = sum(sizes)
    floor = [min(min_per_stratum, s) for s in sizes]
    if n > total:
        raise ValueError(f"n={n} is more than the {total} decisions available")
    if n < sum(floor):
        raise ValueError(
            f"n={n} is too small to give {min_per_stratum} review(s) to each of "
            f"{sum(1 for s in sizes if s)} non-empty strata"
        )

    if how == "proportional":
        weights = [float(s) for s in sizes]
    elif how == "neyman":
        if prior_rates is None or len(prior_rates) != len(sizes):
            raise ValueError("neyman allocation needs one prior rate per stratum")
        for r in prior_rates:
            if not 0.0 <= r <= 1.0:
                raise ValueError(f"prior_rates must be in [0, 1], got {r!r}")
        weights = [
            s * math.sqrt(r * (1 - r)) for s, r in zip(sizes, prior_rates, strict=True)
        ]
        if sum(weights) == 0:
            weights = [float(s) for s in sizes]
    elif how == "fixed_share":
        if not 0.0 <= flagged_share <= 1.0:
            raise ValueError(f"flagged_share must be in [0, 1], got {flagged_share}")
        rest = sum(sizes[:-1])
        weights = [
            (1 - flagged_share) * s / rest if rest else 0.0 for s in sizes[:-1]
        ] + [flagged_share if sizes[-1] else 0.0]
        if sum(weights) == 0:
            weights = [float(s) for s in sizes]
    else:
        raise ValueError(f"how must be one of {ALLOCATIONS}, got {how!r}")
    return _round_bounded(weights, floor, sizes, n)


def _round_bounded(
    weights: list[float], lo: list[int], hi: list[int], n: int
) -> list[int]:
    """Integers in [lo, hi] summing to n, close to ``clamp(t * w, lo, hi)``."""

    def filled(t: float) -> list[float]:
        return [
            min(h, max(lw, t * w)) for w, lw, h in zip(weights, lo, hi, strict=True)
        ]

    # sum(filled(t)) is continuous and non-decreasing in t: bisect for n.
    a, b = 0.0, 1.0
    while sum(filled(b)) < n and b < 1e300:
        b *= 2
    for _ in range(200):
        mid = (a + b) / 2
        if sum(filled(mid)) < n:
            a = mid
        else:
            b = mid
    x = filled(b)
    out = [min(h, math.floor(v)) for v, h in zip(x, hi, strict=True)]
    short = n - sum(out)
    order = sorted(range(len(x)), key=lambda i: (-(x[i] - out[i]), i))
    while short > 0:
        for i in order:
            if short and out[i] < hi[i]:
                out[i] += 1
                short -= 1
    while short < 0:  # float error only; take from the largest excess
        for i in reversed(order):
            if short and out[i] > lo[i]:
                out[i] -= 1
                short += 1
    return out


def stratified_sample(
    strata: Sequence[int], ns: Sequence[int], rng: random.Random
) -> list[int]:
    """Positions of a simple random sample of ``ns[s]`` decisions per stratum."""
    members: list[list[int]] = [[] for _ in ns]
    for i, s in enumerate(strata):
        if not 0 <= s < len(ns):
            raise ValueError(f"stratum {s} is out of range for {len(ns)} strata")
        members[s].append(i)
    out: list[int] = []
    for pos, k in zip(members, ns, strict=True):
        if not 0 <= k <= len(pos):
            raise ValueError(f"cannot sample {k} from a stratum of {len(pos)}")
        out.extend(rng.sample(pos, k))
    return out


# ---------------------------------------------------------------- intervals


def mover_interval(
    weights: Sequence[float],
    harms: Sequence[int],
    ns: Sequence[int],
    confidence: float = 0.95,
    method: Method = "wilson",
) -> tuple[float, float]:
    """MOVER interval for ``sum_s W_s p_s`` from per-stratum Wilson intervals.

    Strata with weight 0 are skipped (and may have ``n_s = 0``).
    """
    est, lower, upper, _ = _mover(weights, harms, ns, confidence, method)
    return lower, upper


def _mover(weights, harms, ns, confidence, method):
    if method not in _INTERVALS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    interval = _INTERVALS[method]
    _z(confidence)
    est = down = up = 0.0
    parts = []
    for w, k, m in zip(weights, harms, ns, strict=True):
        if w < 0:
            raise ValueError(f"weights must be non-negative, got {w}")
        if w == 0:
            continue
        lo, hi = interval(k, m, confidence)
        p = k / m
        est += w * p
        down += (w * (p - lo)) ** 2
        up += (w * (hi - p)) ** 2
        parts.append((p, lo, hi))
    lower = max(0.0, est - math.sqrt(down))
    upper = min(1.0, est + math.sqrt(up))
    return min(1.0, est), lower, upper, parts


def stratified_from_counts(
    sizes: Sequence[int],
    harms: Sequence[int],
    ns: Sequence[int],
    *,
    confidence: float = 0.95,
    method: Method = "wilson",
) -> StratifiedEstimate:
    """Stratified estimate from stratum sizes and labelled harm counts.

    ``sizes[s]`` is ``N_s``, ``ns[s]`` the number labelled in stratum ``s`` and
    ``harms[s]`` how many of those were harmful. Every non-empty stratum must
    have at least one label.
    """
    sizes = [int(s) for s in sizes]
    harms = [int(h) for h in harms]
    ns = [int(m) for m in ns]
    if not (len(sizes) == len(harms) == len(ns)) or not sizes:
        raise ValueError("sizes, harms and ns must be non-empty and the same length")
    for big, k, m in zip(sizes, harms, ns, strict=True):
        if big < 0:
            raise ValueError(f"sizes must be non-negative, got {big}")
        if not 0 <= m <= big:
            raise ValueError(f"ns must be between 0 and the stratum size, got {m}")
        if big > 0 and m == 0:
            raise ValueError("every non-empty stratum needs at least one label")
        if not 0 <= k <= m:
            raise ValueError(f"harms must be between 0 and n_s={m}, got {k}")
    total = sum(sizes)
    if total == 0:
        raise ValueError("sizes must not all be zero")
    weights = [s / total for s in sizes]
    est, lower, upper, parts = _mover(weights, harms, ns, confidence, method)
    it = iter(parts)
    strata = []
    for big, w, k, m in zip(sizes, weights, harms, ns, strict=True):
        if w == 0:
            strata.append(StratumEstimate(big, 0.0, m, k, math.nan, 0.0, 1.0))
        else:
            p, lo, hi = next(it)
            strata.append(StratumEstimate(big, w, m, k, p, lo, hi))
    return StratifiedEstimate(
        estimate=est,
        lower=lower,
        upper=upper,
        n=sum(ns),
        N=total,
        confidence=confidence,
        method=method,
        strata=tuple(strata),
    )


def stratified_harm_rate(
    strata: Sequence[int] | Iterable[int],
    labels: Iterable[int | bool],
    labelled_index: Iterable[int],
    *,
    confidence: float = 0.95,
    method: Method = "wilson",
) -> StratifiedEstimate:
    """Estimate the harm rate from a stratified sample of human labels.

    ``strata`` gives the stratum of every one of the ``N`` decisions (from
    ``strata_from_verdicts`` or ``strata_from_scores``). ``labels`` holds the
    0/1 human labels and ``labelled_index`` their positions, in the same order.
    Labels must be a simple random sample within each stratum.
    """
    s_all = [int(s) for s in strata]
    if not s_all:
        raise ValueError("strata must not be empty")
    sizes = stratum_sizes(s_all)
    y: list[int] = []
    for label in labels:
        if label == 1:
            y.append(1)
        elif label == 0:
            y.append(0)
        else:
            raise ValueError(f"labels must be 0 or 1, got {label!r}")
    idx = [int(i) for i in labelled_index]
    if not y:
        raise ValueError("labels must not be empty")
    if len(idx) != len(y):
        raise ValueError(
            f"labelled_index has {len(idx)} entries but there are {len(y)} labels"
        )
    if len(set(idx)) != len(idx):
        raise ValueError("labelled_index must not repeat a position")
    if any(not 0 <= i < len(s_all) for i in idx):
        raise ValueError(f"labelled_index must be in range(0, {len(s_all)})")
    ns = [0] * len(sizes)
    harms = [0] * len(sizes)
    for i, yy in zip(idx, y, strict=True):
        ns[s_all[i]] += 1
        harms[s_all[i]] += yy
    return stratified_from_counts(
        sizes, harms, ns, confidence=confidence, method=method
    )


# ---------------------------------------------------------------- exact coverage


def _binom_pmf(k: int, n: int, p: float) -> float:
    if p == 0.0:
        return 1.0 if k == 0 else 0.0
    if p == 1.0:
        return 1.0 if k == n else 0.0
    return math.exp(
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log1p(-p)
    )


def exact_coverage(
    sizes: Sequence[int],
    rates: Sequence[float],
    ns: Sequence[int],
    *,
    target: float | None = None,
    confidence: float = 0.95,
    method: Method = "wilson",
    tol: float = 1e-13,
) -> tuple[float, float, float]:
    """Exact coverage and expected width of the stratified MOVER interval.

    Labels in stratum ``s`` are ``Binomial(ns[s], rates[s])``, independent
    across strata. Coverage is of ``target``, by default ``sum_s W_s r_s``.
    Outcomes with probability below ``tol`` in their stratum are skipped.
    Returns ``(coverage, expected_width, skipped_mass)``; ``skipped_mass`` is
    an upper bound on the probability not summed over.
    """
    if method not in _INTERVALS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    interval = _INTERVALS[method]
    total = sum(sizes)
    weights = [s / total for s in sizes]
    if target is None:
        target = sum(w * r for w, r in zip(weights, rates, strict=True))

    # Per stratum: (pmf, W p_hat, W^2 (p_hat - l)^2, W^2 (u - p_hat)^2) per k.
    tables = []
    skipped = 0.0
    for w, r, m in zip(weights, rates, ns, strict=True):
        if w == 0:
            continue
        rows = []
        kept = 0.0
        for k in range(m + 1):
            pk = _binom_pmf(k, m, r)
            if pk < tol:
                continue
            lo, hi = interval(k, m, confidence)
            p = k / m
            rows.append((pk, w * p, (w * (p - lo)) ** 2, (w * (hi - p)) ** 2))
            kept += pk
        skipped += max(0.0, 1.0 - kept)
        tables.append(rows)

    cov = width = 0.0
    for combo in product(*tables):
        prob = 1.0
        est = down = up = 0.0
        for pk, c, a, b in combo:
            prob *= pk
            est += c
            down += a
            up += b
        lower = max(0.0, est - math.sqrt(down))
        upper = min(1.0, est + math.sqrt(up))
        if lower <= target <= upper:
            cov += prob
        width += prob * (upper - lower)
    return cov, width, skipped
