"""Prediction-powered inference (PPI) for a harm rate.

An AI judge scores all ``N`` decisions. Humans label a simple random sample of
``n`` of them. The judge's predictions on the ``m = N - n`` unlabelled decisions
give a precise but possibly biased estimate; the labelled sample measures and
removes that bias (the "rectifier"):

    theta = lam * mean(f_unlabelled) + mean(y - lam * f_labelled)

- ``lam = 1`` is PPI (Angelopoulos, Bates, Fannjiang, Jordan and Zrnic 2023,
  Science 382:669-674).
- ``lam = None`` (default) is power-tuned PPI++ (Angelopoulos, Duchi and Zrnic
  2023, arXiv:2311.01453). ``lam`` is estimated to minimise the variance and
  clipped to [0, 1]. At ``lam = 0`` the estimator is the classical sample
  proportion with a Wald interval, so a useless judge costs (almost) nothing.

The interval is the normal (CLT) interval ``theta +/- z * se`` with

    se^2 = lam^2 * Var(f_unlabelled) / m + Var(y - lam * f_labelled) / n

The numbers match ``ppi_py.ppi_mean_ci`` and ``ppi_py.ppi_mean_pointestimate``
on the same data, before the clipping to [0, 1] that this module adds.

Like the Wald interval it is built on, it under-covers when very few harms are
expected in the labelled sample. See ``docs/simulations/ppi.md`` for coverage
and width against the Wilson interval.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from assayr_stats.classical import _z


@dataclass(frozen=True)
class PPISums:
    """Sufficient statistics for the PPI mean estimator.

    ``y`` are 0/1 human labels and ``f`` the judge's predictions on the ``n``
    labelled decisions; ``u`` are the judge's predictions on the ``m``
    unlabelled decisions.
    """

    n: int
    sum_y: float
    sum_f: float
    sum_ff: float
    sum_yf: float
    m: int
    sum_u: float
    sum_uu: float


@dataclass(frozen=True)
class PPIEstimate:
    """A PPI harm-rate estimate with its confidence interval."""

    estimate: float
    lower: float
    upper: float
    n: int
    N: int
    effective_n: float
    lam: float
    confidence: float
    method: str

    @property
    def width(self) -> float:
        """Interval width, ``upper - lower``."""
        return self.upper - self.lower


def tuned_lambda(s: PPISums) -> float:
    """PPI++ power-tuning parameter, clipped to [0, 1].

    ``Cov(y, f) / ((1 + n/m) * Var(f))``, where the covariance is over the
    labelled sample (divisor n) and the variance is over all ``n + m`` judge
    predictions (divisor ``n + m - 1``), as in ``ppi_py``. Returns 0 when the
    judge's predictions are all equal.
    """
    n, m = s.n, s.m
    cov = s.sum_yf / n - (s.sum_y / n) * (s.sum_f / n)
    total = n + m
    mean_all = (s.sum_f + s.sum_u) / total
    var_all = (s.sum_ff + s.sum_uu - total * mean_all * mean_all) / (total - 1)
    if var_all <= 0:
        return 0.0
    lam = cov / ((1 + n / m) * var_all)
    return min(1.0, max(0.0, lam))


def ppi_from_sums(
    s: PPISums, *, confidence: float = 0.95, lam: float | None = None
) -> PPIEstimate:
    """PPI or PPI++ estimate from sufficient statistics.

    ``lam=None`` tunes ``lam`` (PPI++); ``lam=1.0`` is plain PPI.
    """
    _check_sums(s)
    z = _z(confidence)
    if lam is None:
        method = "ppi++"
        lam = tuned_lambda(s)
    else:
        lam = float(lam)
        if not 0.0 <= lam <= 1.0:
            raise ValueError(f"lam must be between 0 and 1, got {lam}")
        method = "ppi"
    n, m = s.n, s.m

    mean_y = s.sum_y / n
    mean_f = s.sum_f / n
    mean_u = s.sum_u / m
    theta = lam * mean_u + (mean_y - lam * mean_f)

    var_u = max(0.0, s.sum_uu / m - mean_u * mean_u)
    # Var(y - lam f) with divisor n; y is 0/1 so sum(y^2) = sum(y).
    mean_r = mean_y - lam * mean_f
    var_r = (s.sum_y - 2 * lam * s.sum_yf + lam * lam * s.sum_ff) / n - mean_r**2
    var_r = max(0.0, var_r)
    se = math.sqrt(lam * lam * var_u / m + var_r / n)

    var_y = mean_y * (1 - mean_y)
    if var_y == 0:
        effective_n = float(n)
    elif se == 0:
        effective_n = math.inf
    else:
        effective_n = var_y / (se * se)

    lower, upper = _unit(theta - z * se), _unit(theta + z * se)
    return PPIEstimate(
        estimate=_unit(theta),
        lower=lower,
        upper=upper,
        n=n,
        N=n + m,
        effective_n=effective_n,
        lam=lam,
        confidence=confidence,
        method=method,
    )


def ppi_sums(
    judge: Sequence[float] | Iterable[float],
    labels: Iterable[int | bool],
    labelled_index: Iterable[int],
) -> PPISums:
    """Sufficient statistics from judge predictions, labels and sample positions."""
    f_all = [float(x) for x in judge]
    big_n = len(f_all)
    if big_n == 0:
        raise ValueError("judge must not be empty")
    for x in f_all:
        if not 0.0 <= x <= 1.0:
            raise ValueError(f"judge predictions must be in [0, 1], got {x!r}")

    y: list[int] = []
    for label in labels:
        if label == 1:
            y.append(1)
        elif label == 0:
            y.append(0)
        else:
            raise ValueError(f"labels must be 0 or 1, got {label!r}")
    idx = [int(i) for i in labelled_index]
    n = len(y)
    if n == 0:
        raise ValueError("labels must not be empty")
    if len(idx) != n:
        raise ValueError(
            f"labelled_index has {len(idx)} entries but there are {n} labels"
        )
    if len(set(idx)) != n:
        raise ValueError("labelled_index must not repeat a position")
    if any(not 0 <= i < big_n for i in idx):
        raise ValueError(f"labelled_index must be in range(0, {big_n})")
    if n >= big_n:
        raise ValueError("at least one decision must be unlabelled")

    labelled = set(idx)
    f = [f_all[i] for i in idx]
    u = [x for i, x in enumerate(f_all) if i not in labelled]
    return PPISums(
        n=n,
        sum_y=float(sum(y)),
        sum_f=math.fsum(f),
        sum_ff=math.fsum(x * x for x in f),
        sum_yf=math.fsum(x for x, yy in zip(f, y, strict=True) if yy),
        m=len(u),
        sum_u=math.fsum(u),
        sum_uu=math.fsum(x * x for x in u),
    )


def ppi_harm_rate(
    judge: Sequence[float] | Iterable[float],
    labels: Iterable[int | bool],
    labelled_index: Iterable[int],
    *,
    confidence: float = 0.95,
    lam: float | None = None,
) -> PPIEstimate:
    """Estimate the harm rate with PPI++ (default) or PPI (``lam=1.0``).

    ``judge`` holds the judge's prediction for every one of the ``N``
    decisions: 0/1 verdicts or scores in [0, 1]. ``labels`` holds the 0/1 human
    labels for a simple random sample of ``n`` decisions, and
    ``labelled_index`` their positions in ``judge``, in the same order.
    """
    sums = ppi_sums(judge, labels, labelled_index)
    return ppi_from_sums(sums, confidence=confidence, lam=lam)


def _unit(x: float) -> float:
    """Clip to [0, 1]. Each end is clipped on its own, so an interval that lies
    wholly outside [0, 1] collapses onto the nearer edge."""
    return min(1.0, max(0.0, x))


def _check_sums(s: PPISums) -> None:
    if s.n < 1:
        raise ValueError(f"n must be at least 1, got {s.n}")
    if s.m < 1:
        raise ValueError(f"m (unlabelled count) must be at least 1, got {s.m}")
    if not 0 <= s.sum_y <= s.n:
        raise ValueError(f"sum_y must be between 0 and n={s.n}, got {s.sum_y}")
