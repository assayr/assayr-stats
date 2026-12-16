"""Anytime-valid monitoring of a harm rate across periods: a likelihood-ratio e-process.

Each period is one sampling frame of ``N`` decisions split into strata (for
example by an AI judge's verdict). Its true harm count ``K = sum_s K_s`` is a
fixed number; the only randomness is which decisions humans label. Within
stratum s, ``n_s`` of the ``N_s`` decisions are a simple random sample and
``h_s`` of them are harmful, so ``h_s`` is hypergeometric given ``K_s``.

**Null.** ``H0(m)``: in every period so far, ``K <= floor(m N)``, that is the
harm rate was at most m in every period.

**e-value of one period** (at level m)::

    E(m) = prod_s BetaBinom(h_s; n_s, a_s, b_s)
           / max_{sum_s K_s <= floor(m N)} prod_s Hyp(h_s; N_s, K_s, n_s)

- The numerator is the probability of the labels when ``K_s`` is drawn from a
  beta-binomial with parameters ``(a_s, b_s)``. A simple random sample from a
  beta-binomial population is beta-binomial, so the numerator is closed-form
  and always positive.
- The denominator is the largest likelihood under the null (universal
  inference: Wasserman, Ramdas and Balakrishnan 2020). Under any ``K`` in the
  null, ``E[E(m)] <= sum_h BetaBinom(h) = 1``.
- If the sample was drawn in phases and later phase sizes depend on earlier
  labels (an adaptive two-phase design), the probability of the whole path is
  ``prod_s Hyp(h_s; N_s, K_s, n_s)`` times a factor that does not depend on
  ``K``. The factor cancels, so the same e-value is exact for such designs.
- ``(a_s, b_s)`` must be fixed before the period's labels are seen. Here they
  come from the previous period's labels in the same stratum (``alternative``).
  If they imply a rate at or below the tolerance, the period bets nothing:
  ``E = 1``. So quiet periods do not wear the evidence down, and a single
  period cannot raise the alarm on its own, because its bet was set by the
  period before it.

**Wealth** ``W_t(m) = prod_{i <= t} E_i(m)`` is a test supermartingale under
``H0(m)``. By Ville's inequality ``P(sup_t W_t(m) >= 1 / alpha) <= alpha``
however many periods are looked at.

**Alert** once ``W_t(tolerance) >= 1 / alpha``. It means: at least one period
since monitoring started had a harm rate above the tolerance.

**Lower bound.** ``E(m)`` falls as m grows (the null set grows, and the skip
rule does not depend on m), so ``W_t(m)`` does too. ``L_t`` is the largest
grid point m with ``W_t(m) >= 1 / alpha``, kept as a running maximum over t.
With probability at least ``1 - alpha``, at all times, at least one period so
far had a harm rate above ``L_t``. It is not a bound on the current rate. The
alert fires exactly when ``L_t`` reaches the tolerance (the tolerance is on
the grid).

**Restarts.** After an alert an operator may acknowledge it and start a new
sequence: a new e-process over the frames that follow. Each sequence is valid
on its own, given everything before its start. With the same alpha in every
sequence, k sequences could raise a false alert with probability up to
``k alpha``. ``sequence_alpha`` spends a lifetime alpha across sequences:
sequence k (k = 1, 2, ...) gets ``alpha_k = alpha 6 / (pi^2 k^2)``. These sum to
alpha (``sum 1/k^2 = pi^2 / 6``), so by the union bound the chance of any
false alert over the whole life of a monitor is at most alpha.

**A restarted sequence's first bet.** The period before a new sequence (for
example the frame that raised the alert) may set its first bet
(``previous``). With ``first_bet="full"`` the first period's e-value is the
usual ``E``. If the rate has gone back to normal, that bet loses and the new
sequence starts in debt. With ``first_bet="half_mix"`` the first period uses
``E' = 1/2 E + 1/2``: half the wealth on the bet, half kept aside. Since
``E[E] <= 1`` under the null, ``E[E'] <= 1``, so ``E'`` is an e-value; it
also falls as m grows, so the lower bound still holds. Its loss is at most
``log 2``, and when the rate stays high it keeps most of the gain
(``log E' >= log E - log 2``). The rule must be fixed before the first
period's labels exist. Every later period is unchanged.

See ``docs/simulations/sequential.md`` for false-alarm rates and detection
delays.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass

DEFAULT_PRIOR_CAP = 30.0
DEFAULT_GRID_STEP = 0.0005
_EPS = 1e-9

FIRST_BET_FULL = "full"
FIRST_BET_HALF_MIX = "half_mix"
FIRST_BETS = (FIRST_BET_FULL, FIRST_BET_HALF_MIX)
HALF_MIX_WEIGHT = 0.5


def _lchoose(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _lbeta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def hypergeom_logpmf(k: int, N: int, K: int, n: int) -> float:
    """log P(k harmful in a simple random sample of n from N holding K harmful)."""
    if not (0 <= K <= N and 0 <= n <= N):
        raise ValueError(f"need 0 <= K <= N and 0 <= n <= N, got N={N} K={K} n={n}")
    if k < max(0, n - (N - K)) or k > min(n, K):
        return -math.inf
    return _lchoose(K, k) + _lchoose(N - K, n - k) - _lchoose(N, n)


def betabinom_logpmf(k: int, n: int, a: float, b: float) -> float:
    """log of the beta-binomial pmf with ``n`` trials and Beta(a, b) success rate."""
    if a <= 0 or b <= 0:
        raise ValueError(f"a and b must be positive, got {a}, {b}")
    if not 0 <= k <= n:
        return -math.inf
    return _lchoose(n, k) + _lbeta(k + a, n - k + b) - _lbeta(a, b)


@dataclass(frozen=True)
class PeriodCounts:
    """One period: per stratum, size ``N_s``, labels ``n_s`` and harms ``h_s``.

    A stratum may have no labels (``n_s = 0``); it then carries no evidence.
    """

    sizes: tuple[int, ...]
    ns: tuple[int, ...]
    harms: tuple[int, ...]

    def __post_init__(self) -> None:
        sizes, ns, harms = (
            tuple(int(x) for x in v) for v in (self.sizes, self.ns, self.harms)
        )
        object.__setattr__(self, "sizes", sizes)
        object.__setattr__(self, "ns", ns)
        object.__setattr__(self, "harms", harms)
        if not sizes or not len(sizes) == len(ns) == len(harms):
            raise ValueError(
                "sizes, ns and harms must be non-empty and the same length"
            )
        for big, n, h in zip(sizes, ns, harms, strict=True):
            if not 0 <= n <= big:
                raise ValueError(
                    f"ns must be between 0 and the stratum size, got {n} of {big}"
                )
            if not 0 <= h <= n:
                raise ValueError(f"harms must be between 0 and n_s, got {h} of {n}")
        if sum(sizes) == 0:
            raise ValueError("a period needs at least one decision")

    @property
    def N(self) -> int:
        return sum(self.sizes)

    @property
    def n(self) -> int:
        return sum(self.ns)

    def estimate(self) -> float | None:
        """Stratified point estimate ``sum W_s h_s / n_s``; None if a non-empty stratum
        has no labels."""
        if any(big > 0 and n == 0 for big, n in zip(self.sizes, self.ns, strict=True)):
            return None
        return sum(
            big / self.N * h / n
            for big, n, h in zip(self.sizes, self.ns, self.harms, strict=True)
            if big
        )


def harm_budget(m: float, N: int) -> int:
    """``floor(m N)``, the most harmful decisions a period of N may hold under H0(m)."""
    if not 0.0 <= m <= 1.0:
        raise ValueError(f"m must be in [0, 1], got {m}")
    return min(N, math.floor(m * N + _EPS))


def _delta(N: int, n: int, h: int, K: int) -> float:
    """log Hyp(h; N, K + 1, n) - log Hyp(h; N, K, n); decreasing in K."""
    top = N - K - n + h
    if top <= 0:
        return -math.inf
    return math.log(K + 1) + math.log(top) - math.log(K + 1 - h) - math.log(N - K)


def _k_at(N: int, n: int, h: int, lo: int, hi: int, mu: float) -> int:
    """Largest K in [lo, hi] such that every step up to it gains at least mu."""
    a, b = lo, hi  # answer in [a, b]
    while a < b:
        mid = (a + b + 1) // 2
        if _delta(N, n, h, mid - 1) >= mu:
            a = mid
        else:
            b = mid - 1
    return a


def null_max_loglik(counts: PeriodCounts, m: float) -> float:
    """``max sum_s log Hyp(h_s; N_s, K_s, n_s)`` over ``sum_s K_s <= floor(m N)``.

    Exact. Each term is concave in ``K_s`` (the hypergeometric pmf is
    log-concave in K) and the constraint is one sum, so the optimum takes the
    largest marginal gains first. It is found by bisection on the gain
    threshold, then a greedy fill of the last units. Returns ``-inf`` when even
    the fewest harmful decisions the labels allow exceed the budget.
    """
    budget = harm_budget(m, counts.N)
    strata = [
        (big, n, h, h, big - (n - h))
        for big, n, h in zip(counts.sizes, counts.ns, counts.harms, strict=True)
        if big > 0
    ]
    lows = sum(lo for _, _, _, lo, _ in strata)
    if lows > budget:
        return -math.inf
    # Unconstrained optimum: every step with a positive gain.
    ks = [_k_at(big, n, h, lo, hi, _EPS) for big, n, h, lo, hi in strata]
    if sum(ks) > budget:
        top = max(_delta(big, n, h, lo) for big, n, h, lo, hi in strata if hi > lo)
        a, b = _EPS, top + 1.0  # sum K(a) > budget >= sum K(b)
        for _ in range(200):
            mid = (a + b) / 2
            if sum(_k_at(*s, mid) for s in strata) > budget:
                a = mid
            else:
                b = mid
            if b - a < 1e-13 * max(1.0, b):
                break
        ks = [_k_at(*s, b) for s in strata]
        heap = [
            (-_delta(big, n, h, k), i)
            for i, ((big, n, h, _, hi), k) in enumerate(zip(strata, ks, strict=True))
            if k < hi
        ]
        heapq.heapify(heap)
        left = budget - sum(ks)
        while left > 0 and heap:
            gain, i = heapq.heappop(heap)
            if -gain <= 0:
                break
            ks[i] += 1
            left -= 1
            big, n, h, _, hi = strata[i]
            if ks[i] < hi:
                heapq.heappush(heap, (-_delta(big, n, h, ks[i]), i))
    return sum(
        hypergeom_logpmf(h, big, k, n)
        for (big, n, h, _, _), k in zip(strata, ks, strict=True)
    )


def alternative(
    previous: PeriodCounts | None,
    sizes: Sequence[int],
    *,
    prior_cap: float = DEFAULT_PRIOR_CAP,
) -> tuple[tuple[float, float], ...] | None:
    """Beta parameters per stratum for the next period, from the previous labels.

    Stratum s gets the Jeffreys posterior ``Beta(h_s + 1/2, n_s - h_s + 1/2)``
    scaled down to weigh at most ``prior_cap`` labels:
    ``a = c (h_s + 1/2)``, ``b = c (n_s - h_s + 1/2)`` with
    ``c = min(1, prior_cap / (n_s + 1))``. The mean stays the posterior mean
    ``(h_s + 1/2) / (n_s + 1)``. A stratum with no previous labels gets the
    pooled previous rate with weight 1. None when there is no previous period.
    """
    if previous is None:
        return None
    if len(previous.sizes) != len(sizes):
        raise ValueError("the previous period has a different number of strata")
    if prior_cap <= 0:
        raise ValueError("prior_cap must be positive")
    pooled = (sum(previous.harms) + 0.5) / (previous.n + 1.0)
    out = []
    for n, h in zip(previous.ns, previous.harms, strict=True):
        if n == 0:
            out.append((pooled, 1.0 - pooled))
        else:
            c = min(1.0, prior_cap / (n + 1))
            out.append((c * (h + 0.5), c * (n - h + 0.5)))
    return tuple(out)


def alternative_rate(
    params: Sequence[tuple[float, float]], sizes: Sequence[int]
) -> float:
    """The overall rate the alternative implies: ``sum_s W_s a_s / (a_s + b_s)``."""
    total = sum(sizes)
    return sum(
        big / total * a / (a + b) for (a, b), big in zip(params, sizes, strict=True)
    )


def period_log_evalue(
    counts: PeriodCounts,
    params: Sequence[tuple[float, float]] | None,
    m: float,
) -> float:
    """``log E(m)`` for one period with alternative ``params`` (None: no bet, 0)."""
    if params is None:
        return 0.0
    if len(params) != len(counts.sizes):
        raise ValueError("params must have one (a, b) per stratum")
    num = sum(
        betabinom_logpmf(h, n, a, b)
        for (a, b), n, h, big in zip(
            params, counts.ns, counts.harms, counts.sizes, strict=True
        )
        if big > 0
    )
    den = null_max_loglik(counts, m)
    return math.inf if den == -math.inf else num - den


def half_mix_log_evalue(log_e: float, weight: float = HALF_MIX_WEIGHT) -> float:
    """``log(weight E + (1 - weight))`` for ``log_e = log E``.

    An average of the e-value E and the constant 1, so an e-value whenever E is.
    Never below ``log(1 - weight)`` and never above ``max(log E, 0)``.
    """
    if not 0.0 < weight <= 1.0:
        raise ValueError(f"weight must be in (0, 1], got {weight}")
    if log_e == math.inf:
        return math.inf
    if weight == 1.0:
        return log_e
    a, b = math.log(weight) + log_e, math.log1p(-weight)
    hi = max(a, b)
    return hi + math.log1p(math.exp(min(a, b) - hi))


@dataclass(frozen=True)
class MonitorResult:
    """The e-process over the periods given, at the tolerance.

    ``log_evalues[t]`` and ``log_wealth[t]`` are at m = tolerance (for period 0
    after ``previous`` under ``half_mix``, the mixed e-value); ``bets[t]`` says
    whether period t bet. ``first_bet`` is the rule used for period 0.
    ``lower_bounds[t]`` is the running-max lower bound (None if not computed).
    ``alert_period`` is the first period index where the wealth reached
    ``1 / alpha``.
    """

    tolerance: float
    alpha: float
    prior_cap: float
    grid_step: float
    log_evalues: tuple[float, ...]
    log_wealth: tuple[float, ...]
    bets: tuple[bool, ...]
    lower_bounds: tuple[float, ...] | None
    alert_period: int | None
    first_bet: str = FIRST_BET_FULL

    @property
    def threshold(self) -> float:
        """``log(1 / alpha)``."""
        return math.log(1.0 / self.alpha)

    @property
    def alert(self) -> bool:
        return self.alert_period is not None


def check_settings(
    tolerance: float, alpha: float = 0.05, grid_step: float = DEFAULT_GRID_STEP
) -> None:
    """Raise ValueError unless alpha is in (0, 1) and the tolerance lies on the grid."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be strictly between 0 and 1, got {alpha}")
    if not 0.0 < grid_step <= 0.01:
        raise ValueError(f"grid_step must be in (0, 0.01], got {grid_step}")
    if not 0.0 < tolerance < 1.0:
        raise ValueError(f"tolerance must be strictly between 0 and 1, got {tolerance}")
    k = tolerance / grid_step
    if abs(k - round(k)) > 1e-6:
        raise ValueError(
            f"tolerance {tolerance} must be a multiple of grid_step {grid_step}"
        )


SEQUENCE_SPENDING = "alpha * 6 / (pi^2 k^2)"


def _check_spending(alpha: float, k: int) -> None:
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be strictly between 0 and 1, got {alpha}")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be an integer of at least 1, got {k!r}")


def sequence_alpha(alpha: float, k: int) -> float:
    """The alpha of the k-th sequence (k = 1, 2, ...) of one monitor.

    ``alpha_k = alpha 6 / (pi^2 k^2)``.

    ``alpha`` is the monitor's lifetime alpha. Sequence 1 gets about 0.608
    alpha, sequence 2 about 0.152 alpha and sequence 3 about 0.068 alpha. The
    alert threshold of sequence k is ``log(1 / alpha_k)``, which grows like
    ``2 log k``.
    """
    _check_spending(alpha, k)
    return alpha * 6.0 / (math.pi**2 * k * k)


def sequence_alpha_spent(alpha: float, k: int) -> float:
    """``sum_{j <= k} sequence_alpha(alpha, j)``.

    Below alpha for every k, and tends to alpha as k grows.
    """
    _check_spending(alpha, k)
    return alpha * 6.0 / math.pi**2 * math.fsum(1.0 / (j * j) for j in range(1, k + 1))


def lifetime_false_alert_bound(given: Sequence[float], alpha: float) -> float:
    """Bound on the chance of any false alert over a monitor's whole life.

    ``given`` lists the alpha each of the monitor's sequences so far was run
    at, in order (for example a full alpha for a sequence started before
    spending was in use). Later sequences k > len(given) are assumed to get
    ``sequence_alpha(alpha, k)``. By the union bound the chance is at most
    ``sum(given) + alpha - sequence_alpha_spent(alpha, len(given))``. It equals
    ``alpha`` when every given value followed the schedule at this alpha.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be strictly between 0 and 1, got {alpha}")
    if any(not 0.0 < a < 1.0 for a in given):
        raise ValueError("every given alpha must be strictly between 0 and 1")
    k = len(given)
    rest = alpha - (sequence_alpha_spent(alpha, k) if k else 0.0)
    return math.fsum(given) + rest


def monitor(
    periods: Sequence[PeriodCounts],
    tolerance: float,
    alpha: float = 0.05,
    *,
    previous: PeriodCounts | None = None,
    prior_cap: float = DEFAULT_PRIOR_CAP,
    grid_step: float = DEFAULT_GRID_STEP,
    lower_bounds: bool = True,
    stop_at_alert: bool = False,
    first_bet: str = FIRST_BET_FULL,
) -> MonitorResult:
    """Run the e-process over ``periods`` in order.

    ``previous`` is the period before the first one, if any (for example the
    period that raised an earlier alert); it sets the first period's bet. Each
    period's bet comes from the period before it. ``first_bet`` is the rule for
    that first bet: ``"full"`` uses its e-value E, ``"half_mix"`` uses
    ``1/2 E + 1/2`` (see the module notes). It changes nothing when
    ``previous`` is None, since period 0 then bets nothing. ``stop_at_alert``
    stops computing after the alert (for simulations).
    """
    check_settings(tolerance, alpha, grid_step)
    if first_bet not in FIRST_BETS:
        raise ValueError(f"first_bet must be one of {FIRST_BETS}, got {first_bet!r}")
    mix_first = previous is not None and first_bet == FIRST_BET_HALF_MIX

    def log_evalue(i: int, m: float) -> float:
        e = period_log_evalue(periods[i], plans[i], m)
        if i == 0 and mix_first and plans[0] is not None:
            return half_mix_log_evalue(e)
        return e

    threshold = math.log(1.0 / alpha)
    plans: list[tuple[tuple[float, float], ...] | None] = []
    prev = previous
    for p in periods:
        params = alternative(prev, p.sizes, prior_cap=prior_cap)
        if params is not None and alternative_rate(params, p.sizes) <= tolerance + _EPS:
            params = None
        plans.append(params)
        prev = p

    log_e: list[float] = []
    log_w: list[float] = []
    total = 0.0
    alert_at = None
    for t in range(len(periods)):
        e = log_evalue(t, tolerance)
        total += e
        log_e.append(e)
        log_w.append(total)
        if alert_at is None and total >= threshold:
            alert_at = t
            if stop_at_alert:
                break

    bounds = None
    if lower_bounds:
        cache: dict[tuple[int, int], float] = {}

        def log_wealth_at(t: int, k: int) -> float:
            m = min(1.0, k * grid_step)
            acc = 0.0
            for i in range(t + 1):
                key = (i, k)
                if key not in cache:
                    cache[key] = log_evalue(i, m)
                acc += cache[key]
            return acc

        top = round(1.0 / grid_step)
        bounds = []
        running = 0.0
        for t in range(len(log_w)):
            if log_wealth_at(t, 0) >= threshold:
                lo, hi = 0, top  # largest k with wealth >= threshold lies in [lo, hi]
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if log_wealth_at(t, mid) >= threshold:
                        lo = mid
                    else:
                        hi = mid - 1
                running = max(running, lo * grid_step)
            bounds.append(running)
        bounds = tuple(bounds)

    return MonitorResult(
        tolerance=tolerance,
        alpha=alpha,
        prior_cap=prior_cap,
        grid_step=grid_step,
        log_evalues=tuple(log_e),
        log_wealth=tuple(log_w),
        bets=tuple(p is not None for p in plans[: len(log_e)]),
        lower_bounds=bounds,
        alert_period=alert_at,
        first_bet=first_bet,
    )
