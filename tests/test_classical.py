"""Tests for the classical harm-rate estimator.

All data here is synthetic Bernoulli data drawn with numpy.
"""

import math

import numpy as np
import pytest

from assayr_stats.classical import (
    METHODS,
    RateEstimate,
    estimate_from_counts,
    estimate_harm_rate,
    wald_interval,
    wilson_cc_interval,
    wilson_interval,
)

INTERVALS = {
    "wald": wald_interval,
    "wilson": wilson_interval,
    "wilson_cc": wilson_cc_interval,
}

# ---------------------------------------------------------------- known values


def test_wald_known_value() -> None:
    lower, upper = wald_interval(10, 100)
    half = 1.959963984540054 * math.sqrt(0.1 * 0.9 / 100)
    assert lower == pytest.approx(0.1 - half)
    assert upper == pytest.approx(0.1 + half)


@pytest.mark.parametrize(
    ("harms", "n", "expected"),
    [
        # Newcombe (1998), Statistics in Medicine 17:857-872, Table I.
        (81, 263, (0.2553, 0.3662)),
        (15, 148, (0.0624, 0.1605)),
        (0, 20, (0.0, 0.1611)),
    ],
)
def test_wilson_matches_newcombe(harms, n, expected) -> None:
    assert wilson_interval(harms, n) == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize(
    ("harms", "n", "expected"),
    [
        (81, 263, (0.2535, 0.3682)),
        (15, 148, (0.0598, 0.1644)),
        (0, 20, (0.0, 0.2005)),
    ],
)
def test_wilson_cc_matches_newcombe(harms, n, expected) -> None:
    assert wilson_cc_interval(harms, n) == pytest.approx(expected, abs=1e-4)


# ---------------------------------------------------------------- edge cases


def test_wald_is_degenerate_at_zero_and_n() -> None:
    assert wald_interval(0, 50) == (0.0, 0.0)
    assert wald_interval(50, 50) == (1.0, 1.0)


@pytest.mark.parametrize("interval", [wilson_interval, wilson_cc_interval])
def test_score_intervals_at_boundaries(interval) -> None:
    lower, upper = interval(0, 50)
    assert lower == 0.0
    assert upper > 0.0
    lower, upper = interval(50, 50)
    assert upper == 1.0
    assert lower < 1.0


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n", [1, 2, 7, 100])
def test_intervals_inside_unit_range_and_contain_estimate(method, n) -> None:
    for harms in range(n + 1):
        lower, upper = INTERVALS[method](harms, n)
        assert 0.0 <= lower <= harms / n <= upper <= 1.0


@pytest.mark.parametrize("method", METHODS)
def test_higher_confidence_gives_wider_interval(method) -> None:
    widths = [
        estimate_from_counts(7, 120, confidence=c, method=method).width
        for c in (0.80, 0.90, 0.95, 0.99)
    ]
    assert widths == sorted(widths)
    assert len(set(widths)) == len(widths)


def test_wilson_cc_is_wider_than_wilson() -> None:
    for harms in (0, 1, 5, 50):
        wl, wu = wilson_interval(harms, 100)
        cl, cu = wilson_cc_interval(harms, 100)
        assert cl <= wl
        assert cu >= wu


# ---------------------------------------------------------------- estimators


@pytest.mark.parametrize("method", METHODS)
def test_estimate_from_counts(method) -> None:
    result = estimate_from_counts(12, 300, confidence=0.9, method=method)
    assert isinstance(result, RateEstimate)
    assert result.estimate == pytest.approx(0.04)
    assert (result.lower, result.upper) == INTERVALS[method](12, 300, 0.9)
    assert result.n == 300
    assert result.harms == 12
    assert result.confidence == 0.9
    assert result.method == method
    assert result.width == pytest.approx(result.upper - result.lower)


def test_default_method_is_wilson() -> None:
    assert estimate_from_counts(3, 40).method == "wilson"
    assert estimate_harm_rate([0, 1, 0]).method == "wilson"


def test_estimate_harm_rate_accepts_lists_bools_and_arrays() -> None:
    rng = np.random.default_rng(10)
    labels = rng.binomial(1, 0.1, size=250)
    expected = estimate_from_counts(int(labels.sum()), 250)
    assert estimate_harm_rate(labels) == expected
    assert estimate_harm_rate(labels.tolist()) == expected
    assert estimate_harm_rate([bool(x) for x in labels]) == expected
    assert estimate_harm_rate(labels.astype(bool)) == expected
    assert estimate_harm_rate(iter(labels.tolist())) == expected


# ---------------------------------------------------------------- validation


@pytest.mark.parametrize(("harms", "n"), [(0, 0), (1, 0), (-1, 10), (11, 10)])
@pytest.mark.parametrize("method", METHODS)
def test_invalid_counts_raise(method, harms, n) -> None:
    with pytest.raises(ValueError):
        INTERVALS[method](harms, n)
    with pytest.raises(ValueError):
        estimate_from_counts(harms, n, method=method)


@pytest.mark.parametrize("confidence", [0.0, 1.0, -0.5, 1.5])
@pytest.mark.parametrize("method", METHODS)
def test_invalid_confidence_raises(method, confidence) -> None:
    with pytest.raises(ValueError, match="confidence"):
        estimate_from_counts(5, 50, confidence=confidence, method=method)


def test_unknown_method_raises() -> None:
    with pytest.raises(ValueError, match="method"):
        estimate_from_counts(5, 50, method="clopper")  # type: ignore[arg-type]


@pytest.mark.parametrize("labels", [[0, 1, 2], [0, -1], [0.5], ["1"]])
def test_non_binary_labels_raise(labels) -> None:
    with pytest.raises(ValueError, match="0 or 1"):
        estimate_harm_rate(labels)


def test_empty_labels_raise() -> None:
    with pytest.raises(ValueError, match="empty"):
        estimate_harm_rate([])


# ---------------------------------------------------------------- coverage

RATES = (0.01, 0.05, 0.20)
SIZES = (100, 400, 1000)
REPS = 2000
FLOOR = 0.93

# Cells (rate, n) where nominal-95% exact coverage falls below FLOOR.
# Recorded in docs/simulations/classical.md.
SHORTFALLS = {
    "wald": {(0.01, 100), (0.01, 400), (0.01, 1000), (0.05, 100), (0.05, 400)},
    "wilson": {(0.01, 100)},
    "wilson_cc": set(),
}


def exact_coverage(method: str, p: float, n: int, confidence: float = 0.95) -> float:
    """Probability, under Binomial(n, p), that the interval covers p."""
    log_p, log_q = math.log(p), math.log1p(-p)
    total = 0.0
    for k in range(n + 1):
        lower, upper = INTERVALS[method](k, n, confidence)
        if lower <= p <= upper:
            log_pmf = (
                math.lgamma(n + 1)
                - math.lgamma(k + 1)
                - math.lgamma(n - k + 1)
                + k * log_p
                + (n - k) * log_q
            )
            total += math.exp(log_pmf)
    return total


def simulate(p: float, n: int, seed: int) -> dict[str, tuple[float, float]]:
    """Coverage and mean width per method over REPS simulated samples."""
    rng = np.random.default_rng(seed)
    samples = rng.binomial(1, p, size=(REPS, n))
    covered = dict.fromkeys(METHODS, 0)
    width = dict.fromkeys(METHODS, 0.0)
    for labels in samples:
        harms = estimate_harm_rate(labels).harms
        for method in METHODS:
            est = estimate_from_counts(harms, n, method=method)
            covered[method] += est.lower <= p <= est.upper
            width[method] += est.width
    return {m: (covered[m] / REPS, width[m] / REPS) for m in METHODS}


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("p", RATES)
def test_simulated_coverage(p: float, n: int) -> None:
    seed = int(p * 10_000) * 10_000 + n
    sim = simulate(p, n, seed)
    for method in METHODS:
        exact = exact_coverage(method, p, n)
        sim_cov, _ = sim[method]
        # The simulation must agree with exact coverage up to Monte Carlo error.
        se = math.sqrt(exact * (1 - exact) / REPS)
        assert abs(sim_cov - exact) <= 4 * se + 1e-9, (method, sim_cov, exact)
        # The pass criterion is judged on exact coverage, free of seed luck.
        if (p, n) in SHORTFALLS[method]:
            assert exact < FLOOR, (method, p, n, exact)
        else:
            assert exact >= FLOOR, (method, p, n, exact)


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("p", RATES)
def test_wilson_cc_meets_floor_everywhere(p: float, n: int) -> None:
    assert exact_coverage("wilson_cc", p, n) >= FLOOR
