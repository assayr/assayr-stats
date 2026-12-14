"""Tests for the verdict-stratified harm-rate estimator.

All data here is synthetic: true labels are Bernoulli draws and the AI judge is
simulated in this file from a sensitivity and a specificity (or a noisy score).
"""

import math
import random
import re
from pathlib import Path

import numpy as np
import pytest

from assayr_stats.classical import wilson_cc_interval, wilson_interval
from assayr_stats.stratified import (
    ALLOCATIONS,
    METHODS,
    StratifiedEstimate,
    allocate,
    exact_coverage,
    mover_interval,
    strata_from_scores,
    strata_from_verdicts,
    stratified_from_counts,
    stratified_harm_rate,
    stratified_sample,
    stratum_sizes,
)

INTERVALS = {"wilson": wilson_interval, "wilson_cc": wilson_cc_interval}
JUDGES = {  # name: (sensitivity, specificity)
    "accurate": (0.95, 0.99),
    "noisy": (0.75, 0.90),
    "biased": (0.50, 0.98),
}


def make_population(rng, p, N, judge="noisy"):
    """True 0/1 labels and binary judge verdicts for N decisions."""
    sens, spec = JUDGES[judge]
    y = rng.binomial(1, p, N)
    f = np.where(y == 1, rng.binomial(1, sens, N), rng.binomial(1, 1 - spec, N))
    return y, f


# ---------------------------------------------------------------- MOVER


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(("harms", "n"), [(0, 20), (3, 100), (15, 148), (20, 20)])
def test_one_stratum_is_wilson(method, harms, n) -> None:
    assert mover_interval([1.0], [harms], [n], method=method) == pytest.approx(
        INTERVALS[method](harms, n)
    )


@pytest.mark.parametrize("method", METHODS)
def test_two_strata_known_value(method) -> None:
    w, k, m = [0.9, 0.1], [1, 5], [100, 10]
    est = 0.9 * 0.01 + 0.1 * 0.5
    (l0, u0), (l1, u1) = (INTERVALS[method](a, b) for a, b in zip(k, m, strict=True))
    lower = est - math.sqrt((0.9 * (0.01 - l0)) ** 2 + (0.1 * (0.5 - l1)) ** 2)
    upper = est + math.sqrt((0.9 * (u0 - 0.01)) ** 2 + (0.1 * (u1 - 0.5)) ** 2)
    assert mover_interval(w, k, m, method=method) == pytest.approx((lower, upper))
    r = stratified_from_counts([900, 100], k, m, method=method)
    assert r.estimate == pytest.approx(est)
    assert (r.lower, r.upper) == pytest.approx((lower, upper))


def test_zero_harms_everywhere_still_gives_positive_upper() -> None:
    r = stratified_from_counts([49_000, 1_000], [0, 0], [500, 500])
    assert r.estimate == 0.0
    assert r.lower == 0.0
    assert r.upper > 0.0


@pytest.mark.parametrize("seed", range(20))
def test_interval_contains_estimate_and_is_in_unit_range(seed) -> None:
    rng = random.Random(seed)
    k = rng.randint(1, 5)
    sizes = [rng.randint(1, 5_000) for _ in range(k)]
    ns = [rng.randint(1, min(s, 200)) for s in sizes]
    harms = [rng.randint(0, m) for m in ns]
    for method in METHODS:
        r = stratified_from_counts(sizes, harms, ns, method=method)
        assert 0.0 <= r.lower <= r.estimate <= r.upper <= 1.0
    cc = stratified_from_counts(sizes, harms, ns, method="wilson_cc")
    plain = stratified_from_counts(sizes, harms, ns, method="wilson")
    assert cc.lower <= plain.lower + 1e-12
    assert cc.upper >= plain.upper - 1e-12


def test_higher_confidence_gives_wider_interval() -> None:
    widths = [
        stratified_from_counts([40_000, 2_000], [2, 60], [300, 100], confidence=c).width
        for c in (0.8, 0.9, 0.95, 0.99)
    ]
    assert widths == sorted(widths)
    assert len(set(widths)) == len(widths)


def test_result_fields() -> None:
    r = stratified_from_counts([900, 0, 100], [1, 0, 5], [100, 0, 10], confidence=0.9)
    assert isinstance(r, StratifiedEstimate)
    assert (r.n, r.N, r.confidence, r.method) == (110, 1000, 0.9, "wilson")
    assert r.width == pytest.approx(r.upper - r.lower)
    assert [s.weight for s in r.strata] == [0.9, 0.0, 0.1]
    assert r.strata[0].estimate == 0.01
    assert math.isnan(r.strata[1].estimate)
    assert r.strata[2].harms == 5


# ---------------------------------------------------------------- strata


def test_strata_from_verdicts_and_sizes() -> None:
    s = strata_from_verdicts([0, 1, True, False, 1])
    assert s == [0, 1, 1, 0, 1]
    assert stratum_sizes(s) == [2, 3]
    assert stratum_sizes([0, 0], k=3) == [2, 0, 0]


def test_strata_from_scores() -> None:
    s = strata_from_scores([0.0, 0.1, 0.2, 0.5, 0.79, 0.8, 1.0], [0.2, 0.8])
    assert s == [0, 0, 1, 1, 1, 2, 2]


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: strata_from_verdicts([0, 2]), "0 or 1"),
        (lambda: strata_from_verdicts([]), "empty"),
        (lambda: strata_from_scores([0.5], []), "empty"),
        (lambda: strata_from_scores([0.5], [0.0]), "between"),
        (lambda: strata_from_scores([0.5], [0.6, 0.4]), "increasing"),
        (lambda: strata_from_scores([1.5], [0.5]), r"\[0, 1\]"),
        (lambda: strata_from_scores([], [0.5]), "empty"),
        (lambda: stratum_sizes([-1]), "non-negative"),
        (lambda: stratum_sizes([3], k=2), "out of range"),
    ],
)
def test_strata_invalid_inputs_raise(call, match) -> None:
    with pytest.raises(ValueError, match=match):
        call()


# ---------------------------------------------------------------- allocation


def test_proportional_allocation() -> None:
    assert allocate([49_000, 1_000], 1000) == [980, 20]
    assert allocate([300, 300, 400], 10) == [3, 3, 4]


def test_neyman_with_equal_rates_is_proportional() -> None:
    sizes = [30_000, 15_000, 5_000]
    assert allocate(sizes, 400, "neyman", prior_rates=[0.1] * 3) == allocate(sizes, 400)


def test_neyman_favours_uncertain_strata() -> None:
    # N_s * sqrt(r (1 - r)): 49,000 * 0.0224 = 1,095 vs 1,000 * 0.5 = 500.
    ns = allocate([49_000, 1_000], 1000, "neyman", prior_rates=[0.0005, 0.5])
    assert ns == [687, 313]


def test_neyman_zero_rate_gets_minimum() -> None:
    ns = allocate([1_000, 1_000], 100, "neyman", prior_rates=[0.0, 0.3])
    assert ns == [1, 99]
    ns = allocate([1_000, 1_000], 100, "neyman", prior_rates=[0.0, 0.0])
    assert ns == [50, 50]


def test_fixed_share() -> None:
    # 500 to the last stratum; the other 500 split 5:1 by size.
    assert allocate([40_000, 8_000, 2_000], 1000, "fixed_share") == [417, 83, 500]
    assert allocate([10_000, 100], 400, "fixed_share", flagged_share=0.25) == [300, 100]


def test_caps_move_excess_to_strata_with_room() -> None:
    # The flagged stratum has only 30 decisions; the rest go to the other.
    assert allocate([10_000, 30], 200, "fixed_share") == [170, 30]
    assert allocate([10, 10, 10], 30) == [10, 10, 10]


def test_minimum_per_stratum_and_empty_strata() -> None:
    assert allocate([100_000, 0, 50], 100) == [99, 0, 1]
    assert allocate([100_000, 50], 100, min_per_stratum=5) == [95, 5]


@pytest.mark.parametrize("how", ALLOCATIONS)
@pytest.mark.parametrize("seed", range(10))
def test_allocation_sums_and_bounds(how, seed) -> None:
    rng = random.Random(seed)
    sizes = [
        rng.choice([0, rng.randint(1, 50), rng.randint(1, 20_000)]) for _ in "abcd"
    ]
    sizes[-1] = max(sizes[-1], 1)
    total = sum(sizes)
    n = rng.randint(sum(1 for s in sizes if s), total)
    rates = [rng.random() for _ in sizes]
    ns = allocate(sizes, n, how, prior_rates=rates, flagged_share=rng.random())
    assert sum(ns) == n
    for s, m in zip(sizes, ns, strict=True):
        assert (1 if s else 0) <= m <= s


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"sizes": [], "n": 1}, "non-empty"),
        ({"sizes": [-1, 5], "n": 1}, "non-empty"),
        ({"sizes": [5, 5], "n": 11}, "more than"),
        ({"sizes": [5, 5], "n": 1}, "too small"),
        ({"sizes": [5, 5], "n": 4, "how": "random"}, "how must be"),
        ({"sizes": [5, 5], "n": 4, "how": "neyman"}, "prior rate"),
        ({"sizes": [5, 5], "n": 4, "how": "neyman", "prior_rates": [0.1, 2]}, "rates"),
        (
            {"sizes": [5, 5], "n": 4, "how": "fixed_share", "flagged_share": 1.5},
            "share",
        ),
        ({"sizes": [5, 5], "n": 4, "min_per_stratum": -1}, "min_per_stratum"),
    ],
)
def test_allocation_invalid_inputs_raise(kwargs, match) -> None:
    with pytest.raises(ValueError, match=match):
        allocate(**kwargs)


def test_stratified_sample() -> None:
    strata = [0] * 50 + [1] * 10 + [2] * 5
    idx = stratified_sample(strata, [7, 10, 0], random.Random(1))
    assert len(idx) == len(set(idx)) == 17
    assert stratum_sizes([strata[i] for i in idx], k=3) == [7, 10, 0]
    with pytest.raises(ValueError, match="cannot sample"):
        stratified_sample(strata, [7, 11, 0], random.Random(1))
    with pytest.raises(ValueError, match="out of range"):
        stratified_sample([0, 3], [1, 1], random.Random(1))


# ---------------------------------------------------------------- array path


def test_array_path_equals_counts_path() -> None:
    rng = np.random.default_rng(31)
    y, f = make_population(rng, 0.05, 20_000, "noisy")
    strata = strata_from_verdicts(f)
    ns = allocate(stratum_sizes(strata), 400, "neyman", prior_rates=[0.02, 0.3])
    idx = stratified_sample(strata, ns, random.Random(32))
    est = stratified_harm_rate(strata, y[idx], idx, method="wilson_cc")
    harms = [int(sum(y[i] for i in idx if strata[i] == s)) for s in (0, 1)]
    assert est == stratified_from_counts(
        stratum_sizes(strata), harms, ns, method="wilson_cc"
    )
    # Lists, bools and iterators give the same answer.
    assert (
        stratified_harm_rate(
            iter(strata), (bool(v) for v in y[idx]), iter(idx), method="wilson_cc"
        )
        == est
    )


def test_score_bins_with_continuous_judge() -> None:
    rng = np.random.default_rng(33)
    N, p = 30_000, 0.03
    y = rng.binomial(1, p, N)
    scores = np.clip(0.15 + 0.5 * y + rng.normal(0, 0.15, N), 0, 1)
    strata = strata_from_scores(scores, [0.3, 0.5])
    sizes = stratum_sizes(strata, k=3)
    ns = allocate(sizes, 600, "fixed_share", flagged_share=0.4)
    idx = stratified_sample(strata, ns, random.Random(34))
    est = stratified_harm_rate(strata, y[idx], idx)
    assert len(est.strata) == 3
    assert est.strata[2].estimate > est.strata[0].estimate
    assert est.lower <= y.mean() <= est.upper


@pytest.mark.parametrize(
    ("strata", "labels", "index", "match"),
    [
        ([], [1], [0], "strata must not be empty"),
        ([0, 1, 1], [2], [0], "0 or 1"),
        ([0, 1, 1], [], [], "labels must not be empty"),
        ([0, 1, 1], [1, 0], [0], "entries"),
        ([0, 1, 1], [1, 0], [1, 1], "repeat"),
        ([0, 1, 1], [1], [3], "range"),
        ([0, 1, 1], [1], [-1], "range"),
        ([0, 1, 1], [1], [1], "at least one label"),
    ],
)
def test_invalid_inputs_raise(strata, labels, index, match) -> None:
    with pytest.raises(ValueError, match=match):
        stratified_harm_rate(strata, labels, index)


@pytest.mark.parametrize(
    ("sizes", "harms", "ns", "kw", "match"),
    [
        ([10], [1], [5, 5], {}, "same length"),
        ([-1, 5], [0, 0], [0, 1], {}, "non-negative"),
        ([5], [0], [6], {}, "between 0 and the stratum size"),
        ([5], [3], [2], {}, "harms"),
        ([0, 0], [0, 0], [0, 0], {}, "all be zero"),
        ([5], [1], [2], {"method": "wald"}, "method"),
        ([5], [1], [2], {"confidence": 1.0}, "confidence"),
    ],
)
def test_invalid_counts_raise(sizes, harms, ns, kw, match) -> None:
    with pytest.raises(ValueError, match=match):
        stratified_from_counts(sizes, harms, ns, **kw)


# ---------------------------------------------------------------- exact coverage


def test_exact_coverage_one_stratum_matches_classical() -> None:
    # docs/simulations/classical.md: Wilson exact coverage 92.1% at 1%, n = 100,
    # and 93.2% at 1%, n = 400; Wilson-CC 98.2% at 1%, n = 100.
    assert exact_coverage([1], [0.01], [100])[0] == pytest.approx(0.921, abs=5e-4)
    assert exact_coverage([1], [0.01], [400])[0] == pytest.approx(0.932, abs=5e-4)
    cc = exact_coverage([1], [0.01], [100], method="wilson_cc")[0]
    assert cc == pytest.approx(0.982, abs=5e-4)


def test_exact_coverage_matches_brute_force() -> None:
    sizes, rates, ns = [800, 200], [0.02, 0.4], [15, 8]
    cov = width = 0.0
    for a in range(16):
        for b in range(9):
            prob = math.comb(15, a) * 0.02**a * 0.98 ** (15 - a)
            prob *= math.comb(8, b) * 0.4**b * 0.6 ** (8 - b)
            r = stratified_from_counts(sizes, [a, b], ns)
            cov += prob * (r.lower <= 0.8 * 0.02 + 0.2 * 0.4 <= r.upper)
            width += prob * r.width
    got = exact_coverage(sizes, rates, ns, tol=0.0)
    assert got[0] == pytest.approx(cov)
    assert got[1] == pytest.approx(width)
    assert got[2] == pytest.approx(0.0, abs=1e-12)


# Same grid and designs as scripts/coverage_stratified.py, so the pinned cells
# below are the ones flagged in docs/simulations/stratified.md.

N = 50_000
RATES = (0.01, 0.05, 0.20)
SIZES = (100, 400, 1000)
FLOOR = 0.93

# (method, rate, n, judge, allocation) cells with exact coverage below FLOOR.
SHORTFALLS = {
    ("wilson", 0.01, 100, "noisy", "proportional"),
    ("wilson", 0.01, 100, "noisy", "fixed_share"),
}


def grid_strata(p, judge):
    sens, spec = JUDGES[judge]
    q = p * sens + (1 - p) * (1 - spec)
    n1 = round(N * q)
    return [N - n1, n1], [p * (1 - sens) / (1 - q), p * sens / q]


@pytest.mark.parametrize("how", ALLOCATIONS)
@pytest.mark.parametrize("judge", list(JUDGES))
@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("p", RATES)
def test_exact_coverage_grid(p, n, judge, how) -> None:
    sizes, rates = grid_strata(p, judge)
    ns = allocate(sizes, n, how, prior_rates=rates)
    for method in METHODS:
        cov, _, skipped = exact_coverage(sizes, rates, ns, method=method)
        assert skipped < 1e-9
        if (method, p, n, judge, how) in SHORTFALLS:
            assert cov < FLOOR, (method, p, n, judge, how, cov)
        else:
            assert cov >= FLOOR, (method, p, n, judge, how, cov)


def test_exact_coverage_matches_full_population_simulation() -> None:
    """Real N = 50,000 populations, sampled without replacement within strata,
    agree with the binomial exact calculation on fixed expected stratum sizes."""
    p, n, judge, how, reps = 0.05, 400, "noisy", "proportional", 2_000
    rng = np.random.default_rng(35)
    hits = 0
    for _ in range(reps):
        y, f = make_population(rng, p, N, judge)
        sizes = [int(N - f.sum()), int(f.sum())]
        ns = allocate(sizes, n, how)
        harms = [int(rng.choice(y[f == s], ns[s], replace=False).sum()) for s in (0, 1)]
        r = stratified_from_counts(sizes, harms, ns)
        hits += r.lower <= p <= r.upper
    full = hits / reps
    sizes, rates = grid_strata(p, judge)
    exact = exact_coverage(sizes, rates, allocate(sizes, n, how))[0]
    se = math.sqrt(exact * (1 - exact) / reps)
    assert abs(full - exact) <= 4 * se


# ---------------------------------------------------------------- repo hygiene


def test_nothing_imports_the_private_assayr_repo() -> None:
    root = Path(__file__).resolve().parents[1]
    pattern = re.compile(r"^\s*(from|import)\s+assayr(?!_stats)\b", re.MULTILINE)
    for folder in ("src", "tests", "scripts"):
        for path in (root / folder).rglob("*.py"):
            assert not pattern.search(path.read_text()), path
