"""Tests for the PPI / PPI++ harm-rate estimator.

All data here is synthetic: true labels are Bernoulli draws and the AI judge is
simulated in this file from a sensitivity and a specificity (or a noisy score).
"""

import math

import numpy as np
import pytest
from ppi_py import ppi_mean_ci, ppi_mean_pointestimate

from assayr_stats.classical import wald_interval, wilson_interval
from assayr_stats.ppi import (
    PPIEstimate,
    PPISums,
    ppi_from_sums,
    ppi_harm_rate,
    ppi_sums,
    tuned_lambda,
)

# ---------------------------------------------------------------- simulated data

JUDGES = {  # name: (sensitivity, specificity)
    "accurate": (0.95, 0.99),
    "noisy": (0.75, 0.90),
    "biased": (0.50, 0.98),
}


def make_population(rng, p, N, judge="noisy", scores=False):
    """True 0/1 labels and judge predictions for N decisions."""
    y = rng.binomial(1, p, N)
    if scores:
        # A continuous score in [0, 1]: higher for harms, with noise.
        f = np.clip(0.15 + 0.5 * y + rng.normal(0, 0.15, N), 0, 1)
    else:
        sens, spec = JUDGES[judge]
        flag_if_harm = rng.binomial(1, sens, N)
        flag_if_ok = rng.binomial(1, 1 - spec, N)
        f = np.where(y == 1, flag_if_harm, flag_if_ok).astype(float)
    return y, f


def sample(rng, y, f, n):
    """Simple random sample of n positions; returns arrays for both libraries."""
    idx = rng.choice(len(y), n, replace=False)
    mask = np.zeros(len(y), dtype=bool)
    mask[idx] = True
    return idx, y[idx], f[idx], f[~mask]


# ---------------------------------------------------------------- match ppi_py

CASES = [
    # (p, n, N, judge, scores, seed)
    (0.01, 1000, 50_000, "accurate", False, 21),
    (0.05, 400, 50_000, "noisy", False, 2),
    (0.05, 1000, 50_000, "biased", False, 3),
    (0.20, 100, 2_000, "noisy", False, 4),
    (0.20, 400, 2_000, "accurate", False, 5),
    (0.05, 400, 2_000, None, True, 6),
    (0.20, 1000, 50_000, None, True, 7),
]


@pytest.mark.parametrize("lam", [None, 1.0, 0.5])
@pytest.mark.parametrize(("p", "n", "N", "judge", "scores", "seed"), CASES)
@pytest.mark.parametrize("confidence", [0.90, 0.95])
def test_matches_ppi_py(p, n, N, judge, scores, seed, lam, confidence) -> None:
    rng = np.random.default_rng(seed)
    y, f = make_population(rng, p, N, judge, scores)
    idx, y_l, f_l, f_u = sample(rng, y, f, n)

    ours = ppi_harm_rate(f, y_l, idx, confidence=confidence, lam=lam)
    Y = y_l.astype(float)
    alpha = 1 - confidence
    lower, upper = ppi_mean_ci(Y, f_l, f_u, alpha=alpha, lam=lam)
    point = ppi_mean_pointestimate(Y, f_l, f_u, lam=lam)

    # The cases are chosen so that the [0, 1] clipping does not bind.
    assert ours.lower > 0 and ours.upper < 1
    assert ours.estimate == pytest.approx(float(np.squeeze(point)), rel=1e-9)
    assert ours.lower == pytest.approx(float(np.squeeze(lower)), rel=1e-9)
    assert ours.upper == pytest.approx(float(np.squeeze(upper)), rel=1e-9)


# ---------------------------------------------------------------- unit tests


def test_result_fields() -> None:
    rng = np.random.default_rng(11)
    y, f = make_population(rng, 0.1, 5_000, "accurate")
    idx, y_l, _, _ = sample(rng, y, f, 300)
    est = ppi_harm_rate(f, y_l, idx, confidence=0.9)
    assert isinstance(est, PPIEstimate)
    assert est.n == 300
    assert est.N == 5_000
    assert est.confidence == 0.9
    assert est.method == "ppi++"
    assert 0 <= est.lam <= 1
    assert est.lower <= est.estimate <= est.upper
    assert est.width == pytest.approx(est.upper - est.lower)
    assert ppi_harm_rate(f, y_l, idx, lam=1.0).method == "ppi"
    assert ppi_harm_rate(f, y_l, idx, lam=1.0).lam == 1.0


def test_array_path_equals_sums_path() -> None:
    rng = np.random.default_rng(12)
    y, f = make_population(rng, 0.05, 10_000, scores=True)
    idx, y_l, f_l, f_u = sample(rng, y, f, 500)
    sums = PPISums(
        n=500,
        sum_y=float(y_l.sum()),
        sum_f=math.fsum(f_l),
        sum_ff=math.fsum(f_l * f_l),
        sum_yf=math.fsum(f_l * y_l),
        m=len(f_u),
        sum_u=math.fsum(f_u),
        sum_uu=math.fsum(f_u * f_u),
    )
    assert ppi_sums(f, y_l, idx) == sums
    for lam in (None, 1.0):
        assert ppi_harm_rate(f, y_l, idx, lam=lam) == ppi_from_sums(sums, lam=lam)


def test_accepts_lists_bools_and_arrays() -> None:
    rng = np.random.default_rng(13)
    y, f = make_population(rng, 0.1, 2_000)
    idx, y_l, _, _ = sample(rng, y, f, 200)
    expected = ppi_harm_rate(f, y_l, idx)
    assert ppi_harm_rate(f.tolist(), y_l.tolist(), idx.tolist()) == expected
    assert ppi_harm_rate(f, y_l.astype(bool), idx) == expected
    assert ppi_harm_rate(iter(f.tolist()), iter(y_l.tolist()), iter(idx)) == expected


def test_lam_zero_is_classical_wald() -> None:
    rng = np.random.default_rng(14)
    y, f = make_population(rng, 0.2, 3_000)
    idx, y_l, _, _ = sample(rng, y, f, 250)
    est = ppi_harm_rate(f, y_l, idx, lam=0.0)
    assert est.estimate == pytest.approx(y_l.mean())
    assert (est.lower, est.upper) == pytest.approx(wald_interval(int(y_l.sum()), 250))
    assert est.effective_n == pytest.approx(250)


def test_perfect_judge_tunes_lam_near_one_and_gains_labels() -> None:
    rng = np.random.default_rng(15)
    y = rng.binomial(1, 0.1, 20_000)
    f = y.astype(float)
    idx, y_l, _, _ = sample(rng, y, f, 400)
    est = ppi_harm_rate(f, y_l, idx)
    # The population optimum is 1 / (1 + n/m), just under 1; the estimate is
    # noisy because Cov(y, f) uses only the n labelled cases.
    assert 0.7 < est.lam <= 1
    assert est.effective_n > 4 * 400
    assert est.width < 0.5 * wilson_width(y_l)


def wilson_width(y_l) -> float:
    lo, hi = wilson_interval(int(np.sum(y_l)), len(y_l))
    return hi - lo


def test_perfect_judge_and_all_labels_known_gives_infinite_effective_n() -> None:
    # Constant rectifier (y - f = 0) and constant unlabelled predictions.
    f = [1.0, 0.0] + [0.0] * 50
    est = ppi_harm_rate(f, [1, 0], [0, 1], lam=1.0)
    assert est.width == 0
    assert est.effective_n == math.inf


def test_independent_judge_tunes_lam_near_zero() -> None:
    rng = np.random.default_rng(16)
    y = rng.binomial(1, 0.2, 50_000)
    f = rng.binomial(1, 0.3, 50_000).astype(float)
    idx, y_l, _, _ = sample(rng, y, f, 1000)
    est = ppi_harm_rate(f, y_l, idx)
    assert est.lam < 0.1
    tuned = est.width
    plain = ppi_harm_rate(f, y_l, idx, lam=1.0).width
    assert tuned < plain


def test_constant_judge_gives_lam_zero() -> None:
    s = PPISums(n=10, sum_y=3, sum_f=0, sum_ff=0, sum_yf=0, m=90, sum_u=0, sum_uu=0)
    assert tuned_lambda(s) == 0.0
    assert ppi_from_sums(s).lam == 0.0


def test_tuned_lambda_is_clipped_to_unit_range() -> None:
    # Negative covariance between labels and judge clips to 0.
    neg = PPISums(n=4, sum_y=2, sum_f=2, sum_ff=2, sum_yf=0, m=4, sum_u=2, sum_uu=2)
    assert tuned_lambda(neg) == 0.0
    # Labels vary far more with the judge than the judge varies overall: clips to 1.
    big = PPISums(n=4, sum_y=2, sum_f=2, sum_ff=2, sum_yf=2, m=1000, sum_u=0, sum_uu=0)
    assert tuned_lambda(big) == 1.0


def test_estimate_and_interval_clipped_to_unit_range() -> None:
    # No harms labelled, judge flags labelled cases but none unlabelled.
    f = [1.0] * 5 + [0.0] * 5 + [0.0] * 90
    est = ppi_harm_rate(f, [0] * 10, range(10), lam=1.0)
    # The raw interval lies wholly below 0, so both ends clip to 0.
    assert (est.estimate, est.lower, est.upper) == (0.0, 0.0, 0.0)


def test_interval_partly_below_zero_clips_lower_only() -> None:
    f = [1.0] + [0.0] * 9 + [0.0] * 90
    est = ppi_harm_rate(f, [0] * 9 + [1], range(10), lam=1.0)
    assert est.lower == 0.0
    assert est.upper > 0.0
    assert est.lower <= est.estimate <= est.upper


def test_higher_confidence_gives_wider_interval() -> None:
    rng = np.random.default_rng(17)
    y, f = make_population(rng, 0.05, 10_000)
    idx, y_l, _, _ = sample(rng, y, f, 400)
    widths = [
        ppi_harm_rate(f, y_l, idx, confidence=c).width for c in (0.8, 0.9, 0.95, 0.99)
    ]
    assert widths == sorted(widths)
    assert len(set(widths)) == len(widths)


# ---------------------------------------------------------------- validation


@pytest.mark.parametrize(
    ("judge", "labels", "index", "match"),
    [
        ([], [1], [0], "judge must not be empty"),
        ([0.1, 1.2, 0.0], [1], [0], r"\[0, 1\]"),
        ([0.1, -0.1, 0.0], [1], [0], r"\[0, 1\]"),
        ([0.1, float("nan"), 0.0], [1], [0], r"\[0, 1\]"),
        ([0.1, 0.2, 0.3], [2], [0], "0 or 1"),
        ([0.1, 0.2, 0.3], [], [], "labels must not be empty"),
        ([0.1, 0.2, 0.3], [1, 0], [0], "entries"),
        ([0.1, 0.2, 0.3], [1, 0], [0, 0], "repeat"),
        ([0.1, 0.2, 0.3], [1], [3], "range"),
        ([0.1, 0.2, 0.3], [1], [-1], "range"),
        ([0.1, 0.2], [1, 0], [0, 1], "unlabelled"),
    ],
)
def test_invalid_inputs_raise(judge, labels, index, match) -> None:
    with pytest.raises(ValueError, match=match):
        ppi_harm_rate(judge, labels, index)


@pytest.mark.parametrize("lam", [-0.1, 1.1])
def test_invalid_lam_raises(lam) -> None:
    with pytest.raises(ValueError, match="lam"):
        ppi_harm_rate([0.1, 0.2, 0.3], [1], [0], lam=lam)


@pytest.mark.parametrize("confidence", [0.0, 1.0, 1.5])
def test_invalid_confidence_raises(confidence) -> None:
    with pytest.raises(ValueError, match="confidence"):
        ppi_harm_rate([0.1, 0.2, 0.3], [1], [0], confidence=confidence)


def test_invalid_sums_raise() -> None:
    good = dict(n=10, sum_y=3, sum_f=3, sum_ff=3, sum_yf=2, m=90, sum_u=9, sum_uu=9)
    for bad in ({"n": 0}, {"m": 0}, {"sum_y": 11}, {"sum_y": -1}):
        with pytest.raises(ValueError):
            ppi_from_sums(PPISums(**{**good, **bad}))


# ---------------------------------------------------------------- coverage
#
# Same grid, seeds and repeat count as scripts/coverage_ppi.py, so the pinned
# cells below are the ones flagged in docs/simulations/ppi.md.

N = 50_000
RATES = (0.01, 0.05, 0.20)
SIZES = (100, 400, 1000)
REPS = 20_000
SEED = 20261214
FLOOR = 0.93
METHODS = {"ppi++": None, "ppi": 1.0}

# (rate, n, judge) cells where simulated nominal-95% coverage is below FLOOR.
SHORTFALLS = {
    "ppi++": {
        *((0.01, n, j) for n in SIZES for j in JUDGES),
        (0.05, 100, "accurate"),
        (0.05, 100, "noisy"),
        (0.05, 100, "biased"),
        (0.05, 400, "accurate"),
        (0.05, 400, "biased"),
        (0.20, 100, "accurate"),
        (0.20, 100, "biased"),
    },
    "ppi": {
        (0.01, 100, "accurate"),
        (0.01, 100, "noisy"),
        (0.01, 100, "biased"),
        (0.01, 400, "accurate"),
        (0.05, 100, "accurate"),
        (0.05, 400, "accurate"),
    },
}


def cell_probs(p, sens, spec):
    """Probabilities of (y, f) = (0, 0), (0, 1), (1, 0), (1, 1)."""
    return [(1 - p) * spec, (1 - p) * (1 - spec), p * (1 - sens), p * sens]


def simulate_sums(p, judge, n, reps, seed):
    """Exact draws of the sufficient statistics under SRS from an iid population.

    The labelled and unlabelled (y, f) cell counts are independent multinomials.
    """
    rng = np.random.default_rng(seed)
    probs = cell_probs(p, *JUDGES[judge])
    lab = rng.multinomial(n, probs, size=reps)
    unl = rng.multinomial(N - n, probs, size=reps)
    for c, u in zip(lab, unl, strict=True):
        sum_f = float(c[1] + c[3])
        sum_u = float(u[1] + u[3])
        yield PPISums(
            n=n,
            sum_y=float(c[2] + c[3]),
            sum_f=sum_f,
            sum_ff=sum_f,
            sum_yf=float(c[3]),
            m=N - n,
            sum_u=sum_u,
            sum_uu=sum_u,
        )


@pytest.mark.parametrize("judge", list(JUDGES))
@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("p", RATES)
def test_simulated_coverage(p, n, judge) -> None:
    i, j, k = RATES.index(p), SIZES.index(n), list(JUDGES).index(judge)
    seed = SEED + 100 * i + 10 * j + k
    covered = dict.fromkeys(METHODS, 0)
    for s in simulate_sums(p, judge, n, REPS, seed):
        for name, lam in METHODS.items():
            est = ppi_from_sums(s, lam=lam)
            covered[name] += est.lower <= p <= est.upper
    for name in METHODS:
        cov = covered[name] / REPS
        if (p, n, judge) in SHORTFALLS[name]:
            assert cov < FLOOR, (name, p, n, judge, cov)
        else:
            assert cov >= FLOOR, (name, p, n, judge, cov)


def test_sufficient_statistic_simulation_matches_full_arrays() -> None:
    """Real N = 50,000 arrays and SRS agree with the multinomial shortcut."""
    p, n, judge, reps = 0.05, 400, "noisy", 300
    rng = np.random.default_rng(18)
    hits = 0
    for _ in range(reps):
        y, f = make_population(rng, p, N, judge)
        idx = rng.choice(N, n, replace=False)
        est = ppi_harm_rate(f, y[idx], idx)
        hits += est.lower <= p <= est.upper
    full = hits / reps
    short = np.mean(
        [
            (e := ppi_from_sums(s)).lower <= p <= e.upper
            for s in simulate_sums(p, judge, n, 20_000, 19)
        ]
    )
    se = math.sqrt(short * (1 - short) / reps)
    assert abs(full - short) <= 4 * se
