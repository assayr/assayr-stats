"""Tests for the likelihood-ratio e-process (``assayr_stats.sequential``).

All data is synthetic. Validity is checked exactly, by summing over every
possible sample of small populations, not by simulation.
"""

import itertools
import math
import sys

import numpy as np
import pytest

from assayr_stats.sequential import (
    FIRST_BET_FULL,
    FIRST_BET_HALF_MIX,
    MonitorResult,
    PeriodCounts,
    alternative,
    alternative_rate,
    betabinom_logpmf,
    check_settings,
    half_mix_log_evalue,
    harm_budget,
    hypergeom_logpmf,
    lifetime_false_alert_bound,
    monitor,
    null_max_loglik,
    period_log_evalue,
    sequence_alpha,
    sequence_alpha_spent,
)


def test_hypergeom_pmf_sums_to_one_and_matches_counting() -> None:
    N, K, n = 12, 5, 6
    probs = [math.exp(hypergeom_logpmf(k, N, K, n)) for k in range(n + 1)]
    assert sum(probs) == pytest.approx(1.0)
    assert probs[2] == pytest.approx(
        math.comb(5, 2) * math.comb(7, 4) / math.comb(12, 6)
    )
    assert hypergeom_logpmf(6, N, K, n) == -math.inf
    with pytest.raises(ValueError):
        hypergeom_logpmf(0, 5, 6, 1)


def test_betabinom_pmf_sums_to_one() -> None:
    probs = [math.exp(betabinom_logpmf(k, 9, 0.7, 2.5)) for k in range(10)]
    assert sum(probs) == pytest.approx(1.0)
    assert betabinom_logpmf(10, 9, 1, 1) == -math.inf
    # Beta(1, 1) gives a uniform count.
    assert math.exp(betabinom_logpmf(3, 9, 1, 1)) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        betabinom_logpmf(1, 2, 0, 1)


def test_hypergeometric_sample_of_a_betabinomial_population_is_betabinomial() -> None:
    """The identity behind the closed-form numerator."""
    N, n, a, b = 15, 6, 1.3, 4.2
    for k in range(n + 1):
        mix = sum(
            math.exp(betabinom_logpmf(K, N, a, b) + hypergeom_logpmf(k, N, K, n))
            for K in range(N + 1)
            if hypergeom_logpmf(k, N, K, n) > -math.inf
        )
        assert mix == pytest.approx(math.exp(betabinom_logpmf(k, n, a, b)))


def brute_null_max(c: PeriodCounts, m: float) -> float:
    budget = harm_budget(m, c.N)
    best = -math.inf
    ranges = [range(big + 1) for big in c.sizes]
    for ks in itertools.product(*ranges):
        if sum(ks) > budget:
            continue
        ll = sum(
            hypergeom_logpmf(h, big, k, n)
            for big, n, h, k in zip(c.sizes, c.ns, c.harms, ks, strict=True)
            if big
        )
        best = max(best, ll)
    return best


@pytest.mark.parametrize(
    ("sizes", "ns", "harms"),
    [
        ((20, 8, 5), (6, 5, 5), (0, 3, 2)),
        ((20, 8, 5), (6, 5, 5), (1, 0, 0)),
        ((30, 10, 0), (10, 10, 0), (2, 6, 0)),
        ((25, 12, 6), (5, 0, 3), (1, 0, 2)),
        ((40,), (10,), (3,)),
    ],
)
@pytest.mark.parametrize("m", [0.0, 0.05, 0.1, 0.2, 0.35, 0.6, 1.0])
def test_null_maximiser_matches_brute_force(sizes, ns, harms, m) -> None:
    c = PeriodCounts(sizes, ns, harms)
    want = brute_null_max(c, m)
    got = null_max_loglik(c, m)
    if want == -math.inf:
        assert got == -math.inf
    else:
        assert got == pytest.approx(want, abs=1e-9)


def test_null_maximiser_on_a_large_frame_is_monotone_in_m() -> None:
    c = PeriodCounts((47_000, 2_500, 500), (150, 200, 50), (1, 40, 8))
    values = [null_max_loglik(c, k / 1000) for k in range(0, 60)]
    assert values[0] == -math.inf
    finite = [v for v in values if v > -math.inf]
    assert all(b >= a - 1e-9 for a, b in itertools.pairwise(finite))


def _expected_evalue(sizes, ks, ns, params, m) -> float:
    """E[E(m)] under true stratum harm counts ks, summed exactly over all samples."""
    total = 0.0
    for hs in itertools.product(*(range(n + 1) for n in ns)):
        logp = sum(
            hypergeom_logpmf(h, big, k, n)
            for h, big, k, n in zip(hs, sizes, ks, ns, strict=True)
        )
        if logp == -math.inf:
            continue
        e = period_log_evalue(PeriodCounts(sizes, ns, hs), params, m)
        total += math.exp(logp + e)
    return total


@pytest.mark.parametrize("params", [((0.6, 3.0), (2.0, 1.0)), ((1.5, 1.5), (5.0, 0.5))])
def test_evalue_is_valid_at_the_boundary_and_inside_the_null(params) -> None:
    sizes, ns, m = (18, 7), (6, 4), 0.25  # budget floor(0.25 * 25) = 6
    for k0 in range(sizes[0] + 1):
        for k1 in range(sizes[1] + 1):
            if k0 + k1 <= harm_budget(m, sum(sizes)):
                assert _expected_evalue(sizes, (k0, k1), ns, params, m) <= 1 + 1e-12


def test_evalue_has_power_outside_the_null() -> None:
    sizes, ns, m = (18, 7), (6, 4), 0.25
    params = ((3.0, 2.0), (4.0, 1.0))
    assert _expected_evalue(sizes, (12, 6), ns, params, m) > 1.5


def test_evalue_is_valid_for_an_adaptive_two_phase_design() -> None:
    """Phase 2's size depends on the pilot's harms; the total-count e-value stays valid.

    One stratum of N = 16 (the other strata factor out). Pilot 4, then phase 2
    takes 2 more if the pilot found no harm, else 6. Sum over every path.
    """
    N, m, params = 16, 0.25, ((1.2, 2.0),)

    def extra(h1: int) -> int:
        return 2 if h1 == 0 else 6

    for K in range(harm_budget(m, N) + 1):
        total = 0.0
        for h1 in range(5):
            p1 = hypergeom_logpmf(h1, N, K, 4)
            if p1 == -math.inf:
                continue
            e = extra(h1)
            for h2 in range(e + 1):
                p2 = (
                    hypergeom_logpmf(h2, N - 4, K - h1, e) if K - h1 >= 0 else -math.inf
                )
                if p2 == -math.inf:
                    continue
                c = PeriodCounts((N,), (4 + e,), (h1 + h2,))
                total += math.exp(p1 + p2 + period_log_evalue(c, params, m))
        assert total <= 1 + 1e-12, K


def test_alternative_from_previous_period() -> None:
    prev = PeriodCounts((100, 20, 5), (40, 10, 0), (2, 5, 0))
    params = alternative(prev, (100, 20, 5), prior_cap=20)
    c = 20 / 41
    assert params[0] == pytest.approx((c * 2.5, c * 38.5))
    assert params[0][0] / sum(params[0]) == pytest.approx(
        2.5 / 41
    )  # the posterior mean
    assert params[1] == pytest.approx((5.5, 5.5))  # 11 labels are under the cap
    pooled = 7.5 / 51
    assert params[2] == pytest.approx((pooled, 1 - pooled))
    assert alternative(None, (1,)) is None
    assert alternative_rate(((1, 1), (1, 3)), (50, 50)) == pytest.approx(0.375)
    with pytest.raises(ValueError):
        alternative(prev, (1, 2))


def _quiet(t: int, sizes=(9_000, 900, 100)) -> PeriodCounts:
    return PeriodCounts(sizes, (100, 100, 20), (0, 5, 1))


def _high(sizes=(9_000, 900, 100)) -> PeriodCounts:
    return PeriodCounts(sizes, (100, 100, 20), (6, 60, 10))


def test_monitor_skips_when_the_previous_period_is_below_tolerance() -> None:
    res = monitor([_quiet(t) for t in range(20)], 0.02)
    assert res.bets == (False,) * 20
    assert res.log_wealth == (0.0,) * 20
    assert not res.alert and res.lower_bounds[-1] == 0.0


def test_single_high_period_cannot_alert_alone() -> None:
    periods = [_quiet(t) for t in range(9)] + [_high()] + [_quiet(t) for t in range(5)]
    res = monitor(periods, 0.02)
    assert res.bets[9] is False  # its bet came from a quiet period
    assert res.log_evalues[9] == 0.0
    assert res.bets[10] is True  # the next period bets, and loses
    assert res.log_evalues[10] < 0
    assert not res.alert


def test_sustained_rise_alerts_and_bound_reaches_tolerance() -> None:
    periods = [_quiet(t) for t in range(9)] + [_high() for _ in range(4)]
    res = monitor(periods, 0.02, 0.05)
    assert res.alert_period == 10  # bets from period 10, wins at once
    assert res.log_wealth[10] >= math.log(20)
    lb = res.lower_bounds
    assert all(b < 0.02 for b in lb[:10]) and lb[10] >= 0.02
    assert all(b2 >= b1 for b1, b2 in itertools.pairwise(lb))
    # The bound reaches the tolerance exactly when the wealth has reached 1/alpha.
    for t in range(len(periods)):
        crossed = max(res.log_wealth[: t + 1]) >= res.threshold
        assert crossed == (lb[t] >= 0.02)


def test_previous_period_sets_the_first_bet() -> None:
    res = monitor([_high()], 0.02, previous=_high())
    assert res.bets == (True,) and res.alert_period == 0
    assert isinstance(res, MonitorResult)


def _expected_first_evalue(sizes, ks, ns, previous, m, first_bet) -> float:
    """E[first period's e-value] from ``monitor`` itself, summed over every sample."""
    total = 0.0
    for hs in itertools.product(*(range(n + 1) for n in ns)):
        logp = sum(
            hypergeom_logpmf(h, big, k, n)
            for h, big, k, n in zip(hs, sizes, ks, ns, strict=True)
        )
        if logp == -math.inf:
            continue
        res = monitor(
            [PeriodCounts(sizes, ns, hs)], m, previous=previous, first_bet=first_bet,
            lower_bounds=False,
        )  # fmt: skip
        assert res.bets == (True,)
        total += math.exp(logp + res.log_evalues[0])
    return total


# Alerting frames whose labels imply a rate far above 0.25, so period 0 bets.
ALERTING = [
    PeriodCounts((18, 7), (6, 4), (3, 4)),
    PeriodCounts((18, 7), (6, 4), (6, 2)),
    PeriodCounts((18, 7), (6, 0), (5, 0)),  # an empty stratum: pooled rate
]


@pytest.mark.parametrize("previous", ALERTING)
def test_half_mix_first_evalue_is_valid_at_the_boundary_and_inside_the_null(
    previous,
) -> None:
    sizes, ns, m = (18, 7), (6, 4), 0.25  # budget floor(0.25 * 25) = 6
    budget = harm_budget(m, sum(sizes))
    boundary = 0
    for k0 in range(sizes[0] + 1):
        for k1 in range(sizes[1] + 1):
            if k0 + k1 > budget:
                continue
            boundary += k0 + k1 == budget
            ks = (k0, k1)
            mixed = _expected_first_evalue(sizes, ks, ns, previous, m, "half_mix")
            full = _expected_first_evalue(sizes, ks, ns, previous, m, "full")
            assert mixed <= 1 + 1e-12, ks
            assert mixed == pytest.approx(0.5 * full + 0.5, abs=1e-12)
    assert boundary == 7  # every split of the boundary count was checked


def test_half_mix_first_evalue_keeps_power_outside_the_null() -> None:
    sizes, ns, m = (18, 7), (6, 4), 0.25
    mixed = _expected_first_evalue(sizes, (12, 6), ns, ALERTING[0], m, "half_mix")
    assert mixed > 1.2


def test_half_mix_log_evalue() -> None:
    assert half_mix_log_evalue(0.0) == pytest.approx(0.0)
    assert half_mix_log_evalue(math.log(3)) == pytest.approx(math.log(2))
    assert half_mix_log_evalue(-math.inf) == pytest.approx(-math.log(2))
    assert half_mix_log_evalue(math.inf) == math.inf
    assert half_mix_log_evalue(700.0) == pytest.approx(700.0 - math.log(2))
    assert half_mix_log_evalue(-2.0, weight=1.0) == -2.0
    for le in (-50.0, -1.0, 0.5, 10.0):
        assert -math.log(2) <= half_mix_log_evalue(le) <= max(le, 0.0)
        assert half_mix_log_evalue(le) >= le - math.log(2)
    with pytest.raises(ValueError):
        half_mix_log_evalue(0.0, weight=0.0)


def test_half_mix_changes_only_the_first_period_after_previous() -> None:
    periods = [_quiet(t) for t in range(3)] + [_high() for _ in range(3)]
    full = monitor(periods, 0.02, previous=_high())
    mixed = monitor(periods, 0.02, previous=_high(), first_bet=FIRST_BET_HALF_MIX)
    assert full.first_bet == FIRST_BET_FULL and mixed.first_bet == FIRST_BET_HALF_MIX
    assert full.bets == mixed.bets and full.bets[0]
    # The rate is back to normal: the full bet loses, the mix loses at most log 2.
    assert full.log_evalues[0] < -math.log(2) < mixed.log_evalues[0] < 0
    assert mixed.log_evalues[0] == pytest.approx(
        half_mix_log_evalue(full.log_evalues[0])
    )
    assert full.log_evalues[1:] == mixed.log_evalues[1:]
    assert mixed.alert_period is not None
    assert full.alert_period is None or mixed.alert_period <= full.alert_period
    # The lower bound uses the mixed e-value at every m, and stays monotone.
    assert all(b2 >= b1 for b1, b2 in itertools.pairwise(mixed.lower_bounds))
    assert mixed.lower_bounds[mixed.alert_period] >= 0.02
    # No previous period: period 0 bets nothing under either rule.
    a = monitor(periods, 0.02, first_bet=FIRST_BET_HALF_MIX)
    assert a.log_evalues == monitor(periods, 0.02).log_evalues
    # A rate that stays high: the mix still wins on the first period.
    high = monitor([_high()], 0.02, previous=_high(), first_bet=FIRST_BET_HALF_MIX)
    high_full = monitor([_high()], 0.02, previous=_high())
    assert high.log_evalues[0] >= high_full.log_evalues[0] - math.log(2) > 0
    with pytest.raises(ValueError):
        monitor(periods, 0.02, first_bet="other")


def test_monitor_refuses_bad_settings() -> None:
    with pytest.raises(ValueError, match="alpha"):
        monitor([_quiet(0)], 0.02, 0.0)
    with pytest.raises(ValueError, match="multiple"):
        monitor([_quiet(0)], 0.0201)
    with pytest.raises(ValueError, match="tolerance"):
        monitor([_quiet(0)], 0.0)
    check_settings(0.02, 0.05)
    with pytest.raises(ValueError, match="grid_step"):
        check_settings(0.02, 0.05, 0.5)
    with pytest.raises(ValueError):
        PeriodCounts((10,), (11,), (0,))
    with pytest.raises(ValueError):
        PeriodCounts((10,), (5,), (6,))


def test_period_estimate() -> None:
    assert PeriodCounts((90, 10), (9, 5), (0, 1)).estimate() == pytest.approx(0.02)
    assert PeriodCounts((90, 10), (9, 0), (0, 0)).estimate() is None


def test_false_alarms_at_the_boundary_stay_below_alpha() -> None:
    """A short Monte Carlo check (the full grid is in sequential.md)."""
    rng = np.random.default_rng(20261215)
    sizes, ks, ns = (9_000, 900, 100), (60, 120, 20), (150, 200, 50)  # rate exactly 2%
    alarms = 0
    reps = 300
    for _ in range(reps):
        periods = [
            PeriodCounts(
                sizes,
                ns,
                tuple(
                    int(rng.hypergeometric(k, big - k, n))
                    for k, big, n in zip(ks, sizes, ns, strict=True)
                ),
            )
            for _ in range(30)
        ]
        alarms += monitor(
            periods, 0.02, 0.05, lower_bounds=False, stop_at_alert=True
        ).alert
    assert alarms / reps <= 0.05 + 2 * math.sqrt(0.05 * 0.95 / reps)


def test_sequence_alpha_follows_the_schedule() -> None:
    assert sequence_alpha(0.05, 1) == pytest.approx(0.05 * 6 / math.pi**2)
    assert sequence_alpha(0.05, 2) == pytest.approx(0.05 * 6 / math.pi**2 / 4)
    assert sequence_alpha(0.05, 3) == pytest.approx(0.05 * 6 / math.pi**2 / 9)
    alphas = [sequence_alpha(0.05, k) for k in range(1, 50)]
    assert all(a > b for a, b in itertools.pairwise(alphas))


def test_sequence_alpha_spent_stays_below_alpha_and_tends_to_it() -> None:
    for alpha in (0.01, 0.05, 0.2):
        spent = [sequence_alpha_spent(alpha, k) for k in (1, 2, 3, 10, 100, 10_000)]
        assert all(s < alpha for s in spent)
        assert all(a < b for a, b in itertools.pairwise(spent))
        assert spent[0] == pytest.approx(sequence_alpha(alpha, 1))
        assert spent[-1] == pytest.approx(alpha, rel=1e-4)
        assert sequence_alpha_spent(alpha, 3) == pytest.approx(
            sum(sequence_alpha(alpha, k) for k in (1, 2, 3))
        )


def test_lifetime_bound_is_alpha_on_the_schedule() -> None:
    assert lifetime_false_alert_bound([], 0.05) == pytest.approx(0.05)
    given = [sequence_alpha(0.05, k) for k in (1, 2, 3)]
    assert lifetime_false_alert_bound(given, 0.05) == pytest.approx(0.05)


def test_lifetime_bound_counts_sequences_run_at_a_full_alpha() -> None:
    # Two sequences at a full 0.05 each (before spending), then the schedule.
    bound = lifetime_false_alert_bound([0.05, 0.05], 0.05)
    assert bound == pytest.approx(0.1 + 0.05 - sequence_alpha_spent(0.05, 2))
    assert bound > 0.1
    # A lower alpha after one scheduled sequence: what is left is at the new alpha.
    lower = lifetime_false_alert_bound([sequence_alpha(0.05, 1)], 0.02)
    assert lower == pytest.approx(sequence_alpha(0.05, 1) + 0.02 * (1 - 6 / math.pi**2))
    assert lower < 0.05


def test_spending_refuses_bad_input() -> None:
    bad = ((0.0, 1), (1.0, 1), (0.05, 0), (0.05, -1), (0.05, 1.0), (0.05, True))
    for alpha, k in bad:
        with pytest.raises(ValueError):
            sequence_alpha(alpha, k)
        with pytest.raises(ValueError):
            sequence_alpha_spent(alpha, k)
    with pytest.raises(ValueError):
        lifetime_false_alert_bound([0.05], 1.0)
    with pytest.raises(ValueError):
        lifetime_false_alert_bound([0.0], 0.05)


def test_lifetime_false_alarms_with_forced_restarts_stay_below_alpha() -> None:
    """Five sequences of 20 periods each, the rate exactly at the tolerance, each run
    at its scheduled alpha, with a lifetime alpha of 0.5. The e-process is
    conservative, so false alerts stay rare even then. A short Monte Carlo check;
    the full grid is in sequential.md."""
    rng = np.random.default_rng(20261216)
    sizes, ks, ns = (9_000, 900, 100), (60, 120, 20), (150, 200, 50)  # rate exactly 2%
    alpha, reps = 0.5, 300
    any_alarm = 0
    for _ in range(reps):
        alarmed = False
        for k in range(1, 6):
            periods = [
                PeriodCounts(
                    sizes,
                    ns,
                    tuple(
                        int(rng.hypergeometric(kk, big - kk, n))
                        for kk, big, n in zip(ks, sizes, ns, strict=True)
                    ),
                )
                for _ in range(20)
            ]
            # The first bet comes from an earlier frame well above the tolerance, as
            # after a real alert: the hardest start for the new sequence.
            alerting = PeriodCounts(sizes, ns, (9, 30, 15))
            res = monitor(
                periods,
                0.02,
                sequence_alpha(alpha, k),
                previous=alerting,
                lower_bounds=False,
                stop_at_alert=True,
            )
            alarmed |= res.alert
        any_alarm += alarmed
    assert any_alarm / reps <= alpha + 2 * math.sqrt(alpha * (1 - alpha) / reps)


def _sim_module():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "sequential_sim.py"
    spec = importlib.util.spec_from_file_location("sequential_sim", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sequential_sim"] = mod  # dataclasses look the module up
    spec.loader.exec_module(mod)
    return mod


def test_restart_simulation_helpers() -> None:
    sim = _sim_module()
    assert sim.rule_alpha("alpha each", 3) == sim.ALPHA
    assert sim.rule_alpha("spending", 2) == pytest.approx(sequence_alpha(sim.ALPHA, 2))
    with pytest.raises(ValueError):
        sim.rule_alpha("other", 1)
    assert sim.first_crossing([0.0, 1.0, 3.5, 2.0], 3.0) == 2
    assert sim.first_crossing([0.0, 1.0], 3.0) is None


def test_delay_quantiles_count_missed_runs_as_beyond_the_horizon() -> None:
    sim = _sim_module()
    # 10 runs, 7 caught at 1..7 periods, 3 not caught within 40. Over all runs the
    # median sits between the 5th and 6th fastest (5.5); over caught runs only it
    # would be 4, which is the old, too-fast figure.
    d = sim.Detection(
        0.01, 0.03, 0.02, "noisy", reps=10, early_alarms=0,
        delays=(1, 2, 3, 4, 5, 6, 7), reviews=(400, 800, 1200, 1600, 2000, 2400, 2800),
        horizon=40,
    )  # fmt: skip
    assert sim.delay_quantile(d.delays, 0.5, d.reps) == pytest.approx(5.5)
    assert d.pct(0.5, d.delays) == "6"  # 5.5 rounds to even
    assert d.pct(0.9, d.delays) == ">40"
    assert d.pct(0.5, d.reviews, " periods") == "2200"
    assert d.pct(0.9, d.reviews, " periods") == ">40 periods"
    # Agrees with np.quantile on all runs whenever the quantile is a caught run.
    rng = np.random.default_rng(3)
    for _ in range(200):
        reps = int(rng.integers(1, 40))
        size = int(rng.integers(0, reps + 1))
        caught = sorted(int(x) for x in rng.integers(1, 41, size))
        padded = caught + [10**9] * (reps - len(caught))
        for q in (0.1, 0.5, 0.9):
            v = sim.delay_quantile(caught, q, reps)
            exact = float(np.quantile(padded, q))
            assert (v is None) == (exact > 40)
            assert v is None or v == pytest.approx(exact)
    with pytest.raises(ValueError):
        sim.delay_quantile([1, 2, 3], 0.5, 2)
    # The by-sequence table uses the same rule.
    s = sim.SequenceDelay(
        0.01, 0.03, 0.02, "noisy", 10, 40,
        {("spending", 1): [*range(1, 8), None, None, None]}, {("spending", 1): 0},
    )  # fmt: skip
    assert s.median(("spending", 1)) == "5.5"


def test_restart_simulation_runs_small() -> None:
    sim = _sim_module()
    cyc = sim.lifetime_cycles("at", "accurate", "spending", cycles=2, stretch=3, reps=3)
    assert cyc.false_runs == 0 and set(cyc.sequences) <= {1, 2}
    forced = sim.lifetime_forced("noisy", sequences=2, stretch=3, reps=3)
    assert [f.rule for f in forced] == list(sim.RULES)
    assert all(f.false_runs == 0 for f in forced)
    d = sim.detection_by_sequence(0.01, 0.06, 0.02, "accurate", horizon=5, reps=3)
    for key in sim.SEQUENCE_KEYS:
        assert len(d.delays[key]) == 3 and d.early[key] == 0
    # A higher threshold can never alert sooner on the same frames.
    for k in (1, 2):
        for a, b in zip(
            d.delays[("alpha each", k)], d.delays[("spending", k)], strict=True
        ):
            assert b is None or (a is not None and a <= b)
    text = sim.restart_report([cyc, *forced], [d])
    assert "whole life of a monitor" in text and "detection delay by sequence" in text


# Rises not detected within 10 periods in at least 95% of runs (pinned, so a
# change in which cases are slow breaks the build). See sequential.md.
SLOW_RISES = {
    (0.01, 0.03, "noisy"),
    (0.01, 0.03, "biased"),
    (0.05, 0.08, "noisy"),
    (0.05, 0.08, "biased"),
}


@pytest.mark.slow
def test_simulation_grid() -> None:
    sim = _sim_module()
    reps = 500
    for f in sim.null_scenarios(reps, 20261215):
        assert f.rate <= sim.ALPHA + sim.mc_band(reps), f
    slow = set()
    for d in sim.rise_scenarios(reps, 20261215):
        assert d.early_alarms <= reps * (sim.ALPHA + sim.mc_band(reps)), d
        if d.share_within(10) < 0.95:
            slow.add((d.base, d.risen, d.judge))
    assert slow == SLOW_RISES
    lifetimes, by_sequence = sim.restart_scenarios(reps, 20261215)
    for f in lifetimes:
        assert f.rate <= sim.ALPHA + sim.mc_band(reps), f
    for d in by_sequence:
        assert max(d.early.values()) <= reps * (sim.ALPHA + sim.mc_band(reps)), d
        if d.judge == "accurate" and d.risen >= 2 * d.tolerance:
            assert all(d.median(key) == "1" for key in sim.SEQUENCE_KEYS), d
