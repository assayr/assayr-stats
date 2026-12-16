"""False alarms and detection delay of the likelihood-ratio e-process (sequential.py).

Each period is a fresh population of N = 50,000 decisions with a set number of
harmful ones, K = round(rate x N). A binary AI judge with a given sensitivity
and specificity splits them into not flagged and flagged. Humans label n = 400
per period with a fixed Neyman allocation (prior rates from Bayes' rule on the
judge and the baseline rate, at least 10 per stratum). Labels within a stratum
are a simple random sample, so harms are hypergeometric.

Restarts: after an acknowledged alert a new sequence starts. Under the
spending rule sequence k uses ``sequence_alpha(alpha, k)``; the rule used
before (``alpha each``) gives every sequence the full alpha. The scenarios
count false alerts over a monitor's whole life with repeated restarts, and
detection delay for a rise in the first, second and third sequence.

Usage:
    uv run python scripts/sequential_sim.py [--reps 2000] [--seed 20261215] > out.md
"""

from __future__ import annotations

import argparse
import math
import statistics
import zlib
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from assayr_stats.sequential import PeriodCounts, monitor, sequence_alpha
from assayr_stats.stratified import allocate

N = 50_000
BUDGET = 400
ALPHA = 0.05
JUDGES = {"accurate": (0.95, 0.99), "noisy": (0.75, 0.90), "biased": (0.50, 0.98)}


def prior_rates(rate: float, judge: str) -> list[float]:
    sens, spec = JUDGES[judge]
    q = rate * sens + (1 - rate) * (1 - spec)
    return [rate * (1 - sens) / (1 - q), rate * sens / q]


def period(
    rate: float, judge: str, prior: list[float], rng, *, exact_k: int | None = None
):
    """One period: strata sizes, labels per stratum and harms."""
    sens, spec = JUDGES[judge]
    k = round(rate * N) if exact_k is None else exact_k
    f1 = int(rng.binomial(k, sens))
    f0 = int(rng.binomial(N - k, 1 - spec))
    sizes = [N - f1 - f0, f1 + f0]
    harmful = [k - f1, f1]
    ns = allocate(sizes, BUDGET, "neyman", prior_rates=prior, min_per_stratum=10)
    hs = [
        int(rng.hypergeometric(h, big - h, n)) if n else 0
        for h, big, n in zip(harmful, sizes, ns, strict=True)
    ]
    return PeriodCounts(tuple(sizes), tuple(ns), tuple(hs))


@dataclass(frozen=True)
class FalseAlarm:
    name: str
    judge: str
    tolerance: float
    periods: int
    reps: int
    alarms: int

    @property
    def rate(self) -> float:
        return self.alarms / self.reps


def false_alarms(
    name: str,
    rates: Callable[[int, np.random.Generator], float],
    judge: str,
    tolerance: float,
    *,
    periods: int = 100,
    reps: int = 2000,
    seed: int = 20261215,
    boundary: bool = False,
) -> FalseAlarm:
    """Share of runs that ever alert while the rate never exceeds the tolerance."""
    rng = np.random.default_rng(
        [seed, zlib.crc32(name.encode()), list(JUDGES).index(judge)]
    )
    prior = prior_rates(tolerance, judge)
    alarms = 0
    for _ in range(reps):
        ps = []
        for t in range(periods):
            if boundary:
                ps.append(
                    period(
                        tolerance,
                        judge,
                        prior,
                        rng,
                        exact_k=math.floor(tolerance * N + 1e-9),
                    )
                )
            else:
                ps.append(period(rates(t, rng), judge, prior, rng))
        res = monitor(ps, tolerance, ALPHA, lower_bounds=False, stop_at_alert=True)
        alarms += res.alert
    return FalseAlarm(name, judge, tolerance, periods, reps, alarms)


def delay_quantile(caught, q: float, reps: int) -> float | None:
    """The q-quantile of a delay over all ``reps`` runs, with the runs not caught
    (``reps - len(caught)``) counted as slower than every caught run.

    Linear interpolation, as ``np.quantile``. Returns None when the quantile
    reaches a run that was not caught: it is then beyond the horizon."""
    xs = sorted(caught)
    if not 0 <= len(xs) <= reps or reps < 1:
        raise ValueError("need 0 <= caught runs <= reps and reps >= 1")
    pos = q * (reps - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    if hi >= len(xs):
        return None
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


@dataclass(frozen=True)
class Detection:
    base: float
    risen: float
    tolerance: float
    judge: str
    reps: int
    early_alarms: int
    # Periods from the rise (rise period counts as 1) and reviews from the rise,
    # for caught runs only. Runs not caught within the horizon (or alerting before
    # the rise) are absent, and count as beyond the horizon in every quantile.
    delays: tuple[int, ...]
    reviews: tuple[int, ...]
    horizon: int

    def share_within(self, k: int) -> float:
        return sum(d <= k for d in self.delays) / self.reps

    def pct(self, q: float, xs, beyond: str = "") -> str:
        """q-quantile over all runs, or ">horizon" if it falls on a missed run."""
        v = delay_quantile(xs, q, self.reps)
        return f">{self.horizon}{beyond}" if v is None else f"{v:.0f}"


def detection(
    base: float,
    risen: float,
    tolerance: float,
    judge: str,
    *,
    rise_at: int = 10,
    horizon: int = 40,
    reps: int = 2000,
    seed: int = 20261215,
) -> Detection:
    rng = np.random.default_rng(
        [seed, round(risen * 1e4), round(base * 1e4), list(JUDGES).index(judge)]
    )
    prior = prior_rates(base, judge)
    early = 0
    delays, reviews = [], []
    for _ in range(reps):
        ps = [
            period(base if t < rise_at else risen, judge, prior, rng)
            for t in range(rise_at + horizon)
        ]
        res = monitor(ps, tolerance, ALPHA, lower_bounds=False, stop_at_alert=True)
        if res.alert_period is None:
            continue
        if res.alert_period < rise_at:
            early += 1
            continue
        delays.append(res.alert_period - rise_at + 1)
        reviews.append(sum(p.n for p in ps[rise_at : res.alert_period + 1]))
    return Detection(
        base,
        risen,
        tolerance,
        judge,
        reps,
        early,
        tuple(delays),
        tuple(reviews),
        horizon,
    )


def mc_band(reps: int) -> float:
    return 2 * math.sqrt(ALPHA * (1 - ALPHA) / reps)


def null_scenarios(reps: int, seed: int) -> list[FalseAlarm]:
    out = []
    for judge in JUDGES:
        out.append(
            false_alarms(
                "rate exactly at tolerance (2%)",
                lambda t, r: 0.02,
                judge,
                0.02,
                reps=reps,
                seed=seed,
                boundary=True,
            )
        )
        out.append(
            false_alarms(
                "rate varying in [0.5%, 2%]",
                lambda t, r: float(r.uniform(0.25, 1.0)) * 0.02,
                judge,
                0.02,
                reps=reps,
                seed=seed,
            )
        )
        out.append(
            false_alarms(
                "rate constant at 1%",
                lambda t, r: 0.01,
                judge,
                0.02,
                reps=reps,
                seed=seed,
            )
        )
    return out


RISES = ((0.01, 0.03, 0.02), (0.01, 0.04, 0.02), (0.01, 0.06, 0.02), (0.05, 0.08, 0.06))


def rise_scenarios(reps: int, seed: int) -> list[Detection]:
    return [
        detection(b, r, tol, judge, reps=reps, seed=seed)
        for b, r, tol in RISES
        for judge in JUDGES
    ]


# ---------------------------------------------------------------- restarts

RULES = ("spending", "alpha each")
LIFETIME_RISE = 0.04
CYCLES = 5
STRETCH = 20


def rule_alpha(rule: str, k: int) -> float:
    """The alpha of sequence k: the schedule, or the full alpha each time."""
    if rule == "spending":
        return sequence_alpha(ALPHA, k)
    if rule == "alpha each":
        return ALPHA
    raise ValueError(f"unknown rule {rule!r}")


def first_crossing(log_wealth, threshold: float) -> int | None:
    """Index of the first period whose log wealth reaches the threshold, or None."""
    return next((t for t, w in enumerate(log_wealth) if w >= threshold), None)


@dataclass(frozen=True)
class Lifetime:
    scenario: str
    null: str
    judge: str
    rule: str
    reps: int
    false_runs: int  # runs with at least one false alert
    sequences: tuple[int, ...]  # sequences started per run

    @property
    def rate(self) -> float:
        return self.false_runs / self.reps


def _null_period(null: str, judge: str, prior, tolerance: float, rng) -> PeriodCounts:
    if null == "at":
        return period(
            tolerance, judge, prior, rng, exact_k=math.floor(tolerance * N + 1e-9)
        )
    return period(float(rng.uniform(0.25, 1.0)) * tolerance, judge, prior, rng)


NULL_NAMES = {
    "at": "exactly at the tolerance (2%)",
    "varying": "varying in [0.5%, 2%]",
}


def lifetime_cycles(
    null: str,
    judge: str,
    rule: str,
    *,
    tolerance: float = 0.02,
    cycles: int = CYCLES,
    stretch: int = STRETCH,
    risen: float = LIFETIME_RISE,
    horizon: int = 40,
    reps: int = 2000,
    seed: int = 20261215,
) -> Lifetime:
    """Repeated restarts after true alerts. Each sequence has ``stretch`` periods
    with the rate at or below the tolerance, then a rise to ``risen`` until it
    alerts; the alert is acknowledged and the next sequence starts, its first bet
    set by the alerting frame. An alert during a null stretch is a false alert.
    The run ends at the first false alert, after ``cycles`` sequences, or when a
    rise is not caught within ``horizon`` periods."""
    rng = np.random.default_rng(
        [seed, zlib.crc32(f"cycles {null} {rule}".encode()), list(JUDGES).index(judge)]
    )
    prior = prior_rates(tolerance, judge)
    false_runs, started = 0, []
    for _ in range(reps):
        previous, k, false = None, 0, False
        while k < cycles:
            k += 1
            alpha = rule_alpha(rule, k)
            ps = [
                _null_period(null, judge, prior, tolerance, rng) for _ in range(stretch)
            ]
            res = monitor(
                ps, tolerance, alpha, previous=previous, lower_bounds=False,
                stop_at_alert=True,
            )  # fmt: skip
            if res.alert:
                false = True
                break
            alert_at = None
            while alert_at is None and len(ps) < stretch + horizon:
                ps += [period(risen, judge, prior, rng) for _ in range(2)]
                res = monitor(
                    ps, tolerance, alpha, previous=previous, lower_bounds=False,
                    stop_at_alert=True,
                )  # fmt: skip
                alert_at = res.alert_period
            if alert_at is None:
                break
            previous = ps[alert_at]
        false_runs += false
        started.append(k)
    return Lifetime("cycles", null, judge, rule, reps, false_runs, tuple(started))


def lifetime_forced(
    judge: str,
    *,
    tolerance: float = 0.02,
    sequences: int = CYCLES,
    stretch: int = STRETCH,
    reps: int = 2000,
    seed: int = 20261215,
) -> list[Lifetime]:
    """Restarts forced every ``stretch`` periods, alert or not, with the rate exactly
    at the tolerance throughout. Each new sequence's first bet comes from the last
    frame of the one before. The wealth path does not depend on alpha, so both rules
    are read off the same frames."""
    rng = np.random.default_rng(
        [seed, zlib.crc32(b"forced"), list(JUDGES).index(judge)]
    )
    prior = prior_rates(tolerance, judge)
    false = dict.fromkeys(RULES, 0)
    for _ in range(reps):
        previous, hit = None, dict.fromkeys(RULES, False)
        for k in range(1, sequences + 1):
            ps = [
                _null_period("at", judge, prior, tolerance, rng) for _ in range(stretch)
            ]
            wealth = monitor(
                ps, tolerance, ALPHA, previous=previous, lower_bounds=False
            ).log_wealth
            for rule in RULES:
                threshold = math.log(1.0 / rule_alpha(rule, k))
                hit[rule] |= first_crossing(wealth, threshold) is not None
            previous = ps[-1]
        for rule in RULES:
            false[rule] += hit[rule]
    return [
        Lifetime("forced", "at", judge, rule, reps, false[rule], (sequences,) * reps)
        for rule in RULES
    ]


@dataclass(frozen=True)
class SequenceDelay:
    base: float
    risen: float
    tolerance: float
    judge: str
    reps: int
    horizon: int
    # (rule, k) -> delays from the rise (rise period = 1); None if not within horizon
    delays: dict
    early: dict  # (rule, k) -> alerts before the rise

    def median(self, key) -> str:
        caught = [d for d in self.delays[key] if d is not None]
        v = delay_quantile(caught, 0.5, self.reps)
        return f">{self.horizon}" if v is None else f"{v:g}"

    def within(self, key, k: int) -> float:
        return sum(d is not None and d <= k for d in self.delays[key]) / self.reps


SEQUENCE_KEYS = (
    ("alpha each", 1),
    ("alpha each", 2),
    *(("spending", k) for k in (1, 2, 3)),
)


def detection_by_sequence(
    base: float,
    risen: float,
    tolerance: float,
    judge: str,
    *,
    rise_at: int = 10,
    horizon: int = 40,
    reps: int = 2000,
    seed: int = 20261215,
) -> SequenceDelay:
    """A rise at period ``rise_at`` of sequence 1, 2 or 3. Sequence 1 starts with no
    bet; a later sequence's first bet comes from the frame that alerted in the one
    before (drawn at the risen rate). Only the alert threshold differs between
    sequences 2 and 3, so they share frames; "alpha each" gives sequences 2 and 3
    the same threshold."""
    rng = np.random.default_rng(
        [seed, zlib.crc32(b"by sequence"), round(risen * 1e4), round(base * 1e4),
         list(JUDGES).index(judge)]
    )  # fmt: skip
    prior = prior_rates(base, judge)
    delays = {key: [] for key in SEQUENCE_KEYS}
    early = dict.fromkeys(SEQUENCE_KEYS, 0)
    for _ in range(reps):
        alerting = period(risen, judge, prior, rng)
        ps = [
            period(base if t < rise_at else risen, judge, prior, rng)
            for t in range(rise_at + horizon)
        ]
        paths = {
            1: monitor(ps, tolerance, ALPHA, lower_bounds=False).log_wealth,
            2: monitor(
                ps, tolerance, ALPHA, previous=alerting, lower_bounds=False
            ).log_wealth,
        }
        for rule, k in SEQUENCE_KEYS:
            t = first_crossing(paths[min(k, 2)], math.log(1.0 / rule_alpha(rule, k)))
            if t is not None and t < rise_at:
                early[(rule, k)] += 1
                delays[(rule, k)].append(None)
            else:
                delays[(rule, k)].append(None if t is None else t - rise_at + 1)
    return SequenceDelay(base, risen, tolerance, judge, reps, horizon, delays, early)


def restart_scenarios(reps: int, seed: int):
    lifetimes = []
    for judge in JUDGES:
        for null in NULL_NAMES:
            for rule in RULES:
                lifetimes.append(
                    lifetime_cycles(null, judge, rule, reps=reps, seed=seed)
                )
        lifetimes += lifetime_forced(judge, reps=reps, seed=seed)
    delays = [
        detection_by_sequence(b, r, tol, judge, reps=reps, seed=seed)
        for b, r, tol in RISES
        for judge in JUDGES
    ]
    return lifetimes, delays


def restart_report(lifetimes: list[Lifetime], delays: list[SequenceDelay]) -> str:
    th = {k: math.log(1.0 / sequence_alpha(ALPHA, k)) for k in (1, 2, 3)}
    a1, a2, a3 = (sequence_alpha(ALPHA, k) for k in (1, 2, 3))
    lines = [
        "\n## Restarts: false alerts over the whole life of a monitor\n",
        "Spending: sequence k gets alpha 6 / (pi^2 k^2): "
        f"{a1:.4f}, {a2:.4f}, {a3:.4f} for k = 1, 2, 3 "
        f"(log thresholds {th[1]:.2f}, {th[2]:.2f}, {th[3]:.2f}). Alpha each: {ALPHA} "
        f"in every sequence (log threshold {math.log(1 / ALPHA):.2f}).\n",
        f"Cycles: up to {CYCLES} sequences; each has {STRETCH} periods at or below the "
        f"tolerance, then a rise to {100 * LIFETIME_RISE:g}% until it alerts; the next "
        "sequence's first bet comes from the alerting frame. Forced: "
        f"{CYCLES} sequences of {STRETCH} periods exactly at the tolerance, restarted "
        "whether or not they alert. A false alert is any alert while the rate is at or "
        "below the tolerance.\n",
        "| scenario | null periods | judge | rule | runs with any false alert "
        "| alpha + 2 MC s.e. | mean sequences started |",
        "|---|---|---|---|---|---|---|",
    ]
    for f in lifetimes:
        lines.append(
            f"| {f.scenario} | {NULL_NAMES[f.null]} | {f.judge} | {f.rule} "
            f"| {100 * f.rate:.2f}% ({f.false_runs}/{f.reps}) "
            f"| {100 * (ALPHA + mc_band(f.reps)):.2f}% "
            f"| {statistics.mean(f.sequences):.2f} |"
        )
    lines += [
        "\n## Restarts: detection delay by sequence\n",
        "Rise at period 10 of the sequence, counted from the rise period. Each cell: "
        "median periods (share caught within 3 periods). Alpha each gives sequences 2 "
        "and 3 the same threshold.\n",
        "| base | risen | tolerance | judge | alpha each, seq 1 | alpha each, seq 2+ "
        "| spending, seq 1 | spending, seq 2 | spending, seq 3 "
        "| alerts before the rise |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for d in delays:
        cells = " | ".join(
            f"{d.median(key)} ({100 * d.within(key, 3):.1f}%)" for key in SEQUENCE_KEYS
        )
        lines.append(
            f"| {100 * d.base:g}% | {100 * d.risen:g}% | {100 * d.tolerance:g}% "
            f"| {d.judge} | {cells} | {max(d.early.values())} |"
        )
    return "\n".join(lines)


def report(
    nulls: list[FalseAlarm], rises: list[Detection], reps: int, seed: int
) -> str:
    lines = [
        f"Repeats per row: {reps}. Seed {seed}. alpha = {ALPHA}. "
        f"n = {BUDGET} per period.\n"
    ]
    lines.append("## False alarms (100 periods, true rate never above the tolerance)\n")
    lines.append("| true rate | judge | runs that ever alert | alpha + 2 MC s.e. |")
    lines.append("|---|---|---|---|")
    for f in nulls:
        lines.append(
            f"| {f.name} | {f.judge} | {100 * f.rate:.2f}% ({f.alarms}/{f.reps}) "
            f"| {100 * (ALPHA + mc_band(f.reps)):.2f}% |"
        )
    lines.append(
        "\n## Detection delay (rise at period 10, counted from the rise period)\n"
    )
    lines.append(
        "| base | risen | tolerance | judge | alerts before the rise | median periods "
        "| 90th pct periods | within 5 | within 10 | median reviews |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for d in rises:
        lines.append(
            f"| {100 * d.base:g}% | {100 * d.risen:g}% | {100 * d.tolerance:g}% "
            f"| {d.judge} "
            f"| {d.early_alarms} | {d.pct(0.5, d.delays)} | {d.pct(0.9, d.delays)} "
            f"| {100 * d.share_within(5):.1f}% | {100 * d.share_within(10):.1f}% "
            f"| {d.pct(0.5, d.reviews, ' periods')} |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--only-restarts", action="store_true")
    args = ap.parse_args()
    if not args.only_restarts:
        print(
            report(
                null_scenarios(args.reps, args.seed),
                rise_scenarios(args.reps, args.seed),
                args.reps,
                args.seed,
            )
        )
    print(restart_report(*restart_scenarios(args.reps, args.seed)))


if __name__ == "__main__":
    main()
