"""False alarms and detection delay of the likelihood-ratio e-process (sequential.py).

Each period is a fresh population of N = 50,000 decisions with a set number of
harmful ones, K = round(rate x N). A binary AI judge with a given sensitivity
and specificity splits them into not flagged and flagged. Humans label n = 400
per period with a fixed Neyman allocation (prior rates from Bayes' rule on the
judge and the baseline rate, at least 10 per stratum). Labels within a stratum
are a simple random sample, so harms are hypergeometric.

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

from assayr_stats.sequential import PeriodCounts, monitor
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


@dataclass(frozen=True)
class Detection:
    base: float
    risen: float
    tolerance: float
    judge: str
    reps: int
    early_alarms: int
    delays: tuple[
        int, ...
    ]  # periods from the rise (rise period counts as 1); missed runs absent
    reviews: tuple[int, ...]
    horizon: int

    def share_within(self, k: int) -> float:
        return sum(d <= k for d in self.delays) / self.reps

    def pct(self, q: float, xs) -> str:
        if len(xs) < self.reps * q:
            return f">{self.horizon}"
        return f"{float(np.quantile(xs, q)):.0f}"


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
            f"| {round(statistics.median(d.reviews)) if d.reviews else '-'} |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261215)
    args = ap.parse_args()
    print(
        report(
            null_scenarios(args.reps, args.seed),
            rise_scenarios(args.reps, args.seed),
            args.reps,
            args.seed,
        )
    )


if __name__ == "__main__":
    main()
