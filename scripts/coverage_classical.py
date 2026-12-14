"""Print exact and simulated coverage and width for the classical estimator.

Usage: uv run python scripts/coverage_classical.py [--reps 2000] [--seed 20261214]

Data is synthetic Bernoulli draws from numpy. Output is a markdown table.
"""

import argparse
import math

import numpy as np

from assayr_stats.classical import METHODS, estimate_from_counts

RATES = (0.01, 0.05, 0.20)
SIZES = (100, 400, 1000)


def covers(method: str, k: int, n: int, p: float) -> tuple[bool, float]:
    est = estimate_from_counts(k, n, method=method)
    return est.lower <= p <= est.upper, est.width


def exact(method: str, p: float, n: int) -> tuple[float, float]:
    """Exact coverage and expected width under Binomial(n, p)."""
    cov = width = 0.0
    for k in range(n + 1):
        pmf = math.exp(
            math.lgamma(n + 1)
            - math.lgamma(k + 1)
            - math.lgamma(n - k + 1)
            + k * math.log(p)
            + (n - k) * math.log1p(-p)
        )
        hit, w = covers(method, k, n, p)
        cov += pmf * hit
        width += pmf * w
    return cov, width


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261214)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    print("| rate | n | method | exact coverage | simulated coverage | mean width |")
    print("|---|---|---|---|---|---|")
    for p in RATES:
        for n in SIZES:
            harms = rng.binomial(1, p, size=(args.reps, n)).sum(axis=1)
            for method in METHODS:
                hits = [covers(method, int(k), n, p) for k in harms]
                sim_cov = sum(h for h, _ in hits) / args.reps
                sim_w = sum(w for _, w in hits) / args.reps
                ex_cov, _ = exact(method, p, n)
                flag = " **<93%**" if ex_cov < 0.93 else ""
                print(
                    f"| {p:.0%} | {n} | {method} | {ex_cov:.1%}{flag} "
                    f"| {sim_cov:.1%} | {sim_w:.4f} |"
                )


if __name__ == "__main__":
    main()
