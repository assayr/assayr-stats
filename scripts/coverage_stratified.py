"""Print exact coverage and width for the verdict-stratified estimator.

Usage:
    uv run python scripts/coverage_stratified.py [--ppi-reps 20000] [--seed 20261214]
    uv run python scripts/coverage_stratified.py --match

Data is synthetic, on the same grid as scripts/coverage_ppi.py. N = 50,000
decisions with true harm rate p; a binary judge with the given sensitivity and
specificity splits them into not flagged (stratum 0) and flagged (stratum 1).
Stratum sizes are the expected counts, rounded. Labels within a stratum are
Binomial(n_s, r_s), where r_s is the stratum's harm rate, and coverage is
computed exactly by summing over all per-stratum label counts.

The default run prints the main table, with PPI++ coverage and width from
coverage_ppi.simulate (same seeds as docs/simulations/ppi.md); --ppi-reps 0
skips PPI++. --match prints the reviews needed to match the Wilson width at
n = 1,000. Output is markdown.
"""

import argparse
import sys
from pathlib import Path

from assayr_stats.stratified import ALLOCATIONS, METHODS, allocate, exact_coverage

N = 50_000
RATES = (0.01, 0.05, 0.20)
SIZES = (100, 400, 1000)
JUDGES = {  # name: (sensitivity, specificity)
    "accurate": (0.95, 0.99),
    "noisy": (0.75, 0.90),
    "biased": (0.50, 0.98),
}
FLAGGED_SHARE = 0.5
FLOOR = 0.93


def strata(p: float, judge: str) -> tuple[list[int], list[float]]:
    """Stratum sizes (not flagged, flagged) and their true harm rates."""
    sens, spec = JUDGES[judge]
    q = p * sens + (1 - p) * (1 - spec)
    n1 = round(N * q)
    return [N - n1, n1], [p * (1 - sens) / (1 - q), p * sens / q]


def design(p: float, judge: str, n: int, how: str) -> tuple[list[int], ...]:
    """Stratum sizes, rates and the allocation of n reviews.

    Neyman uses the true stratum rates as an idealised pilot.
    """
    sizes, rates = strata(p, judge)
    ns = allocate(sizes, n, how, prior_rates=rates, flagged_share=FLAGGED_SHARE)
    return sizes, rates, ns


def stratified(p, judge, n, how, method):
    """Exact (coverage, expected width) for one cell."""
    sizes, rates, ns = design(p, judge, n, how)
    cov, width, skipped = exact_coverage(sizes, rates, ns, method=method)
    assert skipped < 1e-9, skipped
    return cov, width, ns


def wilson(p: float, n: int) -> tuple[float, float]:
    """Exact (coverage, expected width) of plain Wilson on a simple random sample."""
    cov, width, _ = exact_coverage([1], [p], [n], method="wilson")
    return cov, width


def ppi_plus_plus(reps: int, seed: int) -> dict:
    """PPI++ (coverage, width) per cell, as in scripts/coverage_ppi.py."""
    if reps == 0:
        return {}
    sys.path.insert(0, str(Path(__file__).parent))
    from coverage_ppi import simulate

    out = {}
    for i, p in enumerate(RATES):
        for j, n in enumerate(SIZES):
            for k, judge in enumerate(JUDGES):
                res, _ = simulate(p, judge, n, reps, seed + 100 * i + 10 * j + k)
                cov, width, _, _ = res["ppi++"]
                out[p, n, judge] = (cov, width)
    return out


def flag(cov: float) -> str:
    return " **<93%**" if cov < FLOOR else ""


def main_table(ppi_reps: int, seed: int) -> None:
    ppi = ppi_plus_plus(ppi_reps, seed)
    print(
        "| rate | n | judge | allocation | method | n flagged | exact coverage "
        "| expected width | Wilson width | width / Wilson | PPI++ coverage "
        "| PPI++ width | width / PPI++ |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for p in RATES:
        for n in SIZES:
            _, ww = wilson(p, n)
            for judge in JUDGES:
                pc, pw = ppi.get((p, n, judge), (float("nan"), float("nan")))
                for how in ALLOCATIONS:
                    for method in METHODS:
                        cov, w, ns = stratified(p, judge, n, how, method)
                        print(
                            f"| {p:.0%} | {n} | {judge} | {how} | {method} "
                            f"| {ns[1]} | {cov:.1%}{flag(cov)} | {w:.4f} "
                            f"| {ww:.4f} | {w / ww:.2f} | {pc:.1%}{flag(pc)} "
                            f"| {pw:.4f} | {w / pw:.2f} |"
                        )


def stays(res, hi, lo, ok):
    """Smallest n such that ok(coverage, width) holds for every n..hi, or None."""
    best = None
    for n in range(hi, lo - 1, -1):
        if not ok(*res[n]):
            break
        best = n
    return best


def match_table(lo: int = 10, hi: int = 1000) -> None:
    """Reviews needed to match the exact Wilson width at n = hi.

    "Width n" is the smallest n from which expected width stays at or below the
    target for every larger n up to hi. "Width and coverage n" also needs
    exact coverage to stay at or above 93% over the same range.
    """
    print(
        "| rate | judge | allocation | method | Wilson width at 1,000 "
        "| reviews to match width | coverage at that n "
        "| reviews for width and >=93% coverage | saving vs 1,000 |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for p in RATES:
        _, target = wilson(p, hi)
        for judge in JUDGES:
            for how in ALLOCATIONS:
                for method in METHODS:
                    res = {
                        n: stratified(p, judge, n, how, method)[:2]
                        for n in range(lo, hi + 1)
                    }
                    n_w = stays(res, hi, lo, lambda c, w, t=target: w <= t)
                    n_both = stays(
                        res, hi, lo, lambda c, w, t=target: w <= t and c >= FLOOR
                    )
                    if n_w is None:
                        print(
                            f"| {p:.0%} | {judge} | {how} | {method} | {target:.4f} "
                            "| none up to 1,000 | - | none up to 1,000 | none |"
                        )
                        continue
                    cov_w = res[n_w][0]
                    both = "none up to 1,000" if n_both is None else str(n_both)
                    saving = "none" if n_both is None else f"{1 - n_both / hi:.0%}"
                    print(
                        f"| {p:.0%} | {judge} | {how} | {method} | {target:.4f} "
                        f"| {n_w} | {cov_w:.1%}{flag(cov_w)} | {both} | {saving} |"
                    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ppi-reps", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--match", action="store_true")
    args = parser.parse_args()
    if args.match:
        match_table()
    else:
        main_table(args.ppi_reps, args.seed)


if __name__ == "__main__":
    main()
