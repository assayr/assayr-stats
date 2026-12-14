"""Print simulated coverage and width for the PPI and PPI++ estimators.

Usage: uv run python scripts/coverage_ppi.py [--reps 20000] [--seed 20261214]

Data is synthetic. N decisions are drawn with true harm rate p; a binary judge
flags each one with the given sensitivity and specificity; humans label a
simple random sample of n. For an iid population the labelled and unlabelled
(label, verdict) cell counts are independent multinomials, so each repeat is
drawn exactly from those counts. Output is a markdown table.
"""

import argparse

import numpy as np

from assayr_stats.classical import wilson_interval
from assayr_stats.ppi import PPISums, ppi_from_sums

N = 50_000
RATES = (0.01, 0.05, 0.20)
SIZES = (100, 400, 1000)
JUDGES = {  # name: (sensitivity, specificity)
    "accurate": (0.95, 0.99),
    "noisy": (0.75, 0.90),
    "biased": (0.50, 0.98),
}
METHODS = {"ppi++": None, "ppi": 1.0}


def cell_probs(p: float, sens: float, spec: float) -> list[float]:
    """Probabilities of (y, f) = (0, 0), (0, 1), (1, 0), (1, 1)."""
    return [(1 - p) * spec, (1 - p) * (1 - spec), p * (1 - sens), p * sens]


def draw_sums(rng, p, sens, spec, n, reps):
    probs = cell_probs(p, sens, spec)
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


def simulate(p, judge, n, reps, seed):
    """Per method: coverage, mean width, median effective n, mean lam.

    Also returns the mean Wilson width on the same labelled samples.
    """
    sens, spec = JUDGES[judge]
    rng = np.random.default_rng(seed)
    stats = {m: [0, 0.0, [], 0.0] for m in METHODS}
    wilson_w = 0.0
    for s in draw_sums(rng, p, sens, spec, n, reps):
        lo, hi = wilson_interval(int(s.sum_y), n)
        wilson_w += hi - lo
        for name, lam in METHODS.items():
            est = ppi_from_sums(s, lam=lam)
            st = stats[name]
            st[0] += est.lower <= p <= est.upper
            st[1] += est.width
            st[2].append(est.effective_n)
            st[3] += est.lam
    out = {
        m: (cov / reps, w / reps, float(np.median(neff)), lam / reps)
        for m, (cov, w, neff, lam) in stats.items()
    }
    return out, wilson_w / reps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20261214)
    args = parser.parse_args()

    print(
        "| rate | n | judge | method | coverage | mean width | Wilson width "
        "| width / Wilson | median effective n | mean lam |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for i, p in enumerate(RATES):
        for j, n in enumerate(SIZES):
            for k, judge in enumerate(JUDGES):
                seed = args.seed + 100 * i + 10 * j + k
                res, ww = simulate(p, judge, n, args.reps, seed)
                for method, (cov, w, neff, lam) in res.items():
                    flag = " **<93%**" if cov < 0.93 else ""
                    print(
                        f"| {p:.0%} | {n} | {judge} | {method} | {cov:.1%}{flag} "
                        f"| {w:.4f} | {ww:.4f} | {w / ww:.2f} | {neff:.0f} "
                        f"| {lam:.2f} |"
                    )


if __name__ == "__main__":
    main()
