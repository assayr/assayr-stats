# Classical estimator: coverage and width

Checks `assayr_stats.classical` on synthetic Bernoulli data: simple random
samples of 0/1 human labels at true harm rates of 1%, 5% and 20%, with sample
sizes of 100, 400 and 1,000. All intervals are nominal 95%. The pass floor is
93% coverage (TRL 6 criterion 1).

- **Exact coverage** sums the Binomial(n, p) probability of every outcome whose
  interval contains the true rate. It has no Monte Carlo error, so the pass or
  fail call is made on it.
- **Simulated coverage** and **mean width** come from 2,000 repeated samples
  per cell (seed 20261214). The Monte Carlo standard error is about 0.5
  percentage points, so a single simulation can put a cell on the wrong side of
  93% (see Wald at 5%, n=400). The tests check that simulation agrees with exact
  coverage within 4 standard errors.

## Findings

- **Wald falls short in 5 of 9 cells**, all of them rare rates: 1% at every
  size (63.3%, 90.7%, 92.7%) and 5% at n=100 and n=400 (87.7%, 92.7%). At 1%
  and n=100 it covers less than two thirds of the time. Use it only as a
  baseline.
- **Wilson falls short in 1 of 9 cells**: 1% at n=100, at 92.1%. With one
  expected harm no normal-based score interval holds its level. It is 93.2% at
  1% and n=400, which is close to the floor.
- **Wilson with continuity correction (`wilson_cc`) meets the floor in all 9
  cells** (95.6% to 98.2%). It costs 2% to 18% more width than Wilson, most at
  small n and rare rates.

Recommendation: use `wilson_cc` when fewer than about 5 harms are expected in
the sample; `wilson` otherwise.

## Table

| rate | n | method | exact coverage | simulated coverage | mean width |
|---|---|---|---|---|---|
| 1% | 100 | wald | 63.3% **<93%** | 62.3% | 0.0247 |
| 1% | 100 | wilson | 92.1% **<93%** | 92.2% | 0.0509 |
| 1% | 100 | wilson_cc | 98.2% | 98.5% | 0.0601 |
| 1% | 400 | wald | 90.7% **<93%** | 90.6% | 0.0181 |
| 1% | 400 | wilson | 93.2% | 93.4% | 0.0210 |
| 1% | 400 | wilson_cc | 97.9% | 97.9% | 0.0235 |
| 1% | 1000 | wald | 92.7% **<93%** | 92.2% | 0.0122 |
| 1% | 1000 | wilson | 96.4% | 96.0% | 0.0128 |
| 1% | 1000 | wilson_cc | 96.4% | 96.0% | 0.0137 |
| 5% | 100 | wald | 87.7% **<93%** | 88.1% | 0.0818 |
| 5% | 100 | wilson | 96.6% | 97.5% | 0.0886 |
| 5% | 100 | wilson_cc | 96.6% | 97.5% | 0.0981 |
| 5% | 400 | wald | 92.7% **<93%** | 93.2% | 0.0425 |
| 5% | 400 | wilson | 95.0% | 94.9% | 0.0431 |
| 5% | 400 | wilson_cc | 97.2% | 96.9% | 0.0456 |
| 5% | 1000 | wald | 94.2% | 94.1% | 0.0270 |
| 5% | 1000 | wilson | 95.0% | 95.3% | 0.0271 |
| 5% | 1000 | wilson_cc | 96.5% | 96.7% | 0.0281 |
| 20% | 100 | wald | 93.3% | 93.8% | 0.1559 |
| 20% | 100 | wilson | 94.1% | 93.8% | 0.1546 |
| 20% | 100 | wilson_cc | 96.7% | 96.2% | 0.1642 |
| 20% | 400 | wald | 94.6% | 94.0% | 0.0782 |
| 20% | 400 | wilson | 94.8% | 94.3% | 0.0780 |
| 20% | 400 | wilson_cc | 96.1% | 95.8% | 0.0805 |
| 20% | 1000 | wald | 94.7% | 94.5% | 0.0495 |
| 20% | 1000 | wilson | 94.7% | 94.5% | 0.0495 |
| 20% | 1000 | wilson_cc | 95.6% | 95.3% | 0.0505 |

## Regenerate

```sh
uv run python scripts/coverage_classical.py --reps 2000 --seed 20261214
```

The pinned pass and shortfall cells are tested in `tests/test_classical.py`.
