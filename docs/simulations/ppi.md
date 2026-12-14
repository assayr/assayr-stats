# PPI and PPI++ estimator: coverage and width

Checks `assayr_stats.ppi` on synthetic data. N = 50,000 decisions are drawn
with true harm rates of 1%, 5% and 20%. A binary AI judge flags each decision,
and humans label a simple random sample of n = 100, 400 or 1,000. All intervals
are nominal 95%. The pass floor is 93% coverage of the true rate (TRL 6
criterion 1).

| judge | sensitivity | specificity | what it models |
|---|---|---|---|
| accurate | 0.95 | 0.99 | a good judge |
| noisy | 0.75 | 0.90 | errors both ways, many false alarms at rare rates |
| biased | 0.50 | 0.98 | misses half the harms, so its rate is far too low |

- **ppi++** tunes `lam` from the data and clips it to [0, 1] (Angelopoulos,
  Duchi and Zrnic 2023). It is the default.
- **ppi** fixes `lam = 1` (Angelopoulos et al. 2023, Science).
- **Wilson width** is `classical.wilson_interval` on the same labelled sample,
  so the ratio compares like with like.
- **Effective n** is the number of human labels the classical estimator would
  need for the same variance. The table shows the median, because a few
  repeats with a near-zero standard error make the mean meaningless.

The point estimates and intervals match `ppi_py.ppi_mean_ci` and
`ppi_mean_pointestimate` (ppi-python 0.2.3) to about 1e-16 before the [0, 1]
clipping (see `test_matches_ppi_py`).

**Method.** This is a large simulation, not an exact calculation: 20,000
repeats per cell. For an iid population, the labelled and unlabelled (label,
verdict) cell counts under simple random sampling are independent
multinomials, so each repeat draws the exact distribution of the estimator's
sufficient statistics. `test_sufficient_statistic_simulation_matches_full_arrays`
checks this shortcut against full N = 50,000 arrays. The Monte Carlo standard
error at 93% is 0.18 percentage points, so cells within about 0.5 points of
93% are borderline. Their pass or fail could change with a different seed.
Borderline cells: ppi++ at 5%/400 noisy (93.3%) and biased (92.8%), and at
20%/100 accurate (92.6%) and noisy (93.5%); ppi at 1%/100 noisy (92.6%), 1%/1000
accurate (93.3%) and 5%/400 accurate (92.7%).

## Findings

- **PPI++ falls short in 16 of 27 cells.** It fails at a 1% rate for every n
  and every judge (54.5% to 92.1%). At 5% it fails with n = 100 (75.4% to
  88.7%) and with n = 400 for the accurate and biased judges (92.1%, 92.8%). At
  20% it fails at n = 100 for the accurate and biased judges (92.6%, 92.4%). It
  meets the floor at 5% with n = 1,000 and at 20% with n = 400 or more, for all
  three judges.
- **PPI (`lam = 1`) falls short in 6 of 27 cells.** These are 1% with n = 100
  (63.9% to 92.6%), 1%/400 accurate (89.7%), 5%/100 accurate (69.6%) and
  5%/400 accurate (92.7%).
- **Why.** The interval is a normal (Wald-type) interval. Its standard error is
  estimated from the labelled sample. When that sample holds only a few harms,
  the rectifier variance is often estimated near zero and the interval
  collapses. This is worst with the accurate judge, because there `y - f` is
  almost always 0 in the sample. PPI++ adds a second source of error: `lam` is
  estimated from the same few cases, and the tuning favours values that make
  the estimated variance small. As a rule from this grid, PPI++ held 93% only
  when about 50 or more harms were expected in the labelled sample
  (n x rate >= 50). Wilson-CC (step 10) holds the floor in every cell.
- **Width.** PPI++ is never wider than Wilson: the ratio is 0.26 to 0.93. This
  is the "never worse than classical" property, and it holds for width
  (variance) only, not for coverage at small n. Plain PPI with a noisy judge
  at 1% is 1.3 to 2.2 times wider than Wilson, which is the loss PPI++ is
  built to avoid. In the 11 cells where PPI++ meets the floor, its width
  relative to Wilson is 0.34 to 0.49 with the accurate judge, 0.79 to 0.90 with
  the noisy judge and 0.80 to 0.86 with the biased judge. So it is 10% to 66%
  narrower at the same n.
- **Biased judge.** The rectifier removes the bias once enough harms are
  labelled: at 20% with n >= 400 and at 5% with n = 1,000, coverage is 94.3% to
  94.5%. PPI++ gives the biased judge a
  moderate `lam` (about 0.2 at 1%, 0.5 at 5%, 0.7 at 20%).

Recommendation: do not use the PPI or PPI++ normal interval when fewer than
about 50 harms are expected in the labelled sample. At FCA-like harm rates of
1% that means more than 5,000 labels, so a small-sample-safe PPI interval is
needed before PPI can count towards TRL 6 criteria 1 and 2.

## Reviews needed to match Wilson at n = 1,000

This table gives the smallest labelled sample at which PPI++'s mean width equals
the mean Wilson width with 1,000 reviews. A narrow interval only counts if it
also covers, so the table also gives PPI++ coverage at that n, and the reviews
needed for both the width and at least 93% coverage.

| rate | judge | Wilson width at 1,000 | reviews to match width | PPI++ coverage at that n | reviews for width and >=93% coverage | saving vs 1,000 |
|---|---|---|---|---|---|---|
| 1% | accurate | 0.0127 | 446 | 89.7% **<93%** | none up to 1,000 | none |
| 1% | noisy | 0.0127 | 866 | 92.2% **<93%** | none up to 1,000 | none |
| 1% | biased | 0.0127 | 814 | 91.4% **<93%** | none up to 1,000 | none |
| 5% | accurate | 0.0271 | 216 | 88.2% **<93%** | about 650 | about 35% |
| 5% | noisy | 0.0271 | 817 | 94.2% | 817 | 18% |
| 5% | biased | 0.0271 | 734 | 93.7% | 734 | 27% |
| 20% | accurate | 0.0495 | 102 | 92.2% **<93%** | about 275 | about 72% |
| 20% | noisy | 0.0495 | 624 | 94.8% | 624 | 38% |
| 20% | biased | 0.0495 | 647 | 94.4% | 647 | 35% |

- On width alone PPI++ saves 13% to 90% of reviews. Once coverage must also
  hold, the saving shrinks or disappears.
- At 1% PPI++ under-covers at every n up to 1,000 with every judge, so it cannot
  replace Wilson at 1,000 reviews.
- The accurate judge needs the most extra reviews, because its interval
  collapses when the sample holds few harms: about 650 at 5% (not 216) and
  about 275 at 20% (not 102).
- Against TRL 6 criterion 2 (at least 25% fewer reviews at the same width, with
  valid coverage), PPI++ meets it at 20% for all three judges and at 5% for the
  accurate and biased judges. It misses with the noisy judge at 5% (18%) and at
  1% for every judge.

How these were found: the width-matched n is a bisection over n from 10 to
1,000, with 4,000 repeats per step (mean width has little Monte Carlo error).
Coverage at that n uses 20,000 repeats. The two "about" values come from a
scan of n in steps of 50 (5%) and 25 (20%), with 20,000 repeats each. Coverage
sits at 93.0% to 93.1% just below them (from n = 550 at 5% and from n = 175 at
20%), so the value given is where it stays above 93%. All runs use the same
simulation as the main table, through `simulate` in `scripts/coverage_ppi.py`.

## Table

| rate | n | judge | method | coverage | mean width | Wilson width | width / Wilson | median effective n | mean lam |
|---|---|---|---|---|---|---|---|---|---|
| 1% | 100 | accurate | ppi++ | 54.5% **<93%** | 0.0135 | 0.0511 | 0.26 | 131 | 0.43 |
| 1% | 100 | accurate | ppi | 63.9% **<93%** | 0.0194 | 0.0511 | 0.38 | 100 | 1.00 |
| 1% | 100 | noisy | ppi++ | 62.2% **<93%** | 0.0235 | 0.0509 | 0.46 | 102 | 0.07 |
| 1% | 100 | noisy | ppi | 92.6% **<93%** | 0.0671 | 0.0509 | 1.32 | 25 | 1.00 |
| 1% | 100 | biased | ppi++ | 62.0% **<93%** | 0.0212 | 0.0510 | 0.42 | 100 | 0.19 |
| 1% | 100 | biased | ppi | 86.3% **<93%** | 0.0356 | 0.0510 | 0.70 | 100 | 1.00 |
| 1% | 400 | accurate | ppi++ | 86.5% **<93%** | 0.0130 | 0.0210 | 0.62 | 681 | 0.48 |
| 1% | 400 | accurate | ppi | 89.7% **<93%** | 0.0165 | 0.0210 | 0.79 | 392 | 1.00 |
| 1% | 400 | noisy | ppi++ | 90.6% **<93%** | 0.0177 | 0.0211 | 0.84 | 418 | 0.07 |
| 1% | 400 | noisy | ppi | 94.7% | 0.0388 | 0.0211 | 1.84 | 42 | 1.00 |
| 1% | 400 | biased | ppi++ | 89.7% **<93%** | 0.0169 | 0.0211 | 0.80 | 436 | 0.20 |
| 1% | 400 | biased | ppi | 94.1% | 0.0235 | 0.0211 | 1.12 | 159 | 1.00 |
| 1% | 1000 | accurate | ppi++ | 91.5% **<93%** | 0.0090 | 0.0127 | 0.71 | 1758 | 0.48 |
| 1% | 1000 | accurate | ppi | 93.3% | 0.0122 | 0.0127 | 0.96 | 944 | 1.00 |
| 1% | 1000 | noisy | ppi++ | 92.1% **<93%** | 0.0119 | 0.0127 | 0.93 | 1044 | 0.07 |
| 1% | 1000 | noisy | ppi | 94.7% | 0.0279 | 0.0127 | 2.20 | 103 | 1.00 |
| 1% | 1000 | biased | ppi++ | 92.1% **<93%** | 0.0115 | 0.0127 | 0.91 | 1097 | 0.19 |
| 1% | 1000 | biased | ppi | 94.7% | 0.0174 | 0.0127 | 1.37 | 392 | 1.00 |
| 5% | 100 | accurate | ppi++ | 75.4% **<93%** | 0.0370 | 0.0881 | 0.42 | 442 | 0.75 |
| 5% | 100 | accurate | ppi | 69.6% **<93%** | 0.0354 | 0.0881 | 0.40 | 416 | 1.00 |
| 5% | 100 | noisy | ppi++ | 88.7% **<93%** | 0.0728 | 0.0883 | 0.83 | 120 | 0.26 |
| 5% | 100 | noisy | ppi | 93.7% | 0.1012 | 0.0883 | 1.15 | 47 | 1.00 |
| 5% | 100 | biased | ppi++ | 86.5% **<93%** | 0.0684 | 0.0883 | 0.77 | 129 | 0.52 |
| 5% | 100 | biased | ppi | 94.4% | 0.0744 | 0.0883 | 0.84 | 108 | 1.00 |
| 5% | 400 | accurate | ppi++ | 92.1% **<93%** | 0.0204 | 0.0431 | 0.47 | 1688 | 0.81 |
| 5% | 400 | accurate | ppi | 92.7% **<93%** | 0.0212 | 0.0431 | 0.49 | 1575 | 1.00 |
| 5% | 400 | noisy | ppi++ | 93.3% | 0.0384 | 0.0430 | 0.89 | 482 | 0.26 |
| 5% | 400 | noisy | ppi | 94.5% | 0.0610 | 0.0430 | 1.42 | 185 | 1.00 |
| 5% | 400 | biased | ppi++ | 92.8% **<93%** | 0.0365 | 0.0431 | 0.85 | 531 | 0.53 |
| 5% | 400 | biased | ppi | 94.9% | 0.0409 | 0.0431 | 0.95 | 430 | 1.00 |
| 5% | 1000 | accurate | ppi++ | 93.7% | 0.0132 | 0.0271 | 0.49 | 4131 | 0.81 |
| 5% | 1000 | accurate | ppi | 94.3% | 0.0140 | 0.0271 | 0.52 | 3656 | 1.00 |
| 5% | 1000 | noisy | ppi++ | 94.7% | 0.0245 | 0.0271 | 0.90 | 1206 | 0.26 |
| 5% | 1000 | noisy | ppi | 95.2% | 0.0397 | 0.0271 | 1.46 | 461 | 1.00 |
| 5% | 1000 | biased | ppi++ | 94.4% | 0.0232 | 0.0271 | 0.86 | 1336 | 0.53 |
| 5% | 1000 | biased | ppi | 95.0% | 0.0262 | 0.0271 | 0.97 | 1059 | 1.00 |
| 20% | 100 | accurate | ppi++ | 92.6% **<93%** | 0.0499 | 0.1545 | 0.32 | 866 | 0.90 |
| 20% | 100 | accurate | ppi | 96.0% | 0.0478 | 0.1545 | 0.31 | 916 | 1.00 |
| 20% | 100 | noisy | ppi++ | 93.5% | 0.1214 | 0.1543 | 0.79 | 161 | 0.58 |
| 20% | 100 | noisy | ppi | 94.7% | 0.1390 | 0.1543 | 0.90 | 124 | 1.00 |
| 20% | 100 | biased | ppi++ | 92.4% **<93%** | 0.1246 | 0.1543 | 0.81 | 153 | 0.73 |
| 20% | 100 | biased | ppi | 93.9% | 0.1276 | 0.1543 | 0.83 | 148 | 1.00 |
| 20% | 400 | accurate | ppi++ | 94.0% | 0.0267 | 0.0781 | 0.34 | 3410 | 0.93 |
| 20% | 400 | accurate | ppi | 95.2% | 0.0268 | 0.0781 | 0.34 | 3403 | 1.00 |
| 20% | 400 | noisy | ppi++ | 94.4% | 0.0616 | 0.0781 | 0.79 | 642 | 0.58 |
| 20% | 400 | noisy | ppi | 95.0% | 0.0706 | 0.0781 | 0.90 | 491 | 1.00 |
| 20% | 400 | biased | ppi++ | 94.3% | 0.0628 | 0.0781 | 0.80 | 620 | 0.74 |
| 20% | 400 | biased | ppi | 94.8% | 0.0647 | 0.0781 | 0.83 | 586 | 1.00 |
| 20% | 1000 | accurate | ppi++ | 94.5% | 0.0177 | 0.0495 | 0.36 | 7775 | 0.93 |
| 20% | 1000 | accurate | ppi | 95.1% | 0.0180 | 0.0495 | 0.36 | 7579 | 1.00 |
| 20% | 1000 | noisy | ppi++ | 94.8% | 0.0392 | 0.0495 | 0.79 | 1597 | 0.57 |
| 20% | 1000 | noisy | ppi | 95.1% | 0.0451 | 0.0495 | 0.91 | 1206 | 1.00 |
| 20% | 1000 | biased | ppi++ | 94.5% | 0.0399 | 0.0495 | 0.81 | 1540 | 0.73 |
| 20% | 1000 | biased | ppi | 94.7% | 0.0413 | 0.0495 | 0.83 | 1441 | 1.00 |

## Regenerate

```sh
uv run python scripts/coverage_ppi.py --reps 20000 --seed 20261214
```

The pinned pass and shortfall cells are tested in `tests/test_ppi.py`, with the
same seeds and repeat count.
