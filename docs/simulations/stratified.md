# Verdict-stratified estimator: coverage and width

Checks `assayr_stats.stratified` on the same synthetic grid as step 11
(`docs/simulations/ppi.md`). N = 50,000 decisions have true harm rates of 1%,
5% and 20%. A binary AI judge splits them into two strata: not flagged and
flagged. Humans label n = 100, 400 or 1,000 decisions, drawn at random within
each stratum. All intervals are nominal 95%. The pass floor is 93% coverage
(TRL 6 criterion 1).

| judge | sensitivity | specificity | what it models |
|---|---|---|---|
| accurate | 0.95 | 0.99 | a good judge |
| noisy | 0.75 | 0.90 | errors both ways, many false alarms at rare rates |
| biased | 0.50 | 0.98 | misses half the harms, so its rate is far too low |

The estimate is `sum W_s * p_s`. `W_s` is the known share of all N decisions
in stratum s, and `p_s` is the harm share among the labels taken in that
stratum. The judge only decides where to look, so its errors cannot bias the
estimate. They can only make it less precise. The interval joins the
per-stratum Wilson (or Wilson-CC) intervals by MOVER (Zou and Donner 2008):

    lower = p - sqrt(sum W_s^2 (p_s - l_s)^2)
    upper = p + sqrt(sum W_s^2 (u_s - p_s)^2)

- **method** `wilson` uses per-stratum Wilson intervals. `wilson_cc` uses
  Wilson with continuity correction.
- **allocation** splits the n reviews between the strata:
  - `proportional` gives each stratum reviews in proportion to its size.
  - `neyman` gives each stratum reviews in proportion to
    `N_s * sqrt(r_s (1 - r_s))`. Here `r_s` is set to the true stratum rate, so
    this is an idealised pilot. A real pilot or prior will be less exact.
  - `fixed_share` puts 50% of the reviews in the flagged stratum.
- **n flagged** is the number of reviews in the flagged stratum.
- **Wilson width** is plain Wilson on a simple random sample of the same n.
  **PPI++** coverage and width are copied from step 11's simulation (same
  seeds, 20,000 repeats), so they match `ppi.md`.

**Method.** Coverage and width are exact, not simulated. Each stratum's size
is its expected count, rounded; for example the accurate judge flags 970 of
50,000 at 1%. Its true harm rate `r_s` follows from Bayes' rule. Labels in a
stratum are Binomial(n_s, r_s), independent across strata. Coverage sums the
probability of every pair of label counts whose interval contains
`sum W_s r_s`, which equals the true rate up to the rounding of stratum sizes.
Counts with probability below 1e-13 are skipped; the skipped mass is under
1e-9 in every cell. There is no Monte Carlo error, so no cell is borderline.

The binomial model ignores the finite-population correction. Within a stratum,
sampling without replacement only shrinks the variance, so the binomial model
is the harder case. `test_exact_coverage_matches_full_population_simulation`
draws 2,000 real N = 50,000 populations and samples each stratum without
replacement. It agrees with the exact figure within 4 standard errors.

## Findings

- **Wilson-CC meets the floor in all 81 cells** (94.6% to 100.0%), under all
  three allocations.
- **Wilson falls short in 2 of 81 cells.** Both are at 1% with n = 100 and the
  noisy judge: proportional (92.1%) and fixed share (92.7%). Neyman meets the
  floor there (93.7%), and in all 27 of its cells (93.7% to 98.3%). The
  shortfalls are the same problem as plain Wilson at 1% and n = 100 (92.1%,
  step 10). With about one harm expected, a Wilson interval on the stratum that
  holds most of the harms cannot hold its level.
- **Why it covers when PPI++ does not.** A stratum with no labelled harms
  still has a positive Wilson upper limit, so the MOVER interval never
  collapses. PPI++ uses a normal interval whose standard error can be
  estimated as near 0 from the same few harms (`ppi.md`).
- **Width against Wilson.** Neyman with Wilson is narrower than plain Wilson in
  24 of 27 cells. The width ratio is 0.34 to 1.08 with the accurate judge, 0.75
  to 1.20 with the noisy judge and 0.80 to 1.00 with the biased judge. The 3
  cells where it is not narrower are 1% with n = 100. Proportional with Wilson
  is narrower in 24 of 27 (0.36 to 1.09). Fixed share is narrower in only 14
  of 27, and is up to 1.54 times as wide with the biased judge. A 50% share
  over-samples a flagged stratum that holds few of the harms.
- **Width against PPI++.** In the 11 cells where PPI++ meets the floor,
  Neyman with Wilson is 0.79 to 1.10 times PPI++'s width, and Neyman with
  Wilson-CC 0.89 to 1.23 times. In the other 16 cells PPI++ is narrower only
  because it under-covers (54.5% to 92.8%).
- **Wilson-CC cost.** It adds 3% to 24% to the width (median 12%). The cost
  is largest at small n and rare rates.

Recommendation: use Neyman allocation from a pilot or prior rate per stratum.
Use `wilson_cc` when fewer than about 5 harms are expected in the labelled
sample, as for the classical estimator; use `wilson` otherwise. Do not use a
fixed 50% flagged share when the judge misses many harms. At a 1% rate this
is the only estimator in the repo so far that holds 93% coverage and also
needs fewer reviews than Wilson for the same width (next section).

## Reviews needed to match Wilson at n = 1,000

This table gives, for each design, the smallest labelled sample whose expected
width is no more than the exact Wilson width with 1,000 reviews. A narrow
interval only counts if it also covers, so the table also gives coverage at
that n, and the reviews needed for both the width and at least 93% coverage.

Summary for Neyman allocation, with PPI++ from `ppi.md` for comparison:

| rate | judge | PPI++ | stratified, Neyman, `wilson` | stratified, Neyman, `wilson_cc` |
|---|---|---|---|---|
| 1% | accurate | none up to 1,000 | 510 (49%) | 630 (37%) |
| 1% | noisy | none up to 1,000 | 784 (22%) | 940 (6%) |
| 1% | biased | none up to 1,000 | 733 (27%) | 874 (13%) |
| 5% | accurate | about 650 (about 35%) | 272 (73%) | 333 (67%) |
| 5% | noisy | 817 (18%) | 613 (39%) | 699 (30%) |
| 5% | biased | 734 (27%) | 657 (34%) | 737 (26%) |
| 20% | accurate | about 275 (about 72%) | 183 (82%) | 223 (78%) |
| 20% | noisy | 624 (38%) | 569 (43%) | 622 (38%) |
| 20% | biased | 647 (35%) | 649 (35%) | 699 (30%) |

Each entry is the reviews needed for both the width and at least 93%
coverage, with the saving against 1,000 in brackets.

- **Coverage never adds reviews.** At every width-matched n, exact coverage
  is at least 93.7%, and it stays at or above 93% for every larger n up to
  1,000. So the width-matched n and the width-and-coverage n are the same in
  every row. For PPI++ the coverage condition added reviews or ruled the design
  out.
- **At 1%** the stratified estimator is the only one that can replace Wilson
  at 1,000 reviews. With Neyman allocation and Wilson it needs 510 to 784
  reviews. PPI++ under-covers at every n up to 1,000.
- **At 5% and 20%** Neyman with Wilson needs fewer reviews than PPI++ in 5 of
  6 rate and judge pairs. It ties with the biased judge at 20% (649 against
  647).
- **TRL 6 criterion 2** asks for at least 25% fewer reviews at the same width,
  with valid coverage. Neyman with Wilson meets it in 8 of 9 rate and judge
  pairs. It misses only at 1% with the noisy judge (22%). Neyman with
  Wilson-CC meets it in 7 of 9; it misses at 1% with the noisy (6%) and biased
  (13%) judges. PPI++ met it in 5 of 9.
- **Design matters.** Fixed share never matches Wilson's width with the biased
  judge, at any rate. Proportional never matches it at 1% with the noisy
  judge. Both put too few reviews where the harms and the uncertainty are.
- **Caveat.** Neyman here uses the true stratum rates. With a rough pilot the
  allocation, and so the saving, will be somewhat worse. Coverage does not
  depend on the allocation being right, because every allocation above held
  93% from the width-matched n upward.

How these were found: exact expected width and exact coverage at every n from
10 to 1,000. "Reviews to match width" is the smallest n from which the width
stays at or below the target for every larger n up to 1,000. The coverage
column uses the same rule with 93% coverage added. Because both are exact,
these numbers have no Monte Carlo error.

| rate | judge | allocation | method | Wilson width at 1,000 | reviews to match width | coverage at that n | reviews for width and >=93% coverage | saving vs 1,000 |
|---|---|---|---|---|---|---|---|---|
| 1% | accurate | proportional | wilson | 0.0127 | 618 | 96.3% | 618 | 38% |
| 1% | accurate | proportional | wilson_cc | 0.0127 | 799 | 97.9% | 799 | 20% |
| 1% | accurate | neyman | wilson | 0.0127 | 510 | 94.2% | 510 | 49% |
| 1% | accurate | neyman | wilson_cc | 0.0127 | 630 | 96.6% | 630 | 37% |
| 1% | accurate | fixed_share | wilson | 0.0127 | 677 | 93.7% | 677 | 32% |
| 1% | accurate | fixed_share | wilson_cc | 0.0127 | 839 | 96.5% | 839 | 16% |
| 1% | noisy | proportional | wilson | 0.0127 | none up to 1,000 | - | none up to 1,000 | none |
| 1% | noisy | proportional | wilson_cc | 0.0127 | none up to 1,000 | - | none up to 1,000 | none |
| 1% | noisy | neyman | wilson | 0.0127 | 784 | 94.7% | 784 | 22% |
| 1% | noisy | neyman | wilson_cc | 0.0127 | 940 | 96.6% | 940 | 6% |
| 1% | noisy | fixed_share | wilson | 0.0127 | 907 | 94.6% | 907 | 9% |
| 1% | noisy | fixed_share | wilson_cc | 0.0127 | none up to 1,000 | - | none up to 1,000 | none |
| 1% | biased | proportional | wilson | 0.0127 | 906 | 94.0% | 906 | 9% |
| 1% | biased | proportional | wilson_cc | 0.0127 | none up to 1,000 | - | none up to 1,000 | none |
| 1% | biased | neyman | wilson | 0.0127 | 733 | 94.9% | 733 | 27% |
| 1% | biased | neyman | wilson_cc | 0.0127 | 874 | 97.3% | 874 | 13% |
| 1% | biased | fixed_share | wilson | 0.0127 | none up to 1,000 | - | none up to 1,000 | none |
| 1% | biased | fixed_share | wilson_cc | 0.0127 | none up to 1,000 | - | none up to 1,000 | none |
| 5% | accurate | proportional | wilson | 0.0271 | 332 | 97.2% | 332 | 67% |
| 5% | accurate | proportional | wilson_cc | 0.0271 | 413 | 99.3% | 413 | 59% |
| 5% | accurate | neyman | wilson | 0.0271 | 272 | 95.4% | 272 | 73% |
| 5% | accurate | neyman | wilson_cc | 0.0271 | 333 | 97.0% | 333 | 67% |
| 5% | accurate | fixed_share | wilson | 0.0271 | 347 | 95.1% | 347 | 65% |
| 5% | accurate | fixed_share | wilson_cc | 0.0271 | 426 | 97.2% | 426 | 57% |
| 5% | noisy | proportional | wilson | 0.0271 | 827 | 95.2% | 827 | 17% |
| 5% | noisy | proportional | wilson_cc | 0.0271 | 925 | 96.3% | 925 | 7% |
| 5% | noisy | neyman | wilson | 0.0271 | 613 | 95.3% | 613 | 39% |
| 5% | noisy | neyman | wilson_cc | 0.0271 | 699 | 96.7% | 699 | 30% |
| 5% | noisy | fixed_share | wilson | 0.0271 | 675 | 95.1% | 675 | 32% |
| 5% | noisy | fixed_share | wilson_cc | 0.0271 | 779 | 96.6% | 779 | 22% |
| 5% | biased | proportional | wilson | 0.0271 | 734 | 95.0% | 734 | 27% |
| 5% | biased | proportional | wilson_cc | 0.0271 | 830 | 96.3% | 830 | 17% |
| 5% | biased | neyman | wilson | 0.0271 | 657 | 95.1% | 657 | 34% |
| 5% | biased | neyman | wilson_cc | 0.0271 | 737 | 96.2% | 737 | 26% |
| 5% | biased | fixed_share | wilson | 0.0271 | none up to 1,000 | - | none up to 1,000 | none |
| 5% | biased | fixed_share | wilson_cc | 0.0271 | none up to 1,000 | - | none up to 1,000 | none |
| 20% | accurate | proportional | wilson | 0.0495 | 197 | 98.6% | 197 | 80% |
| 20% | accurate | proportional | wilson_cc | 0.0495 | 240 | 99.6% | 240 | 76% |
| 20% | accurate | neyman | wilson | 0.0495 | 183 | 98.4% | 183 | 82% |
| 20% | accurate | neyman | wilson_cc | 0.0495 | 223 | 99.4% | 223 | 78% |
| 20% | accurate | fixed_share | wilson | 0.0495 | 208 | 96.9% | 208 | 79% |
| 20% | accurate | fixed_share | wilson_cc | 0.0495 | 253 | 98.2% | 253 | 75% |
| 20% | noisy | proportional | wilson | 0.0495 | 620 | 95.0% | 620 | 38% |
| 20% | noisy | proportional | wilson_cc | 0.0495 | 677 | 96.0% | 677 | 32% |
| 20% | noisy | neyman | wilson | 0.0495 | 569 | 95.0% | 569 | 43% |
| 20% | noisy | neyman | wilson_cc | 0.0495 | 622 | 96.0% | 622 | 38% |
| 20% | noisy | fixed_share | wilson | 0.0495 | 613 | 95.0% | 613 | 39% |
| 20% | noisy | fixed_share | wilson_cc | 0.0495 | 673 | 96.1% | 673 | 33% |
| 20% | biased | proportional | wilson | 0.0495 | 650 | 95.1% | 650 | 35% |
| 20% | biased | proportional | wilson_cc | 0.0495 | 701 | 96.0% | 701 | 30% |
| 20% | biased | neyman | wilson | 0.0495 | 649 | 95.2% | 649 | 35% |
| 20% | biased | neyman | wilson_cc | 0.0495 | 699 | 95.8% | 699 | 30% |
| 20% | biased | fixed_share | wilson | 0.0495 | none up to 1,000 | - | none up to 1,000 | none |
| 20% | biased | fixed_share | wilson_cc | 0.0495 | none up to 1,000 | - | none up to 1,000 | none |

## Table

| rate | n | judge | allocation | method | n flagged | exact coverage | expected width | Wilson width | width / Wilson | PPI++ coverage | PPI++ width | width / PPI++ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1% | 100 | accurate | proportional | wilson | 2 | 98.8% | 0.0455 | 0.0510 | 0.89 | 54.5% **<93%** | 0.0135 | 3.37 |
| 1% | 100 | accurate | proportional | wilson_cc | 2 | 98.8% | 0.0561 | 0.0510 | 1.10 | 54.5% **<93%** | 0.0135 | 4.15 |
| 1% | 100 | accurate | neyman | wilson | 30 | 95.7% | 0.0550 | 0.0510 | 1.08 | 54.5% **<93%** | 0.0135 | 4.07 |
| 1% | 100 | accurate | neyman | wilson_cc | 30 | 98.0% | 0.0678 | 0.0510 | 1.33 | 54.5% **<93%** | 0.0135 | 5.02 |
| 1% | 100 | accurate | fixed_share | wilson | 50 | 96.4% | 0.0733 | 0.0510 | 1.44 | 54.5% **<93%** | 0.0135 | 5.42 |
| 1% | 100 | accurate | fixed_share | wilson_cc | 50 | 98.0% | 0.0906 | 0.0510 | 1.78 | 54.5% **<93%** | 0.0135 | 6.71 |
| 1% | 100 | noisy | proportional | wilson | 11 | 92.1% **<93%** | 0.0557 | 0.0510 | 1.09 | 62.2% **<93%** | 0.0235 | 2.37 |
| 1% | 100 | noisy | proportional | wilson_cc | 11 | 94.6% | 0.0673 | 0.0510 | 1.32 | 62.2% **<93%** | 0.0235 | 2.87 |
| 1% | 100 | noisy | neyman | wilson | 37 | 93.7% | 0.0610 | 0.0510 | 1.20 | 62.2% **<93%** | 0.0235 | 2.60 |
| 1% | 100 | noisy | neyman | wilson_cc | 37 | 94.8% | 0.0743 | 0.0510 | 1.46 | 62.2% **<93%** | 0.0235 | 3.17 |
| 1% | 100 | noisy | fixed_share | wilson | 50 | 92.7% **<93%** | 0.0724 | 0.0510 | 1.42 | 62.2% **<93%** | 0.0235 | 3.09 |
| 1% | 100 | noisy | fixed_share | wilson_cc | 50 | 95.7% | 0.0886 | 0.0510 | 1.74 | 62.2% **<93%** | 0.0235 | 3.78 |
| 1% | 100 | biased | proportional | wilson | 2 | 94.6% | 0.0497 | 0.0510 | 0.97 | 62.0% **<93%** | 0.0212 | 2.34 |
| 1% | 100 | biased | proportional | wilson_cc | 2 | 95.4% | 0.0599 | 0.0510 | 1.17 | 62.0% **<93%** | 0.0212 | 2.82 |
| 1% | 100 | biased | neyman | wilson | 12 | 93.9% | 0.0510 | 0.0510 | 1.00 | 62.0% **<93%** | 0.0212 | 2.40 |
| 1% | 100 | biased | neyman | wilson_cc | 12 | 97.1% | 0.0614 | 0.0510 | 1.20 | 62.0% **<93%** | 0.0212 | 2.89 |
| 1% | 100 | biased | fixed_share | wilson | 50 | 94.9% | 0.0786 | 0.0510 | 1.54 | 62.0% **<93%** | 0.0212 | 3.70 |
| 1% | 100 | biased | fixed_share | wilson_cc | 50 | 97.5% | 0.0959 | 0.0510 | 1.88 | 62.0% **<93%** | 0.0212 | 4.52 |
| 1% | 400 | accurate | proportional | wilson | 8 | 95.1% | 0.0166 | 0.0211 | 0.79 | 86.5% **<93%** | 0.0130 | 1.27 |
| 1% | 400 | accurate | proportional | wilson_cc | 8 | 99.0% | 0.0198 | 0.0211 | 0.94 | 86.5% **<93%** | 0.0130 | 1.52 |
| 1% | 400 | accurate | neyman | wilson | 122 | 94.0% | 0.0158 | 0.0211 | 0.75 | 86.5% **<93%** | 0.0130 | 1.21 |
| 1% | 400 | accurate | neyman | wilson_cc | 122 | 96.6% | 0.0191 | 0.0211 | 0.91 | 86.5% **<93%** | 0.0130 | 1.47 |
| 1% | 400 | accurate | fixed_share | wilson | 200 | 93.8% | 0.0205 | 0.0211 | 0.98 | 86.5% **<93%** | 0.0130 | 1.58 |
| 1% | 400 | accurate | fixed_share | wilson_cc | 200 | 96.9% | 0.0251 | 0.0211 | 1.19 | 86.5% **<93%** | 0.0130 | 1.93 |
| 1% | 400 | noisy | proportional | wilson | 43 | 95.2% | 0.0220 | 0.0211 | 1.04 | 90.6% **<93%** | 0.0177 | 1.25 |
| 1% | 400 | noisy | proportional | wilson_cc | 43 | 95.5% | 0.0253 | 0.0211 | 1.20 | 90.6% **<93%** | 0.0177 | 1.43 |
| 1% | 400 | noisy | neyman | wilson | 146 | 93.8% | 0.0204 | 0.0211 | 0.97 | 90.6% **<93%** | 0.0177 | 1.15 |
| 1% | 400 | noisy | neyman | wilson_cc | 146 | 95.7% | 0.0238 | 0.0211 | 1.13 | 90.6% **<93%** | 0.0177 | 1.35 |
| 1% | 400 | noisy | fixed_share | wilson | 200 | 93.9% | 0.0233 | 0.0211 | 1.11 | 90.6% **<93%** | 0.0177 | 1.32 |
| 1% | 400 | noisy | fixed_share | wilson_cc | 200 | 96.5% | 0.0275 | 0.0211 | 1.31 | 90.6% **<93%** | 0.0177 | 1.56 |
| 1% | 400 | biased | proportional | wilson | 10 | 95.7% | 0.0200 | 0.0211 | 0.95 | 89.7% **<93%** | 0.0169 | 1.18 |
| 1% | 400 | biased | proportional | wilson_cc | 10 | 95.8% | 0.0230 | 0.0211 | 1.09 | 89.7% **<93%** | 0.0169 | 1.36 |
| 1% | 400 | biased | neyman | wilson | 50 | 95.3% | 0.0186 | 0.0211 | 0.88 | 89.7% **<93%** | 0.0169 | 1.10 |
| 1% | 400 | biased | neyman | wilson_cc | 50 | 97.0% | 0.0213 | 0.0211 | 1.01 | 89.7% **<93%** | 0.0169 | 1.26 |
| 1% | 400 | biased | fixed_share | wilson | 200 | 95.3% | 0.0262 | 0.0211 | 1.24 | 89.7% **<93%** | 0.0169 | 1.55 |
| 1% | 400 | biased | fixed_share | wilson_cc | 200 | 97.8% | 0.0307 | 0.0211 | 1.46 | 89.7% **<93%** | 0.0169 | 1.82 |
| 1% | 1000 | accurate | proportional | wilson | 19 | 97.2% | 0.0097 | 0.0127 | 0.76 | 91.5% **<93%** | 0.0090 | 1.07 |
| 1% | 1000 | accurate | proportional | wilson_cc | 19 | 97.9% | 0.0110 | 0.0127 | 0.87 | 91.5% **<93%** | 0.0090 | 1.22 |
| 1% | 1000 | accurate | neyman | wilson | 305 | 94.7% | 0.0072 | 0.0127 | 0.56 | 91.5% **<93%** | 0.0090 | 0.79 |
| 1% | 1000 | accurate | neyman | wilson_cc | 305 | 96.4% | 0.0085 | 0.0127 | 0.67 | 91.5% **<93%** | 0.0090 | 0.94 |
| 1% | 1000 | accurate | fixed_share | wilson | 500 | 93.7% | 0.0090 | 0.0127 | 0.71 | 91.5% **<93%** | 0.0090 | 1.00 |
| 1% | 1000 | accurate | fixed_share | wilson_cc | 500 | 96.7% | 0.0109 | 0.0127 | 0.85 | 91.5% **<93%** | 0.0090 | 1.20 |
| 1% | 1000 | noisy | proportional | wilson | 106 | 94.8% | 0.0129 | 0.0127 | 1.01 | 92.1% **<93%** | 0.0119 | 1.09 |
| 1% | 1000 | noisy | proportional | wilson_cc | 106 | 96.2% | 0.0142 | 0.0127 | 1.12 | 92.1% **<93%** | 0.0119 | 1.20 |
| 1% | 1000 | noisy | neyman | wilson | 366 | 95.1% | 0.0109 | 0.0127 | 0.85 | 92.1% **<93%** | 0.0119 | 0.92 |
| 1% | 1000 | noisy | neyman | wilson_cc | 366 | 96.6% | 0.0122 | 0.0127 | 0.96 | 92.1% **<93%** | 0.0119 | 1.03 |
| 1% | 1000 | noisy | fixed_share | wilson | 500 | 95.0% | 0.0119 | 0.0127 | 0.94 | 92.1% **<93%** | 0.0119 | 1.00 |
| 1% | 1000 | noisy | fixed_share | wilson_cc | 500 | 96.7% | 0.0136 | 0.0127 | 1.07 | 92.1% **<93%** | 0.0119 | 1.15 |
| 1% | 1000 | biased | proportional | wilson | 25 | 95.0% | 0.0120 | 0.0127 | 0.94 | 92.1% **<93%** | 0.0115 | 1.04 |
| 1% | 1000 | biased | proportional | wilson_cc | 25 | 96.2% | 0.0133 | 0.0127 | 1.05 | 92.1% **<93%** | 0.0115 | 1.15 |
| 1% | 1000 | biased | neyman | wilson | 125 | 95.2% | 0.0106 | 0.0127 | 0.83 | 92.1% **<93%** | 0.0115 | 0.92 |
| 1% | 1000 | biased | neyman | wilson_cc | 125 | 97.0% | 0.0117 | 0.0127 | 0.92 | 92.1% **<93%** | 0.0115 | 1.02 |
| 1% | 1000 | biased | fixed_share | wilson | 500 | 96.0% | 0.0140 | 0.0127 | 1.10 | 92.1% **<93%** | 0.0115 | 1.22 |
| 1% | 1000 | biased | fixed_share | wilson_cc | 500 | 97.6% | 0.0159 | 0.0127 | 1.25 | 92.1% **<93%** | 0.0115 | 1.38 |
| 5% | 100 | accurate | proportional | wilson | 6 | 99.1% | 0.0621 | 0.0884 | 0.70 | 75.4% **<93%** | 0.0370 | 1.68 |
| 5% | 100 | accurate | proportional | wilson_cc | 6 | 99.9% | 0.0753 | 0.0884 | 0.85 | 75.4% **<93%** | 0.0370 | 2.03 |
| 5% | 100 | accurate | neyman | wilson | 30 | 94.8% | 0.0615 | 0.0884 | 0.70 | 75.4% **<93%** | 0.0370 | 1.66 |
| 5% | 100 | accurate | neyman | wilson_cc | 30 | 97.7% | 0.0746 | 0.0884 | 0.84 | 75.4% **<93%** | 0.0370 | 2.01 |
| 5% | 100 | accurate | fixed_share | wilson | 50 | 94.6% | 0.0775 | 0.0884 | 0.88 | 75.4% **<93%** | 0.0370 | 2.09 |
| 5% | 100 | accurate | fixed_share | wilson_cc | 50 | 97.6% | 0.0946 | 0.0884 | 1.07 | 75.4% **<93%** | 0.0370 | 2.56 |
| 5% | 100 | noisy | proportional | wilson | 13 | 95.5% | 0.0813 | 0.0884 | 0.92 | 88.7% **<93%** | 0.0728 | 1.12 |
| 5% | 100 | noisy | proportional | wilson_cc | 13 | 96.5% | 0.0937 | 0.0884 | 1.06 | 88.7% **<93%** | 0.0728 | 1.29 |
| 5% | 100 | noisy | neyman | wilson | 37 | 94.3% | 0.0811 | 0.0884 | 0.92 | 88.7% **<93%** | 0.0728 | 1.11 |
| 5% | 100 | noisy | neyman | wilson_cc | 37 | 96.5% | 0.0942 | 0.0884 | 1.07 | 88.7% **<93%** | 0.0728 | 1.29 |
| 5% | 100 | noisy | fixed_share | wilson | 50 | 93.9% | 0.0907 | 0.0884 | 1.03 | 88.7% **<93%** | 0.0728 | 1.24 |
| 5% | 100 | noisy | fixed_share | wilson_cc | 50 | 96.6% | 0.1065 | 0.0884 | 1.20 | 88.7% **<93%** | 0.0728 | 1.46 |
| 5% | 100 | biased | proportional | wilson | 4 | 95.4% | 0.0767 | 0.0884 | 0.87 | 86.5% **<93%** | 0.0684 | 1.12 |
| 5% | 100 | biased | proportional | wilson_cc | 4 | 97.4% | 0.0880 | 0.0884 | 1.00 | 86.5% **<93%** | 0.0684 | 1.29 |
| 5% | 100 | biased | neyman | wilson | 13 | 96.1% | 0.0762 | 0.0884 | 0.86 | 86.5% **<93%** | 0.0684 | 1.11 |
| 5% | 100 | biased | neyman | wilson_cc | 13 | 97.7% | 0.0870 | 0.0884 | 0.98 | 86.5% **<93%** | 0.0684 | 1.27 |
| 5% | 100 | biased | fixed_share | wilson | 50 | 95.6% | 0.1029 | 0.0884 | 1.16 | 86.5% **<93%** | 0.0684 | 1.50 |
| 5% | 100 | biased | fixed_share | wilson_cc | 50 | 97.8% | 0.1200 | 0.0884 | 1.36 | 86.5% **<93%** | 0.0684 | 1.75 |
| 5% | 400 | accurate | proportional | wilson | 23 | 97.9% | 0.0240 | 0.0431 | 0.56 | 92.1% **<93%** | 0.0204 | 1.18 |
| 5% | 400 | accurate | proportional | wilson_cc | 23 | 99.3% | 0.0276 | 0.0431 | 0.64 | 92.1% **<93%** | 0.0204 | 1.35 |
| 5% | 400 | accurate | neyman | wilson | 122 | 95.7% | 0.0201 | 0.0431 | 0.47 | 92.1% **<93%** | 0.0204 | 0.98 |
| 5% | 400 | accurate | neyman | wilson_cc | 122 | 97.1% | 0.0234 | 0.0431 | 0.54 | 92.1% **<93%** | 0.0204 | 1.15 |
| 5% | 400 | accurate | fixed_share | wilson | 200 | 94.6% | 0.0241 | 0.0431 | 0.56 | 92.1% **<93%** | 0.0204 | 1.18 |
| 5% | 400 | accurate | fixed_share | wilson_cc | 200 | 97.2% | 0.0286 | 0.0431 | 0.66 | 92.1% **<93%** | 0.0204 | 1.40 |
| 5% | 400 | noisy | proportional | wilson | 53 | 95.4% | 0.0392 | 0.0431 | 0.91 | 93.3% | 0.0384 | 1.02 |
| 5% | 400 | noisy | proportional | wilson_cc | 53 | 96.3% | 0.0425 | 0.0431 | 0.99 | 93.3% | 0.0384 | 1.11 |
| 5% | 400 | noisy | neyman | wilson | 146 | 94.9% | 0.0344 | 0.0431 | 0.80 | 93.3% | 0.0384 | 0.90 |
| 5% | 400 | noisy | neyman | wilson_cc | 146 | 96.7% | 0.0377 | 0.0431 | 0.87 | 93.3% | 0.0384 | 0.98 |
| 5% | 400 | noisy | fixed_share | wilson | 200 | 95.4% | 0.0367 | 0.0431 | 0.85 | 93.3% | 0.0384 | 0.96 |
| 5% | 400 | noisy | fixed_share | wilson_cc | 200 | 97.1% | 0.0407 | 0.0431 | 0.95 | 93.3% | 0.0384 | 1.06 |
| 5% | 400 | biased | proportional | wilson | 18 | 94.9% | 0.0367 | 0.0431 | 0.85 | 92.8% **<93%** | 0.0365 | 1.00 |
| 5% | 400 | biased | proportional | wilson_cc | 18 | 96.6% | 0.0399 | 0.0431 | 0.92 | 92.8% **<93%** | 0.0365 | 1.09 |
| 5% | 400 | biased | neyman | wilson | 50 | 95.1% | 0.0351 | 0.0431 | 0.81 | 92.8% **<93%** | 0.0365 | 0.96 |
| 5% | 400 | biased | neyman | wilson_cc | 50 | 96.7% | 0.0379 | 0.0431 | 0.88 | 92.8% **<93%** | 0.0365 | 1.04 |
| 5% | 400 | biased | fixed_share | wilson | 200 | 95.6% | 0.0449 | 0.0431 | 1.04 | 92.8% **<93%** | 0.0365 | 1.23 |
| 5% | 400 | biased | fixed_share | wilson_cc | 200 | 97.1% | 0.0495 | 0.0431 | 1.15 | 92.8% **<93%** | 0.0365 | 1.36 |
| 5% | 1000 | accurate | proportional | wilson | 57 | 96.2% | 0.0138 | 0.0271 | 0.51 | 93.7% | 0.0132 | 1.04 |
| 5% | 1000 | accurate | proportional | wilson_cc | 57 | 98.0% | 0.0152 | 0.0271 | 0.56 | 93.7% | 0.0132 | 1.15 |
| 5% | 1000 | accurate | neyman | wilson | 305 | 96.0% | 0.0105 | 0.0271 | 0.39 | 93.7% | 0.0132 | 0.79 |
| 5% | 1000 | accurate | neyman | wilson_cc | 305 | 97.3% | 0.0117 | 0.0271 | 0.43 | 93.7% | 0.0132 | 0.89 |
| 5% | 1000 | accurate | fixed_share | wilson | 500 | 95.4% | 0.0120 | 0.0271 | 0.44 | 93.7% | 0.0132 | 0.91 |
| 5% | 1000 | accurate | fixed_share | wilson_cc | 500 | 97.3% | 0.0138 | 0.0271 | 0.51 | 93.7% | 0.0132 | 1.05 |
| 5% | 1000 | noisy | proportional | wilson | 132 | 94.9% | 0.0247 | 0.0271 | 0.91 | 94.7% | 0.0245 | 1.01 |
| 5% | 1000 | noisy | proportional | wilson_cc | 132 | 96.2% | 0.0260 | 0.0271 | 0.96 | 94.7% | 0.0245 | 1.06 |
| 5% | 1000 | noisy | neyman | wilson | 366 | 95.1% | 0.0208 | 0.0271 | 0.77 | 94.7% | 0.0245 | 0.85 |
| 5% | 1000 | noisy | neyman | wilson_cc | 366 | 96.2% | 0.0221 | 0.0271 | 0.82 | 94.7% | 0.0245 | 0.90 |
| 5% | 1000 | noisy | fixed_share | wilson | 500 | 95.0% | 0.0218 | 0.0271 | 0.81 | 94.7% | 0.0245 | 0.89 |
| 5% | 1000 | noisy | fixed_share | wilson_cc | 500 | 96.6% | 0.0235 | 0.0271 | 0.87 | 94.7% | 0.0245 | 0.96 |
| 5% | 1000 | biased | proportional | wilson | 44 | 94.9% | 0.0232 | 0.0271 | 0.86 | 94.4% | 0.0232 | 1.00 |
| 5% | 1000 | biased | proportional | wilson_cc | 44 | 96.2% | 0.0245 | 0.0271 | 0.91 | 94.4% | 0.0232 | 1.06 |
| 5% | 1000 | biased | neyman | wilson | 125 | 95.1% | 0.0219 | 0.0271 | 0.81 | 94.4% | 0.0232 | 0.94 |
| 5% | 1000 | biased | neyman | wilson_cc | 125 | 96.1% | 0.0230 | 0.0271 | 0.85 | 94.4% | 0.0232 | 0.99 |
| 5% | 1000 | biased | fixed_share | wilson | 500 | 95.1% | 0.0276 | 0.0271 | 1.02 | 94.4% | 0.0232 | 1.19 |
| 5% | 1000 | biased | fixed_share | wilson_cc | 500 | 96.5% | 0.0295 | 0.0271 | 1.09 | 94.4% | 0.0232 | 1.27 |
| 20% | 100 | accurate | proportional | wilson | 20 | 99.8% | 0.0808 | 0.1543 | 0.52 | 92.6% **<93%** | 0.0499 | 1.62 |
| 20% | 100 | accurate | proportional | wilson_cc | 20 | 100.0% | 0.0960 | 0.1543 | 0.62 | 92.6% **<93%** | 0.0499 | 1.92 |
| 20% | 100 | accurate | neyman | wilson | 30 | 98.3% | 0.0771 | 0.1543 | 0.50 | 92.6% **<93%** | 0.0499 | 1.54 |
| 20% | 100 | accurate | neyman | wilson_cc | 30 | 99.6% | 0.0914 | 0.1543 | 0.59 | 92.6% **<93%** | 0.0499 | 1.83 |
| 20% | 100 | accurate | fixed_share | wilson | 50 | 96.9% | 0.0853 | 0.1543 | 0.55 | 92.6% **<93%** | 0.0499 | 1.71 |
| 20% | 100 | accurate | fixed_share | wilson_cc | 50 | 98.9% | 0.1016 | 0.1543 | 0.66 | 92.6% **<93%** | 0.0499 | 2.04 |
| 20% | 100 | noisy | proportional | wilson | 23 | 95.7% | 0.1236 | 0.1543 | 0.80 | 93.5% | 0.1214 | 1.02 |
| 20% | 100 | noisy | proportional | wilson_cc | 23 | 97.3% | 0.1367 | 0.1543 | 0.89 | 93.5% | 0.1214 | 1.13 |
| 20% | 100 | noisy | neyman | wilson | 37 | 95.1% | 0.1214 | 0.1543 | 0.79 | 93.5% | 0.1214 | 1.00 |
| 20% | 100 | noisy | neyman | wilson_cc | 37 | 97.2% | 0.1343 | 0.1543 | 0.87 | 93.5% | 0.1214 | 1.11 |
| 20% | 100 | noisy | fixed_share | wilson | 50 | 95.5% | 0.1279 | 0.1543 | 0.83 | 93.5% | 0.1214 | 1.05 |
| 20% | 100 | noisy | fixed_share | wilson_cc | 50 | 97.4% | 0.1426 | 0.1543 | 0.92 | 93.5% | 0.1214 | 1.18 |
| 20% | 100 | biased | proportional | wilson | 12 | 95.5% | 0.1280 | 0.1543 | 0.83 | 92.4% **<93%** | 0.1246 | 1.03 |
| 20% | 100 | biased | proportional | wilson_cc | 12 | 97.4% | 0.1404 | 0.1543 | 0.91 | 92.4% **<93%** | 0.1246 | 1.13 |
| 20% | 100 | biased | neyman | wilson | 13 | 95.3% | 0.1278 | 0.1543 | 0.83 | 92.4% **<93%** | 0.1246 | 1.03 |
| 20% | 100 | biased | neyman | wilson_cc | 13 | 97.6% | 0.1400 | 0.1543 | 0.91 | 92.4% **<93%** | 0.1246 | 1.12 |
| 20% | 100 | biased | fixed_share | wilson | 50 | 94.8% | 0.1566 | 0.1543 | 1.01 | 92.4% **<93%** | 0.1246 | 1.26 |
| 20% | 100 | biased | fixed_share | wilson_cc | 50 | 97.4% | 0.1730 | 0.1543 | 1.12 | 92.4% **<93%** | 0.1246 | 1.39 |
| 20% | 400 | accurate | proportional | wilson | 79 | 96.7% | 0.0308 | 0.0781 | 0.39 | 94.0% | 0.0267 | 1.15 |
| 20% | 400 | accurate | proportional | wilson_cc | 79 | 98.5% | 0.0346 | 0.0781 | 0.44 | 94.0% | 0.0267 | 1.29 |
| 20% | 400 | accurate | neyman | wilson | 122 | 97.1% | 0.0293 | 0.0781 | 0.38 | 94.0% | 0.0267 | 1.10 |
| 20% | 400 | accurate | neyman | wilson_cc | 122 | 98.0% | 0.0327 | 0.0781 | 0.42 | 94.0% | 0.0267 | 1.23 |
| 20% | 400 | accurate | fixed_share | wilson | 200 | 96.9% | 0.0317 | 0.0781 | 0.41 | 94.0% | 0.0267 | 1.19 |
| 20% | 400 | accurate | fixed_share | wilson_cc | 200 | 98.0% | 0.0358 | 0.0781 | 0.46 | 94.0% | 0.0267 | 1.34 |
| 20% | 400 | noisy | proportional | wilson | 92 | 95.1% | 0.0617 | 0.0781 | 0.79 | 94.4% | 0.0616 | 1.00 |
| 20% | 400 | noisy | proportional | wilson_cc | 92 | 96.2% | 0.0651 | 0.0781 | 0.83 | 94.4% | 0.0616 | 1.06 |
| 20% | 400 | noisy | neyman | wilson | 146 | 95.1% | 0.0592 | 0.0781 | 0.76 | 94.4% | 0.0616 | 0.96 |
| 20% | 400 | noisy | neyman | wilson_cc | 146 | 96.2% | 0.0625 | 0.0781 | 0.80 | 94.4% | 0.0616 | 1.02 |
| 20% | 400 | noisy | fixed_share | wilson | 200 | 95.1% | 0.0616 | 0.0781 | 0.79 | 94.4% | 0.0616 | 1.00 |
| 20% | 400 | noisy | fixed_share | wilson_cc | 200 | 96.4% | 0.0654 | 0.0781 | 0.84 | 94.4% | 0.0616 | 1.06 |
| 20% | 400 | biased | proportional | wilson | 46 | 95.2% | 0.0632 | 0.0781 | 0.81 | 94.3% | 0.0628 | 1.01 |
| 20% | 400 | biased | proportional | wilson_cc | 46 | 96.3% | 0.0665 | 0.0781 | 0.85 | 94.3% | 0.0628 | 1.06 |
| 20% | 400 | biased | neyman | wilson | 50 | 95.2% | 0.0632 | 0.0781 | 0.81 | 94.3% | 0.0628 | 1.01 |
| 20% | 400 | biased | neyman | wilson_cc | 50 | 96.2% | 0.0663 | 0.0781 | 0.85 | 94.3% | 0.0628 | 1.06 |
| 20% | 400 | biased | fixed_share | wilson | 200 | 95.1% | 0.0784 | 0.0781 | 1.00 | 94.3% | 0.0628 | 1.25 |
| 20% | 400 | biased | fixed_share | wilson_cc | 200 | 96.2% | 0.0827 | 0.0781 | 1.06 | 94.3% | 0.0628 | 1.32 |
| 20% | 1000 | accurate | proportional | wilson | 198 | 95.7% | 0.0177 | 0.0495 | 0.36 | 94.5% | 0.0177 | 1.00 |
| 20% | 1000 | accurate | proportional | wilson_cc | 198 | 97.4% | 0.0192 | 0.0495 | 0.39 | 94.5% | 0.0177 | 1.08 |
| 20% | 1000 | accurate | neyman | wilson | 305 | 95.5% | 0.0170 | 0.0495 | 0.34 | 94.5% | 0.0177 | 0.96 |
| 20% | 1000 | accurate | neyman | wilson_cc | 305 | 97.1% | 0.0183 | 0.0495 | 0.37 | 94.5% | 0.0177 | 1.03 |
| 20% | 1000 | accurate | fixed_share | wilson | 500 | 95.4% | 0.0182 | 0.0495 | 0.37 | 94.5% | 0.0177 | 1.03 |
| 20% | 1000 | accurate | fixed_share | wilson_cc | 500 | 97.1% | 0.0199 | 0.0495 | 0.40 | 94.5% | 0.0177 | 1.12 |
| 20% | 1000 | noisy | proportional | wilson | 230 | 95.0% | 0.0390 | 0.0495 | 0.79 | 94.8% | 0.0392 | 1.00 |
| 20% | 1000 | noisy | proportional | wilson_cc | 230 | 95.8% | 0.0404 | 0.0495 | 0.82 | 94.8% | 0.0392 | 1.03 |
| 20% | 1000 | noisy | neyman | wilson | 366 | 95.0% | 0.0372 | 0.0495 | 0.75 | 94.8% | 0.0392 | 0.95 |
| 20% | 1000 | noisy | neyman | wilson_cc | 366 | 95.8% | 0.0386 | 0.0495 | 0.78 | 94.8% | 0.0392 | 0.98 |
| 20% | 1000 | noisy | fixed_share | wilson | 500 | 95.0% | 0.0386 | 0.0495 | 0.78 | 94.8% | 0.0392 | 0.99 |
| 20% | 1000 | noisy | fixed_share | wilson_cc | 500 | 95.9% | 0.0402 | 0.0495 | 0.81 | 94.8% | 0.0392 | 1.03 |
| 20% | 1000 | biased | proportional | wilson | 116 | 95.1% | 0.0398 | 0.0495 | 0.80 | 94.5% | 0.0399 | 1.00 |
| 20% | 1000 | biased | proportional | wilson_cc | 116 | 95.8% | 0.0411 | 0.0495 | 0.83 | 94.5% | 0.0399 | 1.03 |
| 20% | 1000 | biased | neyman | wilson | 125 | 94.9% | 0.0398 | 0.0495 | 0.80 | 94.5% | 0.0399 | 1.00 |
| 20% | 1000 | biased | neyman | wilson_cc | 125 | 95.7% | 0.0411 | 0.0495 | 0.83 | 94.5% | 0.0399 | 1.03 |
| 20% | 1000 | biased | fixed_share | wilson | 500 | 95.0% | 0.0496 | 0.0495 | 1.00 | 94.5% | 0.0399 | 1.24 |
| 20% | 1000 | biased | fixed_share | wilson_cc | 500 | 95.8% | 0.0513 | 0.0495 | 1.04 | 94.5% | 0.0399 | 1.29 |

## Regenerate

```sh
uv run python scripts/coverage_stratified.py
uv run python scripts/coverage_stratified.py --match
```

The first command prints the Table (PPI++ columns from
`scripts/coverage_ppi.py`, `--ppi-reps 20000 --seed 20261214`). The second
prints the review-matching table. All 162 exact cells, including the 2
shortfalls, are pinned in `tests/test_stratified.py`.
