# Likelihood-ratio e-process: false alarms and detection delay

Checks `assayr_stats.sequential`, an anytime-valid test of whether a harm rate
has risen above a tolerance, looked at again after every period.

## Why not repeated intervals

A firm looks at its harm-rate estimate every period (week or month). If it
raised an alarm whenever a period's 95% interval lay above the tolerance, each
look would carry about a 2.5% false-alarm chance. Over 100 looks, false alarms
become near certain. An **anytime-valid** method keeps the chance of *ever*
raising a false alarm below alpha, however many periods are looked at.

## The method

Each period is a frame of N decisions with a fixed true number K of harmful
ones. The only randomness is which decisions humans label: a simple random
sample of `n_s` from each stratum's `N_s` (strata come from an AI judge's
verdict). So the harmful count in stratum s, `h_s`, is hypergeometric.

**Null at level m:** in every period so far, `K <= floor(m N)`.

**One period's e-value:**

    E(m) = prod_s BetaBinom(h_s; n_s, a_s, b_s)
           / max_{sum K_s <= floor(m N)} prod_s Hyp(h_s; N_s, K_s, n_s)

- **Denominator.** The largest likelihood the null allows: universal
  inference (Wasserman, Ramdas and Balakrishnan 2020). It is computed exactly.
  Each term is log-concave in `K_s`, so the constrained maximum takes the
  largest marginal gains first. It is found by bisection on the gain
  threshold, then a greedy fill. The tests check it against brute force.
- **Numerator.** The probability of the labels when each stratum's harmful
  count is drawn from a beta-binomial. A simple random sample from a
  beta-binomial population is beta-binomial (tested), so the numerator is
  closed-form and never 0.
- **Validity.** For any true K in the null, the denominator is at least the
  likelihood at the true K, so `E[E(m)] <= sum_h BetaBinom(h) = 1`. The tests
  check this by exact enumeration over small populations, at the boundary and
  inside the null.
- **Adaptive designs.** If phase 2's size depends on the pilot's labels, the
  probability of the whole path is `prod_s Hyp(h_s; N_s, K_s, n_s)` times
  `Hyp(h1_s; n_s, h_s, p_s)`, which does not involve K. The factor cancels, so
  the same e-value stays exact. A test enumerates every path of an adaptive
  design.
- **The bet.** `(a_s, b_s)` must be fixed before the period's labels are seen.
  They are the previous period's Jeffreys posterior in the same stratum,
  `Beta(h_s + 1/2, n_s - h_s + 1/2)`, scaled down to weigh at most 30 labels
  (the mean is kept). The overall rate they imply is
  `sum_s W_s a_s / (a_s + b_s)`, with this period's stratum shares `W_s`. If
  that rate is at or below the tolerance, the period **bets nothing**
  (E = 1).
- **Wealth and alert.** The wealth `W_t(m)` is the product of the periods'
  e-values. It is a test supermartingale under the null, so Ville's
  inequality gives `P(sup_t W_t >= 1 / alpha) <= alpha`. The alert fires when
  `W_t(tolerance) >= 1 / alpha`.
- **Lower bound.** The skip rule uses the tolerance, not m, so `E(m)` falls as
  m grows. `L_t` is the largest grid point (step 0.0005) at which the wealth
  reaches `1 / alpha`, kept as a running maximum.

**Restarts: a lifetime alpha.** After an alert an operator may acknowledge
it and start a new sequence, a new e-process over the frames that follow.
With the full alpha in every sequence, k sequences could raise a false alert
with probability up to k alpha. `sequence_alpha(alpha, k)` gives the k-th
sequence `alpha 6 / (pi^2 k^2)`. These sum to alpha (`sum 1/k^2 = pi^2/6`),
and each sequence is valid given everything before its start, so by the
union bound the chance of any false alert over the monitor's whole life is
at most alpha. `lifetime_false_alert_bound` gives the bound when earlier
sequences ran at other alphas.

**A restarted sequence's first bet** (added 2026-12-16). A new sequence may
take its first bet from the period before it, typically the frame that
alerted (`previous`). `monitor(..., first_bet="full")`, the default and the
rule used so far, uses that period's e-value E. When the rate has gone back
to normal the bet loses, and the new sequence starts in debt.
`first_bet="half_mix"` uses `E' = 1/2 E + 1/2` for that one period: half the
wealth on the bet, half kept. Under the null `E[E'] <= 1/2 E[E] + 1/2 <= 1`,
so `E'` is an e-value, and it falls as m grows, so the lower bound still
holds. It loses at most `log 2`, and gains at least `log E - log 2`. Every
later period is unchanged. The rule must be fixed before the first period's
labels exist. `tests/test_sequential.py` checks `E[E'] <= 1` by exact
enumeration over small populations, at every split of the boundary count
and inside the null.

**What an alert means.** At least one period since monitoring started had a
harm rate above the tolerance. `L_t` means that no rate up to `L_t` can have
held as a ceiling in every period; at least one period was above it. Neither
is a statement about the current rate.

**Why the stratum shares may be used in the bet.** A frame's strata are fixed
when it is frozen, before any of its decisions are labelled. The e-value is
valid conditional on the frame, so the current `W_s` may set the bet. This
lets a judge that flags more decisions after a rise start the betting in the
rise period itself.

## Simulation

Each period is a fresh population of N = 50,000 decisions with exactly
K = round(rate x N) harmful ones. In the boundary case K is
`floor(tolerance x N)`. A judge with a given sensitivity and specificity flags
them:

| judge | sensitivity | specificity |
|---|---|---|
| accurate | 0.95 | 0.99 |
| noisy | 0.75 | 0.90 |
| biased | 0.50 | 0.98 |

Humans label n = 400 per period with a fixed Neyman allocation: prior rates
from Bayes' rule on the judge and the baseline rate, and at least 10 per
stratum. The two-phase adaptive design is simulated in the private assayr
repository. alpha = 0.05, 2,000 repeats per row, seed 20261215. Run time was
5.6 minutes on one core (2026-12-15). The detection-delay table was
regenerated on 2026-12-16 after a fix (see the correction below); its rise
scenarios took 3.4 minutes.

### False alarms over 100 periods, true rate never above the tolerance

| true rate | judge | runs that ever alert | alpha + 2 MC s.e. |
|---|---|---|---|
| exactly at the tolerance (2%), every period | accurate | 0.00% (0/2000) | 5.97% |
| varying in [0.5%, 2%] | accurate | 0.00% (0/2000) | 5.97% |
| constant 1% | accurate | 0.00% (0/2000) | 5.97% |
| exactly at the tolerance (2%), every period | noisy | 0.05% (1/2000) | 5.97% |
| varying in [0.5%, 2%] | noisy | 0.00% (0/2000) | 5.97% |
| constant 1% | noisy | 0.00% (0/2000) | 5.97% |
| exactly at the tolerance (2%), every period | biased | 0.10% (2/2000) | 5.97% |
| varying in [0.5%, 2%] | biased | 0.00% (0/2000) | 5.97% |
| constant 1% | biased | 0.00% (0/2000) | 5.97% |

The rate exactly at the tolerance in every period is the hardest null. Even
there, false alarms are far below alpha. Universal inference is
conservative: the denominator takes the best null fit for each period, not
the true one.

### Detection delay

The rate rises at period 10. The delay is counted from the rise period: an
alert in the rise period itself is a delay of 1. Reviews are the labels taken
from the rise period up to and including the alerting period. A run with no
alert within 40 periods of the rise counts as slower than 40 periods in every
column: in the shares within 5 and 10 periods, and in the median and 90th
percentile of periods and reviews. ">40" means the quantile falls on such a
run.

| base | risen | tolerance | judge | alerts before the rise | median periods | 90th pct periods | within 5 | within 10 | median reviews |
|---|---|---|---|---|---|---|---|---|---|
| 1% | 3% | 2% | accurate | 0 | 1 | 2 | 100.0% | 100.0% | 400 |
| 1% | 3% | 2% | noisy | 0 | 14 | >40 | 26.6% | 43.5% | 5600 |
| 1% | 3% | 2% | biased | 0 | 24 | >40 | 22.4% | 35.9% | 9600 |
| 1% | 4% | 2% | accurate | 0 | 1 | 1 | 100.0% | 100.0% | 400 |
| 1% | 4% | 2% | noisy | 0 | 2 | 3 | 99.4% | 100.0% | 800 |
| 1% | 4% | 2% | biased | 0 | 2 | 4 | 99.1% | 100.0% | 800 |
| 1% | 6% | 2% | accurate | 0 | 1 | 1 | 100.0% | 100.0% | 400 |
| 1% | 6% | 2% | noisy | 0 | 2 | 2 | 100.0% | 100.0% | 800 |
| 1% | 6% | 2% | biased | 0 | 2 | 2 | 100.0% | 100.0% | 800 |
| 5% | 8% | 6% | accurate | 0 | 1 | 1 | 100.0% | 100.0% | 400 |
| 5% | 8% | 6% | noisy | 0 | 8 | 24 | 34.9% | 64.1% | 3200 |
| 5% | 8% | 6% | biased | 0 | 10 | 40 | 27.5% | 50.6% | 4000 |

- **The first period after a rise usually adds little evidence.** Its bet is
  set from the period before, which was below the tolerance, so it bets
  nothing. Evidence starts with the next period, so the delay is usually at
  least 2. This is the price of not losing evidence in quiet periods. A test
  that bet in every period would lose a little in each quiet period and then
  need longer to recover.
- **The exception is the accurate judge.** After a rise it flags many more
  decisions, so the flagged stratum's share grows. With the previous period's
  stratum rates, the implied rate then lies above the tolerance, and the rise
  period bets and usually alerts at once. A noisy or biased judge's flagged
  share moves too little for this.
- **Small rises with a poor judge are slow.** A rise from 1% to 3% against a
  2% tolerance, or from 5% to 8% against 6%, with the noisy or biased judge
  takes a median of 8 to 24 periods: 8 (noisy) and 10 (biased) for 5% to
  8%, 14 and 24 for 1% to 3%. For 1% to 3% the 90th percentile is beyond
  40 periods. At 400 reviews a period these rises are hard to
  tell from the tolerance. More reviews per period, or a better judge,
  shorten the delay.

**Correction (2026-12-16).** Until this date the medians and 90th
percentiles in the table above, of periods and of reviews, were taken over
the runs that alerted within 40 periods only. Runs not caught were left
out, so the slow rises looked faster than they are. They now count as
slower than 40 periods (`delay_quantile` in `scripts/sequential_sim.py`;
`tests/test_sequential.py::test_delay_quantiles_count_missed_runs_as_beyond_the_horizon`
fails on the old rule). Same runs and seed; the shares within 5 and 10
periods were already right and did not change. Figures that changed:

| rise | judge | median periods | 90th pct periods | median reviews |
|---|---|---|---|---|
| 1% to 3% | noisy | 7 → 14 | >40 (same) | 2800 → 5600 |
| 1% to 3% | biased | 7 → 24 | >40 (same) | 2800 → 9600 |
| 5% to 8% | noisy | 8 (same) | 21 → 24 | 3200 (same) |
| 5% to 8% | biased | 9 → 10 | 27 → 40 | 3600 → 4000 |

The sentence on small rises said "a median of 7 to 9 periods"; it now says
8 to 24. No other row changed. The restart table below already counted
missed runs this way and is unchanged.

### Pinned cases

`tests/test_sequential.py::test_simulation_grid` reruns the grid with 500
repeats (`uv run pytest -m slow`). It checks every false-alarm rate against
alpha plus 2 Monte Carlo standard errors, and pins the set of rises **not**
detected within 10 periods in at least 95% of runs:

- 1% to 3%, noisy and biased judges;
- 5% to 8%, noisy and biased judges.

### Restarts

The spending rule against the rule before it ("alpha each": the full alpha
in every sequence). At alpha 0.05 the k-th sequence alerts at log wealth
3.49, 4.88 and 5.69 for k = 1, 2, 3, against 3.00 in every sequence before.
2,000 repeats per row, seed 20261215, 31.5 minutes on one core (2026-12-16).

**False alerts over the whole life of a monitor.** Cycles: up to 5
sequences; each has 20 periods at or below the 2% tolerance, then a rise to
4% until it alerts; the next sequence's first bet comes from the alerting
frame, the hardest start for a quiet sequence. Forced: 5 sequences of 20
periods exactly at the tolerance, restarted whether or not they alert. A
false alert is any alert while the rate is at or below the tolerance.

| scenario | null periods | judge | rule | runs with any false alert | alpha + 2 MC s.e. | mean sequences started |
|---|---|---|---|---|---|---|
| cycles | exactly at the tolerance (2%) | accurate | spending | 0.00% (0/2000) | 5.97% | 5.00 |
| cycles | exactly at the tolerance (2%) | accurate | alpha each | 0.20% (4/2000) | 5.97% | 5.00 |
| cycles | varying in [0.5%, 2%] | accurate | spending | 0.00% (0/2000) | 5.97% | 5.00 |
| cycles | varying in [0.5%, 2%] | accurate | alpha each | 0.00% (0/2000) | 5.97% | 5.00 |
| forced | exactly at the tolerance (2%) | accurate | spending | 0.00% (0/2000) | 5.97% | 5.00 |
| forced | exactly at the tolerance (2%) | accurate | alpha each | 0.00% (0/2000) | 5.97% | 5.00 |
| cycles | exactly at the tolerance (2%) | noisy | spending | 0.00% (0/2000) | 5.97% | 5.00 |
| cycles | exactly at the tolerance (2%) | noisy | alpha each | 0.35% (7/2000) | 5.97% | 4.99 |
| cycles | varying in [0.5%, 2%] | noisy | spending | 0.00% (0/2000) | 5.97% | 5.00 |
| cycles | varying in [0.5%, 2%] | noisy | alpha each | 0.00% (0/2000) | 5.97% | 5.00 |
| forced | exactly at the tolerance (2%) | noisy | spending | 0.05% (1/2000) | 5.97% | 5.00 |
| forced | exactly at the tolerance (2%) | noisy | alpha each | 0.10% (2/2000) | 5.97% | 5.00 |
| cycles | exactly at the tolerance (2%) | biased | spending | 0.00% (0/2000) | 5.97% | 5.00 |
| cycles | exactly at the tolerance (2%) | biased | alpha each | 0.20% (4/2000) | 5.97% | 4.99 |
| cycles | varying in [0.5%, 2%] | biased | spending | 0.00% (0/2000) | 5.97% | 5.00 |
| cycles | varying in [0.5%, 2%] | biased | alpha each | 0.00% (0/2000) | 5.97% | 5.00 |
| forced | exactly at the tolerance (2%) | biased | spending | 0.05% (1/2000) | 5.97% | 5.00 |
| forced | exactly at the tolerance (2%) | biased | alpha each | 0.15% (3/2000) | 5.97% | 5.00 |

**Detection delay by sequence.** The rise is at period 10 of the sequence,
counted from the rise period. A later sequence's first bet comes from the
frame that alerted before it, drawn at the risen rate, with
`first_bet="full"`; the private assayr repository simulates the half mix on
its two-phase design. Each cell: median
periods (share caught within 3 periods). Runs not caught within 40 periods
count as slower than 40 in the median, as in the table above.

| base | risen | tolerance | judge | alpha each, seq 1 | alpha each, seq 2+ | spending, seq 1 | spending, seq 2 | spending, seq 3 | alerts before the rise |
|---|---|---|---|---|---|---|---|---|---|
| 1% | 3% | 2% | accurate | 1 (100.0%) | 1 (100.0%) | 1 (100.0%) | 1 (100.0%) | 1 (100.0%) | 0 |
| 1% | 3% | 2% | noisy | 13 (16.3%) | 33 (4.7%) | 16 (12.8%) | >40 (1.9%) | >40 (1.3%) | 0 |
| 1% | 3% | 2% | biased | 27 (11.9%) | >40 (3.6%) | 34 (9.7%) | >40 (1.8%) | >40 (1.1%) | 0 |
| 1% | 4% | 2% | accurate | 1 (100.0%) | 1 (100.0%) | 1 (100.0%) | 1 (100.0%) | 1 (100.0%) | 0 |
| 1% | 4% | 2% | noisy | 2 (90.5%) | 3 (65.4%) | 2 (89.3%) | 3 (53.7%) | 4 (48.6%) | 0 |
| 1% | 4% | 2% | biased | 2 (88.0%) | 3 (53.6%) | 2 (85.8%) | 4 (41.0%) | 4 (36.5%) | 0 |
| 1% | 6% | 2% | accurate | 1 (100.0%) | 1 (100.0%) | 1 (100.0%) | 1 (100.0%) | 1 (100.0%) | 0 |
| 1% | 6% | 2% | noisy | 2 (100.0%) | 2 (100.0%) | 2 (100.0%) | 2 (100.0%) | 2 (100.0%) | 0 |
| 1% | 6% | 2% | biased | 2 (100.0%) | 2 (100.0%) | 2 (100.0%) | 2 (100.0%) | 2 (100.0%) | 0 |
| 5% | 8% | 6% | accurate | 1 (100.0%) | 1 (100.0%) | 1 (100.0%) | 1 (100.0%) | 1 (100.0%) | 0 |
| 5% | 8% | 6% | noisy | 8 (15.3%) | 12 (6.3%) | 9 (12.9%) | 14 (3.1%) | 15 (2.4%) | 0 |
| 5% | 8% | 6% | biased | 10 (13.6%) | 15 (6.2%) | 11 (11.5%) | 18 (3.5%) | 19 (2.7%) | 0 |

- **False alerts.** With the rate held exactly at the tolerance between
  rises, the rule before gave 0.20% to 0.35% of runs a false alert over 5
  sequences; spending gave none. Forced restarts gave at most 0.15% (alpha
  each) and 0.05% (spending). All are far below alpha: the method is
  conservative, so the k x alpha risk is a bound, not what happens here.
- **Clear rises cost nothing.** The accurate judge catches every rise in the
  rise period in every sequence, and 1% to 6% takes 2 periods for every
  judge and sequence.
- **Rises at twice the tolerance with a weak judge slow down.** At 1% to 4%
  the noisy judge caught 89.3% within 3 periods in sequence 1 (90.5%
  before), 53.7% in sequence 2 and 48.6% in sequence 3 (65.4% before).
- **A restart costs time even without spending.** A new sequence's first
  period bets on the alerting frame. When the rate is back to normal, that
  bet loses, and the rise must win the loss back. So sequence 2 is slower
  than sequence 1 under both rules.
- **Small rises with a weak judge, already slow, get slower:** 1% to 3% with
  the noisy or biased judge is caught within 3 periods in under 2% of runs
  in sequences 2 and 3.

`tests/test_sequential.py::test_simulation_grid` (slow) also reruns these at
500 repeats and checks every lifetime false-alert rate against alpha plus 2
Monte Carlo standard errors.

## Regenerate

```sh
uv run python scripts/sequential_sim.py --reps 2000 --seed 20261215 > out.md
uv run python scripts/sequential_sim.py --reps 2000 --seed 20261215 --only-restarts
uv run pytest -m slow
```
