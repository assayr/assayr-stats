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
5.6 minutes on one core (2026-12-15).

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
alert within 40 periods of the rise counts as not detected within 5 or 10
periods.

| base | risen | tolerance | judge | alerts before the rise | median periods | 90th pct periods | within 5 | within 10 | median reviews |
|---|---|---|---|---|---|---|---|---|---|
| 1% | 3% | 2% | accurate | 0 | 1 | 2 | 100.0% | 100.0% | 400 |
| 1% | 3% | 2% | noisy | 0 | 7 | >40 | 26.6% | 43.5% | 2800 |
| 1% | 3% | 2% | biased | 0 | 7 | >40 | 22.4% | 35.9% | 2800 |
| 1% | 4% | 2% | accurate | 0 | 1 | 1 | 100.0% | 100.0% | 400 |
| 1% | 4% | 2% | noisy | 0 | 2 | 3 | 99.4% | 100.0% | 800 |
| 1% | 4% | 2% | biased | 0 | 2 | 4 | 99.1% | 100.0% | 800 |
| 1% | 6% | 2% | accurate | 0 | 1 | 1 | 100.0% | 100.0% | 400 |
| 1% | 6% | 2% | noisy | 0 | 2 | 2 | 100.0% | 100.0% | 800 |
| 1% | 6% | 2% | biased | 0 | 2 | 2 | 100.0% | 100.0% | 800 |
| 5% | 8% | 6% | accurate | 0 | 1 | 1 | 100.0% | 100.0% | 400 |
| 5% | 8% | 6% | noisy | 0 | 8 | 21 | 34.9% | 64.1% | 3200 |
| 5% | 8% | 6% | biased | 0 | 9 | 27 | 27.5% | 50.6% | 3600 |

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
  takes a median of 7 to 9 periods. 1% to 3% often takes more than 40. At
  400 reviews a period these rises are hard to tell from the tolerance. More
  reviews per period, or a better judge, shorten the delay.

### Pinned cases

`tests/test_sequential.py::test_simulation_grid` reruns the grid with 500
repeats (`uv run pytest -m slow`). It checks every false-alarm rate against
alpha plus 2 Monte Carlo standard errors, and pins the set of rises **not**
detected within 10 periods in at least 95% of runs:

- 1% to 3%, noisy and biased judges;
- 5% to 8%, noisy and biased judges.

## Regenerate

```sh
uv run python scripts/sequential_sim.py --reps 2000 --seed 20261215 > out.md
uv run pytest -m slow
```
