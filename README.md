# assayr-stats

Estimators, a stratified sampler and an anytime-valid monitor for measuring
how often an AI agent makes harmful decisions, with valid confidence
intervals. Pure Python, no runtime dependencies, Python 3.12 or later.

```
pip install assayr-stats
```

The setting: an AI judge looks at every decision, humans review a sample, and
you want the true harm rate with an interval you can defend. Harm rates are
often rare (around 1%), and that is where the usual normal intervals fail.
Every method here has been checked by simulation for coverage and width. The
results are in [`docs/simulations/`][sims], linked from each section below.

## Which method to use

| situation | use |
|---|---|
| a simple random sample of human labels | `classical`, Wilson interval |
| fewer than about 5 harms expected among the labels | `classical` or `stratified` with `method="wilson_cc"` |
| an AI judge has flagged every decision (the default design) | `stratified`: sample within flagged and unflagged strata, Neyman allocation |
| at least about 50 harms expected among the labels | `ppi` is also valid, and can be narrower |
| watching the rate period after period against a tolerance | `sequential`, never a fresh interval each period |

The verdict-stratified estimator is the default because the judge only
decides where to look. Its errors make the estimate less precise but cannot
bias it. Prediction-powered inference (PPI, PPI++) is kept as an option only:
its normal interval under-covers when few harms are labelled, including at a
1% rate with every sample size up to 1,000 ([ppi.md]).

## `assayr_stats.classical`

Wald, Wilson and Wilson-CC (continuity-corrected) intervals for a simple
random sample of 0/1 labels. Wald is a baseline only. Wilson-CC is the safe
choice for rare rates. Evidence: [classical.md].

```python
>>> from assayr_stats.classical import estimate_from_counts, estimate_harm_rate
>>> est = estimate_from_counts(3, 400, method="wilson_cc")
>>> est.estimate, round(est.lower, 4), round(est.upper, 4)
(0.0075, 0.0019, 0.0236)
>>> estimate_harm_rate([0, 1, 0, 0, 0, 0, 0, 0, 0, 0]).estimate
0.1

```

## `assayr_stats.stratified`

The verdict-stratified estimator `sum_s W_s p_s`. Strata come from the
judge's verdicts (`strata_from_verdicts`) or score bins
(`strata_from_scores`); their weights are known exactly. `allocate` splits
the reviews (proportional, Neyman from pilot rates, or a fixed share for the
flagged stratum), `stratified_sample` draws them, and the interval joins the
per-stratum Wilson or Wilson-CC intervals by MOVER (Zou and Donner 2008).
`exact_coverage` gives exact coverage and expected width for a design.
Evidence: [stratified.md].

```python
>>> from assayr_stats.stratified import allocate, stratified_from_counts
>>> sizes = [47_000, 3_000]  # not flagged, flagged by the judge
>>> allocate(sizes, 600, "neyman", prior_rates=[0.002, 0.30])
[363, 237]
>>> est = stratified_from_counts(sizes, harms=[1, 52], ns=[200, 200])
>>> round(est.estimate, 4), round(est.lower, 4), round(est.upper, 4)
(0.0203, 0.0152, 0.0421)

```

With the labels themselves, `stratified_harm_rate(strata, labels,
labelled_index)` does the counting.

## `assayr_stats.ppi`

PPI (Angelopoulos et al. 2023) and power-tuned PPI++ (Angelopoulos, Duchi and
Zrnic 2023): the judge's predictions on every decision, corrected by the
human labels on a simple random sample. Results match `ppi_py` before
clipping to [0, 1]. Use it only when about 50 or more harms are expected in
the labelled sample; below that it under-covers. Evidence: [ppi.md].

```python
>>> import random
>>> from assayr_stats.ppi import ppi_harm_rate
>>> rng = random.Random(1)
>>> truth = [int(rng.random() < 0.2) for _ in range(20_000)]
>>> judge = [y if rng.random() < 0.9 else 1 - y for y in truth]
>>> sample = rng.sample(range(20_000), 1_000)
>>> est = ppi_harm_rate(judge, [truth[i] for i in sample], sample)
>>> est.method, round(est.estimate, 4), round(est.lower, 4), round(est.upper, 4)
('ppi++', 0.2027, 0.1847, 0.2207)

```

## `assayr_stats.sequential`

An anytime-valid test, period after period, of whether the harm rate has gone
above a tolerance. Each period's e-value is a likelihood ratio with a
beta-binomial bet set by the period before, over the largest hypergeometric
likelihood under the null. The product of e-values is the wealth; an alert
fires when it reaches `1 / alpha`. The chance of ever raising a false alert is
at most alpha however many periods are looked at, so do not use repeated
per-period intervals instead. An alert means at least one period since
monitoring started was above the tolerance, not that the current one is.
`lower_bounds` gives a running lower bound on that rate. Evidence:
[sequential.md].

```python
>>> from assayr_stats.sequential import PeriodCounts, monitor
>>> sizes = (9_500, 500)  # not flagged, flagged
>>> weeks = [
...     PeriodCounts(sizes=sizes, ns=(100, 100), harms=(0, 10)),
...     PeriodCounts(sizes=sizes, ns=(100, 100), harms=(1, 30)),
...     PeriodCounts(sizes=sizes, ns=(100, 100), harms=(2, 45)),
...     PeriodCounts(sizes=sizes, ns=(100, 100), harms=(3, 50)),
... ]
>>> result = monitor(weeks, tolerance=0.02, alpha=0.05)
>>> result.alert_period, result.bets
(3, (False, False, True, True))
>>> result.lower_bounds
(0.0, 0.0, 0.0185, 0.024)

```

**Spending alpha across restarts.** After an alert an operator may
acknowledge it and start a new sequence. Treat alpha as a lifetime budget for
one monitor: sequence k gets `sequence_alpha(alpha, k) = alpha 6 / (pi^2 k^2)`.
These sum to alpha, so the chance of any false alert over the monitor's life
stays at most alpha. `lifetime_false_alert_bound` gives the bound when earlier
sequences ran at other alphas.

```python
>>> from assayr_stats.sequential import lifetime_false_alert_bound, sequence_alpha
>>> [round(sequence_alpha(0.05, k), 4) for k in (1, 2, 3)]
[0.0304, 0.0076, 0.0034]
>>> round(lifetime_false_alert_bound([0.05], alpha=0.05), 4)  # sequence 1 at full alpha
0.0696

```

**The half-mix first bet.** A restarted sequence's first bet is set by the
period before it, usually the one that raised the alert. If the rate has
gone back to normal, that bet loses and the new sequence starts deep in debt.
`first_bet="half_mix"` bets half the wealth (`1/2 E + 1/2`), which is still an
e-value, so the loss is at most `log 2`. Fix the rule before the first
period's labels exist.

```python
>>> alerting = weeks[3]
>>> quiet = PeriodCounts(sizes=sizes, ns=(100, 100), harms=(1, 4))
>>> for rule in ("full", "half_mix"):
...     r = monitor([quiet], tolerance=0.02, alpha=sequence_alpha(0.05, 2),
...                 previous=alerting, first_bet=rule)
...     print(rule, round(r.log_wealth[0], 2))
full -17.76
half_mix -0.69

```

## Simulation evidence

| module | what was checked | doc |
|---|---|---|
| `classical` | coverage and width of Wald, Wilson and Wilson-CC at 1%, 5% and 20% with n = 100 to 1,000 | [classical.md] |
| `ppi` | coverage and width of PPI and PPI++ with accurate, noisy and biased judges; reviews needed to match Wilson | [ppi.md] |
| `stratified` | exact coverage and width by allocation and interval; reviews needed to match Wilson | [stratified.md] |
| `sequential` | false alerts over 100 periods and across restarts; detection delay by rise, judge and sequence | [sequential.md] |

The pass floor throughout is 93% coverage for a nominal 95% interval. All
data is synthetic.

## Licence

Apache-2.0. See [LICENSE][license] and the [changelog][changelog].

[sims]: https://github.com/assayr/assayr-stats/tree/v0.2.0/docs/simulations
[classical.md]: https://github.com/assayr/assayr-stats/blob/v0.2.0/docs/simulations/classical.md
[ppi.md]: https://github.com/assayr/assayr-stats/blob/v0.2.0/docs/simulations/ppi.md
[stratified.md]: https://github.com/assayr/assayr-stats/blob/v0.2.0/docs/simulations/stratified.md
[sequential.md]: https://github.com/assayr/assayr-stats/blob/v0.2.0/docs/simulations/sequential.md
[license]: https://github.com/assayr/assayr-stats/blob/v0.2.0/LICENSE
[changelog]: https://github.com/assayr/assayr-stats/blob/v0.2.0/CHANGELOG.md
