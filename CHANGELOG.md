# Changelog

All notable changes to assayr-stats. Versions follow
[Semantic Versioning](https://semver.org/). Before 1.0 a minor version may
change the API.

## 0.2.0 (2026-12-16)

First release on PyPI.

### Added

- `assayr_stats.sequential`: anytime-valid monitoring of a harm rate against a
  tolerance, period after period.
  - `monitor` runs a likelihood-ratio e-process over `PeriodCounts`. Each
    period's e-value has a beta-binomial bet, set by the period before, over
    the largest hypergeometric likelihood under the null (universal
    inference). It stays exact for adaptive two-phase designs. A period whose
    bet implies a rate at or below the tolerance bets nothing. The alert fires
    when the wealth reaches `1 / alpha`; `lower_bounds` gives a running lower
    bound by inversion.
  - `sequence_alpha`, `sequence_alpha_spent` and `lifetime_false_alert_bound`
    spend a lifetime alpha across restarts: the k-th sequence gets
    `alpha 6 / (pi^2 k^2)`, so the chance of any false alert over a monitor's
    life is at most alpha.
  - `monitor(..., first_bet="half_mix")` and `half_mix_log_evalue`: a
    restarted sequence's first period bets half its wealth (`1/2 E + 1/2`),
    so a new sequence that starts after the rate has gone back to normal
    loses at most `log 2`. `first_bet="full"` stays the default.
    `MonitorResult.first_bet` records the rule used.
- `docs/simulations/sequential.md` and `scripts/sequential_sim.py`: false
  alerts over 100 periods and over five restarted sequences, and detection
  delay by rise, judge and sequence. Runs not caught within the horizon count
  as slower than every caught run in the delay quantiles.
- README sections and examples for every module, checked by a doctest.
- Package metadata: classifiers, keywords and project URLs. Tested on Python
  3.12, 3.13 and 3.14.
- Release workflow that publishes to PyPI from a version tag by trusted
  publishing.

## 0.1.0 (2026-12-14)

Tagged on GitHub only; not published to PyPI.

### Added

- `assayr_stats.classical`: Wald, Wilson and Wilson-CC intervals for a simple
  random sample of 0/1 human labels (`estimate_harm_rate`,
  `estimate_from_counts`).
- `assayr_stats.ppi`: PPI and power-tuned PPI++ (`ppi_harm_rate`,
  `ppi_from_sums`), matching `ppi_py` before clipping to [0, 1].
- `assayr_stats.stratified`: the verdict-stratified estimator `sum W_s p_s`
  with MOVER-Wilson and MOVER-Wilson-CC intervals; strata from verdicts or
  score bins; proportional, Neyman and fixed-share allocation; a stratified
  sampler; exact coverage and expected width.
- Simulation docs for each estimator (`docs/simulations/classical.md`,
  `ppi.md`, `stratified.md`), including the reviews each needs to match
  Wilson's width at n = 1,000. PPI++ under-covers when fewer than about 50
  harms are expected among the labels, so it is not the default.
