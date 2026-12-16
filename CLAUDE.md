# Assayr

Assayr estimates how often AI agents in FCA-regulated firms make harmful
customer decisions, with valid confidence intervals. An AI judge flags every
decision; a sample from the flagged and unflagged strata gets human review; a
verdict-stratified estimator gives the harm rate. The judge only decides where
to look, so its errors cannot bias the estimate.

## What this library offers
- `assayr_stats.classical`: Wald (baseline only), Wilson and Wilson-CC
  intervals for a simple random sample.
- `assayr_stats.stratified` (the default estimator): `sum W_s p_s` over judge
  verdict strata with MOVER-Wilson or MOVER-Wilson-CC intervals, allocation
  (proportional, Neyman, fixed share), a stratified sampler, exact coverage.
- `assayr_stats.ppi`: PPI and PPI++, kept as an optional estimator only.
- `assayr_stats.sequential`: the anytime-valid likelihood-ratio e-process for
  monitoring a rate against a tolerance across periods, with lifetime alpha
  spending across restarts (`sequence_alpha`) and the half-mix first bet for
  a restarted sequence (`first_bet="half_mix"`).

## Estimator decision
- PPI/PPI++ was rejected as the default for rare harm rates. Its normal
  interval under-covers when fewer than about 50 harms are expected among the
  labels: PPI++ falls below 93% coverage in every 1% cell up to n = 1,000
  (`docs/simulations/ppi.md`). Use it only above that.
- Default: the verdict-stratified estimator with Neyman allocation.
- Wilson-CC (`method="wilson_cc"`) when fewer than about 5 harms are
  expected among the labels.
- Monitoring across periods: the e-process, never repeated per-period
  intervals.

## Repos
- assayr (private): simulator, active sampler, judge calibration,
  services, review workbench, evidence packs. Proprietary - never copy into
  assayr-stats.
- assayr-stats (this repo, public, Apache-2.0): published estimators,
  stratified sampler, sample-size planner only.

## Rules
- Python 3.12, uv, pytest, ruff. Every function gets tests.
- Statistical code must be checked by simulation: report coverage and width.
- Never use real personal data, HMRC data or any employer's data. Use only
  synthetic data, public data (CFPB) or partner data under NDA.
- No secrets in the repo; use .env (gitignored).
- Small commits, one build step per commit.

## TRL 6 pass criteria
1. 95% intervals cover the true rate in >=93% of repeated trials.
2. >=25% fewer human reviews than simple random sampling, same width.
3. >=50,000 decisions processed end to end in one run.
4. Alert fires within a set number of days of a planted harm-rate rise.
5. Evidence pack generated automatically.

## Commands
- `uv sync`; `uv run pytest` (the README examples run as a doctest in
  `tests/test_readme.py`); `uv run pytest -m slow` for the simulation grids.
- `uv run ruff check --fix .`; `uv run ruff format .`.
- `uv run python scripts/<coverage_classical|coverage_ppi|coverage_stratified|sequential_sim>.py`
  regenerates a simulation doc's tables.

## Releasing
- Bump `version` in `pyproject.toml`, run `uv lock`, add a `CHANGELOG.md`
  entry, update the README's `v<version>` links, commit and push.
- Tag `v<version>` and push the tag. `.github/workflows/release.yml` checks the
  tag matches the version, runs ruff and the tests, builds, checks the wheel and
  sdist hold only the library, and publishes to PyPI by trusted publishing
  (GitHub environment `pypi`). No PyPI token is stored anywhere.
