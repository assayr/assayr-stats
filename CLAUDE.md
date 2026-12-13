# Assayr

Assayr estimates how often AI agents in FCA-regulated firms make harmful
customer decisions, with valid confidence intervals. An AI judge scores every
decision; a risk-weighted sample gets human review; prediction-powered
inference corrects the judge's bias.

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
