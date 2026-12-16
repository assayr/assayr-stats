# assayr-stats
Estimators, a stratified sampler and a sample-size planner for measuring
harmful AI decision rates with valid confidence intervals. Pure Python, no
runtime dependencies.

| module | what | simulation |
|---|---|---|
| `assayr_stats.classical` | Wald, Wilson and Wilson-CC intervals for a simple random sample | `docs/simulations/classical.md` |
| `assayr_stats.ppi` | PPI and PPI++ (prediction-powered inference) | `docs/simulations/ppi.md` |
| `assayr_stats.stratified` | verdict-stratified estimator with MOVER-Wilson intervals, allocation, exact coverage | `docs/simulations/stratified.md` |
| `assayr_stats.sequential` | anytime-valid monitoring against a tolerance: a likelihood-ratio e-process with an alert and a lower bound, and a lifetime alpha spent across restarts | `docs/simulations/sequential.md` |
