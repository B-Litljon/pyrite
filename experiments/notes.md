# Pyrite Falsification Lab — Experiment Notebook

Use this folder to track pre-registered strategy hypotheses and drop standardized JSON backtest artifacts (conforming to `artifact_schema.json`) for read-only visual inspection inside Pyrite.

## Pre-Registration Template

- **Hypothesis ID:** `hyp_<vault>_<slug>`
- **Vault:** `multi_asset_etf_daily_20y_v1` (IS ceiling `2020-07-14`, OOS-1 & OOS-2 strictly locked)
- **Economic Mechanism:** State who is on the other side of the trade and why the effect persists net of friction.
- **Execution Timing:** Strictly causal (`next_open` or `next_close`; zero same-bar lookahead).
- **Kill Criteria (Non-Negotiable):**
  1. Prefix Causality Invariance `<= 1e-12`
  2. Deflated Sharpe Ratio (`DSR`) `>= 0.95`
  3. CSCV Probability of Backtest Overfitting (`PBO`) `<= 0.25`
  4. `2x` Friction Torture Annualized Sharpe (`delay=0` and `delay=1`) `>= 0.50`
  5. Neighborhood Perturbation (`+/-15%`) Median Sharpe `> 0.0`
  6. Max Drawdown `<= 25.0%`
  7. 4-Block Calendar Regime Concentration `<= 0.60`

## Importing External / Legacy Runs

Place any `.json` file matching `experiments/artifact_schema.json` into this directory and reload the **Legacy Artifacts** dropdown in Pyrite's Falsification Panel. Pyrite automatically truncates imported points at the target vault's IS ceiling and computes walk-forward fold metrics, regime concentration, and DSR scorecards in pure Rust.
