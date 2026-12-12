# Pyrite — Standalone Pure-Rust & React Strategy Falsification Workbench

**Pyrite** ("fool's gold") is a standalone, local-first strategy falsification workbench built in **pure Rust** (`axum`, `tokio`, `polars`, `rusqlite`) and **TypeScript + React** (`lightweight-charts`). It reads `build-A-bot`'s sealed multi-asset vaults directly from disk (read-only) with **zero Python runtime dependency** and enforces hard **In-Sample (IS)** blinding guardrails by default.

## Architecture

- **`crates/pyrite-core/`** — Pure-Rust compute engine:
  - `src/vault.rs`: Lazy Polars Parquet/CSV reader and dynamic timeframe resampler (`5m`, `15m`, `1h`, `4h`, `1d`, `1w`, `1mo`) reading `build-A-bot`'s sealed multi-asset vaults read-only.
  - `src/blinding.rs`: Hard IS ceiling enforcement inside `pyrite-core`. Blocks OOS-1 / OOS-2 access by default, truncates any query beyond each vault's IS cutoff, and logs explicit overrides to `state/oos_audit.log`.
  - `src/indicators/`: Modular `Indicator` trait with typed JSON parameter schemas and 5 causal starter indicators (`ema_ribbon`, `atr_bands`, `rsi`, `vol_regime`, `vwap_anchored`) supporting unlimited stacked instances.
  - `src/falsification/`: Exact Rust ports of `build-A-bot`'s Bailey & Lopez de Prado Deflated Sharpe Ratio (`DSR`), CSCV Probability of Backtest Overfitting (`PBO`), Harvey-Liu-Zhu haircut Sharpe, causal walk-forward splitter, 4-block regime concentration, and 3 native Rust strategies (`etf_vol_managed_corr_risk_parity` matching Trial `#118`, `crypto_vol_managed_tsmom` matching Trial `#248`, and `donchian_atr_breakout`).
  - `src/artifacts.rs`: Read-only importer for standardized JSON artifacts in `experiments/`, historical `build-A-bot` `trial_ledger.sqlite3` trials, and legacy Parquet trade logs — zero Python invoked.
- **`crates/pyrite-server/`** — Single Axum HTTP/WebSocket binary on `127.0.0.1:8788`:
  - `src/replay.rs`: Causal WebSocket bar-by-bar replay state machine (`play`, `pause`, `step +1 bar`, `seek_date`, `1x`/`5x`/`25x`/`100x`) transmitting zero future bars ahead of the replay cursor.
  - `src/db.rs`: Bundled SQLite persistence (`state/pyrite.db`) for per-`(vault, symbol, timeframe)` drawings, workspace layouts, and strategy run summaries.
  - `src/main.rs`: Serves REST API, `/api/ws/replay`, and the built `frontend/dist/` bundle on `127.0.0.1:8788` (strictly isolated from `soak.service` and port `8787`).
- **`frontend/`** — Dark-mode Vite + React + TypeScript workbench powered by TradingView `lightweight-charts` (`4.2.3`).

## Configuration (`pyrite.toml`)

```toml
bab_root = "~/mystuf/development/build-A-bot"
vault_root = "/mnt/storage/mystuf/oos_vault/build-A-bot"
bind_addr = "127.0.0.1:8788"
db_path = "state/pyrite.db"
oos_audit_log = "state/oos_audit.log"
experiments_dir = "experiments"
frontend_dist = "frontend/dist"
```

Environment overrides: `PYRITE_BAB_ROOT`, `PYRITE_VAULT_ROOT`, and `PYRITE_BIND_ADDR`.

## Build, Test & Run

```bash
# Run full Rust unit & integration tests (blinding, DSR/PBO, strategy parity, WS replay, SQLite)
cargo test --workspace

# Typecheck & build React frontend
npm --prefix frontend run typecheck
npm --prefix frontend run build

# Build & serve Pyrite on http://127.0.0.1:8788
./run.sh
```

## Extending Pyrite in Rust

### Adding a New Indicator
1. Create `crates/pyrite-core/src/indicators/my_indicator.rs` and implement `pyrite_core::indicators::Indicator` (`id`, `name`, `description`, `placement`, `param_schema`, `compute`).
2. Ensure strict causality: value at bar `t` must only read `bars[0..=t]`.
3. Register `Arc::new(my_indicator::MyIndicator)` inside `IndicatorRegistry::with_defaults()` in `crates/pyrite-core/src/indicators/mod.rs`. The React UI automatically discovers it and generates live parameter sliders from `param_schema()`.

### Adding a New Strategy
1. Implement `pyrite_core::falsification::strategies::Strategy` in `crates/pyrite-core/src/falsification/strategies.rs` (`meta`, `generate_panel_weights` for multi-asset vaults or `generate_symbol_weights` for single-symbol strategies).
2. Register `Arc::new(MyStrategy)` inside `StrategyRegistry::with_defaults()`. Pyrite automatically runs prefix causality verification, 2x friction torture (`delay=0/1`), +/-15% neighborhood perturbations, CSCV PBO, DSR, walk-forward folds, and the 7-gate kill scorecard.
