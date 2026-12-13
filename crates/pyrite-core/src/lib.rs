//! Core causal data, indicator, and statistical falsification engine for the Pyrite workbench.
//!
//! # Plain-English Role
//! `pyrite-core` is the pure-Rust research kernel behind Pyrite's HTTP API, React workbench,
//! and MCP server. Its job is to make sure every trading hypothesis—whether built in native Rust,
//! composed in the JSON rule DSL, or trained in an external Python/ML runner—is evaluated on
//! strictly in-sample (IS) market data and graded against institutional-grade anti-overfitting
//! kill gates before anyone is allowed to trust a backtest curve.
//!
//! # Exact Mechanism & Module Architecture
//! - `config`: Loads `pyrite.toml` and environment overrides, resolves dataset/state paths, and
//!   verifies strict loopback network bindings (`127.0.0.1`, `[::1]`, `localhost`).
//! - `blinding`: Enforces hard IS date ceilings on Polars `LazyFrame` scans and blocks `oos_1` /
//!   `oos_2` tier reads unless a reasoned `OosOverride` is validated and durably appended to the
//!   JSONL audit log.
//! - `vault`: Discovers sealed multi-tier Parquet vaults, raw intraday 5-minute bundles, and
//!   single-file datasets; normalizes timestamps to UTC; applies IS blinding *before* dynamic
//!   OHLCV timeframe resampling; and builds aligned `T x N` cross-sectional `VaultPanel` matrices.
//! - `indicators`: Provides a unified causal `IndicatorRegistry` spanning 5 core overlays/oscillators,
//!   4 `build-A-bot` microstructure/volatility/regime feature suites, and up to 158 native C TA-Lib
//!   functions dynamically reflected at runtime via `dlopen`.
//! - `export`: Enforces Single Feature Truth by exporting IS-clamped OHLCV bars + precomputed causal
//!   indicator columns to Parquet alongside a pure-Rust FIPS 180-4 SHA-256 integrity manifest.
//! - `falsification`: Runs realistic open-to-open portfolio and single-symbol simulations with
//!   drifted-weight turnover costs, Bailey & López de Prado Deflated Sharpe Ratio (DSR), 8-block
//!   symmetric CSCV Probability of Backtest Overfitting (PBO), `2x` friction torture, parameter
//!   perturbation checks, prefix causality invariance, Truncated-Prefix Canary probes, walk-forward
//!   folds, and peak-to-trough drawdown autopsies.
//! - `artifacts`: Discovers and hydrates standardized JSON experiment runs and read-only legacy
//!   `build-A-bot` SQLite trial-ledger / Parquet artifacts into unified Pyrite scorecards.

/// Read-only discovery and hydration of JSON experiments and legacy `build-A-bot` SQLite/Parquet artifacts.
pub mod artifacts;
/// Hard in-sample (IS) ceiling enforcement, OOS tier access gating, and append-only JSONL audit logging.
pub mod blinding;
/// TOML + environment configuration loading, path resolution, and loopback bind-address validation.
pub mod config;
/// IS-clamped Parquet feature export and FIPS 180-4 SHA-256 manifest verification ("Single Feature Truth").
pub mod export;
/// Causal portfolio/symbol simulation, statistical kill-gate grading (DSR, CSCV PBO), DSL, and canary audits.
pub mod falsification;
/// Unified causal technical indicator trait, registry, native Rust suites, and dynamic C TA-Lib FFI loader.
pub mod indicators;
/// Blinded multi-asset vault discovery, lazy Polars OHLCV normalization, resampling, and `T x N` panel assembly.
pub mod vault;
