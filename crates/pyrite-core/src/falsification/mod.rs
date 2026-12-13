//! Scientific strategy falsification engine: realistic simulation, multiple-testing stats, DSL, and kill gates.
//!
//! # Plain-English Role
//! Most backtesters are built to help you find a parameter combination that looks profitable on
//! historical data. Pyrite's `falsification` module is built for the opposite job: systematically
//! trying to **disprove** a candidate hypothesis inside the in-sample (IS) partition before you ever
//! risk unsealing an out-of-sample (OOS) tier or deploying capital. A strategy only earns
//! `"SURVIVED_IS_GATES"` if it clears causal invariance, multiple-testing Sharpe deflation,
//! combinatorial overfitting probability, `2x` friction + execution-delay torture, parameter
//! neighborhood stability, drawdown ceilings, and calendar regime concentration simultaneously.
//!
//! # Exact Mechanism & Submodules
//! - `stats`: IEEE-754 `f64` Gaussian primitives, Bailey & López de Prado Deflated Sharpe Ratio
//!   (DSR), Harvey-Liu-Zhu haircut, 8-block symmetric Combinatorially Symmetric Cross-Validation
//!   (CSCV) Probability of Backtest Overfitting (PBO), and calendar regime concentration.
//! - `walk_forward`: Purged expanding-window walk-forward fold evaluation and 4-block era summaries.
//! - `drawdowns`: Peak-to-trough underwater episode detector and worst-bar ML autopsy attribution.
//! - `canary`: Canonical `weights.parquet` I/O and Truncated-Prefix Canary leakage comparison for
//!   external CLI/MCP machine-learning runners.
//! - `strategies`: Core `Strategy` trait, `FrictionConfig`, `KillCriteriaConfig`, `StrategyRegistry`,
//!   and 8 native causal Rust multi-asset and single-symbol reference strategies.
//! - `dsl`: Declarative JSON condition DSL compiled directly into a causal pure-Rust `Strategy`.
//! - `runner`: Open-to-open portfolio and single-symbol execution simulators (with drifted-weight
//!   turnover accounting) and the 7-gate `KillGateScorecard` grading orchestrator.

/// External ML `weights.parquet` serialization and Truncated-Prefix Canary causality verification.
pub mod canary;
/// Peak-to-trough severe drawdown episode extraction and worst-bar feature-driver autopsy records.
pub mod drawdowns;
/// Declarative JSON rule-based strategy specification, validator, and pure-Rust causal compiler.
pub mod dsl;
/// Realistic open-to-open portfolio/symbol simulators and 7-gate falsification scorecard orchestrator.
pub mod runner;
/// Multiple-testing & overfitting statistics: DSR, HLZ haircut, CSCV PBO, and regime concentration.
pub mod stats;
/// `Strategy` trait, friction/kill-gate configs, registry, and 8 native Rust reference strategies.
pub mod strategies;
/// Purged expanding-window walk-forward test folds and chronological calendar regime blocks.
pub mod walk_forward;
