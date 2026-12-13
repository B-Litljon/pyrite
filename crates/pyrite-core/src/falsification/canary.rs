//! External ML `weights.parquet` serialization and Truncated-Prefix Canary leakage verification.
//!
//! # Plain-English Role
//! When an external Python script or ML pipeline submits a vector of historical target weights,
//! Pyrite cannot inspect the Python source code to prove it didn't accidentally call
//! `StandardScaler().fit_transform(full_df)` or leak future fold labels. Instead, Pyrite treats the
//! external CLI runner as a black box and runs a **Truncated-Prefix Canary**: re-exporting the exact
//! same feature Parquet truncated at earlier cutpoints `T_probe < T_is`, re-running the black-box
//! CLI with a fixed seed, and checking whether any weight at `t <= T_probe` changed. If future rows
//! altered past predictions by more than `1e-6`, the model is caught leaking lookahead and falsified.
//!
//! # Exact Mechanism
//! - `ExternalRunnerSpec` defines the registered black-box CLI command, arguments, seed, and timeout.
//! - `CanaryAuditReport` and `CanaryProbeResult` capture multi-cutpoint prefix probe verdicts,
//!   including `"UNVERIFIED_NO_RUNNER"` (static weights without a CLI runner fail the causality gate)
//!   and `"SKIPPED_CHEAP_KILL"` (gate-first optimization skipping expensive subprocesses when the
//!   full-IS submission already fails cheap economic/statistical gates).
//! - `load_weights_parquet` and `write_weights_parquet` read/write Pyrite's canonical 6-column
//!   external signal Parquet contract (`time`, `weight`, `fold_id`, `raw_prob`, `confidence`,
//!   `top_drivers_json`).
//! - `compare_prefix_weights` computes `max_{t <= probe_cutoff_sec} |w_full(t) - w_probe(t)|` and
//!   fails closed if the truncated probe drops any timestamp that was present in the full-IS run.

use crate::falsification::runner::{ExternalSignalPoint, FeatureDriver};
use anyhow::{anyhow, Result};
use polars::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

/// Default maximum permissible `|w_full(t) - w_probe(t)|` weight discrepancy (`1e-6`) for Truncated-Prefix Canary probes.
pub const DEFAULT_CANARY_TOLERANCE: f64 = 1e-6;

/// Registration record describing an external CLI runner executable capable of reproducing model weights on truncated feature exports.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExternalRunnerSpec {
    /// Unique identifier used to reference this runner in external experiment submissions.
    pub runner_id: String,
    /// Human-readable runner label displayed in scorecard and canary audit badges.
    pub name: String,
    /// Executable binary or interpreter path (e.g. `"python3"` or `"/path/to/venv/bin/python"`).
    pub executable: String,
    /// Fixed leading CLI flags/script path prepended before Pyrite's `--features` / `--out` / `--seed` arguments.
    #[serde(default)]
    pub fixed_args: Vec<String>,
    /// Working directory in which the subprocess is spawned (empty uses Pyrite's project root).
    #[serde(default)]
    pub working_dir: String,
    /// Deterministic PRNG seed passed to the runner across full-IS and truncated canary invocations.
    #[serde(default = "default_seed")]
    pub default_seed: u64,
    /// Per-invocation wall-clock timeout in seconds before the runner subprocess is killed.
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,
}

/// Default deterministic PRNG seed (`42`) for external canary runner invocations.
fn default_seed() -> u64 {
    42
}
/// Default subprocess timeout (`300` seconds) for external canary runner invocations.
fn default_timeout_secs() -> u64 {
    300
}

/// Outcome of a single truncated-prefix canary re-execution at one historical cutpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanaryProbeResult {
    /// Descriptive probe identifier (e.g. `"prefix_60pct"`, `"prefix_80pct"`).
    pub probe_name: String,
    /// Formatted UTC date/time label of `cutoff_sec`.
    pub cutoff_date: String,
    /// Exact Unix epoch-second truncation ceiling applied to the probe's exported feature Parquet.
    pub cutoff_sec: i64,
    /// Number of overlapping timestamps `<= cutoff_sec` verified between full-IS and probe outputs.
    pub bars_compared: usize,
    /// Maximum `|w_full(t) - w_probe(t)|` observed across all `bars_compared` timestamps.
    pub max_abs_diff: f64,
    /// `true` if `max_abs_diff <= tolerance`.
    pub passed: bool,
}

/// Complete Truncated-Prefix Canary causality audit report attached to an external ML experiment evaluation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanaryAuditReport {
    /// "PASSED" | "FAILED_LEAKAGE" | "SKIPPED_CHEAP_KILL" | "UNVERIFIED_NO_RUNNER" | "FAILED_EXECUTION"
    pub status: String,
    /// Registered `runner_id` audited, or `None` when raw weights were submitted without a runner.
    pub runner_id: Option<String>,
    /// Numerical tolerance (`DEFAULT_CANARY_TOLERANCE`) against which `max_abs_diff` was graded.
    pub tolerance: f64,
    /// Worst-case `max_abs_diff` across all executed `probes` (`NaN` if no probes ran).
    pub max_abs_diff: f64,
    /// `true` only when every canary probe ran cleanly and satisfied `max_abs_diff <= tolerance`.
    pub passed: bool,
    /// Total wall-clock milliseconds spent running canary subprocess probes.
    pub elapsed_ms: u64,
    /// Per-cutpoint probe measurements.
    pub probes: Vec<CanaryProbeResult>,
    /// Human-readable audit explanation surfaced directly in the causality kill-gate detail line.
    pub detail: String,
}

impl CanaryAuditReport {
    /// Build a failing `"UNVERIFIED_NO_RUNNER"` report when external weights are submitted without a reproducible CLI runner.
    pub fn unverified_no_runner() -> Self {
        Self {
            status: "UNVERIFIED_NO_RUNNER".to_string(),
            runner_id: None,
            tolerance: DEFAULT_CANARY_TOLERANCE,
            max_abs_diff: f64::NAN,
            passed: false,
            elapsed_ms: 0,
            probes: Vec::new(),
            detail: "External weights submitted without a registered CLI runner; Truncated-Prefix Canary cannot run.".to_string(),
        }
    }

    /// Build a failing `"SKIPPED_CHEAP_KILL"` report when full-IS weights already failed cheap statistical/friction gates before canary execution.
    pub fn skipped_cheap_kill(runner_id: String, reason: String) -> Self {
        Self {
            status: "SKIPPED_CHEAP_KILL".to_string(),
            runner_id: Some(runner_id),
            tolerance: DEFAULT_CANARY_TOLERANCE,
            max_abs_diff: f64::NAN,
            passed: false,
            elapsed_ms: 0,
            probes: Vec::new(),
            detail: format!("Gate-first canary skipped (failed cheap bar: {reason}). Set force_canary=true to run anyway."),
        }
    }
}

/// Read standardized external model `weights.parquet` produced by an external ML runner.
/// Required columns: `time` (Int64 epoch seconds), `weight` (Float64).
/// Optional autopsy columns: `fold_id` (Int32/Int64), `raw_prob` (Float64),
/// `confidence` (Float64), `top_drivers_json` (String JSON array of `[{feature, contribution}]` or `[{f, v}]`).
pub fn load_weights_parquet(path: &Path) -> Result<Vec<ExternalSignalPoint>> {
    if !path.is_file() {
        return Err(anyhow!("Weights Parquet file not found: {}", path.display()));
    }
    let p_str = path
        .to_str()
        .ok_or_else(|| anyhow!("Non-UTF8 weights Parquet path"))?;

    let mut lf = LazyFrame::scan_parquet(PlRefPath::new(p_str), ScanArgsParquet::default())?;
    let schema = lf.collect_schema()?;
    if schema.get("time").is_none() || schema.get("weight").is_none() {
        return Err(anyhow!(
            "weights.parquet must contain 'time' and 'weight' columns"
        ));
    }

    let has_fold = schema.get("fold_id").is_some();
    let has_prob = schema.get("raw_prob").is_some();
    let has_conf = schema.get("confidence").is_some();
    let has_drivers = schema.get("top_drivers_json").is_some();

    let mut exprs = vec![
        col("time").cast(DataType::Int64),
        col("weight").cast(DataType::Float64),
    ];
    if has_fold {
        exprs.push(col("fold_id").cast(DataType::Int32));
    }
    if has_prob {
        exprs.push(col("raw_prob").cast(DataType::Float64));
    }
    if has_conf {
        exprs.push(col("confidence").cast(DataType::Float64));
    }
    if has_drivers {
        exprs.push(col("top_drivers_json").cast(DataType::String));
    }

    let df = lf.select(exprs).collect()?;
    let n = df.height();
    let times = df.column("time")?.i64()?;
    let weights = df.column("weight")?.f64()?;
    let folds = if has_fold {
        Some(df.column("fold_id")?.i32()?)
    } else {
        None
    };
    let probs = if has_prob {
        Some(df.column("raw_prob")?.f64()?)
    } else {
        None
    };
    let confs = if has_conf {
        Some(df.column("confidence")?.f64()?)
    } else {
        None
    };
    let drivers_col = if has_drivers {
        Some(df.column("top_drivers_json")?.str()?)
    } else {
        None
    };

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let Some(t) = times.get(i) else {
            continue;
        };
        let w = weights.get(i).unwrap_or(0.0);
        let fold_id = folds.and_then(|c| c.get(i));
        let raw_prob = probs.and_then(|c| c.get(i)).filter(|v| v.is_finite());
        let confidence = confs.and_then(|c| c.get(i)).filter(|v| v.is_finite());
        let top_drivers = drivers_col
            .and_then(|c| c.get(i))
            .map(parse_drivers_json)
            .unwrap_or_default();

        out.push(ExternalSignalPoint {
            time: t,
            weight: if w.is_finite() { w } else { 0.0 },
            fold_id,
            raw_prob,
            confidence,
            top_drivers,
        });
    }
    Ok(out)
}

/// Write a slice of `ExternalSignalPoint` records into Pyrite's canonical `weights.parquet` format.
pub fn write_weights_parquet(path: &Path, signals: &[ExternalSignalPoint]) -> Result<()> {
    let times: Vec<i64> = signals.iter().map(|s| s.time).collect();
    let weights: Vec<f64> = signals.iter().map(|s| s.weight).collect();
    let folds: Vec<Option<i32>> = signals.iter().map(|s| s.fold_id).collect();
    let probs: Vec<Option<f64>> = signals.iter().map(|s| s.raw_prob).collect();
    let confs: Vec<Option<f64>> = signals.iter().map(|s| s.confidence).collect();
    let drivers: Vec<String> = signals
        .iter()
        .map(|s| serde_json::to_string(&s.top_drivers).unwrap_or_else(|_| "[]".to_string()))
        .collect();

    let mut df = DataFrame::new_infer_height(vec![
        Column::new("time".into(), times),
        Column::new("weight".into(), weights),
        Column::new("fold_id".into(), folds),
        Column::new("raw_prob".into(), probs),
        Column::new("confidence".into(), confs),
        Column::new("top_drivers_json".into(), drivers),
    ])?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut f = std::fs::File::create(path)?;
    ParquetWriter::new(&mut f).finish(&mut df)?;
    Ok(())
}

/// Parse up to 5 `FeatureDriver` entries from `top_drivers_json`, accepting either full `[{"feature","contribution"}]` or compact `[{"f","v"}]` objects.
fn parse_drivers_json(raw: &str) -> Vec<FeatureDriver> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "null" || trimmed == "[]" {
        return Vec::new();
    }
    if let Ok(parsed) = serde_json::from_str::<Vec<FeatureDriver>>(trimmed) {
        return parsed.into_iter().take(5).collect();
    }
    // Also accept compact [{"f": "...", "v": 0.12}] format
    #[derive(Deserialize)]
    struct CompactDriver {
        f: String,
        v: f64,
    }
    if let Ok(compact) = serde_json::from_str::<Vec<CompactDriver>>(trimmed) {
        return compact
            .into_iter()
            .take(5)
            .map(|c| FeatureDriver {
                feature: c.f,
                contribution: c.v,
            })
            .collect();
    }
    Vec::new()
}

/// Compare full-IS weights against a truncated-prefix canary probe on all timestamps `<= probe_cutoff_sec`.
/// Returns `(max_abs_diff, bars_compared)`.
pub fn compare_prefix_weights(
    full_signals: &[ExternalSignalPoint],
    probe_signals: &[ExternalSignalPoint],
    probe_cutoff_sec: i64,
) -> Result<(f64, usize)> {
    let full_prefix: HashMap<i64, f64> = full_signals
        .iter()
        .filter(|s| s.time <= probe_cutoff_sec)
        .map(|s| (s.time, if s.weight.is_finite() { s.weight } else { 0.0 }))
        .collect();
    let probe_prefix: HashMap<i64, f64> = probe_signals
        .iter()
        .filter(|s| s.time <= probe_cutoff_sec)
        .map(|s| (s.time, if s.weight.is_finite() { s.weight } else { 0.0 }))
        .collect();

    if full_prefix.is_empty() || probe_prefix.is_empty() {
        return Err(anyhow!(
            "Canary prefix comparison has 0 overlapping bars (full={}, probe={})",
            full_prefix.len(),
            probe_prefix.len()
        ));
    }

    let mut max_diff = 0.0f64;
    let mut compared = 0usize;
    for (&t, &wf) in &full_prefix {
        // Fail closed if the runner omitted an earlier timestamp when given the truncated prefix.
        let wp = probe_prefix.get(&t).copied().unwrap_or(f64::NAN);
        if !wp.is_finite() {
            return Err(anyhow!(
                "Canary probe missing timestamp {} that was present in full-IS submission",
                t
            ));
        }
        let d = (wf - wp).abs();
        if d > max_diff {
            max_diff = d;
        }
        compared += 1;
    }

    Ok((max_diff, compared))
}
