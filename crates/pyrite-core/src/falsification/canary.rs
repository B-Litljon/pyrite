use crate::falsification::runner::{ExternalSignalPoint, FeatureDriver};
use anyhow::{anyhow, Result};
use polars::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

pub const DEFAULT_CANARY_TOLERANCE: f64 = 1e-6;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExternalRunnerSpec {
    pub runner_id: String,
    pub name: String,
    pub executable: String,
    #[serde(default)]
    pub fixed_args: Vec<String>,
    #[serde(default)]
    pub working_dir: String,
    #[serde(default = "default_seed")]
    pub default_seed: u64,
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,
}

fn default_seed() -> u64 {
    42
}
fn default_timeout_secs() -> u64 {
    300
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanaryProbeResult {
    pub probe_name: String,
    pub cutoff_date: String,
    pub cutoff_sec: i64,
    pub bars_compared: usize,
    pub max_abs_diff: f64,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanaryAuditReport {
    /// "PASSED" | "FAILED_LEAKAGE" | "SKIPPED_CHEAP_KILL" | "UNVERIFIED_NO_RUNNER" | "FAILED_EXECUTION"
    pub status: String,
    pub runner_id: Option<String>,
    pub tolerance: f64,
    pub max_abs_diff: f64,
    pub passed: bool,
    pub elapsed_ms: u64,
    pub probes: Vec<CanaryProbeResult>,
    pub detail: String,
}

impl CanaryAuditReport {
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
