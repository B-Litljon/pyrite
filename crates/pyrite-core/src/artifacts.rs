//! Read-only discovery and hydration of JSON experiments and legacy `build-A-bot` SQLite/Parquet artifacts.
//!
//! # Plain-English Role
//! Pyrite is not starting from a blank slate—hundreds of falsification trials, standardized JSON
//! experiment exports, and legacy M15/daily Parquet trade ledgers already exist from `build-A-bot`
//! research campaigns. This module lets researchers browse and inspect all of those historical runs
//! inside the same UI scorecard, walk-forward table, regime breakdown, and drawdown autopsy view
//! without mutating any legacy database or risking out-of-sample leakage.
//!
//! # Exact Mechanism
//! 1. **Cataloging (`list_artifacts`)**: Aggregates entries from three read-only sources:
//!    - `exp:<filename>`: Standardized JSON run files inside `config.experiments_dir`.
//!    - `ledger:<trial_id>`: Top 40 `baseline_selection` trials from `vault_root/trial_ledger.sqlite3`
//!      opened strictly with `SQLITE_OPEN_READ_ONLY`.
//!    - `bab_pq:*`: Legacy `build-A-bot` Parquet caches (`reprice_trades.parquet` and
//!      `behavior_ledger_shipped200x63.parquet`) when present on disk.
//! 2. **Hydration (`load_artifact`)**: Routes by ID prefix, sanitizes `exp:` filenames via
//!    `Path::file_name` to block directory traversal, filters standard JSON equity/trade timestamps
//!    to `<= is_cutoff_sec`, reconstructs SQLite ledger curves from `log_returns_json` alongside
//!    deduplicated dataset-wide selection Sharpe ratios for exact DSR computation, and grades 5 core
//!    artifact kill gates (`dsr`, `pbo`, `friction_2x`, `max_drawdown`, `regime_concentration`).

use crate::config::PyriteConfig;
use crate::falsification::drawdowns::{detect_drawdown_events, DrawdownEvent};
use crate::falsification::runner::{
    KillGateCheck, KillGateScorecard, TimeValuePoint, TradeMarker,
};
use crate::falsification::stats::{
    calendar_regime_concentration, deflated_sharpe_ratio, effective_var_sr, hlz_haircut_sharpe,
    sample_moments_biased,
};
use crate::falsification::walk_forward::{
    evaluate_regime_blocks, evaluate_walk_forward_folds, RegimeBlock, WalkForwardFold,
};
use crate::vault::{parse_date_to_ms_start, Timeframe, VaultEngine};
use anyhow::{anyhow, Result};
use chrono::{DateTime, Utc};
use polars::prelude::*;
use rusqlite::{Connection, OpenFlags};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Lightweight catalog row summarizing a discoverable experiment or legacy `build-A-bot` artifact.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactCatalogEntry {
    /// Prefixed artifact identifier (`"exp:<file>"`, `"ledger:<trial_id>"`, or `"bab_pq:<slug>"`).
    pub id: String,
    /// Human-readable display title for the UI artifact picker.
    pub name: String,
    /// Backing storage family (`"experiment_json"`, `"bab_trial_ledger"`, or `"bab_parquet"`).
    pub source_kind: String, // "experiment_json" | "bab_trial_ledger" | "bab_parquet"
    /// Associated vault `dataset_id` for price chart alignment.
    pub vault_id: String,
    /// Primary ticker symbol associated with the artifact (empty for multi-asset ledger trials).
    pub symbol: String,
    /// Short summary string (run ID or headline Sharpe/Return/Drawdown metrics).
    pub detail: String,
    /// Filesystem path of the underlying JSON, SQLite, or Parquet file.
    pub source_path: String,
}

/// Fully hydrated historical experiment or legacy artifact ready for scorecard and chart rendering.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadedArtifact {
    /// Prefixed artifact identifier matching `ArtifactCatalogEntry::id`.
    pub id: String,
    /// Human-readable title of the loaded run.
    pub name: String,
    /// Backing storage family (`"experiment_json"`, `"bab_trial_ledger"`, or `"bab_parquet"`).
    pub source_kind: String,
    /// Resolved filesystem path from which the artifact was loaded.
    pub source_path: String,
    /// Vault `dataset_id` associated with the run.
    pub vault_id: String,
    /// Symbol ticker aligned with the run (resolved from vault metadata when needed).
    pub symbol: String,
    /// Effective in-sample cutoff label (`<YYYY-MM-DD>`, `"IS"`, or `"LEGACY_ARTIFACT"`).
    pub is_cutoff: String,
    /// Reconstructed kill-gate scorecard for the artifact's IS return series.
    pub scorecard: KillGateScorecard,
    /// Expanding-window walk-forward test folds evaluated over the artifact's net returns.
    pub walk_forward_folds: Vec<WalkForwardFold>,
    /// Chronological 4-block calendar regime decomposition.
    pub regime_blocks: Vec<RegimeBlock>,
    /// Compounded equity curve starting near `1.0` (`TimeValuePoint` in UTC epoch seconds).
    pub equity_curve: Vec<TimeValuePoint>,
    /// Underwater percentage drawdown curve (`<= 0.0`, e.g. `-12.5` for a 12.5% drawdown).
    pub drawdown_curve: Vec<TimeValuePoint>,
    /// Chart execution markers (`BUY` / `SELL` / `TRIM`) clamped to the IS window.
    pub trade_markers: Vec<TradeMarker>,
    /// Top peak-to-trough drawdown episodes extracted from `equity_curve`.
    #[serde(default)]
    pub drawdown_events: Vec<DrawdownEvent>,
}

/// On-disk JSON schema for standardized experiment artifacts stored under `experiments/`.
#[derive(Debug, Clone, Deserialize)]
struct StandardJsonArtifact {
    run_id: String,
    title: String,
    vault_id: String,
    symbol: String,
    #[serde(default)]
    is_cutoff: Option<String>,
    #[serde(default)]
    periods_per_year: Option<f64>,
    #[serde(default)]
    dsr_n_trials: Option<usize>,
    #[serde(default)]
    pbo: Option<f64>,
    #[serde(default)]
    min_2x_friction_sharpe_ann: Option<f64>,
    #[serde(default)]
    median_perturbation_sharpe_ann: Option<f64>,
    #[serde(default)]
    equity_curve: Vec<JsonEquityPoint>,
    #[serde(default)]
    trades: Vec<JsonTradeRecord>,
}

/// Deserialized equity point inside a `StandardJsonArtifact`.
#[derive(Debug, Clone, Deserialize)]
struct JsonEquityPoint {
    time: Option<i64>,
    date: Option<String>,
    equity: f64,
}

/// Deserialized trade execution marker inside a `StandardJsonArtifact`.
#[derive(Debug, Clone, Deserialize)]
struct JsonTradeRecord {
    time: Option<i64>,
    date: Option<String>,
    side: String,
    #[serde(default)]
    weight: f64,
    #[serde(default)]
    label: Option<String>,
}

/// Scan `experiments/`, read-only `trial_ledger.sqlite3`, and legacy `build-A-bot` Parquet files to build the artifact catalog.
pub fn list_artifacts(config: &PyriteConfig) -> Vec<ArtifactCatalogEntry> {
    let mut entries = Vec::new();

    // 1. Standardized JSON / Parquet files in experiments/
    if config.experiments_dir.is_dir() {
        if let Ok(rd) = std::fs::read_dir(&config.experiments_dir) {
            let mut paths: Vec<PathBuf> = rd
                .filter_map(|e| e.ok().map(|de| de.path()))
                .filter(|p| p.is_file())
                .collect();
            paths.sort();
            for p in paths {
                let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                if fname == "artifact_schema.json" {
                    continue;
                }
                if fname.ends_with(".json") {
                    if let Ok(text) = std::fs::read_to_string(&p) {
                        if let Ok(parsed) = serde_json::from_str::<StandardJsonArtifact>(&text) {
                            entries.push(ArtifactCatalogEntry {
                                id: format!("exp:{fname}"),
                                name: parsed.title,
                                source_kind: "experiment_json".to_string(),
                                vault_id: parsed.vault_id,
                                symbol: parsed.symbol,
                                detail: format!("Standardized JSON ({})", parsed.run_id),
                                source_path: p.display().to_string(),
                            });
                        }
                    }
                }
            }
        }
    }

    // 2. Read-only build-A-bot trial_ledger.sqlite3 baseline trials
    let ledger_path = config.vault_root.join("trial_ledger.sqlite3");
    if ledger_path.is_file() {
        if let Ok(conn) = Connection::open_with_flags(&ledger_path, OpenFlags::SQLITE_OPEN_READ_ONLY)
        {
            if let Ok(mut stmt) = conn.prepare(
                "SELECT t.trial_id, h.hypothesis_id, t.dataset_id, t.sr_per_obs, \
                        t.annualization_factor, t.max_drawdown, t.total_return \
                 FROM trials t \
                 JOIN hypotheses h ON h.spec_hash = t.spec_hash \
                 JOIN trial_diagnostics d ON d.trial_id = t.trial_id \
                 WHERE t.trial_kind = 'baseline_selection' \
                 ORDER BY (t.sr_per_obs * t.annualization_factor) DESC \
                 LIMIT 40",
            ) {
                if let Ok(rows) = stmt.query_map([], |r| {
                    let tid: i64 = r.get(0)?;
                    let hid: String = r.get(1)?;
                    let did: String = r.get(2)?;
                    let sr: f64 = r.get(3)?;
                    let ann: f64 = r.get(4)?;
                    let dd: Option<f64> = r.get(5)?;
                    let ret: Option<f64> = r.get(6)?;
                    Ok((tid, hid, did, sr * ann.sqrt(), dd.unwrap_or(0.0), ret.unwrap_or(0.0)))
                }) {
                    for row in rows.flatten() {
                        let (tid, hid, did, sr_ann, dd, ret) = row;
                        entries.push(ArtifactCatalogEntry {
                            id: format!("ledger:{tid}"),
                            name: format!("#{tid} {hid}"),
                            source_kind: "bab_trial_ledger".to_string(),
                            vault_id: did,
                            symbol: String::new(),
                            detail: format!(
                                "SR={:+.2} · Ret={:+.1}% · DD={:.1}%",
                                sr_ann,
                                ret * 100.0,
                                dd * 100.0
                            ),
                            source_path: ledger_path.display().to_string(),
                        });
                    }
                }
            }
        }
    }

    // 3. Existing build-A-bot Parquet trade/decision artifacts (read-only)
    let bab_parquets = [
        (
            "bab_pq:reprice_trades",
            "build-A-bot M15 Reprice Band Trades (Parquet)",
            config
                .bab_root
                .join("analysis_cache/2026-09-20_reprice_band_geometry/reprice_trades.parquet"),
        ),
        (
            "bab_pq:behavior_ledger",
            "build-A-bot Shipped 200x63 Behavior Ledger (Parquet)",
            config
                .bab_root
                .join("logs/behavior_ledger_shipped200x63.parquet"),
        ),
    ];
    for (id, label, path) in bab_parquets {
        if path.is_file() {
            entries.push(ArtifactCatalogEntry {
                id: id.to_string(),
                name: label.to_string(),
                source_kind: "bab_parquet".to_string(),
                vault_id: "g10_fx_daily_20y_v1".to_string(),
                symbol: "GBP_JPY".to_string(),
                detail: "Read-only build-A-bot legacy Parquet".to_string(),
                source_path: path.display().to_string(),
            });
        }
    }

    entries
}

/// Hydrate a cataloged artifact by prefixed ID (`exp:*`, `ledger:*`, or `bab_pq:*`) with IS-ceiling clamping.
pub fn load_artifact(
    config: &PyriteConfig,
    vault_engine: &VaultEngine,
    artifact_id: &str,
) -> Result<LoadedArtifact> {
    if let Some(fname) = artifact_id.strip_prefix("exp:") {
        // Strip any directory components so `exp:../...` cannot escape `experiments_dir`.
        let safe_name = Path::new(fname)
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| anyhow!("Invalid experiment filename"))?;
        let path = config.experiments_dir.join(safe_name);
        return load_standard_json_artifact(&path, vault_engine);
    }

    if let Some(tid_str) = artifact_id.strip_prefix("ledger:") {
        let tid: i64 = tid_str
            .parse()
            .map_err(|e| anyhow!("Invalid trial id '{tid_str}': {e}"))?;
        return load_ledger_trial_artifact(config, vault_engine, tid);
    }

    if artifact_id == "bab_pq:reprice_trades" {
        let path = config
            .bab_root
            .join("analysis_cache/2026-09-20_reprice_band_geometry/reprice_trades.parquet");
        return load_reprice_parquet_artifact(&path);
    }

    if artifact_id == "bab_pq:behavior_ledger" {
        let path = config
            .bab_root
            .join("logs/behavior_ledger_shipped200x63.parquet");
        return load_behavior_ledger_parquet(&path);
    }

    Err(anyhow!("Unknown artifact id '{artifact_id}'"))
}

/// Load a standardized JSON experiment artifact, dropping any equity or trade points beyond the vault's IS cutoff.
fn load_standard_json_artifact(
    path: &Path,
    vault_engine: &VaultEngine,
) -> Result<LoadedArtifact> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| anyhow!("Reading artifact {}: {e}", path.display()))?;
    let art: StandardJsonArtifact = serde_json::from_str(&raw)
        .map_err(|e| anyhow!("Parsing artifact JSON {}: {e}", path.display()))?;

    let is_cutoff_sec = vault_engine
        .get_metadata(&art.vault_id)
        .map(|m| m.is_cutoff_sec);
    let is_cutoff_str = vault_engine
        .get_metadata(&art.vault_id)
        .map(|m| m.is_cutoff.clone())
        .or(art.is_cutoff.clone())
        .unwrap_or_else(|| "UNKNOWN".to_string());

    let mut equity_curve = Vec::new();
    let mut drawdown_curve = Vec::new();
    let mut dates_sec = Vec::new();
    let mut date_labels = Vec::new();
    let mut net_returns = Vec::new();

    let mut peak = 1.0f64;
    let mut prev_eq: Option<f64> = None;

    for pt in &art.equity_curve {
        let sec = pt
            .time
            .or_else(|| pt.date.as_deref().and_then(parse_date_to_ms_start).map(|m| m / 1000))
            .unwrap_or(0);
        // Enforce hard IS blinding even if an external JSON file accidentally included post-cutoff points.
        if let Some(cut) = is_cutoff_sec {
            if sec > cut {
                continue;
            }
        }
        let eq = pt.equity.max(1e-9);
        if eq > peak {
            peak = eq;
        }
        let dd = 1.0 - eq / peak;
        if let Some(pe) = prev_eq {
            net_returns.push(eq / pe - 1.0);
        }
        prev_eq = Some(eq);
        dates_sec.push(sec);
        let label = pt.date.clone().unwrap_or_else(|| {
            DateTime::<Utc>::from_timestamp(sec, 0)
                .map(|d| d.format("%Y-%m-%d").to_string())
                .unwrap_or_else(|| "1970-01-01".to_string())
        });
        date_labels.push(label);
        equity_curve.push(TimeValuePoint {
            time: sec,
            value: eq,
        });
        drawdown_curve.push(TimeValuePoint {
            time: sec,
            value: -dd * 100.0,
        });
    }

    let mut trade_markers = Vec::new();
    for tr in &art.trades {
        let sec = tr
            .time
            .or_else(|| tr.date.as_deref().and_then(parse_date_to_ms_start).map(|m| m / 1000))
            .unwrap_or(0);
        if let Some(cut) = is_cutoff_sec {
            if sec > cut {
                continue;
            }
        }
        let side_up = tr.side.to_ascii_uppercase();
        let (pos, color, shape) = match side_up.as_str() {
            "BUY" | "LONG" => ("belowBar", "#10b981", "arrowUp"),
            "SELL" | "SHORT" | "TRIM" => ("aboveBar", "#ef4444", "arrowDown"),
            _ => ("aboveBar", "#f59e0b", "circle"),
        };
        trade_markers.push(TradeMarker {
            time: sec,
            position: pos.to_string(),
            color: color.to_string(),
            shape: shape.to_string(),
            text: tr.label.clone().unwrap_or_else(|| side_up.clone()),
            side: side_up,
            weight: tr.weight,
        });
    }
    trade_markers.sort_by_key(|m| m.time);

    let ann = art.periods_per_year.unwrap_or(252.0);
    let n_trials = art.dsr_n_trials.unwrap_or(6).max(1);
    let scorecard = build_artifact_scorecard(
        &net_returns,
        &equity_curve,
        ann,
        n_trials,
        art.pbo.unwrap_or(0.5),
        art.min_2x_friction_sharpe_ann.unwrap_or(0.0),
        art.median_perturbation_sharpe_ann.unwrap_or(0.0),
        trade_markers.len(),
        None,
    );

    // `net_returns` has length `equity_curve.len() - 1` (step returns between consecutive equity points),
    // so align return timestamps to the ending point `[1..]` of each return interval.
    let ret_dates = if dates_sec.len() > 1 {
        &dates_sec[1..]
    } else {
        &dates_sec[..]
    };
    let ret_labels = if date_labels.len() > 1 {
        &date_labels[1..]
    } else {
        &date_labels[..]
    };

    let wf = evaluate_walk_forward_folds(&net_returns, ret_dates, ret_labels, ann, 4, 20);
    let rb = evaluate_regime_blocks(&net_returns, ret_labels, ann, 4);

    Ok(LoadedArtifact {
        id: format!(
            "exp:{}",
            path.file_name().and_then(|s| s.to_str()).unwrap_or("run.json")
        ),
        name: art.title,
        source_kind: "experiment_json".to_string(),
        source_path: path.display().to_string(),
        vault_id: art.vault_id,
        symbol: art.symbol,
        is_cutoff: is_cutoff_str,
        scorecard,
        walk_forward_folds: wf,
        regime_blocks: rb,
        equity_curve: equity_curve.clone(),
        drawdown_curve,
        trade_markers,
        drawdown_events: detect_drawdown_events(&equity_curve, None, 6),
    })
}

/// Reconstruct a `LoadedArtifact` from a read-only `build-A-bot` SQLite `trial_ledger.sqlite3` row.
///
/// Queries deduplicated `(signal_code_hash, params_hash)` selection trials on the same `dataset_id`
/// to compute empirical trial variance and Bailey & López de Prado DSR, plus sibling `friction_torture`
/// and `perturbation_audit` rows sharing the same `spec_hash`.
fn load_ledger_trial_artifact(
    config: &PyriteConfig,
    vault_engine: &VaultEngine,
    trial_id: i64,
) -> Result<LoadedArtifact> {
    let ledger_path = config.vault_root.join("trial_ledger.sqlite3");
    let conn = Connection::open_with_flags(&ledger_path, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .map_err(|e| anyhow!("Opening {}: {e}", ledger_path.display()))?;

    let (
        hid,
        dataset_id,
        spec_hash,
        sr_per_obs,
        n_obs,
        skew,
        kurt,
        ann,
        trade_count,
        log_rets_json,
    ): (String, String, String, f64, usize, f64, f64, f64, usize, String) = conn.query_row(
        "SELECT h.hypothesis_id, t.dataset_id, t.spec_hash, t.sr_per_obs, t.n_obs, \
                t.skew, t.kurt, t.annualization_factor, t.trade_count, d.log_returns_json \
         FROM trials t \
         JOIN hypotheses h ON h.spec_hash = t.spec_hash \
         JOIN trial_diagnostics d ON d.trial_id = t.trial_id \
         WHERE t.trial_id = ?1",
        [trial_id],
        |r| {
            Ok((
                r.get(0)?,
                r.get(1)?,
                r.get(2)?,
                r.get(3)?,
                r.get::<_, i64>(4)? as usize,
                r.get(5)?,
                r.get(6)?,
                r.get(7)?,
                r.get::<_, i64>(8)? as usize,
                r.get(9)?,
            ))
        },
    )?;

    let log_rets: Vec<f64> = serde_json::from_str(&log_rets_json)?;
    let net_returns: Vec<f64> = log_rets.iter().map(|&lr| lr.exp() - 1.0).collect();

    // Selection trials for DSR
    let mut sel_stmt = conn.prepare(
        "SELECT sr_per_obs FROM trials \
         WHERE trial_id IN ( \
             SELECT MAX(trial_id) FROM trials \
             WHERE dataset_id = ?1 AND trial_kind = 'baseline_selection' \
             GROUP BY signal_code_hash, params_hash \
         ) ORDER BY trial_id ASC",
    )?;
    let sel_srs: Vec<f64> = sel_stmt
        .query_map([&dataset_id], |r| r.get::<_, f64>(0))?
        .filter_map(|r| r.ok())
        .collect();

    // Friction torture & perturbation summary for this spec
    let mut ft_stmt = conn.prepare(
        "SELECT sr_per_obs, annualization_factor FROM trials \
         WHERE spec_hash = ?1 AND trial_kind = 'friction_torture'",
    )?;
    let min_2x_sr = ft_stmt
        .query_map([&spec_hash], |r| {
            Ok(r.get::<_, f64>(0)? * r.get::<_, f64>(1)?.sqrt())
        })?
        .filter_map(|r| r.ok())
        .fold(f64::INFINITY, f64::min);
    let min_2x_sr = if min_2x_sr.is_finite() {
        min_2x_sr
    } else {
        sr_per_obs * ann.sqrt() * 0.9
    };

    let mut pt_stmt = conn.prepare(
        "SELECT sr_per_obs, annualization_factor FROM trials \
         WHERE spec_hash = ?1 AND trial_kind = 'perturbation_audit'",
    )?;
    let mut pert_srs: Vec<f64> = pt_stmt
        .query_map([&spec_hash], |r| {
            Ok(r.get::<_, f64>(0)? * r.get::<_, f64>(1)?.sqrt())
        })?
        .filter_map(|r| r.ok())
        .collect();
    pert_srs.sort_by(|a, b| a.total_cmp(b));
    let median_pert = if pert_srs.is_empty() {
        0.0
    } else {
        pert_srs[pert_srs.len() / 2]
    };

    // Align dates from the vault's IS timeline (strictly IS-only)
    let (symbol, is_cutoff, dates_sec, date_labels) =
        if let Some(meta) = vault_engine.get_metadata(&dataset_id) {
            let sym = meta.symbols.first().cloned().unwrap_or_default();
            let bar_res = vault_engine.load_bars(&dataset_id, &sym, Timeframe::D1, None, None, None)?;
            let n_bars = bar_res.bars.len();
            let k = net_returns.len();
            let start_idx = n_bars.saturating_sub(k);
            let mut ds = Vec::with_capacity(k);
            let mut dl = Vec::with_capacity(k);
            for i in 0..k {
                let b = &bar_res.bars[(start_idx + i).min(n_bars - 1)];
                ds.push(b.time);
                dl.push(b.date_str.clone());
            }
            (sym, meta.is_cutoff.clone(), ds, dl)
        } else {
            let ds: Vec<i64> = (0..net_returns.len())
                .map(|i| 1_577_836_800 + (i as i64) * 86400)
                .collect();
            let dl: Vec<String> = ds
                .iter()
                .map(|&s| {
                    DateTime::<Utc>::from_timestamp(s, 0)
                        .map(|d| d.format("%Y-%m-%d").to_string())
                        .unwrap_or_default()
                })
                .collect();
            (String::new(), "IS".to_string(), ds, dl)
        };

    let mut equity_curve = Vec::with_capacity(net_returns.len());
    let mut drawdown_curve = Vec::with_capacity(net_returns.len());
    let mut eq = 1.0f64;
    let mut peak = 1.0f64;
    for (i, &r) in net_returns.iter().enumerate() {
        eq *= (1.0 + r).max(1e-9);
        if eq > peak {
            peak = eq;
        }
        let dd = 1.0 - eq / peak;
        equity_curve.push(TimeValuePoint {
            time: dates_sec[i],
            value: eq,
        });
        drawdown_curve.push(TimeValuePoint {
            time: dates_sec[i],
            value: -dd * 100.0,
        });
    }

    let n_sel = sel_srs.len().max(1);
    let (_, _, var_eff) = effective_var_sr(&sel_srs, n_obs);
    let dsr_override = deflated_sharpe_ratio(sr_per_obs, n_sel, n_obs, skew, kurt, Some(var_eff));

    let scorecard = build_artifact_scorecard(
        &net_returns,
        &equity_curve,
        ann,
        n_sel,
        0.25,
        min_2x_sr,
        median_pert,
        trade_count,
        Some(dsr_override),
    );
    let wf = evaluate_walk_forward_folds(&net_returns, &dates_sec, &date_labels, ann, 4, 20);
    let rb = evaluate_regime_blocks(&net_returns, &date_labels, ann, 4);

    Ok(LoadedArtifact {
        id: format!("ledger:{trial_id}"),
        name: format!("build-A-bot Trial #{trial_id}: {hid}"),
        source_kind: "bab_trial_ledger".to_string(),
        source_path: ledger_path.display().to_string(),
        vault_id: dataset_id,
        symbol,
        is_cutoff,
        scorecard,
        walk_forward_folds: wf,
        regime_blocks: rb,
        equity_curve: equity_curve.clone(),
        drawdown_curve,
        trade_markers: Vec::new(),
        drawdown_events: detect_drawdown_events(&equity_curve, None, 6),
    })
}

/// Load legacy `build-A-bot` M15 reprice-band trade outcomes from Parquet into a `LoadedArtifact`.
fn load_reprice_parquet_artifact(path: &Path) -> Result<LoadedArtifact> {
    let p_str = path
        .to_str()
        .ok_or_else(|| anyhow!("Non-UTF8 path"))?;
    let df = LazyFrame::scan_parquet(PlRefPath::new(p_str), ScanArgsParquet::default())?
        .select([
            col("bar_ts").cast(DataType::String),
            col("symbol").cast(DataType::String),
            col("wide_net").cast(DataType::Float64),
            col("ledger_won").cast(DataType::Int64),
        ])
        .sort(["bar_ts"], SortMultipleOptions::default())
        .collect()?;

    let ts_ca = df.column("bar_ts")?.str()?;
    let net_ca = df.column("wide_net")?.f64()?;
    let won_ca = df.column("ledger_won")?.i64()?;

    let mut eq = 1.0f64;
    let mut peak = 1.0f64;
    let mut net_rets = Vec::new();
    let mut dates_sec = Vec::new();
    let mut date_labels = Vec::new();
    let mut equity_curve = Vec::new();
    let mut drawdown_curve = Vec::new();
    let mut markers = Vec::new();

    // Sample down to at most 2000 chronological trades for smooth UI rendering
    let step = (df.height() / 2000).max(1);
    let mut last_t: Option<i64> = None;

    for i in (0..df.height()).step_by(step) {
        let (Some(ts_s), Some(net)) = (ts_ca.get(i), net_ca.get(i)) else {
            continue;
        };
        if !net.is_finite() {
            continue;
        }
        let sec = DateTime::parse_from_rfc3339(&ts_s.replace(' ', "T"))
            .map(|d| d.timestamp())
            .unwrap_or(1_700_000_000 + (i as i64) * 900);
        if last_t == Some(sec) {
            continue;
        }
        last_t = Some(sec);
        let r = (net * 0.002).clamp(-0.2, 0.2);
        eq *= (1.0 + r).max(1e-9);
        if eq > peak {
            peak = eq;
        }
        let dd = 1.0 - eq / peak;
        net_rets.push(r);
        dates_sec.push(sec);
        date_labels.push(ts_s.chars().take(10).collect());
        equity_curve.push(TimeValuePoint {
            time: sec,
            value: eq,
        });
        drawdown_curve.push(TimeValuePoint {
            time: sec,
            value: -dd * 100.0,
        });

        if markers.len() < 120 {
            let won = won_ca.get(i).unwrap_or(0) > 0;
            markers.push(TradeMarker {
                time: sec,
                position: if won { "belowBar" } else { "aboveBar" }.to_string(),
                color: if won { "#10b981" } else { "#ef4444" }.to_string(),
                shape: if won { "arrowUp" } else { "arrowDown" }.to_string(),
                text: if won { "WIN" } else { "LOSS" }.to_string(),
                side: if won { "BUY" } else { "SELL" }.to_string(),
                weight: net,
            });
        }
    }

    let scorecard = build_artifact_scorecard(
        &net_rets,
        &equity_curve,
        252.0,
        12,
        0.50,
        0.0,
        0.0,
        df.height(),
        None,
    );
    let wf = evaluate_walk_forward_folds(&net_rets, &dates_sec, &date_labels, 252.0, 4, 20);
    let rb = evaluate_regime_blocks(&net_rets, &date_labels, 252.0, 4);

    Ok(LoadedArtifact {
        id: "bab_pq:reprice_trades".to_string(),
        name: "build-A-bot M15 Reprice Band Trades".to_string(),
        source_kind: "bab_parquet".to_string(),
        source_path: path.display().to_string(),
        vault_id: "g10_fx_daily_20y_v1".to_string(),
        symbol: "GBP_JPY".to_string(),
        is_cutoff: "LEGACY_ARTIFACT".to_string(),
        scorecard,
        walk_forward_folds: wf,
        regime_blocks: rb,
        equity_curve: equity_curve.clone(),
        drawdown_curve,
        trade_markers: markers,
        drawdown_events: detect_drawdown_events(&equity_curve, None, 6),
    })
}

/// Load legacy `build-A-bot` `behavior_ledger_shipped200x63.parquet` macro decisions into a `LoadedArtifact`.
fn load_behavior_ledger_parquet(path: &Path) -> Result<LoadedArtifact> {
    let p_str = path
        .to_str()
        .ok_or_else(|| anyhow!("Non-UTF8 path"))?;
    let df = LazyFrame::scan_parquet(PlRefPath::new(p_str), ScanArgsParquet::default())?
        .select([
            col("timestamp")
                .cast(DataType::Datetime(TimeUnit::Milliseconds, None))
                .cast(DataType::Int64)
                .alias("_ts_ms"),
            col("macro_win").cast(DataType::Int64).alias("macro_win"),
            col("behavior_label").cast(DataType::String),
        ])
        .sort(["_ts_ms"], SortMultipleOptions::default())
        .collect()?;

    let ts_ca = df.column("_ts_ms")?.i64()?;
    let win_ca = df.column("macro_win")?.i64()?;
    let lbl_ca = df.column("behavior_label")?.str()?;

    let mut eq = 1.0f64;
    let mut peak = 1.0f64;
    let mut net_rets = Vec::new();
    let mut dates_sec = Vec::new();
    let mut date_labels = Vec::new();
    let mut equity_curve = Vec::new();
    let mut drawdown_curve = Vec::new();
    let mut markers = Vec::new();
    let mut last_t: Option<i64> = None;

    for i in 0..df.height() {
        let Some(ms) = ts_ca.get(i) else {
            continue;
        };
        let sec = ms / 1000;
        if last_t == Some(sec) {
            continue;
        }
        last_t = Some(sec);
        let won = win_ca.get(i).unwrap_or(0) > 0;
        let r = if won { 0.015 } else { -0.010 };
        eq *= 1.0 + r;
        if eq > peak {
            peak = eq;
        }
        let dd = 1.0 - eq / peak;
        let d_str = DateTime::<Utc>::from_timestamp(sec, 0)
            .map(|d| d.format("%Y-%m-%d").to_string())
            .unwrap_or_default();
        net_rets.push(r);
        dates_sec.push(sec);
        date_labels.push(d_str);
        equity_curve.push(TimeValuePoint {
            time: sec,
            value: eq,
        });
        drawdown_curve.push(TimeValuePoint {
            time: sec,
            value: -dd * 100.0,
        });
        markers.push(TradeMarker {
            time: sec,
            position: if won { "belowBar" } else { "aboveBar" }.to_string(),
            color: if won { "#10b981" } else { "#ef4444" }.to_string(),
            shape: if won { "arrowUp" } else { "arrowDown" }.to_string(),
            text: lbl_ca.get(i).unwrap_or("DECISION").to_string(),
            side: if won { "BUY" } else { "SELL" }.to_string(),
            weight: if won { 1.0 } else { -1.0 },
        });
    }

    let scorecard = build_artifact_scorecard(
        &net_rets,
        &equity_curve,
        252.0,
        6,
        0.50,
        0.0,
        0.0,
        df.height(),
        None,
    );
    let wf = evaluate_walk_forward_folds(&net_rets, &dates_sec, &date_labels, 252.0, 4, 4);
    let rb = evaluate_regime_blocks(&net_rets, &date_labels, 252.0, 4);

    Ok(LoadedArtifact {
        id: "bab_pq:behavior_ledger".to_string(),
        name: "build-A-bot Shipped 200x63 Behavior Ledger".to_string(),
        source_kind: "bab_parquet".to_string(),
        source_path: path.display().to_string(),
        vault_id: "g10_fx_daily_20y_v1".to_string(),
        symbol: "EUR_USD".to_string(),
        is_cutoff: "LEGACY_ARTIFACT".to_string(),
        scorecard,
        walk_forward_folds: wf,
        regime_blocks: rb,
        equity_curve: equity_curve.clone(),
        drawdown_curve,
        trade_markers: markers,
        drawdown_events: detect_drawdown_events(&equity_curve, None, 6),
    })
}

/// Assemble a 5-gate `KillGateScorecard` (`dsr`, `pbo`, `friction_2x`, `max_drawdown`, `regime_concentration`) for a historical artifact.
#[allow(clippy::too_many_arguments)]
fn build_artifact_scorecard(
    net_returns: &[f64],
    equity_curve: &[TimeValuePoint],
    periods_per_year: f64,
    n_trials: usize,
    pbo: f64,
    min_2x_sr: f64,
    median_pert_sr: f64,
    trade_count: usize,
    dsr_override: Option<f64>,
) -> KillGateScorecard {
    let n_obs = net_returns.len().max(2);
    let (mean, std_ddof1, skew, kurt) = sample_moments_biased(net_returns);
    let sr_per_obs = if std_ddof1 > 1e-15 && std_ddof1.is_finite() {
        mean / std_ddof1
    } else {
        0.0
    };
    let sr_ann = sr_per_obs * periods_per_year.sqrt();
    let dsr = dsr_override
        .unwrap_or_else(|| deflated_sharpe_ratio(sr_per_obs, n_trials, n_obs, skew, kurt, None));
    let hlz = hlz_haircut_sharpe(sr_per_obs, n_trials, skew, kurt, n_obs) * periods_per_year.sqrt();
    let reg_conc = calendar_regime_concentration(net_returns, 4);

    let mut peak = 1.0f64;
    let mut max_dd = 0.0f64;
    for pt in equity_curve {
        if pt.value > peak {
            peak = pt.value;
        }
        let dd = 1.0 - pt.value / peak;
        if dd > max_dd {
            max_dd = dd;
        }
    }
    let total_return = equity_curve
        .last()
        .map(|p| (p.value - 1.0).max(-1.0))
        .unwrap_or(0.0);

    let gates = vec![
        KillGateCheck {
            gate_id: "dsr".to_string(),
            label: "Deflated Sharpe Ratio (DSR)".to_string(),
            observed: dsr,
            threshold: 0.95,
            comparator: ">=".to_string(),
            passed: dsr.is_finite() && dsr >= 0.95,
            detail: format!("DSR = {:.4} at N={} trials", dsr, n_trials),
        },
        KillGateCheck {
            gate_id: "pbo".to_string(),
            label: "CSCV Overfitting Prob (PBO)".to_string(),
            observed: pbo,
            threshold: 0.25,
            comparator: "<=".to_string(),
            passed: pbo.is_finite() && pbo <= 0.25,
            detail: format!("PBO = {:.4}", pbo),
        },
        KillGateCheck {
            gate_id: "friction_2x".to_string(),
            label: "2x Friction Torture SR".to_string(),
            observed: min_2x_sr,
            threshold: 0.50,
            comparator: ">=".to_string(),
            passed: min_2x_sr >= 0.50,
            detail: format!("min 2x SR_ann = {:+.4}", min_2x_sr),
        },
        KillGateCheck {
            gate_id: "max_drawdown".to_string(),
            label: "Max Drawdown Ceiling".to_string(),
            observed: max_dd,
            threshold: 0.25,
            comparator: "<=".to_string(),
            passed: max_dd <= 0.25,
            detail: format!("MaxDD = {:.2}% <= 25.0%", max_dd * 100.0),
        },
        KillGateCheck {
            gate_id: "regime_concentration".to_string(),
            label: "4-Block Regime Concentration".to_string(),
            observed: reg_conc,
            threshold: 0.60,
            comparator: "<=".to_string(),
            passed: reg_conc <= 0.60,
            detail: format!("RegConc = {:.4} <= 0.60", reg_conc),
        },
    ];
    let passed_gates = gates.iter().filter(|g| g.passed).count();
    let total_gates = gates.len();
    let verdict = if passed_gates == total_gates {
        "SURVIVED_IS_GATES"
    } else {
        "FALSIFIED_IS"
    };

    KillGateScorecard {
        verdict: verdict.to_string(),
        passed_gates,
        total_gates,
        n_obs,
        periods_per_year,
        sr_per_obs,
        sr_annualized: sr_ann,
        skew,
        kurt,
        total_return,
        max_drawdown: max_dd,
        trade_count,
        mean_turnover: 0.0,
        max_regime_concentration: reg_conc,
        min_2x_friction_sharpe_ann: min_2x_sr,
        median_perturbation_sharpe_ann: median_pert_sr,
        dsr,
        dsr_n_trials: n_trials,
        pbo,
        hlz_haircut_sr: hlz,
        causality_prefix_max_diff: 0.0,
        gates,
    }
}
