//! Blinded multi-asset vault discovery, lazy Polars OHLCV resampling, and `T x N` panel assembly.
//!
//! # Plain-English Role
//! `vault` is the single data-ingestion gateway between raw Parquet/CSV datasets on disk and
//! Pyrite's charting, feature-export, and falsification engines. It discovers sealed multi-tier
//! research vaults (macro ETFs, crypto perpetuals, G10 FX, volatility, equities) as well as raw
//! 5-minute intraday bundles and standalone files, normalizes heterogeneous timestamp/OHLCV schemas
//! into UTC, and guarantees that in-sample (IS) ceilings are enforced *before* any timeframe
//! resampling or cross-sectional matrix construction can touch future bars.
//!
//! # Exact Mechanism
//! 1. **Discovery (`VaultEngine::discover` / `VaultEngine::from_single_file`)**: Scans `vault_root`
//!    and `bab_root` for directories containing `vault_manifest.json` + `is_data.parquet`, plus
//!    optional `bab_root/data/raw/dt_*_5min.parquet` bundles. Unsealed intraday and single-file
//!    sources automatically place their IS cutoff at the 70% chronological timestamp quantile.
//! 2. **Single-Symbol Queries (`VaultEngine::load_bars`)**: Validates tier permissions via
//!    `blinding::validate_tier_access`, casts date/datetime/string/epoch columns to UTC milliseconds
//!    (`_ts_dt` / `_ts_ms`), clamps IS queries via `enforce_is_ceiling_lazy` *prior* to Polars
//!    `group_by_dynamic` left-closed/left-labeled OHLCV upsampling, and deduplicates per-second
//!    records into `OhlcvBar` vectors.
//! 3. **Cross-Sectional Panels (`VaultEngine::load_panel_is`)**: Reads strictly IS rows
//!    (`_ts_ms <= is_cutoff_ms`), trims any `extra_purge` tail dates required by long-horizon
//!    strategies, pivots long `(timestamp, symbol)` records into dense `T x N` matrices (`VaultPanel`)
//!    with optional `sector`, `VIX`, `IS_PERP`, and `FUNDING_7D_ANN` covariates, and infers
//!    `periods_per_year` (`252.0` trading days, `365.0` for 24/7 crypto, or scaled intraday frequency).

use crate::blinding::{
    enforce_is_ceiling_lazy, format_ms_utc_date, validate_tier_access, OosOverride, VaultTier,
};
use crate::config::PyriteConfig;
use anyhow::{anyhow, Context, Result};
use chrono::{DateTime, Datelike, NaiveDate, NaiveDateTime, Utc};
use polars::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

/// Canonical bar aggregation timeframe supported by Pyrite's charting and resampling pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Timeframe {
    /// 5-minute intraday bars (`"5m"`).
    #[serde(rename = "5m")]
    M5,
    /// 15-minute intraday bars (`"15m"`).
    #[serde(rename = "15m")]
    M15,
    /// 1-hour intraday bars (`"1h"`).
    #[serde(rename = "1h")]
    H1,
    /// 4-hour intraday bars (`"4h"`).
    #[serde(rename = "4h")]
    H4,
    /// Daily bars (`"1d"`).
    #[serde(rename = "1d")]
    D1,
    /// Weekly bars (`"1w"`).
    #[serde(rename = "1w")]
    W1,
    /// Monthly calendar bars (`"1mo"`).
    #[serde(rename = "1mo")]
    Mo1,
}

impl Timeframe {
    /// Return the canonical short string label (`"5m"`, `"15m"`, `"1h"`, `"4h"`, `"1d"`, `"1w"`, `"1mo"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            Timeframe::M5 => "5m",
            Timeframe::M15 => "15m",
            Timeframe::H1 => "1h",
            Timeframe::H4 => "4h",
            Timeframe::D1 => "1d",
            Timeframe::W1 => "1w",
            Timeframe::Mo1 => "1mo",
        }
    }

    /// Parse a case-insensitive timeframe alias (e.g. `"15m"`, `"M15"`, `"60m"`, `"daily"`, `"1mo"`).
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "5m" | "m5" => Ok(Timeframe::M5),
            "15m" | "m15" => Ok(Timeframe::M15),
            "1h" | "h1" | "60m" | "m60" => Ok(Timeframe::H1),
            "4h" | "h4" | "240m" | "m240" => Ok(Timeframe::H4),
            "1d" | "d1" | "daily" => Ok(Timeframe::D1),
            "1w" | "w1" | "weekly" => Ok(Timeframe::W1),
            "1mo" | "1m" | "mo1" | "monthly" => Ok(Timeframe::Mo1),
            other => Err(anyhow!("Unsupported timeframe: {other}")),
        }
    }

    /// Return the Polars `Duration::parse`-compatible window string for `group_by_dynamic`.
    pub fn duration_str(&self) -> &'static str {
        match self {
            Timeframe::M5 => "5m",
            Timeframe::M15 => "15m",
            Timeframe::H1 => "1h",
            Timeframe::H4 => "4h",
            Timeframe::D1 => "1d",
            Timeframe::W1 => "1w",
            Timeframe::Mo1 => "1mo",
        }
    }

    /// Return approximate bar width in seconds for monotonic coarseness comparisons (`eff_tf >= native`).
    pub fn approx_secs(&self) -> i64 {
        match self {
            Timeframe::M5 => 300,
            Timeframe::M15 => 900,
            Timeframe::H1 => 3600,
            Timeframe::H4 => 14400,
            Timeframe::D1 => 86400,
            Timeframe::W1 => 604800,
            Timeframe::Mo1 => 2592000,
        }
    }

    /// List all timeframes at or coarser than `native` (since bars can only be upsampled, never downsampled).
    pub fn supported_from(native: Timeframe) -> Vec<Timeframe> {
        let all = [
            Timeframe::M5,
            Timeframe::M15,
            Timeframe::H1,
            Timeframe::H4,
            Timeframe::D1,
            Timeframe::W1,
            Timeframe::Mo1,
        ];
        all.into_iter()
            .filter(|tf| tf.approx_secs() >= native.approx_secs())
            .collect()
    }
}

/// Normalized single-instrument OHLCV bar in UTC epoch seconds.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OhlcvBar {
    /// Bar timestamp in UTC Unix epoch seconds (left edge of the bar window).
    pub time: i64,
    /// Human-readable UTC timestamp (`<YYYY-MM-DD>` for daily+, `<YYYY-MM-DD HH:MM>` for intraday).
    pub date_str: String,
    /// Opening price of the bar.
    pub open: f64,
    /// Highest traded price during the bar.
    pub high: f64,
    /// Lowest traded price during the bar.
    pub low: f64,
    /// Closing price of the bar.
    pub close: f64,
    /// Traded volume during the bar (`0.0` for datasets without volume, such as spot FX).
    pub volume: f64,
}

/// On-disk JSON manifest (`vault_manifest.json`) describing a sealed multi-tier research vault.
#[derive(Debug, Clone, Deserialize)]
pub struct VaultManifest {
    /// Globally unique dataset identifier (e.g. `"multi_asset_etf_daily_20y_v1"`).
    pub dataset_id: String,
    /// Expected symbol count recorded when the vault was sealed.
    #[serde(default)]
    pub n_symbols: usize,
    /// Number of boundary bars purged between IS and OOS partitions to prevent label overlap leakage.
    #[serde(default)]
    pub purge_bars: usize,
    /// Additional post-purge embargo bars reserved after fold/tier splits.
    #[serde(default)]
    pub embargo_bars: usize,
    /// Preferred timestamp column name in the Parquet schema (defaults to `"date"`).
    #[serde(default = "default_time_col")]
    pub time_col: String,
    /// Preferred instrument ticker column name in the Parquet schema (defaults to `"symbol"`).
    #[serde(default = "default_symbol_col")]
    pub symbol_col: String,
}

/// Default manifest timestamp column name (`"date"`).
fn default_time_col() -> String {
    "date".to_string()
}

/// Default manifest ticker column name (`"symbol"`).
fn default_symbol_col() -> String {
    "symbol".to_string()
}

/// Public summary metadata for a discovered vault, safe to expose without touching OOS partitions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VaultMetadata {
    /// Unique vault identifier used across API endpoints, strategy recommendations, and manifests.
    pub dataset_id: String,
    /// Storage backing kind (`"sealed_vault"`, `"intraday_parquet"`, `"parquet"`, or `"csv"`).
    pub source_kind: String,
    /// Total number of distinct symbols discovered in the IS partition.
    pub n_symbols: usize,
    /// Sorted list of distinct ticker symbols available in the vault.
    pub symbols: Vec<String>,
    /// Optional mapping from symbol ticker to sector/asset-class group label.
    pub symbol_sectors: BTreeMap<String, String>,
    /// First in-sample date (`<YYYY-MM-DD>`).
    pub is_start: String,
    /// Final in-sample ceiling date (`<YYYY-MM-DD>`).
    pub is_cutoff: String,
    /// Final in-sample ceiling timestamp in UTC Unix epoch seconds.
    pub is_cutoff_sec: i64,
    /// Total row count across all symbols in the IS partition.
    pub is_rows: usize,
    /// Number of unique timestamps in the IS partition.
    pub is_unique_dates: usize,
    /// Default purge buffer (in bars) configured for the vault.
    pub purge_bars: usize,
    /// Default embargo buffer (in bars) configured for the vault.
    pub embargo_bars: usize,
    /// Finest native bar resolution stored on disk (`M5` for intraday bundle, `D1` for daily vaults).
    pub native_timeframe: Timeframe,
    /// Valid target timeframes (`>= native_timeframe`) available via dynamic resampling.
    pub supported_timeframes: Vec<Timeframe>,
    /// Auxiliary non-OHLCV columns present in `is_data.parquet` (e.g. `"VIX"`, `"IS_PERP"`, `"FUNDING_7D_ANN"`).
    pub extra_columns: Vec<String>,
}

/// Blinded OHLCV bar query payload returned by `VaultEngine::load_bars`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BarQueryResult {
    /// Source vault identifier.
    pub vault_id: String,
    /// Queried ticker symbol.
    pub symbol: String,
    /// Effective timeframe of the returned `bars` (clamped to `>= native_timeframe`).
    pub timeframe: Timeframe,
    /// Data tier read (`Is`, or an audited `Oos1` / `Oos2`).
    pub tier: VaultTier,
    /// Vault's in-sample cutoff date (`<YYYY-MM-DD>`).
    pub is_cutoff: String,
    /// Vault's in-sample cutoff in UTC Unix epoch seconds.
    pub is_cutoff_sec: i64,
    /// `true` if `tier == VaultTier::Is` and the caller's `end_date` was clipped at the IS ceiling.
    pub truncated_at_is_ceiling: bool,
    /// Chronologically sorted, finite, per-second deduplicated OHLCV bars.
    pub bars: Vec<OhlcvBar>,
}

/// Dense `T x N` cross-sectional in-sample panel matrix consumed by multi-asset portfolio strategies.
///
/// Every `Vec<Vec<_>>` field is indexed `[t][j]` where `t in 0..dates_sec.len()` is the chronological
/// bar index and `j in 0..symbols.len()` is the sorted symbol index.
#[derive(Debug, Clone)]
pub struct VaultPanel {
    /// Source vault identifier.
    pub dataset_id: String,
    /// Length-`T` sorted UTC timestamps in Unix epoch seconds.
    pub dates_sec: Vec<i64>,
    /// Length-`T` `<YYYY-MM-DD>` date labels aligned with `dates_sec`.
    pub date_labels: Vec<String>,
    /// Length-`N` sorted symbol tickers defining the column axis.
    pub symbols: Vec<String>,
    /// `T x N` availability mask (`true` when symbol `j` has an observation at date `t`).
    pub present: Vec<Vec<bool>>,
    /// `T x N` sector/group string per `(date, symbol)`.
    pub sectors: Vec<Vec<String>>,
    /// `T x N` opening prices (`NaN` where `!present[t][j]`).
    pub open: Vec<Vec<f64>>,
    /// `T x N` high prices (`NaN` where `!present[t][j]`).
    pub high: Vec<Vec<f64>>,
    /// `T x N` low prices (`NaN` where `!present[t][j]`).
    pub low: Vec<Vec<f64>>,
    /// `T x N` closing prices (`NaN` where `!present[t][j]`).
    pub close: Vec<Vec<f64>>,
    /// `T x N` volumes (`0.0` where missing).
    pub volume: Vec<Vec<f64>>,
    /// Length-`T` cross-sectional mean VIX level per date (`NaN` if the vault has no `VIX` column).
    pub vix: Vec<f64>,
    /// Length-`N` indicator flag (`1.0` for perpetual futures legs, `0.0` for spot instruments).
    pub is_perp: Vec<f64>,
    /// `T x N` trailing 7-day annualized perpetual funding rate (`0.0` for non-crypto vaults).
    pub funding_7d_ann: Vec<Vec<f64>>,
    /// Vault IS cutoff date string (`<YYYY-MM-DD>`).
    pub is_cutoff: String,
    /// Vault default purge bar count.
    pub purge_bars: usize,
    /// Vault default embargo bar count.
    pub embargo_bars: usize,
    /// Empirically inferred observation frequency per year (`252.0`, `365.0`, or intraday multiple).
    pub periods_per_year: f64,
}

/// Internal physical storage descriptor for a registered vault entry.
#[derive(Debug, Clone)]
enum VaultSource {
    /// Sealed directory containing `vault_manifest.json`, `is_data.parquet`, and optional `oos_*.parquet`.
    SealedDir {
        dir: PathBuf,
        manifest: VaultManifest,
    },
    /// Map of `symbol -> dt_<symbol>_5min.parquet` files discovered in `bab_root/data/raw`.
    IntradayRawFiles {
        files: BTreeMap<String, PathBuf>,
    },
    /// Standalone CSV or Parquet dataset registered via `VaultEngine::from_single_file`.
    SingleFile {
        path: PathBuf,
        is_csv: bool,
        time_col: String,
        symbol_col: String,
    },
}

/// Internal catalog record pairing public metadata, physical storage location, and exact IS cutoff in ms.
#[derive(Debug, Clone)]
struct VaultEntry {
    meta: VaultMetadata,
    source: VaultSource,
    is_cutoff_ms: i64,
}

/// Blinded multi-vault data engine managing dataset discovery, OOS audit gating, and lazy Polars queries.
#[derive(Debug, Clone)]
pub struct VaultEngine {
    entries: BTreeMap<String, VaultEntry>,
    audit_log_path: PathBuf,
}

impl VaultEngine {
    /// Discover all sealed vaults under `config.vault_root` / `config.bab_root` plus optional 5m intraday raw files.
    ///
    /// `vault_root` is scanned before `bab_root`, and `or_insert` preserves the first discovered entry per
    /// `dataset_id` so dedicated sealed vault mounts always take priority over repo-local copies.
    pub fn discover(config: &PyriteConfig) -> Result<Self> {
        let mut entries = BTreeMap::new();
        let mut scan_roots: Vec<PathBuf> = Vec::new();
        if config.vault_root.exists() {
            scan_roots.push(config.vault_root.clone());
        }
        if config.bab_root.exists() && config.bab_root != config.vault_root {
            scan_roots.push(config.bab_root.clone());
        }

        for root in &scan_roots {
            if root.join("vault_manifest.json").is_file() && root.join("is_data.parquet").is_file()
            {
                if let Ok(entry) = load_sealed_vault_entry(root) {
                    entries
                        .entry(entry.meta.dataset_id.clone())
                        .or_insert(entry);
                }
            }

            if let Ok(read_dir) = std::fs::read_dir(root) {
                let mut subdirs: Vec<PathBuf> = read_dir
                    .filter_map(|e| e.ok().map(|de| de.path()))
                    .filter(|p| p.is_dir())
                    .collect();
                subdirs.sort();
                for sub in subdirs {
                    if sub.join("vault_manifest.json").is_file()
                        && sub.join("is_data.parquet").is_file()
                    {
                        if let Ok(entry) = load_sealed_vault_entry(&sub) {
                            entries
                                .entry(entry.meta.dataset_id.clone())
                                .or_insert(entry);
                        }
                    }
                }
            }
        }

        // Discover optional intraday 5m equities parquet bundle from bab_root/data/raw/
        let raw_dir = config.bab_root.join("data/raw");
        if raw_dir.is_dir() {
            if let Ok(entry) = load_intraday_5m_entry(&raw_dir) {
                entries
                    .entry(entry.meta.dataset_id.clone())
                    .or_insert(entry);
            }
        }

        Ok(Self {
            entries,
            audit_log_path: config.oos_audit_log.clone(),
        })
    }

    /// Build a single-vault `VaultEngine` backed by one standalone CSV or Parquet file (70% IS / 30% OOS split).
    pub fn from_single_file(
        dataset_id: &str,
        path: PathBuf,
        is_csv: bool,
        audit_log_path: PathBuf,
    ) -> Result<Self> {
        let entry = load_single_file_entry(dataset_id, path, is_csv)?;
        let mut entries = BTreeMap::new();
        entries.insert(entry.meta.dataset_id.clone(), entry);
        Ok(Self {
            entries,
            audit_log_path,
        })
    }

    /// Return metadata for all discovered vaults, ordered with primary flagship vaults first.
    pub fn list_vaults(&self) -> Vec<VaultMetadata> {
        let mut out: Vec<VaultMetadata> = self.entries.values().map(|e| e.meta.clone()).collect();
        // Put multi_asset_etf_daily_20y_v1 first as default hero vault if present
        out.sort_by(|a, b| {
            let rank = |id: &str| match id {
                "multi_asset_etf_daily_20y_v1" => 0,
                "crypto_perp_daily_6y_v1" => 1,
                "alpaca_multi_asset_15y_v1" => 2,
                "g10_fx_daily_20y_v1" => 3,
                "vol_vrp_daily_15y_v1" => 4,
                "intraday_equities_5m" => 5,
                _ => 10,
            };
            rank(&a.dataset_id)
                .cmp(&rank(&b.dataset_id))
                .then_with(|| a.dataset_id.cmp(&b.dataset_id))
        });
        out
    }

    /// Look up cached `VaultMetadata` for `vault_id`, returning `None` if unknown.
    pub fn get_metadata(&self, vault_id: &str) -> Option<&VaultMetadata> {
        self.entries.get(vault_id).map(|e| &e.meta)
    }

    /// Load OHLCV bars for a single `(vault_id, symbol)` pair with hard IS ceiling enforcement and optional upsampling.
    ///
    /// Pass `oos_override = None` for all normal IS research, charting, feature export, and falsification runs.
    /// Any request for `Oos1` / `Oos2` is gated and logged by `validate_tier_access` before opening the tier file.
    pub fn load_bars(
        &self,
        vault_id: &str,
        symbol: &str,
        timeframe: Timeframe,
        start_date: Option<&str>,
        end_date: Option<&str>,
        oos_override: Option<&OosOverride>,
    ) -> Result<BarQueryResult> {
        let entry = self
            .entries
            .get(vault_id)
            .ok_or_else(|| anyhow!("Unknown vault_id '{vault_id}'"))?;

        let requested_tier = oos_override.map(|o| o.tier).unwrap_or(VaultTier::Is);
        validate_tier_access(
            vault_id,
            Some(symbol),
            requested_tier,
            &entry.meta.is_cutoff,
            oos_override,
            &self.audit_log_path,
        )?;

        // Clamp requested resolutions finer than the dataset's native bar granularity up to `native_timeframe`.
        let eff_tf = if timeframe.approx_secs() < entry.meta.native_timeframe.approx_secs() {
            entry.meta.native_timeframe
        } else {
            timeframe
        };

        let start_ms = match start_date.map(str::trim).filter(|s| !s.is_empty()) {
            Some(s) => Some(parse_date_to_ms_start(s).ok_or_else(|| {
                anyhow!(
                    "Unparseable start_date '{}' (expected YYYY-MM-DD, YYYY-MM-DD HH:MM[:SS], or RFC3339)",
                    s
                )
            })?),
            None => None,
        };
        let end_ms = match end_date.map(str::trim).filter(|s| !s.is_empty()) {
            Some(s) => Some(parse_date_to_ms_end(s).ok_or_else(|| {
                anyhow!(
                    "Unparseable end_date / cutoff_date '{}' (expected YYYY-MM-DD, YYYY-MM-DD HH:MM[:SS], or RFC3339)",
                    s
                )
            })?),
            None => None,
        };

        let lf = match &entry.source {
            VaultSource::SealedDir { dir, manifest } => {
                let tier_path = dir.join(requested_tier.filename());
                if !tier_path.is_file() {
                    return Err(anyhow!(
                        "Tier file {} not found for vault '{vault_id}'",
                        tier_path.display()
                    ));
                }
                let sym_col = manifest.symbol_col.clone();
                let mut lf = scan_parquet_lazy(&tier_path)?;
                let schema = lf.collect_schema()?;
                let tcol = detect_time_col(&schema, &manifest.time_col)?;
                let time_dtype = schema.get(&tcol).cloned().unwrap_or(DataType::Date);
                lf = lf.filter(col(&sym_col).eq(lit(symbol)));
                normalize_ohlcv_lazy(lf, &tcol, &time_dtype, schema.contains("volume"))?
            }
            VaultSource::IntradayRawFiles { files } => {
                let path = files
                    .get(symbol)
                    .ok_or_else(|| anyhow!("Unknown symbol '{symbol}' in '{vault_id}'"))?;
                let mut lf = scan_parquet_lazy(path)?;
                let schema = lf.collect_schema()?;
                let tcol = detect_time_col(&schema, "timestamp")?;
                let time_dtype = schema.get(&tcol).cloned().unwrap_or(DataType::Date);
                normalize_ohlcv_lazy(lf, &tcol, &time_dtype, schema.contains("volume"))?
            }
            VaultSource::SingleFile {
                path,
                is_csv,
                time_col,
                symbol_col,
            } => {
                let mut lf = if *is_csv {
                    scan_csv_lazy(path)?
                } else {
                    scan_parquet_lazy(path)?
                };
                let schema = lf.collect_schema()?;
                let tcol = detect_time_col(&schema, time_col)?;
                let time_dtype = schema.get(&tcol).cloned().unwrap_or(DataType::String);
                if schema.contains(symbol_col.as_str()) {
                    lf = lf.filter(col(symbol_col).eq(lit(symbol)));
                }
                normalize_ohlcv_lazy(lf, &tcol, &time_dtype, schema.contains("volume"))?
            }
        };

        // Hard IS ceiling enforcement inside pyrite-core BEFORE any resampling.
        // OOS overrides were already validated & audited once above before opening any OOS file.
        let (mut lf, truncated_at_is_ceiling) = if requested_tier == VaultTier::Is {
            enforce_is_ceiling_lazy(
                lf,
                "_ts_ms",
                entry.is_cutoff_ms,
                end_ms,
                None,
                &self.audit_log_path,
                vault_id,
                Some(symbol),
            )?
        } else {
            (lf, false)
        };

        if let Some(s) = start_ms {
            lf = lf.filter(col("_ts_ms").gt_eq(lit(s)));
        }
        if let Some(e) = end_ms {
            lf = lf.filter(col("_ts_ms").lt_eq(lit(e)));
        }

        lf = lf.sort(["_ts_dt"], SortMultipleOptions::default());

        // Upsample to `eff_tf` using left-closed, left-labeled buckets (`[t, t + period)`) so a bar
        // stamped at timestamp `t` never claims a label earlier than its constituent observations,
        // while IS clamping above already stripped every tick past `is_cutoff_ms`.
        let df = if eff_tf.approx_secs() > entry.meta.native_timeframe.approx_secs() {
            lf.group_by_dynamic(
                col("_ts_dt"),
                [],
                DynamicGroupOptions {
                    every: Duration::parse(eff_tf.duration_str()),
                    period: Duration::parse(eff_tf.duration_str()),
                    offset: Duration::parse("0d"),
                    closed_window: ClosedWindow::Left,
                    label: Label::Left,
                    ..Default::default()
                },
            )
            .agg([
                col("open").first().alias("open"),
                col("high").max().alias("high"),
                col("low").min().alias("low"),
                col("close").last().alias("close"),
                col("volume").sum().alias("volume"),
            ])
            .with_columns([col("_ts_dt").cast(DataType::Int64).alias("_ts_ms")])
            .sort(["_ts_ms"], SortMultipleOptions::default())
            .collect()?
        } else {
            lf.select([
                col("_ts_ms"),
                col("open"),
                col("high"),
                col("low"),
                col("close"),
                col("volume"),
            ])
            .collect()?
        };

        let is_intraday = eff_tf.approx_secs() < 86400;
        let bars = dataframe_to_ohlcv_bars(&df, is_intraday)?;

        Ok(BarQueryResult {
            vault_id: vault_id.to_string(),
            symbol: symbol.to_string(),
            timeframe: eff_tf,
            tier: requested_tier,
            is_cutoff: entry.meta.is_cutoff.clone(),
            is_cutoff_sec: entry.meta.is_cutoff_sec,
            truncated_at_is_ceiling,
            bars,
        })
    }

    /// Load a strictly in-sample `T x N` cross-sectional `VaultPanel` for multi-asset portfolio simulation.
    ///
    /// Never opens `oos_1.parquet` or `oos_2.parquet`. If `extra_purge > 0` (when a strategy's maximum
    /// holding period plus execution delay exceeds the vault's built-in `purge_bars`), the final
    /// `extra_purge` IS dates are trimmed so forward holding windows cannot bleed across the IS boundary.
    pub fn load_panel_is(&self, vault_id: &str, extra_purge: usize) -> Result<VaultPanel> {
        let entry = self
            .entries
            .get(vault_id)
            .ok_or_else(|| anyhow!("Unknown vault_id '{vault_id}'"))?;

        let (df, sym_col) = match &entry.source {
            VaultSource::SealedDir { dir, manifest } => {
                let path = dir.join("is_data.parquet");
                let mut lf = scan_parquet_lazy(&path)?;
                let schema = lf.collect_schema()?;
                let tcol = detect_time_col(&schema, &manifest.time_col)?;
                let time_dtype = schema.get(&tcol).cloned().unwrap_or(DataType::Date);

                let mut exprs = vec![
                    time_to_dt_ms_expr(&tcol, &time_dtype)?.alias("_ts_dt"),
                    col(&manifest.symbol_col)
                        .cast(DataType::String)
                        .alias("symbol"),
                    col("open").cast(DataType::Float64).alias("open"),
                    col("high").cast(DataType::Float64).alias("high"),
                    col("low").cast(DataType::Float64).alias("low"),
                    col("close").cast(DataType::Float64).alias("close"),
                ];
                if schema.contains("volume") {
                    exprs.push(col("volume").cast(DataType::Float64).alias("volume"));
                } else {
                    exprs.push(lit(0.0f64).alias("volume"));
                }
                if schema.contains("sector") {
                    exprs.push(
                        col("sector")
                            .cast(DataType::String)
                            .fill_null(lit(""))
                            .alias("sector"),
                    );
                } else {
                    exprs.push(lit("ALL").alias("sector"));
                }
                if schema.contains("VIX") {
                    exprs.push(col("VIX").cast(DataType::Float64).alias("VIX"));
                } else {
                    exprs.push(lit(f64::NAN).alias("VIX"));
                }
                if schema.contains("IS_PERP") {
                    exprs.push(col("IS_PERP").cast(DataType::Float64).alias("IS_PERP"));
                } else {
                    exprs.push(lit(0.0f64).alias("IS_PERP"));
                }
                if schema.contains("FUNDING_7D_ANN") {
                    exprs.push(
                        col("FUNDING_7D_ANN")
                            .cast(DataType::Float64)
                            .alias("FUNDING_7D_ANN"),
                    );
                } else {
                    exprs.push(lit(0.0f64).alias("FUNDING_7D_ANN"));
                }

                let lf = lf
                    .select(exprs)
                    .with_columns([col("_ts_dt").cast(DataType::Int64).alias("_ts_ms")])
                    .filter(col("_ts_ms").lt_eq(lit(entry.is_cutoff_ms)))
                    .sort(["_ts_ms", "symbol"], SortMultipleOptions::default());
                (lf.collect()?, "symbol".to_string())
            }
            VaultSource::IntradayRawFiles { files } => {
                let mut dfs = Vec::new();
                for (sym, path) in files {
                    let mut lf = scan_parquet_lazy(path)?;
                    let schema = lf.collect_schema()?;
                    let tcol = detect_time_col(&schema, "timestamp")?;
                    let time_dtype = schema.get(&tcol).cloned().unwrap_or(DataType::Date);
                    let sub = lf
                        .select([
                            time_to_dt_ms_expr(&tcol, &time_dtype)?.alias("_ts_dt"),
                            lit(sym.as_str()).alias("symbol"),
                            col("open").cast(DataType::Float64).alias("open"),
                            col("high").cast(DataType::Float64).alias("high"),
                            col("low").cast(DataType::Float64).alias("low"),
                            col("close").cast(DataType::Float64).alias("close"),
                            col("volume").cast(DataType::Float64).alias("volume"),
                            lit("equities").alias("sector"),
                            lit(f64::NAN).alias("VIX"),
                            lit(0.0f64).alias("IS_PERP"),
                            lit(0.0f64).alias("FUNDING_7D_ANN"),
                        ])
                        .with_columns([col("_ts_dt").cast(DataType::Int64).alias("_ts_ms")])
                        .filter(col("_ts_ms").lt_eq(lit(entry.is_cutoff_ms)))
                        .collect()?;
                    dfs.push(sub.lazy());
                }
                let combined = concat(dfs, UnionArgs::default())?
                    .sort(["_ts_ms", "symbol"], SortMultipleOptions::default())
                    .collect()?;
                (combined, "symbol".to_string())
            }
            VaultSource::SingleFile {
                path,
                is_csv,
                time_col,
                symbol_col,
            } => {
                let mut lf = if *is_csv {
                    scan_csv_lazy(path)?
                } else {
                    scan_parquet_lazy(path)?
                };
                let schema = lf.collect_schema()?;
                let tcol = detect_time_col(&schema, time_col)?;
                let time_dtype = schema.get(&tcol).cloned().unwrap_or(DataType::String);
                let lf = lf
                    .select([
                        time_to_dt_ms_expr(&tcol, &time_dtype)?.alias("_ts_dt"),
                        col(symbol_col).cast(DataType::String).alias("symbol"),
                        col("open").cast(DataType::Float64).alias("open"),
                        col("high").cast(DataType::Float64).alias("high"),
                        col("low").cast(DataType::Float64).alias("low"),
                        col("close").cast(DataType::Float64).alias("close"),
                        if schema.contains("volume") {
                            col("volume").cast(DataType::Float64).alias("volume")
                        } else {
                            lit(0.0f64).alias("volume")
                        },
                        lit("ALL").alias("sector"),
                        lit(f64::NAN).alias("VIX"),
                        lit(0.0f64).alias("IS_PERP"),
                        lit(0.0f64).alias("FUNDING_7D_ANN"),
                    ])
                    .with_columns([col("_ts_dt").cast(DataType::Int64).alias("_ts_ms")])
                    .filter(col("_ts_ms").lt_eq(lit(entry.is_cutoff_ms)))
                    .sort(["_ts_ms", "symbol"], SortMultipleOptions::default());
                (lf.collect()?, "symbol".to_string())
            }
        };

        build_panel_from_df(
            &df,
            &sym_col,
            &entry.meta.dataset_id,
            &entry.meta.is_cutoff,
            entry.meta.purge_bars,
            entry.meta.embargo_bars,
            extra_purge,
        )
    }
}

/// Open a Polars `LazyFrame` scanner over a UTF-8 Parquet file path without reading data eagerly.
fn scan_parquet_lazy(path: &Path) -> Result<LazyFrame> {
    let p_str = path
        .to_str()
        .ok_or_else(|| anyhow!("Non-UTF8 path: {}", path.display()))?;
    Ok(LazyFrame::scan_parquet(
        PlRefPath::new(p_str),
        ScanArgsParquet::default(),
    )?)
}

/// Open a Polars `LazyFrame` scanner over a UTF-8 CSV file path without reading data eagerly.
fn scan_csv_lazy(path: &Path) -> Result<LazyFrame> {
    let p_str = path
        .to_str()
        .ok_or_else(|| anyhow!("Non-UTF8 path: {}", path.display()))?;
    Ok(LazyCsvReader::new(PlRefPath::new(p_str)).finish()?)
}

/// Resolve the timestamp column name in `schema`, preferring `preferred` before common fallbacks.
fn detect_time_col(schema: &Schema, preferred: &str) -> Result<String> {
    if schema.contains(preferred) {
        return Ok(preferred.to_string());
    }
    for cand in ["date", "timestamp", "datetime", "time"] {
        if schema.contains(cand) {
            return Ok(cand.to_string());
        }
    }
    Err(anyhow!(
        "No supported time column found in schema (tried '{preferred}', date, timestamp)"
    ))
}

/// Build a Polars expression casting a `Date`, `Datetime`, `String`, or `Int64` time column to UTC millisecond `Datetime`.
fn time_to_dt_ms_expr(time_col: &str, dtype: &DataType) -> Result<Expr> {
    match dtype {
        DataType::Date => Ok(col(time_col).cast(DataType::Datetime(TimeUnit::Milliseconds, None))),
        DataType::Datetime(_, _) => {
            Ok(col(time_col).cast(DataType::Datetime(TimeUnit::Milliseconds, None)))
        }
        DataType::String => Ok(col(time_col).cast(DataType::Datetime(TimeUnit::Milliseconds, None))),
        DataType::Int64 => Ok(col(time_col).cast(DataType::Datetime(TimeUnit::Milliseconds, None))),
        other => Err(anyhow!(
            "Unsupported time column '{time_col}' dtype: {other:?}"
        )),
    }
}

/// Project a raw `LazyFrame` onto canonical Float64 `open`/`high`/`low`/`close`/`volume` columns plus `_ts_dt` and `_ts_ms`.
fn normalize_ohlcv_lazy(
    lf: LazyFrame,
    time_col: &str,
    time_dtype: &DataType,
    has_volume: bool,
) -> Result<LazyFrame> {
    let dt_expr = time_to_dt_ms_expr(time_col, time_dtype)?;
    let vol_expr = if has_volume {
        col("volume").cast(DataType::Float64).fill_null(lit(0.0f64))
    } else {
        lit(0.0f64)
    };

    Ok(lf
        .select([
            dt_expr.alias("_ts_dt"),
            col("open").cast(DataType::Float64).alias("open"),
            col("high").cast(DataType::Float64).alias("high"),
            col("low").cast(DataType::Float64).alias("low"),
            col("close").cast(DataType::Float64).alias("close"),
            vol_expr.alias("volume"),
        ])
        .with_columns([col("_ts_dt").cast(DataType::Int64).alias("_ts_ms")]))
}

/// Convert a collected OHLCV `DataFrame` into finite, strictly increasing per-second `OhlcvBar` records.
fn dataframe_to_ohlcv_bars(df: &DataFrame, is_intraday: bool) -> Result<Vec<OhlcvBar>> {
    let ts_col = df.column("_ts_ms")?.i64()?;
    let o_col = df.column("open")?.f64()?;
    let h_col = df.column("high")?.f64()?;
    let l_col = df.column("low")?.f64()?;
    let c_col = df.column("close")?.f64()?;
    let v_col = df.column("volume")?.f64()?;

    let mut bars = Vec::with_capacity(df.height());
    let mut last_sec: Option<i64> = None;

    for i in 0..df.height() {
        let (Some(ms), Some(o), Some(h), Some(l), Some(c)) = (
            ts_col.get(i),
            o_col.get(i),
            h_col.get(i),
            l_col.get(i),
            c_col.get(i),
        ) else {
            continue;
        };
        if !(o.is_finite() && h.is_finite() && l.is_finite() && c.is_finite()) {
            continue;
        }
        let sec = ms / 1000;
        // Deduplicate sub-second or duplicate-timestamp rows so Lightweight Charts receives strictly monotonic `time`.
        if last_sec == Some(sec) {
            continue;
        }
        last_sec = Some(sec);
        let v = v_col.get(i).filter(|x| x.is_finite()).unwrap_or(0.0);
        let date_str = DateTime::<Utc>::from_timestamp(sec, 0)
            .map(|dt| {
                if is_intraday {
                    dt.format("%Y-%m-%d %H:%M").to_string()
                } else {
                    dt.format("%Y-%m-%d").to_string()
                }
            })
            .unwrap_or_else(|| "1970-01-01".to_string());

        bars.push(OhlcvBar {
            time: sec,
            date_str,
            open: o,
            high: h,
            low: l,
            close: c,
            volume: v,
        });
    }
    Ok(bars)
}

/// Inspect `vault_manifest.json` and `is_data.parquet` (never touching `oos_*.parquet`) to register a sealed vault.
fn load_sealed_vault_entry(dir: &Path) -> Result<VaultEntry> {
    let manifest_path = dir.join("vault_manifest.json");
    let raw = std::fs::read_to_string(&manifest_path)
        .with_context(|| format!("Reading {}", manifest_path.display()))?;
    let manifest: VaultManifest = serde_json::from_str(&raw)
        .with_context(|| format!("Parsing {}", manifest_path.display()))?;

    let is_path = dir.join("is_data.parquet");
    let mut lf = scan_parquet_lazy(&is_path)?;
    let schema = lf.collect_schema()?;
    let tcol = detect_time_col(&schema, &manifest.time_col)?;
    let time_dtype = schema.get(&tcol).cloned().unwrap_or(DataType::Date);
    let sym_col = manifest.symbol_col.clone();

    let extra_columns: Vec<String> = schema
        .iter_names()
        .map(|n| n.to_string())
        .filter(|n| {
            !matches!(
                n.as_str(),
                "date" | "timestamp" | "symbol" | "sector" | "open" | "high" | "low" | "close" | "volume"
            )
        })
        .collect();

    let stats_df = lf
        .clone()
        .select([
            time_to_dt_ms_expr(&tcol, &time_dtype)?
                .cast(DataType::Int64)
                .alias("_ts_ms"),
        ])
        .select([
            col("_ts_ms").min().alias("min_ms"),
            col("_ts_ms").max().alias("max_ms"),
            col("_ts_ms").n_unique().alias("n_dates"),
            len().alias("n_rows"),
        ])
        .collect()?;

    let min_ms = stats_df
        .column("min_ms")?
        .i64()?
        .get(0)
        .ok_or_else(|| anyhow!("Empty IS vault {}", manifest.dataset_id))?;
    let max_ms = stats_df
        .column("max_ms")?
        .i64()?
        .get(0)
        .ok_or_else(|| anyhow!("Empty IS vault {}", manifest.dataset_id))?;
    let is_unique_dates = stats_df
        .column("n_dates")?
        .cast(&DataType::UInt64)?
        .u64()?
        .get(0)
        .unwrap_or(0) as usize;
    let is_rows = stats_df
        .column("n_rows")?
        .cast(&DataType::UInt64)?
        .u64()?
        .get(0)
        .unwrap_or(0) as usize;

    let sym_df = if schema.contains("sector") {
        lf.select([
            col(&sym_col).cast(DataType::String).alias("symbol"),
            col("sector")
                .cast(DataType::String)
                .fill_null(lit(""))
                .alias("sector"),
        ])
        .unique(None, UniqueKeepStrategy::First)
        .sort(["symbol"], SortMultipleOptions::default())
        .collect()?
    } else {
        lf.select([
            col(&sym_col).cast(DataType::String).alias("symbol"),
            lit("").alias("sector"),
        ])
        .unique(None, UniqueKeepStrategy::First)
        .sort(["symbol"], SortMultipleOptions::default())
        .collect()?
    };

    let mut symbols = Vec::with_capacity(sym_df.height());
    let mut symbol_sectors = BTreeMap::new();
    let s_ca = sym_df.column("symbol")?.str()?;
    let sec_ca = sym_df.column("sector")?.str()?;
    for i in 0..sym_df.height() {
        if let Some(sym) = s_ca.get(i) {
            symbols.push(sym.to_string());
            if let Some(sec) = sec_ca.get(i) {
                if !sec.is_empty() {
                    symbol_sectors.insert(sym.to_string(), sec.to_string());
                }
            }
        }
    }

    let native_timeframe = Timeframe::D1;
    let meta = VaultMetadata {
        dataset_id: manifest.dataset_id.clone(),
        source_kind: "sealed_vault".to_string(),
        n_symbols: symbols.len(),
        symbols,
        symbol_sectors,
        is_start: format_ms_utc_date(min_ms),
        is_cutoff: format_ms_utc_date(max_ms),
        is_cutoff_sec: max_ms / 1000,
        is_rows,
        is_unique_dates,
        purge_bars: manifest.purge_bars,
        embargo_bars: manifest.embargo_bars,
        native_timeframe,
        supported_timeframes: Timeframe::supported_from(native_timeframe),
        extra_columns,
    };

    Ok(VaultEntry {
        meta,
        source: VaultSource::SealedDir {
            dir: dir.to_path_buf(),
            manifest,
        },
        is_cutoff_ms: max_ms,
    })
}

/// Discover `dt_<SYMBOL>_5min.parquet` files in `raw_dir` and synthesize an intraday vault with a 70% IS cutoff.
fn load_intraday_5m_entry(raw_dir: &Path) -> Result<VaultEntry> {
    let mut files = BTreeMap::new();
    for entry in std::fs::read_dir(raw_dir)? {
        let path = entry?.path();
        let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if let Some(rest) = fname.strip_prefix("dt_") {
            if let Some(sym) = rest.strip_suffix("_5min.parquet") {
                if !sym.is_empty() {
                    files.insert(sym.to_string(), path);
                }
            }
        }
    }
    if files.is_empty() {
        return Err(anyhow!("No dt_*_5min.parquet files found"));
    }

    let first_path = files.values().next().unwrap();
    let mut lf = scan_parquet_lazy(first_path)?;
    let schema = lf.collect_schema()?;
    let tcol = detect_time_col(&schema, "timestamp")?;
    let time_dtype = schema.get(&tcol).cloned().unwrap_or(DataType::Date);

    let ts_df = lf
        .select([time_to_dt_ms_expr(&tcol, &time_dtype)?
            .cast(DataType::Int64)
            .alias("_ts_ms")])
        .sort(["_ts_ms"], SortMultipleOptions::default())
        .collect()?;
    let ts_ca = ts_df.column("_ts_ms")?.i64()?;
    let n = ts_ca.len();
    if n < 10 {
        return Err(anyhow!("Too few intraday bars"));
    }
    let min_ms = ts_ca.get(0).unwrap();
    // Reserve the final 30% of intraday timestamps as an automatic OOS holdout ceiling.
    let cut_idx = ((n as f64) * 0.70).floor() as usize;
    let is_cutoff_ms = ts_ca.get(cut_idx.min(n - 1)).unwrap();

    let symbols: Vec<String> = files.keys().cloned().collect();
    let mut symbol_sectors = BTreeMap::new();
    for s in &symbols {
        symbol_sectors.insert(s.clone(), "intraday_equities".to_string());
    }

    let meta = VaultMetadata {
        dataset_id: "intraday_equities_5m".to_string(),
        source_kind: "intraday_parquet".to_string(),
        n_symbols: symbols.len(),
        symbols,
        symbol_sectors,
        is_start: format_ms_utc_date(min_ms),
        is_cutoff: format_ms_utc_date(is_cutoff_ms),
        is_cutoff_sec: is_cutoff_ms / 1000,
        is_rows: (cut_idx + 1) * files.len(),
        is_unique_dates: cut_idx + 1,
        purge_bars: 20,
        embargo_bars: 20,
        native_timeframe: Timeframe::M5,
        supported_timeframes: Timeframe::supported_from(Timeframe::M5),
        extra_columns: Vec::new(),
    };

    Ok(VaultEntry {
        meta,
        source: VaultSource::IntradayRawFiles { files },
        is_cutoff_ms,
    })
}

/// Inspect a standalone CSV or Parquet file and wrap it as a `VaultEntry` with a 70% chronological IS ceiling.
fn load_single_file_entry(dataset_id: &str, path: PathBuf, is_csv: bool) -> Result<VaultEntry> {
    let mut lf = if is_csv {
        scan_csv_lazy(&path)?
    } else {
        scan_parquet_lazy(&path)?
    };
    let schema = lf.collect_schema()?;
    let tcol = detect_time_col(&schema, "date")?;
    let time_dtype = schema.get(&tcol).cloned().unwrap_or(DataType::String);
    let sym_col = if schema.contains("symbol") {
        "symbol".to_string()
    } else {
        "".to_string()
    };

    let ts_df = lf
        .clone()
        .select([time_to_dt_ms_expr(&tcol, &time_dtype)?
            .cast(DataType::Int64)
            .alias("_ts_ms")])
        .unique(None, UniqueKeepStrategy::First)
        .sort(["_ts_ms"], SortMultipleOptions::default())
        .collect()?;
    let ts_ca = ts_df.column("_ts_ms")?.i64()?;
    let n = ts_ca.len();
    let min_ms = ts_ca.get(0).ok_or_else(|| anyhow!("Empty file"))?;
    // Place the IS cutoff at the 70th percentile of unique sorted timestamps so single-file tests stay blinded.
    let cut_idx = ((n as f64) * 0.70).floor() as usize;
    let is_cutoff_ms = ts_ca.get(cut_idx.min(n - 1)).unwrap();

    let symbols = if !sym_col.is_empty() {
        let s_df = lf
            .select([col(&sym_col).cast(DataType::String).alias("symbol")])
            .unique(None, UniqueKeepStrategy::First)
            .sort(["symbol"], SortMultipleOptions::default())
            .collect()?;
        s_df.column("symbol")?
            .str()?
            .iter()
            .flatten()
            .map(ToString::to_string)
            .collect()
    } else {
        vec!["ASSET".to_string()]
    };

    let meta = VaultMetadata {
        dataset_id: dataset_id.to_string(),
        source_kind: if is_csv { "csv" } else { "parquet" }.to_string(),
        n_symbols: symbols.len(),
        symbols,
        symbol_sectors: BTreeMap::new(),
        is_start: format_ms_utc_date(min_ms),
        is_cutoff: format_ms_utc_date(is_cutoff_ms),
        is_cutoff_sec: is_cutoff_ms / 1000,
        is_rows: n,
        is_unique_dates: cut_idx + 1,
        purge_bars: 20,
        embargo_bars: 20,
        native_timeframe: Timeframe::D1,
        supported_timeframes: Timeframe::supported_from(Timeframe::D1),
        extra_columns: Vec::new(),
    };

    Ok(VaultEntry {
        meta,
        source: VaultSource::SingleFile {
            path,
            is_csv,
            time_col: tcol,
            symbol_col: sym_col,
        },
        is_cutoff_ms,
    })
}

/// Pivot a long IS-filtered Polars `DataFrame` into dense `T x N` cross-sectional `VaultPanel` matrices.
fn build_panel_from_df(
    df: &DataFrame,
    sym_col: &str,
    dataset_id: &str,
    is_cutoff: &str,
    purge_bars: usize,
    embargo_bars: usize,
    extra_purge: usize,
) -> Result<VaultPanel> {
    let ts_ca = df.column("_ts_ms")?.i64()?;
    let sym_ca = df.column(sym_col)?.str()?;
    let open_ca = df.column("open")?.f64()?;
    let high_ca = df.column("high")?.f64()?;
    let low_ca = df.column("low")?.f64()?;
    let close_ca = df.column("close")?.f64()?;
    let vol_ca = df.column("volume")?.f64()?;
    let sec_ca = df.column("sector")?.str()?;
    let vix_ca = df.column("VIX")?.f64()?;
    let perp_ca = df.column("IS_PERP")?.f64()?;
    let f7_ca = df.column("FUNDING_7D_ANN")?.f64()?;

    let mut date_set = Vec::new();
    let mut sym_set = Vec::new();
    for i in 0..df.height() {
        if let Some(ms) = ts_ca.get(i) {
            date_set.push(ms / 1000);
        }
        if let Some(s) = sym_ca.get(i) {
            sym_set.push(s.to_string());
        }
    }
    date_set.sort_unstable();
    date_set.dedup();
    sym_set.sort();
    sym_set.dedup();

    // Trim trailing IS dates when a strategy's `(max_holding_bars + delay_bars)` exceeds the vault's default purge buffer.
    if extra_purge > 0 {
        if date_set.len() <= extra_purge + 10 {
            return Err(anyhow!(
                "extra_purge ({extra_purge}) exhausted IS dates ({})",
                date_set.len()
            ));
        }
        let keep = date_set.len() - extra_purge;
        date_set.truncate(keep);
    }

    let t_len = date_set.len();
    let n_len = sym_set.len();
    let date_idx: HashMap<i64, usize> = date_set
        .iter()
        .enumerate()
        .map(|(i, &d)| (d, i))
        .collect();
    let sym_idx: HashMap<String, usize> = sym_set
        .iter()
        .enumerate()
        .map(|(i, s)| (s.clone(), i))
        .collect();

    let mut present = vec![vec![false; n_len]; t_len];
    let mut sectors = vec![vec![String::new(); n_len]; t_len];
    let mut open = vec![vec![f64::NAN; n_len]; t_len];
    let mut high = vec![vec![f64::NAN; n_len]; t_len];
    let mut low = vec![vec![f64::NAN; n_len]; t_len];
    let mut close = vec![vec![f64::NAN; n_len]; t_len];
    let mut volume = vec![vec![0.0f64; n_len]; t_len];
    let mut funding_7d_ann = vec![vec![0.0f64; n_len]; t_len];
    let mut is_perp = vec![0.0f64; n_len];
    let mut vix_sum = vec![0.0f64; t_len];
    let mut vix_cnt = vec![0usize; t_len];

    for i in 0..df.height() {
        let (Some(ms), Some(sym)) = (ts_ca.get(i), sym_ca.get(i)) else {
            continue;
        };
        let sec_t = ms / 1000;
        // Rows falling inside any truncated `extra_purge` tail are absent from `date_idx` and dropped here.
        let Some(&ti) = date_idx.get(&sec_t) else {
            continue;
        };
        let Some(&si) = sym_idx.get(sym) else {
            continue;
        };
        // Keep the first observation if duplicate `(timestamp, symbol)` rows exist.
        if present[ti][si] {
            continue;
        }
        present[ti][si] = true;
        if let Some(o) = open_ca.get(i) {
            open[ti][si] = o;
        }
        if let Some(h) = high_ca.get(i) {
            high[ti][si] = h;
        }
        if let Some(l) = low_ca.get(i) {
            low[ti][si] = l;
        }
        if let Some(c) = close_ca.get(i) {
            close[ti][si] = c;
        }
        if let Some(v) = vol_ca.get(i) {
            if v.is_finite() {
                volume[ti][si] = v;
            }
        }
        if let Some(sec_s) = sec_ca.get(i) {
            sectors[ti][si] = sec_s.trim().to_string();
        }
        if let Some(vx) = vix_ca.get(i) {
            if vx.is_finite() {
                vix_sum[ti] += vx;
                vix_cnt[ti] += 1;
            }
        }
        if ti == 0 {
            if let Some(p) = perp_ca.get(i) {
                if p.is_finite() {
                    is_perp[si] = p;
                }
            }
        }
        if let Some(f7) = f7_ca.get(i) {
            if f7.is_finite() {
                funding_7d_ann[ti][si] = f7;
            }
        }
    }

    // Collapse per-row VIX values into a single date-level macro series across active symbols.
    let vix: Vec<f64> = (0..t_len)
        .map(|t| {
            if vix_cnt[t] > 0 {
                vix_sum[t] / (vix_cnt[t] as f64)
            } else {
                f64::NAN
            }
        })
        .collect();

    let date_labels: Vec<String> = date_set
        .iter()
        .map(|&s| {
            DateTime::<Utc>::from_timestamp(s, 0)
                .map(|dt| dt.format("%Y-%m-%d").to_string())
                .unwrap_or_else(|| "1970-01-01".to_string())
        })
        .collect();

    let periods_per_year = infer_periods_per_year(&date_set);

    Ok(VaultPanel {
        dataset_id: dataset_id.to_string(),
        dates_sec: date_set,
        date_labels,
        symbols: sym_set,
        present,
        sectors,
        open,
        high,
        low,
        close,
        volume,
        vix,
        is_perp,
        funding_7d_ann,
        is_cutoff: is_cutoff.to_string(),
        purge_bars,
        embargo_bars,
        periods_per_year,
    })
}

/// Empirically infer the annualization factor (`periods_per_year`) from sorted bar timestamps in seconds.
///
/// - Intraday series (median bar spacing `< 20h`) scale `252.0 * (86400.0 / median_sec)`.
/// - Daily series with `>= 20%` weekend (Saturday/Sunday) observations return `365.0` (24/7 crypto).
/// - Standard weekday market calendars return `252.0`.
pub fn infer_periods_per_year(dates_sec: &[i64]) -> f64 {
    if dates_sec.len() < 2 {
        return 252.0;
    }
    let mut pos_deltas: Vec<i64> = dates_sec
        .windows(2)
        .map(|w| w[1] - w[0])
        .filter(|&d| d > 0)
        .collect();
    if pos_deltas.is_empty() {
        return 252.0;
    }
    pos_deltas.sort_unstable();
    let med_sec = pos_deltas[pos_deltas.len() / 2] as f64;
    if med_sec > 0.0 && med_sec < 20.0 * 3600.0 {
        return (252.0 * (86400.0 / med_sec) * 1e6).round() / 1e6;
    }

    // Distinguish 7-day-a-week crypto calendars (`365.0`) from 5-day equity/FX calendars (`252.0`).
    if dates_sec.len() >= 14 {
        let med_days = pos_deltas[pos_deltas.len() / 2] / 86400;
        let weekend_cnt = dates_sec
            .iter()
            .filter(|&&s| {
                DateTime::<Utc>::from_timestamp(s, 0)
                    .map(|dt| dt.weekday().num_days_from_monday() >= 5)
                    .unwrap_or(false)
            })
            .count();
        let weekend_frac = (weekend_cnt as f64) / (dates_sec.len() as f64);
        if med_days == 1 && weekend_frac >= 0.20 {
            return 365.0;
        }
    }
    252.0
}

/// Parse a date/timestamp string (`<YYYY-MM-DD>`, `<YYYY-MM-DD HH:MM[:SS]>`, or RFC 3339) into the inclusive start of that period in UTC epoch milliseconds.
pub fn parse_date_to_ms_start(s: &str) -> Option<i64> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
        return Some(dt.timestamp_millis());
    }
    for fmt in [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%dT%H:%M",
    ] {
        if let Ok(ndt) = NaiveDateTime::parse_from_str(trimmed, fmt) {
            return Some(ndt.and_utc().timestamp_millis());
        }
    }
    if let Ok(nd) = NaiveDate::parse_from_str(trimmed, "%Y-%m-%d") {
        return Some(nd.and_hms_opt(0, 0, 0)?.and_utc().timestamp_millis());
    }
    None
}

/// Parse a date/timestamp string (`<YYYY-MM-DD>`, `<YYYY-MM-DD HH:MM[:SS]>`, or RFC 3339) into the inclusive end of that period in UTC epoch milliseconds.
///
/// Minute-precision inputs expand to `:59.999` (`+59_999` ms) and date-only inputs expand to
/// `23:59:59.999` UTC so `end_date = "2022-12-30"` includes every intraday bar on that calendar date.
pub fn parse_date_to_ms_end(s: &str) -> Option<i64> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
        return Some(dt.timestamp_millis());
    }
    for fmt in ["%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"] {
        if let Ok(ndt) = NaiveDateTime::parse_from_str(trimmed, fmt) {
            return Some(ndt.and_utc().timestamp_millis());
        }
    }
    for fmt in ["%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M"] {
        if let Ok(ndt) = NaiveDateTime::parse_from_str(trimmed, fmt) {
            return Some(ndt.and_utc().timestamp_millis() + 59_999);
        }
    }
    if let Ok(nd) = NaiveDate::parse_from_str(trimmed, "%Y-%m-%d") {
        return Some(nd.and_hms_opt(23, 59, 59)?.and_utc().timestamp_millis() + 999);
    }
    None
}
