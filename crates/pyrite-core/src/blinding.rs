//! Hard in-sample (IS) data blinding, OOS tier gating, and append-only JSONL audit logging.
//!
//! # Plain-English Role
//! The fastest way to ruin a quantitative research campaign is peeking at out-of-sample (OOS) data
//! while iterating on indicators, thresholds, or ML features. Once you tune against OOS bars, that
//! holdout period becomes in-sample and loses all falsification power. This module makes IS blinding
//! physical and structural: normal research queries, feature exports, and strategy simulations only
//! ever see bars up to `is_cutoff`, and any attempt to open `oos_1` or `oos_2` fails closed unless
//! the caller provides a deliberate override and leaves a permanent audit trail on disk.
//!
//! # Exact Mechanism
//! - Sealed vaults partition history into three Parquet tiers (`VaultTier::Is`, `VaultTier::Oos1`,
//!   `VaultTier::Oos2`).
//! - `validate_tier_access` passes `VaultTier::Is` immediately with zero I/O overhead, and rejects
//!   `Oos1` / `Oos2` unless `OosOverride` has `allow_oos == true`, a matching `tier`, and a
//!   non-trivial `reason` (at least 5 non-whitespace bytes). Every granted override is serialized as
//!   one JSON object per line into `oos_audit.log` and flushed to disk via `File::sync_data`.
//! - For single-file or raw intraday bundles where IS and OOS bars coexist in one file,
//!   `enforce_is_ceiling_lazy` injects a predicate (`col(time_col_ms) <= is_cutoff_ms`) directly into
//!   the Polars `LazyFrame` query plan *before* resampling or collection, returning a `truncated`
//!   flag when the caller's requested `end_date` exceeded the IS ceiling.

use chrono::{DateTime, Utc};
use polars::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use thiserror::Error;

/// Temporal data partition tier inside a sealed Pyrite vault.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VaultTier {
    /// In-sample discovery and falsification partition (open for everyday research and tuning).
    Is,
    /// First out-of-sample validation holdout tier (sealed; requires audited `OosOverride`).
    Oos1,
    /// Final pristine out-of-sample holdout tier (sealed; requires audited `OosOverride`).
    Oos2,
}

impl VaultTier {
    /// Return the canonical snake_case identifier (`"is"`, `"oos_1"`, `"oos_2"`) used in API payloads and audit logs.
    pub fn as_str(&self) -> &'static str {
        match self {
            VaultTier::Is => "is",
            VaultTier::Oos1 => "oos_1",
            VaultTier::Oos2 => "oos_2",
        }
    }

    /// Return the physical Parquet filename inside a sealed vault directory for this tier.
    pub fn filename(&self) -> &'static str {
        match self {
            VaultTier::Is => "is_data.parquet",
            VaultTier::Oos1 => "oos_1.parquet",
            VaultTier::Oos2 => "oos_2.parquet",
        }
    }
}

/// Explicit caller attestation required to unseal `VaultTier::Oos1` or `VaultTier::Oos2`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OosOverride {
    /// Must be `true` to confirm intentional out-of-sample unsealing.
    pub allow_oos: bool,
    /// Specific OOS tier being requested; must match the query's target tier exactly.
    pub tier: VaultTier,
    /// Human-readable justification (minimum 5 trimmed bytes) persisted to `oos_audit.log`.
    pub reason: String,
    /// Identifier of the human operator, endpoint, or tool requesting the OOS unseal.
    pub caller: String,
}

/// Errors raised when an unauthorized or malformed OOS access attempt is intercepted, or when audit logging fails.
#[derive(Debug, Error)]
pub enum BlindingError {
    /// Raised when a caller requests `oos_1` or `oos_2` without a valid matching `OosOverride`.
    #[error("OOS access blocked for vault '{vault_id}' tier '{tier}' (IS ceiling: {is_cutoff}). Explicit override with reason required.")]
    OosBlocked {
        /// Identifier of the vault whose OOS partition was protected.
        vault_id: String,
        /// String name of the blocked tier (`"oos_1"` or `"oos_2"`).
        tier: String,
        /// ISO date (`<YYYY-MM-DD>`) of the vault's in-sample ceiling.
        is_cutoff: String,
    },

    /// Raised when `OosOverride::reason` is blank or shorter than 5 non-whitespace bytes.
    #[error("Invalid OOS override reason: must be at least 5 non-whitespace characters")]
    InvalidOverrideReason,

    /// Raised when the append-only audit log cannot be created, written, or `fdatasync`-flushed.
    ///
    /// Failing closed on audit I/O errors ensures OOS bars are never returned without an audit record.
    #[error("Failed to write OOS audit log at {path}: {source}")]
    AuditIoError {
        /// Filesystem path of `oos_audit.log`.
        path: String,
        /// Underlying OS I/O error.
        #[source]
        source: std::io::Error,
    },
}

/// Single immutable JSONL record written to `oos_audit.log` whenever an OOS override is granted.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OosAuditEntry {
    /// RFC 3339 UTC timestamp at the moment OOS access was authorized.
    pub timestamp: String,
    /// Dataset/vault identifier accessed (`dataset_id`).
    pub vault_id: String,
    /// Optional ticker/symbol queried (`None` for full-panel queries).
    pub symbol: Option<String>,
    /// Unsealed tier label (`"oos_1"` or `"oos_2"`).
    pub tier: String,
    /// Vault's in-sample cutoff date (`<YYYY-MM-DD>`) that was bypassed.
    pub is_cutoff: String,
    /// Trimmed caller attribution string (defaults to `"unknown"` if blank).
    pub caller: String,
    /// Trimmed justification supplied in `OosOverride::reason`.
    pub reason: String,
    /// Audit verdict string (e.g. `"OVERRIDE_GRANTED"`).
    pub status: String,
}

/// Format a Unix epoch-millisecond timestamp as a UTC `<YYYY-MM-DD>` date string (falling back to `"1970-01-01"`).
pub fn format_ms_utc_date(ms: i64) -> String {
    DateTime::<Utc>::from_timestamp_millis(ms)
        .map(|dt| dt.format("%Y-%m-%d").to_string())
        .unwrap_or_else(|| "1970-01-01".to_string())
}

/// Gate access to `requested_tier`, appending a durable JSONL audit entry if an OOS override is granted.
///
/// In-sample (`VaultTier::Is`) requests return `Ok(())` immediately without touching the audit log.
/// If `append_audit_entry` fails on disk, this function returns `Err(BlindingError::AuditIoError)` so
/// OOS data can never be read silently.
pub fn validate_tier_access(
    vault_id: &str,
    symbol: Option<&str>,
    requested_tier: VaultTier,
    is_cutoff: &str,
    oos_override: Option<&OosOverride>,
    audit_log_path: &Path,
) -> Result<(), BlindingError> {
    // Fast path: standard IS research requires no override and produces no OOS audit noise.
    if requested_tier == VaultTier::Is {
        return Ok(());
    }

    match oos_override {
        Some(ov) if ov.allow_oos && ov.tier == requested_tier => {
            let trimmed_reason = ov.reason.trim();
            if trimmed_reason.len() < 5 {
                return Err(BlindingError::InvalidOverrideReason);
            }
            let entry = OosAuditEntry {
                timestamp: Utc::now().to_rfc3339(),
                vault_id: vault_id.to_string(),
                symbol: symbol.map(ToString::to_string),
                tier: requested_tier.as_str().to_string(),
                is_cutoff: is_cutoff.to_string(),
                caller: if ov.caller.trim().is_empty() {
                    "unknown".to_string()
                } else {
                    ov.caller.trim().to_string()
                },
                reason: trimmed_reason.to_string(),
                status: "OVERRIDE_GRANTED".to_string(),
            };
            append_audit_entry(audit_log_path, &entry)?;
            Ok(())
        }
        _ => Err(BlindingError::OosBlocked {
            vault_id: vault_id.to_string(),
            tier: requested_tier.as_str().to_string(),
            is_cutoff: is_cutoff.to_string(),
        }),
    }
}

/// Clamp a Polars `LazyFrame` to `col(time_col_ms) <= is_cutoff_ms` unless a valid OOS override is supplied.
///
/// Returns `(clamped_lazy_frame, was_truncated)`, where `was_truncated` is `true` when the caller
/// explicitly requested an `end` timestamp past `is_cutoff_ms` without an OOS override.
#[allow(clippy::too_many_arguments)]
pub fn enforce_is_ceiling_lazy(
    lf: LazyFrame,
    time_col_ms: &str,
    is_cutoff_ms: i64,
    requested_end_ms: Option<i64>,
    oos_override: Option<&OosOverride>,
    audit_log_path: &Path,
    vault_id: &str,
    symbol: Option<&str>,
) -> Result<(LazyFrame, bool), BlindingError> {
    let is_cutoff_str = format_ms_utc_date(is_cutoff_ms);

    // Only bypass the IS timestamp filter if an explicit non-IS override passes full validation + audit logging.
    if let Some(ov) = oos_override {
        if ov.tier != VaultTier::Is {
            validate_tier_access(
                vault_id,
                symbol,
                ov.tier,
                &is_cutoff_str,
                Some(ov),
                audit_log_path,
            )?;
            return Ok((lf, false));
        }
    }

    // Signal to the UI/API caller whether their requested end date was clipped by the IS ceiling.
    let truncated = requested_end_ms
        .map(|end| end > is_cutoff_ms)
        .unwrap_or(false);
    // Push `<= is_cutoff_ms` into the Polars plan before any dynamic resampling can aggregate future bars.
    let filtered = lf.filter(col(time_col_ms).lt_eq(lit(is_cutoff_ms)));
    Ok((filtered, truncated))
}

/// Serialize `entry` as a single JSON line, append it to `audit_log_path`, and `sync_data` to disk.
fn append_audit_entry(audit_log_path: &Path, entry: &OosAuditEntry) -> Result<(), BlindingError> {
    if let Some(parent) = audit_log_path.parent() {
        fs::create_dir_all(parent).map_err(|e| BlindingError::AuditIoError {
            path: audit_log_path.display().to_string(),
            source: e,
        })?;
    }

    let mut line = serde_json::to_string(entry).unwrap_or_else(|_| "{}".to_string());
    line.push('\n');

    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(audit_log_path)
        .map_err(|e| BlindingError::AuditIoError {
            path: audit_log_path.display().to_string(),
            source: e,
        })?;
    // Flush data blocks before returning so crashes cannot erase record of an OOS unseal.
    file.write_all(line.as_bytes())
        .and_then(|_| file.sync_data())
        .map_err(|e| BlindingError::AuditIoError {
            path: audit_log_path.display().to_string(),
            source: e,
        })?;
    Ok(())
}

/// Count the number of non-empty JSONL audit lines recorded in `audit_log_path` (returns `0` if absent).
pub fn count_oos_audit_entries(audit_log_path: &Path) -> usize {
    match fs::read_to_string(audit_log_path) {
        Ok(content) => content
            .lines()
            .filter(|l| !l.trim().is_empty())
            .count(),
        Err(_) => 0,
    }
}
