use chrono::{DateTime, Utc};
use polars::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VaultTier {
    Is,
    Oos1,
    Oos2,
}

impl VaultTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            VaultTier::Is => "is",
            VaultTier::Oos1 => "oos_1",
            VaultTier::Oos2 => "oos_2",
        }
    }

    pub fn filename(&self) -> &'static str {
        match self {
            VaultTier::Is => "is_data.parquet",
            VaultTier::Oos1 => "oos_1.parquet",
            VaultTier::Oos2 => "oos_2.parquet",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OosOverride {
    pub allow_oos: bool,
    pub tier: VaultTier,
    pub reason: String,
    pub caller: String,
}

#[derive(Debug, Error)]
pub enum BlindingError {
    #[error("OOS access blocked for vault '{vault_id}' tier '{tier}' (IS ceiling: {is_cutoff}). Explicit override with reason required.")]
    OosBlocked {
        vault_id: String,
        tier: String,
        is_cutoff: String,
    },

    #[error("Invalid OOS override reason: must be at least 5 non-whitespace characters")]
    InvalidOverrideReason,

    #[error("Failed to write OOS audit log at {path}: {source}")]
    AuditIoError {
        path: String,
        #[source]
        source: std::io::Error,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OosAuditEntry {
    pub timestamp: String,
    pub vault_id: String,
    pub symbol: Option<String>,
    pub tier: String,
    pub is_cutoff: String,
    pub caller: String,
    pub reason: String,
    pub status: String,
}

pub fn format_ms_utc_date(ms: i64) -> String {
    DateTime::<Utc>::from_timestamp_millis(ms)
        .map(|dt| dt.format("%Y-%m-%d").to_string())
        .unwrap_or_else(|| "1970-01-01".to_string())
}

pub fn validate_tier_access(
    vault_id: &str,
    symbol: Option<&str>,
    requested_tier: VaultTier,
    is_cutoff: &str,
    oos_override: Option<&OosOverride>,
    audit_log_path: &Path,
) -> Result<(), BlindingError> {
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

    let truncated = requested_end_ms
        .map(|end| end > is_cutoff_ms)
        .unwrap_or(false);
    let filtered = lf.filter(col(time_col_ms).lt_eq(lit(is_cutoff_ms)));
    Ok((filtered, truncated))
}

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
    file.write_all(line.as_bytes())
        .and_then(|_| file.sync_data())
        .map_err(|e| BlindingError::AuditIoError {
            path: audit_log_path.display().to_string(),
            source: e,
        })?;
    Ok(())
}

pub fn count_oos_audit_entries(audit_log_path: &Path) -> usize {
    match fs::read_to_string(audit_log_path) {
        Ok(content) => content
            .lines()
            .filter(|l| !l.trim().is_empty())
            .count(),
        Err(_) => 0,
    }
}
