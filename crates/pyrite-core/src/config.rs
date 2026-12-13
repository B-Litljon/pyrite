//! Runtime configuration loading, path normalization, and loopback bind validation for Pyrite.
//!
//! # Plain-English Role
//! Every binary in the Pyrite workspace (HTTP server, CLI runner, MCP bridge, and integration tests)
//! needs a single, consistent view of where market data vaults live, where SQLite state and OOS audit
//! logs are written, and which network socket the local workbench binds to. This module reads
//! `pyrite.toml`, applies environment variable overrides, and guarantees safe local defaults.
//!
//! # Exact Mechanism
//! 1. `RawPyriteConfig` deserializes the raw TOML schema, filling omitted optional keys via Serde
//!    field-default helpers.
//! 2. `PyriteConfig::load` resolves `config_path` to an absolute path, treats its parent directory as
//!    `project_root`, and expands `~/` or relative paths against `project_root`.
//! 3. Environment variables (`PYRITE_BAB_ROOT`, `PYRITE_VAULT_ROOT`, `PYRITE_BIND_ADDR`) take highest
//!    precedence when non-empty. If no vault root is configured, Pyrite probes the canonical sealed
//!    vault path `/mnt/storage/mystuf/oos_vault/build-A-bot` before falling back to `bab_root`.
//! 4. `is_loopback_bind_addr` rejects wildcard bindings (such as `0.0.0.0`) so local research servers
//!    are never accidentally exposed on open host ports.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Unresolved TOML representation of `pyrite.toml` prior to environment overrides and path expansion.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RawPyriteConfig {
    /// Path to the `build-A-bot` repository root (relative to `pyrite.toml`, `~/...`, or absolute).
    pub bab_root: String,
    /// Optional path to the sealed OOS vault directory containing `vault_manifest.json` subdirectories.
    #[serde(default)]
    pub vault_root: Option<String>,
    /// Socket address (`host:port`) for the Pyrite HTTP server; defaults to `127.0.0.1:8788`.
    #[serde(default = "default_bind_addr")]
    pub bind_addr: String,
    /// Relative or absolute path to Pyrite's SQLite state database (`state/pyrite.db`).
    #[serde(default = "default_db_path")]
    pub db_path: String,
    /// Relative or absolute path to the append-only JSONL OOS override audit log (`state/oos_audit.log`).
    #[serde(default = "default_oos_audit_log")]
    pub oos_audit_log: String,
    /// Directory scanned for standardized JSON experiment artifacts (`experiments`).
    #[serde(default = "default_experiments_dir")]
    pub experiments_dir: String,
    /// Directory containing compiled React frontend static assets (`frontend/dist`).
    #[serde(default = "default_frontend_dist")]
    pub frontend_dist: String,
    /// Directory where IS-clamped feature Parquet exports and SHA-256 manifests are written (`state/exports`).
    #[serde(default = "default_exports_dir")]
    pub exports_dir: String,
    /// Subprocess wall-clock timeout in seconds for external Truncated-Prefix Canary runner executions.
    #[serde(default = "default_canary_timeout_secs")]
    pub canary_timeout_secs: u64,
}

/// Default loopback bind address (`127.0.0.1:8788`) when omitted from `pyrite.toml`.
fn default_bind_addr() -> String {
    "127.0.0.1:8788".to_string()
}

/// Default relative SQLite state database path (`state/pyrite.db`).
fn default_db_path() -> String {
    "state/pyrite.db".to_string()
}

/// Default relative path for the append-only OOS override audit log (`state/oos_audit.log`).
fn default_oos_audit_log() -> String {
    "state/oos_audit.log".to_string()
}

/// Default relative directory for saved JSON experiment artifacts (`experiments`).
fn default_experiments_dir() -> String {
    "experiments".to_string()
}

/// Default relative directory for the built Vite/React frontend bundle (`frontend/dist`).
fn default_frontend_dist() -> String {
    "frontend/dist".to_string()
}

/// Default relative staging directory for IS-blinded Parquet feature exports (`state/exports`).
fn default_exports_dir() -> String {
    "state/exports".to_string()
}

/// Default external canary runner execution timeout (300 seconds / 5 minutes).
fn default_canary_timeout_secs() -> u64 {
    300
}

/// Fully resolved, canonicalized runtime configuration consumed by `VaultEngine` and server handlers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PyriteConfig {
    /// Directory containing `pyrite.toml`, used as the base anchor for all relative config paths.
    pub project_root: PathBuf,
    /// Resolved path to the `build-A-bot` repository (for legacy Parquet artifacts and intraday raw data).
    pub bab_root: PathBuf,
    /// Resolved root directory scanned for sealed multi-tier vaults and `trial_ledger.sqlite3`.
    pub vault_root: PathBuf,
    /// Effective `host:port` bind address after applying `PYRITE_BIND_ADDR` if set.
    pub bind_addr: String,
    /// Resolved path to Pyrite's SQLite state and unified trial ledger database.
    pub db_path: PathBuf,
    /// Resolved path to the append-only OOS tier override JSONL audit log.
    pub oos_audit_log: PathBuf,
    /// Resolved directory containing standardized `.json` experiment run artifacts.
    pub experiments_dir: PathBuf,
    /// Resolved directory containing the production frontend assets served by the web workbench.
    pub frontend_dist: PathBuf,
    /// Resolved output directory for IS-clamped feature Parquet exports and SHA-256 manifests.
    pub exports_dir: PathBuf,
    /// Clamped subprocess timeout (`10..=3600` seconds) for external ML canary runner probes.
    pub canary_timeout_secs: u64,
}

impl PyriteConfig {
    /// Load and resolve a `PyriteConfig` from a TOML file on disk, applying `PYRITE_*` env overrides.
    pub fn load(config_path: impl AsRef<Path>) -> Result<Self> {
        let config_path = config_path.as_ref();
        // Anchor relative config file paths against the process current working directory first
        // so `parent()` reliably yields the project root directory.
        let abs_config = if config_path.is_absolute() {
            config_path.to_path_buf()
        } else {
            std::env::current_dir()?.join(config_path)
        };
        let project_root = abs_config
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));

        let raw_text = std::fs::read_to_string(&abs_config)
            .with_context(|| format!("Failed to read config file {}", abs_config.display()))?;
        let raw: RawPyriteConfig = toml::from_str(&raw_text)
            .with_context(|| format!("Failed to parse TOML config {}", abs_config.display()))?;

        // Ignore empty or whitespace-only environment variables so blank exports do not clobber TOML.
        let bab_root_env = std::env::var("PYRITE_BAB_ROOT").ok().filter(|s| !s.trim().is_empty());
        let vault_root_env = std::env::var("PYRITE_VAULT_ROOT").ok().filter(|s| !s.trim().is_empty());
        let bind_addr_env = std::env::var("PYRITE_BIND_ADDR").ok().filter(|s| !s.trim().is_empty());

        let bab_root = resolve_path(&project_root, bab_root_env.as_deref().unwrap_or(&raw.bab_root));

        // Precedence for `vault_root`:
        // 1. `PYRITE_VAULT_ROOT` env var
        // 2. Explicit `vault_root` in `pyrite.toml`
        // 3. Host's sealed OOS vault mount (`/mnt/storage/mystuf/oos_vault/build-A-bot`) if present
        // 4. `bab_root` as a portable fallback
        let vault_root = if let Some(v) = vault_root_env {
            resolve_path(&project_root, &v)
        } else if let Some(v) = raw.vault_root.as_deref().filter(|s| !s.trim().is_empty()) {
            resolve_path(&project_root, v)
        } else {
            let default_oos = PathBuf::from("/mnt/storage/mystuf/oos_vault/build-A-bot");
            if default_oos.exists() {
                default_oos
            } else {
                bab_root.clone()
            }
        };

        Ok(Self {
            project_root: project_root.clone(),
            bab_root,
            vault_root,
            bind_addr: bind_addr_env.unwrap_or(raw.bind_addr),
            db_path: resolve_path(&project_root, &raw.db_path),
            oos_audit_log: resolve_path(&project_root, &raw.oos_audit_log),
            experiments_dir: resolve_path(&project_root, &raw.experiments_dir),
            frontend_dist: resolve_path(&project_root, &raw.frontend_dist),
            exports_dir: resolve_path(&project_root, &raw.exports_dir),
            // Guard against zero-second instant kills or unbounded multi-hour runaway processes.
            canary_timeout_secs: raw.canary_timeout_secs.clamp(10, 3600),
        })
    }

    /// Construct an isolated, deterministic `PyriteConfig` rooted in temporary test directories.
    pub fn for_testing(
        project_root: PathBuf,
        bab_root: PathBuf,
        vault_root: PathBuf,
    ) -> Self {
        Self {
            db_path: project_root.join("state/pyrite.db"),
            oos_audit_log: project_root.join("state/oos_audit.log"),
            experiments_dir: project_root.join("experiments"),
            frontend_dist: project_root.join("frontend/dist"),
            exports_dir: project_root.join("state/exports"),
            canary_timeout_secs: 60,
            bind_addr: "127.0.0.1:8788".to_string(),
            project_root,
            bab_root,
            vault_root,
        }
    }
}

/// Expand a leading `~/` against `HOME` (if set) and join relative paths onto `base`.
fn resolve_path(base: &Path, value: &str) -> PathBuf {
    let expanded = if let Some(rest) = value.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            PathBuf::from(home).join(rest)
        } else {
            PathBuf::from(value)
        }
    } else {
        PathBuf::from(value)
    };
    if expanded.is_absolute() {
        expanded
    } else {
        base.join(expanded)
    }
}

/// Returns `true` only when `bind_addr` targets a strict loopback host (`127.0.0.1`, `[::1]`, or `localhost`).
pub fn is_loopback_bind_addr(addr: &str) -> bool {
    let trimmed = addr.trim();
    // IPv6 socket addresses wrap the host in brackets, e.g. `[::1]:8788`.
    if let Some(rest) = trimmed.strip_prefix('[') {
        return rest.starts_with("::1]:");
    }
    // Reject bare hostnames without an explicit `:port` suffix as well as wildcard binds (`0.0.0.0`).
    let Some((host, _port)) = trimmed.rsplit_once(':') else {
        return false;
    };
    matches!(host, "127.0.0.1" | "localhost")
}
