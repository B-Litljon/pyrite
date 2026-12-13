use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RawPyriteConfig {
    pub bab_root: String,
    #[serde(default)]
    pub vault_root: Option<String>,
    #[serde(default = "default_bind_addr")]
    pub bind_addr: String,
    #[serde(default = "default_db_path")]
    pub db_path: String,
    #[serde(default = "default_oos_audit_log")]
    pub oos_audit_log: String,
    #[serde(default = "default_experiments_dir")]
    pub experiments_dir: String,
    #[serde(default = "default_frontend_dist")]
    pub frontend_dist: String,
    #[serde(default = "default_exports_dir")]
    pub exports_dir: String,
    #[serde(default = "default_canary_timeout_secs")]
    pub canary_timeout_secs: u64,
}

fn default_bind_addr() -> String {
    "127.0.0.1:8788".to_string()
}

fn default_db_path() -> String {
    "state/pyrite.db".to_string()
}

fn default_oos_audit_log() -> String {
    "state/oos_audit.log".to_string()
}

fn default_experiments_dir() -> String {
    "experiments".to_string()
}

fn default_frontend_dist() -> String {
    "frontend/dist".to_string()
}

fn default_exports_dir() -> String {
    "state/exports".to_string()
}

fn default_canary_timeout_secs() -> u64 {
    300
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PyriteConfig {
    pub project_root: PathBuf,
    pub bab_root: PathBuf,
    pub vault_root: PathBuf,
    pub bind_addr: String,
    pub db_path: PathBuf,
    pub oos_audit_log: PathBuf,
    pub experiments_dir: PathBuf,
    pub frontend_dist: PathBuf,
    pub exports_dir: PathBuf,
    pub canary_timeout_secs: u64,
}

impl PyriteConfig {
    pub fn load(config_path: impl AsRef<Path>) -> Result<Self> {
        let config_path = config_path.as_ref();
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

        let bab_root_env = std::env::var("PYRITE_BAB_ROOT").ok().filter(|s| !s.trim().is_empty());
        let vault_root_env = std::env::var("PYRITE_VAULT_ROOT").ok().filter(|s| !s.trim().is_empty());
        let bind_addr_env = std::env::var("PYRITE_BIND_ADDR").ok().filter(|s| !s.trim().is_empty());

        let bab_root = resolve_path(&project_root, bab_root_env.as_deref().unwrap_or(&raw.bab_root));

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
            canary_timeout_secs: raw.canary_timeout_secs.clamp(10, 3600),
        })
    }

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
    if let Some(rest) = trimmed.strip_prefix('[') {
        return rest.starts_with("::1]:");
    }
    let Some((host, _port)) = trimmed.rsplit_once(':') else {
        return false;
    };
    matches!(host, "127.0.0.1" | "localhost")
}
