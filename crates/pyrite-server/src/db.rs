//! SQLite persistence, external-runner workspace sandbox, legacy `build-A-bot` DSR import, and
//! atomic hypothesis budget enforcement.
//!
//! In plain English, `PyriteDb` is Pyrite's single embedded SQLite ledger (running in `WAL` journal
//! mode with `foreign_keys = ON` behind a thread-safe `Arc<Mutex<Connection>>`). It persists user
//! chart drawings, workspace UI layouts, custom JSON-DSL strategies, strategy run summaries, full
//! experiment autopsies, pre-registered research hypotheses, external CLI runner specs, 2-probe
//! Canary audit logs, and the unified Deflated Sharpe Ratio (`DSR`) trial ledger.
//!
//! # Security & Statistical Guarantees
//!
//! - **Runner path sandbox preserving `.venv/bin/python` `argv[0]` symlinks:**
//!   `validate_and_normalize_runner_spec` restricts `runner_id` to `[a-zA-Z0-9_-]{1,64}`, rejects
//!   shells/network/destructive binaries (`BANNED_RUNNER_BINARIES`) and inline code-evaluation flags
//!   (`BANNED_INLINE_EVAL_FLAGS`), and canonicalizes `working_dir`, executables, and script arguments
//!   against allowed workspace roots (`project_root`, its parent directory when at least 3 path
//!   components deep, and the OS temp directory). Crucially, after validating the canonical target,
//!   it persists the **non-dereferenced** `candidate_exe` path so Python virtualenvs (`.venv/bin/python`
//!   symlinking to `/usr/bin/python3.x`) preserve their `argv[0]` symlink path and load `.venv`
//!   packages—while forcing any `/usr/bin` or `/usr/local/bin` interpreter to execute a verified
//!   script file residing inside the workspace.
//! - **Legacy `build-A-bot` baseline selection DSR import (`import_legacy_bab_trials`):** At server
//!   startup, opens `<vault_root>/trial_ledger.sqlite3` read-only (when present) and idempotently
//!   imports deduplicated historical `baseline_selection` trials (such as the 71 prior `build-A-bot`
//!   selection trials) into `dsr_trials` via `INSERT OR IGNORE`. Carrying forward prior trial history
//!   prevents switching workbenches from artificially resetting the multiple-testing denominator `N`.
//! - **Atomic pre-execution hypothesis trial reservation (`reserve_hypothesis_trial`):** Executes a
//!   single conditional SQL `UPDATE` (`WHERE hypothesis_id = ?2 AND status = 'OPEN' AND trials_used < trial_budget`)
//!   inside a transaction *before* running any strategy or spawning an external runner, automatically
//!   transitioning `status` to `'EXHAUSTED'` on the final slot. This eliminates concurrent TOCTOU
//!   budget races and prevents free retry p-hacking via intentional crashes or timeouts.

use anyhow::{anyhow, Context, Result};
use chrono::Utc;
use pyrite_core::falsification::canary::{CanaryAuditReport, ExternalRunnerSpec};
use pyrite_core::falsification::dsl::DslStrategySpec;
use pyrite_core::falsification::runner::FalsificationRunResult;
use rusqlite::{params, Connection, OpenFlags, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// Persisted pre-registered research hypothesis with a hard trial budget (`1..=100`).
///
/// Tracks `trials_used` and lifecycle `status` (`OPEN`, `EXHAUSTED`, `FALSIFIED`, or `ARCHIVED`)
/// so iterative candidate testing cannot silently p-hack a vault without exhausting a declared budget.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HypothesisRecord {
    pub hypothesis_id: String,
    pub title: String,
    pub thesis: String,
    pub vault_id: String,
    pub symbol: String,
    pub timeframe: String,
    pub target_metric: String,
    pub trial_budget: i64,
    pub trials_used: i64,
    pub status: String, // OPEN | EXHAUSTED | FALSIFIED | ARCHIVED
    pub created_at: String,
    pub updated_at: String,
}

/// Request payload for opening (pre-registering) a new research hypothesis in SQLite.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenHypothesisRequest {
    #[serde(default)]
    pub hypothesis_id: Option<String>,
    pub title: String,
    pub thesis: String,
    pub vault_id: String,
    pub symbol: String,
    #[serde(default = "default_hyp_tf")]
    pub timeframe: String,
    #[serde(default = "default_hyp_target")]
    pub target_metric: String,
    #[serde(default = "default_hyp_budget")]
    pub trial_budget: i64,
}

/// Serde default hypothesis timeframe (`"1d"`).
fn default_hyp_tf() -> String {
    "1d".to_string()
}
/// Serde default target metric (`"next_bar_return_sign"`).
fn default_hyp_target() -> String {
    "next_bar_return_sign".to_string()
}
/// Serde default hypothesis trial cap (`20` trials).
fn default_hyp_budget() -> i64 {
    20
}

/// Stored SQLite wrapper around a validated `ExternalRunnerSpec` plus creation/update timestamps.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExternalRunnerRecord {
    pub spec: ExternalRunnerSpec,
    pub created_at: String,
    pub updated_at: String,
}

/// Typed domain error returned when pre-reserving or recording a trial against a hypothesis fails.
///
/// Allows HTTP handlers to map `BudgetError::Exhausted` to `409 Conflict` while returning
/// `400 Bad Request` for `BudgetError::Unknown`.
#[derive(Debug, thiserror::Error)]
pub enum BudgetError {
    /// Hypothesis exists in SQLite but is either non-`OPEN` or has already used all `trial_budget` slots.
    #[error("Hypothesis '{id}' trial budget exhausted ({used}/{budget}, status={status}) — open a new thesis instead of p-hacking.")]
    Exhausted {
        id: String,
        used: i64,
        budget: i64,
        status: String,
    },
    /// Referenced `hypothesis_id` does not exist in the `hypotheses` table.
    #[error("Unknown hypothesis_id '{0}'")]
    Unknown(String),
}

/// Downcast an `anyhow::Error` to check whether a run was rejected due to an exhausted/closed
/// hypothesis budget (`HTTP 409 Conflict`).
pub fn is_budget_exhausted_error(err: &anyhow::Error) -> bool {
    matches!(err.downcast_ref::<BudgetError>(), Some(BudgetError::Exhausted { .. }))
}

/// Disallowed direct runner executable basenames (command shells, raw socket/HTTP utilities, and
/// destructive filesystem tools) checked against both the symlink basename and canonical binary name.
const BANNED_RUNNER_BINARIES: &[&str] = &[
    "sh", "bash", "zsh", "dash", "ksh", "csh", "tcsh", "fish", "cmd", "powershell", "pwsh", "nc",
    "ncat", "socat", "curl", "wget", "rm", "dd", "mkfs",
];

/// Disallowed interpreter flags in `fixed_args` that would execute arbitrary inline code strings or
/// arbitrary installed modules without pointing at a canonicalized script file inside the workspace.
const BANNED_INLINE_EVAL_FLAGS: &[&str] = &["-c", "-e", "--eval", "-m"];

/// Validate `runner_id` (`^[a-zA-Z0-9_-]{1,64}$`), reject naked shells and inline eval flags,
/// and enforce canonical path boundaries before persisting an external runner (B1, W6).
pub fn validate_and_normalize_runner_spec(
    mut spec: ExternalRunnerSpec,
    project_root: &Path,
) -> Result<ExternalRunnerSpec> {
    let rid = spec.runner_id.trim().to_string();
    if rid.is_empty()
        || rid.len() > 64
        || !rid
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return Err(anyhow!(
            "Invalid runner_id '{}' — must be 1..=64 ASCII chars matching [a-zA-Z0-9_-]",
            spec.runner_id
        ));
    }
    spec.runner_id = rid;

    // Assemble canonical workspace boundary roots: `project_root`, its immediate parent workspace
    // (only if deep enough not to be `/` or `/home`), and the OS temp directory (used by integration tests).
    let mut allowed_roots: Vec<PathBuf> = Vec::new();
    if let Ok(cp) = std::fs::canonicalize(project_root) {
        if let Some(parent) = cp.parent() {
            if parent.components().count() >= 3 {
                allowed_roots.push(parent.to_path_buf());
            }
        }
        allowed_roots.push(cp);
    }
    if let Ok(ct) = std::fs::canonicalize(std::env::temp_dir()) {
        allowed_roots.push(ct);
    }

    let is_under_allowed_workspace = |p: &Path| -> bool {
        allowed_roots.iter().any(|root| p.starts_with(root))
    };

    // Validate working_dir if provided (or required for relative executable)
    let exe_trimmed = spec.executable.trim().to_string();
    if exe_trimmed.is_empty() {
        return Err(anyhow!("executable cannot be empty"));
    }
    let exe_path = PathBuf::from(&exe_trimmed);
    let wd_trimmed = spec.working_dir.trim().to_string();
    let resolved_wd: Option<PathBuf> = if wd_trimmed.is_empty() {
        if !exe_path.is_absolute() {
            return Err(anyhow!(
                "working_dir is required when executable '{}' is relative",
                exe_trimmed
            ));
        }
        None
    } else {
        let canon_wd = std::fs::canonicalize(&wd_trimmed)
            .with_context(|| format!("working_dir '{}' does not exist", wd_trimmed))?;
        if !canon_wd.is_dir() {
            return Err(anyhow!("working_dir '{}' is not a directory", wd_trimmed));
        }
        if !is_under_allowed_workspace(&canon_wd) {
            return Err(anyhow!(
                "working_dir '{}' escapes allowed workspace roots",
                canon_wd.display()
            ));
        }
        spec.working_dir = canon_wd.display().to_string();
        Some(canon_wd)
    };

    // Keep non-dereferenced executable path (preserves Python .venv/bin/python argv[0] discovery)
    // while also resolving `canon_exe` so symlink escapes and disguised shell symlinks are caught.
    let candidate_exe = if exe_path.is_absolute() {
        exe_path
    } else {
        resolved_wd.as_ref().unwrap().join(exe_path)
    };
    let meta = std::fs::metadata(&candidate_exe)
        .with_context(|| format!("executable '{}' not found", candidate_exe.display()))?;
    if !meta.is_file() {
        return Err(anyhow!(
            "executable '{}' is not a regular file",
            candidate_exe.display()
        ));
    }
    let canon_exe = std::fs::canonicalize(&candidate_exe)?;

    // Reject banned binaries on BOTH the user-supplied path (`candidate_exe`) and the dereferenced
    // target (`canon_exe`) so renaming a symlink to `bash` inside the workspace cannot bypass the blocklist.
    for p in [&candidate_exe, &canon_exe] {
        if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
            let lower = name.to_ascii_lowercase();
            if BANNED_RUNNER_BINARIES.contains(&lower.as_str()) {
                return Err(anyhow!(
                    "Executable '{}' is disallowed as a direct runner binary",
                    name
                ));
            }
        }
    }

    for arg in &spec.fixed_args {
        let trimmed_arg = arg.trim();
        if BANNED_INLINE_EVAL_FLAGS.contains(&trimmed_arg) {
            return Err(anyhow!(
                "Inline evaluation flag '{}' is disallowed in fixed_args; pass a workspace script file instead",
                trimmed_arg
            ));
        }
    }

    let exe_in_workspace = is_under_allowed_workspace(&canon_exe);
    let exe_in_sys_bin = canon_exe.starts_with("/usr/bin") || canon_exe.starts_with("/usr/local/bin");

    if !exe_in_workspace {
        if exe_in_sys_bin {
            // System interpreter (e.g. /usr/bin/python3.12 via .venv symlink) MUST invoke a script inside workspace!
            let first_script = spec
                .fixed_args
                .iter()
                .find(|a| !a.starts_with('-'))
                .ok_or_else(|| {
                    anyhow!(
                        "System interpreter '{}' requires a script file path inside the workspace in fixed_args",
                        canon_exe.display()
                    )
                })?;
            let script_candidate = {
                let sp = PathBuf::from(first_script);
                if sp.is_absolute() {
                    sp
                } else if let Some(ref wd) = resolved_wd {
                    wd.join(sp)
                } else {
                    project_root.join(sp)
                }
            };
            let canon_script = std::fs::canonicalize(&script_candidate).with_context(|| {
                format!(
                    "Runner script '{}' does not exist",
                    script_candidate.display()
                )
            })?;
            if !canon_script.is_file() || !is_under_allowed_workspace(&canon_script) {
                return Err(anyhow!(
                    "Runner script '{}' must reside inside allowed workspace roots",
                    canon_script.display()
                ));
            }
        } else {
            return Err(anyhow!(
                "Executable '{}' resides outside allowed workspace roots",
                canon_exe.display()
            ));
        }
    }

    // Store `candidate_exe` (not `canon_exe`) so `.venv/bin/python` keeps its virtualenv `argv[0]`.
    spec.executable = candidate_exe.display().to_string();
    Ok(spec)
}

/// User- or LLM-authored JSON-DSL strategy persisted in `custom_strategies`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CustomStrategyRecord {
    pub id: String,
    pub name: String,
    pub description: String,
    pub spec: DslStrategySpec,
    pub created_at: String,
    pub updated_at: String,
}

/// Full deserialized falsification/external-model autopsy stored in `experiment_results`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredExperimentRecord {
    pub run_id: String,
    pub source: String,
    pub created_at: String,
    pub result: FalsificationRunResult,
}

/// Time-and-price coordinate anchor `(unix_epoch_secs, price)` for a chart drawing vertex.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DrawingPoint {
    pub time: i64,
    pub price: f64,
}

/// Chart annotation or geometric drawing (trendline, horizontal level, pinned note) scoped to a
/// `(vault_id, symbol, timeframe)` chart view in SQLite `drawings`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DrawingRecord {
    pub id: String,
    pub vault_id: String,
    pub symbol: String,
    pub timeframe: String,
    pub tool_type: String,
    pub points: Vec<DrawingPoint>,
    #[serde(default)]
    pub style: Value,
    #[serde(default)]
    pub created_at: String,
    #[serde(default)]
    pub updated_at: String,
}

/// Compact leaderboard/history row from `strategy_runs` used to populate the GUI Recent Runs list.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrategyRunSummary {
    pub run_id: String,
    pub vault_id: String,
    pub symbol: String,
    pub timeframe: String,
    pub strategy_id: String,
    pub verdict: String,
    pub sharpe_ann: f64,
    pub dsr: f64,
    pub pbo: f64,
    pub max_drawdown: f64,
    pub params_json: String,
    pub created_at: String,
}

/// Thread-safe handle to Pyrite's embedded SQLite database (`Arc<Mutex<rusqlite::Connection>>`).
///
/// Cheaply `Clone`-able across Axum request handlers, `spawn_blocking` tasks, and MCP dispatches.
#[derive(Clone)]
pub struct PyriteDb {
    path: PathBuf,
    conn: Arc<Mutex<Connection>>,
}

impl PyriteDb {
    /// Open (or create) the SQLite database file at `path`, enable `WAL` journaling and foreign keys,
    /// and idempotently initialize all 9 Pyrite schema tables and their lookup indices.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("Creating DB dir {}", parent.display()))?;
        }
        let conn = Connection::open(&path)
            .with_context(|| format!("Opening SQLite database {}", path.display()))?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA foreign_keys = ON;
             CREATE TABLE IF NOT EXISTS drawings (
                 id TEXT PRIMARY KEY,
                 vault_id TEXT NOT NULL,
                 symbol TEXT NOT NULL,
                 timeframe TEXT NOT NULL,
                 tool_type TEXT NOT NULL,
                 points_json TEXT NOT NULL,
                 style_json TEXT NOT NULL,
                 created_at TEXT NOT NULL,
                 updated_at TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_drawings_scope
                 ON drawings(vault_id, symbol, timeframe);

             CREATE TABLE IF NOT EXISTS layouts (
                 layout_key TEXT PRIMARY KEY,
                 state_json TEXT NOT NULL,
                 updated_at TEXT NOT NULL
             );

             CREATE TABLE IF NOT EXISTS strategy_runs (
                 run_id TEXT PRIMARY KEY,
                 vault_id TEXT NOT NULL,
                 symbol TEXT NOT NULL,
                 timeframe TEXT NOT NULL,
                 strategy_id TEXT NOT NULL,
                 params_json TEXT NOT NULL,
                 verdict TEXT NOT NULL,
                 sharpe_ann REAL NOT NULL,
                 dsr REAL NOT NULL,
                 pbo REAL NOT NULL,
                 max_drawdown REAL NOT NULL,
                 summary_json TEXT NOT NULL,
                 created_at TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_runs_vault_created
                 ON strategy_runs(vault_id, created_at DESC);

             CREATE TABLE IF NOT EXISTS custom_strategies (
                 id TEXT PRIMARY KEY,
                 name TEXT NOT NULL,
                 description TEXT NOT NULL,
                 spec_json TEXT NOT NULL,
                 created_at TEXT NOT NULL,
                 updated_at TEXT NOT NULL
             );

             CREATE TABLE IF NOT EXISTS experiment_results (
                 run_id TEXT PRIMARY KEY,
                 vault_id TEXT NOT NULL,
                 symbol TEXT NOT NULL,
                 timeframe TEXT NOT NULL,
                 title TEXT NOT NULL,
                 source TEXT NOT NULL,
                 result_json TEXT NOT NULL,
                 created_at TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_exp_results_created
                 ON experiment_results(created_at DESC);

             CREATE TABLE IF NOT EXISTS hypotheses (
                 hypothesis_id TEXT PRIMARY KEY,
                 title TEXT NOT NULL,
                 thesis TEXT NOT NULL,
                 vault_id TEXT NOT NULL,
                 symbol TEXT NOT NULL,
                 timeframe TEXT NOT NULL,
                 target_metric TEXT NOT NULL,
                 trial_budget INTEGER NOT NULL DEFAULT 20 CHECK (trial_budget BETWEEN 1 AND 100),
                 trials_used INTEGER NOT NULL DEFAULT 0,
                 status TEXT NOT NULL DEFAULT 'OPEN'
                     CHECK (status IN ('OPEN', 'EXHAUSTED', 'FALSIFIED', 'ARCHIVED')),
                 created_at TEXT NOT NULL,
                 updated_at TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_hypotheses_vault
                 ON hypotheses(vault_id, updated_at DESC);

             CREATE TABLE IF NOT EXISTS dsr_trials (
                 trial_id INTEGER PRIMARY KEY AUTOINCREMENT,
                 run_id TEXT NOT NULL UNIQUE,
                 hypothesis_id TEXT REFERENCES hypotheses(hypothesis_id),
                 vault_id TEXT NOT NULL,
                 symbol TEXT NOT NULL,
                 strategy_id TEXT NOT NULL,
                 source TEXT NOT NULL,
                 trial_kind TEXT NOT NULL DEFAULT 'baseline_selection'
                     CHECK (trial_kind IN ('baseline_selection', 'friction_torture', 'perturbation_audit')),
                 counts_toward_n INTEGER NOT NULL DEFAULT 1 CHECK (counts_toward_n IN (0, 1)),
                 sr_per_obs REAL NOT NULL,
                 sr_annualized REAL NOT NULL,
                 n_obs INTEGER NOT NULL,
                 skew REAL NOT NULL,
                 kurt REAL NOT NULL,
                 max_drawdown REAL NOT NULL,
                 verdict TEXT NOT NULL,
                 recorded_at TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_dsr_trials_vault
                 ON dsr_trials(vault_id, counts_toward_n);
             CREATE INDEX IF NOT EXISTS idx_dsr_trials_hyp
                 ON dsr_trials(hypothesis_id, counts_toward_n);

             CREATE TABLE IF NOT EXISTS external_runners (
                 runner_id TEXT PRIMARY KEY,
                 name TEXT NOT NULL,
                 executable TEXT NOT NULL,
                 fixed_args_json TEXT NOT NULL,
                 working_dir TEXT NOT NULL,
                 default_seed INTEGER NOT NULL DEFAULT 42,
                 timeout_secs INTEGER NOT NULL DEFAULT 300,
                 created_at TEXT NOT NULL,
                 updated_at TEXT NOT NULL
             );

             CREATE TABLE IF NOT EXISTS canary_audits (
                 audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                 run_id TEXT NOT NULL,
                 runner_id TEXT NOT NULL,
                 status TEXT NOT NULL,
                 probe_1_cutoff TEXT NOT NULL,
                 probe_1_max_diff REAL NOT NULL,
                 probe_2_cutoff TEXT NOT NULL,
                 probe_2_max_diff REAL NOT NULL,
                 tolerance REAL NOT NULL,
                 passed INTEGER NOT NULL CHECK (passed IN (0, 1)),
                 elapsed_ms INTEGER NOT NULL,
                 detail TEXT NOT NULL,
                 recorded_at TEXT NOT NULL
             );",
        )?;

        Ok(Self {
            path,
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    /// Filesystem path of the underlying SQLite database file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Load all persisted chart drawings for `(vault_id, symbol, timeframe)` ordered oldest-first.
    pub fn list_drawings(
        &self,
        vault_id: &str,
        symbol: &str,
        timeframe: &str,
    ) -> Result<Vec<DrawingRecord>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT id, vault_id, symbol, timeframe, tool_type, points_json, style_json, created_at, updated_at \
             FROM drawings \
             WHERE vault_id = ?1 AND symbol = ?2 AND timeframe = ?3 \
             ORDER BY created_at ASC",
        )?;
        let rows = stmt.query_map(params![vault_id, symbol, timeframe], |r| {
            let points_raw: String = r.get(5)?;
            let style_raw: String = r.get(6)?;
            let points: Vec<DrawingPoint> =
                serde_json::from_str(&points_raw).unwrap_or_default();
            let style: Value = serde_json::from_str(&style_raw).unwrap_or(Value::Null);
            Ok(DrawingRecord {
                id: r.get(0)?,
                vault_id: r.get(1)?,
                symbol: r.get(2)?,
                timeframe: r.get(3)?,
                tool_type: r.get(4)?,
                points,
                style,
                created_at: r.get(7)?,
                updated_at: r.get(8)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Insert a new chart drawing or update `tool_type`, `points`, `style`, and `updated_at` on ID conflict.
    pub fn upsert_drawing(&self, mut drawing: DrawingRecord) -> Result<DrawingRecord> {
        let now = Utc::now().to_rfc3339();
        if drawing.created_at.is_empty() {
            drawing.created_at = now.clone();
        }
        drawing.updated_at = now;
        let points_json = serde_json::to_string(&drawing.points)?;
        let style_json = serde_json::to_string(&drawing.style)?;

        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO drawings (id, vault_id, symbol, timeframe, tool_type, points_json, style_json, created_at, updated_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9) \
             ON CONFLICT(id) DO UPDATE SET \
               tool_type = excluded.tool_type, \
               points_json = excluded.points_json, \
               style_json = excluded.style_json, \
               updated_at = excluded.updated_at",
            params![
                drawing.id,
                drawing.vault_id,
                drawing.symbol,
                drawing.timeframe,
                drawing.tool_type,
                points_json,
                style_json,
                drawing.created_at,
                drawing.updated_at
            ],
        )?;
        Ok(drawing)
    }

    /// Delete a single chart drawing by `id`, returning `true` if a row existed.
    pub fn delete_drawing(&self, id: &str) -> Result<bool> {
        let conn = self.conn.lock().unwrap();
        let n = conn.execute("DELETE FROM drawings WHERE id = ?1", params![id])?;
        Ok(n > 0)
    }

    /// Delete every chart drawing scoped to `(vault_id, symbol, timeframe)`, returning the deleted count.
    pub fn clear_drawings(&self, vault_id: &str, symbol: &str, timeframe: &str) -> Result<usize> {
        let conn = self.conn.lock().unwrap();
        let n = conn.execute(
            "DELETE FROM drawings WHERE vault_id = ?1 AND symbol = ?2 AND timeframe = ?3",
            params![vault_id, symbol, timeframe],
        )?;
        Ok(n)
    }

    /// Retrieve a saved UI workspace layout JSON blob by `layout_key` (e.g., `"default"`).
    pub fn get_layout(&self, layout_key: &str) -> Result<Option<Value>> {
        let conn = self.conn.lock().unwrap();
        let raw: Option<String> = conn
            .query_row(
                "SELECT state_json FROM layouts WHERE layout_key = ?1",
                params![layout_key],
                |r| r.get(0),
            )
            .optional()?;
        match raw {
            Some(s) => Ok(Some(serde_json::from_str(&s)?)),
            None => Ok(None),
        }
    }

    /// Upsert a UI workspace layout JSON payload under `layout_key`.
    pub fn save_layout(&self, layout_key: &str, state: &Value) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let raw = serde_json::to_string(state)?;
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO layouts (layout_key, state_json, updated_at) VALUES (?1, ?2, ?3) \
             ON CONFLICT(layout_key) DO UPDATE SET state_json = excluded.state_json, updated_at = excluded.updated_at",
            params![layout_key, raw, now],
        )?;
        Ok(())
    }

    /// Record a compact falsification run summary row in `strategy_runs` for fast Recent Runs queries.
    #[allow(clippy::too_many_arguments)]
    pub fn record_strategy_run(
        &self,
        run_id: &str,
        vault_id: &str,
        symbol: &str,
        timeframe: &str,
        strategy_id: &str,
        params_val: &Value,
        verdict: &str,
        sharpe_ann: f64,
        dsr: f64,
        pbo: f64,
        max_drawdown: f64,
        summary_val: &Value,
    ) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let params_json = serde_json::to_string(params_val)?;
        let summary_json = serde_json::to_string(summary_val)?;
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT OR REPLACE INTO strategy_runs \
             (run_id, vault_id, symbol, timeframe, strategy_id, params_json, verdict, sharpe_ann, dsr, pbo, max_drawdown, summary_json, created_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
            params![
                run_id,
                vault_id,
                symbol,
                timeframe,
                strategy_id,
                params_json,
                verdict,
                sharpe_ann,
                dsr,
                pbo,
                max_drawdown,
                summary_json,
                now
            ],
        )?;
        Ok(())
    }

    /// List the most recent `limit` strategy run summaries, optionally filtered to a single `vault_id`.
    pub fn list_strategy_runs(&self, vault_id: Option<&str>, limit: usize) -> Result<Vec<StrategyRunSummary>> {
        let conn = self.conn.lock().unwrap();
        let mut out = Vec::new();
        if let Some(vid) = vault_id {
            let mut stmt = conn.prepare(
                "SELECT run_id, vault_id, symbol, timeframe, strategy_id, verdict, sharpe_ann, dsr, pbo, max_drawdown, params_json, created_at \
                 FROM strategy_runs WHERE vault_id = ?1 ORDER BY created_at DESC LIMIT ?2",
            )?;
            let rows = stmt.query_map(params![vid, limit as i64], map_run_row)?;
            for r in rows {
                out.push(r?);
            }
        } else {
            let mut stmt = conn.prepare(
                "SELECT run_id, vault_id, symbol, timeframe, strategy_id, verdict, sharpe_ann, dsr, pbo, max_drawdown, params_json, created_at \
                 FROM strategy_runs ORDER BY created_at DESC LIMIT ?1",
            )?;
            let rows = stmt.query_map(params![limit as i64], map_run_row)?;
            for r in rows {
                out.push(r?);
            }
        }
        Ok(out)
    }

    /// List all saved custom JSON-DSL strategies ordered by most recently updated first.
    pub fn list_custom_strategies(&self) -> Result<Vec<CustomStrategyRecord>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT id, name, description, spec_json, created_at, updated_at \
             FROM custom_strategies ORDER BY updated_at DESC",
        )?;
        let rows = stmt.query_map([], |r| {
            let spec_raw: String = r.get(3)?;
            let spec: DslStrategySpec = serde_json::from_str(&spec_raw).map_err(|e| {
                rusqlite::Error::FromSqlConversionFailure(
                    3,
                    rusqlite::types::Type::Text,
                    Box::new(e),
                )
            })?;
            Ok(CustomStrategyRecord {
                id: r.get(0)?,
                name: r.get(1)?,
                description: r.get(2)?,
                spec,
                created_at: r.get(4)?,
                updated_at: r.get(5)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Fetch a single saved custom JSON-DSL strategy by `id`, if present.
    pub fn get_custom_strategy(&self, id: &str) -> Result<Option<CustomStrategyRecord>> {
        let conn = self.conn.lock().unwrap();
        let row = conn
            .query_row(
                "SELECT id, name, description, spec_json, created_at, updated_at \
                 FROM custom_strategies WHERE id = ?1",
                params![id],
                |r| {
                    let spec_raw: String = r.get(3)?;
                    let spec: DslStrategySpec = serde_json::from_str(&spec_raw).map_err(|e| {
                        rusqlite::Error::FromSqlConversionFailure(
                            3,
                            rusqlite::types::Type::Text,
                            Box::new(e),
                        )
                    })?;
                    Ok(CustomStrategyRecord {
                        id: r.get(0)?,
                        name: r.get(1)?,
                        description: r.get(2)?,
                        spec,
                        created_at: r.get(4)?,
                        updated_at: r.get(5)?,
                    })
                },
            )
            .optional()?;
        Ok(row)
    }

    /// Insert or update a custom JSON-DSL strategy while preserving its original `created_at` timestamp.
    pub fn upsert_custom_strategy(&self, spec: DslStrategySpec) -> Result<CustomStrategyRecord> {
        let now = Utc::now().to_rfc3339();
        let spec_json = serde_json::to_string(&spec)?;
        let conn = self.conn.lock().unwrap();
        let existing_created: Option<String> = conn
            .query_row(
                "SELECT created_at FROM custom_strategies WHERE id = ?1",
                params![spec.id],
                |r| r.get(0),
            )
            .optional()?;
        let created_at = existing_created.unwrap_or_else(|| now.clone());
        conn.execute(
            "INSERT INTO custom_strategies (id, name, description, spec_json, created_at, updated_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6) \
             ON CONFLICT(id) DO UPDATE SET \
               name = excluded.name, \
               description = excluded.description, \
               spec_json = excluded.spec_json, \
               updated_at = excluded.updated_at",
            params![
                spec.id,
                spec.name,
                spec.description,
                spec_json,
                created_at,
                now
            ],
        )?;
        Ok(CustomStrategyRecord {
            id: spec.id.clone(),
            name: spec.name.clone(),
            description: spec.description.clone(),
            spec,
            created_at,
            updated_at: now,
        })
    }

    /// Delete a custom JSON-DSL strategy by `id`, returning `true` if a row was removed.
    pub fn delete_custom_strategy(&self, id: &str) -> Result<bool> {
        let conn = self.conn.lock().unwrap();
        let n = conn.execute("DELETE FROM custom_strategies WHERE id = ?1", params![id])?;
        Ok(n > 0)
    }

    /// Persist the complete `FalsificationRunResult` (equity curve, trades, folds, regime blocks,
    /// drawdown events, Canary audit, and scorecard) in `experiment_results` for GUI replay & inspection.
    pub fn save_experiment_result(
        &self,
        result: &FalsificationRunResult,
        source: &str,
    ) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let result_json = serde_json::to_string(result)?;
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT OR REPLACE INTO experiment_results \
             (run_id, vault_id, symbol, timeframe, title, source, result_json, created_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                result.run_id,
                result.vault_id,
                result.symbol,
                result.timeframe,
                result.strategy_name,
                source,
                result_json,
                now
            ],
        )?;
        Ok(())
    }

    /// Load a stored full experiment autopsy by `run_id`.
    pub fn get_experiment_result(&self, run_id: &str) -> Result<Option<StoredExperimentRecord>> {
        let conn = self.conn.lock().unwrap();
        let row = conn
            .query_row(
                "SELECT run_id, source, result_json, created_at FROM experiment_results WHERE run_id = ?1",
                params![run_id],
                |r| {
                    let raw: String = r.get(2)?;
                    let res: FalsificationRunResult =
                        serde_json::from_str(&raw).map_err(|e| {
                            rusqlite::Error::FromSqlConversionFailure(
                                2,
                                rusqlite::types::Type::Text,
                                Box::new(e),
                            )
                        })?;
                    Ok(StoredExperimentRecord {
                        run_id: r.get(0)?,
                        source: r.get(1)?,
                        created_at: r.get(3)?,
                        result: res,
                    })
                },
            )
            .optional()?;
        Ok(row)
    }

    /// Load the most recently saved experiment autopsy across all vaults (used when `run_id` is omitted).
    pub fn get_latest_experiment_result(&self) -> Result<Option<StoredExperimentRecord>> {
        let conn = self.conn.lock().unwrap();
        let row = conn
            .query_row(
                "SELECT run_id, source, result_json, created_at FROM experiment_results \
                 ORDER BY created_at DESC LIMIT 1",
                [],
                |r| {
                    let raw: String = r.get(2)?;
                    let res: FalsificationRunResult =
                        serde_json::from_str(&raw).map_err(|e| {
                            rusqlite::Error::FromSqlConversionFailure(
                                2,
                                rusqlite::types::Type::Text,
                                Box::new(e),
                            )
                        })?;
                    Ok(StoredExperimentRecord {
                        run_id: r.get(0)?,
                        source: r.get(1)?,
                        created_at: r.get(3)?,
                        result: res,
                    })
                },
            )
            .optional()?;
        Ok(row)
    }

    // =========================================================================
    // Phase 2B: Legacy DSR Import, Hypotheses, Budgets & Unified DSR Ledger
    // =========================================================================

    /// One-time idempotent import of `build-A-bot` historical `baseline_selection` trials
    /// into Pyrite's unified `dsr_trials` ledger (P4 = Option A).
    pub fn import_legacy_bab_trials(&self, vault_root: &Path) -> Result<usize> {
        let ledger_path = vault_root.join("trial_ledger.sqlite3");
        if !ledger_path.is_file() {
            return Ok(0);
        }
        let legacy = Connection::open_with_flags(&ledger_path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        // Deduplicate retries of identical `(dataset_id, signal_code_hash, params_hash)` triplets
        // while ignoring friction/perturbation sub-audits so `N` counts distinct baseline selections.
        let mut stmt = legacy.prepare(
            "SELECT trial_id, dataset_id, signal_code_hash, sr_per_obs, n_obs, skew, kurt, \
                    annualization_factor, COALESCE(max_drawdown, 0.0), recorded_at \
             FROM trials \
             WHERE trial_id IN ( \
                 SELECT MAX(trial_id) FROM trials \
                 WHERE trial_kind = 'baseline_selection' \
                 GROUP BY dataset_id, signal_code_hash, params_hash \
             ) ORDER BY trial_id ASC",
        )?;

        struct LegacyRow {
            trial_id: i64,
            dataset_id: String,
            signal_hash: String,
            sr_per_obs: f64,
            n_obs: i64,
            skew: f64,
            kurt: f64,
            ann: f64,
            max_dd: f64,
            recorded_at: String,
        }

        let rows: Vec<LegacyRow> = stmt
            .query_map([], |r| {
                Ok(LegacyRow {
                    trial_id: r.get(0)?,
                    dataset_id: r.get(1)?,
                    signal_hash: r.get(2)?,
                    sr_per_obs: r.get(3)?,
                    n_obs: r.get(4)?,
                    skew: r.get(5)?,
                    kurt: r.get(6)?,
                    ann: r.get(7)?,
                    max_dd: r.get(8)?,
                    recorded_at: r.get(9)?,
                })
            })?
            .filter_map(|r| r.ok())
            .collect();

        let conn = self.conn.lock().unwrap();
        let mut inserted = 0usize;
        for row in rows {
            if !row.sr_per_obs.is_finite() {
                continue;
            }
            // Deterministic `bab_legacy_<trial_id>` key + `INSERT OR IGNORE` makes startup imports idempotent.
            let run_id = format!("bab_legacy_{}", row.trial_id);
            let sr_ann = row.sr_per_obs * row.ann.max(1.0).sqrt();
            let short_hash: String = row.signal_hash.chars().take(12).collect();
            let n = conn.execute(
                "INSERT OR IGNORE INTO dsr_trials \
                 (run_id, hypothesis_id, vault_id, symbol, strategy_id, source, trial_kind, counts_toward_n, \
                  sr_per_obs, sr_annualized, n_obs, skew, kurt, max_drawdown, verdict, recorded_at) \
                 VALUES (?1, NULL, ?2, 'PANEL', ?3, 'legacy_bab_import', 'baseline_selection', 1, \
                         ?4, ?5, ?6, ?7, ?8, ?9, 'LEGACY_IMPORT', ?10)",
                params![
                    run_id,
                    row.dataset_id,
                    format!("bab_{short_hash}"),
                    row.sr_per_obs,
                    sr_ann,
                    row.n_obs,
                    row.skew,
                    row.kurt,
                    row.max_dd,
                    row.recorded_at,
                ],
            )?;
            inserted += n;
        }
        Ok(inserted)
    }

    /// Pre-register a new `OPEN` research hypothesis with a clamped trial budget (`1..=100`).
    ///
    /// Sanitizes any caller-provided `hypothesis_id` to lowercase alphanumeric/underscore characters,
    /// or auto-generates a timestamped `hyp_<epoch_ms>` identifier when omitted.
    pub fn open_hypothesis(&self, req: OpenHypothesisRequest) -> Result<HypothesisRecord> {
        if req.title.trim().is_empty() {
            return Err(anyhow!("Hypothesis title cannot be empty"));
        }
        if req.thesis.trim().len() < 8 {
            return Err(anyhow!("Hypothesis thesis must be at least 8 characters"));
        }
        let budget = req.trial_budget.clamp(1, 100);
        let hyp_id = req
            .hypothesis_id
            .as_deref()
            .map(|s| {
                let c: String = s
                    .trim()
                    .to_lowercase()
                    .chars()
                    .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '_' })
                    .collect();
                c.trim_matches('_').to_string()
            })
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("hyp_{}", Utc::now().timestamp_millis()));

        let now = Utc::now().to_rfc3339();
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO hypotheses \
             (hypothesis_id, title, thesis, vault_id, symbol, timeframe, target_metric, trial_budget, trials_used, status, created_at, updated_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 0, 'OPEN', ?9, ?9)",
            params![
                hyp_id,
                req.title.trim(),
                req.thesis.trim(),
                req.vault_id.trim(),
                req.symbol.trim(),
                req.timeframe.trim(),
                req.target_metric.trim(),
                budget,
                now
            ],
        )?;
        drop(conn);
        self.get_hypothesis(&hyp_id)?
            .ok_or_else(|| anyhow!("Failed to load newly opened hypothesis"))
    }

    /// Fetch a single pre-registered hypothesis record by `hypothesis_id`.
    pub fn get_hypothesis(&self, hypothesis_id: &str) -> Result<Option<HypothesisRecord>> {
        let conn = self.conn.lock().unwrap();
        let row = conn
            .query_row(
                "SELECT hypothesis_id, title, thesis, vault_id, symbol, timeframe, target_metric, \
                        trial_budget, trials_used, status, created_at, updated_at \
                 FROM hypotheses WHERE hypothesis_id = ?1",
                params![hypothesis_id],
                map_hypothesis_row,
            )
            .optional()?;
        Ok(row)
    }

    /// List pre-registered hypotheses ordered by `updated_at` descending, optionally scoped to `vault_id`.
    pub fn list_hypotheses(&self, vault_id: Option<&str>) -> Result<Vec<HypothesisRecord>> {
        let conn = self.conn.lock().unwrap();
        let mut out = Vec::new();
        if let Some(vid) = vault_id {
            let mut stmt = conn.prepare(
                "SELECT hypothesis_id, title, thesis, vault_id, symbol, timeframe, target_metric, \
                        trial_budget, trials_used, status, created_at, updated_at \
                 FROM hypotheses WHERE vault_id = ?1 ORDER BY updated_at DESC",
            )?;
            let rows = stmt.query_map(params![vid], map_hypothesis_row)?;
            for r in rows {
                out.push(r?);
            }
        } else {
            let mut stmt = conn.prepare(
                "SELECT hypothesis_id, title, thesis, vault_id, symbol, timeframe, target_metric, \
                        trial_budget, trials_used, status, created_at, updated_at \
                 FROM hypotheses ORDER BY updated_at DESC",
            )?;
            let rows = stmt.query_map([], map_hypothesis_row)?;
            for r in rows {
                out.push(r?);
            }
        }
        Ok(out)
    }

    /// Transition a hypothesis to a terminal non-`OPEN` state (`FALSIFIED`, `ARCHIVED`, or `EXHAUSTED`),
    /// preventing any further trials from executing against it.
    pub fn close_hypothesis(
        &self,
        hypothesis_id: &str,
        status: &str,
    ) -> Result<HypothesisRecord> {
        let norm = match status.trim().to_uppercase().as_str() {
            "FALSIFIED" => "FALSIFIED",
            "ARCHIVED" => "ARCHIVED",
            "EXHAUSTED" => "EXHAUSTED",
            other => {
                return Err(anyhow!(
                    "Invalid close status '{other}' — expected FALSIFIED, ARCHIVED, or EXHAUSTED"
                ))
            }
        };
        let now = Utc::now().to_rfc3339();
        let conn = self.conn.lock().unwrap();
        let updated = conn.execute(
            "UPDATE hypotheses SET status = ?1, updated_at = ?2 WHERE hypothesis_id = ?3",
            params![norm, now, hypothesis_id],
        )?;
        if updated == 0 {
            return Err(anyhow!("Hypothesis '{}' not found", hypothesis_id));
        }
        drop(conn);
        self.get_hypothesis(hypothesis_id)?
            .ok_or_else(|| anyhow!("Hypothesis '{}' missing after update", hypothesis_id))
    }

    /// Atomically reserve 1 trial slot against an `OPEN` hypothesis *before* executing the model (W2, W3).
    /// Returns `Ok(true)` if a slot was reserved, `Ok(false)` if `hypothesis_id` is omitted,
    /// or `Err(BudgetError::Exhausted | BudgetError::Unknown)` if exhausted/closed/missing.
    pub fn reserve_hypothesis_trial(&self, hypothesis_id: Option<&str>) -> Result<bool> {
        let Some(hid) = hypothesis_id.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(false);
        };
        let now = Utc::now().to_rfc3339();
        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction()?;

        // Single atomic conditional UPDATE prevents concurrent callers from racing past `trial_budget`
        // (no separate SELECT-then-UPDATE TOCTOU window) and auto-seals status to `'EXHAUSTED'` at cap.
        let updated = tx.execute(
            "UPDATE hypotheses \
             SET trials_used = trials_used + 1, \
                 status = CASE WHEN trials_used + 1 >= trial_budget THEN 'EXHAUSTED' ELSE status END, \
                 updated_at = ?1 \
             WHERE hypothesis_id = ?2 AND status = 'OPEN' AND trials_used < trial_budget",
            params![now, hid],
        )?;

        if updated == 1 {
            tx.commit()?;
            return Ok(true);
        }

        let existing: Option<(i64, i64, String)> = tx
            .query_row(
                "SELECT trials_used, trial_budget, status FROM hypotheses WHERE hypothesis_id = ?1",
                params![hid],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?;

        match existing {
            Some((used, budget, status)) => Err(BudgetError::Exhausted {
                id: hid.to_string(),
                used,
                budget,
                status,
            }
            .into()),
            None => Err(BudgetError::Unknown(hid.to_string()).into()),
        }
    }

    /// Return all baseline selection `sr_per_obs` values recorded for a vault (legacy + Pyrite).
    pub fn list_vault_selection_srs(&self, vault_id: &str) -> Result<Vec<f64>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT sr_per_obs FROM dsr_trials \
             WHERE vault_id = ?1 AND counts_toward_n = 1 AND trial_kind = 'baseline_selection' \
             ORDER BY trial_id ASC",
        )?;
        let rows = stmt.query_map(params![vault_id], |r| r.get::<_, f64>(0))?;
        let mut out = Vec::new();
        for r in rows {
            let v = r?;
            if v.is_finite() {
                out.push(v);
            }
        }
        Ok(out)
    }

    /// Atomically record a baseline DSR trial. When `already_reserved == false` and `hypothesis_id`
    /// is set, also enforces the conditional `OPEN` + `< trial_budget` increment inside the same transaction.
    pub fn record_dsr_trial(
        &self,
        result: &FalsificationRunResult,
        source: &str,
        already_reserved: bool,
    ) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction()?;

        if !already_reserved {
            if let Some(ref hid) = result.hypothesis_id.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                // Fallback atomic budget consumption inside the DSR write transaction for callers
                // that did not pre-reserve a slot via `reserve_hypothesis_trial`.
                let updated = tx.execute(
                    "UPDATE hypotheses \
                     SET trials_used = trials_used + 1, \
                         status = CASE WHEN trials_used + 1 >= trial_budget THEN 'EXHAUSTED' ELSE status END, \
                         updated_at = ?1 \
                     WHERE hypothesis_id = ?2 AND status = 'OPEN' AND trials_used < trial_budget",
                    params![now, hid],
                )?;
                if updated == 0 {
                    let existing: Option<(i64, i64, String)> = tx
                        .query_row(
                            "SELECT trials_used, trial_budget, status FROM hypotheses WHERE hypothesis_id = ?1",
                            params![hid],
                            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                        )
                        .optional()?;
                    return match existing {
                        Some((used, budget, status)) => Err(BudgetError::Exhausted {
                            id: (*hid).to_string(),
                            used,
                            budget,
                            status,
                        }
                        .into()),
                        None => Err(BudgetError::Unknown((*hid).to_string()).into()),
                    };
                }
            }
        }

        tx.execute(
            "INSERT OR IGNORE INTO dsr_trials \
             (run_id, hypothesis_id, vault_id, symbol, strategy_id, source, trial_kind, counts_toward_n, \
              sr_per_obs, sr_annualized, n_obs, skew, kurt, max_drawdown, verdict, recorded_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, 'baseline_selection', 1, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
            params![
                result.run_id,
                result.hypothesis_id,
                result.vault_id,
                result.symbol,
                result.strategy_id,
                source,
                result.scorecard.sr_per_obs,
                result.scorecard.sr_annualized,
                result.scorecard.n_obs as i64,
                result.scorecard.skew,
                result.scorecard.kurt,
                result.scorecard.max_drawdown,
                result.scorecard.verdict,
                now,
            ],
        )?;

        tx.commit()?;
        Ok(())
    }

    // =========================================================================
    // Phase 2C: External CLI Runners & Truncated-Prefix Canary Audit Log
    // =========================================================================

    /// Validate paths/flags via `validate_and_normalize_runner_spec` and upsert the runner into `external_runners`.
    pub fn upsert_external_runner(
        &self,
        spec: ExternalRunnerSpec,
        project_root: &Path,
    ) -> Result<ExternalRunnerRecord> {
        let spec = validate_and_normalize_runner_spec(spec, project_root)?;
        let now = Utc::now().to_rfc3339();
        let args_json = serde_json::to_string(&spec.fixed_args)?;
        let conn = self.conn.lock().unwrap();
        let existing_created: Option<String> = conn
            .query_row(
                "SELECT created_at FROM external_runners WHERE runner_id = ?1",
                params![spec.runner_id],
                |r| r.get(0),
            )
            .optional()?;
        let created_at = existing_created.unwrap_or_else(|| now.clone());
        conn.execute(
            "INSERT INTO external_runners \
             (runner_id, name, executable, fixed_args_json, working_dir, default_seed, timeout_secs, created_at, updated_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9) \
             ON CONFLICT(runner_id) DO UPDATE SET \
               name = excluded.name, \
               executable = excluded.executable, \
               fixed_args_json = excluded.fixed_args_json, \
               working_dir = excluded.working_dir, \
               default_seed = excluded.default_seed, \
               timeout_secs = excluded.timeout_secs, \
               updated_at = excluded.updated_at",
            params![
                spec.runner_id,
                spec.name,
                spec.executable,
                args_json,
                spec.working_dir,
                spec.default_seed as i64,
                spec.timeout_secs.clamp(1, 3600) as i64,
                created_at,
                now
            ],
        )?;
        Ok(ExternalRunnerRecord {
            spec,
            created_at,
            updated_at: now,
        })
    }

    /// List all registered external CLI runners ordered by `updated_at` descending.
    pub fn list_external_runners(&self) -> Result<Vec<ExternalRunnerRecord>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT runner_id, name, executable, fixed_args_json, working_dir, default_seed, timeout_secs, created_at, updated_at \
             FROM external_runners ORDER BY updated_at DESC",
        )?;
        let rows = stmt.query_map([], map_runner_row)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Fetch a single registered external CLI runner by `runner_id`.
    pub fn get_external_runner(&self, runner_id: &str) -> Result<Option<ExternalRunnerRecord>> {
        let conn = self.conn.lock().unwrap();
        let row = conn
            .query_row(
                "SELECT runner_id, name, executable, fixed_args_json, working_dir, default_seed, timeout_secs, created_at, updated_at \
                 FROM external_runners WHERE runner_id = ?1",
                params![runner_id],
                map_runner_row,
            )
            .optional()?;
        Ok(row)
    }

    /// Delete an external CLI runner registration by `runner_id`, returning `true` if removed.
    pub fn delete_external_runner(&self, runner_id: &str) -> Result<bool> {
        let conn = self.conn.lock().unwrap();
        let n = conn.execute(
            "DELETE FROM external_runners WHERE runner_id = ?1",
            params![runner_id],
        )?;
        Ok(n > 0)
    }

    /// Persist a 2-probe Truncated-Prefix Canary execution/leakage audit row in `canary_audits`.
    pub fn record_canary_audit(
        &self,
        run_id: &str,
        audit: &CanaryAuditReport,
    ) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let p1 = audit.probes.first();
        let p2 = audit.probes.get(1);
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO canary_audits \
             (run_id, runner_id, status, probe_1_cutoff, probe_1_max_diff, probe_2_cutoff, probe_2_max_diff, \
              tolerance, passed, elapsed_ms, detail, recorded_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
            params![
                run_id,
                audit.runner_id.as_deref().unwrap_or("none"),
                audit.status,
                p1.map(|p| p.cutoff_date.as_str()).unwrap_or(""),
                p1.map(|p| p.max_abs_diff).unwrap_or(-1.0),
                p2.map(|p| p.cutoff_date.as_str()).unwrap_or(""),
                p2.map(|p| p.max_abs_diff).unwrap_or(-1.0),
                audit.tolerance,
                if audit.passed { 1 } else { 0 },
                audit.elapsed_ms as i64,
                audit.detail,
                now,
            ],
        )?;
        Ok(())
    }
}

/// Map a 12-column `hypotheses` SQLite row into a typed `HypothesisRecord`.
fn map_hypothesis_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<HypothesisRecord> {
    Ok(HypothesisRecord {
        hypothesis_id: r.get(0)?,
        title: r.get(1)?,
        thesis: r.get(2)?,
        vault_id: r.get(3)?,
        symbol: r.get(4)?,
        timeframe: r.get(5)?,
        target_metric: r.get(6)?,
        trial_budget: r.get(7)?,
        trials_used: r.get(8)?,
        status: r.get(9)?,
        created_at: r.get(10)?,
        updated_at: r.get(11)?,
    })
}

/// Map a 9-column `external_runners` SQLite row into a typed `ExternalRunnerRecord`.
fn map_runner_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<ExternalRunnerRecord> {
    let args_raw: String = r.get(3)?;
    let fixed_args: Vec<String> = serde_json::from_str(&args_raw).unwrap_or_default();
    Ok(ExternalRunnerRecord {
        spec: ExternalRunnerSpec {
            runner_id: r.get(0)?,
            name: r.get(1)?,
            executable: r.get(2)?,
            fixed_args,
            working_dir: r.get(4)?,
            default_seed: r.get::<_, i64>(5)?.max(0) as u64,
            timeout_secs: r.get::<_, i64>(6)?.max(1) as u64,
        },
        created_at: r.get(7)?,
        updated_at: r.get(8)?,
    })
}

/// Map a 12-column `strategy_runs` SQLite projection into a typed `StrategyRunSummary`.
fn map_run_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<StrategyRunSummary> {
    Ok(StrategyRunSummary {
        run_id: r.get(0)?,
        vault_id: r.get(1)?,
        symbol: r.get(2)?,
        timeframe: r.get(3)?,
        strategy_id: r.get(4)?,
        verdict: r.get(5)?,
        sharpe_ann: r.get(6)?,
        dsr: r.get(7)?,
        pbo: r.get(8)?,
        max_drawdown: r.get(9)?,
        params_json: r.get(10)?,
        created_at: r.get(11)?,
    })
}
