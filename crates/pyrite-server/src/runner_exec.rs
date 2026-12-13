//! Sandboxed external ML/quant CLI runner executor and 2-probe Truncated-Prefix Canary auditor.
//!
//! In plain English, this module lets researchers and AI agents run external models written in any
//! language (Python, LightGBM, PyTorch, C++, Rust) against Pyrite's Single Feature Truth Parquet
//! exports while keeping Pyrite itself a pure-Rust server—and catching subtle future-data leakage
//! empirically before any result can pass falsification.
//!
//! # Security, OS Isolation & Causality Guarantees
//!
//! - **Sanitized subprocess environment (`env_clear()`):** `invoke_runner_subprocess` spawns the
//!   validated binary directly via `tokio::process::Command::new` (no shell parsing), clears all
//!   inherited environment variables via `env_clear()` so API keys or credentials in the parent
//!   process never leak to model scripts, and injects only a minimal allowlist (`PATH`, `HOME`,
//!   `LANG`, optional `LC_ALL`/`TMPDIR`, `PYRITE_EXPORT_CUTOFF`, and `PYRITE_SEED`).
//! - **Unix process-group containment (`setpgid` + `killpg`):** Each child enters a dedicated Unix
//!   process group (`libc::setpgid(0, 0)`) prior to `exec`. If execution exceeds `timeout_secs`,
//!   `libc::killpg(pid, libc::SIGKILL)` terminates the entire process tree so multi-worker Python,
//!   Joblib, or OpenMP grandchildren never linger as orphans, while file-backed `stdout`/`stderr`
//!   logs prevent noisy scripts from inflating server RSS memory.
//! - **Pre-execution trial reservation & SHA-256 manifest verification:** `run_external_runner_pipeline`
//!   atomically reserves 1 hypothesis budget slot *before* launching the subprocess (eliminating
//!   concurrent TOCTOU bypasses and uncounted crash retries) and verifies every exported feature
//!   Parquet file against its cryptographic SHA-256 manifest via `verify_export_manifest`.
//! - **Gate-first 2-probe Truncated-Prefix Canary:** Runs cheap baseline kill gates first; when
//!   `force_canary` is enabled or the baseline clears `sr_annualized > 0.30` and
//!   `min_2x_friction_sharpe_ann > 0.0`, re-exports truncated IS prefixes at `60%` and `80%` of the
//!   IS bar count (using exact bar epoch timestamp `cutoff_sec`) into isolated `probe_60pct/` and
//!   `probe_80pct/` directories so the runner cannot peek at `full/` files. Re-running with the
//!   same `--seed` verifies `max |delta_w| <= tolerance` across overlapping timestamps, catching
//!   full-sample scaling, target lookahead, or non-causal rolling windows.

use crate::AppState;
use anyhow::{anyhow, Result};
use pyrite_core::export::{
    export_is_features, slugify, verify_export_manifest, FeatureExportRequest,
};
use pyrite_core::falsification::canary::{
    compare_prefix_weights, load_weights_parquet, CanaryAuditReport, CanaryProbeResult,
    ExternalRunnerSpec, DEFAULT_CANARY_TOLERANCE,
};
use pyrite_core::falsification::runner::{
    evaluate_external_experiment_with_options, ExternalExperimentRequest, FalsificationRunResult,
};
use pyrite_core::indicators::IndicatorInstanceRequest;
use pyrite_core::vault::Timeframe;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::process::Command;

/// Request payload for executing a registered external CLI model through the full IS feature export,
/// kill-gate evaluation, and 2-probe Truncated-Prefix Canary pipeline (`POST /api/experiments/run-external`
/// and `run_external_runner` MCP tool).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunExternalRunnerRequest {
    /// Human-readable experiment title stored in `experiment_results` and displayed in the GUI.
    pub title: String,
    /// Identifier of a previously registered external runner in SQLite `external_runners`.
    pub runner_id: String,
    /// Target blinded market-data vault identifier.
    pub vault_id: String,
    /// Instrument symbol within `vault_id`.
    pub symbol: String,
    /// Bar timeframe string (defaults to `"1d"`).
    #[serde(default = "default_tf")]
    pub timeframe: String,
    /// Optional causal indicator columns exported alongside OHLCV in the feature Parquet.
    #[serde(default)]
    pub indicators: Vec<IndicatorInstanceRequest>,
    /// Optional pre-registered hypothesis ID whose trial budget will be atomically decremented pre-run.
    #[serde(default)]
    pub hypothesis_id: Option<String>,
    /// One-way slippage assumption in basis points (defaults to `3.0` bps).
    #[serde(default = "default_slip")]
    pub slippage_bps: f64,
    /// One-way commission assumption in basis points (defaults to `1.0` bps).
    #[serde(default = "default_comm")]
    pub commission_bps: f64,
    /// Whether negative target weights (`[-1.0, 0.0)`) are permitted or clamped to long/flat (`[0.0, 1.0]`).
    #[serde(default)]
    pub allow_short: bool,
    /// Number of walk-forward and PBO cross-validation folds (defaults to `4`).
    #[serde(default = "default_folds")]
    pub n_folds: usize,
    /// Deterministic PRNG seed passed via `--seed` and `PYRITE_SEED` (defaults to runner's `default_seed`).
    #[serde(default)]
    pub seed: Option<u64>,
    /// P1 = Option B (Gate-first): set `true` to force 2-probe Truncated-Prefix Canary even if cheap gates fail.
    #[serde(default)]
    pub force_canary: bool,
    /// Maximum tolerated absolute weight drift (`max |w_full(t) - w_probe(t)|`) across prefix timestamps.
    #[serde(default)]
    pub canary_tolerance: Option<f64>,
    /// Free-form researcher or agent notes persisted alongside the experiment scorecard.
    #[serde(default)]
    pub notes: String,
}

/// Serde default timeframe (`"1d"`).
fn default_tf() -> String {
    "1d".to_string()
}
/// Serde default one-way slippage (`3.0` bps).
fn default_slip() -> f64 {
    3.0
}
/// Serde default one-way commission (`1.0` bps).
fn default_comm() -> f64 {
    1.0
}
/// Serde default walk-forward fold count (`4`).
fn default_folds() -> usize {
    4
}

/// Read at most `max_bytes` from a subprocess log file on disk, decoding lossily as UTF-8 so
/// multi-megabyte crash dumps cannot bloat error payloads or server memory.
fn read_bounded_log(path: &Path, max_bytes: usize) -> String {
    let Ok(mut f) = File::open(path) else {
        return String::new();
    };
    let mut buf = vec![0u8; max_bytes];
    let Ok(n) = f.read(&mut buf) else {
        return String::new();
    };
    String::from_utf8_lossy(&buf[..n]).into_owned()
}

/// Execute a registered external CLI runner as an isolated OS subprocess:
/// - No shell interpolation (`Command::new`)
/// - `env_clear()` + minimal safe system allowlist (`PATH`, `HOME`, `LANG`, `LC_ALL`, `TMPDIR`, `PYRITE_EXPORT_CUTOFF`, `PYRITE_SEED`) (W4)
/// - Dedicated Unix process group (`setpgid(0, 0)`) + `killpg(SIGKILL)` on timeout so grandchildren never orphan (W5)
/// - File-backed `stdout`/`stderr` logs in `work_subdir` so noisy output cannot balloon server RSS (W5)
#[allow(clippy::too_many_arguments)]
async fn invoke_runner_subprocess(
    runner: &ExternalRunnerSpec,
    work_subdir: &Path,
    input_parquet: &Path,
    cutoff_date: &str,
    out_parquet: &Path,
    seed: u64,
    mode: &str,
    timeout_secs: u64,
) -> Result<()> {
    std::fs::create_dir_all(work_subdir)?;
    let stdout_path = work_subdir.join(format!("{mode}.stdout.log"));
    let stderr_path = work_subdir.join(format!("{mode}.stderr.log"));
    let stdout_file = File::create(&stdout_path)?;
    let stderr_file = File::create(&stderr_path)?;

    // Direct `Command::new` invocation avoids any shell expansion; `env_clear()` strips parent
    // secrets while passing only essential locale/PATH vars plus deterministic cutoff & seed metadata.
    let mut cmd = Command::new(&runner.executable);
    cmd.args(&runner.fixed_args)
        .arg("--input")
        .arg(input_parquet)
        .arg("--cutoff")
        .arg(cutoff_date)
        .arg("--out")
        .arg(out_parquet)
        .arg("--seed")
        .arg(seed.to_string())
        .arg("--mode")
        .arg(mode)
        .env_clear()
        .env("PATH", std::env::var("PATH").unwrap_or_default())
        .env("HOME", std::env::var("HOME").unwrap_or_default())
        .env("LANG", std::env::var("LANG").unwrap_or_else(|_| "C.UTF-8".to_string()))
        .env("PYRITE_EXPORT_CUTOFF", cutoff_date)
        .env("PYRITE_SEED", seed.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::from(stdout_file))
        .stderr(Stdio::from(stderr_file))
        .kill_on_drop(true);

    if let Ok(lc) = std::env::var("LC_ALL") {
        cmd.env("LC_ALL", lc);
    }
    if let Ok(td) = std::env::var("TMPDIR") {
        cmd.env("TMPDIR", td);
    }

    if !runner.working_dir.trim().is_empty() {
        let wd = PathBuf::from(&runner.working_dir);
        if wd.is_dir() {
            cmd.current_dir(wd);
        }
    }

    // Place the child in its own Unix process group (`pgid == child_pid`) before `exec` so timeout
    // teardown via `killpg` reaps the entire worker subtree (e.g., Python multiprocessing/OpenMP).
    #[cfg(unix)]
    unsafe {
        cmd.pre_exec(|| {
            if libc::setpgid(0, 0) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }

    let mut child = cmd.spawn().map_err(|e| {
        anyhow!(
            "Failed to spawn external runner '{}' ({}): {}",
            runner.runner_id,
            runner.executable,
            e
        )
    })?;
    let child_pid = child.id();

    let timeout_dur = Duration::from_secs(timeout_secs.clamp(1, 3600));
    let status = match tokio::time::timeout(timeout_dur, child.wait()).await {
        Ok(wait_res) => wait_res.map_err(|e| {
            anyhow!(
                "Error waiting on external runner '{}' (mode={}): {}",
                runner.runner_id,
                mode,
                e
            )
        })?,
        Err(_) => {
            // Hard wall-clock timeout: send `SIGKILL` to the entire Unix process group first,
            // then kill and reap the direct child handle to prevent zombie/orphan processes.
            #[cfg(unix)]
            if let Some(pid) = child_pid {
                unsafe {
                    let _ = libc::killpg(pid as i32, libc::SIGKILL);
                }
            }
            let _ = child.kill().await;
            let _ = child.wait().await;
            return Err(anyhow!(
                "External runner '{}' timed out after {}s (mode={}); process group terminated",
                runner.runner_id,
                timeout_secs,
                mode
            ));
        }
    };

    if !status.success() {
        let stderr = read_bounded_log(&stderr_path, 1024);
        let stdout = read_bounded_log(&stdout_path, 512);
        return Err(anyhow!(
            "External runner '{}' exited with {} (mode={}). stderr: {} stdout: {}",
            runner.runner_id,
            status,
            mode,
            stderr.trim(),
            stdout.trim(),
        ));
    }

    if !out_parquet.is_file() {
        return Err(anyhow!(
            "External runner '{}' succeeded (exit 0) but did not write expected output Parquet at {}",
            runner.runner_id,
            out_parquet.display()
        ));
    }

    Ok(())
}

/// End-to-end Phase 2C pipeline:
/// 1. Validate pre-flight inputs (`timeframe`, `vault`, `symbol`, `runner`), then atomically reserve
///    the hypothesis budget slot BEFORE launching the model (W2/W3: zero TOCTOU race, no free crash retries).
/// 2. Export full-IS feature Parquet into isolated `full/` subdirectory + verify SHA-256 manifest (W7, N5).
/// 3. Invoke registered CLI runner on full IS -> load `weights.parquet`.
/// 4. Evaluate cheap kill gates first (P1 = Option B).
/// 5. If `force_canary` OR cheap baseline clears (`SR_ann > 0.30 && min_2x_SR > 0.0`), run
///    2-probe (60% and 80% IS) Truncated-Prefix Canary using exact `cutoff_sec` in isolated
///    `probe_60pct/` and `probe_80pct/` subdirectories (B2, N5).
/// 6. Persist unified DSR trial, canary audit, and full experiment result with error propagation.
pub async fn run_external_runner_pipeline(
    state: &AppState,
    req: RunExternalRunnerRequest,
) -> Result<FalsificationRunResult> {
    // Pre-flight validation before reserving statistical trial budget
    let tf = Timeframe::parse(&req.timeframe)?;
    let vault_meta = state
        .vaults
        .get_metadata(&req.vault_id)
        .ok_or_else(|| anyhow!("Unknown vault_id '{}'", req.vault_id))?;
    if !vault_meta.symbols.iter().any(|s| s == &req.symbol) {
        return Err(anyhow!(
            "Unknown symbol '{}' in vault '{}'",
            req.symbol,
            req.vault_id
        ));
    }
    let runner_rec = state
        .db
        .get_external_runner(&req.runner_id)?
        .ok_or_else(|| anyhow!("Unknown runner_id '{}'", req.runner_id))?;
    let runner = runner_rec.spec;

    // 1. Atomic pre-execution hypothesis budget reservation (W2, W3)
    let reserved_budget = state
        .db
        .reserve_hypothesis_trial(req.hypothesis_id.as_deref())?;

    let seed = req.seed.unwrap_or(runner.default_seed);
    let tolerance = req
        .canary_tolerance
        .unwrap_or(DEFAULT_CANARY_TOLERANCE)
        .max(1e-12);
    let timeout_secs = runner.timeout_secs.min(state.config.canary_timeout_secs);

    // Sanitized scratch directory with isolated per-invocation subdirectories (W6, N5)
    let safe_runner_slug = slugify(&runner.runner_id);
    let run_scratch = state.config.exports_dir.join(format!(
        "runner_{}_{}",
        safe_runner_slug,
        chrono::Utc::now().timestamp_millis()
    ));
    let full_dir = run_scratch.join("full");
    std::fs::create_dir_all(&full_dir)?;

    // 2. Full-IS feature export (strictly <= vault.is_cutoff) + SHA-256 verification (W7)
    let vaults = state.vaults.clone();
    let inds = state.indicators.clone();
    let full_dir_clone = full_dir.clone();
    let full_export_req = FeatureExportRequest {
        vault_id: req.vault_id.clone(),
        symbol: req.symbol.clone(),
        timeframe: tf.as_str().to_string(),
        cutoff_date: None,
        cutoff_sec: None,
        indicators: req.indicators.clone(),
        export_id_prefix: Some("full_is_features".to_string()),
    };
    let full_manifest = tokio::task::spawn_blocking(move || {
        let m = export_is_features(&vaults, &inds, &full_dir_clone, &full_export_req)?;
        verify_export_manifest(&m)?;
        Ok::<_, anyhow::Error>(m)
    })
    .await??;

    // 3. Execute runner on full-IS Parquet
    let full_weights_path = full_dir.join("full_is_weights.parquet");
    invoke_runner_subprocess(
        &runner,
        &full_dir,
        Path::new(&full_manifest.parquet_path),
        &full_manifest.effective_cutoff,
        &full_weights_path,
        seed,
        "full_is",
        timeout_secs,
    )
    .await?;

    let full_weights_clone = full_weights_path.clone();
    let full_signals =
        tokio::task::spawn_blocking(move || load_weights_parquet(&full_weights_clone)).await??;

    // Snapshot historical vault selection SRs BEFORE recording this trial (P2 = Option A)
    let hist_srs = state.db.list_vault_selection_srs(&req.vault_id)?;

    // 4. Cheap pre-evaluation to decide P1 (Gate-first lazy canary)
    let eval_req = ExternalExperimentRequest {
        title: req.title.clone(),
        vault_id: req.vault_id.clone(),
        symbol: req.symbol.clone(),
        timeframe: tf.as_str().to_string(),
        signals: full_signals.clone(),
        weights_parquet_path: None,
        hypothesis_id: req.hypothesis_id.clone(),
        slippage_bps: req.slippage_bps,
        commission_bps: req.commission_bps,
        allow_short: req.allow_short,
        n_folds: req.n_folds,
        notes: req.notes.clone(),
    };

    let vaults2 = state.vaults.clone();
    let vault_root2 = state.config.vault_root.clone();
    let eval_req_pre = eval_req.clone();
    let hist_pre = hist_srs.clone();
    let pre_res = tokio::task::spawn_blocking(move || {
        evaluate_external_experiment_with_options(
            &vaults2,
            &vault_root2,
            &eval_req_pre,
            Some(&hist_pre),
            None,
        )
    })
    .await??;

    // Require positive annualized Sharpe (> 0.30) and survival at 2x transaction friction (> 0.0)
    // before spending 2x additional subprocess runs on the Truncated-Prefix Canary (unless `force_canary`).
    let passes_cheap_bar = pre_res.scorecard.sr_annualized > 0.30
        && pre_res.scorecard.min_2x_friction_sharpe_ann > 0.0;

    // 5. Run 2-probe Truncated-Prefix Canary if forced OR passes cheap bar
    let canary_report = if req.force_canary || passes_cheap_bar {
        let t0 = Instant::now();
        let vaults3 = state.vaults.clone();
        let vid3 = req.vault_id.clone();
        let sym3 = req.symbol.clone();
        let bar_res = tokio::task::spawn_blocking(move || {
            vaults3.load_bars(&vid3, &sym3, tf, None, None, None)
        })
        .await??;
        // Anchor the two truncated prefixes at 60% and 80% of the IS bar series using exact epoch seconds
        // so intraday as well as daily timeframes truncate cleanly on bar boundaries.
        let n_bars = bar_res.bars.len();
        let idx_60 = ((n_bars as f64) * 0.60).floor() as usize;
        let idx_80 = ((n_bars as f64) * 0.80).floor() as usize;
        let probe_targets = [
            (
                "probe_60pct",
                bar_res.bars[idx_60.min(n_bars - 1)].date_str.clone(),
                bar_res.bars[idx_60.min(n_bars - 1)].time,
            ),
            (
                "probe_80pct",
                bar_res.bars[idx_80.min(n_bars - 1)].date_str.clone(),
                bar_res.bars[idx_80.min(n_bars - 1)].time,
            ),
        ];

        let mut probes = Vec::new();
        let mut worst_diff = 0.0f64;
        let mut all_ok = true;
        let mut fail_msg: Option<String> = None;

        for (pname, p_date, p_sec) in probe_targets {
            // Isolated per-probe directory so runner cannot peek at full_is_features.parquet (N5)
            let probe_dir = run_scratch.join(pname);
            std::fs::create_dir_all(&probe_dir)?;

            let v_p = state.vaults.clone();
            let i_p = state.indicators.clone();
            let pd_clone = probe_dir.clone();
            let p_req = FeatureExportRequest {
                vault_id: req.vault_id.clone(),
                symbol: req.symbol.clone(),
                timeframe: tf.as_str().to_string(),
                cutoff_date: None,
                cutoff_sec: Some(p_sec), // Exact epoch-second truncation (B2)
                indicators: req.indicators.clone(),
                export_id_prefix: Some(pname.to_string()),
            };
            let p_manifest = tokio::task::spawn_blocking(move || {
                let m = export_is_features(&v_p, &i_p, &pd_clone, &p_req)?;
                verify_export_manifest(&m)?;
                Ok::<_, anyhow::Error>(m)
            })
            .await??;

            let p_out = probe_dir.join(format!("{pname}_weights.parquet"));
            match invoke_runner_subprocess(
                &runner,
                &probe_dir,
                Path::new(&p_manifest.parquet_path),
                &p_manifest.effective_cutoff,
                &p_out,
                seed,
                "canary_probe",
                timeout_secs,
            )
            .await
            {
                Ok(()) => {
                    let p_out_c = p_out.clone();
                    let p_sigs =
                        tokio::task::spawn_blocking(move || load_weights_parquet(&p_out_c))
                            .await??;
                    // Compare full-IS weights vs truncated-prefix weights strictly over `t <= p_sec`:
                    // any drift `> tolerance` proves future bars influenced earlier predictions.
                    match compare_prefix_weights(&full_signals, &p_sigs, p_sec) {
                        Ok((diff, compared)) => {
                            let passed = diff.is_finite() && diff <= tolerance;
                            if !passed {
                                all_ok = false;
                            }
                            if diff > worst_diff {
                                worst_diff = diff;
                            }
                            probes.push(CanaryProbeResult {
                                probe_name: pname.to_string(),
                                cutoff_date: p_date,
                                cutoff_sec: p_sec,
                                bars_compared: compared,
                                max_abs_diff: diff,
                                passed,
                            });
                        }
                        Err(e) => {
                            all_ok = false;
                            fail_msg = Some(e.to_string());
                            probes.push(CanaryProbeResult {
                                probe_name: pname.to_string(),
                                cutoff_date: p_date,
                                cutoff_sec: p_sec,
                                bars_compared: 0,
                                max_abs_diff: f64::NAN,
                                passed: false,
                            });
                        }
                    }
                }
                Err(e) => {
                    all_ok = false;
                    fail_msg = Some(e.to_string());
                }
            }
        }

        let elapsed_ms = t0.elapsed().as_millis() as u64;
        let status = if fail_msg.is_some() {
            "FAILED_EXECUTION"
        } else if all_ok {
            "PASSED"
        } else {
            "FAILED_LEAKAGE"
        };
        let detail = if let Some(msg) = fail_msg {
            msg
        } else if all_ok {
            format!(
                "2-probe Truncated-Prefix Canary PASSED (max |Δw| = {:.2e} <= {:.2e})",
                worst_diff, tolerance
            )
        } else {
            format!(
                "LOOKAHEAD DETECTED! Prefix weight drift max |Δw| = {:.4e} > {:.2e} across 60%/80% cutoffs",
                worst_diff, tolerance
            )
        };

        CanaryAuditReport {
            status: status.to_string(),
            runner_id: Some(runner.runner_id.clone()),
            tolerance,
            max_abs_diff: worst_diff,
            passed: all_ok && status == "PASSED",
            elapsed_ms,
            probes,
            detail,
        }
    } else {
        CanaryAuditReport::skipped_cheap_kill(
            runner.runner_id.clone(),
            format!(
                "SR_ann={:+.3}, 2x_fric_SR={:+.3}",
                pre_res.scorecard.sr_annualized,
                pre_res.scorecard.min_2x_friction_sharpe_ann
            ),
        )
    };

    // 6. Final evaluation incorporating real Canary verdict & strict DB write propagation (W3)
    let vaults4 = state.vaults.clone();
    let vault_root4 = state.config.vault_root.clone();
    let canary_for_eval = canary_report.clone();
    let final_res = tokio::task::spawn_blocking(move || {
        evaluate_external_experiment_with_options(
            &vaults4,
            &vault_root4,
            &eval_req,
            Some(&hist_srs),
            Some(canary_for_eval),
        )
    })
    .await??;

    let summary_val = serde_json::to_value(&final_res.scorecard)?;
    state.db.record_strategy_run(
        &final_res.run_id,
        &final_res.vault_id,
        &final_res.symbol,
        &final_res.timeframe,
        &final_res.strategy_id,
        &final_res.params,
        &final_res.scorecard.verdict,
        final_res.scorecard.sr_annualized,
        final_res.scorecard.dsr,
        final_res.scorecard.pbo,
        final_res.scorecard.max_drawdown,
        &summary_val,
    )?;
    state
        .db
        .record_dsr_trial(&final_res, "external_cli", reserved_budget)?;
    state
        .db
        .record_canary_audit(&final_res.run_id, &canary_report)?;
    state
        .db
        .save_experiment_result(&final_res, "external_cli")?;

    Ok(final_res)
}
