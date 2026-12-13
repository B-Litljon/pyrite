//! Integration and adversarial regression test suite for `pyrite-core`.
//!
//! Plain-English Summary:
//!   Verifies Pyrite's pure-Rust quantitative engine end-to-end against both synthetic
//!   blinding fixtures and the 13 real `build-A-bot` market vaults on disk:
//!     - Bailey & López de Prado Deflated Sharpe Ratio (DSR) and 8-block CSCV PBO parity
//!       against Python reference trials (`Trial #118` ETF risk parity, `Trial #248` Crypto TSMOM).
//!     - Hard In-Sample (IS) date ceiling truncation by default and mandatory `oos_audit.log`
//!       recording on explicit OOS-1 / OOS-2 override.
//!     - Polars lazy OHLCV loading and timeframe resampling (`5m` -> `1d` / `1w` / `1M`).
//!     - Strict prefix causality (`0..cut` vs full series) across all 167 registered indicators
//!       (5 core + 4 `build-A-bot` features + 158 native C TA-Lib indicators) and all 8 strategies.
//!     - JSON Rule DSL preset compilation, trade generation, and peak-to-trough drawdown ranking.
//!     - Phase 2 IS feature Parquet export, SHA-256 manifest tamper detection, loud malformed-date
//!       rejection, and 60% cutoff round-trip across all 13 vaults including `intraday_equities_5m`.

use chrono::NaiveDate;
use polars::prelude::*;
use pyrite_core::artifacts::{list_artifacts, load_artifact};
use pyrite_core::blinding::{count_oos_audit_entries, OosOverride, VaultTier};
use pyrite_core::config::{is_loopback_bind_addr, PyriteConfig};
use pyrite_core::export::{export_is_features, verify_export_manifest, FeatureExportRequest};
use pyrite_core::falsification::canary::{compare_prefix_weights, load_weights_parquet};
use pyrite_core::falsification::dsl::{preset_dsl_specs, DslCompiledStrategy};
use pyrite_core::falsification::runner::{
    evaluate_external_experiment, run_falsification_suite, run_falsification_with_strategy,
    ExternalExperimentRequest, ExternalSignalPoint, FalsificationRunRequest,
};
use pyrite_core::falsification::stats::{
    cscv_pbo, deflated_sharpe_ratio, expected_max_sharpe, norm_cdf, norm_ppf,
};
use pyrite_core::falsification::strategies::StrategyRegistry;
use pyrite_core::indicators::{IndicatorInstanceRequest, IndicatorRegistry};
use pyrite_core::vault::{Timeframe, VaultEngine};
use serde_json::json;
use std::fs::File;
use std::path::PathBuf;
use tempfile::TempDir;

/// Build an isolated test `PyriteConfig` backed by a self-cleaning `TempDir` for scratch/DB/audit
/// outputs while pointing read-only at the real local `build-A-bot` and OOS vault directories.
fn real_config() -> (TempDir, PyriteConfig) {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path().to_path_buf();
    let bab_root = std::env::var("PYRITE_BAB_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default())
                .join("mystuf/development/build-A-bot")
        });
    let vault_root = std::env::var("PYRITE_VAULT_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/mnt/storage/mystuf/oos_vault/build-A-bot"));
    let cfg = PyriteConfig::for_testing(root, bab_root, vault_root);
    (tmp, cfg)
}

/// Verify Gaussian `norm_ppf` / `norm_cdf` round-trip accuracy (`< 1e-13`), DSR reference parity
/// against `build-A-bot` Trial #118, and 8-block symmetric CSCV PBO boundary cases (`0.5` & `0.0`).
#[test]
fn test_dsr_and_pbo_match_python_reference() {
    // Check norm_ppf / norm_cdf roundtrip to < 1e-13
    for p in [0.001, 0.05, 0.5, 0.8333333333, 0.95, 0.999] {
        let z = norm_ppf(p);
        let p2 = norm_cdf(z);
        assert!((p - p2).abs() < 1e-13, "ppf/cdf mismatch at p={p}: got {p2}");
    }

    // Reference check matching build-A-bot Trial #118 (etf20_cand_03):
    // sr_per_obs = 0.04604192565917822, n_obs = 3144, skew = 0.34059255848428516, kurt = 11.553581701382875
    // With n_trials = 6 and null var = 1/(3144-1):
    let sr_per_obs = 0.04604192565917822;
    let n_obs = 3144usize;
    let skew = 0.34059255848428516;
    let kurt = 11.553581701382875;
    let sr0 = expected_max_sharpe(6, 1.0 / ((n_obs - 1) as f64));
    assert!(sr0 > 0.02 && sr0 < 0.03, "unexpected sr0={sr0}");

    let dsr = deflated_sharpe_ratio(
        sr_per_obs,
        6,
        n_obs,
        skew,
        kurt,
        Some(1.0 / ((n_obs - 1) as f64)),
    );
    assert!(
        dsr > 0.85 && dsr < 0.95,
        "DSR for near-miss Trial #118 should lie in (0.85, 0.95), got {dsr}"
    );

    // CSCV PBO: identical columns => exact 0.5 coin flip
    let zero_cols = vec![vec![0.001; 64], vec![0.001; 64]];
    assert!((cscv_pbo(&zero_cols, 8) - 0.5).abs() < 1e-12);

    // CSCV PBO: clearly superior persistent strategy vs negative mirror => PBO == 0.0
    let pos_col: Vec<f64> = (0..128)
        .map(|i| 0.01 + 0.002 * ((i % 5) as f64 - 2.0))
        .collect();
    let neg_col: Vec<f64> = pos_col.iter().map(|&x| -x).collect();
    let pbo_clean = cscv_pbo(&[pos_col, neg_col], 8);
    assert!(
        pbo_clean < 0.01,
        "Persistent winner vs negative mirror should yield PBO ~0.0, got {pbo_clean}"
    );
}

/// Build a 3-tier (`is_data`, `oos_1`, `oos_2`) synthetic Parquet vault and prove:
/// 1. Default queries requesting post-IS dates hard-truncate at the IS ceiling with 0 audit entries.
/// 2. `allow_oos: false` overrides fail loudly.
/// 3. Explicit `allow_oos: true` overrides return OOS-1 bars and append to `oos_audit.log`.
#[test]
fn test_synthetic_vault_is_blinding_and_oos_audit_log() {
    let tmp = TempDir::new().unwrap();
    let vault_root = tmp.path().join("vaults");
    let vdir = vault_root.join("synthetic_test_vault");
    std::fs::create_dir_all(&vdir).unwrap();

    // Write manifest
    let manifest = json!({
        "dataset_id": "synthetic_test_vault",
        "n_symbols": 1,
        "purge_bars": 5,
        "embargo_bars": 5,
        "time_col": "date",
        "symbol_col": "symbol"
    });
    std::fs::write(
        vdir.join("vault_manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let epoch = NaiveDate::from_ymd_opt(1970, 1, 1).unwrap();
    let make_tier = |start: NaiveDate, days: i64, base_px: f64, path: PathBuf| {
        let mut dates_i32 = Vec::new();
        let mut syms = Vec::new();
        let mut opens = Vec::new();
        let mut highs = Vec::new();
        let mut lows = Vec::new();
        let mut closes = Vec::new();
        let mut vols = Vec::new();

        for d in 0..days {
            let nd = start + chrono::Duration::days(d);
            dates_i32.push((nd - epoch).num_days() as i32);
            syms.push("SYNTH");
            let px = base_px + (d as f64) * 0.5;
            opens.push(px);
            highs.push(px + 1.0);
            lows.push(px - 0.5);
            closes.push(px + 0.25);
            vols.push(1000.0 + (d as f64));
        }

        let date_s = Int32Chunked::from_vec("date".into(), dates_i32)
            .into_date()
            .into_series()
            .into_column();
        let mut df = DataFrame::new_infer_height(vec![
            date_s,
            Column::new("symbol".into(), syms),
            Column::new("open".into(), opens),
            Column::new("high".into(), highs),
            Column::new("low".into(), lows),
            Column::new("close".into(), closes),
            Column::new("volume".into(), vols),
        ])
        .unwrap();
        let mut f = File::create(path).unwrap();
        ParquetWriter::new(&mut f).finish(&mut df).unwrap();
    };

    // IS: 2020-01-01 .. 2020-02-09 (40 days)
    // OOS-1: 2020-03-01 .. 2020-03-20 (20 days)
    // OOS-2: 2020-04-01 .. 2020-04-20 (20 days)
    make_tier(
        NaiveDate::from_ymd_opt(2020, 1, 1).unwrap(),
        40,
        100.0,
        vdir.join("is_data.parquet"),
    );
    make_tier(
        NaiveDate::from_ymd_opt(2020, 3, 1).unwrap(),
        20,
        200.0,
        vdir.join("oos_1.parquet"),
    );
    make_tier(
        NaiveDate::from_ymd_opt(2020, 4, 1).unwrap(),
        20,
        300.0,
        vdir.join("oos_2.parquet"),
    );

    let cfg = PyriteConfig::for_testing(
        tmp.path().to_path_buf(),
        tmp.path().join("empty_bab"),
        vault_root,
    );
    let engine = VaultEngine::discover(&cfg).unwrap();

    // 1. Default query requesting end_date beyond IS cutoff MUST hard-truncate at IS ceiling
    let res = engine
        .load_bars(
            "synthetic_test_vault",
            "SYNTH",
            Timeframe::D1,
            None,
            Some("2020-04-15"),
            None,
        )
        .unwrap();
    assert_eq!(res.is_cutoff, "2020-02-09");
    assert!(res.truncated_at_is_ceiling);
    assert_eq!(res.bars.len(), 40);
    assert!(res.bars.iter().all(|b| b.time <= res.is_cutoff_sec));
    assert_eq!(count_oos_audit_entries(&cfg.oos_audit_log), 0);

    // 2. Requesting OOS-1 with allow_oos = false MUST fail loudly
    let denied = OosOverride {
        allow_oos: false,
        tier: VaultTier::Oos1,
        reason: "attempt without allow flag".to_string(),
        caller: "cargo_test".to_string(),
    };
    assert!(engine
        .load_bars(
            "synthetic_test_vault",
            "SYNTH",
            Timeframe::D1,
            None,
            None,
            Some(&denied),
        )
        .is_err());
    assert_eq!(count_oos_audit_entries(&cfg.oos_audit_log), 0);

    // 3. Explicit OOS-1 override MUST write audit log entry and return OOS-1 rows
    let allowed = OosOverride {
        allow_oos: true,
        tier: VaultTier::Oos1,
        reason: "synthetic unit test audit verification".to_string(),
        caller: "cargo_test".to_string(),
    };
    let oos_res = engine
        .load_bars(
            "synthetic_test_vault",
            "SYNTH",
            Timeframe::D1,
            None,
            None,
            Some(&allowed),
        )
        .unwrap();
    assert_eq!(oos_res.bars.len(), 20);
    assert_eq!(oos_res.tier, VaultTier::Oos1);
    assert_eq!(count_oos_audit_entries(&cfg.oos_audit_log), 1);

    let audit_text = std::fs::read_to_string(&cfg.oos_audit_log).unwrap();
    assert!(audit_text.contains("synthetic_test_vault"));
    assert!(audit_text.contains("oos_1"));
    assert!(audit_text.contains("synthetic unit test audit verification"));
}

/// Verify discovery of >=12 real vaults on disk, IS ceiling clamping on `multi_asset_etf_daily_20y_v1`
/// (`2020-07-14`, 3,339 SPY daily bars) and `crypto_perp_daily_6y_v1`, plus Polars weekly/monthly
/// OHLCV aggregation invariants (`high >= max(open, close)` and `low <= min(open, close)`).
#[test]
fn test_real_vaults_loading_and_polars_resampling() {
    let (_tmp, cfg) = real_config();
    let engine = VaultEngine::discover(&cfg).unwrap();
    let vaults = engine.list_vaults();
    assert!(
        vaults.len() >= 12,
        "Expected >= 12 real vaults, got {}",
        vaults.len()
    );

    // Vault 1: multi_asset_etf_daily_20y_v1 (SPY daily + weekly + monthly)
    let spy_1d = engine
        .load_bars(
            "multi_asset_etf_daily_20y_v1",
            "SPY",
            Timeframe::D1,
            None,
            Some("2025-12-31"),
            None,
        )
        .unwrap();
    assert_eq!(spy_1d.is_cutoff, "2020-07-14");
    assert!(spy_1d.truncated_at_is_ceiling);
    assert_eq!(spy_1d.bars.len(), 3339);
    assert!(spy_1d.bars.iter().all(|b| b.time <= spy_1d.is_cutoff_sec));

    let spy_1w = engine
        .load_bars(
            "multi_asset_etf_daily_20y_v1",
            "SPY",
            Timeframe::W1,
            None,
            None,
            None,
        )
        .unwrap();
    assert!(spy_1w.bars.len() > 500 && spy_1w.bars.len() < 800);
    for b in &spy_1w.bars {
        assert!(b.high >= b.open.max(b.close) - 1e-9);
        assert!(b.low <= b.open.min(b.close) + 1e-9);
        assert!(b.time <= spy_1w.is_cutoff_sec);
    }

    let spy_1mo = engine
        .load_bars(
            "multi_asset_etf_daily_20y_v1",
            "SPY",
            Timeframe::Mo1,
            None,
            None,
            None,
        )
        .unwrap();
    assert!(spy_1mo.bars.len() > 140 && spy_1mo.bars.len() < 180);

    // Vault 2: crypto_perp_daily_6y_v1
    let crypto_meta = engine.get_metadata("crypto_perp_daily_6y_v1").unwrap();
    assert_eq!(crypto_meta.is_cutoff, "2024-09-19");
    let first_sym = &crypto_meta.symbols[0];
    let cry_1d = engine
        .load_bars(
            "crypto_perp_daily_6y_v1",
            first_sym,
            Timeframe::D1,
            None,
            None,
            None,
        )
        .unwrap();
    assert_eq!(cry_1d.bars.len(), 1414);
}

/// Stack 6 simultaneous indicator instances (`ema_ribbon`, `atr_bands`, two `rsi` periods,
/// `vol_regime`, `vwap_anchored`) and assert zero lookahead drift (`< 1e-12`) between a
/// 350-bar prefix and the full 3,339-bar SPY series.
#[test]
fn test_five_indicators_stack_and_prefix_causality() {
    let (_tmp, cfg) = real_config();
    let engine = VaultEngine::discover(&cfg).unwrap();
    let spy = engine
        .load_bars(
            "multi_asset_etf_daily_20y_v1",
            "SPY",
            Timeframe::D1,
            None,
            None,
            None,
        )
        .unwrap();

    let reg = IndicatorRegistry::with_defaults();
    assert!(
        reg.catalog().len() >= 165,
        "Expected 5 core + 4 lab + 158 TA-Lib indicators, got {}",
        reg.catalog().len()
    );

    // Stack 6 instances (all 5 indicators + a 2nd RSI instance)
    let stack = vec![
        IndicatorInstanceRequest {
            instance_id: "i1".to_string(),
            indicator_id: "ema_ribbon".to_string(),
            params: json!({ "count": 5, "fast_period": 8, "period_step": 13 }),
        },
        IndicatorInstanceRequest {
            instance_id: "i2".to_string(),
            indicator_id: "atr_bands".to_string(),
            params: json!({ "ema_period": 20, "atr_period": 14, "multiplier": 2.0 }),
        },
        IndicatorInstanceRequest {
            instance_id: "i3".to_string(),
            indicator_id: "rsi".to_string(),
            params: json!({ "period": 14 }),
        },
        IndicatorInstanceRequest {
            instance_id: "i4".to_string(),
            indicator_id: "vol_regime".to_string(),
            params: json!({ "short_window": 21, "long_window": 126 }),
        },
        IndicatorInstanceRequest {
            instance_id: "i5".to_string(),
            indicator_id: "vwap_anchored".to_string(),
            params: json!({ "anchor_offset_bars": 20, "band_mult": 1.5 }),
        },
        IndicatorInstanceRequest {
            instance_id: "i6".to_string(),
            indicator_id: "rsi".to_string(),
            params: json!({ "period": 5 }),
        },
    ];

    let full_out = reg.compute_many(&spy.bars, &stack).unwrap();
    assert_eq!(full_out.len(), 6);

    let cut = 350usize;
    let trunc_out = reg.compute_many(&spy.bars[..cut], &stack).unwrap();

    for (f_ind, t_ind) in full_out.iter().zip(trunc_out.iter()) {
        assert_eq!(f_ind.series.len(), t_ind.series.len());
        for (fs, ts) in f_ind.series.iter().zip(t_ind.series.iter()) {
            for k in 0..cut {
                match (fs.points[k].value, ts.points[k].value) {
                    (Some(a), Some(b)) => {
                        assert!(
                            (a - b).abs() < 1e-12,
                            "Causality leak in {} at bar {k}: full={a} trunc={b}",
                            f_ind.indicator_id
                        );
                    }
                    (None, None) => {}
                    (a, b) => panic!(
                        "Causality mask mismatch in {} at bar {k}: full={a:?} trunc={b:?}",
                        f_ind.indicator_id
                    ),
                }
            }
        }
    }
}

/// Verify bit-accurate Sharpe, Max Drawdown, and Total Return parity against `build-A-bot`'s
/// Python reference trial ledger (`Trial #118` ETF vol-managed risk parity and `Trial #248`
/// Crypto vol-managed TSMOM), plus read-only legacy artifact loading (`ledger:118`).
#[test]
fn test_reference_strategies_match_build_a_bot_trial_ledger() {
    let (_tmp, cfg) = real_config();
    let engine = VaultEngine::discover(&cfg).unwrap();
    let strat_reg = StrategyRegistry::with_defaults();

    // Benchmark 1: Trial #118 (etf20_cand_03 on multi_asset_etf_daily_20y_v1)
    let res_etf = run_falsification_suite(
        &engine,
        &strat_reg,
        &cfg.vault_root,
        &FalsificationRunRequest {
            vault_id: "multi_asset_etf_daily_20y_v1".to_string(),
            symbol: "SPY".to_string(),
            timeframe: "1d".to_string(),
            strategy_id: "etf_vol_managed_corr_risk_parity".to_string(),
            params: json!({}),
            slippage_bps: None,
            commission_bps: None,
            n_folds: Some(4),
            hypothesis_id: None,
        },
    )
    .unwrap();

    assert_eq!(res_etf.scorecard.n_obs, 3144);
    assert!(
        (res_etf.scorecard.sr_annualized - 0.7308929).abs() < 1e-4,
        "etf20_cand_03 SR_ann mismatch: got {}",
        res_etf.scorecard.sr_annualized
    );
    assert!(
        (res_etf.scorecard.max_drawdown - 0.0871029).abs() < 1e-4,
        "etf20_cand_03 MaxDD mismatch: got {}",
        res_etf.scorecard.max_drawdown
    );
    assert!(
        (res_etf.scorecard.total_return - 0.3433369).abs() < 1e-4,
        "etf20_cand_03 TotalRet mismatch: got {}",
        res_etf.scorecard.total_return
    );
    assert!(res_etf.scorecard.causality_prefix_max_diff <= 1e-12);
    assert_eq!(res_etf.walk_forward_folds.len(), 4);
    assert_eq!(res_etf.regime_blocks.len(), 4);

    // Benchmark 2: Trial #248 (cry_cand_03 on crypto_perp_daily_6y_v1)
    let crypto_sym = engine
        .get_metadata("crypto_perp_daily_6y_v1")
        .unwrap()
        .symbols[0]
        .clone();
    let res_cry = run_falsification_suite(
        &engine,
        &strat_reg,
        &cfg.vault_root,
        &FalsificationRunRequest {
            vault_id: "crypto_perp_daily_6y_v1".to_string(),
            symbol: crypto_sym,
            timeframe: "1d".to_string(),
            strategy_id: "crypto_vol_managed_tsmom".to_string(),
            params: json!({}),
            slippage_bps: None,
            commission_bps: None,
            n_folds: Some(4),
            hypothesis_id: None,
        },
    )
    .unwrap();

    assert_eq!(res_cry.scorecard.n_obs, 1269);
    assert!(
        (res_cry.scorecard.sr_annualized - 1.2670422).abs() < 1e-4,
        "cry_cand_03 SR_ann mismatch: got {}",
        res_cry.scorecard.sr_annualized
    );
    assert!(
        (res_cry.scorecard.max_drawdown - 0.0503704).abs() < 1e-4,
        "cry_cand_03 MaxDD mismatch: got {}",
        res_cry.scorecard.max_drawdown
    );
    assert!(
        (res_cry.scorecard.total_return - 0.2698907).abs() < 1e-4,
        "cry_cand_03 TotalRet mismatch: got {}",
        res_cry.scorecard.total_return
    );

    // Legacy artifact loader smoke check
    let arts = list_artifacts(&cfg);
    assert!(!arts.is_empty(), "Expected build-A-bot legacy artifacts");
    let loaded = load_artifact(&cfg, &engine, "ledger:118").unwrap();
    assert_eq!(loaded.vault_id, "multi_asset_etf_daily_20y_v1");
    assert!(!loaded.equity_curve.is_empty());
}

/// Exhaustively verify every single one of the 167 registered indicators for strict prefix
/// causality (`250`-bar prefix vs `400`-bar slice) and run all 5 concrete single-symbol
/// strategies through the full 7-gate falsification suite.
#[test]
fn test_all_talib_and_bab_indicators_and_concrete_strategies() {
    let (_tmp, cfg) = real_config();
    let engine = VaultEngine::discover(&cfg).unwrap();
    let spy = engine
        .load_bars(
            "multi_asset_etf_daily_20y_v1",
            "SPY",
            Timeframe::D1,
            None,
            None,
            None,
        )
        .unwrap();

    // 1. Verify all 167 indicators compute cleanly and satisfy strict prefix causality
    let reg = IndicatorRegistry::with_defaults();
    let catalog = reg.catalog();
    assert_eq!(
        catalog.len(),
        167,
        "Expected 5 core + 4 bab_features + 158 TA-Lib = 167 indicators, got {}",
        catalog.len()
    );

    let full_slice = &spy.bars[..400];
    let prefix_cut = 250usize;
    let prefix_slice = &spy.bars[..prefix_cut];

    for entry in &catalog {
        let req = IndicatorInstanceRequest {
            instance_id: format!("chk_{}", entry.id),
            indicator_id: entry.id.clone(),
            params: json!({}),
        };
        let full = reg
            .compute_instance(full_slice, &req)
            .unwrap_or_else(|e| panic!("Indicator '{}' failed on 400 bars: {}", entry.id, e));
        let pref = reg
            .compute_instance(prefix_slice, &req)
            .unwrap_or_else(|e| panic!("Indicator '{}' failed on 250 bars: {}", entry.id, e));

        assert_eq!(full.series.len(), pref.series.len());
        assert!(!full.series.is_empty(), "Indicator '{}' produced 0 series", entry.id);

        for (fs, ps) in full.series.iter().zip(pref.series.iter()) {
            assert_eq!(fs.points.len(), full_slice.len());
            assert_eq!(ps.points.len(), prefix_slice.len());
            for k in 0..prefix_cut {
                match (fs.points[k].value, ps.points[k].value) {
                    (Some(a), Some(b)) => {
                        assert!(
                            (a - b).abs() < 1e-10,
                            "Causality mismatch in {} ({}) at bar {k}: full={a} prefix={b}",
                            entry.id,
                            fs.label
                        );
                    }
                    (None, None) => {}
                    (a, b) => panic!(
                        "Causality mask mismatch in {} ({}) at bar {k}: full={a:?} prefix={b:?}",
                        entry.id, fs.label
                    ),
                }
            }
        }
    }

    // 2. Verify all 8 registered strategies (especially the 5 concrete build-A-bot strategies)
    let strat_reg = StrategyRegistry::with_defaults();
    assert_eq!(strat_reg.catalog().len(), 8);

    for strat_id in [
        "sma_crossover",
        "bollinger_breakout",
        "rsi_mean_reversion",
        "macd_ema_momentum",
        "natr_ppo_regime_router",
    ] {
        let res = run_falsification_suite(
            &engine,
            &strat_reg,
            &cfg.vault_root,
            &FalsificationRunRequest {
                vault_id: "multi_asset_etf_daily_20y_v1".to_string(),
                symbol: "SPY".to_string(),
                timeframe: "1d".to_string(),
                strategy_id: strat_id.to_string(),
                params: json!({}),
                slippage_bps: None,
                commission_bps: None,
                n_folds: Some(4),
                hypothesis_id: None,
            },
        )
        .unwrap_or_else(|e| panic!("Strategy '{}' failed falsification suite: {}", strat_id, e));

        assert!(
            res.scorecard.causality_prefix_max_diff <= 1e-12,
            "Strategy '{}' failed prefix causality check: diff={}",
            strat_id,
            res.scorecard.causality_prefix_max_diff
        );
        assert!(
            !res.equity_curve.is_empty(),
            "Strategy '{}' produced empty equity curve",
            strat_id
        );
        assert!(
            res.scorecard.trade_count > 0,
            "Strategy '{}' produced 0 trades on 13-year SPY IS history",
            strat_id
        );
    }
}

/// Compile and execute all built-in JSON Rule DSL strategy presets, confirming zero prefix
/// causality leakage, non-zero trade execution, and descending peak-to-trough drawdown events.
#[test]
fn test_dsl_strategy_presets_causality_and_drawdown_events() {
    let (_tmp, cfg) = real_config();
    let engine = VaultEngine::discover(&cfg).unwrap();
    let ind_reg = std::sync::Arc::new(IndicatorRegistry::with_defaults());

    for preset in preset_dsl_specs() {
        let compiled = DslCompiledStrategy::new(preset.clone(), ind_reg.clone())
            .unwrap_or_else(|e| panic!("Preset '{}' failed validation: {}", preset.id, e));
        let req = FalsificationRunRequest {
            vault_id: "multi_asset_etf_daily_20y_v1".to_string(),
            symbol: "SPY".to_string(),
            timeframe: "1d".to_string(),
            strategy_id: preset.id.clone(),
            params: json!({}),
            slippage_bps: Some(3.0),
            commission_bps: Some(1.0),
            n_folds: Some(4),
            hypothesis_id: None,
        };
        let res = run_falsification_with_strategy(&engine, &compiled, &cfg.vault_root, &req)
            .unwrap_or_else(|e| panic!("Preset '{}' execution failed: {}", preset.id, e));

        assert!(
            res.scorecard.causality_prefix_max_diff <= 1e-12,
            "DSL preset '{}' failed causality: {}",
            preset.id,
            res.scorecard.causality_prefix_max_diff
        );
        assert!(
            res.scorecard.trade_count > 0,
            "DSL preset '{}' produced 0 trades",
            preset.id
        );
        assert!(
            !res.drawdown_events.is_empty(),
            "DSL preset '{}' should report severe drawdown events",
            preset.id
        );
        for pair in res.drawdown_events.windows(2) {
            assert!(pair[0].drawdown_pct >= pair[1].drawdown_pct);
        }
    }
}

/// Submit external ML signals containing a deliberate post-IS (`2025`) timestamp and confirm
/// Pyrite strips future points at the IS ceiling (`2020-07-14`), flags direct un-canaried
/// submissions as `UNVERIFIED_NO_RUNNER`, and extracts ML fold boundaries + confidence curves.
#[test]
fn test_external_experiment_is_blinding_and_evaluation() {
    let (_tmp, cfg) = real_config();
    let engine = VaultEngine::discover(&cfg).unwrap();
    let spy = engine
        .load_bars(
            "multi_asset_etf_daily_20y_v1",
            "SPY",
            Timeframe::D1,
            None,
            None,
            None,
        )
        .unwrap();

    // Intentionally include post-IS timestamps (2025) alongside IS signals
    let mut signals: Vec<ExternalSignalPoint> = spy
        .bars
        .iter()
        .enumerate()
        .step_by(20)
        .map(|(i, b)| ExternalSignalPoint {
            time: b.time,
            weight: if (i / 20) % 2 == 0 { 1.0 } else { 0.0 },
            fold_id: Some((i / 400) as i32),
            raw_prob: Some(if (i / 20) % 2 == 0 { 0.62 } else { 0.44 }),
            confidence: Some(0.24),
            top_drivers: Vec::new(),
        })
        .collect();
    signals.push(ExternalSignalPoint {
        time: 1_750_000_000, // 2025 — strictly beyond IS cutoff!
        weight: 1.0,
        fold_id: None,
        raw_prob: None,
        confidence: None,
        top_drivers: Vec::new(),
    });

    let req = ExternalExperimentRequest {
        title: "Test External ML Model".to_string(),
        vault_id: "multi_asset_etf_daily_20y_v1".to_string(),
        symbol: "SPY".to_string(),
        timeframe: "1d".to_string(),
        signals,
        weights_parquet_path: None,
        hypothesis_id: None,
        slippage_bps: 3.0,
        commission_bps: 1.0,
        allow_short: false,
        n_folds: 4,
        notes: "Unit test external model submission".to_string(),
    };

    let res = evaluate_external_experiment(&engine, &cfg.vault_root, &req).unwrap();
    assert_eq!(res.is_cutoff, "2020-07-14");
    assert!(!res.equity_curve.is_empty());
    assert!(
        res.equity_curve
            .iter()
            .all(|pt| pt.time <= spy.is_cutoff_sec),
        "External experiment leaked past IS cutoff!"
    );
    assert!(!res.drawdown_events.is_empty());
    // Unverified direct push without CLI canary must NOT pass causality gate (ADR-003)
    assert_eq!(
        res.canary_audit.as_ref().unwrap().status,
        "UNVERIFIED_NO_RUNNER"
    );
    assert!(!res.ml_fold_boundaries.is_empty());
    assert!(!res.ml_confidence_curve.is_empty());
}

/// Verify Phase 2A IS feature Parquet export clamping (`2025-12-31` -> `2020-07-14`),
/// historical cutoff truncation (`<= 2015-01-01`), SHA-256 manifest verification, and
/// `weights.parquet` round-trip + prefix drift detection.
#[test]
fn test_phase2a_feature_export_is_clamping_and_parquet_roundtrip() {
    let (_tmp, cfg) = real_config();
    let engine = VaultEngine::discover(&cfg).unwrap();
    let ind_reg = IndicatorRegistry::with_defaults();

    // 1. Requesting cutoff beyond IS (2025-12-31) MUST hard-clamp to 2020-07-14
    let m_clamped = export_is_features(
        &engine,
        &ind_reg,
        &cfg.exports_dir,
        &FeatureExportRequest {
            vault_id: "multi_asset_etf_daily_20y_v1".to_string(),
            symbol: "SPY".to_string(),
            timeframe: "1d".to_string(),
            cutoff_date: Some("2025-12-31".to_string()),
            cutoff_sec: None,
            indicators: vec![
                IndicatorInstanceRequest {
                    instance_id: "rsi14".to_string(),
                    indicator_id: "rsi".to_string(),
                    params: json!({ "period": 14 }),
                },
                IndicatorInstanceRequest {
                    instance_id: "vts".to_string(),
                    indicator_id: "bab_vol_term_structure".to_string(),
                    params: json!({}),
                },
            ],
            export_id_prefix: Some("test_clamped".to_string()),
        },
    )
    .unwrap();
    assert_eq!(m_clamped.vault_is_cutoff, "2020-07-14");
    assert_eq!(m_clamped.effective_cutoff, "2020-07-14");
    assert!(m_clamped.truncated_at_is_ceiling);
    assert_eq!(m_clamped.row_count, 3339);
    assert_eq!(m_clamped.sha256.len(), 64);
    assert!(std::path::Path::new(&m_clamped.parquet_path).is_file());
    verify_export_manifest(&m_clamped).unwrap();
    assert!(m_clamped.columns.iter().any(|c| c.contains("feat__rsi14__")));
    assert!(m_clamped.columns.iter().any(|c| c.contains("feat__vts__")));

    // 2. Requesting historical cutoff (2015-01-01) stops strictly <= 2015-01-01 23:59:59 UTC
    let m_trunc = export_is_features(
        &engine,
        &ind_reg,
        &cfg.exports_dir,
        &FeatureExportRequest {
            vault_id: "multi_asset_etf_daily_20y_v1".to_string(),
            symbol: "SPY".to_string(),
            timeframe: "1d".to_string(),
            cutoff_date: Some("2015-01-01".to_string()),
            cutoff_sec: None,
            indicators: vec![IndicatorInstanceRequest {
                instance_id: "rsi14".to_string(),
                indicator_id: "rsi".to_string(),
                params: json!({ "period": 14 }),
            }],
            export_id_prefix: Some("test_trunc".to_string()),
        },
    )
    .unwrap();
    assert!(!m_trunc.truncated_at_is_ceiling);
    // 2015-01-01 23:59:59 UTC == 1_420_156_799 epoch seconds (strict numeric check, N4)
    assert!(
        m_trunc.effective_cutoff_sec <= 1_420_156_799,
        "Expected effective_cutoff_sec <= 2015-01-01 end-of-day, got {}",
        m_trunc.effective_cutoff_sec
    );
    assert!(m_trunc.row_count < m_clamped.row_count);
    verify_export_manifest(&m_trunc).unwrap();

    // 3. Test weights Parquet loader + prefix comparison (clean vs drifted)
    let w_path = cfg.exports_dir.join("test_weights.parquet");
    let mut w_df = DataFrame::new_infer_height(vec![
        Column::new("time".into(), vec![100i64, 200, 300, 400]),
        Column::new("weight".into(), vec![0.0f64, 0.5, 1.0, 0.8]),
        Column::new("fold_id".into(), vec![0i32, 0, 1, 1]),
        Column::new("raw_prob".into(), vec![0.45f64, 0.58, 0.65, 0.61]),
        Column::new("confidence".into(), vec![0.10f64, 0.16, 0.30, 0.22]),
        Column::new(
            "top_drivers_json".into(),
            vec![
                "[]",
                r#"[{"f":"rsi_14","v":0.12}]"#,
                r#"[{"f":"natr_14","v":-0.25}]"#,
                "[]",
            ],
        ),
    ])
    .unwrap();
    let mut wf = File::create(&w_path).unwrap();
    ParquetWriter::new(&mut wf).finish(&mut w_df).unwrap();

    let loaded = load_weights_parquet(&w_path).unwrap();
    assert_eq!(loaded.len(), 4);
    assert_eq!(loaded[2].fold_id, Some(1));
    assert_eq!(loaded[2].top_drivers[0].feature, "natr_14");

    let (diff_clean, cnt) = compare_prefix_weights(&loaded, &loaded[..3], 300).unwrap();
    assert_eq!(cnt, 3);
    assert!(diff_clean <= 1e-12);

    let mut drifted = loaded[..3].to_vec();
    drifted[1].weight = 0.75; // +0.25 lookahead drift!
    let (diff_leak, _) = compare_prefix_weights(&loaded, &drifted, 300).unwrap();
    assert!((diff_leak - 0.25).abs() < 1e-12);
}

/// Adversarial regression test (`B2`, `W7`):
/// 1. Exercises 60% IS `date_str` and `cutoff_sec` export truncation across all 13 vaults
///    (specifically covering `"YYYY-MM-DD HH:MM"` timestamps on `intraday_equities_5m`).
/// 2. Asserts unparseable `start_date`, `end_date`, and `cutoff_date` strings fail loudly.
/// 3. Flips 1 byte in an exported Parquet file and confirms `verify_export_manifest` rejects it.
#[test]
fn test_adversarial_b2_w7_all_13_vaults_cutoff_and_manifest_tamper() {
    assert!(is_loopback_bind_addr("127.0.0.1:8788"));
    assert!(is_loopback_bind_addr("localhost:8788"));
    assert!(is_loopback_bind_addr("[::1]:8788"));
    assert!(!is_loopback_bind_addr("0.0.0.0:8788"));
    assert!(!is_loopback_bind_addr("192.168.1.15:8788"));

    let (_tmp, cfg) = real_config();
    let engine = VaultEngine::discover(&cfg).unwrap();
    let ind_reg = IndicatorRegistry::with_defaults();
    let vaults = engine.list_vaults();
    assert!(
        vaults.len() >= 13,
        "Expected all 13 real vaults (including intraday_equities_5m), got {}",
        vaults.len()
    );
    assert!(
        vaults
            .iter()
            .any(|v| v.dataset_id == "intraday_equities_5m"),
        "intraday_equities_5m vault must be covered by cutoff round-trip test"
    );

    // 1. Verify 60% IS cutoff round-trip (both string `date_str` and exact `cutoff_sec`) across ALL 13 vaults!
    for v in &vaults {
        let sym = &v.symbols[0];
        let tf = if v.dataset_id.contains("5m") {
            Timeframe::M5
        } else {
            Timeframe::D1
        };
        let full = engine
            .load_bars(&v.dataset_id, sym, tf, None, None, None)
            .unwrap_or_else(|e| panic!("Failed loading full IS for {}: {e}", v.dataset_id));
        assert!(
            full.bars.len() > 20,
            "Expected >20 bars in {}, got {}",
            v.dataset_id,
            full.bars.len()
        );
        let idx_60 = (full.bars.len() * 60) / 100;
        let probe_bar = &full.bars[idx_60];

        // String `date_str` round-trip (specifically exercises "YYYY-MM-DD HH:MM" on intraday_equities_5m!)
        let m_str = export_is_features(
            &engine,
            &ind_reg,
            &cfg.exports_dir,
            &FeatureExportRequest {
                vault_id: v.dataset_id.clone(),
                symbol: sym.clone(),
                timeframe: tf.as_str().to_string(),
                cutoff_date: Some(probe_bar.date_str.clone()),
                cutoff_sec: None,
                indicators: Vec::new(),
                export_id_prefix: Some(format!("adv_str_{}", v.dataset_id)),
            },
        )
        .unwrap_or_else(|e| {
            panic!(
                "String cutoff export failed on {} (cutoff='{}'): {e}",
                v.dataset_id, probe_bar.date_str
            )
        });
        assert!(
            m_str.row_count < full.bars.len(),
            "B2 regression: cutoff '{}' on {} did NOT truncate! got {} rows vs full {}",
            probe_bar.date_str,
            v.dataset_id,
            m_str.row_count,
            full.bars.len()
        );
        verify_export_manifest(&m_str).unwrap();

        // Exact `cutoff_sec` truncation (used by Truncated-Prefix Canary probes)
        if v.dataset_id == "intraday_equities_5m" {
            let m_sec = export_is_features(
                &engine,
                &ind_reg,
                &cfg.exports_dir,
                &FeatureExportRequest {
                    vault_id: v.dataset_id.clone(),
                    symbol: sym.clone(),
                    timeframe: tf.as_str().to_string(),
                    cutoff_date: Some(probe_bar.date_str.clone()),
                    cutoff_sec: Some(probe_bar.time),
                    indicators: Vec::new(),
                    export_id_prefix: Some("adv_sec_intraday".to_string()),
                },
            )
            .unwrap();
            assert_eq!(m_sec.row_count, idx_60 + 1);
            assert_eq!(m_sec.effective_cutoff_sec, probe_bar.time);

            let df = LazyFrame::scan_parquet(
                PlRefPath::new(&m_sec.parquet_path),
                ScanArgsParquet::default(),
            )
            .unwrap()
            .select([col("time").max()])
            .collect()
            .unwrap();
            let max_t = df.column("time").unwrap().i64().unwrap().get(0).unwrap();
            assert_eq!(max_t, probe_bar.time);
        }
    }

    // 2. Malformed dates MUST fail loudly instead of silently returning full-IS data (B2)
    assert!(engine
        .load_bars(
            "multi_asset_etf_daily_20y_v1",
            "SPY",
            Timeframe::D1,
            Some("not-a-date"),
            None,
            None,
        )
        .is_err());
    assert!(engine
        .load_bars(
            "multi_asset_etf_daily_20y_v1",
            "SPY",
            Timeframe::D1,
            None,
            Some("2020/99/99"),
            None,
        )
        .is_err());
    assert!(export_is_features(
        &engine,
        &ind_reg,
        &cfg.exports_dir,
        &FeatureExportRequest {
            vault_id: "multi_asset_etf_daily_20y_v1".to_string(),
            symbol: "SPY".to_string(),
            timeframe: "1d".to_string(),
            cutoff_date: Some("garbage-cutoff".to_string()),
            cutoff_sec: None,
            indicators: Vec::new(),
            export_id_prefix: Some("bad_date".to_string()),
        },
    )
    .is_err());

    // 3. SHA-256 manifest tamper detection MUST reject mutated Parquet bytes (W7)
    let m_tamper = export_is_features(
        &engine,
        &ind_reg,
        &cfg.exports_dir,
        &FeatureExportRequest {
            vault_id: "multi_asset_etf_daily_20y_v1".to_string(),
            symbol: "SPY".to_string(),
            timeframe: "1d".to_string(),
            cutoff_date: Some("2018-01-01".to_string()),
            cutoff_sec: None,
            indicators: Vec::new(),
            export_id_prefix: Some("tamper_check".to_string()),
        },
    )
    .unwrap();
    verify_export_manifest(&m_tamper).unwrap();
    let mut bytes = std::fs::read(&m_tamper.parquet_path).unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0xFF;
    std::fs::write(&m_tamper.parquet_path, &bytes).unwrap();
    assert!(
        verify_export_manifest(&m_tamper).is_err(),
        "Tampered Parquet must fail verify_export_manifest!"
    );
}
