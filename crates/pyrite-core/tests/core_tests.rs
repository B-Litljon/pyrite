use chrono::NaiveDate;
use polars::prelude::*;
use pyrite_core::artifacts::{list_artifacts, load_artifact};
use pyrite_core::blinding::{count_oos_audit_entries, OosOverride, VaultTier};
use pyrite_core::config::PyriteConfig;
use pyrite_core::falsification::runner::{run_falsification_suite, FalsificationRunRequest};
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

fn real_config() -> PyriteConfig {
    let tmp = TempDir::new().unwrap();
    let root = tmp.keep();
    let bab_root = std::env::var("PYRITE_BAB_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default())
                .join("mystuf/development/build-A-bot")
        });
    let vault_root = std::env::var("PYRITE_VAULT_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/mnt/storage/mystuf/oos_vault/build-A-bot"));
    PyriteConfig::for_testing(root, bab_root, vault_root)
}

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

#[test]
fn test_real_vaults_loading_and_polars_resampling() {
    let cfg = real_config();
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

#[test]
fn test_five_indicators_stack_and_prefix_causality() {
    let cfg = real_config();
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
    assert_eq!(reg.catalog().len(), 5);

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

#[test]
fn test_reference_strategies_match_build_a_bot_trial_ledger() {
    let cfg = real_config();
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
