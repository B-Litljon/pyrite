//! Purged expanding-window walk-forward fold evaluation and chronological calendar regime blocks.
//!
//! # Plain-English Role
//! Full-sample Sharpe ratios can hide severe temporal decay—for instance, a strategy that made 100%
//! of its money in 2008–2011 and bled slowly for the next decade. This module decomposes an in-sample
//! net-return stream into purged expanding-window walk-forward folds and contiguous calendar regime
//! blocks so the UI scorecard immediately surfaces era-by-era consistency.
//!
//! # Exact Mechanism
//! - `evaluate_walk_forward_folds`: Reserves the initial 20% (`>= 10` bars) of the evaluated IS stream
//!   as the expanding training base, splits the remaining 80% into `2..=8` balanced test folds via
//!   `array_split_ranges`, inserts a `purge_bars` buffer before each fold's `test_start_sec` to mark
//!   the non-overlapping `train_end_sec`, and marks a fold `passed` when `test_sharpe_ann > 0.0`.
//! - `evaluate_regime_blocks`: Splits the return stream into `n_blocks` equal chronological eras and
//!   computes each block's compounded return, annualized Sharpe, max drawdown, and `positive_share`
//!   of total positive era gains.

use crate::falsification::stats::{array_split_ranges, sample_moments_biased};
use serde::{Deserialize, Serialize};

/// Performance summary for a single purged expanding-window walk-forward test fold inside the IS window.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalkForwardFold {
    /// 1-based sequential fold index (`1..=n_folds`).
    pub fold_index: usize,
    /// UTC Unix epoch seconds at the start of the expanding training window.
    pub train_start_sec: i64,
    /// UTC Unix epoch seconds at the purged end of the expanding training window.
    pub train_end_sec: i64,
    /// UTC Unix epoch seconds at the start of this fold's out-of-train test slice.
    pub test_start_sec: i64,
    /// UTC Unix epoch seconds at the final bar of this fold's test slice.
    pub test_end_sec: i64,
    /// Formatted date label (`<YYYY-MM-DD>`) for `test_start_sec`.
    pub test_start_date: String,
    /// Formatted date label (`<YYYY-MM-DD>`) for `test_end_sec`.
    pub test_end_date: String,
    /// Number of evaluated return observations in this test fold.
    pub n_test_bars: usize,
    /// Annualized Sharpe ratio achieved on this fold's test slice.
    pub test_sharpe_ann: f64,
    /// Compounded total return fraction (`eq - 1.0`) over this fold's test slice.
    pub test_return: f64,
    /// Peak-to-trough maximum drawdown fraction (`0.0..=1.0`) within this fold's test slice.
    pub test_max_drawdown: f64,
    /// `true` when `test_sharpe_ann > 0.0`.
    pub passed: bool,
}

/// Performance and profit-concentration summary for one chronological calendar block of the IS timeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegimeBlock {
    /// 1-based chronological block index (`1..=n_blocks`).
    pub block_index: usize,
    /// Formatted start date (`<YYYY-MM-DD>`) of the block.
    pub start_date: String,
    /// Formatted end date (`<YYYY-MM-DD>`) of the block.
    pub end_date: String,
    /// Number of bar observations inside the block.
    pub n_bars: usize,
    /// Compounded net return fraction (`eq - 1.0`) inside the block.
    pub total_return: f64,
    /// Annualized Sharpe ratio inside the block.
    pub sharpe_ann: f64,
    /// Maximum peak-to-trough drawdown fraction (`0.0..=1.0`) inside the block.
    pub max_drawdown: f64,
    /// Share (`0.0..=1.0`) of total positive block-summed returns contributed by this block.
    pub positive_share: f64,
}

/// Partition an IS return stream into `n_folds` (`clamped to 2..=8`) purged expanding-window test folds.
pub fn evaluate_walk_forward_folds(
    returns: &[f64],
    dates_sec: &[i64],
    date_labels: &[String],
    periods_per_year: f64,
    n_folds: usize,
    purge_bars: usize,
) -> Vec<WalkForwardFold> {
    let k_len = returns.len();
    let n_folds = n_folds.clamp(2, 8);
    if k_len < n_folds * 10 || dates_sec.len() < k_len || date_labels.len() < k_len {
        return Vec::new();
    }

    // Reserve initial 20% as expanding train base, partition remaining 80% into n_folds contiguous test folds
    let base_train = (k_len / 5).max(10);
    let test_pool = k_len.saturating_sub(base_train);
    if test_pool < n_folds * 5 {
        return Vec::new();
    }

    let ranges = array_split_ranges(test_pool, n_folds);
    let mut folds = Vec::with_capacity(n_folds);

    for (idx, (rel_s, rel_e)) in ranges.into_iter().enumerate() {
        let test_s = base_train + rel_s;
        let test_e = base_train + rel_e;
        if test_e <= test_s + 2 {
            continue;
        }
        // Cap effective purge at `test_s / 2` so short series never collapse the expanding training window to 0 bars.
        let train_end_idx = test_s.saturating_sub(purge_bars.min(test_s / 2)).max(1) - 1;
        let slice = &returns[test_s..test_e];
        let (mean, std_ddof1, _, _) = sample_moments_biased(slice);
        let sr_ann = if std_ddof1 > 1e-12 && std_ddof1.is_finite() {
            (mean / std_ddof1) * periods_per_year.sqrt()
        } else {
            0.0
        };
        let (tot_ret, max_dd) = compute_return_and_dd(slice);

        folds.push(WalkForwardFold {
            fold_index: idx + 1,
            train_start_sec: dates_sec[0],
            train_end_sec: dates_sec[train_end_idx],
            test_start_sec: dates_sec[test_s],
            test_end_sec: dates_sec[test_e - 1],
            test_start_date: date_labels[test_s].clone(),
            test_end_date: date_labels[test_e - 1].clone(),
            n_test_bars: test_e - test_s,
            test_sharpe_ann: sr_ann,
            test_return: tot_ret,
            test_max_drawdown: max_dd,
            passed: sr_ann > 0.0,
        });
    }

    folds
}

/// Partition an IS return stream into `n_blocks` equal calendar blocks and compute per-era Sharpe, drawdown, and profit concentration.
pub fn evaluate_regime_blocks(
    returns: &[f64],
    date_labels: &[String],
    periods_per_year: f64,
    n_blocks: usize,
) -> Vec<RegimeBlock> {
    let k_len = returns.len();
    if k_len < n_blocks || n_blocks == 0 || date_labels.len() < k_len {
        return Vec::new();
    }
    let ranges = array_split_ranges(k_len, n_blocks);
    let pos_sums: Vec<f64> = ranges
        .iter()
        .map(|&(s, e)| returns[s..e].iter().sum::<f64>().max(0.0))
        .collect();
    let total_pos: f64 = pos_sums.iter().sum();

    let mut out = Vec::with_capacity(n_blocks);
    for (idx, (s, e)) in ranges.into_iter().enumerate() {
        let slice = &returns[s..e];
        let (mean, std_ddof1, _, _) = sample_moments_biased(slice);
        let sr_ann = if std_ddof1 > 1e-12 && std_ddof1.is_finite() {
            (mean / std_ddof1) * periods_per_year.sqrt()
        } else {
            0.0
        };
        let (tot_ret, max_dd) = compute_return_and_dd(slice);
        let share = if total_pos > 1e-12 {
            pos_sums[idx] / total_pos
        } else {
            0.0
        };
        out.push(RegimeBlock {
            block_index: idx + 1,
            start_date: date_labels[s].clone(),
            end_date: date_labels[e - 1].clone(),
            n_bars: e - s,
            total_return: tot_ret,
            sharpe_ann: sr_ann,
            max_drawdown: max_dd,
            positive_share: share,
        });
    }
    out
}

/// Compound a slice of simple period returns into `(total_return, max_drawdown)` fractions.
pub fn compute_return_and_dd(returns: &[f64]) -> (f64, f64) {
    let mut eq = 1.0f64;
    let mut peak = 1.0f64;
    let mut max_dd = 0.0f64;
    for &r in returns {
        // Floor single-step wealth multiplier at `1e-9` so extreme synthetic `-100%+` shocks stay finite.
        let step = (1.0 + r).max(1e-9);
        eq *= step;
        if eq > peak {
            peak = eq;
        }
        let dd = 1.0 - eq / peak;
        if dd > max_dd {
            max_dd = dd;
        }
    }
    ((eq - 1.0).max(-1.0), max_dd)
}
