use crate::falsification::stats::{array_split_ranges, sample_moments_biased};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalkForwardFold {
    pub fold_index: usize,
    pub train_start_sec: i64,
    pub train_end_sec: i64,
    pub test_start_sec: i64,
    pub test_end_sec: i64,
    pub test_start_date: String,
    pub test_end_date: String,
    pub n_test_bars: usize,
    pub test_sharpe_ann: f64,
    pub test_return: f64,
    pub test_max_drawdown: f64,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegimeBlock {
    pub block_index: usize,
    pub start_date: String,
    pub end_date: String,
    pub n_bars: usize,
    pub total_return: f64,
    pub sharpe_ann: f64,
    pub max_drawdown: f64,
    pub positive_share: f64,
}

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

pub fn compute_return_and_dd(returns: &[f64]) -> (f64, f64) {
    let mut eq = 1.0f64;
    let mut peak = 1.0f64;
    let mut max_dd = 0.0f64;
    for &r in returns {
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
