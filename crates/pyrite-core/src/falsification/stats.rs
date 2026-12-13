#![allow(clippy::excessive_precision)]
use std::f64::consts::{E, FRAC_1_SQRT_2, PI};

// Kept identical to build-A-bot Python reference constant for bit-level DSR parity.
#[allow(clippy::approx_constant)]
pub const EULER_MASCHERONI: f64 = 0.5772156649015329;
pub const MIN_TRIALS_FOR_EMPIRICAL_VAR: usize = 5;

/// Standard normal probability density function phi(x).
pub fn norm_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * PI).sqrt()
}

/// High-precision error function erf(x) (Abramowitz & Stegun / Cody Chebyshev-grade accuracy < 1.5e-15).
/// Uses a clean Sun/glibc-grade rational approximation accurate to full IEEE-754 f64 precision.
pub fn erf_f64(x: f64) -> f64 {
    if !x.is_finite() {
        if x.is_nan() {
            return f64::NAN;
        }
        return if x > 0.0 { 1.0 } else { -1.0 };
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax < 1e-15 {
        return x * (2.0 / PI.sqrt());
    }
    if ax > 6.0 {
        return sign;
    }

    // Standard Cody (1969) rational approximation for erf / erfc (accuracy ~1e-16)
    if ax <= 0.46875 {
        let z = ax * ax;
        const A: [f64; 5] = [
            3.16112374387056560e+00,
            1.13864154151050156e+02,
            3.77485237685302021e+02,
            3.20937758913846947e+03,
            1.85777706184603153e-01,
        ];
        const B: [f64; 4] = [
            2.36012909523441209e+01,
            2.44024637934444173e+02,
            1.28261652607737228e+03,
            2.84423683343917062e+03,
        ];
        let mut xnum = A[4] * z;
        let mut xden = z;
        for i in 0..3 {
            xnum = (xnum + A[i]) * z;
            xden = (xden + B[i]) * z;
        }
        let res = ax * (xnum + A[3]) / (xden + B[3]);
        return sign * res;
    }

    let erfc_val = if ax <= 4.0 {
        const C: [f64; 9] = [
            5.64188496988670089e-01,
            8.88314979438837594e+00,
            6.61191906371416295e+01,
            2.98635138197400131e+02,
            8.81952221241769090e+02,
            1.71204761263407058e+03,
            2.05107837782607147e+03,
            1.23033935479799725e+03,
            2.15311535474403846e-08,
        ];
        const D: [f64; 8] = [
            1.57449261107098347e+01,
            1.17693950891312499e+02,
            5.37181101862009858e+02,
            1.62138957456669019e+03,
            3.29079923573345963e+03,
            4.36261909014324716e+03,
            3.43936767414372164e+03,
            1.23033935480374942e+03,
        ];
        let mut xnum = C[8] * ax;
        let mut xden = ax;
        for i in 0..7 {
            xnum = (xnum + C[i]) * ax;
            xden = (xden + D[i]) * ax;
        }
        let r = (xnum + C[7]) / (xden + D[7]);
        let ysq = (ax * 16.0).floor() / 16.0;
        let del = (ax - ysq) * (ax + ysq);
        (-ysq * ysq).exp() * (-del).exp() * r
    } else {
        const P: [f64; 6] = [
            3.05326634961232344e-01,
            3.60344899949804439e-01,
            1.25781726111229246e-01,
            1.60837851487422766e-02,
            6.58749161529837803e-04,
            1.63153871373020978e-02,
        ];
        const Q: [f64; 5] = [
            2.56852019228982242e+00,
            1.87295284992346047e+00,
            5.27905102951428412e-01,
            6.05183413124413191e-02,
            2.33520497626869185e-03,
        ];
        let z = 1.0 / (ax * ax);
        let mut xnum = P[5] * z;
        let mut xden = z;
        for i in 0..4 {
            xnum = (xnum + P[i]) * z;
            xden = (xden + Q[i]) * z;
        }
        let r = z * (xnum + P[4]) / (xden + Q[4]);
        let r2 = (1.0 / PI.sqrt() - r) / ax;
        let ysq = (ax * 16.0).floor() / 16.0;
        let del = (ax - ysq) * (ax + ysq);
        (-ysq * ysq).exp() * (-del).exp() * r2
    };

    sign * (1.0 - erfc_val)
}

/// Standard normal CDF Phi(z).
pub fn norm_cdf(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    0.5 * (1.0 + erf_f64(z * FRAC_1_SQRT_2))
}

/// Standard normal inverse CDF Phi^-1(p) via Acklam's rational approximation + 2 Halley refinements (< 1e-15).
pub fn norm_ppf(p: f64) -> f64 {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        if p == 0.0 {
            return f64::NEG_INFINITY;
        }
        if p == 1.0 {
            return f64::INFINITY;
        }
        return f64::NAN;
    }

    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];

    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // Halley refinement for < 1e-15 accuracy
    for _ in 0..2 {
        let err = norm_cdf(x) - p;
        let pdf = norm_pdf(x);
        if pdf > 0.0 {
            let u = err / pdf;
            x -= u / (1.0 + 0.5 * x * u);
        }
    }
    x
}

/// Exact match to `build-A-bot/src/lab/stats.py:expected_max_sharpe`.
pub fn expected_max_sharpe(n_trials: usize, var_sr: f64) -> f64 {
    if n_trials <= 1 {
        return 0.0;
    }
    let nf = n_trials as f64;
    let sd = var_sr.max(0.0).sqrt();
    let inv_n = norm_ppf(1.0 - 1.0 / nf);
    let inv_ne = norm_ppf(1.0 - 1.0 / (nf * E));
    sd * ((1.0 - EULER_MASCHERONI) * inv_n + EULER_MASCHERONI * inv_ne)
}

/// Exact match to `build-A-bot/src/lab/stats.py:deflated_sharpe_ratio`.
pub fn deflated_sharpe_ratio(
    sr_hat: f64,
    n_trials: usize,
    n_obs: usize,
    skew: f64,
    kurt: f64,
    var_sr: Option<f64>,
) -> f64 {
    if !(sr_hat.is_finite() && skew.is_finite() && kurt.is_finite()) {
        return f64::NAN;
    }
    if n_obs < 2 || n_trials < 1 {
        return f64::NAN;
    }
    let v_sr = var_sr.unwrap_or(1.0 / (n_obs as f64));
    let sr0 = expected_max_sharpe(n_trials, v_sr);
    let corr = (1.0 - skew * sr_hat + ((kurt - 1.0) / 4.0) * sr_hat * sr_hat).max(1e-12);
    let z = (sr_hat - sr0) * ((n_obs as f64 - 1.0).sqrt()) / corr.sqrt();
    norm_cdf(z)
}

/// Exact match to `build-A-bot/src/lab/ledger.py:_effective_var_sr`.
pub fn effective_var_sr(srs: &[f64], n_obs: usize) -> (Option<f64>, f64, f64) {
    let theoretical_null_var = 1.0 / ((n_obs.max(2) - 1) as f64);
    let k = srs.len();
    let empirical_var = if k >= 2 {
        let mean_sr: f64 = srs.iter().sum::<f64>() / (k as f64);
        let sq: f64 = srs.iter().map(|&x| (x - mean_sr).powi(2)).sum();
        Some(sq / ((k - 1) as f64))
    } else {
        None
    };

    let var_eff = match empirical_var {
        Some(ev) if k >= MIN_TRIALS_FOR_EMPIRICAL_VAR => ev.max(theoretical_null_var),
        _ => theoretical_null_var,
    };
    (empirical_var, theoretical_null_var, var_eff)
}

/// Exact match to `build-A-bot/src/lab/stats.py:hlz_haircut_sharpe`.
pub fn hlz_haircut_sharpe(
    sr_hat: f64,
    n_trials: usize,
    skew: f64,
    kurt: f64,
    n_obs: usize,
) -> f64 {
    if n_trials < 1 {
        return sr_hat;
    }
    let n = n_obs.max(2);
    let z = norm_ppf(1.0 - 1.0 / (2.0 * (n_trials as f64)));
    let numer = (1.0 - skew * sr_hat + ((kurt - 1.0) / 4.0) * sr_hat * sr_hat).max(1e-12);
    let se = (numer / ((n - 1) as f64)).sqrt();
    sr_hat - z * se
}

/// Biased sample skewness and Pearson kurtosis (Normal = 3.0), matching
/// `scipy.stats.skew(arr, bias=True)` and `scipy.stats.kurtosis(arr, fisher=False, bias=True)`.
pub fn sample_moments_biased(arr: &[f64]) -> (f64, f64, f64, f64) {
    let n = arr.len();
    if n < 2 {
        return (0.0, 0.0, 0.0, 3.0);
    }
    let nf = n as f64;
    let mean = arr.iter().sum::<f64>() / nf;
    let mut m2_sum = 0.0;
    let mut m3_sum = 0.0;
    let mut m4_sum = 0.0;
    for &x in arr {
        let d = x - mean;
        let d2 = d * d;
        m2_sum += d2;
        m3_sum += d2 * d;
        m4_sum += d2 * d2;
    }
    let std_ddof1 = (m2_sum / ((n - 1) as f64)).sqrt();
    let m2 = m2_sum / nf;
    if m2 <= 1e-30 {
        return (mean, std_ddof1, 0.0, 3.0);
    }
    let m3 = m3_sum / nf;
    let m4 = m4_sum / nf;
    let skew = m3 / m2.powf(1.5);
    let kurt = m4 / (m2 * m2);
    (
        mean,
        std_ddof1,
        if skew.is_finite() { skew } else { 0.0 },
        if kurt.is_finite() { kurt } else { 3.0 },
    )
}

fn plain_sharpe(vals: &[f64]) -> f64 {
    let mut sum = 0.0;
    let mut cnt = 0usize;
    for &v in vals {
        if v.is_finite() {
            sum += v;
            cnt += 1;
        }
    }
    if cnt < 2 {
        return f64::NAN;
    }
    let mean = sum / (cnt as f64);
    let mut sq = 0.0;
    for &v in vals {
        if v.is_finite() {
            let d = v - mean;
            sq += d * d;
        }
    }
    let sd = (sq / ((cnt - 1) as f64)).sqrt();
    if !sd.is_finite() || sd <= 0.0 {
        return f64::NAN;
    }
    mean / sd
}

fn rankdata_average_ascending(vals: &[f64]) -> Vec<f64> {
    let n = vals.len();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));
    let mut ranks = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && vals[idx[j]] == vals[idx[i]] {
            j += 1;
        }
        // 1-based average rank for [i..j)
        let avg_rank = ((i + 1) + j) as f64 / 2.0;
        for k in i..j {
            ranks[idx[k]] = avg_rank;
        }
        i = j;
    }
    ranks
}

fn combinations(n: usize, k: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut cur = Vec::with_capacity(k);
    fn dfs(start: usize, n: usize, k: usize, cur: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if cur.len() == k {
            out.push(cur.clone());
            return;
        }
        let rem = k - cur.len();
        for i in start..=(n - rem) {
            cur.push(i);
            dfs(i + 1, n, k, cur, out);
            cur.pop();
        }
    }
    if k <= n {
        dfs(0, n, k, &mut cur, &mut out);
    }
    out
}

/// Exact port of `build-A-bot/src/lab/stats.py:cscv_pbo`.
/// `columns` is a slice of N strategies, each having T daily log-returns.
pub fn cscv_pbo(columns: &[Vec<f64>], s_blocks: usize) -> f64 {
    let n_strats = columns.len();
    if n_strats == 0 {
        return f64::NAN;
    }
    let t_len = columns.iter().map(|c| c.len()).min().unwrap_or(0);
    if n_strats < 2 || t_len < s_blocks * 2 {
        return 0.5;
    }
    if !s_blocks.is_multiple_of(2) || s_blocks < 2 {
        return f64::NAN;
    }

    // Degenerate check: every strategy identical to column 0
    let mut all_identical = true;
    'outer: for j in 1..n_strats {
        for t in 0..t_len {
            if (columns[j][t] - columns[0][t]).abs() > 1e-12 {
                all_identical = false;
                break 'outer;
            }
        }
    }
    if all_identical {
        return 0.5;
    }

    let edges: Vec<usize> = (0..=s_blocks)
        .map(|i| ((i as f64) * (t_len as f64) / (s_blocks as f64)) as usize)
        .collect();
    let half = s_blocks / 2;
    let combos = combinations(s_blocks, half);

    let mut lambdas = Vec::with_capacity(combos.len());
    let mut train_buf = Vec::with_capacity(t_len);
    let mut test_buf = Vec::with_capacity(t_len);

    for combo in combos {
        let mut is_train = vec![false; s_blocks];
        for &b in &combo {
            is_train[b] = true;
        }

        let mut train_sr = vec![f64::NAN; n_strats];
        let mut test_sr = vec![f64::NAN; n_strats];

        for j in 0..n_strats {
            train_buf.clear();
            test_buf.clear();
            let col_j = &columns[j];
            for b in 0..s_blocks {
                let slice = &col_j[edges[b]..edges[b + 1]];
                if is_train[b] {
                    train_buf.extend_from_slice(slice);
                } else {
                    test_buf.extend_from_slice(slice);
                }
            }
            train_sr[j] = plain_sharpe(&train_buf);
            test_sr[j] = plain_sharpe(&test_buf);
        }

        let mut best_idx: Option<usize> = None;
        let mut best_val = f64::NEG_INFINITY;
        for (j, &sr) in train_sr.iter().enumerate() {
            if sr.is_finite() && sr > best_val {
                best_val = sr;
                best_idx = Some(j);
            }
        }
        let Some(n_star) = best_idx else {
            continue;
        };

        let finite_test: Vec<f64> = test_sr
            .iter()
            .map(|&v| if v.is_finite() { v } else { f64::NEG_INFINITY })
            .collect();
        let ranks = rankdata_average_ascending(&finite_test);
        let omega = (ranks[n_star] / ((n_strats as f64) + 1.0)).clamp(1e-10, 1.0 - 1e-10);
        let lam = (omega / (1.0 - omega)).ln().clamp(-10.0, 10.0);
        lambdas.push(lam);
    }

    if lambdas.is_empty() {
        return f64::NAN;
    }
    let neg_count = lambdas.iter().filter(|&&l| l < 0.0).count();
    (neg_count as f64) / (lambdas.len() as f64)
}

/// Exact port of `build-A-bot/src/lab/falsification.py:_compute_matrix_pbo`.
pub fn compute_matrix_pbo(arrays: &[Vec<f64>], symmetric_negatives: bool) -> f64 {
    let min_t = arrays.iter().map(|a| a.len()).min().unwrap_or(0);
    if min_t < 16 || arrays.is_empty() {
        return 0.5;
    }
    let mut cols: Vec<Vec<f64>> = arrays
        .iter()
        .map(|a| a[a.len() - min_t..].to_vec())
        .collect();
    if symmetric_negatives {
        let negs: Vec<Vec<f64>> = cols
            .iter()
            .map(|c| c.iter().map(|&x| -x).collect())
            .collect();
        cols.extend(negs);
    }
    let s_blocks = if min_t >= 32 { 8 } else { 4 };
    cscv_pbo(&cols, s_blocks)
}

/// Splits length `n` into `n_blocks` slices identically to `numpy.array_split`.
pub fn array_split_ranges(n: usize, n_blocks: usize) -> Vec<(usize, usize)> {
    if n_blocks == 0 {
        return Vec::new();
    }
    let base = n / n_blocks;
    let rem = n % n_blocks;
    let mut ranges = Vec::with_capacity(n_blocks);
    let mut start = 0;
    for i in 0..n_blocks {
        let len = base + if i < rem { 1 } else { 0 };
        ranges.push((start, start + len));
        start += len;
    }
    ranges
}

/// Exact port of `build-A-bot/src/lab/falsification.py:_compute_regime_concentration`.
pub fn calendar_regime_concentration(returns: &[f64], n_blocks: usize) -> f64 {
    if returns.len() < n_blocks || n_blocks == 0 {
        return 1.0;
    }
    let ranges = array_split_ranges(returns.len(), n_blocks);
    let pos_sums: Vec<f64> = ranges
        .into_iter()
        .map(|(s, e)| returns[s..e].iter().sum::<f64>().max(0.0))
        .collect();
    let total_pos: f64 = pos_sums.iter().sum();
    if total_pos <= 1e-12 {
        return 1.0;
    }
    let max_pos = pos_sums
        .into_iter()
        .fold(0.0f64, |acc, v| acc.max(v));
    max_pos / total_pos
}
