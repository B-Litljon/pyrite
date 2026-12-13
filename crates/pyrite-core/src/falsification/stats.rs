#![allow(clippy::excessive_precision)]
//! Multiple-testing and backtest-overfitting statistics (DSR, HLZ haircut, CSCV PBO, and regime concentration).
//!
//! # Plain-English Role
//! Run enough strategy variations or parameter sweeps on finite market history and you are virtually
//! guaranteed to find a 1.5+ Sharpe ratio by pure chance. This module implements the peer-reviewed
//! statistical corrections from Bailey, Borwein, López de Prado, and Harvey-Liu-Zhu that penalize a
//! backtest for how many trials were searched, how fat-tailed or skewed its returns are, whether an
//! in-sample winner degrades across combinatorial time-block splits, and whether all profits came from
//! a single lucky calendar era.
//!
//! # Exact Mechanism
//! 1. **Self-Contained `f64` Normal Distribution (`norm_pdf`, `erf_f64`, `norm_cdf`, `norm_ppf`)**:
//!    Cody (1969) rational `erf`/`erfc` approximations plus Acklam's inverse normal approximation
//!    refined with two third-order Halley steps (`< 1.5e-15` relative error), ensuring bit-level
//!    parity with `scipy.stats.norm` in `build-A-bot` without linking external C math libraries.
//! 2. **Deflated Sharpe Ratio (`expected_max_sharpe`, `effective_var_sr`, `deflated_sharpe_ratio`)**:
//!    Uses Extreme Value Theory (Euler-Mascheroni Gumbel asymptotic maximum) to estimate the expected
//!    maximum Sharpe ratio `SR_0` among `N` independent selection trials of variance `Var[SR]`, scales
//!    by Mertens' non-normal standard error `sqrt((1 - skew * SR + ((kurt - 1)/4) * SR^2) / (T - 1))`,
//!    and returns `Phi(z) in [0, 1]` (Pyrite's DSR kill gate requires `DSR >= 0.95`).
//! 3. **CSCV Probability of Backtest Overfitting (`cscv_pbo`, `compute_matrix_pbo`)**:
//!    Splits `T` aligned log-return observations across `M` candidate variants (augmented with `-R`
//!    symmetric negatives when `symmetric_negatives == true`) into `S = 8` (`T >= 32`) or `S = 4`
//!    chronological blocks, evaluates every `C(S, S/2)` (`70` for `S = 8`) balanced train/test split,
//!    picks each training split's top Sharpe column `n*`, maps its OOS relative rank `omega` to logit
//!    `lambda = ln(omega / (1 - omega))`, and returns `P(lambda < 0)` (gate requires `PBO <= 0.25`).
//! 4. **Calendar Regime Concentration (`array_split_ranges`, `calendar_regime_concentration`)**:
//!    Splits returns into `n_blocks` equal eras and computes `max_b(max(0, sum_{t in b} r_t)) / sum_b(max(0, sum_{t in b} r_t))`
//!    so strategies earning `> 60%` of positive gains in a single regime block are falsified.

use std::f64::consts::{E, FRAC_1_SQRT_2, PI};

// Kept identical to build-A-bot Python reference constant for bit-level DSR parity.
/// Euler–Mascheroni constant `gamma` (`~0.5772156649`) weighting the Gumbel expected-maximum Sharpe quantile in `expected_max_sharpe`.
#[allow(clippy::approx_constant)]
pub const EULER_MASCHERONI: f64 = 0.5772156649015329;
/// Minimum selection-trial count (`5`) required before `effective_var_sr` trusts empirical cross-trial Sharpe variance above the theoretical i.i.d. null `1 / (T - 1)`.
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
    // Beyond `|x| > 6`, `erfc(|x|) < 2.2e-17` underflows below `f64` unit roundoff relative to `1.0`.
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
        // Cody's exponent-splitting trick: quantize `ysq` to 1/16th steps so `ysq * ysq` is exact in IEEE-754 binary,
        // avoiding catastrophic precision loss when evaluating `exp(-ax^2) = exp(-ysq^2) * exp(-(ax - ysq)(ax + ysq))`.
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

    // Halley refinement for < 1e-15 accuracy (using `phi'(x) / phi(x) = -x`).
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

/// Expected maximum per-observation Sharpe ratio `E[max SR]` across `n_trials` zero-mean trials with variance `var_sr` (Bailey & López de Prado 2014, Eq. 6).
///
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

/// Compute Bailey & López de Prado's Deflated Sharpe Ratio (`DSR in [0, 1]`), adjusting for `n_trials` selection bias, skewness, and Pearson kurtosis.
///
/// Note: `sr_hat` is the **per-observation** (unannualized) Sharpe ratio and `kurt` is Pearson kurtosis (`3.0` for Gaussian returns).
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
    // Mertens (2002) non-Normality variance multiplier: negative skew and fat tails (`kurt > 3`) inflate Sharpe estimation error.
    let corr = (1.0 - skew * sr_hat + ((kurt - 1.0) / 4.0) * sr_hat * sr_hat).max(1e-12);
    let z = (sr_hat - sr0) * ((n_obs as f64 - 1.0).sqrt()) / corr.sqrt();
    norm_cdf(z)
}

/// Compute `(empirical_var, theoretical_null_var, effective_var_sr)` across historical per-observation trial Sharpe ratios `srs`.
///
/// Floors `effective_var_sr` at the theoretical i.i.d. null variance `1 / (n_obs - 1)` so tightly clustered
/// parameter tweaks cannot artificially shrink `E[max SR_0]` toward zero.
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

/// Compute the Harvey, Liu & Zhu (2016) multiple-testing Bonferroni-style per-observation Sharpe haircut at `p = 1 / (2 * N)`.
///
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

/// Compute `(mean, std_ddof1, biased_skew, biased_pearson_kurtosis)` on a single return slice.
///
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

/// Compute per-observation sample Sharpe ratio `mean / std_ddof1` over finite elements of `vals` (returning `NaN` if degenerate).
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

/// Assign 1-based ascending fractional mid-ranks for ties, matching `scipy.stats.rankdata(..., method="average")`.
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

/// Enumerate all `C(n, k)` lexicographically sorted index combinations from `0..n` (e.g. `C(8, 4) = 70` CSCV splits).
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

/// Compute Combinatorially Symmetric Cross-Validation Probability of Backtest Overfitting (`PBO in [0, 1]`) across `s_blocks` even partitions.
///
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
        // Map the IS winner `n_star`'s OOS rank onto `(0, 1)` via `rank / (N + 1)` and take the logit `lambda`.
        // `lambda < 0` means the IS champion ranked below the median strategy out-of-sample on this split.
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

/// Align variable-length strategy log-return vectors to their common tail, optionally append negated `-R` mirror columns, and run 8-block (or 4-block) CSCV PBO.
///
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
    // Appending `-R` ensures PBO remains meaningful even for a single strategy + tight neighborhood perturbations
    // by testing whether positive IS performance flips negative across complementary OOS half-samples.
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

/// Compute the maximum share of positive block returns contributed by any single block across `n_blocks` chronological slices (`[1/n_blocks ..= 1.0]`).
///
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
