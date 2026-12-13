use crate::falsification::runner::{FeatureDriver, TimeValuePoint};
use crate::vault::OhlcvBar;
use chrono::DateTime;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DrawdownEvent {
    pub event_id: String,
    pub peak_time: i64,
    pub peak_date: String,
    pub trough_time: i64,
    pub trough_date: String,
    pub recovery_date: Option<String>,
    pub drawdown_pct: f64, // positive percentage, e.g. 14.32 means -14.32%
    pub duration_bars: usize,
    pub worst_bar_time: i64,
    pub worst_bar_date: String,
    pub worst_bar_return_pct: f64, // negative percentage, e.g. -6.45
    pub worst_bar_price: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_bar_prob: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_bar_confidence: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub worst_bar_drivers: Vec<FeatureDriver>,
}

fn fmt_utc_date(sec: i64) -> String {
    DateTime::from_timestamp(sec, 0)
        .map(|dt| dt.format("%Y-%m-%d").to_string())
        .unwrap_or_else(|| sec.to_string())
}

/// Detect the most severe distinct peak-to-trough drawdown episodes in an equity curve.
pub fn detect_drawdown_events(
    equity_curve: &[TimeValuePoint],
    bars: Option<&[OhlcvBar]>,
    max_events: usize,
) -> Vec<DrawdownEvent> {
    let n = equity_curve.len();
    if n < 3 || max_events == 0 {
        return Vec::new();
    }

    let price_by_time: HashMap<i64, (f64, String)> = bars
        .map(|bs| {
            bs.iter()
                .map(|b| (b.time, (b.close, b.date_str.clone())))
                .collect()
        })
        .unwrap_or_default();

    let date_for = |t: i64| -> String {
        price_by_time
            .get(&t)
            .map(|(_, d)| d.clone())
            .unwrap_or_else(|| fmt_utc_date(t))
    };

    let mut episodes: Vec<DrawdownEvent> = Vec::new();
    let mut peak_val = equity_curve[0].value.max(1e-9);
    let mut peak_idx = 0usize;
    let mut in_dd = false;
    let mut trough_val = peak_val;
    let mut trough_idx = 0usize;
    let mut worst_bar_ret = 0.0f64;
    let mut worst_bar_idx = 0usize;

    let mut finalize_episode = |p_idx: usize,
                                p_val: f64,
                                t_idx: usize,
                                t_val: f64,
                                w_idx: usize,
                                w_ret: f64,
                                rec_idx: Option<usize>| {
        let dd_frac = (1.0 - t_val / p_val.max(1e-9)).max(0.0);
        let dd_pct = dd_frac * 100.0;
        if dd_pct < 0.5 || t_idx <= p_idx {
            return;
        }
        let peak_t = equity_curve[p_idx].time;
        let trough_t = equity_curve[t_idx].time;
        let worst_t = equity_curve[w_idx].time;
        let worst_price = price_by_time.get(&worst_t).map(|(c, _)| *c);
        episodes.push(DrawdownEvent {
            event_id: format!("dd_{}_{}", episodes.len() + 1, date_for(trough_t)),
            peak_time: peak_t,
            peak_date: date_for(peak_t),
            trough_time: trough_t,
            trough_date: date_for(trough_t),
            recovery_date: rec_idx.map(|ri| date_for(equity_curve[ri].time)),
            drawdown_pct: (dd_pct * 100.0).round() / 100.0,
            duration_bars: t_idx.saturating_sub(p_idx),
            worst_bar_time: worst_t,
            worst_bar_date: date_for(worst_t),
            worst_bar_return_pct: (w_ret * 10000.0).round() / 100.0,
            worst_bar_price: worst_price,
            worst_bar_prob: None,
            worst_bar_confidence: None,
            worst_bar_drivers: Vec::new(),
        });
    };

    for i in 1..n {
        let eq = equity_curve[i].value.max(1e-9);
        let prev_eq = equity_curve[i - 1].value.max(1e-9);
        let bar_ret = eq / prev_eq - 1.0;

        if eq >= peak_val {
            if in_dd {
                finalize_episode(
                    peak_idx,
                    peak_val,
                    trough_idx,
                    trough_val,
                    worst_bar_idx,
                    worst_bar_ret,
                    Some(i),
                );
                in_dd = false;
            }
            peak_val = eq;
            peak_idx = i;
            trough_val = eq;
            trough_idx = i;
            worst_bar_ret = 0.0;
            worst_bar_idx = i;
        } else {
            if !in_dd {
                in_dd = true;
                trough_val = eq;
                trough_idx = i;
                worst_bar_ret = bar_ret;
                worst_bar_idx = i;
            } else {
                if eq < trough_val {
                    trough_val = eq;
                    trough_idx = i;
                }
                if bar_ret < worst_bar_ret {
                    worst_bar_ret = bar_ret;
                    worst_bar_idx = i;
                }
            }
        }
    }

    if in_dd {
        finalize_episode(
            peak_idx,
            peak_val,
            trough_idx,
            trough_val,
            worst_bar_idx,
            worst_bar_ret,
            None,
        );
    }

    episodes.sort_by(|a, b| b.drawdown_pct.total_cmp(&a.drawdown_pct));
    episodes.truncate(max_events);
    for (idx, ep) in episodes.iter_mut().enumerate() {
        ep.event_id = format!("dd_{}_{}", idx + 1, ep.trough_date);
    }
    episodes
}
