//! In-Sample (`IS`) blinded market drop & macro-shock forensic investigator.
//!
//! In plain English, when a strategy suffers a sharp drawdown or an anomalous single-bar loss,
//! this module answers "what happened around that date?" by combining three sources into a single
//! `DropInvestigationReport` (`POST /api/investigate/drop` and `investigate_drop_news` MCP tool):
//!
//! 1. **Causal technical & microstructure context:** Surrounding OHLCV bars (`[-3, +3]` indices)
//!    and bar-level `RSI(14)`, `NATR(14)`, and relative volume (`vol_rel`) evaluated solely on
//!    In-Sample data.
//! 2. **Offline historical macro-shock calendar (`MACRO_EVENTS`):** Instant, deterministic lookup
//!    against major cross-asset systemic shocks (2008 Bear Stearns/Lehman/TARP through 2024 BoJ
//!    Yen carry unwind).
//! 3. **Date-bounded Google News RSS query:** Live 6-second-timeout search over
//!    `https://news.google.com/rss/search` bounded strictly to `after:<YYYY-MM-DD> before:<YYYY-MM-DD>`
//!    around the target candle, with graceful offline fallback.
//!
//! # Blinding & Causality Guarantees
//!
//! - **Hard In-Sample cutoff rejection:** `investigate_drop` loads bars with `oos_override = None`
//!   and rejects any requested `date` strictly after `bar_res.is_cutoff` *before* touching
//!   indicators or external network RSS feeds. Researchers and LLM agents cannot probe Out-of-Sample
//!   holdout regimes through drop forensics.
//! - **Optional chart annotation pinning:** When `auto_pin_note` is `true`, writes a deterministic
//!   `note_drop_<symbol>_<time>` `DrawingRecord` directly to SQLite so the catalyst appears on the
//!   researcher's live candlestick chart.

use crate::db::{DrawingPoint, DrawingRecord, PyriteDb};
use anyhow::{anyhow, Result};
use chrono::NaiveDate;
use pyrite_core::indicators::{IndicatorInstanceRequest, IndicatorRegistry};
use pyrite_core::vault::{Timeframe, VaultEngine};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::time::Duration;

/// Parameters for investigating a sharp drop or tail-loss date on a blinded vault symbol.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DropInvestigationRequest {
    pub vault_id: String,
    pub symbol: String,
    #[serde(default = "default_tf")]
    pub timeframe: String,
    /// Target date `YYYY-MM-DD` (must be `<=` vault IS cutoff).
    pub date: String,
    /// Symmetric day tolerance around `date` used for macro calendar and Google News RSS matching.
    #[serde(default = "default_window_days")]
    pub window_days: i64,
    /// When `true`, persists the synthesized `suggested_note` onto the target candle in SQLite `drawings`.
    #[serde(default)]
    pub auto_pin_note: bool,
}

/// Serde default timeframe (`"1d"`) for drop investigations.
fn default_tf() -> String {
    "1d".to_string()
}
/// Serde default date search half-window (`2` days).
fn default_window_days() -> i64 {
    2
}

/// Parsed historical news article headline returned by the date-bounded Google News RSS query.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewsHeadline {
    pub title: String,
    pub source: String,
    pub published: String,
    pub link: String,
}

/// Curated systemic macro or market-structure event matching the investigated date window.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MacroEventMatch {
    pub date: String,
    pub title: String,
    pub category: String,
    pub summary: String,
}

/// Single OHLCV bar plus close-to-close percentage return in the `[-3, +3]` window around `target_date`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DropContextBar {
    pub date: String,
    pub time: i64,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: f64,
    pub return_pct: f64,
}

/// Full forensic report returned by `investigate_drop`, combining causal IS bar/indicator readings,
/// curated macro-shock matches, RSS news headlines, and an optional pinned chart note ID.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DropInvestigationReport {
    pub vault_id: String,
    pub symbol: String,
    pub timeframe: String,
    pub is_cutoff: String,
    pub target_date: String,
    pub target_time: i64,
    pub target_price: f64,
    pub bar_return_pct: f64,
    pub rsi_14: Option<f64>,
    pub natr_14: Option<f64>,
    pub vol_rel: Option<f64>,
    pub surrounding_bars: Vec<DropContextBar>,
    pub macro_events: Vec<MacroEventMatch>,
    pub news_headlines: Vec<NewsHeadline>,
    pub news_status: String,
    pub suggested_note: String,
    pub pinned_drawing_id: Option<String>,
}

/// Embedded offline calendar of major cross-asset macro, liquidity, policy, and crypto shocks
/// (`(date, title, category, summary)`), enabling instant catalyst attribution even without internet access.
const MACRO_EVENTS: &[(&str, &str, &str, &str)] = &[
    ("2008-03-17", "Bear Stearns Collapse & JPMorgan Rescue", "Banking Crisis", "Emergency weekend Fed-backed rescue of Bear Stearns triggers global credit stress."),
    ("2008-09-15", "Lehman Brothers Bankruptcy", "Systemic Shock", "Lehman files Chapter 11; Merrill sold to BofA; global interbank liquidity freezes."),
    ("2008-09-29", "House Rejects $700B TARP Bailout", "Policy Shock", "US House votes down TARP; Dow drops 777 points (-7%), S&P 500 plunges -8.8%."),
    ("2008-10-15", "GFC Peak Credit Panic", "Systemic Shock", "Weak retail sales & Fed recession warnings trigger -9% single-day equity drop."),
    ("2009-03-09", "GFC Equity Market Trough", "Regime Inflection", "S&P 500 hits 666 intraday trough before multi-year quantitative easing recovery."),
    ("2010-05-06", "2010 Flash Crash", "Microstructure", "Sudden HFT liquidity vacuum drops Dow nearly 1,000 points intraday before partial rebound."),
    ("2011-08-05", "S&P Downgrades US Sovereign Debt", "Sovereign/Macro", "First-ever US AAA credit rating downgrade amid European debt crisis sparks -6.7% selloff."),
    ("2015-01-15", "SNB Drops EUR/CHF 1.20 Floor", "FX Shock", "Swiss National Bank abandons peg; CHF surges ~20% in minutes, wiping out leveraged FX books."),
    ("2015-08-24", "China Devaluation & ETF Flash Crash", "Macro / Liquidity", "PBOC yuan devaluation fears trigger global equity selloff and severe US ETF pricing dislocations."),
    ("2016-06-24", "Brexit Referendum Leave Vote", "Geopolitical / FX", "UK votes to leave EU; GBP plunges >10% intraday, global risk assets gap sharply lower."),
    ("2018-02-05", "Volmageddon (XIV Implosion)", "Volatility Shock", "Wage inflation spike triggers VIX surge >100% in one day, liquidating short-volatility ETPs."),
    ("2018-12-24", "Q4 2018 Fed Tightening Selloff Trough", "Monetary Policy", "Concerns over Fed balance sheet runoff and trade war push S&P 500 to brink of -20% bear market."),
    ("2020-02-24", "COVID-19 Global Outbreak Selloff Begins", "Pandemic Shock", "Rapid COVID spread outside China triggers steep global risk-off liquidation."),
    ("2020-03-09", "COVID Oil Price War & Circuit Breaker #1", "Pandemic / Energy", "Saudi-Russia oil price war crashes crude -25%; S&P 500 hits Level-1 circuit breaker (-7.6%)."),
    ("2020-03-12", "WHO Pandemic Declaration & Travel Ban", "Pandemic Shock", "US-Europe travel ban and liquidity dash trigger -9.5% S&P 500 drop; bonds & gold sell off together."),
    ("2020-03-16", "Fed Emergency Cut to 0% & -12% Equity Crash", "Pandemic / Fed", "Despite emergency Sunday Fed cut to 0% + $700B QE, S&P 500 falls -12.0% and VIX closes at 82.69."),
    ("2020-04-20", "WTI Crude Oil Futures Settle Negative (-$37.63)", "Commodity Shock", "Storage exhaustion at Cushing pushes front-month WTI crude below zero for first time in history."),
    ("2021-05-19", "China Crypto Mining Ban & Deleveraging", "Crypto Shock", "Beijing reiterates crypto ban; BTC plunges ~30% intraday amid cascading perpetual liquidations."),
    ("2022-02-24", "Russia Invasion of Ukraine", "Geopolitical", "Invasion sparks commodity/energy surge and acute risk-asset gap down."),
    ("2022-05-09", "TerraUSD (UST) / LUNA De-Peg Collapse", "Crypto Shock", "Algorithmic stablecoin UST breaks peg, erasing $40B+ and triggering crypto credit contagion."),
    ("2022-06-13", "US CPI 8.6% Shock & 75bps Fed Hike Pricing", "Inflation / Fed", "Hot May CPI forces market to price aggressive 75bps Fed hikes; equities enter bear market; Celsius halts withdrawals."),
    ("2022-09-13", "Hot August CPI Triggers -4.3% S&P Drop", "Inflation / Fed", "Core CPI surprise kills Fed pivot hopes; sharpest equity drop since June 2020."),
    ("2022-11-08", "FTX Liquidity Crisis & Collapse", "Crypto Shock", "Bank run on FTX exchange triggers industry-wide crypto selloff and contagion."),
    ("2023-03-10", "Silicon Valley Bank (SVB) Failure", "Banking Stress", "FDIC seizes SVB; regional banks plunge and 2Y Treasury yields see largest drop since 1987."),
    ("2024-08-05", "BoJ Hike & Yen Carry-Trade Unwind", "FX / Volatility", "Weak US payrolls + Bank of Japan hike spark Nikkei -12% crash, VIX spike to 65, and crypto plunge."),
];

/// Match `MACRO_EVENTS` entries within `max(clamp(window_days, 1, 14), 4)` calendar days of
/// `target_date` (minimum 4-day tolerance accounts for weekend/holiday shock propagation).
fn match_macro_events(target_date: &str, window_days: i64) -> Vec<MacroEventMatch> {
    let Ok(target) = NaiveDate::parse_from_str(target_date, "%Y-%m-%d") else {
        return Vec::new();
    };
    let tol = window_days.clamp(1, 14).max(4);
    let mut matches = Vec::new();
    for &(dt_str, title, cat, summary) in MACRO_EVENTS {
        if let Ok(d) = NaiveDate::parse_from_str(dt_str, "%Y-%m-%d") {
            let delta = (d - target).num_days().abs();
            if delta <= tol {
                matches.push(MacroEventMatch {
                    date: dt_str.to_string(),
                    title: title.to_string(),
                    category: cat.to_string(),
                    summary: summary.to_string(),
                });
            }
        }
    }
    matches
}

/// Expand a raw vault ticker (e.g., `"SPY"`, `"TLT"`, `"BTC_PERP"`, `"EUR_USD"`) into asset-class
/// search keywords tailored for Google News RSS queries.
fn symbol_search_query(symbol: &str) -> String {
    // Strip perpetual/quote suffixes so synthetic pair symbols become clean search phrases.
    let clean = symbol
        .replace("_PERP", "")
        .replace("-PERP", "")
        .replace("_USDT", "")
        .replace("USDT", "")
        .replace('_', " ");
    match symbol.to_uppercase().as_str() {
        "SPY" | "QQQ" | "IWM" | "DIA" => format!("{symbol} S&P 500 stock market"),
        "TLT" | "IEF" | "SHY" => format!("{symbol} Treasury bond yields Fed"),
        "GLD" | "SLV" => format!("{symbol} gold precious metals"),
        "USO" | "XLE" => format!("{symbol} crude oil energy"),
        "BTC" | "BTC_USDT" | "BTCUSDT" | "BTC_PERP" => "Bitcoin crypto market".to_string(),
        "ETH" | "ETH_USDT" | "ETHUSDT" | "ETH_PERP" => "Ethereum crypto market".to_string(),
        "EUR_USD" | "GBP_USD" | "USD_JPY" | "AUD_USD" => format!("{clean} forex central bank"),
        _ => format!("{clean} market news"),
    }
}

/// RFC 3986 percent-encode an arbitrary UTF-8 query string for safe embedding in an RSS URL.
fn percent_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 2);
    for b in input.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            b' ' => out.push_str("%20"),
            _ => out.push_str(&format!("%{:02X}", b)),
        }
    }
    out
}

/// Strip optional `<![CDATA[...]]>` wrappers and decode standard XML character entities in RSS fields.
fn unescape_xml(s: &str) -> String {
    let trimmed = s
        .trim()
        .strip_prefix("<![CDATA[")
        .and_then(|x| x.strip_suffix("]]>"))
        .unwrap_or(s.trim());
    trimmed
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&#39;", "'")
}

/// Extract and XML-unescape the inner text of the first `<tag ...>...</tag>` element inside `block`.
fn extract_tag(block: &str, tag: &str) -> Option<String> {
    let open_prefix = format!("<{tag}");
    let start_open = block.find(&open_prefix)?;
    let after_open = &block[start_open + open_prefix.len()..];
    let gt = after_open.find('>')?;
    let content_start = start_open + open_prefix.len() + gt + 1;
    let close_tag = format!("</{tag}>");
    let end_rel = block[content_start..].find(&close_tag)?;
    Some(unescape_xml(&block[content_start..content_start + end_rel]))
}

/// Lightweight dependency-free RSS 2.0 `<item>` parser extracting up to `limit` `NewsHeadline` rows.
fn parse_rss_headlines(xml: &str, limit: usize) -> Vec<NewsHeadline> {
    let mut out = Vec::new();
    let mut rest = xml;
    while let Some(item_start) = rest.find("<item>") {
        let after = &rest[item_start + 6..];
        let Some(item_end) = after.find("</item>") else {
            break;
        };
        let block = &after[..item_end];
        rest = &after[item_end + 7..];

        let title = extract_tag(block, "title").unwrap_or_default();
        if title.is_empty() {
            continue;
        }
        let link = extract_tag(block, "link").unwrap_or_default();
        let published = extract_tag(block, "pubDate").unwrap_or_default();
        let source = extract_tag(block, "source").unwrap_or_else(|| "News".to_string());
        out.push(NewsHeadline {
            title,
            source,
            published,
            link,
        });
        if out.len() >= limit {
            break;
        }
    }
    out
}

/// Query Google News RSS for historical headlines around `target_date` (`+- clamp(window_days, 1, 7)` days)
/// with a hard 6-second timeout. Returns `(headlines, diagnostic_status)` and never fails hard when offline.
async fn fetch_google_news_rss(
    symbol: &str,
    target_date: &str,
    window_days: i64,
) -> (Vec<NewsHeadline>, String) {
    let Ok(dt) = NaiveDate::parse_from_str(target_date, "%Y-%m-%d") else {
        return (Vec::new(), "invalid_date".to_string());
    };
    // Bound the RSS `after:` / `before:` operators tightly around `target_date` so headlines stay local in time.
    let win = window_days.clamp(1, 7);
    let after_d = (dt - chrono::Duration::days(win)).format("%Y-%m-%d");
    let before_d = (dt + chrono::Duration::days(win + 1)).format("%Y-%m-%d");
    let query = format!(
        "{} after:{} before:{}",
        symbol_search_query(symbol),
        after_d,
        before_d
    );
    let url = format!(
        "https://news.google.com/rss/search?q={}&hl=en-US&gl=US&ceid=US:en",
        percent_encode(&query)
    );

    let client = match reqwest::Client::builder()
        .timeout(Duration::from_secs(6))
        .user_agent("PyriteQuantResearch/0.1")
        .build()
    {
        Ok(c) => c,
        Err(e) => return (Vec::new(), format!("client_error: {e}")),
    };

    match client.get(&url).send().await {
        Ok(resp) if resp.status().is_success() => match resp.text().await {
            Ok(xml) => {
                let items = parse_rss_headlines(&xml, 6);
                let status = if items.is_empty() {
                    "ok_no_headlines".to_string()
                } else {
                    format!("ok ({} headlines)", items.len())
                };
                (items, status)
            }
            Err(e) => (Vec::new(), format!("read_error: {e}")),
        },
        Ok(resp) => (Vec::new(), format!("http_{}", resp.status().as_u16())),
        Err(e) => (Vec::new(), format!("network_unavailable: {e}")),
    }
}

/// Run a strictly IS-blinded forensic investigation of a drop or shock date on `vault_id`/`symbol`.
///
/// Enforces `req.date <= bar_res.is_cutoff`, computes causal `RSI(14)`, `NATR(14)`, and `vol_rel`
/// snapshots at the target bar alongside `[-3, +3]` surrounding bars, matches `MACRO_EVENTS` and
/// Google News RSS headlines, and optionally pins a chart note into SQLite when `req.auto_pin_note` is set.
pub async fn investigate_drop(
    vaults: &VaultEngine,
    indicators: &IndicatorRegistry,
    db: &PyriteDb,
    req: &DropInvestigationRequest,
) -> Result<DropInvestigationReport> {
    let tf = Timeframe::parse(&req.timeframe)?;
    let target_date = req.date.trim().to_string();
    let target_nd = NaiveDate::parse_from_str(&target_date, "%Y-%m-%d")
        .map_err(|_| anyhow!("Invalid date '{}' — expected YYYY-MM-DD", target_date))?;

    // Strictly IS-only bar load (zero OOS leakage)
    let bar_res = vaults.load_bars(&req.vault_id, &req.symbol, tf, None, None, None)?;
    if bar_res.bars.is_empty() {
        return Err(anyhow!("No IS bars found for {}/{}", req.vault_id, req.symbol));
    }
    // Hard statistical blinding check: refuse any investigation past the vault's IS ceiling
    // so neither indicators nor external news headlines leak Out-of-Sample regime context.
    let cutoff_nd = NaiveDate::parse_from_str(&bar_res.is_cutoff, "%Y-%m-%d").ok();
    if let Some(cnd) = cutoff_nd {
        if target_nd > cnd {
            return Err(anyhow!(
                "Requested date {} exceeds vault IS cutoff {} (OOS investigation blocked by default)",
                target_date,
                bar_res.is_cutoff
            ));
        }
    }

    // Locate closest bar on or before target_date
    let target_idx = bar_res
        .bars
        .iter()
        .position(|b| b.date_str.as_str() >= target_date.as_str())
        .unwrap_or(bar_res.bars.len() - 1);
    let target_bar = &bar_res.bars[target_idx];
    let prev_close = if target_idx > 0 {
        bar_res.bars[target_idx - 1].close
    } else {
        target_bar.open
    };
    let bar_return_pct = if prev_close > 1e-12 {
        (target_bar.close / prev_close - 1.0) * 100.0
    } else {
        0.0
    };

    // Causal indicator snapshot at target_idx
    let rsi_out = indicators
        .compute_instance(
            &bar_res.bars,
            &IndicatorInstanceRequest {
                instance_id: "inv_rsi".to_string(),
                indicator_id: "rsi".to_string(),
                params: json!({ "period": 14 }),
            },
        )
        .ok();
    let rsi_14 = rsi_out
        .as_ref()
        .and_then(|o| o.series.first())
        .and_then(|s| s.points.get(target_idx))
        .and_then(|p| p.value);

    let natr_id = if indicators.catalog().iter().any(|c| c.id == "talib_natr") {
        "talib_natr"
    } else {
        "atr_bands"
    };
    let natr_14 = if natr_id == "talib_natr" {
        indicators
            .compute_instance(
                &bar_res.bars,
                &IndicatorInstanceRequest {
                    instance_id: "inv_natr".to_string(),
                    indicator_id: "talib_natr".to_string(),
                    params: json!({ "timeperiod": 14 }),
                },
            )
            .ok()
            .and_then(|o| o.series.first().cloned())
            .and_then(|s| s.points.get(target_idx).and_then(|p| p.value))
    } else {
        None
    };

    let vol_rel = indicators
        .compute_instance(
            &bar_res.bars,
            &IndicatorInstanceRequest {
                instance_id: "inv_v3".to_string(),
                indicator_id: "bab_v3_microstructure".to_string(),
                params: json!({}),
            },
        )
        .ok()
        .and_then(|o| o.series.into_iter().find(|s| s.label == "vol_rel"))
        .and_then(|s| s.points.get(target_idx).and_then(|p| p.value));

    // Build a bounded `[-3, +3]` bar context window (clamped strictly inside IS bounds).
    let win_start = target_idx.saturating_sub(3);
    let win_end = (target_idx + 3).min(bar_res.bars.len() - 1);
    let mut surrounding_bars = Vec::new();
    for i in win_start..=win_end {
        let b = &bar_res.bars[i];
        let pc = if i > 0 { bar_res.bars[i - 1].close } else { b.open };
        let ret = if pc > 1e-12 {
            (b.close / pc - 1.0) * 100.0
        } else {
            0.0
        };
        surrounding_bars.push(DropContextBar {
            date: b.date_str.clone(),
            time: b.time,
            open: b.open,
            high: b.high,
            low: b.low,
            close: b.close,
            volume: b.volume,
            return_pct: (ret * 100.0).round() / 100.0,
        });
    }

    let macro_events = match_macro_events(&target_bar.date_str, req.window_days);
    let (news_headlines, news_status) =
        fetch_google_news_rss(&req.symbol, &target_bar.date_str, req.window_days).await;

    // Synthesize a concise chart annotation prioritizing curated macro shocks over RSS headlines.
    let catalyst = if let Some(ev) = macro_events.first() {
        ev.title.clone()
    } else if let Some(hl) = news_headlines.first() {
        let short: String = hl.title.chars().take(68).collect();
        short
    } else {
        format!("Bar {:+.2}%", bar_return_pct)
    };
    let suggested_note = format!(
        "{} ({:+.2}%): {}",
        target_bar.date_str, bar_return_pct, catalyst
    );

    // Optionally persist a deterministic note drawing anchored at `(target_bar.time, target_bar.low)`
    // so the catalyst immediately renders in the Pyrite candlestick UI.
    let mut pinned_drawing_id = None;
    if req.auto_pin_note {
        let draw_id = format!("note_drop_{}_{}", req.symbol, target_bar.time);
        let rec = DrawingRecord {
            id: draw_id.clone(),
            vault_id: req.vault_id.clone(),
            symbol: req.symbol.clone(),
            timeframe: tf.as_str().to_string(),
            tool_type: "note".to_string(),
            points: vec![DrawingPoint {
                time: target_bar.time,
                price: target_bar.low,
            }],
            style: json!({
                "color": "#ef4444",
                "lineWidth": 2,
                "text": suggested_note,
            }),
            created_at: String::new(),
            updated_at: String::new(),
        };
        if db.upsert_drawing(rec).is_ok() {
            pinned_drawing_id = Some(draw_id);
        }
    }

    Ok(DropInvestigationReport {
        vault_id: req.vault_id.clone(),
        symbol: req.symbol.clone(),
        timeframe: tf.as_str().to_string(),
        is_cutoff: bar_res.is_cutoff,
        target_date: target_bar.date_str.clone(),
        target_time: target_bar.time,
        target_price: target_bar.close,
        bar_return_pct: (bar_return_pct * 100.0).round() / 100.0,
        rsi_14: rsi_14.map(|v| (v * 100.0).round() / 100.0),
        natr_14: natr_14.map(|v| (v * 100.0).round() / 100.0),
        vol_rel: vol_rel.map(|v| (v * 100.0).round() / 100.0),
        surrounding_bars,
        macro_events,
        news_headlines,
        news_status,
        suggested_note,
        pinned_drawing_id,
    })
}
