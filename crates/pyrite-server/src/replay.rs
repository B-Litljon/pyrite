//! Causal bar-by-bar WebSocket chart replay engine (`/api/ws/replay`).
//!
//! In plain English, this module powers interactive historical candle playback in the Pyrite UI.
//! A researcher can load a market-data vault symbol at an initial date or bar index, play/pause at
//! variable tick speeds (`1x`, `5x`, `25x`, `100x`), step forward one bar at a time, seek to a new
//! historical date, or swap overlaid indicators live—without ever seeing future price action.
//!
//! # Causality & Blinding Guarantees
//!
//! - **Hard In-Sample (`IS`) ceiling:** `Init` loads OHLCV bars via `VaultEngine::load_bars` with
//!   `oos_override = None`. Out-of-Sample holdout bars beyond `is_cutoff` never enter session memory.
//! - **Strict `cursor` horizon:** `ReplaySessionState` stores the full IS bar vector internally
//!   alongside an active `cursor` index and **never** transmits any bar or indicator sample at an
//!   index greater than `cursor`.
//! - **Prefix-sliced indicator evaluation:** Both `snapshot()` and `step_forward()` slice
//!   `&self.bars[..=self.cursor]` *before* calling `IndicatorRegistry::compute_many`. Indicators are
//!   physically unable to peek at bars ahead of `cursor`. On single-bar advances (`step_forward`),
//!   only the newly revealed candle and the latest tail point of each indicator series are emitted
//!   in `ReplayServerMsg::BarTick` to keep WebSocket traffic compact and strictly causal.

use axum::extract::ws::{Message, WebSocket};
use pyrite_core::indicators::{IndicatorInstanceRequest, IndicatorOutput, IndicatorRegistry};
use pyrite_core::vault::{parse_date_to_ms_end, OhlcvBar, Timeframe, VaultEngine};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Duration;

/// Inbound JSON command frames sent by the browser client over `/api/ws/replay`.
///
/// Tagged via `{"type": "<snake_case_variant>", ...}` so the React frontend can dispatch typed
/// playback controls over a single persistent WebSocket connection.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ReplayClientCmd {
    /// Load IS-blinded bars for `vault_id`/`symbol`/`timeframe`, position the initial causal
    /// `cursor` (by `start_date`, `start_index`, or `20%` into the series), and emit a `Snapshot`.
    Init {
        vault_id: String,
        symbol: String,
        #[serde(default = "default_tf")]
        timeframe: String,
        #[serde(default)]
        start_index: Option<usize>,
        #[serde(default)]
        start_date: Option<String>,
        #[serde(default)]
        indicators: Vec<IndicatorInstanceRequest>,
    },
    /// Resume automatic forward playback at the session's current speed multiplier.
    Play,
    /// Pause automatic playback at the current `cursor` without discarding session state.
    Pause,
    /// Pause automatic playback and reveal exactly one new bar (`cursor + 1`), emitting `BarTick`.
    Step,
    /// Update the playback speed preset (`1`, `5`, `25`, or `100`).
    SetSpeed {
        speed: u32,
    },
    /// Pause playback, move `cursor` to the last IS bar on or before `date` (`<YYYY-MM-DD>`),
    /// and emit a full causal `Snapshot` up to the new `cursor`.
    SeekDate {
        date: String,
    },
    /// Pause playback, clamp `cursor` to `index`, and emit a full causal `Snapshot`.
    SeekIndex {
        index: usize,
    },
    /// Replace the active indicator instances and recompute a causal `Snapshot` up to `cursor`.
    UpdateIndicators {
        indicators: Vec<IndicatorInstanceRequest>,
    },
}

/// Serde default timeframe (`"1d"`) when omitted from `ReplayClientCmd::Init`.
fn default_tf() -> String {
    "1d".to_string()
}

/// Outbound JSON frames emitted by the replay state machine to the browser WebSocket client.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ReplayServerMsg {
    /// Full causal chart state from bar `0` through `cursor` (`bars[..=cursor]`) plus full
    /// prefix-computed indicator series. Sent after `Init`, `SeekDate`, `SeekIndex`, and `UpdateIndicators`.
    Snapshot {
        vault_id: String,
        symbol: String,
        timeframe: String,
        is_cutoff: String,
        cursor: usize,
        total_bars: usize,
        playing: bool,
        speed: u32,
        bars: Vec<OhlcvBar>,
        indicators: Vec<IndicatorOutput>,
    },
    /// Incremental delta frame revealing solely `bars[cursor]` and the single latest indicator
    /// data point per series upon advancing `cursor` by one bar (`Step` or timer tick).
    BarTick {
        cursor: usize,
        total_bars: usize,
        playing: bool,
        speed: u32,
        bar: OhlcvBar,
        indicators: Vec<IndicatorOutput>,
    },
    /// Lightweight playback state acknowledgement (`Play`, `Pause`, `SetSpeed`, or end-of-IS stop).
    Status {
        cursor: usize,
        total_bars: usize,
        playing: bool,
        speed: u32,
    },
    /// Recoverable command or initialization error returned without dropping the WebSocket.
    Error {
        message: String,
    },
}

/// Pure causal replay state machine holding IS-blinded bars in memory and enforcing that no bar
/// or indicator value at an index `> cursor` is ever computed or transmitted.
pub struct ReplaySessionState {
    vault_id: String,
    symbol: String,
    timeframe: String,
    is_cutoff: String,
    bars: Vec<OhlcvBar>,
    /// Index of the most recent visible bar (`0 <= cursor < bars.len()` when non-empty).
    pub cursor: usize,
    /// Whether the WebSocket loop should automatically advance `cursor` on each `tick_duration()`.
    pub playing: bool,
    /// Active playback speed tier (`1`, `5`, `25`, or `100`).
    pub speed: u32,
    indicators: Vec<IndicatorInstanceRequest>,
}

impl ReplaySessionState {
    /// Initialize a paused causal replay session at `1x` speed.
    ///
    /// Resolves initial `cursor` from `start_date` if supplied, otherwise `start_index`, or
    /// defaults to `bars.len() / 5` (`20%` into the IS window so warm-up indicators already render),
    /// always clamped to `bars.len().saturating_sub(1)`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        vault_id: String,
        symbol: String,
        timeframe: String,
        is_cutoff: String,
        bars: Vec<OhlcvBar>,
        start_index: Option<usize>,
        start_date: Option<&str>,
        indicators: Vec<IndicatorInstanceRequest>,
    ) -> Self {
        let max_idx = bars.len().saturating_sub(1);
        let cursor = if let Some(date_s) = start_date {
            find_cursor_for_date(&bars, date_s)
        } else {
            start_index
                .unwrap_or_else(|| (bars.len() / 5).min(max_idx))
                .min(max_idx)
        };

        Self {
            vault_id,
            symbol,
            timeframe,
            is_cutoff,
            bars,
            cursor,
            playing: false,
            speed: 1,
            indicators,
        }
    }

    /// Total number of In-Sample bars loaded into this replay session.
    pub fn total_bars(&self) -> usize {
        self.bars.len()
    }

    /// Wall-clock interval between automatic `BarTick` emissions for the active `speed` tier
    /// (`100x` -> `10ms`, `25x` -> `30ms`, `5x` -> `100ms`, `1x` -> `450ms`).
    pub fn tick_duration(&self) -> Duration {
        match self.speed {
            100 => Duration::from_millis(10),
            25 => Duration::from_millis(30),
            5 => Duration::from_millis(100),
            _ => Duration::from_millis(450),
        }
    }

    /// Snap an arbitrary requested speed integer onto one of the four canonical tiers (`1`, `5`, `25`, `100`).
    pub fn set_speed(&mut self, speed: u32) {
        self.speed = match speed {
            1 | 5 | 25 | 100 => speed,
            s if s >= 50 => 100,
            s if s >= 15 => 25,
            s if s >= 3 => 5,
            _ => 1,
        };
    }

    /// Build a full causal `ReplayServerMsg::Snapshot` containing only `self.bars[..=self.cursor]`
    /// and indicators evaluated strictly over that visible prefix.
    pub fn snapshot(&self, ind_reg: &IndicatorRegistry) -> ReplayServerMsg {
        // Hard causal slice: future bars (`idx > cursor`) are excluded before indicator evaluation.
        let visible = if self.bars.is_empty() {
            Vec::new()
        } else {
            self.bars[..=self.cursor].to_vec()
        };
        let ind_outputs = ind_reg
            .compute_many(&visible, &self.indicators)
            .unwrap_or_default();

        ReplayServerMsg::Snapshot {
            vault_id: self.vault_id.clone(),
            symbol: self.symbol.clone(),
            timeframe: self.timeframe.clone(),
            is_cutoff: self.is_cutoff.clone(),
            cursor: self.cursor,
            total_bars: self.bars.len(),
            playing: self.playing,
            speed: self.speed,
            bars: visible,
            indicators: ind_outputs,
        }
    }

    /// Advance `cursor` by one bar and compute a strictly causal incremental `BarTick`.
    ///
    /// Automatically sets `playing = false` and returns `None` when `cursor` has already reached
    /// the final IS bar (`bars.len() - 1`).
    pub fn step_forward(&mut self, ind_reg: &IndicatorRegistry) -> Option<ReplayServerMsg> {
        if self.bars.is_empty() || self.cursor + 1 >= self.bars.len() {
            self.playing = false;
            return None;
        }
        self.cursor += 1;
        // Re-evaluate indicators strictly on the expanded prefix `bars[..=cursor]`.
        let visible = &self.bars[..=self.cursor];
        let ind_outputs = ind_reg
            .compute_many(visible, &self.indicators)
            .unwrap_or_default();

        // Only send the newly revealed bar + tail indicator outputs (strictly causal)
        let latest_inds: Vec<IndicatorOutput> = ind_outputs
            .into_iter()
            .map(|mut out| {
                for s in &mut out.series {
                    if let Some(last) = s.points.last().cloned() {
                        s.points = vec![last];
                    } else {
                        s.points.clear();
                    }
                }
                out
            })
            .collect();

        // Auto-pause as soon as the final IS bar is revealed so the next timer tick stops cleanly.
        if self.cursor + 1 >= self.bars.len() {
            self.playing = false;
        }

        Some(ReplayServerMsg::BarTick {
            cursor: self.cursor,
            total_bars: self.bars.len(),
            playing: self.playing,
            speed: self.speed,
            bar: self.bars[self.cursor].clone(),
            indicators: latest_inds,
        })
    }

    /// Pause playback, relocate `cursor` via binary search to `date` (`<YYYY-MM-DD>`), and return a fresh `Snapshot`.
    pub fn seek_date(&mut self, date: &str, ind_reg: &IndicatorRegistry) -> ReplayServerMsg {
        self.playing = false;
        self.cursor = find_cursor_for_date(&self.bars, date);
        self.snapshot(ind_reg)
    }

    /// Pause playback, clamp `cursor` to `index`, and return a fresh causal `Snapshot`.
    pub fn seek_index(&mut self, index: usize, ind_reg: &IndicatorRegistry) -> ReplayServerMsg {
        self.playing = false;
        self.cursor = index.min(self.bars.len().saturating_sub(1));
        self.snapshot(ind_reg)
    }

    /// Replace the session's overlaid indicator definitions and emit an updated causal `Snapshot`.
    pub fn update_indicators(
        &mut self,
        indicators: Vec<IndicatorInstanceRequest>,
        ind_reg: &IndicatorRegistry,
    ) -> ReplayServerMsg {
        self.indicators = indicators;
        self.snapshot(ind_reg)
    }

    /// Construct a `ReplayServerMsg::Status` frame reflecting current `cursor`, `playing`, and `speed`.
    pub fn status_msg(&self) -> ReplayServerMsg {
        ReplayServerMsg::Status {
            cursor: self.cursor,
            total_bars: self.bars.len(),
            playing: self.playing,
            speed: self.speed,
        }
    }
}

/// Binary-search sorted `bars` for the last bar whose Unix epoch timestamp falls on or before
/// the end of `date` (`<YYYY-MM-DD>`). Never exceeds `bars.len() - 1` (the vault's `is_cutoff`).
fn find_cursor_for_date(bars: &[OhlcvBar], date: &str) -> usize {
    if bars.is_empty() {
        return 0;
    }
    let Some(ms) = parse_date_to_ms_end(date) else {
        return 0;
    };
    let target_sec = ms / 1000;
    // Last bar with time <= target_sec (never exceeds bars.len()-1 which is hard-capped at is_cutoff)
    match bars.binary_search_by_key(&target_sec, |b| b.time) {
        Ok(idx) => idx,
        Err(0) => 0,
        Err(ins) => (ins - 1).min(bars.len() - 1),
    }
}

/// Drive a single upgraded `/api/ws/replay` WebSocket connection until client disconnect or close.
///
/// Multiplexes periodic playback timer ticks (`tokio::time::sleep(tick_dur), if playing`) with
/// inbound `ReplayClientCmd` text frames and WebSocket `Ping`/`Pong` keepalives via `tokio::select!`.
pub async fn handle_replay_socket(
    mut socket: WebSocket,
    vault_engine: Arc<VaultEngine>,
    ind_reg: Arc<IndicatorRegistry>,
) {
    let mut session: Option<ReplaySessionState> = None;

    loop {
        let playing = session.as_ref().map(|s| s.playing).unwrap_or(false);
        let tick_dur = session
            .as_ref()
            .map(|s| s.tick_duration())
            .unwrap_or_else(|| Duration::from_millis(500));

        tokio::select! {
            // Timer branch is only polled while `playing == true`.
            _ = tokio::time::sleep(tick_dur), if playing => {
                if let Some(sess) = session.as_mut() {
                    if let Some(tick_msg) = sess.step_forward(&ind_reg) {
                        if send_json(&mut socket, &tick_msg).await.is_err() {
                            break;
                        }
                    } else {
                        let status = sess.status_msg();
                        if send_json(&mut socket, &status).await.is_err() {
                            break;
                        }
                    }
                }
            }
            maybe_msg = socket.recv() => {
                let Some(Ok(msg)) = maybe_msg else {
                    break;
                };
                match msg {
                    Message::Text(txt) => {
                        let cmd: ReplayClientCmd = match serde_json::from_str(&txt) {
                            Ok(c) => c,
                            Err(e) => {
                                let _ = send_json(&mut socket, &ReplayServerMsg::Error {
                                    message: format!("Invalid replay command: {e}"),
                                }).await;
                                continue;
                            }
                        };
                        let resp = process_command(cmd, &mut session, &vault_engine, &ind_reg).await;
                        if send_json(&mut socket, &resp).await.is_err() {
                            break;
                        }
                    }
                    Message::Close(_) => break,
                    Message::Ping(p) => {
                        if socket.send(Message::Pong(p)).await.is_err() {
                            break;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

/// Apply one decoded `ReplayClientCmd` against the connection's `ReplaySessionState` and produce
/// the corresponding causal `ReplayServerMsg`.
async fn process_command(
    cmd: ReplayClientCmd,
    session: &mut Option<ReplaySessionState>,
    vault_engine: &Arc<VaultEngine>,
    ind_reg: &IndicatorRegistry,
) -> ReplayServerMsg {
    match cmd {
        ReplayClientCmd::Init {
            vault_id,
            symbol,
            timeframe,
            start_index,
            start_date,
            indicators,
        } => {
            let tf = match Timeframe::parse(&timeframe) {
                Ok(t) => t,
                Err(e) => {
                    return ReplayServerMsg::Error {
                        message: e.to_string(),
                    }
                }
            };
            // Strictly IS-only: oos_override is ALWAYS None for replay.
            // Run Polars I/O on Tokio's blocking pool so async runtime workers never stall.
            let ve = vault_engine.clone();
            let vid = vault_id.clone();
            let sym = symbol.clone();
            let load_res = tokio::task::spawn_blocking(move || {
                ve.load_bars(&vid, &sym, tf, None, None, None)
            })
            .await;

            match load_res {
                Ok(Ok(res)) => {
                    let st = ReplaySessionState::new(
                        vault_id,
                        symbol,
                        res.timeframe.as_str().to_string(),
                        res.is_cutoff,
                        res.bars,
                        start_index,
                        start_date.as_deref(),
                        indicators,
                    );
                    let snap = st.snapshot(ind_reg);
                    *session = Some(st);
                    snap
                }
                Ok(Err(e)) => ReplayServerMsg::Error {
                    message: format!("Failed to initialize replay: {e}"),
                },
                Err(e) => ReplayServerMsg::Error {
                    message: format!("Replay loader task failed: {e}"),
                },
            }
        }
        ReplayClientCmd::Play => match session.as_mut() {
            Some(s) => {
                if s.cursor + 1 < s.total_bars() {
                    s.playing = true;
                }
                s.status_msg()
            }
            None => ReplayServerMsg::Error {
                message: "Replay session not initialized".to_string(),
            },
        },
        ReplayClientCmd::Pause => match session.as_mut() {
            Some(s) => {
                s.playing = false;
                s.status_msg()
            }
            None => ReplayServerMsg::Error {
                message: "Replay session not initialized".to_string(),
            },
        },
        ReplayClientCmd::Step => match session.as_mut() {
            Some(s) => {
                s.playing = false;
                s.step_forward(ind_reg).unwrap_or_else(|| s.status_msg())
            }
            None => ReplayServerMsg::Error {
                message: "Replay session not initialized".to_string(),
            },
        },
        ReplayClientCmd::SetSpeed { speed } => match session.as_mut() {
            Some(s) => {
                s.set_speed(speed);
                s.status_msg()
            }
            None => ReplayServerMsg::Error {
                message: "Replay session not initialized".to_string(),
            },
        },
        ReplayClientCmd::SeekDate { date } => match session.as_mut() {
            Some(s) => s.seek_date(&date, ind_reg),
            None => ReplayServerMsg::Error {
                message: "Replay session not initialized".to_string(),
            },
        },
        ReplayClientCmd::SeekIndex { index } => match session.as_mut() {
            Some(s) => s.seek_index(index, ind_reg),
            None => ReplayServerMsg::Error {
                message: "Replay session not initialized".to_string(),
            },
        },
        ReplayClientCmd::UpdateIndicators { indicators } => match session.as_mut() {
            Some(s) => s.update_indicators(indicators, ind_reg),
            None => ReplayServerMsg::Error {
                message: "Replay session not initialized".to_string(),
            },
        },
    }
}

/// Serialize `ReplayServerMsg` as JSON and transmit it as a WebSocket text frame.
async fn send_json(socket: &mut WebSocket, msg: &ReplayServerMsg) -> Result<(), axum::Error> {
    let text = serde_json::to_string(msg).unwrap_or_else(|_| "{}".to_string());
    socket.send(Message::Text(text)).await
}
