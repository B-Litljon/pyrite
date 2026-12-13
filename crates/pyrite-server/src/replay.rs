use axum::extract::ws::{Message, WebSocket};
use pyrite_core::indicators::{IndicatorInstanceRequest, IndicatorOutput, IndicatorRegistry};
use pyrite_core::vault::{parse_date_to_ms_end, OhlcvBar, Timeframe, VaultEngine};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Duration;

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ReplayClientCmd {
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
    Play,
    Pause,
    Step,
    SetSpeed {
        speed: u32,
    },
    SeekDate {
        date: String,
    },
    SeekIndex {
        index: usize,
    },
    UpdateIndicators {
        indicators: Vec<IndicatorInstanceRequest>,
    },
}

fn default_tf() -> String {
    "1d".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ReplayServerMsg {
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
    BarTick {
        cursor: usize,
        total_bars: usize,
        playing: bool,
        speed: u32,
        bar: OhlcvBar,
        indicators: Vec<IndicatorOutput>,
    },
    Status {
        cursor: usize,
        total_bars: usize,
        playing: bool,
        speed: u32,
    },
    Error {
        message: String,
    },
}

/// Pure causal replay state machine. Holds IS-blinded bars internally and NEVER emits bars > cursor.
pub struct ReplaySessionState {
    vault_id: String,
    symbol: String,
    timeframe: String,
    is_cutoff: String,
    bars: Vec<OhlcvBar>,
    pub cursor: usize,
    pub playing: bool,
    pub speed: u32,
    indicators: Vec<IndicatorInstanceRequest>,
}

impl ReplaySessionState {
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

    pub fn total_bars(&self) -> usize {
        self.bars.len()
    }

    pub fn tick_duration(&self) -> Duration {
        match self.speed {
            100 => Duration::from_millis(10),
            25 => Duration::from_millis(30),
            5 => Duration::from_millis(100),
            _ => Duration::from_millis(450),
        }
    }

    pub fn set_speed(&mut self, speed: u32) {
        self.speed = match speed {
            1 | 5 | 25 | 100 => speed,
            s if s >= 50 => 100,
            s if s >= 15 => 25,
            s if s >= 3 => 5,
            _ => 1,
        };
    }

    pub fn snapshot(&self, ind_reg: &IndicatorRegistry) -> ReplayServerMsg {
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

    pub fn step_forward(&mut self, ind_reg: &IndicatorRegistry) -> Option<ReplayServerMsg> {
        if self.bars.is_empty() || self.cursor + 1 >= self.bars.len() {
            self.playing = false;
            return None;
        }
        self.cursor += 1;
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

    pub fn seek_date(&mut self, date: &str, ind_reg: &IndicatorRegistry) -> ReplayServerMsg {
        self.playing = false;
        self.cursor = find_cursor_for_date(&self.bars, date);
        self.snapshot(ind_reg)
    }

    pub fn seek_index(&mut self, index: usize, ind_reg: &IndicatorRegistry) -> ReplayServerMsg {
        self.playing = false;
        self.cursor = index.min(self.bars.len().saturating_sub(1));
        self.snapshot(ind_reg)
    }

    pub fn update_indicators(
        &mut self,
        indicators: Vec<IndicatorInstanceRequest>,
        ind_reg: &IndicatorRegistry,
    ) -> ReplayServerMsg {
        self.indicators = indicators;
        self.snapshot(ind_reg)
    }

    pub fn status_msg(&self) -> ReplayServerMsg {
        ReplayServerMsg::Status {
            cursor: self.cursor,
            total_bars: self.bars.len(),
            playing: self.playing,
            speed: self.speed,
        }
    }
}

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

async fn send_json(socket: &mut WebSocket, msg: &ReplayServerMsg) -> Result<(), axum::Error> {
    let text = serde_json::to_string(msg).unwrap_or_else(|_| "{}".to_string());
    socket.send(Message::Text(text)).await
}
