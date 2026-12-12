use anyhow::{Context, Result};
use chrono::Utc;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DrawingPoint {
    pub time: i64,
    pub price: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DrawingRecord {
    pub id: String,
    pub vault_id: String,
    pub symbol: String,
    pub timeframe: String,
    pub tool_type: String,
    pub points: Vec<DrawingPoint>,
    #[serde(default)]
    pub style: Value,
    #[serde(default)]
    pub created_at: String,
    #[serde(default)]
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrategyRunSummary {
    pub run_id: String,
    pub vault_id: String,
    pub symbol: String,
    pub timeframe: String,
    pub strategy_id: String,
    pub verdict: String,
    pub sharpe_ann: f64,
    pub dsr: f64,
    pub pbo: f64,
    pub max_drawdown: f64,
    pub params_json: String,
    pub created_at: String,
}

#[derive(Clone)]
pub struct PyriteDb {
    path: PathBuf,
    conn: Arc<Mutex<Connection>>,
}

impl PyriteDb {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("Creating DB dir {}", parent.display()))?;
        }
        let conn = Connection::open(&path)
            .with_context(|| format!("Opening SQLite database {}", path.display()))?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA foreign_keys = ON;
             CREATE TABLE IF NOT EXISTS drawings (
                 id TEXT PRIMARY KEY,
                 vault_id TEXT NOT NULL,
                 symbol TEXT NOT NULL,
                 timeframe TEXT NOT NULL,
                 tool_type TEXT NOT NULL,
                 points_json TEXT NOT NULL,
                 style_json TEXT NOT NULL,
                 created_at TEXT NOT NULL,
                 updated_at TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_drawings_scope
                 ON drawings(vault_id, symbol, timeframe);

             CREATE TABLE IF NOT EXISTS layouts (
                 layout_key TEXT PRIMARY KEY,
                 state_json TEXT NOT NULL,
                 updated_at TEXT NOT NULL
             );

             CREATE TABLE IF NOT EXISTS strategy_runs (
                 run_id TEXT PRIMARY KEY,
                 vault_id TEXT NOT NULL,
                 symbol TEXT NOT NULL,
                 timeframe TEXT NOT NULL,
                 strategy_id TEXT NOT NULL,
                 params_json TEXT NOT NULL,
                 verdict TEXT NOT NULL,
                 sharpe_ann REAL NOT NULL,
                 dsr REAL NOT NULL,
                 pbo REAL NOT NULL,
                 max_drawdown REAL NOT NULL,
                 summary_json TEXT NOT NULL,
                 created_at TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_runs_vault_created
                 ON strategy_runs(vault_id, created_at DESC);",
        )?;

        Ok(Self {
            path,
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn list_drawings(
        &self,
        vault_id: &str,
        symbol: &str,
        timeframe: &str,
    ) -> Result<Vec<DrawingRecord>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT id, vault_id, symbol, timeframe, tool_type, points_json, style_json, created_at, updated_at \
             FROM drawings \
             WHERE vault_id = ?1 AND symbol = ?2 AND timeframe = ?3 \
             ORDER BY created_at ASC",
        )?;
        let rows = stmt.query_map(params![vault_id, symbol, timeframe], |r| {
            let points_raw: String = r.get(5)?;
            let style_raw: String = r.get(6)?;
            let points: Vec<DrawingPoint> =
                serde_json::from_str(&points_raw).unwrap_or_default();
            let style: Value = serde_json::from_str(&style_raw).unwrap_or(Value::Null);
            Ok(DrawingRecord {
                id: r.get(0)?,
                vault_id: r.get(1)?,
                symbol: r.get(2)?,
                timeframe: r.get(3)?,
                tool_type: r.get(4)?,
                points,
                style,
                created_at: r.get(7)?,
                updated_at: r.get(8)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    pub fn upsert_drawing(&self, mut drawing: DrawingRecord) -> Result<DrawingRecord> {
        let now = Utc::now().to_rfc3339();
        if drawing.created_at.is_empty() {
            drawing.created_at = now.clone();
        }
        drawing.updated_at = now;
        let points_json = serde_json::to_string(&drawing.points)?;
        let style_json = serde_json::to_string(&drawing.style)?;

        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO drawings (id, vault_id, symbol, timeframe, tool_type, points_json, style_json, created_at, updated_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9) \
             ON CONFLICT(id) DO UPDATE SET \
               tool_type = excluded.tool_type, \
               points_json = excluded.points_json, \
               style_json = excluded.style_json, \
               updated_at = excluded.updated_at",
            params![
                drawing.id,
                drawing.vault_id,
                drawing.symbol,
                drawing.timeframe,
                drawing.tool_type,
                points_json,
                style_json,
                drawing.created_at,
                drawing.updated_at
            ],
        )?;
        Ok(drawing)
    }

    pub fn delete_drawing(&self, id: &str) -> Result<bool> {
        let conn = self.conn.lock().unwrap();
        let n = conn.execute("DELETE FROM drawings WHERE id = ?1", params![id])?;
        Ok(n > 0)
    }

    pub fn clear_drawings(&self, vault_id: &str, symbol: &str, timeframe: &str) -> Result<usize> {
        let conn = self.conn.lock().unwrap();
        let n = conn.execute(
            "DELETE FROM drawings WHERE vault_id = ?1 AND symbol = ?2 AND timeframe = ?3",
            params![vault_id, symbol, timeframe],
        )?;
        Ok(n)
    }

    pub fn get_layout(&self, layout_key: &str) -> Result<Option<Value>> {
        let conn = self.conn.lock().unwrap();
        let raw: Option<String> = conn
            .query_row(
                "SELECT state_json FROM layouts WHERE layout_key = ?1",
                params![layout_key],
                |r| r.get(0),
            )
            .optional()?;
        match raw {
            Some(s) => Ok(Some(serde_json::from_str(&s)?)),
            None => Ok(None),
        }
    }

    pub fn save_layout(&self, layout_key: &str, state: &Value) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let raw = serde_json::to_string(state)?;
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO layouts (layout_key, state_json, updated_at) VALUES (?1, ?2, ?3) \
             ON CONFLICT(layout_key) DO UPDATE SET state_json = excluded.state_json, updated_at = excluded.updated_at",
            params![layout_key, raw, now],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_strategy_run(
        &self,
        run_id: &str,
        vault_id: &str,
        symbol: &str,
        timeframe: &str,
        strategy_id: &str,
        params_val: &Value,
        verdict: &str,
        sharpe_ann: f64,
        dsr: f64,
        pbo: f64,
        max_drawdown: f64,
        summary_val: &Value,
    ) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let params_json = serde_json::to_string(params_val)?;
        let summary_json = serde_json::to_string(summary_val)?;
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT OR REPLACE INTO strategy_runs \
             (run_id, vault_id, symbol, timeframe, strategy_id, params_json, verdict, sharpe_ann, dsr, pbo, max_drawdown, summary_json, created_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
            params![
                run_id,
                vault_id,
                symbol,
                timeframe,
                strategy_id,
                params_json,
                verdict,
                sharpe_ann,
                dsr,
                pbo,
                max_drawdown,
                summary_json,
                now
            ],
        )?;
        Ok(())
    }

    pub fn list_strategy_runs(&self, vault_id: Option<&str>, limit: usize) -> Result<Vec<StrategyRunSummary>> {
        let conn = self.conn.lock().unwrap();
        let mut out = Vec::new();
        if let Some(vid) = vault_id {
            let mut stmt = conn.prepare(
                "SELECT run_id, vault_id, symbol, timeframe, strategy_id, verdict, sharpe_ann, dsr, pbo, max_drawdown, params_json, created_at \
                 FROM strategy_runs WHERE vault_id = ?1 ORDER BY created_at DESC LIMIT ?2",
            )?;
            let rows = stmt.query_map(params![vid, limit as i64], map_run_row)?;
            for r in rows {
                out.push(r?);
            }
        } else {
            let mut stmt = conn.prepare(
                "SELECT run_id, vault_id, symbol, timeframe, strategy_id, verdict, sharpe_ann, dsr, pbo, max_drawdown, params_json, created_at \
                 FROM strategy_runs ORDER BY created_at DESC LIMIT ?1",
            )?;
            let rows = stmt.query_map(params![limit as i64], map_run_row)?;
            for r in rows {
                out.push(r?);
            }
        }
        Ok(out)
    }
}

fn map_run_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<StrategyRunSummary> {
    Ok(StrategyRunSummary {
        run_id: r.get(0)?,
        vault_id: r.get(1)?,
        symbol: r.get(2)?,
        timeframe: r.get(3)?,
        strategy_id: r.get(4)?,
        verdict: r.get(5)?,
        sharpe_ann: r.get(6)?,
        dsr: r.get(7)?,
        pbo: r.get(8)?,
        max_drawdown: r.get(9)?,
        params_json: r.get(10)?,
        created_at: r.get(11)?,
    })
}
