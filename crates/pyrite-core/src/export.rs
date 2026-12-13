//! IS-clamped Parquet feature export and SHA-256 manifest verification ("Single Feature Truth").
//!
//! # Plain-English Role
//! When an external Python/ML runner or LLM agent trains a model for Pyrite, we never want two
//! separate codebases computing slightly different RSI/ATR/TA-Lib formulas or accidentally reading
//! past the in-sample cutoff. This module enforces **Single Feature Truth**: Pyrite exports one
//! authoritative, strictly IS-blinded Parquet file containing OHLCV bars plus any requested subset
//! of Pyrite's 167 causal indicators, and seals it with a cryptographic SHA-256 manifest so runners
//! and Truncated-Prefix Canary probes operate on provably identical, tamper-evident inputs.
//!
//! # Exact Mechanism
//! 1. `export_is_features` queries `VaultEngine::load_bars` with `oos_override = None` (hard IS lock)
//!    and applies optional sub-IS truncation (`cutoff_date` and/or exact epoch-second `cutoff_sec`)
//!    used by canary prefix probes.
//! 2. Requested `IndicatorInstanceRequest` items are evaluated causally on that exact truncated bar
//!    slice via `IndicatorRegistry::compute_many`, and materialized into deterministic
//!    `feat__<instance_slug>__<series_label_slug>` Float64 columns (with warm-up / non-finite points
//!    encoded as Parquet nulls).
//! 3. After writing `<export_id>.parquet`, `sha256_hex` computes a pure-Rust FIPS 180-4 SHA-256 hex
//!    digest over the raw file bytes and records it in `<export_id>.manifest.json`.
//! 4. Before executing an external CLI runner, `verify_export_manifest` re-hashes the Parquet file
//!    on disk and fails closed if the file is missing or any byte has drifted.

use crate::indicators::{IndicatorInstanceRequest, IndicatorRegistry};
use crate::vault::{Timeframe, VaultEngine};
use anyhow::{anyhow, Result};
use chrono::Utc;
use polars::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs::File;
use std::path::Path;

/// Specification for exporting an IS-clamped OHLCV + causal indicator Parquet dataset.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureExportRequest {
    /// Target vault dataset identifier (e.g. `"multi_asset_etf_daily_20y_v1"`).
    pub vault_id: String,
    /// Ticker/symbol within `vault_id` to export.
    pub symbol: String,
    /// Target bar timeframe string (e.g. `"5m"`, `"1h"`, `"1d"`); defaults to `"1d"`.
    #[serde(default = "default_tf")]
    pub timeframe: String,
    /// Optional historical ceiling string (`YYYY-MM-DD`, `YYYY-MM-DD HH:MM[:SS]`, or RFC3339) strictly clamped to `<= vault.is_cutoff`
    #[serde(default)]
    pub cutoff_date: Option<String>,
    /// Optional exact Unix epoch-second ceiling strictly clamped to `<= vault.is_cutoff_sec` (preferred by Canary probes)
    #[serde(default)]
    pub cutoff_sec: Option<i64>,
    /// Subset of Pyrite's 167 causal indicators to precompute into Parquet columns
    #[serde(default)]
    pub indicators: Vec<IndicatorInstanceRequest>,
    /// Optional explicit filename prefix (used by Canary probes)
    #[serde(default)]
    pub export_id_prefix: Option<String>,
}

/// Default timeframe (`"1d"`) when omitted from a `FeatureExportRequest`.
fn default_tf() -> String {
    "1d".to_string()
}

/// Immutable provenance and SHA-256 integrity manifest emitted alongside an exported Parquet bundle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureExportManifest {
    /// Unique identifier (`<prefix>_<epoch_ms>`) stem shared by the `.parquet` and `.manifest.json` files.
    pub export_id: String,
    /// Absolute or resolved filesystem path to the exported `.parquet` file.
    pub parquet_path: String,
    /// Filesystem path to the serialized `.manifest.json` sidecar file.
    pub manifest_path: String,
    /// Source vault identifier from which bars were loaded.
    pub vault_id: String,
    /// Exported symbol ticker.
    pub symbol: String,
    /// Effective resampled timeframe string (e.g. `"1d"`, `"15m"`).
    pub timeframe: String,
    /// Vault-level in-sample ceiling date (`<YYYY-MM-DD>`).
    pub vault_is_cutoff: String,
    /// Formatted timestamp string of the final exported bar (`<= vault_is_cutoff`).
    pub effective_cutoff: String,
    /// Exact Unix epoch seconds of the final exported bar.
    pub effective_cutoff_sec: i64,
    /// `true` if a requested `cutoff_date` or `cutoff_sec` exceeded the vault's IS ceiling and was clamped.
    pub truncated_at_is_ceiling: bool,
    /// Number of chronological bar rows written to the Parquet file.
    pub row_count: usize,
    /// Ordered list of all OHLCV and `feat__*` column names in the Parquet schema.
    pub columns: Vec<String>,
    /// Lowercase 64-character hex FIPS 180-4 SHA-256 digest of the on-disk Parquet file bytes.
    pub sha256: String,
    /// RFC 3339 UTC timestamp recording when the export was generated.
    pub created_at: String,
}

/// Normalize an arbitrary label into a lowercase ASCII snake_case identifier suitable for Parquet columns and filenames.
///
/// Consecutive non-alphanumeric characters collapse into a single `_`, leading/trailing underscores
/// are stripped, and degenerate symbol-only inputs fall back to `"col"`.
pub fn slugify(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_us = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_us = false;
        } else if !prev_us && !out.is_empty() {
            out.push('_');
            prev_us = true;
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.is_empty() {
        "col".to_string()
    } else {
        trimmed
    }
}

/// Export IS-blinded OHLCV bars plus any requested subset of Pyrite's 167 causal indicators
/// to a local Parquet file + JSON manifest. Strictly enforces `effective_cutoff <= vault.is_cutoff`.
pub fn export_is_features(
    vault_engine: &VaultEngine,
    indicators: &IndicatorRegistry,
    exports_dir: &Path,
    req: &FeatureExportRequest,
) -> Result<FeatureExportManifest> {
    // Fail loudly if caller passed an explicit non-empty cutoff_date that cannot be parsed (B2)
    if let Some(c_str) = req.cutoff_date.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if crate::vault::parse_date_to_ms_end(c_str).is_none() {
            return Err(anyhow!(
                "Unparseable cutoff_date '{}' for {}/{} (expected YYYY-MM-DD, YYYY-MM-DD HH:MM[:SS], or RFC3339)",
                c_str,
                req.vault_id,
                req.symbol
            ));
        }
    }

    let tf = Timeframe::parse(&req.timeframe)?;
    let mut bar_res = vault_engine.load_bars(
        &req.vault_id,
        &req.symbol,
        tf,
        None,
        req.cutoff_date.as_deref(),
        None, // HARD IS BLINDING: OOS is never exported here
    )?;

    // Apply exact second-granularity truncation when requested (critical for intraday canary prefix probes
    // where multiple bars share the same calendar date).
    let mut truncated_at_is = bar_res.truncated_at_is_ceiling;
    if let Some(req_sec) = req.cutoff_sec {
        if req_sec > bar_res.is_cutoff_sec {
            truncated_at_is = true;
        }
        let ceiling_sec = req_sec.min(bar_res.is_cutoff_sec);
        bar_res.bars.retain(|b| b.time <= ceiling_sec);
    }

    if bar_res.bars.is_empty() {
        return Err(anyhow!(
            "No IS bars available for {}/{} ({}) up to cutoff_date={:?} cutoff_sec={:?}",
            req.vault_id,
            req.symbol,
            tf.as_str(),
            req.cutoff_date,
            req.cutoff_sec
        ));
    }

    let n = bar_res.bars.len();
    let last_bar = bar_res.bars.last().unwrap();
    let effective_cutoff = last_bar.date_str.clone();
    let effective_cutoff_sec = last_bar.time;

    // Precompute requested causal indicators strictly on the IS-clamped slice
    let ind_outputs = if req.indicators.is_empty() {
        Vec::new()
    } else {
        indicators.compute_many(&bar_res.bars, &req.indicators)?
    };

    let times: Vec<i64> = bar_res.bars.iter().map(|b| b.time).collect();
    let dates: Vec<String> = bar_res.bars.iter().map(|b| b.date_str.clone()).collect();
    let opens: Vec<f64> = bar_res.bars.iter().map(|b| b.open).collect();
    let highs: Vec<f64> = bar_res.bars.iter().map(|b| b.high).collect();
    let lows: Vec<f64> = bar_res.bars.iter().map(|b| b.low).collect();
    let closes: Vec<f64> = bar_res.bars.iter().map(|b| b.close).collect();
    let volumes: Vec<f64> = bar_res.bars.iter().map(|b| b.volume).collect();

    let mut cols: Vec<Column> = vec![
        Column::new("time".into(), times),
        Column::new("date".into(), dates),
        Column::new("open".into(), opens),
        Column::new("high".into(), highs),
        Column::new("low".into(), lows),
        Column::new("close".into(), closes),
        Column::new("volume".into(), volumes),
    ];

    let mut used_names: HashSet<String> = [
        "time", "date", "open", "high", "low", "close", "volume",
    ]
    .into_iter()
    .map(String::from)
    .collect();

    // Namespace every computed series as `feat__<instance>__<series>` and append `_{idx}` on collisions
    // (e.g. multi-output indicators with duplicate cleaned labels) so Polars DataFrame construction never fails.
    for out in &ind_outputs {
        let inst_slug = slugify(&out.instance_id);
        for (idx, ser) in out.series.iter().enumerate() {
            let lbl_slug = slugify(&ser.label);
            let mut cname = format!("feat__{inst_slug}__{lbl_slug}");
            if !used_names.insert(cname.clone()) {
                cname = format!("feat__{inst_slug}__{lbl_slug}_{idx}");
                used_names.insert(cname.clone());
            }
            // Encode lookback warm-up `None`s and any NaN/Inf values cleanly as Parquet nulls.
            let vals: Vec<Option<f64>> = (0..n)
                .map(|i| ser.points.get(i).and_then(|p| p.value).filter(|v| v.is_finite()))
                .collect();
            cols.push(Column::new(cname.into(), vals));
        }
    }

    let col_names: Vec<String> = cols.iter().map(|c| c.name().to_string()).collect();
    let mut df = DataFrame::new_infer_height(cols)?;

    std::fs::create_dir_all(exports_dir)?;
    let ts_ms = Utc::now().timestamp_millis();
    let prefix = req
        .export_id_prefix
        .as_deref()
        .map(slugify)
        .unwrap_or_else(|| format!("{}_{}_{}", slugify(&req.vault_id), slugify(&req.symbol), tf.as_str()));
    let export_id = format!("{prefix}_{ts_ms}");
    let parquet_path = exports_dir.join(format!("{export_id}.parquet"));
    let manifest_path = exports_dir.join(format!("{export_id}.manifest.json"));

    {
        let mut f = File::create(&parquet_path)?;
        ParquetWriter::new(&mut f).finish(&mut df)?;
    }

    // Hash the exact serialized Parquet bytes after closing the file handle.
    let raw_bytes = std::fs::read(&parquet_path)?;
    let sha256 = sha256_hex(&raw_bytes);

    let manifest = FeatureExportManifest {
        export_id,
        parquet_path: parquet_path.display().to_string(),
        manifest_path: manifest_path.display().to_string(),
        vault_id: req.vault_id.clone(),
        symbol: req.symbol.clone(),
        timeframe: tf.as_str().to_string(),
        vault_is_cutoff: bar_res.is_cutoff,
        effective_cutoff,
        effective_cutoff_sec,
        truncated_at_is_ceiling: truncated_at_is,
        row_count: n,
        columns: col_names,
        sha256,
        created_at: Utc::now().to_rfc3339(),
    };

    std::fs::write(&manifest_path, serde_json::to_string_pretty(&manifest)?)?;
    Ok(manifest)
}

/// Verify that an exported Parquet file still exists on disk and its byte-level SHA-256 digest
/// matches `manifest.sha256` (W7 integrity check before runner invocation).
pub fn verify_export_manifest(manifest: &FeatureExportManifest) -> Result<()> {
    let pq_path = Path::new(&manifest.parquet_path);
    if !pq_path.is_file() {
        return Err(anyhow!(
            "Exported Parquet file missing on disk: {}",
            manifest.parquet_path
        ));
    }
    let bytes = std::fs::read(pq_path)?;
    let actual = sha256_hex(&bytes);
    if !actual.eq_ignore_ascii_case(&manifest.sha256) {
        return Err(anyhow!(
            "SHA-256 manifest integrity mismatch for {}: expected {}, got {}",
            manifest.parquet_path,
            manifest.sha256,
            actual
        ));
    }
    Ok(())
}

/// Pure-Rust FIPS 180-4 SHA-256 hex digest (zero external crate overhead).
pub fn sha256_hex(data: &[u8]) -> String {
    // First 32 bits of the fractional parts of the cube roots of the first 64 primes.
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    // Initial hash values: fractional parts of the square roots of the first 8 primes.
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];

    // Merkle–Damgård padding: append a single `1` bit (`0x80`), pad with zero bytes to 56 mod 64,
    // then append the 64-bit big-endian message bit length.
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    // Process each 512-bit (64-byte) block through the 64-round message schedule & compression loop.
    let (chunks, _) = msg.as_chunks::<64>();
    for chunk in chunks {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut hex = String::with_capacity(64);
    for word in h {
        hex.push_str(&format!("{word:08x}"));
    }
    hex
}
