# Pyrite Phase 2 — ML Testing Architecture Decision Record & Implementation Spec

**Status:** Approved — Defaults Locked (`P1=B`, `P2=A`, `P3=B`, `P4=A`)  
**Date:** 2026-12-12  
**Scope:** `pyrite-core`, `pyrite-server`, SQLite state (`state/pyrite.db`), MCP server (`/mcp` & `--mcp-stdio`), and React GUI (`frontend/`)  
**Hard Guardrails:** Zero Python runtime in Pyrite; zero ML C-FFI (`lib_lightgbm.so` rejected); zero modifications to `build-A-bot` or `soak.service` (`127.0.0.1:8787`).

---

## 1. Architecture Decision Record (Locked Decisions)

These four decisions are finalized and govern all Phase 2 implementation work.

### ADR-001: Hybrid Pure-Rust Judge + Separate External Python ML Lab (Option A)
- **Decision:** Keep Pyrite 100% pure Rust (`axum`, `tokio`, `polars`, `rusqlite`) as the immutable falsification courtroom, 167-indicator feature engine, kill-gate judge, DSR ledger, and visual replay/autopsy GUI. Conduct all ML training (`LightGBM`, `XGBoost`, `CatBoost`, `PyTorch`, `SHAP`, `Optuna`) in a **separate, disposable external Python workspace** (managed with its own `uv` venv outside the `pyrite` repo and outside `build-A-bot`).
- **Rejected / Deferred:**
  - *Rejected:* Dynamic C-FFI linking of `lib_lightgbm.so` inside Rust (adds binary fragility and still misses XGBoost/CatBoost/PyTorch/SHAP).
  - *Deferred:* Any built-in GUI ML trainer. If a quick in-GUI sanity baseline is ever added in a future phase, it will be pure-Rust regularized linear/Ridge regression — never LightGBM C-FFI or embedded Python/PyO3.

### ADR-002: Three-Part Ecosystem Boundary (Eliminating the "Two Judges" Problem)
```
┌──────────────────────────────────────┐       Read-only Parquet vaults
│  build-A-bot (127.0.0.1:8787)        │───────────────────────────────────────┐
│  • Upstream data vault feeder        │                                       ▼
│  • Downstream live/paper execution   │                       ┌───────────────────────────────┐
│    (soak.service, OANDA M15)         │                       │  Pyrite (127.0.0.1:8788)      │
│  • Legacy Python falsification       │                       │  SINGLE JUDGE & LEDGER        │
│    harness retired into Pyrite       │                       │  • Hard IS blinding           │
└──────────────────────────────────────┘                       │  • 167 causal indicators      │
                                                               │  • Feature Parquet exporter   │
┌──────────────────────────────────────┐   IS Parquet export   │  • 7 kill gates & DSR ledger  │
│  External Python ML Lab (isolated)   │◄──────────────────────│  • Truncated-Prefix Canary    │
│  • Separate uv venv (never touches   │                       │  • MCP server (HTTP & stdio)  │
│    soak.service's Python env)        │   CLI runner / MCP    │  • Replay & Drop Investigator │
│  • Optimizes statistical loss ONLY   │──────────────────────►└───────────────────────────────┘
│    (log-loss, Huber, rank IC)        │   weights.parquet
│  • Never computes PnL or Sharpe      │   + optional diag
└──────────────────────────────────────┘
```
- **Single Judge Rule:** `build-A-bot` owns data ingestion/vault sealing and live/paper execution (`soak.service`). Python ML scripts optimize statistical targets only. **Pyrite is the sole authority** that converts weights into simulated PnL, applies realistic/2x friction, increments the DSR trial ledger, and renders verdicts.

### ADR-003: Anti-Leakage via Single Feature Truth + Truncated-Prefix Canary
- **Single Feature Truth:** Pyrite exports IS-blinded OHLCV bars and precomputed matrices of any requested subset of its **167 causal indicators** to local Parquet files. External ML scripts consume Pyrite's exported features directly instead of recomputing indicators in Python (eliminating train/serve and TA-Lib alignment drift).
- **Language-Agnostic CLI Contract:** External ML experiments register a deterministic CLI invocation template (e.g., `<cmd> --input <features.parquet> --cutoff <YYYY-MM-DD> --out <weights.parquet> --seed <u64>`). Pyrite invokes it purely as a blind OS subprocess (`std::process::Command`) with zero Python knowledge or dependency.
- **Truncated-Prefix Canary:** To mathematically catch hidden leakage inside external training loops (full-dataset scalers, unpurged CV, target leakage), Pyrite materializes two truncated historical IS views (`T_probe_1`, `T_probe_2`, strictly `<= is_cutoff`), runs the registered CLI against each truncated export, and verifies that emitted weights for all timestamps `<= T_probe` match the full-IS submission within tolerance. Any drift fails the `causality` kill gate.

### ADR-004: Honest DSR Accounting, Hypothesis Pre-Registration & Visual Autopsy
- **Hypothesis Pre-Registration & Trial Budgets:** Before submitting candidates, the human or LLM opens a hypothesis (`open_hypothesis`) specifying thesis, target vault/symbol, and a fixed trial budget (default `20` trials). Every evaluated baseline candidate increments the SQLite ledger until the hypothesis reaches `EXHAUSTED`.
- **Visual Autopsy First-Class Support:** External ML runs persist full curves, trade markers, drawdown events, and optional per-bar ML diagnostics (fold IDs, model probabilities, top-3 SHAP drivers) so Pyrite's Causal Bar Replay and Severe-Drop Investigator cleanly separate unavoidable macro shocks from model failure modes.

---

## 2. Verified Current-State Codebase Audit

Every path, struct, line number, table, and count below was verified directly from disk on `2026-12-12`.

### 2.1 Configuration & Blinding Layer (`pyrite-core`)
| Component | Verified Location | Current Implementation | Phase 2 Impact |
| :--- | :--- | :--- | :--- |
| Config loader | `pyrite.toml`, `crates/pyrite-core/src/config.rs:5-119` | `PyriteConfig` resolves `project_root`, `bab_root`, `vault_root` (`/mnt/storage/mystuf/oos_vault/build-A-bot`), `bind_addr` (`127.0.0.1:8788`), `db_path` (`state/pyrite.db`), `oos_audit_log`, `experiments_dir`, `frontend_dist`. | Add optional `exports_dir` (default `state/exports`) and `canary_timeout_secs` (default `300`) to `RawPyriteConfig` / `PyriteConfig`. |
| Blinding guardrail | `crates/pyrite-core/src/blinding.rs:9-193` | `VaultTier` (`Is`, `Oos1`, `Oos2`), `validate_tier_access`, `enforce_is_ceiling_lazy` hard-truncating Polars `LazyFrame` at `is_cutoff_ms`. | Reuse `enforce_is_ceiling_lazy` for all feature exports and canary truncations (`effective_cutoff_ms = min(requested_cutoff_ms, is_cutoff_ms)`). |
| Vault & Polars reader | `crates/pyrite-core/src/vault.rs:12-160`, `crates/pyrite-core/Cargo.toml:16-26` | Discovers 13 vaults (12 sealed Parquet vaults + `intraday_equities_5m`). Polars `0.55` enabled with `lazy`, `parquet`, `csv`, `temporal`, `dtype-slim`, `dtype-i8`, `dtype-i16`, `rolling_window`, `dynamic_group_by`. | Already includes `parquet` read/write (`ParquetWriter` already used in `core_tests.rs:140`). Zero new heavy Polars features required for Parquet feature export. |

### 2.2 Indicators, Falsification & Drawdowns (`pyrite-core`)
| Component | Verified Location | Current Implementation | Phase 2 Impact |
| :--- | :--- | :--- | :--- |
| Indicator registry | `crates/pyrite-core/src/indicators/mod.rs:99-201` | `IndicatorRegistry::with_defaults()` exposes **167** causal indicators (`5` Pyrite Core + `4` `build-A-bot` Lab Features + `158` dynamically loaded C TA-Lib functions via `talib_ffi.rs`). | Called directly by new `export.rs` module to materialize wide causal feature Parquet matrices. |
| Kill-gate runner | `crates/pyrite-core/src/falsification/runner.rs:549-1077` | `run_falsification_with_strategy` runs 7 gates (`causality`, `dsr`, `pbo`, `friction_2x`, `perturbation`, `max_drawdown`, `regime_concentration`). | **Audit Finding #1:** `evaluate_external_experiment` (`runner.rs:798-970`) currently hardcodes `causality_diff = 0.0` (`runner.rs:937`) because it accepts raw weights without a reproducible runner contract. Phase 2 replaces this with real Truncated-Prefix Canary execution or marks the gate `UNVERIFIED_EXTERNAL` if run without a CLI contract. |
| DSR trial lookup | `crates/pyrite-core/src/falsification/runner.rs:1052-1074`, `stats.rs:1-525` | `read_ledger_selection_srs(vault_root, dataset_id)` opens `build-A-bot/trial_ledger.sqlite3` read-only (`355` total rows, `71` `baseline_selection` trials across `12` sealed vaults). | **Audit Finding #2:** `read_ledger_selection_srs` currently ignores trials run inside Pyrite's own `state/pyrite.db` (`strategy_runs`). Phase 2 unifies DSR trial accounting into `state/pyrite.db` (see Open Parameter P2 & P4). |
| External submission | `crates/pyrite-core/src/falsification/runner.rs:116-148` | `ExternalSignalPoint { time: i64, weight: f64 }` and `ExternalExperimentRequest` accept JSON weight arrays only. | **Audit Finding #3:** No Parquet weight input path, no `hypothesis_id`, no `runner_contract`, and no optional per-bar ML diagnostics (`fold_id`, `raw_prob`, `confidence`, `top_drivers`). |
| Drawdown detector | `crates/pyrite-core/src/falsification/drawdowns.rs:8-137` | `detect_drawdown_events` returns top 6 peak-to-trough episodes with `worst_bar_time`, `worst_bar_date`, `worst_bar_return_pct`, `worst_bar_price`. | Enrich with optional `worst_bar_drivers` (top-3 SHAP/feature attributions if present in ML submission). |

### 2.3 Server, SQLite, MCP & Frontend (`pyrite-server`, `frontend/`)
| Component | Verified Location | Current Implementation | Phase 2 Impact |
| :--- | :--- | :--- | :--- |
| SQLite DB (`state/pyrite.db`) | `crates/pyrite-server/src/db.rs:68-520` | 5 existing tables in WAL mode: `drawings`, `layouts`, `strategy_runs`, `custom_strategies`, `experiment_results`. | Add 4 additive tables (`hypotheses`, `dsr_trials`, `external_runners`, `canary_audits`) via `CREATE TABLE IF NOT EXISTS`. Zero destructive migrations. |
| HTTP & WS routes | `crates/pyrite-server/src/lib.rs:58-98` | `/api/{health,vaults,bars,indicators/catalog,indicators/compute,strategies/catalog,custom-strategies,custom-strategies/:id,custom-strategies/run,falsification/run,falsification/runs,experiments/external,experiments/:run_id,investigate/drop,mcp/info,artifacts,artifacts/load,drawings,drawings/:id,layout,ws/replay}` + `POST /mcp`. | Add `/api/export/features`, `/api/hypotheses`, `/api/hypotheses/:id`, `/api/hypotheses/:id/close`, `/api/runners`, `/api/experiments/run-external`. |
| Pure-Rust MCP Server | `crates/pyrite-server/src/mcp.rs:73-570`, `main.rs:26-38` | Dual transport (HTTP `POST /mcp` + `--mcp-stdio`), protocol `2024-11-05`, **11 tools**: `list_vaults`, `get_bars`, `list_indicators`, `compute_indicators`, `list_strategies`, `create_dsl_strategy`, `run_falsification`, `submit_external_experiment`, `get_drawdown_events`, `investigate_drop_news`, `pin_chart_note`. | Add 5 new MCP tools (`export_is_features`, `open_hypothesis`, `list_hypotheses`, `close_hypothesis`, `run_external_runner`) and upgrade `submit_external_experiment` & `get_drawdown_events`. |
| Severe-Drop News & GUI | `crates/pyrite-server/src/news.rs:11-365`, `frontend/src/components/{ChartCanvas,FalsificationPanel,DropInvestigator}.tsx` | `investigate_drop` returns bar technicals + macro shock matches + dated Google News RSS headlines + optional auto-pinned SQLite note. | Surface hypothesis budget pill, ML fold retrain markers on `ChartCanvas.tsx`, probability/confidence sub-pane, and SHAP drivers inside `DropInvestigator.tsx`. |

### 2.4 Legacy `build-A-bot` Ledger Baseline (Read-Only Verified)
Verified read-only on `/mnt/storage/mystuf/oos_vault/build-A-bot/trial_ledger.sqlite3` (`355` total rows = `71` `baseline_selection` + `142` `friction_torture` + `142` `perturbation_audit`; tables: `hypotheses`, `trials`, `trial_diagnostics`, `oos_validation_gates`):
- `us_equities_daily_v4`: `11` baseline trials
- `us_equities_daily_15y_v1`: `10` baseline trials
- `multi_asset_etf_daily_20y_v1`, `crypto_perp_daily_6y_v1`, `g10_fx_daily_20y_v1`, `g10_fx_tr_20y_v1`, `us_equities_insider_congress_12y_v1`: `6` baseline trials each (`30` total)
- `alpaca_multi_asset_15y_v1`, `commodities_cot_daily_15y_v1`, `fixed_income_credit_daily_15y_v1`, `global_sector_reit_daily_20y_v1`, `vol_vrp_daily_15y_v1`: `4` baseline trials each (`20` total)

---

## 3. Concrete Phase 2 Interface Designs

### 3.1 Single Feature Truth — IS Feature & Bar Export
**New Module:** `crates/pyrite-core/src/export.rs`  
**HTTP Endpoint:** `POST /api/export/features`  
**MCP Tool:** `export_is_features`

```rust
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureExportRequest {
    pub vault_id: String,
    pub symbol: String, // or "*" in future multi-symbol panel exports
    #[serde(default = "default_tf")]
    pub timeframe: String,
    /// Optional historical ceiling strictly clamped to <= vault.is_cutoff (used by Canary)
    pub cutoff_date: Option<String>,
    /// Subset of Pyrite's 167 causal indicators to precompute as columns
    #[serde(default)]
    pub indicators: Vec<IndicatorInstanceRequest>,
    /// Output format: "parquet" (default)
    #[serde(default = "default_parquet_fmt")]
    pub format: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureExportManifest {
    pub export_id: String,
    pub parquet_path: String,
    pub manifest_path: String,
    pub vault_id: String,
    pub symbol: String,
    pub timeframe: String,
    pub vault_is_cutoff: String,
    pub effective_cutoff: String, // guaranteed <= vault_is_cutoff
    pub truncated_at_is_ceiling: bool,
    pub row_count: usize,
    pub columns: Vec<String>,     // ["time", "date", "open", "high", "low", "close", "volume", "ind__..."]
    pub sha256: String,
    pub created_at: String,
}
```

**Design Guarantees:**
1. Calls `VaultEngine::load_bars(..., oos_override = None)` so OOS rows can **never** enter an exported file.
2. Computes every requested indicator via `IndicatorRegistry::compute_many` on the truncated bar slice (`<= effective_cutoff`), naming feature columns deterministically as `feat__{instance_id}__{series_label_slug}`.
3. Writes `<exports_dir>/<export_id>.parquet` using Polars `ParquetWriter` + `<exports_dir>/<export_id>.manifest.json`.
4. External Python scripts simply read `pl.read_parquet(parquet_path)` — zero indicator recomputation, zero lookahead, and bit-identical feature alignment with Pyrite's chart!

---

### 3.2 Language-Agnostic CLI Runner Contract & Truncated-Prefix Canary
**New Modules:** `crates/pyrite-core/src/falsification/canary.rs`, `crates/pyrite-server/src/runner_exec.rs`  
**HTTP Endpoints:** `POST /api/runners`, `GET /api/runners`, `POST /api/experiments/run-external`  
**MCP Tool:** `run_external_runner`

#### CLI Contract (Strict OS Subprocess Boundary)
External ML scripts (Python, Julia, C++, Rust, anything executable) implement a single stateless CLI contract:

```bash
<executable> [fixed_args...] \
  --input <path/to/features.parquet> \
  --cutoff <YYYY-MM-DD> \
  --out <path/to/weights.parquet> \
  --seed <u64> \
  --mode <full_is|canary_probe>
```

**Output Parquet Schema (`weights.parquet`):**
| Column | Polars Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `time` | `Int64` | **Yes** | Unix epoch seconds matching input `features.parquet` `time` column |
| `weight` | `Float64` | **Yes** | Causal target weight in `[-1.0, 1.0]` computed using only rows `<= time` |
| `fold_id` | `Int32` | Optional | Walk-forward fold index (rendered as retrain vertical markers on chart) |
| `raw_prob` | `Float64` | Optional | Model predicted probability / raw score |
| `confidence` | `Float64` | Optional | Calibrated confidence or ensemble agreement `[0, 1]` |
| `top_drivers_json` | `String` | Optional | Compact JSON array of top-3 feature drivers, e.g. `[{"f":"natr_14","v":-0.41},...]` |

**Subprocess Safety Rules (`runner_exec.rs`):**
- Spawned directly via `tokio::process::Command::new(&runner.executable)` (NO `sh -c` shell interpolation).
- Environment scrubbed of `PYRITE_VAULT_ROOT` and `PYRITE_BAB_ROOT` so the subprocess cannot locate raw OOS vault paths via env vars; only `PYRITE_EXPORT_CUTOFF` and `PYRITE_SEED` are passed.
- Hard wall-clock timeout (`canary_timeout_secs`, default `300s`) with process termination on timeout.
- Deterministic `seed` passed identically to `full_is` and both canary probes.

#### Truncated-Prefix Canary Algorithm (`canary.rs`)
```
Full-IS Run:
  1. Pyrite exports IS features up to T_IS -> runs CLI -> gets w_full[0..N]
  2. (Depending on P1) Pyrite chooses 2 probe cutoffs inside IS:
       T_probe_1 = bar at floor(0.60 * N)
       T_probe_2 = bar at floor(0.80 * N)
  3. For each probe k in {1, 2}:
       a. Pyrite exports truncated Parquet containing ONLY rows <= T_probe_k
       b. Pyrite spawns registered CLI with --input <trunc_k.parquet> --cutoff <date(T_probe_k)> --seed <same_seed> --mode canary_probe
       c. Pyrite reads w_probe_k and compares against w_full for all bars t <= T_probe_k:
            diff_k = max_{t <= T_probe_k} |w_full[t] - w_probe_k[t]|
  4. causality_prefix_max_diff = max(diff_1, diff_2)
  5. Feed causality_prefix_max_diff into the `causality` kill gate:
       PASS if causality_prefix_max_diff <= canary_tolerance (default 1e-6 for stochastic/GBDT float determinism)
       KILL otherwise (leaks future scaler statistics, target lookahead, or non-deterministic seed handling!)
```
*Note:* Direct JSON/Parquet pushes via `submit_external_experiment` *without* a registered CLI runner cannot be re-executed on truncated prefixes; their `causality` kill gate is explicitly marked `FAILED / UNVERIFIED_EXTERNAL_NO_CANARY` (preventing unverified external scripts from ever receiving `SURVIVED_IS_GATES`!).

---

### 3.3 SQLite Hypothesis Pre-Registration, Trial Budgets & Unified DSR Ledger
**Modified File:** `crates/pyrite-server/src/db.rs`  
**New Module:** `crates/pyrite-core/src/falsification/ledger.rs`  
**New MCP Tools:** `open_hypothesis`, `list_hypotheses`, `close_hypothesis`

```sql
-- 1. Pre-registered research hypotheses with hard trial caps
CREATE TABLE IF NOT EXISTS hypotheses (
    hypothesis_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    thesis TEXT NOT NULL,
    vault_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    target_metric TEXT NOT NULL,          -- e.g. "5d_vol_adj_return_sign"
    trial_budget INTEGER NOT NULL DEFAULT 20 CHECK (trial_budget BETWEEN 1 AND 100),
    trials_used INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'OPEN' CHECK (status IN ('OPEN', 'EXHAUSTED', 'FALSIFIED', 'ARCHIVED')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- 2. Unified DSR trial accounting ledger (single source of truth)
CREATE TABLE IF NOT EXISTS dsr_trials (
    trial_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL UNIQUE,
    hypothesis_id TEXT REFERENCES hypotheses(hypothesis_id),
    vault_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    strategy_id TEXT NOT NULL,
    source TEXT NOT NULL,                 -- 'native_strategy' | 'dsl_strategy' | 'external_cli' | 'external_unverified' | 'legacy_bab_import'
    trial_kind TEXT NOT NULL DEFAULT 'baseline_selection'
        CHECK (trial_kind IN ('baseline_selection', 'friction_torture', 'perturbation_audit')),
    counts_toward_n INTEGER NOT NULL DEFAULT 1 CHECK (counts_toward_n IN (0, 1)),
    sr_per_obs REAL NOT NULL,
    sr_annualized REAL NOT NULL,
    n_obs INTEGER NOT NULL,
    skew REAL NOT NULL,
    kurt REAL NOT NULL,
    max_drawdown REAL NOT NULL,
    verdict TEXT NOT NULL,
    net_returns_blob BLOB,                -- optional compressed/JSON f64 vector for return-correlation effective N (see P2)
    recorded_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_dsr_trials_vault ON dsr_trials(vault_id, counts_toward_n);
CREATE INDEX IF NOT EXISTS idx_dsr_trials_hyp ON dsr_trials(hypothesis_id, counts_toward_n);

-- 3. Registered language-agnostic external CLI runners
CREATE TABLE IF NOT EXISTS external_runners (
    runner_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    executable TEXT NOT NULL,
    fixed_args_json TEXT NOT NULL,        -- JSON array of strings
    working_dir TEXT NOT NULL,
    default_seed INTEGER NOT NULL DEFAULT 42,
    timeout_secs INTEGER NOT NULL DEFAULT 300,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- 4. Truncated-Prefix Canary audit log
CREATE TABLE IF NOT EXISTS canary_audits (
    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    runner_id TEXT NOT NULL,
    probe_1_cutoff TEXT NOT NULL,
    probe_1_max_diff REAL NOT NULL,
    probe_2_cutoff TEXT NOT NULL,
    probe_2_max_diff REAL NOT NULL,
    tolerance REAL NOT NULL,
    passed INTEGER NOT NULL CHECK (passed IN (0, 1)),
    elapsed_ms INTEGER NOT NULL,
    detail TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);
```

**Enforcement Rules:**
- Submitting an experiment against an `EXHAUSTED` or `ARCHIVED` hypothesis returns HTTP `409 Conflict` / MCP `isError: true` with message `"Hypothesis '<id>' trial budget exhausted (20/20). Open a new thesis instead of p-hacking."`
- Every evaluated baseline candidate atomically writes to `dsr_trials` AND increments `hypotheses.trials_used` inside a single SQLite transaction, transitioning `status` to `EXHAUSTED` as soon as `trials_used >= trial_budget`.

---

### 3.4 Upgraded `submit_external_experiment` & Visual Autopsy Schema
**Modified Files:** `crates/pyrite-core/src/falsification/runner.rs`, `crates/pyrite-core/src/falsification/drawdowns.rs`, `crates/pyrite-server/src/mcp.rs`, `frontend/src/types.ts`, `frontend/src/components/{ChartCanvas,DropInvestigator,FalsificationPanel}.tsx`

```rust
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureDriver {
    pub feature: String,
    pub contribution: f64, // e.g., SHAP value or standardized beta * x
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExternalSignalPoint {
    pub time: i64,
    pub weight: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fold_id: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_prob: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_drivers: Vec<FeatureDriver>,
}
```

**Backward-Compatible `ExternalExperimentRequest` Additions:**
- `hypothesis_id: Option<String>` — links the trial to a pre-registered hypothesis and enforces budget.
- `weights_parquet_path: Option<String>` — read weights directly from Parquet instead of passing 5,000 JSON points over MCP text frames (keeps LLM context windows clean!).
- `runner_id: Option<String>` + `export_id: Option<String>` — enables Pyrite to run the Truncated-Prefix Canary automatically.

**Visual Autopsy Upgrades in React GUI:**
- **`ChartCanvas.tsx`:** When `fold_id` transitions (`fold_id[t] != fold_id[t-1]`), render subtle vertical retrain boundary lines (`RETRAIN F2`, `RETRAIN F3`) alongside trade markers; when `raw_prob` / `confidence` is present, render a synchronized confidence sub-pane.
- **`DropInvestigator.tsx`:** When investigating a severe drawdown event from an ML run, display the bar's `raw_prob`, `confidence`, and **Top-3 SHAP/Feature Drivers** directly beside the macro shock match and live dated Google News RSS headlines — making it immediately obvious whether the model got hit by an unforeseeable macro shock (e.g., Fed emergency cut) or trusted a broken/noisy feature!

---

## 4. Open Parameters for Human Sign-Off (P1–P4)

No code will be written until these four design knobs are confirmed.

| ID | Parameter | Options & Trade-Offs | Recommended Default |
| :--- | :--- | :--- | :--- |
| **P1** | **Canary Trigger Timing** | **A. Every external CLI run:** Maximum rigor; catches leakage immediately even on bad models, but triples compute time (`1 full + 2 probes`).<br>**B. Gate-first (lazy canary):** Run cheap 6 kill gates first (`~15ms` in Rust); run the 2 subprocess canary probes *only* if the candidate passes at least a baseline bar (e.g., `SR_ann > 0.30` and `2x_friction_SR > 0.0`) OR when explicitly forced via `force_canary: true`. Candidates that fail cheaply are marked `FALSIFIED_IS` without burning 2x training compute; **no candidate can ever get `SURVIVED_IS_GATES` without passing the canary.** | **Option B (Gate-first + `force_canary` override)** — saves ~80% ML training time on dead ideas while remaining 100% impossible to game for survival/promotion. |
| **P2** | **DSR Trial Accounting Scope (`N`)** | **A. Per-vault cumulative `N`:** Matches `build-A-bot`'s strict vault-level multiple-testing discipline.<br>**B. Per-hypothesis `N`:** Penalizes only trials inside the current hypothesis family (risks p-hacking by opening many similar hypotheses on the same vault).<br>**C. Vault-level effective independent trials (`N_eff`):** Compute both strict vault-level `N_total` (conservative) and correlation-adjusted `N_eff` from stored return streams (Bailey & López de Prado cluster/eigenvalue adjustment), gating on strict vault `N_total` while displaying both on the scorecard. | **Option A for kill-gate enforcement (strict vault-level `N`)** with **Hypothesis `trials_used / trial_budget`** shown alongside it; optionally compute `N_eff` as a diagnostic metric in Phase 2D. |
| **P3** | **Extended Per-Bar ML Diagnostics Schema** | **A. Minimal (`fold_id`, `raw_prob`):** Smallest payloads, renders fold markers and score pane.<br>**B. Full Autopsy (`fold_id`, `raw_prob`, `confidence`, `top_drivers` top-3 SHAP per bar, stored via Parquet input & summarized on drawdown bars):** Slightly wider Parquet file (~100 KB for 3,300 bars), unlocks full "why did the model bet here?" inspection inside `DropInvestigator.tsx`. | **Option B (Full Autopsy — all fields optional)** via Parquet weight submission, storing `top_drivers` for top drawdown/trade bars in `experiment_results` JSON so SQLite stays compact. |
| **P4** | **Legacy `build-A-bot` Trial Continuity** | **A. One-time read-only import of the `71` historical `baseline_selection` trials** from `/mnt/storage/mystuf/oos_vault/build-A-bot/trial_ledger.sqlite3` into Pyrite's `dsr_trials` (`source = 'legacy_bab_import'`) during Phase 2B migration — preserves exact historical DSR burn on all 12 vaults.<br>**B. Fresh zero-base ledger in Pyrite:** Cleaner start, but understates true historical multiple-testing burn on vaults already searched in `build-A-bot`. | **Option A (One-time idempotent import of all `71` `baseline_selection` rows)** — honest scientific accounting and lets `build-A-bot`'s Python falsification harness be cleanly retired. |

---

## 5. Phased Implementation Roadmap (Atomic, Single-Threaded PRs)

Each phase compiles cleanly, passes `cargo test --workspace` + `tsc --noEmit`, and delivers verifiable value before starting the next.

### Phase 2A — Single Feature Truth: IS Parquet Feature Exporter
- **Files:** `crates/pyrite-core/src/export.rs`, `crates/pyrite-core/src/config.rs`, `crates/pyrite-server/src/lib.rs`, `crates/pyrite-server/src/mcp.rs`
- **Deliverables:** `POST /api/export/features` + MCP `export_is_features`; writes IS-clamped `.parquet` + `.manifest.json` (`sha256`, `effective_cutoff <= is_cutoff`) using any subset of the 167 indicators.
- **Verification:** Core unit test confirming `cutoff_date > is_cutoff` is hard-clamped to `is_cutoff`, exported Parquet reads back with exact row counts and bit-identical indicator values to `IndicatorRegistry::compute_many`.

### Phase 2B — Hypothesis Pre-Registration, Trial Budgets & Unified DSR Ledger
- **Files:** `crates/pyrite-core/src/falsification/{ledger.rs,runner.rs}`, `crates/pyrite-server/src/{db.rs,lib.rs,mcp.rs}`
- **Deliverables:** Add `hypotheses` and `dsr_trials` tables to `state/pyrite.db`; implement `open_hypothesis`, `list_hypotheses`, `close_hypothesis` (HTTP + MCP); wire `runner.rs` DSR calculation to read from Pyrite's unified `dsr_trials` table (plus idempotent import of the `71` legacy `build-A-bot` baseline trials per P4).
- **Verification:** Tests proving budget exhaustion blocks trial `budget + 1` (`409` / MCP error) and that Pyrite-run strategies monotonically increment `dsr_n_trials` on the vault.

### Phase 2C — Language-Agnostic CLI Runner & Truncated-Prefix Canary
- **Files:** `crates/pyrite-core/src/falsification/canary.rs`, `crates/pyrite-server/src/{db.rs,runner_exec.rs,lib.rs,mcp.rs}`
- **Deliverables:** Add `external_runners` & `canary_audits` tables; Parquet weight reader in `evaluate_external_experiment`; OS subprocess executor with env scrubbing & timeout; 2-probe (`60%`, `80%`) Truncated-Prefix Canary feeding `causality_prefix_max_diff`.
- **Verification:** Automated test with two tiny mock shell/compiled test fixtures:
  1. A **clean causal** fixture passes both probes (`diff == 0.0`).
  2. A **deliberately leaky** fixture (normalizing close by whole-file mean!) is caught and **KILLED** by the canary (`diff > 1e-6`).

### Phase 2D — Visual Autopsy & GUI ML Surface
- **Files:** `crates/pyrite-core/src/falsification/{runner.rs,drawdowns.rs}`, `frontend/src/{types.ts,api.ts}`, `frontend/src/components/{ChartCanvas,FalsificationPanel,DropInvestigator}.tsx`
- **Deliverables:** Support optional `fold_id`, `raw_prob`, `confidence`, and `top_drivers` in `ExternalSignalPoint` / Parquet reader; render fold retrain vertical markers and confidence sub-pane in `ChartCanvas.tsx`; display hypothesis budget tracker in `FalsificationPanel.tsx`; display Top-3 SHAP/feature drivers inside `DropInvestigator.tsx` alongside macro shocks & Google News RSS headlines.
- **Verification:** `tsc --noEmit && vite build` clean + end-to-end live check plotting an external run with fold boundaries, confidence pane, and drop-day drivers.

### Phase 2E — External Python ML Lab Starter Template (Outside Pyrite Repo)
- **Location:** `/home/tha_magick_man/quant-research/ml-lab/` *(strictly outside `/home/tha_magick_man/quant-research/pyrite/` and outside `build-A-bot`!)*
- **Deliverables:** Standalone `uv`-managed Python project (`pyproject.toml` with `polars`, `lightgbm`, `shap`) implementing the exact Pyrite CLI runner contract (`--input`, `--cutoff`, `--out`, `--seed`, `--mode`) with purged/embargoed expanding walk-forward training, verified end-to-end against Pyrite's Truncated-Prefix Canary on `multi_asset_etf_daily_20y_v1`.

---

## 6. Pre-Commit Security & Statistical Hardening (Audit Remediation)

Following the Phase 2A–2E implementation and pre-commit adversarial audit (`llm_reports/2026-12-12_2342.md`), the following security, statistical, and lifecycle invariants are locked into the codebase:

1. **Loopback Binding & Cross-Origin Browser Guard (`B1`):**
   - `pyrite-server` (`crates/pyrite-server/src/main.rs`) refuses to bind non-loopback addresses (checked via `is_loopback_bind_addr` in `crates/pyrite-core/src/config.rs`) unless `--allow-remote` is explicitly passed on the CLI.
   - `build_router` (`crates/pyrite-server/src/lib.rs`) replaces `CorsLayer::permissive()` with an explicit loopback `CorsLayer` (`http://127.0.0.1:<port>`, `http://localhost:<port>`) plus `loopback_origin_guard` middleware that rejects `Sec-Fetch-Site: cross-site` and any non-loopback `Origin` header with `403 Forbidden`, preventing browser drive-by CSRF against `/api/runners`, `/api/experiments/run-external`, and `/mcp` while preserving local CLI and HTTP MCP clients.
2. **External Runner Sandbox & Process-Group Subprocess Isolation (`B1`, `W4`, `W5`, `W6`, `N5`):**
   - `validate_and_normalize_runner_spec` (`crates/pyrite-server/src/db.rs`) enforces `runner_id` `^[a-zA-Z0-9_-]{1,64}$`, blocks naked shells/network/destructive binaries (`sh`, `bash`, `curl`, `nc`, `rm`, etc.) and inline eval flags (`-c`, `-e`, `--eval`, `-m`), and requires canonicalized executables, scripts, and `working_dir` paths to reside inside allowed workspace roots (`project_root`, its sibling parent workspace, or `std::env::temp_dir()`) while preserving non-dereferenced `.venv/bin/python` symlink `argv[0]` discovery.
   - `invoke_runner_subprocess` (`crates/pyrite-server/src/runner_exec.rs`) scrubs environment variables via `cmd.env_clear()` with a minimal allowlist (`PATH`, `HOME`, `LANG`, `LC_ALL`, `TMPDIR`, `PYRITE_EXPORT_CUTOFF`, `PYRITE_SEED`), streams `stdout`/`stderr` to bounded files inside isolated `full/`, `probe_60pct/`, and `probe_80pct/` subdirectories, places the child into its own Unix process group via `libc::setpgid(0, 0)`, and kills the entire process group via `libc::killpg(pid, libc::SIGKILL)` on timeout.
3. **Exact Intraday Canary Truncation & Manifest SHA-256 Verification (`B2`, `W7`, `N4`):**
   - `parse_date_to_ms_start` and `parse_date_to_ms_end` (`crates/pyrite-core/src/vault.rs`) support `"%Y-%m-%d"`, intraday `"%Y-%m-%d %H:%M"`, and ISO-8601 `"%Y-%m-%dT%H:%M[:%S]"`, and `load_bars` / `export_is_features` return hard errors on any unparseable date string rather than falling back to full-IS bars.
   - `FeatureExportRequest` (`crates/pyrite-core/src/export.rs`) supports exact epoch-second truncation via `cutoff_sec: Option<i64>` (used by Truncated-Prefix Canary probes across all daily and 5-minute intraday vaults), and `verify_export_manifest` verifies SHA-256 digest integrity on disk prior to every runner execution.
4. **Atomic Pre-Execution Hypothesis Budget Reservation (`W2`, `W3`, `W11`, `N6`):**
   - Hypothesis trial budgets are reserved atomically **before** strategy or subprocess execution via `reserve_hypothesis_trial` (`UPDATE hypotheses SET trials_used = trials_used + 1 ... WHERE hypothesis_id = ?2 AND status = 'OPEN' AND trials_used < trial_budget`), preventing concurrent TOCTOU budget overshoot, returning typed `BudgetError::Exhausted` mapped to HTTP `409 Conflict`, counting timed-out/crashed external runner runs toward the pre-registered cap, and propagating all SQLite writes with `?`.
5. **Sub-Pane Lifecycle Stability, Length-Invariant Warmup, & Git Hygiene (`B3`, `W1`, `W8`, `W10`, `N7`):**
   - `.gitignore` excludes `/state/` in full (databases, WAL/SHM files, OOS audit logs, and exported feature/weight Parquets and manifests).
   - `IndicatorSubPane`, `EquityDrawdownPane`, and `MlConfidencePane` (`frontend/src/components/ChartCanvas.tsx`) store `registerChart` and `onRangeChange` in `useRef`s with mount-only `[]` chart creation effects so viewport pan/zoom never tears down sub-pane canvases; `frontend/src/types.ts` types `NaN`-serialized JSON fields as `number | null`.
   - Reference external runner `ml-lab/train_walkforward_lgbm.py` enforces a fixed `warmup = max(120, args.warmup)` independent of total row count `n` so prefix truncation probes remain strictly fold-invariant across short and long vaults alike.
