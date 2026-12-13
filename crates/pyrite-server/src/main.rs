//! Binary entrypoint for `pyrite-server`, supporting dual HTTP workbench and headless `--mcp-stdio` modes.
//!
//! In plain English, this binary launches the local Pyrite Strategy Falsification Workbench in one
//! of two mutually exclusive operating modes from a single pure-Rust executable (zero Python runtime):
//!
//! 1. **Local HTTP + WebSocket + HTTP-MCP server (default):** Binds a local TCP listener and serves
//!    the React UI, REST `/api/*` endpoints, causal bar-replay WebSocket (`/api/ws/replay`), and
//!    HTTP Model Context Protocol endpoint (`POST /mcp`).
//! 2. **Headless Stdio MCP server (`--mcp-stdio`):** Skips TCP binding altogether and runs a
//!    newline-delimited JSON-RPC 2.0 MCP loop over `stdin` and `stdout` for local AI harnesses.
//!
//! # Security & Statistical Guarantees
//!
//! - **Non-loopback bind refusal (standing security rail):** Refuses to start if `bind_addr` in
//!   `pyrite.toml` resolves to a non-loopback interface (such as `0.0.0.0` or a LAN IP) unless
//!   `--allow-remote` is explicitly passed on the command line. On hosts where `firewalld` permits
//!   high TCP ports, this prevents accidental LAN exposure of local external-runner execution routes.
//! - **Frame-safe `stdout` isolation in `--mcp-stdio` mode:** Redirects all `tracing` output strictly
//!   to `stderr` (defaulting to `warn`) so log lines can never corrupt JSON-RPC 2.0 frames on `stdout`.
//! - **Blinded startup & legacy DSR continuity:** `AppState::from_config` discovers market-data vaults
//!   with In-Sample (`IS`) cutoffs enforced by default and idempotently imports legacy `build-A-bot`
//!   baseline selection trials so Deflated Sharpe Ratio (`DSR`) trial counts are never understated.

use anyhow::{anyhow, Result};
use pyrite_core::config::{is_loopback_bind_addr, PyriteConfig};
use pyrite_server::mcp::run_mcp_stdio;
use pyrite_server::{build_router, AppState};
use std::path::PathBuf;
use tokio::net::TcpListener;
use tracing_subscriber::EnvFilter;

/// Parse CLI flags (`--config <path>`, `--mcp-stdio`, `--allow-remote`), enforce the loopback
/// binding security rail, initialize shared `AppState`, and run either the stdio MCP loop or the
/// Axum HTTP/WebSocket server until a shutdown signal arrives.
#[tokio::main]
async fn main() -> Result<()> {
    // Minimal dependency-free CLI argument scan supporting `--config <path>`,
    // `--mcp-stdio`, and `--allow-remote`.
    let mut config_path = PathBuf::from("pyrite.toml");
    let mut mcp_stdio = false;
    let mut allow_remote = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--config" {
            if let Some(p) = args.next() {
                config_path = PathBuf::from(p);
            }
        } else if arg == "--mcp-stdio" {
            mcp_stdio = true;
        } else if arg == "--allow-remote" {
            allow_remote = true;
        }
    }

    if mcp_stdio {
        // In stdio MCP mode, stdout is exclusively reserved for JSON-RPC 2.0 frames.
        tracing_subscriber::fmt()
            .with_writer(std::io::stderr)
            .with_env_filter(
                EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn")),
            )
            .init();
        let config = PyriteConfig::load(&config_path)?;
        let state = AppState::from_config(config)?;
        return run_mcp_stdio(state).await;
    }

    // Standard HTTP server mode: emit structured logs to stdout/default writer (`RUST_LOG` or `info`).
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let config = PyriteConfig::load(&config_path)?;
    let bind_addr = config.bind_addr.clone();
    // Standing security rail: reject `0.0.0.0` or LAN bindings unless `--allow-remote` is explicit,
    // protecting local runner and SQLite endpoints on permissive host firewalls.
    if !is_loopback_bind_addr(&bind_addr) && !allow_remote {
        return Err(anyhow!(
            "Refusing to bind non-loopback address '{}' without explicit --allow-remote flag (standing security rail)",
            bind_addr
        ));
    }
    let state = AppState::from_config(config)?;
    let vault_count = state.vaults.list_vaults().len();
    let app = build_router(state);

    let listener = TcpListener::bind(&bind_addr).await?;
    tracing::info!(
        "Pyrite server listening on http://{} ({} vaults discovered, MCP at http://{}/mcp, IS-blinded by default, zero Python runtime)",
        bind_addr,
        vault_count,
        bind_addr
    );

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

/// Wait for `SIGINT` (`Ctrl+C`) or Unix `SIGTERM` (e.g., `systemctl --user stop`) to trigger
/// graceful Axum shutdown so in-flight HTTP, WebSocket, and SQLite operations finish cleanly.
async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    // Listen for SIGTERM on Unix platforms so user systemd units stop without abrupt socket drops.
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    tracing::info!("Pyrite server shutting down cleanly");
}
