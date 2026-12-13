use anyhow::{anyhow, Result};
use pyrite_core::config::{is_loopback_bind_addr, PyriteConfig};
use pyrite_server::mcp::run_mcp_stdio;
use pyrite_server::{build_router, AppState};
use std::path::PathBuf;
use tokio::net::TcpListener;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> Result<()> {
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

    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let config = PyriteConfig::load(&config_path)?;
    let bind_addr = config.bind_addr.clone();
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

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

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
