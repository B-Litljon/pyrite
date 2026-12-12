use anyhow::Result;
use pyrite_core::config::PyriteConfig;
use pyrite_server::{build_router, AppState};
use std::path::PathBuf;
use tokio::net::TcpListener;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let mut config_path = PathBuf::from("pyrite.toml");
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--config" {
            if let Some(p) = args.next() {
                config_path = PathBuf::from(p);
            }
        }
    }

    let config = PyriteConfig::load(&config_path)?;
    let bind_addr = config.bind_addr.clone();
    let state = AppState::from_config(config)?;
    let vault_count = state.vaults.list_vaults().len();
    let app = build_router(state);

    let listener = TcpListener::bind(&bind_addr).await?;
    tracing::info!(
        "Pyrite server listening on http://{} ({} vaults discovered, IS-blinded by default, zero Python runtime)",
        bind_addr,
        vault_count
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
