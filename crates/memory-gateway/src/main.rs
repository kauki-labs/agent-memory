//! `memory-gateway` binary entrypoint binding physically separate `:8443` and `:8444` listeners.

use std::sync::Arc;

use anyhow::Context;
use memory_gateway::config::GatewayConfig;
use memory_gateway::embed_client::EmbedClient;
use memory_gateway::tls::{build_server_tls_config, serve_tls_listener};
use memory_gateway::{GatewayState, OpenBaoJwtVerifier, build_human_router, build_sandbox_router};
use memory_store::PgMemoryStore;
use memory_store::config::StoreConfig;
use sqlx::postgres::PgPoolOptions;
use tokio::net::TcpListener;
use tokio::sync::watch;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .json()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let config = GatewayConfig::from_env().context("failed to load memory-gateway config")?;
    let pool = PgPoolOptions::new()
        .max_connections(16)
        .connect(&config.database_url)
        .await
        .context("failed to connect to PostgreSQL")?;
    let store = PgMemoryStore::new(pool, StoreConfig::standard());
    store
        .migrate()
        .await
        .context("failed to run PostgreSQL schema migrations")?;

    let embed = EmbedClient::new(&config.embed_url, config.embed_timeout_secs)
        .context("failed to initialize embedder HTTP client")?;

    let human_addr = config.human_bind_addr;
    let sandbox_addr = config.sandbox_bind_addr;
    let tls_files = config
        .tls_cert_file
        .clone()
        .zip(config.tls_key_file.clone());
    let spiffe_ca = config.spiffe_ca_file.clone();

    let openbao_jwt = config.openbao_jwt.clone();
    let mut state = GatewayState::new(store, embed, config);

    let _poller_handle = if let Some(jwt_cfg) = openbao_jwt {
        tracing::info!(openbao_addr = %jwt_cfg.openbao_addr, "initializing OpenBao JWT verifier");
        let verifier = Arc::new(
            OpenBaoJwtVerifier::new(jwt_cfg, None)
                .await
                .context("failed to construct OpenBao JWT verifier")?,
        );
        verifier
            .refresh_keys()
            .await
            .context("initial OpenBao transit public keys fetch failed")?;
        verifier
            .sync_revocations_once(state.metrics())
            .await
            .context("initial OpenBao revocation sync failed")?;
        let poller = verifier.start_revocation_poller(state.metrics_arc());
        state = state.with_jwt_verifier(verifier);
        Some(poller)
    } else {
        None
    };

    let human_router = build_human_router(state.clone());
    let sandbox_router = build_sandbox_router(state);

    let human_listener = TcpListener::bind(human_addr)
        .await
        .with_context(|| format!("failed to bind human listener {human_addr}"))?;
    let sandbox_listener = TcpListener::bind(sandbox_addr)
        .await
        .with_context(|| format!("failed to bind sandbox listener {sandbox_addr}"))?;

    let (shutdown_tx, mut shutdown_rx_a) = watch::channel(false);
    let mut shutdown_rx_b = shutdown_tx.subscribe();
    tokio::spawn(async move {
        shutdown_signal().await;
        let _ = shutdown_tx.send(true);
    });

    let wait_a = async move {
        let _ = shutdown_rx_a.changed().await;
    };
    let wait_b = async move {
        let _ = shutdown_rx_b.changed().await;
    };

    if let Some((cert_path, key_path)) = tls_files {
        let human_tls = build_server_tls_config(&cert_path, &key_path, spiffe_ca.as_deref())
            .context("failed to build human listener TLS config")?;
        let sandbox_tls = build_server_tls_config(&cert_path, &key_path, None)
            .context("failed to build sandbox listener TLS config")?;

        tracing::info!(%human_addr, %sandbox_addr, "memory-gateway TLS listeners active");
        tokio::try_join!(
            serve_tls_listener(human_listener, human_router, human_tls, wait_a),
            serve_tls_listener(sandbox_listener, sandbox_router, sandbox_tls, wait_b),
        )?;
    } else {
        tracing::warn!(
            %human_addr,
            %sandbox_addr,
            "memory-gateway running in MEMORY_INSECURE_LOOPBACK mode on loopback only"
        );
        let human_srv = async {
            axum::serve(human_listener, human_router)
                .with_graceful_shutdown(wait_a)
                .await
                .context("human listener exited")
        };
        let sandbox_srv = async {
            axum::serve(sandbox_listener, sandbox_router)
                .with_graceful_shutdown(wait_b)
                .await
                .context("sandbox listener exited")
        };
        tokio::try_join!(human_srv, sandbox_srv)?;
    }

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
        () = ctrl_c => {},
        () = terminate => {},
    }
    tracing::info!("memory-gateway shutting down");
}
