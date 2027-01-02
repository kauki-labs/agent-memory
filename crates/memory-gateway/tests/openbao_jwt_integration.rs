//! Block 3 integration tests for OpenBao Ed25519 JWT verification and revocation cache.

use std::collections::HashMap;
use std::net::TcpListener as StdTcpListener;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU16, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use anyhow::Context;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use chrono::Utc;
use ed25519_dalek::{Signer, SigningKey};
use memory_embed::config::{EmbedBackendKind, EmbedConfig};
use memory_embed::{EmbedAppState, build_router as build_embed_router};
use memory_gateway::auth::openbao_jwt::{OpenBaoJwtConfig, OpenBaoJwtVerifier};
use memory_gateway::config::GatewayConfig;
use memory_gateway::embed_client::EmbedClient;
use memory_gateway::metrics::GatewayMetrics;
use memory_gateway::{GatewayState, build_human_router, build_sandbox_router};
use memory_store::PgMemoryStore;
use memory_store::config::StoreConfig;
use serde_json::{Value, json};
use sqlx::postgres::PgPoolOptions;
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use uuid::Uuid;

struct EphemeralPostgres {
    data_dir: PathBuf,
    pg_bin: PathBuf,
    database_url: String,
}

impl EphemeralPostgres {
    fn start() -> anyhow::Result<Self> {
        let pg_bin = std::env::var("PG_BIN_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::new());
        let tool = |name: &str| {
            if pg_bin.as_os_str().is_empty() {
                PathBuf::from(name)
            } else {
                pg_bin.join(name)
            }
        };

        let listener = StdTcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        drop(listener);

        let short_id = &Uuid::new_v4().simple().to_string()[..10];
        let data_dir = PathBuf::from(format!("/tmp/amgw-bao-{short_id}"));
        std::fs::create_dir_all(&data_dir)?;
        let pgdata = data_dir.join("data");
        let log_file = data_dir.join("postgres.log");

        let init = Command::new(tool("initdb"))
            .args([
                "-D",
                pgdata.to_str().context("non-utf8 pgdata")?,
                "-U",
                "postgres",
                "--auth=trust",
                "--no-locale",
                "-E",
                "UTF8",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .output()?;
        anyhow::ensure!(
            init.status.success(),
            "initdb failed: {}",
            String::from_utf8_lossy(&init.stderr)
        );

        let opts = format!(
            "-F -p {port} -h 127.0.0.1 -k {} -c shared_buffers=16MB -c max_connections=20",
            data_dir.to_str().context("non-utf8 socket dir")?
        );
        let start = Command::new(tool("pg_ctl"))
            .args([
                "-D",
                pgdata.to_str().context("non-utf8 pgdata")?,
                "-l",
                log_file.to_str().context("non-utf8 log path")?,
                "-o",
                &opts,
                "-w",
                "start",
            ])
            .output()?;
        anyhow::ensure!(
            start.status.success(),
            "pg_ctl start failed: {}",
            String::from_utf8_lossy(&start.stderr)
        );

        Ok(Self {
            data_dir,
            pg_bin,
            database_url: format!("postgres://postgres@127.0.0.1:{port}/postgres"),
        })
    }
}

impl Drop for EphemeralPostgres {
    fn drop(&mut self) {
        let pg_ctl = if self.pg_bin.as_os_str().is_empty() {
            PathBuf::from("pg_ctl")
        } else {
            self.pg_bin.join("pg_ctl")
        };
        let pgdata = self.data_dir.join("data");
        let _ = Command::new(pg_ctl)
            .args([
                "-D",
                pgdata.to_str().unwrap_or_default(),
                "-m",
                "immediate",
                "stop",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        let _ = std::fs::remove_dir_all(&self.data_dir);
    }
}

#[derive(Clone)]
struct MockOpenBaoState {
    keys: Arc<RwLock<HashMap<String, String>>>,
    keys_redirect_url: Arc<RwLock<Option<String>>>,
    keys_delay_ms: Arc<AtomicU64>,
    revocations: Arc<RwLock<Vec<String>>>,
    revocation_status: Arc<AtomicU16>,
    revocation_raw_override: Arc<RwLock<Option<Value>>>,
    evil_hits: Arc<AtomicU64>,
}

async fn mock_openbao_k8s_login() -> impl IntoResponse {
    Json(json!({
        "auth": {
            "client_token": "mock-openbao-token-xyz",
            "accessor": "accessor-xyz",
            "lease_duration": 3600,
            "renewable": true
        }
    }))
}

async fn mock_openbao_transit_keys(
    State(state): State<MockOpenBaoState>,
    Path(key_name): Path<String>,
) -> impl IntoResponse {
    let delay = state.keys_delay_ms.load(Ordering::SeqCst);
    if delay > 0 {
        tokio::time::sleep(Duration::from_millis(delay)).await;
    }

    if let Some(ref target) = *state.keys_redirect_url.read().unwrap() {
        return (
            StatusCode::FOUND,
            [(axum::http::header::LOCATION, target.clone())],
            Json(json!({"redirect": target})),
        )
            .into_response();
    }

    let keys_guard = state.keys.read().unwrap();
    let mut keys_map = serde_json::Map::new();
    for (k, pubkey) in keys_guard.iter() {
        keys_map.insert(
            k.clone(),
            json!({
                "public_key": pubkey,
                "creation_time": "2026-12-31T00:00:00Z"
            }),
        );
    }

    Json(json!({
        "data": {
            "name": key_name,
            "type": "ed25519",
            "keys": keys_map
        }
    }))
    .into_response()
}

async fn mock_openbao_evil(State(state): State<MockOpenBaoState>) -> impl IntoResponse {
    state.evil_hits.fetch_add(1, Ordering::SeqCst);
    StatusCode::OK
}

async fn mock_openbao_revocations(State(state): State<MockOpenBaoState>) -> impl IntoResponse {
    if let Some(raw) = state.revocation_raw_override.read().unwrap().clone() {
        return (StatusCode::OK, Json(raw));
    }

    let status = state.revocation_status.load(Ordering::Relaxed);
    if status != 200 {
        return (
            StatusCode::from_u16(status).unwrap(),
            Json(json!({"errors": ["upstream error"]})),
        );
    }

    let rev_guard = state.revocations.read().unwrap();
    if rev_guard.is_empty() {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"errors": ["not found"]})),
        );
    }

    (
        StatusCode::OK,
        Json(json!({
            "data": {
                "keys": *rev_guard
            }
        })),
    )
}

struct MockOpenBao {
    url: String,
    state: MockOpenBaoState,
    _shutdown: oneshot::Sender<()>,
}

impl MockOpenBao {
    async fn start() -> anyhow::Result<Self> {
        let state = MockOpenBaoState {
            keys: Arc::new(RwLock::new(HashMap::new())),
            keys_redirect_url: Arc::new(RwLock::new(None)),
            keys_delay_ms: Arc::new(AtomicU64::new(0)),
            revocations: Arc::new(RwLock::new(Vec::new())),
            revocation_status: Arc::new(AtomicU16::new(200)),
            revocation_raw_override: Arc::new(RwLock::new(None)),
            evil_hits: Arc::new(AtomicU64::new(0)),
        };

        let app = Router::new()
            .route("/v1/auth/kubernetes/login", post(mock_openbao_k8s_login))
            .route("/v1/transit/keys/{key}", get(mock_openbao_transit_keys))
            .route(
                "/v1/broker/metadata/revocations/memory",
                axum::routing::any(mock_openbao_revocations),
            )
            .route("/v1/evil", get(mock_openbao_evil))
            .with_state(state.clone());

        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let (tx, rx) = oneshot::channel::<()>();

        tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = rx.await;
                })
                .await;
        });

        Ok(Self {
            url: format!("http://{addr}"),
            state,
            _shutdown: tx,
        })
    }
}

struct TestHarness {
    _pg: EphemeralPostgres,
    openbao: MockOpenBao,
    openbao_state: MockOpenBaoState,
    verifier: Arc<OpenBaoJwtVerifier>,
    human_url: String,
    sandbox_url: String,
    admin_token: String,
    _shutdown: Vec<oneshot::Sender<()>>,
}

async fn spawn_jwt_test_harness(
    poll_secs: u64,
    max_stale_secs: u64,
) -> anyhow::Result<TestHarness> {
    let pg = EphemeralPostgres::start()?;
    let pool = PgPoolOptions::new()
        .max_connections(8)
        .connect(&pg.database_url)
        .await?;
    let store = PgMemoryStore::new(pool, StoreConfig::standard());
    store.migrate().await?;

    let mut embed_cfg = EmbedConfig::standard(PathBuf::from("/unused"));
    embed_cfg.backend = EmbedBackendKind::DeterministicTest;
    let embed_state = EmbedAppState::from_config(embed_cfg)?;
    let embed_listener = TcpListener::bind("127.0.0.1:0").await?;
    let embed_addr = embed_listener.local_addr()?;
    let (tx_emb, rx_emb) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = axum::serve(embed_listener, build_embed_router(embed_state))
            .with_graceful_shutdown(async {
                let _ = rx_emb.await;
            })
            .await;
    });

    let openbao = MockOpenBao::start().await?;
    let openbao_state = openbao.state.clone();

    let admin_token = "test-admin-bootstrap-token-32bytes!".to_owned();
    let human_listener = TcpListener::bind("127.0.0.1:0").await?;
    let human_addr = human_listener.local_addr()?;
    let sandbox_listener = TcpListener::bind("127.0.0.1:0").await?;
    let sandbox_addr = sandbox_listener.local_addr()?;

    let mut jwt_cfg = OpenBaoJwtConfig::new(&openbao.url);
    jwt_cfg.revocation_poll_secs = poll_secs;
    jwt_cfg.revocation_max_stale_secs = max_stale_secs;

    let gw_cfg = GatewayConfig {
        human_bind_addr: human_addr,
        sandbox_bind_addr: sandbox_addr,
        database_url: pg.database_url.clone(),
        embed_url: format!("http://{embed_addr}"),
        embed_timeout_secs: 10,
        max_body_bytes: 262_144,
        spiffe_allowed_sans: vec!["spiffe://example.org/runner/pilot".to_owned()],
        admin_bootstrap_token: Some(admin_token.clone()),
        tls_cert_file: None,
        tls_key_file: None,
        spiffe_ca_file: None,
        insecure_loopback: true,
        openbao_jwt: Some(jwt_cfg.clone()),
    };
    gw_cfg.validate()?;

    let verifier =
        Arc::new(OpenBaoJwtVerifier::new(jwt_cfg, Some("mock-client-token".to_owned())).await?);
    let state = GatewayState::new(store, EmbedClient::new(&gw_cfg.embed_url, 10)?, gw_cfg)
        .with_jwt_verifier(verifier.clone());

    let _poller = verifier.start_revocation_poller(state.metrics_arc());

    let (tx_h, rx_h) = oneshot::channel::<()>();
    let human_router = build_human_router(state.clone());
    tokio::spawn(async move {
        let _ = axum::serve(human_listener, human_router)
            .with_graceful_shutdown(async {
                let _ = rx_h.await;
            })
            .await;
    });

    let (tx_s, rx_s) = oneshot::channel::<()>();
    let sandbox_router = build_sandbox_router(state);
    tokio::spawn(async move {
        let _ = axum::serve(sandbox_listener, sandbox_router)
            .with_graceful_shutdown(async {
                let _ = rx_s.await;
            })
            .await;
    });

    Ok(TestHarness {
        _pg: pg,
        openbao,
        openbao_state,
        verifier,
        human_url: format!("http://{human_addr}"),
        sandbox_url: format!("http://{sandbox_addr}"),
        admin_token,
        _shutdown: vec![tx_emb, tx_h, tx_s],
    })
}

fn create_test_jwt_with_payload(signing_key: &SigningKey, kid: &str, payload: Value) -> String {
    let header = json!({
        "alg": "EdDSA",
        "typ": "JWT",
        "kid": kid,
    });
    let b64_header = URL_SAFE_NO_PAD.encode(serde_json::to_vec(&header).unwrap());
    let b64_payload = URL_SAFE_NO_PAD.encode(serde_json::to_vec(&payload).unwrap());
    let signing_input = format!("{b64_header}.{b64_payload}");
    let sig = signing_key.sign(signing_input.as_bytes());
    let b64_sig = URL_SAFE_NO_PAD.encode(sig.to_bytes());
    format!("{signing_input}.{b64_sig}")
}

#[allow(clippy::too_many_arguments)]
fn create_test_jwt(
    signing_key: &SigningKey,
    kid: &str,
    sub: &str,
    jti: &str,
    trust_stamp: &str,
    aud: &str,
    mounts: Value,
    iat: i64,
    exp: i64,
) -> String {
    let payload = json!({
        "iss": "openbao:memory-token",
        "aud": aud,
        "sub": sub,
        "jti": jti,
        "trust_stamp": trust_stamp,
        "mounts": mounts,
        "iat": iat,
        "exp": exp,
    });
    create_test_jwt_with_payload(signing_key, kid, payload)
}

#[tokio::test]
async fn openbao_jwt_should_accept_valid_token_and_scope_to_mounts_when_verified()
-> anyhow::Result<()> {
    let harness = spawn_jwt_test_harness(2, 15).await?;
    let client = reqwest::Client::new();

    // Set up mock OpenBao key v1
    let signing_key = SigningKey::from_bytes(&[1u8; 32]);
    let pubkey_b64 = STANDARD.encode(signing_key.verifying_key().as_bytes());
    harness
        .openbao_state
        .keys
        .write()
        .unwrap()
        .insert("1".to_owned(), pubkey_b64);
    harness.verifier.refresh_keys().await?;
    harness
        .verifier
        .sync_revocations_once(&memory_gateway::metrics::GatewayMetrics::default())
        .await?;

    // Create bank via admin on human endpoint
    let bank_resp = client
        .post(format!("{}/v2/banks", harness.human_url))
        .bearer_auth(&harness.admin_token)
        .json(&json!({ "bank": "project/sandbox", "tier": "working" }))
        .send()
        .await?;
    assert_eq!(bank_resp.status(), reqwest::StatusCode::CREATED);

    let now = chrono::Utc::now().timestamp();
    let jwt = create_test_jwt(
        &signing_key,
        "v1",
        "spiffe://kauki.xyz/runner/sandy-run-123",
        "jti-12345",
        "untrusted",
        "memory-sandbox",
        json!([{"bank": "project/sandbox", "mode": "rw"}]),
        now,
        now + 300,
    );

    // Call sandbox MCP endpoint :8444/mcp
    let mcp_resp = client
        .post(format!("{}/mcp", harness.sandbox_url))
        .bearer_auth(&jwt)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "memory_remember",
                "arguments": {
                    "bank": "project/sandbox",
                    "key": "test_fact",
                    "value": "A verified memory fact",
                    "kind": "fact",
                    "source": "test/integration",
                    "revision": "r1"
                }
            }
        }))
        .send()
        .await?;

    assert_eq!(mcp_resp.status(), reqwest::StatusCode::OK);

    // Check Prometheus metrics for memory_jwt_verified_total
    let metrics_resp = client
        .get(format!("{}/metrics", harness.human_url))
        .bearer_auth(&harness.admin_token)
        .send()
        .await?
        .text()
        .await?;
    assert!(metrics_resp.contains("memory_jwt_verified_total 1"));

    Ok(())
}

#[tokio::test]
async fn openbao_jwt_should_refresh_keys_and_accept_both_keys_when_v2_key_rotated()
-> anyhow::Result<()> {
    let harness = spawn_jwt_test_harness(2, 15).await?;
    let client = reqwest::Client::new();

    let key_v1 = SigningKey::from_bytes(&[1u8; 32]);
    let key_v2 = SigningKey::from_bytes(&[2u8; 32]);
    let pubkey_v1_b64 = STANDARD.encode(key_v1.verifying_key().as_bytes());
    let pubkey_v2_b64 = STANDARD.encode(key_v2.verifying_key().as_bytes());

    // Initially only v1 is in OpenBao
    harness
        .openbao_state
        .keys
        .write()
        .unwrap()
        .insert("1".to_owned(), pubkey_v1_b64);
    harness.verifier.refresh_keys().await?;
    harness
        .verifier
        .sync_revocations_once(&memory_gateway::metrics::GatewayMetrics::default())
        .await?;

    let now = chrono::Utc::now().timestamp();
    let jwt_v1 = create_test_jwt(
        &key_v1,
        "v1",
        "spiffe://kauki.xyz/runner/run-1",
        "jti-1",
        "untrusted",
        "memory-sandbox",
        json!([{"bank": "scratch", "mode": "ro"}]),
        now,
        now + 300,
    );

    let resp_v1 = client
        .post(format!("{}/mcp", harness.sandbox_url))
        .bearer_auth(&jwt_v1)
        .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}))
        .send()
        .await?;
    assert_eq!(resp_v1.status(), reqwest::StatusCode::OK);

    // Now OpenBao rotates to v2
    harness
        .openbao_state
        .keys
        .write()
        .unwrap()
        .insert("2".to_owned(), pubkey_v2_b64);
    harness.verifier.reset_key_refresh_cooldown();

    let jwt_v2 = create_test_jwt(
        &key_v2,
        "v2",
        "spiffe://kauki.xyz/runner/run-2",
        "jti-2",
        "untrusted",
        "memory-sandbox",
        json!([{"bank": "scratch", "mode": "ro"}]),
        now,
        now + 300,
    );

    // Auto-refreshes unknown kid v2 and accepts
    let resp_v2 = client
        .post(format!("{}/mcp", harness.sandbox_url))
        .bearer_auth(&jwt_v2)
        .json(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}))
        .send()
        .await?;
    assert_eq!(resp_v2.status(), reqwest::StatusCode::OK);

    // v1 is still accepted
    let resp_v1_again = client
        .post(format!("{}/mcp", harness.sandbox_url))
        .bearer_auth(&jwt_v1)
        .json(&json!({"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}}))
        .send()
        .await?;
    assert_eq!(resp_v1_again.status(), reqwest::StatusCode::OK);

    Ok(())
}

#[tokio::test]
async fn openbao_jwt_should_treat_404_as_healthy_empty_revocation_set_when_no_revocations_exist()
-> anyhow::Result<()> {
    let harness = spawn_jwt_test_harness(2, 15).await?;
    let client = reqwest::Client::new();

    let signing_key = SigningKey::from_bytes(&[1u8; 32]);
    let pubkey_b64 = STANDARD.encode(signing_key.verifying_key().as_bytes());
    harness
        .openbao_state
        .keys
        .write()
        .unwrap()
        .insert("1".to_owned(), pubkey_b64);
    harness.verifier.refresh_keys().await?;

    // Revocations list is empty -> mock OpenBao returns 404
    harness
        .verifier
        .sync_revocations_once(&memory_gateway::metrics::GatewayMetrics::default())
        .await?;

    let now = chrono::Utc::now().timestamp();
    let jwt = create_test_jwt(
        &signing_key,
        "v1",
        "spiffe://kauki.xyz/runner/run-empty",
        "jti-healthy",
        "untrusted",
        "memory-sandbox",
        json!([{"bank": "scratch", "mode": "ro"}]),
        now,
        now + 300,
    );

    let resp = client
        .post(format!("{}/mcp", harness.sandbox_url))
        .bearer_auth(&jwt)
        .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}))
        .send()
        .await?;
    assert_eq!(resp.status(), reqwest::StatusCode::OK);

    Ok(())
}

#[tokio::test]
async fn openbao_jwt_should_reject_revoked_jti_with_401_when_polled() -> anyhow::Result<()> {
    let harness = spawn_jwt_test_harness(1, 15).await?;
    let client = reqwest::Client::new();

    let signing_key = SigningKey::from_bytes(&[1u8; 32]);
    let pubkey_b64 = STANDARD.encode(signing_key.verifying_key().as_bytes());
    harness
        .openbao_state
        .keys
        .write()
        .unwrap()
        .insert("1".to_owned(), pubkey_b64);
    harness.verifier.refresh_keys().await?;
    harness
        .verifier
        .sync_revocations_once(&memory_gateway::metrics::GatewayMetrics::default())
        .await?;

    let now = chrono::Utc::now().timestamp();
    let jwt = create_test_jwt(
        &signing_key,
        "v1",
        "spiffe://kauki.xyz/runner/run-revoked",
        "jti-to-be-revoked",
        "untrusted",
        "memory-sandbox",
        json!([{"bank": "scratch", "mode": "ro"}]),
        now,
        now + 300,
    );

    // Initial call succeeds
    let resp = client
        .post(format!("{}/mcp", harness.sandbox_url))
        .bearer_auth(&jwt)
        .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}))
        .send()
        .await?;
    assert_eq!(resp.status(), reqwest::StatusCode::OK);

    // Add jti to OpenBao revocation metadata and sync
    harness
        .openbao_state
        .revocations
        .write()
        .unwrap()
        .push("jti-to-be-revoked".to_owned());
    harness
        .verifier
        .sync_revocations_once(&memory_gateway::metrics::GatewayMetrics::default())
        .await?;

    // Next call must be rejected with 401 Unauthorized
    let revoked_resp = client
        .post(format!("{}/mcp", harness.sandbox_url))
        .bearer_auth(&jwt)
        .json(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}))
        .send()
        .await?;
    assert_eq!(revoked_resp.status(), reqwest::StatusCode::UNAUTHORIZED);

    let metrics_resp = client
        .get(format!("{}/metrics", harness.human_url))
        .bearer_auth(&harness.admin_token)
        .send()
        .await?
        .text()
        .await?;
    assert!(metrics_resp.contains("memory_jwt_rejected_total{reason=\"revoked\"} 1"));

    Ok(())
}

#[tokio::test]
async fn openbao_jwt_should_reject_invalid_alg_or_tampered_sig_with_401_without_db_query()
-> anyhow::Result<()> {
    let harness = spawn_jwt_test_harness(2, 15).await?;
    let client = reqwest::Client::new();

    let signing_key = SigningKey::from_bytes(&[1u8; 32]);
    let pubkey_b64 = STANDARD.encode(signing_key.verifying_key().as_bytes());
    harness
        .openbao_state
        .keys
        .write()
        .unwrap()
        .insert("1".to_owned(), pubkey_b64);
    harness.verifier.refresh_keys().await?;
    harness
        .verifier
        .sync_revocations_once(&memory_gateway::metrics::GatewayMetrics::default())
        .await?;

    let now = chrono::Utc::now().timestamp();

    // 1. alg: "none"
    let header_none =
        URL_SAFE_NO_PAD.encode(json!({"alg": "none", "typ": "JWT", "kid": "v1"}).to_string());
    let payload = URL_SAFE_NO_PAD.encode(
        json!({
            "iss": "openbao:memory-token",
            "aud": "memory-sandbox",
            "sub": "spiffe://kauki.xyz/runner/attacker",
            "jti": "jti-none",
            "trust_stamp": "untrusted",
            "mounts": [{"bank": "scratch", "mode": "ro"}],
            "iat": now,
            "exp": now + 300
        })
        .to_string(),
    );
    let jwt_none = format!("{header_none}.{payload}.");

    let resp_none = client
        .post(format!("{}/mcp", harness.sandbox_url))
        .bearer_auth(&jwt_none)
        .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}))
        .send()
        .await?;
    assert_eq!(resp_none.status(), reqwest::StatusCode::UNAUTHORIZED);

    // 2. alg: "HS256"
    let header_hs =
        URL_SAFE_NO_PAD.encode(json!({"alg": "HS256", "typ": "JWT", "kid": "v1"}).to_string());
    let jwt_hs = format!("{header_hs}.{payload}.dummysig");
    let resp_hs = client
        .post(format!("{}/mcp", harness.sandbox_url))
        .bearer_auth(&jwt_hs)
        .json(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}))
        .send()
        .await?;
    assert_eq!(resp_hs.status(), reqwest::StatusCode::UNAUTHORIZED);

    // 3. 1-bit flipped Ed25519 signature
    let valid_jwt = create_test_jwt(
        &signing_key,
        "v1",
        "spiffe://kauki.xyz/runner/tamper",
        "jti-tamper",
        "untrusted",
        "memory-sandbox",
        json!([{"bank": "scratch", "mode": "ro"}]),
        now,
        now + 300,
    );
    let parts: Vec<&str> = valid_jwt.split('.').collect();
    let mut sig_bytes = URL_SAFE_NO_PAD.decode(parts[2])?;
    sig_bytes[0] ^= 0x01; // flip 1 bit
    let tampered_sig = URL_SAFE_NO_PAD.encode(&sig_bytes);
    let tampered_jwt = format!("{}.{}.{}", parts[0], parts[1], tampered_sig);

    let resp_tamper = client
        .post(format!("{}/mcp", harness.sandbox_url))
        .bearer_auth(&tampered_jwt)
        .json(&json!({"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}}))
        .send()
        .await?;
    assert_eq!(resp_tamper.status(), reqwest::StatusCode::UNAUTHORIZED);

    let metrics_resp = client
        .get(format!("{}/metrics", harness.human_url))
        .bearer_auth(&harness.admin_token)
        .send()
        .await?
        .text()
        .await?;
    assert!(metrics_resp.contains("memory_jwt_rejected_total{reason=\"invalid_alg\"} 2"));
    assert!(metrics_resp.contains("memory_jwt_rejected_total{reason=\"invalid_signature\"} 1"));

    Ok(())
}

#[tokio::test]
async fn openbao_jwt_should_reject_forged_trust_stamp_or_aud_with_401_when_claims_invalid()
-> anyhow::Result<()> {
    let harness = spawn_jwt_test_harness(2, 15).await?;
    let client = reqwest::Client::new();

    let signing_key = SigningKey::from_bytes(&[1u8; 32]);
    let pubkey_b64 = STANDARD.encode(signing_key.verifying_key().as_bytes());
    harness
        .openbao_state
        .keys
        .write()
        .unwrap()
        .insert("1".to_owned(), pubkey_b64);
    harness.verifier.refresh_keys().await?;
    harness
        .verifier
        .sync_revocations_once(&memory_gateway::metrics::GatewayMetrics::default())
        .await?;

    let now = chrono::Utc::now().timestamp();

    // 1. Forged trust_stamp: "authoritative"
    let jwt_auth = create_test_jwt(
        &signing_key,
        "v1",
        "spiffe://kauki.xyz/runner/forger",
        "jti-forged-trust",
        "authoritative",
        "memory-sandbox",
        json!([{"bank": "scratch", "mode": "ro"}]),
        now,
        now + 300,
    );

    let resp_auth = client
        .post(format!("{}/mcp", harness.sandbox_url))
        .bearer_auth(&jwt_auth)
        .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}))
        .send()
        .await?;
    assert_eq!(resp_auth.status(), reqwest::StatusCode::UNAUTHORIZED);

    // 2. Forged aud: "memory-admin"
    let jwt_aud = create_test_jwt(
        &signing_key,
        "v1",
        "spiffe://kauki.xyz/runner/forger",
        "jti-forged-aud",
        "untrusted",
        "memory-admin",
        json!([{"bank": "scratch", "mode": "ro"}]),
        now,
        now + 300,
    );

    let resp_aud = client
        .post(format!("{}/mcp", harness.sandbox_url))
        .bearer_auth(&jwt_aud)
        .json(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}))
        .send()
        .await?;
    assert_eq!(resp_aud.status(), reqwest::StatusCode::UNAUTHORIZED);

    let metrics_resp = client
        .get(format!("{}/metrics", harness.human_url))
        .bearer_auth(&harness.admin_token)
        .send()
        .await?
        .text()
        .await?;
    assert!(metrics_resp.contains("memory_jwt_rejected_total{reason=\"invalid_claims\"} 2"));

    Ok(())
}

#[tokio::test]
async fn openbao_jwt_should_fail_closed_with_503_when_revocation_cache_stale() -> anyhow::Result<()>
{
    // max_stale_secs = 1 second
    let harness = spawn_jwt_test_harness(1, 1).await?;
    let client = reqwest::Client::new();

    let signing_key = SigningKey::from_bytes(&[1u8; 32]);
    let pubkey_b64 = STANDARD.encode(signing_key.verifying_key().as_bytes());
    harness
        .openbao_state
        .keys
        .write()
        .unwrap()
        .insert("1".to_owned(), pubkey_b64);
    harness.verifier.refresh_keys().await?;
    harness
        .verifier
        .sync_revocations_once(&memory_gateway::metrics::GatewayMetrics::default())
        .await?;

    let now = chrono::Utc::now().timestamp();
    let jwt = create_test_jwt(
        &signing_key,
        "v1",
        "spiffe://kauki.xyz/runner/run-stale",
        "jti-stale",
        "untrusted",
        "memory-sandbox",
        json!([{"bank": "scratch", "mode": "ro"}]),
        now,
        now + 300,
    );

    // Initial call succeeds
    let resp = client
        .post(format!("{}/mcp", harness.sandbox_url))
        .bearer_auth(&jwt)
        .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}))
        .send()
        .await?;
    assert_eq!(resp.status(), reqwest::StatusCode::OK);

    // Now set mock OpenBao to return 500 error for revocations
    harness
        .openbao_state
        .revocation_status
        .store(500, Ordering::Relaxed);

    // Wait past max_stale_secs (1 second)
    tokio::time::sleep(Duration::from_millis(2100)).await;

    // Must fail closed with 503 Service Unavailable
    let stale_resp = client
        .post(format!("{}/mcp", harness.sandbox_url))
        .bearer_auth(&jwt)
        .json(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}))
        .send()
        .await?;
    assert_eq!(
        stale_resp.status(),
        reqwest::StatusCode::SERVICE_UNAVAILABLE
    );

    let metrics_resp = client
        .get(format!("{}/metrics", harness.human_url))
        .bearer_auth(&harness.admin_token)
        .send()
        .await?
        .text()
        .await?;
    assert!(metrics_resp.contains("memory_revocation_cache_stale_total 1"));

    Ok(())
}

#[tokio::test]
async fn openbao_jwt_should_reject_expired_jwt_with_401_when_expired() -> anyhow::Result<()> {
    let harness = spawn_jwt_test_harness(2, 15).await?;
    let client = reqwest::Client::new();

    let signing_key = SigningKey::from_bytes(&[1u8; 32]);
    let pubkey_b64 = STANDARD.encode(signing_key.verifying_key().as_bytes());
    harness
        .openbao_state
        .keys
        .write()
        .unwrap()
        .insert("1".to_owned(), pubkey_b64);
    harness.verifier.refresh_keys().await?;
    harness
        .verifier
        .sync_revocations_once(&memory_gateway::metrics::GatewayMetrics::default())
        .await?;

    let now = chrono::Utc::now().timestamp();
    // Expired 10 seconds ago (leeway is 5s)
    let expired_jwt = create_test_jwt(
        &signing_key,
        "v1",
        "spiffe://kauki.xyz/runner/run-expired",
        "jti-expired",
        "untrusted",
        "memory-sandbox",
        json!([{"bank": "scratch", "mode": "ro"}]),
        now - 300,
        now - 10,
    );

    let resp = client
        .post(format!("{}/mcp", harness.sandbox_url))
        .bearer_auth(&expired_jwt)
        .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}))
        .send()
        .await?;
    assert_eq!(resp.status(), reqwest::StatusCode::UNAUTHORIZED);

    let metrics_resp = client
        .get(format!("{}/metrics", harness.human_url))
        .bearer_auth(&harness.admin_token)
        .send()
        .await?
        .text()
        .await?;
    assert!(metrics_resp.contains("memory_jwt_rejected_total{reason=\"expired\"} 1"));

    Ok(())
}

#[tokio::test]
async fn openbao_jwt_should_refuse_redirect_and_fail_closed_when_openbao_returns_302()
-> anyhow::Result<()> {
    let harness = spawn_jwt_test_harness(2, 15).await?;
    let evil_url = format!("{}/v1/evil", harness.openbao.url);
    *harness.openbao_state.keys_redirect_url.write().unwrap() = Some(evil_url);

    // Attempt to refresh keys while OpenBao returns 302 Found redirect
    let refresh_res = harness.verifier.refresh_keys().await;
    assert!(
        refresh_res.is_err(),
        "verifier should fail closed on HTTP 302 redirect"
    );
    assert_eq!(
        harness.openbao_state.evil_hits.load(Ordering::SeqCst),
        0,
        "client must not follow redirect"
    );

    Ok(())
}

#[tokio::test]
async fn openbao_jwt_should_reject_invalid_bank_names_with_401_when_claims_invalid()
-> anyhow::Result<()> {
    let harness = spawn_jwt_test_harness(2, 15).await?;
    let client = reqwest::Client::new();

    let signing_key = SigningKey::from_bytes(&[1u8; 32]);
    let pubkey_b64 = STANDARD.encode(signing_key.verifying_key().as_bytes());
    harness
        .openbao_state
        .keys
        .write()
        .unwrap()
        .insert("1".to_owned(), pubkey_b64);
    harness.verifier.refresh_keys().await?;
    harness
        .verifier
        .sync_revocations_once(&memory_gateway::metrics::GatewayMetrics::default())
        .await?;

    let now = chrono::Utc::now().timestamp();

    // 1. Path traversal: "../../etc"
    let jwt_traversal = create_test_jwt(
        &signing_key,
        "v1",
        "spiffe://kauki.xyz/runner/attacker",
        "jti-traversal",
        "untrusted",
        "memory-sandbox",
        json!([{"bank": "../../etc", "mode": "ro"}]),
        now,
        now + 300,
    );

    let resp_traversal = client
        .post(format!("{}/mcp", harness.sandbox_url))
        .bearer_auth(&jwt_traversal)
        .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}))
        .send()
        .await?;
    assert_eq!(resp_traversal.status(), reqwest::StatusCode::UNAUTHORIZED);

    // 2. Whitespace: "org/ bad"
    let jwt_whitespace = create_test_jwt(
        &signing_key,
        "v1",
        "spiffe://kauki.xyz/runner/attacker",
        "jti-whitespace",
        "untrusted",
        "memory-sandbox",
        json!([{"bank": "org/ bad", "mode": "ro"}]),
        now,
        now + 300,
    );

    let resp_whitespace = client
        .post(format!("{}/mcp", harness.sandbox_url))
        .bearer_auth(&jwt_whitespace)
        .json(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}))
        .send()
        .await?;
    assert_eq!(resp_whitespace.status(), reqwest::StatusCode::UNAUTHORIZED);

    let metrics_resp = client
        .get(format!("{}/metrics", harness.human_url))
        .bearer_auth(&harness.admin_token)
        .send()
        .await?
        .text()
        .await?;
    assert!(metrics_resp.contains("memory_jwt_rejected_total{reason=\"invalid_claims\"} 2"));

    Ok(())
}

#[tokio::test]
async fn openbao_jwt_should_reject_future_nbf_with_401_when_not_yet_valid() -> anyhow::Result<()> {
    let harness = spawn_jwt_test_harness(2, 15).await?;
    let client = reqwest::Client::new();

    let signing_key = SigningKey::from_bytes(&[1u8; 32]);
    let pubkey_b64 = STANDARD.encode(signing_key.verifying_key().as_bytes());
    harness
        .openbao_state
        .keys
        .write()
        .unwrap()
        .insert("1".to_owned(), pubkey_b64);
    harness.verifier.refresh_keys().await?;
    harness
        .verifier
        .sync_revocations_once(&memory_gateway::metrics::GatewayMetrics::default())
        .await?;

    let now = chrono::Utc::now().timestamp();
    // nbf set 60s in the future
    let payload = json!({
        "iss": "openbao:memory-token",
        "aud": "memory-sandbox",
        "sub": "spiffe://kauki.xyz/runner/future",
        "jti": "jti-future-nbf",
        "trust_stamp": "untrusted",
        "mounts": [{"bank": "scratch", "mode": "ro"}],
        "iat": now,
        "nbf": now + 60,
        "exp": now + 300,
    });
    let jwt_nbf = create_test_jwt_with_payload(&signing_key, "v1", payload);

    let resp = client
        .post(format!("{}/mcp", harness.sandbox_url))
        .bearer_auth(&jwt_nbf)
        .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}))
        .send()
        .await?;
    assert_eq!(resp.status(), reqwest::StatusCode::UNAUTHORIZED);

    let metrics_resp = client
        .get(format!("{}/metrics", harness.human_url))
        .bearer_auth(&harness.admin_token)
        .send()
        .await?
        .text()
        .await?;
    assert!(metrics_resp.contains("memory_jwt_rejected_total{reason=\"invalid_claims\"} 1"));

    Ok(())
}

#[tokio::test]
async fn openbao_jwt_should_serialize_concurrent_key_refreshes_and_both_succeed()
-> anyhow::Result<()> {
    let harness = spawn_jwt_test_harness(2, 15).await?;
    let client = reqwest::Client::new();

    let key_v1 = SigningKey::from_bytes(&[1u8; 32]);
    let pubkey_v1_b64 = STANDARD.encode(key_v1.verifying_key().as_bytes());
    harness
        .openbao_state
        .keys
        .write()
        .unwrap()
        .insert("1".to_owned(), pubkey_v1_b64);
    harness.verifier.refresh_keys().await?;
    harness
        .verifier
        .sync_revocations_once(&GatewayMetrics::default())
        .await?;

    // OpenBao rotates to v2
    let key_v2 = SigningKey::from_bytes(&[2u8; 32]);
    let pubkey_v2_b64 = STANDARD.encode(key_v2.verifying_key().as_bytes());
    harness
        .openbao_state
        .keys
        .write()
        .unwrap()
        .insert("2".to_owned(), pubkey_v2_b64);

    // Reset cooldown so the first unknown-kid lookup triggers a fetch
    harness.verifier.reset_key_refresh_cooldown();

    // Delay OpenBao key endpoint response by 100ms
    harness
        .openbao_state
        .keys_delay_ms
        .store(100, Ordering::SeqCst);

    let now = Utc::now().timestamp();
    let jwt_a = create_test_jwt(
        &key_v2,
        "v2",
        "spiffe://kauki.xyz/runner/run-a",
        "jti-a",
        "untrusted",
        "memory-sandbox",
        json!([{"bank": "scratch", "mode": "ro"}]),
        now,
        now + 300,
    );
    let jwt_b = create_test_jwt(
        &key_v2,
        "v2",
        "spiffe://kauki.xyz/runner/run-b",
        "jti-b",
        "untrusted",
        "memory-sandbox",
        json!([{"bank": "scratch", "mode": "ro"}]),
        now,
        now + 300,
    );

    let sandbox_url = harness.sandbox_url.clone();
    let client_a = client.clone();
    let client_b = client.clone();
    let url_a = format!("{sandbox_url}/mcp");
    let url_b = format!("{sandbox_url}/mcp");

    let req_a = tokio::spawn(async move {
        client_a
            .post(&url_a)
            .bearer_auth(&jwt_a)
            .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}))
            .send()
            .await
    });

    let req_b = tokio::spawn(async move {
        client_b
            .post(&url_b)
            .bearer_auth(&jwt_b)
            .json(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}))
            .send()
            .await
    });

    let (res_a, res_b) = tokio::try_join!(req_a, req_b)?;
    let resp_a = res_a?;
    let resp_b = res_b?;

    assert_eq!(resp_a.status(), reqwest::StatusCode::OK);
    assert_eq!(resp_b.status(), reqwest::StatusCode::OK);

    Ok(())
}

#[tokio::test]
async fn openbao_jwt_should_preserve_revocations_on_malformed_200_response() -> anyhow::Result<()> {
    let harness = spawn_jwt_test_harness(2, 15).await?;
    let client = reqwest::Client::new();
    let metrics = GatewayMetrics::default();

    let signing_key = SigningKey::from_bytes(&[1u8; 32]);
    let pubkey_b64 = STANDARD.encode(signing_key.verifying_key().as_bytes());
    harness
        .openbao_state
        .keys
        .write()
        .unwrap()
        .insert("1".to_owned(), pubkey_b64);
    harness.verifier.refresh_keys().await?;

    harness
        .openbao_state
        .revocations
        .write()
        .unwrap()
        .push("jti-revoked-keep".to_owned());
    harness.verifier.sync_revocations_once(&metrics).await?;

    let now = Utc::now().timestamp();
    let jwt = create_test_jwt(
        &signing_key,
        "v1",
        "spiffe://kauki.xyz/runner/run-malformed",
        "jti-revoked-keep",
        "untrusted",
        "memory-sandbox",
        json!([{"bank": "scratch", "mode": "ro"}]),
        now,
        now + 300,
    );

    // Revoked token is rejected initially
    let resp = client
        .post(format!("{}/mcp", harness.sandbox_url))
        .bearer_auth(&jwt)
        .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}))
        .send()
        .await?;
    assert_eq!(resp.status(), reqwest::StatusCode::UNAUTHORIZED);

    // Malformed 200 {} must fail sync and keep the cached revocation intact
    *harness
        .openbao_state
        .revocation_raw_override
        .write()
        .unwrap() = Some(json!({}));
    assert!(
        harness
            .verifier
            .sync_revocations_once(&metrics)
            .await
            .is_err()
    );

    let resp_after_empty = client
        .post(format!("{}/mcp", harness.sandbox_url))
        .bearer_auth(&jwt)
        .json(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}))
        .send()
        .await?;
    assert_eq!(resp_after_empty.status(), reqwest::StatusCode::UNAUTHORIZED);

    // Non-string entry inside data.keys must also fail closed and keep cached revocations
    *harness
        .openbao_state
        .revocation_raw_override
        .write()
        .unwrap() = Some(json!({"data": {"keys": [123]}}));
    assert!(
        harness
            .verifier
            .sync_revocations_once(&metrics)
            .await
            .is_err()
    );

    let resp_after_bad_elem = client
        .post(format!("{}/mcp", harness.sandbox_url))
        .bearer_auth(&jwt)
        .json(&json!({"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}}))
        .send()
        .await?;
    assert_eq!(
        resp_after_bad_elem.status(),
        reqwest::StatusCode::UNAUTHORIZED
    );

    Ok(())
}

#[tokio::test]
async fn openbao_jwt_should_reject_strict_signature_with_401_when_non_canonical_or_small_order()
-> anyhow::Result<()> {
    let harness = spawn_jwt_test_harness(2, 15).await?;
    let client = reqwest::Client::new();

    let signing_key = SigningKey::from_bytes(&[1u8; 32]);
    let pubkey_b64 = STANDARD.encode(signing_key.verifying_key().as_bytes());
    harness
        .openbao_state
        .keys
        .write()
        .unwrap()
        .insert("1".to_owned(), pubkey_b64);
    harness.verifier.refresh_keys().await?;
    harness
        .verifier
        .sync_revocations_once(&memory_gateway::metrics::GatewayMetrics::default())
        .await?;

    let now = chrono::Utc::now().timestamp();
    let header = json!({"alg": "EdDSA", "typ": "JWT", "kid": "v1"});
    let payload = json!({
        "iss": "openbao:memory-token",
        "aud": "memory-sandbox",
        "sub": "spiffe://kauki.xyz/runner/test",
        "jti": "jti-malleable-1",
        "trust_stamp": "untrusted",
        "mounts": [{"bank": "scratch", "mode": "ro"}],
        "iat": now,
        "exp": now + 300
    });
    let b64_header = URL_SAFE_NO_PAD.encode(serde_json::to_vec(&header)?);
    let b64_payload = URL_SAFE_NO_PAD.encode(serde_json::to_vec(&payload)?);
    let signing_input = format!("{b64_header}.{b64_payload}");

    // Construct non-canonical / small-order signature:
    // R = identity point (byte 0 = 1, bytes 1..31 = 0), S >= L (bytes 32..64 = 0xff)
    let mut non_canonical_sig = [0u8; 64];
    non_canonical_sig[0] = 1; // compressed Edwards identity point (0, 1)
    non_canonical_sig[32..].fill(0xff); // S >= L (non-canonical scalar)

    let b64_sig = URL_SAFE_NO_PAD.encode(non_canonical_sig);
    let malleable_jwt = format!("{signing_input}.{b64_sig}");

    let resp = client
        .post(format!("{}/mcp", harness.sandbox_url))
        .bearer_auth(&malleable_jwt)
        .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}))
        .send()
        .await?;
    assert_eq!(resp.status(), reqwest::StatusCode::UNAUTHORIZED);

    let metrics_resp = client
        .get(format!("{}/metrics", harness.human_url))
        .bearer_auth(&harness.admin_token)
        .send()
        .await?
        .text()
        .await?;
    assert!(metrics_resp.contains("memory_jwt_rejected_total{reason=\"invalid_signature\"}"));

    Ok(())
}

#[tokio::test]
async fn openbao_jwt_should_reject_crit_header_with_401() -> anyhow::Result<()> {
    let harness = spawn_jwt_test_harness(2, 15).await?;
    let client = reqwest::Client::new();

    let signing_key = SigningKey::from_bytes(&[1u8; 32]);
    let pubkey_b64 = STANDARD.encode(signing_key.verifying_key().as_bytes());
    harness
        .openbao_state
        .keys
        .write()
        .unwrap()
        .insert("1".to_owned(), pubkey_b64);
    harness.verifier.refresh_keys().await?;
    harness
        .verifier
        .sync_revocations_once(&memory_gateway::metrics::GatewayMetrics::default())
        .await?;

    let now = chrono::Utc::now().timestamp();
    let header = json!({
        "alg": "EdDSA",
        "typ": "JWT",
        "kid": "v1",
        "crit": ["exp"]
    });
    let payload = json!({
        "iss": "openbao:memory-token",
        "aud": "memory-sandbox",
        "sub": "spiffe://kauki.xyz/runner/test",
        "jti": "jti-crit-1",
        "trust_stamp": "untrusted",
        "mounts": [{"bank": "scratch", "mode": "ro"}],
        "iat": now,
        "exp": now + 300
    });
    let b64_header = URL_SAFE_NO_PAD.encode(serde_json::to_vec(&header)?);
    let b64_payload = URL_SAFE_NO_PAD.encode(serde_json::to_vec(&payload)?);
    let signing_input = format!("{b64_header}.{b64_payload}");
    let sig = signing_key.sign(signing_input.as_bytes());
    let b64_sig = URL_SAFE_NO_PAD.encode(sig.to_bytes());
    let crit_jwt = format!("{signing_input}.{b64_sig}");

    let resp = client
        .post(format!("{}/mcp", harness.sandbox_url))
        .bearer_auth(&crit_jwt)
        .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}))
        .send()
        .await?;
    assert_eq!(resp.status(), reqwest::StatusCode::UNAUTHORIZED);

    let metrics_resp = client
        .get(format!("{}/metrics", harness.human_url))
        .bearer_auth(&harness.admin_token)
        .send()
        .await?
        .text()
        .await?;
    assert!(metrics_resp.contains("memory_jwt_rejected_total{reason=\"invalid_format\"} 1"));

    Ok(())
}

#[tokio::test]
async fn openbao_jwt_should_reject_duplicate_banks_with_401() -> anyhow::Result<()> {
    let harness = spawn_jwt_test_harness(2, 15).await?;
    let client = reqwest::Client::new();

    let signing_key = SigningKey::from_bytes(&[1u8; 32]);
    let pubkey_b64 = STANDARD.encode(signing_key.verifying_key().as_bytes());
    harness
        .openbao_state
        .keys
        .write()
        .unwrap()
        .insert("1".to_owned(), pubkey_b64);
    harness.verifier.refresh_keys().await?;
    harness
        .verifier
        .sync_revocations_once(&memory_gateway::metrics::GatewayMetrics::default())
        .await?;

    let now = chrono::Utc::now().timestamp();
    let jwt_dup = create_test_jwt(
        &signing_key,
        "v1",
        "spiffe://kauki.xyz/runner/test",
        "jti-dup-banks",
        "untrusted",
        "memory-sandbox",
        json!([
            {"bank": "scratch", "mode": "ro"},
            {"bank": "scratch", "mode": "rw"}
        ]),
        now,
        now + 300,
    );

    let resp = client
        .post(format!("{}/mcp", harness.sandbox_url))
        .bearer_auth(&jwt_dup)
        .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}))
        .send()
        .await?;
    assert_eq!(resp.status(), reqwest::StatusCode::UNAUTHORIZED);

    let metrics_resp = client
        .get(format!("{}/metrics", harness.human_url))
        .bearer_auth(&harness.admin_token)
        .send()
        .await?
        .text()
        .await?;
    assert!(metrics_resp.contains("memory_jwt_rejected_total{reason=\"invalid_claims\"} 1"));

    Ok(())
}

#[tokio::test]
async fn openbao_jwt_should_reject_malformed_jti_claims_with_401() -> anyhow::Result<()> {
    let harness = spawn_jwt_test_harness(2, 15).await?;
    let client = reqwest::Client::new();

    let signing_key = SigningKey::from_bytes(&[1u8; 32]);
    let pubkey_b64 = STANDARD.encode(signing_key.verifying_key().as_bytes());
    harness
        .openbao_state
        .keys
        .write()
        .unwrap()
        .insert("1".to_owned(), pubkey_b64);
    harness.verifier.refresh_keys().await?;
    harness
        .verifier
        .sync_revocations_once(&memory_gateway::metrics::GatewayMetrics::default())
        .await?;

    let now = chrono::Utc::now().timestamp();

    for bad_jti in &[
        "",
        " jti-space",
        "jti-space ",
        "jti/slash",
        "jti with internal space",
    ] {
        let jwt = create_test_jwt(
            &signing_key,
            "v1",
            "spiffe://kauki.xyz/runner/test",
            bad_jti,
            "untrusted",
            "memory-sandbox",
            json!([{"bank": "scratch", "mode": "ro"}]),
            now,
            now + 300,
        );

        let resp = client
            .post(format!("{}/mcp", harness.sandbox_url))
            .bearer_auth(&jwt)
            .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}))
            .send()
            .await?;
        assert_eq!(
            resp.status(),
            reqwest::StatusCode::UNAUTHORIZED,
            "expected 401 for jti '{bad_jti}'"
        );
    }

    Ok(())
}

#[tokio::test]
async fn openbao_jwt_should_normalize_revocation_keys_with_trailing_slashes() -> anyhow::Result<()>
{
    let harness = spawn_jwt_test_harness(2, 15).await?;
    let client = reqwest::Client::new();

    let signing_key = SigningKey::from_bytes(&[1u8; 32]);
    let pubkey_b64 = STANDARD.encode(signing_key.verifying_key().as_bytes());
    harness
        .openbao_state
        .keys
        .write()
        .unwrap()
        .insert("1".to_owned(), pubkey_b64);
    harness.verifier.refresh_keys().await?;

    // Insert revocation with trailing slash (OpenBao KV metadata directory style) and whitespace
    harness
        .openbao_state
        .revocations
        .write()
        .unwrap()
        .extend(vec![
            "revoked-folder/".to_owned(),
            "  revoked-padded  ".to_owned(),
        ]);

    let metrics = memory_gateway::metrics::GatewayMetrics::default();
    harness.verifier.sync_revocations_once(&metrics).await?;

    let now = chrono::Utc::now().timestamp();
    let jwt = create_test_jwt(
        &signing_key,
        "v1",
        "spiffe://kauki.xyz/runner/test",
        "revoked-folder",
        "untrusted",
        "memory-sandbox",
        json!([{"bank": "scratch", "mode": "ro"}]),
        now,
        now + 300,
    );

    let resp = client
        .post(format!("{}/mcp", harness.sandbox_url))
        .bearer_auth(&jwt)
        .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}))
        .send()
        .await?;
    assert_eq!(resp.status(), reqwest::StatusCode::UNAUTHORIZED);

    let jwt_padded = create_test_jwt(
        &signing_key,
        "v1",
        "spiffe://kauki.xyz/runner/test",
        "revoked-padded",
        "untrusted",
        "memory-sandbox",
        json!([{"bank": "scratch", "mode": "ro"}]),
        now,
        now + 300,
    );

    let resp_padded = client
        .post(format!("{}/mcp", harness.sandbox_url))
        .bearer_auth(&jwt_padded)
        .json(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}))
        .send()
        .await?;
    assert_eq!(resp_padded.status(), reqwest::StatusCode::UNAUTHORIZED);

    Ok(())
}

#[tokio::test]
async fn openbao_jwt_should_login_fetch_keys_and_verify_when_resolve_host_configured()
-> anyhow::Result<()> {
    let openbao = MockOpenBao::start().await?;
    let parsed_url = url::Url::parse(&openbao.url)?;
    let port = parsed_url.port().context("mock openbao missing port")?;

    let sa_token_path = std::env::temp_dir().join(format!("amgw-sa-token-{}", Uuid::new_v4()));
    std::fs::write(&sa_token_path, "mock-projected-sa-token-jwt")?;

    struct TokenCleanup(PathBuf);
    impl Drop for TokenCleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let _cleanup = TokenCleanup(sa_token_path.clone());

    let signing_key = SigningKey::from_bytes(&[1u8; 32]);
    let pubkey_b64 = STANDARD.encode(signing_key.verifying_key().as_bytes());
    openbao
        .state
        .keys
        .write()
        .unwrap()
        .insert("1".to_owned(), pubkey_b64);

    let mut jwt_cfg = OpenBaoJwtConfig::new(format!("http://openbao.apps.int.kauki.xyz:{port}"));
    jwt_cfg.openbao_resolve_host = Some("127.0.0.1".to_owned());
    jwt_cfg.openbao_sa_token_file = sa_token_path;

    // client_token = None forces verifier to log in via K8s auth endpoint
    let verifier = OpenBaoJwtVerifier::new(jwt_cfg, None).await?;
    let metrics = GatewayMetrics::default();

    // 1. Logs in via K8s auth and fetches keys using overridden resolution
    verifier.refresh_keys().await?;

    // 2. Syncs revocations using overridden resolution
    verifier.sync_revocations_once(&metrics).await?;

    // 3. Verifies JWT against cached OpenBao keys
    let now = Utc::now().timestamp();
    let jwt = create_test_jwt(
        &signing_key,
        "v1",
        "spiffe://kauki.xyz/runner/sandy-resolve-test",
        "jti-resolve-host-1",
        "untrusted",
        "memory-sandbox",
        json!([{"bank": "scratch", "mode": "ro"}]),
        now,
        now + 300,
    );

    let identity = verifier.verify_token(&jwt, &metrics).await?;
    assert_eq!(
        identity.principal,
        "spiffe://kauki.xyz/runner/sandy-resolve-test"
    );
    assert_eq!(identity.role, "runner");
    assert_eq!(identity.mounts.len(), 1);
    assert_eq!(identity.mounts[0].bank, "scratch");

    Ok(())
}
