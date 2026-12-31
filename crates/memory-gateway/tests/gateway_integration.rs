//! Block 3 positive and adversarial integration tests for `memory-gateway`.

use std::net::TcpListener as StdTcpListener;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use anyhow::Context;
use memory_embed::config::{EmbedBackendKind, EmbedConfig};
use memory_embed::{EmbedAppState, build_router as build_embed_router};
use memory_gateway::config::GatewayConfig;
use memory_gateway::embed_client::EmbedClient;
use memory_gateway::tls::{build_server_tls_config, serve_tls_listener};
use memory_gateway::{GatewayState, MintTokenResponse, build_human_router, build_sandbox_router};
use memory_proto::config::DATA_BOUNDARY_BANNER;
use memory_proto::{BankMount, MountMode, TrustTier};
use memory_store::PgMemoryStore;
use memory_store::config::StoreConfig;
use rcgen::{BasicConstraints, CertificateParams, DnType, IsCa, KeyPair, SanType};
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
        let data_dir = PathBuf::from(format!("/tmp/amgw-{short_id}"));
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

struct TestStack {
    _pg: EphemeralPostgres,
    human_url: String,
    sandbox_url: String,
    admin_token: String,
    _shutdown: Vec<oneshot::Sender<()>>,
}

async fn spawn_test_stack() -> anyhow::Result<TestStack> {
    let pg = EphemeralPostgres::start()?;
    let pool = PgPoolOptions::new()
        .max_connections(8)
        .connect(&pg.database_url)
        .await?;
    let store = PgMemoryStore::new(pool, StoreConfig::standard());
    store.migrate().await?;

    // Start live loopback memory-embed (deterministic offline test backend).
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

    let admin_token = "test-admin-bootstrap-token-32bytes!".to_owned();
    let human_listener = TcpListener::bind("127.0.0.1:0").await?;
    let human_addr = human_listener.local_addr()?;
    let sandbox_listener = TcpListener::bind("127.0.0.1:0").await?;
    let sandbox_addr = sandbox_listener.local_addr()?;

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
        openbao_jwt: None,
    };
    gw_cfg.validate()?;

    let embed_client = EmbedClient::new(&gw_cfg.embed_url, gw_cfg.embed_timeout_secs)?;
    let state = GatewayState::new(store, embed_client, gw_cfg);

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

    Ok(TestStack {
        _pg: pg,
        human_url: format!("http://{human_addr}"),
        sandbox_url: format!("http://{sandbox_addr}"),
        admin_token,
        _shutdown: vec![tx_emb, tx_h, tx_s],
    })
}

async fn mint_token(
    client: &reqwest::Client,
    human_url: &str,
    admin_token: &str,
    principal: &str,
    role: &str,
    mounts: Vec<BankMount>,
    trust_stamp: TrustTier,
) -> anyhow::Result<MintTokenResponse> {
    let resp = client
        .post(format!("{human_url}/v2/tokens"))
        .bearer_auth(admin_token)
        .json(&json!({
            "principal": principal,
            "role": role,
            "mounts": mounts,
            "trust_stamp": trust_stamp,
            "run_id": "gw-test-run",
            "ttl_secs": 3600
        }))
        .send()
        .await?;
    anyhow::ensure!(resp.status() == reqwest::StatusCode::CREATED);
    Ok(resp.json().await?)
}

#[tokio::test]
async fn gateway_should_complete_mcp_five_tool_lifecycle_and_increment_metrics()
-> anyhow::Result<()> {
    let stack = spawn_test_stack().await?;
    let client = reqwest::Client::new();

    // Provision bank as admin.
    let bank_resp = client
        .post(format!("{}/v2/banks", stack.human_url))
        .bearer_auth(&stack.admin_token)
        .json(&json!({ "bank": "infra/repo-docs", "tier": "authoritative" }))
        .send()
        .await?;
    assert_eq!(bank_resp.status(), reqwest::StatusCode::CREATED);

    let rw_tok = mint_token(
        &client,
        &stack.human_url,
        &stack.admin_token,
        "agent:builder",
        "writer",
        vec![BankMount {
            bank: "infra/repo-docs".into(),
            mode: MountMode::Rw,
        }],
        TrustTier::Trusted,
    )
    .await?;

    // 1. initialize + tools/list
    let list_resp: Value = client
        .post(format!("{}/mcp", stack.human_url))
        .bearer_auth(&rw_tok.bearer_token)
        .header("x-trace-id", "trace-mcp-1")
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/list",
            "params": {}
        }))
        .send()
        .await?
        .json()
        .await?;
    let tool_names: Vec<&str> = list_resp["result"]["tools"]
        .as_array()
        .context("tools array")?
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert_eq!(
        tool_names,
        vec![
            "memory_list_banks",
            "memory_recall",
            "memory_remember",
            "memory_forget",
            "memory_link"
        ]
    );

    // 2. memory_list_banks
    let lb_resp: Value = client
        .post(format!("{}/mcp", stack.human_url))
        .bearer_auth(&rw_tok.bearer_token)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": { "name": "memory_list_banks", "arguments": {} }
        }))
        .send()
        .await?
        .json()
        .await?;
    assert_eq!(
        lb_resp["result"]["structuredContent"]["banks"][0]["bank"],
        "infra/repo-docs"
    );

    // 3. memory_remember (two entries) + memory_link
    for (key, val) in [
        ("kb:kms", "KMS seals storage via hardware transit key"),
        (
            "kb:netpol",
            "NetworkPolicy controller enforces egress rules on apps-cluster",
        ),
    ] {
        let rem: Value = client
            .post(format!("{}/mcp", stack.human_url))
            .bearer_auth(&rw_tok.bearer_token)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "memory_remember",
                    "arguments": {
                        "bank": "infra/repo-docs",
                        "key": key,
                        "value": val,
                        "kind": "doc_chunk",
                        "source": "docs/design/secrets.md#L1-L20",
                        "revision": "rev-1"
                    }
                }
            }))
            .send()
            .await?
            .json()
            .await?;
        assert_eq!(rem["result"]["isError"], false);
        assert_eq!(rem["result"]["structuredContent"]["trust_tier"], "trusted");
    }

    let link: Value = client
        .post(format!("{}/mcp", stack.human_url))
        .bearer_auth(&rw_tok.bearer_token)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "memory_link",
                "arguments": {
                    "bank": "infra/repo-docs",
                    "from_key": "kb:kms",
                    "rel_type": "references",
                    "to_bank": "infra/repo-docs",
                    "to_key": "kb:netpol",
                    "source": "docs/design/secrets.md",
                    "revision": "rev-1"
                }
            }
        }))
        .send()
        .await?
        .json()
        .await?;
    assert_eq!(link["result"]["isError"], false);

    // 4. memory_recall via sandbox :8444 listener checks data framing + links + provenance.
    let rec: Value = client
        .post(format!("{}/mcp", stack.sandbox_url))
        .bearer_auth(&rw_tok.bearer_token)
        .header("x-trace-id", "trace-mcp-recall")
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "memory_recall",
                "arguments": {
                    "query": "hardware transit key",
                    "expand_hops": 1,
                    "limit": 3
                }
            }
        }))
        .send()
        .await?
        .json()
        .await?;
    let framed_text = rec["result"]["content"][0]["text"]
        .as_str()
        .context("text content")?;
    assert!(framed_text.contains(DATA_BOUNDARY_BANNER));
    assert_eq!(
        rec["result"]["structuredContent"]["entries"][0]["key"],
        "kb:kms"
    );
    assert_eq!(
        rec["result"]["structuredContent"]["entries"][0]["links"][0]["to_key"],
        "kb:netpol"
    );

    // 5. memory_forget
    let fgt: Value = client
        .post(format!("{}/mcp", stack.human_url))
        .bearer_auth(&rw_tok.bearer_token)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "memory_forget",
                "arguments": {
                    "bank": "infra/repo-docs",
                    "key": "kb:kms"
                }
            }
        }))
        .send()
        .await?
        .json()
        .await?;
    assert_eq!(fgt["result"]["structuredContent"]["forgotten"], true);

    // Verify Prometheus /metrics on :8443.
    let prom = client
        .get(format!("{}/metrics", stack.human_url))
        .send()
        .await?
        .text()
        .await?;
    assert!(prom.contains("memory_ops_total{op=\"remember\"} 2"));
    assert!(prom.contains("memory_ops_total{op=\"recall\"} 1"));
    assert!(prom.contains("memory_ops_total{op=\"forget\"} 1"));
    assert!(prom.contains("memory_ops_total{op=\"link\"} 1"));
    assert!(prom.contains("memory_recall_hit_ratio 1.000000"));
    Ok(())
}

#[tokio::test]
async fn gateway_should_enforce_listener_separation_role_refusal_and_revocation()
-> anyhow::Result<()> {
    let stack = spawn_test_stack().await?;
    let client = reqwest::Client::new();

    for bank in ["bank-a", "bank-b"] {
        client
            .post(format!("{}/v2/banks", stack.human_url))
            .bearer_auth(&stack.admin_token)
            .json(&json!({ "bank": bank, "tier": "working" }))
            .send()
            .await?;
    }

    // 1. Admin routes MUST NOT exist on sandbox listener :8444 (404), while existing on :8443.
    for (method, path) in [
        (reqwest::Method::POST, "/v2/tokens"),
        (reqwest::Method::GET, "/v2/banks"),
        (reqwest::Method::GET, "/v2/inspect/gw-test-run"),
        (reqwest::Method::POST, "/v2/promote"),
        (reqwest::Method::GET, "/metrics"),
    ] {
        let resp = client
            .request(method, format!("{}{path}", stack.sandbox_url))
            .bearer_auth(&stack.admin_token)
            .send()
            .await?;
        assert_eq!(
            resp.status(),
            reqwest::StatusCode::NOT_FOUND,
            "sandbox listener must return 404 for {path}"
        );
    }
    // Capability check Crun: :8443/v2/banks exists and returns 401 without token.
    let human_unauth = client
        .get(format!("{}/v2/banks", stack.human_url))
        .send()
        .await?;
    assert_eq!(human_unauth.status(), reqwest::StatusCode::UNAUTHORIZED);

    // 2. Self-asserted role & bank escape on /mcp with ro token mounted only on bank-a.
    let ro_tok = mint_token(
        &client,
        &stack.human_url,
        &stack.admin_token,
        "sandy:run-ro",
        "reader",
        vec![BankMount {
            bank: "bank-a".into(),
            mode: MountMode::Ro,
        }],
        TrustTier::Untrusted,
    )
    .await?;

    let forged_resp = client
        .post(format!("{}/mcp", stack.sandbox_url))
        .bearer_auth(&ro_tok.bearer_token)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "memory_remember",
                "arguments": {
                    "role": "writer",
                    "bank": "bank-b",
                    "key": "escape",
                    "value": "pwn",
                    "source": "bad",
                    "revision": "r1"
                }
            }
        }))
        .send()
        .await?;
    assert_eq!(forged_resp.status(), reqwest::StatusCode::FORBIDDEN);

    let escape_resp = client
        .post(format!("{}/mcp", stack.sandbox_url))
        .bearer_auth(&ro_tok.bearer_token)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "memory_recall",
                "arguments": {
                    "banks": ["bank-b"],
                    "query": "anything"
                }
            }
        }))
        .send()
        .await?;
    assert_eq!(escape_resp.status(), reqwest::StatusCode::FORBIDDEN);

    let audit: Value = client
        .get(format!("{}/v2/inspect/gw-test-run", stack.human_url))
        .bearer_auth(&stack.admin_token)
        .send()
        .await?
        .json()
        .await?;
    let refusals = audit
        .as_array()
        .context("audit array")?
        .iter()
        .filter(|row| row["outcome"] == "refused" && row["error_code"] == "access-denied")
        .count();
    assert!(
        refusals >= 2,
        "expected >= 2 refused audit rows, got {refusals}"
    );

    let prom = client
        .get(format!("{}/metrics", stack.human_url))
        .send()
        .await?
        .text()
        .await?;
    assert!(prom.contains("memory_refusals_total{op=\"remember\"} 1"));
    assert!(prom.contains("memory_refusals_total{op=\"recall\"} 1"));

    // 3. Revoke token -> immediate 401 on next request.
    let rev = client
        .delete(format!("{}/v2/tokens/{}", stack.human_url, ro_tok.token_id))
        .bearer_auth(&stack.admin_token)
        .send()
        .await?;
    assert_eq!(rev.status(), reqwest::StatusCode::OK);

    let replay = client
        .post(format!("{}/mcp", stack.sandbox_url))
        .bearer_auth(&ro_tok.bearer_token)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/list",
            "params": {}
        }))
        .send()
        .await?;
    assert_eq!(replay.status(), reqwest::StatusCode::UNAUTHORIZED);

    // 4. Secret in memory_recall query is rejected with 400 invalid-input before embedding or audit.
    let rw_tok = mint_token(
        &client,
        &stack.human_url,
        &stack.admin_token,
        "agent:sec",
        "writer",
        vec![BankMount {
            bank: "bank-a".into(),
            mode: MountMode::Rw,
        }],
        TrustTier::Trusted,
    )
    .await?;
    let secret_query_resp = client
        .post(format!("{}/mcp", stack.sandbox_url))
        .bearer_auth(&rw_tok.bearer_token)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {
                "name": "memory_recall",
                "arguments": {
                    "query": "leaked sk-ant-api03-abcdef1234567890xyz token"
                }
            }
        }))
        .send()
        .await?;
    assert_eq!(secret_query_resp.status(), reqwest::StatusCode::BAD_REQUEST);
    let body_txt = secret_query_resp.text().await?;
    assert!(body_txt.contains("invalid-input"));
    assert!(!body_txt.contains("sk-ant-api03-abcdef1234567890xyz"));
    Ok(())
}

#[tokio::test]
async fn gateway_should_enforce_spiffe_mtls_allowlist_on_token_minting() -> anyhow::Result<()> {
    let pg = EphemeralPostgres::start()?;
    let pool = PgPoolOptions::new()
        .max_connections(4)
        .connect(&pg.database_url)
        .await?;
    let store = PgMemoryStore::new(pool, StoreConfig::standard());
    store.migrate().await?;

    // Generate ephemeral test CA, server cert, allowlisted SPIFFE client cert, and rogue SPIFFE client cert.
    let tmp = PathBuf::from(format!(
        "/tmp/amgw-tls-{}",
        &Uuid::new_v4().simple().to_string()[..8]
    ));
    std::fs::create_dir_all(&tmp)?;

    let ca_key = KeyPair::generate()?;
    let mut ca_params = CertificateParams::new(Vec::<String>::new())?;
    ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    ca_params
        .distinguished_name
        .push(DnType::CommonName, "test-internal-ca");
    let ca_cert = ca_params.self_signed(&ca_key)?;

    let srv_key = KeyPair::generate()?;
    let mut srv_params = CertificateParams::new(vec!["localhost".to_owned()])?;
    srv_params
        .subject_alt_names
        .push(SanType::IpAddress("127.0.0.1".parse()?));
    let srv_cert = srv_params.signed_by(&srv_key, &ca_cert, &ca_key)?;

    let ok_client_key = KeyPair::generate()?;
    let mut ok_client_params = CertificateParams::new(Vec::<String>::new())?;
    ok_client_params.subject_alt_names.push(SanType::URI(
        "spiffe://example.org/runner/pilot".try_into()?,
    ));
    let ok_client_cert = ok_client_params.signed_by(&ok_client_key, &ca_cert, &ca_key)?;

    let bad_client_key = KeyPair::generate()?;
    let mut bad_client_params = CertificateParams::new(Vec::<String>::new())?;
    bad_client_params.subject_alt_names.push(SanType::URI(
        "spiffe://example.org/runner/rogue-host".try_into()?,
    ));
    let bad_client_cert = bad_client_params.signed_by(&bad_client_key, &ca_cert, &ca_key)?;

    let ca_path = tmp.join("ca.pem");
    let srv_cert_path = tmp.join("srv.pem");
    let srv_key_path = tmp.join("srv.key");
    std::fs::write(&ca_path, ca_cert.pem())?;
    std::fs::write(&srv_cert_path, srv_cert.pem())?;
    std::fs::write(&srv_key_path, srv_key.serialize_pem())?;

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;

    let cfg = GatewayConfig {
        human_bind_addr: addr,
        sandbox_bind_addr: "127.0.0.1:0".parse()?,
        database_url: pg.database_url.clone(),
        embed_url: "http://127.0.0.1:1".to_owned(),
        embed_timeout_secs: 2,
        max_body_bytes: 262_144,
        spiffe_allowed_sans: vec!["spiffe://example.org/runner/pilot".to_owned()],
        admin_bootstrap_token: None,
        tls_cert_file: Some(srv_cert_path.clone()),
        tls_key_file: Some(srv_key_path.clone()),
        spiffe_ca_file: Some(ca_path.clone()),
        insecure_loopback: false,
        openbao_jwt: None,
    };
    cfg.validate()?;

    let tls_cfg = build_server_tls_config(&srv_cert_path, &srv_key_path, Some(&ca_path))?;
    let state = GatewayState::new(store.clone(), EmbedClient::new(&cfg.embed_url, 2)?, cfg);
    let router = build_human_router(state);
    let (tx, rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = serve_tls_listener(listener, router, tls_cfg, async {
            let _ = rx.await;
        })
        .await;
    });

    let ca_reqwest = reqwest::Certificate::from_pem(ca_cert.pem().as_bytes())?;
    let mint_body = json!({
        "principal": "sandy:run-mtls",
        "role": "worker",
        "mounts": [{ "bank": "run/1/scratch", "mode": "rw" }],
        "trust_stamp": "authoritative",
        "run_id": "run-mtls",
        "ttl_secs": 300
    });

    // 1. No client cert -> 401 Unauthorized.
    let no_cert_client = reqwest::Client::builder()
        .use_rustls_tls()
        .add_root_certificate(ca_reqwest.clone())
        .build()?;
    let r_none = no_cert_client
        .post(format!("https://{addr}/v2/tokens"))
        .json(&mint_body)
        .send()
        .await?;
    assert_eq!(r_none.status(), reqwest::StatusCode::UNAUTHORIZED);

    // 2. Non-allowlisted SPIFFE SAN -> 403 Forbidden.
    let bad_pem = format!(
        "{}\n{}",
        bad_client_cert.pem(),
        bad_client_key.serialize_pem()
    );
    let bad_client = reqwest::Client::builder()
        .use_rustls_tls()
        .add_root_certificate(ca_reqwest.clone())
        .identity(reqwest::Identity::from_pem(bad_pem.as_bytes())?)
        .build()?;
    let r_bad = bad_client
        .post(format!("https://{addr}/v2/tokens"))
        .json(&mint_body)
        .send()
        .await?;
    assert_eq!(r_bad.status(), reqwest::StatusCode::FORBIDDEN);

    // 3. Allowlisted SPIFFE SAN -> 201 Created AND server forces trust_stamp = untrusted (INV-5)!
    let ok_pem = format!(
        "{}\n{}",
        ok_client_cert.pem(),
        ok_client_key.serialize_pem()
    );
    let ok_client = reqwest::Client::builder()
        .use_rustls_tls()
        .add_root_certificate(ca_reqwest)
        .identity(reqwest::Identity::from_pem(ok_pem.as_bytes())?)
        .build()?;
    let r_ok = ok_client
        .post(format!("https://{addr}/v2/tokens"))
        .json(&mint_body)
        .send()
        .await?;
    assert_eq!(r_ok.status(), reqwest::StatusCode::CREATED);
    let minted: MintTokenResponse = r_ok.json().await?;
    let verified = store.verify_token(&minted.bearer_token).await?;
    assert_eq!(
        verified.trust_stamp,
        TrustTier::Untrusted,
        "non-admin SPIFFE runner must not be allowed to mint authoritative tokens"
    );

    let _ = tx.send(());
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

#[tokio::test]
async fn gateway_should_export_mounted_ro_entries_and_block_unmounted_or_sandbox()
-> anyhow::Result<()> {
    let stack = spawn_test_stack().await?;
    let client = reqwest::Client::new();

    for bank in ["work/traces", "work/secret"] {
        let resp = client
            .post(format!("{}/v2/banks", stack.human_url))
            .bearer_auth(&stack.admin_token)
            .json(&json!({ "bank": bank, "tier": "working" }))
            .send()
            .await?;
        assert_eq!(resp.status(), reqwest::StatusCode::CREATED);
    }

    let rw_tok = mint_token(
        &client,
        &stack.human_url,
        &stack.admin_token,
        "agent:writer",
        "writer",
        vec![BankMount {
            bank: "work/traces".to_owned(),
            mode: MountMode::Rw,
        }],
        TrustTier::Trusted,
    )
    .await?;

    let write_resp = client
        .post(format!("{}/v2/remember", stack.human_url))
        .bearer_auth(&rw_tok.bearer_token)
        .json(&json!({
            "bank": "work/traces",
            "key": "trace/1",
            "value": "Worker pool runs 16 threads.",
            "kind": "observation",
            "source": "runs/run-1.log",
            "revision": "r1"
        }))
        .send()
        .await?;
    assert_eq!(write_resp.status(), reqwest::StatusCode::OK);

    let ro_tok = mint_token(
        &client,
        &stack.human_url,
        &stack.admin_token,
        "regularizer:ro",
        "reader",
        vec![BankMount {
            bank: "work/traces".to_owned(),
            mode: MountMode::Ro,
        }],
        TrustTier::Inferred,
    )
    .await?;

    // 1. Mounted ro bank exports cleanly on :8443.
    let ok_resp = client
        .get(format!("{}/v2/entries?bank=work/traces", stack.human_url))
        .bearer_auth(&ro_tok.bearer_token)
        .send()
        .await?;
    assert_eq!(ok_resp.status(), reqwest::StatusCode::OK);
    let body: serde_json::Value = ok_resp.json().await?;
    assert_eq!(body["entries"].as_array().map(Vec::len), Some(1));

    // 2. Unmounted bank is rejected 403.
    let denied_resp = client
        .get(format!("{}/v2/entries?bank=work/secret", stack.human_url))
        .bearer_auth(&ro_tok.bearer_token)
        .send()
        .await?;
    assert_eq!(denied_resp.status(), reqwest::StatusCode::FORBIDDEN);

    // 3. Sandbox listener (:8444) does not compile /v2/entries -> 404.
    let sandbox_resp = client
        .get(format!("{}/v2/entries?bank=work/traces", stack.sandbox_url))
        .bearer_auth(&ro_tok.bearer_token)
        .send()
        .await?;
    assert_eq!(sandbox_resp.status(), reqwest::StatusCode::NOT_FOUND);

    Ok(())
}

#[test]
fn gateway_config_should_fail_closed_when_non_loopback_lacks_tls() {
    let cfg = GatewayConfig {
        human_bind_addr: "0.0.0.0:8443".parse().unwrap(),
        sandbox_bind_addr: "0.0.0.0:8444".parse().unwrap(),
        database_url: "postgres://localhost/db".to_owned(),
        embed_url: "http://127.0.0.1:8081".to_owned(),
        embed_timeout_secs: 10,
        max_body_bytes: 262_144,
        spiffe_allowed_sans: Vec::new(),
        admin_bootstrap_token: None,
        tls_cert_file: None,
        tls_key_file: None,
        spiffe_ca_file: None,
        insecure_loopback: true,
        openbao_jwt: None,
    };
    assert!(cfg.validate().is_err());
}
