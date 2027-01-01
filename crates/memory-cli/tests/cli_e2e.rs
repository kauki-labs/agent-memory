//! End-to-end CLI tests verifying `org-memory --remote` against live `memory-gateway` + PostgreSQL 19.

use std::net::TcpListener as StdTcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::Context;
use memory_embed::config::{EmbedBackendKind, EmbedConfig};
use memory_embed::{EmbedAppState, build_router as build_embed_router};
use memory_gateway::config::GatewayConfig;
use memory_gateway::embed_client::EmbedClient;
use memory_gateway::{GatewayState, MintTokenResponse, build_human_router};
use memory_proto::{BankMount, MountMode, TrustTier};
use memory_store::PgMemoryStore;
use memory_store::config::StoreConfig;
use serde_json::{Value, json};
use sqlx::postgres::PgPoolOptions;
use tokio::io::AsyncWriteExt;
use tokio::net::TcpListener;
use tokio::process::Command as TokioCommand;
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
        let data_dir = PathBuf::from(format!("/tmp/amcli-{short_id}"));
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
        anyhow::ensure!(init.status.success(), "initdb failed");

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
        anyhow::ensure!(start.status.success(), "pg_ctl start failed");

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

async fn run_org_memory(
    args: &[&str],
    stdin_json: Option<&str>,
) -> anyhow::Result<(i32, String, String)> {
    let bin = env!("CARGO_BIN_EXE_org-memory");
    let mut child = TokioCommand::new(bin)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    if let Some(payload) = stdin_json
        && let Some(mut stdin) = child.stdin.take()
    {
        stdin.write_all(payload.as_bytes()).await?;
        stdin.shutdown().await?;
    }
    let output = child.wait_with_output().await?;
    Ok((
        output.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    ))
}

async fn mint_role_token(
    client: &reqwest::Client,
    url: &str,
    admin: &str,
    role: &str,
    mounts: Vec<BankMount>,
    dest: &Path,
) -> anyhow::Result<()> {
    let resp: MintTokenResponse = client
        .post(format!("{url}/v2/tokens"))
        .bearer_auth(admin)
        .json(&json!({
            "principal": format!("cli:{role}"),
            "role": role,
            "mounts": mounts,
            "trust_stamp": TrustTier::Trusted,
            "run_id": "cli-default",
            "ttl_secs": 3600
        }))
        .send()
        .await?
        .json()
        .await?;
    std::fs::write(dest, resp.bearer_token)?;
    Ok(())
}

#[tokio::test]
async fn org_memory_cli_should_satisfy_v1_subprocess_contract_and_fail_closed() -> anyhow::Result<()>
{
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
    let (_tx_e, rx_e) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = axum::serve(embed_listener, build_embed_router(embed_state))
            .with_graceful_shutdown(async {
                let _ = rx_e.await;
            })
            .await;
    });

    let admin_token = "cli-e2e-admin-token-32bytes-secret!".to_owned();
    let gw_listener = TcpListener::bind("127.0.0.1:0").await?;
    let gw_addr = gw_listener.local_addr()?;
    let gw_cfg = GatewayConfig {
        human_bind_addr: gw_addr,
        sandbox_bind_addr: "127.0.0.1:0".parse()?,
        database_url: pg.database_url.clone(),
        embed_url: format!("http://{embed_addr}"),
        embed_timeout_secs: 10,
        max_body_bytes: 262_144,
        spiffe_allowed_sans: Vec::new(),
        admin_bootstrap_token: Some(admin_token.clone()),
        tls_cert_file: None,
        tls_key_file: None,
        spiffe_ca_file: None,
        insecure_loopback: true,
        openbao_jwt: None,
    };
    let state = GatewayState::new(store, EmbedClient::new(&gw_cfg.embed_url, 10)?, gw_cfg);
    let (_tx_g, rx_g) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = axum::serve(gw_listener, build_human_router(state))
            .with_graceful_shutdown(async {
                let _ = rx_g.await;
            })
            .await;
    });

    let base_url = format!("http://{gw_addr}");
    let client = reqwest::Client::new();
    for bank in ["conf/repo-docs", "conf/working-context"] {
        client
            .post(format!("{base_url}/v2/banks"))
            .bearer_auth(&admin_token)
            .json(&json!({ "bank": bank, "tier": "working" }))
            .send()
            .await?;
    }

    let tok_dir = PathBuf::from(format!(
        "/tmp/amcli-tok-{}",
        &Uuid::new_v4().simple().to_string()[..8]
    ));
    std::fs::create_dir_all(&tok_dir)?;
    mint_role_token(
        &client,
        &base_url,
        &admin_token,
        "writer",
        vec![
            BankMount {
                bank: "conf/repo-docs".into(),
                mode: MountMode::Rw,
            },
            BankMount {
                bank: "conf/working-context".into(),
                mode: MountMode::Rw,
            },
        ],
        &tok_dir.join("writer.token"),
    )
    .await?;
    mint_role_token(
        &client,
        &base_url,
        &admin_token,
        "reader",
        vec![
            BankMount {
                bank: "conf/repo-docs".into(),
                mode: MountMode::Ro,
            },
            BankMount {
                bank: "conf/working-context".into(),
                mode: MountMode::Ro,
            },
        ],
        &tok_dir.join("reader.token"),
    )
    .await?;
    mint_role_token(
        &client,
        &base_url,
        &admin_token,
        "ungranted",
        Vec::new(),
        &tok_dir.join("ungranted.token"),
    )
    .await?;

    let tok_dir_str = tok_dir.to_str().context("utf8 path")?;

    // 1. Missing token file fails closed with exit code 2.
    let (code_missing, _, _) = run_org_memory(
        &[
            "--remote",
            &base_url,
            "--token-file",
            "/tmp/definitely-does-not-exist-token-file",
            "--bank",
            "conf/repo-docs",
            "call",
            "recall",
        ],
        Some(r#"{"query":"test"}"#),
    )
    .await?;
    assert_eq!(code_missing, 2);

    // 2. v1-compat remember + recall + inspect + metrics + access-denied exit code 3.
    let (code_rem, out_rem, err_rem) = run_org_memory(
        &[
            "--remote",
            &base_url,
            "--token-dir",
            tok_dir_str,
            "--bank",
            "conf",
            "--v1-compat",
            "call",
            "remember",
        ],
        Some(r#"{"role":"writer","run_id":"r-cli-1","key":"k1","value":"kms transit unseal","source":"docs/s.md","revision":"r1","scope":"repo-docs"}"#),
    )
    .await?;
    assert_eq!(code_rem, 0, "stderr: {err_rem}");
    let rem_val: Value = serde_json::from_str(&out_rem)?;
    assert_eq!(rem_val["scope"], "repo-docs");

    let (code_rec, out_rec, _) = run_org_memory(
        &[
            "--remote",
            &base_url,
            "--token-dir",
            tok_dir_str,
            "--bank",
            "conf",
            "--v1-compat",
            "call",
            "recall",
        ],
        Some(r#"{"role":"reader","run_id":"r-cli-1","query":"kms transit","scope":"repo-docs","limit":3}"#),
    )
    .await?;
    assert_eq!(code_rec, 0);
    let rec_val: Value = serde_json::from_str(&out_rec)?;
    assert_eq!(rec_val["found"], true);
    assert_eq!(rec_val["entries"][0]["key"], "k1");

    // 3. Reader writing fails with PortError exit code 3 ("access-denied").
    let (code_deny, out_deny, _) = run_org_memory(
        &[
            "--remote",
            &base_url,
            "--token-dir",
            tok_dir_str,
            "--bank",
            "conf",
            "--v1-compat",
            "call",
            "remember",
        ],
        Some(r#"{"role":"reader","run_id":"r-cli-1","key":"k2","value":"nope","source":"s","revision":"r1"}"#),
    )
    .await?;
    assert_eq!(code_deny, 3);
    let deny_val: Value = serde_json::from_str(&out_deny)?;
    assert_eq!(deny_val["error"], "access-denied");

    // 4. Inspect & metrics return v1-shaped JSON arrays.
    let (code_insp, out_insp, _) = run_org_memory(
        &[
            "--remote",
            &base_url,
            "--token-dir",
            tok_dir_str,
            "--bank",
            "conf",
            "--v1-compat",
            "inspect",
            "--run",
            "r-cli-1",
        ],
        None,
    )
    .await?;
    assert_eq!(code_insp, 0);
    let insp_val: Value = serde_json::from_str(&out_insp)?;
    assert!(
        insp_val
            .as_array()
            .context("audit array")?
            .iter()
            .any(|row| row["outcome"] == "refused" && row["error"] == "access-denied")
    );

    let (code_met, out_met, _) = run_org_memory(
        &[
            "--remote",
            &base_url,
            "--token-dir",
            tok_dir_str,
            "--bank",
            "conf",
            "--v1-compat",
            "metrics",
            "--run",
            "r-cli-1",
        ],
        None,
    )
    .await?;
    assert_eq!(code_met, 0);
    let met_val: Value = serde_json::from_str(&out_met)?;
    assert!(
        met_val
            .as_array()
            .context("metrics array")?
            .iter()
            .any(|row| row["metric"] == "memory-refusals")
    );

    let _ = std::fs::remove_dir_all(&tok_dir);
    Ok(())
}
