//! End-to-end CLI acceptance tests for CronJob subcommands (`mint-token` and `sync`).

use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use anyhow::Context;
use axum::routing::post;
use axum::{Json, Router};
use chrono::{Duration, Utc};
use memory_gateway::config::GatewayConfig;
use memory_gateway::embed_client::EmbedClient;
use memory_gateway::{GatewayState, build_human_router};
use memory_proto::{
    BankMount, BankTier, CallerIdentity, EntryKind, MountMode, RememberRequest, TrustTier,
};
use memory_store::PgMemoryStore;
use memory_store::config::{DEFAULT_EMBED_DIM, StoreConfig};
use rstest::rstest;
use serde_json::json;
use sqlx::postgres::PgPoolOptions;
use tokio::io::{AsyncBufReadExt, BufReader};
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

        let listener = TcpListener::bind("127.0.0.1:0").context("reserve free port")?;
        let port = listener.local_addr()?.port();
        drop(listener);

        let short_id = &Uuid::new_v4().simple().to_string()[..10];
        let data_dir = PathBuf::from(format!("/tmp/amcron-{short_id}"));
        std::fs::create_dir_all(&data_dir).context("create pg temp dir")?;
        let pgdata = data_dir.join("data");
        let log_file = data_dir.join("postgres.log");

        let init_status = Command::new(tool("initdb"))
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
            .output()
            .context("invoke initdb")?;
        anyhow::ensure!(
            init_status.status.success(),
            "initdb failed: {}",
            String::from_utf8_lossy(&init_status.stderr)
        );

        let opts = format!(
            "-F -p {port} -h 127.0.0.1 -k {} -c shared_buffers=16MB -c max_connections=20",
            data_dir.to_str().context("non-utf8 socket dir")?
        );
        let start_out = Command::new(tool("pg_ctl"))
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
            .output()
            .context("invoke pg_ctl start")?;
        anyhow::ensure!(
            start_out.status.success(),
            "pg_ctl start failed: {}",
            String::from_utf8_lossy(&start_out.stderr)
        );

        Ok(Self {
            data_dir,
            pg_bin,
            database_url: format!("postgres://postgres@127.0.0.1:{port}/postgres"),
        })
    }

    async fn connect(&self) -> anyhow::Result<PgMemoryStore> {
        let pool = PgPoolOptions::new()
            .max_connections(8)
            .connect(&self.database_url)
            .await
            .context("connect to ephemeral postgres")?;
        let store = PgMemoryStore::new(pool, StoreConfig::standard());
        store.migrate().await.context("run migrations")?;
        Ok(store)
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

fn deterministic_hash_embed(text: &str) -> Vec<f32> {
    let mut vec = vec![0.0_f32; DEFAULT_EMBED_DIM];
    for word in text.split_whitespace() {
        let mut h: usize = 5381;
        for b in word.to_ascii_lowercase().bytes() {
            h = h.wrapping_mul(33).wrapping_add(usize::from(b));
        }
        vec[h % DEFAULT_EMBED_DIM] += 1.0;
    }
    let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 0.0 {
        for v in &mut vec {
            *v /= norm;
        }
    } else {
        vec[0] = 1.0;
    }
    vec
}

async fn start_mock_embedder() -> anyhow::Result<(String, tokio::task::JoinHandle<()>)> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let router = Router::new().route(
        "/v1/embeddings",
        post(|Json(body): Json<serde_json::Value>| async move {
            let text = body["input"]
                .as_array()
                .and_then(|arr| arr.first())
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default();
            let embedding = deterministic_hash_embed(text);
            Json(json!({ "data": [{ "embedding": embedding }] }))
        }),
    );
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    Ok((format!("http://{addr}"), handle))
}

async fn start_test_gateway(
    pg: &EphemeralPostgres,
    store: &PgMemoryStore,
    embed_url: &str,
    admin_token: &str,
) -> anyhow::Result<(String, tokio::task::JoinHandle<()>)> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let gw_cfg = GatewayConfig {
        human_bind_addr: addr,
        sandbox_bind_addr: "127.0.0.1:0".parse()?,
        database_url: pg.database_url.clone(),
        embed_url: embed_url.to_owned(),
        embed_timeout_secs: 5,
        max_body_bytes: 262_144,
        spiffe_allowed_sans: Vec::new(),
        admin_bootstrap_token: Some(admin_token.to_owned()),
        tls_cert_file: None,
        tls_key_file: None,
        spiffe_ca_file: None,
        insecure_loopback: true,
        openbao_jwt: None,
    };
    let state = GatewayState::new(store.clone(), EmbedClient::new(embed_url, 5)?, gw_cfg);
    let router = build_human_router(state);
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    Ok((format!("http://{addr}"), handle))
}

#[tokio::test]
async fn cli_should_mint_scoped_inferred_token_and_sync_tier2_into_curated_end_to_end()
-> anyhow::Result<()> {
    let pg = EphemeralPostgres::start()?;
    let store = pg.connect().await?;
    store
        .ensure_bank("work/traces", BankTier::Working, Some(86_400))
        .await?;
    store
        .ensure_bank("org/curated", BankTier::Curated, None)
        .await?;

    // Seed two chronological Tier 2 traces where the second supersedes the first.
    let seeder = CallerIdentity {
        principal: "test:seeder".to_owned(),
        role: "agent".to_owned(),
        trust_stamp: TrustTier::Untrusted,
        run_id: Some("run-seed-1".to_owned()),
        mounts: vec![BankMount {
            bank: "work/traces".to_owned(),
            mode: MountMode::Rw,
        }],
    };
    let t0 = Utc::now() - Duration::minutes(10);
    let val_v1 = "KEY: service/api/timeout-v1\nAPI upstream timeout is configured to 15 seconds.";
    store
        .remember(
            &seeder,
            "seed-1",
            &RememberRequest {
                run_id: Some("run-seed-1".to_owned()),
                bank: "work/traces".to_owned(),
                key: "trace-timeout-v1".to_owned(),
                value: val_v1.to_owned(),
                kind: EntryKind::Observation,
                source: "runs/seed-1.log".to_owned(),
                revision: "r1".to_owned(),
                metadata: None,
                valid_from: Some(t0),
                valid_to: None,
                superseded_by: None,
            },
            &deterministic_hash_embed(val_v1),
        )
        .await?;

    let val_v2 = "KEY: service/api/timeout-v2\nSUPERSEDES: service/api/timeout-v1\nAPI upstream timeout was raised to 45 seconds.";
    store
        .remember(
            &seeder,
            "seed-2",
            &RememberRequest {
                run_id: Some("run-seed-2".to_owned()),
                bank: "work/traces".to_owned(),
                key: "trace-timeout-v2".to_owned(),
                value: val_v2.to_owned(),
                kind: EntryKind::Decision,
                source: "runs/seed-2.log".to_owned(),
                revision: "r2".to_owned(),
                metadata: None,
                valid_from: Some(t0 + Duration::minutes(5)),
                valid_to: None,
                superseded_by: None,
            },
            &deterministic_hash_embed(val_v2),
        )
        .await?;

    let admin_secret = format!("test-admin-bootstrap-{}", Uuid::new_v4().simple());
    let (embed_url, embed_srv) = start_mock_embedder().await?;
    let (gw_url, gw_srv) = start_test_gateway(&pg, &store, &embed_url, &admin_secret).await?;

    let admin_tok_path = pg.data_dir.join("admin.token");
    let scoped_tok_path = pg.data_dir.join("scoped.token");
    std::fs::write(&admin_tok_path, &admin_secret).context("write admin token")?;

    // Step 1: mint-token subcommand creates a 0600 scoped Inferred token without printing it.
    let bin = env!("CARGO_BIN_EXE_memory-regularizer");
    let mint_out = tokio::process::Command::new(bin)
        .args([
            "mint-token",
            "--gateway-url",
            &gw_url,
            "--admin-token-file",
            admin_tok_path.to_str().context("admin path")?,
            "--source-bank",
            "work/traces",
            "--curated-bank",
            "org/curated",
            "--ttl-secs",
            "1800",
            "--output-token",
            scoped_tok_path.to_str().context("scoped path")?,
        ])
        .output()
        .await
        .context("invoke memory-regularizer mint-token")?;

    let mint_stdout = String::from_utf8_lossy(&mint_out.stdout);
    let mint_stderr = String::from_utf8_lossy(&mint_out.stderr);
    anyhow::ensure!(
        mint_out.status.success(),
        "mint-token failed (status={:?}): stdout={mint_stdout} stderr={mint_stderr}",
        mint_out.status.code()
    );

    let minted_bearer = std::fs::read_to_string(&scoped_tok_path)
        .context("read minted scoped token")?
        .trim()
        .to_owned();
    anyhow::ensure!(!minted_bearer.is_empty(), "minted token must be non-empty");
    anyhow::ensure!(
        !mint_stdout.contains(&minted_bearer) && !mint_stderr.contains(&minted_bearer),
        "mint-token must never leak bearer token to stdout or stderr"
    );

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&scoped_tok_path)?.permissions().mode() & 0o777;
        assert_eq!(
            mode, 0o600,
            "minted token file must have 0600 permissions, got {mode:o}"
        );
    }

    let mint_json: serde_json::Value =
        serde_json::from_str(&mint_stdout).context("parse mint-token stdout JSON")?;
    assert_eq!(mint_json["source_bank"], "work/traces");
    assert_eq!(mint_json["curated_bank"], "org/curated");
    assert_eq!(mint_json["trust_stamp"], "inferred");
    assert!(mint_json["token_id"].as_str().is_some());

    let verified = store.verify_token(&minted_bearer).await?;
    assert_eq!(verified.trust_stamp, TrustTier::Inferred);
    assert!(verified.can_read("work/traces"));
    assert!(!verified.can_write("work/traces"));
    assert!(verified.can_write("org/curated"));

    // Step 2a: sync refuses silently truncated exports when source bank exceeds --max-entries.
    let truncated_out = tokio::process::Command::new(bin)
        .args([
            "sync",
            "--gateway-url",
            &gw_url,
            "--token-file",
            scoped_tok_path.to_str().context("scoped path")?,
            "--source-bank",
            "work/traces",
            "--curated-bank",
            "org/curated",
            "--max-entries",
            "1",
            "--deterministic",
        ])
        .output()
        .await
        .context("invoke memory-regularizer sync truncation check")?;
    let trunc_stderr = String::from_utf8_lossy(&truncated_out.stderr);
    anyhow::ensure!(
        !truncated_out.status.success() && trunc_stderr.contains("--max-entries"),
        "sync must fail loudly on truncated export, got status={:?} stderr={trunc_stderr}",
        truncated_out.status.code()
    );

    // Step 2b: sync subcommand uses ONLY the minted scoped token (no admin token) to export + regularize.
    let sync_out = tokio::process::Command::new(bin)
        .args([
            "sync",
            "--gateway-url",
            &gw_url,
            "--token-file",
            scoped_tok_path.to_str().context("scoped path")?,
            "--source-bank",
            "work/traces",
            "--curated-bank",
            "org/curated",
            "--deterministic",
        ])
        .output()
        .await
        .context("invoke memory-regularizer sync")?;

    let sync_stdout = String::from_utf8_lossy(&sync_out.stdout);
    let sync_stderr = String::from_utf8_lossy(&sync_out.stderr);
    anyhow::ensure!(
        sync_out.status.success(),
        "sync failed (status={:?}): stdout={sync_stdout} stderr={sync_stderr}",
        sync_out.status.code()
    );

    let report: serde_json::Value =
        serde_json::from_str(&sync_stdout).context("parse sync report JSON")?;
    assert_eq!(report["input_entries"], 2);
    assert_eq!(report["entries_written"], 2);
    assert_eq!(report["entries_superseded"], 1);

    // Step 2c: dry-run preloads existing curated entries so versioned supersession is previewed without mutating org/curated.
    let val_v3 =
        "KEY: service/api/timeout/v3\nAPI upstream timeout was tuned to 60 seconds in preview.";
    let seed_v2_curated = CallerIdentity {
        principal: "test:curated-seeder".to_owned(),
        role: "regularizer".to_owned(),
        trust_stamp: TrustTier::Inferred,
        run_id: Some("seed-curated-v2".to_owned()),
        mounts: vec![BankMount {
            bank: "org/curated".to_owned(),
            mode: MountMode::Rw,
        }],
    };
    store
        .remember(
            &seed_v2_curated,
            "seed-curated-v2",
            &RememberRequest {
                run_id: Some("seed-curated-v2".to_owned()),
                bank: "org/curated".to_owned(),
                key: "service/api/timeout/v2".to_owned(),
                value: "API upstream timeout is 45 seconds.".to_owned(),
                kind: EntryKind::Decision,
                source: "runs/seed-2.log".to_owned(),
                revision: "r2".to_owned(),
                metadata: None,
                valid_from: None,
                valid_to: None,
                superseded_by: None,
            },
            &deterministic_hash_embed("API upstream timeout is 45 seconds."),
        )
        .await?;
    store
        .remember(
            &seeder,
            "seed-3",
            &RememberRequest {
                run_id: Some("run-seed-3".to_owned()),
                bank: "work/traces".to_owned(),
                key: "trace-timeout-v3".to_owned(),
                value: val_v3.to_owned(),
                kind: EntryKind::Decision,
                source: "runs/seed-3.log".to_owned(),
                revision: "r3".to_owned(),
                metadata: None,
                valid_from: Some(t0 + Duration::minutes(9)),
                valid_to: None,
                superseded_by: None,
            },
            &deterministic_hash_embed(val_v3),
        )
        .await?;
    let dry_out = tokio::process::Command::new(bin)
        .args([
            "sync",
            "--gateway-url",
            &gw_url,
            "--token-file",
            scoped_tok_path.to_str().context("scoped path")?,
            "--source-bank",
            "work/traces",
            "--curated-bank",
            "org/curated",
            "--deterministic",
            "--dry-run",
        ])
        .output()
        .await
        .context("invoke memory-regularizer sync --dry-run")?;
    anyhow::ensure!(
        dry_out.status.success(),
        "dry-run sync failed: {}",
        String::from_utf8_lossy(&dry_out.stderr)
    );
    let dry_report: serde_json::Value = serde_json::from_slice(&dry_out.stdout)?;
    assert!(
        dry_report["entries_superseded"].as_u64().unwrap_or(0) >= 2,
        "dry-run must preview supersession against pre-existing curated service/api/timeout/v2: {dry_report}"
    );

    let reader = CallerIdentity {
        principal: "test:reader".to_owned(),
        role: "reader".to_owned(),
        trust_stamp: TrustTier::Trusted,
        run_id: Some("verify".to_owned()),
        mounts: vec![BankMount {
            bank: "org/curated".to_owned(),
            mode: MountMode::Ro,
        }],
    };
    let active = store
        .list_bank_entries(&reader, "verify-active", "org/curated", false, 50, 0)
        .await?;
    assert!(
        active.iter().all(|e| e.key != "service/api/timeout/v3"),
        "dry-run must not mutate org/curated"
    );
    assert!(
        active
            .iter()
            .any(|e| e.key == "service/api/timeout-v2" && e.trust_tier == TrustTier::Inferred)
    );

    let all = store
        .list_bank_entries(&reader, "verify-all", "org/curated", true, 50, 0)
        .await?;
    let old = all
        .iter()
        .find(|e| e.key == "service/api/timeout-v1")
        .context("old superseded entry missing")?;
    assert_eq!(old.superseded_by.as_deref(), Some("service/api/timeout-v2"));

    gw_srv.abort();
    embed_srv.abort();
    Ok(())
}

#[tokio::test]
async fn sync_should_succeed_on_empty_bank_and_fail_fast_when_llm_token_file_is_missing()
-> anyhow::Result<()> {
    let pg = EphemeralPostgres::start()?;
    let store = pg.connect().await?;
    store
        .ensure_bank("work/traces", BankTier::Working, Some(86_400))
        .await?;
    store
        .ensure_bank("org/curated", BankTier::Curated, None)
        .await?;

    let admin_secret = format!("test-admin-bootstrap-{}", Uuid::new_v4().simple());
    let (embed_url, embed_srv) = start_mock_embedder().await?;
    let (gw_url, gw_srv) = start_test_gateway(&pg, &store, &embed_url, &admin_secret).await?;

    let admin_tok_path = pg.data_dir.join("admin.token");
    let scoped_tok_path = pg.data_dir.join("scoped.token");
    std::fs::write(&admin_tok_path, &admin_secret)?;

    let bin = env!("CARGO_BIN_EXE_memory-regularizer");
    let mint_out = tokio::process::Command::new(bin)
        .args([
            "mint-token",
            "--gateway-url",
            &gw_url,
            "--admin-token-file",
            admin_tok_path.to_str().context("admin path")?,
            "--source-bank",
            "work/traces",
            "--curated-bank",
            "org/curated",
            "--output-token",
            scoped_tok_path.to_str().context("scoped path")?,
        ])
        .output()
        .await?;
    anyhow::ensure!(
        mint_out.status.success(),
        "mint-token failed: {}",
        String::from_utf8_lossy(&mint_out.stderr)
    );

    // 1. Empty bank with deterministic mode exits 0 cleanly.
    let empty_out = tokio::process::Command::new(bin)
        .args([
            "sync",
            "--gateway-url",
            &gw_url,
            "--token-file",
            scoped_tok_path.to_str().context("scoped path")?,
            "--source-bank",
            "work/traces",
            "--curated-bank",
            "org/curated",
            "--deterministic",
        ])
        .output()
        .await?;
    anyhow::ensure!(
        empty_out.status.success(),
        "empty sync must exit 0: {}",
        String::from_utf8_lossy(&empty_out.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&empty_out.stdout)?;
    assert_eq!(report["input_entries"], 0);
    assert_eq!(report["entries_written"], 0);

    // 2. Missing LLM token file fails fast BEFORE returning success on an empty bank.
    let missing_llm_tok = pg.data_dir.join("does-not-exist.token");
    let bad_out = tokio::process::Command::new(bin)
        .args([
            "sync",
            "--gateway-url",
            &gw_url,
            "--token-file",
            scoped_tok_path.to_str().context("scoped path")?,
            "--source-bank",
            "work/traces",
            "--curated-bank",
            "org/curated",
            "--llm-url",
            "https://llm.example.internal",
            "--llm-token-file",
            missing_llm_tok.to_str().context("missing path")?,
        ])
        .output()
        .await?;
    anyhow::ensure!(
        !bad_out.status.success(),
        "sync must fail fast when --llm-token-file is missing, even on an empty bank"
    );

    gw_srv.abort();
    embed_srv.abort();
    Ok(())
}

#[rstest]
#[case(
    "http://127.0.0.1:8443",
    "work/traces",
    "org/curated",
    "3601",
    "ttl_secs must be in"
)]
#[case(
    "http://127.0.0.1:8443",
    "work/traces",
    "org/curated",
    "30",
    "ttl_secs must be in"
)]
#[case(
    "http://127.0.0.1:8443",
    "work/traces",
    "work/traces",
    "1800",
    "source_bank and curated_bank must be distinct"
)]
#[case(
    "http://memory.example.internal:8443",
    "work/traces",
    "org/curated",
    "1800",
    "must use https://"
)]
fn mint_token_should_reject_invalid_ttl_identical_banks_and_non_loopback_http(
    #[case] gateway_url: &str,
    #[case] source_bank: &str,
    #[case] curated_bank: &str,
    #[case] ttl_secs: &str,
    #[case] expected_diagnostic: &str,
) -> anyhow::Result<()> {
    let dir = PathBuf::from(format!("/tmp/amcron-neg-{}", Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir)?;
    let admin_tok = dir.join("admin.token");
    let out_tok = dir.join("scoped.token");
    std::fs::write(&admin_tok, "dummy-admin-token")?;

    let bin = env!("CARGO_BIN_EXE_memory-regularizer");
    let out = Command::new(bin)
        .args([
            "mint-token",
            "--gateway-url",
            gateway_url,
            "--admin-token-file",
            admin_tok.to_str().context("admin path")?,
            "--source-bank",
            source_bank,
            "--curated-bank",
            curated_bank,
            "--ttl-secs",
            ttl_secs,
            "--output-token",
            out_tok.to_str().context("out path")?,
        ])
        .output()
        .context("invoke mint-token negative case")?;

    let failed = !out.status.success();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    let created = out_tok.exists();
    let _ = std::fs::remove_dir_all(&dir);

    anyhow::ensure!(
        failed,
        "mint-token should have rejected ({gateway_url}, {source_bank}, {curated_bank}, {ttl_secs})"
    );
    anyhow::ensure!(
        stderr.contains(expected_diagnostic),
        "expected validation diagnostic '{expected_diagnostic}' in stderr, got: {stderr}"
    );
    anyhow::ensure!(
        !created,
        "mint-token must not create output token file on validation error"
    );
    Ok(())
}

#[tokio::test]
async fn mint_token_should_retry_transient_connect_refused_until_gateway_accepts()
-> anyhow::Result<()> {
    // Reserve a free loopback port and drop it so initial connect attempts hit ECONNREFUSED,
    // mimicking a CNI/NetworkPolicy controller finishing peer ipset sync after pod startup.
    let reserved = TcpListener::bind("127.0.0.1:0").context("reserve port")?;
    let addr = reserved.local_addr()?;
    drop(reserved);

    let dir = PathBuf::from(format!("/tmp/amcron-retry-{}", Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir)?;
    let admin_tok = dir.join("admin.token");
    let out_tok = dir.join("scoped.token");
    std::fs::write(&admin_tok, "test-admin-secret")?;

    let bin = env!("CARGO_BIN_EXE_memory-regularizer");
    let mut child = tokio::process::Command::new(bin)
        .args([
            "mint-token",
            "--gateway-url",
            &format!("http://{addr}"),
            "--admin-token-file",
            admin_tok.to_str().context("admin path")?,
            "--source-bank",
            "work/traces",
            "--curated-bank",
            "org/curated",
            "--output-token",
            out_tok.to_str().context("out path")?,
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("spawn mint-token retry test")?;

    // Wait for the child to actually log its first connect-retry warning before binding the gateway,
    // guaranteeing a no-retry implementation cannot pass via startup timing.
    let stderr = child.stderr.take().context("capture child stderr")?;
    let mut lines = BufReader::new(stderr).lines();
    let mut stderr_log = String::new();
    let saw_retry = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while let Ok(Some(line)) = lines.next_line().await {
            stderr_log.push_str(&line);
            stderr_log.push('\n');
            if line.contains("transient gateway connect failure while minting token; retrying") {
                return true;
            }
        }
        false
    })
    .await
    .unwrap_or(false);

    let token_id = Uuid::new_v4();
    let expected_bearer = format!("scoped-retry-token-{}", Uuid::new_v4().simple());
    let bearer_for_srv = expected_bearer.clone();
    let delayed_srv = if saw_retry {
        let listener = tokio::net::TcpListener::bind(addr)
            .await
            .context("bind delayed mock gateway")?;
        let router = Router::new().route(
            "/v2/tokens",
            post(move || {
                let bearer = bearer_for_srv.clone();
                async move {
                    Json(json!({
                        "token_id": token_id,
                        "bearer_token": bearer,
                        "expires_at": Utc::now() + Duration::minutes(30),
                    }))
                }
            }),
        );
        Some(tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        }))
    } else {
        None
    };

    let status = child.wait().await.context("wait for mint-token")?;
    while let Ok(Some(line)) = lines.next_line().await {
        stderr_log.push_str(&line);
        stderr_log.push('\n');
    }
    if let Some(srv) = delayed_srv {
        srv.abort();
    }
    let saved = std::fs::read_to_string(&out_tok).unwrap_or_default();
    let _ = std::fs::remove_dir_all(&dir);

    anyhow::ensure!(
        saw_retry,
        "mint-token never logged a connect-retry warning before exiting: {stderr_log}"
    );
    anyhow::ensure!(
        status.success(),
        "mint-token must retry transient ECONNREFUSED and succeed, got stderr={stderr_log}"
    );
    assert_eq!(saved.trim(), expected_bearer);
    Ok(())
}
