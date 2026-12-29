//! Block 1 positive and adversarial PostgreSQL 19 + `pgvector` integration tests.

use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use anyhow::Context;
use chrono::{Duration, Utc};
use memory_proto::{
    BankMount, BankTier, CallerIdentity, EntryKind, ForgetRequest, LinkRequest, MountMode,
    RecallMode, RecallRequest, RelType, RememberRequest, TrustTier,
};
use memory_store::config::{DEFAULT_EMBED_DIM, StoreConfig};
use memory_store::errors::MemoryStoreError;
use memory_store::tokens::MintTokenSpec;
use memory_store::{PgMemoryStore, build_or_tsquery};
use rstest::rstest;
use sqlx::postgres::PgPoolOptions;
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

        let listener = TcpListener::bind("127.0.0.1:0").context("failed to reserve free port")?;
        let port = listener.local_addr()?.port();
        drop(listener);

        let short_id = &Uuid::new_v4().simple().to_string()[..10];
        let data_dir = PathBuf::from(format!("/tmp/ampg-{short_id}"));
        std::fs::create_dir_all(&data_dir).context("failed to create pg temp dir")?;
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
            .context("failed to invoke initdb")?;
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
            .context("failed to invoke pg_ctl start")?;
        if !start_out.status.success() {
            let pg_log = std::fs::read_to_string(&log_file).unwrap_or_default();
            anyhow::bail!(
                "pg_ctl start failed: {}\n--- postgres.log ---\n{}",
                String::from_utf8_lossy(&start_out.stderr),
                pg_log
            );
        }

        let database_url = format!("postgres://postgres@127.0.0.1:{port}/postgres");
        Ok(Self {
            data_dir,
            pg_bin,
            database_url,
        })
    }

    async fn connect(&self) -> anyhow::Result<PgMemoryStore> {
        let pool = PgPoolOptions::new()
            .max_connections(8)
            .connect(&self.database_url)
            .await
            .context("failed to connect to ephemeral postgres")?;
        let store = PgMemoryStore::new(pool, StoreConfig::standard());
        store.migrate().await.context("failed to run migrations")?;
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

fn basis_vec(axis: usize) -> Vec<f32> {
    let mut v = vec![0.0_f32; DEFAULT_EMBED_DIM];
    v[axis % DEFAULT_EMBED_DIM] = 1.0;
    v
}

fn noisy_vec(seed: usize) -> Vec<f32> {
    // Spread distractors across a cone around basis_vec(0) with cosine similarity ~0.82-0.96
    // (strictly closer than target_vec's 0.707, while preserving HNSW graph connectivity).
    let mut v = vec![0.0_f32; DEFAULT_EMBED_DIM];
    let primary = 2 + (seed % (DEFAULT_EMBED_DIM - 2));
    let secondary = 2 + ((seed * 7 + 13) % (DEFAULT_EMBED_DIM - 2));
    let frac = ((seed % 100) as f32) / 100.0;
    v[0] = 0.85 + 0.10 * frac;
    v[1] = 0.25 * (1.0 - frac);
    v[primary] = 0.35;
    v[secondary] += 0.15;
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    for x in &mut v {
        *x /= norm;
    }
    v
}

fn target_vec() -> Vec<f32> {
    let mut v = vec![0.0_f32; DEFAULT_EMBED_DIM];
    v[0] = 0.707;
    v[1] = 0.707;
    v
}

fn writer_identity(bank: &str, trust_stamp: TrustTier) -> CallerIdentity {
    CallerIdentity {
        principal: "test:writer".into(),
        role: "writer".into(),
        trust_stamp,
        run_id: Some("run-1".into()),
        mounts: vec![BankMount {
            bank: bank.into(),
            mode: MountMode::Rw,
        }],
    }
}

#[test]
fn tsquery_builder_should_strip_stopwords_and_join_with_or() {
    assert_eq!(
        build_or_tsquery("How do secrets reach the apps cluster from OpenBao?"),
        Some("secrets | reach | apps | cluster | openbao".into())
    );
    assert_eq!(build_or_tsquery("!!!"), None);
}

#[tokio::test]
async fn store_should_verify_pgvector_capability_and_hybrid_rrf_recall() -> anyhow::Result<()> {
    let pg = EphemeralPostgres::start()?;
    let store = pg.connect().await?;

    // Capability checks Cimg / Crun
    let ext_ver: String =
        sqlx::query_scalar("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            .fetch_one(store.pool())
            .await?;
    anyhow::ensure!(
        !ext_ver.starts_with("0.7") && !ext_ver.starts_with("0.6"),
        "expected pgvector >= 0.8.0, got {ext_ver}"
    );

    store
        .ensure_bank("infra/repo-docs", BankTier::Authoritative, None)
        .await?;
    let writer = writer_identity("infra/repo-docs", TrustTier::Authoritative);

    store
        .remember(
            &writer,
            "trace-1",
            &RememberRequest {
                run_id: Some("run-1".into()),
                bank: "infra/repo-docs".into(),
                key: "kb:vault#unseal".into(),
                value: "Hub OpenBao seals via Cloudflare Worker transit key.".into(),
                kind: EntryKind::DocChunk,
                source: "docs/design/secrets-map.md#L10-L25".into(),
                revision: "rev-sha1".into(),
                metadata: None,
                valid_from: None,
                valid_to: None,
                superseded_by: None,
            },
            &basis_vec(0),
        )
        .await?;

    store
        .remember(
            &writer,
            "trace-2",
            &RememberRequest {
                run_id: Some("run-1".into()),
                bank: "infra/repo-docs".into(),
                key: "kb:netpol#kuberouter".into(),
                value: "kube-router enforces centralized NetworkPolicy on kauki-apps.".into(),
                kind: EntryKind::DocChunk,
                source: "docs/decisions/apps-netpol-kube-router.md#L1-L40".into(),
                revision: "rev-sha2".into(),
                metadata: None,
                valid_from: None,
                valid_to: None,
                superseded_by: None,
            },
            &basis_vec(1),
        )
        .await?;

    let recalled = store
        .recall(
            &writer,
            "trace-3",
            &RecallRequest {
                run_id: Some("run-1".into()),
                key: None,
                query: Some("Cloudflare Worker transit".into()),
                banks: Some(vec!["infra/repo-docs".into()]),
                kinds: None,
                min_trust: None,
                mode: RecallMode::Hybrid,
                expand_hops: 0,
                include_expired: false,
                include_superseded: false,
                limit: 5,
            },
            Some(&basis_vec(0)),
        )
        .await?;

    assert!(recalled.found);
    assert_eq!(recalled.entries[0].key, "kb:vault#unseal");
    assert_eq!(
        recalled.entries[0].source,
        "docs/design/secrets-map.md#L10-L25"
    );
    assert_eq!(recalled.entries[0].revision, "rev-sha1");
    assert_eq!(recalled.entries[0].trust_tier, TrustTier::Authoritative);
    assert!(recalled.entries[0].score > 0.0);

    let audit = store.inspect_run("run-1").await?;
    assert_eq!(audit.len(), 3);
    let metrics = store.metrics_run(Some("run-1")).await?;
    assert!(metrics.iter().any(|m| m.metric == "memory-recall-hit-rate"));
    assert!(metrics.iter().any(|m| m.metric == "memory-recall-cost"));
    Ok(())
}

#[tokio::test]
async fn store_should_expand_edges_bounded_and_forget_atomically() -> anyhow::Result<()> {
    let pg = EphemeralPostgres::start()?;
    let store = pg.connect().await?;
    store
        .ensure_bank("org/curated", BankTier::Curated, None)
        .await?;
    let writer = writer_identity("org/curated", TrustTier::Trusted);

    for (idx, (key, unique_tok)) in [
        ("a", "alphaone"),
        ("b", "betatwo"),
        ("c", "gammathree"),
        ("d", "deltafour"),
    ]
    .into_iter()
    .enumerate()
    {
        store
            .remember(
                &writer,
                "t-edge",
                &RememberRequest {
                    run_id: Some("run-edge".into()),
                    bank: "org/curated".into(),
                    key: key.into(),
                    value: format!("node {key} {unique_tok}"),
                    kind: EntryKind::Entity,
                    source: format!("docs/{key}.md"),
                    revision: "r1".into(),
                    metadata: None,
                    valid_from: None,
                    valid_to: None,
                    superseded_by: None,
                },
                &basis_vec(idx),
            )
            .await?;
    }

    for (from, to) in [("a", "b"), ("b", "c"), ("c", "d"), ("b", "a")] {
        store
            .link(
                &writer,
                "t-link",
                &LinkRequest {
                    run_id: Some("run-edge".into()),
                    bank: "org/curated".into(),
                    from_key: from.into(),
                    rel_type: RelType::References,
                    to_bank: "org/curated".into(),
                    to_key: to.into(),
                    source: "docs/graph.md".into(),
                    revision: "r1".into(),
                },
            )
            .await?;
    }

    let expanded = store
        .recall(
            &writer,
            "t-exp",
            &RecallRequest {
                run_id: Some("run-edge".into()),
                key: Some("a".into()),
                query: None,
                banks: Some(vec!["org/curated".into()]),
                kinds: None,
                min_trust: None,
                mode: RecallMode::Hybrid,
                expand_hops: 2,
                include_expired: false,
                include_superseded: false,
                limit: 5,
            },
            None,
        )
        .await?;
    let targets: Vec<&str> = expanded.entries[0]
        .links
        .iter()
        .map(|l| l.to_key.as_str())
        .collect();
    assert_eq!(targets, vec!["b", "c"]);

    // Atomic forget removes row from exact, lexical, semantic, and edges.
    let forgotten = store
        .forget(
            &writer,
            "t-forget",
            &ForgetRequest {
                run_id: Some("run-edge".into()),
                bank: "org/curated".into(),
                key: "a".into(),
            },
        )
        .await?;
    assert!(forgotten.forgotten);

    let after_exact = store
        .recall(
            &writer,
            "t-af1",
            &RecallRequest {
                run_id: Some("run-edge".into()),
                key: Some("a".into()),
                query: None,
                banks: Some(vec!["org/curated".into()]),
                kinds: None,
                min_trust: None,
                mode: RecallMode::Hybrid,
                expand_hops: 0,
                include_expired: false,
                include_superseded: false,
                limit: 5,
            },
            None,
        )
        .await?;
    assert!(!after_exact.found);

    let after_lex = store
        .recall(
            &writer,
            "t-af2",
            &RecallRequest {
                run_id: Some("run-edge".into()),
                key: None,
                query: Some("alphaone".into()),
                banks: Some(vec!["org/curated".into()]),
                kinds: None,
                min_trust: None,
                mode: RecallMode::Lexical,
                expand_hops: 0,
                include_expired: false,
                include_superseded: false,
                limit: 5,
            },
            None,
        )
        .await?;
    assert!(!after_lex.found);

    let after_sem = store
        .recall(
            &writer,
            "t-af3",
            &RecallRequest {
                run_id: Some("run-edge".into()),
                key: None,
                query: Some("node a".into()),
                banks: Some(vec!["org/curated".into()]),
                kinds: None,
                min_trust: None,
                mode: RecallMode::Semantic,
                expand_hops: 0,
                include_expired: false,
                include_superseded: false,
                limit: 5,
            },
            Some(&basis_vec(0)),
        )
        .await?;
    assert!(after_sem.entries.iter().all(|e| e.key != "a"));
    Ok(())
}

#[tokio::test]
async fn store_should_filter_expired_superseded_and_untrusted_entries_by_default()
-> anyhow::Result<()> {
    let pg = EphemeralPostgres::start()?;
    let store = pg.connect().await?;
    store
        .ensure_bank("run/1/scratch", BankTier::Quarantined, None)
        .await?;
    store
        .ensure_bank("org/curated", BankTier::Curated, None)
        .await?;

    let trusted_writer = writer_identity("org/curated", TrustTier::Trusted);
    let untrusted_writer = writer_identity("run/1/scratch", TrustTier::Untrusted);
    let now = Utc::now();

    store
        .remember(
            &trusted_writer,
            "t-exp",
            &RememberRequest {
                run_id: Some("r1".into()),
                bank: "org/curated".into(),
                key: "expired-key".into(),
                value: "old expired policy".into(),
                kind: EntryKind::Fact,
                source: "docs/old.md".into(),
                revision: "r1".into(),
                metadata: None,
                valid_from: Some(now - Duration::hours(2)),
                valid_to: Some(now - Duration::hours(1)),
                superseded_by: None,
            },
            &basis_vec(3),
        )
        .await?;

    store
        .remember(
            &trusted_writer,
            "t-sup",
            &RememberRequest {
                run_id: Some("r1".into()),
                bank: "org/curated".into(),
                key: "superseded-key".into(),
                value: "old superseded policy".into(),
                kind: EntryKind::Fact,
                source: "docs/old.md".into(),
                revision: "r1".into(),
                metadata: None,
                valid_from: None,
                valid_to: None,
                superseded_by: Some("new-key".into()),
            },
            &basis_vec(4),
        )
        .await?;

    store
        .remember(
            &untrusted_writer,
            "t-untr",
            &RememberRequest {
                run_id: Some("r1".into()),
                bank: "run/1/scratch".into(),
                key: "sandbox-note".into(),
                value: "untrusted sandbox observation".into(),
                kind: EntryKind::Observation,
                source: "sandbox/run-1".into(),
                revision: "t1".into(),
                metadata: None,
                valid_from: None,
                valid_to: None,
                superseded_by: None,
            },
            &basis_vec(5),
        )
        .await?;

    let multi_reader = CallerIdentity {
        principal: "agent:reader".into(),
        role: "reader".into(),
        trust_stamp: TrustTier::Trusted,
        run_id: Some("r-read".into()),
        mounts: vec![
            BankMount {
                bank: "org/curated".into(),
                mode: MountMode::Ro,
            },
            BankMount {
                bank: "run/1/scratch".into(),
                mode: MountMode::Ro,
            },
        ],
    };

    let default_recall = store
        .recall(
            &multi_reader,
            "t-def",
            &RecallRequest {
                run_id: Some("r-read".into()),
                key: None,
                query: Some("policy sandbox observation".into()),
                banks: None,
                kinds: None,
                min_trust: None,
                mode: RecallMode::Lexical,
                expand_hops: 0,
                include_expired: false,
                include_superseded: false,
                limit: 10,
            },
            None,
        )
        .await?;
    assert!(
        !default_recall.found,
        "expired, superseded, and untrusted rows must be hidden by default"
    );

    let opted_in = store
        .recall(
            &multi_reader,
            "t-opt",
            &RecallRequest {
                run_id: Some("r-read".into()),
                key: None,
                query: Some("sandbox observation".into()),
                banks: Some(vec!["run/1/scratch".into()]),
                kinds: None,
                min_trust: Some(TrustTier::Untrusted),
                mode: RecallMode::Lexical,
                expand_hops: 0,
                include_expired: false,
                include_superseded: false,
                limit: 5,
            },
            None,
        )
        .await?;
    assert!(opted_in.found);
    assert_eq!(opted_in.entries[0].trust_tier, TrustTier::Untrusted);
    Ok(())
}

#[rstest]
#[case("leaked token ghp_1234567890abcdef1234567890")]
#[case("anthropic key sk-ant-api03-abcdef1234567890xyz")]
#[case("-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBg")]
#[case("Authorization: Bearer super_secret_token_value")]
#[tokio::test]
async fn store_should_reject_secret_payloads_before_persistence(
    #[case] payload: &str,
) -> anyhow::Result<()> {
    let pg = EphemeralPostgres::start()?;
    let store = pg.connect().await?;
    store
        .ensure_bank("run/sec/scratch", BankTier::Quarantined, None)
        .await?;
    let writer = writer_identity("run/sec/scratch", TrustTier::Untrusted);

    let res = store
        .remember(
            &writer,
            "t-sec",
            &RememberRequest {
                run_id: Some("r-sec".into()),
                bank: "run/sec/scratch".into(),
                key: "k-sec".into(),
                value: payload.into(),
                kind: EntryKind::Observation,
                source: "run/sec".into(),
                revision: "r1".into(),
                metadata: None,
                valid_from: None,
                valid_to: None,
                superseded_by: None,
            },
            &basis_vec(0),
        )
        .await;

    assert!(matches!(res, Err(MemoryStoreError::SecretDetected { .. })));
    let err_msg = res.unwrap_err().to_string();
    assert!(!err_msg.contains(payload), "error must never echo secret");

    let count: i64 = sqlx::query_scalar("SELECT count(*) FROM entries")
        .fetch_one(store.pool())
        .await?;
    assert_eq!(count, 0, "rejected secret must not persist any row");
    Ok(())
}

#[tokio::test]
async fn store_should_prevent_hnsw_post_filter_starvation_across_banks() -> anyhow::Result<()> {
    let pg = EphemeralPostgres::start()?;
    let store = pg.connect().await?;
    store
        .ensure_bank("bank/noise", BankTier::Working, None)
        .await?;
    store
        .ensure_bank("bank/target", BankTier::Authoritative, None)
        .await?;

    let target_writer = writer_identity("bank/target", TrustTier::Authoritative);
    for idx in 0..2 {
        store
            .remember(
                &target_writer,
                "t-tgt",
                &RememberRequest {
                    run_id: Some("r-hnsw".into()),
                    bank: "bank/target".into(),
                    key: format!("needle-{idx}"),
                    value: format!("target needle {idx}"),
                    kind: EntryKind::DocChunk,
                    source: "docs/target.md".into(),
                    revision: "r1".into(),
                    metadata: None,
                    valid_from: None,
                    valid_to: None,
                    superseded_by: None,
                },
                &target_vec(),
            )
            .await?;
    }

    // Insert 2,000 distractor vectors in bank/noise closer to basis_vec(0) than target_vec().
    let mut tx = store.pool().begin().await?;
    for i in 0..2000_usize {
        let vec = pgvector::Vector::from(noisy_vec(i));
        sqlx::query(
            r#"
            INSERT INTO entries (
                bank_id, key, value, kind, source, revision,
                trust_tier, trust_rank, principal, run_id, embedding
            )
            VALUES ('bank/noise', $1, 'distractor', 'observation', 'noise', 'r1',
                    'trusted', 2, 'noise', 'r-noise', $2)
            "#,
        )
        .bind(format!("noise-{i}"))
        .bind(vec)
        .execute(&mut *tx)
        .await?;
    }
    tx.commit().await?;
    sqlx::query("ANALYZE entries").execute(store.pool()).await?;

    // Force the planner onto the HNSW index in this small-table test (mimicking production
    // multi-million-row tables where Seq Scan is never chosen) and verify the plan uses it.
    sqlx::query("ALTER ROLE postgres SET enable_seqscan = off")
        .execute(store.pool())
        .await?;
    sqlx::query("ALTER ROLE postgres SET enable_bitmapscan = off")
        .execute(store.pool())
        .await?;
    sqlx::query("ALTER ROLE postgres SET enable_sort = off")
        .execute(store.pool())
        .await?;
    let hnsw_store = pg.connect().await?;

    // Verify runtime GUC capability (Crun) and HNSW index selection.
    let mut check_tx = hnsw_store.pool().begin().await?;
    sqlx::query("SET LOCAL hnsw.iterative_scan = strict_order")
        .execute(&mut *check_tx)
        .await?;
    let iter_setting: String = sqlx::query_scalar("SHOW hnsw.iterative_scan")
        .fetch_one(&mut *check_tx)
        .await?;
    assert_eq!(iter_setting, "strict_order");
    let plan_lines: Vec<String> = sqlx::query_scalar(
        r#"
        EXPLAIN
        SELECT bank_id, key
        FROM entries
        WHERE bank_id = ANY($1)
          AND kind = ANY($2)
        ORDER BY embedding <=> $3 ASC
        LIMIT 8
        "#,
    )
    .bind(vec!["bank/noise".to_owned(), "bank/target".to_owned()])
    .bind(vec!["doc_chunk".to_owned()])
    .bind(pgvector::Vector::from(basis_vec(0)))
    .fetch_all(&mut *check_tx)
    .await?;
    let plan_text = plan_lines.join("\n");
    anyhow::ensure!(
        plan_text.contains("entries_embedding_hnsw_idx"),
        "expected HNSW index scan in query plan, got:\n{plan_text}"
    );
    check_tx.commit().await?;

    let multi_bank_reader = CallerIdentity {
        principal: "test:multi".into(),
        role: "reader".into(),
        trust_stamp: TrustTier::Trusted,
        run_id: Some("r-hnsw".into()),
        mounts: vec![
            BankMount {
                bank: "bank/noise".into(),
                mode: MountMode::Ro,
            },
            BankMount {
                bank: "bank/target".into(),
                mode: MountMode::Ro,
            },
        ],
    };

    // Query across both banks filtered by kind=DocChunk so Postgres uses the HNSW index
    // and post-filters past 2,000 closer Observation distractors.
    let multi_query = RecallRequest {
        run_id: Some("r-hnsw".into()),
        key: None,
        query: Some("target needle".into()),
        banks: Some(vec!["bank/noise".into(), "bank/target".into()]),
        kinds: Some(vec![EntryKind::DocChunk]),
        min_trust: None,
        mode: RecallMode::Semantic,
        expand_hops: 0,
        include_expired: false,
        include_superseded: false,
        limit: 2,
    };

    // Negative control: with iterative_scan disabled, HNSW post-filter starves.
    let control_store = PgMemoryStore::new(
        hnsw_store.pool().clone(),
        StoreConfig::standard().with_iterative_scan(false),
    );
    let starved = control_store
        .recall(
            &multi_bank_reader,
            "t-starve",
            &multi_query,
            Some(&basis_vec(0)),
        )
        .await?;
    assert!(
        starved.entries.len() < 2,
        "negative control should reproduce HNSW post-filter starvation when iterative_scan=off, got {} rows",
        starved.entries.len()
    );

    let res = hnsw_store
        .recall(
            &multi_bank_reader,
            "t-iter",
            &multi_query,
            Some(&basis_vec(0)),
        )
        .await?;
    assert_eq!(
        res.entries.len(),
        2,
        "hnsw.iterative_scan = strict_order must find both target rows behind 2,000 distractors"
    );

    // Single-bank recall also finds both target rows cleanly.
    let single_query = RecallRequest {
        run_id: Some("r-hnsw".into()),
        key: None,
        query: Some("target needle".into()),
        banks: Some(vec!["bank/target".into()]),
        kinds: None,
        min_trust: None,
        mode: RecallMode::Semantic,
        expand_hops: 0,
        include_expired: false,
        include_superseded: false,
        limit: 2,
    };
    let single_res = hnsw_store
        .recall(
            &target_writer,
            "t-iter-single",
            &single_query,
            Some(&basis_vec(0)),
        )
        .await?;
    assert_eq!(single_res.entries.len(), 2);
    Ok(())
}

#[tokio::test]
async fn store_should_mint_verify_revoke_and_sweep_scoped_tokens() -> anyhow::Result<()> {
    let pg = EphemeralPostgres::start()?;
    let store = pg.connect().await?;
    let minted = store
        .mint_token(&MintTokenSpec {
            principal: "sandy:run-77".into(),
            role: "worker".into(),
            mounts: vec![BankMount {
                bank: "infra/repo-docs".into(),
                mode: MountMode::Ro,
            }],
            trust_stamp: TrustTier::Untrusted,
            run_id: Some("run-77".into()),
            expires_at: Utc::now() + Duration::hours(1),
        })
        .await?;

    let verified = store.verify_token(&minted.bearer_token).await?;
    assert_eq!(verified.principal, "sandy:run-77");
    assert_eq!(verified.trust_stamp, TrustTier::Untrusted);

    // Revoking immediately rejects replay.
    assert!(store.revoke_token(minted.token_id).await?);
    let replay = store.verify_token(&minted.bearer_token).await;
    assert!(matches!(
        replay,
        Err(MemoryStoreError::Unauthenticated { .. })
    ));

    // Crash sweep revokes all tokens for a run_id.
    let orphan = store
        .mint_token(&MintTokenSpec {
            principal: "sandy:run-88".into(),
            role: "worker".into(),
            mounts: vec![BankMount {
                bank: "run/88/scratch".into(),
                mode: MountMode::Rw,
            }],
            trust_stamp: TrustTier::Untrusted,
            run_id: Some("run-88".into()),
            expires_at: Utc::now() + Duration::hours(1),
        })
        .await?;
    assert_eq!(store.sweep_run_tokens("run-88").await?, 1);
    assert!(matches!(
        store.verify_token(&orphan.bearer_token).await,
        Err(MemoryStoreError::Unauthenticated { .. })
    ));
    Ok(())
}

#[tokio::test]
async fn store_should_scrub_secrets_before_refusal_recall_link_and_forget() -> anyhow::Result<()> {
    let pg = EphemeralPostgres::start()?;
    let store = pg.connect().await?;
    store.ensure_bank("bank/a", BankTier::Working, None).await?;
    store.ensure_bank("bank/b", BankTier::Working, None).await?;

    let ro_only = CallerIdentity {
        principal: "test:ro".into(),
        role: "reader".into(),
        trust_stamp: TrustTier::Untrusted,
        run_id: Some("run-scrub".into()),
        mounts: vec![BankMount {
            bank: "bank/a".into(),
            mode: MountMode::Ro,
        }],
    };
    let secret_ghp = "ghp_1234567890abcdef1234567890";
    let secret_ant = "sk-ant-api03-abcdef1234567890xyz";

    // 1. Secret in key on an unmounted/ro bank must be rejected BEFORE refusal audit logging.
    let rem_err = store
        .remember(
            &ro_only,
            "t-scrub-1",
            &RememberRequest {
                run_id: Some("run-scrub".into()),
                bank: "bank/b".into(),
                key: format!("key-{secret_ghp}"),
                value: "benign value".into(),
                kind: EntryKind::Observation,
                source: "docs/s.md".into(),
                revision: "r1".into(),
                metadata: None,
                valid_from: None,
                valid_to: None,
                superseded_by: None,
            },
            &basis_vec(0),
        )
        .await;
    assert!(matches!(
        rem_err,
        Err(MemoryStoreError::SecretDetected { .. })
    ));

    // 2. Secret in recall query must be rejected before querying or auditing.
    let rec_err = store
        .recall(
            &ro_only,
            "t-scrub-2",
            &RecallRequest {
                run_id: Some("run-scrub".into()),
                key: None,
                query: Some(format!("find token {secret_ant}")),
                banks: Some(vec!["bank/a".into()]),
                kinds: None,
                min_trust: None,
                mode: RecallMode::Lexical,
                expand_hops: 0,
                include_expired: false,
                include_superseded: false,
                limit: 5,
            },
            None,
        )
        .await;
    assert!(matches!(
        rec_err,
        Err(MemoryStoreError::SecretDetected { .. })
    ));

    // 3. Secret in link source/key must be rejected before persistence or auditing.
    let writer = writer_identity("bank/a", TrustTier::Trusted);
    let link_err = store
        .link(
            &writer,
            "t-scrub-3",
            &LinkRequest {
                run_id: Some("run-scrub".into()),
                bank: "bank/a".into(),
                from_key: "k1".into(),
                rel_type: RelType::References,
                to_bank: "bank/a".into(),
                to_key: "k2".into(),
                source: "Authorization: Bearer super_secret_bearer_token".into(),
                revision: "r1".into(),
            },
        )
        .await;
    assert!(matches!(
        link_err,
        Err(MemoryStoreError::SecretDetected { .. })
    ));

    // 4. Secret in forget key on ro bank must be rejected before refusal logging.
    let fgt_err = store
        .forget(
            &ro_only,
            "t-scrub-4",
            &ForgetRequest {
                run_id: Some("run-scrub".into()),
                bank: "bank/a".into(),
                key: format!("del-{secret_ghp}"),
            },
        )
        .await;
    assert!(matches!(
        fgt_err,
        Err(MemoryStoreError::SecretDetected { .. })
    ));

    // Verify ZERO secret bytes entered audit_log.
    let audit = store.inspect_run("run-scrub").await?;
    let audit_json = serde_json::to_string(&audit)?;
    assert!(!audit_json.contains(secret_ghp));
    assert!(!audit_json.contains(secret_ant));
    assert!(!audit_json.contains("super_secret_bearer_token"));
    Ok(())
}

#[tokio::test]
async fn store_should_not_delete_other_bank_edges_on_forget_without_rw() -> anyhow::Result<()> {
    let pg = EphemeralPostgres::start()?;
    let store = pg.connect().await?;
    store.ensure_bank("bank/a", BankTier::Working, None).await?;
    store
        .ensure_bank("bank/b", BankTier::Authoritative, None)
        .await?;

    let writer_both = CallerIdentity {
        principal: "test:both".into(),
        role: "writer".into(),
        trust_stamp: TrustTier::Authoritative,
        run_id: Some("run-xedge".into()),
        mounts: vec![
            BankMount {
                bank: "bank/a".into(),
                mode: MountMode::Rw,
            },
            BankMount {
                bank: "bank/b".into(),
                mode: MountMode::Rw,
            },
        ],
    };

    for (bank, key) in [("bank/a", "note-a"), ("bank/b", "doc-b")] {
        store
            .remember(
                &writer_both,
                "t-xe",
                &RememberRequest {
                    run_id: Some("run-xedge".into()),
                    bank: bank.into(),
                    key: key.into(),
                    value: format!("content {key}"),
                    kind: EntryKind::DocChunk,
                    source: "docs/x.md".into(),
                    revision: "r1".into(),
                    metadata: None,
                    valid_from: None,
                    valid_to: None,
                    superseded_by: None,
                },
                &basis_vec(1),
            )
            .await?;
    }

    // Bank B owns a cross-bank edge B:doc-b -> A:note-a.
    store
        .link(
            &writer_both,
            "t-xe-link",
            &LinkRequest {
                run_id: Some("run-xedge".into()),
                bank: "bank/b".into(),
                from_key: "doc-b".into(),
                rel_type: RelType::References,
                to_bank: "bank/a".into(),
                to_key: "note-a".into(),
                source: "docs/x.md".into(),
                revision: "r1".into(),
            },
        )
        .await?;

    // Caller with rw ONLY on bank/a forgets A:note-a.
    let writer_a_only = writer_identity("bank/a", TrustTier::Untrusted);
    let fgt = store
        .forget(
            &writer_a_only,
            "t-xe-fgt",
            &ForgetRequest {
                run_id: Some("run-xedge".into()),
                bank: "bank/a".into(),
                key: "note-a".into(),
            },
        )
        .await?;
    assert!(fgt.forgotten);

    // INV-2: bank/b's edge row must not be deleted by a bank/a-only writer.
    let edge_count: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM edges WHERE bank_id = 'bank/b' AND from_key = 'doc-b'",
    )
    .fetch_one(store.pool())
    .await?;
    assert_eq!(edge_count, 1);

    // INV-4: recalling B:doc-b with expand_hops=1 must NOT surface the forgotten A:note-a target.
    let recalled = store
        .recall(
            &writer_both,
            "t-xe-rec",
            &RecallRequest {
                run_id: Some("run-xedge".into()),
                key: Some("doc-b".into()),
                query: None,
                banks: Some(vec!["bank/b".into()]),
                kinds: None,
                min_trust: None,
                mode: RecallMode::Lexical,
                expand_hops: 1,
                include_expired: false,
                include_superseded: false,
                limit: 5,
            },
            None,
        )
        .await?;
    assert!(recalled.entries[0].links.is_empty());
    Ok(())
}
