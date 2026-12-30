//! PostgreSQL 19 + `pgvector` ACID storage engine for Memory Seam v2.

pub mod config;
pub mod errors;
pub mod scrubber;
pub mod tokens;

use std::collections::{BTreeMap, HashMap, HashSet};

use chrono::{DateTime, Utc};
use memory_proto::config::DATA_BOUNDARY_BANNER;
use memory_proto::{
    BankMount, BankTier, CallerIdentity, EntryKind, EntryLink, ForgetRequest, ForgetResponse,
    LinkRequest, LinkResponse, ListBanksResponse, MountMode, MountedBankInfo, RecallMode,
    RecallRequest, RecallResponse, RecalledEntry, RelType, RememberRequest, RememberResponse,
    TrustTier, validate_bank_id,
};
use pgvector::Vector;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sqlx::{PgPool, Row};
use uuid::Uuid;

use crate::config::StoreConfig;
use crate::errors::MemoryStoreError;
use crate::scrubber::reject_secrets;
use crate::tokens::{MintTokenSpec, MintedToken, generate_bearer_token, hash_bearer_token};

const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for", "from", "how", "i", "in",
    "is", "it", "of", "on", "or", "that", "the", "this", "to", "what", "when", "where", "which",
    "who", "why", "with",
];

/// Single audit record returned by `inspect_run`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditRecord {
    /// Timestamp when the operation executed.
    pub ts: DateTime<Utc>,
    /// Distributed trace identifier propagated from the gateway.
    pub trace_id: String,
    /// Operation name (`list-banks`, `recall`, `remember`, `forget`, `link`).
    pub op: String,
    /// Authenticated principal name.
    pub principal: String,
    /// Role bound to the caller token.
    pub role: String,
    /// Run identifier for audit grouping.
    pub run_id: String,
    /// Optional target bank identifier.
    pub bank_id: Option<String>,
    /// Outcome (`ok` or `refused`).
    pub outcome: String,
    /// Optional declared port error code on refusal.
    pub error_code: Option<String>,
    /// Optional entry key touched.
    pub entry_key: Option<String>,
    /// Optional query text submitted.
    pub query_text: Option<String>,
    /// Provenance sources touched or returned.
    pub sources: Vec<String>,
}

/// Single metric observation row returned by `metrics_run`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricRecord {
    /// Timestamp when the metric was recorded.
    pub ts: DateTime<Utc>,
    /// Catalog metric name from `metrics.memory.json`.
    pub metric: String,
    /// Numeric observation value.
    pub value: f64,
    /// Operation name that emitted the metric.
    pub op: String,
    /// Caller role.
    pub role: String,
    /// Run identifier.
    pub run_id: String,
    /// Optional bank identifier.
    pub bank_id: Option<String>,
}

/// Snapshot row returned by `list_bank_entries` for offline Tier 2 -> Tier 3 regularization.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedEntry {
    /// Bank identifier.
    pub bank: String,
    /// Entry key within `bank`.
    pub key: String,
    /// Entry content body.
    pub value: String,
    /// Typed entry classification.
    pub kind: EntryKind,
    /// Provenance source pointer.
    pub source: String,
    /// Source content revision.
    pub revision: String,
    /// Server-stamped trust tier.
    pub trust_tier: TrustTier,
    /// Originating run identifier.
    pub run_id: String,
    /// Entry creation timestamp.
    pub created_at: DateTime<Utc>,
    /// Optional superseding entry key within the same bank.
    #[serde(default)]
    pub superseded_by: Option<String>,
}

/// Outcome of an atomic upsert-and-supersede transaction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpsertSupersedeResponse {
    /// Target bank identifier.
    pub bank: String,
    /// Upserted entry key.
    pub key: String,
    /// Provenance source pointer.
    pub source: String,
    /// Source content revision.
    pub revision: String,
    /// Server-stamped trust tier applied to the entry.
    pub trust_tier: TrustTier,
    /// True when the requested prior key existed and was linked + marked `superseded_by`.
    pub superseded: bool,
    /// True when the written entry is active (`superseded_by IS NULL`) after the transaction commits.
    #[serde(default = "default_active_true")]
    pub active: bool,
}

const fn default_active_true() -> bool {
    true
}

/// PostgreSQL + `pgvector` implementation of the Memory Seam v2 storage backend.
#[derive(Debug, Clone)]
pub struct PgMemoryStore {
    pool: PgPool,
    config: StoreConfig,
}

impl PgMemoryStore {
    /// Construct a store over an existing `PgPool` and explicit `StoreConfig`.
    #[must_use]
    pub fn new(pool: PgPool, config: StoreConfig) -> Self {
        Self { pool, config }
    }

    /// Borrow the underlying PostgreSQL pool.
    #[must_use]
    pub fn pool(&self) -> &PgPool {
        &self.pool
    }

    /// Borrow the store configuration.
    #[must_use]
    pub fn config(&self) -> &StoreConfig {
        &self.config
    }

    /// Run embedded SQL schema migrations (`migrations/0001_initial.sql`).
    pub async fn migrate(&self) -> Result<(), MemoryStoreError> {
        sqlx::migrate!("../../migrations").run(&self.pool).await?;
        Ok(())
    }

    /// Create or ensure a memory bank with its lifecycle tier and embedding dimension.
    pub async fn ensure_bank(
        &self,
        bank_id: &str,
        tier: BankTier,
        default_ttl_sec: Option<i32>,
    ) -> Result<(), MemoryStoreError> {
        validate_bank_id(bank_id)?;
        let tier_str = bank_tier_str(tier);
        let embed_dim = i32::try_from(self.config.embed_dim).unwrap_or(384);
        sqlx::query(
            r#"
            INSERT INTO banks (bank_id, tier, default_ttl_sec, embed_model, embed_dim)
            VALUES ($1, $2, $3, $4, $5)
            ON CONFLICT (bank_id) DO NOTHING
            "#,
        )
        .bind(bank_id)
        .bind(tier_str)
        .bind(default_ttl_sec)
        .bind(&self.config.embed_model)
        .bind(embed_dim)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    /// Mint a revocable opaque bearer token stored only as its SHA-256 hash.
    pub async fn mint_token(&self, spec: &MintTokenSpec) -> Result<MintedToken, MemoryStoreError> {
        for mount in &spec.mounts {
            validate_bank_id(&mount.bank)?;
        }
        let token_id = Uuid::new_v4();
        let bearer_token = generate_bearer_token()?;
        let token_hash = hash_bearer_token(&bearer_token);
        let mounts_json = serde_json::to_value(&spec.mounts)?;
        sqlx::query(
            r#"
            INSERT INTO tokens (
                token_id, token_hash, principal, role, mounts, trust_stamp, run_id, expires_at
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
            "#,
        )
        .bind(token_id)
        .bind(token_hash)
        .bind(&spec.principal)
        .bind(&spec.role)
        .bind(mounts_json)
        .bind(spec.trust_stamp.as_str())
        .bind(&spec.run_id)
        .bind(spec.expires_at)
        .execute(&self.pool)
        .await?;

        Ok(MintedToken {
            token_id,
            bearer_token,
            expires_at: spec.expires_at,
        })
    }

    /// Verify a bearer token against `tokens` enforcing expiry and revocation in SQL.
    pub async fn verify_token(
        &self,
        bearer_token: &str,
    ) -> Result<CallerIdentity, MemoryStoreError> {
        let token_hash = hash_bearer_token(bearer_token);
        let row = sqlx::query(
            r#"
            SELECT principal, role, mounts, trust_stamp, run_id
            FROM tokens
            WHERE token_hash = $1
              AND revoked_at IS NULL
              AND expires_at > now()
            "#,
        )
        .bind(token_hash)
        .fetch_optional(&self.pool)
        .await?;

        let Some(row) = row else {
            return Err(MemoryStoreError::Unauthenticated {
                reason: "invalid, expired, or revoked bearer token",
            });
        };

        let mounts_val: Value = row.try_get("mounts")?;
        let mounts: Vec<BankMount> = serde_json::from_value(mounts_val)?;
        let trust_raw: String = row.try_get("trust_stamp")?;
        let trust_stamp = parse_trust_tier(&trust_raw)?;

        Ok(CallerIdentity {
            principal: row.try_get("principal")?,
            role: row.try_get("role")?,
            trust_stamp,
            run_id: row.try_get("run_id")?,
            mounts,
        })
    }

    /// Revoke a single token by its `token_id`. Returns true when an active token was revoked.
    pub async fn revoke_token(&self, token_id: Uuid) -> Result<bool, MemoryStoreError> {
        let res = sqlx::query(
            r#"
            UPDATE tokens
            SET revoked_at = now()
            WHERE token_id = $1 AND revoked_at IS NULL
            "#,
        )
        .bind(token_id)
        .execute(&self.pool)
        .await?;
        Ok(res.rows_affected() > 0)
    }

    /// Revoke every active token bound to `run_id` (used on executor crash sweeps).
    pub async fn sweep_run_tokens(&self, run_id: &str) -> Result<u64, MemoryStoreError> {
        let res = sqlx::query(
            r#"
            UPDATE tokens
            SET revoked_at = now()
            WHERE run_id = $1 AND revoked_at IS NULL
            "#,
        )
        .bind(run_id)
        .execute(&self.pool)
        .await?;
        Ok(res.rows_affected())
    }

    /// Return only the banks mounted on `caller`'s verified identity.
    pub async fn list_banks(
        &self,
        caller: &CallerIdentity,
        trace_id: &str,
    ) -> Result<ListBanksResponse, MemoryStoreError> {
        let bank_ids = caller.readable_banks();
        let rows = sqlx::query(
            r#"
            SELECT bank_id, tier
            FROM banks
            WHERE bank_id = ANY($1)
            ORDER BY bank_id ASC
            "#,
        )
        .bind(&bank_ids)
        .fetch_all(&self.pool)
        .await?;

        let mut tiers: HashMap<String, BankTier> = HashMap::with_capacity(rows.len());
        for row in rows {
            let bank_id: String = row.try_get("bank_id")?;
            let tier_raw: String = row.try_get("tier")?;
            tiers.insert(bank_id, parse_bank_tier(&tier_raw)?);
        }

        let banks = caller
            .mounts
            .iter()
            .filter_map(|mount| {
                tiers.get(&mount.bank).map(|tier| MountedBankInfo {
                    bank: mount.bank.clone(),
                    mode: mount.mode,
                    tier: *tier,
                })
            })
            .collect();

        let run_id = caller.run_id.as_deref().unwrap_or("default");
        self.record_audit(
            trace_id,
            "list-banks",
            caller,
            run_id,
            None,
            "ok",
            None,
            None,
            None,
            &[],
        )
        .await?;
        self.record_metric("memory-ops", 1.0, "list-banks", &caller.role, run_id, None)
            .await?;

        Ok(ListBanksResponse {
            principal: caller.principal.clone(),
            role: caller.role.clone(),
            trust_stamp: caller.trust_stamp,
            banks,
        })
    }

    /// Store or update one entry atomically with server-stamped `trust_tier` and secret scrubbing.
    pub async fn remember(
        &self,
        caller: &CallerIdentity,
        trace_id: &str,
        req: &RememberRequest,
        embedding: &[f32],
    ) -> Result<RememberResponse, MemoryStoreError> {
        req.validate(&self.config.limits)?;
        // Scrub secrets before permission checks and audit logging (INV-8).
        reject_secrets(&req.key)?;
        reject_secrets(&req.value)?;
        reject_secrets(&req.source)?;
        reject_secrets(&req.revision)?;
        if let Some(meta) = &req.metadata {
            reject_secrets(&meta.to_string())?;
        }

        let run_id = req
            .run_id
            .as_deref()
            .or(caller.run_id.as_deref())
            .unwrap_or("default");

        if !caller.can_write(&req.bank) {
            self.record_refusal(
                trace_id,
                "remember",
                caller,
                run_id,
                Some(&req.bank),
                Some(&req.key),
                None,
            )
            .await?;
            return Err(MemoryStoreError::AccessDenied {
                bank: req.bank.clone(),
                op: "remember",
            });
        }

        if embedding.len() != self.config.embed_dim {
            return Err(MemoryStoreError::EmbeddingDimensionMismatch {
                expected: self.config.embed_dim,
                actual: embedding.len(),
            });
        }

        let bank_row = sqlx::query("SELECT default_ttl_sec FROM banks WHERE bank_id = $1")
            .bind(&req.bank)
            .fetch_optional(&self.pool)
            .await?;
        let Some(bank_row) = bank_row else {
            return Err(MemoryStoreError::NotFound {
                entity: "bank",
                id: req.bank.clone(),
            });
        };
        let default_ttl_sec: Option<i32> = bank_row.try_get("default_ttl_sec")?;
        let valid_from = req.valid_from.unwrap_or_else(Utc::now);
        let valid_to = req.valid_to.or_else(|| {
            default_ttl_sec.map(|sec| valid_from + chrono::Duration::seconds(i64::from(sec)))
        });

        let metadata = req
            .metadata
            .clone()
            .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
        let trust_tier = caller.trust_stamp;
        let vec = Vector::from(embedding.to_vec());

        let upsert = sqlx::query(
            r#"
            INSERT INTO entries (
                bank_id, key, value, kind, source, revision,
                trust_tier, trust_rank, principal, run_id,
                metadata, valid_from, valid_to, superseded_by, embedding, updated_at
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, now())
            ON CONFLICT (bank_id, key) DO UPDATE SET
                value = EXCLUDED.value,
                kind = EXCLUDED.kind,
                source = EXCLUDED.source,
                revision = EXCLUDED.revision,
                trust_tier = EXCLUDED.trust_tier,
                trust_rank = EXCLUDED.trust_rank,
                principal = EXCLUDED.principal,
                run_id = EXCLUDED.run_id,
                metadata = EXCLUDED.metadata,
                valid_from = EXCLUDED.valid_from,
                valid_to = EXCLUDED.valid_to,
                superseded_by = EXCLUDED.superseded_by,
                embedding = EXCLUDED.embedding,
                updated_at = now()
            WHERE entries.trust_rank <= EXCLUDED.trust_rank
            "#,
        )
        .bind(&req.bank)
        .bind(&req.key)
        .bind(&req.value)
        .bind(req.kind.as_str())
        .bind(&req.source)
        .bind(&req.revision)
        .bind(trust_tier.as_str())
        .bind(trust_tier.rank())
        .bind(&caller.principal)
        .bind(run_id)
        .bind(metadata)
        .bind(valid_from)
        .bind(valid_to)
        .bind(&req.superseded_by)
        .bind(vec)
        .execute(&self.pool)
        .await?;

        if upsert.rows_affected() == 0 {
            self.record_refusal(
                trace_id,
                "remember",
                caller,
                run_id,
                Some(&req.bank),
                Some(&req.key),
                None,
            )
            .await?;
            return Err(MemoryStoreError::TrustConflict {
                bank: req.bank.clone(),
                key: req.key.clone(),
            });
        }

        self.record_audit(
            trace_id,
            "remember",
            caller,
            run_id,
            Some(&req.bank),
            "ok",
            None,
            Some(&req.key),
            None,
            std::slice::from_ref(&req.source),
        )
        .await?;
        self.record_metric(
            "memory-ops",
            1.0,
            "remember",
            &caller.role,
            run_id,
            Some(&req.bank),
        )
        .await?;

        Ok(RememberResponse {
            bank: req.bank.clone(),
            key: req.key.clone(),
            source: req.source.clone(),
            revision: req.revision.clone(),
            trust_tier,
        })
    }

    /// Recall entries by exact key or ranked lexical/semantic/hybrid RRF query across mounted banks.
    pub async fn recall(
        &self,
        caller: &CallerIdentity,
        trace_id: &str,
        req: &RecallRequest,
        query_embedding: Option<&[f32]>,
    ) -> Result<RecallResponse, MemoryStoreError> {
        req.validate(&self.config.limits)?;
        // Scrub secrets before permission checks and audit logging (INV-8).
        if let Some(key) = req.key.as_deref() {
            reject_secrets(key)?;
        }
        if let Some(query) = req.query.as_deref() {
            reject_secrets(query)?;
        }
        let run_id = req
            .run_id
            .as_deref()
            .or(caller.run_id.as_deref())
            .unwrap_or("default");

        let target_banks = match &req.banks {
            Some(requested) => {
                for bank in requested {
                    if !caller.can_read(bank) {
                        self.record_refusal(
                            trace_id,
                            "recall",
                            caller,
                            run_id,
                            Some(bank),
                            req.key.as_deref(),
                            req.query.as_deref(),
                        )
                        .await?;
                        return Err(MemoryStoreError::AccessDenied {
                            bank: bank.clone(),
                            op: "recall",
                        });
                    }
                }
                requested.clone()
            }
            None => caller.readable_banks(),
        };

        if target_banks.is_empty() {
            self.record_refusal(
                trace_id,
                "recall",
                caller,
                run_id,
                None,
                req.key.as_deref(),
                req.query.as_deref(),
            )
            .await?;
            return Err(MemoryStoreError::AccessDenied {
                bank: "*".to_owned(),
                op: "recall",
            });
        }

        let min_trust_rank = req.min_trust.unwrap_or(TrustTier::Inferred).rank();
        let kinds_filter: Option<Vec<String>> = req
            .kinds
            .as_ref()
            .map(|ks| ks.iter().map(|k| k.as_str().to_owned()).collect());

        let mut entries = if let Some(key) = req
            .key
            .as_deref()
            .map(str::trim)
            .filter(|text| !text.is_empty())
        {
            self.recall_exact(
                &target_banks,
                key,
                min_trust_rank,
                kinds_filter.as_deref(),
                req.include_expired,
                req.include_superseded,
                req.limit,
            )
            .await?
        } else {
            let query_text = req.query.as_deref().unwrap_or_default().trim();
            self.recall_ranked(
                &target_banks,
                query_text,
                query_embedding,
                req.mode,
                min_trust_rank,
                kinds_filter.as_deref(),
                req.include_expired,
                req.include_superseded,
                req.limit,
            )
            .await?
        };

        if req.expand_hops > 0 && !entries.is_empty() {
            let readable = caller.readable_banks();
            for entry in &mut entries {
                entry.links = self
                    .expand_edges(&entry.bank, &entry.key, req.expand_hops, &readable)
                    .await?;
            }
        }

        let sources: Vec<String> = entries.iter().map(|e| e.source.clone()).collect();
        let cost_bytes: f64 = entries.iter().map(|e| e.value.len() as f64).sum();
        let hit = if entries.is_empty() { 0.0 } else { 1.0 };

        self.record_audit(
            trace_id,
            "recall",
            caller,
            run_id,
            target_banks.first().map(String::as_str),
            "ok",
            None,
            req.key.as_deref(),
            req.query.as_deref(),
            &sources,
        )
        .await?;
        self.record_metric("memory-ops", 1.0, "recall", &caller.role, run_id, None)
            .await?;
        self.record_metric(
            "memory-recall-hit-rate",
            hit,
            "recall",
            &caller.role,
            run_id,
            None,
        )
        .await?;
        self.record_metric(
            "memory-recall-cost",
            cost_bytes,
            "recall",
            &caller.role,
            run_id,
            None,
        )
        .await?;

        Ok(RecallResponse {
            found: !entries.is_empty(),
            data_boundary: DATA_BOUNDARY_BANNER.to_owned(),
            entries,
        })
    }

    /// Atomically remove an entry and same-bank edges from a mounted `rw` bank.
    pub async fn forget(
        &self,
        caller: &CallerIdentity,
        trace_id: &str,
        req: &ForgetRequest,
    ) -> Result<ForgetResponse, MemoryStoreError> {
        req.validate()?;
        reject_secrets(&req.key)?;
        let run_id = req
            .run_id
            .as_deref()
            .or(caller.run_id.as_deref())
            .unwrap_or("default");

        if !caller.can_write(&req.bank) {
            self.record_refusal(
                trace_id,
                "forget",
                caller,
                run_id,
                Some(&req.bank),
                Some(&req.key),
                None,
            )
            .await?;
            return Err(MemoryStoreError::AccessDenied {
                bank: req.bank.clone(),
                op: "forget",
            });
        }

        let mut tx = self.pool.begin().await?;
        // Only delete incoming edges owned by the same bank so a caller cannot mutate
        // edges owned by another bank without rw permission (INV-2).
        sqlx::query("DELETE FROM edges WHERE bank_id = $1 AND to_bank = $1 AND to_key = $2")
            .bind(&req.bank)
            .bind(&req.key)
            .execute(&mut *tx)
            .await?;
        let deleted = sqlx::query("DELETE FROM entries WHERE bank_id = $1 AND key = $2")
            .bind(&req.bank)
            .bind(&req.key)
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;

        let forgotten = deleted.rows_affected() > 0;
        self.record_audit(
            trace_id,
            "forget",
            caller,
            run_id,
            Some(&req.bank),
            "ok",
            None,
            Some(&req.key),
            None,
            &[],
        )
        .await?;
        self.record_metric(
            "memory-ops",
            1.0,
            "forget",
            &caller.role,
            run_id,
            Some(&req.bank),
        )
        .await?;

        Ok(ForgetResponse {
            bank: req.bank.clone(),
            key: req.key.clone(),
            forgotten,
        })
    }

    /// Create or upsert a directed typed edge between two entries.
    pub async fn link(
        &self,
        caller: &CallerIdentity,
        trace_id: &str,
        req: &LinkRequest,
    ) -> Result<LinkResponse, MemoryStoreError> {
        req.validate()?;
        // Scrub secrets before permission checks, persistence, and audit logging (INV-8).
        reject_secrets(&req.from_key)?;
        reject_secrets(&req.to_key)?;
        reject_secrets(&req.source)?;
        reject_secrets(&req.revision)?;
        let run_id = req
            .run_id
            .as_deref()
            .or(caller.run_id.as_deref())
            .unwrap_or("default");

        if !caller.can_write(&req.bank) {
            self.record_refusal(
                trace_id,
                "link",
                caller,
                run_id,
                Some(&req.bank),
                Some(&req.from_key),
                None,
            )
            .await?;
            return Err(MemoryStoreError::AccessDenied {
                bank: req.bank.clone(),
                op: "link",
            });
        }
        if !caller.can_read(&req.to_bank) {
            self.record_refusal(
                trace_id,
                "link",
                caller,
                run_id,
                Some(&req.to_bank),
                Some(&req.to_key),
                None,
            )
            .await?;
            return Err(MemoryStoreError::AccessDenied {
                bank: req.to_bank.clone(),
                op: "link",
            });
        }

        let mut tx = self.pool.begin().await?;
        let exists: bool = sqlx::query_scalar(
            "SELECT EXISTS(SELECT 1 FROM entries WHERE bank_id = $1 AND key = $2)",
        )
        .bind(&req.bank)
        .bind(&req.from_key)
        .fetch_one(&mut *tx)
        .await?;
        if !exists {
            return Err(MemoryStoreError::NotFound {
                entity: "entry",
                id: format!("{}:{}", req.bank, req.from_key),
            });
        }

        sqlx::query(
            r#"
            INSERT INTO edges (bank_id, from_key, rel_type, to_bank, to_key, source, revision)
            VALUES ($1, $2, $3, $4, $5, $6, $7)
            ON CONFLICT (bank_id, from_key, rel_type, to_bank, to_key) DO UPDATE SET
                source = EXCLUDED.source,
                revision = EXCLUDED.revision
            "#,
        )
        .bind(&req.bank)
        .bind(&req.from_key)
        .bind(req.rel_type.as_str())
        .bind(&req.to_bank)
        .bind(&req.to_key)
        .bind(&req.source)
        .bind(&req.revision)
        .execute(&mut *tx)
        .await?;

        // Atomically mark the superseded entry when both endpoints live in the caller's rw bank.
        if req.rel_type == RelType::Supersedes
            && req.bank == req.to_bank
            && req.from_key != req.to_key
        {
            let target_trust: Option<i16> = sqlx::query_scalar(
                "SELECT trust_rank FROM entries WHERE bank_id = $1 AND key = $2 FOR UPDATE",
            )
            .bind(&req.to_bank)
            .bind(&req.to_key)
            .fetch_optional(&mut *tx)
            .await?;
            let Some(target_trust_rank) = target_trust else {
                return Err(MemoryStoreError::NotFound {
                    entity: "entry",
                    id: format!("{}:{}", req.to_bank, req.to_key),
                });
            };
            if target_trust_rank > caller.trust_stamp.rank() {
                drop(tx);
                self.record_refusal(
                    trace_id,
                    "link",
                    caller,
                    run_id,
                    Some(&req.to_bank),
                    Some(&req.to_key),
                    None,
                )
                .await?;
                return Err(MemoryStoreError::TrustConflict {
                    bank: req.to_bank.clone(),
                    key: req.to_key.clone(),
                });
            }
            sqlx::query(
                r#"
                UPDATE entries
                SET superseded_by = $1, updated_at = now()
                WHERE bank_id = $2
                  AND key = $3
                  AND superseded_by IS NULL
                  AND trust_rank <= $4
                "#,
            )
            .bind(&req.from_key)
            .bind(&req.to_bank)
            .bind(&req.to_key)
            .bind(caller.trust_stamp.rank())
            .execute(&mut *tx)
            .await?;
        }
        tx.commit().await?;

        self.record_audit(
            trace_id,
            "link",
            caller,
            run_id,
            Some(&req.bank),
            "ok",
            None,
            Some(&req.from_key),
            None,
            std::slice::from_ref(&req.source),
        )
        .await?;
        self.record_metric(
            "memory-ops",
            1.0,
            "link",
            &caller.role,
            run_id,
            Some(&req.bank),
        )
        .await?;

        Ok(LinkResponse {
            bank: req.bank.clone(),
            from_key: req.from_key.clone(),
            rel_type: req.rel_type,
            to_bank: req.to_bank.clone(),
            to_key: req.to_key.clone(),
        })
    }

    /// Atomically upsert a new entry and (when present in the same bank) link + mark a superseded
    /// prior entry in a single PostgreSQL transaction, enforcing trust monotonicity (`caller.trust >= existing.trust`).
    pub async fn upsert_and_supersede(
        &self,
        caller: &CallerIdentity,
        trace_id: &str,
        req: &RememberRequest,
        embedding: &[f32],
        supersedes_key: Option<&str>,
    ) -> Result<UpsertSupersedeResponse, MemoryStoreError> {
        req.validate(&self.config.limits)?;
        reject_secrets(&req.key)?;
        reject_secrets(&req.value)?;
        reject_secrets(&req.source)?;
        reject_secrets(&req.revision)?;
        if let Some(meta) = &req.metadata {
            reject_secrets(&meta.to_string())?;
        }
        if let Some(old_key) = supersedes_key {
            reject_secrets(old_key)?;
        }

        let run_id = req
            .run_id
            .as_deref()
            .or(caller.run_id.as_deref())
            .unwrap_or("default");

        if !caller.can_write(&req.bank) {
            self.record_refusal(
                trace_id,
                "upsert-supersede",
                caller,
                run_id,
                Some(&req.bank),
                Some(&req.key),
                None,
            )
            .await?;
            return Err(MemoryStoreError::AccessDenied {
                bank: req.bank.clone(),
                op: "upsert-supersede",
            });
        }

        if embedding.len() != self.config.embed_dim {
            return Err(MemoryStoreError::EmbeddingDimensionMismatch {
                expected: self.config.embed_dim,
                actual: embedding.len(),
            });
        }

        let mut tx = self.pool.begin().await?;
        let bank_row = sqlx::query("SELECT default_ttl_sec FROM banks WHERE bank_id = $1")
            .bind(&req.bank)
            .fetch_optional(&mut *tx)
            .await?;
        let Some(bank_row) = bank_row else {
            return Err(MemoryStoreError::NotFound {
                entity: "bank",
                id: req.bank.clone(),
            });
        };
        let default_ttl_sec: Option<i32> = bank_row.try_get("default_ttl_sec")?;
        let valid_from = req.valid_from.unwrap_or_else(Utc::now);
        let valid_to = req.valid_to.or_else(|| {
            default_ttl_sec.map(|sec| valid_from + chrono::Duration::seconds(i64::from(sec)))
        });
        let metadata = req
            .metadata
            .clone()
            .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
        let trust_tier = caller.trust_stamp;
        let vec = Vector::from(embedding.to_vec());

        // Atomic trust-monotonic upsert: lower-trust caller cannot overwrite higher-trust entry.
        let active_after_upsert: Option<bool> = sqlx::query_scalar(
            r#"
            INSERT INTO entries (
                bank_id, key, value, kind, source, revision,
                trust_tier, trust_rank, principal, run_id,
                metadata, valid_from, valid_to, superseded_by, embedding, updated_at
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, now())
            ON CONFLICT (bank_id, key) DO UPDATE SET
                value = EXCLUDED.value,
                kind = EXCLUDED.kind,
                source = EXCLUDED.source,
                revision = EXCLUDED.revision,
                trust_tier = EXCLUDED.trust_tier,
                trust_rank = EXCLUDED.trust_rank,
                principal = EXCLUDED.principal,
                run_id = EXCLUDED.run_id,
                metadata = EXCLUDED.metadata,
                valid_from = EXCLUDED.valid_from,
                valid_to = EXCLUDED.valid_to,
                superseded_by = COALESCE(EXCLUDED.superseded_by, entries.superseded_by),
                embedding = EXCLUDED.embedding,
                updated_at = now()
            WHERE entries.trust_rank <= EXCLUDED.trust_rank
            RETURNING (superseded_by IS NULL)
            "#,
        )
        .bind(&req.bank)
        .bind(&req.key)
        .bind(&req.value)
        .bind(req.kind.as_str())
        .bind(&req.source)
        .bind(&req.revision)
        .bind(trust_tier.as_str())
        .bind(trust_tier.rank())
        .bind(&caller.principal)
        .bind(run_id)
        .bind(metadata)
        .bind(valid_from)
        .bind(valid_to)
        .bind(&req.superseded_by)
        .bind(vec)
        .fetch_optional(&mut *tx)
        .await?;

        let Some(mut active) = active_after_upsert else {
            drop(tx);
            self.record_refusal(
                trace_id,
                "upsert-supersede",
                caller,
                run_id,
                Some(&req.bank),
                Some(&req.key),
                None,
            )
            .await?;
            return Err(MemoryStoreError::TrustConflict {
                bank: req.bank.clone(),
                key: req.key.clone(),
            });
        };

        let mut superseded = false;
        if let Some(old_key) = supersedes_key
            && !old_key.trim().is_empty()
            && old_key != req.key
        {
            let target_trust: Option<i16> = sqlx::query_scalar(
                "SELECT trust_rank FROM entries WHERE bank_id = $1 AND key = $2 FOR UPDATE",
            )
            .bind(&req.bank)
            .bind(old_key)
            .fetch_optional(&mut *tx)
            .await?;

            if let Some(target_trust_rank) = target_trust {
                if target_trust_rank > trust_tier.rank() {
                    // Roll back the entire transaction so no half-applied entry remains.
                    drop(tx);
                    self.record_refusal(
                        trace_id,
                        "upsert-supersede",
                        caller,
                        run_id,
                        Some(&req.bank),
                        Some(old_key),
                        None,
                    )
                    .await?;
                    return Err(MemoryStoreError::TrustConflict {
                        bank: req.bank.clone(),
                        key: old_key.to_owned(),
                    });
                }

                sqlx::query(
                    r#"
                    INSERT INTO edges (bank_id, from_key, rel_type, to_bank, to_key, source, revision)
                    VALUES ($1, $2, $3, $4, $5, $6, $7)
                    ON CONFLICT (bank_id, from_key, rel_type, to_bank, to_key) DO UPDATE SET
                        source = EXCLUDED.source,
                        revision = EXCLUDED.revision
                    "#,
                )
                .bind(&req.bank)
                .bind(&req.key)
                .bind(RelType::Supersedes.as_str())
                .bind(&req.bank)
                .bind(old_key)
                .bind(&req.source)
                .bind(&req.revision)
                .execute(&mut *tx)
                .await?;

                let marked = sqlx::query(
                    r#"
                    UPDATE entries
                    SET superseded_by = $1, updated_at = now()
                    WHERE bank_id = $2
                      AND key = $3
                      AND superseded_by IS NULL
                      AND trust_rank <= $4
                    "#,
                )
                .bind(&req.key)
                .bind(&req.bank)
                .bind(old_key)
                .bind(trust_tier.rank())
                .execute(&mut *tx)
                .await?;
                superseded = marked.rows_affected() > 0;
                // Explicit reversion/replacement reactivates the replacement key in the same tx
                // so replacing an active predecessor never leaves both keys marked superseded.
                if superseded && !active {
                    sqlx::query(
                        r#"
                        UPDATE entries
                        SET superseded_by = NULL, updated_at = now()
                        WHERE bank_id = $1 AND key = $2
                        "#,
                    )
                    .bind(&req.bank)
                    .bind(&req.key)
                    .execute(&mut *tx)
                    .await?;
                    active = true;
                }
            }
        }

        tx.commit().await?;

        self.record_audit(
            trace_id,
            "upsert-supersede",
            caller,
            run_id,
            Some(&req.bank),
            "ok",
            None,
            Some(&req.key),
            None,
            std::slice::from_ref(&req.source),
        )
        .await?;
        self.record_metric(
            "memory-ops",
            1.0,
            "upsert-supersede",
            &caller.role,
            run_id,
            Some(&req.bank),
        )
        .await?;

        Ok(UpsertSupersedeResponse {
            bank: req.bank.clone(),
            key: req.key.clone(),
            source: req.source.clone(),
            revision: req.revision.clone(),
            trust_tier,
            superseded,
            active,
        })
    }

    /// List non-expired entries in one mounted `ro`/`rw` bank with pagination for offline regularization.
    pub async fn list_bank_entries(
        &self,
        caller: &CallerIdentity,
        trace_id: &str,
        bank: &str,
        include_superseded: bool,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<ExportedEntry>, MemoryStoreError> {
        validate_bank_id(bank)?;
        let run_id = caller.run_id.as_deref().unwrap_or("default");
        if !caller.can_read(bank) {
            self.record_refusal(
                trace_id,
                "list-entries",
                caller,
                run_id,
                Some(bank),
                None,
                None,
            )
            .await?;
            return Err(MemoryStoreError::AccessDenied {
                bank: bank.to_owned(),
                op: "list-entries",
            });
        }

        let bounded = i64::try_from(limit.clamp(1, 500)).unwrap_or(500);
        let offset_i64 = i64::try_from(offset).unwrap_or(i64::MAX);
        let rows = sqlx::query(
            r#"
            SELECT bank_id, key, value, kind, source, revision,
                   trust_tier, run_id, valid_from AS created_at, superseded_by
            FROM entries
            WHERE bank_id = $1
              AND (valid_to IS NULL OR valid_to > now())
              AND ($2::boolean OR superseded_by IS NULL)
            ORDER BY valid_from ASC, key ASC
            LIMIT $3
            OFFSET $4
            "#,
        )
        .bind(bank)
        .bind(include_superseded)
        .bind(bounded)
        .bind(offset_i64)
        .fetch_all(&self.pool)
        .await?;

        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            let kind_raw: String = row.try_get("kind")?;
            let trust_raw: String = row.try_get("trust_tier")?;
            out.push(ExportedEntry {
                bank: row.try_get("bank_id")?,
                key: row.try_get("key")?,
                value: row.try_get("value")?,
                kind: parse_entry_kind(&kind_raw)?,
                source: row.try_get("source")?,
                revision: row.try_get("revision")?,
                trust_tier: parse_trust_tier(&trust_raw)?,
                run_id: row.try_get("run_id")?,
                created_at: row.try_get("created_at")?,
                superseded_by: row.try_get("superseded_by")?,
            });
        }

        self.record_audit(
            trace_id,
            "list-entries",
            caller,
            run_id,
            Some(bank),
            "ok",
            None,
            None,
            None,
            &[],
        )
        .await?;
        self.record_metric(
            "memory-ops",
            1.0,
            "list-entries",
            &caller.role,
            run_id,
            Some(bank),
        )
        .await?;

        Ok(out)
    }

    /// Return inspectable audit records for `run_id`.
    pub async fn inspect_run(&self, run_id: &str) -> Result<Vec<AuditRecord>, MemoryStoreError> {
        let rows = sqlx::query(
            r#"
            SELECT ts, trace_id, op, principal, role, run_id, bank_id,
                   outcome, error_code, entry_key, query_text, sources
            FROM audit_log
            WHERE run_id = $1
            ORDER BY id ASC
            "#,
        )
        .bind(run_id)
        .fetch_all(&self.pool)
        .await?;

        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            let sources_val: Value = row.try_get("sources")?;
            let sources: Vec<String> = serde_json::from_value(sources_val)?;
            out.push(AuditRecord {
                ts: row.try_get("ts")?,
                trace_id: row.try_get("trace_id")?,
                op: row.try_get("op")?,
                principal: row.try_get("principal")?,
                role: row.try_get("role")?,
                run_id: row.try_get("run_id")?,
                bank_id: row.try_get("bank_id")?,
                outcome: row.try_get("outcome")?,
                error_code: row.try_get("error_code")?,
                entry_key: row.try_get("entry_key")?,
                query_text: row.try_get("query_text")?,
                sources,
            });
        }
        Ok(out)
    }

    /// Return recorded metric observations, optionally filtered by `run_id`.
    pub async fn metrics_run(
        &self,
        run_id: Option<&str>,
    ) -> Result<Vec<MetricRecord>, MemoryStoreError> {
        let rows = match run_id {
            Some(rid) => {
                sqlx::query(
                    r#"
                    SELECT ts, metric, value, op, role, run_id, bank_id
                    FROM metrics_log
                    WHERE run_id = $1
                    ORDER BY id ASC
                    "#,
                )
                .bind(rid)
                .fetch_all(&self.pool)
                .await?
            }
            None => {
                sqlx::query(
                    r#"
                    SELECT ts, metric, value, op, role, run_id, bank_id
                    FROM metrics_log
                    ORDER BY id ASC
                    "#,
                )
                .fetch_all(&self.pool)
                .await?
            }
        };

        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            out.push(MetricRecord {
                ts: row.try_get("ts")?,
                metric: row.try_get("metric")?,
                value: row.try_get("value")?,
                op: row.try_get("op")?,
                role: row.try_get("role")?,
                run_id: row.try_get("run_id")?,
                bank_id: row.try_get("bank_id")?,
            });
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    async fn recall_exact(
        &self,
        banks: &[String],
        key: &str,
        min_trust_rank: i16,
        kinds: Option<&[String]>,
        include_expired: bool,
        include_superseded: bool,
        limit: usize,
    ) -> Result<Vec<RecalledEntry>, MemoryStoreError> {
        let limit_i64 = i64::try_from(limit).unwrap_or(5);
        let rows = sqlx::query(
            r#"
            SELECT bank_id, key, value, kind, source, revision, trust_tier,
                   valid_from, valid_to, superseded_by
            FROM entries
            WHERE bank_id = ANY($1)
              AND key = $2
              AND trust_rank >= $3
              AND ($4::text[] IS NULL OR kind = ANY($4))
              AND ($5::boolean OR valid_to IS NULL OR valid_to > now())
              AND ($6::boolean OR superseded_by IS NULL)
            ORDER BY bank_id ASC
            LIMIT $7
            "#,
        )
        .bind(banks)
        .bind(key)
        .bind(min_trust_rank)
        .bind(kinds)
        .bind(include_expired)
        .bind(include_superseded)
        .bind(limit_i64)
        .fetch_all(&self.pool)
        .await?;

        rows.into_iter()
            .map(|row| row_to_entry(&row, 1.0))
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    async fn recall_ranked(
        &self,
        banks: &[String],
        query_text: &str,
        query_embedding: Option<&[f32]>,
        mode: RecallMode,
        min_trust_rank: i16,
        kinds: Option<&[String]>,
        include_expired: bool,
        include_superseded: bool,
        limit: usize,
    ) -> Result<Vec<RecalledEntry>, MemoryStoreError> {
        let candidate_limit = i64::try_from(
            limit
                .saturating_mul(self.config.candidate_multiplier)
                .max(limit),
        )
        .unwrap_or(20);

        let lex_rows = match mode {
            RecallMode::Lexical | RecallMode::Hybrid => {
                self.search_lexical(
                    banks,
                    query_text,
                    min_trust_rank,
                    kinds,
                    include_expired,
                    include_superseded,
                    candidate_limit,
                )
                .await?
            }
            RecallMode::Semantic => Vec::new(),
        };

        let vec_rows = match (mode, query_embedding) {
            (RecallMode::Semantic | RecallMode::Hybrid, Some(emb)) => {
                if emb.len() != self.config.embed_dim {
                    return Err(MemoryStoreError::EmbeddingDimensionMismatch {
                        expected: self.config.embed_dim,
                        actual: emb.len(),
                    });
                }
                self.search_semantic(
                    banks,
                    emb,
                    min_trust_rank,
                    kinds,
                    include_expired,
                    include_superseded,
                    candidate_limit,
                )
                .await?
            }
            (RecallMode::Semantic, None) => {
                return Err(MemoryStoreError::EmbeddingDimensionMismatch {
                    expected: self.config.embed_dim,
                    actual: 0,
                });
            }
            _ => Vec::new(),
        };

        let mut merged: BTreeMap<(String, String), (RecalledEntry, f64)> = BTreeMap::new();
        let k = self.config.rrf_k;

        for (rank_idx, entry) in lex_rows.into_iter().enumerate() {
            let rrf = 1.0 / (k + (rank_idx as f64) + 1.0);
            let id = (entry.bank.clone(), entry.key.clone());
            merged
                .entry(id)
                .and_modify(|(_, score)| *score += rrf)
                .or_insert((entry, rrf));
        }

        for (rank_idx, entry) in vec_rows.into_iter().enumerate() {
            let rrf = 1.0 / (k + (rank_idx as f64) + 1.0);
            let id = (entry.bank.clone(), entry.key.clone());
            merged
                .entry(id)
                .and_modify(|(_, score)| *score += rrf)
                .or_insert((entry, rrf));
        }

        let mut ranked: Vec<RecalledEntry> = merged
            .into_values()
            .map(|(mut entry, score)| {
                entry.score = (score * 1_000_000.0).round() / 1_000_000.0;
                entry
            })
            .collect();

        ranked.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.bank.cmp(&b.bank))
                .then_with(|| a.key.cmp(&b.key))
        });
        ranked.truncate(limit);
        Ok(ranked)
    }

    #[allow(clippy::too_many_arguments)]
    async fn search_lexical(
        &self,
        banks: &[String],
        query_text: &str,
        min_trust_rank: i16,
        kinds: Option<&[String]>,
        include_expired: bool,
        include_superseded: bool,
        candidate_limit: i64,
    ) -> Result<Vec<RecalledEntry>, MemoryStoreError> {
        let Some(ts_expr) = build_or_tsquery(query_text) else {
            return Ok(Vec::new());
        };
        let rows = sqlx::query(
            r#"
            SELECT bank_id, key, value, kind, source, revision, trust_tier,
                   valid_from, valid_to, superseded_by,
                   ts_rank_cd(fts_tsv, to_tsquery('english', $2))::double precision AS lex_score
            FROM entries
            WHERE bank_id = ANY($1)
              AND fts_tsv @@ to_tsquery('english', $2)
              AND trust_rank >= $3
              AND ($4::text[] IS NULL OR kind = ANY($4))
              AND ($5::boolean OR valid_to IS NULL OR valid_to > now())
              AND ($6::boolean OR superseded_by IS NULL)
            ORDER BY lex_score DESC, bank_id ASC, key ASC
            LIMIT $7
            "#,
        )
        .bind(banks)
        .bind(ts_expr)
        .bind(min_trust_rank)
        .bind(kinds)
        .bind(include_expired)
        .bind(include_superseded)
        .bind(candidate_limit)
        .fetch_all(&self.pool)
        .await?;

        rows.into_iter()
            .map(|row| {
                let score: f64 = row.try_get("lex_score")?;
                row_to_entry(&row, score.max(0.000_001))
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    async fn search_semantic(
        &self,
        banks: &[String],
        query_embedding: &[f32],
        min_trust_rank: i16,
        kinds: Option<&[String]>,
        include_expired: bool,
        include_superseded: bool,
        candidate_limit: i64,
    ) -> Result<Vec<RecalledEntry>, MemoryStoreError> {
        let vec = Vector::from(query_embedding.to_vec());
        let mut tx = self.pool.begin().await?;
        if self.config.enforce_iterative_scan {
            sqlx::query("SET LOCAL hnsw.iterative_scan = strict_order")
                .execute(&mut *tx)
                .await?;
            sqlx::query("SET LOCAL hnsw.max_scan_tuples = 20000")
                .execute(&mut *tx)
                .await?;
        } else {
            sqlx::query("SET LOCAL hnsw.iterative_scan = off")
                .execute(&mut *tx)
                .await?;
            sqlx::query("SET LOCAL hnsw.ef_search = 10")
                .execute(&mut *tx)
                .await?;
        }

        let rows = sqlx::query(
            r#"
            SELECT bank_id, key, value, kind, source, revision, trust_tier,
                   valid_from, valid_to, superseded_by,
                   (1.0 - (embedding <=> $2))::double precision AS sim_score
            FROM entries
            WHERE bank_id = ANY($1)
              AND trust_rank >= $3
              AND ($4::text[] IS NULL OR kind = ANY($4))
              AND ($5::boolean OR valid_to IS NULL OR valid_to > now())
              AND ($6::boolean OR superseded_by IS NULL)
            ORDER BY embedding <=> $2 ASC
            LIMIT $7
            "#,
        )
        .bind(banks)
        .bind(vec)
        .bind(min_trust_rank)
        .bind(kinds)
        .bind(include_expired)
        .bind(include_superseded)
        .bind(candidate_limit)
        .fetch_all(&mut *tx)
        .await?;
        tx.commit().await?;

        rows.into_iter()
            .map(|row| {
                let score: f64 = row.try_get("sim_score")?;
                row_to_entry(&row, score.max(0.000_001))
            })
            .collect()
    }

    async fn expand_edges(
        &self,
        start_bank: &str,
        start_key: &str,
        max_hops: usize,
        readable_banks: &[String],
    ) -> Result<Vec<EntryLink>, MemoryStoreError> {
        let max_depth = i32::try_from(max_hops).unwrap_or(0);
        if max_depth <= 0 {
            return Ok(Vec::new());
        }
        let rows = sqlx::query(
            r#"
            WITH RECURSIVE walk(cur_bank, cur_key, rel_type, to_bank, to_key, depth) AS (
                SELECT e.bank_id, e.from_key, e.rel_type, e.to_bank, e.to_key, 1
                FROM edges e
                JOIN entries target ON target.bank_id = e.to_bank AND target.key = e.to_key
                WHERE e.bank_id = $1
                  AND e.from_key = $2
                  AND e.to_bank = ANY($4)
                UNION
                SELECT e.bank_id, e.from_key, e.rel_type, e.to_bank, e.to_key, w.depth + 1
                FROM edges e
                JOIN entries target ON target.bank_id = e.to_bank AND target.key = e.to_key
                JOIN walk w ON e.bank_id = w.to_bank AND e.from_key = w.to_key
                WHERE w.depth < $3
                  AND e.to_bank = ANY($4)
                  AND NOT (e.to_bank = $1 AND e.to_key = $2)
            )
            SELECT DISTINCT rel_type, to_bank, to_key
            FROM walk
            ORDER BY to_bank ASC, to_key ASC, rel_type ASC
            "#,
        )
        .bind(start_bank)
        .bind(start_key)
        .bind(max_depth)
        .bind(readable_banks)
        .fetch_all(&self.pool)
        .await?;

        let mut links = Vec::with_capacity(rows.len());
        for row in rows {
            let rel_raw: String = row.try_get("rel_type")?;
            links.push(EntryLink {
                rel_type: parse_rel_type(&rel_raw)?,
                to_bank: row.try_get("to_bank")?,
                to_key: row.try_get("to_key")?,
            });
        }
        Ok(links)
    }

    #[allow(clippy::too_many_arguments)]
    async fn record_refusal(
        &self,
        trace_id: &str,
        op: &str,
        caller: &CallerIdentity,
        run_id: &str,
        bank_id: Option<&str>,
        entry_key: Option<&str>,
        query_text: Option<&str>,
    ) -> Result<(), MemoryStoreError> {
        self.record_audit(
            trace_id,
            op,
            caller,
            run_id,
            bank_id,
            "refused",
            Some("access-denied"),
            entry_key,
            query_text,
            &[],
        )
        .await?;
        self.record_metric("memory-ops", 1.0, op, &caller.role, run_id, bank_id)
            .await?;
        self.record_metric("memory-refusals", 1.0, op, &caller.role, run_id, bank_id)
            .await?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn record_audit(
        &self,
        trace_id: &str,
        op: &str,
        caller: &CallerIdentity,
        run_id: &str,
        bank_id: Option<&str>,
        outcome: &str,
        error_code: Option<&str>,
        entry_key: Option<&str>,
        query_text: Option<&str>,
        sources: &[String],
    ) -> Result<(), MemoryStoreError> {
        // Defense-in-depth: never persist secret-like material into audit_log (INV-8).
        let safe_key = entry_key.map(|k| {
            if reject_secrets(k).is_ok() {
                k
            } else {
                "[REDACTED]"
            }
        });
        let safe_query = query_text.map(|q| {
            if reject_secrets(q).is_ok() {
                q
            } else {
                "[REDACTED]"
            }
        });
        let safe_sources: Vec<&str> = sources
            .iter()
            .map(|s| {
                if reject_secrets(s).is_ok() {
                    s.as_str()
                } else {
                    "[REDACTED]"
                }
            })
            .collect();
        let sources_json = serde_json::to_value(&safe_sources)?;
        sqlx::query(
            r#"
            INSERT INTO audit_log (
                trace_id, op, principal, role, run_id, bank_id,
                outcome, error_code, entry_key, query_text, sources
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
            "#,
        )
        .bind(trace_id)
        .bind(op)
        .bind(&caller.principal)
        .bind(&caller.role)
        .bind(run_id)
        .bind(bank_id)
        .bind(outcome)
        .bind(error_code)
        .bind(safe_key)
        .bind(safe_query)
        .bind(sources_json)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    async fn record_metric(
        &self,
        metric: &str,
        value: f64,
        op: &str,
        role: &str,
        run_id: &str,
        bank_id: Option<&str>,
    ) -> Result<(), MemoryStoreError> {
        sqlx::query(
            r#"
            INSERT INTO metrics_log (metric, value, op, role, run_id, bank_id)
            VALUES ($1, $2, $3, $4, $5, $6)
            "#,
        )
        .bind(metric)
        .bind(value)
        .bind(op)
        .bind(role)
        .bind(run_id)
        .bind(bank_id)
        .execute(&self.pool)
        .await?;
        Ok(())
    }
}

/// Tokenize free text into a safe, stopword-filtered PostgreSQL OR `tsquery` expression.
#[must_use]
pub fn build_or_tsquery(query: &str) -> Option<String> {
    let mut raw_tokens: Vec<String> = Vec::new();
    let mut current = String::new();
    for ch in query.chars() {
        if ch.is_ascii_alphanumeric() {
            current.push(ch.to_ascii_lowercase());
        } else if !current.is_empty() {
            raw_tokens.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        raw_tokens.push(current);
    }

    let content: Vec<String> = raw_tokens
        .iter()
        .filter(|tok| tok.len() > 1 && !STOPWORDS.contains(&tok.as_str()))
        .cloned()
        .collect();
    let chosen = if content.is_empty() {
        raw_tokens
    } else {
        content
    };

    let mut seen: HashSet<String> = HashSet::new();
    let deduped: Vec<String> = chosen
        .into_iter()
        .filter(|tok| seen.insert(tok.clone()))
        .collect();

    if deduped.is_empty() {
        None
    } else {
        Some(deduped.join(" | "))
    }
}

fn bank_tier_str(tier: BankTier) -> &'static str {
    match tier {
        BankTier::Authoritative => "authoritative",
        BankTier::Curated => "curated",
        BankTier::Working => "working",
        BankTier::Quarantined => "quarantined",
    }
}

fn parse_bank_tier(raw: &str) -> Result<BankTier, MemoryStoreError> {
    match raw {
        "authoritative" => Ok(BankTier::Authoritative),
        "curated" => Ok(BankTier::Curated),
        "working" => Ok(BankTier::Working),
        "quarantined" => Ok(BankTier::Quarantined),
        other => Err(MemoryStoreError::NotFound {
            entity: "bank_tier",
            id: other.to_owned(),
        }),
    }
}

fn parse_trust_tier(raw: &str) -> Result<TrustTier, MemoryStoreError> {
    match raw {
        "untrusted" => Ok(TrustTier::Untrusted),
        "inferred" => Ok(TrustTier::Inferred),
        "trusted" => Ok(TrustTier::Trusted),
        "authoritative" => Ok(TrustTier::Authoritative),
        other => Err(MemoryStoreError::NotFound {
            entity: "trust_tier",
            id: other.to_owned(),
        }),
    }
}

fn parse_entry_kind(raw: &str) -> Result<EntryKind, MemoryStoreError> {
    match raw {
        "doc_chunk" => Ok(EntryKind::DocChunk),
        "fact" => Ok(EntryKind::Fact),
        "decision" => Ok(EntryKind::Decision),
        "lesson" => Ok(EntryKind::Lesson),
        "observation" => Ok(EntryKind::Observation),
        "entity" => Ok(EntryKind::Entity),
        other => Err(MemoryStoreError::NotFound {
            entity: "entry_kind",
            id: other.to_owned(),
        }),
    }
}

fn parse_rel_type(raw: &str) -> Result<RelType, MemoryStoreError> {
    match raw {
        "references" => Ok(RelType::References),
        "depends_on" => Ok(RelType::DependsOn),
        "supersedes" => Ok(RelType::Supersedes),
        "contradicts" => Ok(RelType::Contradicts),
        other => Err(MemoryStoreError::NotFound {
            entity: "rel_type",
            id: other.to_owned(),
        }),
    }
}

fn row_to_entry(
    row: &sqlx::postgres::PgRow,
    score: f64,
) -> Result<RecalledEntry, MemoryStoreError> {
    let kind_raw: String = row.try_get("kind")?;
    let trust_raw: String = row.try_get("trust_tier")?;
    Ok(RecalledEntry {
        bank: row.try_get("bank_id")?,
        key: row.try_get("key")?,
        value: row.try_get("value")?,
        kind: parse_entry_kind(&kind_raw)?,
        source: row.try_get("source")?,
        revision: row.try_get("revision")?,
        trust_tier: parse_trust_tier(&trust_raw)?,
        score,
        valid_from: row.try_get("valid_from")?,
        valid_to: row.try_get("valid_to")?,
        superseded_by: row.try_get("superseded_by")?,
        links: Vec::new(),
    })
}

/// Ensure caller mounts can read `bank` (exported helper for callers verifying access).
#[must_use]
pub fn has_mount_mode(caller: &CallerIdentity, bank: &str, expected: MountMode) -> bool {
    caller.mount_mode(bank) == Some(expected)
}
