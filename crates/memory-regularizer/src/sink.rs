//! Target Tier 3 sink abstractions (`PgStoreSink`, `GatewayHttpSink`, and `DryRunSink`).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use memory_proto::{
    BankMount, CallerIdentity, EntryKind, LinkRequest, ListBanksResponse, MountMode, RecallMode,
    RecallRequest, RelType, RememberRequest, RememberResponse, TrustTier,
};
use memory_store::{ExportedEntry, PgMemoryStore};
use serde::Deserialize;
use serde_json::json;

use crate::errors::RegularizerError;
use crate::llm::BoxFuture;
use crate::schema::{ExistingCuratedSummary, Tier2Entry};

/// Validated curated entry ready to write to Tier 3.
#[derive(Debug, Clone)]
pub struct CuratedWrite {
    /// Target Tier 3 curated bank identifier.
    pub bank: String,
    /// Deterministic entry key.
    pub key: String,
    /// Distilled factual statement.
    pub value: String,
    /// Entry classification (`Fact`, `Decision`, or `Lesson`).
    pub kind: EntryKind,
    /// Provenance source pointer.
    pub source: String,
    /// Regularization batch revision stamp.
    pub revision: String,
    /// Enforced output trust tier (never `Authoritative`).
    pub effective_trust: TrustTier,
    /// Originating Tier 2 `run_id`.
    pub source_run_id: String,
    /// Grounded verbatim evidence quote.
    pub evidence_quote: String,
    /// Trust tier of the originating Tier 2 entry.
    pub derived_from_trust: TrustTier,
    /// Model identifier that produced the candidate.
    pub regularizer_model: String,
    /// Optional existing Tier 3 key superseded by this write.
    pub supersedes: Option<String>,
}

/// Result of writing one curated entry to the sink.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CuratedWriteOutcome {
    /// Trust tier actually stamped by the backend.
    pub stamped_trust: TrustTier,
    /// True when an existing entry was linked and marked superseded.
    pub superseded: bool,
}

/// Destination sink for Tier 3 curated writes and supersession linkage.
pub trait CuratedSink: Send + Sync {
    /// Read existing non-superseded entries in `curated_bank` for supersession matching.
    fn list_existing<'a>(
        &'a self,
        curated_bank: &'a str,
    ) -> BoxFuture<'a, Result<Vec<ExistingCuratedSummary>, RegularizerError>>;

    /// Persist a validated entry and atomically link `RelType::Supersedes` when requested.
    fn upsert_and_supersede<'a>(
        &'a self,
        write: &'a CuratedWrite,
    ) -> BoxFuture<'a, Result<CuratedWriteOutcome, RegularizerError>>;
}

/// Thread-safe embedding function used by `PgStoreSink`.
pub type EmbedFn = Arc<dyn Fn(&str) -> Vec<f32> + Send + Sync>;

/// Direct `PgMemoryStore` sink used in integration tests and local Postgres evaluations.
pub struct PgStoreSink {
    store: PgMemoryStore,
    principal: String,
    embed_fn: EmbedFn,
}

impl PgStoreSink {
    /// Construct a direct Postgres sink with an explicit embedding function.
    pub fn new<F>(store: PgMemoryStore, principal: impl Into<String>, embed_fn: F) -> Self
    where
        F: Fn(&str) -> Vec<f32> + Send + Sync + 'static,
    {
        Self {
            store,
            principal: principal.into(),
            embed_fn: Arc::new(embed_fn),
        }
    }

    fn caller_for(&self, curated_bank: &str, trust: TrustTier, run_id: &str) -> CallerIdentity {
        // Hard fail-safe: sink never elevates a regularizer caller to Authoritative.
        let safe_trust = if trust == TrustTier::Authoritative {
            TrustTier::Inferred
        } else {
            trust
        };
        CallerIdentity {
            principal: self.principal.clone(),
            role: "regularizer".to_owned(),
            trust_stamp: safe_trust,
            run_id: Some(run_id.to_owned()),
            mounts: vec![BankMount {
                bank: curated_bank.to_owned(),
                mode: MountMode::Rw,
            }],
        }
    }
}

impl CuratedSink for PgStoreSink {
    fn list_existing<'a>(
        &'a self,
        curated_bank: &'a str,
    ) -> BoxFuture<'a, Result<Vec<ExistingCuratedSummary>, RegularizerError>> {
        Box::pin(async move {
            let caller = self.caller_for(curated_bank, TrustTier::Inferred, "regularizer-list");
            let entries = self
                .store
                .list_bank_entries(&caller, "regularizer-list", curated_bank, false, 500)
                .await?;
            Ok(entries
                .into_iter()
                .map(|entry| ExistingCuratedSummary {
                    key: entry.key,
                    value: entry.value,
                    kind: entry.kind,
                })
                .collect())
        })
    }

    fn upsert_and_supersede<'a>(
        &'a self,
        write: &'a CuratedWrite,
    ) -> BoxFuture<'a, Result<CuratedWriteOutcome, RegularizerError>> {
        Box::pin(async move {
            let caller = self.caller_for(&write.bank, write.effective_trust, &write.source_run_id);
            let trace_id = format!("reg-{}", uuid::Uuid::new_v4().simple());
            let embed_input = format!("{} {}", write.key, write.value);
            let embedding = (self.embed_fn)(&embed_input);

            let metadata = json!({
                "source_run_id": write.source_run_id,
                "evidence_quote": write.evidence_quote,
                "derived_from_trust": write.derived_from_trust.as_str(),
                "regularizer_model": write.regularizer_model,
            });

            let remembered = self
                .store
                .remember(
                    &caller,
                    &trace_id,
                    &RememberRequest {
                        run_id: Some(write.source_run_id.clone()),
                        bank: write.bank.clone(),
                        key: write.key.clone(),
                        value: write.value.clone(),
                        kind: write.kind,
                        source: write.source.clone(),
                        revision: write.revision.clone(),
                        metadata: Some(metadata),
                        valid_from: None,
                        valid_to: None,
                        superseded_by: None,
                    },
                    &embedding,
                )
                .await?;

            let mut superseded = false;
            if let Some(old_key) = write.supersedes.as_deref()
                && old_key != write.key
            {
                let old_exists = self
                    .store
                    .recall(
                        &caller,
                        &trace_id,
                        &RecallRequest {
                            run_id: Some(write.source_run_id.clone()),
                            key: Some(old_key.to_owned()),
                            query: None,
                            banks: Some(vec![write.bank.clone()]),
                            kinds: None,
                            min_trust: Some(TrustTier::Untrusted),
                            mode: RecallMode::Lexical,
                            expand_hops: 0,
                            include_expired: false,
                            include_superseded: false,
                            limit: 1,
                        },
                        None,
                    )
                    .await?
                    .found;

                if old_exists {
                    self.store
                        .link(
                            &caller,
                            &trace_id,
                            &LinkRequest {
                                run_id: Some(write.source_run_id.clone()),
                                bank: write.bank.clone(),
                                from_key: write.key.clone(),
                                rel_type: RelType::Supersedes,
                                to_bank: write.bank.clone(),
                                to_key: old_key.to_owned(),
                                source: write.source.clone(),
                                revision: write.revision.clone(),
                            },
                        )
                        .await?;
                    superseded = true;
                }
            }

            Ok(CuratedWriteOutcome {
                stamped_trust: remembered.trust_tier,
                superseded,
            })
        })
    }
}

/// Configuration for talking to remote `memory-gateway` over verified TLS.
#[derive(Debug, Clone)]
pub struct GatewaySinkConfig {
    /// Base URL of `memory-gateway` (`:8443` listener).
    pub base_url: String,
    /// Path to a `0600` bearer token file with `curated:rw` (and `inferred` trust stamp).
    pub token_file: PathBuf,
    /// Optional custom CA certificate PEM path.
    pub ca_cert: Option<PathBuf>,
}

#[derive(Deserialize)]
struct ListEntriesResponse {
    entries: Vec<ExportedEntry>,
}

/// Remote HTTP sink speaking `/v2/entries`, `/v2/remember`, and `/v2/link` to `memory-gateway`.
pub struct GatewayHttpSink {
    base_url: String,
    token_file: PathBuf,
    http: reqwest::Client,
    cached_token_trust: Mutex<Option<TrustTier>>,
}

impl GatewayHttpSink {
    /// Construct a verified-TLS remote `memory-gateway` sink.
    pub fn new(cfg: GatewaySinkConfig) -> Result<Self, RegularizerError> {
        if cfg.base_url.trim().is_empty() {
            return Err(RegularizerError::InvalidConfig {
                reason: "gateway base_url must be non-empty".to_owned(),
            });
        }
        let mut builder = reqwest::Client::builder()
            .use_rustls_tls()
            .timeout(Duration::from_secs(30));
        if let Some(ca_path) = &cfg.ca_cert {
            let pem = std::fs::read(ca_path).map_err(|err| RegularizerError::InvalidConfig {
                reason: format!("failed to read ca_cert '{}': {err}", ca_path.display()),
            })?;
            let cert = reqwest::Certificate::from_pem(&pem).map_err(|err| {
                RegularizerError::InvalidConfig {
                    reason: format!("invalid ca_cert '{}': {err}", ca_path.display()),
                }
            })?;
            builder = builder.add_root_certificate(cert);
        }
        let http = builder.build().map_err(|err| RegularizerError::Sink {
            reason: format!("failed to build gateway HTTP client: {err}"),
        })?;
        Ok(Self {
            base_url: cfg.base_url.trim_end_matches('/').to_owned(),
            token_file: cfg.token_file,
            http,
            cached_token_trust: Mutex::new(None),
        })
    }

    async fn resolve_token_trust(&self, token: &str) -> Result<TrustTier, RegularizerError> {
        if let Ok(guard) = self.cached_token_trust.lock()
            && let Some(cached) = *guard
        {
            return Ok(cached);
        }
        let whoami_resp = self
            .http
            .get(format!("{}/v2/banks", self.base_url))
            .bearer_auth(token)
            .send()
            .await
            .map_err(|err| RegularizerError::Sink {
                reason: format!("pre-flight /v2/banks check failed: {err}"),
            })?;
        if !whoami_resp.status().is_success() {
            return Err(RegularizerError::Sink {
                reason: format!(
                    "pre-flight GET /v2/banks returned HTTP {}",
                    whoami_resp.status()
                ),
            });
        }
        let identity: ListBanksResponse =
            whoami_resp
                .json()
                .await
                .map_err(|err| RegularizerError::Sink {
                    reason: format!("decode pre-flight /v2/banks response: {err}"),
                })?;
        if let Ok(mut guard) = self.cached_token_trust.lock() {
            *guard = Some(identity.trust_stamp);
        }
        Ok(identity.trust_stamp)
    }

    fn read_token(path: &Path) -> Result<String, RegularizerError> {
        let raw = std::fs::read_to_string(path).map_err(|err| RegularizerError::InvalidConfig {
            reason: format!(
                "failed to read gateway token file '{}': {err}",
                path.display()
            ),
        })?;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(RegularizerError::InvalidConfig {
                reason: format!("gateway token file '{}' is empty", path.display()),
            });
        }
        Ok(trimmed.to_owned())
    }

    /// Export non-expired entries from a mounted `ro` Tier 2 bank via `GET /v2/entries`.
    pub async fn export_tier2_bank(
        &self,
        bank: &str,
        limit: usize,
    ) -> Result<Vec<Tier2Entry>, RegularizerError> {
        let token = Self::read_token(&self.token_file)?;
        let resp = self
            .http
            .get(format!("{}/v2/entries", self.base_url))
            .query(&[
                ("bank", bank.to_owned()),
                ("limit", limit.clamp(1, 500).to_string()),
            ])
            .bearer_auth(token)
            .send()
            .await
            .map_err(|err| RegularizerError::Sink {
                reason: format!("export request failed: {err}"),
            })?;
        if !resp.status().is_success() {
            return Err(RegularizerError::Sink {
                reason: format!("GET /v2/entries returned HTTP {}", resp.status()),
            });
        }
        let body: ListEntriesResponse =
            resp.json().await.map_err(|err| RegularizerError::Sink {
                reason: format!("decode /v2/entries response: {err}"),
            })?;
        Ok(body
            .entries
            .into_iter()
            .map(|e| Tier2Entry {
                bank: e.bank,
                key: e.key,
                value: e.value,
                kind: e.kind,
                source: e.source,
                revision: e.revision,
                trust_tier: e.trust_tier,
                run_id: e.run_id,
                created_at: e.created_at,
            })
            .collect())
    }
}

impl CuratedSink for GatewayHttpSink {
    fn list_existing<'a>(
        &'a self,
        curated_bank: &'a str,
    ) -> BoxFuture<'a, Result<Vec<ExistingCuratedSummary>, RegularizerError>> {
        Box::pin(async move {
            let entries = self.export_tier2_bank(curated_bank, 500).await?;
            Ok(entries
                .into_iter()
                .map(|e| ExistingCuratedSummary {
                    key: e.key,
                    value: e.value,
                    kind: e.kind,
                })
                .collect())
        })
    }

    fn upsert_and_supersede<'a>(
        &'a self,
        write: &'a CuratedWrite,
    ) -> BoxFuture<'a, Result<CuratedWriteOutcome, RegularizerError>> {
        Box::pin(async move {
            let token = Self::read_token(&self.token_file)?;

            // Fail closed BEFORE writing if the bearer token's server-verified trust_stamp
            // exceeds the candidate's enforced effective_trust ceiling (INV-5).
            let token_trust = self.resolve_token_trust(&token).await?;
            if token_trust == TrustTier::Authoritative || token_trust > write.effective_trust {
                return Err(RegularizerError::TrustCeilingExceeded {
                    requested: token_trust,
                    ceiling: write.effective_trust,
                });
            }

            let metadata = json!({
                "source_run_id": write.source_run_id,
                "evidence_quote": write.evidence_quote,
                "derived_from_trust": write.derived_from_trust.as_str(),
                "regularizer_model": write.regularizer_model,
            });
            let remember_req = RememberRequest {
                run_id: Some(write.source_run_id.clone()),
                bank: write.bank.clone(),
                key: write.key.clone(),
                value: write.value.clone(),
                kind: write.kind,
                source: write.source.clone(),
                revision: write.revision.clone(),
                metadata: Some(metadata),
                valid_from: None,
                valid_to: None,
                superseded_by: None,
            };

            let resp = self
                .http
                .post(format!("{}/v2/remember", self.base_url))
                .bearer_auth(&token)
                .json(&remember_req)
                .send()
                .await
                .map_err(|err| RegularizerError::Sink {
                    reason: format!("remember failed: {err}"),
                })?;
            if !resp.status().is_success() {
                let status = resp.status();
                let text = resp.text().await.unwrap_or_default();
                return Err(RegularizerError::Sink {
                    reason: format!("POST /v2/remember HTTP {status}: {text}"),
                });
            }
            let remembered: RememberResponse =
                resp.json().await.map_err(|err| RegularizerError::Sink {
                    reason: format!("decode /v2/remember response: {err}"),
                })?;

            // Fail closed if the gateway token was misconfigured with Authoritative trust.
            if remembered.trust_tier == TrustTier::Authoritative {
                return Err(RegularizerError::TrustCeilingExceeded {
                    requested: TrustTier::Authoritative,
                    ceiling: TrustTier::Trusted,
                });
            }

            let mut superseded = false;
            if let Some(old_key) = write.supersedes.as_deref()
                && old_key != write.key
            {
                let link_req = LinkRequest {
                    run_id: Some(write.source_run_id.clone()),
                    bank: write.bank.clone(),
                    from_key: write.key.clone(),
                    rel_type: RelType::Supersedes,
                    to_bank: write.bank.clone(),
                    to_key: old_key.to_owned(),
                    source: write.source.clone(),
                    revision: write.revision.clone(),
                };
                let link_resp = self
                    .http
                    .post(format!("{}/v2/link", self.base_url))
                    .bearer_auth(&token)
                    .json(&link_req)
                    .send()
                    .await
                    .map_err(|err| RegularizerError::Sink {
                        reason: format!("link failed: {err}"),
                    })?;
                if link_resp.status().is_success() {
                    superseded = true;
                }
            }

            Ok(CuratedWriteOutcome {
                stamped_trust: remembered.trust_tier,
                superseded,
            })
        })
    }
}

/// In-memory dry-run sink used for offline preview runs without mutating a live bank.
#[derive(Debug, Default)]
pub struct DryRunSink {
    entries: Mutex<Vec<ExistingCuratedSummary>>,
}

impl CuratedSink for DryRunSink {
    fn list_existing<'a>(
        &'a self,
        _curated_bank: &'a str,
    ) -> BoxFuture<'a, Result<Vec<ExistingCuratedSummary>, RegularizerError>> {
        Box::pin(async move {
            let guard = self.entries.lock().map_err(|_| RegularizerError::Sink {
                reason: "dry-run sink mutex poisoned".to_owned(),
            })?;
            Ok(guard.clone())
        })
    }

    fn upsert_and_supersede<'a>(
        &'a self,
        write: &'a CuratedWrite,
    ) -> BoxFuture<'a, Result<CuratedWriteOutcome, RegularizerError>> {
        Box::pin(async move {
            let mut guard = self.entries.lock().map_err(|_| RegularizerError::Sink {
                reason: "dry-run sink mutex poisoned".to_owned(),
            })?;
            let mut superseded = false;
            if let Some(old_key) = write.supersedes.as_deref()
                && old_key != write.key
            {
                let before = guard.len();
                guard.retain(|item| item.key != old_key);
                superseded = guard.len() < before;
            }
            guard.retain(|item| item.key != write.key);
            guard.push(ExistingCuratedSummary {
                key: write.key.clone(),
                value: write.value.clone(),
                kind: write.kind,
            });
            Ok(CuratedWriteOutcome {
                stamped_trust: write.effective_trust,
                superseded,
            })
        })
    }
}
