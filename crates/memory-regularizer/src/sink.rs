//! Target Tier 3 sink abstractions (`PgStoreSink`, `GatewayHttpSink`, and `DryRunSink`).

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use chrono::{DateTime, Utc};
use memory_proto::{
    BankMount, CallerIdentity, EntryKind, ListBanksResponse, MountMode, RememberRequest, TrustTier,
    validate_bank_id,
};
use memory_store::{ExportedEntry, PgMemoryStore, UpsertSupersedeResponse};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::errors::RegularizerError;
use crate::llm::{BoxFuture, validate_endpoint_url};
use crate::schema::{ExistingCuratedSummary, Tier2Entry};

const EXPORT_PAGE_SIZE: usize = 500;

/// Minimum allowed TTL (seconds) for short-lived regularizer batch tokens.
pub const MIN_REGULARIZER_TOKEN_TTL_SECS: i64 = 60;

/// Maximum allowed TTL (seconds) for short-lived regularizer batch tokens.
///
/// Kept to 1 hour (well below the gateway's 24-hour ceiling) so CronJob tokens
/// expire promptly even if a batch pod terminates abnormally.
pub const MAX_REGULARIZER_TOKEN_TTL_SECS: i64 = 3600;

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
    /// True when the written entry is active (`superseded_by IS NULL`) after commit.
    pub active: bool,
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
            let mut all = Vec::new();
            let mut offset = 0usize;
            loop {
                let page = self
                    .store
                    .list_bank_entries(
                        &caller,
                        "regularizer-list",
                        curated_bank,
                        false,
                        EXPORT_PAGE_SIZE,
                        offset,
                    )
                    .await?;
                let fetched = page.len();
                all.extend(page.into_iter().map(|entry| ExistingCuratedSummary {
                    key: entry.key,
                    value: entry.value,
                    kind: entry.kind,
                }));
                if fetched < EXPORT_PAGE_SIZE {
                    break;
                }
                offset = offset.saturating_add(fetched);
            }
            Ok(all)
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

            let result = self
                .store
                .upsert_and_supersede(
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
                    write.supersedes.as_deref(),
                )
                .await?;

            Ok(CuratedWriteOutcome {
                stamped_trust: result.trust_tier,
                superseded: result.superseded,
                active: result.active,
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

/// Remote HTTP sink speaking `/v2/entries` and `/v2/upsert-supersede` to `memory-gateway`.
pub struct GatewayHttpSink {
    base_url: String,
    token_file: PathBuf,
    http: reqwest::Client,
    cached_token_trust: Mutex<Option<([u8; 32], TrustTier)>>,
}

/// Configuration for minting a short-lived, least-privilege regularizer token via `POST /v2/tokens`.
#[derive(Debug, Clone)]
pub struct MintRegularizerTokenConfig {
    /// Base URL of `memory-gateway` (`:8443` listener).
    pub base_url: String,
    /// Path to a `0600` admin bootstrap token file authorized for `POST /v2/tokens`.
    pub admin_token_file: PathBuf,
    /// Optional custom CA certificate PEM path.
    pub ca_cert: Option<PathBuf>,
    /// Principal string bound to the minted token (for example `regularizer:cronjob`).
    pub principal: String,
    /// Source Tier 2 bank mounted read-only (`ro`).
    pub source_bank: String,
    /// Destination Tier 3 curated bank mounted read-write (`rw`).
    pub curated_bank: String,
    /// Requested token lifetime in seconds (`60..=3600`).
    pub ttl_secs: i64,
    /// Destination file where the opaque bearer token is written with `0600` permissions.
    pub output_token_file: PathBuf,
}

/// Non-secret metadata returned after writing a minted regularizer token to disk.
#[derive(Debug, Clone, Serialize)]
pub struct MintedRegularizerTokenInfo {
    /// Revocable token UUID recorded in PostgreSQL.
    pub token_id: Uuid,
    /// UTC expiration timestamp.
    pub expires_at: DateTime<Utc>,
    /// Read-only Tier 2 source bank mounted on the token.
    pub source_bank: String,
    /// Read-write Tier 3 curated bank mounted on the token.
    pub curated_bank: String,
    /// Hard-capped trust tier stamped by the minted token (always `TrustTier::Inferred`).
    pub trust_stamp: TrustTier,
}

#[derive(Deserialize)]
struct MintTokenApiResponse {
    token_id: Uuid,
    bearer_token: String,
    expires_at: DateTime<Utc>,
}

fn build_gateway_http_client(
    raw_base_url: &str,
    ca_cert: Option<&Path>,
) -> Result<(String, reqwest::Client), RegularizerError> {
    let (base_url, https_only) = validate_endpoint_url(raw_base_url, "gateway base_url")?;
    let mut builder = reqwest::Client::builder()
        .use_rustls_tls()
        .https_only(https_only)
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(30));
    if let Some(ca_path) = ca_cert {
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
    Ok((base_url, http))
}

fn write_secret_file_0600(path: &Path, secret: &str) -> Result<(), RegularizerError> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = path.file_name().and_then(|n| n.to_str()).ok_or_else(|| {
        RegularizerError::InvalidConfig {
            reason: format!("output_token_file '{}' must name a file", path.display()),
        }
    })?;
    let tmp_path = parent.join(format!(".{file_name}.tmp.{}", Uuid::new_v4().simple()));

    let write_res: Result<(), std::io::Error> = (|| {
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(&tmp_path)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        }
        file.write_all(secret.as_bytes())?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        std::fs::rename(&tmp_path, path)?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(RegularizerError::Sink {
            reason: format!("failed to write token file '{}': {err}", path.display()),
        });
    }
    Ok(())
}

/// Mint a short-lived `inferred`-trust token (`source_bank:ro` + `curated_bank:rw`) and write it `0600`.
pub async fn mint_regularizer_token(
    cfg: &MintRegularizerTokenConfig,
) -> Result<MintedRegularizerTokenInfo, RegularizerError> {
    validate_bank_id(&cfg.source_bank)?;
    validate_bank_id(&cfg.curated_bank)?;
    if cfg.source_bank == cfg.curated_bank {
        return Err(RegularizerError::InvalidConfig {
            reason: "source_bank and curated_bank must be distinct".to_owned(),
        });
    }
    let principal = cfg.principal.trim();
    if principal.is_empty()
        || principal != cfg.principal
        || principal.len() > 128
        || principal.chars().any(char::is_control)
    {
        return Err(RegularizerError::InvalidConfig {
            reason: "principal must be 1..=128 non-control characters without outer whitespace"
                .to_owned(),
        });
    }
    if !(MIN_REGULARIZER_TOKEN_TTL_SECS..=MAX_REGULARIZER_TOKEN_TTL_SECS).contains(&cfg.ttl_secs) {
        return Err(RegularizerError::InvalidConfig {
            reason: format!(
                "ttl_secs must be in {MIN_REGULARIZER_TOKEN_TTL_SECS}..={MAX_REGULARIZER_TOKEN_TTL_SECS}"
            ),
        });
    }
    if cfg.output_token_file.file_name().is_none() || cfg.output_token_file.is_dir() {
        return Err(RegularizerError::InvalidConfig {
            reason: format!(
                "output_token_file '{}' must be a regular file path",
                cfg.output_token_file.display()
            ),
        });
    }

    let (base_url, http) = build_gateway_http_client(&cfg.base_url, cfg.ca_cert.as_deref())?;
    let admin_token = GatewayHttpSink::read_token(&cfg.admin_token_file)?;

    // Hard fail-safe: CronJob regularizer tokens are ALWAYS capped at TrustTier::Inferred.
    let run_id = format!("regularizer-{}", Uuid::new_v4().simple());
    let payload = json!({
        "principal": cfg.principal,
        "role": "regularizer",
        "mounts": [
            BankMount {
                bank: cfg.source_bank.clone(),
                mode: MountMode::Ro,
            },
            BankMount {
                bank: cfg.curated_bank.clone(),
                mode: MountMode::Rw,
            },
        ],
        "trust_stamp": TrustTier::Inferred,
        "run_id": run_id,
        "ttl_secs": cfg.ttl_secs,
    });

    // Retry strictly on pre-HTTP connect failures (never post-connect or HTTP status errors) so
    // fast distroless initContainers tolerate brief CNI/NetworkPolicy ipset sync windows on pod start.
    const CONNECT_RETRY_BACKOFFS_MS: [u64; 4] = [500, 1000, 2000, 4000];
    let endpoint = format!("{base_url}/v2/tokens");
    let mut attempt = 0usize;
    let resp = loop {
        match http
            .post(&endpoint)
            .bearer_auth(&admin_token)
            .json(&payload)
            .send()
            .await
        {
            Ok(resp) => break resp,
            Err(err) if err.is_connect() && attempt < CONNECT_RETRY_BACKOFFS_MS.len() => {
                let delay_ms = CONNECT_RETRY_BACKOFFS_MS[attempt];
                attempt += 1;
                tracing::warn!(
                    attempt,
                    delay_ms,
                    "transient gateway connect failure while minting token; retrying"
                );
                tokio::time::sleep(Duration::from_millis(delay_ms)).await;
            }
            Err(err) => {
                return Err(RegularizerError::Sink {
                    reason: format!("POST /v2/tokens failed: {err}"),
                });
            }
        }
    };

    let status = resp.status();
    if !status.is_success() {
        return Err(RegularizerError::Sink {
            reason: format!("POST /v2/tokens returned HTTP {status}"),
        });
    }

    let minted: MintTokenApiResponse = resp.json().await.map_err(|err| RegularizerError::Sink {
        reason: format!("decode /v2/tokens response: {err}"),
    })?;
    let bearer = minted.bearer_token.trim();
    if bearer.is_empty() {
        return Err(RegularizerError::Sink {
            reason: "POST /v2/tokens returned an empty bearer_token".to_owned(),
        });
    }

    write_secret_file_0600(&cfg.output_token_file, bearer)?;
    Ok(MintedRegularizerTokenInfo {
        token_id: minted.token_id,
        expires_at: minted.expires_at,
        source_bank: cfg.source_bank.clone(),
        curated_bank: cfg.curated_bank.clone(),
        trust_stamp: TrustTier::Inferred,
    })
}

impl GatewayHttpSink {
    /// Construct a verified-TLS remote `memory-gateway` sink (HTTPS-only for non-loopback hosts).
    pub fn new(cfg: GatewaySinkConfig) -> Result<Self, RegularizerError> {
        let (base_url, http) = build_gateway_http_client(&cfg.base_url, cfg.ca_cert.as_deref())?;
        Ok(Self {
            base_url,
            token_file: cfg.token_file,
            http,
            cached_token_trust: Mutex::new(None),
        })
    }

    async fn resolve_token_trust(&self, token: &str) -> Result<TrustTier, RegularizerError> {
        let token_hash: [u8; 32] = Sha256::digest(token.as_bytes()).into();
        if let Ok(guard) = self.cached_token_trust.lock()
            && let Some((cached_hash, cached_trust)) = *guard
            && cached_hash == token_hash
        {
            return Ok(cached_trust);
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
            *guard = Some((token_hash, identity.trust_stamp));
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

    /// Export non-expired entries from a mounted `ro` Tier 2 bank via paginated `GET /v2/entries`.
    pub async fn export_tier2_bank(
        &self,
        bank: &str,
        max_entries: usize,
    ) -> Result<Vec<Tier2Entry>, RegularizerError> {
        let token = Self::read_token(&self.token_file)?;
        let mut all = Vec::new();
        let mut offset = 0usize;
        let cap = max_entries.max(1);
        loop {
            let remaining = cap.saturating_sub(all.len());
            if remaining == 0 {
                break;
            }
            let page_limit = remaining.min(EXPORT_PAGE_SIZE);
            let resp = self
                .http
                .get(format!("{}/v2/entries", self.base_url))
                .query(&[
                    ("bank", bank.to_owned()),
                    ("limit", page_limit.to_string()),
                    ("offset", offset.to_string()),
                ])
                .bearer_auth(&token)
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
            let fetched = body.entries.len();
            all.extend(body.entries.into_iter().map(|e| Tier2Entry {
                bank: e.bank,
                key: e.key,
                value: e.value,
                kind: e.kind,
                source: e.source,
                revision: e.revision,
                trust_tier: e.trust_tier,
                run_id: e.run_id,
                created_at: e.created_at,
            }));
            if fetched < page_limit {
                break;
            }
            offset = offset.saturating_add(fetched);
        }
        Ok(all)
    }

    async fn export_all_active_entries(
        &self,
        bank: &str,
    ) -> Result<Vec<ExistingCuratedSummary>, RegularizerError> {
        let token = Self::read_token(&self.token_file)?;
        let mut all = Vec::new();
        let mut offset = 0usize;
        loop {
            let resp = self
                .http
                .get(format!("{}/v2/entries", self.base_url))
                .query(&[
                    ("bank", bank.to_owned()),
                    ("limit", EXPORT_PAGE_SIZE.to_string()),
                    ("offset", offset.to_string()),
                ])
                .bearer_auth(&token)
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
            let fetched = body.entries.len();
            all.extend(body.entries.into_iter().map(|e| ExistingCuratedSummary {
                key: e.key,
                value: e.value,
                kind: e.kind,
            }));
            if fetched < EXPORT_PAGE_SIZE {
                break;
            }
            offset = offset.saturating_add(fetched);
        }
        Ok(all)
    }
}

impl CuratedSink for GatewayHttpSink {
    fn list_existing<'a>(
        &'a self,
        curated_bank: &'a str,
    ) -> BoxFuture<'a, Result<Vec<ExistingCuratedSummary>, RegularizerError>> {
        Box::pin(async move { self.export_all_active_entries(curated_bank).await })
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

            // Single atomic gateway transaction commits both upsert and optional supersession.
            let resp = self
                .http
                .post(format!("{}/v2/upsert-supersede", self.base_url))
                .bearer_auth(&token)
                .json(&json!({
                    "entry": remember_req,
                    "supersedes": write.supersedes,
                }))
                .send()
                .await
                .map_err(|err| RegularizerError::Sink {
                    reason: format!("upsert-supersede failed: {err}"),
                })?;
            let status = resp.status();
            if status == reqwest::StatusCode::CONFLICT {
                return Err(RegularizerError::Store(
                    memory_store::errors::MemoryStoreError::TrustConflict {
                        bank: write.bank.clone(),
                        key: write.key.clone(),
                    },
                ));
            }
            if status == reqwest::StatusCode::FORBIDDEN {
                return Err(RegularizerError::Store(
                    memory_store::errors::MemoryStoreError::AccessDenied {
                        bank: write.bank.clone(),
                        op: "upsert-supersede",
                    },
                ));
            }
            if !status.is_success() {
                let text = resp.text().await.unwrap_or_default();
                let preview: String = text.chars().take(240).collect();
                return Err(RegularizerError::Sink {
                    reason: format!("POST /v2/upsert-supersede HTTP {status}: {preview}"),
                });
            }
            let outcome: UpsertSupersedeResponse =
                resp.json().await.map_err(|err| RegularizerError::Sink {
                    reason: format!("decode /v2/upsert-supersede response: {err}"),
                })?;

            // Fail closed if the gateway ever stamps a tier above write.effective_trust.
            if outcome.trust_tier == TrustTier::Authoritative
                || outcome.trust_tier > write.effective_trust
            {
                return Err(RegularizerError::TrustCeilingExceeded {
                    requested: outcome.trust_tier,
                    ceiling: write.effective_trust,
                });
            }

            Ok(CuratedWriteOutcome {
                stamped_trust: outcome.trust_tier,
                superseded: outcome.superseded,
                active: outcome.active,
            })
        })
    }
}

/// In-memory dry-run sink used for offline preview runs without mutating a live bank.
#[derive(Debug, Default)]
pub struct DryRunSink {
    entries: Mutex<Vec<ExistingCuratedSummary>>,
}

impl DryRunSink {
    /// Construct a dry-run preview sink pre-populated with existing curated entries.
    #[must_use]
    pub fn with_existing(existing: Vec<ExistingCuratedSummary>) -> Self {
        Self {
            entries: Mutex::new(existing),
        }
    }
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
                active: true,
            })
        })
    }
}
