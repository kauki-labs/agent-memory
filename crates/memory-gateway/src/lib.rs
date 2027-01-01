//! Dual-listener Memory Seam v2 gateway (`:8443` human/admin + `:8444` sandbox `/mcp`-only).

pub mod auth;
pub mod config;
pub mod embed_client;
pub mod errors;
pub mod mcp;
pub mod metrics;
pub mod tls;

use std::sync::Arc;
use std::time::Instant;

use axum::extract::{DefaultBodyLimit, Path as AxumPath, Query, State};
use axum::http::header::{AUTHORIZATION, CONTENT_TYPE};
use axum::http::{Extensions, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use chrono::{DateTime, Duration, Utc};
use memory_proto::{
    BankMount, BankTier, CallerIdentity, EntryKind, ForgetRequest, ForgetResponse, LinkRequest,
    LinkResponse, ListBanksResponse, MountMode, RecallMode, RecallRequest, RecallResponse,
    RememberRequest, RememberResponse, TrustTier,
};
use memory_store::tokens::MintTokenSpec;
use memory_store::{PgMemoryStore, UpsertSupersedeResponse};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use uuid::Uuid;

pub use crate::auth::openbao_jwt::OpenBaoJwtVerifier;
use crate::config::GatewayConfig;
use crate::embed_client::EmbedClient;
use crate::errors::GatewayError;
use crate::metrics::GatewayMetrics;
use crate::tls::VerifiedClientSpiffe;

/// Shared state cloned across handlers on `:8443` and `:8444`.
#[derive(Clone)]
pub struct GatewayState {
    store: PgMemoryStore,
    embed: EmbedClient,
    config: Arc<GatewayConfig>,
    metrics: Arc<GatewayMetrics>,
    admin_token_hash: Option<[u8; 32]>,
    jwt_verifier: Option<Arc<OpenBaoJwtVerifier>>,
}

/// Request payload for `POST :8443/v2/banks` (admin-only bank creation).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EnsureBankRequest {
    /// Bank identifier (`[a-z0-9][a-z0-9._/-]{0,127}`).
    pub bank: String,
    /// Storage lifecycle tier.
    pub tier: BankTier,
    /// Optional default TTL in seconds for entries without explicit `valid_to`.
    #[serde(default)]
    pub default_ttl_sec: Option<i32>,
}

/// Request payload for `POST :8443/v2/tokens` (SPIFFE mTLS or admin token minting).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MintTokenRequest {
    /// Principal bound to the minted token.
    pub principal: String,
    /// Role bound to the minted token.
    pub role: String,
    /// Explicit mounted banks and modes.
    pub mounts: Vec<BankMount>,
    /// Trust tier stamped on entries written with this token.
    pub trust_stamp: TrustTier,
    /// Optional run identifier for audit correlation and orphan sweep.
    #[serde(default)]
    pub run_id: Option<String>,
    /// Token lifetime in seconds (`1..=86400`).
    pub ttl_secs: i64,
}

/// Response payload for `POST :8443/v2/tokens`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MintTokenResponse {
    /// Revocable token UUID.
    pub token_id: Uuid,
    /// Opaque 256-bit bearer token (returned once; only its SHA-256 hash is stored).
    pub bearer_token: String,
    /// UTC expiry timestamp.
    pub expires_at: DateTime<Utc>,
}

/// Request payload for `POST :8443/v2/promote` (admin-only trust promotion).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PromoteRequest {
    /// Source bank holding the candidate entry.
    pub from_bank: String,
    /// Source entry key.
    pub from_key: String,
    /// Destination bank (e.g. `org/curated`).
    pub to_bank: String,
    /// Destination entry key.
    pub to_key: String,
    /// Target trust tier (`inferred`, `trusted`, or `authoritative`).
    pub target_trust: TrustTier,
    /// Provenance review note / source override.
    pub source: String,
    /// Revision identifier for the promoted entry.
    pub revision: String,
}

#[derive(Debug, Deserialize)]
struct MetricsQuery {
    run_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ListEntriesQuery {
    bank: String,
    #[serde(default)]
    include_superseded: bool,
    #[serde(default = "default_export_limit")]
    limit: usize,
    #[serde(default)]
    offset: usize,
}

const fn default_export_limit() -> usize {
    200
}

/// Request payload for `POST :8443/v2/upsert-supersede` (atomic entry upsert + optional supersession).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UpsertSupersedeRequest {
    /// Entry payload to store.
    pub entry: RememberRequest,
    /// Optional existing entry key in the same bank superseded by `entry`.
    #[serde(default)]
    pub supersedes: Option<String>,
}

impl GatewayState {
    /// Construct shared gateway state from store, embedder client, and validated config.
    #[must_use]
    pub fn new(store: PgMemoryStore, embed: EmbedClient, config: GatewayConfig) -> Self {
        let admin_token_hash = config
            .admin_bootstrap_token
            .as_deref()
            .map(|tok| Sha256::digest(tok.as_bytes()).into());
        Self {
            store,
            embed,
            config: Arc::new(config),
            metrics: Arc::new(GatewayMetrics::default()),
            admin_token_hash,
            jwt_verifier: None,
        }
    }

    /// Attach an OpenBao JWT verifier to this gateway state.
    #[must_use]
    pub fn with_jwt_verifier(mut self, verifier: Arc<OpenBaoJwtVerifier>) -> Self {
        self.jwt_verifier = Some(verifier);
        self
    }

    /// Access the OpenBao JWT verifier, if configured.
    #[must_use]
    pub fn jwt_verifier(&self) -> Option<&Arc<OpenBaoJwtVerifier>> {
        self.jwt_verifier.as_ref()
    }

    /// Borrow the underlying storage engine.
    #[must_use]
    pub fn store(&self) -> &PgMemoryStore {
        &self.store
    }

    /// Borrow the Prometheus metrics collector.
    #[must_use]
    pub fn metrics(&self) -> &GatewayMetrics {
        &self.metrics
    }

    /// Share an `Arc` handle to the Prometheus metrics collector.
    #[must_use]
    pub fn metrics_arc(&self) -> Arc<GatewayMetrics> {
        self.metrics.clone()
    }

    /// Verify `Authorization: Bearer <tok>` against OpenBao JWT verifier or `tokens` table in PostgreSQL.
    pub async fn authenticate_bearer(
        &self,
        headers: &HeaderMap,
    ) -> Result<CallerIdentity, GatewayError> {
        let Some(token) = extract_bearer_token(headers) else {
            self.metrics.record_refusal("auth");
            return Err(GatewayError::Unauthenticated(
                "missing or malformed Authorization: Bearer token".to_owned(),
            ));
        };
        let dot_count = token.bytes().filter(|&b| b == b'.').count();
        if dot_count == 2 {
            // Exactly 3 dot-separated segments -> JWT path
            if let Some(verifier) = &self.jwt_verifier {
                match verifier.verify_token(token, &self.metrics).await {
                    Ok(caller) => Ok(caller),
                    Err(err) => {
                        self.metrics.record_refusal("auth");
                        Err(err)
                    }
                }
            } else {
                self.metrics.record_jwt_rejected("not_configured");
                self.metrics.record_refusal("auth");
                Err(GatewayError::Unauthenticated(
                    "OpenBao JWT verifier is not configured".to_owned(),
                ))
            }
        } else {
            match self.store.verify_token(token).await {
                Ok(caller) => Ok(caller),
                Err(err) => {
                    self.metrics.record_refusal("auth");
                    Err(GatewayError::from(err))
                }
            }
        }
    }

    fn verify_admin_bearer(&self, headers: &HeaderMap) -> bool {
        let Some(expected) = self.admin_token_hash else {
            return false;
        };
        let Some(token) = extract_bearer_token(headers) else {
            return false;
        };
        let candidate: [u8; 32] = Sha256::digest(token.as_bytes()).into();
        bool::from(candidate.ct_eq(&expected))
    }

    fn authorize_token_minter(
        &self,
        headers: &HeaderMap,
        extensions: &Extensions,
    ) -> Result<String, GatewayError> {
        if self.verify_admin_bearer(headers) {
            return Ok("admin:bootstrap".to_owned());
        }
        if let Some(spiffe) = extensions.get::<VerifiedClientSpiffe>() {
            if self
                .config
                .spiffe_allowed_sans
                .iter()
                .any(|allowed| allowed == &spiffe.san)
            {
                return Ok(spiffe.san.clone());
            }
            self.metrics.record_refusal("auth");
            return Err(GatewayError::AccessDenied(format!(
                "SPIFFE identity '{}' is not allowlisted for token minting",
                spiffe.san
            )));
        }
        self.metrics.record_refusal("auth");
        Err(GatewayError::Unauthenticated(
            "SPIFFE mTLS client certificate or admin credential required".to_owned(),
        ))
    }

    fn authorize_admin(&self, headers: &HeaderMap) -> Result<(), GatewayError> {
        if self.verify_admin_bearer(headers) {
            return Ok(());
        }
        self.metrics.record_refusal("auth");
        Err(GatewayError::Unauthenticated(
            "admin credential required".to_owned(),
        ))
    }

    /// Record an explicit refusal when a caller attempts to inject forged identity fields.
    pub async fn record_forged_field_refusal(
        &self,
        caller: &CallerIdentity,
        trace_id: &str,
        op: &str,
    ) {
        self.metrics.record_op(op);
        self.metrics.record_refusal(op);
        let run_id = caller.run_id.as_deref().unwrap_or("default");
        let _ = sqlx::query(
            r#"
            INSERT INTO audit_log (
                trace_id, op, principal, role, run_id, bank_id,
                outcome, error_code, entry_key, query_text, sources
            )
            VALUES ($1, $2, $3, $4, $5, NULL, 'refused', 'access-denied', NULL, NULL, '[]'::jsonb)
            "#,
        )
        .bind(trace_id)
        .bind(op)
        .bind(&caller.principal)
        .bind(&caller.role)
        .bind(run_id)
        .execute(self.store.pool())
        .await;
        let _ = sqlx::query(
            r#"
            INSERT INTO metrics_log (metric, value, op, role, run_id, bank_id)
            VALUES ('memory-refusals', 1.0, $1, $2, $3, NULL)
            "#,
        )
        .bind(op)
        .bind(&caller.role)
        .bind(run_id)
        .execute(self.store.pool())
        .await;
    }

    /// Execute `list-banks` with metrics accounting.
    pub async fn op_list_banks(
        &self,
        caller: &CallerIdentity,
        trace_id: &str,
    ) -> Result<ListBanksResponse, GatewayError> {
        self.metrics.record_op("list-banks");
        self.store
            .list_banks(caller, trace_id)
            .await
            .map_err(GatewayError::from)
    }

    /// Execute `recall`, calling `memory-embed` only for semantic/hybrid query searches.
    pub async fn op_recall(
        &self,
        caller: &CallerIdentity,
        trace_id: &str,
        req: &RecallRequest,
    ) -> Result<RecallResponse, GatewayError> {
        self.metrics.record_op("recall");
        req.validate(&self.store.config().limits)?;

        // Scrub secrets before permission refusals, embedding, or audit logging (INV-8).
        if let Some(key) = req.key.as_deref() {
            memory_store::scrubber::reject_secrets(key)?;
        }
        if let Some(query) = req.query.as_deref() {
            memory_store::scrubber::reject_secrets(query)?;
        }

        // Check bank permissions BEFORE spending CPU on embedding.
        if let Some(banks) = &req.banks {
            for bank in banks {
                if !caller.can_read(bank) {
                    self.metrics.record_refusal("recall");
                    return self
                        .store
                        .recall(caller, trace_id, req, None)
                        .await
                        .map_err(GatewayError::from);
                }
            }
        } else if caller.readable_banks().is_empty() {
            self.metrics.record_refusal("recall");
            return self
                .store
                .recall(caller, trace_id, req, None)
                .await
                .map_err(GatewayError::from);
        }

        let has_key = req
            .key
            .as_deref()
            .is_some_and(|text| !text.trim().is_empty());
        let needs_embed = !has_key
            && matches!(req.mode, RecallMode::Hybrid | RecallMode::Semantic)
            && req
                .query
                .as_deref()
                .is_some_and(|text| !text.trim().is_empty());

        let query_vec = if needs_embed {
            let query_text = req.query.as_deref().unwrap_or_default().trim();
            let started = Instant::now();
            let vec = self.embed.embed_one(query_text).await?;
            let micros = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
            self.metrics.record_embed_micros(micros);
            Some(vec)
        } else {
            None
        };

        let resp = self
            .store
            .recall(caller, trace_id, req, query_vec.as_deref())
            .await
            .map_err(|err| {
                if matches!(
                    err,
                    memory_store::errors::MemoryStoreError::AccessDenied { .. }
                ) {
                    self.metrics.record_refusal("recall");
                }
                GatewayError::from(err)
            })?;

        let bytes: usize = resp.entries.iter().map(|e| e.value.len()).sum();
        self.metrics.record_recall_outcome(resp.found, bytes);
        Ok(resp)
    }

    /// Execute `remember`, validating permissions and secret scrubbing before embedding.
    pub async fn op_remember(
        &self,
        caller: &CallerIdentity,
        trace_id: &str,
        req: &RememberRequest,
    ) -> Result<RememberResponse, GatewayError> {
        self.metrics.record_op("remember");
        req.validate(&self.store.config().limits)?;

        // Scrub secrets before permission refusals, embedding, or audit logging (INV-8).
        memory_store::scrubber::reject_secrets(&req.key)?;
        memory_store::scrubber::reject_secrets(&req.value)?;
        memory_store::scrubber::reject_secrets(&req.source)?;
        memory_store::scrubber::reject_secrets(&req.revision)?;
        if let Some(meta) = &req.metadata {
            memory_store::scrubber::reject_secrets(&meta.to_string())?;
        }

        if !caller.can_write(&req.bank) {
            self.metrics.record_refusal("remember");
            // Delegate to store so audit_log + metrics_log record the refusal cleanly.
            return self
                .store
                .remember(caller, trace_id, req, &[])
                .await
                .map_err(GatewayError::from);
        }

        let embed_input = format!("{} {}", req.key, req.value);
        let started = Instant::now();
        let vec = self.embed.embed_one(&embed_input).await?;
        let micros = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
        self.metrics.record_embed_micros(micros);

        self.store
            .remember(caller, trace_id, req, &vec)
            .await
            .map_err(|err| {
                if matches!(
                    err,
                    memory_store::errors::MemoryStoreError::AccessDenied { .. }
                        | memory_store::errors::MemoryStoreError::TrustConflict { .. }
                ) {
                    self.metrics.record_refusal("remember");
                }
                GatewayError::from(err)
            })
    }

    /// Execute atomic `upsert-supersede`, scrubbing and checking write permissions before embedding.
    pub async fn op_upsert_supersede(
        &self,
        caller: &CallerIdentity,
        trace_id: &str,
        req: &UpsertSupersedeRequest,
    ) -> Result<UpsertSupersedeResponse, GatewayError> {
        self.metrics.record_op("upsert-supersede");
        req.entry.validate(&self.store.config().limits)?;

        memory_store::scrubber::reject_secrets(&req.entry.key)?;
        memory_store::scrubber::reject_secrets(&req.entry.value)?;
        memory_store::scrubber::reject_secrets(&req.entry.source)?;
        memory_store::scrubber::reject_secrets(&req.entry.revision)?;
        if let Some(meta) = &req.entry.metadata {
            memory_store::scrubber::reject_secrets(&meta.to_string())?;
        }
        if let Some(old_key) = req.supersedes.as_deref() {
            memory_store::scrubber::reject_secrets(old_key)?;
        }

        if !caller.can_write(&req.entry.bank) {
            self.metrics.record_refusal("upsert-supersede");
            return self
                .store
                .upsert_and_supersede(caller, trace_id, &req.entry, &[], req.supersedes.as_deref())
                .await
                .map_err(GatewayError::from);
        }

        let embed_input = format!("{} {}", req.entry.key, req.entry.value);
        let started = Instant::now();
        let vec = self.embed.embed_one(&embed_input).await?;
        let micros = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
        self.metrics.record_embed_micros(micros);

        self.store
            .upsert_and_supersede(
                caller,
                trace_id,
                &req.entry,
                &vec,
                req.supersedes.as_deref(),
            )
            .await
            .map_err(|err| {
                if matches!(
                    err,
                    memory_store::errors::MemoryStoreError::AccessDenied { .. }
                        | memory_store::errors::MemoryStoreError::TrustConflict { .. }
                ) {
                    self.metrics.record_refusal("upsert-supersede");
                }
                GatewayError::from(err)
            })
    }

    /// Execute `forget` with metrics accounting.
    pub async fn op_forget(
        &self,
        caller: &CallerIdentity,
        trace_id: &str,
        req: &ForgetRequest,
    ) -> Result<ForgetResponse, GatewayError> {
        self.metrics.record_op("forget");
        self.store
            .forget(caller, trace_id, req)
            .await
            .map_err(|err| {
                if matches!(
                    err,
                    memory_store::errors::MemoryStoreError::AccessDenied { .. }
                ) {
                    self.metrics.record_refusal("forget");
                }
                GatewayError::from(err)
            })
    }

    /// Execute `link` with metrics accounting.
    pub async fn op_link(
        &self,
        caller: &CallerIdentity,
        trace_id: &str,
        req: &LinkRequest,
    ) -> Result<LinkResponse, GatewayError> {
        self.metrics.record_op("link");
        self.store.link(caller, trace_id, req).await.map_err(|err| {
            if matches!(
                err,
                memory_store::errors::MemoryStoreError::AccessDenied { .. }
                    | memory_store::errors::MemoryStoreError::TrustConflict { .. }
            ) {
                self.metrics.record_refusal("link");
            }
            GatewayError::from(err)
        })
    }
}

/// Build the physically separate sandbox router (`:8444`): ONLY `/mcp` and `/healthz` exist.
///
/// Zero admin, token-minting, bank-provisioning, inspect, or promotion routes are compiled in.
pub fn build_sandbox_router(state: GatewayState) -> Router {
    let body_limit = state.config.max_body_bytes;
    Router::new()
        .route("/mcp", post(mcp::handle_mcp))
        .route("/healthz", get(handle_healthz))
        .layer(DefaultBodyLimit::max(body_limit))
        .with_state(state)
}

/// Build the human/admin router (`:8443`): `/mcp`, `/v2/*`, `/metrics`, and `/healthz`.
pub fn build_human_router(state: GatewayState) -> Router {
    let body_limit = state.config.max_body_bytes;
    Router::new()
        .route("/mcp", post(mcp::handle_mcp))
        .route("/healthz", get(handle_healthz))
        .route("/metrics", get(handle_prometheus_metrics))
        .route("/v2/banks", get(handle_list_banks).post(handle_ensure_bank))
        .route("/v2/entries", get(handle_list_entries))
        .route("/v2/recall", post(handle_recall))
        .route("/v2/remember", post(handle_remember))
        .route("/v2/upsert-supersede", post(handle_upsert_supersede))
        .route("/v2/forget", post(handle_forget))
        .route("/v2/link", post(handle_link))
        .route("/v2/tokens", post(handle_mint_token))
        .route("/v2/tokens/{id}", delete(handle_revoke_token))
        .route("/v2/tokens/run/{run_id}", delete(handle_sweep_run_tokens))
        .route("/v2/inspect/{run_id}", get(handle_inspect_run))
        .route("/v2/metrics", get(handle_metrics_json))
        .route("/v2/promote", post(handle_promote))
        .layer(DefaultBodyLimit::max(body_limit))
        .with_state(state)
}

async fn handle_healthz(State(state): State<GatewayState>) -> Response {
    match sqlx::query_scalar::<_, i32>("SELECT 1")
        .fetch_one(state.store.pool())
        .await
    {
        Ok(_) => (StatusCode::OK, Json(serde_json::json!({ "status": "ok" }))).into_response(),
        Err(err) => {
            tracing::error!(error = %err, "database health check failed");
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({ "status": "unhealthy" })),
            )
                .into_response()
        }
    }
}

async fn handle_prometheus_metrics(
    State(state): State<GatewayState>,
) -> ([(axum::http::HeaderName, &'static str); 1], String) {
    (
        [(CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")],
        state.metrics.render_prometheus(),
    )
}

async fn handle_list_banks(
    State(state): State<GatewayState>,
    headers: HeaderMap,
) -> Result<Response, GatewayError> {
    let trace_id = extract_or_mint_trace_id(&headers);
    let caller = state.authenticate_bearer(&headers).await?;
    let resp = state.op_list_banks(&caller, &trace_id).await?;
    Ok(with_trace(
        (StatusCode::OK, Json(resp)).into_response(),
        &trace_id,
    ))
}

async fn handle_list_entries(
    State(state): State<GatewayState>,
    headers: HeaderMap,
    Query(query): Query<ListEntriesQuery>,
) -> Result<Response, GatewayError> {
    let trace_id = extract_or_mint_trace_id(&headers);
    let caller = state.authenticate_bearer(&headers).await?;
    state.metrics.record_op("list-entries");
    let entries = state
        .store
        .list_bank_entries(
            &caller,
            &trace_id,
            &query.bank,
            query.include_superseded,
            query.limit,
            query.offset,
        )
        .await
        .map_err(|err| {
            if matches!(
                err,
                memory_store::errors::MemoryStoreError::AccessDenied { .. }
            ) {
                state.metrics.record_refusal("list-entries");
            }
            GatewayError::from(err)
        })?;
    Ok(with_trace(
        (
            StatusCode::OK,
            Json(serde_json::json!({
                "bank": query.bank,
                "entries": entries,
            })),
        )
            .into_response(),
        &trace_id,
    ))
}

async fn handle_ensure_bank(
    State(state): State<GatewayState>,
    headers: HeaderMap,
    Json(req): Json<EnsureBankRequest>,
) -> Result<Response, GatewayError> {
    let trace_id = extract_or_mint_trace_id(&headers);
    state.authorize_admin(&headers)?;
    state
        .store
        .ensure_bank(&req.bank, req.tier, req.default_ttl_sec)
        .await?;
    Ok(with_trace(
        (
            StatusCode::CREATED,
            Json(serde_json::json!({ "bank": req.bank, "tier": req.tier })),
        )
            .into_response(),
        &trace_id,
    ))
}

async fn handle_recall(
    State(state): State<GatewayState>,
    headers: HeaderMap,
    Json(raw): Json<Value>,
) -> Result<Response, GatewayError> {
    let trace_id = extract_or_mint_trace_id(&headers);
    let caller = state.authenticate_bearer(&headers).await?;
    if has_forged_identity_fields(&raw) {
        state
            .record_forged_field_refusal(&caller, &trace_id, "recall")
            .await;
        return Err(GatewayError::AccessDenied(
            "caller-supplied role or trust_tier fields are forbidden".to_owned(),
        ));
    }
    let req: RecallRequest =
        serde_json::from_value(raw).map_err(|e| GatewayError::InvalidInput(e.to_string()))?;
    let resp = state.op_recall(&caller, &trace_id, &req).await?;
    Ok(with_trace(
        (StatusCode::OK, Json(resp)).into_response(),
        &trace_id,
    ))
}

async fn handle_remember(
    State(state): State<GatewayState>,
    headers: HeaderMap,
    Json(raw): Json<Value>,
) -> Result<Response, GatewayError> {
    let trace_id = extract_or_mint_trace_id(&headers);
    let caller = state.authenticate_bearer(&headers).await?;
    if has_forged_identity_fields(&raw) {
        state
            .record_forged_field_refusal(&caller, &trace_id, "remember")
            .await;
        return Err(GatewayError::AccessDenied(
            "caller-supplied role or trust_tier fields are forbidden".to_owned(),
        ));
    }
    let req: RememberRequest =
        serde_json::from_value(raw).map_err(|e| GatewayError::InvalidInput(e.to_string()))?;
    let resp = state.op_remember(&caller, &trace_id, &req).await?;
    Ok(with_trace(
        (StatusCode::OK, Json(resp)).into_response(),
        &trace_id,
    ))
}

async fn handle_upsert_supersede(
    State(state): State<GatewayState>,
    headers: HeaderMap,
    Json(raw): Json<Value>,
) -> Result<Response, GatewayError> {
    let trace_id = extract_or_mint_trace_id(&headers);
    let caller = state.authenticate_bearer(&headers).await?;
    let forged_nested = raw.get("entry").is_some_and(has_forged_identity_fields);
    if has_forged_identity_fields(&raw) || forged_nested {
        state
            .record_forged_field_refusal(&caller, &trace_id, "upsert-supersede")
            .await;
        return Err(GatewayError::AccessDenied(
            "caller-supplied role or trust_tier fields are forbidden".to_owned(),
        ));
    }
    let req: UpsertSupersedeRequest =
        serde_json::from_value(raw).map_err(|e| GatewayError::InvalidInput(e.to_string()))?;
    let resp = state.op_upsert_supersede(&caller, &trace_id, &req).await?;
    Ok(with_trace(
        (StatusCode::OK, Json(resp)).into_response(),
        &trace_id,
    ))
}

async fn handle_forget(
    State(state): State<GatewayState>,
    headers: HeaderMap,
    Json(raw): Json<Value>,
) -> Result<Response, GatewayError> {
    let trace_id = extract_or_mint_trace_id(&headers);
    let caller = state.authenticate_bearer(&headers).await?;
    if has_forged_identity_fields(&raw) {
        state
            .record_forged_field_refusal(&caller, &trace_id, "forget")
            .await;
        return Err(GatewayError::AccessDenied(
            "caller-supplied role or trust_tier fields are forbidden".to_owned(),
        ));
    }
    let req: ForgetRequest =
        serde_json::from_value(raw).map_err(|e| GatewayError::InvalidInput(e.to_string()))?;
    let resp = state.op_forget(&caller, &trace_id, &req).await?;
    Ok(with_trace(
        (StatusCode::OK, Json(resp)).into_response(),
        &trace_id,
    ))
}

async fn handle_link(
    State(state): State<GatewayState>,
    headers: HeaderMap,
    Json(raw): Json<Value>,
) -> Result<Response, GatewayError> {
    let trace_id = extract_or_mint_trace_id(&headers);
    let caller = state.authenticate_bearer(&headers).await?;
    if has_forged_identity_fields(&raw) {
        state
            .record_forged_field_refusal(&caller, &trace_id, "link")
            .await;
        return Err(GatewayError::AccessDenied(
            "caller-supplied role or trust_tier fields are forbidden".to_owned(),
        ));
    }
    let req: LinkRequest =
        serde_json::from_value(raw).map_err(|e| GatewayError::InvalidInput(e.to_string()))?;
    let resp = state.op_link(&caller, &trace_id, &req).await?;
    Ok(with_trace(
        (StatusCode::OK, Json(resp)).into_response(),
        &trace_id,
    ))
}

async fn handle_mint_token(
    State(state): State<GatewayState>,
    headers: HeaderMap,
    extensions: Extensions,
    Json(req): Json<MintTokenRequest>,
) -> Result<Response, GatewayError> {
    let trace_id = extract_or_mint_trace_id(&headers);
    let minter = state.authorize_token_minter(&headers, &extensions)?;
    if req.ttl_secs <= 0 || req.ttl_secs > 86_400 {
        return Err(GatewayError::InvalidInput(
            "ttl_secs must be between 1 and 86400".to_owned(),
        ));
    }
    if req.principal.trim().is_empty() || req.role.trim().is_empty() {
        return Err(GatewayError::InvalidInput(
            "principal and role must be non-empty".to_owned(),
        ));
    }

    // Non-admin SPIFFE runners can only mint Untrusted tokens for sandbox guests (INV-5).
    let effective_trust = if minter == "admin:bootstrap" {
        req.trust_stamp
    } else {
        TrustTier::Untrusted
    };

    let expires_at = Utc::now() + Duration::seconds(req.ttl_secs);
    let minted = state
        .store
        .mint_token(&MintTokenSpec {
            principal: req.principal,
            role: req.role,
            mounts: req.mounts,
            trust_stamp: effective_trust,
            run_id: req.run_id,
            expires_at,
        })
        .await?;

    tracing::info!(
        %trace_id,
        %minter,
        token_id = %minted.token_id,
        "minted scoped memory bearer token"
    );

    Ok(with_trace(
        (
            StatusCode::CREATED,
            Json(MintTokenResponse {
                token_id: minted.token_id,
                bearer_token: minted.bearer_token,
                expires_at: minted.expires_at,
            }),
        )
            .into_response(),
        &trace_id,
    ))
}

async fn handle_revoke_token(
    State(state): State<GatewayState>,
    headers: HeaderMap,
    extensions: Extensions,
    AxumPath(token_id): AxumPath<Uuid>,
) -> Result<Response, GatewayError> {
    let trace_id = extract_or_mint_trace_id(&headers);
    let _minter = state.authorize_token_minter(&headers, &extensions)?;
    let revoked = state.store.revoke_token(token_id).await?;
    Ok(with_trace(
        (
            StatusCode::OK,
            Json(serde_json::json!({ "token_id": token_id, "revoked": revoked })),
        )
            .into_response(),
        &trace_id,
    ))
}

async fn handle_sweep_run_tokens(
    State(state): State<GatewayState>,
    headers: HeaderMap,
    extensions: Extensions,
    AxumPath(run_id): AxumPath<String>,
) -> Result<Response, GatewayError> {
    let trace_id = extract_or_mint_trace_id(&headers);
    let _minter = state.authorize_token_minter(&headers, &extensions)?;
    let revoked_count = state.store.sweep_run_tokens(&run_id).await?;
    Ok(with_trace(
        (
            StatusCode::OK,
            Json(serde_json::json!({ "run_id": run_id, "revoked_count": revoked_count })),
        )
            .into_response(),
        &trace_id,
    ))
}

async fn handle_inspect_run(
    State(state): State<GatewayState>,
    headers: HeaderMap,
    AxumPath(run_id): AxumPath<String>,
) -> Result<Response, GatewayError> {
    let trace_id = extract_or_mint_trace_id(&headers);
    if !state.verify_admin_bearer(&headers) {
        let _caller = state.authenticate_bearer(&headers).await?;
    }
    let records = state.store.inspect_run(&run_id).await?;
    Ok(with_trace(
        (StatusCode::OK, Json(records)).into_response(),
        &trace_id,
    ))
}

async fn handle_metrics_json(
    State(state): State<GatewayState>,
    headers: HeaderMap,
    Query(query): Query<MetricsQuery>,
) -> Result<Response, GatewayError> {
    let trace_id = extract_or_mint_trace_id(&headers);
    if !state.verify_admin_bearer(&headers) {
        let _caller = state.authenticate_bearer(&headers).await?;
    }
    let records = state.store.metrics_run(query.run_id.as_deref()).await?;
    Ok(with_trace(
        (StatusCode::OK, Json(records)).into_response(),
        &trace_id,
    ))
}

async fn handle_promote(
    State(state): State<GatewayState>,
    headers: HeaderMap,
    Json(req): Json<PromoteRequest>,
) -> Result<Response, GatewayError> {
    let trace_id = extract_or_mint_trace_id(&headers);
    state.authorize_admin(&headers)?;

    let admin_reader = CallerIdentity {
        principal: "admin:promote".to_owned(),
        role: "approver".to_owned(),
        trust_stamp: req.target_trust,
        run_id: Some(format!("promote-{trace_id}")),
        mounts: vec![
            BankMount {
                bank: req.from_bank.clone(),
                mode: MountMode::Ro,
            },
            BankMount {
                bank: req.to_bank.clone(),
                mode: MountMode::Rw,
            },
        ],
    };

    let source_entries = state
        .store
        .recall(
            &admin_reader,
            &trace_id,
            &RecallRequest {
                run_id: admin_reader.run_id.clone(),
                key: Some(req.from_key.clone()),
                query: None,
                banks: Some(vec![req.from_bank.clone()]),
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
        .await?;

    let Some(entry) = source_entries.entries.into_iter().next() else {
        return Err(GatewayError::NotFound(format!(
            "{}:{}",
            req.from_bank, req.from_key
        )));
    };

    let promoted = state
        .op_remember(
            &admin_reader,
            &trace_id,
            &RememberRequest {
                run_id: admin_reader.run_id.clone(),
                bank: req.to_bank,
                key: req.to_key,
                value: entry.value,
                kind: if entry.kind == EntryKind::Observation {
                    EntryKind::Fact
                } else {
                    entry.kind
                },
                source: req.source,
                revision: req.revision,
                metadata: None,
                valid_from: None,
                valid_to: None,
                superseded_by: None,
            },
        )
        .await?;

    Ok(with_trace(
        (StatusCode::OK, Json(promoted)).into_response(),
        &trace_id,
    ))
}

/// Extract caller-supplied `X-Trace-Id` (if safe printable ASCII) or mint a fresh UUIDv4.
#[must_use]
pub fn extract_or_mint_trace_id(headers: &HeaderMap) -> String {
    headers
        .get("x-trace-id")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| {
            !s.is_empty()
                && s.len() <= 128
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':'))
        })
        .map(str::to_owned)
        .unwrap_or_else(|| Uuid::new_v4().to_string())
}

/// Detect whether a raw JSON object contains forbidden caller-asserted identity fields (`role` / `trust_tier`).
#[must_use]
pub fn has_forged_identity_fields(value: &Value) -> bool {
    value
        .as_object()
        .is_some_and(|map| map.contains_key("role") || map.contains_key("trust_tier"))
}

fn extract_bearer_token(headers: &HeaderMap) -> Option<&str> {
    let raw = headers.get(AUTHORIZATION)?.to_str().ok()?.trim();
    let token = raw.strip_prefix("Bearer ")?.trim();
    if token.is_empty() { None } else { Some(token) }
}

fn with_trace(mut resp: Response, trace_id: &str) -> Response {
    if let Ok(val) = HeaderValue::from_str(trace_id) {
        resp.headers_mut().insert("x-trace-id", val);
    }
    resp
}
