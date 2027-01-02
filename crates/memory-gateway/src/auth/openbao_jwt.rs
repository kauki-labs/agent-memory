//! OpenBao Ed25519 JWT verification and revocation cache for Memory Seam v2.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use base64::Engine;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use ed25519_dalek::{Signature, VerifyingKey};
use memory_proto::{BankMount, CallerIdentity, MountMode, TrustTier};
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;
use zeroize::Zeroizing;

use crate::errors::GatewayError;
use crate::metrics::GatewayMetrics;

/// Default OpenBao projected service account token path.
pub const DEFAULT_OPENBAO_SA_TOKEN_FILE: &str = "/var/run/secrets/openbao/token";

/// Default OpenBao Kubernetes authentication role.
pub const DEFAULT_OPENBAO_K8S_ROLE: &str = "memory-gateway";

/// Default OpenBao Kubernetes authentication engine mount path.
pub const DEFAULT_OPENBAO_K8S_MOUNT: &str = "kubernetes";

/// Default OpenBao Transit secrets engine mount.
pub const DEFAULT_OPENBAO_TRANSIT_MOUNT: &str = "transit";

/// Default OpenBao Transit key name for memory token signing.
pub const DEFAULT_OPENBAO_TRANSIT_KEY: &str = "memory-token";

/// Default OpenBao KV v2 secrets engine mount for revocations.
pub const DEFAULT_OPENBAO_BROKER_MOUNT: &str = "broker";

/// Default OpenBao KV v2 path prefix for revocations metadata.
pub const DEFAULT_OPENBAO_REVOCATIONS_PREFIX: &str = "revocations/memory";

/// Default polling interval in seconds for OpenBao revocation list sync.
pub const DEFAULT_REVOCATION_POLL_SECS: u64 = 2;

/// Default maximum allowed staleness in seconds before failing closed with 503.
pub const DEFAULT_REVOCATION_MAX_STALE_SECS: u64 = 15;

/// Configuration for OpenBao Ed25519 JWT verification and background revocation polling.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenBaoJwtConfig {
    /// OpenBao base URL (must be `https://`, except loopback in tests).
    pub openbao_addr: String,
    /// Optional host override for DNS resolution while preserving TLS SNI and Host verification.
    pub openbao_resolve_host: Option<String>,
    /// Optional CA bundle path for verified TLS to OpenBao.
    pub openbao_ca_file: Option<PathBuf>,
    /// Projected K8s SA token path for Kubernetes auth login.
    pub openbao_sa_token_file: PathBuf,
    /// Kubernetes authentication role name.
    pub openbao_k8s_role: String,
    /// Kubernetes authentication engine mount path (default "kubernetes").
    pub openbao_k8s_mount: String,
    /// Transit secrets engine mount name.
    pub openbao_transit_mount: String,
    /// Transit key name for memory token signing.
    pub openbao_transit_key: String,
    /// Broker KV v2 secrets engine mount name.
    pub openbao_broker_mount: String,
    /// Broker KV v2 prefix for revocations metadata.
    pub openbao_revocations_prefix: String,
    /// Polling interval in seconds for syncing revocations.
    pub revocation_poll_secs: u64,
    /// Maximum allowed staleness in seconds before failing closed.
    pub revocation_max_stale_secs: u64,
}

impl OpenBaoJwtConfig {
    /// Create a standard configuration for OpenBao JWT verification.
    #[must_use]
    pub fn new(openbao_addr: impl Into<String>) -> Self {
        Self {
            openbao_addr: openbao_addr.into(),
            openbao_resolve_host: None,
            openbao_ca_file: None,
            openbao_sa_token_file: PathBuf::from(DEFAULT_OPENBAO_SA_TOKEN_FILE),
            openbao_k8s_role: DEFAULT_OPENBAO_K8S_ROLE.to_owned(),
            openbao_k8s_mount: DEFAULT_OPENBAO_K8S_MOUNT.to_owned(),
            openbao_transit_mount: DEFAULT_OPENBAO_TRANSIT_MOUNT.to_owned(),
            openbao_transit_key: DEFAULT_OPENBAO_TRANSIT_KEY.to_owned(),
            openbao_broker_mount: DEFAULT_OPENBAO_BROKER_MOUNT.to_owned(),
            openbao_revocations_prefix: DEFAULT_OPENBAO_REVOCATIONS_PREFIX.to_owned(),
            revocation_poll_secs: DEFAULT_REVOCATION_POLL_SECS,
            revocation_max_stale_secs: DEFAULT_REVOCATION_MAX_STALE_SECS,
        }
    }
}

/// A single bank mount requested inside an OpenBao JWT payload.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct MemoryMountClaim {
    /// Target bank identifier.
    pub bank: String,
    /// Mount access mode (`ro` or `rw`).
    pub mode: String,
}

/// Parsed payload claims from an OpenBao memory token JWT.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct OpenBaoMemoryJwtClaims {
    /// Issuer (must be `openbao:memory-token`).
    pub iss: String,
    /// Audience (must be `memory-sandbox`).
    pub aud: String,
    /// Subject SPIFFE ID (`spiffe://kauki.xyz/runner/...`).
    pub sub: String,
    /// Unique token identifier checked against revocation set.
    pub jti: String,
    /// Mandatory trust stamp (must be `untrusted`).
    pub trust_stamp: String,
    /// Non-empty set of mounted banks.
    pub mounts: Vec<MemoryMountClaim>,
    /// Optional run identifier for tracing and telemetry.
    #[serde(default)]
    pub run_id: Option<String>,
    /// Issued-at timestamp in epoch seconds.
    pub iat: i64,
    /// Expiration timestamp in epoch seconds.
    pub exp: i64,
    /// Optional not-before timestamp in epoch seconds.
    #[serde(default)]
    pub nbf: Option<u64>,
}

#[derive(Debug, Clone, Deserialize)]
struct JwtHeader {
    alg: String,
    #[serde(default)]
    typ: Option<String>,
    #[serde(default)]
    kid: Option<String>,
    #[serde(default)]
    crit: Option<serde_json::Value>,
}

#[derive(Clone)]
struct ClientTokenInfo {
    token: Zeroizing<String>,
    expires_at: Instant,
}

impl std::fmt::Debug for ClientTokenInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClientTokenInfo")
            .field("token", &"[REDACTED]")
            .field("expires_at", &self.expires_at)
            .finish()
    }
}

#[derive(Debug, Default)]
struct RevocationState {
    revoked: HashSet<String>,
    last_sync: Option<Instant>,
}

/// Custom DNS resolver overriding resolution for target host while preserving TLS SNI and Host header.
#[derive(Debug, Clone)]
pub struct HostOverrideResolver {
    target_host: String,
    resolve_host: String,
    require_loopback: bool,
}

impl HostOverrideResolver {
    /// Create a resolver that maps `target_host` to `resolve_host`.
    #[must_use]
    pub fn new(target_host: impl Into<String>, resolve_host: impl Into<String>) -> Self {
        Self {
            target_host: target_host.into(),
            resolve_host: resolve_host.into(),
            require_loopback: false,
        }
    }

    /// Enforce that all resolved addresses are loopback (used for plaintext `http://` targets).
    #[must_use]
    pub const fn with_require_loopback(mut self, require_loopback: bool) -> Self {
        self.require_loopback = require_loopback;
        self
    }
}

impl reqwest::dns::Resolve for HostOverrideResolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        let host = if name.as_str().eq_ignore_ascii_case(&self.target_host) {
            self.resolve_host.clone()
        } else {
            name.as_str().to_owned()
        };
        let require_loopback = self.require_loopback;

        Box::pin(async move {
            let addrs: Vec<std::net::SocketAddr> = tokio::net::lookup_host((host, 0))
                .await
                .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?
                .collect();
            if require_loopback && (addrs.is_empty() || !addrs.iter().all(|a| a.ip().is_loopback()))
            {
                return Err(Box::new(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "http:// OPENBAO_RESOLVE_HOST must resolve exclusively to loopback addresses",
                ))
                    as Box<dyn std::error::Error + Send + Sync>);
            }
            let boxed: reqwest::dns::Addrs = Box::new(addrs.into_iter());
            Ok(boxed)
        })
    }
}

/// Verifier and revocation cache for OpenBao-minted Ed25519 JWTs.
pub struct OpenBaoJwtVerifier {
    config: OpenBaoJwtConfig,
    client: reqwest::Client,
    keys: Arc<RwLock<HashMap<String, VerifyingKey>>>,
    last_key_refresh: Arc<Mutex<Option<Instant>>>,
    refresh_lock: Arc<tokio::sync::Mutex<()>>,
    login_lock: Arc<tokio::sync::Mutex<()>>,
    revocation_state: Arc<RwLock<RevocationState>>,
    client_token: Arc<RwLock<Option<ClientTokenInfo>>>,
    initial_client_token: Option<Zeroizing<String>>,
    shutdown: CancellationToken,
}

impl std::fmt::Debug for OpenBaoJwtVerifier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenBaoJwtVerifier")
            .field("config", &self.config)
            .field("client_token", &"[REDACTED]")
            .finish()
    }
}

impl OpenBaoJwtVerifier {
    /// Construct a verifier with optional pre-injected client token for tests.
    pub async fn new(
        config: OpenBaoJwtConfig,
        client_token: Option<String>,
    ) -> Result<Self, GatewayError> {
        let mut client_builder = reqwest::Client::builder()
            .timeout(Duration::from_secs(10))
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy();

        if let Some(ref ca_file) = config.openbao_ca_file {
            let pem_bytes = std::fs::read(ca_file).map_err(|e| {
                GatewayError::InvalidInput(format!(
                    "failed to read OPENBAO_CA_FILE '{ca_file:?}': {e}"
                ))
            })?;
            let cert = reqwest::Certificate::from_pem(&pem_bytes).map_err(|e| {
                GatewayError::InvalidInput(format!(
                    "failed to parse OPENBAO_CA_FILE '{ca_file:?}': {e}"
                ))
            })?;
            client_builder = client_builder.add_root_certificate(cert);
        }

        if let Some(ref resolve_host) = config.openbao_resolve_host {
            let parsed_addr = url::Url::parse(&config.openbao_addr).map_err(|e| {
                GatewayError::InvalidInput(format!(
                    "invalid OPENBAO_ADDR '{}': {e}",
                    config.openbao_addr
                ))
            })?;
            let target_host = parsed_addr
                .host_str()
                .ok_or_else(|| {
                    GatewayError::InvalidInput(format!(
                        "OPENBAO_ADDR '{}' missing host",
                        config.openbao_addr
                    ))
                })?
                .to_owned();
            client_builder = client_builder.dns_resolver(Arc::new(
                HostOverrideResolver::new(target_host, resolve_host.clone())
                    .with_require_loopback(parsed_addr.scheme() == "http"),
            ));
        }

        let client = client_builder.build().map_err(|e| {
            GatewayError::BackendUnavailable(format!("failed to build reqwest client: {e}"))
        })?;

        let initial_token = client_token.map(Zeroizing::new);
        let verifier = Self {
            config,
            client,
            keys: Arc::new(RwLock::new(HashMap::new())),
            last_key_refresh: Arc::new(Mutex::new(None)),
            refresh_lock: Arc::new(tokio::sync::Mutex::new(())),
            login_lock: Arc::new(tokio::sync::Mutex::new(())),
            revocation_state: Arc::new(RwLock::new(RevocationState::default())),
            client_token: Arc::new(RwLock::new(initial_token.as_ref().map(|tok| {
                ClientTokenInfo {
                    token: tok.clone(),
                    expires_at: Instant::now() + Duration::from_secs(3600),
                }
            }))),
            initial_client_token: initial_token,
            shutdown: CancellationToken::new(),
        };

        Ok(verifier)
    }

    /// Return reference to verifier config.
    #[must_use]
    pub fn config(&self) -> &OpenBaoJwtConfig {
        &self.config
    }

    /// Obtain a valid OpenBao client token, logging in via K8s auth if necessary.
    async fn get_client_token(&self) -> Result<Zeroizing<String>, GatewayError> {
        if let Some(ref initial) = self.initial_client_token {
            return Ok(initial.clone());
        }

        {
            let guard = self.client_token.read().unwrap();
            if let Some(ref info) = *guard
                && Instant::now() + Duration::from_secs(30) < info.expires_at
            {
                return Ok(info.token.clone());
            }
        }

        let _guard = self.login_lock.lock().await;

        // Re-check after acquiring login lock to eliminate thundering-herd logins
        {
            let guard = self.client_token.read().unwrap();
            if let Some(ref info) = *guard
                && Instant::now() + Duration::from_secs(30) < info.expires_at
            {
                return Ok(info.token.clone());
            }
        }

        let sa_token =
            std::fs::read_to_string(&self.config.openbao_sa_token_file).map_err(|e| {
                GatewayError::BackendUnavailable(format!(
                    "failed to read projected K8s SA token from '{:?}': {e}",
                    self.config.openbao_sa_token_file
                ))
            })?;
        let sa_token = Zeroizing::new(sa_token);

        let login_url = format!(
            "{}/v1/auth/{}/login",
            self.config.openbao_addr, self.config.openbao_k8s_mount
        );
        let resp = self
            .client
            .post(&login_url)
            .json(&serde_json::json!({
                "role": self.config.openbao_k8s_role,
                "jwt": sa_token.trim()
            }))
            .send()
            .await
            .map_err(|e| {
                GatewayError::BackendUnavailable(format!(
                    "OpenBao K8s login transport failure: {e}"
                ))
            })?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(GatewayError::BackendUnavailable(format!(
                "OpenBao K8s login rejected with {status}: {body}"
            )));
        }

        let val: serde_json::Value = resp.json().await.map_err(|e| {
            GatewayError::BackendUnavailable(format!("failed to parse OpenBao login JSON: {e}"))
        })?;

        let token_str = val["auth"]["client_token"].as_str().ok_or_else(|| {
            GatewayError::BackendUnavailable("OpenBao login missing auth.client_token".to_owned())
        })?;
        let token = Zeroizing::new(token_str.to_owned());

        let lease_duration = val["auth"]["lease_duration"].as_u64().unwrap_or(3600);
        let expires_at = Instant::now() + Duration::from_secs((lease_duration * 4) / 5);

        let mut guard = self.client_token.write().unwrap();
        *guard = Some(ClientTokenInfo {
            token: token.clone(),
            expires_at,
        });

        Ok(token)
    }

    /// Refresh Transit public keys from OpenBao.
    pub async fn refresh_keys(&self) -> Result<(), GatewayError> {
        self.refresh_keys_internal(true, None).await
    }

    /// Reset key refresh rate-limiting cooldown.
    pub fn reset_key_refresh_cooldown(&self) {
        let mut guard = self.last_key_refresh.lock().unwrap();
        *guard = None;
    }

    async fn refresh_keys_internal(
        &self,
        force: bool,
        requested_kid: Option<&str>,
    ) -> Result<(), GatewayError> {
        let _guard = self.refresh_lock.lock().await;

        if let Some(kid) = requested_kid
            && self.keys.read().unwrap().contains_key(kid)
        {
            return Ok(());
        }

        {
            let mut last_refresh = self.last_key_refresh.lock().unwrap();
            let now = Instant::now();
            if !force
                && let Some(prev) = *last_refresh
                && now.duration_since(prev) < Duration::from_secs(10)
            {
                return Ok(());
            }
            *last_refresh = Some(now);
        }

        let token = self.get_client_token().await?;
        let keys_url = format!(
            "{}/v1/{}/keys/{}",
            self.config.openbao_addr,
            self.config.openbao_transit_mount,
            self.config.openbao_transit_key
        );

        let resp = self
            .client
            .get(&keys_url)
            .header("X-Vault-Token", token.as_str())
            .send()
            .await
            .map_err(|e| {
                GatewayError::BackendUnavailable(format!(
                    "OpenBao transit keys transport failure: {e}"
                ))
            })?;

        if resp.status() == reqwest::StatusCode::FORBIDDEN
            || resp.status() == reqwest::StatusCode::UNAUTHORIZED
        {
            if self.initial_client_token.is_none() {
                let mut guard = self.client_token.write().unwrap();
                *guard = None;
            }
            return Err(GatewayError::BackendUnavailable(
                "OpenBao transit keys returned 401/403".to_owned(),
            ));
        }

        if !resp.status().is_success() {
            return Err(GatewayError::BackendUnavailable(format!(
                "OpenBao transit keys returned status {}",
                resp.status()
            )));
        }

        let val: serde_json::Value = resp.json().await.map_err(|e| {
            GatewayError::BackendUnavailable(format!(
                "failed to parse OpenBao transit keys JSON: {e}"
            ))
        })?;

        let Some(keys_map) = val["data"]["keys"].as_object() else {
            return Err(GatewayError::BackendUnavailable(
                "OpenBao transit keys missing data.keys map".to_owned(),
            ));
        };

        let mut parsed_keys = HashMap::new();
        for (k, v) in keys_map {
            let Some(pubkey_str) = v["public_key"].as_str() else {
                continue;
            };
            match parse_ed25519_public_key(pubkey_str) {
                Ok(vk) => {
                    let normalized_kid = if k.starts_with('v') {
                        k.to_owned()
                    } else {
                        format!("v{k}")
                    };
                    parsed_keys.insert(normalized_kid, vk);
                }
                Err(err) => {
                    tracing::warn!(key = %k, error = %err, "failed to parse transit public key");
                }
            }
        }

        {
            let mut guard = self.keys.write().unwrap();
            *guard = parsed_keys;
        }

        Ok(())
    }

    /// Sync revocations from OpenBao broker KV v2 metadata endpoint.
    pub async fn sync_revocations_once(
        &self,
        metrics: &GatewayMetrics,
    ) -> Result<(), GatewayError> {
        let token = match self.get_client_token().await {
            Ok(tok) => tok,
            Err(e) => {
                let age = self
                    .revocation_state
                    .read()
                    .unwrap()
                    .last_sync
                    .map(|i| i.elapsed().as_secs_f64())
                    .unwrap_or(999.0);
                metrics.set_revocation_cache_age_seconds(age);
                return Err(e);
            }
        };

        let revocations_url = format!(
            "{}/v1/{}/metadata/{}?list=true",
            self.config.openbao_addr,
            self.config.openbao_broker_mount,
            self.config.openbao_revocations_prefix.trim_matches('/')
        );

        let req = self
            .client
            .get(&revocations_url)
            .header("X-Vault-Token", token.as_str());

        let resp = match req.send().await {
            Ok(r) => r,
            Err(e) => {
                tracing::warn!(error = %e, "OpenBao revocation sync transport failure");
                let age = self
                    .revocation_state
                    .read()
                    .unwrap()
                    .last_sync
                    .map(|i| i.elapsed().as_secs_f64())
                    .unwrap_or(999.0);
                metrics.set_revocation_cache_age_seconds(age);
                return Err(GatewayError::BackendUnavailable(format!(
                    "revocation sync transport failure: {e}"
                )));
            }
        };

        match resp.status() {
            reqwest::StatusCode::NOT_FOUND => {
                // INV-7: 404 represents an empty revocation list.
                let mut state = self.revocation_state.write().unwrap();
                state.revoked.clear();
                state.last_sync = Some(Instant::now());
                metrics.set_revocation_cache_age_seconds(0.0);
                Ok(())
            }
            reqwest::StatusCode::OK => {
                let val: serde_json::Value = match resp.json().await {
                    Ok(v) => v,
                    Err(e) => {
                        tracing::warn!(error = %e, "failed to parse revocation sync JSON");
                        let age = self
                            .revocation_state
                            .read()
                            .unwrap()
                            .last_sync
                            .map(|i| i.elapsed().as_secs_f64())
                            .unwrap_or(999.0);
                        metrics.set_revocation_cache_age_seconds(age);
                        return Err(GatewayError::BackendUnavailable(format!(
                            "failed to parse revocation sync JSON: {e}"
                        )));
                    }
                };

                let Some(keys_arr) = val["data"]["keys"].as_array() else {
                    tracing::warn!("OpenBao revocation sync 200 response missing data.keys array");
                    let age = self
                        .revocation_state
                        .read()
                        .unwrap()
                        .last_sync
                        .map(|i| i.elapsed().as_secs_f64())
                        .unwrap_or(999.0);
                    metrics.set_revocation_cache_age_seconds(age);
                    return Err(GatewayError::BackendUnavailable(
                        "OpenBao revocation sync response missing data.keys array".to_owned(),
                    ));
                };

                let mut revoked_set = HashSet::with_capacity(keys_arr.len());
                for key in keys_arr {
                    let Some(s) = key.as_str() else {
                        tracing::warn!(
                            "OpenBao revocation sync data.keys contained non-string element"
                        );
                        let age = self
                            .revocation_state
                            .read()
                            .unwrap()
                            .last_sync
                            .map(|i| i.elapsed().as_secs_f64())
                            .unwrap_or(999.0);
                        metrics.set_revocation_cache_age_seconds(age);
                        return Err(GatewayError::BackendUnavailable(
                            "OpenBao revocation sync data.keys contained non-string entry"
                                .to_owned(),
                        ));
                    };
                    let normalized = s.trim().trim_end_matches('/');
                    if !normalized.is_empty() {
                        revoked_set.insert(normalized.to_owned());
                    }
                }

                let mut state = self.revocation_state.write().unwrap();
                state.revoked = revoked_set;
                state.last_sync = Some(Instant::now());
                metrics.set_revocation_cache_age_seconds(0.0);
                Ok(())
            }
            reqwest::StatusCode::UNAUTHORIZED | reqwest::StatusCode::FORBIDDEN => {
                if self.initial_client_token.is_none() {
                    let mut guard = self.client_token.write().unwrap();
                    *guard = None;
                }
                let age = self
                    .revocation_state
                    .read()
                    .unwrap()
                    .last_sync
                    .map(|i| i.elapsed().as_secs_f64())
                    .unwrap_or(999.0);
                metrics.set_revocation_cache_age_seconds(age);
                Err(GatewayError::BackendUnavailable(
                    "OpenBao revocation sync returned 401/403".to_owned(),
                ))
            }
            other => {
                tracing::warn!(status = %other, "OpenBao revocation sync returned non-200/404");
                let age = self
                    .revocation_state
                    .read()
                    .unwrap()
                    .last_sync
                    .map(|i| i.elapsed().as_secs_f64())
                    .unwrap_or(999.0);
                metrics.set_revocation_cache_age_seconds(age);
                Err(GatewayError::BackendUnavailable(format!(
                    "revocation sync returned unexpected status {other}"
                )))
            }
        }
    }

    /// Start the background polling task for OpenBao revocation synchronization.
    pub fn start_revocation_poller(
        &self,
        metrics: Arc<GatewayMetrics>,
    ) -> tokio::task::JoinHandle<()> {
        let verifier = self.clone_verifier();
        let shutdown = self.shutdown.clone();
        let poll_interval = Duration::from_secs(self.config.revocation_poll_secs);

        tokio::spawn(async move {
            let mut interval = tokio::time::interval(poll_interval);
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

            loop {
                tokio::select! {
                    _ = shutdown.cancelled() => {
                        break;
                    }
                    _ = interval.tick() => {
                        if let Err(err) = verifier.sync_revocations_once(&metrics).await {
                            tracing::debug!(error = %err, "periodic revocation sync tick failed");
                        }
                    }
                }
            }
        })
    }

    fn clone_verifier(&self) -> Self {
        Self {
            config: self.config.clone(),
            client: self.client.clone(),
            keys: self.keys.clone(),
            last_key_refresh: self.last_key_refresh.clone(),
            refresh_lock: self.refresh_lock.clone(),
            login_lock: self.login_lock.clone(),
            revocation_state: self.revocation_state.clone(),
            client_token: self.client_token.clone(),
            initial_client_token: self.initial_client_token.clone(),
            shutdown: self.shutdown.clone(),
        }
    }

    /// Verify an incoming 3-segment OpenBao Ed25519 JWT token and derive caller identity.
    pub async fn verify_token(
        &self,
        token: &str,
        metrics: &GatewayMetrics,
    ) -> Result<CallerIdentity, GatewayError> {
        let parts: Vec<&str> = token.split('.').collect();
        if parts.len() != 3 {
            metrics.record_jwt_rejected("invalid_format");
            return Err(GatewayError::Unauthenticated(
                "token does not have exactly 3 dot-separated segments".to_owned(),
            ));
        }

        // 1. Decode and verify JWT header
        let header_bytes = match URL_SAFE_NO_PAD.decode(parts[0]) {
            Ok(b) => b,
            Err(_) => {
                metrics.record_jwt_rejected("invalid_format");
                return Err(GatewayError::Unauthenticated(
                    "failed to base64url-decode jwt header".to_owned(),
                ));
            }
        };

        let header: JwtHeader = match serde_json::from_slice(&header_bytes) {
            Ok(h) => h,
            Err(_) => {
                metrics.record_jwt_rejected("invalid_format");
                return Err(GatewayError::Unauthenticated(
                    "failed to parse jwt header json".to_owned(),
                ));
            }
        };

        if header.crit.is_some() {
            metrics.record_jwt_rejected("invalid_format");
            return Err(GatewayError::Unauthenticated(
                "crit header parameter is unsupported".to_owned(),
            ));
        }

        if header.alg != "EdDSA" {
            metrics.record_jwt_rejected("invalid_alg");
            return Err(GatewayError::Unauthenticated(format!(
                "unsupported jwt algorithm '{}', expected EdDSA",
                header.alg
            )));
        }

        if let Some(ref typ) = header.typ
            && typ != "JWT"
        {
            metrics.record_jwt_rejected("invalid_format");
            return Err(GatewayError::Unauthenticated(format!(
                "unsupported jwt typ '{typ}', expected JWT"
            )));
        }

        let Some(ref kid) = header.kid else {
            metrics.record_jwt_rejected("invalid_format");
            return Err(GatewayError::Unauthenticated(
                "missing kid in jwt header".to_owned(),
            ));
        };

        if !is_valid_kid(kid) {
            metrics.record_jwt_rejected("invalid_format");
            return Err(GatewayError::Unauthenticated(format!(
                "invalid kid '{kid}', must match ^v[1-9][0-9]*$"
            )));
        }

        // 2. Lookup public key in cache, refreshing if unknown
        let verifying_key = {
            let key_opt = self.keys.read().unwrap().get(kid).copied();
            match key_opt {
                Some(k) => k,
                None => {
                    let _ = self.refresh_keys_internal(false, Some(kid)).await;
                    match self.keys.read().unwrap().get(kid).copied() {
                        Some(k) => k,
                        None => {
                            metrics.record_jwt_rejected("unknown_kid");
                            return Err(GatewayError::Unauthenticated(format!(
                                "unknown jwt kid '{kid}'"
                            )));
                        }
                    }
                }
            }
        };

        // 3. Verify Ed25519 signature over "{parts[0]}.{parts[1]}"
        let sig_bytes = match URL_SAFE_NO_PAD.decode(parts[2]) {
            Ok(b) => b,
            Err(_) => {
                metrics.record_jwt_rejected("invalid_signature");
                return Err(GatewayError::Unauthenticated(
                    "failed to base64url-decode signature".to_owned(),
                ));
            }
        };

        let Ok(sig_arr): Result<[u8; 64], _> = sig_bytes.as_slice().try_into() else {
            metrics.record_jwt_rejected("invalid_signature");
            return Err(GatewayError::Unauthenticated(
                "signature length is not 64 bytes".to_owned(),
            ));
        };

        let sig = Signature::from_bytes(&sig_arr);
        let signing_input = format!("{}.{}", parts[0], parts[1]);

        if verifying_key
            .verify_strict(signing_input.as_bytes(), &sig)
            .is_err()
        {
            metrics.record_jwt_rejected("invalid_signature");
            return Err(GatewayError::Unauthenticated(
                "ed25519 signature verification failed".to_owned(),
            ));
        }

        // 4. Decode and verify payload claims
        let payload_bytes = match URL_SAFE_NO_PAD.decode(parts[1]) {
            Ok(b) => b,
            Err(_) => {
                metrics.record_jwt_rejected("invalid_claims");
                return Err(GatewayError::Unauthenticated(
                    "failed to base64url-decode payload".to_owned(),
                ));
            }
        };

        let claims: OpenBaoMemoryJwtClaims = match serde_json::from_slice(&payload_bytes) {
            Ok(c) => c,
            Err(_) => {
                metrics.record_jwt_rejected("invalid_claims");
                return Err(GatewayError::Unauthenticated(
                    "failed to parse claims json".to_owned(),
                ));
            }
        };

        if claims.iss != "openbao:memory-token" {
            metrics.record_jwt_rejected("invalid_claims");
            return Err(GatewayError::Unauthenticated(format!(
                "invalid iss '{}', expected 'openbao:memory-token'",
                claims.iss
            )));
        }

        if claims.aud != "memory-sandbox" {
            metrics.record_jwt_rejected("invalid_claims");
            return Err(GatewayError::Unauthenticated(format!(
                "invalid aud '{}', expected 'memory-sandbox'",
                claims.aud
            )));
        }

        // INV-4: trust_stamp MUST be "untrusted"
        if claims.trust_stamp != "untrusted" {
            metrics.record_jwt_rejected("invalid_claims");
            return Err(GatewayError::Unauthenticated(format!(
                "forbidden trust_stamp '{}', must be 'untrusted'",
                claims.trust_stamp
            )));
        }

        if !claims.sub.starts_with("spiffe://kauki.xyz/runner/")
            || claims.sub.len() <= "spiffe://kauki.xyz/runner/".len()
        {
            metrics.record_jwt_rejected("invalid_claims");
            return Err(GatewayError::Unauthenticated(format!(
                "invalid sub '{}', must match ^spiffe://kauki.xyz/runner/.+$",
                claims.sub
            )));
        }

        if claims.jti.is_empty()
            || claims.jti.trim() != claims.jti
            || claims.jti.contains('/')
            || claims.jti.chars().any(char::is_whitespace)
        {
            metrics.record_jwt_rejected("invalid_claims");
            return Err(GatewayError::Unauthenticated(format!(
                "invalid jti claim '{}'",
                claims.jti
            )));
        }

        if claims.mounts.is_empty() {
            metrics.record_jwt_rejected("invalid_claims");
            return Err(GatewayError::Unauthenticated(
                "mounts array must not be empty".to_owned(),
            ));
        }

        let mut seen_banks = HashSet::with_capacity(claims.mounts.len());
        let mut parsed_mounts = Vec::with_capacity(claims.mounts.len());
        for m in claims.mounts {
            if !is_valid_bank_name(&m.bank) {
                metrics.record_jwt_rejected("invalid_claims");
                return Err(GatewayError::Unauthenticated(format!(
                    "invalid mount bank '{}'",
                    m.bank
                )));
            }
            if !seen_banks.insert(m.bank.clone()) {
                metrics.record_jwt_rejected("invalid_claims");
                return Err(GatewayError::Unauthenticated(format!(
                    "duplicate mount bank '{}'",
                    m.bank
                )));
            }
            let mode = match m.mode.as_str() {
                "ro" => MountMode::Ro,
                "rw" => MountMode::Rw,
                other => {
                    metrics.record_jwt_rejected("invalid_claims");
                    return Err(GatewayError::Unauthenticated(format!(
                        "invalid mount mode '{other}', must be 'ro' or 'rw'"
                    )));
                }
            };
            parsed_mounts.push(BankMount { bank: m.bank, mode });
        }

        let now = chrono::Utc::now().timestamp();
        if claims.iat > now + 60 {
            metrics.record_jwt_rejected("invalid_claims");
            return Err(GatewayError::Unauthenticated(
                "jwt iat timestamp is more than 60s in the future".to_owned(),
            ));
        }

        if let Some(nbf) = claims.nbf
            && u64::try_from(now.saturating_add(5)).unwrap_or(0) < nbf
        {
            metrics.record_jwt_rejected("invalid_claims");
            return Err(GatewayError::Unauthenticated(format!(
                "jwt not yet valid: now + 5s leeway ({}) < nbf ({})",
                now + 5,
                nbf
            )));
        }

        if now > claims.exp + 5 {
            metrics.record_jwt_rejected("expired");
            return Err(GatewayError::Unauthenticated(
                "jwt has expired past clock leeway".to_owned(),
            ));
        }

        // 5. Check in-memory revocation cache with fail-closed staleness check (INV-5)
        {
            let state = self.revocation_state.read().unwrap();
            let is_stale = match state.last_sync {
                Some(sync_time) => {
                    sync_time.elapsed() > Duration::from_secs(self.config.revocation_max_stale_secs)
                }
                None => true,
            };

            if is_stale {
                metrics.record_revocation_cache_stale();
                return Err(GatewayError::BackendUnavailable(
                    "revocation cache is stale or uninitialized".to_owned(),
                ));
            }

            if state.revoked.contains(&claims.jti) {
                metrics.record_jwt_rejected("revoked");
                return Err(GatewayError::Unauthenticated(format!(
                    "token jti '{}' has been revoked",
                    claims.jti
                )));
            }
        }

        // 6. Success
        metrics.record_jwt_verified();

        Ok(CallerIdentity {
            principal: claims.sub,
            role: "runner".to_owned(),
            trust_stamp: TrustTier::Untrusted,
            run_id: claims.run_id,
            mounts: parsed_mounts,
        })
    }
}

impl Drop for OpenBaoJwtVerifier {
    fn drop(&mut self) {
        self.shutdown.cancel();
    }
}

fn is_valid_kid(kid: &str) -> bool {
    if !kid.starts_with('v') {
        return false;
    }
    let rest = &kid[1..];
    if rest.is_empty() || rest.starts_with('0') {
        return false;
    }
    rest.chars().all(|c| c.is_ascii_digit())
}

fn parse_ed25519_public_key(raw_str: &str) -> Result<VerifyingKey, GatewayError> {
    let trimmed = raw_str.trim();
    let der_bytes = if trimmed.contains("-----BEGIN") {
        let pem_content = trimmed
            .lines()
            .filter(|line| !line.starts_with("-----"))
            .collect::<Vec<_>>()
            .join("");
        STANDARD.decode(pem_content.trim()).map_err(|e| {
            GatewayError::InvalidInput(format!("failed to decode PEM public key base64: {e}"))
        })?
    } else {
        STANDARD.decode(trimmed).map_err(|e| {
            GatewayError::InvalidInput(format!("failed to decode public key base64: {e}"))
        })?
    };

    let key_bytes: [u8; 32] = match der_bytes.len() {
        32 => der_bytes.as_slice().try_into().unwrap(),
        44 if der_bytes.starts_with(&[
            0x30, 0x2a, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x03, 0x21, 0x00,
        ]) =>
        {
            der_bytes[12..44].try_into().unwrap()
        }
        other => {
            return Err(GatewayError::InvalidInput(format!(
                "unexpected ed25519 public key byte length: {other}"
            )));
        }
    };

    VerifyingKey::from_bytes(&key_bytes)
        .map_err(|e| GatewayError::InvalidInput(format!("invalid ed25519 public key bytes: {e}")))
}

/// Validate bank name strictly against ^[a-zA-Z0-9][a-zA-Z0-9._/-]{0,127}$
/// and explicitly reject ".." segments (no path traversal, no whitespace, no leading/trailing slash or empty segment).
fn is_valid_bank_name(bank: &str) -> bool {
    if bank.is_empty() || bank.len() > 128 {
        return false;
    }
    if bank.contains("..") || bank.contains("//") {
        return false;
    }
    let bytes = bank.as_bytes();
    if !bytes[0].is_ascii_alphanumeric() {
        return false;
    }
    if bytes[bytes.len() - 1] == b'/' {
        return false;
    }
    for &b in bytes {
        if !b.is_ascii_alphanumeric() && b != b'.' && b != b'_' && b != b'/' && b != b'-' {
            return false;
        }
    }
    for seg in bank.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bank_name_validation_rules() {
        // Valid bank names
        assert!(is_valid_bank_name("default"));
        assert!(is_valid_bank_name("org/project-1.0_alpha"));
        assert!(is_valid_bank_name("a"));
        assert!(is_valid_bank_name("bank1/sub2/leaf3"));

        // Invalid bank names: leading /, trailing /, //, and ..
        assert!(!is_valid_bank_name(""));
        assert!(!is_valid_bank_name("../../etc"));
        assert!(!is_valid_bank_name("org/ bad"));
        assert!(!is_valid_bank_name("/leading"));
        assert!(!is_valid_bank_name("trailing/"));
        assert!(!is_valid_bank_name("empty//segment"));
        assert!(!is_valid_bank_name("path/../traversal"));
        assert!(!is_valid_bank_name("bank..name"));
        assert!(!is_valid_bank_name("."));
        assert!(!is_valid_bank_name(".."));
        assert!(!is_valid_bank_name("a/./b"));
        assert!(!is_valid_bank_name("special@char"));
        assert!(!is_valid_bank_name(&"a".repeat(129)));
    }

    #[test]
    fn client_token_debug_does_not_leak_secret() {
        let secret = "s.secret_token_12345";
        let info = ClientTokenInfo {
            token: Zeroizing::new(secret.to_owned()),
            expires_at: Instant::now(),
        };
        let debug_str = format!("{info:?}");
        assert!(!debug_str.contains(secret));
        assert!(debug_str.contains("[REDACTED]"));
    }
}
