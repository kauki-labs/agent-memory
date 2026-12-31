//! OpenBao Ed25519 JWT verification and revocation cache for Memory Seam v2.

use std::path::PathBuf;
use std::sync::Arc;

use memory_proto::CallerIdentity;
use serde::{Deserialize, Serialize};

use crate::errors::GatewayError;
use crate::metrics::GatewayMetrics;

/// Default OpenBao projected service account token path.
pub const DEFAULT_OPENBAO_SA_TOKEN_FILE: &str = "/var/run/secrets/openbao/token";

/// Default OpenBao Kubernetes authentication role.
pub const DEFAULT_OPENBAO_K8S_ROLE: &str = "memory-gateway";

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
    /// Optional CA bundle path for verified TLS to OpenBao.
    pub openbao_ca_file: Option<PathBuf>,
    /// Projected K8s SA token path for Kubernetes auth login.
    pub openbao_sa_token_file: PathBuf,
    /// Kubernetes authentication role name.
    pub openbao_k8s_role: String,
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
            openbao_ca_file: None,
            openbao_sa_token_file: PathBuf::from(DEFAULT_OPENBAO_SA_TOKEN_FILE),
            openbao_k8s_role: DEFAULT_OPENBAO_K8S_ROLE.to_owned(),
            openbao_transit_mount: DEFAULT_OPENBAO_TRANSIT_MOUNT.to_owned(),
            openbao_transit_key: DEFAULT_OPENBAO_TRANSIT_KEY.to_owned(),
            openbao_broker_mount: DEFAULT_OPENBAO_BROKER_MOUNT.to_owned(),
            openbao_revocations_prefix: DEFAULT_OPENBAO_REVOCATIONS_PREFIX.to_owned(),
            revocation_poll_secs: DEFAULT_REVOCATION_POLL_SECS,
            revocation_max_stale_secs: DEFAULT_REVOCATION_MAX_STALE_SECS,
        }
    }
}

/// Verifier and revocation cache for OpenBao-minted Ed25519 JWTs.
pub struct OpenBaoJwtVerifier {
    config: OpenBaoJwtConfig,
    client_token: Option<String>,
}

impl OpenBaoJwtVerifier {
    /// Construct a verifier stub with optional direct client token.
    pub async fn new(
        config: OpenBaoJwtConfig,
        client_token: Option<String>,
    ) -> Result<Self, GatewayError> {
        Ok(Self {
            config,
            client_token,
        })
    }

    /// Return reference to verifier config.
    #[must_use]
    pub fn config(&self) -> &OpenBaoJwtConfig {
        &self.config
    }

    /// Start background revocation poller.
    pub fn start_revocation_poller(&self, _metrics: Arc<GatewayMetrics>) -> tokio::task::JoinHandle<()> {
        tokio::spawn(async move {})
    }

    /// Force immediate sync of revocation metadata.
    pub async fn sync_revocations_once(&self, _metrics: &GatewayMetrics) -> Result<(), GatewayError> {
        Ok(())
    }

    /// Force immediate refresh of Transit public keys.
    pub async fn refresh_keys(&self) -> Result<(), GatewayError> {
        Ok(())
    }

    /// Verify an incoming 3-segment JWT token.
    pub async fn verify_token(
        &self,
        _token: &str,
        _metrics: &GatewayMetrics,
    ) -> Result<CallerIdentity, GatewayError> {
        // RED stub: always reject
        Err(GatewayError::Unauthenticated("red stub".to_owned()))
    }
}
