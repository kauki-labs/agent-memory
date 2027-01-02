//! Configuration surface for `memory-gateway` (dual human `:8443` and sandbox `:8444` listeners).

use std::net::SocketAddr;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::auth::openbao_jwt::{
    DEFAULT_OPENBAO_BROKER_MOUNT, DEFAULT_OPENBAO_K8S_MOUNT, DEFAULT_OPENBAO_K8S_ROLE,
    DEFAULT_OPENBAO_REVOCATIONS_PREFIX, DEFAULT_OPENBAO_SA_TOKEN_FILE, DEFAULT_OPENBAO_TRANSIT_KEY,
    DEFAULT_OPENBAO_TRANSIT_MOUNT, DEFAULT_REVOCATION_MAX_STALE_SECS, DEFAULT_REVOCATION_POLL_SECS,
    OpenBaoJwtConfig,
};
use crate::errors::GatewayError;

/// Default human/admin listener address (`:8443`).
pub const DEFAULT_HUMAN_BIND_ADDR: &str = "0.0.0.0:8443";

/// Default sandbox `/mcp`-only listener address (`:8444`).
pub const DEFAULT_SANDBOX_BIND_ADDR: &str = "0.0.0.0:8444";

/// Default internal embedder service URL.
pub const DEFAULT_EMBED_URL: &str = "http://memory-embed.memory.svc.cluster.local:8081";

/// Default HTTP timeout in seconds when calling `memory-embed`.
pub const DEFAULT_EMBED_TIMEOUT_SECS: u64 = 15;

/// Default max HTTP request body size (`256 KiB`).
pub const DEFAULT_MAX_BODY_BYTES: usize = 262_144;

/// Runtime configuration for `memory-gateway`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GatewayConfig {
    /// Human/admin bind address exposing `/mcp`, `/v2/*`, `/metrics`, and `/healthz`.
    pub human_bind_addr: SocketAddr,
    /// Sandbox bind address exposing ONLY `/mcp` and `/healthz`.
    pub sandbox_bind_addr: SocketAddr,
    /// PostgreSQL connection string (`sslmode=verify-full` in cluster mode).
    pub database_url: String,
    /// Base URL for `memory-embed` (`/v1/embeddings`).
    pub embed_url: String,
    /// Request timeout for embedding calls in seconds.
    pub embed_timeout_secs: u64,
    /// Maximum HTTP request body size in bytes.
    pub max_body_bytes: usize,
    /// Allowlisted SPIFFE URI SANs permitted to mint per-run tokens via `POST :8443/v2/tokens`.
    pub spiffe_allowed_sans: Vec<String>,
    /// Optional bootstrap admin bearer token (never logged; compared in constant time).
    pub admin_bootstrap_token: Option<String>,
    /// Server TLS certificate chain PEM path.
    pub tls_cert_file: Option<PathBuf>,
    /// Server TLS private key PEM path.
    pub tls_key_file: Option<PathBuf>,
    /// CA bundle PEM path used to verify SPIFFE runner mTLS client certificates on `:8443`.
    pub spiffe_ca_file: Option<PathBuf>,
    /// Explicitly permits plaintext HTTP ONLY on loopback addresses (`127.0.0.1` / `::1`) for tests.
    pub insecure_loopback: bool,
    /// Optional OpenBao Ed25519 JWT verifier configuration (enabled when `OPENBAO_ADDR` is set).
    pub openbao_jwt: Option<OpenBaoJwtConfig>,
}

impl GatewayConfig {
    /// Validate TLS fail-closed invariants before binding sockets.
    pub fn validate(&self) -> Result<(), GatewayError> {
        let tls_configured = self.tls_cert_file.is_some() && self.tls_key_file.is_some();
        if self.tls_cert_file.is_some() != self.tls_key_file.is_some() {
            return Err(GatewayError::InvalidInput(
                "TLS_CERT_FILE and TLS_KEY_FILE must both be set or both unset".to_owned(),
            ));
        }
        if !tls_configured {
            let both_loopback = self.human_bind_addr.ip().is_loopback()
                && self.sandbox_bind_addr.ip().is_loopback();
            if !(self.insecure_loopback && both_loopback) {
                return Err(GatewayError::InvalidInput(
                    "TLS_CERT_FILE/TLS_KEY_FILE required for non-loopback listeners (no plaintext fallback)"
                        .to_owned(),
                ));
            }
        }
        if self.human_bind_addr == self.sandbox_bind_addr && self.human_bind_addr.port() != 0 {
            return Err(GatewayError::InvalidInput(
                "HUMAN_BIND_ADDR and SANDBOX_BIND_ADDR must be distinct ports".to_owned(),
            ));
        }
        if let Some(ref jwt_cfg) = self.openbao_jwt {
            validate_openbao_k8s_mount(&jwt_cfg.openbao_k8s_mount)?;
            if let Some(ref resolve_host) = jwt_cfg.openbao_resolve_host {
                validate_openbao_resolve_host(resolve_host)?;
            }
            let addr = &jwt_cfg.openbao_addr;
            let parsed = url::Url::parse(addr).map_err(|e| {
                GatewayError::InvalidInput(format!("invalid OPENBAO_ADDR '{addr}': {e}"))
            })?;
            match parsed.scheme() {
                "https" => {}
                "http" => {
                    let is_loopback = match parsed.host() {
                        Some(url::Host::Domain(d)) => d.eq_ignore_ascii_case("localhost"),
                        Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
                        Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
                        None => false,
                    };
                    let resolve_host_is_loopback = match jwt_cfg.openbao_resolve_host.as_deref() {
                        None => true,
                        Some(rh) => {
                            rh.eq_ignore_ascii_case("localhost")
                                || rh
                                    .parse::<std::net::IpAddr>()
                                    .is_ok_and(|ip| ip.is_loopback())
                        }
                    };
                    if !self.insecure_loopback || !is_loopback || !resolve_host_is_loopback {
                        return Err(GatewayError::InvalidInput(
                            "OPENBAO_ADDR must use https:// (http:// is only permitted for loopback targets and loopback OPENBAO_RESOLVE_HOST when MEMORY_INSECURE_LOOPBACK=1)"
                                .to_owned(),
                        ));
                    }
                }
                _ => {
                    return Err(GatewayError::InvalidInput(
                        "OPENBAO_ADDR must use https:// (or http:// on loopback when MEMORY_INSECURE_LOOPBACK=1)"
                            .to_owned(),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Parse runtime settings from environment variables.
    pub fn from_env() -> Result<Self, GatewayError> {
        let human_raw =
            std::env::var("HUMAN_BIND_ADDR").unwrap_or_else(|_| DEFAULT_HUMAN_BIND_ADDR.to_owned());
        let sandbox_raw = std::env::var("SANDBOX_BIND_ADDR")
            .unwrap_or_else(|_| DEFAULT_SANDBOX_BIND_ADDR.to_owned());
        let human_bind_addr: SocketAddr = human_raw.parse().map_err(|_| {
            GatewayError::InvalidInput(format!("invalid HUMAN_BIND_ADDR '{human_raw}'"))
        })?;
        let sandbox_bind_addr: SocketAddr = sandbox_raw.parse().map_err(|_| {
            GatewayError::InvalidInput(format!("invalid SANDBOX_BIND_ADDR '{sandbox_raw}'"))
        })?;

        let database_url = std::env::var("DATABASE_URL")
            .map_err(|_| GatewayError::InvalidInput("DATABASE_URL is required".to_owned()))?;
        let embed_url = std::env::var("EMBED_URL").unwrap_or_else(|_| DEFAULT_EMBED_URL.to_owned());
        let embed_timeout_secs = std::env::var("EMBED_TIMEOUT_SECS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_EMBED_TIMEOUT_SECS);
        let max_body_bytes = std::env::var("GATEWAY_MAX_BODY_BYTES")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_MAX_BODY_BYTES);

        let spiffe_allowed_sans = std::env::var("SPIFFE_ALLOWED_SANS")
            .unwrap_or_default()
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect();

        let admin_bootstrap_token =
            read_optional_secret("MEMORY_ADMIN_TOKEN_FILE", "MEMORY_ADMIN_TOKEN")?;

        let tls_cert_file = std::env::var("TLS_CERT_FILE")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from);
        let tls_key_file = std::env::var("TLS_KEY_FILE")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from);
        let spiffe_ca_file = std::env::var("SPIFFE_CA_FILE")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from);

        let insecure_loopback = matches!(
            std::env::var("MEMORY_INSECURE_LOOPBACK").as_deref(),
            Ok("1" | "true" | "TRUE")
        );

        let openbao_jwt = if let Ok(openbao_addr) = std::env::var("OPENBAO_ADDR")
            && !openbao_addr.trim().is_empty()
        {
            let openbao_resolve_host = std::env::var("OPENBAO_RESOLVE_HOST")
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty());
            let openbao_ca_file = std::env::var("OPENBAO_CACERT")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .or_else(|| {
                    std::env::var("OPENBAO_CA_FILE")
                        .ok()
                        .filter(|s| !s.trim().is_empty())
                })
                .map(PathBuf::from);
            let openbao_sa_token_file = std::env::var("OPENBAO_SA_TOKEN_PATH")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .or_else(|| {
                    std::env::var("OPENBAO_SA_TOKEN_FILE")
                        .ok()
                        .filter(|s| !s.trim().is_empty())
                })
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(DEFAULT_OPENBAO_SA_TOKEN_FILE));
            let openbao_k8s_role = std::env::var("OPENBAO_K8S_ROLE")
                .unwrap_or_else(|_| DEFAULT_OPENBAO_K8S_ROLE.to_owned());
            let openbao_k8s_mount = match std::env::var("OPENBAO_K8S_MOUNT") {
                Ok(v) => validate_openbao_k8s_mount(&v)?,
                Err(_) => DEFAULT_OPENBAO_K8S_MOUNT.to_owned(),
            };
            let openbao_transit_mount = std::env::var("OPENBAO_TRANSIT_MOUNT")
                .unwrap_or_else(|_| DEFAULT_OPENBAO_TRANSIT_MOUNT.to_owned());
            let openbao_transit_key = std::env::var("OPENBAO_TRANSIT_KEY")
                .unwrap_or_else(|_| DEFAULT_OPENBAO_TRANSIT_KEY.to_owned());
            let openbao_broker_mount = std::env::var("OPENBAO_BROKER_MOUNT")
                .unwrap_or_else(|_| DEFAULT_OPENBAO_BROKER_MOUNT.to_owned());
            let openbao_revocations_prefix = std::env::var("OPENBAO_REVOCATIONS_PREFIX")
                .unwrap_or_else(|_| DEFAULT_OPENBAO_REVOCATIONS_PREFIX.to_owned());
            let revocation_poll_secs = std::env::var("REVOCATION_POLL_SECS")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .filter(|&v| v > 0)
                .unwrap_or(DEFAULT_REVOCATION_POLL_SECS);
            let revocation_max_stale_secs = std::env::var("REVOCATION_MAX_STALE_SECS")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .filter(|&v| v > 0)
                .unwrap_or(DEFAULT_REVOCATION_MAX_STALE_SECS);

            Some(OpenBaoJwtConfig {
                openbao_addr: openbao_addr.trim().to_owned(),
                openbao_resolve_host,
                openbao_ca_file,
                openbao_sa_token_file,
                openbao_k8s_role,
                openbao_k8s_mount,
                openbao_transit_mount,
                openbao_transit_key,
                openbao_broker_mount,
                openbao_revocations_prefix,
                revocation_poll_secs,
                revocation_max_stale_secs,
            })
        } else {
            None
        };

        let cfg = Self {
            human_bind_addr,
            sandbox_bind_addr,
            database_url,
            embed_url,
            embed_timeout_secs,
            max_body_bytes,
            spiffe_allowed_sans,
            admin_bootstrap_token,
            tls_cert_file,
            tls_key_file,
            spiffe_ca_file,
            insecure_loopback,
            openbao_jwt,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

fn read_optional_secret(file_var: &str, env_var: &str) -> Result<Option<String>, GatewayError> {
    if let Ok(path) = std::env::var(file_var)
        && !path.trim().is_empty()
    {
        let content = std::fs::read_to_string(&path).map_err(|err| {
            GatewayError::InvalidInput(format!("failed to read {file_var} '{path}': {err}"))
        })?;
        let trimmed = content.trim().to_owned();
        if trimmed.is_empty() {
            return Err(GatewayError::InvalidInput(format!(
                "{file_var} '{path}' is empty"
            )));
        }
        return Ok(Some(trimmed));
    }
    Ok(std::env::var(env_var)
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty()))
}

/// Validate OpenBao Kubernetes auth mount path.
/// Must be non-empty, no '..', no whitespace/control chars, no '?' or '#', trimmed of leading/trailing '/'.
pub fn validate_openbao_k8s_mount(raw: &str) -> Result<String, GatewayError> {
    let trimmed = raw.trim().trim_matches('/');
    if trimmed.is_empty() {
        return Err(GatewayError::InvalidInput(
            "OPENBAO_K8S_MOUNT must not be empty".to_owned(),
        ));
    }
    if trimmed.contains("..") {
        return Err(GatewayError::InvalidInput(
            "OPENBAO_K8S_MOUNT must not contain '..'".to_owned(),
        ));
    }
    if trimmed.contains('?') || trimmed.contains('#') {
        return Err(GatewayError::InvalidInput(
            "OPENBAO_K8S_MOUNT must not contain '?' or '#'".to_owned(),
        ));
    }
    if trimmed.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(GatewayError::InvalidInput(
            "OPENBAO_K8S_MOUNT must not contain whitespace or control characters".to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

/// Validate OpenBao host override for DNS resolution.
/// Must be non-empty, no '..', no whitespace or control chars, no '/', '?', '#', ':', '@'.
pub fn validate_openbao_resolve_host(raw: &str) -> Result<String, GatewayError> {
    if raw.is_empty() {
        return Err(GatewayError::InvalidInput(
            "OPENBAO_RESOLVE_HOST must not be empty".to_owned(),
        ));
    }
    if raw.contains("..") {
        return Err(GatewayError::InvalidInput(
            "OPENBAO_RESOLVE_HOST must not contain '..'".to_owned(),
        ));
    }
    if raw
        .chars()
        .any(|c| matches!(c, '/' | '?' | '#' | ':' | '@'))
    {
        return Err(GatewayError::InvalidInput(
            "OPENBAO_RESOLVE_HOST must not contain '/', '?', '#', ':', or '@'".to_owned(),
        ));
    }
    if raw.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(GatewayError::InvalidInput(
            "OPENBAO_RESOLVE_HOST must not contain whitespace or control characters".to_owned(),
        ));
    }
    Ok(raw.to_owned())
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;

    static ENV_MUTEX: Mutex<()> = Mutex::new(());

    fn sample_config(openbao_addr: &str, insecure_loopback: bool) -> GatewayConfig {
        GatewayConfig {
            human_bind_addr: "127.0.0.1:8443".parse().unwrap(),
            sandbox_bind_addr: "127.0.0.1:8444".parse().unwrap(),
            database_url: "postgres://dummy".to_owned(),
            embed_url: "http://localhost:8081".to_owned(),
            embed_timeout_secs: 5,
            max_body_bytes: 262_144,
            spiffe_allowed_sans: Vec::new(),
            admin_bootstrap_token: None,
            tls_cert_file: None,
            tls_key_file: None,
            spiffe_ca_file: None,
            insecure_loopback,
            openbao_jwt: Some(OpenBaoJwtConfig::new(openbao_addr)),
        }
    }

    #[test]
    fn openbao_addr_loopback_validation() {
        // http with loopback ipv6 accepted when insecure_loopback is true
        let cfg = sample_config("http://[::1]:8200", true);
        assert!(cfg.validate().is_ok());

        // http with loopback ipv4 accepted when insecure_loopback is true
        let cfg = sample_config("http://127.0.0.1:8200", true);
        assert!(cfg.validate().is_ok());

        // http with localhost domain accepted when insecure_loopback is true
        let cfg = sample_config("http://localhost:8200", true);
        assert!(cfg.validate().is_ok());

        // http with spoofed domain rejected even when insecure_loopback is true
        let cfg = sample_config("http://localhost.example.com:8200", true);
        assert!(cfg.validate().is_err());

        let cfg = sample_config("http://127.0.0.1.example.com:8200", true);
        assert!(cfg.validate().is_err());

        // http rejected when insecure_loopback is false, even if loopback
        let cfg = sample_config("http://127.0.0.1:8200", false);
        assert!(cfg.validate().is_err());

        // https accepted regardless of host
        let mut cfg = sample_config("https://openbao.internal:8200", false);
        cfg.tls_cert_file = Some(PathBuf::from("/cert.pem"));
        cfg.tls_key_file = Some(PathBuf::from("/key.pem"));
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn openbao_k8s_mount_validation() {
        // Valid mounts
        assert_eq!(
            validate_openbao_k8s_mount("kubernetes").unwrap(),
            "kubernetes"
        );
        assert_eq!(
            validate_openbao_k8s_mount("/k8s-cluster/").unwrap(),
            "k8s-cluster"
        );
        assert_eq!(
            validate_openbao_k8s_mount("auth/k8s_prod").unwrap(),
            "auth/k8s_prod"
        );

        // Path traversal rejected
        assert!(validate_openbao_k8s_mount("..").is_err());
        assert!(validate_openbao_k8s_mount("../etc").is_err());
        assert!(validate_openbao_k8s_mount("auth/../escape").is_err());
        assert!(validate_openbao_k8s_mount("k8s..mount").is_err());

        // Whitespace and control characters rejected
        assert!(validate_openbao_k8s_mount("k8s mount").is_err());
        assert!(validate_openbao_k8s_mount("k8s\tmount").is_err());

        // Special URI characters rejected
        assert!(validate_openbao_k8s_mount("k8s?list=true").is_err());
        assert!(validate_openbao_k8s_mount("k8s#frag").is_err());

        // Empty / whitespace-only rejected
        assert!(validate_openbao_k8s_mount("").is_err());
        assert!(validate_openbao_k8s_mount("   ").is_err());
        assert!(validate_openbao_k8s_mount("///").is_err());
    }

    #[test]
    fn openbao_env_vars_and_fallbacks() {
        let _guard = ENV_MUTEX.lock().unwrap();

        // Baseline environment
        unsafe {
            std::env::set_var("HUMAN_BIND_ADDR", "127.0.0.1:8443");
            std::env::set_var("SANDBOX_BIND_ADDR", "127.0.0.1:8444");
            std::env::set_var("DATABASE_URL", "postgres://localhost/test");
            std::env::set_var("OPENBAO_ADDR", "https://openbao.test:8200");
            std::env::set_var("MEMORY_INSECURE_LOOPBACK", "1");
        }

        // 1. OPENBAO_CACERT takes precedence over OPENBAO_CA_FILE
        unsafe {
            std::env::set_var("OPENBAO_CACERT", "/path/to/cacert.pem");
            std::env::set_var("OPENBAO_CA_FILE", "/path/to/fallback.pem");
        }
        let cfg = GatewayConfig::from_env().expect("config with CACERT");
        assert_eq!(
            cfg.openbao_jwt.as_ref().unwrap().openbao_ca_file,
            Some(PathBuf::from("/path/to/cacert.pem"))
        );

        // Fallback to OPENBAO_CA_FILE when OPENBAO_CACERT is unset or empty
        unsafe {
            std::env::remove_var("OPENBAO_CACERT");
        }
        let cfg = GatewayConfig::from_env().expect("config with fallback CA_FILE");
        assert_eq!(
            cfg.openbao_jwt.as_ref().unwrap().openbao_ca_file,
            Some(PathBuf::from("/path/to/fallback.pem"))
        );

        unsafe {
            std::env::remove_var("OPENBAO_CA_FILE");
        }
        let cfg = GatewayConfig::from_env().expect("config without CA");
        assert_eq!(cfg.openbao_jwt.as_ref().unwrap().openbao_ca_file, None);

        // 2. OPENBAO_SA_TOKEN_PATH takes precedence over OPENBAO_SA_TOKEN_FILE
        unsafe {
            std::env::set_var("OPENBAO_SA_TOKEN_PATH", "/var/run/custom/token");
            std::env::set_var("OPENBAO_SA_TOKEN_FILE", "/var/run/fallback/token");
        }
        let cfg = GatewayConfig::from_env().expect("config with SA_TOKEN_PATH");
        assert_eq!(
            cfg.openbao_jwt.as_ref().unwrap().openbao_sa_token_file,
            PathBuf::from("/var/run/custom/token")
        );

        // Fallback to OPENBAO_SA_TOKEN_FILE when OPENBAO_SA_TOKEN_PATH is unset
        unsafe {
            std::env::remove_var("OPENBAO_SA_TOKEN_PATH");
        }
        let cfg = GatewayConfig::from_env().expect("config with fallback SA_TOKEN_FILE");
        assert_eq!(
            cfg.openbao_jwt.as_ref().unwrap().openbao_sa_token_file,
            PathBuf::from("/var/run/fallback/token")
        );

        // Default when neither is set
        unsafe {
            std::env::remove_var("OPENBAO_SA_TOKEN_FILE");
        }
        let cfg = GatewayConfig::from_env().expect("config with default SA token");
        assert_eq!(
            cfg.openbao_jwt.as_ref().unwrap().openbao_sa_token_file,
            PathBuf::from(DEFAULT_OPENBAO_SA_TOKEN_FILE)
        );

        // 3. OPENBAO_K8S_MOUNT default, custom, and traversal rejection
        assert_eq!(
            cfg.openbao_jwt.as_ref().unwrap().openbao_k8s_mount,
            "kubernetes"
        );

        unsafe {
            std::env::set_var("OPENBAO_K8S_MOUNT", "/custom-k8s-mount/");
        }
        let cfg = GatewayConfig::from_env().expect("config with custom K8S_MOUNT");
        assert_eq!(
            cfg.openbao_jwt.as_ref().unwrap().openbao_k8s_mount,
            "custom-k8s-mount"
        );

        unsafe {
            std::env::set_var("OPENBAO_K8S_MOUNT", "../escape");
        }
        assert!(GatewayConfig::from_env().is_err());

        // 4. OPENBAO_RESOLVE_HOST: unset -> None, valid -> Some, invalid -> error
        unsafe {
            std::env::remove_var("OPENBAO_K8S_MOUNT");
            std::env::remove_var("OPENBAO_RESOLVE_HOST");
        }
        let cfg = GatewayConfig::from_env().expect("config without resolve host");
        assert_eq!(cfg.openbao_jwt.as_ref().unwrap().openbao_resolve_host, None);

        unsafe {
            std::env::set_var("OPENBAO_RESOLVE_HOST", "  ");
        }
        let cfg = GatewayConfig::from_env().expect("config with empty resolve host");
        assert_eq!(cfg.openbao_jwt.as_ref().unwrap().openbao_resolve_host, None);

        unsafe {
            std::env::set_var("OPENBAO_RESOLVE_HOST", "openbao.openbao.svc");
        }
        let cfg = GatewayConfig::from_env().expect("config with valid resolve host");
        assert_eq!(
            cfg.openbao_jwt.as_ref().unwrap().openbao_resolve_host,
            Some("openbao.openbao.svc".to_owned())
        );

        for invalid_host in &["openbao.svc:8200", "openbao/evil", "bad host"] {
            unsafe {
                std::env::set_var("OPENBAO_RESOLVE_HOST", invalid_host);
            }
            assert!(
                GatewayConfig::from_env().is_err(),
                "expected OPENBAO_RESOLVE_HOST='{invalid_host}' to be rejected"
            );
        }

        // Cleanup
        unsafe {
            std::env::remove_var("HUMAN_BIND_ADDR");
            std::env::remove_var("SANDBOX_BIND_ADDR");
            std::env::remove_var("DATABASE_URL");
            std::env::remove_var("OPENBAO_ADDR");
            std::env::remove_var("MEMORY_INSECURE_LOOPBACK");
            std::env::remove_var("OPENBAO_K8S_MOUNT");
            std::env::remove_var("OPENBAO_RESOLVE_HOST");
        }
    }

    #[test]
    fn openbao_resolve_host_validation() {
        // Valid hostnames and IP literals
        assert!(validate_openbao_resolve_host("openbao.openbao.svc").is_ok());
        assert!(validate_openbao_resolve_host("127.0.0.1").is_ok());
        assert!(validate_openbao_resolve_host("10.0.0.1").is_ok());
        assert!(validate_openbao_resolve_host("openbao-internal").is_ok());

        // Port rejected
        assert!(validate_openbao_resolve_host("openbao.svc:8200").is_err());
        // Path / traversal rejected
        assert!(validate_openbao_resolve_host("openbao/evil").is_err());
        assert!(validate_openbao_resolve_host("openbao..svc").is_err());
        // Whitespace and control characters rejected
        assert!(validate_openbao_resolve_host("bad host").is_err());
        assert!(validate_openbao_resolve_host("openbao\thost").is_err());
        assert!(validate_openbao_resolve_host("").is_err());
        // Special characters rejected
        assert!(validate_openbao_resolve_host("openbao?list=true").is_err());
        assert!(validate_openbao_resolve_host("openbao#frag").is_err());
        assert!(validate_openbao_resolve_host("user@openbao").is_err());
    }

    #[test]
    fn openbao_http_resolve_host_must_be_loopback() {
        let base_cfg = |addr: &str, resolve_host: Option<&str>| GatewayConfig {
            human_bind_addr: "127.0.0.1:0".parse().unwrap(),
            sandbox_bind_addr: "127.0.0.1:0".parse().unwrap(),
            database_url: "postgres://localhost/test".to_owned(),
            embed_url: "http://127.0.0.1:8081".to_owned(),
            embed_timeout_secs: 5,
            max_body_bytes: 1024 * 1024,
            spiffe_allowed_sans: vec![],
            admin_bootstrap_token: None,
            tls_cert_file: None,
            tls_key_file: None,
            spiffe_ca_file: None,
            insecure_loopback: true,
            openbao_jwt: Some(OpenBaoJwtConfig {
                openbao_addr: addr.to_owned(),
                openbao_resolve_host: resolve_host.map(str::to_owned),
                openbao_ca_file: None,
                openbao_sa_token_file: PathBuf::from("/var/run/secrets/openbao/token"),
                openbao_k8s_mount: "kubernetes".to_owned(),
                openbao_k8s_role: "memory-gateway".to_owned(),
                openbao_transit_mount: "transit".to_owned(),
                openbao_transit_key: "memory-token".to_owned(),
                openbao_broker_mount: "broker".to_owned(),
                openbao_revocations_prefix: "revocations/memory".to_owned(),
                revocation_poll_secs: 2,
                revocation_max_stale_secs: 15,
            }),
        };

        // http:// with non-loopback OPENBAO_RESOLVE_HOST must fail closed
        assert!(
            base_cfg("http://127.0.0.1:8200", Some("10.0.0.1"))
                .validate()
                .is_err()
        );
        assert!(
            base_cfg("http://localhost:8200", Some("openbao.openbao.svc"))
                .validate()
                .is_err()
        );

        // http:// with loopback OPENBAO_RESOLVE_HOST is permitted
        assert!(
            base_cfg("http://localhost:8200", Some("127.0.0.1"))
                .validate()
                .is_ok()
        );

        // https:// with cluster service OPENBAO_RESOLVE_HOST is permitted
        assert!(
            base_cfg(
                "https://openbao.apps.int.kauki.xyz:8200",
                Some("openbao.openbao.svc")
            )
            .validate()
            .is_ok()
        );
    }
}
