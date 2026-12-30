//! Typed error mapping for `memory-gateway` HTTP and MCP endpoints.

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use memory_proto::errors::MemoryProtoError;
use memory_store::errors::MemoryStoreError;
use serde::Serialize;

/// Errors surfaced by `memory-gateway` handlers.
#[derive(Debug, thiserror::Error)]
pub enum GatewayError {
    /// Missing, invalid, expired, or revoked credential.
    #[error("unauthenticated: {0}")]
    Unauthenticated(String),

    /// Authenticated caller lacks mount or admin permission.
    #[error("access denied: {0}")]
    AccessDenied(String),

    /// Lower-trust caller attempted to overwrite or supersede a higher-trust entry.
    #[error("trust conflict: {0}")]
    TrustConflict(String),

    /// Malformed payload, schema violation, or secret detected.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// Target bank, entry, or token was not found.
    #[error("not found: {0}")]
    NotFound(String),

    /// Upstream embedder or PostgreSQL backend failed.
    #[error("backend unavailable: {0}")]
    BackendUnavailable(String),
}

impl GatewayError {
    /// Map to HTTP status code and declared Memory Seam v2 error code.
    #[must_use]
    pub const fn http_status_and_code(&self) -> (StatusCode, &'static str) {
        match self {
            Self::Unauthenticated(_) => (StatusCode::UNAUTHORIZED, "unauthenticated"),
            Self::AccessDenied(_) => (StatusCode::FORBIDDEN, "access-denied"),
            Self::TrustConflict(_) => (StatusCode::CONFLICT, "trust-conflict"),
            Self::InvalidInput(_) => (StatusCode::BAD_REQUEST, "invalid-input"),
            Self::NotFound(_) => (StatusCode::NOT_FOUND, "not-found"),
            Self::BackendUnavailable(_) => (StatusCode::SERVICE_UNAVAILABLE, "backend-unavailable"),
        }
    }
}

impl From<MemoryProtoError> for GatewayError {
    fn from(err: MemoryProtoError) -> Self {
        Self::InvalidInput(err.to_string())
    }
}

impl From<MemoryStoreError> for GatewayError {
    fn from(err: MemoryStoreError) -> Self {
        match err {
            MemoryStoreError::Unauthenticated { reason } => {
                Self::Unauthenticated(reason.to_owned())
            }
            MemoryStoreError::AccessDenied { bank, op } => Self::AccessDenied(format!(
                "caller lacks permission for '{op}' on bank '{bank}'"
            )),
            MemoryStoreError::TrustConflict { bank, key } => Self::TrustConflict(format!(
                "lower-trust caller cannot replace higher-trust entry '{bank}:{key}'"
            )),
            MemoryStoreError::Proto(e) => Self::InvalidInput(e.to_string()),
            MemoryStoreError::SecretDetected { kind } => Self::InvalidInput(format!(
                "secret pattern '{kind}' detected; credentials must not be stored in memory"
            )),
            MemoryStoreError::EmbeddingDimensionMismatch { expected, actual } => {
                Self::BackendUnavailable(format!(
                    "embedding dimension mismatch: expected {expected}, got {actual}"
                ))
            }
            MemoryStoreError::NotFound { entity, id } => Self::NotFound(format!("{entity} '{id}'")),
            MemoryStoreError::Database(_)
            | MemoryStoreError::Migration(_)
            | MemoryStoreError::Serialization(_)
            | MemoryStoreError::RngFailure => {
                tracing::error!(error = %err, "storage backend error");
                Self::BackendUnavailable("storage backend error".to_owned())
            }
        }
    }
}

#[derive(Serialize)]
struct ErrorPayload<'a> {
    error: &'a str,
    message: String,
}

impl IntoResponse for GatewayError {
    fn into_response(self) -> Response {
        let (status, code) = self.http_status_and_code();
        (
            status,
            Json(ErrorPayload {
                error: code,
                message: self.to_string(),
            }),
        )
            .into_response()
    }
}
