//! Canonical error types for `memory-store` mapped to declared Memory Seam v2 error codes.

use memory_proto::errors::{MemoryProtoError, PortErrorCode};
use thiserror::Error;

/// Error type returned by storage, token, and scrubbing operations.
#[derive(Debug, Error)]
pub enum MemoryStoreError {
    /// Request failed protocol validation before touching storage.
    #[error(transparent)]
    Proto(#[from] MemoryProtoError),
    /// Payload matched a known secret pattern and was rejected before persistence.
    #[error("payload rejected: potential secret material detected ({kind})")]
    SecretDetected {
        /// Category name of the detected secret (never the secret value itself).
        kind: &'static str,
    },
    /// Supplied embedding vector length did not match the bank's configured dimension.
    #[error("embedding dimension mismatch: expected {expected}, got {actual}")]
    EmbeddingDimensionMismatch {
        /// Expected vector dimension for the bank.
        expected: usize,
        /// Provided vector dimension.
        actual: usize,
    },
    /// Caller credential is missing, malformed, expired, or revoked.
    #[error("authentication failed: {reason}")]
    Unauthenticated {
        /// Sanitized reason without token material.
        reason: &'static str,
    },
    /// Caller is not granted the requested bank or access mode.
    #[error("access denied for bank '{bank}' ({op})")]
    AccessDenied {
        /// Target bank identifier.
        bank: String,
        /// Attempted operation name.
        op: &'static str,
    },
    /// Lower-trust caller attempted to overwrite or supersede a higher-trust entry.
    #[error(
        "trust conflict for '{bank}:{key}': lower-trust caller cannot replace higher-trust entry"
    )]
    TrustConflict {
        /// Target bank identifier.
        bank: String,
        /// Protected entry key.
        key: String,
    },
    /// Referenced bank or source entry does not exist.
    #[error("{entity} '{id}' not found")]
    NotFound {
        /// Entity category (`bank`, `entry`, `token`).
        entity: &'static str,
        /// Identifier that was absent.
        id: String,
    },
    /// Underlying PostgreSQL pool or query failed.
    #[error("database error: {0}")]
    Database(#[from] sqlx::Error),
    /// Database migration failed.
    #[error("migration error: {0}")]
    Migration(#[from] sqlx::migrate::MigrateError),
    /// Serialization or JSON decoding error inside storage metadata.
    #[error("metadata serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
    /// OS entropy source failed during token minting.
    #[error("cryptographic RNG failure")]
    RngFailure,
}

impl MemoryStoreError {
    /// Map this store error to its declared Memory Seam v2 wire error code.
    #[must_use]
    pub const fn port_code(&self) -> PortErrorCode {
        match self {
            Self::Proto(_)
            | Self::SecretDetected { .. }
            | Self::EmbeddingDimensionMismatch { .. } => PortErrorCode::InvalidInput,
            Self::Unauthenticated { .. } => PortErrorCode::Unauthenticated,
            Self::AccessDenied { .. } | Self::TrustConflict { .. } => PortErrorCode::AccessDenied,
            Self::NotFound { .. } => PortErrorCode::NotFound,
            Self::Database(_) | Self::Migration(_) | Self::Serialization(_) | Self::RngFailure => {
                PortErrorCode::BackendUnavailable
            }
        }
    }
}
