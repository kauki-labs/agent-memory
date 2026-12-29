//! Canonical error types and declared Memory Seam v2 port error codes.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Wire error code declared by `contracts/memory.v2.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PortErrorCode {
    /// Request failed schema, range, or secret-scrubbing validation.
    InvalidInput,
    /// Caller presented a missing, expired, or revoked credential.
    Unauthenticated,
    /// Caller lacks a grant for the target bank or operation mode.
    AccessDenied,
    /// Referenced entry or bank does not exist.
    NotFound,
    /// Downstream database or embedder dependency is unavailable.
    BackendUnavailable,
}

/// Wire error payload returned by REST and CLI bindings on port failure.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortErrorPayload {
    /// Machine-readable port error code.
    pub error: PortErrorCode,
    /// Sanitized diagnostic message containing zero secret material.
    pub message: String,
}

/// Validation and protocol errors produced by `memory-proto`.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum MemoryProtoError {
    /// A required string field was empty or whitespace-only.
    #[error("field '{field}' must be non-empty")]
    EmptyField {
        /// Name of the offending field.
        field: &'static str,
    },
    /// A bank identifier violated the allowed path/slug grammar.
    #[error("bank identifier '{bank}' is invalid")]
    InvalidBankId {
        /// Rejected bank identifier.
        bank: String,
    },
    /// A numeric limit exceeded the configured protocol ceiling.
    #[error("field '{field}' value {value} is out of bounds ({min}..={max})")]
    OutOfRange {
        /// Name of the offending field.
        field: &'static str,
        /// Caller-supplied value.
        value: usize,
        /// Minimum allowed value.
        min: usize,
        /// Maximum allowed value.
        max: usize,
    },
    /// Recall omitted both `key` and `query`.
    #[error("recall requires a non-empty 'key' or 'query'")]
    MissingRecallTarget,
    /// Entry payload exceeded the maximum byte limit.
    #[error("field '{field}' exceeds maximum byte size {max_bytes}")]
    PayloadTooLarge {
        /// Name of the offending field.
        field: &'static str,
        /// Maximum allowed UTF-8 byte length.
        max_bytes: usize,
    },
    /// `valid_to` preceded `valid_from`.
    #[error("valid_to must be strictly after valid_from")]
    InvalidValidityWindow,
}

impl MemoryProtoError {
    /// Map this protocol validation failure to its declared port error code.
    #[must_use]
    pub const fn port_code(&self) -> PortErrorCode {
        PortErrorCode::InvalidInput
    }
}
