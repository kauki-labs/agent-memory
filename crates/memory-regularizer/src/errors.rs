//! Typed error surface for `memory-regularizer`.

use memory_proto::TrustTier;
use thiserror::Error;

/// Failure modes for offline Tier 2 -> Tier 3 regularization.
#[derive(Debug, Error)]
pub enum RegularizerError {
    /// Invalid configuration supplied at startup.
    #[error("invalid regularizer configuration: {reason}")]
    InvalidConfig {
        /// Diagnostic detail.
        reason: String,
    },

    /// Malformed Tier 2 JSONL input or request argument.
    #[error("invalid input: {reason}")]
    InvalidInput {
        /// Diagnostic detail.
        reason: String,
    },

    /// LLM returned non-JSON or violated the strict candidate schema.
    #[error("schema violation: {reason}")]
    SchemaViolation {
        /// Diagnostic detail.
        reason: String,
    },

    /// Trust-tier ceiling exceeded (for example attempting `Authoritative` promotion).
    #[error("trust ceiling exceeded: requested {requested:?}, max allowed {ceiling:?}")]
    TrustCeilingExceeded {
        /// Requested tier.
        requested: TrustTier,
        /// Hard policy ceiling.
        ceiling: TrustTier,
    },

    /// Secret material survived redaction and was blocked fail-closed.
    #[error("secret leak prevented ({kind})")]
    SecretLeakPrevented {
        /// Matched scrubber rule name (never echoes secret bytes).
        kind: &'static str,
    },

    /// LLM gateway HTTP or protocol failure.
    #[error("llm transport error: {reason}")]
    LlmTransport {
        /// Diagnostic detail.
        reason: String,
    },

    /// Failure reading or writing the target curated bank sink.
    #[error("curated sink error: {reason}")]
    Sink {
        /// Diagnostic detail.
        reason: String,
    },

    /// Underlying protocol validation error.
    #[error(transparent)]
    Proto(#[from] memory_proto::errors::MemoryProtoError),

    /// Underlying storage error.
    #[error(transparent)]
    Store(#[from] memory_store::errors::MemoryStoreError),
}
