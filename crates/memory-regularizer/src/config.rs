//! Explicit configuration for the offline Tier 2 -> Tier 3 memory regularizer.

use memory_proto::{TrustTier, validate_bank_id};

use crate::errors::RegularizerError;

/// Default OpenAI-compatible model identifier when `REGULARIZER_MODEL` is not overridden.
pub const DEFAULT_REGULARIZER_MODEL: &str = "openrouter/anthropic/claude-haiku-4.5";

/// Default completion token cap per batch when `REGULARIZER_MAX_TOKENS` is not overridden.
pub const DEFAULT_MAX_TOKENS: u32 = 2048;

/// Default number of Tier 2 entries processed per LLM batch call.
pub const DEFAULT_BATCH_SIZE: usize = 12;

/// Validated runtime configuration for `Regularizer`.
#[derive(Debug, Clone)]
pub struct RegularizerConfig {
    /// Read-only Tier 2 source bank identifier (for provenance tagging).
    pub source_bank: String,
    /// Target Tier 3 curated bank identifier.
    pub curated_bank: String,
    /// LLM model identifier sent to the configured gateway.
    pub model: String,
    /// Completion token ceiling per batch call.
    pub max_tokens: u32,
    /// Maximum Tier 2 entries included in one LLM request.
    pub batch_size: usize,
    /// Require every `evidence_quote` to appear verbatim inside its cited Tier 2 entry.
    pub require_evidence_grounding: bool,
    /// Hard output trust-tier ceiling (never `TrustTier::Authoritative`).
    pub max_output_trust: TrustTier,
    /// Revision stamp written onto regularized Tier 3 entries.
    pub revision: String,
}

impl RegularizerConfig {
    /// Validate configuration invariants, failing closed if `max_output_trust` is `Authoritative`.
    pub fn validate(&self) -> Result<(), RegularizerError> {
        validate_bank_id(&self.source_bank)?;
        validate_bank_id(&self.curated_bank)?;
        if self.model.trim().is_empty() {
            return Err(RegularizerError::InvalidConfig {
                reason: "model must be non-empty".to_owned(),
            });
        }
        if self.max_tokens == 0 || self.max_tokens > 32_768 {
            return Err(RegularizerError::InvalidConfig {
                reason: "max_tokens must be in 1..=32768".to_owned(),
            });
        }
        if self.batch_size == 0 || self.batch_size > 100 {
            return Err(RegularizerError::InvalidConfig {
                reason: "batch_size must be in 1..=100".to_owned(),
            });
        }
        if self.max_output_trust == TrustTier::Authoritative {
            return Err(RegularizerError::TrustCeilingExceeded {
                requested: TrustTier::Authoritative,
                ceiling: TrustTier::Trusted,
            });
        }
        if self.revision.trim().is_empty() {
            return Err(RegularizerError::InvalidConfig {
                reason: "revision must be non-empty".to_owned(),
            });
        }
        Ok(())
    }
}
