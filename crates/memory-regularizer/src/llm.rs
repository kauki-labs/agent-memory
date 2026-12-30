//! Pluggable LLM interface for offline Tier 2 -> Tier 3 regularization.

use std::future::Future;
use std::pin::Pin;

use crate::errors::RegularizerError;
use crate::schema::{ExistingCuratedSummary, LlmUsage, RegularizerLlmOutput, Tier2Entry};

/// Scrubbed prompt batch passed to a `RegularizerLlm` implementation.
#[derive(Debug, Clone)]
pub struct RegularizerPrompt {
    /// System instructions defining the strict extraction schema.
    pub system_prompt: String,
    /// Serialized, pre-redacted JSON user payload containing Tier 2 entries and existing curated keys.
    pub user_payload: String,
    /// Scrubbed Tier 2 entries in this batch (for deterministic local implementations).
    pub scrubbed_entries: Vec<Tier2Entry>,
    /// Existing curated entries in the target Tier 3 bank.
    pub existing_curated: Vec<ExistingCuratedSummary>,
    /// Configured model name.
    pub model: String,
    /// Configured max completion tokens.
    pub max_tokens: u32,
}

/// Structured result returned by one `RegularizerLlm::regularize` call.
#[derive(Debug, Clone)]
pub struct LlmCompletion {
    /// Raw JSON string returned by the model (parsed strictly by `Regularizer`).
    pub raw_json: String,
    /// Token and latency telemetry.
    pub usage: LlmUsage,
}

/// Boxed future helper for object-safe async traits.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Pluggable LLM backend used by `Regularizer`.
pub trait RegularizerLlm: Send + Sync {
    /// Distill one pre-scrubbed Tier 2 batch into strict candidate JSON.
    fn regularize<'a>(
        &'a self,
        prompt: &'a RegularizerPrompt,
    ) -> BoxFuture<'a, Result<LlmCompletion, RegularizerError>>;
}

/// Offline deterministic heuristic regularizer for CI and reproducible non-LLM baselines.
#[derive(Debug, Default, Clone)]
pub struct DeterministicRegularizerLlm;

impl RegularizerLlm for DeterministicRegularizerLlm {
    fn regularize<'a>(
        &'a self,
        _prompt: &'a RegularizerPrompt,
    ) -> BoxFuture<'a, Result<LlmCompletion, RegularizerError>> {
        Box::pin(async move {
            let empty = RegularizerLlmOutput {
                candidates: Vec::new(),
            };
            let raw_json = serde_json::to_string(&empty).map_err(|err| {
                RegularizerError::SchemaViolation {
                    reason: err.to_string(),
                }
            })?;
            Ok(LlmCompletion {
                raw_json,
                usage: LlmUsage::default(),
            })
        })
    }
}
