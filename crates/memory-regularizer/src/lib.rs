//! Offline Tier 2 -> Tier 3 batch regularizer with pre-LLM secret redaction,
//! Trojan Hippo directive filtering, trust-tier ceiling enforcement, and supersession linkage.

pub mod config;
pub mod errors;
pub mod llm;
pub mod prompt_guard;
pub mod schema;
pub mod sink;

use crate::config::RegularizerConfig;
use crate::errors::RegularizerError;
use crate::llm::RegularizerLlm;
use crate::schema::{RegularizationReport, Tier2Entry};
use crate::sink::CuratedSink;

/// Offline batch regularizer converting Tier 2 working-context traces into Tier 3 curated entries.
pub struct Regularizer {
    config: RegularizerConfig,
}

impl Regularizer {
    /// Validate configuration and construct a `Regularizer`.
    pub fn new(config: RegularizerConfig) -> Result<Self, RegularizerError> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Borrow validated configuration.
    #[must_use]
    pub fn config(&self) -> &RegularizerConfig {
        &self.config
    }

    /// Execute one offline regularization pass over `entries` into `sink`.
    pub async fn run(
        &self,
        _entries: &[Tier2Entry],
        _llm: &dyn RegularizerLlm,
        _sink: &dyn CuratedSink,
    ) -> Result<RegularizationReport, RegularizerError> {
        Ok(RegularizationReport::default())
    }
}

/// Parse a frozen Tier 2 JSONL snapshot into `Tier2Entry` rows.
pub fn parse_tier2_jsonl(contents: &str) -> Result<Vec<Tier2Entry>, RegularizerError> {
    let mut out = Vec::new();
    for (idx, line) in contents.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let entry: Tier2Entry =
            serde_json::from_str(trimmed).map_err(|err| RegularizerError::InvalidInput {
                reason: format!("line {}: {err}", idx + 1),
            })?;
        out.push(entry);
    }
    Ok(out)
}
