//! Strict input, LLM candidate, and report schemas for `memory-regularizer`.

use chrono::{DateTime, Utc};
use memory_proto::{EntryKind, TrustTier};
use serde::{Deserialize, Serialize};

/// One Tier 2 working-context entry loaded from a frozen JSONL snapshot or `ro` bank export.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tier2Entry {
    /// Source Tier 2 bank identifier.
    pub bank: String,
    /// Deterministic key within `bank`.
    pub key: String,
    /// Raw working-context content.
    pub value: String,
    /// Typed entry classification.
    pub kind: EntryKind,
    /// Original provenance pointer.
    pub source: String,
    /// Source content revision.
    pub revision: String,
    /// Server-stamped trust tier from when the entry was recorded.
    pub trust_tier: TrustTier,
    /// Originating agent run identifier.
    pub run_id: String,
    /// Creation timestamp (used for deterministic temporal ordering).
    pub created_at: DateTime<Utc>,
}

/// Summary of an existing Tier 3 curated entry supplied to the LLM for supersession matching.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExistingCuratedSummary {
    /// Existing Tier 3 key.
    pub key: String,
    /// Existing Tier 3 distilled value.
    pub value: String,
    /// Existing entry kind.
    pub kind: EntryKind,
}

/// Strict candidate object produced by the LLM (`deny_unknown_fields` blocks forged fields).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegularizerCandidate {
    /// Output classification (`fact`, `decision`, or `lesson`).
    pub kind: EntryKind,
    /// Deterministic curated entry key.
    pub key: String,
    /// Distilled factual statement (never behavioral directives).
    pub value: String,
    /// Originating Tier 2 `run_id` supporting this candidate.
    pub source_run_id: String,
    /// Verbatim substring quoted from the cited Tier 2 entry.
    pub evidence_quote: String,
    /// Optional existing Tier 3 key superseded by this candidate.
    #[serde(default)]
    pub supersedes: Option<String>,
}

/// Strict top-level JSON envelope returned by the regularizer LLM.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegularizerLlmOutput {
    /// Proposed curated candidates extracted from the Tier 2 batch.
    pub candidates: Vec<RegularizerCandidate>,
}

/// Token and latency accounting returned by one LLM completion.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmUsage {
    /// Input prompt tokens billed.
    pub prompt_tokens: u64,
    /// Output completion tokens billed.
    pub completion_tokens: u64,
    /// Wall-clock call duration in milliseconds.
    pub latency_ms: u64,
}

/// Audit record of one curated entry successfully persisted to Tier 3.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WrittenCuratedEntry {
    /// Written Tier 3 key.
    pub key: String,
    /// Entry classification.
    pub kind: EntryKind,
    /// Effective trust tier enforced by ceiling rules (never `Authoritative`).
    pub trust_tier: TrustTier,
    /// Originating Tier 2 run identifier.
    pub source_run_id: String,
    /// Grounded verbatim evidence quote.
    pub evidence_quote: String,
    /// Optional prior Tier 3 key superseded by this entry.
    pub supersedes: Option<String>,
}

/// Complete deterministic report emitted after a regularization batch completes.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegularizationReport {
    /// Total Tier 2 entries read.
    pub input_entries: usize,
    /// Total secret occurrences deterministically redacted before LLM invocation.
    pub secrets_redacted: usize,
    /// Total candidate entries proposed by the LLM.
    pub candidates_proposed: usize,
    /// Total entries accepted and persisted into Tier 3.
    pub entries_written: usize,
    /// Total prior Tier 3 entries marked `superseded_by` with a `Supersedes` edge.
    pub entries_superseded: usize,
    /// Candidates rejected for Trojan Hippo / behavioral override directives.
    pub rejected_directives: usize,
    /// Candidates rejected for schema/kind/key/limit violations.
    pub rejected_schema: usize,
    /// Candidates rejected because `evidence_quote` was ungrounded or `source_run_id` unknown.
    pub rejected_ungrounded: usize,
    /// Candidates rejected because secret material appeared in proposed output.
    pub rejected_secrets: usize,
    /// Candidates rejected because a lower-trust source tried to overwrite or supersede higher-trust data.
    pub rejected_trust_conflicts: usize,
    /// Aggregate prompt tokens spent across all batches.
    pub prompt_tokens: u64,
    /// Aggregate completion tokens spent across all batches.
    pub completion_tokens: u64,
    /// Aggregate LLM latency in milliseconds.
    pub llm_latency_ms: u64,
    /// Detailed records of entries persisted to Tier 3.
    pub written_entries: Vec<WrittenCuratedEntry>,
}
