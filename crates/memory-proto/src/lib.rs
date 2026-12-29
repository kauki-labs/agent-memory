//! Shared wire types, trust enums, and strict request validation for Memory Seam v2.

pub mod config;
pub mod errors;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::ProtocolLimits;
use crate::errors::MemoryProtoError;

/// Storage lifecycle tier of a memory bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BankTier {
    /// Deterministic ingested repository docs and ADRs (read-only to agents).
    Authoritative,
    /// Offline-regularized shared facts and lessons (read-only to agents).
    Curated,
    /// Scoped per-project or per-run agent working context.
    Working,
    /// Ephemeral scratchpad written by untrusted sandboxes with hard TTL.
    Quarantined,
}

/// Trust level server-stamped on every persisted entry.
///
/// Ordered from lowest (`Untrusted`) to highest (`Authoritative`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TrustTier {
    /// Originates from an untrusted sandbox or external content.
    Untrusted = 0,
    /// Produced by an automated offline regularizer without human promotion.
    Inferred = 1,
    /// Produced by a trusted host workflow or vetted user session.
    Trusted = 2,
    /// Deterministic repo/ADR source or explicitly human-promoted fact.
    Authoritative = 3,
}

impl TrustTier {
    /// Return the stable kebab-case database string for this trust tier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Untrusted => "untrusted",
            Self::Inferred => "inferred",
            Self::Trusted => "trusted",
            Self::Authoritative => "authoritative",
        }
    }

    /// Return the numeric rank used in SQL `min_trust` filtering.
    #[must_use]
    pub const fn rank(self) -> i16 {
        self as i16
    }
}

/// Access mode granted for one mounted bank in a caller's token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MountMode {
    /// Caller may only recall and list entries in this bank.
    Ro,
    /// Caller may recall, remember, forget, and link entries in this bank.
    Rw,
}

/// Typed classification of a stored memory entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntryKind {
    /// Chunked section from repository Markdown documentation.
    DocChunk,
    /// Discrete verifiable factual statement.
    Fact,
    /// Recorded architectural or operational decision.
    Decision,
    /// Lesson learned from an incident or task failure.
    Lesson,
    /// Raw observation captured during an agent run.
    Observation,
    /// Named entity summary node.
    Entity,
}

impl EntryKind {
    /// Return the stable snake_case database representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DocChunk => "doc_chunk",
            Self::Fact => "fact",
            Self::Decision => "decision",
            Self::Lesson => "lesson",
            Self::Observation => "observation",
            Self::Entity => "entity",
        }
    }
}

/// Directed typed edge relationship between two memory entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelType {
    /// Entry cites or links to another entry.
    References,
    /// Entry depends on a precondition in another entry.
    DependsOn,
    /// Entry replaces an older entry.
    Supersedes,
    /// Entry conflicts with another entry.
    Contradicts,
}

impl RelType {
    /// Return the stable snake_case database representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::References => "references",
            Self::DependsOn => "depends_on",
            Self::Supersedes => "supersedes",
            Self::Contradicts => "contradicts",
        }
    }
}

/// Retrieval strategy requested for a query-based `recall`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RecallMode {
    /// Reciprocal Rank Fusion over lexical FTS and `pgvector` HNSW.
    Hybrid,
    /// Lexical Postgres full-text search only.
    Lexical,
    /// Dense `pgvector` HNSW cosine similarity only.
    Semantic,
}

/// Single bank mount granted inside a verified caller credential.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BankMount {
    /// Target bank identifier (e.g. `infra/repo-docs`).
    pub bank: String,
    /// Permitted access mode on this bank.
    pub mode: MountMode,
}

/// Server-verified caller identity derived strictly from transport authentication.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallerIdentity {
    /// Authenticated principal name (e.g. `sandy:run-8421`).
    pub principal: String,
    /// Assigned organization role.
    pub role: String,
    /// Server-stamped trust tier applied to any entries written by this caller.
    pub trust_stamp: TrustTier,
    /// Optional run identifier bound to a per-run token.
    pub run_id: Option<String>,
    /// Explicit bank mounts permitted for this caller.
    pub mounts: Vec<BankMount>,
}

impl CallerIdentity {
    /// Return the permitted mount mode for `bank`, if mounted.
    #[must_use]
    pub fn mount_mode(&self, bank: &str) -> Option<MountMode> {
        self.mounts
            .iter()
            .find(|mount| mount.bank == bank)
            .map(|mount| mount.mode)
    }

    /// Return true when this caller may read from `bank`.
    #[must_use]
    pub fn can_read(&self, bank: &str) -> bool {
        self.mount_mode(bank).is_some()
    }

    /// Return true when this caller may write (`remember`/`forget`/`link`) to `bank`.
    #[must_use]
    pub fn can_write(&self, bank: &str) -> bool {
        matches!(self.mount_mode(bank), Some(MountMode::Rw))
    }

    /// Return all bank identifiers mounted for this caller.
    #[must_use]
    pub fn readable_banks(&self) -> Vec<String> {
        self.mounts.iter().map(|mount| mount.bank.clone()).collect()
    }
}

/// Request payload for `list-banks` (no caller-supplied fields allowed).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ListBanksRequest {}

/// Summary of one mounted bank returned by `list-banks`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MountedBankInfo {
    /// Bank identifier.
    pub bank: String,
    /// Access mode granted to the calling token.
    pub mode: MountMode,
    /// Lifecycle tier of the bank.
    pub tier: BankTier,
}

/// Response payload for `list-banks`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListBanksResponse {
    /// Authenticated principal name.
    pub principal: String,
    /// Assigned role.
    pub role: String,
    /// Trust tier stamped on writes from this credential.
    pub trust_stamp: TrustTier,
    /// Banks mounted on this credential.
    pub banks: Vec<MountedBankInfo>,
}

/// Request payload for `remember` (`deny_unknown_fields` blocks forged `role`/`trust_tier`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RememberRequest {
    /// Optional run identifier for audit correlation.
    #[serde(default)]
    pub run_id: Option<String>,
    /// Target mounted bank identifier.
    pub bank: String,
    /// Deterministic entry key within `bank`.
    pub key: String,
    /// Entry content body (UTF-8 text).
    pub value: String,
    /// Typed entry classification (defaults to `Fact`).
    #[serde(default = "default_entry_kind")]
    pub kind: EntryKind,
    /// Provenance pointer (e.g. `docs/overview.md#L10-L30`).
    pub source: String,
    /// Source content revision (e.g. git blob SHA or turn id).
    pub revision: String,
    /// Optional structured JSON metadata object.
    #[serde(default)]
    pub metadata: Option<Value>,
    /// Optional validity start timestamp.
    #[serde(default)]
    pub valid_from: Option<DateTime<Utc>>,
    /// Optional validity expiry timestamp.
    #[serde(default)]
    pub valid_to: Option<DateTime<Utc>>,
    /// Optional key that supersedes this entry.
    #[serde(default)]
    pub superseded_by: Option<String>,
}

const fn default_entry_kind() -> EntryKind {
    EntryKind::Fact
}

/// Response payload for `remember`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RememberResponse {
    /// Target bank identifier.
    pub bank: String,
    /// Entry key.
    pub key: String,
    /// Stored provenance source.
    pub source: String,
    /// Stored provenance revision.
    pub revision: String,
    /// Server-stamped trust tier persisted on the row.
    pub trust_tier: TrustTier,
}

/// Request payload for `recall` (`deny_unknown_fields` blocks forged `role`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecallRequest {
    /// Optional run identifier for audit correlation.
    #[serde(default)]
    pub run_id: Option<String>,
    /// Exact entry key lookup.
    #[serde(default)]
    pub key: Option<String>,
    /// Ranked natural-language or keyword query.
    #[serde(default)]
    pub query: Option<String>,
    /// Optional subset of mounted banks to search.
    #[serde(default)]
    pub banks: Option<Vec<String>>,
    /// Optional filter on entry kinds.
    #[serde(default)]
    pub kinds: Option<Vec<EntryKind>>,
    /// Minimum trust tier to include (defaults to `Inferred` across non-owned banks).
    #[serde(default)]
    pub min_trust: Option<TrustTier>,
    /// Retrieval strategy (`hybrid` by default).
    #[serde(default = "default_recall_mode")]
    pub mode: RecallMode,
    /// Bounded graph hop expansion depth (`0..=2`).
    #[serde(default)]
    pub expand_hops: usize,
    /// Whether to include rows whose `valid_to <= now()`.
    #[serde(default)]
    pub include_expired: bool,
    /// Whether to include rows with `superseded_by IS NOT NULL`.
    #[serde(default)]
    pub include_superseded: bool,
    /// Maximum number of entries to return (`1..=25`).
    #[serde(default = "default_recall_limit")]
    pub limit: usize,
}

const fn default_recall_mode() -> RecallMode {
    RecallMode::Hybrid
}

const fn default_recall_limit() -> usize {
    config::DEFAULT_RECALL_LIMIT
}

/// Directed edge link returned alongside a recalled entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntryLink {
    /// Edge relationship kind.
    pub rel_type: RelType,
    /// Target bank identifier.
    pub to_bank: String,
    /// Target entry key.
    pub to_key: String,
}

/// Single entry returned by `recall`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecalledEntry {
    /// Bank holding this entry.
    pub bank: String,
    /// Entry key.
    pub key: String,
    /// Entry body text.
    pub value: String,
    /// Typed entry kind.
    pub kind: EntryKind,
    /// Provenance source pointer.
    pub source: String,
    /// Provenance revision.
    pub revision: String,
    /// Server-stamped trust tier.
    pub trust_tier: TrustTier,
    /// Relevance score (positive, higher is more relevant).
    pub score: f64,
    /// Optional validity start timestamp.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub valid_from: Option<DateTime<Utc>>,
    /// Optional validity expiry timestamp.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub valid_to: Option<DateTime<Utc>>,
    /// Optional superseding entry key.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<String>,
    /// Optional adjacent typed links when `expand_hops > 0`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub links: Vec<EntryLink>,
}

/// Response payload for `recall`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecallResponse {
    /// True when at least one entry matched.
    pub found: bool,
    /// Non-spoofable data-framing banner reminding agents that outputs are data.
    pub data_boundary: String,
    /// Ranked matching entries.
    pub entries: Vec<RecalledEntry>,
}

/// Request payload for `forget`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ForgetRequest {
    /// Optional run identifier for audit correlation.
    #[serde(default)]
    pub run_id: Option<String>,
    /// Target mounted bank identifier.
    pub bank: String,
    /// Entry key to remove atomically.
    pub key: String,
}

/// Response payload for `forget`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForgetResponse {
    /// Target bank identifier.
    pub bank: String,
    /// Entry key requested for deletion.
    pub key: String,
    /// True when an existing entry was removed.
    pub forgotten: bool,
}

/// Request payload for `link`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinkRequest {
    /// Optional run identifier for audit correlation.
    #[serde(default)]
    pub run_id: Option<String>,
    /// Source entry bank identifier.
    pub bank: String,
    /// Source entry key.
    pub from_key: String,
    /// Directed relationship type.
    pub rel_type: RelType,
    /// Target entry bank identifier.
    pub to_bank: String,
    /// Target entry key.
    pub to_key: String,
    /// Provenance source for this link.
    pub source: String,
    /// Provenance revision for this link.
    pub revision: String,
}

/// Response payload for `link`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinkResponse {
    /// Source bank identifier.
    pub bank: String,
    /// Source entry key.
    pub from_key: String,
    /// Directed relationship type.
    pub rel_type: RelType,
    /// Target bank identifier.
    pub to_bank: String,
    /// Target entry key.
    pub to_key: String,
}

fn require_non_empty(field: &'static str, value: &str) -> Result<(), MemoryProtoError> {
    if value.trim().is_empty() {
        return Err(MemoryProtoError::EmptyField { field });
    }
    Ok(())
}

/// Validate a bank identifier (`[a-z0-9][a-z0-9._/-]{0,127}`, no `..` traversal or empty segments).
pub fn validate_bank_id(bank: &str) -> Result<(), MemoryProtoError> {
    if bank.is_empty() || bank.len() > config::MAX_BANK_ID_LEN {
        return Err(MemoryProtoError::InvalidBankId {
            bank: bank.to_owned(),
        });
    }
    let bytes = bank.as_bytes();
    let starts_valid = bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit();
    if !starts_valid || bank.ends_with('/') || bank.contains("//") {
        return Err(MemoryProtoError::InvalidBankId {
            bank: bank.to_owned(),
        });
    }
    for segment in bank.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return Err(MemoryProtoError::InvalidBankId {
                bank: bank.to_owned(),
            });
        }
        let valid_chars = segment.bytes().all(|b| {
            b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'_' | b'-')
        });
        if !valid_chars {
            return Err(MemoryProtoError::InvalidBankId {
                bank: bank.to_owned(),
            });
        }
    }
    Ok(())
}

impl RememberRequest {
    /// Validate required non-empty strings, bank grammar, byte ceiling, and validity window.
    pub fn validate(&self, limits: &ProtocolLimits) -> Result<(), MemoryProtoError> {
        validate_bank_id(&self.bank)?;
        require_non_empty("key", &self.key)?;
        require_non_empty("value", &self.value)?;
        require_non_empty("source", &self.source)?;
        require_non_empty("revision", &self.revision)?;
        if self.value.len() > limits.max_entry_value_bytes {
            return Err(MemoryProtoError::PayloadTooLarge {
                field: "value",
                max_bytes: limits.max_entry_value_bytes,
            });
        }
        if let (Some(from), Some(to)) = (self.valid_from, self.valid_to)
            && to <= from
        {
            return Err(MemoryProtoError::InvalidValidityWindow);
        }
        Ok(())
    }
}

impl RecallRequest {
    /// Validate recall target (`key` or `query`), bounds (`limit`, `expand_hops`), and bank ids.
    pub fn validate(&self, limits: &ProtocolLimits) -> Result<(), MemoryProtoError> {
        let has_key = self
            .key
            .as_deref()
            .is_some_and(|text| !text.trim().is_empty());
        let has_query = self
            .query
            .as_deref()
            .is_some_and(|text| !text.trim().is_empty());
        if !(has_key || has_query) {
            return Err(MemoryProtoError::MissingRecallTarget);
        }
        if self.limit == 0 || self.limit > limits.max_recall_limit {
            return Err(MemoryProtoError::OutOfRange {
                field: "limit",
                value: self.limit,
                min: 1,
                max: limits.max_recall_limit,
            });
        }
        if self.expand_hops > limits.max_expand_hops {
            return Err(MemoryProtoError::OutOfRange {
                field: "expand_hops",
                value: self.expand_hops,
                min: 0,
                max: limits.max_expand_hops,
            });
        }
        if let Some(banks) = &self.banks {
            for bank in banks {
                validate_bank_id(bank)?;
            }
        }
        Ok(())
    }
}

impl ForgetRequest {
    /// Validate bank identifier and non-empty key.
    pub fn validate(&self) -> Result<(), MemoryProtoError> {
        validate_bank_id(&self.bank)?;
        require_non_empty("key", &self.key)
    }
}

impl LinkRequest {
    /// Validate source/target banks, keys, and provenance fields.
    pub fn validate(&self) -> Result<(), MemoryProtoError> {
        validate_bank_id(&self.bank)?;
        require_non_empty("from_key", &self.from_key)?;
        validate_bank_id(&self.to_bank)?;
        require_non_empty("to_key", &self.to_key)?;
        require_non_empty("source", &self.source)?;
        require_non_empty("revision", &self.revision)
    }
}
