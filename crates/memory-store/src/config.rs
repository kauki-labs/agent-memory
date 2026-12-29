//! Configuration types for PostgreSQL `memory-store` retrieval and limits.

use memory_proto::config::ProtocolLimits;
use serde::{Deserialize, Serialize};

/// Default embedding dimension for `BAAI/bge-small-en-v1.5`.
pub const DEFAULT_EMBED_DIM: usize = 384;

/// Default Reciprocal Rank Fusion constant (`k = 60` per Cormack et al.).
pub const DEFAULT_RRF_K: f64 = 60.0;

/// Default candidate pool multiplier per lane prior to RRF merging.
pub const DEFAULT_CANDIDATE_MULTIPLIER: usize = 4;

/// Default embedding model name recorded on newly provisioned banks.
pub const DEFAULT_EMBED_MODEL: &str = "BAAI/bge-small-en-v1.5";

/// Tunable storage and retrieval settings for `PgMemoryStore`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoreConfig {
    /// Protocol-level input ceilings.
    pub limits: ProtocolLimits,
    /// Reciprocal Rank Fusion damping constant `k`.
    pub rrf_k: f64,
    /// Per-lane candidate multiplier (`limit * candidate_multiplier`).
    pub candidate_multiplier: usize,
    /// Expected dense vector dimensionality.
    pub embed_dim: usize,
    /// Default embedding model identifier stamped on new banks.
    pub embed_model: String,
    /// Whether semantic queries force `SET LOCAL hnsw.iterative_scan = strict_order`.
    pub enforce_iterative_scan: bool,
}

impl StoreConfig {
    /// Construct production defaults with every field named explicitly.
    #[must_use]
    pub fn standard() -> Self {
        Self {
            limits: ProtocolLimits::standard(),
            rrf_k: DEFAULT_RRF_K,
            candidate_multiplier: DEFAULT_CANDIDATE_MULTIPLIER,
            embed_dim: DEFAULT_EMBED_DIM,
            embed_model: DEFAULT_EMBED_MODEL.to_owned(),
            enforce_iterative_scan: true,
        }
    }

    /// Return a copy with `enforce_iterative_scan` set (used by adversarial starvation control tests).
    #[must_use]
    pub fn with_iterative_scan(mut self, enabled: bool) -> Self {
        self.enforce_iterative_scan = enabled;
        self
    }
}
