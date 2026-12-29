//! Cryptographic per-session token generation and SHA-256 hashing for Memory Seam v2.

use chrono::{DateTime, Utc};
use memory_proto::{BankMount, TrustTier};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::errors::MemoryStoreError;

/// Prefix identifying an opaque Memory Seam v2 bearer token.
pub const TOKEN_PREFIX: &str = "am_";

/// Request to mint a revocable scoped token stored as a SHA-256 hash in PostgreSQL.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MintTokenSpec {
    /// Authenticated principal name bound to this token.
    pub principal: String,
    /// Organization role bound to this token.
    pub role: String,
    /// Explicit mounted banks and access modes.
    pub mounts: Vec<BankMount>,
    /// Server-enforced trust tier stamped on entries written with this token.
    pub trust_stamp: TrustTier,
    /// Optional run identifier used for teardown and orphan crash sweeps.
    pub run_id: Option<String>,
    /// Hard UTC expiration timestamp.
    pub expires_at: DateTime<Utc>,
}

/// Newly minted opaque token returned once to the minting orchestrator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MintedToken {
    /// Database identifier used to revoke this token on teardown.
    pub token_id: Uuid,
    /// Opaque 256-bit bearer secret (never stored in plaintext or logged).
    pub bearer_token: String,
    /// Hard UTC expiration timestamp.
    pub expires_at: DateTime<Utc>,
}

/// Generate a fresh 256-bit cryptographically random opaque bearer token (`am_<64 hex>`).
pub fn generate_bearer_token() -> Result<String, MemoryStoreError> {
    let mut raw = [0u8; 32];
    getrandom::fill(&mut raw).map_err(|_| MemoryStoreError::RngFailure)?;
    Ok(format!("{TOKEN_PREFIX}{}", hex::encode(raw)))
}

/// Compute the SHA-256 digest stored in `tokens.token_hash`.
#[must_use]
pub fn hash_bearer_token(token: &str) -> Vec<u8> {
    let mut hasher = Sha256::new();
    hasher.update(token.as_bytes());
    hasher.finalize().to_vec()
}
