//! Deterministic secret detection rejecting credential material prior to persistence.

use std::sync::LazyLock;

use regex::Regex;

use crate::errors::MemoryStoreError;

struct SecretRule {
    kind: &'static str,
    pattern: Regex,
}

static SECRET_RULES: LazyLock<Vec<SecretRule>> = LazyLock::new(|| {
    let defs = [
        ("github-token", r"\bgh[pousr]_[A-Za-z0-9]{16,}\b"),
        (
            "github-fine-grained-pat",
            r"\bgithub_pat_[A-Za-z0-9_]{16,}\b",
        ),
        ("anthropic-api-key", r"\bsk-ant-[A-Za-z0-9_-]{16,}\b"),
        ("openai-api-key", r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b"),
        ("google-api-key", r"\bAIza[0-9A-Za-z_-]{35}\b"),
        ("aws-access-key", r"\bAKIA[0-9A-Z]{16}\b"),
        ("pem-private-key", r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
        (
            "http-authorization-header",
            r"(?i)authorization:\s*(?:bearer|basic)\s+\S+",
        ),
        ("agent-memory-token", r"\bam_[0-9a-f]{64}\b"),
    ];
    defs.into_iter()
        .map(|(kind, pat)| SecretRule {
            kind,
            pattern: Regex::new(pat).expect("static secret regex must compile"),
        })
        .collect()
});

/// Inspect `text` for known secret formats and fail closed without echoing the match.
pub fn reject_secrets(text: &str) -> Result<(), MemoryStoreError> {
    for rule in SECRET_RULES.iter() {
        if rule.pattern.is_match(text) {
            return Err(MemoryStoreError::SecretDetected { kind: rule.kind });
        }
    }
    Ok(())
}
