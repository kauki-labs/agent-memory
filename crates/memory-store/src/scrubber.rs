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
            r"(?i)authorization:\s*(?:bearer|basic)\s+[A-Za-z0-9._~+/=-]{12,}",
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_real_http_authorization_headers() {
        for sample in [
            "Authorization: Bearer super_secret_token_value",
            "authorization: basic dXNlcjpwYXNzMTIzNDU2",
            "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1MSJ9.sig123456",
        ] {
            let err = reject_secrets(sample).expect_err("must reject credential header");
            assert!(matches!(
                err,
                MemoryStoreError::SecretDetected {
                    kind: "http-authorization-header"
                }
            ));
        }
    }

    #[test]
    fn allows_authorization_documentation_placeholders() {
        for doc in [
            "Send `Authorization: Bearer <token>` to the gateway.",
            "Header: Authorization: Bearer $TOKEN",
            "Accepts the `Authorization: Bearer` header only.",
            "Call with Authorization: Bearer ...",
        ] {
            reject_secrets(doc).expect("documentation placeholder must not false-positive");
        }
    }
}
