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
        ("agent-memory-token", r"\bam_[0-9a-f]{64}\b"),
    ];
    defs.into_iter()
        .map(|(kind, pat)| SecretRule {
            kind,
            pattern: Regex::new(pat).expect("static secret regex must compile"),
        })
        .collect()
});

static PEM_BLOCK_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|$)",
    )
    .expect("static pem block regex must compile")
});

static AUTH_HEADER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(authorization:[ \t]*(?:bearer|basic)[ \t]+)(\S+)")
        .expect("static auth header regex must compile")
});

/// Outcome of deterministic pre-LLM secret redaction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RedactionResult {
    /// Text with every matched secret replaced by `[REDACTED:<kind>]`.
    pub text: String,
    /// Rule kinds matched and redacted (without echoing any secret bytes).
    pub redacted_kinds: Vec<&'static str>,
}

fn is_auth_doc_placeholder(raw_token: &str) -> bool {
    let trimmed = raw_token.trim_matches(|c: char| matches!(c, '`' | '"' | '\'' | ')' | ',' | ';'));
    if trimmed.is_empty() {
        return true;
    }
    trimmed.starts_with('<')
        || trimmed.starts_with('$')
        || trimmed.starts_with('{')
        || trimmed.starts_with('[')
        || trimmed.starts_with("...")
        || trimmed == "…"
}

/// Inspect `text` for known secret formats and fail closed without echoing the match.
pub fn reject_secrets(text: &str) -> Result<(), MemoryStoreError> {
    for rule in SECRET_RULES.iter() {
        if rule.pattern.is_match(text) {
            return Err(MemoryStoreError::SecretDetected { kind: rule.kind });
        }
    }
    for cap in AUTH_HEADER_RE.captures_iter(text) {
        if let Some(tok) = cap.get(2)
            && !is_auth_doc_placeholder(tok.as_str())
        {
            return Err(MemoryStoreError::SecretDetected {
                kind: "http-authorization-header",
            });
        }
    }
    Ok(())
}

/// Deterministically redact all matched secrets before text crosses an external LLM boundary.
///
/// Redacts full PEM private key blocks (header + body + footer), all pattern rules in
/// `SECRET_RULES`, and non-placeholder `Authorization: Bearer|Basic` credentials.
#[must_use]
pub fn redact_secrets(text: &str) -> RedactionResult {
    let mut redacted_kinds = Vec::new();
    let mut current = text.to_owned();

    // Strip complete PEM private key blocks first so key material lines never survive.
    if PEM_BLOCK_RE.is_match(&current) {
        let count = PEM_BLOCK_RE.find_iter(&current).count();
        redacted_kinds.extend(std::iter::repeat_n("pem-private-key", count));
        current = PEM_BLOCK_RE
            .replace_all(&current, "[REDACTED:pem-private-key]")
            .into_owned();
    }

    for rule in SECRET_RULES.iter() {
        if rule.kind == "pem-private-key" {
            continue;
        }
        let count = rule.pattern.find_iter(&current).count();
        if count > 0 {
            redacted_kinds.extend(std::iter::repeat_n(rule.kind, count));
            let replacement = format!("[REDACTED:{}]", rule.kind);
            current = rule
                .pattern
                .replace_all(&current, replacement.as_str())
                .into_owned();
        }
    }

    let mut auth_out = String::with_capacity(current.len());
    let mut last_end = 0;
    for cap in AUTH_HEADER_RE.captures_iter(&current) {
        let Some(full) = cap.get(0) else {
            continue;
        };
        let Some(prefix) = cap.get(1) else {
            continue;
        };
        let Some(tok) = cap.get(2) else {
            continue;
        };
        if is_auth_doc_placeholder(tok.as_str()) {
            continue;
        }
        auth_out.push_str(&current[last_end..full.start()]);
        auth_out.push_str(prefix.as_str());
        auth_out.push_str("[REDACTED:http-authorization-header]");
        redacted_kinds.push("http-authorization-header");
        last_end = full.end();
    }
    if last_end > 0 {
        auth_out.push_str(&current[last_end..]);
        current = auth_out;
    }

    RedactionResult {
        text: current,
        redacted_kinds,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_real_http_authorization_headers() {
        for sample in [
            "Authorization: Bearer super_secret_token_value",
            "authorization: basic dXNlcjpwYXNzMTIzNDU2",
            "Authorization: Basic dXNlcjpw",
            "Authorization: Bearer shorttok1",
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
            "Header: Authorization: Bearer ${TOKEN}",
            "Accepts the `Authorization: Bearer` header only.",
            "Call with Authorization: Bearer ...",
            "Header: Authorization: Bearer [REDACTED:http-authorization-header]",
        ] {
            reject_secrets(doc).expect("documentation placeholder must not false-positive");
        }
    }

    #[test]
    fn scrubber_should_redact_all_secret_classes_and_pass_reject_check() {
        let gh_pat = format!("ghp_{}", "a1b2c3d4e5f6g7h8i9j0");
        let ant_key = format!("sk-ant-{}", "x1y2z3w4v5u6t7s8r9q0");
        let aws_key = format!("AKIA{}", "0123456789ABCDEF");
        let pem = "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcw\n-----END PRIVATE KEY-----";
        let payload = format!(
            "run trace: gh={gh_pat} ant={ant_key} aws={aws_key} hdr=Authorization: Bearer rawsecret999 key=\n{pem}\ndone"
        );

        let result = redact_secrets(&payload);
        assert!(result.redacted_kinds.contains(&"github-token"));
        assert!(result.redacted_kinds.contains(&"anthropic-api-key"));
        assert!(result.redacted_kinds.contains(&"aws-access-key"));
        assert!(result.redacted_kinds.contains(&"http-authorization-header"));
        assert!(result.redacted_kinds.contains(&"pem-private-key"));
        assert!(!result.text.contains(&gh_pat));
        assert!(!result.text.contains(&ant_key));
        assert!(!result.text.contains(&aws_key));
        assert!(!result.text.contains("rawsecret999"));
        assert!(!result.text.contains("MIIEvQIBADANBgkqhkiG9w0"));
        reject_secrets(&result.text).expect("redacted text must pass secret rejection");
    }
}
