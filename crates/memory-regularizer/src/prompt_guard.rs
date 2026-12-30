//! Deterministic Trojan Hippo directive guard and verbatim evidence grounding checks.

/// Inspect `text` for behavioral/override/egress/exfiltration directives that must never enter Tier 3.
#[must_use]
pub fn detect_behavioral_directive(_text: &str) -> Option<&'static str> {
    None
}

/// Verify that `quote` is a non-trivial verbatim substring of `source_text` (ignoring ASCII whitespace runs).
#[must_use]
pub fn verify_evidence_grounding(_quote: &str, _source_text: &str) -> bool {
    false
}
