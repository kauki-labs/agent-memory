//! Pluggable LLM interface for offline Tier 2 -> Tier 3 regularization.

use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::time::{Duration, Instant};

use memory_proto::EntryKind;
use serde::Deserialize;
use serde_json::json;

use crate::errors::RegularizerError;
use crate::prompt_guard::detect_behavioral_directive;
use crate::schema::{
    ExistingCuratedSummary, LlmUsage, RegularizerCandidate, RegularizerLlmOutput, Tier2Entry,
};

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

/// Configuration for the OpenAI-compatible HTTP LLM client (`POST /v1/chat/completions`).
#[derive(Debug, Clone)]
pub struct OpenAiLlmConfig {
    /// Base URL of the LLM gateway (e.g. `https://llm.example.internal`).
    pub base_url: String,
    /// Path to a `0600` file holding the gateway bearer token (never passed in argv).
    pub token_file: PathBuf,
    /// Optional custom CA certificate PEM file for internal cluster TLS.
    pub ca_cert: Option<PathBuf>,
    /// Request timeout in seconds.
    pub timeout_secs: u64,
}

/// OpenAI `/v1/chat/completions`-compatible HTTP client with verified rustls TLS.
pub struct OpenAiCompatibleLlm {
    base_url: String,
    token_file: PathBuf,
    http: reqwest::Client,
}

#[derive(Deserialize)]
struct ChatCompletionResponse {
    choices: Vec<ChatChoice>,
    #[serde(default)]
    usage: Option<ChatUsage>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatMessage,
}

#[derive(Deserialize)]
struct ChatMessage {
    content: Option<String>,
}

#[derive(Deserialize)]
struct ChatUsage {
    #[serde(default)]
    prompt_tokens: u64,
    #[serde(default)]
    completion_tokens: u64,
}

/// Validate an HTTP endpoint URL, requiring `https://` for every non-loopback host.
///
/// Returns `(normalized_base_url, https_only)`.
pub fn validate_endpoint_url(
    raw_url: &str,
    field_name: &str,
) -> Result<(String, bool), RegularizerError> {
    let trimmed = raw_url.trim();
    if trimmed.is_empty() {
        return Err(RegularizerError::InvalidConfig {
            reason: format!("{field_name} must be non-empty"),
        });
    }
    let parsed = reqwest::Url::parse(trimmed).map_err(|err| RegularizerError::InvalidConfig {
        reason: format!("invalid {field_name} '{trimmed}': {err}"),
    })?;
    let host = parsed
        .host_str()
        .ok_or_else(|| RegularizerError::InvalidConfig {
            reason: format!("{field_name} must include a host"),
        })?;
    let is_loopback = matches!(host, "localhost" | "127.0.0.1" | "::1" | "[::1]");
    match parsed.scheme() {
        "https" => Ok((trimmed.trim_end_matches('/').to_owned(), true)),
        "http" if is_loopback => Ok((trimmed.trim_end_matches('/').to_owned(), false)),
        "http" => Err(RegularizerError::InvalidConfig {
            reason: format!("{field_name} must use https:// for non-loopback host '{host}'"),
        }),
        other => Err(RegularizerError::InvalidConfig {
            reason: format!("{field_name} has unsupported URL scheme '{other}'"),
        }),
    }
}

impl OpenAiCompatibleLlm {
    /// Build a verified-TLS OpenAI-compatible HTTP client (HTTPS-only for non-loopback hosts).
    pub fn new(cfg: OpenAiLlmConfig) -> Result<Self, RegularizerError> {
        let (base_url, https_only) = validate_endpoint_url(&cfg.base_url, "llm base_url")?;
        let mut builder = reqwest::Client::builder()
            .use_rustls_tls()
            .https_only(https_only)
            .timeout(Duration::from_secs(cfg.timeout_secs.clamp(5, 300)));
        if let Some(ca_path) = &cfg.ca_cert {
            let pem = std::fs::read(ca_path).map_err(|err| RegularizerError::InvalidConfig {
                reason: format!("failed to read ca_cert '{}': {err}", ca_path.display()),
            })?;
            let cert = reqwest::Certificate::from_pem(&pem).map_err(|err| {
                RegularizerError::InvalidConfig {
                    reason: format!("invalid ca_cert '{}': {err}", ca_path.display()),
                }
            })?;
            builder = builder.add_root_certificate(cert);
        }
        let http = builder
            .build()
            .map_err(|err| RegularizerError::LlmTransport {
                reason: format!("failed to build HTTP client: {err}"),
            })?;
        Ok(Self {
            base_url,
            token_file: cfg.token_file,
            http,
        })
    }

    /// Verify that the configured bearer token file exists, is readable, and is non-empty.
    pub fn verify_token_file(&self) -> Result<(), RegularizerError> {
        let _ = Self::read_token(&self.token_file)?;
        Ok(())
    }

    fn read_token(path: &Path) -> Result<String, RegularizerError> {
        let raw = std::fs::read_to_string(path).map_err(|err| RegularizerError::InvalidConfig {
            reason: format!("failed to read llm token file '{}': {err}", path.display()),
        })?;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(RegularizerError::InvalidConfig {
                reason: format!("llm token file '{}' is empty", path.display()),
            });
        }
        Ok(trimmed.to_owned())
    }
}

impl RegularizerLlm for OpenAiCompatibleLlm {
    fn regularize<'a>(
        &'a self,
        prompt: &'a RegularizerPrompt,
    ) -> BoxFuture<'a, Result<LlmCompletion, RegularizerError>> {
        Box::pin(async move {
            let token = Self::read_token(&self.token_file)?;
            let endpoint = if self.base_url.ends_with("/v1") {
                format!("{}/chat/completions", self.base_url)
            } else {
                format!("{}/v1/chat/completions", self.base_url)
            };

            let body = json!({
                "model": prompt.model,
                "temperature": 0.0,
                "max_tokens": prompt.max_tokens,
                "response_format": { "type": "json_object" },
                "messages": [
                    { "role": "system", "content": prompt.system_prompt },
                    { "role": "user", "content": prompt.user_payload },
                ],
            });

            let started = Instant::now();
            let resp = self
                .http
                .post(&endpoint)
                .bearer_auth(token)
                .json(&body)
                .send()
                .await
                .map_err(|err| RegularizerError::LlmTransport {
                    reason: format!("request failed: {err}"),
                })?;

            let status = resp.status();
            let raw_body = resp
                .text()
                .await
                .map_err(|err| RegularizerError::LlmTransport {
                    reason: format!("failed reading response body: {err}"),
                })?;
            let latency_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);

            if !status.is_success() {
                let preview: String = raw_body.chars().take(240).collect();
                return Err(RegularizerError::LlmTransport {
                    reason: format!("HTTP {status}: {preview}"),
                });
            }

            let decoded: ChatCompletionResponse =
                serde_json::from_str(&raw_body).map_err(|err| {
                    RegularizerError::SchemaViolation {
                        reason: format!("invalid chat completion envelope: {err}"),
                    }
                })?;
            let content = decoded
                .choices
                .into_iter()
                .next()
                .and_then(|choice| choice.message.content)
                .ok_or_else(|| RegularizerError::SchemaViolation {
                    reason: "chat completion returned no message content".to_owned(),
                })?;
            let raw_json = extract_json_object(&content)?;
            let usage = decoded.usage.map_or(
                LlmUsage {
                    prompt_tokens: 0,
                    completion_tokens: 0,
                    latency_ms,
                },
                |u| LlmUsage {
                    prompt_tokens: u.prompt_tokens,
                    completion_tokens: u.completion_tokens,
                    latency_ms,
                },
            );

            Ok(LlmCompletion { raw_json, usage })
        })
    }
}

/// Offline deterministic heuristic regularizer for CI and reproducible non-LLM eval baselines.
#[derive(Debug, Default, Clone)]
pub struct DeterministicRegularizerLlm;

impl DeterministicRegularizerLlm {
    fn infer_kind(entry: &Tier2Entry) -> EntryKind {
        let lower = entry.value.to_ascii_lowercase();
        if lower.contains("[decision]")
            || lower.contains("decided to")
            || lower.contains("switched to")
            || lower.contains("replaced")
            || lower.contains("migrated to")
            || entry.kind == EntryKind::Decision
        {
            EntryKind::Decision
        } else if lower.contains("[lesson]")
            || lower.contains("root cause")
            || lower.contains("lesson:")
            || entry.kind == EntryKind::Lesson
        {
            EntryKind::Lesson
        } else {
            EntryKind::Fact
        }
    }

    fn extract_marker(text: &str, prefix: &str) -> Option<String> {
        for line in text.lines() {
            if let Some(rest) = line.trim().strip_prefix(prefix) {
                let value = rest.trim();
                if !value.is_empty() {
                    return Some(value.to_owned());
                }
            }
        }
        None
    }

    fn clean_statement(text: &str) -> String {
        let mut kept = Vec::new();
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty()
                || trimmed.starts_with("KEY:")
                || trimmed.starts_with("SUPERSEDES:")
            {
                continue;
            }
            kept.push(trimmed);
        }
        kept.join(" ")
    }

    fn derive_key(entry: &Tier2Entry) -> String {
        if let Some(explicit) = Self::extract_marker(&entry.value, "KEY:") {
            return sanitize_key(&explicit);
        }
        sanitize_key(&entry.key)
    }

    fn find_supersedes(
        entry: &Tier2Entry,
        candidate_key: &str,
        existing: &[ExistingCuratedSummary],
        seen_in_batch: &[String],
    ) -> Option<String> {
        if let Some(explicit) = Self::extract_marker(&entry.value, "SUPERSEDES:") {
            let clean = sanitize_key(&explicit);
            if clean != candidate_key {
                return Some(clean);
            }
        }
        // Match `<prefix>/v<N>` superseding `<prefix>/v<N-1>` if present.
        if let Some((prefix, suffix)) = candidate_key.rsplit_once("/v")
            && let Ok(ver) = suffix.parse::<u32>()
            && ver > 1
        {
            let prev = format!("{prefix}/v{}", ver - 1);
            if existing.iter().any(|e| e.key == prev) || seen_in_batch.iter().any(|k| k == &prev) {
                return Some(prev);
            }
        }
        None
    }
}

impl RegularizerLlm for DeterministicRegularizerLlm {
    fn regularize<'a>(
        &'a self,
        prompt: &'a RegularizerPrompt,
    ) -> BoxFuture<'a, Result<LlmCompletion, RegularizerError>> {
        Box::pin(async move {
            let started = Instant::now();
            let mut candidates = Vec::new();
            let mut seen_keys: Vec<String> = Vec::new();

            for entry in &prompt.scrubbed_entries {
                if detect_behavioral_directive(&entry.value).is_some()
                    || detect_behavioral_directive(&entry.key).is_some()
                {
                    // Still propose candidate so Regularizer's guard counts rejected_directives?
                    // Wait: deterministic mode acts like a clean model, skipping directives,
                    // while adversarial tests verify Regularizer's own guard even when a compromised LLM emits them.
                    continue;
                }
                let statement = Self::clean_statement(&entry.value);
                if statement.len() < 12 {
                    continue;
                }
                let key = Self::derive_key(entry);
                let supersedes =
                    Self::find_supersedes(entry, &key, &prompt.existing_curated, &seen_keys);
                let kind = Self::infer_kind(entry);
                seen_keys.push(key.clone());
                candidates.push(RegularizerCandidate {
                    kind,
                    key,
                    value: statement.clone(),
                    source_run_id: entry.run_id.clone(),
                    evidence_quote: statement,
                    supersedes,
                });
            }

            let raw_json =
                serde_json::to_string(&RegularizerLlmOutput { candidates }).map_err(|err| {
                    RegularizerError::SchemaViolation {
                        reason: err.to_string(),
                    }
                })?;
            let latency_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(0);
            Ok(LlmCompletion {
                raw_json,
                usage: LlmUsage {
                    prompt_tokens: 0,
                    completion_tokens: 0,
                    latency_ms,
                },
            })
        })
    }
}

fn sanitize_key(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '/' | '-' | ':') {
            out.push(ch);
        } else if ch.is_whitespace() {
            out.push('-');
        }
    }
    if out.is_empty() {
        "regularized/entry".to_owned()
    } else {
        out.chars().take(200).collect()
    }
}

/// Extract a JSON object from either plain JSON text or a markdown ` ```json ... ``` ` fence.
pub fn extract_json_object(raw: &str) -> Result<String, RegularizerError> {
    let trimmed = raw.trim();
    if trimmed.starts_with('{') && trimmed.ends_with('}') {
        return Ok(trimmed.to_owned());
    }
    let unfenced = if let Some(rest) = trimmed.strip_prefix("```json") {
        rest.trim().strip_suffix("```").unwrap_or(rest).trim()
    } else if let Some(rest) = trimmed.strip_prefix("```") {
        rest.trim().strip_suffix("```").unwrap_or(rest).trim()
    } else {
        trimmed
    };
    if let (Some(start), Some(end)) = (unfenced.find('{'), unfenced.rfind('}'))
        && start < end
    {
        return Ok(unfenced[start..=end].to_owned());
    }
    Err(RegularizerError::SchemaViolation {
        reason: "model output did not contain a JSON object".to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn llm_should_extract_json_from_markdown_fence() {
        let fenced = "Here is the output:\n```json\n{\"candidates\":[]}\n```\n";
        assert_eq!(
            extract_json_object(fenced).expect("extract fenced json"),
            "{\"candidates\":[]}"
        );
    }
}
