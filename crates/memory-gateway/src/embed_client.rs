//! HTTP client calling internal air-gapped `memory-embed` (`/v1/embeddings`).

use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::errors::GatewayError;

/// Client interface to the internal `memory-embed` OpenAI-compatible HTTP service.
#[derive(Debug, Clone)]
pub struct EmbedClient {
    http: reqwest::Client,
    endpoint: String,
}

#[derive(Serialize)]
struct EmbedRequest<'a> {
    input: &'a [&'a str],
}

#[derive(Deserialize)]
struct EmbedResponse {
    data: Vec<EmbedDataItem>,
}

#[derive(Deserialize)]
struct EmbedDataItem {
    embedding: Vec<f32>,
}

impl EmbedClient {
    /// Construct an HTTP embedder client with an explicit request timeout.
    pub fn new(base_url: &str, timeout_secs: u64) -> Result<Self, GatewayError> {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(timeout_secs))
            .build()
            .map_err(|err| GatewayError::BackendUnavailable(format!("init HTTP client: {err}")))?;
        let trimmed = base_url.trim_end_matches('/');
        Ok(Self {
            http,
            endpoint: format!("{trimmed}/v1/embeddings"),
        })
    }

    /// Embed a single text string into a dense 384-dim vector.
    pub async fn embed_one(&self, text: &str) -> Result<Vec<f32>, GatewayError> {
        let resp = self
            .http
            .post(&self.endpoint)
            .json(&EmbedRequest { input: &[text] })
            .send()
            .await
            .map_err(|err| {
                tracing::error!(error = %err, endpoint = %self.endpoint, "embedder request failed");
                GatewayError::BackendUnavailable("embedder unreachable".to_owned())
            })?;

        if !resp.status().is_success() {
            let status = resp.status();
            tracing::error!(%status, endpoint = %self.endpoint, "embedder returned non-success");
            return Err(GatewayError::BackendUnavailable(format!(
                "embedder returned HTTP {status}"
            )));
        }

        let body: EmbedResponse = resp.json().await.map_err(|err| {
            tracing::error!(error = %err, "failed to decode embedder response");
            GatewayError::BackendUnavailable("invalid embedder response".to_owned())
        })?;
        body.data
            .into_iter()
            .next()
            .map(|item| item.embedding)
            .ok_or_else(|| {
                GatewayError::BackendUnavailable("embedder returned empty data".to_owned())
            })
    }
}
