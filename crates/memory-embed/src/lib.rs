//! Air-gapped CPU HTTP embedding server for Memory Seam v2 (`/v1/embeddings`, `/healthz`, `/metrics`).

pub mod backend;
pub mod config;
pub mod errors;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use axum::extract::{DefaultBodyLimit, State};
use axum::http::header::CONTENT_TYPE;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};

use crate::backend::{CandleBertBackend, DeterministicTestBackend, EmbedBackend};
use crate::config::{EmbedBackendKind, EmbedConfig};
use crate::errors::EmbedError;

/// OpenAI-compatible input field accepting either one string or a batch of strings.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum EmbedInput {
    /// Single UTF-8 string.
    Single(String),
    /// Ordered batch of UTF-8 strings.
    Batch(Vec<String>),
}

impl EmbedInput {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(s) => vec![s],
            Self::Batch(v) => v,
        }
    }
}

/// Request body for `POST /v1/embeddings`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmbeddingsRequest {
    /// Optional model identifier (must match the loaded model when supplied).
    #[serde(default)]
    pub model: Option<String>,
    /// Text or batch of texts to embed.
    pub input: EmbedInput,
}

/// Single embedding record returned inside `EmbeddingsResponse`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingItem {
    /// OpenAI-compatible object tag (`"embedding"`).
    pub object: String,
    /// Zero-based index matching the input batch order.
    pub index: usize,
    /// L2-normalized dense embedding vector.
    pub embedding: Vec<f32>,
}

/// Token usage summary returned inside `EmbeddingsResponse`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingUsage {
    /// Total tokens processed across the batch.
    pub prompt_tokens: usize,
    /// Equal to `prompt_tokens` for embedding-only calls.
    pub total_tokens: usize,
}

/// Response body for `POST /v1/embeddings`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingsResponse {
    /// OpenAI-compatible object tag (`"list"`).
    pub object: String,
    /// Active embedding model identifier.
    pub model: String,
    /// Ordered embedding vectors.
    pub data: Vec<EmbeddingItem>,
    /// Token accounting summary.
    pub usage: EmbeddingUsage,
}

/// Health payload returned by `GET /healthz`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthResponse {
    /// Service readiness string (`"ok"`).
    pub status: String,
    /// Loaded model identifier.
    pub model: String,
    /// Output vector dimensionality.
    pub dimensions: usize,
    /// Active inference backend name.
    pub backend: String,
}

#[derive(Debug, Default)]
struct EmbedMetrics {
    requests_ok: AtomicU64,
    requests_err: AtomicU64,
    items_embedded: AtomicU64,
    duration_micros_sum: AtomicU64,
}

impl EmbedMetrics {
    fn render_prometheus(&self) -> String {
        let ok = self.requests_ok.load(Ordering::Relaxed);
        let err = self.requests_err.load(Ordering::Relaxed);
        let items = self.items_embedded.load(Ordering::Relaxed);
        let micros = self.duration_micros_sum.load(Ordering::Relaxed);
        let secs = (micros as f64) / 1_000_000.0;

        format!(
            concat!(
                "# HELP memory_embed_requests_total Total embedding HTTP requests.\n",
                "# TYPE memory_embed_requests_total counter\n",
                "memory_embed_requests_total{{outcome=\"ok\"}} {ok}\n",
                "memory_embed_requests_total{{outcome=\"error\"}} {err}\n",
                "# HELP memory_embed_items_total Total text items embedded.\n",
                "# TYPE memory_embed_items_total counter\n",
                "memory_embed_items_total {items}\n",
                "# HELP memory_embed_duration_seconds_sum Cumulative inference seconds.\n",
                "# TYPE memory_embed_duration_seconds_sum counter\n",
                "memory_embed_duration_seconds_sum {secs:.6}\n",
                "# HELP memory_embed_duration_seconds_count Count of completed inference batches.\n",
                "# TYPE memory_embed_duration_seconds_count counter\n",
                "memory_embed_duration_seconds_count {ok}\n",
            ),
            ok = ok,
            err = err,
            items = items,
            secs = secs,
        )
    }
}

/// Shared application state for the `memory-embed` HTTP router.
#[derive(Clone)]
pub struct EmbedAppState {
    backend: Arc<dyn EmbedBackend>,
    config: EmbedConfig,
    metrics: Arc<EmbedMetrics>,
}

impl EmbedAppState {
    /// Construct state from an explicit configuration and backend implementation.
    #[must_use]
    pub fn new(config: EmbedConfig, backend: Arc<dyn EmbedBackend>) -> Self {
        Self {
            backend,
            config,
            metrics: Arc::new(EmbedMetrics::default()),
        }
    }

    /// Initialize the configured backend from `config` (failing closed if local model files are missing).
    pub fn from_config(config: EmbedConfig) -> Result<Self, EmbedError> {
        let backend: Arc<dyn EmbedBackend> = match config.backend {
            EmbedBackendKind::CandleBert => Arc::new(CandleBertBackend::load_from_dir(
                &config.model_dir,
                config.model_id.clone(),
            )?),
            EmbedBackendKind::DeterministicTest => {
                Arc::new(DeterministicTestBackend::new(config.model_id.clone()))
            }
        };
        Ok(Self::new(config, backend))
    }
}

/// Build the `memory-embed` Axum router with strict body-size enforcement.
pub fn build_router(state: EmbedAppState) -> Router {
    let body_limit = state.config.max_body_bytes;
    Router::new()
        .route("/v1/embeddings", post(handle_embeddings))
        .route("/healthz", get(handle_healthz))
        .route("/metrics", get(handle_metrics))
        .layer(DefaultBodyLimit::max(body_limit))
        .with_state(state)
}

async fn handle_healthz(State(state): State<EmbedAppState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok".to_owned(),
        model: state.backend.model_id().to_owned(),
        dimensions: state.backend.dimensions(),
        backend: state.backend.backend_name().to_owned(),
    })
}

async fn handle_metrics(
    State(state): State<EmbedAppState>,
) -> ([(axum::http::HeaderName, &'static str); 1], String) {
    (
        [(CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")],
        state.metrics.render_prometheus(),
    )
}

async fn handle_embeddings(
    State(state): State<EmbedAppState>,
    Json(req): Json<EmbeddingsRequest>,
) -> Result<Json<EmbeddingsResponse>, EmbedError> {
    if let Some(requested) = req.model.as_deref()
        && requested != state.backend.model_id()
    {
        state.metrics.requests_err.fetch_add(1, Ordering::Relaxed);
        return Err(EmbedError::ModelMismatch {
            requested: requested.to_owned(),
            active: state.backend.model_id().to_owned(),
        });
    }

    let inputs = req.input.into_vec();
    if inputs.is_empty() || inputs.len() > state.config.max_batch {
        state.metrics.requests_err.fetch_add(1, Ordering::Relaxed);
        return Err(EmbedError::InvalidBatchSize {
            actual: inputs.len(),
            max_batch: state.config.max_batch,
        });
    }

    for (index, item) in inputs.iter().enumerate() {
        if item.trim().is_empty() {
            state.metrics.requests_err.fetch_add(1, Ordering::Relaxed);
            return Err(EmbedError::EmptyInput { index });
        }
        if item.len() > state.config.max_input_bytes {
            state.metrics.requests_err.fetch_add(1, Ordering::Relaxed);
            return Err(EmbedError::InputTooLarge {
                index,
                actual_bytes: item.len(),
                max_bytes: state.config.max_input_bytes,
            });
        }
    }

    let batch_len = inputs.len();
    let backend = Arc::clone(&state.backend);
    let started = Instant::now();

    let (vectors, total_tokens) = tokio::task::spawn_blocking(move || backend.embed_batch(&inputs))
        .await
        .map_err(|err| {
            state.metrics.requests_err.fetch_add(1, Ordering::Relaxed);
            EmbedError::Inference(format!("worker join error: {err}"))
        })?
        .inspect_err(|_| {
            state.metrics.requests_err.fetch_add(1, Ordering::Relaxed);
        })?;

    let elapsed_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
    state.metrics.requests_ok.fetch_add(1, Ordering::Relaxed);
    state
        .metrics
        .items_embedded
        .fetch_add(batch_len as u64, Ordering::Relaxed);
    state
        .metrics
        .duration_micros_sum
        .fetch_add(elapsed_us, Ordering::Relaxed);

    let data = vectors
        .into_iter()
        .enumerate()
        .map(|(index, embedding)| EmbeddingItem {
            object: "embedding".to_owned(),
            index,
            embedding,
        })
        .collect();

    Ok(Json(EmbeddingsResponse {
        object: "list".to_owned(),
        model: state.backend.model_id().to_owned(),
        data,
        usage: EmbeddingUsage {
            prompt_tokens: total_tokens,
            total_tokens,
        },
    }))
}
