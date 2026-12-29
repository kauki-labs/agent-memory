//! Configuration surface for the air-gapped `memory-embed` CPU service.

use std::net::SocketAddr;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::errors::EmbedError;

/// Default model identifier served by `memory-embed`.
pub const DEFAULT_MODEL_ID: &str = "BAAI/bge-small-en-v1.5";

/// Fixed output embedding dimensionality for `BAAI/bge-small-en-v1.5`.
pub const DEFAULT_EMBED_DIM: usize = 384;

/// Maximum number of input strings accepted in one `/v1/embeddings` batch.
pub const DEFAULT_MAX_BATCH: usize = 32;

/// Maximum UTF-8 byte length permitted for any single input string (`32 KiB`).
pub const DEFAULT_MAX_INPUT_BYTES: usize = 32 * 1024;

/// Maximum HTTP request body size (`1 MiB` + headroom for batch of 32 x 32 KiB).
pub const DEFAULT_MAX_BODY_BYTES: usize = 1_572_864;

/// Default CPU inference thread cap to protect shared cluster nodes.
pub const DEFAULT_THREADS: usize = 2;

/// Default bind address inside the pod.
pub const DEFAULT_BIND_ADDR: &str = "0.0.0.0:8081";

/// Embedding inference backend selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EmbedBackendKind {
    /// Local air-gapped Hugging Face Candle BERT (`BAAI/bge-small-en-v1.5` safetensors).
    CandleBert,
    /// Deterministic offline bag-of-trigrams backend for unit and integration tests.
    DeterministicTest,
}

/// Runtime configuration for `memory-embed`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbedConfig {
    /// Socket address to bind the HTTP listener on.
    pub bind_addr: SocketAddr,
    /// Local directory holding pinned `config.json`, `tokenizer.json`, and `model.safetensors`.
    pub model_dir: PathBuf,
    /// Declared model identifier returned in OpenAI-compatible responses.
    pub model_id: String,
    /// Maximum inputs per `/v1/embeddings` batch.
    pub max_batch: usize,
    /// Maximum UTF-8 bytes per individual input string.
    pub max_input_bytes: usize,
    /// Maximum HTTP request body bytes before rejecting with HTTP 413.
    pub max_body_bytes: usize,
    /// CPU thread pool cap.
    pub threads: usize,
    /// Selected inference backend.
    pub backend: EmbedBackendKind,
}

impl EmbedConfig {
    /// Build production defaults pointing at `model_dir`.
    #[must_use]
    pub fn standard(model_dir: PathBuf) -> Self {
        Self {
            bind_addr: DEFAULT_BIND_ADDR
                .parse()
                .expect("DEFAULT_BIND_ADDR is a valid SocketAddr"),
            model_dir,
            model_id: DEFAULT_MODEL_ID.to_owned(),
            max_batch: DEFAULT_MAX_BATCH,
            max_input_bytes: DEFAULT_MAX_INPUT_BYTES,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            threads: DEFAULT_THREADS,
            backend: EmbedBackendKind::CandleBert,
        }
    }

    /// Parse runtime settings from environment variables (`EMBED_*`).
    pub fn from_env() -> Result<Self, EmbedError> {
        let bind_raw =
            std::env::var("EMBED_BIND_ADDR").unwrap_or_else(|_| DEFAULT_BIND_ADDR.to_owned());
        let bind_addr: SocketAddr = bind_raw.parse().map_err(|_| EmbedError::InvalidConfig {
            field: "EMBED_BIND_ADDR",
            reason: format!("invalid socket address '{bind_raw}'"),
        })?;

        let model_dir = PathBuf::from(
            std::env::var("EMBED_MODEL_DIR")
                .unwrap_or_else(|_| "/models/bge-small-en-v1.5".to_owned()),
        );
        let model_id =
            std::env::var("EMBED_MODEL_ID").unwrap_or_else(|_| DEFAULT_MODEL_ID.to_owned());

        let max_batch = parse_positive_usize("EMBED_MAX_BATCH", DEFAULT_MAX_BATCH)?;
        let max_input_bytes =
            parse_positive_usize("EMBED_MAX_INPUT_BYTES", DEFAULT_MAX_INPUT_BYTES)?;
        let max_body_bytes = parse_positive_usize("EMBED_MAX_BODY_BYTES", DEFAULT_MAX_BODY_BYTES)?;
        let threads = parse_positive_usize("EMBED_THREADS", DEFAULT_THREADS)?;

        let backend = match std::env::var("EMBED_BACKEND")
            .unwrap_or_else(|_| "candle-bert".to_owned())
            .as_str()
        {
            "candle-bert" => EmbedBackendKind::CandleBert,
            "deterministic-test" => EmbedBackendKind::DeterministicTest,
            other => {
                return Err(EmbedError::InvalidConfig {
                    field: "EMBED_BACKEND",
                    reason: format!("unknown backend '{other}'"),
                });
            }
        };

        Ok(Self {
            bind_addr,
            model_dir,
            model_id,
            max_batch,
            max_input_bytes,
            max_body_bytes,
            threads,
            backend,
        })
    }
}

fn parse_positive_usize(var: &'static str, default: usize) -> Result<usize, EmbedError> {
    let Ok(raw) = std::env::var(var) else {
        return Ok(default);
    };
    let parsed: usize = raw.parse().map_err(|_| EmbedError::InvalidConfig {
        field: var,
        reason: format!("expected positive integer, got '{raw}'"),
    })?;
    if parsed == 0 {
        return Err(EmbedError::InvalidConfig {
            field: var,
            reason: "must be >= 1".to_owned(),
        });
    }
    Ok(parsed)
}
