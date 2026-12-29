//! Typed error surface for `memory-embed`.

use std::path::PathBuf;

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Serialize;

/// Errors produced by `memory-embed` startup, validation, or inference.
#[derive(Debug, thiserror::Error)]
pub enum EmbedError {
    /// Invalid environment or runtime configuration value.
    #[error("invalid configuration for {field}: {reason}")]
    InvalidConfig {
        /// Variable or field name.
        field: &'static str,
        /// Human-readable validation failure.
        reason: String,
    },

    /// Required offline model file is absent from `EMBED_MODEL_DIR`.
    #[error("missing required local model artifact: {}", path.display())]
    MissingModelArtifact {
        /// Missing file path on disk.
        path: PathBuf,
    },

    /// Request batch is empty or exceeds `max_batch`.
    #[error("invalid embedding batch size {actual}: must be between 1 and {max_batch}")]
    InvalidBatchSize {
        /// Submitted batch length.
        actual: usize,
        /// Configured batch ceiling.
        max_batch: usize,
    },

    /// Single input string is empty or whitespace-only.
    #[error("embedding input at index {index} must be non-empty")]
    EmptyInput {
        /// Zero-based index inside the batch.
        index: usize,
    },

    /// Single input string exceeds `max_input_bytes`.
    #[error(
        "embedding input at index {index} ({actual_bytes} bytes) exceeds limit of {max_bytes} bytes"
    )]
    InputTooLarge {
        /// Zero-based index inside the batch.
        index: usize,
        /// Submitted UTF-8 byte length.
        actual_bytes: usize,
        /// Configured byte ceiling.
        max_bytes: usize,
    },

    /// Requested model name does not match the loaded local model.
    #[error("model '{requested}' is not loaded; active model is '{active}'")]
    ModelMismatch {
        /// Caller-supplied model name.
        requested: String,
        /// Loaded model identifier.
        active: String,
    },

    /// Inference or tokenizer failure.
    #[error("embedding inference failed: {0}")]
    Inference(String),
}

#[derive(Serialize)]
struct ErrorEnvelope<'a> {
    error: ErrorBody<'a>,
}

#[derive(Serialize)]
struct ErrorBody<'a> {
    code: &'a str,
    message: String,
}

impl EmbedError {
    /// Map this error to its HTTP status and machine-readable code.
    #[must_use]
    pub const fn http_status_and_code(&self) -> (StatusCode, &'static str) {
        match self {
            Self::InvalidConfig { .. } | Self::MissingModelArtifact { .. } => {
                (StatusCode::SERVICE_UNAVAILABLE, "model-unavailable")
            }
            Self::InvalidBatchSize { .. }
            | Self::EmptyInput { .. }
            | Self::ModelMismatch { .. } => (StatusCode::BAD_REQUEST, "invalid-input"),
            Self::InputTooLarge { .. } => (StatusCode::PAYLOAD_TOO_LARGE, "payload-too-large"),
            Self::Inference(_) => (StatusCode::INTERNAL_SERVER_ERROR, "inference-failed"),
        }
    }
}

impl IntoResponse for EmbedError {
    fn into_response(self) -> Response {
        let (status, code) = self.http_status_and_code();
        let body = ErrorEnvelope {
            error: ErrorBody {
                code,
                message: self.to_string(),
            },
        };
        (status, Json(body)).into_response()
    }
}
