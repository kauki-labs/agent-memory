//! Air-gapped CPU embedding backends (local Candle BERT and deterministic test backend).

use std::path::Path;

use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config as BertConfig};
use sha2::{Digest, Sha256};
use tokenizers::{PaddingParams, PaddingStrategy, Tokenizer, TruncationParams};

use crate::config::DEFAULT_EMBED_DIM;
use crate::errors::EmbedError;

/// Pluggable dense embedding backend.
pub trait EmbedBackend: Send + Sync {
    /// Identifier of the loaded embedding model.
    fn model_id(&self) -> &str;

    /// Output vector dimensionality.
    fn dimensions(&self) -> usize;

    /// Short backend name exposed in `/healthz`.
    fn backend_name(&self) -> &'static str;

    /// Embed a non-empty validated batch of UTF-8 strings into L2-normalized dense vectors.
    fn embed_batch(&self, inputs: &[String]) -> Result<(Vec<Vec<f32>>, usize), EmbedError>;
}

/// Offline pure-Rust Hugging Face Candle BERT embedder (`BAAI/bge-small-en-v1.5`).
///
/// Loads `config.json`, `tokenizer.json`, and `model.safetensors` strictly from `model_dir`
/// without making any network calls. Fails closed at startup if any file is absent.
pub struct CandleBertBackend {
    model_id: String,
    dimensions: usize,
    model: BertModel,
    tokenizer: Tokenizer,
    device: Device,
}

impl CandleBertBackend {
    /// Load pinned model artifacts strictly from `model_dir`.
    pub fn load_from_dir(model_dir: &Path, model_id: String) -> Result<Self, EmbedError> {
        let config_path = model_dir.join("config.json");
        let tokenizer_path = model_dir.join("tokenizer.json");
        let weights_path = model_dir.join("model.safetensors");

        for required in [&config_path, &tokenizer_path, &weights_path] {
            if !required.is_file() {
                return Err(EmbedError::MissingModelArtifact {
                    path: required.clone(),
                });
            }
        }

        let config_raw = std::fs::read_to_string(&config_path)
            .map_err(|err| EmbedError::Inference(format!("read config.json: {err}")))?;
        let bert_config: BertConfig = serde_json::from_str(&config_raw)
            .map_err(|err| EmbedError::Inference(format!("parse config.json: {err}")))?;
        let dimensions = bert_config.hidden_size;

        let mut tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|err| EmbedError::Inference(format!("load tokenizer.json: {err}")))?;
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: bert_config.max_position_embeddings.min(512),
                ..TruncationParams::default()
            }))
            .map_err(|err| EmbedError::Inference(format!("configure truncation: {err}")))?;
        tokenizer.with_padding(Some(PaddingParams {
            strategy: PaddingStrategy::BatchLongest,
            ..PaddingParams::default()
        }));

        let device = Device::Cpu;
        // Load safetensors directly from the immutable local path (zero unsafe mmap required).
        let weights_bytes = std::fs::read(&weights_path)
            .map_err(|err| EmbedError::Inference(format!("read model.safetensors: {err}")))?;
        let vb = VarBuilder::from_buffered_safetensors(weights_bytes, DType::F32, &device)
            .map_err(|err| EmbedError::Inference(format!("parse model.safetensors: {err}")))?;
        let model = BertModel::load(vb, &bert_config)
            .map_err(|err| EmbedError::Inference(format!("load BertModel weights: {err}")))?;

        Ok(Self {
            model_id,
            dimensions,
            model,
            tokenizer,
            device,
        })
    }
}

impl EmbedBackend for CandleBertBackend {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn dimensions(&self) -> usize {
        self.dimensions
    }

    fn backend_name(&self) -> &'static str {
        "candle-bert"
    }

    fn embed_batch(&self, inputs: &[String]) -> Result<(Vec<Vec<f32>>, usize), EmbedError> {
        let refs: Vec<&str> = inputs.iter().map(String::as_str).collect();
        let encodings = self
            .tokenizer
            .encode_batch(refs, true)
            .map_err(|err| EmbedError::Inference(format!("tokenize batch: {err}")))?;

        let mut total_tokens = 0_usize;
        let mut token_ids_rows: Vec<Tensor> = Vec::with_capacity(encodings.len());
        let mut attention_rows: Vec<Tensor> = Vec::with_capacity(encodings.len());
        let mut token_type_rows: Vec<Tensor> = Vec::with_capacity(encodings.len());

        for enc in &encodings {
            let ids = enc.get_ids();
            let mask = enc.get_attention_mask();
            let types = enc.get_type_ids();
            total_tokens += mask.iter().filter(|&&m| m != 0).count();

            token_ids_rows.push(
                Tensor::new(ids, &self.device)
                    .map_err(|err| EmbedError::Inference(format!("token tensor: {err}")))?,
            );
            attention_rows.push(
                Tensor::new(mask, &self.device)
                    .map_err(|err| EmbedError::Inference(format!("mask tensor: {err}")))?,
            );
            token_type_rows.push(
                Tensor::new(types, &self.device)
                    .map_err(|err| EmbedError::Inference(format!("type tensor: {err}")))?,
            );
        }

        let token_ids = Tensor::stack(&token_ids_rows, 0)
            .map_err(|err| EmbedError::Inference(format!("stack token_ids: {err}")))?;
        let attention_mask = Tensor::stack(&attention_rows, 0)
            .map_err(|err| EmbedError::Inference(format!("stack attention_mask: {err}")))?;
        let token_type_ids = Tensor::stack(&token_type_rows, 0)
            .map_err(|err| EmbedError::Inference(format!("stack token_type_ids: {err}")))?;

        let hidden = self
            .model
            .forward(&token_ids, &token_type_ids, Some(&attention_mask))
            .map_err(|err| EmbedError::Inference(format!("bert forward: {err}")))?;

        // BAAI/bge-small-en-v1.5 uses CLS token pooling followed by L2 normalization.
        let cls = hidden
            .i((.., 0))
            .map_err(|err| EmbedError::Inference(format!("extract CLS slice: {err}")))?;
        let rows: Vec<Vec<f32>> = cls
            .to_vec2::<f32>()
            .map_err(|err| EmbedError::Inference(format!("extract embedding floats: {err}")))?;

        let normalized = rows.into_iter().map(l2_normalize).collect();
        Ok((normalized, total_tokens))
    }
}

/// Deterministic offline 384-dim feature-hashing embedder for fast unit and integration tests.
///
/// Produces stable, L2-normalized dense vectors where lexically overlapping phrases have high
/// cosine similarity, without requiring 130 MiB of ONNX/safetensors weights in git.
#[derive(Debug, Clone)]
pub struct DeterministicTestBackend {
    model_id: String,
    dimensions: usize,
}

impl DeterministicTestBackend {
    /// Create a deterministic backend with `model_id` and 384 dimensions.
    #[must_use]
    pub fn new(model_id: String) -> Self {
        Self {
            model_id,
            dimensions: DEFAULT_EMBED_DIM,
        }
    }
}

impl EmbedBackend for DeterministicTestBackend {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn dimensions(&self) -> usize {
        self.dimensions
    }

    fn backend_name(&self) -> &'static str {
        "deterministic-test"
    }

    fn embed_batch(&self, inputs: &[String]) -> Result<(Vec<Vec<f32>>, usize), EmbedError> {
        let mut out = Vec::with_capacity(inputs.len());
        let mut total_tokens = 0_usize;

        for text in inputs {
            let mut vec = vec![0.0_f32; self.dimensions];
            let lower = text.to_ascii_lowercase();
            let tokens: Vec<&str> = lower
                .split(|ch: char| !ch.is_ascii_alphanumeric())
                .filter(|tok| !tok.is_empty())
                .collect();
            total_tokens += tokens.len().max(1);

            for tok in &tokens {
                accumulate_feature(&mut vec, tok.as_bytes(), 2.0);
                let bytes = tok.as_bytes();
                if bytes.len() >= 3 {
                    for gram in bytes.windows(3) {
                        accumulate_feature(&mut vec, gram, 1.0);
                    }
                }
            }
            if tokens.is_empty() {
                accumulate_feature(&mut vec, text.as_bytes(), 1.0);
            }
            out.push(l2_normalize(vec));
        }

        Ok((out, total_tokens))
    }
}

fn accumulate_feature(vec: &mut [f32], feature: &[u8], weight: f32) {
    let digest = Sha256::digest(feature);
    let idx_raw = u32::from_le_bytes([digest[0], digest[1], digest[2], digest[3]]) as usize;
    let idx = idx_raw % vec.len();
    let sign = if digest[4] & 1 == 0 {
        1.0_f32
    } else {
        -1.0_f32
    };
    vec[idx] += sign * weight;
}

/// L2-normalize a vector in place, guarding against zero-norm degenerate inputs.
#[must_use]
pub fn l2_normalize(mut v: Vec<f32>) -> Vec<f32> {
    let norm_sq: f32 = v.iter().map(|x| x * x).sum();
    if norm_sq > 0.0 {
        let inv = norm_sq.sqrt().recip();
        for x in &mut v {
            *x *= inv;
        }
    } else if let Some(first) = v.first_mut() {
        *first = 1.0;
    }
    v
}
