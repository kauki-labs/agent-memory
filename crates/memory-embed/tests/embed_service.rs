//! Block 2 positive and adversarial tests for the air-gapped `memory-embed` HTTP service.

use std::path::PathBuf;
use std::time::Instant;

use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use http_body_util::BodyExt;
use memory_embed::backend::CandleBertBackend;
use memory_embed::config::{DEFAULT_EMBED_DIM, DEFAULT_MODEL_ID, EmbedBackendKind, EmbedConfig};
use memory_embed::errors::EmbedError;
use memory_embed::{EmbedAppState, EmbeddingsResponse, HealthResponse, build_router};
use serde_json::json;
use tower::ServiceExt;

fn test_router() -> axum::Router {
    let mut cfg = EmbedConfig::standard(PathBuf::from("/nonexistent-unused-in-test-backend"));
    cfg.backend = EmbedBackendKind::DeterministicTest;
    let state = EmbedAppState::from_config(cfg).expect("deterministic test backend initializes");
    build_router(state)
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb)
}

#[tokio::test]
async fn embed_service_should_return_deterministic_normalized_384_dim_vectors() -> anyhow::Result<()>
{
    let app = test_router();

    let health_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/healthz")
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(health_resp.status(), StatusCode::OK);
    let health: HealthResponse =
        serde_json::from_slice(&health_resp.into_body().collect().await?.to_bytes())?;
    assert_eq!(health.status, "ok");
    assert_eq!(health.dimensions, DEFAULT_EMBED_DIM);

    let chunks: Vec<String> = (0..16)
        .map(|i| format!("kauki-apps cluster document chunk {i} describing openbao unseal transit"))
        .collect();
    let payload = json!({
        "model": DEFAULT_MODEL_ID,
        "input": chunks,
    })
    .to_string();

    let req1 = Request::builder()
        .method(Method::POST)
        .uri("/v1/embeddings")
        .header("content-type", "application/json")
        .body(Body::from(payload.clone()))?;
    let resp1 = app.clone().oneshot(req1).await?;
    assert_eq!(resp1.status(), StatusCode::OK);
    let body1: EmbeddingsResponse =
        serde_json::from_slice(&resp1.into_body().collect().await?.to_bytes())?;

    let req2 = Request::builder()
        .method(Method::POST)
        .uri("/v1/embeddings")
        .header("content-type", "application/json")
        .body(Body::from(payload))?;
    let resp2 = app.clone().oneshot(req2).await?;
    assert_eq!(resp2.status(), StatusCode::OK);
    let body2: EmbeddingsResponse =
        serde_json::from_slice(&resp2.into_body().collect().await?.to_bytes())?;

    assert_eq!(body1.data.len(), 16);
    assert_eq!(body2.data.len(), 16);
    for (a, b) in body1.data.iter().zip(body2.data.iter()) {
        assert_eq!(a.embedding.len(), DEFAULT_EMBED_DIM);
        let norm = a.embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "expected unit norm, got {norm}");
        assert!(cosine(&a.embedding, &b.embedding) >= 0.99999);
    }

    let metrics_resp = app
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/metrics")
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(metrics_resp.status(), StatusCode::OK);
    let metrics_text = String::from_utf8(
        metrics_resp
            .into_body()
            .collect()
            .await?
            .to_bytes()
            .to_vec(),
    )?;
    assert!(metrics_text.contains("memory_embed_requests_total{outcome=\"ok\"} 2"));
    assert!(metrics_text.contains("memory_embed_items_total 32"));
    Ok(())
}

#[tokio::test]
async fn embed_service_should_accept_single_string_input_and_meet_664_chunk_budget()
-> anyhow::Result<()> {
    let app = test_router();

    let single_req = Request::builder()
        .method(Method::POST)
        .uri("/v1/embeddings")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({ "input": "single query about kube-router firewall" }).to_string(),
        ))?;
    let single_resp = app.clone().oneshot(single_req).await?;
    assert_eq!(single_resp.status(), StatusCode::OK);
    let single_body: EmbeddingsResponse =
        serde_json::from_slice(&single_resp.into_body().collect().await?.to_bytes())?;
    assert_eq!(single_body.data.len(), 1);
    assert!(single_body.usage.prompt_tokens > 0);

    let started = Instant::now();
    let chunks: Vec<String> = (0..664)
        .map(|i| format!("infra document section {i} covering talos cnpg pgvector traefik"))
        .collect();
    for batch in chunks.chunks(16) {
        let req = Request::builder()
            .method(Method::POST)
            .uri("/v1/embeddings")
            .header("content-type", "application/json")
            .body(Body::from(json!({ "input": batch }).to_string()))?;
        let resp = app.clone().oneshot(req).await?;
        assert_eq!(resp.status(), StatusCode::OK);
    }
    assert!(
        started.elapsed().as_secs() < 10,
        "664-chunk embedding should complete well within budget"
    );
    Ok(())
}

#[test]
fn candle_backend_should_fail_closed_when_model_dir_is_empty_or_missing() -> anyhow::Result<()> {
    let empty_dir = std::env::temp_dir().join("agent-memory-empty-model-dir-test");
    let _ = std::fs::remove_dir_all(&empty_dir);
    std::fs::create_dir_all(&empty_dir)?;

    let err = CandleBertBackend::load_from_dir(&empty_dir, DEFAULT_MODEL_ID.to_owned())
        .err()
        .expect("empty model directory must fail closed without attempting download");
    assert!(
        matches!(err, EmbedError::MissingModelArtifact { .. }),
        "expected MissingModelArtifact, got {err:?}"
    );
    let _ = std::fs::remove_dir_all(&empty_dir);
    Ok(())
}

#[tokio::test]
async fn embed_service_should_reject_oversized_batch_and_payload_without_panic()
-> anyhow::Result<()> {
    let app = test_router();

    // 100 strings exceeds max_batch=32 -> HTTP 400.
    let huge_batch: Vec<String> = (0..100).map(|i| format!("item {i}")).collect();
    let resp_batch = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/embeddings")
                .header("content-type", "application/json")
                .body(Body::from(json!({ "input": huge_batch }).to_string()))?,
        )
        .await?;
    assert_eq!(resp_batch.status(), StatusCode::BAD_REQUEST);

    // 64 KiB single string exceeds 32 KiB per-item cap -> HTTP 413.
    let oversized_item = "x".repeat(64 * 1024);
    let resp_item = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/embeddings")
                .header("content-type", "application/json")
                .body(Body::from(json!({ "input": [oversized_item] }).to_string()))?,
        )
        .await?;
    assert_eq!(resp_item.status(), StatusCode::PAYLOAD_TOO_LARGE);

    // 2 MiB raw body exceeds HTTP DefaultBodyLimit -> HTTP 413.
    let huge_body = "a".repeat(2 * 1024 * 1024);
    let resp_body = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/embeddings")
                .header("content-type", "application/json")
                .body(Body::from(json!({ "input": [huge_body] }).to_string()))?,
        )
        .await?;
    assert_eq!(resp_body.status(), StatusCode::PAYLOAD_TOO_LARGE);

    // Empty batch -> HTTP 400.
    let resp_empty = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/embeddings")
                .header("content-type", "application/json")
                .body(Body::from(json!({ "input": [] }).to_string()))?,
        )
        .await?;
    assert_eq!(resp_empty.status(), StatusCode::BAD_REQUEST);
    Ok(())
}
