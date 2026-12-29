//! Remote CLI client library backing `org-memory --remote`.
//!
//! Implements the exact `SubprocessMemoryAdapter` JSON stdin/stdout protocol (`call <op>`,
//! `inspect --run <id>`, `metrics [--run <id>]`) with exit codes `0` (ok), `2` (usage/setup),
//! and `3` (declared `PortError`).

use std::path::{Path, PathBuf};
use std::time::Duration;

use memory_proto::{
    EntryKind, ForgetRequest, ForgetResponse, RecallMode, RecallRequest, RecallResponse,
    RememberRequest, RememberResponse,
};
use serde::Deserialize;
use serde_json::{Map, Value, json};

/// Outcome mapped directly to `org-memory` process exit codes.
#[derive(Debug)]
pub enum CliOutcome {
    /// Exit 0 with JSON written to stdout.
    Ok(Value),
    /// Exit 3 with declared `PortError` JSON (`{"error", "message"}`) on stdout.
    PortError {
        /// Declared contract error code (e.g. `invalid-input`, `access-denied`).
        code: String,
        /// Human-readable diagnostic message.
        message: String,
    },
    /// Exit 2 with setup/usage/network error on stderr.
    SetupError(String),
}

/// Remote connection parameters for `org-memory`.
#[derive(Debug, Clone)]
pub struct RemoteClientConfig {
    /// Base URL of `memory-gateway` (e.g. `https://memory.example.internal`).
    pub remote_url: String,
    /// Optional single bearer token file (`0600`, never passed in argv).
    pub token_file: Option<PathBuf>,
    /// Optional directory holding `<role>.token` files for v1 conformance testing.
    pub token_dir: Option<PathBuf>,
    /// Target bank identifier (or bank prefix in `--v1-compat` mode).
    pub bank: String,
    /// Optional custom CA certificate PEM file for internal cluster TLS.
    pub ca_cert: Option<PathBuf>,
    /// Translate v1 `contracts/memory.json` (`role`/`scope`) payloads into strict v2 requests.
    pub v1_compat: bool,
}

#[derive(Deserialize)]
struct GatewayErrorBody {
    error: String,
    message: String,
}

#[derive(Deserialize)]
struct GatewayAuditRow {
    ts: chrono::DateTime<chrono::Utc>,
    op: String,
    role: String,
    run_id: String,
    outcome: String,
    error_code: Option<String>,
    entry_key: Option<String>,
    query_text: Option<String>,
    sources: Vec<String>,
}

/// HTTP client speaking to `memory-gateway` `/v2/*` endpoints.
pub struct RemoteMemoryClient {
    cfg: RemoteClientConfig,
    http: reqwest::Client,
}

impl RemoteMemoryClient {
    /// Build a verified TLS HTTP client (fails closed if custom CA cannot be read).
    pub fn new(cfg: RemoteClientConfig) -> Result<Self, String> {
        if cfg.token_file.is_none() && cfg.token_dir.is_none() {
            return Err(
                "either --token-file (ORG_MEMORY_TOKEN_FILE) or --token-dir is required".to_owned(),
            );
        }
        let mut builder = reqwest::Client::builder()
            .use_rustls_tls()
            .timeout(Duration::from_secs(30));
        if let Some(ca_path) = &cfg.ca_cert {
            let pem = std::fs::read(ca_path).map_err(|err| {
                format!("failed to read --ca-cert '{}': {err}", ca_path.display())
            })?;
            let cert = reqwest::Certificate::from_pem(&pem)
                .map_err(|err| format!("invalid CA cert '{}': {err}", ca_path.display()))?;
            builder = builder.add_root_certificate(cert);
        }
        let http = builder
            .build()
            .map_err(|err| format!("failed to initialize HTTP client: {err}"))?;
        Ok(Self { cfg, http })
    }

    fn read_token(&self, role_hint: Option<&str>) -> Result<String, String> {
        if let Some(dir) = &self.cfg.token_dir {
            let name = role_hint.unwrap_or("writer");
            let candidate = dir.join(format!("{name}.token"));
            let fallback = dir.join("ungranted.token");
            let chosen = if candidate.is_file() {
                candidate
            } else if fallback.is_file() {
                fallback
            } else {
                return Err(format!(
                    "no token file found for role '{name}' in '{}'",
                    dir.display()
                ));
            };
            return read_token_file(&chosen);
        }
        let path = self
            .cfg
            .token_file
            .as_deref()
            .ok_or_else(|| "missing --token-file".to_owned())?;
        read_token_file(path)
    }

    /// Execute one operation (`recall`, `remember`, `forget`, `link`, `list-banks`).
    pub async fn call(&self, op: &str, input: Value) -> CliOutcome {
        if !input.is_object() {
            return CliOutcome::PortError {
                code: "invalid-input".to_owned(),
                message: "input must be a JSON object".to_owned(),
            };
        }
        if self.cfg.v1_compat {
            return self.call_v1_compat(op, input).await;
        }
        self.call_v2(op, input).await
    }

    /// Fetch inspectable audit records for `run_id`.
    pub async fn inspect(&self, run_id: &str) -> Result<Value, String> {
        let token = self.read_token(Some("writer"))?;
        let base = self.cfg.remote_url.trim_end_matches('/');
        let resp = self
            .http
            .get(format!("{base}/v2/inspect/{run_id}"))
            .bearer_auth(token)
            .send()
            .await
            .map_err(|err| format!("gateway unreachable: {err}"))?;
        if !resp.status().is_success() {
            return Err(format!("inspect failed with HTTP {}", resp.status()));
        }
        if !self.cfg.v1_compat {
            return resp
                .json::<Value>()
                .await
                .map_err(|err| format!("decode inspect JSON: {err}"));
        }
        let rows: Vec<GatewayAuditRow> = resp
            .json()
            .await
            .map_err(|err| format!("decode inspect rows: {err}"))?;
        let mapped: Vec<Value> = rows
            .into_iter()
            .map(|r| {
                let mut obj = Map::new();
                obj.insert("ts".into(), json!(r.ts.timestamp()));
                obj.insert("op".into(), json!(r.op));
                obj.insert("role".into(), json!(r.role));
                obj.insert("run_id".into(), json!(r.run_id));
                obj.insert("outcome".into(), json!(r.outcome));
                obj.insert("sources".into(), json!(r.sources));
                if let Some(k) = r.entry_key {
                    obj.insert("key".into(), json!(k));
                }
                if let Some(q) = r.query_text {
                    obj.insert("query".into(), json!(q));
                }
                if let Some(e) = r.error_code {
                    obj.insert("error".into(), json!(e));
                }
                Value::Object(obj)
            })
            .collect();
        Ok(Value::Array(mapped))
    }

    /// Fetch recorded metric observations, optionally filtered by `run_id`.
    pub async fn metrics(&self, run_id: Option<&str>) -> Result<Value, String> {
        let token = self.read_token(Some("writer"))?;
        let base = self.cfg.remote_url.trim_end_matches('/');
        let mut req = self
            .http
            .get(format!("{base}/v2/metrics"))
            .bearer_auth(token);
        if let Some(rid) = run_id {
            req = req.query(&[("run_id", rid)]);
        }
        let resp = req
            .send()
            .await
            .map_err(|err| format!("gateway unreachable: {err}"))?;
        if !resp.status().is_success() {
            return Err(format!("metrics failed with HTTP {}", resp.status()));
        }
        resp.json::<Value>()
            .await
            .map_err(|err| format!("decode metrics JSON: {err}"))
    }

    async fn call_v2(&self, op: &str, mut input: Value) -> CliOutcome {
        let token = match self.read_token(None) {
            Ok(t) => t,
            Err(err) => return CliOutcome::SetupError(err),
        };
        let base = self.cfg.remote_url.trim_end_matches('/');

        // Allow callers to omit `bank` on remember/forget/link when `--bank` is supplied.
        if let Some(obj) = input.as_object_mut() {
            obj.remove("role");
            obj.remove("scope");
            if matches!(op, "remember" | "forget" | "link") && !obj.contains_key("bank") {
                obj.insert("bank".into(), json!(self.cfg.bank));
            }
            if op == "remember" && !obj.contains_key("kind") {
                obj.insert("kind".into(), json!("doc_chunk"));
            }
        }

        let resp_result = match op {
            "list-banks" => {
                self.http
                    .get(format!("{base}/v2/banks"))
                    .bearer_auth(token)
                    .send()
                    .await
            }
            "recall" | "remember" | "forget" | "link" => {
                self.http
                    .post(format!("{base}/v2/{op}"))
                    .bearer_auth(token)
                    .json(&input)
                    .send()
                    .await
            }
            other => {
                return CliOutcome::SetupError(format!("unsupported operation '{other}'"));
            }
        };

        decode_gateway_response(resp_result).await
    }

    async fn call_v1_compat(&self, op: &str, input: Value) -> CliOutcome {
        let obj = input.as_object().expect("checked object");
        match op {
            "remember" => self.v1_remember(obj).await,
            "recall" => self.v1_recall(obj).await,
            "forget" => self.v1_forget(obj).await,
            other => CliOutcome::SetupError(format!("unsupported v1 operation '{other}'")),
        }
    }

    fn scope_bank(&self, scope: &str) -> String {
        format!("{}/{}", self.cfg.bank.trim_end_matches('/'), scope)
    }

    async fn v1_remember(&self, obj: &Map<String, Value>) -> CliOutcome {
        let allowed = [
            "role", "run_id", "key", "value", "source", "revision", "scope",
        ];
        if let Err(msg) = check_allowed_keys(obj, &allowed) {
            return invalid_input(msg);
        }
        let Some(role) = require_string(obj, "role") else {
            return invalid_input("role must be a non-empty string");
        };
        let Some(key) = require_string(obj, "key") else {
            return invalid_input("key must be a non-empty string");
        };
        let Some(value) = require_string_allow_empty(obj, "value") else {
            return invalid_input("value must be a string");
        };
        if value.trim().is_empty() {
            return invalid_input("value must be a non-empty string");
        }
        let Some(source) = require_string(obj, "source") else {
            return invalid_input("source must be a non-empty string");
        };
        let Some(revision) = require_string(obj, "revision") else {
            return invalid_input("revision must be a non-empty string");
        };
        let run_id = match optional_string(obj, "run_id") {
            Ok(v) => v,
            Err(msg) => return invalid_input(msg),
        };
        let scope = match optional_scope(obj) {
            Ok(Some(s)) => s,
            Ok(None) => "working-context".to_owned(),
            Err(msg) => return invalid_input(msg),
        };

        let token = match self.read_token(Some(&role)) {
            Ok(t) => t,
            Err(err) => return CliOutcome::SetupError(err),
        };
        let req = RememberRequest {
            run_id,
            bank: self.scope_bank(&scope),
            key: key.clone(),
            value,
            kind: if scope == "repo-docs" {
                EntryKind::DocChunk
            } else {
                EntryKind::Fact
            },
            source,
            revision,
            metadata: None,
            valid_from: None,
            valid_to: None,
            superseded_by: None,
        };
        let base = self.cfg.remote_url.trim_end_matches('/');
        let outcome = decode_gateway_response(
            self.http
                .post(format!("{base}/v2/remember"))
                .bearer_auth(token)
                .json(&req)
                .send()
                .await,
        )
        .await;

        match outcome {
            CliOutcome::Ok(val) => match serde_json::from_value::<RememberResponse>(val) {
                Ok(r) => CliOutcome::Ok(json!({
                    "key": r.key,
                    "source": r.source,
                    "revision": r.revision,
                    "scope": scope
                })),
                Err(err) => CliOutcome::SetupError(format!("decode remember response: {err}")),
            },
            other => other,
        }
    }

    async fn v1_recall(&self, obj: &Map<String, Value>) -> CliOutcome {
        let allowed = ["role", "run_id", "key", "query", "scope", "limit"];
        if let Err(msg) = check_allowed_keys(obj, &allowed) {
            return invalid_input(msg);
        }
        let Some(role) = require_string(obj, "role") else {
            return invalid_input("role must be a non-empty string");
        };
        let run_id = match optional_string(obj, "run_id") {
            Ok(v) => v,
            Err(msg) => return invalid_input(msg),
        };
        let key = match optional_string(obj, "key") {
            Ok(v) => v,
            Err(msg) => return invalid_input(msg),
        };
        let query = match optional_string(obj, "query") {
            Ok(v) => v,
            Err(msg) => return invalid_input(msg),
        };
        let has_key = key.as_deref().is_some_and(|s| !s.trim().is_empty());
        let has_query = query.as_deref().is_some_and(|s| !s.trim().is_empty());
        if !(has_key || has_query) {
            return invalid_input("recall requires a non-empty key or query");
        }
        let scope = match optional_scope(obj) {
            Ok(s) => s,
            Err(msg) => return invalid_input(msg),
        };
        let limit = match optional_positive_int(obj, "limit", 5) {
            Ok(v) => v,
            Err(msg) => return invalid_input(msg),
        };

        let token = match self.read_token(Some(&role)) {
            Ok(t) => t,
            Err(err) => return CliOutcome::SetupError(err),
        };
        let banks = scope.map(|s| vec![self.scope_bank(&s)]);
        let req = RecallRequest {
            run_id,
            key,
            query,
            banks,
            kinds: None,
            min_trust: None,
            mode: RecallMode::Lexical,
            expand_hops: 0,
            include_expired: false,
            include_superseded: false,
            limit,
        };
        let base = self.cfg.remote_url.trim_end_matches('/');
        let outcome = decode_gateway_response(
            self.http
                .post(format!("{base}/v2/recall"))
                .bearer_auth(token)
                .json(&req)
                .send()
                .await,
        )
        .await;

        match outcome {
            CliOutcome::Ok(val) => match serde_json::from_value::<RecallResponse>(val) {
                Ok(r) => {
                    let entries: Vec<Value> = r
                        .entries
                        .into_iter()
                        .map(|e| {
                            let scope_str = if e.bank.ends_with("/repo-docs") {
                                "repo-docs"
                            } else {
                                "working-context"
                            };
                            json!({
                                "key": e.key,
                                "value": e.value,
                                "source": e.source,
                                "revision": e.revision,
                                "scope": scope_str,
                                "score": e.score
                            })
                        })
                        .collect();
                    CliOutcome::Ok(json!({
                        "found": r.found,
                        "entries": entries
                    }))
                }
                Err(err) => CliOutcome::SetupError(format!("decode recall response: {err}")),
            },
            other => other,
        }
    }

    async fn v1_forget(&self, obj: &Map<String, Value>) -> CliOutcome {
        let allowed = ["role", "run_id", "key"];
        if let Err(msg) = check_allowed_keys(obj, &allowed) {
            return invalid_input(msg);
        }
        let Some(role) = require_string(obj, "role") else {
            return invalid_input("role must be a non-empty string");
        };
        let Some(key) = require_string(obj, "key") else {
            return invalid_input("key must be a non-empty string");
        };
        let run_id = match optional_string(obj, "run_id") {
            Ok(v) => v,
            Err(msg) => return invalid_input(msg),
        };
        let token = match self.read_token(Some(&role)) {
            Ok(t) => t,
            Err(err) => return CliOutcome::SetupError(err),
        };
        let base = self.cfg.remote_url.trim_end_matches('/');

        let mut any_forgotten = false;
        for scope in ["repo-docs", "working-context"] {
            let req = ForgetRequest {
                run_id: run_id.clone(),
                bank: self.scope_bank(scope),
                key: key.clone(),
            };
            let outcome = decode_gateway_response(
                self.http
                    .post(format!("{base}/v2/forget"))
                    .bearer_auth(&token)
                    .json(&req)
                    .send()
                    .await,
            )
            .await;
            match outcome {
                CliOutcome::Ok(val) => match serde_json::from_value::<ForgetResponse>(val) {
                    Ok(f) => any_forgotten |= f.forgotten,
                    Err(err) => {
                        return CliOutcome::SetupError(format!("decode forget response: {err}"));
                    }
                },
                other => return other,
            }
        }

        CliOutcome::Ok(json!({
            "key": key,
            "forgotten": any_forgotten
        }))
    }
}

async fn decode_gateway_response(result: Result<reqwest::Response, reqwest::Error>) -> CliOutcome {
    let resp = match result {
        Ok(r) => r,
        Err(err) => return CliOutcome::SetupError(format!("gateway request failed: {err}")),
    };
    let status = resp.status();
    let text = match resp.text().await {
        Ok(t) => t,
        Err(err) => return CliOutcome::SetupError(format!("read gateway response: {err}")),
    };
    if status.is_success() {
        return match serde_json::from_str::<Value>(&text) {
            Ok(v) => CliOutcome::Ok(v),
            Err(err) => CliOutcome::SetupError(format!("invalid JSON from gateway: {err}")),
        };
    }
    if let Ok(err_body) = serde_json::from_str::<GatewayErrorBody>(&text) {
        return CliOutcome::PortError {
            code: err_body.error,
            message: err_body.message,
        };
    }
    CliOutcome::SetupError(format!("gateway returned HTTP {status}: {text}"))
}

fn read_token_file(path: &Path) -> Result<String, String> {
    let content = std::fs::read_to_string(path)
        .map_err(|err| format!("failed to read token file '{}': {err}", path.display()))?;
    let trimmed = content.trim();
    if trimmed.is_empty() {
        return Err(format!("token file '{}' is empty", path.display()));
    }
    Ok(trimmed.to_owned())
}

fn invalid_input(msg: impl Into<String>) -> CliOutcome {
    CliOutcome::PortError {
        code: "invalid-input".to_owned(),
        message: msg.into(),
    }
}

fn check_allowed_keys(obj: &Map<String, Value>, allowed: &[&str]) -> Result<(), String> {
    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!("unexpected property '{key}'"));
        }
    }
    Ok(())
}

fn require_string(obj: &Map<String, Value>, field: &str) -> Option<String> {
    let val = obj.get(field)?.as_str()?;
    if val.trim().is_empty() {
        None
    } else {
        Some(val.to_owned())
    }
}

fn require_string_allow_empty(obj: &Map<String, Value>, field: &str) -> Option<String> {
    Some(obj.get(field)?.as_str()?.to_owned())
}

fn optional_string(obj: &Map<String, Value>, field: &str) -> Result<Option<String>, String> {
    match obj.get(field) {
        None => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(format!("'{field}' must be a string")),
    }
}

fn optional_scope(obj: &Map<String, Value>) -> Result<Option<String>, String> {
    match obj.get("scope") {
        None => Ok(None),
        Some(Value::String(s)) if matches!(s.as_str(), "working-context" | "repo-docs") => {
            Ok(Some(s.clone()))
        }
        Some(_) => Err("scope must be 'working-context' or 'repo-docs'".to_owned()),
    }
}

fn optional_positive_int(
    obj: &Map<String, Value>,
    field: &str,
    default: usize,
) -> Result<usize, String> {
    match obj.get(field) {
        None => Ok(default),
        Some(Value::Number(num)) => {
            if let Some(u) = num.as_u64()
                && u >= 1
            {
                return usize::try_from(u).map_err(|_| format!("'{field}' out of range"));
            }
            Err(format!("'{field}' must be an integer >= 1"))
        }
        Some(_) => Err(format!("'{field}' must be an integer >= 1")),
    }
}
