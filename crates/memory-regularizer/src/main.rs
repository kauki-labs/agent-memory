//! CLI entrypoint for the offline Tier 2 -> Tier 3 memory regularizer.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use memory_proto::TrustTier;
use memory_regularizer::config::{
    DEFAULT_BATCH_SIZE, DEFAULT_MAX_TOKENS, DEFAULT_REGULARIZER_MODEL, RegularizerConfig,
};
use memory_regularizer::llm::{
    DeterministicRegularizerLlm, OpenAiCompatibleLlm, OpenAiLlmConfig, RegularizerLlm,
};
use memory_regularizer::sink::{
    CuratedSink, DryRunSink, GatewayHttpSink, GatewaySinkConfig, MintRegularizerTokenConfig,
    mint_regularizer_token,
};
use memory_regularizer::{Regularizer, parse_tier2_jsonl};

const MAX_SYNC_ENTRIES: usize = 50_000;

#[derive(Debug, Parser)]
#[command(
    name = "memory-regularizer",
    about = "Offline Tier 2 -> Tier 3 memory regularizer with pre-LLM redaction and Trojan Hippo guards"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Mint a short-lived `inferred`-trust scoped token (`source:ro` + `curated:rw`) to a `0600` file.
    MintToken {
        /// Base URL of `memory-gateway` (`:8443` listener).
        #[arg(long, env = "MEMORY_GATEWAY_URL")]
        gateway_url: String,
        /// Path to a `0600` admin bootstrap token file authorized for `POST /v2/tokens`.
        #[arg(long, env = "MEMORY_ADMIN_TOKEN_FILE")]
        admin_token_file: PathBuf,
        /// Optional custom CA certificate PEM file for TLS to `memory-gateway`.
        #[arg(long, env = "MEMORY_CA_CERT")]
        ca_cert: Option<PathBuf>,
        /// Source Tier 2 bank mounted read-only (`ro`).
        #[arg(long, default_value = "work/traces")]
        source_bank: String,
        /// Destination Tier 3 curated bank mounted read-write (`rw`).
        #[arg(long, default_value = "org/curated")]
        curated_bank: String,
        /// Principal bound to the minted token.
        #[arg(long, default_value = "regularizer:cronjob")]
        principal: String,
        /// Short-lived token lifetime in seconds (`60..=3600`).
        #[arg(long, default_value_t = 1800)]
        ttl_secs: i64,
        /// Destination path written with `0600` permissions holding the opaque bearer token.
        #[arg(long, env = "MEMORY_TOKEN_FILE")]
        output_token: PathBuf,
    },
    /// Export entries from a read-only Tier 2 bank via `GET /v2/entries` into a frozen JSONL snapshot.
    ExportTier2 {
        /// Base URL of `memory-gateway` (`:8443` listener).
        #[arg(long, env = "MEMORY_GATEWAY_URL")]
        gateway_url: String,
        /// Path to a `0600` bearer token file with `ro` access on `--bank`.
        #[arg(long, env = "MEMORY_TOKEN_FILE")]
        token_file: PathBuf,
        /// Optional custom CA certificate PEM file.
        #[arg(long, env = "MEMORY_CA_CERT")]
        ca_cert: Option<PathBuf>,
        /// Source Tier 2 bank identifier.
        #[arg(long)]
        bank: String,
        /// Maximum entries to export (1..=500).
        #[arg(long, default_value_t = 500)]
        limit: usize,
        /// Output JSONL path.
        #[arg(long)]
        output: PathBuf,
    },
    /// Run offline regularization over a frozen Tier 2 JSONL snapshot into a Tier 3 curated bank.
    Run {
        /// Frozen Tier 2 JSONL snapshot path.
        #[arg(long)]
        input: PathBuf,
        /// Source bank identifier recorded in batch metadata.
        #[arg(long, default_value = "work/traces")]
        source_bank: String,
        /// Destination Tier 3 curated bank identifier.
        #[arg(long, default_value = "org/curated")]
        curated_bank: String,
        /// Model identifier sent to the OpenAI-compatible LLM gateway.
        #[arg(long, env = "REGULARIZER_MODEL", default_value = DEFAULT_REGULARIZER_MODEL)]
        model: String,
        /// Max completion tokens per LLM batch.
        #[arg(long, env = "REGULARIZER_MAX_TOKENS", default_value_t = DEFAULT_MAX_TOKENS)]
        max_tokens: u32,
        /// Tier 2 entries per batch call.
        #[arg(long, default_value_t = DEFAULT_BATCH_SIZE)]
        batch_size: usize,
        /// Batch revision stamp persisted on regularized entries.
        #[arg(long, default_value = "reg-v1")]
        revision: String,
        /// OpenAI-compatible LLM gateway base URL (omit with `--deterministic`).
        #[arg(long, env = "LLM_GATEWAY_URL")]
        llm_url: Option<String>,
        /// Path to a `0600` LLM gateway bearer token file.
        #[arg(long, env = "LLM_GATEWAY_TOKEN_FILE")]
        llm_token_file: Option<PathBuf>,
        /// Optional custom CA certificate PEM file for TLS to the LLM and memory gateways.
        #[arg(long, env = "MEMORY_CA_CERT")]
        ca_cert: Option<PathBuf>,
        /// Use offline deterministic heuristic extraction instead of calling an external LLM.
        #[arg(long)]
        deterministic: bool,
        /// Base URL of `memory-gateway` (`:8443`) for live curated writes (omit with `--dry-run`).
        #[arg(long, env = "MEMORY_GATEWAY_URL")]
        gateway_url: Option<String>,
        /// Path to a `0600` bearer token file with `curated:rw` access.
        #[arg(long, env = "MEMORY_TOKEN_FILE")]
        token_file: Option<PathBuf>,
        /// Run against an in-memory sink without writing to a remote gateway.
        #[arg(long)]
        dry_run: bool,
        /// Optional path to write the JSON regularization report (also printed to stdout).
        #[arg(long)]
        output_report: Option<PathBuf>,
    },
    /// Live shell-free sync: export Tier 2 entries from `--source-bank` and regularize into `--curated-bank`.
    Sync {
        /// Base URL of `memory-gateway` (`:8443` listener).
        #[arg(long, env = "MEMORY_GATEWAY_URL")]
        gateway_url: String,
        /// Path to a `0600` scoped bearer token file (`source:ro` + `curated:rw`, `inferred` trust).
        #[arg(long, env = "MEMORY_TOKEN_FILE")]
        token_file: PathBuf,
        /// Optional custom CA certificate PEM file for TLS to the memory and LLM gateways.
        #[arg(long, env = "MEMORY_CA_CERT")]
        ca_cert: Option<PathBuf>,
        /// Source Tier 2 bank identifier (`ro`).
        #[arg(long, default_value = "work/traces")]
        source_bank: String,
        /// Destination Tier 3 curated bank identifier (`rw`).
        #[arg(long, default_value = "org/curated")]
        curated_bank: String,
        /// Maximum Tier 2 entries exported in one sync run (`1..=50000`).
        #[arg(long, default_value_t = 5000)]
        max_entries: usize,
        /// Model identifier sent to the OpenAI-compatible LLM gateway.
        #[arg(long, env = "REGULARIZER_MODEL", default_value = DEFAULT_REGULARIZER_MODEL)]
        model: String,
        /// Max completion tokens per LLM batch.
        #[arg(long, env = "REGULARIZER_MAX_TOKENS", default_value_t = DEFAULT_MAX_TOKENS)]
        max_tokens: u32,
        /// Tier 2 entries per batch call.
        #[arg(long, default_value_t = DEFAULT_BATCH_SIZE)]
        batch_size: usize,
        /// Batch revision stamp persisted on regularized entries.
        #[arg(long, default_value = "reg-v1")]
        revision: String,
        /// OpenAI-compatible LLM gateway base URL (omit with `--deterministic`).
        #[arg(long, env = "LLM_GATEWAY_URL")]
        llm_url: Option<String>,
        /// Path to a `0600` LLM gateway bearer token file.
        #[arg(long, env = "LLM_GATEWAY_TOKEN_FILE")]
        llm_token_file: Option<PathBuf>,
        /// Use offline deterministic heuristic extraction instead of calling an external LLM.
        #[arg(long)]
        deterministic: bool,
        /// Export from `--source-bank` and preview into an in-memory sink without writing `--curated-bank`.
        #[arg(long)]
        dry_run: bool,
        /// Optional path to write the JSON regularization report (also printed to stdout).
        #[arg(long)]
        output_report: Option<PathBuf>,
    },
}

#[tokio::main]
async fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .json()
        .init();

    let cli = Cli::parse();
    match run_cli(cli).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::from(2)
        }
    }
}

fn build_llm(
    deterministic: bool,
    llm_url: Option<String>,
    llm_token_file: Option<PathBuf>,
    ca_cert: Option<PathBuf>,
    verify_token_now: bool,
) -> Result<Box<dyn RegularizerLlm>, String> {
    if deterministic {
        return Ok(Box::new(DeterministicRegularizerLlm));
    }
    let base_url = llm_url.ok_or_else(|| {
        "either --llm-url (LLM_GATEWAY_URL) or --deterministic is required".to_owned()
    })?;
    let llm_tok = llm_token_file.ok_or_else(|| {
        "--llm-token-file (LLM_GATEWAY_TOKEN_FILE) is required when using --llm-url".to_owned()
    })?;
    let client = OpenAiCompatibleLlm::new(OpenAiLlmConfig {
        base_url,
        token_file: llm_tok,
        ca_cert,
        timeout_secs: 90,
    })
    .map_err(|err| err.to_string())?;
    if verify_token_now {
        client.verify_token_file().map_err(|err| err.to_string())?;
    }
    Ok(Box::new(client))
}

fn emit_report(
    report: &memory_regularizer::schema::RegularizationReport,
    output_report: Option<PathBuf>,
) -> Result<(), String> {
    let json_out = serde_json::to_string_pretty(report).map_err(|err| err.to_string())?;
    if let Some(path) = output_report {
        std::fs::write(&path, &json_out)
            .map_err(|err| format!("failed to write '{}': {err}", path.display()))?;
    }
    println!("{json_out}");
    Ok(())
}

async fn run_cli(cli: Cli) -> Result<(), String> {
    match cli.command {
        Command::MintToken {
            gateway_url,
            admin_token_file,
            ca_cert,
            source_bank,
            curated_bank,
            principal,
            ttl_secs,
            output_token,
        } => {
            let info = mint_regularizer_token(&MintRegularizerTokenConfig {
                base_url: gateway_url,
                admin_token_file,
                ca_cert,
                principal,
                source_bank,
                curated_bank,
                ttl_secs,
                output_token_file: output_token,
            })
            .await
            .map_err(|err| err.to_string())?;
            let json_out = serde_json::to_string_pretty(&info).map_err(|err| err.to_string())?;
            println!("{json_out}");
            Ok(())
        }
        Command::ExportTier2 {
            gateway_url,
            token_file,
            ca_cert,
            bank,
            limit,
            output,
        } => {
            let sink = GatewayHttpSink::new(GatewaySinkConfig {
                base_url: gateway_url,
                token_file,
                ca_cert,
            })
            .map_err(|err| err.to_string())?;
            let entries = sink
                .export_tier2_bank(&bank, limit)
                .await
                .map_err(|err| err.to_string())?;
            let mut buf = String::new();
            for entry in &entries {
                let line = serde_json::to_string(entry).map_err(|err| err.to_string())?;
                buf.push_str(&line);
                buf.push('\n');
            }
            std::fs::write(&output, buf)
                .map_err(|err| format!("failed to write '{}': {err}", output.display()))?;
            println!(
                "{}",
                serde_json::json!({
                    "bank": bank,
                    "exported": entries.len(),
                    "output": output.display().to_string(),
                })
            );
            Ok(())
        }
        Command::Run {
            input,
            source_bank,
            curated_bank,
            model,
            max_tokens,
            batch_size,
            revision,
            llm_url,
            llm_token_file,
            ca_cert,
            deterministic,
            gateway_url,
            token_file,
            dry_run,
            output_report,
        } => {
            let contents = std::fs::read_to_string(&input)
                .map_err(|err| format!("failed to read '{}': {err}", input.display()))?;
            let entries = parse_tier2_jsonl(&contents).map_err(|err| err.to_string())?;

            let cfg = RegularizerConfig {
                source_bank,
                curated_bank,
                model: if deterministic {
                    "deterministic-heuristic-v1".to_owned()
                } else {
                    model
                },
                max_tokens,
                batch_size,
                require_evidence_grounding: true,
                max_output_trust: TrustTier::Inferred,
                revision,
            };
            let regularizer = Regularizer::new(cfg).map_err(|err| err.to_string())?;
            let llm_box = build_llm(
                deterministic,
                llm_url,
                llm_token_file,
                ca_cert.clone(),
                false,
            )?;

            let sink_box: Box<dyn CuratedSink> = if dry_run {
                Box::new(DryRunSink::default())
            } else {
                let gw_url = gateway_url.ok_or_else(|| {
                    "either --gateway-url (MEMORY_GATEWAY_URL) or --dry-run is required".to_owned()
                })?;
                let gw_tok = token_file.ok_or_else(|| {
                    "--token-file (MEMORY_TOKEN_FILE) is required when using --gateway-url"
                        .to_owned()
                })?;
                Box::new(
                    GatewayHttpSink::new(GatewaySinkConfig {
                        base_url: gw_url,
                        token_file: gw_tok,
                        ca_cert,
                    })
                    .map_err(|err| err.to_string())?,
                )
            };

            let report = regularizer
                .run(&entries, llm_box.as_ref(), sink_box.as_ref())
                .await
                .map_err(|err| err.to_string())?;
            emit_report(&report, output_report)
        }
        Command::Sync {
            gateway_url,
            token_file,
            ca_cert,
            source_bank,
            curated_bank,
            max_entries,
            model,
            max_tokens,
            batch_size,
            revision,
            llm_url,
            llm_token_file,
            deterministic,
            dry_run,
            output_report,
        } => {
            if max_entries == 0 || max_entries > MAX_SYNC_ENTRIES {
                return Err(format!("max_entries must be in 1..={MAX_SYNC_ENTRIES}"));
            }
            if source_bank == curated_bank {
                return Err("source_bank and curated_bank must be distinct".to_owned());
            }

            let cfg = RegularizerConfig {
                source_bank: source_bank.clone(),
                curated_bank: curated_bank.clone(),
                model: if deterministic {
                    "deterministic-heuristic-v1".to_owned()
                } else {
                    model
                },
                max_tokens,
                batch_size,
                require_evidence_grounding: true,
                max_output_trust: TrustTier::Inferred,
                revision,
            };
            let regularizer = Regularizer::new(cfg).map_err(|err| err.to_string())?;
            let llm_box = build_llm(
                deterministic,
                llm_url,
                llm_token_file,
                ca_cert.clone(),
                true,
            )?;

            let gateway_sink = GatewayHttpSink::new(GatewaySinkConfig {
                base_url: gateway_url,
                token_file,
                ca_cert,
            })
            .map_err(|err| err.to_string())?;

            // Fetch one entry beyond max_entries so a growing backlog fails loudly instead of silently truncating.
            let entries = gateway_sink
                .export_tier2_bank(&source_bank, max_entries.saturating_add(1))
                .await
                .map_err(|err| err.to_string())?;
            if entries.len() > max_entries {
                return Err(format!(
                    "source bank '{source_bank}' has more than --max-entries ({max_entries}) active entries; raise --max-entries or expire older entries before syncing"
                ));
            }

            let report = if dry_run {
                let existing = gateway_sink
                    .list_existing(&curated_bank)
                    .await
                    .map_err(|err| err.to_string())?;
                let preview_sink = DryRunSink::with_existing(existing);
                regularizer
                    .run(&entries, llm_box.as_ref(), &preview_sink)
                    .await
                    .map_err(|err| err.to_string())?
            } else {
                regularizer
                    .run(&entries, llm_box.as_ref(), &gateway_sink)
                    .await
                    .map_err(|err| err.to_string())?
            };
            emit_report(&report, output_report)
        }
    }
}
