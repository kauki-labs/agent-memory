//! `org-memory` CLI binary for Memory Seam v2 (`--remote <url>`).

use std::io::Read;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use memory_cli::{CliOutcome, RemoteClientConfig, RemoteMemoryClient};
use serde_json::{Value, json};

#[derive(Debug, Parser)]
#[command(name = "org-memory", about = "Remote CLI binding for Memory Seam v2")]
struct Cli {
    /// Base URL of memory-gateway (e.g. https://memory.example.internal).
    #[arg(long, env = "ORG_MEMORY_URL")]
    remote: String,

    /// Path to 0600 file containing the scoped bearer token.
    #[arg(long, env = "ORG_MEMORY_TOKEN_FILE")]
    token_file: Option<PathBuf>,

    /// Directory containing <role>.token files (used by v1 conformance harness).
    #[arg(long)]
    token_dir: Option<PathBuf>,

    /// Target bank identifier (or prefix in --v1-compat mode).
    #[arg(long, env = "ORG_MEMORY_BANK", default_value = "infra/repo-docs")]
    bank: String,

    /// Optional PEM CA certificate file for verifying cluster internal TLS.
    #[arg(long, env = "ORG_MEMORY_CA_CERT")]
    ca_cert: Option<PathBuf>,

    /// Translate v1 Memory port payloads (role/scope) to strict v2 gateway requests.
    #[arg(long, default_value_t = false)]
    v1_compat: bool,

    #[command(subcommand)]
    cmd: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Call a Memory operation reading JSON from stdin and writing JSON to stdout.
    Call {
        /// Operation name (recall, remember, forget, link, list-banks).
        op: String,
    },
    /// Inspect audit records for a run_id.
    Inspect {
        /// Run identifier.
        #[arg(long)]
        run: String,
    },
    /// Fetch recorded metric observations.
    Metrics {
        /// Optional run identifier filter.
        #[arg(long)]
        run: Option<String>,
    },
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    let client = match RemoteMemoryClient::new(RemoteClientConfig {
        remote_url: cli.remote,
        token_file: cli.token_file,
        token_dir: cli.token_dir,
        bank: cli.bank,
        ca_cert: cli.ca_cert,
        v1_compat: cli.v1_compat,
    }) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("org-memory: {err}");
            return ExitCode::from(2);
        }
    };

    match cli.cmd {
        Command::Call { op } => {
            let mut raw = String::new();
            if let Err(err) = std::io::stdin().read_to_string(&mut raw) {
                eprintln!("org-memory: failed to read stdin: {err}");
                return ExitCode::from(2);
            }
            let input: Value = if raw.trim().is_empty() {
                json!({})
            } else {
                match serde_json::from_str(&raw) {
                    Ok(v) => v,
                    Err(err) => {
                        println!(
                            "{}",
                            json!({ "error": "invalid-input", "message": err.to_string() })
                        );
                        return ExitCode::from(3);
                    }
                }
            };
            match client.call(&op, input).await {
                CliOutcome::Ok(val) => {
                    println!("{val}");
                    ExitCode::SUCCESS
                }
                CliOutcome::PortError { code, message } => {
                    println!("{}", json!({ "error": code, "message": message }));
                    ExitCode::from(3)
                }
                CliOutcome::SetupError(err) => {
                    eprintln!("org-memory: {err}");
                    ExitCode::from(2)
                }
            }
        }
        Command::Inspect { run } => match client.inspect(&run).await {
            Ok(val) => {
                println!("{val}");
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("org-memory: {err}");
                ExitCode::from(2)
            }
        },
        Command::Metrics { run } => match client.metrics(run.as_deref()).await {
            Ok(val) => {
                println!("{val}");
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("org-memory: {err}");
                ExitCode::from(2)
            }
        },
    }
}
