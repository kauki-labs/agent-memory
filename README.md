# agent-memory

Cluster-hosted Memory Seam v2: structured, hybrid semantic (`pgvector` HNSW) and lexical (FTS) shared memory for AI agents, with strict caller identity, per-run revocable bearer tokens, fail-closed secret scrubbing, and physically separate human/admin (`:8443`) and sandbox `/mcp`-only (`:8444`) listeners.

## Workspace layout

- `crates/memory-proto`: Seam v2 request/response types, mount permissions, trust tiers, and validation rules.
- `crates/memory-store`: PostgreSQL 19 + `pgvector` storage engine (RRF hybrid ranking, typed edges, audit log, token hashing, secret scrubber).
- `crates/memory-embed`: Air-gapped CPU HTTP embedding service using pure-Rust Candle BERT (`BAAI/bge-small-en-v1.5` baked into the Nix OCI image).
- `crates/memory-gateway`: Dual-listener TLS/mTLS HTTP + MCP gateway (`:8443` human/admin + `:8444` sandbox `/mcp`-only).
- `crates/memory-regularizer`: Offline Tier 2 -> Tier 3 batch regularizer (`mint-token`, `export-tier2`, `run`, `sync`) with pre-LLM secret redaction, Trojan Hippo directive filtering, and atomic supersession.
- `crates/memory-cli`: `org-memory --remote` CLI binding implementing the JSON stdin/stdout Memory port protocol.
- `charts/agent-memory`: Kubernetes Helm chart (`PodSecurity` `restricted`, digest-pinned images).
- `contracts/memory.v2.json`: Seam v2 JSON contract.

## Container images (GHCR)

Published automatically on pushes to `main` and GitHub Releases via `.github/workflows/images.yaml` with keyless OIDC SLSA provenance attestations:

- `ghcr.io/kauki-labs/memory-gateway`
- `ghcr.io/kauki-labs/memory-embed` (includes pinned `BAAI/bge-small-en-v1.5` weights at `/models/bge-small-en-v1.5`)
- `ghcr.io/kauki-labs/memory-regularizer` (distroless batch CLI image for scheduled Tier 2 -> Tier 3 regularization)

## Development

```bash
nix develop -c cargo nextest run --workspace
nix build .#packages.x86_64-linux.gateway-image
nix build .#packages.x86_64-linux.embedder-image
nix build .#packages.x86_64-linux.regularizer-image
```
