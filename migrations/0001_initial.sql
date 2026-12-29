CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS banks (
    bank_id TEXT PRIMARY KEY,
    tier TEXT NOT NULL CHECK (tier IN ('authoritative', 'curated', 'working', 'quarantined')),
    default_ttl_sec INTEGER CHECK (default_ttl_sec IS NULL OR default_ttl_sec > 0),
    embed_model TEXT NOT NULL,
    embed_dim INTEGER NOT NULL CHECK (embed_dim > 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS entries (
    bank_id TEXT NOT NULL REFERENCES banks(bank_id) ON DELETE CASCADE,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('doc_chunk', 'fact', 'decision', 'lesson', 'observation', 'entity')),
    source TEXT NOT NULL,
    revision TEXT NOT NULL,
    trust_tier TEXT NOT NULL CHECK (trust_tier IN ('untrusted', 'inferred', 'trusted', 'authoritative')),
    trust_rank SMALLINT NOT NULL CHECK (trust_rank BETWEEN 0 AND 3),
    principal TEXT NOT NULL,
    run_id TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    valid_from TIMESTAMPTZ NOT NULL DEFAULT now(),
    valid_to TIMESTAMPTZ,
    superseded_by TEXT,
    fts_tsv tsvector GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(key, '') || ' ' || coalesce(value, '') || ' ' || coalesce(source, ''))
    ) STORED,
    embedding vector(384) NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (bank_id, key)
);

CREATE INDEX IF NOT EXISTS entries_fts_idx ON entries USING GIN (fts_tsv);
CREATE INDEX IF NOT EXISTS entries_metadata_idx ON entries USING GIN (metadata);
CREATE INDEX IF NOT EXISTS entries_embedding_hnsw_idx ON entries USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS entries_bank_trust_idx ON entries (bank_id, trust_rank);

CREATE TABLE IF NOT EXISTS edges (
    bank_id TEXT NOT NULL,
    from_key TEXT NOT NULL,
    rel_type TEXT NOT NULL CHECK (rel_type IN ('references', 'depends_on', 'supersedes', 'contradicts')),
    to_bank TEXT NOT NULL,
    to_key TEXT NOT NULL,
    source TEXT NOT NULL,
    revision TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (bank_id, from_key, rel_type, to_bank, to_key),
    FOREIGN KEY (bank_id, from_key) REFERENCES entries(bank_id, key) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS edges_target_idx ON edges (to_bank, to_key);

CREATE TABLE IF NOT EXISTS tokens (
    token_id UUID PRIMARY KEY,
    token_hash BYTEA UNIQUE NOT NULL,
    principal TEXT NOT NULL,
    role TEXT NOT NULL,
    mounts JSONB NOT NULL,
    trust_stamp TEXT NOT NULL CHECK (trust_stamp IN ('untrusted', 'inferred', 'trusted', 'authoritative')),
    run_id TEXT,
    expires_at TIMESTAMPTZ NOT NULL,
    revoked_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS tokens_run_id_idx ON tokens (run_id) WHERE run_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS audit_log (
    id BIGSERIAL PRIMARY KEY,
    ts TIMESTAMPTZ NOT NULL DEFAULT now(),
    trace_id TEXT NOT NULL,
    op TEXT NOT NULL,
    principal TEXT NOT NULL,
    role TEXT NOT NULL,
    run_id TEXT NOT NULL,
    bank_id TEXT,
    outcome TEXT NOT NULL,
    error_code TEXT,
    entry_key TEXT,
    query_text TEXT,
    sources JSONB NOT NULL DEFAULT '[]'::jsonb
);

CREATE INDEX IF NOT EXISTS audit_log_run_id_idx ON audit_log (run_id, ts);

CREATE TABLE IF NOT EXISTS metrics_log (
    id BIGSERIAL PRIMARY KEY,
    ts TIMESTAMPTZ NOT NULL DEFAULT now(),
    metric TEXT NOT NULL,
    value DOUBLE PRECISION NOT NULL,
    op TEXT NOT NULL,
    role TEXT NOT NULL,
    run_id TEXT NOT NULL,
    bank_id TEXT
);

CREATE INDEX IF NOT EXISTS metrics_log_run_id_idx ON metrics_log (run_id, ts);
