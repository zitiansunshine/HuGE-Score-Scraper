CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS gene (
    symbol TEXT PRIMARY KEY,
    stable_id TEXT,
    aliases TEXT[] NOT NULL DEFAULT '{}',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS phenotype (
    code TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    synonyms TEXT[] NOT NULL DEFAULT '{}',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS score_observation (
    id BIGSERIAL PRIMARY KEY,
    gene_symbol TEXT NOT NULL,
    phenotype_code TEXT NOT NULL,
    score DOUBLE PRECISION,
    source_url TEXT NOT NULL,
    accessed_at TIMESTAMPTZ NOT NULL,
    scraper_version TEXT NOT NULL,
    raw_text TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    error TEXT,
    attempts INTEGER NOT NULL DEFAULT 1,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS score_lookup_idx
    ON score_observation (gene_symbol, phenotype_code, accessed_at DESC);
CREATE INDEX IF NOT EXISTS score_value_idx ON score_observation (score DESC)
    WHERE status = 'success';

CREATE TABLE IF NOT EXISTS document (
    id BIGSERIAL PRIMARY KEY,
    source_id TEXT NOT NULL UNIQUE,
    source_type TEXT NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    source_url TEXT NOT NULL,
    gene_symbol TEXT,
    phenotype_code TEXT,
    evidence_type TEXT NOT NULL DEFAULT 'general',
    pmid TEXT,
    publication_date DATE,
    accessed_at TIMESTAMPTZ NOT NULL,
    search_query TEXT,
    metadata JSONB NOT NULL DEFAULT '{}',
    content_hash TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS document_entity_idx ON document (gene_symbol, phenotype_code);
CREATE INDEX IF NOT EXISTS document_pmid_idx ON document (pmid) WHERE pmid IS NOT NULL;

CREATE TABLE IF NOT EXISTS document_scope (
    document_id BIGINT NOT NULL REFERENCES document(id) ON DELETE CASCADE,
    gene_symbol TEXT NOT NULL,
    phenotype_code TEXT NOT NULL,
    search_query TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (document_id, gene_symbol, phenotype_code)
);

CREATE INDEX IF NOT EXISTS document_scope_entity_idx
    ON document_scope (gene_symbol, phenotype_code, document_id);

CREATE TABLE IF NOT EXISTS document_chunk (
    id BIGSERIAL PRIMARY KEY,
    document_id BIGINT NOT NULL REFERENCES document(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    embedding vector(768),
    search_vector TSVECTOR GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(text, ''))
    ) STORED,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS chunk_fts_idx ON document_chunk USING GIN (search_vector);
CREATE INDEX IF NOT EXISTS chunk_embedding_idx ON document_chunk
    USING hnsw (embedding vector_cosine_ops) WHERE embedding IS NOT NULL;

CREATE TABLE IF NOT EXISTS ingestion_run (
    id BIGSERIAL PRIMARY KEY,
    source_type TEXT NOT NULL,
    started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at TIMESTAMPTZ,
    status TEXT NOT NULL DEFAULT 'running',
    records_seen INTEGER NOT NULL DEFAULT 0,
    records_changed INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    parameters JSONB NOT NULL DEFAULT '{}'
);
