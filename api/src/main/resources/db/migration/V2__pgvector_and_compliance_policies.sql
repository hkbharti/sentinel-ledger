-- V2: Enable pgvector extension and create hybrid search compliance policy store (GIN tsvector + HNSW pgvector)

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS compliance_policy_chunk (
    id          BIGSERIAL PRIMARY KEY,
    policy_code VARCHAR(32)  NOT NULL UNIQUE,
    title       VARCHAR(160) NOT NULL,
    category    VARCHAR(64)  NOT NULL,
    body        TEXT         NOT NULL,
    embedding   vector(128),
    search_tsv  tsvector GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(policy_code, '') || ' ' || coalesce(title, '') || ' ' || coalesce(body, ''))
    ) STORED,
    created_at  TIMESTAMPTZ  NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_policy_tsv
    ON compliance_policy_chunk USING GIN (search_tsv);

CREATE INDEX IF NOT EXISTS idx_policy_vec_hnsw
    ON compliance_policy_chunk USING hnsw (embedding vector_cosine_ops);
