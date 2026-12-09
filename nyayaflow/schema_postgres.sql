-- nyayaflow/schema_postgres.sql
-- Production PostgreSQL 16 + pgvector DDL for scaling NyayaFlow AI beyond a single VPS.
-- Mirrors nyayaflow/db.py and nyayaflow/case_rag.py 1:1.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS nf_matters (
    matter_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    title TEXT NOT NULL,
    case_category TEXT NOT NULL,
    client_name TEXT NOT NULL,
    opposite_party TEXT NOT NULL,
    state TEXT DEFAULT 'Delhi',
    city_district TEXT DEFAULT '',
    suit_value_inr DOUBLE PRECISION DEFAULT 0.0,
    cause_of_action_date TEXT DEFAULT '',
    fir_date TEXT DEFAULT '',
    against_government BOOLEAN DEFAULT FALSE,
    urgent_interim_relief BOOLEAN DEFAULT FALSE,
    fact_summary TEXT DEFAULT '',
    applicable_statutes_json JSONB DEFAULT '[]'::jsonb,
    status TEXT DEFAULT 'ACTIVE',
    owner_user_id TEXT DEFAULT '',
    client_user_id TEXT DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS nf_court_proceedings (
    proceeding_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    matter_id TEXT NOT NULL REFERENCES nf_matters(matter_id) ON DELETE CASCADE,
    parent_proceeding_id TEXT DEFAULT '',
    court_tier TEXT NOT NULL,
    court_forum TEXT NOT NULL,
    case_number TEXT DEFAULT '',
    diary_number TEXT DEFAULT '',
    current_stage TEXT NOT NULL,
    next_hearing_date TEXT DEFAULT '',
    judge_bench TEXT DEFAULT '',
    impugned_order_summary TEXT DEFAULT '',
    status TEXT DEFAULT 'ACTIVE',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS nf_case_rag_chunks (
    chunk_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    matter_id TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    doc_title TEXT NOT NULL,
    source_type TEXT DEFAULT 'evidence',
    page_number INTEGER DEFAULT 1,
    date_hint TEXT DEFAULT '',
    chunk_text TEXT NOT NULL,
    tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', coalesce(doc_title, '') || ' ' || coalesce(chunk_text, ''))) STORED,
    embedding VECTOR(384),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_nf_rag_tenant_matter ON nf_case_rag_chunks (tenant_id, matter_id);
CREATE INDEX IF NOT EXISTS idx_nf_rag_tsv ON nf_case_rag_chunks USING GIN (tsv);
CREATE INDEX IF NOT EXISTS idx_nf_rag_hnsw ON nf_case_rag_chunks USING hnsw (embedding vector_cosine_ops);
