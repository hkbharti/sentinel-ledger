-- V1: Core banking transaction ledger and ML risk assessment records

CREATE TABLE IF NOT EXISTS transaction_event (
    id                  BIGSERIAL PRIMARY KEY,
    external_txn_id     VARCHAR(64)    NOT NULL UNIQUE,
    account_id          VARCHAR(64)    NOT NULL,
    txn_type            VARCHAR(24)    NOT NULL,
    amount              NUMERIC(14, 2) NOT NULL,
    old_balance_orig    NUMERIC(14, 2) NOT NULL,
    new_balance_orig    NUMERIC(14, 2) NOT NULL,
    old_balance_dest    NUMERIC(14, 2) NOT NULL,
    new_balance_dest    NUMERIC(14, 2) NOT NULL,
    merchant_country    VARCHAR(8)     NOT NULL DEFAULT 'IN',
    device_mismatch     BOOLEAN        NOT NULL DEFAULT FALSE,
    txn_timestamp       TIMESTAMPTZ    NOT NULL DEFAULT now(),
    created_at          TIMESTAMPTZ    NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_txn_account_time
    ON transaction_event (account_id, txn_timestamp DESC);

CREATE TABLE IF NOT EXISTS risk_assessment (
    id                  BIGSERIAL PRIMARY KEY,
    transaction_id      BIGINT           NOT NULL UNIQUE REFERENCES transaction_event(id) ON DELETE CASCADE,
    model_version       VARCHAR(32)      NOT NULL,
    fraud_probability   DOUBLE PRECISION NOT NULL,
    anomaly_score       DOUBLE PRECISION NOT NULL,
    decision            VARCHAR(16)      NOT NULL,
    inference_ms        DOUBLE PRECISION NOT NULL,
    feature_vector      JSONB            NOT NULL,
    shap_top_factors    JSONB,
    analyst_status      VARCHAR(24)      NOT NULL DEFAULT 'OPEN',
    analyst_notes       TEXT,
    evaluated_at        TIMESTAMPTZ      NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_risk_decision_time
    ON risk_assessment (decision, evaluated_at DESC);
