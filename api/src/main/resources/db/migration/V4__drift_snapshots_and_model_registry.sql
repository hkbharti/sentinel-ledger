-- V4: PSI drift monitoring snapshots and model registry metadata

CREATE TABLE IF NOT EXISTS drift_snapshot (
    id               BIGSERIAL PRIMARY KEY,
    model_version    VARCHAR(32)      NOT NULL,
    sample_count     INTEGER          NOT NULL,
    max_psi          DOUBLE PRECISION NOT NULL,
    overall_status   VARCHAR(24)      NOT NULL,
    feature_psi_json JSONB            NOT NULL,
    checked_at       TIMESTAMPTZ      NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS model_registry (
    model_version      VARCHAR(32) PRIMARY KEY,
    pr_auc             DOUBLE PRECISION NOT NULL,
    roc_auc            DOUBLE PRECISION NOT NULL,
    recall_at_1pct_fpr DOUBLE PRECISION NOT NULL,
    block_threshold    DOUBLE PRECISION NOT NULL,
    review_threshold   DOUBLE PRECISION NOT NULL,
    onnx_parity_diff   DOUBLE PRECISION NOT NULL,
    deployed_at        TIMESTAMPTZ      NOT NULL DEFAULT now()
);
