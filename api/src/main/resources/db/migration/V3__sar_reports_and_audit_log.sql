-- V3: Suspicious Activity Reports (SAR) and immutable analyst disposition audit log

CREATE TABLE IF NOT EXISTS sar_report (
    id                  BIGSERIAL PRIMARY KEY,
    assessment_id       BIGINT      NOT NULL REFERENCES risk_assessment(id) ON DELETE CASCADE,
    executive_summary   TEXT        NOT NULL,
    risk_drivers        JSONB       NOT NULL,
    cited_policies      JSONB       NOT NULL,
    recommended_action  TEXT        NOT NULL,
    generation_mode     VARCHAR(32) NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_sar_assessment
    ON sar_report (assessment_id, created_at DESC);

CREATE TABLE IF NOT EXISTS analyst_audit_log (
    id               BIGSERIAL PRIMARY KEY,
    assessment_id    BIGINT      NOT NULL REFERENCES risk_assessment(id) ON DELETE CASCADE,
    previous_status  VARCHAR(24) NOT NULL,
    new_status       VARCHAR(24) NOT NULL,
    actor            VARCHAR(64) NOT NULL DEFAULT 'demo-analyst',
    notes            TEXT,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_audit_assessment
    ON analyst_audit_log (assessment_id, created_at DESC);
