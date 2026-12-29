package com.sentinelledger.repository;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.sentinelledger.copilot.PolicyEmbedder;
import com.sentinelledger.model.ApiModels.AlertDetailResponse;
import com.sentinelledger.model.ApiModels.AuditEntry;
import com.sentinelledger.model.ApiModels.PolicyCitation;
import com.sentinelledger.model.ApiModels.SarDraftResponse;
import com.sentinelledger.model.ApiModels.ScoreTransactionRequest;
import com.sentinelledger.model.ApiModels.ShapDriver;
import com.sentinelledger.model.ApiModels.TransactionSummary;
import com.sentinelledger.scoring.OnnxFraudScorer.ScoringResult;
import jakarta.annotation.PostConstruct;
import java.sql.Timestamp;
import java.time.Instant;
import java.util.List;
import java.util.Locale;
import java.util.Optional;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.jdbc.core.simple.JdbcClient;
import org.springframework.stereotype.Repository;
import org.springframework.transaction.annotation.Transactional;

/**
 * Primary production PostgreSQL 16 + pgvector + Flyway repository.
 * Executes indexed SQL velocity windows, JSONB SHAP/audit storage, and single-query
 * Reciprocal Rank Fusion (RRF) combining GIN tsvector FTS with HNSW pgvector cosine distance.
 */
@Repository
@ConditionalOnProperty(name = "sentinel.storage-mode", havingValue = "postgres", matchIfMissing = true)
public class PostgresLedgerRepository implements LedgerRepository {

    private static final Logger log = LoggerFactory.getLogger(PostgresLedgerRepository.class);

    private final JdbcClient jdbc;
    private final ObjectMapper objectMapper;
    private final PolicyEmbedder embedder;

    public PostgresLedgerRepository(JdbcClient jdbc, ObjectMapper objectMapper, PolicyEmbedder embedder) {
        this.jdbc = jdbc;
        this.objectMapper = objectMapper;
        this.embedder = embedder;
    }

    @PostConstruct
    void backfillPolicyEmbeddings() {
        try {
            List<PolicyRow> missing = jdbc.sql("""
                    SELECT id, policy_code, title, body
                    FROM compliance_policy_chunk
                    WHERE embedding IS NULL
                    """)
                    .query((rs, rowNum) -> new PolicyRow(
                            rs.getLong("id"),
                            rs.getString("policy_code"),
                            rs.getString("title"),
                            rs.getString("body")
                    ))
                    .list();

            for (PolicyRow row : missing) {
                float[] vec = embedder.embed(row.policyCode() + " " + row.title() + " " + row.body());
                jdbc.sql("UPDATE compliance_policy_chunk SET embedding = CAST(:vec AS vector) WHERE id = :id")
                        .param("vec", embedder.toPgVectorLiteral(vec))
                        .param("id", row.id())
                        .update();
            }
            if (!missing.isEmpty()) {
                log.info("Populated pgvector embeddings for {} compliance policy chunks", missing.size());
            }
        } catch (Exception ex) {
            log.warn("Deferred pgvector policy embedding backfill: {}", ex.getMessage());
        }
    }

    private record PolicyRow(long id, String policyCode, String title, String body) {}

    @Override
    public VelocityStats computeAccountVelocity(String accountId) {
        return jdbc.sql("""
                SELECT
                    COUNT(*) FILTER (WHERE txn_timestamp >= now() - INTERVAL '1 hour') AS cnt_1h,
                    COALESCE(SUM(amount) FILTER (WHERE txn_timestamp >= now() - INTERVAL '24 hours'), 0) AS sum_24h
                FROM transaction_event
                WHERE account_id = :accountId
                  AND txn_timestamp >= now() - INTERVAL '24 hours'
                """)
                .param("accountId", accountId)
                .query((rs, rowNum) -> new VelocityStats(
                        rs.getInt("cnt_1h") + 1,
                        rs.getDouble("sum_24h")
                ))
                .single();
    }

    @Override
    @Transactional
    public TransactionSummary saveScoredTransaction(
            String externalTxnId,
            ScoreTransactionRequest req,
            float[] featureVector,
            ScoringResult scoring,
            List<ShapDriver> shapDrivers
    ) {
        String country = req.merchantCountry() == null ? "IN" : req.merchantCountry().trim().toUpperCase(Locale.ROOT);
        String txnType = req.txnType().trim().toUpperCase(Locale.ROOT);
        Instant now = Instant.now();

        long txnId = jdbc.sql("""
                INSERT INTO transaction_event (
                    external_txn_id, account_id, txn_type, amount,
                    old_balance_orig, new_balance_orig, old_balance_dest, new_balance_dest,
                    merchant_country, device_mismatch, txn_timestamp
                ) VALUES (
                    :extId, :accountId, :txnType, :amount,
                    :oldOrig, :newOrig, :oldDest, :newDest,
                    :country, :deviceMismatch, :ts
                )
                RETURNING id
                """)
                .param("extId", externalTxnId)
                .param("accountId", req.accountId())
                .param("txnType", txnType)
                .param("amount", req.amount())
                .param("oldOrig", req.oldBalanceOrig())
                .param("newOrig", req.newBalanceOrig())
                .param("oldDest", req.oldBalanceDest())
                .param("newDest", req.newBalanceDest())
                .param("country", country)
                .param("deviceMismatch", req.deviceMismatch())
                .param("ts", Timestamp.from(now))
                .query(Long.class)
                .single();

        String initialStatus = "APPROVE".equals(scoring.decision()) ? "CLEARED" : "OPEN";
        long assessmentId = jdbc.sql("""
                INSERT INTO risk_assessment (
                    transaction_id, model_version, fraud_probability, anomaly_score,
                    decision, inference_ms, feature_vector, shap_top_factors, analyst_status, evaluated_at
                ) VALUES (
                    :txnId, :modelVer, :prob, :anomaly,
                    :decision, :infMs, CAST(:fvec AS jsonb), CAST(:shap AS jsonb), :status, :ts
                )
                RETURNING id
                """)
                .param("txnId", txnId)
                .param("modelVer", scoring.modelVersion())
                .param("prob", scoring.fraudProbability())
                .param("anomaly", scoring.anomalyScore())
                .param("decision", scoring.decision())
                .param("infMs", scoring.inferenceMs())
                .param("fvec", toJson(featureVector))
                .param("shap", toJson(shapDrivers))
                .param("status", initialStatus)
                .param("ts", Timestamp.from(now))
                .query(Long.class)
                .single();

        return new TransactionSummary(
                assessmentId,
                externalTxnId,
                req.accountId(),
                txnType,
                req.amount(),
                req.oldBalanceOrig(),
                req.newBalanceOrig(),
                country,
                req.deviceMismatch(),
                scoring.modelVersion(),
                scoring.fraudProbability(),
                scoring.anomalyScore(),
                scoring.decision(),
                scoring.inferenceMs(),
                initialStatus,
                now
        );
    }

    @Override
    public List<TransactionSummary> listTransactions(String decisionFilter, int limit) {
        boolean filterActive = decisionFilter != null && !decisionFilter.isBlank() && !"ALL".equalsIgnoreCase(decisionFilter);
        String sql = """
                SELECT
                    r.id AS assessment_id, t.external_txn_id, t.account_id, t.txn_type, t.amount,
                    t.old_balance_orig, t.new_balance_orig, t.merchant_country, t.device_mismatch,
                    r.model_version, r.fraud_probability, r.anomaly_score, r.decision,
                    r.inference_ms, r.analyst_status, r.evaluated_at
                FROM risk_assessment r
                JOIN transaction_event t ON t.id = r.transaction_id
                """ + (filterActive ? " WHERE r.decision = :decision " : "") + """
                ORDER BY r.evaluated_at DESC
                LIMIT :limit
                """;

        var stmt = jdbc.sql(sql).param("limit", limit);
        if (filterActive) {
            stmt = stmt.param("decision", decisionFilter.trim().toUpperCase(Locale.ROOT));
        }
        return stmt.query((rs, rowNum) -> new TransactionSummary(
                rs.getLong("assessment_id"),
                rs.getString("external_txn_id"),
                rs.getString("account_id"),
                rs.getString("txn_type"),
                rs.getBigDecimal("amount"),
                rs.getBigDecimal("old_balance_orig"),
                rs.getBigDecimal("new_balance_orig"),
                rs.getString("merchant_country"),
                rs.getBoolean("device_mismatch"),
                rs.getString("model_version"),
                rs.getDouble("fraud_probability"),
                rs.getDouble("anomaly_score"),
                rs.getString("decision"),
                rs.getDouble("inference_ms"),
                rs.getString("analyst_status"),
                rs.getTimestamp("evaluated_at").toInstant()
        )).list();
    }

    @Override
    public Optional<AlertDetailResponse> findAlertDetail(long assessmentId) {
        Optional<DetailRow> rowOpt = jdbc.sql("""
                SELECT
                    r.id AS assessment_id, t.external_txn_id, t.account_id, t.txn_type, t.amount,
                    t.old_balance_orig, t.new_balance_orig, t.merchant_country, t.device_mismatch,
                    r.model_version, r.fraud_probability, r.anomaly_score, r.decision,
                    r.inference_ms, r.analyst_status, r.evaluated_at, r.shap_top_factors
                FROM risk_assessment r
                JOIN transaction_event t ON t.id = r.transaction_id
                WHERE r.id = :id
                """)
                .param("id", assessmentId)
                .query((rs, rowNum) -> new DetailRow(
                        new TransactionSummary(
                                rs.getLong("assessment_id"),
                                rs.getString("external_txn_id"),
                                rs.getString("account_id"),
                                rs.getString("txn_type"),
                                rs.getBigDecimal("amount"),
                                rs.getBigDecimal("old_balance_orig"),
                                rs.getBigDecimal("new_balance_orig"),
                                rs.getString("merchant_country"),
                                rs.getBoolean("device_mismatch"),
                                rs.getString("model_version"),
                                rs.getDouble("fraud_probability"),
                                rs.getDouble("anomaly_score"),
                                rs.getString("decision"),
                                rs.getDouble("inference_ms"),
                                rs.getString("analyst_status"),
                                rs.getTimestamp("evaluated_at").toInstant()
                        ),
                        rs.getString("shap_top_factors")
                ))
                .optional();

        if (rowOpt.isEmpty()) {
            return Optional.empty();
        }

        DetailRow detail = rowOpt.get();
        List<ShapDriver> drivers = parseJson(detail.shapJson(), new TypeReference<>() {}, List.of());

        SarDraftResponse latestSar = jdbc.sql("""
                SELECT executive_summary, risk_drivers, cited_policies, recommended_action, generation_mode, created_at
                FROM sar_report
                WHERE assessment_id = :id
                ORDER BY created_at DESC
                LIMIT 1
                """)
                .param("id", assessmentId)
                .query((rs, rowNum) -> new SarDraftResponse(
                        assessmentId,
                        detail.summary().externalTxnId(),
                        rs.getString("executive_summary"),
                        parseJson(rs.getString("risk_drivers"), new TypeReference<>() {}, List.of()),
                        parseJson(rs.getString("cited_policies"), new TypeReference<>() {}, List.of()),
                        rs.getString("recommended_action"),
                        rs.getString("generation_mode"),
                        rs.getTimestamp("created_at").toInstant()
                ))
                .optional()
                .orElse(null);

        List<AuditEntry> audits = jdbc.sql("""
                SELECT previous_status, new_status, actor, notes, created_at
                FROM analyst_audit_log
                WHERE assessment_id = :id
                ORDER BY created_at DESC
                """)
                .param("id", assessmentId)
                .query((rs, rowNum) -> new AuditEntry(
                        rs.getString("previous_status"),
                        rs.getString("new_status"),
                        rs.getString("actor"),
                        rs.getString("notes"),
                        rs.getTimestamp("created_at").toInstant()
                ))
                .list();

        String shapSource = drivers.stream().anyMatch(d -> Math.abs(d.shapImpact()) > 0.65)
                ? "TREESHAP_EXACT"
                : "LOCAL_FALLBACK";
        return Optional.of(new AlertDetailResponse(detail.summary(), drivers, shapSource, latestSar, audits));
    }

    private record DetailRow(TransactionSummary summary, String shapJson) {}

    @Override
    public Optional<float[]> findFeatureVector(long assessmentId) {
        return jdbc.sql("SELECT feature_vector FROM risk_assessment WHERE id = :id")
                .param("id", assessmentId)
                .query(String.class)
                .optional()
                .map(json -> parseJson(json, new TypeReference<float[]>() {}, null));
    }

    @Override
    public void updateShapDrivers(long assessmentId, List<ShapDriver> drivers) {
        jdbc.sql("UPDATE risk_assessment SET shap_top_factors = CAST(:shap AS jsonb) WHERE id = :id")
                .param("shap", toJson(drivers))
                .param("id", assessmentId)
                .update();
    }

    @Override
    public List<PolicyCitation> hybridSearchPolicies(String queryText, float[] queryEmbedding, int topK) {
        String pgVec = embedder.toPgVectorLiteral(queryEmbedding);
        return jdbc.sql("""
                WITH fts AS (
                    SELECT id, ROW_NUMBER() OVER (
                        ORDER BY ts_rank(search_tsv, websearch_to_tsquery('english', :q)) DESC
                    ) AS fts_rank
                    FROM compliance_policy_chunk
                    WHERE search_tsv @@ websearch_to_tsquery('english', :q)
                    LIMIT 10
                ),
                vec AS (
                    SELECT id, ROW_NUMBER() OVER (
                        ORDER BY embedding <=> CAST(:qvec AS vector) ASC
                    ) AS vec_rank
                    FROM compliance_policy_chunk
                    WHERE embedding IS NOT NULL
                    LIMIT 10
                ),
                fused AS (
                    SELECT
                        COALESCE(fts.id, vec.id) AS id,
                        COALESCE(1.0 / (60.0 + fts.fts_rank), 0.0)
                        + COALESCE(1.0 / (60.0 + vec.vec_rank), 0.0) AS rrf_score
                    FROM fts
                    FULL OUTER JOIN vec ON fts.id = vec.id
                )
                SELECT p.policy_code, p.title, p.category, p.body, fused.rrf_score
                FROM fused
                JOIN compliance_policy_chunk p ON p.id = fused.id
                ORDER BY fused.rrf_score DESC
                LIMIT :topK
                """)
                .param("q", queryText)
                .param("qvec", pgVec)
                .param("topK", topK)
                .query((rs, rowNum) -> new PolicyCitation(
                        rs.getString("policy_code"),
                        rs.getString("title"),
                        rs.getString("category"),
                        rs.getString("body"),
                        Math.round(rs.getDouble("rrf_score") * 10000.0) / 10000.0
                ))
                .list();
    }

    @Override
    public void saveSarDraft(SarDraftResponse sar) {
        jdbc.sql("""
                INSERT INTO sar_report (
                    assessment_id, executive_summary, risk_drivers, cited_policies,
                    recommended_action, generation_mode, created_at
                ) VALUES (
                    :aid, :summary, CAST(:drivers AS jsonb), CAST(:citations AS jsonb),
                    :action, :mode, :ts
                )
                """)
                .param("aid", sar.assessmentId())
                .param("summary", sar.executiveSummary())
                .param("drivers", toJson(sar.riskDrivers()))
                .param("citations", toJson(sar.citedPolicies()))
                .param("action", sar.recommendedAction())
                .param("mode", sar.generationMode())
                .param("ts", Timestamp.from(sar.generatedAt()))
                .update();
    }

    @Override
    @Transactional
    public Optional<TransactionSummary> updateAnalystDisposition(long assessmentId, String newStatus, String actor, String notes) {
        Optional<String> prevOpt = jdbc.sql("SELECT analyst_status FROM risk_assessment WHERE id = :id")
                .param("id", assessmentId)
                .query(String.class)
                .optional();
        if (prevOpt.isEmpty()) {
            return Optional.empty();
        }
        String normalized = newStatus.trim().toUpperCase(Locale.ROOT);
        jdbc.sql("UPDATE risk_assessment SET analyst_status = :status, analyst_notes = :notes WHERE id = :id")
                .param("status", normalized)
                .param("notes", notes)
                .param("id", assessmentId)
                .update();

        jdbc.sql("""
                INSERT INTO analyst_audit_log (assessment_id, previous_status, new_status, actor, notes)
                VALUES (:id, :prev, :next, :actor, :notes)
                """)
                .param("id", assessmentId)
                .param("prev", prevOpt.get())
                .param("next", normalized)
                .param("actor", actor == null || actor.isBlank() ? "demo-analyst" : actor)
                .param("notes", notes)
                .update();

        return findAlertDetail(assessmentId).map(AlertDetailResponse::summary);
    }

    @Override
    public List<float[]> recentFeatureVectors(int limit) {
        return jdbc.sql("SELECT feature_vector FROM risk_assessment ORDER BY evaluated_at DESC LIMIT :limit")
                .param("limit", limit)
                .query(String.class)
                .list()
                .stream()
                .map(j -> parseJson(j, new TypeReference<float[]>() {}, null))
                .filter(v -> v != null && v.length == 14)
                .toList();
    }

    @Override
    public List<Double> recentInferenceLatencies(int limit) {
        return jdbc.sql("SELECT inference_ms FROM risk_assessment ORDER BY evaluated_at DESC LIMIT :limit")
                .param("limit", limit)
                .query(Double.class)
                .list();
    }

    @Override
    public Counts getDecisionCounts() {
        return jdbc.sql("""
                SELECT
                    COUNT(*) AS total,
                    COUNT(*) FILTER (WHERE decision = 'BLOCK') AS blocked,
                    COUNT(*) FILTER (WHERE decision = 'REVIEW') AS review,
                    COUNT(*) FILTER (WHERE decision = 'APPROVE') AS approved
                FROM risk_assessment
                """)
                .query((rs, rowNum) -> new Counts(
                        rs.getLong("total"),
                        rs.getLong("blocked"),
                        rs.getLong("review"),
                        rs.getLong("approved")
                ))
                .single();
    }

    private String toJson(Object value) {
        try {
            return objectMapper.writeValueAsString(value);
        } catch (Exception e) {
            throw new IllegalStateException("JSON serialization failed", e);
        }
    }

    private <T> T parseJson(String json, TypeReference<T> ref, T fallback) {
        if (json == null || json.isBlank()) return fallback;
        try {
            return objectMapper.readValue(json, ref);
        } catch (Exception e) {
            return fallback;
        }
    }
}
