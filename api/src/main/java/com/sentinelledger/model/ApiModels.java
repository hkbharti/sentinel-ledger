package com.sentinelledger.model;

import jakarta.validation.constraints.DecimalMin;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotNull;
import java.math.BigDecimal;
import java.time.Instant;
import java.util.List;
import java.util.Map;

/**
 * Clean Java 21 domain records for SentinelLedger REST APIs, ML scoring, SHAP explainability,
 * Hybrid RAG compliance SAR drafts, and PSI drift monitoring.
 */
public final class ApiModels {

    private ApiModels() {}

    public record ScoreTransactionRequest(
            String externalTxnId,
            @NotBlank String accountId,
            @NotBlank String txnType,
            @NotNull @DecimalMin("0.01") BigDecimal amount,
            @NotNull @DecimalMin("0.00") BigDecimal oldBalanceOrig,
            @NotNull @DecimalMin("0.00") BigDecimal newBalanceOrig,
            @NotNull @DecimalMin("0.00") BigDecimal oldBalanceDest,
            @NotNull @DecimalMin("0.00") BigDecimal newBalanceDest,
            String merchantCountry,
            boolean deviceMismatch,
            Integer overrideVelocity1h,
            BigDecimal overrideAmountSum24h
    ) {}

    public record ShapDriver(
            String feature,
            String label,
            double value,
            double shapImpact
    ) {}

    public record PolicyCitation(
            String policyCode,
            String title,
            String category,
            String snippet,
            double rrfScore
    ) {}

    public record SarDraftResponse(
            long assessmentId,
            String externalTxnId,
            String executiveSummary,
            List<String> riskDrivers,
            List<PolicyCitation> citedPolicies,
            String recommendedAction,
            String generationMode,
            Instant generatedAt
    ) {}

    public record TransactionSummary(
            long assessmentId,
            String externalTxnId,
            String accountId,
            String txnType,
            BigDecimal amount,
            BigDecimal oldBalanceOrig,
            BigDecimal newBalanceOrig,
            String merchantCountry,
            boolean deviceMismatch,
            String modelVersion,
            double fraudProbability,
            double anomalyScore,
            String decision,
            double inferenceMs,
            String analystStatus,
            Instant evaluatedAt
    ) {}

    public record AlertDetailResponse(
            TransactionSummary summary,
            List<ShapDriver> shapTopFactors,
            String shapSource,
            SarDraftResponse latestSar,
            List<AuditEntry> auditHistory
    ) {}

    public record AuditEntry(
            String previousStatus,
            String newStatus,
            String actor,
            String notes,
            Instant createdAt
    ) {}

    public record DispositionRequest(
            @NotBlank String status,
            String notes,
            String actor
    ) {}

    public record FeaturePsi(
            String feature,
            String label,
            double psi,
            String status
    ) {}

    public record DriftReportResponse(
            String modelVersion,
            int sampleCount,
            String overallStatus,
            double maxPsi,
            boolean simulated,
            List<FeaturePsi> features,
            Instant checkedAt
    ) {}

    public record MonitoringSummaryResponse(
            String modelVersion,
            String storageMode,
            long totalScored,
            long blockedCount,
            long reviewCount,
            long approvedCount,
            double p50LatencyMs,
            double p95LatencyMs,
            double p99LatencyMs,
            Map<String, Object> offlineBenchmarks,
            Map<String, Double> thresholds
    ) {}
}
