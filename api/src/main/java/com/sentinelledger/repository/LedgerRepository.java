package com.sentinelledger.repository;

import com.sentinelledger.model.ApiModels.AlertDetailResponse;
import com.sentinelledger.model.ApiModels.PolicyCitation;
import com.sentinelledger.model.ApiModels.SarDraftResponse;
import com.sentinelledger.model.ApiModels.ScoreTransactionRequest;
import com.sentinelledger.model.ApiModels.ShapDriver;
import com.sentinelledger.model.ApiModels.TransactionSummary;
import com.sentinelledger.scoring.OnnxFraudScorer.ScoringResult;
import java.util.List;
import java.util.Optional;

public interface LedgerRepository {

    record VelocityStats(int count1h, double amountSum24h) {}

    record Counts(long total, long blocked, long review, long approved) {}

    VelocityStats computeAccountVelocity(String accountId);

    TransactionSummary saveScoredTransaction(
            String externalTxnId,
            ScoreTransactionRequest req,
            float[] featureVector,
            ScoringResult scoring,
            List<ShapDriver> shapDrivers
    );

    List<TransactionSummary> listTransactions(String decisionFilter, int limit);

    Optional<AlertDetailResponse> findAlertDetail(long assessmentId);

    Optional<float[]> findFeatureVector(long assessmentId);

    void updateShapDrivers(long assessmentId, List<ShapDriver> drivers);

    List<PolicyCitation> hybridSearchPolicies(String queryText, float[] queryEmbedding, int topK);

    void saveSarDraft(SarDraftResponse sar);

    Optional<TransactionSummary> updateAnalystDisposition(long assessmentId, String newStatus, String actor, String notes);

    List<float[]> recentFeatureVectors(int limit);

    List<Double> recentInferenceLatencies(int limit);

    Counts getDecisionCounts();
}
