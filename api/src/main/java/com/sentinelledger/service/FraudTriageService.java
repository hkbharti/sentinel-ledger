package com.sentinelledger.service;

import com.sentinelledger.config.SentinelProperties;
import com.sentinelledger.copilot.PolicyEmbedder;
import com.sentinelledger.copilot.SarCopilotService;
import com.sentinelledger.explain.ExplainClient;
import com.sentinelledger.model.ApiModels.AlertDetailResponse;
import com.sentinelledger.model.ApiModels.DispositionRequest;
import com.sentinelledger.model.ApiModels.DriftReportResponse;
import com.sentinelledger.model.ApiModels.MonitoringSummaryResponse;
import com.sentinelledger.model.ApiModels.PolicyCitation;
import com.sentinelledger.model.ApiModels.SarDraftResponse;
import com.sentinelledger.model.ApiModels.ScoreTransactionRequest;
import com.sentinelledger.model.ApiModels.ShapDriver;
import com.sentinelledger.model.ApiModels.TransactionSummary;
import com.sentinelledger.repository.LedgerRepository;
import com.sentinelledger.repository.LedgerRepository.Counts;
import com.sentinelledger.repository.LedgerRepository.VelocityStats;
import com.sentinelledger.scoring.FeatureExtractor;
import com.sentinelledger.scoring.OnnxFraudScorer;
import com.sentinelledger.scoring.OnnxFraudScorer.ScoringResult;
import jakarta.annotation.PostConstruct;
import java.math.BigDecimal;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.ThreadLocalRandom;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Service;

/**
 * Orchestrates the Hot Path (in-process Java 21 ONNX scoring) and Cold Path
 * (TreeSHAP explainability, Hybrid RAG SAR Copilot, analyst disposition & PSI drift).
 */
@Service
public class FraudTriageService {

    private static final Logger log = LoggerFactory.getLogger(FraudTriageService.class);

    private final FeatureExtractor featureExtractor;
    private final OnnxFraudScorer scorer;
    private final ExplainClient explainClient;
    private final PolicyEmbedder policyEmbedder;
    private final SarCopilotService sarCopilot;
    private final LedgerRepository repository;
    private final SentinelProperties properties;

    public FraudTriageService(
            FeatureExtractor featureExtractor,
            OnnxFraudScorer scorer,
            ExplainClient explainClient,
            PolicyEmbedder policyEmbedder,
            SarCopilotService sarCopilot,
            LedgerRepository repository,
            SentinelProperties properties
    ) {
        this.featureExtractor = featureExtractor;
        this.scorer = scorer;
        this.explainClient = explainClient;
        this.policyEmbedder = policyEmbedder;
        this.sarCopilot = sarCopilot;
        this.repository = repository;
        this.properties = properties;
    }

    @PostConstruct
    void seedDemoDataIfEmpty() {
        try {
            if (repository.getDecisionCounts().total() > 0) {
                return;
            }
            // Pre-seed 6 realistic banking transactions so first-time visitors see a rich console immediately
            scoreTransaction(buildScenarioRequest("normal"));
            scoreTransaction(buildScenarioRequest("normal"));
            scoreTransaction(buildScenarioRequest("velocity"));
            scoreTransaction(buildScenarioRequest("cross_border"));
            scoreTransaction(buildScenarioRequest("normal"));
            scoreTransaction(buildScenarioRequest("takeover"));
            log.info("Seeded 6 initial demo transactions into {} storage", properties.storageMode());
        } catch (Exception ex) {
            log.warn("Skipped initial demo seed: {}", ex.getMessage());
        }
    }

    public TransactionSummary scoreTransaction(ScoreTransactionRequest req) {
        String extId = (req.externalTxnId() == null || req.externalTxnId().isBlank())
                ? generateUniqueTxnId()
                : req.externalTxnId().trim();

        VelocityStats velocity = repository.computeAccountVelocity(req.accountId());
        float[] features = featureExtractor.extract(req, velocity.count1h(), velocity.amountSum24h() + req.amount().doubleValue());
        ScoringResult result = scorer.score(features);

        // Cold path: eagerly compute SHAP only for flagged REVIEW / BLOCK alerts
        List<ShapDriver> drivers = "APPROVE".equals(result.decision())
                ? List.of()
                : explainClient.explain(features, 5);

        return repository.saveScoredTransaction(extId, req, features, result, drivers);
    }

    public TransactionSummary simulateScenario(String scenario) {
        return scoreTransaction(buildScenarioRequest(scenario));
    }

    public List<TransactionSummary> listTransactions(String decision, int limit) {
        return repository.listTransactions(decision, Math.min(Math.max(limit, 1), 100));
    }

    public Optional<AlertDetailResponse> getAlertDetail(long assessmentId) {
        Optional<AlertDetailResponse> detailOpt = repository.findAlertDetail(assessmentId);
        if (detailOpt.isEmpty()) {
            return Optional.empty();
        }
        AlertDetailResponse detail = detailOpt.get();
        if (detail.shapTopFactors() == null || detail.shapTopFactors().isEmpty()) {
            Optional<float[]> vecOpt = repository.findFeatureVector(assessmentId);
            if (vecOpt.isPresent()) {
                ExplainClient.ExplanationResult exp = explainClient.explainWithSource(vecOpt.get(), 5);
                repository.updateShapDrivers(assessmentId, exp.drivers());
                return Optional.of(new AlertDetailResponse(detail.summary(), exp.drivers(), exp.source(), detail.latestSar(), detail.auditHistory()));
            }
        }
        return detailOpt;
    }

    public Optional<SarDraftResponse> generateSarDraft(long assessmentId) {
        Optional<AlertDetailResponse> detailOpt = getAlertDetail(assessmentId);
        if (detailOpt.isEmpty()) {
            return Optional.empty();
        }
        AlertDetailResponse detail = detailOpt.get();
        String query = sarCopilot.buildRetrievalQuery(detail.summary(), detail.shapTopFactors());
        float[] qVec = policyEmbedder.embed(query);
        List<PolicyCitation> citations = repository.hybridSearchPolicies(query, qVec, 3);
        SarDraftResponse draft = sarCopilot.draftSar(detail.summary(), detail.shapTopFactors(), citations);
        repository.saveSarDraft(draft);
        return Optional.of(draft);
    }

    public Optional<TransactionSummary> recordDisposition(long assessmentId, DispositionRequest req) {
        return repository.updateAnalystDisposition(assessmentId, req.status(), req.actor(), req.notes());
    }

    public MonitoringSummaryResponse getMonitoringSummary() {
        Counts c = repository.getDecisionCounts();
        List<Double> latencies = new ArrayList<>(repository.recentInferenceLatencies(500));
        Collections.sort(latencies);

        Map<String, Object> benchmarks = new java.util.LinkedHashMap<>(scorer.getOfflineBenchmarks());
        benchmarks.put("copilotStatus", sarCopilot.getDiagnostics());

        return new MonitoringSummaryResponse(
                scorer.getModelVersion(),
                properties.storageMode(),
                c.total(),
                c.blocked(),
                c.review(),
                c.approved(),
                percentile(latencies, 0.50),
                percentile(latencies, 0.95),
                percentile(latencies, 0.99),
                benchmarks,
                Map.of("block", scorer.getBlockThreshold(), "review", scorer.getReviewThreshold())
        );
    }

    public DriftReportResponse checkDrift(boolean simulate) {
        List<float[]> samples = repository.recentFeatureVectors(250);
        return explainClient.computeDrift(scorer.getModelVersion(), samples, simulate);
    }

    private ScoreTransactionRequest buildScenarioRequest(String scenario) {
        String key = scenario == null ? "normal" : scenario.trim().toLowerCase(Locale.ROOT);
        int acctSuffix = ThreadLocalRandom.current().nextInt(1000, 9999);
        return switch (key) {
            case "takeover", "ato" -> new ScoreTransactionRequest(
                    null, "ACC-" + acctSuffix, "TRANSFER",
                    new BigDecimal("18450.00"), new BigDecimal("18450.00"), BigDecimal.ZERO,
                    new BigDecimal("120.00"), new BigDecimal("120.00"),
                    "NG", true, 5, new BigDecimal("24900.00")
            );
            case "velocity" -> new ScoreTransactionRequest(
                    null, "ACC-" + acctSuffix, "CASH_OUT",
                    new BigDecimal("4250.00"), new BigDecimal("9600.00"), new BigDecimal("5350.00"),
                    new BigDecimal("410.00"), new BigDecimal("4660.00"),
                    "IN", false, 5, new BigDecimal("14800.00")
            );
            case "cross_border", "crossborder" -> new ScoreTransactionRequest(
                    null, "ACC-" + acctSuffix, "TRANSFER",
                    new BigDecimal("9600.00"), new BigDecimal("10000.00"), new BigDecimal("400.00"),
                    new BigDecimal("850.00"), new BigDecimal("10450.00"),
                    "RO", true, 3, new BigDecimal("12100.00")
            );
            default -> new ScoreTransactionRequest(
                    null, "ACC-" + acctSuffix, "PAYMENT",
                    new BigDecimal("94.50"), new BigDecimal("6420.00"), new BigDecimal("6325.50"),
                    new BigDecimal("15200.00"), new BigDecimal("15294.50"),
                    "IN", false, 1, new BigDecimal("94.50")
            );
        };
    }

    private static String generateUniqueTxnId() {
        long timePart = (System.currentTimeMillis() / 100) % 100_000;
        int randPart = ThreadLocalRandom.current().nextInt(100, 999);
        return String.format(Locale.ROOT, "TXN-%05d-%03d", timePart, randPart);
    }

    private static double percentile(List<Double> sorted, double p) {
        if (sorted.isEmpty()) return 0.0;
        int idx = Math.min(sorted.size() - 1, Math.max(0, (int) Math.ceil(p * sorted.size()) - 1));
        return Math.round(sorted.get(idx) * 100.0) / 100.0;
    }
}
