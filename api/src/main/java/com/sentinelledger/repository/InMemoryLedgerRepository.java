package com.sentinelledger.repository;

import com.sentinelledger.copilot.PolicyEmbedder;
import com.sentinelledger.model.ApiModels.AlertDetailResponse;
import com.sentinelledger.model.ApiModels.AuditEntry;
import com.sentinelledger.model.ApiModels.PolicyCitation;
import com.sentinelledger.model.ApiModels.SarDraftResponse;
import com.sentinelledger.model.ApiModels.ScoreTransactionRequest;
import com.sentinelledger.model.ApiModels.ShapDriver;
import com.sentinelledger.model.ApiModels.TransactionSummary;
import com.sentinelledger.scoring.OnnxFraudScorer.ScoringResult;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicLong;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Repository;

/**
 * Zero-dependency in-memory repository used for automated Spring integration tests
 * and instant local demos without Docker/PostgreSQL. Mirrors PostgresLedgerRepository RRF semantics.
 */
@Repository
@ConditionalOnProperty(name = "sentinel.storage-mode", havingValue = "memory")
public class InMemoryLedgerRepository implements LedgerRepository {

    private static final Pattern WORD_PATTERN = Pattern.compile("[a-z0-9_]+");

    private record StoredAssessment(
            TransactionSummary summary,
            float[] featureVector,
            List<ShapDriver> shapDrivers,
            SarDraftResponse latestSar,
            List<AuditEntry> audits
    ) {}

    private record PolicyDoc(String code, String title, String category, String body, float[] embedding) {}

    private final AtomicLong seq = new AtomicLong(1000);
    private final Map<Long, StoredAssessment> store = new ConcurrentHashMap<>();
    private final List<Long> insertionOrder = new CopyOnWriteArrayList<>();
    private final List<PolicyDoc> policies = new ArrayList<>();
    private final PolicyEmbedder embedder;

    public InMemoryLedgerRepository(PolicyEmbedder embedder) {
        this.embedder = embedder;
        seedPolicies();
    }

    private void seedPolicies() {
        List<String[]> raw = List.of(
                new String[] {"AML-SAR-04", "Rapid Account Liquidation & Full-Balance Drain", "AML",
                        "Outbound transfers or cash-outs that liquidate more than 85 percent of an account balance or leave a zero remaining balance require immediate automatic hold, fraud investigation, and Suspicious Activity Report (SAR) filing within 30 calendar days if unauthorized."},
                new String[] {"KYC-VEL-02", "Hourly Transaction Velocity Threshold", "VELOCITY",
                        "More than three outbound transfers or cash-outs initiated from the same retail account within a rolling 60-minute window indicate automated scripting or mule-account velocity bursts and must trigger step-up authentication or analyst review."},
                new String[] {"ATO-DEV-01", "Unrecognized Device Account Takeover Hold", "ACCOUNT_TAKEOVER",
                        "High-value transfers or cash-outs originating from an unrecognized device fingerprint or new browser session without prior MFA enrollment must be blocked immediately until out-of-band customer identity verification succeeds."},
                new String[] {"AML-XBR-05", "First-Time Cross-Border Transfer Escalation", "CROSS_BORDER",
                        "Cross-border transfers exceeding $2,500 to jurisdictions without prior beneficiary history on the account require enhanced due diligence, sanctions screening confirmation, and documented compliance review."},
                new String[] {"AML-PAS-07", "Pass-Through Cash-Out & Layering Control", "AML",
                        "Rapid cash-out withdrawals closely matching recent inbound transfers are primary indicators of money-laundering layering and mule pass-through activity; analysts must freeze settlement and inspect source-of-funds provenance."},
                new String[] {"AML-STR-09", "Structuring & Split-Transaction Monitoring", "AML",
                        "Multiple sequential transfers or cash withdrawals structured below standard reporting thresholds within a 24-hour window must be aggregated across rolling 24h totals and escalated for structuring SAR review."},
                new String[] {"RISK-LIM-03", "Anomalous Spend Multiplier Threshold", "RISK_CONTROLS",
                        "Any single transaction exceeding 3x the customer 24-hour baseline outflow or triggering high unsupervised Isolation Forest anomaly scores must be routed to manual analyst review even when device signals match."},
                new String[] {"LED-ERR-06", "Origin or Destination Ledger Balance Discrepancy", "LEDGER_INTEGRITY",
                        "Discrepancies between expected post-transaction balances indicate potential core-banking synchronization faults or synthetic ledger tampering and require immediate technical and compliance escalation."},
                new String[] {"OPS-STD-01", "Low-Risk Payment Auto-Approval Standard", "OPERATIONS",
                        "Routine domestic merchant payments and debit transactions scoring below the calibrated review threshold with recognized devices and normal hourly velocity qualify for straight-through auto-approval under sub-20ms SLA."},
                new String[] {"FIN-RET-08", "Five-Year SAR & Risk Audit Retention Mandate", "ARCHIVAL",
                        "All generated SAR narratives, supporting TreeSHAP risk attributions, and analyst disposition logs must be archived immutably in relational storage for at least five years to satisfy banking regulatory audits."},
                new String[] {"MON-DRF-10", "Production ML Data Drift Governance (PSI)", "MODEL_RISK",
                        "Feature Population Stability Index (PSI) must be monitored continuously against training quantiles. PSI >= 0.20 mandates formal model review and retraining."},
                new String[] {"CUST-DIS-11", "Explainable Adverse Action & Dispute Standard", "EXPLAINABILITY",
                        "Every blocked or reviewed customer transaction must retain plain-English top feature attributions (TreeSHAP) so compliance teams can substantiate decisions during regulatory audits and customer disputes."}
        );
        for (String[] r : raw) {
            float[] emb = embedder.embed(r[0] + " " + r[1] + " " + r[3]);
            policies.add(new PolicyDoc(r[0], r[1], r[2], r[3], emb));
        }
    }

    @Override
    public VelocityStats computeAccountVelocity(String accountId) {
        Instant now = Instant.now();
        Instant oneHourAgo = now.minus(Duration.ofHours(1));
        Instant dayAgo = now.minus(Duration.ofHours(24));
        int count1h = 1;
        double sum24h = 0.0;
        for (StoredAssessment item : store.values()) {
            TransactionSummary s = item.summary();
            if (accountId.equals(s.accountId()) && !s.evaluatedAt().isBefore(dayAgo)) {
                sum24h += s.amount().doubleValue();
                if (!s.evaluatedAt().isBefore(oneHourAgo)) {
                    count1h++;
                }
            }
        }
        return new VelocityStats(count1h, sum24h);
    }

    @Override
    public TransactionSummary saveScoredTransaction(
            String externalTxnId,
            ScoreTransactionRequest req,
            float[] featureVector,
            ScoringResult scoring,
            List<ShapDriver> shapDrivers
    ) {
        long id = seq.incrementAndGet();
        String country = req.merchantCountry() == null ? "IN" : req.merchantCountry().trim().toUpperCase(Locale.ROOT);
        String txnType = req.txnType().trim().toUpperCase(Locale.ROOT);
        String status = "APPROVE".equals(scoring.decision()) ? "CLEARED" : "OPEN";

        TransactionSummary summary = new TransactionSummary(
                id,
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
                status,
                Instant.now()
        );
        store.put(id, new StoredAssessment(summary, featureVector.clone(), shapDrivers, null, new ArrayList<>()));
        insertionOrder.add(id);
        return summary;
    }

    @Override
    public List<TransactionSummary> listTransactions(String decisionFilter, int limit) {
        boolean filterActive = decisionFilter != null && !decisionFilter.isBlank() && !"ALL".equalsIgnoreCase(decisionFilter);
        List<TransactionSummary> out = new ArrayList<>();
        for (int i = insertionOrder.size() - 1; i >= 0 && out.size() < limit; i--) {
            StoredAssessment item = store.get(insertionOrder.get(i));
            if (item == null) continue;
            if (!filterActive || item.summary().decision().equalsIgnoreCase(decisionFilter.trim())) {
                out.add(item.summary());
            }
        }
        return out;
    }

    @Override
    public Optional<AlertDetailResponse> findAlertDetail(long assessmentId) {
        StoredAssessment item = store.get(assessmentId);
        if (item == null) return Optional.empty();
        String shapSource = item.shapDrivers().stream().anyMatch(d -> Math.abs(d.shapImpact()) > 0.65)
                ? "TREESHAP_EXACT"
                : "LOCAL_FALLBACK";
        return Optional.of(new AlertDetailResponse(item.summary(), item.shapDrivers(), shapSource, item.latestSar(), List.copyOf(item.audits())));
    }

    @Override
    public Optional<float[]> findFeatureVector(long assessmentId) {
        StoredAssessment item = store.get(assessmentId);
        return item == null ? Optional.empty() : Optional.of(item.featureVector().clone());
    }

    @Override
    public void updateShapDrivers(long assessmentId, List<ShapDriver> drivers) {
        store.computeIfPresent(assessmentId, (k, v) -> new StoredAssessment(v.summary(), v.featureVector(), drivers, v.latestSar(), v.audits()));
    }

    @Override
    public List<PolicyCitation> hybridSearchPolicies(String queryText, float[] queryEmbedding, int topK) {
        List<String> queryTerms = tokenize(queryText);

        // Lexical ranking (BM25-like term overlap)
        List<PolicyDoc> ftsRanked = policies.stream()
                .map(p -> Map.entry(p, lexicalScore(p, queryTerms)))
                .filter(e -> e.getValue() > 0)
                .sorted(Map.Entry.<PolicyDoc, Double>comparingByValue().reversed())
                .map(Map.Entry::getKey)
                .toList();

        // Vector ranking (cosine similarity)
        List<PolicyDoc> vecRanked = policies.stream()
                .sorted(Comparator.comparingDouble((PolicyDoc p) -> embedder.cosineSimilarity(queryEmbedding, p.embedding())).reversed())
                .toList();

        Map<String, Double> rrf = new HashMap<>();
        for (int i = 0; i < Math.min(10, ftsRanked.size()); i++) {
            rrf.merge(ftsRanked.get(i).code(), 1.0 / (60.0 + (i + 1)), Double::sum);
        }
        for (int i = 0; i < Math.min(10, vecRanked.size()); i++) {
            rrf.merge(vecRanked.get(i).code(), 1.0 / (60.0 + (i + 1)), Double::sum);
        }

        return policies.stream()
                .filter(p -> rrf.containsKey(p.code()))
                .sorted(Comparator.comparingDouble((PolicyDoc p) -> rrf.get(p.code())).reversed())
                .limit(topK)
                .map(p -> new PolicyCitation(
                        p.code(),
                        p.title(),
                        p.category(),
                        p.body(),
                        Math.round(rrf.get(p.code()) * 10000.0) / 10000.0
                ))
                .toList();
    }

    private static List<String> tokenize(String text) {
        List<String> out = new ArrayList<>();
        if (text == null) return out;
        Matcher m = WORD_PATTERN.matcher(text.toLowerCase(Locale.ROOT));
        while (m.find()) {
            if (m.group().length() >= 3) out.add(m.group());
        }
        return out;
    }

    private static double lexicalScore(PolicyDoc doc, List<String> terms) {
        String hay = (doc.code() + " " + doc.title() + " " + doc.body()).toLowerCase(Locale.ROOT);
        double score = 0.0;
        for (String t : terms) {
            if (hay.contains(t)) score += 1.0;
        }
        return score;
    }

    @Override
    public void saveSarDraft(SarDraftResponse sar) {
        store.computeIfPresent(sar.assessmentId(), (k, v) -> new StoredAssessment(v.summary(), v.featureVector(), v.shapDrivers(), sar, v.audits()));
    }

    @Override
    public Optional<TransactionSummary> updateAnalystDisposition(long assessmentId, String newStatus, String actor, String notes) {
        StoredAssessment existing = store.get(assessmentId);
        if (existing == null) return Optional.empty();
        TransactionSummary s = existing.summary();
        String normalized = newStatus.trim().toUpperCase(Locale.ROOT);
        TransactionSummary updated = new TransactionSummary(
                s.assessmentId(), s.externalTxnId(), s.accountId(), s.txnType(), s.amount(),
                s.oldBalanceOrig(), s.newBalanceOrig(), s.merchantCountry(), s.deviceMismatch(),
                s.modelVersion(), s.fraudProbability(), s.anomalyScore(), s.decision(),
                s.inferenceMs(), normalized, s.evaluatedAt()
        );
        List<AuditEntry> audits = new ArrayList<>(existing.audits());
        audits.add(0, new AuditEntry(s.analystStatus(), normalized, actor == null || actor.isBlank() ? "demo-analyst" : actor, notes, Instant.now()));
        store.put(assessmentId, new StoredAssessment(updated, existing.featureVector(), existing.shapDrivers(), existing.latestSar(), audits));
        return Optional.of(updated);
    }

    @Override
    public List<float[]> recentFeatureVectors(int limit) {
        List<float[]> out = new ArrayList<>();
        for (int i = insertionOrder.size() - 1; i >= 0 && out.size() < limit; i--) {
            StoredAssessment item = store.get(insertionOrder.get(i));
            if (item != null) out.add(item.featureVector().clone());
        }
        return out;
    }

    @Override
    public List<Double> recentInferenceLatencies(int limit) {
        List<Double> out = new ArrayList<>();
        for (int i = insertionOrder.size() - 1; i >= 0 && out.size() < limit; i--) {
            StoredAssessment item = store.get(insertionOrder.get(i));
            if (item != null) out.add(item.summary().inferenceMs());
        }
        return out;
    }

    @Override
    public Counts getDecisionCounts() {
        long blocked = 0, review = 0, approved = 0;
        for (StoredAssessment item : store.values()) {
            switch (item.summary().decision()) {
                case "BLOCK" -> blocked++;
                case "REVIEW" -> review++;
                default -> approved++;
            }
        }
        return new Counts(store.size(), blocked, review, approved);
    }
}
