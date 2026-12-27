package com.sentinelledger.copilot;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.sentinelledger.config.SentinelProperties;
import com.sentinelledger.model.ApiModels.PolicyCitation;
import com.sentinelledger.model.ApiModels.SarDraftResponse;
import com.sentinelledger.model.ApiModels.ShapDriver;
import com.sentinelledger.model.ApiModels.TransactionSummary;
import java.time.Instant;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.stream.Collectors;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.MediaType;
import org.springframework.http.client.SimpleClientHttpRequestFactory;
import org.springframework.stereotype.Service;
import org.springframework.web.client.RestClient;

/**
 * Compliance SAR Copilot powered by Hybrid RAG citations + optional Gemini API,
 * with per-minute rate guardrails and a deterministic cited fallback so public demos never fail.
 */
@Service
public class SarCopilotService {

    private static final Logger log = LoggerFactory.getLogger(SarCopilotService.class);

    private final SentinelProperties properties;
    private final ObjectMapper objectMapper;
    private final RestClient geminiClient;
    private final AtomicLong windowMinute = new AtomicLong(0);
    private final AtomicInteger callsInMinute = new AtomicInteger(0);

    public SarCopilotService(SentinelProperties properties, ObjectMapper objectMapper) {
        this.properties = properties;
        this.objectMapper = objectMapper;
        SimpleClientHttpRequestFactory factory = new SimpleClientHttpRequestFactory();
        factory.setConnectTimeout(3000);
        factory.setReadTimeout(12000);
        this.geminiClient = RestClient.builder()
                .baseUrl("https://generativelanguage.googleapis.com")
                .requestFactory(factory)
                .build();
    }

    public String buildRetrievalQuery(TransactionSummary txn, List<ShapDriver> drivers) {
        StringBuilder q = new StringBuilder();
        q.append(txn.txnType()).append(' ').append(txn.decision()).append(' ');
        if (txn.deviceMismatch()) q.append("unrecognized device account takeover ");
        if (!"IN".equalsIgnoreCase(txn.merchantCountry()) && !"US".equalsIgnoreCase(txn.merchantCountry())) {
            q.append("cross border foreign wire ");
        }
        if (txn.newBalanceOrig().doubleValue() == 0.0 && txn.amount().doubleValue() > 0.0) {
            q.append("account emptied balance drain liquidation ");
        }
        for (ShapDriver d : drivers) {
            if (d.shapImpact() > 0) {
                q.append(d.label()).append(' ');
            }
        }
        return q.toString().trim();
    }

    public SarDraftResponse draftSar(
            TransactionSummary txn,
            List<ShapDriver> drivers,
            List<PolicyCitation> citations
    ) {
        String apiKey = properties.gemini() != null ? properties.gemini().apiKey() : null;
        if (apiKey != null && !apiKey.isBlank() && allowGeminiCall()) {
            try {
                SarDraftResponse llmDraft = callGemini(txn, drivers, citations, apiKey);
                if (llmDraft != null) {
                    return llmDraft;
                }
            } catch (Exception ex) {
                log.warn("Gemini SAR draft failed ({}); falling back to deterministic cited SAR", ex.getMessage());
            }
        }
        return buildDeterministicFallback(txn, drivers, citations);
    }

    private boolean allowGeminiCall() {
        long nowMin = Instant.now().getEpochSecond() / 60;
        long prev = windowMinute.get();
        if (nowMin != prev && windowMinute.compareAndSet(prev, nowMin)) {
            callsInMinute.set(0);
        }
        int limit = Math.max(1, properties.gemini().maxCallsPerMinute());
        return callsInMinute.incrementAndGet() <= limit;
    }

    private SarDraftResponse callGemini(
            TransactionSummary txn,
            List<ShapDriver> drivers,
            List<PolicyCitation> citations,
            String apiKey
    ) throws Exception {
        String driverLines = drivers.stream()
                .map(d -> String.format(Locale.ROOT, "- %s (value=%.2f, shap=%+.3f)", d.label(), d.value(), d.shapImpact()))
                .collect(Collectors.joining("\n"));

        String policyLines = citations.stream()
                .map(p -> String.format("[%s] %s: %s", p.policyCode(), p.title(), p.snippet()))
                .collect(Collectors.joining("\n"));

        String prompt = """
                You are a bank AML compliance officer drafting a concise Suspicious Activity Report (SAR).
                Return ONLY valid JSON with keys: executiveSummary (string, 2-3 sentences citing policy codes in [CODE] brackets),
                recommendedAction (string, 1 concise sentence). Do not invent facts or policy codes outside the provided list.

                Transaction: %s | Account: %s | Type: %s | Amount: $%.2f | Orig Balance: $%.2f -> $%.2f | Country: %s | Device Mismatch: %s
                ML Decision: %s | Fraud Risk: %.1f%% | Anomaly Score: %.1f%%
                Top TreeSHAP Risk Drivers:
                %s
                Retrieved Compliance Policies:
                %s
                """.formatted(
                txn.externalTxnId(), txn.accountId(), txn.txnType(), txn.amount().doubleValue(),
                txn.oldBalanceOrig().doubleValue(), txn.newBalanceOrig().doubleValue(),
                txn.merchantCountry(), txn.deviceMismatch(),
                txn.decision(), txn.fraudProbability() * 100.0, txn.anomalyScore() * 100.0,
                driverLines, policyLines
        );

        Map<String, Object> requestBody = Map.of(
                "contents", List.of(Map.of("parts", List.of(Map.of("text", prompt)))),
                "generationConfig", Map.of("responseMimeType", "application/json", "temperature", 0.1)
        );

        String model = properties.gemini().model();
        String raw = geminiClient.post()
                .uri("/v1beta/models/{model}:generateContent?key={key}", model, apiKey)
                .contentType(MediaType.APPLICATION_JSON)
                .body(requestBody)
                .retrieve()
                .body(String.class);

        JsonNode root = objectMapper.readTree(raw);
        String text = root.path("candidates").path(0).path("content").path("parts").path(0).path("text").asText();
        JsonNode parsed = objectMapper.readTree(text);

        List<String> formattedDrivers = drivers.stream()
                .map(d -> String.format(Locale.ROOT, "%s (%+.2f SHAP)", d.label(), d.shapImpact()))
                .toList();

        return new SarDraftResponse(
                txn.assessmentId(),
                txn.externalTxnId(),
                parsed.path("executiveSummary").asText(),
                formattedDrivers,
                citations,
                parsed.path("recommendedAction").asText(),
                "GEMINI_" + model.toUpperCase(Locale.ROOT).replace('-', '_'),
                Instant.now()
        );
    }

    private SarDraftResponse buildDeterministicFallback(
            TransactionSummary txn,
            List<ShapDriver> drivers,
            List<PolicyCitation> citations
    ) {
        String policyCodes = citations.stream()
                .map(c -> "[" + c.policyCode() + "]")
                .collect(Collectors.joining(", "));

        List<String> positiveDrivers = new ArrayList<>();
        for (ShapDriver d : drivers) {
            if (d.shapImpact() > 0) {
                positiveDrivers.add(String.format(Locale.ROOT, "%s (%+.2f SHAP)", d.label(), d.shapImpact()));
            }
        }
        if (positiveDrivers.isEmpty()) {
            for (ShapDriver d : drivers) {
                positiveDrivers.add(String.format(Locale.ROOT, "%s (%+.2f SHAP)", d.label(), d.shapImpact()));
            }
        }

        String summary;
        String action;
        if ("APPROVE".equals(txn.decision())) {
            summary = String.format(
                    Locale.ROOT,
                    "Transaction %s ($%.2f %s on %s) scored %.1f%% fraud probability and was auto-approved under %s. No anomalous account drain or device takeover signals were observed.",
                    txn.externalTxnId(), txn.amount().doubleValue(), txn.txnType(), txn.accountId(),
                    txn.fraudProbability() * 100.0, policyCodes.isBlank() ? "[OPS-STD-01]" : policyCodes
            );
            action = "No compliance escalation required; retain telemetry in audit archive.";
        } else {
            String topReason = positiveDrivers.stream().limit(3).collect(Collectors.joining("; "));
            summary = String.format(
                    Locale.ROOT,
                    "Transaction %s ($%.2f %s from %s, balance $%.2f -> $%.2f, country %s) was flagged as %s at %.1f%% fraud risk. Primary TreeSHAP drivers: %s. Applicable controls triggered: %s.",
                    txn.externalTxnId(), txn.amount().doubleValue(), txn.txnType(), txn.accountId(),
                    txn.oldBalanceOrig().doubleValue(), txn.newBalanceOrig().doubleValue(),
                    txn.merchantCountry(), txn.decision(), txn.fraudProbability() * 100.0,
                    topReason, policyCodes
            );
            action = "BLOCK".equals(txn.decision())
                    ? "Maintain automatic payment hold, initiate out-of-band customer identity verification, and file SAR within regulatory window if unauthorized."
                    : "Hold settlement pending manual analyst verification and step-up MFA confirmation with account holder.";
        }

        return new SarDraftResponse(
                txn.assessmentId(),
                txn.externalTxnId(),
                summary,
                positiveDrivers,
                citations,
                action,
                "DETERMINISTIC_RAG_FALLBACK",
                Instant.now()
        );
    }
}
