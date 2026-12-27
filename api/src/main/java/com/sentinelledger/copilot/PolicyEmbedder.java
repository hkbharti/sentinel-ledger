package com.sentinelledger.copilot;

import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.springframework.stereotype.Component;

/**
 * Deterministic 128-dimensional L2-normalized embedding generator combining banking-domain
 * semantic anchors with hashed word + character-trigram projections.
 * Powers pgvector cosine similarity (<=>) out of the box on $0 free tier with zero external API latency.
 */
@Component
public class PolicyEmbedder {

    public static final int DIMENSIONS = 128;
    private static final Pattern TOKEN_PATTERN = Pattern.compile("[a-z0-9_]+");

    // Semantic concept buckets (dims 0..15) so synonyms map to aligned vector directions
    private static final Map<Integer, String[]> CONCEPT_ANCHORS = Map.ofEntries(
            Map.entry(0, new String[] {"drain", "drained", "emptied", "liquidate", "liquidation", "zero", "balance", "sar"}),
            Map.entry(1, new String[] {"velocity", "burst", "hourly", "rapid", "multiple", "scripting", "frequency", "60", "1h"}),
            Map.entry(2, new String[] {"device", "fingerprint", "browser", "unrecognized", "takeover", "ato", "mfa", "session"}),
            Map.entry(3, new String[] {"cross", "border", "foreign", "international", "jurisdiction", "sanctions", "wire"}),
            Map.entry(4, new String[] {"cash_out", "cashout", "withdrawal", "layering", "mule", "pass", "inbound"}),
            Map.entry(5, new String[] {"structuring", "split", "sequential", "24h", "cumulative", "threshold", "aggregate"}),
            Map.entry(6, new String[] {"anomaly", "isolation", "multiplier", "outlier", "unusual", "spend", "baseline"}),
            Map.entry(7, new String[] {"discrepancy", "error", "ledger", "mismatch", "tampering", "synchronization"}),
            Map.entry(8, new String[] {"approve", "approved", "routine", "payment", "domestic", "low", "standard"}),
            Map.entry(9, new String[] {"archival", "retention", "audit", "five", "immutable", "regulatory"}),
            Map.entry(10, new String[] {"drift", "psi", "quantile", "retrain", "governance", "shift"}),
            Map.entry(11, new String[] {"explain", "explainability", "shap", "treeshap", "dispute", "adverse"})
    );

    public float[] embed(String text) {
        float[] vec = new float[DIMENSIONS];
        if (text == null || text.isBlank()) {
            vec[0] = 1.0f;
            return vec;
        }
        String lower = text.toLowerCase(Locale.ROOT);
        Matcher m = TOKEN_PATTERN.matcher(lower);
        while (m.find()) {
            String tok = m.group();
            // Hash word token into dims 16..127
            int bucket = 16 + Math.floorMod(tok.hashCode(), DIMENSIONS - 16);
            vec[bucket] += 1.0f;

            // Character trigrams capture morphological similarity (e.g. liquidat / velocity)
            if (tok.length() >= 4) {
                for (int i = 0; i <= tok.length() - 3; i++) {
                    String tri = tok.substring(i, i + 3);
                    int tb = 16 + Math.floorMod(tri.hashCode() * 31, DIMENSIONS - 16);
                    vec[tb] += 0.35f;
                }
            }

            // Semantic concept anchors (dims 0..15)
            for (var entry : CONCEPT_ANCHORS.entrySet()) {
                for (String anchor : entry.getValue()) {
                    if (tok.contains(anchor) || anchor.contains(tok) && tok.length() >= 3) {
                        vec[entry.getKey()] += 2.4f;
                    }
                }
            }
        }
        // L2 normalize for exact cosine similarity
        double normSq = 0.0;
        for (float v : vec) {
            normSq += (double) v * v;
        }
        double norm = Math.sqrt(normSq);
        if (norm > 1e-9) {
            for (int i = 0; i < vec.length; i++) {
                vec[i] = (float) (vec[i] / norm);
            }
        } else {
            vec[0] = 1.0f;
        }
        return vec;
    }

    public double cosineSimilarity(float[] a, float[] b) {
        double dot = 0.0;
        for (int i = 0; i < Math.min(a.length, b.length); i++) {
            dot += (double) a[i] * b[i];
        }
        return dot;
    }

    public String toPgVectorLiteral(float[] vec) {
        StringBuilder sb = new StringBuilder(vec.length * 10);
        sb.append('[');
        for (int i = 0; i < vec.length; i++) {
            if (i > 0) sb.append(',');
            sb.append(String.format(Locale.ROOT, "%.6f", vec[i]));
        }
        sb.append(']');
        return sb.toString();
    }
}
