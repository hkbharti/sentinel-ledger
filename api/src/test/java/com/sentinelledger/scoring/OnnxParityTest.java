package com.sentinelledger.scoring;

import static org.assertj.core.api.Assertions.assertThat;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import io.micrometer.core.instrument.simple.SimpleMeterRegistry;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/**
 * Cross-language Python LightGBM <-> Java 21 ONNX Runtime parity test.
 * Fails the Maven build if Java ONNX predictions drift from Python by >= 1e-5.
 */
class OnnxParityTest {

    @Test
    @SuppressWarnings("unchecked")
    void javaOnnxRuntimeMatchesPythonLightGbmOnAll20GoldenCases() throws Exception {
        Path artifactsDir = Path.of("..", "ml", "artifacts").toAbsolutePath().normalize();
        ObjectMapper mapper = new ObjectMapper();
        OnnxFraudScorer scorer = new OnnxFraudScorer(artifactsDir, mapper, new SimpleMeterRegistry());

        try {
            List<Map<String, Object>> golden = mapper.readValue(
                    Files.readString(artifactsDir.resolve("golden_test_cases.json")),
                    new TypeReference<>() {}
            );
            assertThat(golden).hasSize(20);

            double maxAbsDiff = 0.0;
            for (Map<String, Object> row : golden) {
                List<Number> featNums = (List<Number>) row.get("features");
                float[] features = new float[featNums.size()];
                for (int i = 0; i < featNums.size(); i++) {
                    features[i] = featNums.get(i).floatValue();
                }

                double expectedProb = ((Number) row.get("expected_probability")).doubleValue();
                String expectedDecision = String.valueOf(row.get("expected_decision"));

                OnnxFraudScorer.ScoringResult result = scorer.score(features);
                double diff = Math.abs(result.fraudProbability() - expectedProb);
                maxAbsDiff = Math.max(maxAbsDiff, diff);

                assertThat(diff)
                        .as("Java ONNX vs Python LightGBM probability diff for test index %s", row.get("index"))
                        .isLessThan(1e-5);
                if ("BLOCK".equals(expectedDecision)) {
                    assertThat(result.decision()).isEqualTo("BLOCK");
                }
                assertThat(result.anomalyScore()).isBetween(0.0, 1.0);
                assertThat(result.inferenceMs()).isGreaterThan(0.0);
            }

            System.out.printf("Verified Java 21 ONNX <-> Python LightGBM parity across 20 golden cases: maxAbsDiff=%.2e%n", maxAbsDiff);
            assertThat(maxAbsDiff).isLessThan(1e-5);
        } finally {
            scorer.close();
        }
    }
}
