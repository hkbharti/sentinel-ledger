package com.sentinelledger.scoring;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.sentinelledger.config.SentinelProperties;
import io.micrometer.core.instrument.MeterRegistry;
import io.micrometer.core.instrument.Timer;
import jakarta.annotation.PreDestroy;
import java.io.IOException;
import java.nio.FloatBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;

/**
 * Hot-path in-process ONNX Runtime inference engine running LightGBM + Isolation Forest
 * directly inside the Java 21 JVM with zero Python network hop.
 */
@Service
public class OnnxFraudScorer {

    public record ScoringResult(
            String modelVersion,
            double fraudProbability,
            double anomalyScore,
            String decision,
            double inferenceMs
    ) {}

    private final OrtEnvironment env;
    private final OrtSession lgbmSession;
    private final OrtSession isoSession;
    private final String lgbmInputName;
    private final String isoInputName;
    private final String modelVersion;
    private final double blockThreshold;
    private final double reviewThreshold;
    private final Map<String, Object> metadata;
    private final Timer scoringTimer;

    @Autowired
    public OnnxFraudScorer(SentinelProperties props, ObjectMapper objectMapper, MeterRegistry meterRegistry) {
        this(Path.of(props.artifactsDir()), objectMapper, meterRegistry);
    }

    public OnnxFraudScorer(Path artifactsDir, ObjectMapper objectMapper, MeterRegistry meterRegistry) {
        try {
            Path resolved = resolveArtifactsDir(artifactsDir);
            Path metaPath = resolved.resolve("model_metadata.json");
            Path lgbmPath = resolved.resolve("fraud_lgbm.onnx");
            Path isoPath = resolved.resolve("isolation_forest.onnx");

            this.metadata = objectMapper.readValue(Files.readString(metaPath), new TypeReference<>() {});
            this.modelVersion = String.valueOf(metadata.getOrDefault("model_version", "lgbm-paysim-v1.0"));

            @SuppressWarnings("unchecked")
            Map<String, Object> thresholds = (Map<String, Object>) metadata.get("thresholds");
            this.blockThreshold = ((Number) thresholds.get("block")).doubleValue();
            this.reviewThreshold = ((Number) thresholds.get("review")).doubleValue();

            this.env = OrtEnvironment.getEnvironment();
            OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
            opts.setIntraOpNumThreads(2);

            this.lgbmSession = env.createSession(lgbmPath.toString(), opts);
            this.isoSession = env.createSession(isoPath.toString(), opts);
            this.lgbmInputName = lgbmSession.getInputNames().iterator().next();
            this.isoInputName = isoSession.getInputNames().iterator().next();

            this.scoringTimer = Timer.builder("sentinel.scoring.latency")
                    .description("In-process Java 21 ONNX Runtime fraud inference latency")
                    .publishPercentiles(0.5, 0.95, 0.99)
                    .register(meterRegistry);
        } catch (IOException | OrtException e) {
            throw new IllegalStateException("Failed to initialize ONNX fraud scoring sessions from " + artifactsDir, e);
        }
    }

    private static Path resolveArtifactsDir(Path requested) {
        if (Files.exists(requested.resolve("fraud_lgbm.onnx"))) {
            return requested.toAbsolutePath().normalize();
        }
        Path fallback = Path.of("ml", "artifacts");
        if (Files.exists(fallback.resolve("fraud_lgbm.onnx"))) {
            return fallback.toAbsolutePath().normalize();
        }
        Path parentFallback = Path.of("..", "ml", "artifacts");
        if (Files.exists(parentFallback.resolve("fraud_lgbm.onnx"))) {
            return parentFallback.toAbsolutePath().normalize();
        }
        return requested.toAbsolutePath().normalize();
    }

    public ScoringResult score(float[] features) {
        if (features.length != FeatureExtractor.FEATURE_COLUMNS.size()) {
            throw new IllegalArgumentException("Expected " + FeatureExtractor.FEATURE_COLUMNS.size() + " features, got " + features.length);
        }
        long startNanos = System.nanoTime();
        try (OnnxTensor inputTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(features), new long[] {1, features.length})) {
            double fraudProb;
            try (OrtSession.Result lgbResult = lgbmSession.run(Collections.singletonMap(lgbmInputName, inputTensor))) {
                float[][] probs = (float[][]) lgbResult.get(1).getValue();
                fraudProb = probs[0][1];
            }

            double anomalyScore;
            try (OrtSession.Result isoResult = isoSession.run(Collections.singletonMap(isoInputName, inputTensor))) {
                Object raw = isoResult.get(1).getValue();
                double rawDecision = extractScalar(raw);
                // Invert & squash scikit-learn decision_function (lower = more anomalous) into [0, 1]
                anomalyScore = 1.0 / (1.0 + Math.exp(rawDecision * 6.0));
            }

            long elapsedNanos = System.nanoTime() - startNanos;
            scoringTimer.record(elapsedNanos, TimeUnit.NANOSECONDS);
            double inferenceMs = elapsedNanos / 1_000_000.0;

            String decision = classify(fraudProb, anomalyScore);
            return new ScoringResult(modelVersion, fraudProb, anomalyScore, decision, inferenceMs);
        } catch (OrtException e) {
            throw new IllegalStateException("ONNX Runtime inference failure", e);
        }
    }

    public String classify(double fraudProbability, double anomalyScore) {
        if (fraudProbability >= blockThreshold) {
            return "BLOCK";
        }
        if (fraudProbability >= reviewThreshold || anomalyScore >= 0.78) {
            return "REVIEW";
        }
        return "APPROVE";
    }

    private static double extractScalar(Object raw) {
        if (raw instanceof float[][] arr2 && arr2.length > 0 && arr2[0].length > 0) {
            return arr2[0][0];
        }
        if (raw instanceof float[] arr1 && arr1.length > 0) {
            return arr1[0];
        }
        if (raw instanceof double[][] d2 && d2.length > 0 && d2[0].length > 0) {
            return d2[0][0];
        }
        if (raw instanceof double[] d1 && d1.length > 0) {
            return d1[0];
        }
        return 0.0;
    }

    public String getModelVersion() {
        return modelVersion;
    }

    public double getBlockThreshold() {
        return blockThreshold;
    }

    public double getReviewThreshold() {
        return reviewThreshold;
    }

    public Map<String, Object> getOfflineBenchmarks() {
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("datasetSource", metadata.get("dataset_source"));
        out.put("trainedAtUtc", metadata.get("trained_at_utc"));
        out.put("onnxMaxParityDiff", metadata.get("onnx_max_parity_diff"));
        out.put("testMetrics", metadata.get("test_metrics"));
        return out;
    }

    @PreDestroy
    public void close() {
        try {
            lgbmSession.close();
            isoSession.close();
        } catch (OrtException ignored) {
            // Best-effort cleanup on shutdown
        }
    }
}
