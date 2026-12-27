package com.sentinelledger.config;

import org.springframework.boot.context.properties.ConfigurationProperties;

@ConfigurationProperties(prefix = "sentinel")
public record SentinelProperties(
        String storageMode,
        String artifactsDir,
        String explainServiceUrl,
        String corsAllowedOrigins,
        GeminiProperties gemini
) {
    public record GeminiProperties(
            String apiKey,
            String model,
            int maxCallsPerMinute
    ) {}
}
