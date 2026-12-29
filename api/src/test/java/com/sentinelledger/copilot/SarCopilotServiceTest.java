package com.sentinelledger.copilot;

import static org.assertj.core.api.Assertions.assertThat;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.sentinelledger.config.SentinelProperties;
import org.junit.jupiter.api.Test;

class SarCopilotServiceTest {

    @Test
    void extractsJsonPayloadSkippingThoughtPartsAndMarkdownFences() throws Exception {
        SentinelProperties props = new SentinelProperties(
                "memory", "../ml/artifacts", "http://localhost:8001", "*",
                new SentinelProperties.GeminiProperties("", "gemini-2.5-flash", 10)
        );
        SarCopilotService service = new SarCopilotService(props, new ObjectMapper());

        String rawWithThoughtAndFences = """
                {
                  "candidates": [{
                    "content": {
                      "parts": [
                        {"thought": true, "text": "Internal reasoning trace..."},
                        {"text": "```json\\n{\\"executiveSummary\\": \\"Blocked under [AML-SAR-04].\\", \\"recommendedAction\\": \\"Hold funds.\\"}\\n```"}
                      ]
                    }
                  }]
                }
                """;

        JsonNode parsed = service.extractJsonPayload(rawWithThoughtAndFences);
        assertThat(parsed.path("executiveSummary").asText()).isEqualTo("Blocked under [AML-SAR-04].");
        assertThat(parsed.path("recommendedAction").asText()).isEqualTo("Hold funds.");
    }
}
