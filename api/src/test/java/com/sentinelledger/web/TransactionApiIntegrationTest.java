package com.sentinelledger.web;

import static org.hamcrest.Matchers.greaterThan;
import static org.hamcrest.Matchers.hasSize;
import static org.hamcrest.Matchers.notNullValue;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.AutoConfigureMockMvc;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.http.MediaType;
import org.springframework.test.context.ActiveProfiles;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.MvcResult;

@SpringBootTest
@AutoConfigureMockMvc
@ActiveProfiles("test")
class TransactionApiIntegrationTest {

    @Autowired
    private MockMvc mockMvc;

    @Autowired
    private ObjectMapper objectMapper;

    @Test
    void endToEndScoringShapSarCopilotDispositionAndMonitoringFlow() throws Exception {
        // 1. Score an account takeover scenario
        MvcResult scoreRes = mockMvc.perform(post("/api/v1/demo/simulate/takeover"))
                .andExpect(status().isCreated())
                .andExpect(jsonPath("$.decision").value("BLOCK"))
                .andExpect(jsonPath("$.fraudProbability", greaterThan(0.5)))
                .andExpect(jsonPath("$.inferenceMs", greaterThan(0.0)))
                .andReturn();

        JsonNode scored = objectMapper.readTree(scoreRes.getResponse().getContentAsString());
        long assessmentId = scored.get("assessmentId").asLong();

        // 2. Inspect alert detail + SHAP drivers
        mockMvc.perform(get("/api/v1/alerts/{id}", assessmentId))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.summary.assessmentId").value(assessmentId))
                .andExpect(jsonPath("$.shapTopFactors", hasSize(5)));

        // 3. Generate grounded Hybrid RAG SAR draft (deterministic cited fallback in test mode)
        mockMvc.perform(post("/api/v1/alerts/{id}/sar-draft", assessmentId))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.executiveSummary", notNullValue()))
                .andExpect(jsonPath("$.citedPolicies", hasSize(3)))
                .andExpect(jsonPath("$.generationMode").value("DETERMINISTIC_RAG_FALLBACK"));

        // 4. Record analyst disposition into audit trail
        mockMvc.perform(post("/api/v1/alerts/{id}/disposition", assessmentId)
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("""
                                {"status":"CONFIRMED_FRAUD","actor":"qa-analyst","notes":"Verified unauthorized drain"}
                                """))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.analystStatus").value("CONFIRMED_FRAUD"));

        // 5. Verify monitoring summary & live simulated drift alert
        mockMvc.perform(get("/api/v1/monitoring/summary"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.modelVersion").value("lgbm-paysim-v1.0"))
                .andExpect(jsonPath("$.totalScored", greaterThan(0)));

        mockMvc.perform(get("/api/v1/monitoring/drift").param("simulate", "true"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.overallStatus").value("DRIFT_ALERT"))
                .andExpect(jsonPath("$.maxPsi", greaterThan(0.20)));
    }
}
