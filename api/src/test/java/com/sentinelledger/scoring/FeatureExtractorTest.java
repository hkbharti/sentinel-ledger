package com.sentinelledger.scoring;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.within;

import com.sentinelledger.model.ApiModels.ScoreTransactionRequest;
import java.math.BigDecimal;
import org.junit.jupiter.api.Test;

class FeatureExtractorTest {

    private final FeatureExtractor extractor = new FeatureExtractor();

    @Test
    void extractsExact14BankingFeaturesForAccountTakeover() {
        ScoreTransactionRequest req = new ScoreTransactionRequest(
                "TXN-1", "ACC-42", "TRANSFER",
                new BigDecimal("10000.00"), new BigDecimal("10000.00"), BigDecimal.ZERO,
                new BigDecimal("500.00"), new BigDecimal("500.00"),
                "NG", true, 4, new BigDecimal("15000.00")
        );

        float[] vec = extractor.extract(req, 1, 10000.0);
        assertThat(vec).hasSize(14);
        assertThat((double) vec[0]).isCloseTo(Math.log1p(10000.0), within(1e-4));
        assertThat((double) vec[5]).isCloseTo(10000.0 / 10001.0, within(1e-4)); // amount_to_balance_ratio
        assertThat(vec[7]).isEqualTo(1.0f);  // orig_account_emptied
        assertThat(vec[8]).isEqualTo(1.0f);  // TRANSFER code
        assertThat(vec[9]).isEqualTo(1.0f);  // is_high_risk_type
        assertThat(vec[10]).isEqualTo(4.0f); // overrideVelocity1h
        assertThat(vec[12]).isEqualTo(1.0f); // device_mismatch
        assertThat(vec[13]).isEqualTo(1.0f); // cross_border_flag
    }
}
