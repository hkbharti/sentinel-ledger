package com.sentinelledger.scoring;

import com.sentinelledger.model.ApiModels.ScoreTransactionRequest;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import org.springframework.stereotype.Component;

/**
 * Computes the exact 14 ordered float32 features expected by fraud_lgbm.onnx and isolation_forest.onnx,
 * matching ml/src/features.py 1-to-1.
 */
@Component
public class FeatureExtractor {

    public static final List<String> FEATURE_COLUMNS = List.of(
            "amount_log",
            "old_balance_orig_log",
            "new_balance_orig_log",
            "old_balance_dest_log",
            "new_balance_dest_log",
            "amount_to_balance_ratio",
            "balance_error_orig",
            "orig_account_emptied",
            "txn_type_code",
            "is_high_risk_type",
            "txn_velocity_1h",
            "amount_sum_24h_log",
            "device_mismatch",
            "cross_border_flag"
    );

    public static final Map<String, String> FEATURE_LABELS = Map.ofEntries(
            Map.entry("amount_log", "Transaction amount (log scale)"),
            Map.entry("old_balance_orig_log", "Origin account starting balance"),
            Map.entry("new_balance_orig_log", "Origin account remaining balance"),
            Map.entry("old_balance_dest_log", "Destination starting balance"),
            Map.entry("new_balance_dest_log", "Destination ending balance"),
            Map.entry("amount_to_balance_ratio", "Share of balance transferred"),
            Map.entry("balance_error_orig", "Origin ledger balance discrepancy"),
            Map.entry("orig_account_emptied", "Origin account emptied to $0"),
            Map.entry("txn_type_code", "Transaction channel type"),
            Map.entry("is_high_risk_type", "High-risk TRANSFER / CASH_OUT channel"),
            Map.entry("txn_velocity_1h", "1-hour account transaction velocity"),
            Map.entry("amount_sum_24h_log", "24-hour cumulative account outflow"),
            Map.entry("device_mismatch", "Unrecognized device fingerprint"),
            Map.entry("cross_border_flag", "Cross-border destination corridor")
    );

    private static final Map<String, Float> TXN_TYPE_MAP = Map.of(
            "PAYMENT", 0.0f,
            "TRANSFER", 1.0f,
            "CASH_OUT", 2.0f,
            "DEBIT", 3.0f,
            "CASH_IN", 4.0f
    );

    public float[] extract(ScoreTransactionRequest req, int velocity1h, double amountSum24h) {
        double amount = Math.max(0.0, req.amount().doubleValue());
        double oldOrig = Math.max(0.0, req.oldBalanceOrig().doubleValue());
        double newOrig = Math.max(0.0, req.newBalanceOrig().doubleValue());
        double oldDest = Math.max(0.0, req.oldBalanceDest().doubleValue());
        double newDest = Math.max(0.0, req.newBalanceDest().doubleValue());

        String normalizedType = req.txnType().trim().toUpperCase(Locale.ROOT);
        float txnTypeCode = TXN_TYPE_MAP.getOrDefault(normalizedType, 0.0f);
        float isHighRiskType = ("TRANSFER".equals(normalizedType) || "CASH_OUT".equals(normalizedType)) ? 1.0f : 0.0f;

        double ratio = Math.min(10.0, Math.max(0.0, amount / (oldOrig + 1.0)));
        double balError = Math.min(500_000.0, Math.max(-500_000.0, oldOrig - amount - newOrig));
        float emptied = (newOrig == 0.0 && amount > 0.0) ? 1.0f : 0.0f;

        int effVelocity = req.overrideVelocity1h() != null ? Math.max(1, req.overrideVelocity1h()) : Math.max(1, velocity1h);
        double effSum24h = req.overrideAmountSum24h() != null
                ? Math.max(amount, req.overrideAmountSum24h().doubleValue())
                : Math.max(amount, amountSum24h);

        String country = req.merchantCountry() == null ? "IN" : req.merchantCountry().trim().toUpperCase(Locale.ROOT);
        float crossBorder = (!"IN".equals(country) && !"US".equals(country)) ? 1.0f : 0.0f;

        return new float[] {
                (float) Math.log1p(amount),
                (float) Math.log1p(oldOrig),
                (float) Math.log1p(newOrig),
                (float) Math.log1p(oldDest),
                (float) Math.log1p(newDest),
                (float) ratio,
                (float) balError,
                emptied,
                txnTypeCode,
                isHighRiskType,
                (float) effVelocity,
                (float) Math.log1p(Math.max(0.0, effSum24h)),
                req.deviceMismatch() ? 1.0f : 0.0f,
                crossBorder
        };
    }
}
