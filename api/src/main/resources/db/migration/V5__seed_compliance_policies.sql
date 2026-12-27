-- V5: Seed banking AML/KYC compliance policies and initial verified model registry entry

INSERT INTO model_registry (
    model_version, pr_auc, roc_auc, recall_at_1pct_fpr, block_threshold, review_threshold, onnx_parity_diff
) VALUES (
    'lgbm-paysim-v1.0', 0.9428, 0.9981, 0.9412, 0.044706, 0.010000, 0.000000114
) ON CONFLICT (model_version) DO NOTHING;

INSERT INTO compliance_policy_chunk (policy_code, title, category, body) VALUES
('AML-SAR-04', 'Rapid Account Liquidation & Full-Balance Drain', 'AML',
 'Outbound transfers or cash-outs that liquidate more than 85 percent of an account balance or leave a zero remaining balance require immediate automatic hold, fraud investigation, and Suspicious Activity Report (SAR) filing within 30 calendar days if unauthorized.'),
('KYC-VEL-02', 'Hourly Transaction Velocity Threshold', 'VELOCITY',
 'More than three outbound transfers or cash-outs initiated from the same retail account within a rolling 60-minute window indicate automated scripting or mule-account velocity bursts and must trigger step-up authentication or analyst review.'),
('ATO-DEV-01', 'Unrecognized Device Account Takeover Hold', 'ACCOUNT_TAKEOVER',
 'High-value transfers or cash-outs originating from an unrecognized device fingerprint or new browser session without prior MFA enrollment must be blocked immediately until out-of-band customer identity verification succeeds.'),
('AML-XBR-05', 'First-Time Cross-Border Transfer Escalation', 'CROSS_BORDER',
 'Cross-border transfers exceeding $2,500 to jurisdictions without prior beneficiary history on the account require enhanced due diligence, sanctions screening confirmation, and documented compliance review.'),
('AML-PAS-07', 'Pass-Through Cash-Out & Layering Control', 'AML',
 'Rapid cash-out withdrawals closely matching recent inbound transfers are primary indicators of money-laundering layering and mule pass-through activity; analysts must freeze settlement and inspect source-of-funds provenance.'),
('AML-STR-09', 'Structuring & Split-Transaction Monitoring', 'AML',
 'Multiple sequential transfers or cash withdrawals structured below standard reporting thresholds within a 24-hour window must be aggregated across rolling 24h totals and escalated for structuring SAR review.'),
('RISK-LIM-03', 'Anomalous Spend Multiplier Threshold', 'RISK_CONTROLS',
 'Any single transaction exceeding 3x the customer 24-hour baseline outflow or triggering high unsupervised Isolation Forest anomaly scores must be routed to manual analyst review even when device signals match.'),
('LED-ERR-06', 'Origin or Destination Ledger Balance Discrepancy', 'LEDGER_INTEGRITY',
 'Discrepancies between expected post-transaction balances (oldBalance - amount != newBalance) indicate potential core-banking synchronization faults or synthetic ledger tampering and require immediate technical and compliance escalation.'),
('OPS-STD-01', 'Low-Risk Payment Auto-Approval Standard', 'OPERATIONS',
 'Routine domestic merchant payments and debit transactions scoring below the calibrated review threshold with recognized devices and normal hourly velocity qualify for straight-through auto-approval under sub-20ms SLA.'),
('FIN-RET-08', 'Five-Year SAR & Risk Audit Retention Mandate', 'ARCHIVAL',
 'All generated SAR narratives, supporting TreeSHAP risk attributions, and analyst disposition logs must be archived immutably in relational storage for at least five years to satisfy banking regulatory audits.'),
('MON-DRF-10', 'Production ML Data Drift Governance (PSI)', 'MODEL_RISK',
 'Feature Population Stability Index (PSI) must be monitored continuously against training quantiles. PSI values between 0.10 and 0.20 trigger enhanced monitoring; PSI >= 0.20 mandates formal model review and retraining.'),
('CUST-DIS-11', 'Explainable Adverse Action & Dispute Standard', 'EXPLAINABILITY',
 'Every blocked or reviewed customer transaction must retain plain-English top feature attributions (TreeSHAP) so compliance teams can substantiate decisions during regulatory audits and customer disputes.')
ON CONFLICT (policy_code) DO NOTHING;
