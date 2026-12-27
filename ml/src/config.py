"""Shared configuration, feature schema, and CI quality gate thresholds."""

from __future__ import annotations

from pathlib import Path

ML_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ML_ROOT / "data" / "raw"
ARTIFACTS_DIR = ML_ROOT / "artifacts"

MODEL_VERSION = "lgbm-paysim-v1.0"

# Exact ordered feature list shared 1-to-1 between Python training and Java 21 ONNX Runtime
FEATURE_COLUMNS: list[str] = [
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
    "cross_border_flag",
]

FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "amount_log": "Transaction amount (log scale)",
    "old_balance_orig_log": "Origin account starting balance",
    "new_balance_orig_log": "Origin account remaining balance",
    "old_balance_dest_log": "Destination starting balance",
    "new_balance_dest_log": "Destination ending balance",
    "amount_to_balance_ratio": "Share of balance transferred",
    "balance_error_orig": "Origin ledger balance discrepancy",
    "orig_account_emptied": "Origin account emptied to $0",
    "txn_type_code": "Transaction channel type",
    "is_high_risk_type": "High-risk TRANSFER / CASH_OUT channel",
    "txn_velocity_1h": "1-hour account transaction velocity",
    "amount_sum_24h_log": "24-hour cumulative account outflow",
    "device_mismatch": "Unrecognized device fingerprint",
    "cross_border_flag": "Cross-border destination corridor",
}

TXN_TYPE_MAP: dict[str, int] = {
    "PAYMENT": 0,
    "TRANSFER": 1,
    "CASH_OUT": 2,
    "DEBIT": 3,
    "CASH_IN": 4,
}

# Threshold calibration targets on chronological validation split
TARGET_FPR_BLOCK = 0.01   # <= 1% false positive rate for automatic BLOCK
TARGET_FPR_REVIEW = 0.03  # <= 3% false positive rate for analyst REVIEW

# Automated CI Quality Gates (pipeline & pytest fail if violated)
MIN_PR_AUC = 0.85
MIN_RECALL_AT_1PCT_FPR = 0.80
MAX_ONNX_PARITY_DIFF = 1e-5
