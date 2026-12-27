"""Automated CI Quality Gates for SentinelLedger ML models, ONNX parity, TreeSHAP & PSI drift."""

from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import onnxruntime as ort

from src.config import (
    ARTIFACTS_DIR,
    FEATURE_COLUMNS,
    MAX_ONNX_PARITY_DIFF,
    MIN_PR_AUC,
    MIN_RECALL_AT_1PCT_FPR,
)
from src.data_prep import generate_paysim_like_dataset, split_chronological
from src.drift import evaluate_batch_drift
from src.features import engineer_features
from src.train import extract_onnx_fraud_probs


def test_chronological_split_has_zero_leakage() -> None:
    df = generate_paysim_like_dataset(n_rows=5_000, seed=7)
    train_df, val_df, test_df = split_chronological(df)
    assert train_df["step"].max() < val_df["step"].min()
    assert val_df["step"].max() < test_df["step"].min()


def test_model_quality_gates_meet_thresholds() -> None:
    meta_path = ARTIFACTS_DIR / "model_metadata.json"
    assert meta_path.exists(), "Run `python -m src.pipeline` to generate artifacts first."
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    tm = meta["test_metrics"]
    blk = tm["block_operating_point"]

    assert tm["pr_auc"] >= MIN_PR_AUC, f"PR-AUC regression: {tm['pr_auc']} < {MIN_PR_AUC}"
    assert blk["recall"] >= MIN_RECALL_AT_1PCT_FPR, f"Recall@1%FPR regression: {blk['recall']} < {MIN_RECALL_AT_1PCT_FPR}"
    assert blk["fpr"] <= 0.015, f"FPR too high on held-out test set: {blk['fpr']}"
    assert meta["onnx_max_parity_diff"] < MAX_ONNX_PARITY_DIFF


def test_onnx_golden_cases_parity_and_treeshap_additivity() -> None:
    golden = json.loads((ARTIFACTS_DIR / "golden_test_cases.json").read_text(encoding="utf-8"))
    assert len(golden) == 20

    X = np.array([g["features"] for g in golden], dtype=np.float32)
    expected = np.array([g["expected_probability"] for g in golden], dtype=np.float64)

    onnx_probs = extract_onnx_fraud_probs(ARTIFACTS_DIR / "fraud_lgbm.onnx", X)
    max_diff = float(np.max(np.abs(onnx_probs - expected)))
    assert max_diff < MAX_ONNX_PARITY_DIFF, f"ONNX parity diff {max_diff} exceeded {MAX_ONNX_PARITY_DIFF}"

    # Verify TreeSHAP additive identity: sigmoid(sum(shap) + bias) == LightGBM probability
    booster = lgb.Booster(model_file=str(ARTIFACTS_DIR / "fraud_lgbm.txt"))
    contribs = booster.predict(X, pred_contrib=True)
    raw_margins = contribs.sum(axis=1)
    reconstructed_probs = 1.0 / (1.0 + np.exp(-raw_margins))
    assert float(np.max(np.abs(reconstructed_probs - expected))) < 1e-5


def test_isolation_forest_onnx_executes_cleanly() -> None:
    golden = json.loads((ARTIFACTS_DIR / "golden_test_cases.json").read_text(encoding="utf-8"))
    X = np.array([g["features"] for g in golden], dtype=np.float32)

    sess = ort.InferenceSession(str(ARTIFACTS_DIR / "isolation_forest.onnx"), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    outputs = sess.run(None, {input_name: X})
    scores = np.asarray(outputs[1], dtype=np.float64).ravel()
    assert len(scores) == len(X)
    assert np.all(np.isfinite(scores))


def test_psi_drift_detects_distribution_shift() -> None:
    baseline = json.loads((ARTIFACTS_DIR / "psi_baseline.json").read_text(encoding="utf-8"))
    df = engineer_features(generate_paysim_like_dataset(n_rows=4_000, seed=99))

    healthy_report = evaluate_batch_drift(df, baseline)
    assert healthy_report["max_psi"] < 0.10
    assert healthy_report["overall_status"] == "HEALTHY"

    # Inject severe distribution shift on amount_to_balance_ratio & cross_border_flag
    shifted = df.copy()
    shifted["amount_to_balance_ratio"] = np.clip(shifted["amount_to_balance_ratio"] * 4.0 + 0.65, 0.0, 10.0)
    shifted["cross_border_flag"] = 1.0
    drift_report = evaluate_batch_drift(shifted, baseline)
    assert drift_report["max_psi"] >= 0.20
    assert drift_report["overall_status"] == "DRIFT_ALERT"
    assert len(FEATURE_COLUMNS) == 14
