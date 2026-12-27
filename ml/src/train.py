"""Train LightGBM + Isolation Forest, calibrate thresholds, export ONNX & golden verification fixtures."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import onnxruntime as ort
import pandas as pd
from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType as OnnxmlFloatTensorType
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType as SklFloatTensorType
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve

from src.config import (
    ARTIFACTS_DIR,
    FEATURE_COLUMNS,
    FEATURE_DISPLAY_NAMES,
    MODEL_VERSION,
    TARGET_FPR_BLOCK,
    TARGET_FPR_REVIEW,
)
from src.drift import build_psi_baseline


def calibrate_threshold_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, max_fpr: float) -> float:
    """Pick the lowest probability threshold whose validation False Positive Rate stays <= max_fpr."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    valid = np.where(fpr <= max_fpr)[0]
    if len(valid) == 0:
        return 0.90
    # Among points with FPR <= max_fpr, take the highest recall (largest index)
    best_idx = int(valid[-1])
    thr = float(thresholds[best_idx])
    # Calibrate threshold cleanly without hard lower clamp hiding true probability scale
    return float(np.clip(thr, 0.01, 0.995))


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, block_thr: float, review_thr: float) -> dict:
    """Compute imbalanced fraud metrics: PR-AUC, ROC-AUC, Recall/Precision/FPR at block & review thresholds."""
    pr_auc = float(average_precision_score(y_true, y_prob))
    roc_auc = float(roc_auc_score(y_true, y_prob))

    def _at_thr(thr: float) -> dict:
        preds = (y_prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
        recall = float(tp / max(tp + fn, 1))
        precision = float(tp / max(tp + fp, 1))
        fpr = float(fp / max(fp + tn, 1))
        return {
            "threshold": round(thr, 6),
            "recall": round(recall, 4),
            "precision": round(precision, 4),
            "fpr": round(fpr, 5),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
        }

    return {
        "pr_auc": round(pr_auc, 5),
        "roc_auc": round(roc_auc, 5),
        "block_operating_point": _at_thr(block_thr),
        "review_operating_point": _at_thr(review_thr),
    }


def extract_onnx_fraud_probs(onnx_path: Path, X: np.ndarray) -> np.ndarray:
    """Run ONNX Runtime inference on float32 matrix and return class-1 fraud probabilities."""
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    outputs = sess.run(None, {input_name: X.astype(np.float32)})
    prob_out = outputs[1]
    if isinstance(prob_out, list):
        return np.array([float(row[1]) for row in prob_out], dtype=np.float64)
    arr = np.asarray(prob_out, dtype=np.float64)
    return arr[:, 1] if arr.ndim == 2 else arr.ravel()


def compute_top_shap_drivers(booster: lgb.Booster, X_row: np.ndarray, top_k: int = 5) -> list[dict]:
    """Compute exact TreeSHAP attributions via LightGBM pred_contrib for a single float32 row."""
    contrib = booster.predict(X_row.reshape(1, -1), pred_contrib=True)[0]
    shap_vals = contrib[:-1]
    order = np.argsort(np.abs(shap_vals))[::-1][:top_k]
    return [
        {
            "feature": FEATURE_COLUMNS[i],
            "label": FEATURE_DISPLAY_NAMES[FEATURE_COLUMNS[i]],
            "value": round(float(X_row[i]), 4),
            "shap_impact": round(float(shap_vals[i]), 5),
        }
        for i in order
    ]


def train_and_export(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    dataset_source: str,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict:
    """Train LightGBM + Isolation Forest, export ONNX models, PSI baseline, metadata, and golden test cases."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    X_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_train = train_df["is_fraud"].to_numpy(dtype=np.int32)
    X_val = val_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_val = val_df["is_fraud"].to_numpy(dtype=np.int32)
    X_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_test = test_df["is_fraud"].to_numpy(dtype=np.int32)

    pos_count = max(int(y_train.sum()), 1)
    neg_count = max(int((y_train == 0).sum()), 1)
    # Moderate class weighting keeps probabilities well-calibrated across [0, 1] while boosting recall
    scale_pos_weight = min(np.sqrt(neg_count / pos_count), 12.0)

    clf = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=50_000,
        colsample_bytree=0.85,
        subsample=0.85,
        min_child_samples=25,
        scale_pos_weight=float(scale_pos_weight),
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    clf.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
    )

    val_probs = clf.predict_proba(X_val)[:, 1]
    block_thr = calibrate_threshold_at_fpr(y_val, val_probs, TARGET_FPR_BLOCK)
    review_thr = min(calibrate_threshold_at_fpr(y_val, val_probs, TARGET_FPR_REVIEW), block_thr * 0.75)

    test_probs_lgb = clf.predict_proba(X_test)[:, 1]
    val_metrics = evaluate_predictions(y_val, val_probs, block_thr, review_thr)
    test_metrics = evaluate_predictions(y_test, test_probs_lgb, block_thr, review_thr)

    # Save native LightGBM text booster (powers exact 2ms TreeSHAP in explain-service)
    lgb_txt_path = artifacts_dir / "fraud_lgbm.txt"
    clf.booster_.save_model(str(lgb_txt_path))

    # Export LightGBM -> ONNX with zipmap=False so Java ONNX Runtime receives a clean float[N][2] tensor
    onnx_lgb_path = artifacts_dir / "fraud_lgbm.onnx"
    initial_types = [("float_input", OnnxmlFloatTensorType([None, len(FEATURE_COLUMNS)]))]
    onnx_model = convert_lightgbm(
        clf,
        initial_types=initial_types,
        target_opset=15,
        zipmap=False,
    )
    onnx_lgb_path.write_bytes(onnx_model.SerializeToString())

    # Verify strict Python LightGBM <-> ONNX Runtime probability parity
    test_probs_onnx = extract_onnx_fraud_probs(onnx_lgb_path, X_test)
    max_parity_diff = float(np.max(np.abs(test_probs_lgb - test_probs_onnx)))

    # Train unsupervised Isolation Forest on legitimate training transactions only
    X_train_legit = np.ascontiguousarray(X_train[y_train == 0])
    iso = IsolationForest(n_estimators=120, contamination=0.015, random_state=42, n_jobs=-1)
    iso.fit(X_train_legit)

    onnx_iso_path = artifacts_dir / "isolation_forest.onnx"
    iso_onnx = convert_sklearn(
        iso,
        initial_types=[("float_input", SklFloatTensorType([None, len(FEATURE_COLUMNS)]))],
        target_opset={"": 15, "ai.onnx.ml": 3},
    )
    onnx_iso_path.write_bytes(iso_onnx.SerializeToString())

    # Build PSI drift baseline from training set
    psi_baseline = build_psi_baseline(train_df, FEATURE_COLUMNS)
    (artifacts_dir / "psi_baseline.json").write_text(json.dumps(psi_baseline, indent=2), encoding="utf-8")

    # Export 20 golden test cases (10 fraud + 10 legit) with exact IEEE-754 float32 values for cross-language parity
    fraud_idx = np.where(y_test == 1)[0][:10]
    legit_idx = np.where(y_test == 0)[0][:10]
    selected_idx = np.concatenate([fraud_idx, legit_idx])
    golden_cases = []
    for idx in selected_idx:
        row_vec = np.ascontiguousarray(X_test[idx], dtype=np.float32)
        prob = float(test_probs_lgb[idx])
        decision = "BLOCK" if prob >= block_thr else ("REVIEW" if prob >= review_thr else "APPROVE")
        golden_cases.append(
            {
                "index": int(idx),
                "is_fraud": int(y_test[idx]),
                "features": [float(v) for v in row_vec],
                "expected_probability": prob,
                "expected_decision": decision,
                "top_shap_drivers": compute_top_shap_drivers(clf.booster_, row_vec, top_k=5),
            }
        )
    (artifacts_dir / "golden_test_cases.json").write_text(json.dumps(golden_cases, indent=2), encoding="utf-8")

    metadata = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_source": dataset_source,
        "feature_columns": FEATURE_COLUMNS,
        "feature_display_names": FEATURE_DISPLAY_NAMES,
        "splits": {
            "train_rows": int(len(train_df)),
            "train_fraud_rate": round(float(y_train.mean()), 5),
            "val_rows": int(len(val_df)),
            "val_fraud_rate": round(float(y_val.mean()), 5),
            "test_rows": int(len(test_df)),
            "test_fraud_rate": round(float(y_test.mean()), 5),
        },
        "thresholds": {
            "block": round(block_thr, 6),
            "review": round(review_thr, 6),
        },
        "onnx_max_parity_diff": max_parity_diff,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    (artifacts_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
