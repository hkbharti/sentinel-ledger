"""Single-command offline ML training, ONNX export, and evaluation pipeline."""

from __future__ import annotations

import json

from src.config import ARTIFACTS_DIR
from src.data_prep import load_or_generate_dataset, split_chronological
from src.features import engineer_features
from src.train import train_and_export


def main() -> None:
    print("[1/4] Loading or generating PaySim-schema banking dataset...")
    raw_df, source = load_or_generate_dataset()
    print(f"      Source={source} | Rows={len(raw_df):,} | Fraud rate={raw_df['is_fraud'].mean():.3%}")

    print("[2/4] Engineering causal banking & velocity features...")
    feat_df = engineer_features(raw_df)

    print("[3/4] Applying leakage-free chronological 70/15/15 split...")
    train_df, val_df, test_df = split_chronological(feat_df)
    print(f"      Train={len(train_df):,} | Val={len(val_df):,} | Test={len(test_df):,}")

    print("[4/4] Training LightGBM + Isolation Forest & exporting ONNX artifacts...")
    metadata = train_and_export(train_df, val_df, test_df, dataset_source=source, artifacts_dir=ARTIFACTS_DIR)

    tm = metadata["test_metrics"]
    blk = tm["block_operating_point"]
    print("\n=== SentinelLedger Offline Evaluation Summary ===")
    print(f"Model Version         : {metadata['model_version']}")
    print(f"Test PR-AUC           : {tm['pr_auc']:.4f}")
    print(f"Test ROC-AUC          : {tm['roc_auc']:.4f}")
    print(f"Recall @ <=1% FPR     : {blk['recall']:.2%} (FPR={blk['fpr']:.3%}, Precision={blk['precision']:.2%}, Thr={blk['threshold']:.4f})")
    print(f"Python <-> ONNX Diff  : {metadata['onnx_max_parity_diff']:.2e}")
    print(f"Artifacts written to  : {ARTIFACTS_DIR}")
    print(json.dumps(metadata["thresholds"], indent=2))


if __name__ == "__main__":
    main()
