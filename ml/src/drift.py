"""Population Stability Index (PSI) baseline builder and live feature drift evaluator."""

from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-6


def build_psi_baseline(df: pd.DataFrame, feature_columns: list[str], n_bins: int = 10) -> dict[str, dict]:
    """Compute quantile bin edges and expected reference proportions per feature on training data."""
    baseline: dict[str, dict] = {}
    for col in feature_columns:
        vals = df[col].to_numpy(dtype=np.float64)
        unique_vals = np.unique(vals)
        if len(unique_vals) <= 3:
            # Binary or low-cardinality discrete feature: track exact category proportions
            cats = [float(v) for v in unique_vals]
            props = [float(np.mean(vals == v)) for v in unique_vals]
            baseline[col] = {"kind": "discrete", "categories": cats, "expected": props}
        else:
            quantiles = np.linspace(0.0, 1.0, n_bins + 1)
            edges = np.unique(np.quantile(vals, quantiles))
            if len(edges) < 3:
                edges = np.array([float(vals.min()), float(vals.max())])
            edges[0] = -np.inf
            edges[-1] = np.inf
            counts, _ = np.histogram(vals, bins=edges)
            props = (counts / max(len(vals), 1)).tolist()
            baseline[col] = {
                "kind": "continuous",
                "edges": [None if np.isneginf(e) else (None if np.isposinf(e) else float(e)) for e in edges],
                "expected": [float(p) for p in props],
            }
    return baseline


def compute_feature_psi(values: np.ndarray, spec: dict) -> float:
    """Calculate Population Stability Index between expected training distribution and observed batch."""
    vals = np.asarray(values, dtype=np.float64)
    if len(vals) == 0:
        return 0.0

    expected = np.clip(np.asarray(spec["expected"], dtype=np.float64), EPS, 1.0)
    if spec["kind"] == "discrete":
        cats = spec["categories"]
        actual = np.array([np.mean(np.isclose(vals, c)) for c in cats], dtype=np.float64)
    else:
        edges = np.array(
            [-np.inf if (i == 0 and e is None) else (np.inf if e is None else float(e)) for i, e in enumerate(spec["edges"])],
            dtype=np.float64,
        )
        counts, _ = np.histogram(vals, bins=edges)
        actual = counts / len(vals)

    actual = np.clip(actual, EPS, 1.0)
    psi = float(np.sum((actual - expected) * np.log(actual / expected)))
    return max(0.0, psi)


def evaluate_batch_drift(df: pd.DataFrame, baseline: dict[str, dict]) -> dict:
    """Score PSI across all tracked features and classify overall drift severity."""
    per_feature: dict[str, dict] = {}
    max_psi = 0.0
    for col, spec in baseline.items():
        if col not in df.columns:
            continue
        psi = compute_feature_psi(df[col].to_numpy(dtype=np.float64), spec)
        status = "DRIFT_ALERT" if psi >= 0.20 else ("MONITOR" if psi >= 0.10 else "HEALTHY")
        per_feature[col] = {"psi": round(psi, 4), "status": status}
        max_psi = max(max_psi, psi)

    overall = "DRIFT_ALERT" if max_psi >= 0.20 else ("MONITOR" if max_psi >= 0.10 else "HEALTHY")
    return {
        "overall_status": overall,
        "max_psi": round(max_psi, 4),
        "features": per_feature,
    }
