"""Lightweight FastAPI worker for exact TreeSHAP attributions and live PSI feature drift checks."""

from __future__ import annotations

import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", str(Path(__file__).resolve().parent.parent / "ml" / "artifacts")))
EPS = 1e-6

app = FastAPI(title="SentinelLedger Explainability & Drift Worker", version="1.0.0")

_booster: lgb.Booster | None = None
_metadata: dict | None = None
_psi_baseline: dict | None = None


def _load_artifacts() -> None:
    global _booster, _metadata, _psi_baseline
    model_path = ARTIFACTS_DIR / "fraud_lgbm.txt"
    meta_path = ARTIFACTS_DIR / "model_metadata.json"
    psi_path = ARTIFACTS_DIR / "psi_baseline.json"
    if model_path.exists() and meta_path.exists() and psi_path.exists():
        _booster = lgb.Booster(model_file=str(model_path))
        _metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        _psi_baseline = json.loads(psi_path.read_text(encoding="utf-8"))


@app.on_event("startup")
def startup_event() -> None:
    _load_artifacts()


class ExplainRequest(BaseModel):
    features: list[float] = Field(..., min_length=14, max_length=14)
    top_k: int = Field(default=5, ge=1, le=14)


class DriftRequest(BaseModel):
    samples: list[list[float]] = Field(..., min_length=10)


@app.get("/health")
def health() -> dict:
    if _booster is None:
        _load_artifacts()
    return {
        "status": "UP" if _booster is not None else "DEGRADED",
        "model_version": _metadata.get("model_version") if _metadata else None,
        "artifacts_dir": str(ARTIFACTS_DIR),
    }


@app.post("/explain")
def explain(req: ExplainRequest) -> dict:
    if _booster is None or _metadata is None:
        _load_artifacts()
    if _booster is None or _metadata is None:
        raise HTTPException(status_code=503, detail="ML artifacts not loaded")

    X = np.array([req.features], dtype=np.float32)
    contrib = _booster.predict(X, pred_contrib=True)[0]
    shap_vals = contrib[:-1]
    base_value = float(contrib[-1])
    raw_margin = float(np.sum(contrib))
    prob = float(1.0 / (1.0 + np.exp(-raw_margin)))

    cols = _metadata["feature_columns"]
    labels = _metadata["feature_display_names"]
    order = np.argsort(np.abs(shap_vals))[::-1][: req.top_k]

    drivers = [
        {
            "feature": cols[i],
            "label": labels.get(cols[i], cols[i]),
            "value": round(float(req.features[i]), 4),
            "shap_impact": round(float(shap_vals[i]), 5),
        }
        for i in order
    ]
    return {
        "model_version": _metadata["model_version"],
        "fraud_probability": round(prob, 6),
        "base_value": round(base_value, 6),
        "top_drivers": drivers,
    }


@app.post("/drift")
def drift(req: DriftRequest) -> dict:
    if _psi_baseline is None or _metadata is None:
        _load_artifacts()
    if _psi_baseline is None or _metadata is None:
        raise HTTPException(status_code=503, detail="PSI baseline not loaded")

    cols = _metadata["feature_columns"]
    arr = np.asarray(req.samples, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(cols):
        raise HTTPException(status_code=400, detail=f"Expected {len(cols)} features per sample")

    per_feature: dict[str, dict] = {}
    max_psi = 0.0
    for idx, col in enumerate(cols):
        spec = _psi_baseline[col]
        vals = arr[:, idx]
        expected = np.clip(np.asarray(spec["expected"], dtype=np.float64), EPS, 1.0)
        if spec["kind"] == "discrete":
            actual = np.array([np.mean(np.isclose(vals, c)) for c in spec["categories"]], dtype=np.float64)
        else:
            edges = np.array(
                [-np.inf if (i == 0 and e is None) else (np.inf if e is None else float(e)) for i, e in enumerate(spec["edges"])],
                dtype=np.float64,
            )
            counts, _ = np.histogram(vals, bins=edges)
            actual = counts / len(vals)
        actual = np.clip(actual, EPS, 1.0)
        psi = max(0.0, float(np.sum((actual - expected) * np.log(actual / expected))))
        status = "DRIFT_ALERT" if psi >= 0.20 else ("MONITOR" if psi >= 0.10 else "HEALTHY")
        per_feature[col] = {
            "label": _metadata["feature_display_names"].get(col, col),
            "psi": round(psi, 4),
            "status": status,
        }
        max_psi = max(max_psi, psi)

    overall = "DRIFT_ALERT" if max_psi >= 0.20 else ("MONITOR" if max_psi >= 0.10 else "HEALTHY")
    return {
        "model_version": _metadata["model_version"],
        "sample_count": int(arr.shape[0]),
        "overall_status": overall,
        "max_psi": round(max_psi, 4),
        "features": per_feature,
    }
