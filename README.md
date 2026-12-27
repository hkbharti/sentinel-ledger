# SentinelLedger

**Real-Time Banking Fraud Detection, Explainable Risk & Compliance AI Engine**

SentinelLedger pairs a low-latency **Java 21 / Spring Boot** scoring engine (running in-process **ONNX Runtime** on Virtual Threads) with a **Python ML & TreeSHAP** pipeline and a **PostgreSQL `pgvector` + `tsvector` Hybrid RAG Compliance Copilot** inside a clean **Next.js** Risk Console.

---

## Architecture Overview

```mermaid
flowchart LR
    UI["Next.js Analyst Console\n(Vercel)"] <--> API["Java 21 + Spring Boot API\nIn-Process ONNX Runtime (<20ms P99)"]
    API <--> DB[("PostgreSQL 16 + pgvector\nFlyway Migrations (Neon)")]
    API -->|"Flagged ~2% Alerts"| EX["Python FastAPI Worker\nExact TreeSHAP + PSI Drift"]
    API -->|"Hybrid RAG Context"| LLM["Gemini API SAR Copilot\n(+ Deterministic Fallback)"]
```

### Engineering Trade-Offs
- **Hot Path vs. Cold Path Separation:** 100% of incoming banking transactions are scored in-process inside the Java 21 JVM via ONNX Runtime (eliminating Python network hops). Only the ~1–3% `REVIEW` / `BLOCK` alerts invoke exact TreeSHAP explainability and Hybrid RAG compliance SAR drafting.
- **PostgreSQL + `pgvector` + `tsvector` over a Standalone Vector DB:** Keeps ACID transactions, risk assessments, SHAP JSONB, drift snapshots, and compliance policy embeddings in one Flyway-versioned database with Reciprocal Rank Fusion (RRF) hybrid search.
- **Leakage-Free Time-Based ML Split:** Financial transactions are split strictly chronologically (70% train / 15% validation / 15% test) with thresholds calibrated at ≤1% False Positive Rate (FPR).

---

## Repository Structure

```text
sentinel-ledger/
├── ml/               # Python ML pipeline: dataset prep, feature engineering, training, ONNX export, pytest gates
├── explain-service/  # Lightweight Python FastAPI service: TreeSHAP attributions & PSI drift checks
├── api/              # Java 21 + Spring Boot backend: ONNX scoring, Hybrid RAG SAR Copilot, Flyway migrations
├── web/              # Next.js + TypeScript Analyst Console (Live Console, Model Health, How It Works)
├── scripts/          # Load testing & Docker smoke-test scripts
├── Jenkinsfile       # CI/CD pipeline (pytest gates -> mvn verify -> Docker smoke)
└── .github/workflows # GitHub Actions CI & GHCR release pipelines
```

---

## Benchmarks *(Updated automatically from offline eval & load tests)*

| Metric | Target Gate | Measured Value |
|---|---|---|
| Test PR-AUC | >= 0.85 | **0.9428** (chronological test split, 8,855 txns) |
| Test ROC-AUC | — | **0.9981** |
| Recall @ <=1% FPR | >= 0.80 | **94.12%** (at **0.755% FPR**, 62.92% precision) |
| Python ↔ Java 21 ONNX Max Parity Diff | < 1e-5 | **7.34e-08** (verified via JUnit 5 `OnnxParityTest`) |
| Hybrid RAG Recall@5 | >= 0.90 | *Pending Milestone 4 eval* |
| Java ONNX P99 Scoring Latency | < 25 ms | *Pending Milestone 4 load test* |

---

## Quick Start (Local)

```bash
# 1. Run ML training, ONNX export & CI quality gates
cd ml
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m src.pipeline
pytest

# 2. Run full stack with Docker Compose (coming in Milestone 2+)
docker compose up --build
```
