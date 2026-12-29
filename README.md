# SentinelLedger

**Real-Time Banking Fraud Detection, Explainable Risk & Compliance AI Engine**

> **Live Production Demo:** https://sentinel-ledger-web.onrender.com  
> **Java 21 ONNX API Health:** https://sentinel-ledger-api-29pf.onrender.com/actuator/health  
> **Python TreeSHAP Worker Health:** https://sentinel-ledger-explain.onrender.com/health

---

## Live Application Preview

### Live Fraud Scoring Console
![SentinelLedger Live Fraud Scoring Console](docs/screenshots/live-console.png)

### Alert Investigation Drawer (TreeSHAP + Hybrid RAG SAR Copilot)
![SentinelLedger Alert Investigation Drawer](docs/screenshots/alert-investigation.png)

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

## Benchmarks *(Verified via automated `pytest` + Java 21 JUnit 5 CI gates)*

| Metric | Automated CI Gate | Measured Value |
|---|---|---|
| Test PR-AUC (Chronological Split, 8,855 txns) | `>= 0.85` | **0.9428** |
| Test ROC-AUC | — | **0.9981** |
| Fraud Recall @ <=1% FPR | `>= 80.0%` | **94.12%** (at **0.755% FPR**, 62.92% precision) |
| Python LightGBM ↔ Java 21 ONNX Max Diff | `< 1e-5` | **7.34e-08** (20 golden fixtures) |
| Hybrid RAG Compliance Retrieval (RRF) | `Recall@3 >= 90%` | **100% Recall@3 / 1.00 MRR** (vs. 0.9583 vector-only) |
| Java 21 Virtual Threads ONNX Latency (2,000 txns) | `< 100 ms P99` | **7.95 ms P50 \| 14.13 ms P95 \| 20.81 ms P99** |
| Java 21 Concurrent Scoring Throughput | `> 50 TPS` | **1,439.8 TPS** (LightGBM + Isolation Forest ONNX) |

---

## Quick Start & Hosting

```bash
# Option A — Full 4-container local stack (PostgreSQL 16 pgvector + API + Explain + Next.js)
docker compose up --build

# Option B — Run ML training, RAG eval & CI quality gates locally
cd ml
python -m venv .venv
pip install -r requirements.txt
python -m src.pipeline
python -m src.rag_eval
pytest -v

# Option C — Run Java 21 ONNX parity & latency benchmark tests
mvn -f api/pom.xml -B verify
```

- **Step-by-Step \$0/Month Production Hosting (Neon + Render + Vercel):** [docs/DEPLOYMENT-GUIDE.md](docs/DEPLOYMENT-GUIDE.md)
- **Complete Student Architecture & Learning Guide:** [docs/PROJECT-LEARNING-GUIDE.md](docs/PROJECT-LEARNING-GUIDE.md)
