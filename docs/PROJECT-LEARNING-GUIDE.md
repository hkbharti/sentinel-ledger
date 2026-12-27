# SentinelLedger — Complete Project Learning & Architecture Guide

> **Purpose of this document:** A living, plain-English study guide updated after every milestone. Read this anytime to review *what* we built, *why* each engineering decision was made, and *how* to explain it confidently in technical interviews.

---

## 0. The Big Picture (Explained Simply)

Imagine you work at a bank processing **thousands of payments every second**.

1. **You need a fast decision (`<20 milliseconds`):** When someone clicks "Transfer $14,800", you cannot make them wait 5 seconds while a slow AI chatbot thinks about it. You need a super-fast, lightweight ML model running right inside the banking server to decide: **`APPROVE`**, **`REVIEW`**, or **`BLOCK`**.
2. **You need an honest explanation ("Why did you block my card?"):** Banks are legally audited. If a fraud model blocks a payment, analysts and regulators need exact, human-readable reasons (e.g., *"Account emptied to $0"* + *"5 transfers in 1 hour"* + *"New device"*), not a black box.
3. **You need compliance paperwork (SAR):** For flagged transactions, compliance officers write a **Suspicious Activity Report (SAR)** citing official AML (Anti-Money Laundering) rules. Manually writing these takes 20–40 minutes per alert.

**SentinelLedger solves all three by splitting the architecture into two lanes:**

- **Fast Lane (Hot Path — 100% of traffic, `<20 ms`):** Java 21 + Spring Boot scores every transaction directly inside the JVM using an exported **ONNX** machine learning model. Zero slow network calls to Python or an LLM.
- **Investigation Lane (Cold Path — ~1–3% flagged alerts only):** When a transaction is flagged as `REVIEW` or `BLOCK`, a lightweight Python worker computes **exact TreeSHAP explanations**, and a **Hybrid RAG Compliance Copilot** searches banking policies in PostgreSQL (`pgvector` + `tsvector`) to draft a cited SAR report.

---

## 1. Plain-English Glossary of Core Concepts

| Term | What It Means in Simple Words | Where We Use It |
|---|---|---|
| **LightGBM** | A fast, accurate tree-based ML algorithm (Gradient Boosted Decision Trees) that is the industry gold standard for tabular banking data. | `ml/src/train.py` |
| **Isolation Forest** | An *unsupervised* anomaly detector trained only on normal transactions to spot weird, never-seen-before attacks. | `ml/src/train.py` |
| **ONNX** | Open Neural Network Exchange — a universal file format that lets you **train a model in Python** and **run it natively inside Java 21** at C++ speed. | `ml/artifacts/fraud_lgbm.onnx` |
| **PR-AUC** | Precision-Recall Area Under the Curve. Much better than "Accuracy" when fraud is rare (~1% of rows). | `ml/src/train.py` |
| **FPR (False Positive Rate)** | Out of all *legitimate* customers, what % did we wrongly block? Banks keep this strictly `<= 1%` so real customers don't get angry. | Threshold calibration |
| **TreeSHAP** | Exact game-theory math that breaks a single fraud score into per-feature contributions (positive = pushes toward fraud, negative = pushes toward legit). | `explain-service/main.py` |
| **PSI (Population Stability Index)** | A statistical score measuring whether live transaction patterns have shifted away from training data (`<0.10` healthy, `>=0.20` drift alert). | `ml/src/drift.py` |
| **Hybrid RAG + RRF** | Combining exact keyword search (`tsvector`) with semantic meaning search (`pgvector`) using Reciprocal Rank Fusion so legal policy retrieval doesn't miss codes like `AML-SAR-04`. | Milestone 2 (`api/`) |

---

## 2. Milestone 1 — Repo Foundation, Offline ML Pipeline, ONNX Export & CI Quality Gates

**Status:** Completed (`commit b3170f3` + this guide)

### What We Built
1. **Repository Foundation:**
   - `.gitignore`, `.env.example`, `README.md` (with live benchmark table)
   - `.github/workflows/ci.yml` & `Jenkinsfile` (automated CI pipelines)
   - `scripts/smoke-test.sh` & `scripts/load-test.sh` (reproducible verification & HTTP benchmarking)
2. **Offline ML Pipeline (`ml/`):**
   - `ml/src/config.py` — defines the exact **14 ordered feature columns** shared 1-to-1 between Python and Java, plus CI quality gate minimums (`PR-AUC >= 0.85`, `Recall @ 1% FPR >= 0.80`, `ONNX parity diff < 1e-5`).
   - `ml/src/data_prep.py` — loads a real **PaySim** CSV if placed at `ml/data/raw/paysim.csv`, or generates a realistic 60,000-row PaySim-schema 31-day banking ledger (`744` hourly steps, `1.4%` imbalanced fraud across Account Takeover, Velocity Drain, and Stealth Cash-Out patterns, plus hard-negative legitimate high-value transfers).
   - `ml/src/features.py` — computes 14 strictly **causal** (no future lookahead) banking features: log amounts/balances, `amount_to_balance_ratio`, `balance_error_orig`, `orig_account_emptied`, channel codes, causal 1-hour account velocity (`txn_velocity_1h`), causal 24-hour outflow sum, device mismatch, and cross-border flag.
   - `ml/src/train.py` — trains cost-sensitive **LightGBM** + **Isolation Forest**, calibrates `BLOCK` (≤1% FPR) and `REVIEW` thresholds on the validation split, exports `fraud_lgbm.onnx` (**338 KB**), `isolation_forest.onnx` (**877 KB**), `fraud_lgbm.txt`, `psi_baseline.json`, `model_metadata.json`, and 20 cross-language `golden_test_cases.json`.
   - `ml/src/drift.py` — builds 10-quantile reference histograms on training data and evaluates live batch PSI drift.
   - `ml/src/pipeline.py` — single command (`python -m src.pipeline`) that runs the whole offline lifecycle end-to-end.
   - `ml/tests/test_model_gates.py` — 5 automated `pytest` CI quality gates that **fail the build** if leakage, accuracy regression, ONNX mismatch, or drift bugs sneak in.
3. **Explainability & Drift Microservice (`explain-service/`):**
   - `explain-service/main.py` & `Dockerfile` — lightweight Python FastAPI service (`<150 MB` RAM) serving:
     - `GET /health`
     - `POST /explain` — computes exact **TreeSHAP** top-5 plain-English risk drivers in ~2ms using LightGBM's `pred_contrib=True`.
     - `POST /drift` — computes live **PSI** across all 14 features against `psi_baseline.json`.

---

### Why We Made Key Engineering Decisions (Student Notes)

#### 1. Why a Chronological Split (70% / 15% / 15%) Instead of Random Split?
If you randomly shuffle financial transactions into train and test sets, your model might train on a fraudster's transaction at **3:05 PM** and get tested on their transaction at **3:00 PM**. That is **data leakage**—like studying the future answer key before taking an exam. By splitting strictly by time step (`train <= step 521`, `val <= step 632`, `test > step 632`), we test whether the model truly generalizes to *future* unseen days. Our `pytest` suite explicitly asserts `train.step.max() < val.step.min() < test.step.min()`.

#### 2. Why PR-AUC and Recall @ ≤1% FPR Instead of Accuracy?
Only **1.4%** of transactions are fraud. A completely useless model that predicts `"NOT FRAUD"` for every single transaction would score **98.6% accuracy**—while catching **0% of fraud**!
- **PR-AUC** (Precision-Recall Area Under Curve) focuses directly on the rare fraud class.
- **Recall @ ≤1% FPR** answers the real business question: *"If we promise not to wrongly block more than 1% of honest customers, what percentage of real fraudsters do we catch?"*

#### 3. Why `zipmap=False` When Exporting LightGBM to ONNX?
By default, `onnxmltools` wraps class probabilities inside a complex dictionary (`ZipMap` operator), which is awkward and slower to unpack in Java. Setting `zipmap=False` outputs a clean, contiguous `float[N][2]` tensor directly to Java's ONNX Runtime!

#### 4. Two Real Bugs We Caught & Fixed During Milestone 1 (Great Interview Stories!)
- **Bug 1 (`protobuf 7.x` vs `skl2onnx`):** Latest `protobuf 7.37.1` strictly rejected Python booleans inside ONNX integer attribute lists during `IsolationForest` export (`TypeError: Field onnx.AttributeProto.ints: Expected an int, got a boolean`). **Fix:** Pinned `protobuf==5.29.3` in `ml/requirements.txt` for clean reproducible builds everywhere (local + GitHub Actions).
- **Bug 2 (Float32 Rounding Flipping a Tree Split Boundary):** Our own `pytest` ONNX parity gate caught a `0.822` probability mismatch on 1 of 20 golden test rows! Root cause: rounding a `float32` feature to 6 decimal places in JSON shifted a number sitting right on a LightGBM tree split threshold into the opposite leaf. **Fix:** Preserved exact IEEE-754 `float32` precision in `golden_test_cases.json` -> parity diff dropped to **`1.14e-07`**!

---

### Milestone 1 Verified Benchmarks (`pytest`: 5/5 Passed)

| Check / Metric | CI Quality Gate | Measured Result |
|---|---|---|
| Chronological split zero leakage | `train < val < test` | **PASS** (42,051 / 9,094 / 8,855 rows) |
| Test PR-AUC | `>= 0.85` | **0.9428** |
| Test ROC-AUC | — | **0.9981** |
| Recall @ ≤1% FPR | `>= 0.80` | **94.12%** (FPR = **0.755%**, Precision = **62.92%**) |
| Python ↔ ONNX Max Parity Diff | `< 1e-5` | **1.14e-07** |
| TreeSHAP Additive Identity | `sigmoid(sum(shap)+bias) == prob` | **PASS** (`< 1e-5`) |
| PSI Drift Detection | Healthy `<0.10`, Shifted `>=0.20` | **PASS** |

---

### Interview Q&A Cheat Sheet (Milestone 1)
- **Q: Why didn't you just serve the model from Python FastAPI for every transaction?**
  - *A:* Putting Python + HTTP serialization on the 100%-traffic hot path adds network latency and GIL contention. Exporting LightGBM to a 338 KB ONNX graph lets Java 21 run inference directly in-process in milliseconds, while Python FastAPI only handles TreeSHAP and drift on the ~2% flagged cold path.
- **Q: How do you guarantee your Java ONNX model gives the exact same predictions as Python?**
  - *A:* During training we export `golden_test_cases.json` with exact IEEE-754 `float32` feature vectors and expected LightGBM probabilities. Both Python `pytest` and Java `JUnit 5` run those exact fixtures and fail CI if the max absolute difference exceeds `1e-5`.
- **Q: How would you know if fraudsters changed tactics in production?**
  - *A:* We save 10-quantile reference histograms (`psi_baseline.json`) during training and compute Population Stability Index (PSI) on live batches. A feature PSI `>= 0.20` triggers a `DRIFT_ALERT` in the monitoring dashboard signaling retraining is needed.

---

## 3. Upcoming Milestones (Will Be Updated Step-by-Step)

- **Milestone 2 (Next):** Java 21 + Spring Boot Backend (`api/`) — In-process ONNX Runtime scoring, Virtual Threads, PostgreSQL + Flyway (`V1`–`V5`), `pgvector + tsvector` Hybrid RAG Compliance Copilot, JUnit 5 cross-language ONNX parity tests.
- **Milestone 3:** Next.js 16 + TypeScript Analyst Console (`web/`) — Live Console, 1-click scenarios, Alert Investigation Drawer (TreeSHAP bars + SAR Copilot), Model Health & PSI Drift tab, How It Works page.
- **Milestone 4:** End-to-end Docker Compose stack, Bash load benchmarks (TPS & P99 latency), RAG Recall@5 offline eval, and **\$0/month live hosting** (Vercel + Neon PostgreSQL + Render Docker + GitHub Actions keep-warm).
