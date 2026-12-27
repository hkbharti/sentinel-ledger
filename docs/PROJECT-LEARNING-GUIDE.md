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

## 3. Milestone 2 — Java 21 + Spring Boot Backend, In-Process ONNX Scoring & Hybrid RAG SAR Copilot

**Status:** Completed (`mvn verify`: 3/3 test suites passed, fat JAR built cleanly)

### What We Built (File-by-File Breakdown)

1. **Build, Runtime & Docker (`api/`):**
   - `api/pom.xml` — Spring Boot **3.4.5** on **Java 21** with Spring Web, Bean Validation, Spring JDBC (`JdbcClient`), Actuator + Prometheus Micrometer, Flyway PostgreSQL, and Microsoft **ONNX Runtime `1.20.0`**.
   - `api/src/main/resources/application.yml` — turns on **Java 21 Virtual Threads** (`spring.threads.virtual.enabled=true`), exposes `/actuator/health` & `/actuator/prometheus`, and configures optional Gemini API rate limiting.
   - `api/Dockerfile` — multi-stage build (Maven builder -> `eclipse-temurin:21-jre-jammy` runtime running as a non-root `appuser` with ZGC garbage collector).

2. **Database Schema & Compliance Knowledge Base (`api/src/main/resources/db/migration/`):**
   - `V1__transactions_and_assessments.sql` — creates `transaction_event` (with composite index `(account_id, txn_timestamp DESC)` for fast rolling 1h/24h velocity queries) and `risk_assessment` (storing ML scores, latency, feature vector JSONB, SHAP JSONB, and analyst status).
   - `V2__pgvector_and_compliance_policies.sql` — enables PostgreSQL `vector` extension (`pgvector`) and creates `compliance_policy_chunk` with BOTH a **GIN `tsvector` index** (keyword search) AND an **HNSW `vector(128)` cosine index** (semantic search).
   - `V3__sar_reports_and_audit_log.sql` — stores generated SAR reports and an **immutable `analyst_audit_log`** recording every status transition (`OPEN -> CONFIRMED_FRAUD` or `FALSE_POSITIVE`).
   - `V4__drift_snapshots_and_model_registry.sql` — tracks production PSI drift history and deployed model version benchmarks.
   - `V5__seed_compliance_policies.sql` — seeds **12 realistic banking AML/KYC/ATO compliance policies** (`AML-SAR-04`, `KYC-VEL-02`, `ATO-DEV-01`, `AML-XBR-05`, etc.) plus the verified `lgbm-paysim-v1.0` model registry record.

3. **Hot Path — Sub-20ms In-Process Java 21 ML Scoring (`scoring/`):**
   - `FeatureExtractor.java` — computes the **exact 14 `float32` banking features** in the exact same order as `ml/src/features.py` (log scales, balance drain ratio, emptied-account flag, channel codes, SQL rolling velocity, device mismatch, cross-border flag).
   - `OnnxFraudScorer.java` — loads `fraud_lgbm.onnx` (338 KB) and `isolation_forest.onnx` (877 KB) **once at startup** into thread-safe ONNX sessions, runs both models in-process inside the JVM, records exact nanosecond inference latency to Micrometer (`sentinel.scoring.latency`), and classifies `BLOCK` / `REVIEW` / `APPROVE` using the calibrated validation thresholds.

4. **Cold Path — Explainability, Hybrid RAG & SAR Copilot (`explain/`, `copilot/`):**
   - `ExplainClient.java` — calls our Python `explain-service` (`POST /explain` for TreeSHAP & `POST /drift` for PSI) with strict timeouts (`1.5s` connect / `3s` read), plus a clean local fallback so the hosted free-tier demo never returns `500` if the Python worker is asleep.
   - `PolicyEmbedder.java` — deterministic 128-dim L2-normalized embedding generator combining banking semantic concept anchors with hashed word + character-trigram projections so `pgvector` cosine search works **100% free with zero API latency**.
   - `SarCopilotService.java` — sends the transaction details, top-5 TreeSHAP drivers, and top-3 retrieved policy citations to **Gemini (`gemini-2.5-flash`)** in strict JSON mode (guarded by a per-minute rate limiter), and gracefully falls back to a deterministic cited SAR draft if `GEMINI_API_KEY` is omitted or quota is exhausted.

5. **Clean Storage & REST API (`repository/`, `service/`, `web/`):**
   - `PostgresLedgerRepository.java` — primary production PostgreSQL implementation using explicit SQL via Spring `JdbcClient`, including a **single-SQL-CTE Hybrid Search** fusing `ts_rank` + `pgvector <=>` via Reciprocal Rank Fusion (RRF).
   - `InMemoryLedgerRepository.java` — mirrors PostgreSQL RRF and velocity logic in memory for fast `@SpringBootTest` CI tests and zero-Docker local preview.
   - `FraudTriageService.java` — orchestrates scoring, pre-seeds 6 realistic demo transactions on an empty database, and provides 1-click simulation scenarios (`normal`, `velocity`, `cross_border`, `takeover`).
   - `TransactionController.java` & `MonitoringController.java` — expose 8 clean REST endpoints under `/api/v1/*`:
     - `POST /api/v1/transactions/score`
     - `POST /api/v1/demo/simulate/{scenario}`
     - `GET /api/v1/transactions?decision=ALL|BLOCK|REVIEW|APPROVE`
     - `GET /api/v1/alerts/{id}`
     - `POST /api/v1/alerts/{id}/sar-draft`
     - `POST /api/v1/alerts/{id}/disposition`
     - `GET /api/v1/monitoring/summary`
     - `GET /api/v1/monitoring/drift?simulate=false|true`

6. **Automated JUnit 5 Verification (`api/src/test/java/`):**
   - `OnnxParityTest.java` — runs **real Java 21 ONNX Runtime** on all 20 held-out fixtures in `golden_test_cases.json` and proves Python LightGBM ↔ Java 21 ONNX max probability difference is **`7.34e-08`** (100x tighter than our `1e-5` CI gate!).
   - `FeatureExtractorTest.java` — verifies exact 14-feature vector mathematics.
   - `TransactionApiIntegrationTest.java` — full `@SpringBootTest` `MockMvc` test running Account Takeover simulation -> `BLOCK` verdict -> SHAP inspection -> cited SAR Copilot draft -> `CONFIRMED_FRAUD` audit log -> live `DRIFT_ALERT` verification.

---

### Why We Made Key Engineering Decisions (Student Notes)

#### 1. Why `eclipse-temurin:21-jre-jammy` Instead of Alpine Linux in `api/Dockerfile`?
Many tutorials use `alpine` Docker images because they are smaller. However, Alpine uses the **`musl`** C library, while Microsoft's native **ONNX Runtime (`libonnxruntime.so`)** is compiled against **`glibc`** (Debian/Ubuntu). Running ONNX Runtime on Alpine crashes with `UnsatisfiedLinkError`! Choosing Debian-based `jammy` avoids native library crashes in production.

#### 2. How Does Hybrid RAG Reciprocal Rank Fusion (RRF) Work?
Think of asking two librarians to find bank compliance rules for an alert:
- **Librarian 1 (Keyword Search — PostgreSQL `tsvector` + GIN):** Great at exact words and codes like `AML-SAR-04` or `CASH_OUT`, but misses synonyms (e.g., searching `"emptied"` misses a policy that says `"liquidated"`).
- **Librarian 2 (Vector Search — PostgreSQL `pgvector` + HNSW):** Great at meaning and synonyms, but can rank exact policy codes slightly lower.

**Reciprocal Rank Fusion (RRF)** combines both ranked lists cleanly in one SQL query without needing fragile score normalization:
$$\text{RRF Score}(d) = \frac{1}{60 + \text{rank}_{\text{FTS}}(d)} + \frac{1}{60 + \text{rank}_{\text{vector}}(d)}$$
A document ranked `#1` by *both* keyword and vector search rises straight to the top!

#### 3. Why Java 21 Virtual Threads (`spring.threads.virtual.enabled=true`)?
Traditional Java servlet threads are expensive OS threads (~1 MB stack each). When a thread waits on PostgreSQL or an LLM HTTP call, that OS thread sits idle. Java 21 **Virtual Threads** unmount cleanly during I/O waits, letting a small free-tier container handle hundreds of concurrent requests with tiny memory overhead.

#### 4. Real Spring Bug We Caught & Fixed in Milestone 2
- **Bug (`No default constructor found` on `OnnxFraudScorer`):** We gave `OnnxFraudScorer` two constructors—one for Spring (`SentinelProperties`) and one for standalone unit tests (`Path`). When a Spring bean has *only one* constructor, Spring auto-injects it implicitly; when it has *two*, Spring doesn't know which to call!
- **Fix:** Added `@Autowired` to the primary Spring constructor -> full `@SpringBootTest` passed immediately!

---

### Milestone 2 Verified Results (`mvn verify`: 3/3 Passed)

| Test Suite | What It Proves | Result |
|---|---|---|
| `FeatureExtractorTest` | Exact 14-feature banking math matches Python | **PASS** |
| `OnnxParityTest` | Java 21 ONNX Runtime ↔ Python LightGBM across 20 golden fixtures | **PASS** (max diff **`7.34e-08`**) |
| `TransactionApiIntegrationTest` | Full REST flow: score -> SHAP -> cited SAR -> disposition -> drift | **PASS** |
| `spring-boot:repackage` | Runnable fat JAR (`sentinel-ledger-api-1.0.0.jar`) built cleanly | **PASS** |

---

### Interview Q&A Cheat Sheet (Milestone 2)
- **Q: Why use `JdbcClient` + Flyway instead of Hibernate/JPA here?**
  - *A:* Our hot path runs explicit PostgreSQL window aggregations (`FILTER (WHERE txn_timestamp >= now() - INTERVAL '1 hour')`) and CTE-based `pgvector <=> + ts_rank` Hybrid RRF queries. Explicit SQL via Spring's `JdbcClient` avoids N+1 ORM surprises, gives exact control over query plans/indexes, and pairs cleanly with Flyway migrations.
- **Q: What happens in production if your LLM API (Gemini) hits a rate limit or goes down?**
  - *A:* Fraud scoring (`BLOCK`/`REVIEW`/`APPROVE`) is 100% unaffected because the LLM isn't on the hot path. On the SAR Copilot cold path, `SarCopilotService` enforces a per-minute guardrail and automatically falls back to a deterministic template grounded in the exact Hybrid RAG policy citations and TreeSHAP drivers—zero downtime for analysts.

---

## 4. Upcoming Milestones (Will Be Updated Step-by-Step)

- **Milestone 3 (Next):** Next.js 16 + TypeScript Analyst Risk Console (`web/`) — implementing our approved clean FinTech UI (`Live Console`, `Alert Investigation Drawer` with TreeSHAP bars & 1-click SAR Copilot, `Model Health & PSI Drift`, `How It Works`).
- **Milestone 4:** End-to-end Docker Compose stack, Bash load benchmarks (TPS & P99 latency), RAG Recall@5 offline eval, and **\$0/month live hosting** (Vercel + Neon PostgreSQL + Render Docker + GitHub Actions keep-warm).
