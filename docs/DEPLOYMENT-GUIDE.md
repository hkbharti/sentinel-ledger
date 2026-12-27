# SentinelLedger — Step-by-Step Full Render + Neon Deployment Guide ($0/Month)

This guide deploys **all 3 services (`explain-service`, `api`, `web`) directly on Render** using your repo's `render.yaml` Blueprint, backed by **Neon PostgreSQL 16** (free forever with `pgvector` pre-installed, unlike Render's free Postgres which expires after 30 days).

---

## Step 1 — Create Free PostgreSQL 16 (`pgvector`) Database on Neon (~2 min)

1. Open [neon.tech](https://neon.tech) and sign in with GitHub.
2. Click **New Project**:
   - **Project Name:** `sentinel-ledger`
   - **Postgres Version:** `16`
   - **Region:** Pick the region closest to your Render region (e.g., `AWS US East (N. Virginia)` or `Singapore`).
3. On the Neon Dashboard, click **Connect** and select **Parameters only** (or **Java / JDBC**). Copy these 3 values:
   - `DATABASE_URL` = `jdbc:postgresql://<your-neon-host>/neondb?sslmode=require`
     *(Important: Must start with `jdbc:postgresql://` and must NOT include `username:password@` inside the URL.)*
   - `DATABASE_USERNAME` = `<your-neon-username>` (usually `neondb_owner`)
   - `DATABASE_PASSWORD` = `<your-neon-password>`

*(Flyway `V1`–`V5` will automatically enable `pgvector`, create all tables & HNSW/GIN indexes, and seed all 12 compliance policies + 6 demo transactions when the Java API starts.)*

---

## Step 2 — Deploy All 3 Services on Render via Blueprint (~5 min)

1. Open [dashboard.render.com](https://dashboard.render.com) and sign in with GitHub.
2. Click **New + → Blueprint**.
3. Select repository **`hkbharti/sentinel-ledger`** (branch `main`). Render will automatically detect `render.yaml` and show **3 free services**:
   - `sentinel-ledger-explain` (Docker — Python TreeSHAP & PSI worker)
   - `sentinel-ledger-api` (Docker — Java 21 + Spring Boot + ONNX Runtime)
   - `sentinel-ledger-web` (Node 22 — Next.js Analyst Risk Console)
4. Enter the prompted environment variables during Blueprint creation:
   - For **`sentinel-ledger-api`**:
     - `DATABASE_URL` → your `jdbc:postgresql://...` string from Step 1
     - `DATABASE_USERNAME` → your Neon username
     - `DATABASE_PASSWORD` → your Neon password
     - `EXPLAIN_SERVICE_URL` → temporarily put `https://sentinel-ledger-explain.onrender.com` *(you'll verify exact URL in Step 3)*
     - `GEMINI_API_KEY` → leave blank for now *(or paste a free key from [aistudio.google.com](https://aistudio.google.com) — deterministic cited RAG fallback works automatically if blank!)*
   - For **`sentinel-ledger-web`**:
     - `NEXT_PUBLIC_API_URL` → temporarily put `https://sentinel-ledger-api.onrender.com` *(you'll verify exact URL in Step 3)*
5. Click **Apply** to start building all 3 services.

---

## Step 3 — Verify Exact Render URLs & Wire Them Together (~2 min)

Render sometimes appends a short suffix to free service names (e.g., `sentinel-ledger-api-xxxx.onrender.com`). Once all 3 services show **Live**:

1. Copy the exact public URL of **`sentinel-ledger-explain`** and **`sentinel-ledger-api`** from the top of each service page.
2. Check **`sentinel-ledger-api` → Environment**:
   - Confirm `EXPLAIN_SERVICE_URL` matches the exact `https://...onrender.com` URL of `sentinel-ledger-explain` (no trailing slash). If it had a suffix, update it and click **Save Changes**.
3. Check **`sentinel-ledger-web` → Environment**:
   - Confirm `NEXT_PUBLIC_API_URL` matches the exact `https://...onrender.com` URL of `sentinel-ledger-api` (no trailing slash).
   - If you changed `NEXT_PUBLIC_API_URL`, click **Manual Deploy → Clear build cache & deploy** on `sentinel-ledger-web` (Next.js bakes `NEXT_PUBLIC_*` variables at build time).

---

## Step 4 — Smoke Test Your Live Production Website (~1 min)

Open these 3 URLs in your browser:
1. **Explain Worker Health:** `https://<your-explain-url>/health` → should return `{"status":"UP","model_version":"lgbm-paysim-v1.0",...}`
2. **Java 21 API Health:** `https://<your-api-url>/actuator/health` → should return `{"status":"UP"}`
3. **Live Website:** `https://<your-web-url>`
   - Verify the 6 pre-seeded transactions load on **Live Console**.
   - Click **`+ Account Takeover`** → confirm a new `BLOCK` transaction appears, SHAP bars render, and clicking **`Generate SAR Draft`** returns a cited SAR report!
   - Switch to **Model Health** → click **`Simulate Distribution Drift`** to confirm `DRIFT ALERT` triggers live.

---

## Step 5 — Turn On Free Keep-Warm Cron in GitHub Actions (~1 min)

Render Free services sleep after 15 minutes of inactivity. Your repo already includes `.github/workflows/keep-warm.yml`:

1. Go to **https://github.com/hkbharti/sentinel-ledger/settings/variables/actions**.
2. Under **Repository variables**, click **New repository variable** and add:
   - `API_HEALTH_URL` = `https://<your-api-url>/actuator/health`
   - `EXPLAIN_HEALTH_URL` = `https://<your-explain-url>/health`
   - `WEB_HEALTH_URL` = `https://<your-web-url>`
3. Go to **Actions → Keep Hosted APIs Warm → Run workflow** once to test it. It will now automatically keep all 3 Render services awake every 14 minutes during business hours!
