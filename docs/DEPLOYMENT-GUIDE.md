# SentinelLedger — $0/Month Production Deployment Guide

Deploy your entire end-to-end AI/ML banking platform publicly in **~10 minutes** with zero credit card charges using **Neon** (PostgreSQL 16 + `pgvector`), **Render** (Docker Java 21 API + Python TreeSHAP Worker), and **Vercel** (Next.js Frontend).

---

## Step 1 — Create Free PostgreSQL 16 + `pgvector` Database on Neon ($0)

1. Sign up at [neon.tech](https://neon.tech) and click **New Project**.
2. Name it `sentinel-ledger`, pick **PostgreSQL 16**, and choose the region closest to you (e.g., Singapore / Mumbai / US-East).
3. Copy your connection parameters from the Neon Dashboard (**Connection Details -> Java / JDBC**):
   - `DATABASE_URL`: `jdbc:postgresql://<your-neon-host>/neondb?sslmode=require`
   - `DATABASE_USERNAME`: `<your-neon-user>`
   - `DATABASE_PASSWORD`: `<your-neon-password>`
4. *(Note: `pgvector` is pre-installed on Neon! Flyway `V1`–`V5` will automatically run `CREATE EXTENSION IF NOT EXISTS vector`, create all tables/indexes, and seed all 12 compliance policies on first startup.)*

---

## Step 2 — Deploy Java 21 API & Python TreeSHAP Worker on Render ($0)

1. Sign up at [render.com](https://render.com) with GitHub.
2. Click **New + → Blueprint** and select **`hkbharti/sentinel-ledger`**.
3. Render automatically reads `render.yaml` and creates two Docker web services:
   - `sentinel-ledger-explain` (Python FastAPI TreeSHAP + PSI worker)
   - `sentinel-ledger-api` (Java 21 + Spring Boot + ONNX Runtime API)
4. Fill in the environment variables prompted for `sentinel-ledger-api`:
   - `DATABASE_URL`, `DATABASE_USERNAME`, `DATABASE_PASSWORD` (from Step 1)
   - `EXPLAIN_SERVICE_URL`: `https://<your-explain-service>.onrender.com` (copy from the explain service URL once created)
   - `GEMINI_API_KEY`: *(optional — get a free key at [aistudio.google.com](https://aistudio.google.com); if left blank, the deterministic cited RAG fallback works automatically!)*
5. Wait ~3–5 minutes for the Docker builds to finish and verify:
   - `https://<your-api>.onrender.com/actuator/health` → `{"status":"UP"}`
   - `https://<your-explain>.onrender.com/health` → `{"status":"UP"}`

---

## Step 3 — Deploy Next.js Frontend on Vercel ($0)

1. Sign up at [vercel.com](https://vercel.com) with GitHub.
2. Click **Add New → Project** and import **`hkbharti/sentinel-ledger`**.
3. Configure two settings:
   - **Root Directory:** `web`
   - **Environment Variable:**
     - `NEXT_PUBLIC_API_URL` = `https://<your-api>.onrender.com`
4. Click **Deploy** (~60 seconds). Your live site is immediately up at `https://sentinel-ledger.vercel.app` (or attach a custom domain like `sentinelledger.dev`).
5. Update `CORS_ALLOWED_ORIGINS` on Render if you attach a custom domain (e.g., `https://sentinelledger.dev,https://*.vercel.app`).

---

## Step 4 — Enable Automatic Keep-Warm Cron ($0)

To prevent Render Free tier from sleeping when recruiters click your CV link:
1. Open your GitHub repo **Settings → Secrets and variables → Actions → Variables**.
2. Add two repository variables:
   - `API_HEALTH_URL` = `https://<your-api>.onrender.com/actuator/health`
   - `EXPLAIN_HEALTH_URL` = `https://<your-explain>.onrender.com/health`
3. `.github/workflows/keep-warm.yml` will automatically ping both services every 14 minutes during business hours!
