#!/usr/bin/env bash
set -euo pipefail

API_URL="${API_URL:-http://localhost:8080}"
EXPLAIN_URL="${EXPLAIN_URL:-http://localhost:8001}"

echo "[1/4] Checking Java API actuator health..."
curl -fsS "${API_URL}/actuator/health" | grep -q '"status":"UP"'

echo "[2/4] Checking Explainability worker health..."
curl -fsS "${EXPLAIN_URL}/health" | grep -q '"status":"UP"'

echo "[3/4] Scoring high-risk account takeover scenario..."
RESP=$(curl -fsS -X POST "${API_URL}/api/v1/transactions/score" \
  -H "Content-Type: application/json" \
  -d '{
    "externalTxnId": "SMOKE-ATO-001",
    "accountId": "ACC-SMOKE-01",
    "txnType": "TRANSFER",
    "amount": 18500.00,
    "oldBalanceOrig": 18500.00,
    "newBalanceOrig": 0.00,
    "oldBalanceDest": 200.00,
    "newBalanceDest": 200.00,
    "merchantCountry": "NG",
    "deviceMismatch": true
  }')
echo "Response: ${RESP}"
echo "${RESP}" | grep -q '"decision":"BLOCK"'

echo "[4/4] Smoke tests passed!"
